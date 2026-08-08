#!/usr/bin/env python3
"""Project01 hidden-channel and retained-vocabulary distillation losses."""

from __future__ import annotations

import dataclasses

import torch

from project01_teacher_target_fp8 import ScaledFP8Tensor


@dataclasses.dataclass(frozen=True)
class HiddenLossOutput:
    mean: torch.Tensor
    per_layer: tuple[torch.Tensor, ...]


@dataclasses.dataclass(frozen=True)
class OutputKDLoss:
    loss: torch.Tensor
    teacher_entropy: torch.Tensor
    student_entropy: torch.Tensor
    top1_agreement: torch.Tensor


@dataclasses.dataclass(frozen=True)
class DistillationLossOutput:
    total: torch.Tensor
    hidden: HiddenLossOutput
    output: OutputKDLoss


def _validate_finite(label: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"{label} contains non-finite values")


def _validate_mask(mask: torch.Tensor, token_count: int) -> None:
    if mask.dtype != torch.bool or mask.shape != (token_count,):
        raise TypeError(f"valid mask must be bool[{token_count}]")
    if not torch.any(mask):
        raise ValueError("distillation requires at least one valid position")


def _teacher_target_fp32(
    label: str,
    target: torch.Tensor | ScaledFP8Tensor,
) -> torch.Tensor:
    materialized = target.to_fp32() if isinstance(target, ScaledFP8Tensor) else target
    if not isinstance(materialized, torch.Tensor) or materialized.dtype != torch.float32:
        raise TypeError(f"{label} must decode to FP32")
    _validate_finite(label, materialized)
    return materialized


def hidden_channel_ce(
    teacher_hidden: dict[int, torch.Tensor | ScaledFP8Tensor],
    student_hidden: dict[int, torch.Tensor],
    valid_mask: torch.Tensor,
) -> HiddenLossOutput:
    teacher_keys = tuple(range(2, 31, 2))
    student_keys = tuple(range(1, 16))
    if set(teacher_hidden) != set(teacher_keys):
        raise ValueError(f"teacher hidden keys must be {teacher_keys}")
    if set(student_hidden) != set(student_keys):
        raise ValueError(f"student hidden keys must be {student_keys}")
    first = teacher_hidden[2]
    if len(first.shape) != 2:
        raise ValueError("teacher projected hidden tensors must be two-dimensional")
    _validate_mask(valid_mask, first.shape[0])
    losses: list[torch.Tensor] = []
    for teacher_layer, student_layer in zip(teacher_keys, student_keys):
        teacher = _teacher_target_fp32(
            f"teacher_hidden[{teacher_layer}]",
            teacher_hidden[teacher_layer],
        )
        student = student_hidden[student_layer]
        if teacher.shape != student.shape or teacher.shape != first.shape:
            raise ValueError(
                f"hidden shape mismatch at teacher {teacher_layer}/student {student_layer}: "
                f"{tuple(teacher.shape)} != {tuple(student.shape)}"
            )
        _validate_finite(f"student_hidden[{student_layer}]", student)
        teacher_prob = torch.softmax(teacher.float(), dim=-1)
        student_log_prob = torch.log_softmax(student.float(), dim=-1)
        per_position = -(teacher_prob * student_log_prob).sum(dim=-1)
        losses.append(per_position[valid_mask].mean())
    per_layer = tuple(losses)
    return HiddenLossOutput(mean=torch.stack(per_layer).mean(), per_layer=per_layer)


def output_logit_kd(
    teacher_logits: torch.Tensor | ScaledFP8Tensor,
    student_logits: torch.Tensor,
    valid_mask: torch.Tensor,
) -> OutputKDLoss:
    if len(teacher_logits.shape) != 2 or teacher_logits.shape != student_logits.shape:
        raise ValueError(
            f"teacher/student logits must have identical [tokens,vocab] shape, got "
            f"{tuple(teacher_logits.shape)} and {tuple(student_logits.shape)}"
        )
    _validate_mask(valid_mask, teacher_logits.shape[0])
    teacher_logits_fp32 = _teacher_target_fp32("teacher_logits", teacher_logits)
    _validate_finite("student_logits", student_logits)
    teacher_prob = torch.softmax(teacher_logits_fp32, dim=-1)
    teacher_log_prob = torch.log_softmax(teacher_logits_fp32, dim=-1)
    student_log_prob = torch.log_softmax(student_logits.float(), dim=-1)
    student_prob = torch.exp(student_log_prob)
    per_position = -(teacher_prob * student_log_prob).sum(dim=-1)
    teacher_entropy = -(teacher_prob * teacher_log_prob).sum(dim=-1)
    student_entropy = -(student_prob * student_log_prob).sum(dim=-1)
    selected_teacher = teacher_logits_fp32[valid_mask]
    selected_student = student_logits[valid_mask]
    return OutputKDLoss(
        loss=per_position[valid_mask].mean(),
        teacher_entropy=teacher_entropy[valid_mask].mean().detach(),
        student_entropy=student_entropy[valid_mask].mean().detach(),
        top1_agreement=(
            selected_teacher.argmax(dim=-1) == selected_student.argmax(dim=-1)
        ).float().mean().detach(),
    )


def combine_losses(hidden_ce: torch.Tensor, output_kd: torch.Tensor) -> torch.Tensor:
    return hidden_ce.mul(0.9).add(output_kd, alpha=0.1)


def project01_distillation_loss(
    teacher_hidden: dict[int, torch.Tensor | ScaledFP8Tensor],
    student_hidden: dict[int, torch.Tensor],
    teacher_logits: torch.Tensor | ScaledFP8Tensor,
    student_logits: torch.Tensor,
    valid_mask: torch.Tensor,
) -> DistillationLossOutput:
    hidden = hidden_channel_ce(teacher_hidden, student_hidden, valid_mask)
    output = output_logit_kd(teacher_logits, student_logits, valid_mask)
    total = combine_losses(hidden.mean, output.loss)
    _validate_finite("total_loss", total)
    return DistillationLossOutput(total=total, hidden=hidden, output=output)
