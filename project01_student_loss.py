#!/usr/bin/env python3
"""Project01 hidden-channel and retained-vocabulary distillation losses."""

from __future__ import annotations

import dataclasses

import torch
from torch.utils.checkpoint import checkpoint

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


def _target_parts(
    target: torch.Tensor | ScaledFP8Tensor,
    start: int,
    end: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(target, ScaledFP8Tensor):
        return (
            target.values[start:end].to(device=device, non_blocking=True),
            target.scales[start:end].to(device=device, non_blocking=True),
        )
    if not isinstance(target, torch.Tensor) or target.dtype != torch.float32:
        raise TypeError("chunked teacher target must be FP32 or scaled FP8")
    return (
        target[start:end].to(device=device, non_blocking=True),
        torch.empty(0, dtype=torch.bfloat16, device=device),
    )


def _decode_target_parts(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return values.float() if scales.numel() == 0 else values.float() * scales.float()


def _hidden_chunk_numerator(
    student_hidden: torch.Tensor,
    teacher_values: torch.Tensor,
    teacher_scales: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    teacher = _decode_target_parts(teacher_values, teacher_scales)
    if teacher.shape != student_hidden.shape:
        raise ValueError("chunked hidden teacher/student shapes differ")
    teacher_prob = torch.softmax(teacher, dim=-1)
    student_log_prob = torch.log_softmax(student_hidden.float(), dim=-1)
    return (-(teacher_prob * student_log_prob).sum(dim=-1))[valid_mask].sum()


def _output_chunk_terms(
    final_hidden: torch.Tensor,
    embedding_weight: torch.Tensor,
    teacher_values: torch.Tensor,
    teacher_scales: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    teacher_logits = _decode_target_parts(teacher_values, teacher_scales)
    student_logits = final_hidden.float() @ embedding_weight.float().T
    student_logits = torch.tanh(student_logits / 30.0).mul(30.0)
    if teacher_logits.shape != student_logits.shape:
        raise ValueError("chunked output teacher/student shapes differ")
    teacher_prob = torch.softmax(teacher_logits, dim=-1)
    teacher_log_prob = torch.log_softmax(teacher_logits, dim=-1)
    student_log_prob = torch.log_softmax(student_logits, dim=-1)
    per_position = -(teacher_prob * student_log_prob).sum(dim=-1)
    loss_numerator = per_position[valid_mask].sum()
    with torch.no_grad():
        student_prob = torch.exp(student_log_prob)
        teacher_entropy = (-(teacher_prob * teacher_log_prob).sum(dim=-1))[valid_mask].sum()
        student_entropy = (-(student_prob * student_log_prob).sum(dim=-1))[valid_mask].sum()
        top1 = (
            teacher_logits[valid_mask].argmax(dim=-1)
            == student_logits[valid_mask].argmax(dim=-1)
        ).float().sum()
    return loss_numerator, teacher_entropy, student_entropy, top1


def chunked_project01_distillation_loss(
    teacher_hidden: dict[int, torch.Tensor | ScaledFP8Tensor],
    student_hidden: dict[int, torch.Tensor],
    teacher_logits: torch.Tensor | ScaledFP8Tensor,
    final_hidden: torch.Tensor,
    embedding_weight: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    chunk_size: int = 2_048,
    checkpoint_chunks: bool = True,
) -> DistillationLossOutput:
    """Compute exact token-weighted distillation without materializing full-sequence logits."""
    teacher_keys = tuple(range(2, 31, 2))
    student_keys = tuple(range(1, 16))
    if set(teacher_hidden) != set(teacher_keys):
        raise ValueError(f"teacher hidden keys must be {teacher_keys}")
    if set(student_hidden) != set(student_keys):
        raise ValueError(f"student hidden keys must be {student_keys}")
    if chunk_size <= 0:
        raise ValueError("loss chunk size must be positive")
    if final_hidden.ndim != 2 or embedding_weight.ndim != 2:
        raise ValueError("final hidden and embedding weight must be matrices")
    token_count, hidden_width = final_hidden.shape
    if embedding_weight.shape[1] != hidden_width:
        raise ValueError("embedding width differs from final hidden width")
    _validate_mask(valid_mask, token_count)
    if any(student_hidden[layer].shape != (token_count, hidden_width) for layer in student_keys):
        raise ValueError("chunked student hidden shapes are inconsistent")
    if any(teacher_hidden[layer].shape != (token_count, hidden_width) for layer in teacher_keys):
        raise ValueError("chunked teacher hidden shapes are inconsistent")
    if teacher_logits.shape != (token_count, embedding_weight.shape[0]):
        raise ValueError("chunked teacher logits shape is inconsistent")
    device = final_hidden.device
    if embedding_weight.device != device or any(
        student_hidden[layer].device != device for layer in student_keys
    ):
        raise ValueError("chunked student tensors must share one device")

    hidden_numerators: dict[int, list[torch.Tensor]] = {layer: [] for layer in student_keys}
    output_numerators: list[torch.Tensor] = []
    teacher_entropy_numerator = torch.zeros((), dtype=torch.float32, device=device)
    student_entropy_numerator = torch.zeros((), dtype=torch.float32, device=device)
    top1_numerator = torch.zeros((), dtype=torch.float32, device=device)
    valid_count = 0
    for start in range(0, token_count, chunk_size):
        end = min(start + chunk_size, token_count)
        chunk_mask_cpu = valid_mask[start:end]
        chunk_count = int(chunk_mask_cpu.sum().item())
        if chunk_count == 0:
            continue
        chunk_mask = chunk_mask_cpu.to(device=device, non_blocking=True)
        valid_count += chunk_count
        for teacher_layer, student_layer in zip(teacher_keys, student_keys):
            teacher_values, teacher_scales = _target_parts(
                teacher_hidden[teacher_layer], start, end, device
            )
            arguments = (
                student_hidden[student_layer][start:end],
                teacher_values,
                teacher_scales,
                chunk_mask,
            )
            numerator = (
                checkpoint(_hidden_chunk_numerator, *arguments, use_reentrant=False)
                if checkpoint_chunks
                else _hidden_chunk_numerator(*arguments)
            )
            hidden_numerators[student_layer].append(numerator)

        teacher_values, teacher_scales = _target_parts(teacher_logits, start, end, device)
        output_arguments = (
            final_hidden[start:end],
            embedding_weight,
            teacher_values,
            teacher_scales,
            chunk_mask,
        )
        output_terms = (
            checkpoint(_output_chunk_terms, *output_arguments, use_reentrant=False)
            if checkpoint_chunks
            else _output_chunk_terms(*output_arguments)
        )
        output_numerators.append(output_terms[0])
        teacher_entropy_numerator = teacher_entropy_numerator + output_terms[1].detach()
        student_entropy_numerator = student_entropy_numerator + output_terms[2].detach()
        top1_numerator = top1_numerator + output_terms[3].detach()

    if valid_count <= 0:
        raise RuntimeError("chunked distillation produced no valid positions")
    per_layer = tuple(
        torch.stack(hidden_numerators[layer]).sum() / valid_count for layer in student_keys
    )
    hidden = HiddenLossOutput(mean=torch.stack(per_layer).mean(), per_layer=per_layer)
    output = OutputKDLoss(
        loss=torch.stack(output_numerators).sum() / valid_count,
        teacher_entropy=(teacher_entropy_numerator / valid_count).detach(),
        student_entropy=(student_entropy_numerator / valid_count).detach(),
        top1_agreement=(top1_numerator / valid_count).detach(),
    )
    total = combine_losses(hidden.mean, output.loss)
    _validate_finite("chunked total_loss", total)
    return DistillationLossOutput(total=total, hidden=hidden, output=output)
