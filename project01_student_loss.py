#!/usr/bin/env python3
"""Direct teacher/student hidden-state MSE for Project01."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import torch
from torch.utils.checkpoint import checkpoint

from project01_teacher_target_fp8 import ScaledFP8Tensor


TEACHER_LAYERS = tuple(range(2, 31, 2))
STUDENT_LAYERS = tuple(range(1, 16))


@dataclasses.dataclass(frozen=True)
class HiddenMSEOutput:
    total: torch.Tensor
    per_layer: tuple[torch.Tensor, ...]


def _validate_finite(label: str, tensor: torch.Tensor) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        raise FloatingPointError(f"{label} contains non-finite values")


def _validate_mask(mask: torch.Tensor, token_count: int) -> None:
    if mask.dtype != torch.bool or mask.shape != (token_count,):
        raise TypeError(f"valid mask must be bool[{token_count}]")
    if not bool(torch.any(mask).item()):
        raise ValueError("distillation requires at least one valid position")


def _validate_layer_contracts(
    teacher_hidden: Mapping[int, torch.Tensor | ScaledFP8Tensor],
    student_hidden: Mapping[int, torch.Tensor],
    valid_mask: torch.Tensor,
) -> tuple[int, int, torch.device]:
    if set(teacher_hidden) != set(TEACHER_LAYERS):
        raise ValueError(f"teacher hidden keys must be {TEACHER_LAYERS}")
    if set(student_hidden) != set(STUDENT_LAYERS):
        raise ValueError(f"student hidden keys must be {STUDENT_LAYERS}")
    first_student = student_hidden[1]
    if first_student.ndim != 2:
        raise ValueError("student hidden tensors must be two-dimensional")
    token_count, hidden_width = first_student.shape
    _validate_mask(valid_mask, token_count)
    device = first_student.device
    for teacher_layer, student_layer in zip(TEACHER_LAYERS, STUDENT_LAYERS):
        teacher = teacher_hidden[teacher_layer]
        student = student_hidden[student_layer]
        if teacher.shape != (token_count, hidden_width) or student.shape != (
            token_count,
            hidden_width,
        ):
            raise ValueError(
                f"hidden shape mismatch at teacher {teacher_layer}/student {student_layer}: "
                f"{tuple(teacher.shape)} != {tuple(student.shape)}"
            )
        if student.device != device:
            raise ValueError("all student hidden tensors must share one device")
    return token_count, hidden_width, device


def direct_hidden_mse(
    teacher_hidden: Mapping[int, torch.Tensor | ScaledFP8Tensor],
    student_hidden: Mapping[int, torch.Tensor],
    valid_mask: torch.Tensor,
) -> HiddenMSEOutput:
    """Compute the literal FP32 mean MSE across 15 matched layers."""

    token_count, _hidden_width, device = _validate_layer_contracts(
        teacher_hidden,
        student_hidden,
        valid_mask,
    )
    mask = valid_mask.to(device=device)
    losses: list[torch.Tensor] = []
    for teacher_layer, student_layer in zip(TEACHER_LAYERS, STUDENT_LAYERS):
        raw_target = teacher_hidden[teacher_layer]
        target = raw_target.to_fp32() if isinstance(raw_target, ScaledFP8Tensor) else raw_target
        if not isinstance(target, torch.Tensor) or target.dtype != torch.float32:
            raise TypeError(f"teacher_hidden[{teacher_layer}] must decode to FP32")
        target = target.to(device=device)
        _validate_finite(f"teacher_hidden[{teacher_layer}]", target)
        student = student_hidden[student_layer]
        _validate_finite(f"student_hidden[{student_layer}]", student)
        per_position = (student.float() - target).square().mean(dim=-1)
        if per_position.shape != (token_count,):
            raise RuntimeError("hidden MSE produced an invalid per-position shape")
        losses.append(per_position[mask].mean())
    per_layer = tuple(losses)
    total = torch.stack(per_layer).mean()
    _validate_finite("total_hidden_mse", total)
    return HiddenMSEOutput(total=total, per_layer=per_layer)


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


def _hidden_chunk_numerator(
    student_hidden: torch.Tensor,
    teacher_values: torch.Tensor,
    teacher_scales: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    teacher = (
        teacher_values.float()
        if teacher_scales.numel() == 0
        else teacher_values.float() * teacher_scales.float()
    )
    if teacher.shape != student_hidden.shape:
        raise ValueError("chunked hidden teacher/student shapes differ")
    per_position = (student_hidden.float() - teacher).square().mean(dim=-1)
    return per_position[valid_mask].sum()


def chunked_project01_hidden_mse(
    teacher_hidden: Mapping[int, torch.Tensor | ScaledFP8Tensor],
    student_hidden: Mapping[int, torch.Tensor],
    valid_mask: torch.Tensor,
    *,
    chunk_size: int = 2_048,
    checkpoint_chunks: bool = True,
) -> HiddenMSEOutput:
    """Compute direct hidden MSE while decoding only one target slice at a time."""

    token_count, _hidden_width, device = _validate_layer_contracts(
        teacher_hidden,
        student_hidden,
        valid_mask,
    )
    if chunk_size <= 0:
        raise ValueError("loss chunk size must be positive")
    numerators: dict[int, list[torch.Tensor]] = {layer: [] for layer in STUDENT_LAYERS}
    valid_count = 0
    for start in range(0, token_count, chunk_size):
        end = min(start + chunk_size, token_count)
        mask_slice = valid_mask[start:end]
        chunk_count = int(mask_slice.sum().item())
        if chunk_count == 0:
            continue
        mask_cuda = mask_slice.to(device=device, non_blocking=True)
        valid_count += chunk_count
        for teacher_layer, student_layer in zip(TEACHER_LAYERS, STUDENT_LAYERS):
            values, scales = _target_parts(
                teacher_hidden[teacher_layer],
                start,
                end,
                device,
            )
            arguments = (
                student_hidden[student_layer][start:end],
                values,
                scales,
                mask_cuda,
            )
            numerator = (
                checkpoint(_hidden_chunk_numerator, *arguments, use_reentrant=False)
                if checkpoint_chunks
                else _hidden_chunk_numerator(*arguments)
            )
            numerators[student_layer].append(numerator)
    if valid_count <= 0:
        raise RuntimeError("chunked hidden MSE produced no valid positions")
    per_layer = tuple(
        torch.stack(numerators[layer]).sum() / valid_count
        for layer in STUDENT_LAYERS
    )
    total = torch.stack(per_layer).mean()
    _validate_finite("chunked_total_hidden_mse", total)
    return HiddenMSEOutput(total=total, per_layer=per_layer)
