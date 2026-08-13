#!/usr/bin/env python3
"""Router-boundary and final-output alignment loss for Project01."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import torch
from torch.utils.checkpoint import checkpoint

from project01_distillation_contract import (
    ROUTER_STUDENT_BLOCKS,
    ROUTER_TEACHER_LAYERS,
)
from project01_teacher_target_fp8 import ScaledFP8Tensor


TeacherTarget = torch.Tensor | ScaledFP8Tensor


@dataclasses.dataclass(frozen=True)
class HiddenAlignmentOutput:
    total: torch.Tensor
    mse: torch.Tensor
    cosine_loss: torch.Tensor
    router_total: torch.Tensor
    router_mse: torch.Tensor
    router_cosine_loss: torch.Tensor
    final_total: torch.Tensor
    final_mse: torch.Tensor
    final_cosine_loss: torch.Tensor
    per_router_mse: tuple[torch.Tensor, ...]
    per_router_cosine_loss: tuple[torch.Tensor, ...]


def _validate_finite(label: str, tensor: torch.Tensor) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        raise FloatingPointError(f"{label} contains non-finite values")


def _validate_mask(mask: torch.Tensor, token_count: int) -> None:
    if mask.dtype != torch.bool or mask.shape != (token_count,):
        raise TypeError(f"valid mask must be bool[{token_count}]")
    if not bool(torch.any(mask).item()):
        raise ValueError("distillation requires at least one valid position")


def _validate_contracts(
    teacher_router_inputs: Mapping[int, TeacherTarget],
    student_router_inputs: Mapping[int, torch.Tensor],
    teacher_final_output: TeacherTarget,
    student_final_output: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[int, int, torch.device]:
    if set(teacher_router_inputs) != set(ROUTER_TEACHER_LAYERS):
        raise ValueError(f"teacher router keys must be {ROUTER_TEACHER_LAYERS}")
    if set(student_router_inputs) != set(ROUTER_STUDENT_BLOCKS):
        raise ValueError(f"student router keys must be {ROUTER_STUDENT_BLOCKS}")
    first_student = student_router_inputs[1]
    if first_student.ndim != 2:
        raise ValueError("student router tensors must be two-dimensional")
    token_count, hidden_width = first_student.shape
    _validate_mask(valid_mask, token_count)
    device = first_student.device
    expected_shape = (token_count, hidden_width)
    for teacher_layer, student_block in zip(
        ROUTER_TEACHER_LAYERS,
        ROUTER_STUDENT_BLOCKS,
    ):
        teacher = teacher_router_inputs[teacher_layer]
        student = student_router_inputs[student_block]
        if teacher.shape != expected_shape or student.shape != expected_shape:
            raise ValueError(
                "router shape mismatch at teacher "
                f"{teacher_layer}/student {student_block}: "
                f"{tuple(teacher.shape)} and {tuple(student.shape)} != {expected_shape}"
            )
        if student.device != device:
            raise ValueError("all student router tensors must share one device")
    if teacher_final_output.shape != expected_shape or student_final_output.shape != expected_shape:
        raise ValueError(
            "final-output shape mismatch: "
            f"{tuple(teacher_final_output.shape)} and {tuple(student_final_output.shape)} "
            f"!= {expected_shape}"
        )
    if student_final_output.device != device:
        raise ValueError("student final output must share the router tensor device")
    return token_count, hidden_width, device


def _decode_target(target: TeacherTarget, *, label: str, device: torch.device) -> torch.Tensor:
    decoded = target.to_fp32() if isinstance(target, ScaledFP8Tensor) else target
    if not isinstance(decoded, torch.Tensor) or decoded.dtype != torch.float32:
        raise TypeError(f"{label} must decode to FP32")
    decoded = decoded.to(device=device)
    _validate_finite(label, decoded)
    return decoded


def _tensor_alignment(
    teacher: torch.Tensor,
    student: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_finite("student alignment tensor", student)
    student_fp32 = student.float()
    per_position_mse = (student_fp32 - teacher).square().mean(dim=-1)
    per_position_cosine_loss = 1.0 - torch.nn.functional.cosine_similarity(
        student_fp32,
        teacher,
        dim=-1,
        eps=1e-8,
    )
    return per_position_mse[mask].mean(), per_position_cosine_loss[mask].mean()


def _combine_groups(
    per_router_mse: tuple[torch.Tensor, ...],
    per_router_cosine_loss: tuple[torch.Tensor, ...],
    final_mse: torch.Tensor,
    final_cosine_loss: torch.Tensor,
) -> HiddenAlignmentOutput:
    router_mse = torch.stack(per_router_mse).mean()
    router_cosine_loss = torch.stack(per_router_cosine_loss).mean()
    router_total = 0.5 * router_mse + 0.5 * router_cosine_loss
    final_total = 0.5 * final_mse + 0.5 * final_cosine_loss
    supervision_points = len(per_router_mse) + 1
    mse = (torch.stack(per_router_mse).sum() + final_mse) / supervision_points
    cosine_loss = (
        torch.stack(per_router_cosine_loss).sum() + final_cosine_loss
    ) / supervision_points
    total = 0.5 * mse + 0.5 * cosine_loss
    _validate_finite("total_project01_alignment", total)
    return HiddenAlignmentOutput(
        total=total,
        mse=mse,
        cosine_loss=cosine_loss,
        router_total=router_total,
        router_mse=router_mse,
        router_cosine_loss=router_cosine_loss,
        final_total=final_total,
        final_mse=final_mse,
        final_cosine_loss=final_cosine_loss,
        per_router_mse=per_router_mse,
        per_router_cosine_loss=per_router_cosine_loss,
    )


def direct_project01_alignment(
    teacher_router_inputs: Mapping[int, TeacherTarget],
    student_router_inputs: Mapping[int, torch.Tensor],
    teacher_final_output: TeacherTarget,
    student_final_output: torch.Tensor,
    valid_mask: torch.Tensor,
) -> HiddenAlignmentOutput:
    """Compute equal weighting across 15 router inputs and one auxiliary output."""

    _token_count, _hidden_width, device = _validate_contracts(
        teacher_router_inputs,
        student_router_inputs,
        teacher_final_output,
        student_final_output,
        valid_mask,
    )
    mask = valid_mask.to(device=device)
    router_mse: list[torch.Tensor] = []
    router_cosine: list[torch.Tensor] = []
    for teacher_layer, student_block in zip(
        ROUTER_TEACHER_LAYERS,
        ROUTER_STUDENT_BLOCKS,
    ):
        teacher = _decode_target(
            teacher_router_inputs[teacher_layer],
            label=f"teacher_router_input[{teacher_layer}]",
            device=device,
        )
        mse, cosine = _tensor_alignment(
            teacher,
            student_router_inputs[student_block],
            mask,
        )
        router_mse.append(mse)
        router_cosine.append(cosine)
    final_teacher = _decode_target(
        teacher_final_output,
        label="teacher_final_output",
        device=device,
    )
    final_mse, final_cosine = _tensor_alignment(
        final_teacher,
        student_final_output,
        mask,
    )
    return _combine_groups(
        tuple(router_mse),
        tuple(router_cosine),
        final_mse,
        final_cosine,
    )


def _target_parts(
    target: TeacherTarget,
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


def _alignment_chunk_numerators(
    student: torch.Tensor,
    teacher_values: torch.Tensor,
    teacher_scales: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    teacher = (
        teacher_values.float()
        if teacher_scales.numel() == 0
        else teacher_values.float() * teacher_scales.float()
    )
    if teacher.shape != student.shape:
        raise ValueError("chunked teacher/student shapes differ")
    student_fp32 = student.float()
    per_position_mse = (student_fp32 - teacher).square().mean(dim=-1)
    per_position_cosine_loss = 1.0 - torch.nn.functional.cosine_similarity(
        student_fp32,
        teacher,
        dim=-1,
        eps=1e-8,
    )
    return (
        per_position_mse[valid_mask].sum(),
        per_position_cosine_loss[valid_mask].sum(),
    )


def chunked_project01_alignment(
    teacher_router_inputs: Mapping[int, TeacherTarget],
    student_router_inputs: Mapping[int, torch.Tensor],
    teacher_final_output: TeacherTarget,
    student_final_output: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    chunk_size: int = 2_048,
    checkpoint_chunks: bool = True,
) -> HiddenAlignmentOutput:
    """Decode at most one FP8 target slice at a time for the 16 alignments."""

    token_count, _hidden_width, device = _validate_contracts(
        teacher_router_inputs,
        student_router_inputs,
        teacher_final_output,
        student_final_output,
        valid_mask,
    )
    if chunk_size <= 0:
        raise ValueError("loss chunk size must be positive")
    targets = tuple(teacher_router_inputs[layer] for layer in ROUTER_TEACHER_LAYERS) + (
        teacher_final_output,
    )
    students = tuple(student_router_inputs[block] for block in ROUTER_STUDENT_BLOCKS) + (
        student_final_output,
    )
    mse_numerators: list[list[torch.Tensor]] = [[] for _ in targets]
    cosine_numerators: list[list[torch.Tensor]] = [[] for _ in targets]
    valid_count = 0
    for start in range(0, token_count, chunk_size):
        end = min(start + chunk_size, token_count)
        mask_slice = valid_mask[start:end]
        chunk_count = int(mask_slice.sum().item())
        if chunk_count == 0:
            continue
        mask_device = mask_slice.to(device=device, non_blocking=True)
        valid_count += chunk_count
        for index, (target, student) in enumerate(zip(targets, students)):
            values, scales = _target_parts(target, start, end, device)
            arguments = (student[start:end], values, scales, mask_device)
            mse_numerator, cosine_numerator = (
                checkpoint(_alignment_chunk_numerators, *arguments, use_reentrant=False)
                if checkpoint_chunks
                else _alignment_chunk_numerators(*arguments)
            )
            mse_numerators[index].append(mse_numerator)
            cosine_numerators[index].append(cosine_numerator)
    if valid_count <= 0:
        raise RuntimeError("chunked Project01 alignment produced no valid positions")
    all_mse = tuple(torch.stack(parts).sum() / valid_count for parts in mse_numerators)
    all_cosine = tuple(
        torch.stack(parts).sum() / valid_count for parts in cosine_numerators
    )
    return _combine_groups(
        all_mse[:-1],
        all_cosine[:-1],
        all_mse[-1],
        all_cosine[-1],
    )
