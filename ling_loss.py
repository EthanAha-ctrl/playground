#!/usr/bin/env python3
"""Strict masked alignment loss for the thirteen Ling student targets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    from ling_student import StudentForward


HIDDEN_ALIGNMENT_COUNT = 12
ALIGNMENT_COUNT = HIDDEN_ALIGNMENT_COUNT + 1
DEFAULT_CHUNK_SIZE = 2_048


@dataclass(frozen=True)
class TeacherTargets:
    """Native-BF16 teacher activations aligned with one logical token stream."""

    router_inputs: Sequence[Tensor]
    final_output: Tensor
    token_ids: Tensor | None = None


@dataclass(frozen=True)
class AlignmentReport:
    """Differentiable loss components plus detached generic logging metrics."""

    total: Tensor
    component_mse: tuple[Tensor, ...]
    component_cosine_loss: tuple[Tensor, ...]
    metrics: Mapping[str, Tensor]


def _require_tensor(value: object, label: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{label} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _require_slots(value: object, label: str) -> tuple[Tensor, ...]:
    if isinstance(value, (str, bytes, Tensor)) or not isinstance(value, Sequence):
        raise TypeError(f"{label} must be a sequence of tensors")
    slots = tuple(value)
    if len(slots) != HIDDEN_ALIGNMENT_COUNT:
        raise ValueError(
            f"{label} must contain exactly {HIDDEN_ALIGNMENT_COUNT} hidden inputs, "
            f"got {len(slots)}"
        )
    for index, slot in enumerate(slots, start=1):
        _require_tensor(slot, f"{label}[{index}]")
    return slots


def _require_native_bf16(value: Tensor, label: str) -> None:
    if value.dtype is not torch.bfloat16:
        raise TypeError(
            f"{label} dtype must be torch.bfloat16, got {value.dtype}"
        )


def _require_finite(value: Tensor, label: str) -> None:
    if not bool(torch.isfinite(value).all().item()):
        raise FloatingPointError(f"{label} contains non-finite values")


def _validate_inputs(
    teacher: TeacherTargets,
    student: StudentForward,
    mask: Tensor,
) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...], Tensor, Tensor]:
    if not isinstance(teacher, TeacherTargets):
        raise TypeError(
            "teacher must be a TeacherTargets instance, "
            f"got {type(teacher).__name__}"
        )
    teacher_hidden = _require_slots(teacher.router_inputs, "teacher router_inputs")
    try:
        student_router_inputs = student.router_inputs
        student_final_value = student.final_output
    except AttributeError as exc:
        raise TypeError(
            "student must expose router_inputs and final_output"
        ) from exc
    student_hidden = _require_slots(student_router_inputs, "student router_inputs")
    teacher_final = _require_tensor(teacher.final_output, "teacher final_output")
    student_final = _require_tensor(student_final_value, "student final_output")

    reference_shape = tuple(teacher_hidden[0].shape)
    if len(reference_shape) != 2:
        raise ValueError(
            "teacher router_inputs[1] must be 2-D [tokens, hidden], "
            f"got shape {reference_shape}"
        )
    if reference_shape[0] <= 0 or reference_shape[1] <= 0:
        raise ValueError(
            "teacher router_inputs[1] must have positive token and hidden sizes, "
            f"got shape {reference_shape}"
        )
    reference_device = teacher_hidden[0].device

    teacher_slots = (*teacher_hidden, teacher_final)
    student_slots = (*student_hidden, student_final)
    for index, (teacher_value, student_value) in enumerate(
        zip(teacher_slots, student_slots, strict=True), start=1
    ):
        label = (
            f"hidden alignment {index}"
            if index <= HIDDEN_ALIGNMENT_COUNT
            else "final_output"
        )
        teacher_label = (
            f"teacher router_inputs[{index}]"
            if index <= HIDDEN_ALIGNMENT_COUNT
            else "teacher final_output"
        )
        student_label = (
            f"student router_inputs[{index}]"
            if index <= HIDDEN_ALIGNMENT_COUNT
            else "student final_output"
        )
        if tuple(teacher_value.shape) != reference_shape:
            raise ValueError(
                f"{teacher_label} shape mismatch: expected {reference_shape}, "
                f"got {tuple(teacher_value.shape)}"
            )
        if tuple(student_value.shape) != reference_shape:
            raise ValueError(
                f"{label} shape mismatch: expected {reference_shape}, "
                f"got teacher {tuple(teacher_value.shape)} and "
                f"student {tuple(student_value.shape)}"
            )
        _require_native_bf16(teacher_value, teacher_label)
        _require_native_bf16(student_value, student_label)
        if teacher_value.device != reference_device:
            raise ValueError(
                f"{teacher_label} device mismatch: expected {reference_device}, "
                f"got {teacher_value.device}"
            )
        if student_value.device != reference_device:
            raise ValueError(
                f"{student_label} device mismatch: expected {reference_device}, "
                f"got {student_value.device}"
            )
        _require_finite(teacher_value, teacher_label)
        _require_finite(student_value, student_label)

    mask = _require_tensor(mask, "mask")
    if mask.dtype is not torch.bool:
        raise TypeError(f"mask dtype must be torch.bool, got {mask.dtype}")
    if mask.ndim != 1:
        raise ValueError(f"mask must be 1-D, got shape {tuple(mask.shape)}")
    if mask.shape[0] != reference_shape[0]:
        raise ValueError(
            f"mask length mismatch: expected {reference_shape[0]}, got {mask.shape[0]}"
        )
    if mask.device != reference_device:
        raise ValueError(
            f"mask device mismatch: expected {reference_device}, got {mask.device}"
        )
    if not bool(mask.any().item()):
        raise ValueError("mask selects no tokens")

    if teacher.token_ids is not None:
        token_ids = _require_tensor(teacher.token_ids, "teacher token_ids")
        if token_ids.dtype is not torch.int64:
            raise TypeError(
                f"teacher token_ids dtype must be torch.int64, got {token_ids.dtype}"
            )
        if token_ids.ndim != 1:
            raise ValueError(
                f"teacher token_ids must be 1-D, got shape {tuple(token_ids.shape)}"
            )
        if token_ids.shape[0] != reference_shape[0]:
            raise ValueError(
                "teacher token_ids length mismatch: "
                f"expected {reference_shape[0]}, got {token_ids.shape[0]}"
            )
        if token_ids.device != reference_device:
            raise ValueError(
                "teacher token_ids device mismatch: "
                f"expected {reference_device}, got {token_ids.device}"
            )

    return teacher_slots, student_slots, mask, teacher_hidden[0]


def _chunk_statistics(
    student_value: Tensor, teacher_value: Tensor, selected: Tensor
) -> tuple[Tensor, Tensor]:
    student_float = student_value[selected].float()
    teacher_float = teacher_value[selected].float()
    squared_error_sum = (student_float - teacher_float).square().sum()
    cosine_similarity_sum = F.cosine_similarity(
        student_float, teacher_float, dim=-1, eps=1e-8
    ).sum()
    return squared_error_sum, cosine_similarity_sum


def _static_chunk_statistics(
    student_value: Tensor,
    teacher_value: Tensor,
    selected: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    student_float = student_value.float()
    teacher_float = teacher_value.float()
    weight = selected.to(torch.float32)
    squared_error_sum = (
        (student_float - teacher_float).square() * weight.unsqueeze(-1)
    ).sum()
    cosine_similarity_sum = (
        F.cosine_similarity(student_float, teacher_float, dim=-1, eps=1e-8)
        * weight
    ).sum()
    return squared_error_sum, cosine_similarity_sum, weight.sum()


def _static_component(
    student_value: Tensor,
    teacher_value: Tensor,
    selected: Tensor,
) -> tuple[Tensor, Tensor]:
    chunks = tuple(
        checkpoint(
            _static_chunk_statistics,
            student_value[start : start + DEFAULT_CHUNK_SIZE],
            teacher_value[start : start + DEFAULT_CHUNK_SIZE],
            selected[start : start + DEFAULT_CHUNK_SIZE],
            use_reentrant=False,
        )
        for start in (0, 2_048, 4_096, 6_144)
    )
    squared_error_sum = torch.stack(tuple(chunk[0] for chunk in chunks)).sum()
    cosine_similarity_sum = torch.stack(tuple(chunk[1] for chunk in chunks)).sum()
    selected_token_count = torch.stack(tuple(chunk[2] for chunk in chunks)).sum()
    mse = squared_error_sum / (
        selected_token_count * student_value.shape[-1]
    )
    cosine_loss = 1.0 - cosine_similarity_sum / selected_token_count
    return mse, cosine_loss


def static_alignment_loss(
    student_outputs: Sequence[Tensor],
    teacher_targets: Tensor,
    valid_mask: Tensor,
    eligible_mask: Tensor,
    microbatch_loss_scale: Tensor,
) -> tuple[Tensor, Tensor]:
    """Fixed-shape graph-only alignment reduction for the seven-tensor ABI."""

    outputs = tuple(student_outputs)
    if len(outputs) != ALIGNMENT_COUNT:
        raise RuntimeError(
            f"static alignment requires {ALIGNMENT_COUNT} outputs, got {len(outputs)}"
        )
    selected = valid_mask & eligible_mask
    pairs = tuple(
        _static_component(output, teacher_targets[index], selected)
        for index, output in enumerate(outputs)
    )
    components = torch.stack(
        tuple(torch.stack((mse, cosine_loss)) for mse, cosine_loss in pairs)
    )
    total = (0.5 * components[:, 0] + 0.5 * components[:, 1]).mean()
    return total * microbatch_loss_scale, components


def _component(
    teacher_value: Tensor,
    student_value: Tensor,
    mask: Tensor,
    *,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    squared_error_sum: Tensor | None = None
    cosine_similarity_sum: Tensor | None = None
    selected_token_count = 0
    for start in range(0, mask.shape[0], chunk_size):
        stop = min(start + chunk_size, mask.shape[0])
        chunk_mask = mask[start:stop]
        chunk_token_count = int(chunk_mask.sum().item())
        if chunk_token_count == 0:
            continue
        chunk_squared_error, chunk_cosine_similarity = checkpoint(
            _chunk_statistics,
            student_value[start:stop],
            teacher_value[start:stop],
            chunk_mask,
            use_reentrant=False,
        )
        squared_error_sum = (
            chunk_squared_error
            if squared_error_sum is None
            else squared_error_sum + chunk_squared_error
        )
        cosine_similarity_sum = (
            chunk_cosine_similarity
            if cosine_similarity_sum is None
            else cosine_similarity_sum + chunk_cosine_similarity
        )
        selected_token_count += chunk_token_count

    if squared_error_sum is None or cosine_similarity_sum is None:
        raise RuntimeError("internal loss error: eligible mask produced no chunks")
    selected_element_count = selected_token_count * teacher_value.shape[-1]
    mse = squared_error_sum / selected_element_count
    cosine_loss = 1.0 - cosine_similarity_sum / selected_token_count
    return mse, cosine_loss


def _require_finite_scalar(value: Tensor, label: str) -> None:
    if value.dtype is not torch.float32:
        raise RuntimeError(
            f"internal loss error: {label} dtype must be float32, got {value.dtype}"
        )
    if value.ndim != 0:
        raise RuntimeError(
            f"internal loss error: {label} must be scalar, got {tuple(value.shape)}"
        )
    if not bool(torch.isfinite(value).item()):
        raise FloatingPointError(f"alignment result {label} is non-finite")


def _build_metrics(
    total: Tensor,
    component_mse: tuple[Tensor, ...],
    component_cosine_loss: tuple[Tensor, ...],
) -> Mapping[str, Tensor]:
    hidden_mse = torch.stack(component_mse[:HIDDEN_ALIGNMENT_COUNT]).mean()
    hidden_cosine_loss = torch.stack(
        component_cosine_loss[:HIDDEN_ALIGNMENT_COUNT]
    ).mean()
    metrics: dict[str, Tensor] = {
        "loss/total": total.detach(),
        "loss/hidden_mse": hidden_mse.detach(),
        "loss/hidden_cosine_loss": hidden_cosine_loss.detach(),
    }
    for index in range(HIDDEN_ALIGNMENT_COUNT):
        metrics[f"loss/hidden_layer_{index + 1}_mse"] = component_mse[
            index
        ].detach()
        metrics[
            f"alignment/hidden_layer_{index + 1}_cosine_similarity"
        ] = (1.0 - component_cosine_loss[index]).detach()
    metrics["loss/final_output_mse"] = component_mse[-1].detach()
    metrics["alignment/final_output_cosine_similarity"] = (
        1.0 - component_cosine_loss[-1]
    ).detach()
    for name, value in metrics.items():
        _require_finite_scalar(value, f"metric {name}")
    return MappingProxyType(metrics)


def alignment_report_from_static(total: Tensor, components: Tensor) -> AlignmentReport:
    """Adapt fixed graph outputs to the existing optimizer/metrics contract."""

    if not isinstance(total, Tensor) or total.shape != () or total.dtype is not torch.float32:
        raise TypeError("static alignment total must be a scalar float32 tensor")
    if (
        not isinstance(components, Tensor)
        or tuple(components.shape) != (ALIGNMENT_COUNT, 2)
        or components.dtype is not torch.float32
    ):
        raise TypeError("static alignment components must be float32 [13,2]")
    component_mse = tuple(components[index, 0] for index in range(ALIGNMENT_COUNT))
    component_cosine_loss = tuple(
        components[index, 1] for index in range(ALIGNMENT_COUNT)
    )
    return AlignmentReport(
        total=total,
        component_mse=component_mse,
        component_cosine_loss=component_cosine_loss,
        metrics=_build_metrics(total, component_mse, component_cosine_loss),
    )


def alignment_loss(
    teacher: TeacherTargets,
    student: StudentForward,
    mask: Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> AlignmentReport:
    """Compute the equally weighted 12-hidden-plus-final FP32 alignment loss."""

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError(
            f"chunk_size must be a positive integer, got {chunk_size!r}"
        )
    if chunk_size <= 0:
        raise ValueError(
            f"chunk_size must be a positive integer, got {chunk_size!r}"
        )
    teacher_slots, student_slots, mask, _ = _validate_inputs(
        teacher, student, mask
    )

    component_mse_list: list[Tensor] = []
    component_cosine_loss_list: list[Tensor] = []
    for index, (teacher_value, student_value) in enumerate(
        zip(teacher_slots, student_slots, strict=True), start=1
    ):
        mse, cosine_loss = _component(
            teacher_value,
            student_value,
            mask,
            chunk_size=chunk_size,
        )
        _require_finite_scalar(mse, f"component {index} MSE")
        _require_finite_scalar(cosine_loss, f"component {index} cosine loss")
        component_mse_list.append(mse)
        component_cosine_loss_list.append(cosine_loss)

    component_mse = tuple(component_mse_list)
    component_cosine_loss = tuple(component_cosine_loss_list)
    if len(component_mse) != ALIGNMENT_COUNT:
        raise RuntimeError(
            f"internal loss error: expected {ALIGNMENT_COUNT} components, "
            f"got {len(component_mse)}"
        )
    total = torch.stack(
        tuple(
            0.5 * mse + 0.5 * cosine_loss
            for mse, cosine_loss in zip(
                component_mse, component_cosine_loss, strict=True
            )
        )
    ).mean()
    _require_finite_scalar(total, "total")
    metrics = _build_metrics(total, component_mse, component_cosine_loss)
    return AlignmentReport(
        total=total,
        component_mse=component_mse,
        component_cosine_loss=component_cosine_loss,
        metrics=metrics,
    )


__all__ = [
    "ALIGNMENT_COUNT",
    "AlignmentReport",
    "DEFAULT_CHUNK_SIZE",
    "HIDDEN_ALIGNMENT_COUNT",
    "TeacherTargets",
    "alignment_loss",
    "static_alignment_loss",
]
