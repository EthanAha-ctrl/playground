#!/usr/bin/env python3
"""Fixed-shape whole-Student training boundary and fail-closed evidence gates."""

from __future__ import annotations

import ast
import gc
import inspect
import math
import re
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from ling_loss import ALIGNMENT_COUNT, static_alignment_loss
from ling_targets import BF16TrajectoryRecord, HIDDEN_SIZE, PHYSICAL_TOKENS


STATIC_TOKENS = PHYSICAL_TOKENS
STATIC_SPANS = 256
STATIC_TARGETS = ALIGNMENT_COUNT
STATIC_HIDDEN_SIZE = HIDDEN_SIZE
_SHA256 = re.compile(r"[0-9a-f]{64}", flags=re.ASCII)
_CAUSAL_CONV_FORWARD: Callable[..., object] | None = None
_CAUSAL_CONV_BACKWARD: Callable[..., object] | None = None
_AOT_FORWARD_PROGRAM_ID = (
    "74e1c942c98a7e3ab2706e63cde1aa72fd1c3f8dc21ecbd5c953de4a845591e8"
)
_AOT_BACKWARD_PROGRAM_ID = (
    "86c823506aa3d7fbaf369f75ca78ef35d74a7dd0a9de65b2dcca97de4d944549"
)


class _StaticStudentPreflight:
    pass


_STATIC_STUDENT_PREFLIGHT = _StaticStudentPreflight()


def preflight_static_student_runtime() -> _StaticStudentPreflight:
    """Resolve every Student runtime dependency before model construction."""

    from ling_static_kda import resolve_static_kda_backend
    from ling_student import prepare_static_student_runtime, validate_training_backends

    validate_training_backends()
    resolve_static_kda_backend()
    prepare_static_student_runtime()
    return _STATIC_STUDENT_PREFLIGHT


def prepare_static_causal_conv_runtime() -> None:
    """Resolve both opaque causal-convolution programs before Student creation."""

    global _CAUSAL_CONV_FORWARD, _CAUSAL_CONV_BACKWARD
    if _CAUSAL_CONV_FORWARD is not None and _CAUSAL_CONV_BACKWARD is not None:
        return
    if (_CAUSAL_CONV_FORWARD is None) != (_CAUSAL_CONV_BACKWARD is None):
        raise RuntimeError("static causal convolution runtime is partially initialized")
    try:
        from fla.modules.conv.triton import causal_conv1d_bwd, causal_conv1d_fwd
    except Exception as error:
        raise RuntimeError(
            f"failed resolving static causal convolution programs: {error}"
        ) from error
    values = (causal_conv1d_fwd, causal_conv1d_bwd)
    if any(not callable(value) for value in values):
        raise RuntimeError("static causal convolution programs are not callable")
    if any(hasattr(value, "_torchdynamo_disable") for value in values):
        raise RuntimeError("static causal convolution program is compiler-disabled")
    _CAUSAL_CONV_FORWARD, _CAUSAL_CONV_BACKWARD = values


@torch.library.custom_op("ling::student_causal_conv_fwd", mutates_args=())
def _student_causal_conv_fwd(
    hidden: Tensor,
    weight: Tensor,
    cu_seqlens: Tensor,
) -> Tensor:
    if _CAUSAL_CONV_FORWARD is None:
        raise RuntimeError("static causal convolution forward was not prepared")
    output, final_state = _CAUSAL_CONV_FORWARD(
        x=hidden,
        weight=weight,
        bias=None,
        residual=None,
        initial_state=None,
        output_final_state=False,
        activation="silu",
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=None,
        chunk_indices=None,
        BT=64,
        layout_fallback=False,
    )
    if final_state is not None:
        raise RuntimeError("static causal convolution returned a final state")
    return output


@_student_causal_conv_fwd.register_fake
def _student_causal_conv_fwd_fake(
    hidden: Tensor,
    weight: Tensor,
    cu_seqlens: Tensor,
) -> Tensor:
    del weight, cu_seqlens
    return torch.empty_like(hidden, memory_format=torch.contiguous_format)


@torch.library.custom_op("ling::student_causal_conv_bwd", mutates_args=())
def _student_causal_conv_bwd(
    hidden: Tensor,
    weight: Tensor,
    cu_seqlens: Tensor,
    grad_output: Tensor,
) -> tuple[Tensor, Tensor]:
    if _CAUSAL_CONV_BACKWARD is None:
        raise RuntimeError("static causal convolution backward was not prepared")
    grad_hidden, grad_weight, grad_bias, grad_residual, grad_initial = (
        _CAUSAL_CONV_BACKWARD(
            x=hidden,
            dy=grad_output.contiguous(),
            dht=None,
            weight=weight,
            bias=None,
            residual=None,
            initial_state=None,
            activation="silu",
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=None,
            chunk_indices=None,
            BT=64,
            layout_fallback=False,
        )
    )
    if any(
        value is not None
        for value in (grad_bias, grad_residual, grad_initial)
    ):
        raise RuntimeError("static causal convolution returned an extra gradient")
    if grad_weight is None:
        raise RuntimeError("static causal convolution omitted the weight gradient")
    return grad_hidden, grad_weight


@_student_causal_conv_bwd.register_fake
def _student_causal_conv_bwd_fake(
    hidden: Tensor,
    weight: Tensor,
    cu_seqlens: Tensor,
    grad_output: Tensor,
) -> tuple[Tensor, Tensor]:
    del cu_seqlens, grad_output
    return torch.empty_like(hidden), torch.empty_like(weight)


def _setup_student_causal_conv_context(
    ctx: object,
    inputs: tuple[Tensor, Tensor, Tensor],
    output: Tensor,
) -> None:
    del output
    hidden, weight, cu_seqlens = inputs
    ctx.save_for_backward(hidden, weight, cu_seqlens)  # type: ignore[attr-defined]


def _student_causal_conv_autograd_backward(
    ctx: object,
    grad_output: Tensor,
) -> tuple[Tensor, Tensor, None]:
    hidden, weight, cu_seqlens = ctx.saved_tensors  # type: ignore[attr-defined]
    grad_hidden, grad_weight = torch.ops.ling.student_causal_conv_bwd(
        hidden,
        weight,
        cu_seqlens,
        grad_output.contiguous(),
    )
    return grad_hidden, grad_weight, None


torch.library.register_autograd(
    "ling::student_causal_conv_fwd",
    _student_causal_conv_autograd_backward,
    setup_context=_setup_student_causal_conv_context,
)


def static_student_causal_conv(
    hidden: Tensor,
    weight: Tensor,
    cu_seqlens: Tensor,
) -> Tensor:
    return torch.ops.ling.student_causal_conv_fwd(hidden, weight, cu_seqlens)


@dataclass(frozen=True)
class StaticMicrobatch:
    input_ids: Tensor
    positions: Tensor
    cu_seqlens: Tensor
    valid_mask: Tensor
    eligible_mask: Tensor
    teacher_targets: Tensor
    microbatch_loss_scale: Tensor

    def tensors(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return (
            self.input_ids,
            self.positions,
            self.cu_seqlens,
            self.valid_mask,
            self.eligible_mask,
            self.teacher_targets,
            self.microbatch_loss_scale,
        )


def _require_tensor(
    value: object,
    label: str,
    *,
    dtype: torch.dtype,
    shape: tuple[int, ...],
) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"static ABI {label} must be a torch.Tensor")
    if value.dtype is not dtype:
        raise TypeError(
            f"static ABI {label} dtype drift: expected {dtype}, got {value.dtype}"
        )
    if tuple(value.shape) != shape:
        raise ValueError(
            f"static ABI {label} shape drift: expected {shape}, got {tuple(value.shape)}"
        )
    if not value.is_contiguous():
        raise ValueError(f"static ABI {label} must be contiguous")
    return value


def validate_static_microbatch(
    batch: StaticMicrobatch,
    *,
    require_cuda: bool = True,
    require_eligible: bool = True,
) -> None:
    """Validate all shape/value metadata once, before entering the compiled graph."""

    if not isinstance(batch, StaticMicrobatch):
        raise TypeError("static Student input must be StaticMicrobatch")
    input_ids = _require_tensor(
        batch.input_ids, "input_ids", dtype=torch.int64, shape=(STATIC_TOKENS,)
    )
    positions = _require_tensor(
        batch.positions, "positions", dtype=torch.int64, shape=(STATIC_TOKENS,)
    )
    cu_seqlens = _require_tensor(
        batch.cu_seqlens,
        "cu_seqlens",
        dtype=torch.int32,
        shape=(STATIC_SPANS + 1,),
    )
    valid_mask = _require_tensor(
        batch.valid_mask, "valid_mask", dtype=torch.bool, shape=(STATIC_TOKENS,)
    )
    eligible_mask = _require_tensor(
        batch.eligible_mask,
        "eligible_mask",
        dtype=torch.bool,
        shape=(STATIC_TOKENS,),
    )
    teacher_targets = _require_tensor(
        batch.teacher_targets,
        "teacher_targets",
        dtype=torch.bfloat16,
        shape=(STATIC_TARGETS, STATIC_TOKENS, STATIC_HIDDEN_SIZE),
    )
    loss_scale = _require_tensor(
        batch.microbatch_loss_scale,
        "microbatch_loss_scale",
        dtype=torch.float32,
        shape=(),
    )

    if require_eligible and eligible_mask.device.type != "meta":
        if not bool((valid_mask & eligible_mask).any().item()):
            raise ValueError("static ABI eligible mask selects no tokens")
    tensors = (
        input_ids,
        positions,
        cu_seqlens,
        valid_mask,
        eligible_mask,
        teacher_targets,
        loss_scale,
    )
    device = input_ids.device
    if any(value.device != device for value in tensors):
        raise ValueError("all seven static ABI tensors must share one device")
    if require_cuda and device.type != "cuda":
        raise TypeError(f"static Student ABI requires CUDA tensors, got {device}")
    if any(value.requires_grad for value in tensors):
        raise ValueError("static Student ABI inputs must not require gradients")
    if device.type == "meta":
        return

    if bool((eligible_mask & ~valid_mask).any().item()):
        raise ValueError("static ABI eligible_mask cannot select an invalid token")
    scale = float(loss_scale.item())
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            f"static ABI microbatch_loss_scale must be finite and positive, got {scale}"
        )
    boundaries = tuple(int(value) for value in cu_seqlens.detach().cpu().tolist())
    if boundaries[0] != 0:
        raise ValueError("static ABI cu_seqlens must start at zero")
    if any(
        right < left or right < 0 or right > STATIC_TOKENS
        for left, right in zip(boundaries, boundaries[1:])
    ):
        raise ValueError("static ABI cu_seqlens must be nondecreasing within [0,8192]")
    final_boundary = boundaries[-1]
    if final_boundary <= 0:
        raise ValueError("static ABI cu_seqlens must contain at least one real token")
    expected_positions = [0] * STATIC_TOKENS
    for left, right in zip(boundaries, boundaries[1:]):
        if right > left:
            expected_positions[left:right] = range(right - left)
    actual_positions = tuple(int(value) for value in positions.detach().cpu().tolist())
    if actual_positions != tuple(expected_positions):
        raise ValueError("static ABI positions do not match padded cu_seqlens")
    if bool(valid_mask[final_boundary:].any().item()):
        raise ValueError("static ABI valid_mask selects padding beyond final boundary")
    if not bool(torch.isfinite(teacher_targets).all().item()):
        raise FloatingPointError("static ABI teacher_targets contain non-finite values")


def pack_static_microbatch(
    records: Sequence[BF16TrajectoryRecord],
) -> StaticMicrobatch:
    """Pack complete trajectory records into the fixed 8192/256 CPU ABI."""

    if isinstance(records, (str, bytes, Tensor)) or not isinstance(records, Sequence):
        raise TypeError("static pack records must be a sequence")
    values = tuple(records)
    if not values:
        raise ValueError("static pack requires at least one trajectory")
    if len(values) > STATIC_SPANS:
        raise ValueError(
            f"static pack admits at most {STATIC_SPANS} complete trajectories"
        )
    if any(not isinstance(record, BF16TrajectoryRecord) for record in values):
        raise TypeError("static pack accepts only BF16TrajectoryRecord values")
    total_tokens = sum(record.token_count for record in values)
    if total_tokens > STATIC_TOKENS:
        raise ValueError(
            "static pack would truncate a trajectory: "
            f"{total_tokens} tokens exceed {STATIC_TOKENS}"
        )

    input_ids = torch.zeros(STATIC_TOKENS, dtype=torch.int64)
    positions = torch.zeros(STATIC_TOKENS, dtype=torch.int64)
    valid_mask = torch.zeros(STATIC_TOKENS, dtype=torch.bool)
    eligible_mask = torch.zeros(STATIC_TOKENS, dtype=torch.bool)
    teacher_targets = torch.zeros(
        (STATIC_TARGETS, STATIC_TOKENS, STATIC_HIDDEN_SIZE),
        dtype=torch.bfloat16,
    )
    boundaries = [0]
    offset = 0
    for record in values:
        stop = offset + record.token_count
        input_ids[offset:stop].copy_(record.token_ids)
        positions[offset:stop].copy_(record.positions)
        valid_mask[offset:stop].copy_(record.valid_mask)
        eligible_mask[offset:stop].copy_(record.eligible_mask)
        for index, hidden in enumerate(record.hidden):
            teacher_targets[index, offset:stop].copy_(hidden)
        teacher_targets[-1, offset:stop].copy_(record.final_output)
        boundaries.append(stop)
        offset = stop
    boundaries.extend([offset] * (STATIC_SPANS + 1 - len(boundaries)))
    batch = StaticMicrobatch(
        input_ids=input_ids,
        positions=positions,
        cu_seqlens=torch.tensor(boundaries, dtype=torch.int32),
        valid_mask=valid_mask,
        eligible_mask=eligible_mask,
        teacher_targets=teacher_targets,
        microbatch_loss_scale=torch.ones((), dtype=torch.float32),
    )
    validate_static_microbatch(batch, require_cuda=False)
    return batch


_FORBIDDEN_METHODS = {"cpu", "tolist", "item", "append", "extend", "update"}
_FORBIDDEN_CALLS = {
    "__import__",
    "compile",
    "eval",
    "exec",
    "getattr",
    "globals",
    "hasattr",
    "locals",
    "setattr",
    "vars",
}


def validate_static_callable_source(function: Callable[..., object]) -> None:
    """Reject Python facilities that can escape or mutate a fullgraph trace."""

    try:
        source = textwrap.dedent(inspect.getsource(function))
    except (OSError, TypeError) as error:
        raise RuntimeError("static callable source is unavailable") from error
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise RuntimeError("static callable contains a dynamic import")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise RuntimeError("static callable contains Python state mutation")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in _FORBIDDEN_METHODS:
                    raise RuntimeError(
                        f"static callable contains forbidden .{node.func.attr}()"
                    )
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                ):
                    raise RuntimeError("static callable contains an environment read")
            elif isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                raise RuntimeError(
                    f"static callable contains forbidden {node.func.id}()"
                )
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets: tuple[ast.expr, ...]
            if isinstance(node, ast.Assign):
                targets = tuple(node.targets)
            else:
                targets = (node.target,)
            if any(isinstance(target, (ast.Attribute, ast.Subscript)) for target in targets):
                raise RuntimeError("static callable contains Python state mutation")


class _StaticStudentGraph(nn.Module):
    def __init__(self, student: nn.Module) -> None:
        super().__init__()
        self.student = student

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        cu_seqlens: Tensor,
        valid_mask: Tensor,
        eligible_mask: Tensor,
        teacher_targets: Tensor,
        microbatch_loss_scale: Tensor,
    ) -> tuple[Tensor, tuple[Tensor, ...], Tensor]:
        outputs = self.student.static_forward(input_ids, positions, cu_seqlens)
        total, components = static_alignment_loss(
            outputs,
            teacher_targets,
            valid_mask,
            eligible_mask,
            microbatch_loss_scale,
        )
        return total, outputs, components


class _CompiledStaticStudent:
    def __init__(self, compiled: Callable[..., Any]) -> None:
        self._compiled = compiled
        self._startup_cache_released = False

    def __call__(
        self,
        input_ids: Tensor,
        positions: Tensor,
        cu_seqlens: Tensor,
        valid_mask: Tensor,
        eligible_mask: Tensor,
        teacher_targets: Tensor,
        microbatch_loss_scale: Tensor,
    ) -> tuple[Tensor, tuple[Tensor, ...], Tensor]:
        batch = StaticMicrobatch(
            input_ids,
            positions,
            cu_seqlens,
            valid_mask,
            eligible_mask,
            teacher_targets,
            microbatch_loss_scale,
        )
        validate_static_microbatch(batch)
        result = self._compiled(*batch.tensors())
        if not self._startup_cache_released:
            with torch.cuda.device(input_ids.device):
                torch.cuda.synchronize(input_ids.device)
                gc.collect()
                torch.cuda.empty_cache()
            self._startup_cache_released = True
        return result


def compile_static_student(
    student: nn.Module,
    *,
    preflight: _StaticStudentPreflight,
) -> Callable[
    [Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    tuple[Tensor, tuple[Tensor, ...], Tensor],
]:
    """Compile the only production Student forward/loss boundary."""

    if not isinstance(student, nn.Module):
        raise TypeError("static Student compiler requires a torch.nn.Module")
    if preflight is not _STATIC_STUDENT_PREFLIGHT:
        raise TypeError("static Student compiler requires an issued preflight token")
    static_forward = getattr(student, "static_forward", None)
    if not callable(static_forward):
        raise TypeError("static Student module must expose callable static_forward")
    if not student.training:
        raise RuntimeError("static Student must be in training mode before compilation")
    seal = getattr(student, "seal_for_static_execution", None)
    if callable(seal):
        seal()
    validate_static_callable_source(_StaticStudentGraph.forward)
    graph = _StaticStudentGraph(student)
    compiled = torch.compile(
        graph,
        fullgraph=True,
        dynamic=False,
        backend="inductor",
    )
    return _CompiledStaticStudent(compiled)


def validate_static_compile_evidence(evidence: Mapping[str, object]) -> None:
    """Require exactly one fixed training specialization and fixed AOT programs."""

    if not isinstance(evidence, Mapping):
        raise TypeError("static compile evidence must be a mapping")
    exact = {
        "backend": "inductor",
        "fullgraph": True,
        "dynamic": False,
    }
    for key, expected in exact.items():
        actual = evidence.get(key)
        if actual != expected or type(actual) is not type(expected):
            label = key.replace("_", " ")
            raise RuntimeError(
                f"static compile evidence {label} drift: expected {expected!r}, got {actual!r}"
            )
    counters = evidence.get("counters")
    if not isinstance(counters, Mapping):
        raise RuntimeError("static compile evidence counters are invalid")
    required = {
        ("stats", "unique_graphs"): 1,
        ("aot_autograd", "total"): 1,
        ("aot_autograd", "ok"): 1,
    }
    for (group_name, key), expected in required.items():
        group = counters.get(group_name)
        actual = group.get(key) if isinstance(group, Mapping) else None
        if type(actual) is not int or actual != expected:
            raise RuntimeError(
                "static compile evidence "
                f"{key.replace('_', ' ')} drift: expected {expected}, got {actual!r}"
            )
    forbidden: dict[str, object] = {}
    for group_name, group in counters.items():
        if not isinstance(group_name, str) or not isinstance(group, Mapping):
            raise RuntimeError("static compile evidence counter schema is invalid")
        for key, value in group.items():
            if not isinstance(key, str) or type(value) is not int:
                raise RuntimeError("static compile evidence counter value is invalid")
            label = f"{group_name}.{key}".lower()
            if value != 0 and any(
                marker in label
                for marker in ("graph_break", "recompile", "fallback")
            ):
                forbidden[label] = value
    if forbidden:
        raise RuntimeError(
            "static compile evidence break/recompile/fallback counters are nonzero: "
            f"{forbidden!r}"
        )
    expected_programs = {
        "aot_forward_program_id": _AOT_FORWARD_PROGRAM_ID,
        "aot_backward_program_id": _AOT_BACKWARD_PROGRAM_ID,
    }
    for key, expected in expected_programs.items():
        value = evidence.get(key)
        if (
            not isinstance(value, str)
            or _SHA256.fullmatch(value) is None
            or value != expected
        ):
            raise RuntimeError(
                f"static compile evidence {key.replace('_', ' ')} drift: "
                f"expected {expected!r}, got {value!r}"
            )


__all__ = [
    "STATIC_HIDDEN_SIZE",
    "STATIC_SPANS",
    "STATIC_TARGETS",
    "STATIC_TOKENS",
    "StaticMicrobatch",
    "compile_static_student",
    "pack_static_microbatch",
    "preflight_static_student_runtime",
    "prepare_static_causal_conv_runtime",
    "static_student_causal_conv",
    "validate_static_callable_source",
    "validate_static_compile_evidence",
    "validate_static_microbatch",
]
