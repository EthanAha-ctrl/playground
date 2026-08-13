#!/usr/bin/env python3
"""Strict Project 01 student distillation trainer and pre-training gates."""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import sentencepiece as spm
import torch

from gguf_reader import GGUFReader

from llama_cpp_gemma4_teacher import LlamaCppGemma4Teacher
from project01_distillation_contract import (
    FINAL_OUTPUT_TEACHER_LAYER,
    ROUTER_TEACHER_LAYERS,
)
from project01_student_config import (
    OptimizerConfig,
    Project01StudentConfig,
    UNIFIED_PHASE1_CONFIG_PATH,
    load_student_config,
    require_unified_phase1_profile,
    validate_phase1_runtime_inputs,
    validate_runtime_inputs,
)
from project01_student_data import (
    PHYSICAL_BATCH_TOKENS,
    STATIC_BUCKET_TOKENS,
    STATIC_SEQUENCE_SLOTS,
    LogicalSequence,
    ReasoningTrainingStream,
    StructuredChatTrainingStream,
    StudentPhysicalBatch,
    apply_sequence_budget,
    pack_static_student_bucket,
    pack_student_batch,
)
from project01_student_loss import (
    HiddenAlignmentOutput,
    chunked_project01_alignment,
)
from project01_student_model import (
    Project01Student,
    VarlenAttentionMetadata,
    assert_bf16_training_state,
    build_student,
)
from project01_periodic_eval import (
    PeriodicEvalJsonlWriter,
    periodic_milestone_due,
    publish_periodic_training_evaluation,
    reconcile_periodic_eval_metrics,
    run_periodic_training_evaluation,
)
from project01_frozen_vocabulary import (
    load_frozen_teacher_embedding,
    load_frozen_teacher_final_norm,
)
from project01_teacher_target_fp8 import (
    FP8_DTYPE,
    ScaledFP8Tensor,
    quantize_teacher_target_fp8,
)
from project01_deferred_long import (
    DeferredLongManifest,
    deferred_long_row_from_sequence,
    load_deferred_manifest_strict,
    write_deferred_manifest_atomic,
)
from project01_teacher_target_parquet import (
    LongTeacherTargetRecord,
    TeacherTargetManifest,
    TeacherTargetPrefetchStats,
    TeacherTargetShardMetadata,
    iter_teacher_target_shards_prefetched,
    load_teacher_target_manifest_strict,
    offload_teacher_target_record_to_cpu,
    publish_teacher_target_shard_temporary,
    write_teacher_target_manifest_atomic,
    write_teacher_target_shard_temporary,
)
from project01_student_checkpoint import (
    CheckpointState,
    JsonlMetricWriter,
    TensorBoardMetricWriter,
    TrainingCursor,
    load_checkpoint_strict,
    save_checkpoint_atomic,
    save_short_rolling_checkpoint_atomic,
)


DEFAULT_TEACHER_CHUNK_TOKENS = 256
MIN_128K_GATE_TOKENS = math.ceil(PHYSICAL_BATCH_TOKENS * 0.98)


@dataclasses.dataclass(frozen=True)
class TokenCosineScheduler:
    total_tokens: int
    warmup_fraction: float
    peak_lr: float
    final_lr_fraction: float

    def __post_init__(self) -> None:
        if self.total_tokens <= 0:
            raise ValueError("scheduler total_tokens must be positive")
        if not 0.0 < self.warmup_fraction < 1.0:
            raise ValueError("scheduler warmup_fraction must be in (0, 1)")
        if self.peak_lr <= 0.0:
            raise ValueError("scheduler peak_lr must be positive")
        if not 0.0 < self.final_lr_fraction <= 1.0:
            raise ValueError("scheduler final_lr_fraction must be in (0, 1]")

    @property
    def warmup_tokens(self) -> int:
        return int(self.total_tokens * self.warmup_fraction)

    def lr_at(self, global_eligible_tokens: int) -> float:
        progress = int(global_eligible_tokens)
        if progress < 0:
            raise ValueError(f"scheduler progress {progress} must be nonnegative")
        if progress < self.warmup_tokens:
            return self.peak_lr * progress / self.warmup_tokens
        minimum = self.peak_lr * self.final_lr_fraction
        if progress >= self.total_tokens:
            return minimum
        cosine_progress = (progress - self.warmup_tokens) / (
            self.total_tokens - self.warmup_tokens
        )
        return minimum + 0.5 * (self.peak_lr - minimum) * (
            1.0 + math.cos(math.pi * cosine_progress)
        )

    def apply(self, optimizer: torch.optim.Optimizer, global_eligible_tokens: int) -> float:
        learning_rate = self.lr_at(global_eligible_tokens)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        return learning_rate


@dataclasses.dataclass(frozen=True)
class GradientStepResult:
    valid_positions: int
    eligible_positions: int
    learning_rate: float
    gradient_norm: float


@dataclasses.dataclass
class ShortStageStopController:
    stop_requested: bool = False
    signal_number: int | None = None

    def request(self, signum: int) -> None:
        if type(signum) is not int or signum <= 0:
            raise ValueError("stop signal number must be a positive integer")
        if self.stop_requested:
            raise KeyboardInterrupt(
                f"second stop signal {signum} aborts without another checkpoint attempt"
            )
        self.stop_requested = True
        self.signal_number = signum


def rolling_checkpoint_due(
    global_eligible_tokens: int,
    last_checkpoint_tokens: int,
    interval_tokens: int,
) -> bool:
    return periodic_milestone_due(
        global_eligible_tokens,
        last_checkpoint_tokens,
        interval_tokens,
    )


def short_periodic_eval_due_after_step(
    *,
    stop_requested: bool,
    phase_eligible_tokens: int,
    global_eligible_tokens: int,
    last_checkpoint_tokens: int,
    last_eval_tokens: int,
    interval_tokens: int,
) -> bool:
    if type(stop_requested) is not bool:
        raise TypeError("short periodic stop_requested must be Boolean")
    if type(phase_eligible_tokens) is not int:
        raise TypeError("short periodic phase counter must be an integer")
    if phase_eligible_tokens < 0:
        raise ValueError("short periodic phase progress must be nonnegative")
    if global_eligible_tokens != phase_eligible_tokens:
        raise ValueError("short periodic global and phase token progress must match")
    checkpoint_due = rolling_checkpoint_due(
        global_eligible_tokens,
        last_checkpoint_tokens,
        interval_tokens,
    )
    eval_due = periodic_milestone_due(
        global_eligible_tokens,
        last_eval_tokens,
        interval_tokens,
    )
    if checkpoint_due != eval_due:
        raise RuntimeError(
            "short rolling-checkpoint and periodic-evaluation milestones disagree"
        )
    return (
        not stop_requested
        and checkpoint_due
    )


def short_resume_tensorboard_purge_step(
    checkpoint_global_tokens: int,
    last_eval_tokens: int,
    interval_tokens: int,
) -> int:
    missing_checkpoint_eval = periodic_milestone_due(
        checkpoint_global_tokens,
        last_eval_tokens,
        interval_tokens,
    )
    return (
        checkpoint_global_tokens
        if missing_checkpoint_eval
        else checkpoint_global_tokens + 1
    )


def resolve_short_completion(
    *,
    phase_eligible_tokens: int,
    global_eligible_tokens: int,
    source_exhausted: bool,
) -> str:
    if any(
        type(value) is not int
        for value in (
            phase_eligible_tokens,
            global_eligible_tokens,
        )
    ):
        raise TypeError("short completion token counters must be integers")
    if type(source_exhausted) is not bool:
        raise TypeError("short completion source_exhausted must be Boolean")
    if phase_eligible_tokens <= 0:
        raise RuntimeError("short completion has no eligible tokens")
    if global_eligible_tokens != phase_eligible_tokens:
        raise RuntimeError("short completion global and phase token counters differ")
    if source_exhausted:
        return "source_exhausted"
    raise RuntimeError("short-distill ended without reaching source EOF")


@dataclasses.dataclass(frozen=True)
class ShortStageResume:
    state: CheckpointState
    optimizer_steps: int
    elapsed_seconds: float
    remaining_structured_tokens: int | None
    last_checkpoint_tokens: int


def load_short_resume_checkpoint(
    path: Path,
    *,
    expected_provenance: Mapping[str, str],
    expected_profile_name: str,
    structured_token_budget: int | None,
) -> ShortStageResume:
    if structured_token_budget is not None and (
        type(structured_token_budget) is not int or structured_token_budget <= 0
    ):
        raise ValueError("structured resume token budget must be a positive integer")
    state = load_checkpoint_strict(Path(path), expected_provenance)
    if state.profile_name != expected_profile_name:
        raise RuntimeError(
            f"resume checkpoint profile {state.profile_name!r} does not match "
            f"{expected_profile_name!r}"
        )
    if state.cursor.phase != "short_structured":
        raise RuntimeError(
            f"short resume checkpoint phase must be 'short_structured', got {state.cursor.phase!r}"
        )
    if state.cursor.global_eligible_tokens != state.cursor.phase_eligible_tokens:
        raise RuntimeError("short resume global and phase token progress must match")
    remaining = (
        None
        if structured_token_budget is None
        else structured_token_budget - state.cursor.phase_eligible_tokens
    )
    if remaining is not None and remaining <= 0:
        raise RuntimeError(f"short resume has no remaining structured tokens: {remaining}")
    optimizer_steps = state.scheduler_state["optimizer_steps"]
    elapsed_seconds = float(state.scheduler_state["elapsed_seconds"])
    return ShortStageResume(
        state=state,
        optimizer_steps=optimizer_steps,
        elapsed_seconds=elapsed_seconds,
        remaining_structured_tokens=remaining,
        last_checkpoint_tokens=state.cursor.global_eligible_tokens,
    )


def reconcile_short_resume_metrics(
    path: Path,
    *,
    checkpoint_global_tokens: int,
    checkpoint_optimizer_steps: int,
) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"short resume metrics are missing: {path}")
    if type(checkpoint_global_tokens) is not int or checkpoint_global_tokens < 0:
        raise ValueError("checkpoint metric token boundary must be a nonnegative integer")
    if type(checkpoint_optimizer_steps) is not int or checkpoint_optimizer_steps < 0:
        raise ValueError("checkpoint metric optimizer step must be a nonnegative integer")
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    if not raw_lines:
        raise RuntimeError("short resume metrics file is empty")
    rows: list[dict[str, Any]] = []
    previous_tokens = -1
    previous_step = -1
    boundary_index: int | None = None
    for index, line in enumerate(raw_lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"short resume metric row {index} is invalid JSON") from error
        if not isinstance(row, dict):
            raise RuntimeError(f"short resume metric row {index} must be an object")
        tokens = row.get("global_eligible_tokens")
        step = row.get("step")
        if type(tokens) is not int or type(step) is not int:
            raise RuntimeError(
                f"short resume metric row {index} lacks integer token/step progress"
            )
        if tokens <= previous_tokens or step <= previous_step:
            raise RuntimeError("short resume metrics progress must be strictly increasing")
        previous_tokens = tokens
        previous_step = step
        if tokens == checkpoint_global_tokens:
            if step != checkpoint_optimizer_steps:
                raise RuntimeError(
                    "short resume checkpoint boundary optimizer step differs from metrics"
                )
            boundary_index = index
        rows.append(row)
    if boundary_index is None:
        raise RuntimeError("short resume metrics do not contain the checkpoint boundary")
    if boundary_index != len(rows) - 1:
        temporary = path.with_suffix(path.suffix + ".tmp")
        if temporary.exists():
            raise FileExistsError(f"stale resume-metrics temporary file exists: {temporary}")
        encoded = "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in rows[: boundary_index + 1]
        ).encode("utf-8")
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    return rows[boundary_index]


class TokenWeightedGradientAccumulator:
    def __init__(
        self,
        *,
        parameters: Sequence[torch.nn.Parameter],
        optimizer: Any,
        scheduler: Any,
        target_valid_positions: int = 131_072,
        grad_clip_norm: float = 1.0,
        global_eligible_tokens: int = 0,
    ) -> None:
        self.parameters = tuple(parameters)
        if not self.parameters:
            raise ValueError("gradient accumulator requires trainable parameters")
        if any(not parameter.requires_grad for parameter in self.parameters):
            raise ValueError(
                "gradient accumulator parameters must all have requires_grad=True"
            )
        if target_valid_positions <= 0:
            raise ValueError("gradient accumulation target must be positive")
        if grad_clip_norm <= 0:
            raise ValueError("gradient clip norm must be positive")
        if global_eligible_tokens < 0:
            raise ValueError("global eligible-token progress must be nonnegative")
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.target_valid_positions = int(target_valid_positions)
        self.grad_clip_norm = float(grad_clip_norm)
        self.global_eligible_tokens = int(global_eligible_tokens)
        self.pending_valid_positions = 0
        self.pending_eligible_positions = 0
        self.pending_learning_rate: float | None = None
        self.optimizer.zero_grad(set_to_none=True)

    def backward(
        self,
        mean_loss: torch.Tensor,
        *,
        valid_positions: int,
        eligible_positions: int,
    ) -> GradientStepResult | None:
        if mean_loss.ndim != 0 or not mean_loss.is_floating_point():
            raise TypeError("accumulated mean loss must be a floating scalar tensor")
        if valid_positions <= 0:
            raise ValueError("accumulated valid positions must be positive")
        if eligible_positions < 0 or eligible_positions > valid_positions:
            raise ValueError("eligible positions must be within [0, valid_positions]")
        if self.pending_valid_positions == 0:
            self.pending_learning_rate = float(
                self.scheduler.apply(self.optimizer, self.global_eligible_tokens)
            )
        mean_loss.mul(valid_positions).backward()
        self.pending_valid_positions += int(valid_positions)
        self.pending_eligible_positions += int(eligible_positions)
        if self.pending_valid_positions >= self.target_valid_positions:
            return self._step()
        return None

    def force_partial_step(self) -> GradientStepResult | None:
        if self.pending_valid_positions == 0:
            return None
        return self._step()

    def _step(self) -> GradientStepResult:
        valid_positions = self.pending_valid_positions
        eligible_positions = self.pending_eligible_positions
        if self.pending_learning_rate is None:
            raise RuntimeError("gradient accumulator has no learning rate for pending gradients")
        for parameter in self.parameters:
            if parameter.grad is None:
                raise RuntimeError("student parameter has no accumulated gradient")
            parameter.grad.div_(float(valid_positions))
            if not torch.isfinite(parameter.grad).all():
                raise FloatingPointError("student accumulated gradient contains NaN or Inf")
        norm = torch.nn.utils.clip_grad_norm_(
            self.parameters,
            self.grad_clip_norm,
            error_if_nonfinite=True,
        )
        gradient_norm = float(norm.float().item())
        learning_rate = self.pending_learning_rate
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_eligible_tokens += eligible_positions
        self.pending_valid_positions = 0
        self.pending_eligible_positions = 0
        self.pending_learning_rate = None
        return GradientStepResult(
            valid_positions=valid_positions,
            eligible_positions=eligible_positions,
            learning_rate=learning_rate,
            gradient_norm=gradient_norm,
        )


def build_optimizer(
    model: torch.nn.Module,
    config: OptimizerConfig,
) -> torch.optim.AdamW:
    if config.name != "AdamW":
        raise ValueError(f"Project01 requires vanilla AdamW, got {config.name!r}")
    assert_bf16_training_state(model)
    trainable_parameters = tuple(
        parameter for parameter in model.parameters() if parameter.requires_grad
    )
    if not trainable_parameters:
        raise RuntimeError("Project01 optimizer requires at least one trainable parameter")
    return torch.optim.AdamW(
        trainable_parameters,
        lr=config.peak_lr,
        betas=config.betas,
        eps=config.eps,
        weight_decay=config.weight_decay,
        foreach=False,
        fused=False,
    )


def assert_bf16_optimizer_moments(optimizer: torch.optim.Optimizer) -> None:
    if not optimizer.state:
        raise RuntimeError("AdamW state is empty; no optimizer step has completed")
    for parameter, state in optimizer.state.items():
        for name in ("exp_avg", "exp_avg_sq"):
            tensor = state.get(name)
            if not isinstance(tensor, torch.Tensor):
                raise RuntimeError(f"AdamW state for parameter {tuple(parameter.shape)} lacks {name}")
            if tensor.dtype != torch.bfloat16:
                raise TypeError(f"AdamW {name} must be BF16, got {tensor.dtype}")


class StaticStudentBucketRunner(torch.nn.Module):
    bucket_tokens: int

    def __init__(self, model: torch.nn.Module, bucket_tokens: int) -> None:
        super().__init__()
        if bucket_tokens not in STATIC_BUCKET_TOKENS:
            raise ValueError(f"unknown static student bucket: {bucket_tokens}")
        self.model = model
        self.bucket_tokens = int(bucket_tokens)

    def _forward_static(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        positions: torch.Tensor,
    ) -> Any:
        if input_ids.shape != (self.bucket_tokens,):
            raise ValueError("compiled student input_ids have the wrong static shape")
        if cu_seqlens.shape != (STATIC_SEQUENCE_SLOTS + 1,):
            raise ValueError("compiled student cu_seqlens must contain 65 entries")
        if positions.shape != (self.bucket_tokens,):
            raise ValueError("compiled student positions have the wrong static shape")
        metadata = VarlenAttentionMetadata(
            cu_seqlens=cu_seqlens,
            positions=positions,
            max_seqlen=self.bucket_tokens,
        )
        return self.model(
            input_ids,
            metadata,
            return_logits=False,
            activation_checkpointing=True,
        )


class StaticStudentBucket8192(StaticStudentBucketRunner):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__(model, 8_192)

    def forward(self, input_ids, cu_seqlens, positions):
        return self._forward_static(input_ids, cu_seqlens, positions)


class StaticStudentBucket16384(StaticStudentBucketRunner):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__(model, 16_384)

    def forward(self, input_ids, cu_seqlens, positions):
        return self._forward_static(input_ids, cu_seqlens, positions)


class StaticStudentBucket32768(StaticStudentBucketRunner):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__(model, 32_768)

    def forward(self, input_ids, cu_seqlens, positions):
        return self._forward_static(input_ids, cu_seqlens, positions)


class StaticStudentBucket65536(StaticStudentBucketRunner):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__(model, 65_536)

    def forward(self, input_ids, cu_seqlens, positions):
        return self._forward_static(input_ids, cu_seqlens, positions)


class StaticStudentBucket131072(StaticStudentBucketRunner):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__(model, 131_072)

    def forward(self, input_ids, cu_seqlens, positions):
        return self._forward_static(input_ids, cu_seqlens, positions)


def build_static_student_bucket_runners(
    model: torch.nn.Module,
) -> dict[int, StaticStudentBucketRunner]:
    runners: dict[int, StaticStudentBucketRunner] = {
        8_192: StaticStudentBucket8192(model),
        16_384: StaticStudentBucket16384(model),
        32_768: StaticStudentBucket32768(model),
        65_536: StaticStudentBucket65536(model),
        131_072: StaticStudentBucket131072(model),
    }
    if tuple(runners) != STATIC_BUCKET_TOKENS:
        raise RuntimeError("static student runner table differs from the bucket contract")
    return runners


@dataclasses.dataclass(frozen=True)
class CompiledStudentBuckets:
    runners: Mapping[int, Any]

    def __post_init__(self) -> None:
        if tuple(self.runners) != STATIC_BUCKET_TOKENS:
            raise ValueError(f"compiled student buckets must be exactly {STATIC_BUCKET_TOKENS}")

    def __call__(self, batch: StudentPhysicalBatch) -> Any:
        token_count = batch.student_ids.numel()
        if token_count not in self.runners:
            raise ValueError(
                f"student batch token shape {token_count} is not an exact compiled bucket"
            )
        if batch.cu_seqlens.shape != (STATIC_SEQUENCE_SLOTS + 1,):
            raise ValueError("compiled student batch cu_seqlens must contain exactly 65 entries")
        if batch.positions.shape != (token_count,):
            raise ValueError("compiled student batch positions have the wrong shape")
        batch.attention_metadata.validate(token_count)
        boundaries = batch.cu_seqlens.detach().cpu().tolist()
        positions = batch.positions.detach().cpu()
        for sequence_index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            if end == start:
                continue
            expected = torch.arange(end - start, dtype=torch.int64)
            if not torch.equal(positions[start:end], expected):
                raise ValueError(
                    f"compiled student sequence {sequence_index} positions are not local"
                )
        return self.runners[token_count](
            batch.student_ids,
            batch.cu_seqlens,
            batch.positions,
        )


def compile_student_buckets_strict(model: torch.nn.Module) -> CompiledStudentBuckets:
    torch._dynamo.config.suppress_errors = False
    torch._dynamo.config.error_on_recompile = True
    eager_runners = build_static_student_bucket_runners(model)
    return CompiledStudentBuckets(
        {
            bucket_tokens: torch.compile(
                eager_runners[bucket_tokens],
                backend="inductor",
                mode="default",
                fullgraph=False,
                dynamic=False,
            )
            for bucket_tokens in STATIC_BUCKET_TOKENS
        }
    )


@dataclasses.dataclass(frozen=True)
class TeacherTargets:
    router_inputs: dict[int, ScaledFP8Tensor]
    final_output: ScaledFP8Tensor

    def __post_init__(self) -> None:
        if set(self.router_inputs) != set(ROUTER_TEACHER_LAYERS):
            raise ValueError(
                "teacher router targets must contain exactly layers "
                f"{ROUTER_TEACHER_LAYERS}"
            )
        first = self.router_inputs[ROUTER_TEACHER_LAYERS[0]]
        if not isinstance(first, ScaledFP8Tensor):
            raise TypeError("teacher router targets must use scaled FP8 storage")
        token_count = first.shape[0]
        device = first.device
        for layer in ROUTER_TEACHER_LAYERS:
            target = self.router_inputs[layer]
            if not isinstance(target, ScaledFP8Tensor):
                raise TypeError(
                    f"teacher router layer {layer} target must use scaled FP8 storage"
                )
            if target.shape != (token_count, 2_816):
                raise ValueError(
                    f"teacher router layer {layer} target must have shape ({token_count}, 2816)"
                )
            if target.device != device:
                raise ValueError("all teacher targets must share one device")
        if not isinstance(self.final_output, ScaledFP8Tensor):
            raise TypeError("teacher final output target must use scaled FP8 storage")
        if self.final_output.shape != (token_count, 2_816):
            raise ValueError(
                f"teacher final output target must have shape ({token_count}, 2816)"
            )
        if self.final_output.device != device:
            raise ValueError("teacher final output target must share the router target device")

    @property
    def token_count(self) -> int:
        return self.router_inputs[ROUTER_TEACHER_LAYERS[0]].shape[0]


def _prepare_teacher_cpu_inputs(
    teacher_ids: torch.Tensor,
    positions: torch.Tensor,
    sequence_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vectors = {
        "teacher_ids": teacher_ids,
        "positions": positions,
        "sequence_ids": sequence_ids,
    }
    expected_length: int | None = None
    result: list[torch.Tensor] = []
    integer_dtypes = {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}
    for name, tensor in vectors.items():
        if tensor.ndim != 1 or tensor.dtype not in integer_dtypes:
            raise TypeError(f"{name} must be a one-dimensional integer tensor")
        if expected_length is None:
            expected_length = tensor.numel()
        elif tensor.numel() != expected_length:
            raise ValueError("teacher_ids, positions, and sequence_ids must have equal lengths")
        cpu_int64 = tensor.detach().to(device="cpu", dtype=torch.int64)
        if cpu_int64.numel() == 0:
            raise ValueError(f"{name} must not be empty")
        minimum = int(cpu_int64.min().item())
        maximum = int(cpu_int64.max().item())
        if minimum < 0 or maximum > torch.iinfo(torch.int32).max:
            raise ValueError(f"{name} contains a value outside nonnegative int32")
        result.append(cpu_int64.to(dtype=torch.int32).contiguous())
    return result[0], result[1], result[2]


def _split_teacher_cpu_sequences(
    teacher_ids: torch.Tensor,
    positions: torch.Tensor,
    sequence_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]:
    for name, tensor in {
        "teacher_ids": teacher_ids,
        "positions": positions,
        "sequence_ids": sequence_ids,
    }.items():
        if tensor.device.type != "cpu" or tensor.dtype != torch.int32 or tensor.ndim != 1:
            raise TypeError(f"{name} must be a one-dimensional CPU int32 tensor")
    boundaries = cu_seqlens.detach().to(device="cpu", dtype=torch.int64).tolist()
    if len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != teacher_ids.numel():
        raise ValueError("cu_seqlens must cover the complete teacher input")
    result: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for sequence_index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        if end < start:
            raise ValueError("cu_seqlens must be nondecreasing")
        if end == start:
            continue
        sequence_positions = positions[start:end]
        expected_positions = torch.arange(end - start, dtype=torch.int32)
        if not torch.equal(sequence_positions, expected_positions):
            raise ValueError(f"teacher sequence {sequence_index} positions are not local")
        if not torch.all(sequence_ids[start:end] == sequence_index).item():
            raise ValueError(f"teacher sequence ids do not match cu_seqlens at {sequence_index}")
        result.append(
            (
                teacher_ids[start:end].contiguous(),
                sequence_positions.contiguous(),
                torch.zeros(end - start, dtype=torch.int32),
            )
        )
    return tuple(result)


def _require_distinct_router_and_final_capture(
    layer30_router_input: torch.Tensor,
    layer30_final_output: torch.Tensor,
) -> None:
    if layer30_router_input.shape != layer30_final_output.shape:
        raise ValueError("teacher layer-30 router/final capture shapes differ")
    if torch.equal(layer30_router_input, layer30_final_output):
        raise RuntimeError(
            "teacher layer-30 router input and final output have the same tensor values; "
            "the llama.cpp tape-out points are not distinct"
        )


@torch.no_grad()
def collect_teacher_targets(
    teacher: Any,
    batch: StudentPhysicalBatch,
    *,
    chunk_size: int = DEFAULT_TEACHER_CHUNK_TOKENS,
) -> TeacherTargets:
    if batch.teacher_ids.device.type != "cuda":
        raise RuntimeError("teacher target collection requires a CUDA-resident batch")
    device = batch.teacher_ids.device
    teacher_ids_cpu, positions_cpu, sequence_ids_cpu = _prepare_teacher_cpu_inputs(
        batch.teacher_ids,
        batch.positions,
        batch.sequence_ids,
    )
    teacher_sequences = _split_teacher_cpu_sequences(
        teacher_ids_cpu,
        positions_cpu,
        sequence_ids_cpu,
        batch.cu_seqlens,
    )

    token_count = batch.teacher_ids.numel()
    router_values = {
        layer: torch.zeros(
            (token_count, 2_816),
            dtype=FP8_DTYPE,
            device=device,
        )
        for layer in ROUTER_TEACHER_LAYERS
    }
    router_scales = {
        layer: torch.ones((token_count, 1), dtype=torch.bfloat16, device=device)
        for layer in ROUTER_TEACHER_LAYERS
    }
    final_values = torch.zeros((token_count, 2_816), dtype=FP8_DTYPE, device=device)
    final_scales = torch.ones((token_count, 1), dtype=torch.bfloat16, device=device)
    expected_start = 0
    distinct_capture_verified = False
    for physical_sequence, (sequence_tokens, sequence_positions, local_sequence_ids) in enumerate(
        teacher_sequences
    ):
        sequence_global_start = expected_start
        if batch.physical_rows[physical_sequence] == -1:
            expected_start += sequence_tokens.numel()
            continue
        for start, end, buffers in teacher.distillation_chunks_for_packed_batch(
            sequence_tokens,
            sequence_positions,
            local_sequence_ids,
            hidden_layer_numbers=(FINAL_OUTPUT_TEACHER_LAYER,),
            router_input_layer_numbers=ROUTER_TEACHER_LAYERS,
            chunk_size=chunk_size,
        ):
            global_start = sequence_global_start + start
            global_end = sequence_global_start + end
            if global_start != expected_start or global_end <= global_start:
                raise RuntimeError(
                    "teacher chunk order is discontinuous: "
                    f"expected {expected_start}, got {global_start}:{global_end}"
                )
            if set(buffers.hidden_states) != {FINAL_OUTPUT_TEACHER_LAYER}:
                raise RuntimeError("teacher final-output chunk returned the wrong layer set")
            if set(buffers.router_inputs) != set(ROUTER_TEACHER_LAYERS):
                raise RuntimeError("teacher router-input chunk returned the wrong layer set")
            for layer in ROUTER_TEACHER_LAYERS:
                hidden = buffers.router_inputs[layer]
                if hidden.shape != (1, end - start, 2_816):
                    raise RuntimeError(
                        f"teacher router layer {layer} chunk has unexpected shape {tuple(hidden.shape)}"
                    )
                if hidden.dtype != torch.float32 or hidden.device != device:
                    raise TypeError("teacher router chunks must remain FP32 CUDA tensors")
                encoded = quantize_teacher_target_fp8(hidden.squeeze(0))
                router_values[layer][global_start:global_end].copy_(encoded.values)
                router_scales[layer][global_start:global_end].copy_(encoded.scales)
                del encoded
            final_hidden = buffers.hidden_states[FINAL_OUTPUT_TEACHER_LAYER]
            if final_hidden.shape != (1, end - start, 2_816):
                raise RuntimeError(
                    "teacher final-output chunk has unexpected shape "
                    f"{tuple(final_hidden.shape)}"
                )
            if final_hidden.dtype != torch.float32 or final_hidden.device != device:
                raise TypeError("teacher final-output chunks must remain FP32 CUDA tensors")
            if not distinct_capture_verified:
                _require_distinct_router_and_final_capture(
                    buffers.router_inputs[FINAL_OUTPUT_TEACHER_LAYER],
                    final_hidden,
                )
                distinct_capture_verified = True
            final_encoded = quantize_teacher_target_fp8(final_hidden.squeeze(0))
            final_values[global_start:global_end].copy_(final_encoded.values)
            final_scales[global_start:global_end].copy_(final_encoded.scales)
            del final_encoded
            expected_start = global_end
        if expected_start != sequence_global_start + sequence_tokens.numel():
            raise RuntimeError(
                f"teacher sequence {physical_sequence} returned an incomplete hidden stream"
            )
    if expected_start != batch.teacher_ids.numel():
        raise RuntimeError(
            f"teacher returned {expected_start} positions for {batch.teacher_ids.numel()} inputs"
        )
    if not distinct_capture_verified:
        raise RuntimeError("teacher collection never verified distinct router/final tape-out points")
    router_inputs = {
        layer: ScaledFP8Tensor(
            values=router_values[layer],
            scales=router_scales[layer],
        )
        for layer in ROUTER_TEACHER_LAYERS
    }
    return TeacherTargets(
        router_inputs=router_inputs,
        final_output=ScaledFP8Tensor(values=final_values, scales=final_scales),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_fa2() -> str:
    try:
        import flash_attn
    except ImportError as error:
        raise RuntimeError(
            "FlashAttention 2 is not installed in .venv; Project01 has no attention fallback"
        ) from error
    version = getattr(flash_attn, "__version__", "")
    if not version.startswith("2."):
        raise RuntimeError(f"Project01 requires FlashAttention 2.x, got {version!r}")
    return version


def _require_xformers_cutlass() -> str:
    try:
        import xformers
        from xformers.ops.fmha import cutlass
    except ImportError as error:
        raise RuntimeError(
            "xFormers 0.0.35 is not installed in .venv; Project01 has no full-attention fallback"
        ) from error
    version = getattr(xformers, "__version__", "")
    if version != "0.0.35":
        raise RuntimeError(f"Project01 requires xFormers 0.0.35, got {version!r}")
    if cutlass.FwOp.OPERATOR is None or cutlass.BwOp.OPERATOR is None:
        raise RuntimeError("Project01 requires xFormers CUTLASS forward/backward operators")
    return version


def preflight_report(config_path: Path) -> dict[str, Any]:
    config = load_student_config(config_path)
    resolved = validate_runtime_inputs(config)
    if not torch.cuda.is_available():
        raise RuntimeError("Project01 pre-training gates require CUDA")
    capability = torch.cuda.get_device_capability(0)
    if capability[0] < 8:
        raise RuntimeError(f"CUDA device lacks BF16 support: compute capability {capability}")
    fa2_version = _require_fa2()
    xformers_version = _require_xformers_cutlass()
    return {
        "schema_version": 1,
        "status": "preflight_passed",
        "profile": config.profile.name,
        "resolved_inputs": resolved,
        "config_sha256": _sha256_file(config_path),
        "teacher_gguf_sha256": _sha256_file(config.paths.teacher_gguf),
        "tokenizer_model_sha256": _sha256_file(config.paths.tokenizer_model),
        "structured_corpus_sha256": _sha256_file(config.paths.structured_corpus),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "compute_capability": list(capability),
        "flash_attn_version": fa2_version,
        "xformers_version": xformers_version,
    }


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"stale JSON temporary file exists: {temporary}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(dict(payload), indent=2, sort_keys=True) + "\n").encode()
    with temporary.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _load_training_data_contracts(
    config: Project01StudentConfig,
) -> tuple[spm.SentencePieceProcessor, str]:
    tokenizer_path = config.paths.tokenizer_model
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Gemma tokenizer is missing: {tokenizer_path}")
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    if tokenizer.vocab_size() != config.architecture.vocab_size:
        raise RuntimeError(
            f"Gemma tokenizer vocabulary must contain {config.architecture.vocab_size} entries"
        )
    reader = GGUFReader(config.paths.teacher_gguf, max_array_values=0)
    template_source = reader.metadata.get("tokenizer.chat_template")
    if not isinstance(template_source, str) or not template_source:
        raise RuntimeError("teacher GGUF tokenizer.chat_template metadata is missing")
    return tokenizer, template_source


def iter_static_short_batches(
    sequences: Iterable[LogicalSequence],
    *,
    phase: str,
    dummy_student_id: int,
    dummy_teacher_id: int,
) -> Iterator[StudentPhysicalBatch]:
    pending: list[LogicalSequence] = []
    pending_tokens = 0
    for sequence in sequences:
        length = len(sequence.student_ids)
        if length > 8_192:
            raise ValueError("short-distill received a trajectory longer than 8,192 tokens")
        if pending and (pending_tokens + length > 8_192 or len(pending) == 63):
            yield pack_static_student_bucket(
                pending,
                phase=phase,
                remaining_eligible_budget=sum(item.eligible_count for item in pending),
                dummy_student_id=dummy_student_id,
                dummy_teacher_id=dummy_teacher_id,
            )
            pending = []
            pending_tokens = 0
        pending.append(sequence)
        pending_tokens += length
    if pending:
        yield pack_static_student_bucket(
            pending,
            phase=phase,
            remaining_eligible_budget=sum(item.eligible_count for item in pending),
            dummy_student_id=dummy_student_id,
            dummy_teacher_id=dummy_teacher_id,
        )


def _formal_provenance(
    config_path: Path,
    gate_report_path: Path,
    config: Project01StudentConfig,
) -> dict[str, str]:
    return {
        "config_sha256": _sha256_file(config_path),
        "cuda_gate_sha256": _sha256_file(gate_report_path),
        "teacher_gguf_sha256": _sha256_file(config.paths.teacher_gguf),
        "tokenizer_model_sha256": _sha256_file(config.paths.tokenizer_model),
        "structured_corpus_sha256": _sha256_file(config.paths.structured_corpus),
        "reasoning_manifest_sha256": _sha256_file(config.paths.reasoning_corpus),
    }


def _save_stage_checkpoint(
    path: Path,
    *,
    student: Project01Student,
    optimizer: torch.optim.AdamW,
    config: Project01StudentConfig,
    provenance: dict[str, str],
    cursor: TrainingCursor,
    optimizer_steps: int,
    elapsed_seconds: float = 0.0,
    deferred_manifest_sha256: str | None = None,
    target_manifest_sha256: str | None = None,
) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable stage checkpoint: {path}")
    state = CheckpointState(
        model_state=dict(student.state_dict()),
        optimizer_state=optimizer.state_dict(),
        scheduler_state={
            "global_eligible_tokens": cursor.global_eligible_tokens,
            "optimizer_steps": optimizer_steps,
            "elapsed_seconds": float(elapsed_seconds),
        },
        cursor=cursor,
        profile_name=config.profile.name,
        provenance=provenance,
        software_versions={
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": str(torch.version.cuda),
        },
        deferred_manifest_sha256=deferred_manifest_sha256,
        target_manifest_sha256=target_manifest_sha256,
        pending_gradient_positions=0,
    )
    save_checkpoint_atomic(path, state)


def _save_short_rolling_checkpoint(
    path: Path,
    *,
    student: Project01Student,
    optimizer: torch.optim.AdamW,
    config: Project01StudentConfig,
    provenance: dict[str, str],
    cursor: TrainingCursor,
    optimizer_steps: int,
    elapsed_seconds: float,
) -> None:
    state = CheckpointState(
        model_state=dict(student.state_dict()),
        optimizer_state=optimizer.state_dict(),
        scheduler_state={
            "global_eligible_tokens": cursor.global_eligible_tokens,
            "optimizer_steps": optimizer_steps,
            "elapsed_seconds": float(elapsed_seconds),
        },
        cursor=cursor,
        profile_name=config.profile.name,
        provenance=provenance,
        software_versions={
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": str(torch.version.cuda),
        },
        pending_gradient_positions=0,
    )
    save_short_rolling_checkpoint_atomic(path, state)


def _write_optimizer_metric(
    jsonl_writer: JsonlMetricWriter,
    tensorboard_writer: TensorBoardMetricWriter,
    *,
    objective: str,
    step_number: int,
    phase: str,
    step: GradientStepResult,
    global_eligible_tokens: int,
    loss: HiddenAlignmentOutput,
    phase_eligible_tokens: int,
    started: float,
) -> None:
    elapsed = time.monotonic() - started
    metrics = {
        "step": step_number,
        "phase": phase,
        "objective": objective,
        "global_eligible_tokens": global_eligible_tokens,
        "phase_eligible_tokens": phase_eligible_tokens,
        "physical_tokens": step.valid_positions,
        "total_loss": float(loss.total.detach().item()),
        "hidden_mse": float(loss.mse.detach().item()),
        "hidden_cosine_loss": float(loss.cosine_loss.detach().item()),
        "hidden_cosine_similarity": float(1.0 - loss.cosine_loss.detach().item()),
        "router_mse": float(loss.router_mse.detach().item()),
        "router_cosine_loss": float(loss.router_cosine_loss.detach().item()),
        "router_cosine_similarity": float(1.0 - loss.router_cosine_loss.detach().item()),
        "final_output_mse": float(loss.final_mse.detach().item()),
        "final_output_cosine_loss": float(loss.final_cosine_loss.detach().item()),
        "final_output_cosine_similarity": float(1.0 - loss.final_cosine_loss.detach().item()),
        "learning_rate": step.learning_rate,
        "gradient_norm": step.gradient_norm,
        "tokens_per_second": global_eligible_tokens / max(elapsed, 1e-9),
        "elapsed_seconds": elapsed,
        "gpu_memory_allocated_mib": torch.cuda.memory_allocated() / 2**20,
        "gpu_memory_reserved_mib": torch.cuda.memory_reserved() / 2**20,
    }
    metrics.update(
        {
            f"router_teacher_layer_{layer}_mse": float(layer_loss.detach().item())
            for layer, layer_loss in zip(ROUTER_TEACHER_LAYERS, loss.per_router_mse)
        }
    )
    metrics.update(
        {
            f"router_teacher_layer_{layer}_cosine_similarity": float(
                1.0 - layer_loss.detach().item()
            )
            for layer, layer_loss in zip(
                ROUTER_TEACHER_LAYERS,
                loss.per_router_cosine_loss,
            )
        }
    )
    jsonl_writer.write(metrics)
    tensorboard_writer.write(metrics)


def _train_short_batch(
    *,
    batch: StudentPhysicalBatch,
    teacher: Any,
    student: Project01Student,
    compiled: CompiledStudentBuckets,
    accumulator: TokenWeightedGradientAccumulator,
) -> tuple[HiddenAlignmentOutput, GradientStepResult | None]:
    cuda_batch = batch.to("cuda:0")
    targets = collect_teacher_targets(
        teacher,
        cuda_batch,
    )
    output = compiled(cuda_batch)
    if output.logits is not None:
        raise RuntimeError("compiled student unexpectedly materialized full logits")
    loss = chunked_project01_alignment(
        targets.router_inputs,
        output.router_inputs,
        targets.final_output,
        output.final_output,
        cuda_batch.valid_loss_mask,
        chunk_size=2_048,
        checkpoint_chunks=True,
    )
    step = accumulator.backward(
        loss.total,
        valid_positions=batch.valid_positions,
        eligible_positions=batch.eligible_positions,
    )
    return loss, step


def run_short_distill_stage(
    config_path: Path,
    gate_report_path: Path,
    output_dir: Path,
    resume_checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    config_path = Path(config_path)
    gate_report_path = Path(gate_report_path)
    output_dir = Path(output_dir)
    config = load_student_config(config_path)
    require_unified_phase1_profile(config)
    _load_passing_gate(gate_report_path, config_path, require_h100=False)
    validate_phase1_runtime_inputs(config)
    tokenizer, chat_template_source = _load_training_data_contracts(config)
    checkpoints = output_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    periodic_metrics_path = output_dir / "periodic_eval_metrics.jsonl"
    resume_checkpoint_path = (
        None if resume_checkpoint_path is None else Path(resume_checkpoint_path)
    )
    if resume_checkpoint_path is None and (
        metrics_path.exists() or periodic_metrics_path.exists()
    ):
        raise FileExistsError("short-distill artifacts already exist")
    if resume_checkpoint_path is not None and not metrics_path.is_file():
        raise FileNotFoundError("short-distill resume requires the existing metrics.jsonl")

    dummy_student_id = int(tokenizer.bos_id())
    dummy_teacher_id = dummy_student_id
    provenance = _formal_provenance(config_path, gate_report_path, config)
    frozen_embedding = load_frozen_teacher_embedding(
        config.paths.teacher_gguf,
        config.architecture,
        device="cuda:0",
    )
    frozen_final_norm_weight = load_frozen_teacher_final_norm(
        config.paths.teacher_gguf,
        config.architecture,
        device="cuda:0",
    )
    student = build_student(
        config.architecture,
        frozen_embedding=frozen_embedding,
        frozen_final_norm_weight=frozen_final_norm_weight,
        device="cuda:0",
    )
    optimizer = build_optimizer(student, config.optimizer)
    scheduler = TokenCosineScheduler(
        config.profile.total_tokens,
        config.schedule.warmup_fraction,
        config.optimizer.peak_lr,
        config.schedule.final_lr_fraction,
    )
    if resume_checkpoint_path is None:
        optimizer_steps = 0
        elapsed_before_resume = 0.0
        structured_phase_tokens = 0
        structured_physical_row = -1
        last_checkpoint_tokens = 0
        remaining_structured_tokens = None
        last_eval_tokens = 0
        resume_boundary_metric: dict[str, Any] | None = None
        tensorboard_purge_step: int | None = None
    else:
        resume = load_short_resume_checkpoint(
            resume_checkpoint_path,
            expected_provenance=provenance,
            expected_profile_name=config.profile.name,
            structured_token_budget=None,
        )
        student.load_state_dict(resume.state.model_state, strict=True)
        optimizer.load_state_dict(resume.state.optimizer_state)
        assert_bf16_optimizer_moments(optimizer)
        optimizer_steps = resume.optimizer_steps
        elapsed_before_resume = resume.elapsed_seconds
        structured_phase_tokens = resume.state.cursor.phase_eligible_tokens
        structured_physical_row = resume.state.cursor.structured_physical_row
        last_checkpoint_tokens = resume.last_checkpoint_tokens
        remaining_structured_tokens = resume.remaining_structured_tokens
        resume_boundary_metric = reconcile_short_resume_metrics(
            metrics_path,
            checkpoint_global_tokens=structured_phase_tokens,
            checkpoint_optimizer_steps=optimizer_steps,
        )
        last_eval_tokens = reconcile_periodic_eval_metrics(
            periodic_metrics_path,
            checkpoint_global_tokens=structured_phase_tokens,
        )
        tensorboard_purge_step = short_resume_tensorboard_purge_step(
            structured_phase_tokens,
            last_eval_tokens,
            config.profile.rolling_checkpoint_tokens,
        )
    compiled = compile_student_buckets_strict(student)
    accumulator = TokenWeightedGradientAccumulator(
        parameters=tuple(
            parameter for parameter in student.parameters() if parameter.requires_grad
        ),
        optimizer=optimizer,
        scheduler=scheduler,
        grad_clip_norm=config.optimizer.grad_clip_norm,
        global_eligible_tokens=structured_phase_tokens,
    )
    structured_stream = StructuredChatTrainingStream(
        config.paths.structured_corpus,
        tokenizer,
        chat_template_source,
        required_eligible_positions=remaining_structured_tokens,
        start_after_physical_row=structured_physical_row,
        stop_at_eof=True,
    )
    started = time.monotonic() - elapsed_before_resume
    last_loss: HiddenAlignmentOutput | None = None
    rolling_path = checkpoints / "short-rolling.pt"
    stop_controller = ShortStageStopController()
    interrupted_result: dict[str, Any] | None = None
    completion_reason: str | None = None

    def signal_handler(signum: int, _frame: Any) -> None:
        stop_controller.request(signum)

    previous_handlers = {
        signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)
    }
    for signum in previous_handlers:
        signal.signal(signum, signal_handler)

    def write_step_metric(
        metric_writer: JsonlMetricWriter,
        tensorboard_writer: TensorBoardMetricWriter,
        step: GradientStepResult,
    ) -> None:
        nonlocal optimizer_steps
        if last_loss is None:
            raise RuntimeError("short optimizer step lacks a hidden-alignment loss")
        optimizer_steps += 1
        assert_bf16_optimizer_moments(optimizer)
        _write_optimizer_metric(
            metric_writer,
            tensorboard_writer,
            objective=config.hidden_objective,
            step_number=optimizer_steps,
            phase="short_structured",
            step=step,
            global_eligible_tokens=accumulator.global_eligible_tokens,
            loss=last_loss,
            phase_eligible_tokens=structured_phase_tokens,
            started=started,
        )

    def save_rolling() -> None:
        nonlocal last_checkpoint_tokens
        if accumulator.pending_valid_positions != 0:
            raise RuntimeError("short rolling checkpoint cannot contain pending gradients")
        if accumulator.global_eligible_tokens != structured_phase_tokens:
            raise RuntimeError("short rolling checkpoint token counters differ")
        _save_short_rolling_checkpoint(
            rolling_path,
            student=student,
            optimizer=optimizer,
            config=config,
            provenance=provenance,
            cursor=TrainingCursor(
                phase="short_structured",
                global_eligible_tokens=accumulator.global_eligible_tokens,
                phase_eligible_tokens=structured_phase_tokens,
                structured_physical_row=structured_physical_row,
                reasoning_physical_row=-1,
            ),
            optimizer_steps=optimizer_steps,
            elapsed_seconds=time.monotonic() - started,
        )
        last_checkpoint_tokens = accumulator.global_eligible_tokens

    try:
        with LlamaCppGemma4Teacher(
            config.paths.teacher_gguf,
            n_ctx=8_192,
            n_batch=4_096,
            n_ubatch=512,
            n_seq_max=1,
        ) as teacher, JsonlMetricWriter(
            metrics_path,
            resume=resume_checkpoint_path is not None,
        ) as metric_writer, TensorBoardMetricWriter(
            output_dir / "tensorboard",
            purge_step=tensorboard_purge_step,
        ) as tensorboard_writer, PeriodicEvalJsonlWriter(
            periodic_metrics_path,
            resume=resume_checkpoint_path is not None,
        ) as periodic_writer:
            def run_periodic_eval(*, save_checkpoint: bool) -> None:
                nonlocal last_eval_tokens
                report = publish_periodic_training_evaluation(
                    save_checkpoint=save_rolling if save_checkpoint else None,
                    evaluation_allowed_after_checkpoint=(
                        (lambda: not stop_controller.stop_requested)
                        if save_checkpoint
                        else None
                    ),
                    evaluate=lambda: run_periodic_training_evaluation(
                        teacher,
                        student,
                        tokenizer,
                        chat_template_source,
                        frozen_embedding,
                        accumulator.global_eligible_tokens,
                    ),
                    write_tensorboard=tensorboard_writer.write_periodic_eval,
                    write_history=periodic_writer.write,
                )
                if report is None:
                    return
                last_eval_tokens = int(report["global_eligible_tokens"])

            resume_eval_missing = periodic_milestone_due(
                accumulator.global_eligible_tokens,
                last_eval_tokens,
                config.profile.rolling_checkpoint_tokens,
            )
            if resume_eval_missing:
                if resume_boundary_metric is None:
                    raise RuntimeError(
                        "missing resume boundary metric for TensorBoard replay"
                    )
                tensorboard_writer.write(resume_boundary_metric)
                run_periodic_eval(save_checkpoint=False)
            for batch in iter_static_short_batches(
                structured_stream,
                phase="short_structured",
                dummy_student_id=dummy_student_id,
                dummy_teacher_id=dummy_teacher_id,
            ):
                last_loss, step = _train_short_batch(
                    batch=batch,
                    teacher=teacher,
                    student=student,
                    compiled=compiled,
                    accumulator=accumulator,
                )
                structured_phase_tokens += batch.eligible_positions
                structured_physical_row = max(row for row in batch.physical_rows if row >= 0)
                if step is not None:
                    write_step_metric(metric_writer, tensorboard_writer, step)
                    if short_periodic_eval_due_after_step(
                        stop_requested=stop_controller.stop_requested,
                        phase_eligible_tokens=structured_phase_tokens,
                        global_eligible_tokens=accumulator.global_eligible_tokens,
                        last_checkpoint_tokens=last_checkpoint_tokens,
                        last_eval_tokens=last_eval_tokens,
                        interval_tokens=config.profile.rolling_checkpoint_tokens,
                    ):
                        run_periodic_eval(save_checkpoint=True)
                if stop_controller.stop_requested:
                    partial = accumulator.force_partial_step()
                    if partial is not None:
                        write_step_metric(metric_writer, tensorboard_writer, partial)
                    if last_checkpoint_tokens != accumulator.global_eligible_tokens:
                        save_rolling()
                    interrupted_result = {
                        "schema_version": 1,
                        "status": "interrupted",
                        "stage": "short-distill",
                        "signal": stop_controller.signal_number,
                        "global_eligible_tokens": accumulator.global_eligible_tokens,
                        "structured_eligible_tokens": structured_phase_tokens,
                        "optimizer_steps": optimizer_steps,
                        "checkpoint": str(rolling_path),
                    }
                    _atomic_json(
                        output_dir / "short_distill_interrupted_report.json",
                        interrupted_result,
                    )
                    break
            if interrupted_result is None:
                partial = accumulator.force_partial_step()
                if partial is not None:
                    write_step_metric(metric_writer, tensorboard_writer, partial)
                completion_reason = resolve_short_completion(
                    phase_eligible_tokens=structured_phase_tokens,
                    global_eligible_tokens=accumulator.global_eligible_tokens,
                    source_exhausted=structured_stream.source_exhausted,
                )
                if last_eval_tokens != accumulator.global_eligible_tokens:
                    run_periodic_eval(save_checkpoint=False)
    finally:
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)

    if interrupted_result is not None:
        return interrupted_result
    if completion_reason is None:
        raise RuntimeError("short-distill completion reason was not recorded")

    _save_stage_checkpoint(
        checkpoints / "short-complete.pt",
        student=student,
        optimizer=optimizer,
        config=config,
        provenance=provenance,
        cursor=TrainingCursor(
            phase="short_complete",
            global_eligible_tokens=accumulator.global_eligible_tokens,
            phase_eligible_tokens=structured_phase_tokens,
            structured_physical_row=structured_physical_row,
            reasoning_physical_row=-1,
        ),
        optimizer_steps=optimizer_steps,
        elapsed_seconds=time.monotonic() - started,
    )
    result = {
        "schema_version": 1,
        "status": "complete",
        "stage": "short-distill",
        "completion_reason": completion_reason,
        "global_eligible_tokens": accumulator.global_eligible_tokens,
        "structured_eligible_tokens": structured_phase_tokens,
        "optimizer_steps": optimizer_steps,
    }
    _atomic_json(output_dir / "short_distill_report.json", result)
    return result


@dataclasses.dataclass(frozen=True)
class _PendingTargetWrite:
    path: Path
    future: concurrent.futures.Future


class _OrderedTargetWriterPipeline:
    def __init__(
        self,
        *,
        writer_workers: int,
        max_inflight_targets: int,
        write_temporary=write_teacher_target_shard_temporary,
        publish_temporary=publish_teacher_target_shard_temporary,
        publish_manifest,
    ) -> None:
        if type(writer_workers) is not int or writer_workers <= 0:
            raise ValueError("writer_workers must be a positive integer")
        if type(max_inflight_targets) is not int or max_inflight_targets <= 0:
            raise ValueError("max_inflight_targets must be a positive integer")
        if writer_workers > max_inflight_targets:
            raise ValueError("writer workers exceed the in-flight target bound")
        self._max_inflight_targets = max_inflight_targets
        self._write_temporary = write_temporary
        self._publish_temporary = publish_temporary
        self._publish_manifest = publish_manifest
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=writer_workers)
        self._pending: deque[_PendingTargetWrite] = deque()
        self._condition = threading.Condition()
        self._fatal_error: BaseException | None = None
        self._closed = False
        self.maximum_inflight_targets = 0
        self.pause_count = 0
        self.pause_seconds = 0.0

    def _future_done(self, future: concurrent.futures.Future) -> None:
        error: BaseException | None = None
        if not future.cancelled():
            try:
                error = future.exception()
            except BaseException as caught:
                error = caught
        with self._condition:
            if error is not None and self._fatal_error is None:
                self._fatal_error = error
            self._condition.notify_all()

    def _raise_fatal(self) -> None:
        if self._fatal_error is not None:
            raise self._fatal_error

    def _publish_oldest(self) -> None:
        if not self._pending:
            raise RuntimeError("writer pipeline has no target to publish")
        pending = self._pending[0]
        with self._condition:
            while not pending.future.done() and self._fatal_error is None:
                self._condition.wait()
            self._raise_fatal()
        metadata = pending.future.result()
        if not isinstance(metadata, TeacherTargetShardMetadata):
            raise TypeError("writer worker returned invalid target metadata")
        self._publish_temporary(pending.path, metadata)
        self._publish_manifest(metadata)
        self._pending.popleft()

    def wait_for_capacity(self) -> None:
        if self._closed:
            raise RuntimeError("writer pipeline is closed")
        self._raise_fatal()
        if len(self._pending) < self._max_inflight_targets:
            return
        started = time.monotonic()
        self.pause_count += 1
        self._publish_oldest()
        self.pause_seconds += time.monotonic() - started
        self._raise_fatal()

    def submit(self, path: Path, record: Any) -> None:
        if self._closed:
            raise RuntimeError("writer pipeline is closed")
        self._raise_fatal()
        if len(self._pending) >= self._max_inflight_targets:
            raise RuntimeError("writer pipeline submit exceeded the in-flight target bound")
        future = self._executor.submit(self._write_temporary, Path(path), record)
        future.add_done_callback(self._future_done)
        self._pending.append(_PendingTargetWrite(Path(path), future))
        self.maximum_inflight_targets = max(
            self.maximum_inflight_targets,
            len(self._pending),
        )

    def drain(self) -> None:
        while self._pending:
            self._publish_oldest()
        self._raise_fatal()

    def close(self) -> None:
        if self._closed:
            raise RuntimeError("writer pipeline is already closed")
        if self._pending:
            raise RuntimeError("writer pipeline cannot close with unpublished targets")
        self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=True)

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        for pending in self._pending:
            pending.future.cancel()
        self._executor.shutdown(wait=True, cancel_futures=True)


def run_materialize_long_stage(
    config_path: Path,
    gate_report_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    config_path = Path(config_path)
    gate_report_path = Path(gate_report_path)
    output_dir = Path(output_dir)
    config = load_student_config(config_path)
    _load_passing_gate(gate_report_path, config_path, require_h100=True)
    validate_runtime_inputs(config)
    _tokenizer, _chat_template = _load_training_data_contracts(config)
    provenance = _formal_provenance(config_path, gate_report_path, config)
    deferred_path = output_dir / "deferred_long.json"
    if not deferred_path.exists():
        remaining_to_index = config.profile.reasoning_tokens
        deferred_rows = []
        for sequence in ReasoningTrainingStream(
            config.paths.reasoning_corpus,
            required_eligible_positions=config.profile.reasoning_tokens,
            loader_workers=config.pipeline.phase2_input_workers,
        ):
            routed, taken = apply_sequence_budget(
                sequence,
                remaining_eligible_budget=remaining_to_index,
            )
            if taken <= 0:
                break
            deferred_rows.append(deferred_long_row_from_sequence(routed))
            remaining_to_index -= taken
            if remaining_to_index == 0:
                break
        if remaining_to_index != 0:
            raise RuntimeError(
                f"reasoning replay ended with {remaining_to_index} positions missing"
            )
        write_deferred_manifest_atomic(
            deferred_path,
            DeferredLongManifest(
                status="complete",
                profile_name=config.profile.name,
                config_sha256=provenance["config_sha256"],
                source_sha256=provenance["reasoning_manifest_sha256"],
                rows=tuple(deferred_rows),
            ),
        )
    deferred = load_deferred_manifest_strict(
        deferred_path,
        expected_profile_name=config.profile.name,
        expected_config_sha256=provenance["config_sha256"],
        expected_source_sha256=provenance["reasoning_manifest_sha256"],
        require_complete=True,
    )
    deferred_sha256 = _sha256_file(deferred_path)
    target_dir = output_dir / "long_targets"
    manifest_path = target_dir / "manifest.json"
    published = []
    if target_dir.exists():
        if not manifest_path.is_file():
            raise FileNotFoundError("existing long-target directory lacks its manifest")
        existing = load_teacher_target_manifest_strict(
            manifest_path,
            target_dir=target_dir,
            expected_profile_name=config.profile.name,
            expected_deferred_manifest_sha256=deferred_sha256,
            verification_workers=config.pipeline.phase2_writer_workers,
        )
        published = list(existing.shards)
        if existing.status == "complete":
            if len(published) != len(deferred.rows):
                raise RuntimeError("complete target manifest row count differs from deferred rows")
            return {
                "schema_version": 1,
                "status": "complete",
                "stage": "materialize-long",
                "published_shards": len(published),
                "resumed_complete": True,
            }
    else:
        target_dir.mkdir(parents=True, exist_ok=False)

    reasoning_stream = ReasoningTrainingStream(
        config.paths.reasoning_corpus,
        required_eligible_positions=config.profile.reasoning_tokens,
        loader_workers=config.pipeline.phase2_input_workers,
    )
    deferred_index = 0
    remaining = config.profile.reasoning_tokens

    def publish_manifest_prefix(metadata: TeacherTargetShardMetadata) -> None:
        expected = deferred.rows[len(published)]
        if metadata.physical_row_index != expected.physical_row_index:
            raise RuntimeError("writer metadata differs from the next deferred row")
        published.append(metadata)
        write_teacher_target_manifest_atomic(
            manifest_path,
            TeacherTargetManifest(
                status="in_progress",
                profile_name=config.profile.name,
                deferred_manifest_sha256=deferred_sha256,
                shards=tuple(published),
            ),
        )

    writer_pipeline = _OrderedTargetWriterPipeline(
        writer_workers=config.pipeline.phase2_writer_workers,
        max_inflight_targets=config.pipeline.phase2_max_inflight_targets,
        publish_manifest=publish_manifest_prefix,
    )
    try:
        with LlamaCppGemma4Teacher(
            config.paths.teacher_gguf,
            n_ctx=131_072,
            n_batch=4_096,
            n_ubatch=512,
            n_seq_max=1,
        ) as teacher:
            for sequence in reasoning_stream:
                routed, taken = apply_sequence_budget(
                    sequence,
                    remaining_eligible_budget=remaining,
                )
                if taken <= 0:
                    break
                remaining -= taken
                if deferred_index >= len(deferred.rows):
                    if remaining == 0:
                        break
                    continue
                expected_row = deferred.rows[deferred_index]
                if routed.physical_row is None:
                    raise RuntimeError("reasoning replay row lacks its physical index")
                if routed.physical_row < expected_row.physical_row_index:
                    if remaining == 0:
                        break
                    continue
                if routed.physical_row > expected_row.physical_row_index:
                    raise RuntimeError(
                        f"deferred physical row {expected_row.physical_row_index} disappeared from replay"
                    )
                actual_row = deferred_long_row_from_sequence(routed)
                if actual_row != expected_row:
                    raise RuntimeError(
                        f"deferred row/hash contract drift at physical row {routed.physical_row}"
                    )
                if deferred_index < len(published):
                    if published[deferred_index].physical_row_index != routed.physical_row:
                        raise RuntimeError("published long targets no longer match deferred row order")
                    deferred_index += 1
                    if remaining == 0:
                        break
                    continue

                writer_pipeline.wait_for_capacity()
                batch = pack_student_batch(
                    [routed],
                    phase="reasoning",
                    max_tokens=131_072,
                    remaining_eligible_budget=routed.eligible_count,
                )
                cuda_batch = batch.to("cuda:0")
                targets = collect_teacher_targets(
                    teacher,
                    cuda_batch,
                )
                cuda_record = LongTeacherTargetRecord(
                    physical_row_index=routed.physical_row,
                    token_ids=cuda_batch.student_ids.to(torch.int32),
                    valid_loss_mask=cuda_batch.valid_loss_mask,
                    eligible_mask=cuda_batch.eligible_mask,
                    router_inputs=targets.router_inputs,
                    final_output=targets.final_output,
                )
                cpu_record = offload_teacher_target_record_to_cpu(cuda_record)
                del cuda_record, targets, cuda_batch, batch
                torch.cuda.empty_cache()
                writer_pipeline.submit(
                    target_dir / f"row-{routed.physical_row:09d}.parquet",
                    cpu_record,
                )
                del cpu_record
                deferred_index += 1
                if remaining == 0:
                    break
        writer_pipeline.drain()
        writer_pipeline.close()
    except BaseException:
        writer_pipeline.abort()
        raise
    if deferred_index != len(deferred.rows):
        raise RuntimeError(
            f"materialized {deferred_index} deferred rows, expected {len(deferred.rows)}"
        )
    if remaining != 0:
        raise RuntimeError(f"reasoning replay ended with {remaining} eligible positions missing")
    complete = TeacherTargetManifest(
        status="complete",
        profile_name=config.profile.name,
        deferred_manifest_sha256=deferred_sha256,
        shards=tuple(published),
    )
    write_teacher_target_manifest_atomic(manifest_path, complete)
    result = {
        "schema_version": 1,
        "status": "complete",
        "stage": "materialize-long",
        "published_shards": len(published),
        "eligible_tokens": sum(shard.eligible_count for shard in published),
        "input_workers": config.pipeline.phase2_input_workers,
        "writer_workers": config.pipeline.phase2_writer_workers,
        "maximum_inflight_targets": writer_pipeline.maximum_inflight_targets,
        "teacher_pause_count": writer_pipeline.pause_count,
        "teacher_pause_seconds": writer_pipeline.pause_seconds,
    }
    _atomic_json(output_dir / "materialize_long_report.json", result)
    return result


def run_long_distill_stage(
    config_path: Path,
    gate_report_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    config_path = Path(config_path)
    gate_report_path = Path(gate_report_path)
    output_dir = Path(output_dir)
    config = load_student_config(config_path)
    _load_passing_gate(gate_report_path, config_path, require_h100=True)
    validate_runtime_inputs(config)
    tokenizer, _chat_template = _load_training_data_contracts(config)
    provenance = _formal_provenance(config_path, gate_report_path, config)
    deferred_path = output_dir / "deferred_long.json"
    deferred_sha256 = _sha256_file(deferred_path)
    deferred = load_deferred_manifest_strict(
        deferred_path,
        expected_profile_name=config.profile.name,
        expected_config_sha256=provenance["config_sha256"],
        expected_source_sha256=provenance["reasoning_manifest_sha256"],
        require_complete=True,
    )
    target_dir = output_dir / "long_targets"
    target_manifest_path = target_dir / "manifest.json"
    targets = load_teacher_target_manifest_strict(
        target_manifest_path,
        target_dir=target_dir,
        expected_profile_name=config.profile.name,
        expected_deferred_manifest_sha256=deferred_sha256,
        require_complete=True,
        verification_workers=config.pipeline.phase3_verification_workers,
    )
    if tuple(row.physical_row_index for row in deferred.rows) != tuple(
        shard.physical_row_index for shard in targets.shards
    ):
        raise RuntimeError("long-target manifest rows differ from deferred manifest rows")
    target_manifest_sha256 = _sha256_file(target_manifest_path)
    checkpoint_path = output_dir / "checkpoints" / "short-complete.pt"
    state = load_checkpoint_strict(checkpoint_path, provenance)
    if state.cursor.phase != "short_complete":
        raise RuntimeError("long-distill requires a short_complete checkpoint")
    frozen_embedding = load_frozen_teacher_embedding(
        config.paths.teacher_gguf,
        config.architecture,
        device="cuda:0",
    )
    frozen_final_norm_weight = load_frozen_teacher_final_norm(
        config.paths.teacher_gguf,
        config.architecture,
        device="cuda:0",
    )
    student = build_student(
        config.architecture,
        frozen_embedding=frozen_embedding,
        frozen_final_norm_weight=frozen_final_norm_weight,
        device="cuda:0",
    )
    student.load_state_dict(state.model_state, strict=True)
    compiled = compile_student_buckets_strict(student)
    optimizer = build_optimizer(student, config.optimizer)
    optimizer.load_state_dict(state.optimizer_state)
    assert_bf16_optimizer_moments(optimizer)
    scheduler = TokenCosineScheduler(
        config.profile.total_tokens,
        config.schedule.warmup_fraction,
        config.optimizer.peak_lr,
        config.schedule.final_lr_fraction,
    )
    accumulator = TokenWeightedGradientAccumulator(
        parameters=tuple(
            parameter for parameter in student.parameters() if parameter.requires_grad
        ),
        optimizer=optimizer,
        scheduler=scheduler,
        grad_clip_norm=config.optimizer.grad_clip_norm,
        global_eligible_tokens=state.cursor.global_eligible_tokens,
    )
    optimizer_steps = int(state.scheduler_state.get("optimizer_steps", 0))
    phase_eligible_tokens = 0
    dummy_student_id = int(tokenizer.bos_id())
    dummy_teacher_id = dummy_student_id
    metrics_path = output_dir / "metrics.jsonl"
    started = time.monotonic()
    last_loss: HiddenAlignmentOutput | None = None
    last_physical_row = state.cursor.reasoning_physical_row
    prefetch_stats = TeacherTargetPrefetchStats()
    with JsonlMetricWriter(metrics_path, resume=True) as metric_writer, TensorBoardMetricWriter(
        output_dir / "tensorboard"
    ) as tensorboard_writer:
        records = iter_teacher_target_shards_prefetched(
            targets,
            target_dir=target_dir,
            reader_workers=config.pipeline.phase3_reader_workers,
            max_prefetched_records=config.pipeline.phase3_max_prefetched_records,
            stats=prefetch_stats,
        )
        for record in records:
            sequence = LogicalSequence(
                student_ids=tuple(int(value) for value in record.token_ids.tolist()),
                teacher_ids=tuple(int(value) for value in record.token_ids.tolist()),
                eligible_mask=tuple(bool(value) for value in record.eligible_mask.tolist()),
                valid_loss_mask=tuple(bool(value) for value in record.valid_loss_mask.tolist()),
                physical_row=record.physical_row_index,
            )
            real_tokens = record.token_count
            batch = pack_static_student_bucket(
                [sequence],
                phase="reasoning",
                remaining_eligible_budget=record.eligible_count,
                dummy_student_id=dummy_student_id,
                dummy_teacher_id=dummy_teacher_id,
            )
            cuda_batch = batch.to("cuda:0")
            output = compiled(cuda_batch)
            if output.logits is not None:
                raise RuntimeError("compiled long student unexpectedly materialized full logits")
            student_router_inputs = {
                block: hidden[:real_tokens]
                for block, hidden in output.router_inputs.items()
            }
            last_loss = chunked_project01_alignment(
                dict(record.router_inputs),
                student_router_inputs,
                record.final_output,
                output.final_output[:real_tokens],
                record.valid_loss_mask,
                chunk_size=2_048,
                checkpoint_chunks=True,
            )
            valid_positions = int(record.valid_loss_mask.sum().item())
            step = accumulator.backward(
                last_loss.total,
                valid_positions=valid_positions,
                eligible_positions=record.eligible_count,
            )
            phase_eligible_tokens += record.eligible_count
            last_physical_row = record.physical_row_index
            if step is not None:
                optimizer_steps += 1
                assert_bf16_optimizer_moments(optimizer)
                _write_optimizer_metric(
                    metric_writer,
                    tensorboard_writer,
                    objective=config.hidden_objective,
                    step_number=optimizer_steps,
                    phase="long_reasoning",
                    step=step,
                    global_eligible_tokens=accumulator.global_eligible_tokens,
                    loss=last_loss,
                    phase_eligible_tokens=phase_eligible_tokens,
                    started=started,
                )
            del output, cuda_batch, batch, sequence, student_router_inputs, record
            torch.cuda.empty_cache()
        partial = accumulator.force_partial_step()
        if partial is not None:
            if last_loss is None:
                raise RuntimeError("long partial step lacks a loss")
            optimizer_steps += 1
            assert_bf16_optimizer_moments(optimizer)
            _write_optimizer_metric(
                metric_writer,
                tensorboard_writer,
                objective=config.hidden_objective,
                step_number=optimizer_steps,
                phase="long_reasoning",
                step=partial,
                global_eligible_tokens=accumulator.global_eligible_tokens,
                loss=last_loss,
                phase_eligible_tokens=phase_eligible_tokens,
                started=started,
            )
    if accumulator.global_eligible_tokens != config.profile.total_tokens:
        raise RuntimeError(
            f"long-distill ended at {accumulator.global_eligible_tokens} eligible tokens, "
            f"expected {config.profile.total_tokens}"
        )
    _save_stage_checkpoint(
        output_dir / "checkpoints" / "long-complete.pt",
        student=student,
        optimizer=optimizer,
        config=config,
        provenance=provenance,
        cursor=TrainingCursor(
            phase="long_complete",
            global_eligible_tokens=accumulator.global_eligible_tokens,
            phase_eligible_tokens=phase_eligible_tokens,
            structured_physical_row=state.cursor.structured_physical_row,
            reasoning_physical_row=last_physical_row,
        ),
        optimizer_steps=optimizer_steps,
        deferred_manifest_sha256=deferred_sha256,
        target_manifest_sha256=target_manifest_sha256,
    )
    result = {
        "schema_version": 1,
        "status": "complete",
        "stage": "long-distill",
        "global_eligible_tokens": accumulator.global_eligible_tokens,
        "optimizer_steps": optimizer_steps,
        "elapsed_seconds": time.monotonic() - started,
        "verification_workers": config.pipeline.phase3_verification_workers,
        "reader_workers": config.pipeline.phase3_reader_workers,
        "maximum_prefetched_records": prefetch_stats.maximum_inflight_records,
    }
    _atomic_json(output_dir / "final_report.json", result)
    return result


def _validate_compile_gate_metrics(
    *,
    eager_repeat_error: float,
    layer_cosines: Mapping[int, float],
    compiled_values_finite: bool,
    compiled_gradients_finite: bool,
) -> None:
    if eager_repeat_error != 0.0:
        raise RuntimeError(f"repeated eager forward is not deterministic: {eager_repeat_error}")
    first_layer_cosine = layer_cosines.get(1)
    if first_layer_cosine is None:
        raise RuntimeError("compile gate did not return the first student layer")
    if first_layer_cosine < 0.999:
        raise RuntimeError(f"eager/compiled first-layer cosine is too low: {first_layer_cosine}")
    if not compiled_values_finite:
        raise FloatingPointError("compiled student output or loss contains NaN or Inf")
    if not compiled_gradients_finite:
        raise FloatingPointError("compiled student gradient contains NaN or Inf")


def run_cuda_integration_gates(
    config_path: Path,
    report_path: Path,
    *,
    include_h100: bool = False,
) -> dict[str, Any]:
    """Run Phase-1 CUDA gates, plus deferred 128K gates only when explicit."""
    base = preflight_report(config_path)
    report: dict[str, Any] = {**base, "status": "running"}
    project_root = Path(__file__).resolve().parent
    python = project_root / ".venv" / "bin" / "python"
    integration = project_root / "tests" / "integration_project01_three_stage_cuda.py"
    gate_root = project_root / "artifacts" / "project01" / "gate_workspaces"
    gate_root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="three-stage-", dir=gate_root) as temporary:
            workspace = Path(temporary)
            stage_specs = [("short_distill", "short")]
            if include_h100:
                stage_specs.extend(
                    [
                        ("materialize_long", "materialize"),
                        ("long_distill", "long"),
                    ]
                )
            for public_name, child_stage in stage_specs:
                child_report = workspace / f"{child_stage}.json"
                command = [
                    str(python),
                    str(integration),
                    "--stage",
                    child_stage,
                    "--profile",
                    str(config_path),
                    "--workspace",
                    str(workspace),
                    "--report",
                    str(child_report),
                ]
                completed = subprocess.run(
                    command,
                    cwd=project_root,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                if completed.returncode != 0:
                    details = completed.stderr.strip() or completed.stdout.strip()
                    raise RuntimeError(
                        f"CUDA gate {child_stage} exited {completed.returncode}: {details}"
                    )
                payload = json.loads(child_report.read_text(encoding="utf-8"))
                if payload.get("status") != "passed":
                    raise RuntimeError(f"CUDA gate {child_stage} did not report passed")
                report[public_name] = payload
                from run_project01_student_100m import _verify_gpu_released

                _verify_gpu_released()
        report["status"] = "passed"
        _atomic_json(report_path, report)
        return report
    except BaseException as error:
        report["status"] = "failed"
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        _atomic_json(report_path, report)
        raise


def run_pretraining_gates(config_path: Path, report_path: Path) -> dict[str, Any]:
    """Run dependency/provenance gates before any formal training state is opened.

    This lightweight entry point checks dependencies and provenance only.  Formal
    training additionally requires the explicit numerical CUDA gate report.
    """
    report = preflight_report(config_path)
    report = {**report, "status": "dependency_and_provenance_gates_passed"}
    _atomic_json(report_path, report)
    return report


def _load_passing_gate(
    gate_report_path: Path,
    config_path: Path,
    *,
    require_h100: bool = False,
) -> dict[str, Any]:
    gate_report_path = Path(gate_report_path)
    if not gate_report_path.is_file():
        raise FileNotFoundError(
            f"formal training requires a passing CUDA gate report: {gate_report_path}"
        )
    report = json.loads(gate_report_path.read_text(encoding="utf-8"))
    if report.get("status") != "passed":
        raise RuntimeError(f"CUDA gate report is not passing: {report.get('status')!r}")
    expected_hash = _sha256_file(config_path)
    if report.get("config_sha256") != expected_hash:
        raise RuntimeError("CUDA gate report config SHA-256 does not match the selected profile")
    required = (
        ("short_distill", "materialize_long", "long_distill")
        if require_h100
        else ("short_distill",)
    )
    for name in required:
        stage = report.get(name)
        if not isinstance(stage, dict) or stage.get("status") != "passed":
            raise RuntimeError(f"CUDA gate report lacks a passing {name} stage")
    if report["short_distill"].get("physical_tokens") != 8_192:
        raise RuntimeError("CUDA gate short-distill stage did not use exactly 8,192 tokens")
    for name in (("materialize_long", "long_distill") if require_h100 else ()):
        physical_tokens = report[name].get("physical_tokens")
        if not isinstance(physical_tokens, int) or physical_tokens < MIN_128K_GATE_TOKENS:
            raise RuntimeError(
                f"CUDA gate {name} lacks a >={MIN_128K_GATE_TOKENS}-position trajectory"
            )
    expected_pipeline = {
        "materialize_long": {
            "target_device": "cpu",
            "input_workers": 4,
            "writer_workers": 4,
            "max_inflight_targets": 4,
        },
        "long_distill": {
            "verification_workers": 4,
            "reader_workers": 4,
            "max_prefetched_records": 4,
        },
    }
    for stage_name, expected_fields in (expected_pipeline.items() if require_h100 else ()):
        stage = report[stage_name]
        mismatches = {
            field: {"expected": expected, "actual": stage.get(field)}
            for field, expected in expected_fields.items()
            if stage.get(field) != expected
        }
        if mismatches:
            raise RuntimeError(
                f"CUDA gate parallel pipeline contract mismatch in {stage_name}: "
                f"{mismatches}"
            )
    return report


def parse_cli(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=UNIFIED_PHASE1_CONFIG_PATH)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--gate-only", action="store_true")
    action.add_argument(
        "--stage",
        choices=("short-distill", "materialize-long", "long-distill"),
    )
    parser.add_argument(
        "--gate-report",
        type=Path,
        default=Path("reports/project01_student_pretraining_gate.json"),
    )
    parser.add_argument(
        "--include-deferred-h100-gates",
        action="store_true",
        help="explicitly run the 131072-token Phase 2/3 CUDA gates",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    args = parser.parse_args(argv)
    if args.resume_checkpoint is not None and args.stage != "short-distill":
        raise ValueError("--resume-checkpoint is valid only with --stage short-distill")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_cli(sys.argv[1:] if argv is None else argv)
    if args.gate_only:
        if args.output_dir is not None:
            raise ValueError("--output-dir is invalid with --gate-only")
        report = run_cuda_integration_gates(
            args.profile,
            args.gate_report,
            include_h100=args.include_deferred_h100_gates,
        )
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)
        return 0
    if args.output_dir is None:
        raise ValueError("a formal stage requires an explicit --output-dir")
    if args.include_deferred_h100_gates:
        raise ValueError("--include-deferred-h100-gates is valid only with --gate-only")
    if not args.output_dir.is_dir():
        raise FileNotFoundError(f"controller output directory is missing: {args.output_dir}")
    stage_functions = {
        "short-distill": run_short_distill_stage,
        "materialize-long": run_materialize_long_stage,
        "long-distill": run_long_distill_stage,
    }
    if args.stage == "short-distill":
        report = run_short_distill_stage(
            args.profile,
            args.gate_report,
            args.output_dir,
            resume_checkpoint_path=args.resume_checkpoint,
        )
    else:
        report = stage_functions[args.stage](args.profile, args.gate_report, args.output_dir)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 130 if report.get("status") == "interrupted" else 0


if __name__ == "__main__":
    raise SystemExit(main())
