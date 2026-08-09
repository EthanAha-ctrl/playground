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
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import sentencepiece as spm
import torch

from llama_cpp_gemma4_teacher import LlamaCppGemma4Teacher
from project01_student_config import (
    OptimizerConfig,
    Project01StudentConfig,
    load_student_config,
    validate_runtime_inputs,
)
from project01_student_data import (
    PHYSICAL_BATCH_TOKENS,
    RAW_MAX_SEQUENCES,
    STATIC_BUCKET_TOKENS,
    STATIC_SEQUENCE_SLOTS,
    LogicalSequence,
    RawTrainingStream,
    ReasoningTrainingStream,
    StudentPhysicalBatch,
    apply_sequence_budget,
    pack_static_student_bucket,
    pack_student_batch,
)
from project01_student_loss import (
    DistillationLossOutput,
    chunked_project01_distillation_loss,
)
from project01_student_model import (
    Project01Student,
    VarlenAttentionMetadata,
    assert_bf16_training_state,
    build_student,
)
from project01_teacher_logits import (
    load_selected_teacher_embedding,
    load_tokenizer_mappings,
    teacher_logits_8k,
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
from preflight_project01_teacher_reasoning_prompts import load_special_student_ids
from project01_student_checkpoint import (
    CheckpointState,
    JsonlMetricWriter,
    TensorBoardMetricWriter,
    TrainingCursor,
    load_checkpoint_strict,
    save_checkpoint_atomic,
)


TEACHER_LAYERS = tuple(range(2, 31, 2))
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
        if progress < 0 or progress > self.total_tokens:
            raise ValueError(
                f"scheduler progress {progress} is outside [0, {self.total_tokens}]"
            )
        if progress < self.warmup_tokens:
            return self.peak_lr * progress / self.warmup_tokens
        cosine_progress = (progress - self.warmup_tokens) / (
            self.total_tokens - self.warmup_tokens
        )
        minimum = self.peak_lr * self.final_lr_fraction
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
    return torch.optim.AdamW(
        model.parameters(),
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
                fullgraph=True,
                dynamic=False,
            )
            for bucket_tokens in STATIC_BUCKET_TOKENS
        }
    )


def load_teacher_pca_bases(
    path: Path,
    *,
    device: torch.device | str,
    teacher_hidden_size: int = 2_816,
    student_hidden_size: int = 768,
) -> tuple[dict[int, torch.Tensor], str]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"teacher PCA artifact is missing: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise RuntimeError("teacher PCA artifact has an invalid schema")
    if payload.get("projection") != "teacher_hidden @ teacher_pca":
        raise RuntimeError(f"unsupported teacher PCA projection: {payload.get('projection')!r}")
    if payload.get("mean_subtracted_in_projection") is not False:
        raise RuntimeError("teacher PCA artifact must use direct hidden @ basis projection")
    provenance = payload.get("provenance_sha256")
    if not isinstance(provenance, str) or len(provenance) != 64:
        raise RuntimeError("teacher PCA artifact lacks a SHA-256 provenance identifier")
    pca = payload.get("pca")
    if not isinstance(pca, dict) or set(pca) != set(TEACHER_LAYERS):
        raise RuntimeError(f"teacher PCA layers must be exactly {TEACHER_LAYERS}")
    target_device = torch.device(device)
    bases: dict[int, torch.Tensor] = {}
    for layer in TEACHER_LAYERS:
        layer_payload = pca[layer]
        if not isinstance(layer_payload, dict):
            raise RuntimeError(f"teacher PCA layer {layer} payload is invalid")
        basis = layer_payload.get("basis")
        if not isinstance(basis, torch.Tensor) or basis.shape != (
            teacher_hidden_size,
            student_hidden_size,
        ):
            raise RuntimeError(
                f"teacher PCA layer {layer} basis must have shape "
                f"({teacher_hidden_size}, {student_hidden_size})"
            )
        if basis.dtype != torch.float64 or not torch.isfinite(basis).all():
            raise RuntimeError(f"teacher PCA layer {layer} basis must be finite FP64")
        converted = basis.to(device=target_device, dtype=torch.float32).contiguous()
        converted.requires_grad_(False)
        bases[layer] = converted
    return bases, provenance


@dataclasses.dataclass(frozen=True)
class TeacherTargets:
    projected_hidden: dict[int, ScaledFP8Tensor]
    logits_8k: ScaledFP8Tensor

    def __post_init__(self) -> None:
        if set(self.projected_hidden) != set(TEACHER_LAYERS):
            raise ValueError(f"teacher targets must contain exactly layers {TEACHER_LAYERS}")
        if not isinstance(self.logits_8k, ScaledFP8Tensor):
            raise TypeError("teacher logits target must use scaled FP8 storage")
        token_count = self.logits_8k.shape[0]
        device = self.logits_8k.device
        for layer in TEACHER_LAYERS:
            target = self.projected_hidden[layer]
            if not isinstance(target, ScaledFP8Tensor):
                raise TypeError(f"teacher layer {layer} target must use scaled FP8 storage")
            if target.shape[0] != token_count:
                raise ValueError(f"teacher layer {layer} target token count does not match logits")
            if target.device != device:
                raise ValueError("all teacher targets must share one device")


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


@torch.no_grad()
def collect_teacher_targets(
    teacher: Any,
    batch: StudentPhysicalBatch,
    pca_bases: Mapping[int, torch.Tensor],
    selected_embedding: torch.Tensor,
    *,
    chunk_size: int = DEFAULT_TEACHER_CHUNK_TOKENS,
) -> TeacherTargets:
    if set(pca_bases) != set(TEACHER_LAYERS):
        raise ValueError(f"PCA bases must contain exactly layers {TEACHER_LAYERS}")
    if batch.teacher_ids.device.type != "cuda":
        raise RuntimeError("teacher target collection requires a CUDA-resident batch")
    device = batch.teacher_ids.device
    if any(basis.device != device or basis.dtype != torch.float32 for basis in pca_bases.values()):
        raise TypeError("all teacher PCA bases must be FP32 on the batch CUDA device")
    if selected_embedding.device != device or selected_embedding.dtype != torch.float32:
        raise TypeError("selected teacher embedding must be FP32 on the batch CUDA device")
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
    projected_values = {
        layer: torch.zeros(
            (token_count, pca_bases[layer].shape[1]),
            dtype=FP8_DTYPE,
            device=device,
        )
        for layer in TEACHER_LAYERS
    }
    projected_scales = {
        layer: torch.ones((token_count, 1), dtype=torch.bfloat16, device=device)
        for layer in TEACHER_LAYERS
    }
    logit_values = torch.zeros(
        (token_count, selected_embedding.shape[0]),
        dtype=FP8_DTYPE,
        device=device,
    )
    logit_scales = torch.ones((token_count, 1), dtype=torch.bfloat16, device=device)
    expected_start = 0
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
            hidden_layer_numbers=TEACHER_LAYERS,
            chunk_size=chunk_size,
        ):
            global_start = sequence_global_start + start
            global_end = sequence_global_start + end
            if global_start != expected_start or global_end <= global_start:
                raise RuntimeError(
                    "teacher chunk order is discontinuous: "
                    f"expected {expected_start}, got {global_start}:{global_end}"
                )
            if set(buffers.hidden_states) != set(TEACHER_LAYERS):
                raise RuntimeError("teacher hidden chunk returned the wrong layer set")
            for layer in TEACHER_LAYERS:
                hidden = buffers.hidden_states[layer]
                if hidden.shape != (1, end - start, pca_bases[layer].shape[0]):
                    raise RuntimeError(
                        f"teacher layer {layer} chunk has unexpected shape {tuple(hidden.shape)}"
                    )
                if hidden.dtype != torch.float32 or hidden.device != device:
                    raise TypeError("teacher hidden chunks must remain FP32 CUDA tensors")
                projected = hidden.squeeze(0) @ pca_bases[layer]
                encoded = quantize_teacher_target_fp8(projected)
                projected_values[layer][global_start:global_end].copy_(encoded.values)
                projected_scales[layer][global_start:global_end].copy_(encoded.scales)
                del projected, encoded
            logits_fp32 = teacher_logits_8k(
                buffers.hidden_states[30].squeeze(0),
                selected_embedding,
            )
            encoded_logits = quantize_teacher_target_fp8(logits_fp32)
            logit_values[global_start:global_end].copy_(encoded_logits.values)
            logit_scales[global_start:global_end].copy_(encoded_logits.scales)
            del logits_fp32, encoded_logits
            expected_start = global_end
        if expected_start != sequence_global_start + sequence_tokens.numel():
            raise RuntimeError(
                f"teacher sequence {physical_sequence} returned an incomplete hidden stream"
            )
    if expected_start != batch.teacher_ids.numel():
        raise RuntimeError(
            f"teacher returned {expected_start} positions for {batch.teacher_ids.numel()} inputs"
        )
    projected_hidden = {
        layer: ScaledFP8Tensor(
            values=projected_values[layer],
            scales=projected_scales[layer],
        )
        for layer in TEACHER_LAYERS
    }
    logits = ScaledFP8Tensor(values=logit_values, scales=logit_scales)
    return TeacherTargets(projected_hidden=projected_hidden, logits_8k=logits)


def iter_physical_batches(
    sequences: Iterable[LogicalSequence],
    *,
    phase: str,
    eligible_budget: int,
    max_tokens: int = PHYSICAL_BATCH_TOKENS,
) -> Iterator[StudentPhysicalBatch]:
    if eligible_budget <= 0:
        raise ValueError("phase eligible budget must be positive")
    if max_tokens <= 0 or max_tokens > PHYSICAL_BATCH_TOKENS:
        raise ValueError(
            f"physical batch token limit must be in [1, {PHYSICAL_BATCH_TOKENS}]"
        )
    remaining = int(eligible_budget)
    pending: list[LogicalSequence] = []
    pending_tokens = 0
    max_sequences = RAW_MAX_SEQUENCES if phase == "raw" else 4096
    for sequence in sequences:
        length = len(sequence.student_ids)
        would_overflow = pending and (
            pending_tokens + length > max_tokens
            or len(pending) == max_sequences
        )
        if would_overflow:
            batch = pack_student_batch(
                pending,
                phase=phase,
                max_tokens=max_tokens,
                remaining_eligible_budget=remaining,
            )
            if batch.eligible_positions <= 0:
                raise RuntimeError("packed phase batch made no eligible progress")
            yield batch
            remaining -= batch.eligible_positions
            if remaining == 0:
                return
            pending = []
            pending_tokens = 0
        if length > max_tokens:
            raise ValueError("logical sequence exceeds the physical batch capacity")
        pending.append(sequence)
        pending_tokens += length
    if pending and remaining:
        batch = pack_student_batch(
            pending,
            phase=phase,
            max_tokens=max_tokens,
            remaining_eligible_budget=remaining,
        )
        if batch.eligible_positions <= 0:
            raise RuntimeError("final packed phase batch made no eligible progress")
        yield batch
        remaining -= batch.eligible_positions
    if remaining:
        raise RuntimeError(f"{phase} stream exhausted with {remaining} eligible positions remaining")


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


def preflight_report(config_path: Path) -> dict[str, Any]:
    config = load_student_config(config_path)
    resolved = validate_runtime_inputs(config)
    if not torch.cuda.is_available():
        raise RuntimeError("Project01 pre-training gates require CUDA")
    capability = torch.cuda.get_device_capability(0)
    if capability[0] < 8:
        raise RuntimeError(f"CUDA device lacks BF16 support: compute capability {capability}")
    fa2_version = _require_fa2()
    return {
        "schema_version": 1,
        "status": "preflight_passed",
        "profile": config.profile.name,
        "resolved_inputs": resolved,
        "config_sha256": _sha256_file(config_path),
        "pca_sha256": _sha256_file(config.paths.teacher_pca),
        "tokenizer_mapping_sha256": _sha256_file(
            config.paths.tokenizer_dir / "new_to_gemma.npy"
        ),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "compute_capability": list(capability),
        "flash_attn_version": fa2_version,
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
) -> tuple[spm.SentencePieceProcessor, np.ndarray, frozenset[int]]:
    tokenizer_path = config.paths.tokenizer_dir / "tokenizer.model"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"student tokenizer is missing: {tokenizer_path}")
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    new_to_gemma, _ = load_tokenizer_mappings(config.paths.tokenizer_dir)
    if tokenizer.vocab_size() != new_to_gemma.size:
        raise RuntimeError("student tokenizer and new_to_gemma vocabulary sizes differ")
    special_ids = load_special_student_ids(tokenizer_path)
    return tokenizer, new_to_gemma, special_ids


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
        "pca_sha256": _sha256_file(config.paths.teacher_pca),
        "mapping_sha256": _sha256_file(config.paths.tokenizer_dir / "new_to_gemma.npy"),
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


def _write_optimizer_metric(
    jsonl_writer: JsonlMetricWriter,
    tensorboard_writer: TensorBoardMetricWriter,
    *,
    objective: str,
    step_number: int,
    phase: str,
    step: GradientStepResult,
    global_eligible_tokens: int,
    loss: DistillationLossOutput,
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
        "hidden_mse": float(loss.hidden.mean.detach().item()),
        "output_kd": float(loss.output.loss.detach().item()),
        "teacher_entropy": float(loss.output.teacher_entropy.item()),
        "student_entropy": float(loss.output.student_entropy.item()),
        "top1_agreement": float(loss.output.top1_agreement.item()),
        "learning_rate": step.learning_rate,
        "gradient_norm": step.gradient_norm,
        "tokens_per_second": global_eligible_tokens / max(elapsed, 1e-9),
        "elapsed_seconds": elapsed,
        "gpu_memory_allocated_mib": torch.cuda.memory_allocated() / 2**20,
        "gpu_memory_reserved_mib": torch.cuda.memory_reserved() / 2**20,
    }
    jsonl_writer.write(metrics)
    tensorboard_writer.write(metrics)


def _train_short_batch(
    *,
    batch: StudentPhysicalBatch,
    teacher: Any,
    student: Project01Student,
    compiled: CompiledStudentBuckets,
    pca_bases: Mapping[int, torch.Tensor],
    selected_embedding: torch.Tensor,
    accumulator: TokenWeightedGradientAccumulator,
) -> tuple[DistillationLossOutput, GradientStepResult | None]:
    cuda_batch = batch.to("cuda:0")
    targets = collect_teacher_targets(
        teacher,
        cuda_batch,
        pca_bases,
        selected_embedding,
    )
    output = compiled(cuda_batch)
    if output.logits is not None:
        raise RuntimeError("compiled student unexpectedly materialized full logits")
    loss = chunked_project01_distillation_loss(
        targets.projected_hidden,
        output.layer_hidden,
        targets.logits_8k,
        output.final_hidden,
        student.embedding.weight,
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
) -> dict[str, Any]:
    config_path = Path(config_path)
    gate_report_path = Path(gate_report_path)
    output_dir = Path(output_dir)
    config = load_student_config(config_path)
    _load_passing_gate(gate_report_path, config_path)
    validate_runtime_inputs(config)
    tokenizer, new_to_gemma, special_ids = _load_training_data_contracts(config)
    checkpoints = output_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    deferred_path = output_dir / "deferred_long.json"
    if metrics_path.exists() or deferred_path.exists():
        raise FileExistsError("short-distill artifacts already exist")

    dummy_student_id = int(tokenizer.bos_id())
    dummy_teacher_id = int(new_to_gemma[dummy_student_id])
    provenance = _formal_provenance(config_path, gate_report_path, config)
    student = build_student(config.architecture, device="cuda:0")
    compiled = compile_student_buckets_strict(student)
    optimizer = build_optimizer(student, config.optimizer)
    scheduler = TokenCosineScheduler(
        config.profile.total_tokens,
        config.schedule.warmup_fraction,
        config.optimizer.peak_lr,
        config.schedule.final_lr_fraction,
    )
    accumulator = TokenWeightedGradientAccumulator(
        parameters=tuple(student.parameters()),
        optimizer=optimizer,
        scheduler=scheduler,
        grad_clip_norm=config.optimizer.grad_clip_norm,
    )
    pca_bases, _ = load_teacher_pca_bases(config.paths.teacher_pca, device="cuda:0")
    selected_embedding = load_selected_teacher_embedding(
        config.paths.teacher_gguf,
        new_to_gemma,
        device="cuda:0",
    )
    raw_stream = RawTrainingStream(
        tokenizer,
        new_to_gemma,
        special_student_ids=special_ids,
        target_eligible_positions=config.profile.raw_tokens,
        corpus_root=config.paths.raw_corpus,
    )
    reasoning_stream = ReasoningTrainingStream(
        config.paths.reasoning_corpus,
        new_to_gemma,
        required_eligible_positions=config.profile.reasoning_tokens,
        loader_workers=config.pipeline.phase2_input_workers,
    )
    started = time.monotonic()
    optimizer_steps = 0
    last_loss: DistillationLossOutput | None = None
    raw_phase_tokens = 0
    short_reasoning_tokens = 0
    raw_physical_row = -1
    reasoning_physical_row = -1
    deferred_rows = []

    with LlamaCppGemma4Teacher(
        config.paths.teacher_gguf,
        n_ctx=8_192,
        n_batch=4_096,
        n_ubatch=512,
        n_seq_max=1,
    ) as teacher, JsonlMetricWriter(metrics_path) as metric_writer, TensorBoardMetricWriter(
        output_dir / "tensorboard"
    ) as tensorboard_writer:
        for batch in iter_static_short_batches(
            raw_stream,
            phase="raw",
            dummy_student_id=dummy_student_id,
            dummy_teacher_id=dummy_teacher_id,
        ):
            last_loss, step = _train_short_batch(
                batch=batch,
                teacher=teacher,
                student=student,
                compiled=compiled,
                pca_bases=pca_bases,
                selected_embedding=selected_embedding,
                accumulator=accumulator,
            )
            raw_phase_tokens += batch.eligible_positions
            raw_physical_row = max(row for row in batch.physical_rows if row >= 0)
            if step is not None:
                optimizer_steps += 1
                assert_bf16_optimizer_moments(optimizer)
                _write_optimizer_metric(
                    metric_writer,
                    tensorboard_writer,
                    objective=config.hidden_objective,
                    step_number=optimizer_steps,
                    phase="short_raw",
                    step=step,
                    global_eligible_tokens=accumulator.global_eligible_tokens,
                    loss=last_loss,
                    phase_eligible_tokens=raw_phase_tokens,
                    started=started,
                )
        partial = accumulator.force_partial_step()
        if partial is not None:
            if last_loss is None:
                raise RuntimeError("raw partial step lacks a loss")
            optimizer_steps += 1
            assert_bf16_optimizer_moments(optimizer)
            _write_optimizer_metric(
                metric_writer,
                tensorboard_writer,
                objective=config.hidden_objective,
                step_number=optimizer_steps,
                phase="short_raw",
                step=partial,
                global_eligible_tokens=accumulator.global_eligible_tokens,
                loss=last_loss,
                phase_eligible_tokens=raw_phase_tokens,
                started=started,
            )
        if raw_phase_tokens != config.profile.raw_tokens:
            raise RuntimeError("short-distill raw phase did not consume its exact token budget")
        _save_stage_checkpoint(
            checkpoints / "short-raw.pt",
            student=student,
            optimizer=optimizer,
            config=config,
            provenance=provenance,
            cursor=TrainingCursor(
                phase="short_reasoning",
                global_eligible_tokens=accumulator.global_eligible_tokens,
                phase_eligible_tokens=0,
                raw_physical_row=raw_physical_row,
                reasoning_physical_row=-1,
            ),
            optimizer_steps=optimizer_steps,
        )

        remaining = config.profile.reasoning_tokens
        pending_short: list[LogicalSequence] = []
        pending_tokens = 0

        def flush_short() -> None:
            nonlocal pending_short, pending_tokens, last_loss, optimizer_steps
            nonlocal short_reasoning_tokens
            if not pending_short:
                return
            batch = next(
                iter_static_short_batches(
                    pending_short,
                    phase="reasoning",
                    dummy_student_id=dummy_student_id,
                    dummy_teacher_id=dummy_teacher_id,
                )
            )
            last_loss, step = _train_short_batch(
                batch=batch,
                teacher=teacher,
                student=student,
                compiled=compiled,
                pca_bases=pca_bases,
                selected_embedding=selected_embedding,
                accumulator=accumulator,
            )
            short_reasoning_tokens += batch.eligible_positions
            if step is not None:
                optimizer_steps += 1
                assert_bf16_optimizer_moments(optimizer)
                _write_optimizer_metric(
                    metric_writer,
                    tensorboard_writer,
                    objective=config.hidden_objective,
                    step_number=optimizer_steps,
                    phase="short_reasoning",
                    step=step,
                    global_eligible_tokens=accumulator.global_eligible_tokens,
                    loss=last_loss,
                    phase_eligible_tokens=short_reasoning_tokens,
                    started=started,
                )
            pending_short = []
            pending_tokens = 0

        for sequence in reasoning_stream:
            routed, taken = apply_sequence_budget(
                sequence,
                remaining_eligible_budget=remaining,
            )
            if taken <= 0:
                break
            remaining -= taken
            reasoning_physical_row = routed.physical_row or 0
            if len(routed.student_ids) > 8_192:
                deferred_rows.append(deferred_long_row_from_sequence(routed))
            else:
                length = len(routed.student_ids)
                if pending_short and (pending_tokens + length > 8_192 or len(pending_short) == 63):
                    flush_short()
                pending_short.append(routed)
                pending_tokens += length
            if remaining == 0:
                break
        flush_short()
        if remaining != 0:
            raise RuntimeError(f"reasoning stream ended with {remaining} eligible positions missing")
        partial = accumulator.force_partial_step()
        if partial is not None:
            if last_loss is None:
                raise RuntimeError("short reasoning partial step lacks a loss")
            optimizer_steps += 1
            assert_bf16_optimizer_moments(optimizer)
            _write_optimizer_metric(
                metric_writer,
                tensorboard_writer,
                objective=config.hidden_objective,
                step_number=optimizer_steps,
                phase="short_reasoning",
                step=partial,
                global_eligible_tokens=accumulator.global_eligible_tokens,
                loss=last_loss,
                phase_eligible_tokens=short_reasoning_tokens,
                started=started,
            )

    deferred_manifest = DeferredLongManifest(
        status="complete",
        profile_name=config.profile.name,
        config_sha256=provenance["config_sha256"],
        source_sha256=provenance["reasoning_manifest_sha256"],
        rows=tuple(deferred_rows),
    )
    deferred_eligible_tokens = sum(row.eligible_count for row in deferred_rows)
    if (
        accumulator.global_eligible_tokens + deferred_eligible_tokens
        != config.profile.total_tokens
    ):
        raise RuntimeError(
            "short/deferred eligible-token partition does not equal the profile total"
        )
    write_deferred_manifest_atomic(deferred_path, deferred_manifest)
    deferred_sha256 = _sha256_file(deferred_path)
    _save_stage_checkpoint(
        checkpoints / "short-complete.pt",
        student=student,
        optimizer=optimizer,
        config=config,
        provenance=provenance,
        cursor=TrainingCursor(
            phase="short_complete",
            global_eligible_tokens=accumulator.global_eligible_tokens,
            phase_eligible_tokens=short_reasoning_tokens,
            raw_physical_row=raw_physical_row,
            reasoning_physical_row=reasoning_physical_row,
        ),
        optimizer_steps=optimizer_steps,
        deferred_manifest_sha256=deferred_sha256,
    )
    result = {
        "schema_version": 1,
        "status": "complete",
        "stage": "short-distill",
        "global_eligible_tokens": accumulator.global_eligible_tokens,
        "deferred_rows": len(deferred_rows),
        "deferred_eligible_tokens": deferred_eligible_tokens,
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
    _load_passing_gate(gate_report_path, config_path)
    validate_runtime_inputs(config)
    _tokenizer, new_to_gemma, _special_ids = _load_training_data_contracts(config)
    provenance = _formal_provenance(config_path, gate_report_path, config)
    deferred_path = output_dir / "deferred_long.json"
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
        new_to_gemma,
        required_eligible_positions=config.profile.reasoning_tokens,
        loader_workers=config.pipeline.phase2_input_workers,
    )
    pca_bases, _ = load_teacher_pca_bases(config.paths.teacher_pca, device="cuda:0")
    selected_embedding = load_selected_teacher_embedding(
        config.paths.teacher_gguf,
        new_to_gemma,
        device="cuda:0",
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
                    pca_bases,
                    selected_embedding,
                )
                cuda_record = LongTeacherTargetRecord(
                    physical_row_index=routed.physical_row,
                    student_ids=cuda_batch.student_ids.to(torch.int32),
                    teacher_ids=cuda_batch.teacher_ids.to(torch.int32),
                    valid_loss_mask=cuda_batch.valid_loss_mask,
                    eligible_mask=cuda_batch.eligible_mask,
                    projected_hidden=targets.projected_hidden,
                    logits_8k=targets.logits_8k,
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
    _load_passing_gate(gate_report_path, config_path)
    validate_runtime_inputs(config)
    tokenizer, new_to_gemma, _special_ids = _load_training_data_contracts(config)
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
    if state.deferred_manifest_sha256 != deferred_sha256:
        raise RuntimeError("short checkpoint deferred-manifest SHA-256 mismatch")

    student = build_student(config.architecture, device="cuda:0")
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
        parameters=tuple(student.parameters()),
        optimizer=optimizer,
        scheduler=scheduler,
        grad_clip_norm=config.optimizer.grad_clip_norm,
        global_eligible_tokens=state.cursor.global_eligible_tokens,
    )
    optimizer_steps = int(state.scheduler_state.get("optimizer_steps", 0))
    phase_eligible_tokens = 0
    dummy_student_id = int(tokenizer.bos_id())
    dummy_teacher_id = int(new_to_gemma[dummy_student_id])
    metrics_path = output_dir / "metrics.jsonl"
    started = time.monotonic()
    last_loss: DistillationLossOutput | None = None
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
                student_ids=tuple(int(value) for value in record.student_ids.tolist()),
                teacher_ids=tuple(int(value) for value in record.teacher_ids.tolist()),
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
            student_hidden = {
                layer: hidden[:real_tokens] for layer, hidden in output.layer_hidden.items()
            }
            last_loss = chunked_project01_distillation_loss(
                dict(record.projected_hidden),
                student_hidden,
                record.logits_8k,
                output.final_hidden[:real_tokens],
                student.embedding.weight,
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
            del output, cuda_batch, batch, sequence, student_hidden, record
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
            raw_physical_row=state.cursor.raw_physical_row,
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


def _first_raw_sequences(
    config: Project01StudentConfig,
    *,
    count: int,
) -> tuple[list[LogicalSequence], np.ndarray]:
    tokenizer, new_to_gemma, special_ids = _load_training_data_contracts(config)
    stream = RawTrainingStream(
        tokenizer,
        new_to_gemma,
        special_student_ids=special_ids,
        target_eligible_positions=config.profile.raw_tokens,
        corpus_root=config.paths.raw_corpus,
    )
    iterator = iter(stream)
    sequences: list[LogicalSequence] = []
    for _ in range(count):
        try:
            sequences.append(next(iterator))
        except StopIteration as error:
            raise RuntimeError(f"raw stream ended before {count} gate sequences") from error
    return sequences, new_to_gemma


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


def run_cuda_integration_gates(config_path: Path, report_path: Path) -> dict[str, Any]:
    """Run the three CUDA gates in isolated child processes."""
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
            for public_name, child_stage in (
                ("short_distill", "short"),
                ("materialize_long", "materialize"),
                ("long_distill", "long"),
            ):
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


def _load_passing_gate(gate_report_path: Path, config_path: Path) -> dict[str, Any]:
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
    for name in ("short_distill", "materialize_long", "long_distill"):
        stage = report.get(name)
        if not isinstance(stage, dict) or stage.get("status") != "passed":
            raise RuntimeError(f"CUDA gate report lacks a passing {name} stage")
    if report["short_distill"].get("physical_tokens") != 8_192:
        raise RuntimeError("CUDA gate short-distill stage did not use exactly 8,192 tokens")
    for name in ("materialize_long", "long_distill"):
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
    for stage_name, expected_fields in expected_pipeline.items():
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
    parser.add_argument("--profile", type=Path, required=True)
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
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_cli(sys.argv[1:] if argv is None else argv)
    if args.gate_only:
        if args.output_dir is not None:
            raise ValueError("--output-dir is invalid with --gate-only")
        report = run_cuda_integration_gates(args.profile, args.gate_report)
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)
        return 0
    if args.output_dir is None:
        raise ValueError("a formal stage requires an explicit --output-dir")
    if not args.output_dir.is_dir():
        raise FileNotFoundError(f"controller output directory is missing: {args.output_dir}")
    stage_functions = {
        "short-distill": run_short_distill_stage,
        "materialize-long": run_materialize_long_stage,
        "long-distill": run_long_distill_stage,
    }
    report = stage_functions[args.stage](args.profile, args.gate_report, args.output_dir)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
