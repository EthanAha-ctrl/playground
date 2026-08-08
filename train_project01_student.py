#!/usr/bin/env python3
"""Strict Project 01 student distillation trainer and pre-training gates."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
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
    LogicalSequence,
    RawTrainingStream,
    ReasoningTrainingStream,
    StudentPhysicalBatch,
    pack_student_batch,
)
from project01_student_loss import DistillationLossOutput, project01_distillation_loss
from project01_student_model import Project01Student, assert_bf16_training_state, build_student
from project01_teacher_logits import (
    load_selected_teacher_embedding,
    load_tokenizer_mappings,
    teacher_logit_parity,
    teacher_logits_8k,
)
from project01_teacher_target_fp8 import (
    FP8_DTYPE,
    ScaledFP8Tensor,
    quantize_teacher_target_fp8,
)
from preflight_project01_teacher_reasoning_prompts import load_special_student_ids
from project01_student_checkpoint import (
    CheckpointState,
    JsonlMetricWriter,
    TrainingCursor,
    UpdateStallGuard,
    changed_fraction,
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


def compile_student_strict(model: torch.nn.Module) -> Any:
    torch._dynamo.config.suppress_errors = False
    torch._dynamo.config.error_on_recompile = True
    return torch.compile(
        model,
        backend="inductor",
        mode="default",
        fullgraph=True,
        dynamic=True,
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
        if end <= start:
            raise ValueError("cu_seqlens must be strictly increasing")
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


@torch.inference_mode()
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
        layer: torch.empty(
            (token_count, pca_bases[layer].shape[1]),
            dtype=FP8_DTYPE,
            device=device,
        )
        for layer in TEACHER_LAYERS
    }
    projected_scales = {
        layer: torch.empty((token_count, 1), dtype=torch.bfloat16, device=device)
        for layer in TEACHER_LAYERS
    }
    logit_values = torch.empty(
        (token_count, selected_embedding.shape[0]),
        dtype=FP8_DTYPE,
        device=device,
    )
    logit_scales = torch.empty((token_count, 1), dtype=torch.bfloat16, device=device)
    expected_start = 0
    for physical_sequence, (sequence_tokens, sequence_positions, local_sequence_ids) in enumerate(
        teacher_sequences
    ):
        sequence_global_start = expected_start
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


@dataclasses.dataclass
class TrainingRuntime:
    student: Project01Student
    compiled_student: Any
    optimizer: torch.optim.AdamW
    scheduler: TokenCosineScheduler
    teacher: Any
    pca_bases: dict[int, torch.Tensor]
    selected_teacher_embedding: torch.Tensor
    grad_clip_norm: float = 1.0


def train_one_batch(
    runtime: TrainingRuntime,
    batch: StudentPhysicalBatch,
    *,
    global_eligible_tokens: int,
) -> tuple[DistillationLossOutput, float, float]:
    if batch.eligible_positions <= 0:
        raise ValueError("training batch has no eligible progress positions")
    batch.attention_metadata.validate(batch.student_ids.numel())
    learning_rate = runtime.scheduler.apply(runtime.optimizer, global_eligible_tokens)
    runtime.optimizer.zero_grad(set_to_none=True)
    teacher_targets = collect_teacher_targets(
        runtime.teacher,
        batch,
        runtime.pca_bases,
        runtime.selected_teacher_embedding,
    )
    student_output = runtime.compiled_student(
        batch.student_ids,
        batch.attention_metadata,
        return_logits=True,
    )
    if student_output.logits is None:
        raise RuntimeError("student logits are required for output KD")
    losses = project01_distillation_loss(
        teacher_targets.projected_hidden,
        student_output.layer_hidden,
        teacher_targets.logits_8k,
        student_output.logits,
        batch.valid_loss_mask,
    )
    losses.total.backward()
    for name, parameter in runtime.student.named_parameters():
        if parameter.grad is None:
            raise RuntimeError(f"student parameter has no gradient: {name}")
        if parameter.grad.dtype != torch.bfloat16:
            raise TypeError(f"student gradient {name} must be BF16, got {parameter.grad.dtype}")
        if not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"student gradient {name} contains NaN or Inf")
    grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
        runtime.student.parameters(),
        runtime.grad_clip_norm,
        error_if_nonfinite=True,
    )
    grad_norm = float(grad_norm_tensor.float().item())
    runtime.optimizer.step()
    assert_bf16_optimizer_moments(runtime.optimizer)
    runtime.optimizer.zero_grad(set_to_none=True)
    return losses, grad_norm, learning_rate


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


def _representative_gradients(model: Project01Student) -> dict[str, torch.Tensor]:
    parameters = {
        "embedding": model.embedding.weight,
        "attention": model.blocks[0].attention.q_proj.weight,
        "ffn": model.blocks[0].ffn.gate.weight,
        "rmsnorm": model.blocks[0].pre_attention_norm.weight,
    }
    result: dict[str, torch.Tensor] = {}
    for name, parameter in parameters.items():
        if parameter.grad is None:
            raise RuntimeError(f"gate parameter has no gradient: {name}")
        result[name] = parameter.grad.detach().float().flatten()[:4096].clone()
    return result


def _tensor_cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    left_flat = left.detach().float().flatten()
    right_flat = right.detach().float().flatten()
    left_norm = torch.linalg.vector_norm(left_flat)
    right_norm = torch.linalg.vector_norm(right_flat)
    if left_norm.item() == 0.0 or right_norm.item() == 0.0:
        return 1.0 if torch.equal(left_flat, right_flat) else 0.0
    return float(torch.dot(left_flat, right_flat).div(left_norm * right_norm).item())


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


def _short_compile_and_isolation_gate(
    student: Project01Student,
    compiled_student: Any,
    sequences: Sequence[LogicalSequence],
) -> dict[str, float]:
    short_sequences = [
        dataclasses.replace(
            sequence,
            student_ids=sequence.student_ids[:64],
            teacher_ids=sequence.teacher_ids[:64],
            eligible_mask=sequence.eligible_mask[:64],
            valid_loss_mask=sequence.valid_loss_mask[:64],
        )
        for sequence in sequences[:2]
    ]
    budget = sum(sequence.eligible_count for sequence in short_sequences)
    batch = pack_student_batch(
        short_sequences,
        phase="raw",
        remaining_eligible_budget=budget,
    ).to("cuda:0")

    student.zero_grad(set_to_none=True)
    eager = student(batch.student_ids, batch.attention_metadata, return_logits=True)
    if eager.logits is None:
        raise RuntimeError("eager gate did not produce logits")
    eager_loss = eager.final_hidden.float().square().mean() + eager.logits.float().square().mean()
    eager_loss.backward()
    eager_gradients = _representative_gradients(student)

    with torch.no_grad():
        eager_repeat = student(batch.student_ids, batch.attention_metadata, return_logits=True)
    eager_repeat_error = float(
        (eager.final_hidden.float() - eager_repeat.final_hidden.float()).abs().max().item()
    )
    if eager_repeat_error != 0.0:
        raise RuntimeError(f"repeated eager forward is not deterministic: {eager_repeat_error}")

    student.zero_grad(set_to_none=True)
    compiled = compiled_student(batch.student_ids, batch.attention_metadata, return_logits=True)
    if compiled.logits is None:
        raise RuntimeError("compiled gate did not produce logits")
    compiled_loss = (
        compiled.final_hidden.float().square().mean()
        + compiled.logits.float().square().mean()
    )
    compiled_values_finite = all(
        bool(torch.isfinite(value).all().item())
        for value in (*compiled.layer_hidden.values(), compiled.final_hidden, compiled.logits, compiled_loss)
    )
    if not compiled_values_finite:
        raise FloatingPointError("compiled student output or loss contains NaN or Inf")
    compiled_loss.backward()
    compiled_gradients = _representative_gradients(student)
    output_error = float(
        (eager.final_hidden.float() - compiled.final_hidden.float()).abs().max().item()
    )
    gradient_error = max(
        float((eager_gradients[name] - compiled_gradients[name]).abs().max().item())
        for name in eager_gradients
    )
    layer_errors = {
        layer: float(
            (eager.layer_hidden[layer].float() - compiled.layer_hidden[layer].float())
            .abs()
            .max()
            .item()
        )
        for layer in eager.layer_hidden
    }
    layer_cosines = {
        layer: _tensor_cosine(eager.layer_hidden[layer], compiled.layer_hidden[layer])
        for layer in eager.layer_hidden
    }
    gradient_cosines = {
        name: _tensor_cosine(eager_gradients[name], compiled_gradients[name])
        for name in eager_gradients
    }
    compiled_gradients_finite = all(
        bool(torch.isfinite(gradient).all().item()) for gradient in compiled_gradients.values()
    )
    logits_error = float((eager.logits.float() - compiled.logits.float()).abs().max().item())
    _validate_compile_gate_metrics(
        eager_repeat_error=eager_repeat_error,
        layer_cosines=layer_cosines,
        compiled_values_finite=compiled_values_finite,
        compiled_gradients_finite=compiled_gradients_finite,
    )

    student.zero_grad(set_to_none=True)
    with torch.no_grad():
        first_block = student.blocks[0]
        embedded = student.embedding(batch.student_ids) * math.sqrt(
            student.architecture.hidden_size
        )
        normalized = first_block.pre_attention_norm(embedded)
        q, k, v, window = first_block.attention.prepare_qkv(
            normalized,
            batch.attention_metadata,
        )
        packed_attention = first_block.attention.attention_impl(
            q,
            k,
            v,
            batch.attention_metadata,
            window,
        )
    offset = 0
    isolation_error = 0.0
    for sequence in short_sequences:
        single = pack_student_batch(
            [sequence],
            phase="raw",
            remaining_eligible_budget=sequence.eligible_count,
        ).to("cuda:0")
        length = len(sequence.student_ids)
        single_attention = first_block.attention.attention_impl(
            q[offset : offset + length],
            k[offset : offset + length],
            v[offset : offset + length],
            single.attention_metadata,
            window,
        )
        isolation_error = max(
            isolation_error,
            float(
                (
                    packed_attention[offset : offset + length].float()
                    - single_attention.float()
                )
                .abs()
                .max()
                .item()
            ),
        )
        offset += length
    if isolation_error != 0.0:
        raise RuntimeError(f"FA2 document-isolation parity failed: max error {isolation_error}")
    student.zero_grad(set_to_none=True)
    return {
        "eager_compiled_output_max_abs": output_error,
        "eager_compiled_gradient_max_abs": gradient_error,
        "eager_repeat_output_max_abs": eager_repeat_error,
        "eager_compiled_layer_max_abs": layer_errors,
        "eager_compiled_layer_cosine": layer_cosines,
        "eager_compiled_gradient_cosine": gradient_cosines,
        "eager_compiled_logits_max_abs": logits_error,
        "fa2_isolation_max_abs": isolation_error,
    }


@torch.inference_mode()
def _teacher_logit_gate(
    teacher: LlamaCppGemma4Teacher,
    prompt_teacher_ids: Sequence[int],
    selected_embedding: torch.Tensor,
    new_to_gemma: np.ndarray,
) -> dict[str, float]:
    generation = teacher.generation_gate_for_tokens(
        prompt_teacher_ids,
        max_new_tokens=1,
        top_k=teacher.vocab_size,
    )
    full_logits = torch.empty(
        (teacher.vocab_size,),
        dtype=torch.float32,
        device="cuda:0",
    )
    token_ids = torch.tensor(generation.top_token_ids, dtype=torch.long, device="cuda:0")
    values = torch.tensor(generation.top_logits, dtype=torch.float32, device="cuda:0")
    if torch.unique(token_ids).numel() != teacher.vocab_size:
        raise RuntimeError("llama.cpp full-logit gate did not return a vocabulary permutation")
    full_logits[token_ids] = values
    buffers = teacher.distillation_buffers_for_tokens(
        prompt_teacher_ids,
        hidden_layer_numbers=(30,),
    )
    direct = teacher_logits_8k(buffers.final_hidden[0, -1:], selected_embedding)
    mapping = torch.from_numpy(new_to_gemma.astype(np.int64, copy=False)).to("cuda:0")
    gathered = full_logits.index_select(0, mapping).unsqueeze(0)
    report = teacher_logit_parity(direct, gathered)
    if report.max_abs_error > 0.5 or report.rmse > 0.05 or report.argmax_agreement != 1.0:
        raise RuntimeError(f"teacher retained-logit parity failed: {report}")
    return dataclasses.asdict(report)


def run_cuda_integration_gates(config_path: Path, report_path: Path) -> dict[str, Any]:
    """Run all numerical gates, including one full 131,072-position update."""
    base = preflight_report(config_path)
    config = load_student_config(config_path)
    report: dict[str, Any] = {**base, "status": "running"}
    try:
        sequences, new_to_gemma = _first_raw_sequences(config, count=2)
        reasoning_stream = ReasoningTrainingStream(
            config.paths.reasoning_corpus,
            new_to_gemma,
            required_eligible_positions=config.profile.reasoning_tokens,
        )
        full_batch = next(
            iter_physical_batches(
                reasoning_stream,
                phase="reasoning",
                eligible_budget=config.profile.reasoning_tokens,
            )
        )
        if full_batch.student_ids.numel() < MIN_128K_GATE_TOKENS:
            raise RuntimeError(
                f"128K gate requires at least {MIN_128K_GATE_TOKENS} complete-trajectory "
                "positions; got "
                f"{full_batch.student_ids.numel()}"
            )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        student = build_student(config.architecture, device="cuda:0")
        compiled = compile_student_strict(student)
        report["student_parity"] = _short_compile_and_isolation_gate(
            student,
            compiled,
            sequences,
        )
        optimizer = build_optimizer(student, config.optimizer)
        scheduler = TokenCosineScheduler(
            config.profile.total_tokens,
            config.schedule.warmup_fraction,
            config.optimizer.peak_lr,
            config.schedule.final_lr_fraction,
        )
        pca_bases, pca_provenance = load_teacher_pca_bases(
            config.paths.teacher_pca,
            device="cuda:0",
        )
        selected_embedding = load_selected_teacher_embedding(
            config.paths.teacher_gguf,
            new_to_gemma,
            device="cuda:0",
        )
        with LlamaCppGemma4Teacher(
            config.paths.teacher_gguf,
            n_ctx=PHYSICAL_BATCH_TOKENS,
            n_batch=4096,
            n_ubatch=512,
            n_seq_max=1,
        ) as teacher:
            prompt = sequences[0].teacher_ids[:64]
            report["teacher_logit_parity"] = _teacher_logit_gate(
                teacher,
                prompt,
                selected_embedding,
                new_to_gemma,
            )
            runtime = TrainingRuntime(
                student=student,
                compiled_student=compiled,
                optimizer=optimizer,
                scheduler=scheduler,
                teacher=teacher,
                pca_bases=pca_bases,
                selected_teacher_embedding=selected_embedding,
                grad_clip_norm=config.optimizer.grad_clip_norm,
            )
            started = time.monotonic()
            losses, grad_norm, learning_rate = train_one_batch(
                runtime,
                full_batch.to("cuda:0"),
                global_eligible_tokens=scheduler.warmup_tokens,
            )
            torch.cuda.synchronize(0)
            report["full_128k_step"] = {
                "physical_tokens": int(full_batch.student_ids.numel()),
                "eligible_tokens": full_batch.eligible_positions,
                "total_loss": float(losses.total.detach().item()),
                "hidden_ce": float(losses.hidden.mean.detach().item()),
                "output_kd": float(losses.output.loss.detach().item()),
                "gradient_norm": grad_norm,
                "learning_rate": learning_rate,
                "elapsed_seconds": time.monotonic() - started,
                "peak_allocated_mib": torch.cuda.max_memory_allocated(0) / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved(0) / 2**20,
            }
        report["pca_provenance_sha256"] = pca_provenance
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
    full_step = report.get("full_128k_step")
    if (
        not isinstance(full_step, dict)
        or not isinstance(full_step.get("physical_tokens"), int)
        or full_step["physical_tokens"] < MIN_128K_GATE_TOKENS
    ):
        raise RuntimeError(
            f"CUDA gate report lacks a passing >={MIN_128K_GATE_TOKENS}-position step"
        )
    return report


def _probe_slices(model: Project01Student) -> dict[str, torch.Tensor]:
    probes = {
        "embedding": model.embedding.weight,
        "attention": model.blocks[0].attention.q_proj.weight,
        "ffn": model.blocks[0].ffn.gate.weight,
        "rmsnorm": model.blocks[0].pre_attention_norm.weight,
    }
    return {
        name: parameter.detach().flatten()[:4096].clone()
        for name, parameter in probes.items()
    }


def _checkpoint_state(
    runtime: TrainingRuntime,
    config: Project01StudentConfig,
    provenance: dict[str, str],
    cursor: TrainingCursor,
) -> CheckpointState:
    return CheckpointState(
        model_state=dict(runtime.student.state_dict()),
        optimizer_state=runtime.optimizer.state_dict(),
        scheduler_state={"global_eligible_tokens": cursor.global_eligible_tokens},
        cursor=cursor,
        profile_name=config.profile.name,
        provenance=provenance,
        software_versions={
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": str(torch.version.cuda),
        },
    )


def _write_phase_checkpoint(
    path: Path,
    runtime: TrainingRuntime,
    config: Project01StudentConfig,
    provenance: dict[str, str],
    cursor: TrainingCursor,
    *,
    immutable: bool,
) -> None:
    if immutable and path.exists():
        raise FileExistsError(f"refusing to overwrite immutable phase checkpoint: {path}")
    save_checkpoint_atomic(path, _checkpoint_state(runtime, config, provenance, cursor))


def run_formal_training(
    config_path: Path,
    gate_report_path: Path,
    *,
    output_dir: Path,
) -> dict[str, Any]:
    """Run raw then reasoning distillation after an independently passing CUDA gate."""
    config_path = Path(config_path)
    config = load_student_config(config_path)
    _load_passing_gate(gate_report_path, config_path)
    validate_runtime_inputs(config)
    tokenizer, new_to_gemma, special_ids = _load_training_data_contracts(config)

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
    )
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite formal training directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoints = output_dir / "checkpoints"
    checkpoints.mkdir()

    provenance = {
        "config_sha256": _sha256_file(config_path),
        "cuda_gate_sha256": _sha256_file(gate_report_path),
        "pca_sha256": _sha256_file(config.paths.teacher_pca),
        "mapping_sha256": _sha256_file(config.paths.tokenizer_dir / "new_to_gemma.npy"),
        "reasoning_manifest_sha256": _sha256_file(config.paths.reasoning_corpus),
    }
    student = build_student(config.architecture, device="cuda:0")
    compiled = compile_student_strict(student)
    optimizer = build_optimizer(student, config.optimizer)
    scheduler = TokenCosineScheduler(
        config.profile.total_tokens,
        config.schedule.warmup_fraction,
        config.optimizer.peak_lr,
        config.schedule.final_lr_fraction,
    )
    pca_bases, _ = load_teacher_pca_bases(config.paths.teacher_pca, device="cuda:0")
    selected_embedding = load_selected_teacher_embedding(
        config.paths.teacher_gguf,
        new_to_gemma,
        device="cuda:0",
    )
    metrics_path = output_dir / "metrics.jsonl"
    stall_guard = UpdateStallGuard(max_zero_steps=3)
    global_tokens = 0
    step = 0
    next_rolling = config.profile.rolling_checkpoint_tokens
    raw_physical_row = -1
    reasoning_physical_row = -1
    started = time.monotonic()

    with LlamaCppGemma4Teacher(
        config.paths.teacher_gguf,
        n_ctx=PHYSICAL_BATCH_TOKENS,
        n_batch=4096,
        n_ubatch=512,
        n_seq_max=1,
    ) as teacher, JsonlMetricWriter(metrics_path) as metric_writer:
        runtime = TrainingRuntime(
            student=student,
            compiled_student=compiled,
            optimizer=optimizer,
            scheduler=scheduler,
            teacher=teacher,
            pca_bases=pca_bases,
            selected_teacher_embedding=selected_embedding,
            grad_clip_norm=config.optimizer.grad_clip_norm,
        )
        phases = (
            ("raw", raw_stream, config.profile.raw_tokens),
            ("reasoning", reasoning_stream, config.profile.reasoning_tokens),
        )
        for phase, stream, phase_budget in phases:
            phase_tokens = 0
            for batch in iter_physical_batches(
                stream,
                phase=phase,
                eligible_budget=phase_budget,
            ):
                before = _probe_slices(student)
                cuda_batch = batch.to("cuda:0")
                losses, grad_norm, learning_rate = train_one_batch(
                    runtime,
                    cuda_batch,
                    global_eligible_tokens=global_tokens,
                )
                after = _probe_slices(student)
                changes = {
                    name: changed_fraction(before[name], after[name]) for name in before
                }
                stall_guard.observe(changes)
                step += 1
                global_tokens += batch.eligible_positions
                phase_tokens += batch.eligible_positions
                if phase == "raw":
                    raw_physical_row = batch.physical_rows[-1]
                else:
                    reasoning_physical_row = batch.physical_rows[-1]
                elapsed = time.monotonic() - started
                metric_writer.write(
                    {
                        "step": step,
                        "phase": phase,
                        "global_eligible_tokens": global_tokens,
                        "phase_eligible_tokens": phase_tokens,
                        "physical_tokens": int(batch.student_ids.numel()),
                        "sequence_count": len(batch.physical_rows),
                        "total_loss": float(losses.total.detach().item()),
                        "hidden_ce": float(losses.hidden.mean.detach().item()),
                        "output_kd": float(losses.output.loss.detach().item()),
                        "teacher_entropy": float(losses.output.teacher_entropy.item()),
                        "student_entropy": float(losses.output.student_entropy.item()),
                        "top1_agreement": float(losses.output.top1_agreement.item()),
                        "learning_rate": learning_rate,
                        "gradient_norm": grad_norm,
                        "tokens_per_second": global_tokens / elapsed,
                        "elapsed_seconds": elapsed,
                        "gpu_memory_allocated_mib": torch.cuda.memory_allocated(0) / 2**20,
                        "gpu_memory_reserved_mib": torch.cuda.memory_reserved(0) / 2**20,
                        **{
                            f"{name}_changed_fraction": value
                            for name, value in changes.items()
                        },
                        **{
                            f"hidden_layer_{layer}_ce": float(value.detach().item())
                            for layer, value in enumerate(losses.hidden.per_layer, start=1)
                        },
                    }
                )
                cursor = TrainingCursor(
                    phase=phase,
                    global_eligible_tokens=global_tokens,
                    phase_eligible_tokens=phase_tokens,
                    raw_physical_row=raw_physical_row,
                    reasoning_physical_row=reasoning_physical_row,
                )
                if global_tokens >= next_rolling:
                    _write_phase_checkpoint(
                        checkpoints / "rolling.pt",
                        runtime,
                        config,
                        provenance,
                        cursor,
                        immutable=False,
                    )
                    while next_rolling <= global_tokens:
                        next_rolling += config.profile.rolling_checkpoint_tokens
                del cuda_batch, batch, losses, before, after
            if phase_tokens != phase_budget:
                raise RuntimeError(
                    f"{phase} ended at {phase_tokens} eligible positions, expected {phase_budget}"
                )
            cursor = TrainingCursor(
                phase="reasoning" if phase == "raw" else "complete",
                global_eligible_tokens=global_tokens,
                phase_eligible_tokens=phase_tokens,
                raw_physical_row=raw_physical_row,
                reasoning_physical_row=reasoning_physical_row,
            )
            _write_phase_checkpoint(
                checkpoints / ("raw-end.pt" if phase == "raw" else "reasoning-end.pt"),
                runtime,
                config,
                provenance,
                cursor,
                immutable=True,
            )
    result = {
        "schema_version": 1,
        "status": "complete",
        "profile": config.profile.name,
        "global_eligible_tokens": global_tokens,
        "steps": step,
        "elapsed_seconds": time.monotonic() - started,
    }
    _atomic_json(output_dir / "final_report.json", result)
    return result


def parse_cli(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--gate-only", action="store_true")
    action.add_argument("--train", action="store_true")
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
        raise ValueError("--train requires an explicit --output-dir")
    report = run_formal_training(
        args.profile,
        args.gate_report,
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
