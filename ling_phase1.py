#!/usr/bin/env python3
"""Two-epoch online short-context distillation for the Ling router backbone."""

from __future__ import annotations

import dataclasses
import contextlib
import hashlib
import json
import math
import os
import random
import stat
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from evaluate_ling_student import EvalPrompt, evaluate_prefill, load_fixed_prompts
from ling_checkpoint import (
    MILESTONE_INTERVAL_TOKENS,
    Boundary,
    CheckpointState,
    PublicationCoordinator,
    TokenCosineScheduler,
    TokenWeightedAccumulator,
    coalesce_boundaries,
    create_fresh_run_dir_exclusive,
    ensure_checkpoint_exclusive,
    load_checkpoint_strict,
)
from ling_contract import (
    LingConfig,
    Provenance,
    RunContext,
    TrainingCursor,
    build_provenance,
    validate_runtime,
)
from ling_data import (
    CorpusEstimate,
    EOG_TOKEN_ID,
    PhysicalBatch,
    VOCAB_SIZE,
    estimate_epoch_tokens,
    iter_phase1_batches,
    reconcile_phase1_deferred_artifacts,
    verify_deferred_manifest,
    write_deferred_manifest_atomic,
)
from ling_dashboard import RAW_SECONDS_TO_TPS, project_training_metrics
from ling_loss import (
    AlignmentReport,
    TeacherTargets,
    alignment_loss,
    alignment_report_from_static,
)
from ling_launch import (
    LaunchInvocation,
    capture_launch_invocation,
    publish_launch_bundle_atomic,
    verify_launch_bundle,
)
from ling_observability import (
    PROFILE_REQUIRED_ENVIRONMENT,
    ProfileReceipt,
    TwentyMicrobatchProfiler,
    capture_profile_execution_identity,
    publish_profile_receipt_atomic,
    run_twenty_microbatch_profile,
)
from ling_pinned_training import LingPinnedTeacherFleet
from ling_student import (
    IndexedSafetensorReader,
    LingStudent,
    PackedAttention,
    StudentForward,
    load_student_weights,
    validate_training_backends,
)
from ling_static_student import (
    STATIC_SPANS,
    compile_static_student,
    preflight_static_student_runtime,
)
from ling_targets import assemble_physical_targets
from ling_teacher import LingTeacher
from ling_teacher_selection import require_selected_teacher_mode
from ling_three_gpu import require_three_gpu_production_admission
from run_ling_student_oob import generate_one


DEFERRED_MANIFEST_NAME = "deferred-long.json"
TRAINING_METRICS_NAME = "metrics.jsonl"
TRAINING_TENSORBOARD_INTERVAL_TOKENS = 2_000_000
PHASE1_EPOCH0_CHECKPOINT_NAME = "phase1-epoch-0.pt"
PHASE1_COMPLETE_CHECKPOINT_NAME = "phase1-complete.pt"
PHASE1_OOB_NAME = "phase1-oob.json"
PHASE1_OOB_MAX_NEW_TOKENS = 256
_ENVIRONMENT = PROFILE_REQUIRED_ENVIRONMENT


@dataclass(frozen=True)
class LogicalTeacherRequest:
    token_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.token_ids:
            raise ValueError("Phase 1 logical teacher request must be nonempty")
        if any(type(token_id) is not int or token_id < 0 for token_id in self.token_ids):
            raise TypeError("Phase 1 logical teacher request contains invalid token IDs")


@dataclass(frozen=True)
class Phase1Publication:
    boundary: Boundary
    pending_gradients: int

    def __post_init__(self) -> None:
        if not isinstance(self.boundary, Boundary):
            raise TypeError("Phase1Publication boundary must be Boundary")
        if self.pending_gradients != 0:
            raise RuntimeError("Phase1Publication may only record a complete optimizer boundary")


@dataclass(frozen=True)
class Phase1Result:
    cursor: TrainingCursor
    actual_tokens: int
    optimizer_steps: int
    row_counts_by_epoch: Mapping[int, int]
    last_rows_by_epoch: Mapping[int, int]
    test_rows_by_epoch: Mapping[int, list[int]] | None
    publications: tuple[Phase1Publication, ...]
    corpus_estimate: CorpusEstimate
    rolling_checkpoint: Path
    complete_checkpoint: Path
    deferred_manifest: Path
    oob_report: Path

    def __post_init__(self) -> None:
        if self.cursor.phase != "phase1":
            raise ValueError("Phase1Result cursor must remain in phase1")
        if self.actual_tokens != self.cursor.phase_eligible_tokens:
            raise ValueError("Phase1Result actual token count differs from its cursor")
        if self.optimizer_steps != self.cursor.optimizer_steps:
            raise ValueError("Phase1Result optimizer step count differs from its cursor")
        if set(self.row_counts_by_epoch) != {0, 1}:
            raise ValueError("Phase1Result row_counts_by_epoch must contain epochs 0 and 1")
        if set(self.last_rows_by_epoch) != {0, 1}:
            raise ValueError("Phase1Result last_rows_by_epoch must contain epochs 0 and 1")
        if any(type(value) is not int or value < 0 for value in self.row_counts_by_epoch.values()):
            raise ValueError("Phase1Result row counts must be nonnegative integers")
        if any(type(value) is not int or value < -1 for value in self.last_rows_by_epoch.values()):
            raise ValueError("Phase1Result last rows must be integers at least -1")
        if self.test_rows_by_epoch is not None and set(self.test_rows_by_epoch) != {0, 1}:
            raise ValueError("Phase1Result test row trace must contain epochs 0 and 1")


def validate_phase1_environment() -> None:
    """Require the one approved CUDA/vLLM backend selection with no fallback."""

    for name, expected in _ENVIRONMENT.items():
        actual = os.environ.get(name)
        if actual != expected:
            raise RuntimeError(
                f"Phase 1 requires {name}={expected!r}; got {actual!r}"
            )


def _same_provenance(left: Provenance, right: Provenance) -> bool:
    return left.digest == right.digest and _plain(left.payload) == _plain(right.payload)


def _plain(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _plain(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return [_plain(child) for child in value]
    if isinstance(value, list):
        return [_plain(child) for child in value]
    return value


def _require_no_symlink_ancestors(path: Path, label: str) -> Path:
    absolute = Path(path).absolute()
    current = Path(absolute.anchor)
    parts = absolute.parts[1:]
    for index, part in enumerate(parts):
        current /= part
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            break
        except OSError as error:
            raise RuntimeError(
                f"failed to inspect {label} path component {current}: {error}"
            ) from error
        if stat.S_ISLNK(metadata.st_mode):
            raise RuntimeError(f"{label} symlink path component is unsafe: {current}")
        if index < len(parts) - 1 and not stat.S_ISDIR(metadata.st_mode):
            raise RuntimeError(f"{label} ancestor is not a directory: {current}")
    return absolute


def _corpus_estimate_payload(estimate: CorpusEstimate) -> dict[str, object]:
    payload = _plain(estimate)
    if not isinstance(payload, dict):
        raise RuntimeError("Phase 1 corpus estimate did not serialize to an object")
    return payload


def _corpus_estimate_from_checkpoint(payload: Mapping[str, object]) -> CorpusEstimate:
    try:
        return CorpusEstimate(
            file_size=payload["file_size"],
            mtime_ns=payload["mtime_ns"],
            offsets=tuple(payload["offsets"]),
            sampled_rows=payload["sampled_rows"],
            accepted_short_rows=payload["accepted_short_rows"],
            deferred_rows=payload["deferred_rows"],
            semantic_rejections=dict(payload["semantic_rejections"]),
            token_quantiles=dict(payload["token_quantiles"]),
            estimated_epoch_eligible_tokens=payload[
                "estimated_epoch_eligible_tokens"
            ],
            tokenizer_hashes=dict(payload["tokenizer_hashes"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"invalid persisted Phase 1 corpus estimate: {error}") from error


def _sha256_file(path: Path) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    descriptor: int | None = None
    try:
        descriptor = os.open(
            path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
        )
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise RuntimeError(f"hash input is unsafe: {path}")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = None
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
            after = os.fstat(handle.fileno())
        current = os.lstat(path)
        if (
            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            or (current.st_dev, current.st_ino) != (before.st_dev, before.st_ino)
            or not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1
        ):
            raise RuntimeError(f"hash input changed while reading: {path}")
    except OSError as error:
        raise RuntimeError(f"failed hashing file {path}: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return digest.hexdigest()


def verify_persisted_census(
    corpus_path: Path,
    tokenizer: Any,
    estimate: CorpusEstimate,
) -> None:
    """Verify persisted sample inputs without performing another corpus sample."""

    corpus_path = Path(corpus_path)
    if corpus_path.is_symlink() or not corpus_path.is_file():
        raise FileNotFoundError(f"Phase 1 corpus is missing or unsafe: {corpus_path}")
    metadata = corpus_path.stat()
    if metadata.st_size != estimate.file_size or metadata.st_mtime_ns != estimate.mtime_ns:
        raise RuntimeError(
            "Phase 1 corpus census drift: expected size/mtime "
            f"{estimate.file_size}/{estimate.mtime_ns}, got "
            f"{metadata.st_size}/{metadata.st_mtime_ns}"
        )
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if not isinstance(name_or_path, str) or not name_or_path:
        raise RuntimeError("official tokenizer has no local provenance root")
    root = Path(name_or_path)
    if not root.is_absolute() or root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"official tokenizer provenance root is unsafe: {root}")
    for filename, expected in estimate.tokenizer_hashes.items():
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise RuntimeError(f"persisted tokenizer hash filename is unsafe: {filename!r}")
        path = root / filename
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"persisted tokenizer input is missing or unsafe: {path}")
        actual = _sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"Phase 1 tokenizer hash drift for {filename}: expected {expected}, got {actual}"
            )


def logical_teacher_requests(batch: PhysicalBatch) -> tuple[LogicalTeacherRequest, ...]:
    """Reconstruct independent logical streams from the static physical pack."""

    if not isinstance(batch, PhysicalBatch):
        raise TypeError("Phase 1 teacher request assembly requires PhysicalBatch")
    if batch.input_ids.device.type != "cpu":
        raise TypeError("Phase 1 teacher request assembly requires the CPU physical batch")
    requests: list[LogicalTeacherRequest] = []
    previous_stop = 0
    for index, span in enumerate(batch.spans):
        if span.start != previous_stop:
            raise RuntimeError(
                f"Phase 1 real span {index} is not a contiguous packed prefix"
            )
        stream = tuple(int(value) for value in batch.input_ids[span.start : span.stop].tolist())
        requests.append(LogicalTeacherRequest(stream))
        previous_stop = span.stop
    if not requests:
        raise RuntimeError("Phase 1 physical batch contains no real logical requests")
    if previous_stop != batch.valid_count:
        raise RuntimeError(
            "Phase 1 valid tokens must be the contiguous real-span prefix before dummy slots"
        )
    return tuple(requests)


def _validate_context(
    context: RunContext,
    *,
    profile_output: bool = False,
) -> None:
    if not isinstance(context, RunContext):
        raise TypeError("run_phase1 context must be RunContext")
    if not isinstance(context.provenance, Provenance):
        raise TypeError("run_phase1 context provenance must be Provenance")
    config = context.config
    if not isinstance(config, LingConfig):
        raise TypeError("run_phase1 context config must be LingConfig")
    run_dir = _require_no_symlink_ancestors(context.run_dir, "Phase 1 output")
    if not profile_output and run_dir != Path(config.paths.output_root).absolute():
        raise RuntimeError("Phase 1 run directory differs from the resolved output contract")
    if (
        config.schedule.epochs != 2
        or config.schedule.short_tokens != 8_192
        or config.schedule.valid_tokens_per_step != 131_072
        or config.schedule.checkpoint_interval_tokens != 10_000_000
        or config.schedule.phase2_ratio_denominator != 6
    ):
        raise RuntimeError("Phase 1 schedule contract drift")
    if config.checkpoint.rolling_filename != "rolling.pt":
        raise RuntimeError("Phase 1 rolling checkpoint filename drift")
    if config.optimizer.name != "AdamW" or config.optimizer.moment_dtype != "bfloat16":
        raise RuntimeError("Phase 1 optimizer contract drift")
    for label, path in (
        ("structured corpus", config.paths.structured_corpus),
        ("fixed eval prompts", config.paths.eval_prompts),
    ):
        path = Path(path)
        _require_no_symlink_ancestors(path, f"Phase 1 {label}")
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Phase 1 {label} is missing or unsafe: {path}")


def _load_official_tokenizer(config: LingConfig):
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(config.tokenizer.path),
            trust_remote_code=True,
            local_files_only=True,
        )
    except Exception as error:
        raise RuntimeError(f"failed loading official Ling tokenizer: {error}") from error
    return tokenizer


def _require_cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("Phase 1 requires a CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    if capability != (8, 9):
        raise RuntimeError(
            f"Phase 1 requires the validated sm_89 GPU, got compute capability {capability}"
        )
    return device


def _build_initialized_student(
    config: LingConfig, device: torch.device | None
) -> LingStudent:
    validate_training_backends()
    student = LingStudent()
    reader = IndexedSafetensorReader(config.teacher.path)
    report = load_student_weights(student, reader)
    if report.loaded_destination_count <= 0:
        raise RuntimeError("Phase 1 student initialization loaded no parameters")
    if device is not None:
        student.to(device)
        student.train()
    return student


def _trainable_parameters(student: nn.Module) -> tuple[Tensor, ...]:
    named = tuple(
        (name, parameter)
        for name, parameter in student.named_parameters()
        if parameter.requires_grad
    )
    parameters = tuple(parameter for _, parameter in named)
    if not parameters:
        raise RuntimeError("Phase 1 student exposes no trainable parameters")
    for name, parameter in named:
        allowed_fp32 = name.endswith(".attention.A_log") or name.endswith(
            ".attention.dt_bias"
        )
        expected = torch.float32 if allowed_fp32 else torch.bfloat16
        if parameter.dtype is not expected:
            raise TypeError(
                f"Phase 1 trainable parameter {name} dtype drift: "
                f"expected {expected}, got {parameter.dtype}"
            )
    return parameters


class _FP32ParameterBF16MomentAdamW(torch.optim.Optimizer):
    """FP32 AdamW arithmetic with intentionally quantized BF16 moment storage."""

    def __init__(
        self,
        parameters: Sequence[Tensor],
        *,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
    ) -> None:
        if lr < 0 or eps <= 0 or weight_decay < 0:
            raise ValueError("Phase 1 AdamW scalar hyperparameters are invalid")
        if len(betas) != 2 or any(beta < 0 or beta >= 1 for beta in betas):
            raise ValueError("Phase 1 AdamW betas must lie in [0,1)")
        super().__init__(
            tuple(parameters),
            {
                "lr": float(lr),
                "betas": tuple(float(beta) for beta in betas),
                "eps": float(eps),
                "weight_decay": float(weight_decay),
            },
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            learning_rate = float(group["lr"])
            beta1, beta2 = group["betas"]
            epsilon = float(group["eps"])
            weight_decay = float(group["weight_decay"])
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("Phase 1 AdamW does not support sparse gradients")
                if (
                    parameter.dtype is not torch.float32
                    or gradient.dtype is not torch.float32
                ):
                    raise TypeError(
                        "Phase 1 FP32-parameter AdamW requires FP32 parameters and gradients"
                    )
                state = self.state[parameter]
                if not state:
                    state["step"] = torch.zeros((), dtype=torch.int64, device="cpu")
                    state["exp_avg"] = torch.zeros_like(
                        parameter, dtype=torch.bfloat16
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        parameter, dtype=torch.bfloat16
                    )
                if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
                    raise RuntimeError("Phase 1 AdamW state schema drift")
                step_tensor = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                if (
                    not isinstance(step_tensor, Tensor)
                    or step_tensor.numel() != 1
                    or not isinstance(exp_avg, Tensor)
                    or not isinstance(exp_avg_sq, Tensor)
                    or exp_avg.dtype is not torch.bfloat16
                    or exp_avg_sq.dtype is not torch.bfloat16
                    or exp_avg.device != parameter.device
                    or exp_avg_sq.device != parameter.device
                ):
                    raise RuntimeError("Phase 1 AdamW BF16 moment state drift")
                step_tensor.add_(1)
                step = int(step_tensor.item())
                first_float = exp_avg.float().mul_(beta1)
                first_float.add_(gradient, alpha=1.0 - beta1)
                exp_avg.copy_(first_float)
                second_float = exp_avg_sq.float().mul_(beta2)
                second_float.addcmul_(gradient, gradient, value=1.0 - beta2)
                exp_avg_sq.copy_(second_float)
                if weight_decay:
                    parameter.mul_(1.0 - learning_rate * weight_decay)
                bias_correction1 = 1.0 - beta1**step
                bias_correction2 = 1.0 - beta2**step
                denominator = exp_avg_sq.float().sqrt().div_(
                    math.sqrt(bias_correction2)
                )
                denominator.add_(epsilon)
                parameter.addcdiv_(
                    exp_avg.float(),
                    denominator,
                    value=-(learning_rate / bias_correction1),
                )
        return loss

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            for parameter in group["params"]:
                state = self.state.get(parameter)
                if not state:
                    continue
                step = state.get("step")
                if (
                    not isinstance(step, Tensor)
                    or step.numel() != 1
                    or step.device.type != "cpu"
                    or step.dtype is not torch.int64
                    or int(step.item()) < 0
                ):
                    raise RuntimeError(
                        "Phase 1 restored FP32-parameter AdamW step must be a "
                        "nonnegative CPU int64 scalar"
                    )
                for name in ("exp_avg", "exp_avg_sq"):
                    value = state.get(name)
                    if not isinstance(value, Tensor):
                        raise RuntimeError(f"Phase 1 AdamW restored {name} is invalid")
                    state[name] = value.to(
                        device=parameter.device, dtype=torch.bfloat16
                    )


class _CompositeAdamW:
    """Stock BF16 AdamW plus the small FP32 KDA optimizer as one strict unit."""

    _SCHEMA_VERSION = 1

    def __init__(
        self,
        parameters: Sequence[Tensor],
        *,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
    ) -> None:
        self._parameters = tuple(parameters)
        if not self._parameters:
            raise RuntimeError("Phase 1 composite AdamW received no parameters")
        if len({id(parameter) for parameter in self._parameters}) != len(
            self._parameters
        ):
            raise RuntimeError("Phase 1 composite AdamW received duplicate parameters")
        self._body_indices = tuple(
            index
            for index, parameter in enumerate(self._parameters)
            if parameter.dtype is torch.bfloat16
        )
        self._fp32_indices = tuple(
            index
            for index, parameter in enumerate(self._parameters)
            if parameter.dtype is torch.float32
        )
        covered = set(self._body_indices) | set(self._fp32_indices)
        if (
            set(self._body_indices) & set(self._fp32_indices)
            or covered != set(range(len(self._parameters)))
        ):
            raise TypeError(
                "Phase 1 composite AdamW only supports disjoint BF16 and FP32 parameters"
            )
        body_parameters = tuple(self._parameters[index] for index in self._body_indices)
        fp32_parameters = tuple(self._parameters[index] for index in self._fp32_indices)
        common = {
            "lr": float(lr),
            "betas": tuple(float(beta) for beta in betas),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
        }
        self._body = (
            torch.optim.AdamW(
                body_parameters,
                **common,
                foreach=False,
                fused=False,
            )
            if body_parameters
            else None
        )
        self._fp32 = (
            _FP32ParameterBF16MomentAdamW(fp32_parameters, **common)
            if fp32_parameters
            else None
        )
        self._refresh_param_groups()
        self._validate_group_contract()

    def _refresh_param_groups(self) -> None:
        self.param_groups = [
            group
            for optimizer in (self._body, self._fp32)
            if optimizer is not None
            for group in optimizer.param_groups
        ]

    def _validate_group_contract(self) -> None:
        if not self.param_groups:
            raise RuntimeError("Phase 1 composite AdamW has no parameter groups")
        reference = self.param_groups[0]
        for key in ("lr", "betas", "eps", "weight_decay"):
            if any(group.get(key) != reference.get(key) for group in self.param_groups):
                raise RuntimeError(
                    f"Phase 1 composite AdamW parameter groups disagree on {key}"
                )
        flattened = tuple(
            parameter for group in self.param_groups for parameter in group["params"]
        )
        if len(flattened) != len(self._parameters) or {
            id(parameter) for parameter in flattened
        } != {id(parameter) for parameter in self._parameters}:
            raise RuntimeError("Phase 1 composite AdamW parameter partition drift")

    @property
    def state(self) -> dict[Tensor, dict[str, object]]:
        merged: dict[Tensor, dict[str, object]] = {}
        for optimizer in (self._body, self._fp32):
            if optimizer is not None:
                merged.update(optimizer.state)
        return merged

    def step(self, closure=None):
        self._validate_group_contract()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self._body is not None:
            self._body.step()
        if self._fp32 is not None:
            self._fp32.step()
        _validate_optimizer_moments(
            self, self._parameters, require_initialized=True
        )
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in (self._body, self._fp32):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, object]:
        self._validate_group_contract()
        return {
            "schema_version": self._SCHEMA_VERSION,
            "body_indices": self._body_indices,
            "fp32_indices": self._fp32_indices,
            "body": None if self._body is None else self._body.state_dict(),
            "fp32": None if self._fp32 is None else self._fp32.state_dict(),
        }

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        expected_keys = {
            "schema_version",
            "body_indices",
            "fp32_indices",
            "body",
            "fp32",
        }
        if not isinstance(state_dict, Mapping) or set(state_dict) != expected_keys:
            raise RuntimeError("Phase 1 composite AdamW state schema mismatch")
        if state_dict["schema_version"] != self._SCHEMA_VERSION:
            raise RuntimeError("Phase 1 composite AdamW state version mismatch")
        if tuple(state_dict["body_indices"]) != self._body_indices or tuple(
            state_dict["fp32_indices"]
        ) != self._fp32_indices:
            raise RuntimeError("Phase 1 composite AdamW parameter partition mismatch")
        for label, optimizer in (("body", self._body), ("fp32", self._fp32)):
            child_state = state_dict[label]
            if (optimizer is None) != (child_state is None):
                raise RuntimeError(
                    f"Phase 1 composite AdamW {label} child presence mismatch"
                )
            if optimizer is not None:
                if not isinstance(child_state, Mapping):
                    raise RuntimeError(
                        f"Phase 1 composite AdamW {label} child state is invalid"
                    )
                optimizer.load_state_dict(child_state)
        self._refresh_param_groups()
        self._validate_group_contract()
        restored_states = self.state
        _validate_optimizer_moments(
            self,
            self._parameters,
            require_initialized=any(bool(state) for state in restored_states.values()),
        )


def _build_optimizer(config: LingConfig, parameters: Sequence[Tensor]):
    return _CompositeAdamW(
        parameters,
        lr=config.optimizer.peak_lr,
        betas=tuple(config.optimizer.betas),
        eps=config.optimizer.eps,
        weight_decay=config.optimizer.weight_decay,
    )


def _validate_optimizer_moments(
    optimizer: _CompositeAdamW,
    parameters: Sequence[Tensor],
    *,
    require_initialized: bool,
    expected_steps: int | None = None,
) -> None:
    if expected_steps is not None and (
        type(expected_steps) is not int or expected_steps < 0
    ):
        raise ValueError("Phase 1 expected optimizer steps must be a nonnegative integer")
    finite_tensors: list[tuple[str, Tensor]] = []
    step_values: list[int] = []
    optimizer_state = optimizer.state
    for index, parameter in enumerate(parameters):
        finite_tensors.append((f"parameter {index}", parameter))
        state = optimizer_state.get(parameter)
        if not state:
            if require_initialized:
                raise RuntimeError(f"Phase 1 optimizer state is missing for parameter {index}")
            continue
        if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise RuntimeError(f"Phase 1 optimizer state schema drift for parameter {index}")
        for name in ("exp_avg", "exp_avg_sq"):
            tensor = state[name]
            if not isinstance(tensor, Tensor) or tensor.dtype is not torch.bfloat16:
                raise TypeError(
                    f"Phase 1 optimizer {name} must use BF16 for parameter {index}"
                )
            if tensor.device != parameter.device:
                raise RuntimeError(
                    f"Phase 1 optimizer {name} device drift for parameter {index}"
                )
            finite_tensors.append((f"{name} for parameter {index}", tensor))
        step = state["step"]
        if (
            not isinstance(step, Tensor)
            or step.numel() != 1
            or step.device.type != "cpu"
            or not bool(torch.isfinite(step).item())
        ):
            raise RuntimeError(f"Phase 1 optimizer step state is invalid for parameter {index}")
        step_value = float(step.item())
        if step_value <= 0 or not step_value.is_integer():
            raise RuntimeError(
                f"Phase 1 optimizer step must be a positive integer for parameter {index}"
            )
        if parameter.dtype is torch.float32 and step.dtype is not torch.int64:
            raise RuntimeError(
                f"Phase 1 FP32-parameter optimizer step must be CPU int64 for parameter {index}"
            )
        step_values.append(int(step_value))
    if step_values and len(set(step_values)) != 1:
        raise RuntimeError("Phase 1 composite AdamW child step counts diverged")
    actual_steps = 0 if not step_values else step_values[0]
    if expected_steps is not None and actual_steps != expected_steps:
        raise RuntimeError(
            "Phase 1 optimizer/cursor step drift: expected "
            f"{expected_steps}, got {actual_steps}"
        )
    cuda_devices: set[torch.device] = set()
    try:
        for label, tensor in finite_tensors:
            finite = torch.isfinite(tensor).all()
            if tensor.device.type == "cuda":
                torch._assert_async(finite, f"Phase 1 optimizer non-finite {label}")
                cuda_devices.add(tensor.device)
            elif not bool(finite.item()):
                raise FloatingPointError(f"Phase 1 optimizer non-finite {label}")
        for device in cuda_devices:
            torch.cuda.synchronize(device)
    except (RuntimeError, AssertionError) as error:
        raise FloatingPointError(
            f"Phase 1 optimizer finite-state boundary failed: {error}"
        ) from error


def _capture_rng_states() -> dict[str, object]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": tuple(torch.cuda.get_rng_state_all()),
    }


def _restore_rng_states(states: Mapping[str, object]) -> None:
    if set(states) != {"python", "numpy", "torch_cpu", "torch_cuda"}:
        raise RuntimeError("Phase 1 RNG checkpoint schema drift")
    try:
        random.setstate(states["python"])
        np.random.set_state(states["numpy"])
        torch.set_rng_state(states["torch_cpu"])
        cuda_states = states["torch_cuda"]
        if not isinstance(cuda_states, (tuple, list)):
            raise TypeError("CUDA RNG states must be a sequence")
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(tuple(cuda_states))
        elif cuda_states:
            raise RuntimeError("checkpoint contains CUDA RNG states without CUDA")
    except Exception as error:
        raise RuntimeError(f"failed restoring Phase 1 RNG state: {error}") from error


def _make_summary_writer(path: Path, purge_step: int):
    from torch.utils.tensorboard import SummaryWriter

    _require_no_symlink_ancestors(path, "Phase 1 TensorBoard output")
    return SummaryWriter(
        log_dir=str(path),
        purge_step=purge_step,
        max_queue=1,
        flush_secs=1,
    )


class _TrainingMetricPublisher:
    def __init__(
        self,
        run_dir: Path,
        provenance: Provenance,
        *,
        purge_step: int,
    ) -> None:
        self.run_dir = Path(run_dir)
        _require_no_symlink_ancestors(self.run_dir, "Phase 1 metric output")
        _require_no_symlink_ancestors(
            self.run_dir / "tensorboard", "Phase 1 TensorBoard output"
        )
        self.path = self.run_dir / TRAINING_METRICS_NAME
        self.provenance = provenance
        if type(purge_step) is not int or purge_step < 0:
            raise ValueError("Phase 1 TensorBoard purge step must be nonnegative")
        self._last_global_tokens = max(0, purge_step - 1)
        self._next_tensorboard_tokens = (
            self._last_global_tokens // TRAINING_TENSORBOARD_INTERVAL_TOKENS + 1
        ) * TRAINING_TENSORBOARD_INTERVAL_TOKENS
        self._pending_eligible_tokens = 0
        self._pending_seconds = {name: 0.0 for name in RAW_SECONDS_TO_TPS}
        self.writer = _make_summary_writer(
            self.run_dir / "tensorboard" / "training", purge_step
        )

    @staticmethod
    def _metrics(values: Mapping[str, object]) -> dict[str, float]:
        if not isinstance(values, Mapping) or not values:
            raise TypeError("Phase 1 training metrics must be a nonempty mapping")
        result: dict[str, float] = {}
        for name, value in values.items():
            if not isinstance(name, str) or not name or "teacher_layer" in name:
                raise ValueError(f"invalid Phase 1 generic metric name: {name!r}")
            if isinstance(value, Tensor):
                if value.numel() != 1:
                    raise ValueError(f"Phase 1 metric {name} must be scalar")
                value = value.detach().float().cpu().item()
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"Phase 1 metric {name} must be numeric")
            number = float(value)
            if not math.isfinite(number):
                raise FloatingPointError(f"Phase 1 metric {name} is non-finite")
            result[name] = number
        return dict(sorted(result.items()))

    def reconcile(self, checkpoint_tokens: int) -> None:
        if not self.path.exists() and not self.path.is_symlink():
            return
        if self.path.is_symlink() or not self.path.is_file():
            raise RuntimeError(f"Phase 1 training metrics path is unsafe: {self.path}")
        try:
            original = self.path.read_bytes()
            lines = original.splitlines(keepends=True)
        except OSError as error:
            raise RuntimeError(f"failed reading Phase 1 training metrics: {error}") from error
        if lines and not lines[-1].endswith(b"\n"):
            lines.pop()
        retained: list[dict[str, object]] = []
        for line_number, raw in enumerate(lines, start=1):
            try:
                record = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise RuntimeError(
                    f"invalid Phase 1 training metrics line {line_number}: {error}"
                ) from error
            expected = {"global_tokens", "optimizer_steps", "metrics", "provenance_digest"}
            if not isinstance(record, dict) or set(record) != expected:
                raise RuntimeError(
                    f"Phase 1 training metrics schema drift at line {line_number}"
                )
            if record["provenance_digest"] != self.provenance.digest:
                raise RuntimeError(
                    f"Phase 1 training metrics provenance drift at line {line_number}"
                )
            tokens = record["global_tokens"]
            steps = record["optimizer_steps"]
            if type(tokens) is not int or tokens < 0 or type(steps) is not int or steps < 0:
                raise RuntimeError(
                    f"Phase 1 training metrics cursor drift at line {line_number}"
                )
            self._metrics(record["metrics"])
            if tokens <= checkpoint_tokens:
                retained.append(record)
        encoded = b"".join(
            (json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n").encode()
            for record in retained
        )
        if encoded != original:
            temporary = self.path.with_name(self.path.name + ".tmp")
            if temporary.exists() or temporary.is_symlink():
                raise FileExistsError(f"stale Phase 1 metric temporary exists: {temporary}")
            try:
                with temporary.open("xb") as handle:
                    handle.write(encoded)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, self.path)
                _fsync_directory(self.run_dir)
            except OSError as error:
                raise RuntimeError(f"failed reconciling Phase 1 metrics: {error}") from error

    def publish(
        self,
        *,
        global_tokens: int,
        optimizer_steps: int,
        eligible_tokens: int,
        elapsed_seconds: float,
        metrics: Mapping[str, object],
    ) -> None:
        values = self._metrics(metrics)
        if type(global_tokens) is not int or global_tokens <= self._last_global_tokens:
            raise RuntimeError("Phase 1 training metric global tokens must increase")
        if (
            type(eligible_tokens) is not int
            or eligible_tokens <= 0
            or global_tokens - self._last_global_tokens != eligible_tokens
        ):
            raise RuntimeError("Phase 1 training metric eligible-token delta drift")
        project_training_metrics(
            values,
            eligible_tokens=eligible_tokens,
            global_tokens=global_tokens,
            elapsed_seconds=elapsed_seconds,
        )
        record = {
            "global_tokens": global_tokens,
            "optimizer_steps": optimizer_steps,
            "metrics": values,
            "provenance_digest": self.provenance.digest,
        }
        encoded = json.dumps(
            record, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ) + "\n"
        if not hasattr(os, "O_NOFOLLOW"):
            raise RuntimeError("Phase 1 metric publication requires O_NOFOLLOW support")
        if self.path.is_symlink() or (self.path.exists() and not self.path.is_file()):
            raise RuntimeError(f"Phase 1 training metrics path is unsafe: {self.path}")
        descriptor: int | None = None
        try:
            descriptor = os.open(
                self.path,
                os.O_WRONLY
                | os.O_APPEND
                | os.O_CREAT
                | os.O_CLOEXEC
                | os.O_NOFOLLOW,
                0o600,
            )
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or metadata.st_nlink != 1
            ):
                raise RuntimeError(
                    f"Phase 1 training metrics descriptor is unsafe: {self.path}"
                )
            with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
                descriptor = None
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            _fsync_directory(self.run_dir)
        except OSError as error:
            raise RuntimeError(
                f"failed publishing Phase 1 training metric to unsafe path {self.path}: {error}"
            ) from error
        finally:
            if descriptor is not None:
                os.close(descriptor)
        self._pending_eligible_tokens += eligible_tokens
        for name in RAW_SECONDS_TO_TPS:
            if name in values:
                self._pending_seconds[name] += values[name]
        self._last_global_tokens = global_tokens
        if global_tokens >= self._next_tensorboard_tokens:
            tensorboard_values = dict(values)
            for name, elapsed in self._pending_seconds.items():
                if name in tensorboard_values:
                    tensorboard_values[name] = elapsed
            projected = project_training_metrics(
                tensorboard_values,
                eligible_tokens=self._pending_eligible_tokens,
                global_tokens=global_tokens,
                elapsed_seconds=elapsed_seconds,
            )
            for name, value in projected.items():
                self.writer.add_scalar(name, value, global_tokens)
            self.writer.flush()
            self._pending_eligible_tokens = 0
            self._pending_seconds = {name: 0.0 for name in RAW_SECONDS_TO_TPS}
            while self._next_tensorboard_tokens <= global_tokens:
                self._next_tensorboard_tokens += TRAINING_TENSORBOARD_INTERVAL_TOKENS

    def close(self) -> None:
        self.writer.flush()
        close = getattr(self.writer, "close", None)
        if callable(close):
            close()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _load_phase1_eval_prompts(config: LingConfig, tokenizer: Any) -> tuple[EvalPrompt, ...]:
    prompts = load_fixed_prompts(config.paths.eval_prompts, tokenizer, expected_count=100)
    total_tokens = sum(len(prompt.token_ids) for prompt in prompts)
    if total_tokens > config.schedule.short_tokens:
        raise RuntimeError(
            "Phase 1 fixed eval prompts exceed the live teacher total-token window: "
            f"{total_tokens} > {config.schedule.short_tokens}"
        )
    return prompts


def _evaluate_live(student: nn.Module, prompts: Sequence[EvalPrompt], teacher: LingTeacher):
    report = evaluate_prefill(student, prompts, teacher)
    return dict(report.metrics)


def _evaluate_live_pinned(
    student: nn.Module,
    prompts: Sequence[EvalPrompt],
    fleet: LingPinnedTeacherFleet,
    dummy_token_id: int,
) -> dict[str, object]:
    prompt_values = tuple(prompts)
    if not prompt_values or len(prompt_values) > STATIC_SPANS:
        raise RuntimeError("Phase 1 pinned eval prompt count drift")
    lengths = tuple(len(prompt.token_ids) for prompt in prompt_values)
    total_tokens = sum(lengths)
    if not 0 < total_tokens <= 8192:
        raise RuntimeError("Phase 1 pinned eval token count drift")
    physical = torch.full((8192,), dummy_token_id, dtype=torch.int64)
    offset = 0
    for prompt in prompt_values:
        stop = offset + len(prompt.token_ids)
        physical[offset:stop].copy_(torch.tensor(prompt.token_ids, dtype=torch.int64))
        offset = stop
    cpu_batch = SimpleNamespace(eligible_count=total_tokens, input_ids=physical)
    submitted = fleet.submit_spans(
        cpu_batch,
        prompt_values,
        dummy_token_id=dummy_token_id,
    )
    consumed = fleet.consume_next(submitted.batch_id)
    payload = consumed.payload
    targets: list[TeacherTargets] = []
    offset = 0
    for prompt, length in zip(prompt_values, lengths, strict=True):
        stop = offset + length
        targets.append(
            TeacherTargets(
                router_inputs=tuple(payload[index, offset:stop] for index in range(12)),
                final_output=payload[12, offset:stop],
                token_ids=torch.tensor(prompt.token_ids, dtype=torch.int64),
            )
        )
        offset = stop
    source = SimpleNamespace(collect=lambda ignored: tuple(targets))
    try:
        report = evaluate_prefill(student, prompt_values, source)
        _cuda_synchronize(_model_device_for_pinned_eval(student))
    except BaseException as error:
        fleet.abort(error)
        raise AssertionError("Ling pinned fleet abort returned unexpectedly") from error
    fleet.release(consumed)
    return dict(report.metrics)


def _model_device_for_pinned_eval(student: nn.Module) -> torch.device:
    devices = {parameter.device for parameter in student.parameters()}
    if len(devices) != 1:
        raise RuntimeError("Phase 1 pinned eval Student device drift")
    return next(iter(devices))


def _phase1_fifo_generation(provenance: Provenance, cursor: TrainingCursor) -> int:
    payload = {
        "schema": "ling-phase1-pinned-generation-v1",
        "provenance": provenance.digest,
        "cursor": dataclasses.asdict(cursor),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def _next_phase1_fifo_generation(
    run_dir: Path,
    provenance: Provenance,
    cursor: TrainingCursor,
) -> int:
    base = _phase1_fifo_generation(provenance, cursor)
    cache_parent = Path(run_dir) / "teacher-cache"
    if not cache_parent.exists():
        if cache_parent.is_symlink():
            raise RuntimeError("Phase 1 teacher cache parent is a dangling symlink")
        return base
    metadata = os.lstat(cache_parent)
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or stat.S_ISLNK(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or stat.S_IMODE(metadata.st_mode) != 0o700
    ):
        raise RuntimeError("Phase 1 teacher cache parent is unsafe")
    generations: list[int] = []
    for entry in cache_parent.iterdir():
        entry_metadata = os.lstat(entry)
        prefix = "generation-"
        if (
            not entry.name.startswith(prefix)
            or not entry.name[len(prefix) :].isdigit()
            or not stat.S_ISDIR(entry_metadata.st_mode)
            or stat.S_ISLNK(entry_metadata.st_mode)
            or entry_metadata.st_uid != os.getuid()
            or stat.S_IMODE(entry_metadata.st_mode) != 0o700
        ):
            raise RuntimeError(f"Phase 1 teacher cache generation entry is unsafe: {entry}")
        generations.append(int(entry.name[len(prefix) :]))
    return max((base, *(generation + 1 for generation in generations)))


def _launch_phase1_pinned_fleet(
    *,
    config_path: Path,
    run_dir: Path,
    student_device: torch.device,
    provenance: Provenance,
    cursor: TrainingCursor,
    dummy_token_id: int,
) -> LingPinnedTeacherFleet:
    generation = _next_phase1_fifo_generation(run_dir, provenance, cursor)
    cache_parent = run_dir / "teacher-cache" / f"generation-{generation}"
    cache_roots = (cache_parent / "producer-0", cache_parent / "producer-1")
    return LingPinnedTeacherFleet.prepare_and_launch_production(
        config_path=config_path,
        log_directory=run_dir,
        cache_roots=cache_roots,
        student_device=student_device,
        generation=generation,
        first_batch_id=0,
        provenance_digest=provenance.digest,
        dummy_token_id=dummy_token_id,
    )


@contextlib.contextmanager
def _phase1_pinned_fleet_context(fleet: Any):
    try:
        yield fleet
    except BaseException as error:
        fleet.fail_and_close(error)
        raise
    fleet.close()


def _cuda_synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cuda_memory(device: torch.device) -> tuple[int, int]:
    if device.type != "cuda":
        return 0, 0
    return (
        int(torch.cuda.memory_allocated(device)),
        int(torch.cuda.memory_reserved(device)),
    )


def _targets_to_device(targets: TeacherTargets, device: torch.device) -> TeacherTargets:
    return TeacherTargets(
        router_inputs=tuple(hidden.to(device=device, non_blocking=False) for hidden in targets.router_inputs),
        final_output=targets.final_output.to(device=device, non_blocking=False),
        token_ids=(
            None
            if targets.token_ids is None
            else targets.token_ids.to(device=device, non_blocking=False)
        ),
    )


def _forward_static_student(
    compiled: Any,
    batch: PhysicalBatch,
    targets: TeacherTargets,
) -> tuple[StudentForward, AlignmentReport]:
    cu_seqlens = batch.cu_seqlens
    if cu_seqlens.ndim != 1 or not 2 <= cu_seqlens.numel() <= STATIC_SPANS + 1:
        raise ValueError("Phase 1 static cu_seqlens exceeds the 256-span ABI")
    padded_cu = cu_seqlens[-1].expand(STATIC_SPANS + 1).clone()
    padded_cu[: cu_seqlens.numel()].copy_(cu_seqlens)
    teacher_targets = torch.stack(
        (*tuple(targets.router_inputs), targets.final_output), dim=0
    ).contiguous()
    return _forward_static_student_payload(compiled, batch, padded_cu, teacher_targets)


def _forward_static_student_payload(
    compiled: Any,
    batch: PhysicalBatch,
    padded_cu: Tensor,
    teacher_targets: Tensor,
) -> tuple[StudentForward, AlignmentReport]:
    total, outputs, components = compiled(
        batch.input_ids,
        batch.positions,
        padded_cu,
        batch.valid_mask,
        batch.eligible_mask,
        teacher_targets,
        torch.ones((), dtype=torch.float32, device=batch.input_ids.device),
    )
    values = tuple(outputs)
    output = StudentForward(values[:12], values[12], None)
    return output, alignment_report_from_static(total, components)


def _forward_static_student_pinned(
    compiled: Any,
    batch: PhysicalBatch,
    teacher_targets: Tensor,
) -> tuple[StudentForward, AlignmentReport]:
    if (
        not isinstance(teacher_targets, Tensor)
        or tuple(teacher_targets.shape) != (13, 8192, 1536)
        or teacher_targets.dtype is not torch.bfloat16
        or not teacher_targets.is_contiguous()
    ):
        raise RuntimeError("Phase 1 pinned target payload contract drift")
    cu_seqlens = batch.cu_seqlens
    if cu_seqlens.ndim != 1 or not 2 <= cu_seqlens.numel() <= STATIC_SPANS + 1:
        raise ValueError("Phase 1 static cu_seqlens exceeds the 256-span ABI")
    padded_cu = cu_seqlens[-1].expand(STATIC_SPANS + 1).clone()
    padded_cu[: cu_seqlens.numel()].copy_(cu_seqlens)
    return _forward_static_student_payload(
        compiled,
        batch,
        padded_cu,
        teacher_targets,
    )


@dataclass(frozen=True)
class _PinnedTrainingStep:
    batch: PhysicalBatch
    output: StudentForward
    report: AlignmentReport
    forward_seconds: float
    backward_seconds: float


def _run_pinned_training_step(
    fleet: Any,
    consumed: Any,
    *,
    compiled_student: Any,
    device: torch.device,
    accumulation: TokenWeightedAccumulator,
) -> _PinnedTrainingStep:
    """Run one compiled training step and recycle its FIFO slot only after sync."""

    cpu_batch = getattr(consumed, "cpu_batch", None)
    teacher_payload = getattr(consumed, "payload", None)
    if cpu_batch is None or not isinstance(teacher_payload, Tensor):
        raise RuntimeError("Phase 1 consumed pinned batch contract drift")
    batch = cpu_batch.to(device)
    try:
        forward_started = time.perf_counter()
        output, report = _forward_static_student_pinned(
            compiled_student,
            batch,
            teacher_payload,
        )
        _cuda_synchronize(device)
        forward_seconds = time.perf_counter() - forward_started
        if not isinstance(output, StudentForward):
            raise TypeError("Phase 1 student must return StudentForward")
        if not isinstance(report, AlignmentReport):
            raise TypeError("Phase 1 alignment loss must return AlignmentReport")
        backward_started = time.perf_counter()
        accumulation.backward(
            report.total,
            valid_positions=batch.valid_count,
            eligible_tokens=batch.eligible_count,
        )
        _cuda_synchronize(device)
        backward_seconds = time.perf_counter() - backward_started
    except BaseException as error:
        fleet.abort(error)
        raise AssertionError("Ling pinned fleet abort returned unexpectedly") from error
    fleet.release(consumed)
    return _PinnedTrainingStep(
        batch=batch,
        output=output,
        report=report,
        forward_seconds=forward_seconds,
        backward_seconds=backward_seconds,
    )


def _iter_pinned_phase1_batches(
    fleet: Any,
    batches: Any,
    *,
    dummy_token_id: int,
):
    """Keep at most sixteen ordered batches in flight across two producers."""

    pending: deque[tuple[object, float]] = deque()
    exhausted = False
    lookahead: object | None = None
    while pending or lookahead is not None or not exhausted:
        while not exhausted and len(pending) < 16:
            if lookahead is not None:
                cpu_batch = lookahead
                lookahead = None
            else:
                try:
                    cpu_batch = next(batches)
                except StopIteration:
                    exhausted = True
                    break
            requests = logical_teacher_requests(cpu_batch)
            submitted_at = time.perf_counter()
            submitted = fleet.submit_spans(
                cpu_batch,
                requests,
                dummy_token_id=dummy_token_id,
            )
            pending.append((submitted, submitted_at))
        if len(pending) == 16 and lookahead is None and not exhausted:
            try:
                lookahead = next(batches)
            except StopIteration:
                exhausted = True
        if not pending:
            break
        window_size = len(pending)
        for window_index in range(window_size):
            submitted, submitted_at = pending.popleft()
            batch_id = getattr(submitted, "batch_id", None)
            if type(batch_id) is not int or batch_id < 0:
                raise RuntimeError("Phase 1 pinned submission batch_id drift")
            window_last = window_index + 1 == window_size
            is_last = window_last and exhausted and lookahead is None
            yield submitted, submitted_at, is_last, window_last


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    _require_no_symlink_ancestors(path, "Phase 1 JSON output")
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale Phase 1 JSON temporary exists: {temporary}")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Phase 1 JSON destination already exists: {path}")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path, follow_symlinks=False)
        _fsync_directory(path.parent)
        os.unlink(temporary)
        _fsync_directory(path.parent)
    except OSError as error:
        raise RuntimeError(f"failed publishing Phase 1 JSON artifact {path}: {error}") from error


def _validate_phase1_oob_report(
    payload: object,
    prompts: Sequence[EvalPrompt],
    provenance: Provenance,
    tokenizer: Any,
    complete_checkpoint_sha256: str,
    max_context: int,
) -> None:
    if isinstance(max_context, bool) or not isinstance(max_context, int) or max_context <= 0:
        raise ValueError("Phase 1 OOB max context must be a positive integer")
    expected_keys = {
        "schema_version",
        "status",
        "provenance_digest",
        "complete_checkpoint_sha256",
        "max_new_tokens",
        "prompt_count",
        "prompts",
    }
    prompt_values = tuple(prompts)
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise RuntimeError("Phase 1 OOB report top-level schema drift")
    if (
        type(payload["schema_version"]) is not int
        or payload["schema_version"] != 1
        or payload["status"] != "complete"
        or payload["provenance_digest"] != provenance.digest
        or payload["complete_checkpoint_sha256"] != complete_checkpoint_sha256
        or type(payload["max_new_tokens"]) is not int
        or payload["max_new_tokens"] != PHASE1_OOB_MAX_NEW_TOKENS
        or type(payload["prompt_count"]) is not int
        or payload["prompt_count"] != len(prompt_values)
        or not isinstance(payload["prompts"], list)
        or len(payload["prompts"]) != len(prompt_values)
    ):
        raise RuntimeError("Phase 1 OOB report identity drift")
    decode = getattr(tokenizer, "decode", None)
    if not callable(decode):
        raise TypeError("Phase 1 OOB tokenizer has no callable decode")
    record_keys = {
        "prompt_id",
        "prompt_token_ids",
        "generated_token_ids",
        "text",
        "stop_reason",
        "elapsed_seconds",
    }
    for index, (record, prompt) in enumerate(
        zip(payload["prompts"], prompt_values, strict=True)
    ):
        if not isinstance(record, dict) or set(record) != record_keys:
            raise RuntimeError(f"Phase 1 OOB record {index} schema drift")
        generated = record["generated_token_ids"]
        if record["prompt_id"] != prompt.prompt_id:
            raise RuntimeError(f"Phase 1 OOB record {index} prompt identity drift")
        if (
            not isinstance(record["prompt_token_ids"], list)
            or tuple(record["prompt_token_ids"]) != tuple(prompt.token_ids)
            or any(type(token) is not int for token in record["prompt_token_ids"])
        ):
            raise RuntimeError(f"Phase 1 OOB record {index} prompt token identity drift")
        if (
            not isinstance(generated, list)
            or not generated
            or len(generated) > PHASE1_OOB_MAX_NEW_TOKENS
            or any(
                type(token) is not int or not 0 <= token < VOCAB_SIZE
                for token in generated
            )
        ):
            raise RuntimeError(f"Phase 1 OOB record {index} generated tokens are invalid")
        if not isinstance(record["text"], str):
            raise RuntimeError(f"Phase 1 OOB record {index} text is invalid")
        try:
            decoded = decode(generated, skip_special_tokens=True)
        except Exception as error:
            raise RuntimeError(
                f"Phase 1 OOB record {index} decode verification failed: {error}"
            ) from error
        if not isinstance(decoded, str) or decoded != record["text"]:
            raise RuntimeError(f"Phase 1 OOB record {index} decoded text drift")
        elapsed = record["elapsed_seconds"]
        if (
            isinstance(elapsed, bool)
            or not isinstance(elapsed, (int, float))
            or not math.isfinite(float(elapsed))
            or float(elapsed) <= 0
        ):
            raise RuntimeError(f"Phase 1 OOB record {index} elapsed time is invalid")
        stop_reason = record["stop_reason"]
        if stop_reason not in {"eog", "max_new_tokens", "context_exhausted"}:
            raise RuntimeError(f"Phase 1 OOB record {index} stop reason is invalid")
        if stop_reason == "eog" and (
            generated[-1] != EOG_TOKEN_ID or EOG_TOKEN_ID in generated[:-1]
        ):
            raise RuntimeError(f"Phase 1 OOB record {index} EOG invariant drift")
        if stop_reason != "eog" and EOG_TOKEN_ID in generated:
            raise RuntimeError(f"Phase 1 OOB record {index} non-EOG invariant drift")
        if (
            stop_reason == "max_new_tokens"
            and len(generated) != PHASE1_OOB_MAX_NEW_TOKENS
        ):
            raise RuntimeError(f"Phase 1 OOB record {index} token-cap invariant drift")
        if (
            stop_reason == "context_exhausted"
            and (
                len(generated) >= PHASE1_OOB_MAX_NEW_TOKENS
                or len(record["prompt_token_ids"]) + len(generated) != max_context
            )
        ):
            raise RuntimeError(
                f"Phase 1 OOB record {index} context stop invariant drift"
            )


def _run_phase1_oob(
    student: nn.Module,
    tokenizer: Any,
    prompts: Sequence[EvalPrompt],
    destination: Path,
    provenance: Provenance,
    *,
    complete_checkpoint: Path,
    max_context: int,
) -> Path:
    complete_checkpoint_sha256 = _sha256_file(complete_checkpoint)
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() or not destination.is_file():
            raise RuntimeError(f"Phase 1 OOB report path is unsafe: {destination}")
        try:
            existing = json.loads(destination.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError(f"failed verifying existing Phase 1 OOB report: {error}") from error
        _validate_phase1_oob_report(
            existing,
            prompts,
            provenance,
            tokenizer,
            complete_checkpoint_sha256,
            max_context,
        )
        return destination
    records: list[dict[str, object]] = []
    for prompt in prompts:
        started = time.perf_counter()
        result = generate_one(
            student,
            tokenizer,
            prompt.messages,
            max_new_tokens=PHASE1_OOB_MAX_NEW_TOKENS,
        )
        elapsed = time.perf_counter() - started
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError("Phase 1 OOB elapsed time is invalid")
        records.append(
            {
                "prompt_id": prompt.prompt_id,
                "prompt_token_ids": list(result.prompt_ids),
                "generated_token_ids": list(result.generated_ids),
                "text": result.text,
                "stop_reason": result.stop_reason,
                "elapsed_seconds": elapsed,
            }
        )
    payload = {
        "schema_version": 1,
        "status": "complete",
        "provenance_digest": provenance.digest,
        "complete_checkpoint_sha256": complete_checkpoint_sha256,
        "max_new_tokens": PHASE1_OOB_MAX_NEW_TOKENS,
        "prompt_count": len(prompts),
        "prompts": records,
    }
    _validate_phase1_oob_report(
        payload,
        prompts,
        provenance,
        tokenizer,
        complete_checkpoint_sha256,
        max_context,
    )
    _write_json_atomic(destination, payload)
    return destination


def _audit_no_phase1_parquet(run_dir: Path) -> None:
    parquet = tuple(sorted(str(path) for path in Path(run_dir).rglob("*.parquet")))
    if parquet:
        raise RuntimeError(f"Phase 1 run directory contains forbidden Parquet targets: {parquet!r}")


def _next_milestone(global_tokens: int) -> int:
    return (global_tokens // MILESTONE_INTERVAL_TOKENS + 1) * MILESTONE_INTERVAL_TOKENS


def _new_test_row_trace() -> dict[int, list[int]] | None:
    """Unit tests may replace this hook; production retains no per-row history."""

    return None


def _profile_cuda_stream(device: torch.device):
    if device.type != "cuda":
        raise RuntimeError(f"profile CUDA stream requires CUDA device, got {device}")
    return torch.cuda.current_stream(device)


def _execute_serial_baseline_profile(
    context: RunContext,
    *,
    student_preflight: object,
    teacher_mode: object,
) -> ProfileReceipt:
    """Execute the current serial Phase-1 microbatch path in an isolated run."""

    tokenizer = _load_official_tokenizer(context.config)
    estimate = estimate_epoch_tokens(
        context.config.paths.structured_corpus,
        tokenizer,
        sample_count=context.config.schedule.census_sample_rows,
    )
    if estimate.estimated_epoch_eligible_tokens <= 0:
        raise RuntimeError("Phase 1 profile sample estimated zero eligible short tokens")
    verify_persisted_census(
        context.config.paths.structured_corpus,
        tokenizer,
        estimate,
    )
    device = _require_cuda_device()
    student = _build_initialized_student(context.config, device)
    student.train()
    compiled_student = compile_static_student(student, preflight=student_preflight)
    parameters = _trainable_parameters(student)
    optimizer = _build_optimizer(context.config, parameters)
    scheduler = TokenCosineScheduler(
        estimate.estimated_epoch_eligible_tokens,
        context.config.schedule.warmup_fraction,
        context.config.optimizer.peak_lr,
        context.config.schedule.final_lr_fraction,
    )
    scheduler.apply(optimizer, 0)
    accumulation = TokenWeightedAccumulator(
        context.config.schedule.valid_tokens_per_step,
        context.config.optimizer.grad_clip,
    )
    stream = _profile_cuda_stream(device)
    local_cursor = TrainingCursor("phase1", 0, -1, -1, 0, 0, 0)

    with tempfile.TemporaryDirectory(
        prefix=".profile-work-",
        dir=context.run_dir,
    ) as raw_work_dir:
        work_dir = Path(raw_work_dir)
        deferred_manifest = work_dir / DEFERRED_MANIFEST_NAME
        write_deferred_manifest_atomic(deferred_manifest, (), context.provenance)
        batches = iter(
            iter_phase1_batches(
                context.config.paths.structured_corpus,
                tokenizer,
                local_cursor,
                deferred_manifest_path=deferred_manifest,
                provenance=context.provenance,
                dummy_id=tokenizer.bos_token_id,
            )
        )
        metric_publisher = _TrainingMetricPublisher(
            work_dir,
            context.provenance,
            purge_step=0,
        )
        profile_started = time.monotonic()
        profile_global_tokens = 0
        optimizer_eligible_tokens = 0
        optimizer_steps = 0
        active_profiler: TwentyMicrobatchProfiler | None = None

        def observe_artifact_boundary(operation):
            if active_profiler is None:
                raise RuntimeError(
                    "teacher artifact profile observer has no active microbatch"
                )
            return active_profiler.record("teacher_artifact_load", None, operation)

        try:
            if require_selected_teacher_mode(context.config) != teacher_mode:
                raise RuntimeError("Phase 1 profile Teacher admission drift")
            with LingTeacher(
                context.config,
                mode=require_selected_teacher_mode(context.config),
                artifact_wall_observer=observe_artifact_boundary,
            ) as teacher:

                def run_one(
                    invocation_index: int,
                    profiler: TwentyMicrobatchProfiler,
                ) -> None:
                    nonlocal active_profiler
                    nonlocal optimizer_eligible_tokens, optimizer_steps
                    nonlocal profile_global_tokens

                    def load_batch() -> tuple[
                        PhysicalBatch,
                        tuple[LogicalTeacherRequest, ...],
                    ]:
                        try:
                            batch = next(batches)
                        except StopIteration as error:
                            raise RuntimeError(
                                "serial baseline corpus produced fewer than 22 physical "
                                "microbatches"
                            ) from error
                        return batch, logical_teacher_requests(batch)

                    cpu_batch, requests = profiler.record(
                        "tokenize_pack",
                        None,
                        load_batch,
                    )
                    profiler.set_token_counts(
                        physical_tokens=int(cpu_batch.input_ids.numel()),
                        eligible_tokens=cpu_batch.eligible_count,
                    )
                    active_profiler = profiler
                    try:
                        logical_targets = profiler.record(
                            "teacher_forward_hidden",
                            None,
                            lambda: teacher.collect(requests),
                        )
                    finally:
                        active_profiler = None
                    physical_targets = profiler.record(
                        "target_assembly",
                        None,
                        lambda: assemble_physical_targets(
                            cpu_batch,
                            logical_targets,
                        ),
                    )

                    def transfer_to_student() -> tuple[
                        TeacherTargets,
                        PhysicalBatch,
                    ]:
                        return (
                            _targets_to_device(physical_targets, device),
                            cpu_batch.to(device),
                        )

                    device_targets, batch = profiler.record(
                        "student_target_h2d",
                        stream,
                        transfer_to_student,
                    )
                    def forward_and_loss() -> tuple[StudentForward, AlignmentReport]:
                        output, report = _forward_static_student(
                            compiled_student, batch, device_targets
                        )
                        if not isinstance(output, StudentForward):
                            raise TypeError("profile student must return StudentForward")
                        if not isinstance(report, AlignmentReport):
                            raise TypeError("profile loss must return AlignmentReport")
                        return output, report

                    output, report = profiler.record(
                        "student_forward_loss",
                        stream,
                        forward_and_loss,
                    )

                    class ProfileAccumulationObserver:
                        @staticmethod
                        def record(name, operation):
                            return profiler.record(name, stream, operation)

                    observer = ProfileAccumulationObserver()
                    accumulation.backward(
                        report.total,
                        valid_positions=batch.valid_count,
                        eligible_tokens=batch.eligible_count,
                        observer=observer,
                    )
                    gradient_norm: float | None = None
                    if accumulation.ready:
                        next_optimizer_tokens = (
                            optimizer_eligible_tokens
                            + accumulation.eligible_tokens
                        )
                        scheduler.apply(optimizer, next_optimizer_tokens)
                        step_result = accumulation.step(
                            optimizer,
                            parameters,
                            observer=observer,
                        )
                        if step_result.eligible_tokens != (
                            next_optimizer_tokens - optimizer_eligible_tokens
                        ):
                            raise RuntimeError(
                                "profile accumulator eligible-token drift"
                            )
                        optimizer_eligible_tokens = next_optimizer_tokens
                        optimizer_steps += 1
                        gradient_norm = step_result.gradient_norm
                    else:
                        profiler.record_absent("finite_checks")
                        profiler.record_absent("gradient_clip")
                        profiler.record_absent("optimizer_step")

                    profile_global_tokens += batch.eligible_count
                    metric_values: dict[str, object] = dict(report.metrics)
                    metric_values.update(
                        {
                            "optimization/learning_rate": float(
                                optimizer.param_groups[0]["lr"]
                            ),
                            "performance/teacher_target_seconds": 1.0,
                            "performance/student_forward_seconds": 1.0,
                            "performance/loss_backward_seconds": 1.0,
                            "memory/allocated_bytes": _cuda_memory(device)[0],
                            "memory/reserved_bytes": _cuda_memory(device)[1],
                            "progress/global_eligible_tokens": profile_global_tokens,
                            "progress/phase_eligible_tokens": profile_global_tokens,
                            "progress/optimizer_steps": optimizer_steps,
                        }
                    )
                    if gradient_norm is not None:
                        metric_values["optimization/gradient_norm"] = gradient_norm

                    def publish_profile_metric() -> None:
                        metric_publisher.publish(
                            global_tokens=profile_global_tokens,
                            optimizer_steps=optimizer_steps,
                            eligible_tokens=batch.eligible_count,
                            elapsed_seconds=time.monotonic() - profile_started,
                            metrics=metric_values,
                        )

                    profiler.record(
                        "metrics_fsync",
                        None,
                        publish_profile_metric,
                    )
                    profiler.record_absent("checkpoint")
                    profiler.record_absent("evaluation")
                    del output, report, batch, device_targets
                    del physical_targets, logical_targets, cpu_batch

                return run_twenty_microbatch_profile(
                    run_one,
                    profile_kind="serial_baseline",
                )
        finally:
            metric_publisher.close()


def run_phase1_profile(
    context: RunContext,
    *,
    resume: Path | None = None,
    launch: LaunchInvocation | None = None,
) -> Path:
    """Run the isolated 2-warmup + 20-sample serial baseline and exit."""

    if resume is not None:
        raise RuntimeError("Phase 1 profile mode does not accept resume")
    if not isinstance(launch, LaunchInvocation):
        raise TypeError("Phase 1 profile requires a launch identity")
    validate_phase1_environment()
    _validate_context(context, profile_output=True)
    validate_runtime(context.config, require_cuda=True)
    current_provenance = build_provenance(context.config)
    if not _same_provenance(current_provenance, context.provenance):
        raise RuntimeError(
            "Phase 1 profile context provenance drift: expected "
            f"{current_provenance.digest}, got {context.provenance.digest}"
        )
    student_preflight = preflight_static_student_runtime()
    teacher_mode = require_selected_teacher_mode(context.config)
    current_launch = capture_launch_invocation(
        launch.argv,
        executable=launch.executable,
        config_path=launch.config_path,
        expected_config=context.config,
    )
    if current_launch != launch:
        raise RuntimeError("Phase 1 profile launch identity drift")
    run_dir = Path(context.run_dir).absolute()
    if run_dir.exists() or run_dir.is_symlink():
        raise FileExistsError(
            f"fresh Phase 1 profile output already exists: {run_dir}"
        )
    execution_identity = capture_profile_execution_identity(
        "serial_baseline",
        launch=current_launch,
        expected_config=context.config,
        context_digest=current_provenance.digest,
    )
    create_fresh_run_dir_exclusive(run_dir)
    receipt = _execute_serial_baseline_profile(
        context,
        student_preflight=student_preflight,
        teacher_mode=teacher_mode,
    )
    if not isinstance(receipt, ProfileReceipt):
        raise TypeError("Phase 1 profile executor returned an invalid receipt")
    final_launch = capture_launch_invocation(
        launch.argv,
        executable=launch.executable,
        config_path=launch.config_path,
        expected_config=context.config,
    )
    final_provenance = build_provenance(context.config)
    if final_launch != current_launch:
        raise RuntimeError("Phase 1 profile launch identity drifted during the run")
    if not _same_provenance(final_provenance, current_provenance) or not (
        _same_provenance(final_provenance, context.provenance)
    ):
        raise RuntimeError("Phase 1 profile provenance drifted during the run")
    final_identity = capture_profile_execution_identity(
        "serial_baseline",
        launch=final_launch,
        expected_config=context.config,
        context_digest=final_provenance.digest,
    )
    if final_identity != execution_identity:
        raise RuntimeError("Phase 1 profile execution identity drifted during the run")
    return publish_profile_receipt_atomic(
        run_dir,
        receipt,
        context_digest=context.provenance.digest,
        execution_identity=execution_identity,
    )


def run_phase1(
    context: RunContext,
    *,
    resume: Path | None = None,
    launch: LaunchInvocation | None = None,
) -> Phase1Result:
    """Run or strictly resume both complete Phase-1 JSONL epochs."""

    validate_phase1_environment()
    _validate_context(context)
    validate_runtime(context.config, require_cuda=True)
    current_provenance = build_provenance(context.config)
    if not _same_provenance(current_provenance, context.provenance):
        raise RuntimeError(
            "Phase 1 context provenance drift: expected "
            f"{current_provenance.digest}, got {context.provenance.digest}"
        )
    student_preflight = preflight_static_student_runtime()
    teacher_mode = require_selected_teacher_mode(context.config)
    require_three_gpu_production_admission(context.config)
    run_dir = Path(context.run_dir).absolute()
    rolling_checkpoint = run_dir / context.config.checkpoint.rolling_filename
    deferred_manifest = run_dir / DEFERRED_MANIFEST_NAME

    checkpoint: CheckpointState | None = None
    if resume is None:
        if not isinstance(launch, LaunchInvocation):
            raise TypeError("fresh Phase 1 requires an explicit LaunchInvocation")
        if run_dir.exists() or run_dir.is_symlink():
            raise FileExistsError(f"fresh Phase 1 run directory already exists: {run_dir}")
    else:
        if launch is not None:
            raise RuntimeError("Phase 1 resume must preserve the initial launch bundle")
        resume_path = Path(resume).absolute()
        if resume_path != rolling_checkpoint:
            raise RuntimeError(
                f"Phase 1 resume requires the exact rolling checkpoint {rolling_checkpoint}, "
                f"got {resume_path}"
            )
        if run_dir.is_symlink() or not run_dir.is_dir():
            raise FileNotFoundError(f"Phase 1 resume directory is missing or unsafe: {run_dir}")
        checkpoint = load_checkpoint_strict(resume_path, context.provenance)
        cursor = checkpoint.cursor
        if (
            cursor.phase != "phase1"
            or cursor.epoch_index not in {0, 1, 2}
            or cursor.target_shard_index != -1
            or (cursor.epoch_index == 2 and cursor.physical_row != -1)
        ):
            raise RuntimeError(f"Phase 1 resume cursor is invalid: {cursor!r}")

    tokenizer = _load_official_tokenizer(context.config)
    eval_prompts = _load_phase1_eval_prompts(context.config, tokenizer)
    if checkpoint is None:
        estimate = estimate_epoch_tokens(
            context.config.paths.structured_corpus,
            tokenizer,
            sample_count=context.config.schedule.census_sample_rows,
        )
        if estimate.estimated_epoch_eligible_tokens <= 0:
            raise RuntimeError("Phase 1 sample estimated zero eligible short tokens")
        verify_persisted_census(
            context.config.paths.structured_corpus, tokenizer, estimate
        )
        scheduler = TokenCosineScheduler(
            estimate.estimated_epoch_eligible_tokens,
            context.config.schedule.warmup_fraction,
            context.config.optimizer.peak_lr,
            context.config.schedule.final_lr_fraction,
        )
        cursor = TrainingCursor("phase1", 0, -1, -1, 0, 0, 0)
        elapsed_base = 0.0
        student = _build_initialized_student(context.config, None)
        if run_dir.exists() or run_dir.is_symlink():
            raise FileExistsError(
                f"fresh Phase 1 run directory appeared during preflight: {run_dir}"
            )
        create_fresh_run_dir_exclusive(run_dir)
        publish_launch_bundle_atomic(
            run_dir,
            context.config,
            context.provenance,
            launch,
            corpus_estimate=_corpus_estimate_payload(estimate),
        )
        write_deferred_manifest_atomic(deferred_manifest, (), context.provenance)
    else:
        estimate = _corpus_estimate_from_checkpoint(checkpoint.corpus_estimate)
        verify_persisted_census(
            context.config.paths.structured_corpus, tokenizer, estimate
        )
        scheduler = TokenCosineScheduler(
            estimate.estimated_epoch_eligible_tokens,
            context.config.schedule.warmup_fraction,
            context.config.optimizer.peak_lr,
            context.config.schedule.final_lr_fraction,
        )
        try:
            scheduler.load_state_dict(checkpoint.scheduler)
        except Exception as error:
            raise RuntimeError(
                f"failed validating Phase 1 scheduler checkpoint state: {error}"
            ) from error
        reconcile_phase1_deferred_artifacts(
            deferred_manifest,
            context.provenance,
            cursor,
        )
        verify_deferred_manifest(deferred_manifest, context.provenance)
        elapsed_base = checkpoint.elapsed_seconds
        student = _build_initialized_student(context.config, None)
        verify_launch_bundle(
            run_dir,
            expected_config=context.config,
            expected_provenance=context.provenance,
            expected_corpus_estimate=_corpus_estimate_payload(estimate),
            require_live_process=False,
        )
    if scheduler.last_tokens != cursor.global_eligible_tokens:
        raise RuntimeError("Phase 1 scheduler/cursor token drift")
    if cursor.phase_eligible_tokens != cursor.global_eligible_tokens:
        raise RuntimeError("Phase 1 global and phase token counts must match")
    _audit_no_phase1_parquet(run_dir)
    for label, path in (
        ("Phase 1 metric output", run_dir / TRAINING_METRICS_NAME),
        ("Phase 1 training TensorBoard output", run_dir / "tensorboard" / "training"),
        ("Phase 1 periodic TensorBoard output", run_dir / "tensorboard" / "periodic"),
        ("Phase 1 rolling checkpoint", rolling_checkpoint),
        ("Phase 1 epoch checkpoint", run_dir / PHASE1_EPOCH0_CHECKPOINT_NAME),
        ("Phase 1 complete checkpoint", run_dir / PHASE1_COMPLETE_CHECKPOINT_NAME),
        ("Phase 1 OOB report", run_dir / PHASE1_OOB_NAME),
    ):
        _require_no_symlink_ancestors(path, label)

    device = _require_cuda_device()
    student.to(device)
    student.train()
    compiled_student = compile_static_student(student, preflight=student_preflight)
    parameters = _trainable_parameters(student)
    optimizer = _build_optimizer(context.config, parameters)
    if checkpoint is None:
        scheduler.apply(optimizer, 0)
    else:
        try:
            student.load_state_dict(checkpoint.model, strict=True)
            optimizer.load_state_dict(checkpoint.optimizer)
        except Exception as error:
            raise RuntimeError(f"failed restoring Phase 1 training state: {error}") from error
        _validate_optimizer_moments(
            optimizer,
            parameters,
            require_initialized=cursor.optimizer_steps > 0,
            expected_steps=cursor.optimizer_steps,
        )
        _restore_rng_states(checkpoint.rng_states)

    accumulation = TokenWeightedAccumulator(
        context.config.schedule.valid_tokens_per_step,
        context.config.optimizer.grad_clip,
    )
    metric_publisher = _TrainingMetricPublisher(
        run_dir,
        context.provenance,
        purge_step=(0 if resume is None else cursor.global_eligible_tokens + 1),
    )
    if resume is not None:
        metric_publisher.reconcile(cursor.global_eligible_tokens)
    row_counts_by_epoch = {0: 0, 1: 0}
    last_rows_by_epoch = {0: -1, 1: -1}
    test_rows_by_epoch = _new_test_row_trace()
    publications: list[Phase1Publication] = []
    pending_boundary: Boundary | None = None
    last_processed_row = cursor.physical_row
    started = time.monotonic()

    def elapsed_seconds() -> float:
        elapsed = elapsed_base + (time.monotonic() - started)
        if not math.isfinite(elapsed) or elapsed < 0:
            raise RuntimeError("Phase 1 elapsed time is invalid")
        return elapsed

    def checkpoint_factory(boundary: Boundary) -> CheckpointState:
        if accumulation.valid_positions != 0:
            raise RuntimeError("Phase 1 checkpoint requested with pending gradients")
        state = CheckpointState(
            model=student.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            cursor=cursor,
            provenance=context.provenance,
            rng_states=_capture_rng_states(),
            elapsed_seconds=elapsed_seconds(),
            corpus_estimate=_corpus_estimate_payload(estimate),
            projected_total_tokens=scheduler.total_tokens,
            next_milestone_tokens=_next_milestone(cursor.global_eligible_tokens),
            tensorboard_purge_step=boundary.global_tokens,
            publication_boundary=boundary,
        )
        return state

    def ensure_immutable_boundary(state: CheckpointState) -> None:
        boundary = state.publication_boundary
        if boundary is None:
            raise RuntimeError("Phase 1 immutable checkpoint lacks publication boundary")
        kinds = set(boundary.kind.split("+"))
        if "epoch" in kinds and state.cursor.epoch_index == 1:
            ensure_checkpoint_exclusive(
                state, run_dir / PHASE1_EPOCH0_CHECKPOINT_NAME
            )
        if "phase_complete" in kinds:
            ensure_checkpoint_exclusive(
                state, run_dir / PHASE1_COMPLETE_CHECKPOINT_NAME
            )

    periodic = PublicationCoordinator(
        run_dir=run_dir,
        provenance=context.provenance,
        checkpoint_factory=checkpoint_factory,
        tensorboard_writer_factory=lambda purge_step: _make_summary_writer(
            run_dir / "tensorboard" / "periodic", purge_step
        ),
    )

    def publish(boundary: Boundary, fleet: LingPinnedTeacherFleet) -> None:
        if accumulation.valid_positions != 0:
            raise RuntimeError("Phase 1 publication attempted with pending gradients")
        periodic.publish(
            boundary,
            lambda ignored: _evaluate_live_pinned(
                student,
                eval_prompts,
                fleet,
                tokenizer.bos_token_id,
            ),
            pending_gradients=0,
            after_checkpoint=ensure_immutable_boundary,
        )
        publications.append(Phase1Publication(boundary, 0))

    def optimizer_step(*, force: bool, physical_row: int) -> tuple[float, int]:
        nonlocal cursor
        pending_eligible = accumulation.eligible_tokens
        if pending_eligible <= 0:
            raise RuntimeError("Phase 1 optimizer step has no eligible tokens")
        next_global = cursor.global_eligible_tokens + pending_eligible
        learning_rate = scheduler.apply(optimizer, next_global)
        result = accumulation.step(optimizer, parameters, force=force)
        if result.eligible_tokens != pending_eligible:
            raise RuntimeError("Phase 1 accumulator eligible-token drift")
        cursor = TrainingCursor(
            phase="phase1",
            epoch_index=cursor.epoch_index,
            physical_row=physical_row,
            target_shard_index=-1,
            global_eligible_tokens=next_global,
            phase_eligible_tokens=cursor.phase_eligible_tokens + result.eligible_tokens,
            optimizer_steps=cursor.optimizer_steps + 1,
        )
        if cursor.phase_eligible_tokens != cursor.global_eligible_tokens:
            raise RuntimeError("Phase 1 optimizer cursor token drift")
        return learning_rate, result.gradient_norm

    try:
        if require_selected_teacher_mode(context.config) != teacher_mode:
            raise RuntimeError("Phase 1 Teacher admission drift")
        with _phase1_pinned_fleet_context(
            _launch_phase1_pinned_fleet(
                config_path=run_dir / "resolved_config.json",
                run_dir=run_dir,
                student_device=device,
                provenance=context.provenance,
                cursor=cursor,
                dummy_token_id=tokenizer.bos_token_id,
            )
        ) as fleet:
            if resume is not None:
                if checkpoint is None:
                    raise RuntimeError("Phase 1 resume checkpoint disappeared")
                ensure_immutable_boundary(checkpoint)
                periodic.reconcile_and_repair(
                    lambda ignored: _evaluate_live_pinned(
                        student,
                        eval_prompts,
                        fleet,
                        tokenizer.bos_token_id,
                    )
                )
            while cursor.epoch_index < context.config.schedule.epochs:
                epoch_index = cursor.epoch_index
                batches = iter(
                    iter_phase1_batches(
                        context.config.paths.structured_corpus,
                        tokenizer,
                        cursor,
                        deferred_manifest_path=deferred_manifest,
                        provenance=context.provenance,
                        dummy_id=tokenizer.bos_token_id,
                    )
                )
                for (
                    submitted,
                    submitted_at,
                    is_last_batch,
                    is_window_last,
                ) in _iter_pinned_phase1_batches(
                    fleet,
                    batches,
                    dummy_token_id=tokenizer.bos_token_id,
                ):
                    consumed = fleet.consume_next(submitted.batch_id)
                    teacher_seconds = time.perf_counter() - submitted_at
                    if not math.isfinite(teacher_seconds) or teacher_seconds < 0:
                        raise RuntimeError(
                            "Phase 1 pinned Teacher elapsed time is invalid"
                        )
                    cpu_batch = consumed.cpu_batch
                    if cpu_batch.epoch_index != epoch_index:
                        raise RuntimeError("Phase 1 data iterator epoch drift")
                    step = _run_pinned_training_step(
                        fleet,
                        consumed,
                        compiled_student=compiled_student,
                        device=device,
                        accumulation=accumulation,
                    )
                    batch = step.batch
                    output = step.output
                    report = step.report
                    try:
                        metrics: dict[str, object] = dict(report.metrics)
                        last_processed_row = cpu_batch.last_row
                        row_counts_by_epoch[epoch_index] += len(cpu_batch.spans)
                        if cpu_batch.spans:
                            last_rows_by_epoch[epoch_index] = cpu_batch.spans[-1].physical_row
                            if test_rows_by_epoch is not None:
                                test_rows_by_epoch[epoch_index].extend(
                                    span.physical_row for span in cpu_batch.spans
                                )
                        learning_rate = float(optimizer.param_groups[0]["lr"])
                        gradient_norm: float | None = None
                        step_boundary: Boundary | None = None
                        before_step_tokens = cursor.global_eligible_tokens
                        if accumulation.ready:
                            learning_rate, gradient_norm = optimizer_step(
                                force=False, physical_row=last_processed_row
                            )
                            previous_milestone = _next_milestone(before_step_tokens)
                            if cursor.global_eligible_tokens >= previous_milestone:
                                step_boundary = Boundary(
                                    "milestone",
                                    cursor.global_eligible_tokens,
                                    cursor.optimizer_steps,
                                )
                        observed_tokens = (
                            cursor.global_eligible_tokens + accumulation.eligible_tokens
                        )
                        allocated, reserved = _cuda_memory(device)
                        fifo_snapshot = fleet.pipeline.fifo.snapshot()
                        metrics.update(
                            {
                                "optimization/learning_rate": learning_rate,
                                "performance/teacher_target_seconds": teacher_seconds,
                                "performance/student_forward_seconds": step.forward_seconds,
                                "performance/loss_backward_seconds": step.backward_seconds,
                                "memory/allocated_bytes": allocated,
                                "memory/reserved_bytes": reserved,
                                "fifo/depth": fifo_snapshot.depth,
                                "fifo/max_depth": fifo_snapshot.max_depth,
                                "fifo/max_reorder_depth": fifo_snapshot.max_reorder_depth,
                                "fifo/producer_0_reservations": (
                                    fifo_snapshot.producer_reservations[0]
                                ),
                                "fifo/producer_1_reservations": (
                                    fifo_snapshot.producer_reservations[1]
                                ),
                                "fifo/student_empty_waits": (
                                    fifo_snapshot.student_empty_waits
                                ),
                                "progress/global_eligible_tokens": observed_tokens,
                                "progress/phase_eligible_tokens": observed_tokens,
                                "progress/optimizer_steps": cursor.optimizer_steps,
                            }
                        )
                        if gradient_norm is not None:
                            metrics["optimization/gradient_norm"] = gradient_norm
                        metric_publisher.publish(
                            global_tokens=observed_tokens,
                            optimizer_steps=cursor.optimizer_steps,
                            eligible_tokens=batch.eligible_count,
                            elapsed_seconds=elapsed_seconds(),
                            metrics=metrics,
                        )
                        if step_boundary is not None:
                            pending_boundary = step_boundary
                        if (
                            is_window_last
                            and not is_last_batch
                            and pending_boundary is not None
                        ):
                            publish(pending_boundary, fleet)
                            pending_boundary = None
                    finally:
                        del report
                        del output
                        del step
                        del batch

                verify_persisted_census(
                    context.config.paths.structured_corpus, tokenizer, estimate
                )
                if accumulation.valid_positions:
                    before_step_tokens = cursor.global_eligible_tokens
                    optimizer_step(force=True, physical_row=last_processed_row)
                    previous_milestone = _next_milestone(before_step_tokens)
                    if cursor.global_eligible_tokens >= previous_milestone:
                        pending_boundary = Boundary(
                            "milestone",
                            cursor.global_eligible_tokens,
                            cursor.optimizer_steps,
                        )
                if cursor.phase_eligible_tokens <= 0:
                    raise RuntimeError("Phase 1 completed an epoch with zero eligible tokens")
                next_epoch = epoch_index + 1
                cursor = TrainingCursor(
                    phase="phase1",
                    epoch_index=next_epoch,
                    physical_row=-1,
                    target_shard_index=-1,
                    global_eligible_tokens=cursor.global_eligible_tokens,
                    phase_eligible_tokens=cursor.phase_eligible_tokens,
                    optimizer_steps=cursor.optimizer_steps,
                )
                kind = "epoch" if next_epoch == 1 else "phase_complete"
                eof_boundary = Boundary(
                    kind, cursor.global_eligible_tokens, cursor.optimizer_steps
                )
                boundary = (
                    eof_boundary
                    if pending_boundary is None
                    else coalesce_boundaries((pending_boundary, eof_boundary))
                )
                pending_boundary = None
                publish(boundary, fleet)
                verify_deferred_manifest(deferred_manifest, context.provenance)
    finally:
        periodic_writer = periodic.tensorboard_writer
        if periodic_writer is not None:
            periodic_writer.flush()
            close_periodic = getattr(periodic_writer, "close", None)
            if callable(close_periodic):
                close_periodic()
        metric_publisher.close()

    if cursor != TrainingCursor(
        "phase1",
        2,
        -1,
        -1,
        cursor.global_eligible_tokens,
        cursor.global_eligible_tokens,
        cursor.optimizer_steps,
    ):
        raise RuntimeError(f"Phase 1 complete cursor drift: {cursor!r}")
    complete_checkpoint = run_dir / PHASE1_COMPLETE_CHECKPOINT_NAME
    if complete_checkpoint.is_symlink() or not complete_checkpoint.is_file():
        raise FileNotFoundError(
            f"Phase 1 complete checkpoint is missing or unsafe: {complete_checkpoint}"
        )
    oob_report = _run_phase1_oob(
        student,
        tokenizer,
        eval_prompts,
        run_dir / PHASE1_OOB_NAME,
        context.provenance,
        complete_checkpoint=complete_checkpoint,
        max_context=context.config.student.max_context,
    )
    _audit_no_phase1_parquet(run_dir)
    return Phase1Result(
        cursor=cursor,
        actual_tokens=cursor.phase_eligible_tokens,
        optimizer_steps=cursor.optimizer_steps,
        row_counts_by_epoch=row_counts_by_epoch,
        last_rows_by_epoch=last_rows_by_epoch,
        test_rows_by_epoch=test_rows_by_epoch,
        publications=tuple(publications),
        corpus_estimate=estimate,
        rolling_checkpoint=rolling_checkpoint,
        complete_checkpoint=complete_checkpoint,
        deferred_manifest=deferred_manifest,
        oob_report=oob_report,
    )


__all__ = [
    "DEFERRED_MANIFEST_NAME",
    "LogicalTeacherRequest",
    "Phase1Publication",
    "Phase1Result",
    "logical_teacher_requests",
    "run_phase1",
    "run_phase1_profile",
    "validate_phase1_environment",
    "verify_persisted_census",
]
