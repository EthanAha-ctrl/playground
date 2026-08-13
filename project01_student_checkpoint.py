#!/usr/bin/env python3
"""Atomic checkpoints and strict metrics for Project 01 student training."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterator, Mapping

import torch
from torch.utils.tensorboard import SummaryWriter

from project01_periodic_eval import (
    PERIODIC_EVAL_FIELDS,
    validate_periodic_eval_metrics,
)
from project01_distillation_contract import (
    HIDDEN_OBJECTIVE,
    ROUTER_TEACHER_LAYERS,
)
from project01_student_config import UNIFIED_PHASE1_PROFILE_NAME


CHECKPOINT_SCHEMA_VERSION = 5
ROUTER_STATUS = "deferred"
FIXED_PROFILES = frozenset(
    {UNIFIED_PHASE1_PROFILE_NAME, "local_100m", "server_350m", "full_10b"}
)
METRIC_FIELDS = frozenset(
    {
        "step",
        "phase",
        "objective",
        "global_eligible_tokens",
        "phase_eligible_tokens",
        "physical_tokens",
        "sequence_count",
        "total_loss",
        "hidden_mse",
        "hidden_cosine_loss",
        "hidden_cosine_similarity",
        "router_mse",
        "router_cosine_loss",
        "router_cosine_similarity",
        "final_output_mse",
        "final_output_cosine_loss",
        "final_output_cosine_similarity",
        "learning_rate",
        "gradient_norm",
        "tokens_per_second",
        "elapsed_seconds",
        "gpu_memory_allocated_mib",
        "gpu_memory_reserved_mib",
        "embedding_changed_fraction",
        "attention_changed_fraction",
        "ffn_changed_fraction",
        "rmsnorm_changed_fraction",
    }
    | {
        f"router_teacher_layer_{layer}_mse"
        for layer in ROUTER_TEACHER_LAYERS
    }
    | {
        f"router_teacher_layer_{layer}_cosine_similarity"
        for layer in ROUTER_TEACHER_LAYERS
    }
)
TENSORBOARD_SCALARS = {
    "loss/total": "total_loss",
    "loss/hidden_mse": "hidden_mse",
    "loss/hidden_cosine_loss": "hidden_cosine_loss",
    "alignment/hidden_cosine_similarity": "hidden_cosine_similarity",
    "loss/router_mse": "router_mse",
    "loss/router_cosine_loss": "router_cosine_loss",
    "alignment/router_cosine_similarity": "router_cosine_similarity",
    "loss/final_output_mse": "final_output_mse",
    "loss/final_output_cosine_loss": "final_output_cosine_loss",
    "alignment/final_output_cosine_similarity": "final_output_cosine_similarity",
    "optimization/learning_rate": "learning_rate",
    "optimization/gradient_norm": "gradient_norm",
    "performance/tokens_per_second": "tokens_per_second",
    "memory/allocated_mib": "gpu_memory_allocated_mib",
    "memory/reserved_mib": "gpu_memory_reserved_mib",
    "progress/optimizer_step": "step",
    **{
        f"loss/router_teacher_layer_{layer}_mse": f"router_teacher_layer_{layer}_mse"
        for layer in ROUTER_TEACHER_LAYERS
    },
    **{
        f"alignment/router_teacher_layer_{layer}_cosine_similarity": (
            f"router_teacher_layer_{layer}_cosine_similarity"
        )
        for layer in ROUTER_TEACHER_LAYERS
    },
}
PERIODIC_TENSORBOARD_SCALARS = {
    "eval/teacher_entropy": "teacher_entropy",
    "eval/student_entropy": "student_entropy",
    "eval/top1_agreement": "top1_agreement",
    "eval/hidden_mse": "hidden_mse",
    "eval/hidden_cosine_similarity": "hidden_cosine_similarity",
    "eval/router_mse": "router_mse",
    "eval/router_cosine_similarity": "router_cosine_similarity",
    "eval/final_output_mse": "final_output_mse",
    "eval/final_output_cosine_similarity": "final_output_cosine_similarity",
    **{
        f"eval/router_teacher_layer_{layer}_mse": f"router_teacher_layer_{layer}_mse"
        for layer in ROUTER_TEACHER_LAYERS
    },
    **{
        f"eval/router_teacher_layer_{layer}_cosine_similarity": (
            f"router_teacher_layer_{layer}_cosine_similarity"
        )
        for layer in ROUTER_TEACHER_LAYERS
    },
}


@dataclasses.dataclass(frozen=True)
class TrainingCursor:
    phase: str
    global_eligible_tokens: int
    phase_eligible_tokens: int
    structured_physical_row: int
    reasoning_physical_row: int

    def validate(self) -> None:
        if self.phase not in {
            "short_structured",
            "short_complete",
            "long_reasoning",
            "long_complete",
        }:
            raise ValueError(f"invalid checkpoint phase: {self.phase!r}")
        if self.global_eligible_tokens < 0 or self.phase_eligible_tokens < 0:
            raise ValueError("checkpoint token counters must be nonnegative")
        if self.structured_physical_row < -1 or self.reasoning_physical_row < -1:
            raise ValueError("checkpoint physical-row cursors must be at least -1")


def _walk_tensors(value: Any) -> Iterator[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, Mapping):
        for nested in value.values():
            yield from _walk_tensors(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            yield from _walk_tensors(nested)


@dataclasses.dataclass(frozen=True)
class CheckpointState:
    model_state: dict[str, torch.Tensor]
    optimizer_state: dict[str, Any]
    scheduler_state: dict[str, int | float]
    cursor: TrainingCursor
    profile_name: str
    provenance: dict[str, str]
    software_versions: dict[str, str]
    deferred_manifest_sha256: str | None = None
    target_manifest_sha256: str | None = None
    pending_gradient_positions: int = 0

    def optimizer_tensors(self) -> tuple[torch.Tensor, ...]:
        moments: list[torch.Tensor] = []
        states = self.optimizer_state.get("state")
        if not isinstance(states, Mapping):
            return ()
        for state in states.values():
            if not isinstance(state, Mapping):
                continue
            for name in ("exp_avg", "exp_avg_sq"):
                tensor = state.get(name)
                if isinstance(tensor, torch.Tensor):
                    moments.append(tensor)
        return tuple(moments)

    def validate(self) -> None:
        self.cursor.validate()
        if self.profile_name not in FIXED_PROFILES:
            raise ValueError(f"unknown checkpoint profile: {self.profile_name!r}")
        if not self.model_state or any(not isinstance(key, str) for key in self.model_state):
            raise ValueError("checkpoint model_state must be a nonempty string-keyed dictionary")
        for name, tensor in self.model_state.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"model_state[{name!r}] is not a tensor")
            if tensor.is_floating_point() and tensor.dtype != torch.bfloat16:
                raise TypeError(f"model_state[{name!r}] must be BF16, got {tensor.dtype}")
        optimizer_moments = self.optimizer_tensors()
        if not optimizer_moments:
            raise ValueError("checkpoint optimizer_state contains no Adam moments")
        for tensor in optimizer_moments:
            if tensor.is_floating_point() and tensor.dtype != torch.bfloat16:
                raise TypeError(f"optimizer floating state must be BF16, got {tensor.dtype}")
        expected_scheduler_keys = {
            "global_eligible_tokens",
            "optimizer_steps",
            "elapsed_seconds",
        }
        if set(self.scheduler_state) != expected_scheduler_keys:
            raise ValueError(
                "checkpoint scheduler_state keys must be exactly "
                f"{sorted(expected_scheduler_keys)}"
            )
        global_tokens = self.scheduler_state["global_eligible_tokens"]
        optimizer_steps = self.scheduler_state["optimizer_steps"]
        elapsed_seconds = self.scheduler_state["elapsed_seconds"]
        if type(global_tokens) is not int or global_tokens != self.cursor.global_eligible_tokens:
            raise ValueError("checkpoint scheduler_state global tokens differ from cursor")
        if type(optimizer_steps) is not int or optimizer_steps < 0:
            raise ValueError("checkpoint scheduler_state optimizer_steps must be nonnegative")
        if (
            not isinstance(elapsed_seconds, (int, float))
            or isinstance(elapsed_seconds, bool)
            or not math.isfinite(float(elapsed_seconds))
            or elapsed_seconds < 0
        ):
            raise ValueError("checkpoint scheduler_state elapsed_seconds must be finite and nonnegative")
        if not self.provenance or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in self.provenance.items()
        ):
            raise ValueError("checkpoint provenance must be a nonempty string mapping")
        if not self.software_versions or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in self.software_versions.items()
        ):
            raise ValueError("checkpoint software_versions must be a nonempty string mapping")
        if (
            not isinstance(self.pending_gradient_positions, int)
            or isinstance(self.pending_gradient_positions, bool)
            or self.pending_gradient_positions != 0
        ):
            raise ValueError("checkpoint must not contain pending gradient positions")
        sha256_pattern = re.compile(r"[0-9a-f]{64}")
        for name, value in (
            ("deferred manifest", self.deferred_manifest_sha256),
            ("target manifest", self.target_manifest_sha256),
        ):
            if value is not None and (
                not isinstance(value, str) or sha256_pattern.fullmatch(value) is None
            ):
                raise ValueError(f"checkpoint {name} SHA-256 is invalid")
        if self.cursor.phase in {"long_reasoning", "long_complete"}:
            if self.deferred_manifest_sha256 is None:
                raise ValueError("checkpoint deferred manifest SHA-256 is required")
        if self.cursor.phase in {"long_reasoning", "long_complete"}:
            if self.target_manifest_sha256 is None:
                raise ValueError("checkpoint target manifest SHA-256 is required")


def _checkpoint_payload(state: CheckpointState) -> dict[str, Any]:
    state.validate()
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "router_status": ROUTER_STATUS,
        "model_state": state.model_state,
        "optimizer_state": state.optimizer_state,
        "scheduler_state": state.scheduler_state,
        "cursor": dataclasses.asdict(state.cursor),
        "profile_name": state.profile_name,
        "provenance": state.provenance,
        "software_versions": state.software_versions,
        "deferred_manifest_sha256": state.deferred_manifest_sha256,
        "target_manifest_sha256": state.target_manifest_sha256,
        "pending_gradient_positions": state.pending_gradient_positions,
    }


def save_checkpoint_atomic(path: Path, state: CheckpointState) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"stale checkpoint temporary file exists: {temporary}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _checkpoint_payload(state)
    with temporary.open("xb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def save_short_rolling_checkpoint_atomic(path: Path, state: CheckpointState) -> None:
    if state.cursor.phase != "short_structured":
        raise ValueError("short rolling checkpoint phase must be 'short_structured'")
    save_checkpoint_atomic(path, state)


def load_checkpoint_strict(
    path: Path,
    expected_provenance: Mapping[str, str],
) -> CheckpointState:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint is missing: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"stale checkpoint temporary file exists: {temporary}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    expected_keys = {
        "schema_version",
        "router_status",
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "cursor",
        "profile_name",
        "provenance",
        "software_versions",
        "deferred_manifest_sha256",
        "target_manifest_sha256",
        "pending_gradient_positions",
    }
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise RuntimeError("checkpoint top-level schema is invalid")
    if payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise RuntimeError(
            f"unsupported checkpoint schema version: {payload['schema_version']!r}"
        )
    if payload["router_status"] != ROUTER_STATUS:
        raise RuntimeError(
            f"checkpoint router_status must be {ROUTER_STATUS!r}, got {payload['router_status']!r}"
        )
    if payload["provenance"] != dict(expected_provenance):
        raise RuntimeError(
            "checkpoint provenance mismatch: expected "
            f"{dict(expected_provenance)!r}, got {payload['provenance']!r}"
        )
    cursor_payload = payload["cursor"]
    if not isinstance(cursor_payload, dict) or set(cursor_payload) != {
        field.name for field in dataclasses.fields(TrainingCursor)
    }:
        raise RuntimeError("checkpoint cursor schema is invalid")
    state = CheckpointState(
        model_state=payload["model_state"],
        optimizer_state=payload["optimizer_state"],
        scheduler_state=payload["scheduler_state"],
        cursor=TrainingCursor(**cursor_payload),
        profile_name=payload["profile_name"],
        provenance=payload["provenance"],
        software_versions=payload["software_versions"],
        deferred_manifest_sha256=payload["deferred_manifest_sha256"],
        target_manifest_sha256=payload["target_manifest_sha256"],
        pending_gradient_positions=payload["pending_gradient_positions"],
    )
    state.validate()
    return state


def changed_fraction(before: torch.Tensor, after: torch.Tensor) -> float:
    if before.dtype != torch.bfloat16 or after.dtype != torch.bfloat16:
        raise TypeError("BF16 update probe received a non-BF16 tensor")
    if before.shape != after.shape:
        raise ValueError("BF16 update probe tensors have different shapes")
    if before.numel() == 0:
        raise ValueError("BF16 update probe tensor is empty")
    return float((before != after).float().mean().item())


@dataclasses.dataclass
class UpdateStallGuard:
    max_zero_steps: int = 3
    consecutive_zero_steps: int = 0

    def observe(self, changed_fractions: Mapping[str, float]) -> None:
        if self.max_zero_steps <= 0:
            raise ValueError("max_zero_steps must be positive")
        if not changed_fractions:
            raise ValueError("changed_fractions must not be empty")
        if any(
            not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or value < 0.0
            or value > 1.0
            for value in changed_fractions.values()
        ):
            raise ValueError("changed fractions must be finite values in [0, 1]")
        if all(float(value) == 0.0 for value in changed_fractions.values()):
            self.consecutive_zero_steps += 1
        else:
            self.consecutive_zero_steps = 0
        if self.consecutive_zero_steps >= self.max_zero_steps:
            raise RuntimeError(
                f"BF16 parameters had zero updates for three consecutive optimizer steps: "
                f"{dict(changed_fractions)}"
            )


class JsonlMetricWriter:
    def __init__(self, path: Path, *, resume: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if resume:
            if not self.path.is_file():
                raise FileNotFoundError(f"metrics file cannot be resumed: {self.path}")
            mode = "a"
        else:
            if self.path.exists():
                raise FileExistsError(f"refusing to overwrite metrics file: {self.path}")
            mode = "x"
        self._handle = self.path.open(mode, encoding="utf-8")

    def write(self, metrics: Mapping[str, Any]) -> None:
        if self._handle.closed:
            raise RuntimeError("metrics writer is closed")
        _validate_metrics(metrics)
        self._handle.write(
            json.dumps(dict(metrics), sort_keys=True, separators=(",", ":")) + "\n"
        )
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> "JsonlMetricWriter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _validate_metrics(metrics: Mapping[str, Any]) -> None:
    unknown = set(metrics) - METRIC_FIELDS
    if unknown:
        raise ValueError(f"metrics contain unknown fields: {sorted(unknown)}")
    for key, value in metrics.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise FloatingPointError(f"metric {key!r} is non-finite: {value}")
        if not isinstance(value, (str, int, float)) or isinstance(value, bool):
            raise TypeError(f"metric {key!r} has unsupported value {value!r}")
    if "objective" in metrics and metrics["objective"] != HIDDEN_OBJECTIVE:
        raise ValueError(
            f"metric objective must be {HIDDEN_OBJECTIVE!r}, got {metrics['objective']!r}"
        )


class TensorBoardMetricWriter:
    def __init__(self, log_dir: Path, *, purge_step: int | None = None) -> None:
        self.log_dir = Path(log_dir)
        if purge_step is not None and (
            type(purge_step) is not int or purge_step < 0
        ):
            raise ValueError("TensorBoard purge_step must be a nonnegative integer")
        self._writer = SummaryWriter(
            log_dir=str(self.log_dir),
            max_queue=1,
            purge_step=purge_step,
        )
        self._closed = False

    def write(self, metrics: Mapping[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("TensorBoard writer is closed")
        _validate_metrics(metrics)
        required = {"objective", "global_eligible_tokens"} | set(
            TENSORBOARD_SCALARS.values()
        )
        missing = required - set(metrics)
        if missing:
            raise ValueError(f"TensorBoard metrics are missing fields: {sorted(missing)}")
        if metrics["objective"] != HIDDEN_OBJECTIVE:
            raise ValueError(
                f"TensorBoard objective must be {HIDDEN_OBJECTIVE!r}, "
                f"got {metrics['objective']!r}"
            )
        global_step = metrics["global_eligible_tokens"]
        if not isinstance(global_step, int) or isinstance(global_step, bool) or global_step < 0:
            raise TypeError("TensorBoard global_eligible_tokens must be a nonnegative integer")
        for tag, field in TENSORBOARD_SCALARS.items():
            self._writer.add_scalar(tag, metrics[field], global_step)
        self._writer.flush()

    def write_periodic_eval(self, metrics: Mapping[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("TensorBoard writer is closed")
        row = validate_periodic_eval_metrics(metrics)
        if set(row) != set(PERIODIC_EVAL_FIELDS):
            raise RuntimeError("periodic evaluation validation returned an invalid schema")
        global_step = row["global_eligible_tokens"]
        for tag, field in PERIODIC_TENSORBOARD_SCALARS.items():
            self._writer.add_scalar(tag, row[field], global_step)
        self._writer.flush()

    def close(self) -> None:
        if not self._closed:
            self._writer.flush()
            self._writer.close()
            self._closed = True

    def __enter__(self) -> "TensorBoardMetricWriter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
