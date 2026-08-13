#!/usr/bin/env python3
"""Strict checked-in configuration contracts for Project01 student training."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from project01_distillation_contract import HIDDEN_OBJECTIVE


@dataclasses.dataclass(frozen=True)
class StudentArchitecture:
    layers: int = 15
    hidden_size: int = 2_816
    q_heads: int = 16
    local_kv_heads: int = 8
    full_kv_heads: int = 2
    local_head_dim: int = 256
    full_head_dim: int = 512
    intermediate_size: int = 2_112
    vocab_size: int = 262_144
    max_physical_tokens: int = 131_072
    short_max_sequence_tokens: int = 8_192
    sliding_window: int = 1_024


@dataclasses.dataclass(frozen=True)
class TrainingProfile:
    name: str
    phase1_schedule_tokens: int
    reasoning_tokens: int
    rolling_checkpoint_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.phase1_schedule_tokens + self.reasoning_tokens


@dataclasses.dataclass(frozen=True)
class OptimizerConfig:
    name: str
    peak_lr: float
    betas: tuple[float, float]
    eps: float
    weight_decay: float
    grad_clip_norm: float


@dataclasses.dataclass(frozen=True)
class ScheduleConfig:
    warmup_fraction: float
    final_lr_fraction: float


@dataclasses.dataclass(frozen=True)
class PrecisionConfig:
    parameter_dtype: str
    gradient_dtype: str
    optimizer_moment_dtype: str
    loss_dtype: str


@dataclasses.dataclass(frozen=True)
class PipelineConfig:
    phase2_input_workers: int
    phase2_writer_workers: int
    phase2_max_inflight_targets: int
    phase3_verification_workers: int
    phase3_reader_workers: int
    phase3_max_prefetched_records: int


@dataclasses.dataclass(frozen=True)
class PathConfig:
    teacher_gguf: Path
    tokenizer_model: Path
    structured_corpus: Path
    reasoning_corpus: Path


@dataclasses.dataclass(frozen=True)
class Project01StudentConfig:
    profile: TrainingProfile
    architecture: StudentArchitecture
    optimizer: OptimizerConfig
    schedule: ScheduleConfig
    precision: PrecisionConfig
    pipeline: PipelineConfig
    paths: PathConfig
    hidden_objective: str


_ROOT_KEYS = frozenset(
    {
        "profile",
        "architecture",
        "optimizer",
        "schedule",
        "precision",
        "pipeline",
        "paths",
        "loss",
    }
)
_PIPELINE_KEYS = frozenset(field.name for field in dataclasses.fields(PipelineConfig))
_SECTION_KEYS = {
    "profile": frozenset(field.name for field in dataclasses.fields(TrainingProfile)),
    "architecture": frozenset(
        field.name for field in dataclasses.fields(StudentArchitecture)
    ),
    "optimizer": frozenset(field.name for field in dataclasses.fields(OptimizerConfig)),
    "schedule": frozenset(field.name for field in dataclasses.fields(ScheduleConfig)),
    "precision": frozenset(field.name for field in dataclasses.fields(PrecisionConfig)),
    "pipeline": _PIPELINE_KEYS,
    "paths": frozenset(field.name for field in dataclasses.fields(PathConfig)),
    "loss": frozenset({"hidden_objective"}),
}
_FIXED_PIPELINE = PipelineConfig(4, 4, 4, 4, 4, 4)
UNIFIED_PHASE1_PROFILE_NAME = "unified_phase1"
UNIFIED_PHASE1_CONFIG_PATH = Path("configs/project01_student_phase1.json")
_PROFILE_BUDGETS = {
    UNIFIED_PHASE1_PROFILE_NAME: (1_870_000_000, 0, 10_000_000),
    "local_100m": (50_000_000, 50_000_000, 10_000_000),
    "server_350m": (300_000_000, 50_000_000, 25_000_000),
    "full_10b": (8_571_428_571, 1_428_571_429, 100_000_000),
}


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be a JSON object")
    return value


def _reject_unknown(payload: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"{label} contains unknown keys: {sorted(unknown)}")


def _require_exact_keys(
    payload: Mapping[str, Any], expected: frozenset[str], label: str
) -> None:
    _reject_unknown(payload, expected, label)
    if set(payload) != expected:
        raise ValueError(f"{label} keys must be exactly {sorted(expected)}")


def _require_exact(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label} must be {expected!r}, got {actual!r}")


def load_student_config(path: Path) -> Project01StudentConfig:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"student config is missing: {path}")
    payload = _mapping(json.loads(path.read_text(encoding="utf-8")), "config")
    _require_exact_keys(payload, _ROOT_KEYS, "config")

    profile_payload = _mapping(payload["profile"], "profile")
    architecture_payload = _mapping(payload["architecture"], "architecture")
    optimizer_payload = _mapping(payload["optimizer"], "optimizer")
    schedule_payload = _mapping(payload["schedule"], "schedule")
    precision_payload = _mapping(payload["precision"], "precision")
    pipeline_payload = _mapping(payload["pipeline"], "pipeline")
    paths_payload = _mapping(payload["paths"], "paths")
    loss_payload = _mapping(payload["loss"], "loss")
    sections = {
        "profile": profile_payload,
        "architecture": architecture_payload,
        "optimizer": optimizer_payload,
        "schedule": schedule_payload,
        "precision": precision_payload,
        "pipeline": pipeline_payload,
        "paths": paths_payload,
        "loss": loss_payload,
    }
    for label, section_payload in sections.items():
        _require_exact_keys(section_payload, _SECTION_KEYS[label], label)

    profile = TrainingProfile(**profile_payload)
    expected_budget = _PROFILE_BUDGETS.get(profile.name)
    if expected_budget is None:
        raise ValueError(f"unknown fixed profile: {profile.name}")
    _require_exact(
        (
            profile.phase1_schedule_tokens,
            profile.reasoning_tokens,
            profile.rolling_checkpoint_tokens,
        ),
        expected_budget,
        "profile token budgets",
    )

    architecture = StudentArchitecture(**architecture_payload)
    _require_exact(architecture, StudentArchitecture(), "architecture")
    optimizer = OptimizerConfig(
        name=str(optimizer_payload["name"]),
        peak_lr=float(optimizer_payload["peak_lr"]),
        betas=tuple(float(value) for value in optimizer_payload["betas"]),
        eps=float(optimizer_payload["eps"]),
        weight_decay=float(optimizer_payload["weight_decay"]),
        grad_clip_norm=float(optimizer_payload["grad_clip_norm"]),
    )
    if optimizer.name != "AdamW":
        raise ValueError(f"optimizer.name must be AdamW, got {optimizer.name!r}")
    _require_exact(optimizer.peak_lr, 3e-4, "optimizer.peak_lr")
    _require_exact(optimizer.betas, (0.9, 0.95), "optimizer.betas")
    _require_exact(optimizer.eps, 1e-8, "optimizer.eps")
    _require_exact(optimizer.weight_decay, 0.01, "optimizer.weight_decay")
    _require_exact(optimizer.grad_clip_norm, 1.0, "optimizer.grad_clip_norm")

    schedule = ScheduleConfig(**schedule_payload)
    _require_exact(schedule, ScheduleConfig(0.02, 0.1), "schedule")
    precision = PrecisionConfig(**precision_payload)
    _require_exact(
        precision,
        PrecisionConfig("bfloat16", "bfloat16", "bfloat16", "float32"),
        "precision",
    )
    for name, value in pipeline_payload.items():
        if type(value) is not int or value <= 0:
            raise TypeError(f"pipeline.{name} must be a positive integer")
    pipeline = PipelineConfig(**pipeline_payload)
    if pipeline.phase2_writer_workers > pipeline.phase2_max_inflight_targets:
        raise ValueError("pipeline Phase 2 writers exceed the in-flight target bound")
    if pipeline.phase3_reader_workers > pipeline.phase3_max_prefetched_records:
        raise ValueError("pipeline Phase 3 readers exceed the prefetch bound")
    _require_exact(pipeline, _FIXED_PIPELINE, "pipeline")
    paths = PathConfig(**{key: Path(value) for key, value in paths_payload.items()})
    hidden_objective = str(loss_payload["hidden_objective"])
    _require_exact(
        hidden_objective,
        HIDDEN_OBJECTIVE,
        "loss.hidden_objective",
    )
    return Project01StudentConfig(
        profile=profile,
        architecture=architecture,
        optimizer=optimizer,
        schedule=schedule,
        precision=precision,
        pipeline=pipeline,
        paths=paths,
        hidden_objective=hidden_objective,
    )


def require_unified_phase1_profile(config: Project01StudentConfig) -> None:
    if config.profile.name != UNIFIED_PHASE1_PROFILE_NAME:
        raise ValueError(
            "short-distill requires the canonical unified_phase1 profile; "
            f"got {config.profile.name!r}"
        )


def _validate_paths(required: Mapping[str, Path]) -> dict[str, str]:
    missing = [f"{label}={path}" for label, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("missing Project01 runtime inputs: " + ", ".join(missing))
    return {label: str(path.resolve()) for label, path in required.items()}


def validate_phase1_runtime_inputs(config: Project01StudentConfig) -> dict[str, str]:
    return _validate_paths(
        {
            "teacher_gguf": config.paths.teacher_gguf,
            "tokenizer_model": config.paths.tokenizer_model,
            "structured_corpus": config.paths.structured_corpus,
        }
    )


def validate_runtime_inputs(config: Project01StudentConfig) -> dict[str, str]:
    return _validate_paths(
        {
            "teacher_gguf": config.paths.teacher_gguf,
            "tokenizer_model": config.paths.tokenizer_model,
            "structured_corpus": config.paths.structured_corpus,
            "reasoning_corpus": config.paths.reasoning_corpus,
        }
    )
