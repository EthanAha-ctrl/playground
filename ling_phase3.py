#!/usr/bin/env python3
"""Teacher-free replay of immutable native-BF16 Phase-2 trajectories."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import random
import shutil
import stat
import struct
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
from torch import Tensor, nn

from ling_checkpoint import (
    MILESTONE_INTERVAL_TOKENS,
    Boundary,
    CheckpointState,
    TokenCosineScheduler,
    TokenWeightedAccumulator,
    coalesce_boundaries,
    load_checkpoint_strict,
    load_checkpoint_strict_with_sha256,
    save_checkpoint_atomic,
)
from ling_contract import Provenance, RunContext, TrainingCursor, build_provenance, validate_runtime
from ling_loss import (
    AlignmentReport,
    TeacherTargets,
    alignment_loss,
    alignment_report_from_static,
)
from ling_static_student import (
    compile_static_student,
    pack_static_microbatch,
    preflight_static_student_runtime,
)
from ling_targets import (
    TARGET_MANIFEST_NAME,
    PrefetchStats,
    VerifiedManifest,
    iter_prefetched_targets,
    verify_target_manifest,
)


PHASE2_COMPLETION_RECEIPT_NAME = "phase2-completion.json"
PHASE2_RECEIPT_SCHEMA_VERSION = 2
PHASE2_TARGET_DIRECTORY = "targets"
EVAL_ORACLE_NAME = "eval-oracle.safetensors"
PHASE3_COMPLETE_CHECKPOINT_NAME = "phase3-complete.pt"
PHASE3_OOB_NAME = "phase3-oob.json"
PERIODIC_METRICS_NAME = "periodic_eval_metrics.jsonl"
PREFETCH_BOUND = 2
OOB_MAX_NEW_TOKENS = 256
BINDING_SCHEMA_VERSION = 1
VOCAB_SIZE = 157_184
EOG_TOKEN_ID = 156_895
_SHA256 = frozenset("0123456789abcdef")


def _integer(value: object, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{label} must be at least {minimum}, got {value}")
    return value


def _same_provenance(left: Provenance, right: Provenance) -> bool:
    return left.digest == right.digest and left.payload == right.payload


def _jsonable(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(child) for child in value]
    return value


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        _jsonable(value), ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise RuntimeError(f"failed hashing Phase 3 artifact {path}: {error}") from error
    return digest.hexdigest()


def _state_digest(value: object) -> str:
    digest = hashlib.sha256()

    def update(child: object) -> None:
        if child is None:
            digest.update(b"N")
        elif isinstance(child, bool):
            digest.update(b"B1" if child else b"B0")
        elif isinstance(child, int):
            digest.update(b"I" + str(child).encode() + b";")
        elif isinstance(child, float):
            if not math.isfinite(child):
                raise FloatingPointError("checkpoint state contains a non-finite float")
            digest.update(b"F" + struct.pack("!d", child))
        elif isinstance(child, str):
            encoded = child.encode("utf-8")
            digest.update(b"S" + len(encoded).to_bytes(8, "big") + encoded)
        elif isinstance(child, bytes):
            digest.update(b"Y" + len(child).to_bytes(8, "big") + child)
        elif isinstance(child, Path):
            update(str(child))
        elif isinstance(child, Tensor):
            tensor = child.detach().to(device="cpu").contiguous()
            raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            digest.update(b"T")
            update(str(tensor.dtype))
            update(tuple(tensor.shape))
            digest.update(len(raw).to_bytes(8, "big"))
            digest.update(raw)
        elif isinstance(child, np.ndarray):
            array = np.ascontiguousarray(child)
            digest.update(b"A")
            update(str(array.dtype))
            update(tuple(array.shape))
            raw = array.tobytes()
            digest.update(len(raw).to_bytes(8, "big"))
            digest.update(raw)
        elif isinstance(child, np.generic):
            update(child.item())
        elif dataclasses.is_dataclass(child) and not isinstance(child, type):
            digest.update(b"D")
            update(type(child).__qualname__)
            for field in dataclasses.fields(child):
                update(field.name)
                update(getattr(child, field.name))
        elif isinstance(child, Mapping):
            digest.update(b"M" + len(child).to_bytes(8, "big"))
            ordered: list[tuple[str, object, object]] = []
            for key, mapped in child.items():
                ordered.append((_state_digest(key), key, mapped))
            for _, key, mapped in sorted(ordered, key=lambda item: item[0]):
                update(key)
                update(mapped)
        elif isinstance(child, (tuple, list)):
            digest.update(b"Q" + len(child).to_bytes(8, "big"))
            for item in child:
                update(item)
        else:
            raise TypeError(
                f"unsupported checkpoint state value for digest: {type(child).__name__}"
            )

    update(value)
    return digest.hexdigest()


def _checkpoint_state_digest(state: object) -> str:
    fields = (
        "model",
        "optimizer",
        "scheduler",
        "cursor",
        "provenance",
        "rng_states",
        "elapsed_seconds",
        "corpus_estimate",
        "projected_total_tokens",
        "next_milestone_tokens",
        "tensorboard_purge_step",
        "publication_boundary",
    )
    missing = [name for name in fields if not hasattr(state, name)]
    if missing:
        raise RuntimeError(f"checkpoint state digest fields are missing: {missing!r}")
    return _state_digest({name: getattr(state, name) for name in fields})


def _is_digest(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in _SHA256 for character in value)
    )


def _absolute_without_symlinks(path: Path, label: str) -> Path:
    absolute = Path(path).absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current /= part
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            break
        except OSError as error:
            raise RuntimeError(f"failed inspecting {label} path {current}: {error}") from error
        if stat.S_ISLNK(metadata.st_mode):
            raise RuntimeError(f"{label} has a symlink ancestor: {current}")
    return absolute


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class Phase3CompletionReceipt:
    path: Path
    provenance: Provenance
    target_manifest_path: Path
    target_manifest_digest: str
    target_shard_count: int
    target_trajectory_ids: tuple[str, ...]
    oracle_manifest: object
    digest: str


@dataclass(frozen=True)
class Phase3ResumeBinding:
    checkpoint_state_digest: str
    phase1_checkpoint_sha256: str
    target_manifest_digest: str
    receipt_digest: str
    training_metrics: Mapping[str, float]

    def __post_init__(self) -> None:
        for name in (
            "checkpoint_state_digest",
            "phase1_checkpoint_sha256",
            "target_manifest_digest",
            "receipt_digest",
        ):
            if not _is_digest(getattr(self, name)):
                raise ValueError(f"Phase 3 binding {name} is invalid")
        object.__setattr__(self, "training_metrics", _metric_values(self.training_metrics))


@dataclass(frozen=True)
class Phase3TrainingState:
    student: nn.Module
    optimizer: Any
    scheduler: TokenCosineScheduler
    parameters: tuple[Tensor, ...]
    compiled_student: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.student, nn.Module):
            raise TypeError("Phase3TrainingState student must be torch.nn.Module")
        if not isinstance(self.scheduler, TokenCosineScheduler):
            raise TypeError("Phase3TrainingState scheduler must be TokenCosineScheduler")
        parameters = tuple(self.parameters)
        if not parameters or any(not isinstance(value, Tensor) for value in parameters):
            raise TypeError("Phase3TrainingState parameters must be nonempty tensors")
        if len({id(value) for value in parameters}) != len(parameters):
            raise RuntimeError("Phase3TrainingState parameters contain duplicates")
        object.__setattr__(self, "parameters", parameters)


@dataclass(frozen=True)
class Phase3Publication:
    boundary: Boundary
    pending_gradients: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.boundary, Boundary):
            raise TypeError("Phase3Publication boundary must be Boundary")
        if self.pending_gradients != 0:
            raise RuntimeError("Phase3 publications require an optimizer boundary")


@dataclass(frozen=True)
class Phase3Result:
    cursor: TrainingCursor
    consumed_trajectory_ids: tuple[str, ...]
    publications: tuple[Phase3Publication, ...]
    rolling_checkpoint: Path
    complete_checkpoint: Path
    oob_report: Path
    prefetch_maximum: int
    teacher_construct_count: int = 0

    def __post_init__(self) -> None:
        if self.cursor.phase != "complete":
            raise RuntimeError("Phase3Result requires a complete cursor")
        if self.teacher_construct_count != 0:
            raise RuntimeError("Phase 3 must never construct a teacher")
        if not self.consumed_trajectory_ids:
            raise RuntimeError("Phase 3 consumed no trajectories")
        if len(set(self.consumed_trajectory_ids)) != len(self.consumed_trajectory_ids):
            raise RuntimeError("Phase 3 consumed duplicate trajectories")
        _integer(self.prefetch_maximum, "Phase 3 prefetch maximum", minimum=1)


@runtime_checkable
class Phase3Runtime(Protocol):
    def validate_environment(self, context: RunContext) -> Provenance: ...

    def load_checkpoint(self, path: Path, provenance: Provenance) -> object: ...

    def verify_target_manifest(self, path: Path, provenance: Provenance) -> object: ...

    def verify_completion_receipt(
        self,
        path: Path,
        provenance: Provenance,
        manifest: object,
        eval_path: Path,
    ) -> object: ...

    def verify_eval_oracle(self, receipt: object, provenance: Provenance) -> object: ...

    def load_eval_prompts(self, context: RunContext) -> Sequence[object]: ...

    def preflight_student_runtime(self) -> None: ...

    def build_training_state(
        self, context: RunContext, checkpoint: object
    ) -> Phase3TrainingState: ...

    def verify_resume_binding(
        self,
        path: Path,
        checkpoint: object,
        phase1_checkpoint: object,
        manifest: object,
        receipt: object,
    ) -> object: ...

    def prepare_publication(self, boundary: Boundary, metrics: object) -> None: ...

    def iter_targets(self, manifest: object, bound: int) -> Iterator[object]: ...

    def forward_student(
        self, state: Phase3TrainingState, record: object
    ) -> AlignmentReport: ...

    def build_checkpoint_state(self, **values: object) -> object: ...

    def save_checkpoint(self, state: object, destination: Path) -> None: ...

    def ensure_complete_checkpoint(self, state: object, destination: Path) -> None: ...

    def evaluate(
        self, state: Phase3TrainingState, prompts: object, oracle: object
    ) -> Mapping[str, object]: ...

    def publication_status(self, boundary: Boundary) -> str: ...

    def publish_tensorboard(self, boundary: Boundary, metrics: object) -> None: ...

    def append_metrics(self, boundary: Boundary, metrics: object) -> None: ...

    def run_oob(
        self,
        state: Phase3TrainingState,
        prompts: object,
        destination: Path,
        provenance: Provenance,
    ) -> Path: ...


def _validate_phase1_complete(checkpoint: object, provenance: Provenance) -> None:
    cursor = getattr(checkpoint, "cursor", None)
    boundary = getattr(checkpoint, "publication_boundary", None)
    actual_provenance = getattr(checkpoint, "provenance", None)
    if not isinstance(cursor, TrainingCursor) or cursor != TrainingCursor(
        "phase1",
        2,
        -1,
        -1,
        cursor.global_eligible_tokens,
        cursor.global_eligible_tokens,
        cursor.optimizer_steps,
    ):
        raise RuntimeError(f"Phase 3 requires the Phase 1 complete checkpoint: {cursor!r}")
    if (
        not isinstance(boundary, Boundary)
        or "phase_complete" not in boundary.kind.split("+")
        or boundary.global_tokens != cursor.global_eligible_tokens
        or boundary.optimizer_steps != cursor.optimizer_steps
    ):
        raise RuntimeError("Phase 1 complete checkpoint boundary is invalid")
    if not isinstance(actual_provenance, Provenance) or not _same_provenance(
        actual_provenance, provenance
    ):
        raise RuntimeError("Phase 1 complete checkpoint provenance mismatch")


def _validate_resume(checkpoint: object, provenance: Provenance, shard_count: int) -> None:
    cursor = getattr(checkpoint, "cursor", None)
    boundary = getattr(checkpoint, "publication_boundary", None)
    actual_provenance = getattr(checkpoint, "provenance", None)
    if not isinstance(cursor, TrainingCursor):
        raise RuntimeError("Phase 3 resume checkpoint has no valid cursor")
    phase3_active = (
        cursor.phase == "phase3"
        and cursor.epoch_index == 0
        and -1 <= cursor.target_shard_index < shard_count
        and cursor.phase_eligible_tokens <= cursor.global_eligible_tokens
    )
    phase3_complete = (
        cursor.phase == "complete"
        and cursor.epoch_index == 1
        and cursor.physical_row == -1
        and cursor.target_shard_index == shard_count - 1
        and 0 < cursor.phase_eligible_tokens <= cursor.global_eligible_tokens
    )
    if not (phase3_active or phase3_complete):
        raise RuntimeError(f"Phase 3 resume cursor is invalid: {cursor!r}")
    if not isinstance(boundary, Boundary) or (
        boundary.global_tokens != cursor.global_eligible_tokens
        or boundary.optimizer_steps != cursor.optimizer_steps
    ):
        raise RuntimeError("Phase 3 resume must be an optimizer-boundary checkpoint")
    if not isinstance(actual_provenance, Provenance) or not _same_provenance(
        actual_provenance, provenance
    ):
        raise RuntimeError("Phase 3 resume checkpoint provenance mismatch")


_SCHEDULER_IMMUTABLE_FIELDS = frozenset(
    {
        "estimated_epoch_tokens",
        "total_tokens",
        "warmup_fraction",
        "warmup_tokens",
        "peak_lr",
        "final_fraction",
        "final_lr",
    }
)


@dataclass(frozen=True)
class _OptimizerCheckpointLayout:
    body_indices: tuple[int, ...]
    fp32_indices: tuple[int, ...]
    body_moment_shapes: tuple[tuple[int, ...], ...]
    fp32_moment_shapes: tuple[tuple[int, ...], ...]


def _canonical_body_optimizer_group(
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
) -> dict[str, object]:
    """Ask this pinned torch build for Phase 1's exact stock-AdamW group contract."""

    parameter = nn.Parameter(torch.zeros((), dtype=torch.bfloat16))
    optimizer = torch.optim.AdamW(
        (parameter,),
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        foreach=False,
        fused=False,
    )
    state = optimizer.state_dict()
    groups = state.get("param_groups")
    if not isinstance(groups, list) or len(groups) != 1 or not isinstance(
        groups[0], Mapping
    ):
        raise RuntimeError("canonical stock AdamW param_groups schema is invalid")
    group = dict(groups[0])
    if group.get("params") != [0]:
        raise RuntimeError("canonical stock AdamW parameter IDs are invalid")
    return group


def _validated_scheduler_lr(
    state: object,
    cursor: TrainingCursor,
    *,
    label: str,
) -> float:
    if not isinstance(state, Mapping):
        raise RuntimeError(f"{label} scheduler state is invalid")
    try:
        scheduler = TokenCosineScheduler(
            estimated_epoch_tokens=state["estimated_epoch_tokens"],
            warmup_fraction=state["warmup_fraction"],
            peak_lr=state["peak_lr"],
            final_fraction=state["final_fraction"],
        )
        scheduler.load_state_dict(state)
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"{label} scheduler state is invalid: {error}") from error
    if scheduler.last_tokens != cursor.global_eligible_tokens:
        raise RuntimeError(f"{label} scheduler dynamic last_tokens drift")
    return scheduler.lr(cursor.global_eligible_tokens)


def _validate_resume_against_phase1_manifest(
    checkpoint: object,
    phase1_checkpoint: object,
    manifest: object,
    *,
    valid_tokens_per_step: int,
    optimizer_betas: tuple[float, float],
    optimizer_eps: float,
    optimizer_weight_decay: float,
) -> None:
    cursor = getattr(checkpoint, "cursor", None)
    baseline = getattr(phase1_checkpoint, "cursor", None)
    if not isinstance(cursor, TrainingCursor) or not isinstance(
        baseline, TrainingCursor
    ):
        raise RuntimeError("Phase 3 resume/baseline cursor is invalid")
    if baseline.phase != "phase1" or baseline.epoch_index != 2:
        raise RuntimeError("Phase 3 resume Phase 1 baseline is incomplete")
    if _jsonable(getattr(checkpoint, "corpus_estimate", None)) != _jsonable(
        getattr(phase1_checkpoint, "corpus_estimate", None)
    ):
        raise RuntimeError("Phase 3 resume corpus estimate differs from Phase 1")
    if getattr(checkpoint, "projected_total_tokens", None) != getattr(
        phase1_checkpoint, "projected_total_tokens", None
    ):
        raise RuntimeError("Phase 3 resume projected total differs from Phase 1")
    scheduler = getattr(checkpoint, "scheduler", None)
    baseline_scheduler = getattr(phase1_checkpoint, "scheduler", None)
    if not isinstance(scheduler, Mapping) or not isinstance(
        baseline_scheduler, Mapping
    ):
        raise RuntimeError("Phase 3 resume scheduler state is invalid")
    if set(scheduler) != set(
        baseline_scheduler
    ) or not _SCHEDULER_IMMUTABLE_FIELDS.issubset(scheduler):
        raise RuntimeError("Phase 3 resume scheduler immutable schema drift")
    if any(
        scheduler[name] != baseline_scheduler[name]
        for name in _SCHEDULER_IMMUTABLE_FIELDS
    ):
        raise RuntimeError("Phase 3 resume scheduler immutable field drift")
    shards = tuple(getattr(manifest, "shards", ()))
    index = cursor.target_shard_index
    if not -1 <= index < len(shards):
        raise RuntimeError("Phase 3 resume target prefix index is invalid")
    prefix = shards[: index + 1]
    expected_phase_tokens = sum(
        _integer(getattr(shard, "eligible_count", None), "target eligible count")
        for shard in prefix
    )
    if cursor.phase_eligible_tokens != expected_phase_tokens:
        raise RuntimeError(
            "Phase 3 resume eligible-token prefix mismatch: expected "
            f"{expected_phase_tokens}, got {cursor.phase_eligible_tokens}"
        )
    expected_global = baseline.global_eligible_tokens + expected_phase_tokens
    if cursor.global_eligible_tokens != expected_global:
        raise RuntimeError(
            "Phase 3 resume global-token baseline mismatch: expected "
            f"{expected_global}, got {cursor.global_eligible_tokens}"
        )
    expected_row = (
        -1
        if cursor.phase == "complete" or index < 0
        else getattr(prefix[-1], "source_row")
    )
    if cursor.physical_row != expected_row:
        raise RuntimeError(
            f"Phase 3 resume source row mismatch: expected {expected_row}, got {cursor.physical_row}"
        )

    threshold = _integer(
        valid_tokens_per_step, "Phase 3 valid tokens per step", minimum=1
    )
    pending = 0
    phase_steps = 0
    for shard in prefix:
        pending += _integer(
            getattr(shard, "token_count", None),
            "target token count",
            minimum=1,
        )
        if pending >= threshold:
            phase_steps += 1
            pending = 0
    if cursor.phase == "complete" and pending:
        phase_steps += 1
        pending = 0
    if pending:
        raise RuntimeError("Phase 3 resume prefix does not end at an optimizer boundary")
    expected_steps = baseline.optimizer_steps + phase_steps
    if cursor.optimizer_steps != expected_steps:
        raise RuntimeError(
            "Phase 3 resume optimizer-step baseline mismatch: expected "
            f"{expected_steps}, got {cursor.optimizer_steps}"
        )

    baseline_lr = _validated_scheduler_lr(
        baseline_scheduler,
        baseline,
        label="Phase 1 baseline",
    )
    resume_lr = _validated_scheduler_lr(
        scheduler,
        cursor,
        label="Phase 3 resume",
    )
    baseline_optimizer_layout = _validate_checkpoint_optimizer_state(
        getattr(phase1_checkpoint, "optimizer", None),
        expected_steps=baseline.optimizer_steps,
        expected_lr=baseline_lr,
        expected_betas=optimizer_betas,
        expected_eps=optimizer_eps,
        expected_weight_decay=optimizer_weight_decay,
        label="Phase 1 baseline",
    )
    _validate_checkpoint_optimizer_state(
        getattr(checkpoint, "optimizer", None),
        expected_steps=cursor.optimizer_steps,
        expected_lr=resume_lr,
        expected_betas=optimizer_betas,
        expected_eps=optimizer_eps,
        expected_weight_decay=optimizer_weight_decay,
        expected_layout=baseline_optimizer_layout,
        label="Phase 3 resume",
    )


def _validate_checkpoint_optimizer_state(
    optimizer: object,
    *,
    expected_steps: int,
    expected_lr: float,
    expected_betas: tuple[float, float],
    expected_eps: float,
    expected_weight_decay: float,
    label: str,
    expected_layout: _OptimizerCheckpointLayout | None = None,
) -> _OptimizerCheckpointLayout:
    expected = {"schema_version", "body_indices", "fp32_indices", "body", "fp32"}
    if not isinstance(optimizer, Mapping) or set(optimizer) != expected:
        raise RuntimeError(f"{label} checkpoint optimizer schema drift")
    if (
        type(optimizer["schema_version"]) is not int
        or optimizer["schema_version"] != 1
    ):
        raise RuntimeError(f"{label} checkpoint optimizer version drift")

    def validate_indices(value: object, child_name: str) -> tuple[int, ...]:
        if not isinstance(value, tuple) or any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0
            for index in value
        ):
            raise RuntimeError(
                f"{label} checkpoint optimizer {child_name} partition drift"
            )
        if len(set(value)) != len(value):
            raise RuntimeError(
                f"{label} checkpoint optimizer {child_name} partition drift"
            )
        return value

    body_indices = validate_indices(optimizer["body_indices"], "body")
    fp32_indices = validate_indices(optimizer["fp32_indices"], "fp32")
    covered_indices = set(body_indices) | set(fp32_indices)
    if set(body_indices) & set(fp32_indices) or covered_indices != set(
        range(len(body_indices) + len(fp32_indices))
    ):
        raise RuntimeError(f"{label} checkpoint optimizer partition drift")
    if not body_indices and not fp32_indices:
        raise RuntimeError(f"{label} checkpoint optimizer partition is empty")

    partitions = (body_indices, fp32_indices)
    if expected_layout is not None and partitions != (
        expected_layout.body_indices,
        expected_layout.fp32_indices,
    ):
        raise RuntimeError(
            f"{label} checkpoint optimizer partition differs from Phase 1 baseline"
        )

    expected_common = {
        "lr": float(expected_lr),
        "betas": tuple(float(beta) for beta in expected_betas),
        "eps": float(expected_eps),
        "weight_decay": float(expected_weight_decay),
    }
    canonical_body_group = _canonical_body_optimizer_group(**expected_common)
    steps: list[int] = []
    child_shapes: dict[str, tuple[tuple[int, ...], ...]] = {}
    for child_name, indices in (("body", body_indices), ("fp32", fp32_indices)):
        child = optimizer[child_name]
        if not indices:
            if child is not None:
                raise RuntimeError(
                    f"{label} checkpoint optimizer {child_name} presence drift"
                )
            child_shapes[child_name] = ()
            continue
        if not isinstance(child, Mapping) or set(child) != {"state", "param_groups"}:
            raise RuntimeError(
                f"{label} checkpoint optimizer {child_name} schema drift"
            )
        groups = child["param_groups"]
        if not isinstance(groups, list) or len(groups) != 1:
            raise RuntimeError(
                f"{label} checkpoint optimizer {child_name} param_groups must be "
                "a single-item list"
            )
        group = groups[0]
        expected_group = (
            canonical_body_group
            if child_name == "body"
            else {**expected_common, "params": [0]}
        )
        group_fields = set(expected_group)
        if not isinstance(group, Mapping) or set(group) != group_fields:
            raise RuntimeError(
                f"{label} checkpoint optimizer {child_name} param_groups schema drift"
            )
        parameter_ids = group["params"]
        expected_parameter_ids = list(range(len(indices)))
        if (
            not isinstance(parameter_ids, list)
            or any(
                isinstance(parameter_id, bool) or not isinstance(parameter_id, int)
                for parameter_id in parameter_ids
            )
            or len(set(parameter_ids)) != len(parameter_ids)
            or parameter_ids != expected_parameter_ids
        ):
            raise RuntimeError(
                f"{label} checkpoint optimizer {child_name} parameter IDs drift"
            )
        for name, expected_value in expected_group.items():
            if name == "params":
                continue
            actual_value = group[name]
            valid_type = type(actual_value) is type(expected_value)
            if isinstance(expected_value, tuple):
                valid_type = valid_type and all(
                    type(actual) is type(expected)
                    for actual, expected in zip(
                        actual_value, expected_value, strict=False
                    )
                )
            if not valid_type or actual_value != expected_value:
                display = "learning rate" if name == "lr" else name
                raise RuntimeError(
                    f"{label} checkpoint optimizer {child_name} {display} drift: "
                    f"expected {expected_value!r}, got {actual_value!r}"
                )

        states = child["state"]
        if not isinstance(states, Mapping) or any(
            isinstance(parameter_id, bool) or not isinstance(parameter_id, int)
            for parameter_id in states
        ):
            raise RuntimeError(
                f"{label} checkpoint optimizer {child_name} state parameter IDs drift"
            )
        expected_state_ids = set(expected_parameter_ids) if expected_steps else set()
        if set(states) != expected_state_ids:
            raise RuntimeError(
                f"{label} checkpoint optimizer {child_name} state parameter IDs drift"
            )
        moment_shapes: list[tuple[int, ...]] = []
        for parameter_id in expected_parameter_ids:
            if expected_steps == 0:
                break
            parameter_state = states[parameter_id]
            if not isinstance(parameter_state, Mapping) or set(parameter_state) != {
                "step",
                "exp_avg",
                "exp_avg_sq",
            }:
                raise RuntimeError(f"{label} checkpoint optimizer moment schema drift")
            step = parameter_state["step"]
            expected_step_dtype = (
                torch.float32 if child_name == "body" else torch.int64
            )
            if (
                not isinstance(step, Tensor)
                or step.shape != ()
                or step.device.type != "cpu"
                or step.dtype is not expected_step_dtype
            ):
                raise RuntimeError(f"{label} checkpoint optimizer step state drift")
            step_value = float(step.item())
            if (
                not math.isfinite(step_value)
                or step_value < 0
                or not step_value.is_integer()
            ):
                raise RuntimeError(f"{label} checkpoint optimizer step value drift")
            steps.append(int(step_value))
            for name in ("exp_avg", "exp_avg_sq"):
                moment = parameter_state[name]
                if (
                    not isinstance(moment, Tensor)
                    or moment.device.type != "cpu"
                    or moment.dtype is not torch.bfloat16
                    or not bool(torch.isfinite(moment).all().item())
                ):
                    raise RuntimeError(f"{label} checkpoint optimizer {name} drift")
            if (
                parameter_state["exp_avg"].shape
                != parameter_state["exp_avg_sq"].shape
            ):
                raise RuntimeError(
                    f"{label} checkpoint optimizer moment shape correspondence drift"
                )
            moment_shapes.append(tuple(parameter_state["exp_avg"].shape))
        child_shapes[child_name] = tuple(moment_shapes)
    if expected_steps != 0 and (not steps or set(steps) != {expected_steps}):
        raise RuntimeError(
            f"{label} checkpoint optimizer-step baseline drift: expected "
            f"{expected_steps}, got {sorted(set(steps))}"
        )
    layout = _OptimizerCheckpointLayout(
        body_indices=body_indices,
        fp32_indices=fp32_indices,
        body_moment_shapes=child_shapes["body"],
        fp32_moment_shapes=child_shapes["fp32"],
    )
    if expected_layout is not None and (
        layout.body_moment_shapes != expected_layout.body_moment_shapes
        or layout.fp32_moment_shapes != expected_layout.fp32_moment_shapes
    ):
        raise RuntimeError(
            f"{label} checkpoint optimizer moments differ from Phase 1 baseline"
        )
    return layout


def _validate_preflight_bindings(
    manifest: object,
    receipt: object,
    oracle: object,
    prompts: Sequence[object],
    eval_oracle: Path,
    provenance: Provenance,
) -> None:
    if getattr(manifest, "status", None) != "complete":
        raise RuntimeError("Phase 3 target manifest is not complete")
    manifest_provenance = getattr(manifest, "provenance", None)
    if not isinstance(manifest_provenance, Provenance) or not _same_provenance(
        manifest_provenance, provenance
    ):
        raise RuntimeError("Phase 3 target manifest provenance mismatch")
    shards = tuple(getattr(manifest, "shards", ()))
    if not shards:
        raise RuntimeError("Phase 3 target manifest contains no trajectories")
    expected_sequences = tuple(range(len(shards)))
    if tuple(getattr(shard, "sequence_number", None) for shard in shards) != expected_sequences:
        raise RuntimeError("Phase 3 target manifest sequence is not continuous")
    trajectory_ids = tuple(getattr(shard, "trajectory_id", None) for shard in shards)
    if (
        getattr(receipt, "target_manifest_digest", None)
        != getattr(manifest, "digest", None)
        or tuple(getattr(receipt, "target_trajectory_ids", ())) != trajectory_ids
    ):
        raise RuntimeError("Phase 3 completion receipt does not bind the target manifest")
    receipt_provenance = getattr(receipt, "provenance", None)
    if not isinstance(receipt_provenance, Provenance) or not _same_provenance(
        receipt_provenance, provenance
    ):
        raise RuntimeError("Phase 3 completion receipt provenance mismatch")
    oracle_manifest = getattr(receipt, "oracle_manifest", None)
    oracle_path = getattr(oracle_manifest, "path", None)
    if Path(oracle_path) != Path(eval_oracle).absolute():
        raise RuntimeError("Phase 3 eval oracle path differs from the completion receipt")
    if getattr(oracle, "manifest", None) != oracle_manifest:
        raise RuntimeError("Phase 3 verified oracle identity differs from its receipt")
    prompt_values = tuple(prompts)
    if len(prompt_values) != 100 or getattr(oracle, "prompt_count", None) != 100:
        raise RuntimeError("Phase 3 requires exactly 100 fixed eval/OOB prompts")
    prompt_ids = tuple(getattr(prompt, "prompt_id", None) for prompt in prompt_values)
    if prompt_ids != tuple(getattr(oracle_manifest, "prompt_ids", ())):
        raise RuntimeError("Phase 3 fixed prompt IDs differ from the eval oracle")
    oracle_targets = tuple(getattr(oracle, "prompts", ()))
    terminal_logits = tuple(getattr(oracle, "terminal_logits", ()))
    if len(oracle_targets) != 100 or len(terminal_logits) != 100:
        raise RuntimeError("Phase 3 verified oracle tensor count is incomplete")
    for index, (prompt, target) in enumerate(
        zip(prompt_values, oracle_targets, strict=True)
    ):
        token_ids = getattr(target, "token_ids", None)
        if not isinstance(token_ids, Tensor) or tuple(token_ids.tolist()) != tuple(
            getattr(prompt, "token_ids", ())
        ):
            raise RuntimeError(f"Phase 3 eval prompt token identity drift at index {index}")


def _metric_values(values: Mapping[str, object]) -> dict[str, float]:
    if not isinstance(values, Mapping) or not values:
        raise TypeError("Phase 3 metrics must be a nonempty mapping")
    result: dict[str, float] = {}
    for name, value in values.items():
        if not isinstance(name, str) or not name or "teacher_layer" in name:
            raise ValueError(f"invalid Phase 3 generic metric name: {name!r}")
        if isinstance(value, Tensor):
            if value.numel() != 1:
                raise ValueError(f"Phase 3 metric {name} must be scalar")
            value = value.detach().float().cpu().item()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"Phase 3 metric {name} must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise FloatingPointError(f"Phase 3 metric {name} is non-finite")
        result[name] = number
    return dict(sorted(result.items()))


def _next_milestone(global_tokens: int) -> int:
    return (
        global_tokens // MILESTONE_INTERVAL_TOKENS + 1
    ) * MILESTONE_INTERVAL_TOKENS


def _validate_record(record: object, shard: object, provenance: Provenance) -> None:
    for name in ("sequence_number", "trajectory_id", "token_count", "eligible_count"):
        if getattr(record, name, None) != getattr(shard, name, None):
            raise RuntimeError(
                f"Phase 3 target record/manifest {name} mismatch at sequence "
                f"{getattr(shard, 'sequence_number', None)}"
            )
    if not hasattr(record, "provenance"):
        raise RuntimeError("Phase 3 target record provenance is missing")
    record_provenance = record.provenance
    if not isinstance(record_provenance, Provenance) or not _same_provenance(
        record_provenance, provenance
    ):
        raise RuntimeError("Phase 3 target record provenance mismatch")


def run_phase3(
    context: RunContext,
    phase1_checkpoint: Path,
    target_manifest: Path,
    eval_oracle: Path,
    *,
    resume: Path | None,
    runtime: Phase3Runtime | None = None,
    prefetch_bound: int = PREFETCH_BOUND,
) -> Phase3Result:
    """Verify every immutable input, then consume every trajectory without a teacher."""

    if not isinstance(context, RunContext):
        raise TypeError("run_phase3 context must be RunContext")
    if not isinstance(context.provenance, Provenance):
        raise TypeError("run_phase3 context provenance must be Provenance")
    bound = _integer(prefetch_bound, "Phase 3 prefetch bound", minimum=1)
    active: Phase3Runtime = ProductionPhase3Runtime() if runtime is None else runtime

    # This entire block is deliberately before student construction or CUDA allocation.
    actual_provenance = active.validate_environment(context)
    if not _same_provenance(actual_provenance, context.provenance):
        raise RuntimeError("Phase 3 runtime provenance differs from its RunContext")
    phase1_state = active.load_checkpoint(Path(phase1_checkpoint), context.provenance)
    _validate_phase1_complete(phase1_state, context.provenance)
    manifest = active.verify_target_manifest(Path(target_manifest), context.provenance)
    receipt = active.verify_completion_receipt(
        Path(context.run_dir) / PHASE2_COMPLETION_RECEIPT_NAME,
        context.provenance,
        manifest,
        Path(eval_oracle).absolute(),
    )
    oracle = active.verify_eval_oracle(receipt, context.provenance)
    prompts = tuple(active.load_eval_prompts(context))
    _validate_preflight_bindings(
        manifest, receipt, oracle, prompts, Path(eval_oracle), context.provenance
    )

    shards = tuple(getattr(manifest, "shards"))
    checkpoint = phase1_state
    resume_binding: object | None = None
    if resume is None:
        cursor = TrainingCursor(
            "phase3",
            0,
            -1,
            -1,
            phase1_state.cursor.global_eligible_tokens,
            0,
            phase1_state.cursor.optimizer_steps,
        )
    else:
        resume_path = Path(resume).absolute()
        expected_resume = Path(context.run_dir).absolute() / context.config.checkpoint.rolling_filename
        if resume_path != expected_resume:
            raise RuntimeError(
                f"Phase 3 resume requires the exact rolling checkpoint {expected_resume}, "
                f"got {resume_path}"
            )
        checkpoint = active.load_checkpoint(resume_path, context.provenance)
        _validate_resume_against_phase1_manifest(
            checkpoint,
            phase1_state,
            manifest,
            valid_tokens_per_step=context.config.schedule.valid_tokens_per_step,
            optimizer_betas=tuple(context.config.optimizer.betas),
            optimizer_eps=context.config.optimizer.eps,
            optimizer_weight_decay=context.config.optimizer.weight_decay,
        )
        _validate_resume(checkpoint, context.provenance, len(shards))
        resume_binding = active.verify_resume_binding(
            resume_path,
            checkpoint,
            phase1_state,
            manifest,
            receipt,
        )
        cursor = checkpoint.cursor

    active.preflight_student_runtime()
    state = active.build_training_state(context, checkpoint)
    if state.scheduler.last_tokens != cursor.global_eligible_tokens:
        raise RuntimeError("Phase 3 scheduler/cursor token drift")
    accumulation = TokenWeightedAccumulator(
        context.config.schedule.valid_tokens_per_step,
        context.config.optimizer.grad_clip,
    )
    state.optimizer.zero_grad(set_to_none=True)
    rolling_checkpoint = (
        Path(context.run_dir).absolute() / context.config.checkpoint.rolling_filename
    )
    complete_checkpoint = Path(context.run_dir).absolute() / PHASE3_COMPLETE_CHECKPOINT_NAME
    oob_report = Path(context.run_dir).absolute() / PHASE3_OOB_NAME
    elapsed_base = float(getattr(checkpoint, "elapsed_seconds"))
    started = time.monotonic()
    publications: list[Phase3Publication] = []
    consumed: list[str] = []
    pending_boundary: Boundary | None = None
    latest_metrics: dict[str, float] = {
        "progress/global_eligible_tokens": float(cursor.global_eligible_tokens),
        "progress/phase_eligible_tokens": float(cursor.phase_eligible_tokens),
        "progress/optimizer_steps": float(cursor.optimizer_steps),
    }

    def checkpoint_payload(boundary: Boundary) -> object:
        if accumulation.valid_positions:
            raise RuntimeError("Phase 3 checkpoint requested with pending gradients")
        elapsed = elapsed_base + time.monotonic() - started
        if not math.isfinite(elapsed) or elapsed < 0:
            raise RuntimeError("Phase 3 elapsed time is invalid")
        return active.build_checkpoint_state(
            model=state.student.state_dict(),
            optimizer=state.optimizer.state_dict(),
            scheduler=state.scheduler.state_dict(),
            cursor=cursor,
            provenance=context.provenance,
            rng_states=_capture_rng_states(),
            elapsed_seconds=elapsed,
            corpus_estimate=getattr(phase1_state, "corpus_estimate"),
            projected_total_tokens=getattr(phase1_state, "projected_total_tokens"),
            next_milestone_tokens=_next_milestone(cursor.global_eligible_tokens),
            tensorboard_purge_step=boundary.global_tokens,
            publication_boundary=boundary,
        )

    def publish(boundary: Boundary) -> None:
        active.prepare_publication(boundary, latest_metrics)
        checkpoint_state = checkpoint_payload(boundary)
        active.save_checkpoint(checkpoint_state, rolling_checkpoint)
        if "phase_complete" in boundary.kind.split("+"):
            active.save_checkpoint(checkpoint_state, complete_checkpoint)
        eval_metrics = _metric_values(active.evaluate(state, prompts, oracle))
        metrics = dict(latest_metrics)
        metrics.update(eval_metrics)
        metrics = _metric_values(metrics)
        active.publish_tensorboard(boundary, metrics)
        active.append_metrics(boundary, metrics)
        publications.append(Phase3Publication(boundary))

    if resume is not None:
        resume_boundary = getattr(checkpoint, "publication_boundary", None)
        if not isinstance(resume_boundary, Boundary):
            raise RuntimeError("Phase 3 resume checkpoint has no publication boundary")
        resume_training_metrics = _metric_values(
            getattr(resume_binding, "training_metrics", None)
        )
        active.prepare_publication(resume_boundary, resume_training_metrics)
        if cursor.phase == "complete":
            active.ensure_complete_checkpoint(checkpoint, complete_checkpoint)
        publication_status = active.publication_status(resume_boundary)
        if publication_status == "missing":
            repaired_metrics = dict(resume_training_metrics)
            repaired_metrics.update(
                _metric_values(active.evaluate(state, prompts, oracle))
            )
            repaired_metrics = _metric_values(repaired_metrics)
            active.publish_tensorboard(resume_boundary, repaired_metrics)
            active.append_metrics(resume_boundary, repaired_metrics)
        elif publication_status != "complete":
            raise RuntimeError(
                f"Phase 3 resume publication status is invalid: {publication_status!r}"
            )

    if cursor.phase == "complete":
        result_oob = active.run_oob(
            state, prompts, oob_report, context.provenance
        )
        if Path(result_oob) != oob_report or not oob_report.is_file():
            raise RuntimeError("Phase 3 OOB report was not durably published")
        return Phase3Result(
            cursor=cursor,
            consumed_trajectory_ids=tuple(
                getattr(shard, "trajectory_id") for shard in shards
            ),
            publications=tuple(publications),
            rolling_checkpoint=rolling_checkpoint,
            complete_checkpoint=complete_checkpoint,
            oob_report=oob_report,
            prefetch_maximum=1,
        )

    def optimizer_step(*, force: bool, shard_index: int, source_row: int) -> None:
        nonlocal cursor, latest_metrics, pending_boundary
        pending_tokens = accumulation.eligible_tokens
        if pending_tokens <= 0:
            raise RuntimeError("Phase 3 optimizer step has zero eligible tokens")
        before = cursor.global_eligible_tokens
        after = before + pending_tokens
        learning_rate = state.scheduler.apply(state.optimizer, after)
        step = accumulation.step(state.optimizer, state.parameters, force=force)
        if step.eligible_tokens != pending_tokens:
            raise RuntimeError("Phase 3 accumulator eligible-token drift")
        cursor = TrainingCursor(
            "phase3",
            0,
            source_row,
            shard_index,
            after,
            cursor.phase_eligible_tokens + step.eligible_tokens,
            cursor.optimizer_steps + 1,
        )
        latest_metrics.update(
            {
                "optimization/learning_rate": learning_rate,
                "optimization/gradient_norm": step.gradient_norm,
                "progress/global_eligible_tokens": float(cursor.global_eligible_tokens),
                "progress/phase_eligible_tokens": float(cursor.phase_eligible_tokens),
                "progress/optimizer_steps": float(cursor.optimizer_steps),
            }
        )
        if after >= _next_milestone(before):
            pending_boundary = Boundary("milestone", after, cursor.optimizer_steps)

    next_expected = 0
    for record in active.iter_targets(manifest, bound):
        if next_expected >= len(shards):
            raise RuntimeError("Phase 3 target iterator yielded an unlisted trajectory")
        shard = shards[next_expected]
        _validate_record(record, shard, context.provenance)
        next_expected += 1
        if record.sequence_number <= cursor.target_shard_index:
            continue
        if pending_boundary is not None:
            publish(pending_boundary)
            pending_boundary = None
        report = active.forward_student(state, record)
        if not isinstance(report, AlignmentReport):
            raise TypeError("Phase 3 compiled Student must return AlignmentReport")
        valid_positions = _integer(
            int(getattr(record, "valid_mask").sum().item()),
            "Phase 3 record valid positions",
            minimum=1,
        )
        eligible_tokens = _integer(
            int((getattr(record, "valid_mask") & getattr(record, "eligible_mask")).sum().item()),
            "Phase 3 record eligible tokens",
            minimum=1,
        )
        accumulation.backward(report.total, valid_positions, eligible_tokens)
        latest_metrics = _metric_values(report.metrics)
        consumed.append(record.trajectory_id)
        if accumulation.ready:
            optimizer_step(
                force=False,
                shard_index=record.sequence_number,
                source_row=getattr(shard, "source_row"),
            )

    if next_expected != len(shards):
        raise RuntimeError(
            f"Phase 3 target iterator ended early: verified {next_expected}/{len(shards)}"
        )
    if accumulation.valid_positions:
        last = shards[-1]
        optimizer_step(
            force=True,
            shard_index=getattr(last, "sequence_number"),
            source_row=getattr(last, "source_row"),
        )
    if not consumed and cursor.target_shard_index < len(shards) - 1:
        raise RuntimeError("Phase 3 consumed no new target trajectories")
    if cursor.target_shard_index != len(shards) - 1:
        raise RuntimeError("Phase 3 did not finish the complete target manifest")
    cursor = TrainingCursor(
        "complete",
        1,
        -1,
        len(shards) - 1,
        cursor.global_eligible_tokens,
        cursor.phase_eligible_tokens,
        cursor.optimizer_steps,
    )
    complete_boundary = Boundary(
        "phase_complete", cursor.global_eligible_tokens, cursor.optimizer_steps
    )
    final_boundary = (
        complete_boundary
        if pending_boundary is None
        else coalesce_boundaries((pending_boundary, complete_boundary))
    )
    publish(final_boundary)
    result_oob = active.run_oob(
        state, prompts, oob_report, context.provenance
    )
    if Path(result_oob) != oob_report or not oob_report.is_file():
        raise RuntimeError("Phase 3 OOB report was not durably published")
    return Phase3Result(
        cursor=cursor,
        consumed_trajectory_ids=tuple(consumed),
        publications=tuple(publications),
        rolling_checkpoint=rolling_checkpoint,
        complete_checkpoint=complete_checkpoint,
        oob_report=oob_report,
        prefetch_maximum=max(
            1,
            int(getattr(active, "prefetch_maximum", min(bound, len(shards)))),
        ),
    )


def _capture_rng_states() -> dict[str, object]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": tuple(torch.cuda.get_rng_state_all()),
    }


def _restore_rng_states(states: Mapping[str, object]) -> None:
    if set(states) != {"python", "numpy", "torch_cpu", "torch_cuda"}:
        raise RuntimeError("Phase 3 RNG checkpoint schema drift")
    try:
        random.setstate(states["python"])
        np.random.set_state(states["numpy"])
        torch.set_rng_state(states["torch_cpu"])
        cuda_states = states["torch_cuda"]
        if torch.cuda.is_available():
            if not isinstance(cuda_states, (tuple, list)):
                raise TypeError("CUDA RNG states must be a sequence")
            torch.cuda.set_rng_state_all(tuple(cuda_states))
        elif cuda_states:
            raise RuntimeError("checkpoint contains CUDA RNG states without CUDA")
    except Exception as error:
        raise RuntimeError(f"failed restoring Phase 3 RNG state: {error}") from error


def _binding_path(checkpoint: Path) -> Path:
    return Path(checkpoint).with_name(Path(checkpoint).name + ".phase3-binding.json")


def _binding_temporary(checkpoint: Path) -> Path:
    binding = _binding_path(checkpoint)
    return binding.with_name(binding.name + ".tmp")


def _binding_document(body: Mapping[str, object]) -> dict[str, object]:
    digest = hashlib.sha256(_canonical_bytes(body)).hexdigest()
    return {**dict(body), "digest": digest}


def _parse_binding_bytes(raw: bytes, label: str) -> dict[str, object]:
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"failed parsing {label}: {error}") from error
    if not isinstance(payload, dict) or "digest" not in payload:
        raise RuntimeError(f"{label} schema is invalid")
    digest = payload["digest"]
    body = {key: value for key, value in payload.items() if key != "digest"}
    if not _is_digest(digest) or hashlib.sha256(_canonical_bytes(body)).hexdigest() != digest:
        raise RuntimeError(f"{label} content digest mismatch")
    expected = {
        "schema_version",
        "provenance_digest",
        "checkpoint_state_digest",
        "checkpoint_boundary",
        "checkpoint_cursor",
        "phase1",
        "target_manifest",
        "completion_receipt",
        "eval_oracle",
        "training_metrics",
    }
    if set(body) != expected or body["schema_version"] != BINDING_SCHEMA_VERSION:
        raise RuntimeError(f"{label} body schema/version mismatch")
    if not _is_digest(body["checkpoint_state_digest"]):
        raise RuntimeError(f"{label} checkpoint state digest is invalid")
    _metric_values(body["training_metrics"])
    return payload


def _write_binding_temporary(checkpoint: Path, document: Mapping[str, object]) -> None:
    temporary = _binding_temporary(checkpoint)
    encoded = _canonical_bytes(document) + b"\n"
    if temporary.exists() or temporary.is_symlink():
        if temporary.is_symlink() or not temporary.is_file():
            raise RuntimeError(f"Phase 3 binding temporary is unsafe: {temporary}")
        if temporary.read_bytes() != encoded:
            raise FileExistsError(f"stale mismatched Phase 3 binding temporary: {temporary}")
        return
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_directory(temporary.parent)
    except OSError as error:
        raise RuntimeError(f"failed preparing Phase 3 binding: {error}") from error


def _finalize_binding(checkpoint: Path) -> None:
    temporary = _binding_temporary(checkpoint)
    destination = _binding_path(checkpoint)
    if temporary.is_symlink() or not temporary.is_file():
        raise FileNotFoundError(f"Phase 3 binding temporary is missing: {temporary}")
    try:
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    except OSError as error:
        raise RuntimeError(f"failed finalizing Phase 3 binding: {error}") from error


def _publish_checkpoint_and_binding(
    checkpoint: Path,
    document: Mapping[str, object],
    checkpoint_writer: Any,
) -> None:
    if not callable(checkpoint_writer):
        raise TypeError("Phase 3 checkpoint writer must be callable")
    _write_binding_temporary(checkpoint, document)
    checkpoint_writer()
    _finalize_binding(checkpoint)


def _load_or_recover_binding(checkpoint: Path, state_digest: str) -> dict[str, object]:
    destination = _binding_path(checkpoint)
    temporary = _binding_temporary(checkpoint)
    if temporary.exists() or temporary.is_symlink():
        if temporary.is_symlink() or not temporary.is_file():
            raise RuntimeError(f"Phase 3 binding temporary is unsafe: {temporary}")
        temporary_payload = _parse_binding_bytes(
            temporary.read_bytes(), "Phase 3 binding temporary"
        )
        if temporary_payload["checkpoint_state_digest"] != state_digest:
            raise RuntimeError(
                "stale Phase 3 binding temporary does not match the published checkpoint"
            )
        _finalize_binding(checkpoint)
    if destination.is_symlink() or not destination.is_file():
        raise FileNotFoundError(f"Phase 3 checkpoint binding is missing: {destination}")
    payload = _parse_binding_bytes(destination.read_bytes(), "Phase 3 checkpoint binding")
    if payload["checkpoint_state_digest"] != state_digest:
        raise RuntimeError("Phase 3 checkpoint/binding state digest mismatch")
    return payload


def _copy_file_atomic(source: Path, destination: Path) -> None:
    temporary = destination.with_name(destination.name + ".tmp")
    if os.path.lexists(destination):
        raise FileExistsError(f"complete Phase 3 checkpoint already exists: {destination}")
    if os.path.lexists(temporary):
        raise FileExistsError(f"stale checkpoint copy temporary exists: {temporary}")
    source_descriptor: int | None = None
    try:
        source_descriptor = os.open(
            source, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
        )
        before = os.fstat(source_descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise RuntimeError(f"Phase 3 rolling checkpoint source is unsafe: {source}")
        with os.fdopen(source_descriptor, "rb") as reader, temporary.open("xb") as writer:
            source_descriptor = None
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
            after = os.fstat(reader.fileno())
            writer.flush()
            os.fsync(writer.fileno())
        current = os.lstat(source)
        identity = lambda value: (
            value.st_dev,
            value.st_ino,
            value.st_size,
            value.st_mtime_ns,
        )
        if (
            identity(before) != identity(after)
            or identity(before) != identity(current)
            or not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1
        ):
            raise RuntimeError("Phase 3 rolling checkpoint changed while copying")
        try:
            os.link(temporary, destination, follow_symlinks=False)
        except FileExistsError:
            raise FileExistsError(
                f"complete Phase 3 checkpoint destination appeared during exclusive publish: {destination}"
            ) from None
        _fsync_directory(destination.parent)
        os.unlink(temporary)
        _fsync_directory(destination.parent)
    except FileExistsError:
        raise
    except OSError as error:
        raise RuntimeError(f"failed copying complete Phase 3 checkpoint: {error}") from error
    finally:
        if source_descriptor is not None:
            os.close(source_descriptor)


class ProductionPhase3Runtime:
    """Production adapter; every GPU action is deferred until build_training_state."""

    def __init__(self) -> None:
        self._tokenizer: object | None = None
        self._prompts: tuple[object, ...] | None = None
        self._tensorboard: object | None = None
        self._context: RunContext | None = None
        self._phase1_state: CheckpointState | None = None
        self._phase1_sha256: str | None = None
        self._manifest: VerifiedManifest | None = None
        self._receipt: Phase3CompletionReceipt | None = None
        self._pending_boundary: Boundary | None = None
        self._pending_training_metrics: dict[str, float] | None = None
        self._checkpoint_sources: dict[int, Path] = {}
        self._rolling_source: Path | None = None
        self._resume_binding: Phase3ResumeBinding | None = None
        self._student_preflight: object | None = None
        self.prefetch_maximum = 0

    def validate_environment(self, context: RunContext) -> Provenance:
        validate_runtime(context.config, require_cuda=True)
        actual = build_provenance(context.config)
        if not _same_provenance(actual, context.provenance):
            raise RuntimeError("Phase 3 context provenance drift")
        run_dir = _absolute_without_symlinks(context.run_dir, "Phase 3 run directory")
        if run_dir != Path(context.config.paths.output_root).absolute():
            raise RuntimeError("Phase 3 run directory differs from output contract")
        if run_dir.is_symlink() or not run_dir.is_dir():
            raise FileNotFoundError(f"Phase 3 run directory is missing or unsafe: {run_dir}")
        self._context = context
        return actual

    def load_checkpoint(self, path: Path, provenance: Provenance) -> CheckpointState:
        source = Path(path).absolute()
        if self._phase1_state is None:
            state, checkpoint_sha256 = load_checkpoint_strict_with_sha256(
                source, provenance
            )
        else:
            state = load_checkpoint_strict(source, provenance)
            checkpoint_sha256 = None
        self._checkpoint_sources[id(state)] = source
        if state.cursor.phase == "phase1" and state.cursor.epoch_index == 2:
            if checkpoint_sha256 is None:
                raise RuntimeError("Phase 1 checkpoint was not loaded with its SHA-256")
            self._phase1_state = state
            self._phase1_sha256 = checkpoint_sha256
        return state

    def verify_target_manifest(self, path: Path, provenance: Provenance) -> VerifiedManifest:
        manifest = verify_target_manifest(
            Path(path).absolute(), provenance, require_complete=True
        )
        self._manifest = manifest
        return manifest

    def verify_completion_receipt(
        self,
        path: Path,
        provenance: Provenance,
        manifest: object,
        eval_path: Path,
    ) -> Phase3CompletionReceipt:
        if not isinstance(manifest, VerifiedManifest):
            raise TypeError("Phase 3 completion receipt requires VerifiedManifest")
        receipt = _verify_phase2_receipt(
            Path(path), provenance=provenance, manifest=manifest, eval_path=eval_path
        )
        self._receipt = receipt
        return receipt

    def verify_resume_binding(
        self,
        path: Path,
        checkpoint: object,
        phase1_checkpoint: object,
        manifest: object,
        receipt: object,
    ) -> Phase3ResumeBinding:
        if (
            not isinstance(checkpoint, CheckpointState)
            or not isinstance(phase1_checkpoint, CheckpointState)
            or not isinstance(manifest, VerifiedManifest)
            or not isinstance(receipt, Phase3CompletionReceipt)
        ):
            raise TypeError("production Phase 3 resume binding inputs are invalid")
        payload = _load_or_recover_binding(
            Path(path).absolute(), _checkpoint_state_digest(checkpoint)
        )
        phase1 = payload["phase1"]
        target = payload["target_manifest"]
        completion = payload["completion_receipt"]
        oracle = payload["eval_oracle"]
        if (
            payload["provenance_digest"] != checkpoint.provenance.digest
            or payload["checkpoint_cursor"] != _jsonable(checkpoint.cursor)
            or payload["checkpoint_boundary"] != _jsonable(checkpoint.publication_boundary)
            or not isinstance(phase1, dict)
            or phase1.get("checkpoint_sha256") != self._phase1_sha256
            or phase1.get("global_tokens") != phase1_checkpoint.cursor.global_eligible_tokens
            or phase1.get("optimizer_steps") != phase1_checkpoint.cursor.optimizer_steps
            or phase1.get("corpus_estimate_digest") != _state_digest(phase1_checkpoint.corpus_estimate)
            or phase1.get("projected_total_tokens") != phase1_checkpoint.projected_total_tokens
            or phase1.get("scheduler_immutable")
            != {
                name: phase1_checkpoint.scheduler[name]
                for name in sorted(_SCHEDULER_IMMUTABLE_FIELDS)
            }
            or not isinstance(target, dict)
            or target.get("digest") != manifest.digest
            or target.get("trajectory_ids")
            != [shard.trajectory_id for shard in manifest.shards]
            or not isinstance(completion, dict)
            or completion.get("digest") != receipt.digest
            or not isinstance(oracle, dict)
            or oracle.get("data_digest") != receipt.oracle_manifest.digest
            or oracle.get("sidecar_digest") != receipt.oracle_manifest.sidecar_digest
            or oracle.get("prompt_ids") != list(receipt.oracle_manifest.prompt_ids)
        ):
            raise RuntimeError("Phase 3 resume checkpoint side binding identity mismatch")
        binding = Phase3ResumeBinding(
            checkpoint_state_digest=payload["checkpoint_state_digest"],
            phase1_checkpoint_sha256=phase1["checkpoint_sha256"],
            target_manifest_digest=target["digest"],
            receipt_digest=completion["digest"],
            training_metrics=payload["training_metrics"],
        )
        self._resume_binding = binding
        return binding

    def prepare_publication(self, boundary: Boundary, metrics: object) -> None:
        if not isinstance(boundary, Boundary):
            raise TypeError("Phase 3 publication preparation requires Boundary")
        self._pending_boundary = boundary
        self._pending_training_metrics = _metric_values(metrics)

    def verify_eval_oracle(self, receipt: object, provenance: Provenance) -> object:
        if not isinstance(receipt, Phase3CompletionReceipt):
            raise TypeError("Phase 3 eval oracle requires a verified completion receipt")
        from evaluate_ling_student import verify_eval_oracle

        return verify_eval_oracle(
            receipt.oracle_manifest, expected_provenance=provenance
        )

    def load_eval_prompts(self, context: RunContext) -> Sequence[object]:
        from evaluate_ling_student import load_fixed_prompts
        from transformers import AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(context.config.tokenizer.path),
                trust_remote_code=True,
                local_files_only=True,
            )
        except Exception as error:
            raise RuntimeError(f"failed loading official Ling tokenizer: {error}") from error
        prompts = tuple(
            load_fixed_prompts(
                context.config.paths.eval_prompts, tokenizer, expected_count=100
            )
        )
        self._tokenizer = tokenizer
        self._prompts = prompts
        return prompts

    def preflight_student_runtime(self) -> None:
        self._student_preflight = preflight_static_student_runtime()

    def build_training_state(
        self, context: RunContext, checkpoint: object
    ) -> Phase3TrainingState:
        if not isinstance(checkpoint, CheckpointState):
            raise TypeError("production Phase 3 requires a CheckpointState")
        from ling_student import LingStudent, validate_training_backends

        validate_training_backends()
        if not torch.cuda.is_available():
            raise RuntimeError("Phase 3 requires CUDA")
        device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(device) != (8, 9):
            raise RuntimeError("Phase 3 requires the validated sm_89 GPU")
        student = LingStudent()
        try:
            student.load_state_dict(checkpoint.model, strict=True)
        except Exception as error:
            raise RuntimeError(f"failed restoring Phase 3 student: {error}") from error
        student.to(device)
        student.train()
        if self._student_preflight is None:
            raise RuntimeError("Phase 3 Student runtime preflight was not completed")
        compiled_student = compile_static_student(
            student,
            preflight=self._student_preflight,
        )
        parameters = _trainable_parameters(student)
        optimizer = _build_optimizer(context, parameters)
        estimate = _integer(
            checkpoint.scheduler.get("estimated_epoch_tokens"),
            "Phase 3 scheduler estimate",
            minimum=1,
        )
        scheduler = TokenCosineScheduler(
            estimate,
            context.config.schedule.warmup_fraction,
            context.config.optimizer.peak_lr,
            context.config.schedule.final_lr_fraction,
        )
        try:
            optimizer.load_state_dict(checkpoint.optimizer)
            scheduler.load_state_dict(checkpoint.scheduler)
            _restore_rng_states(checkpoint.rng_states)
        except Exception as error:
            raise RuntimeError(f"failed restoring Phase 3 training state: {error}") from error
        optimizer_steps = _optimizer_step_count(optimizer, parameters)
        if optimizer_steps != checkpoint.cursor.optimizer_steps:
            raise RuntimeError(
                "Phase 3 optimizer/cursor step drift: expected "
                f"{checkpoint.cursor.optimizer_steps}, got {optimizer_steps}"
            )
        return Phase3TrainingState(
            student,
            optimizer,
            scheduler,
            parameters,
            compiled_student,
        )

    def iter_targets(self, manifest: object, bound: int) -> Iterator[object]:
        if not isinstance(manifest, VerifiedManifest):
            raise TypeError("production Phase 3 prefetch requires VerifiedManifest")
        stats = PrefetchStats()
        try:
            yield from iter_prefetched_targets(manifest, bound, stats=stats)
        finally:
            self.prefetch_maximum = stats.maximum_inflight
            if not stats.executor_shutdown:
                raise RuntimeError("Phase 3 target prefetch executor did not shut down")

    def forward_student(
        self, state: Phase3TrainingState, record: object
    ) -> AlignmentReport:
        if not callable(state.compiled_student):
            raise RuntimeError("Phase 3 compiled Student boundary is unavailable")
        device = next(state.student.parameters()).device
        batch = pack_static_microbatch((record,))
        tensors = tuple(
            value.to(device=device, non_blocking=False)
            for value in batch.tensors()
        )
        total, ignored_outputs, components = state.compiled_student(*tensors)
        del ignored_outputs
        return alignment_report_from_static(total, components)

    def build_checkpoint_state(self, **values: object) -> CheckpointState:
        return CheckpointState(**values)

    def _binding_body(self, state: CheckpointState) -> dict[str, object]:
        if (
            self._phase1_state is None
            or self._phase1_sha256 is None
            or self._manifest is None
            or self._receipt is None
            or self._pending_boundary is None
            or self._pending_training_metrics is None
        ):
            raise RuntimeError("Phase 3 checkpoint binding inputs were not prepared")
        if state.publication_boundary != self._pending_boundary:
            raise RuntimeError("Phase 3 checkpoint/binding boundary drift")
        oracle = self._receipt.oracle_manifest
        return {
            "schema_version": BINDING_SCHEMA_VERSION,
            "provenance_digest": state.provenance.digest,
            "checkpoint_state_digest": _checkpoint_state_digest(state),
            "checkpoint_boundary": _jsonable(state.publication_boundary),
            "checkpoint_cursor": _jsonable(state.cursor),
            "phase1": {
                "checkpoint_sha256": self._phase1_sha256,
                "global_tokens": self._phase1_state.cursor.global_eligible_tokens,
                "optimizer_steps": self._phase1_state.cursor.optimizer_steps,
                "corpus_estimate_digest": _state_digest(self._phase1_state.corpus_estimate),
                "projected_total_tokens": self._phase1_state.projected_total_tokens,
                "scheduler_immutable": {
                    name: self._phase1_state.scheduler[name]
                    for name in sorted(_SCHEDULER_IMMUTABLE_FIELDS)
                },
            },
            "target_manifest": {
                "digest": self._manifest.digest,
                "trajectory_ids": [
                    shard.trajectory_id for shard in self._manifest.shards
                ],
            },
            "completion_receipt": {"digest": self._receipt.digest},
            "eval_oracle": {
                "data_digest": oracle.digest,
                "sidecar_digest": oracle.sidecar_digest,
                "prompt_ids": list(oracle.prompt_ids),
            },
            "training_metrics": dict(self._pending_training_metrics),
        }

    def save_checkpoint(self, state: object, destination: Path) -> None:
        if not isinstance(state, CheckpointState):
            raise TypeError("production Phase 3 checkpoint must be CheckpointState")
        destination = Path(destination).absolute()
        document = _binding_document(self._binding_body(state))
        if destination.name == PHASE3_COMPLETE_CHECKPOINT_NAME:
            if self._rolling_source is None:
                raise RuntimeError("Phase 3 complete checkpoint has no rolling source")
            source_state = load_checkpoint_strict(self._rolling_source, state.provenance)
            if _checkpoint_state_digest(source_state) != _checkpoint_state_digest(state):
                raise RuntimeError("Phase 3 rolling/complete checkpoint state drift")
            writer = lambda: _copy_file_atomic(self._rolling_source, destination)
        else:
            writer = lambda: save_checkpoint_atomic(state, destination)
        _publish_checkpoint_and_binding(destination, document, writer)
        if destination.name != PHASE3_COMPLETE_CHECKPOINT_NAME:
            self._rolling_source = destination
        self._checkpoint_sources[id(state)] = destination

    def ensure_complete_checkpoint(self, state: object, destination: Path) -> None:
        if not isinstance(state, CheckpointState):
            raise TypeError("production Phase 3 checkpoint must be CheckpointState")
        destination = Path(destination).absolute()
        source = self._checkpoint_sources.get(id(state))
        if source is None or source == destination:
            raise RuntimeError("Phase 3 complete recovery has no distinct rolling source")
        document = _binding_document(self._binding_body(state))
        if destination.exists() or destination.is_symlink():
            existing = load_checkpoint_strict(destination, state.provenance)
            if _checkpoint_state_digest(existing) != _checkpoint_state_digest(state):
                raise RuntimeError("existing Phase 3 complete checkpoint identity drift")
            if _sha256_file(destination) != _sha256_file(source):
                raise RuntimeError("existing Phase 3 complete checkpoint byte identity drift")
            payload = _load_or_recover_binding(
                destination, _checkpoint_state_digest(existing)
            )
            if payload != document:
                raise RuntimeError("existing Phase 3 complete checkpoint binding drift")
            return
        _publish_checkpoint_and_binding(
            destination,
            document,
            lambda: _copy_file_atomic(source, destination),
        )

    def evaluate(
        self, state: Phase3TrainingState, prompts: object, oracle: object
    ) -> Mapping[str, object]:
        from evaluate_ling_student import evaluate_prefill

        return dict(evaluate_prefill(state.student, tuple(prompts), oracle).metrics)

    def _ensure_tensorboard(self, purge_step: int) -> object:
        if self._context is None:
            raise RuntimeError("Phase 3 runtime context was not initialized")
        if self._tensorboard is None:
            from torch.utils.tensorboard import SummaryWriter

            destination = self._context.run_dir / "tensorboard" / "periodic"
            _absolute_without_symlinks(destination, "Phase 3 TensorBoard")
            self._tensorboard = SummaryWriter(
                log_dir=str(destination),
                purge_step=purge_step,
                max_queue=1,
                flush_secs=1,
            )
        return self._tensorboard

    def publication_status(self, boundary: Boundary) -> str:
        if self._context is None:
            raise RuntimeError("Phase 3 runtime context was not initialized")
        path = self._context.run_dir / PERIODIC_METRICS_NAME
        records, changed = _read_metric_records(
            path,
            self._context.provenance,
            maximum_tokens=boundary.global_tokens,
            allow_torn_tail=True,
        )
        if changed:
            _rewrite_metric_records(path, records)
        same_cursor = [
            record
            for record in records
            if record["global_tokens"] == boundary.global_tokens
            and record["optimizer_steps"] == boundary.optimizer_steps
        ]
        if len(same_cursor) > 1:
            raise RuntimeError("duplicate Phase 3 resume publication boundary")
        if same_cursor:
            record = same_cursor[0]
            if record["kind"] != boundary.kind:
                raise RuntimeError("Phase 3 resume publication boundary kind drift")
            if self._resume_binding is None:
                raise RuntimeError("Phase 3 resume publication has no verified binding")
            recorded_metrics = _metric_values(record["metrics"])
            for name, value in self._resume_binding.training_metrics.items():
                if recorded_metrics.get(name) != value:
                    raise RuntimeError(
                        f"Phase 3 resume publication training metric drift: {name}"
                    )
            self._ensure_tensorboard(boundary.global_tokens + 1)
            return "complete"
        return "missing"

    def publish_tensorboard(self, boundary: Boundary, metrics: object) -> None:
        values = _metric_values(metrics)
        self._ensure_tensorboard(boundary.global_tokens)
        for name, value in values.items():
            self._tensorboard.add_scalar(name, value, boundary.global_tokens)
        self._tensorboard.flush()

    def append_metrics(self, boundary: Boundary, metrics: object) -> None:
        if self._context is None:
            raise RuntimeError("Phase 3 runtime context was not initialized")
        path = self._context.run_dir / PERIODIC_METRICS_NAME
        _append_metric_record(path, boundary, _metric_values(metrics), self._context.provenance)

    def run_oob(
        self,
        state: Phase3TrainingState,
        prompts: object,
        destination: Path,
        provenance: Provenance,
    ) -> Path:
        if self._tokenizer is None or self._prompts is None:
            raise RuntimeError("Phase 3 OOB tokenizer/prompts were not preflighted")
        prompt_values = tuple(prompts)
        if prompt_values != self._prompts or len(prompt_values) != 100:
            raise RuntimeError("Phase 3 OOB prompt identity drift")
        if self._context is None:
            raise RuntimeError("Phase 3 OOB runtime context was not initialized")
        complete_checkpoint = self._context.run_dir / PHASE3_COMPLETE_CHECKPOINT_NAME
        if complete_checkpoint.is_symlink() or not complete_checkpoint.is_file():
            raise FileNotFoundError("Phase 3 OOB requires the complete checkpoint")
        complete_state = load_checkpoint_strict(complete_checkpoint, provenance)
        if complete_state.cursor.phase != "complete":
            raise RuntimeError("Phase 3 OOB checkpoint cursor is not complete")
        if self._phase1_state is None or self._manifest is None or self._receipt is None:
            raise RuntimeError("Phase 3 OOB artifact bindings were not initialized")
        self.verify_resume_binding(
            complete_checkpoint,
            complete_state,
            self._phase1_state,
            self._manifest,
            self._receipt,
        )
        complete_sha256 = _sha256_file(complete_checkpoint)
        destination = Path(destination)
        if destination.exists() or destination.is_symlink():
            if destination.is_symlink() or not destination.is_file():
                raise RuntimeError(f"Phase 3 OOB report path is unsafe: {destination}")
            try:
                existing = json.loads(destination.read_bytes())
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise RuntimeError(f"failed verifying existing Phase 3 OOB report: {error}") from error
            _validate_oob_report(
                existing,
                prompt_values,
                provenance,
                complete_sha256,
                max_context=self._context.config.schedule.max_context,
                tokenizer=self._tokenizer,
            )
            return destination
        from run_ling_student_oob import generate_one

        records: list[dict[str, object]] = []
        for prompt in prompt_values:
            started = time.perf_counter()
            result = generate_one(
                state.student,
                self._tokenizer,
                prompt.messages,
                max_new_tokens=OOB_MAX_NEW_TOKENS,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError("Phase 3 OOB elapsed time is invalid")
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
        _write_json_atomic(
            destination,
            {
                "schema_version": 1,
                "status": "complete",
                "provenance_digest": provenance.digest,
                "complete_checkpoint_sha256": complete_sha256,
                "max_new_tokens": OOB_MAX_NEW_TOKENS,
                "prompt_count": len(records),
                "prompts": records,
            },
        )
        try:
            persisted = json.loads(destination.read_bytes())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError(f"failed verifying published Phase 3 OOB report: {error}") from error
        _validate_oob_report(
            persisted,
            prompt_values,
            provenance,
            complete_sha256,
            max_context=self._context.config.schedule.max_context,
            tokenizer=self._tokenizer,
        )
        return destination


def _verify_phase2_receipt(
    path: Path,
    *,
    provenance: Provenance,
    manifest: VerifiedManifest,
    eval_path: Path,
) -> Phase3CompletionReceipt:
    """Teacher-free verification of the canonical Phase-2 schema-v2 trust root."""

    from evaluate_ling_student import EvalOracleManifest, eval_oracle_sidecar_path

    absolute = _absolute_without_symlinks(path, "Phase 2 completion receipt")
    temporary = absolute.with_name(absolute.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale Phase 2 completion receipt temporary: {temporary}")
    if absolute.is_symlink() or not absolute.is_file():
        raise FileNotFoundError(f"Phase 2 completion receipt is missing or unsafe: {absolute}")
    try:
        payload = json.loads(absolute.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"failed parsing Phase 2 completion receipt: {error}") from error
    keys = {"schema_version", "provenance", "target_manifest", "eval_oracle", "digest"}
    if not isinstance(payload, dict) or set(payload) != keys:
        raise RuntimeError("Phase 2 completion receipt top-level schema is invalid")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != PHASE2_RECEIPT_SCHEMA_VERSION:
        raise RuntimeError("Phase 2 completion receipt schema version is unsupported")
    provenance_payload = payload["provenance"]
    if not isinstance(provenance_payload, dict) or set(provenance_payload) != {"payload", "digest"}:
        raise RuntimeError("Phase 2 completion receipt provenance schema is invalid")
    actual = Provenance(**provenance_payload)
    if not _same_provenance(actual, provenance):
        raise RuntimeError("Phase 2 completion receipt provenance mismatch")
    digest = payload["digest"]
    body = {key: payload[key] for key in keys if key != "digest"}
    if not _is_digest(digest) or hashlib.sha256(_canonical_bytes(body)).hexdigest() != digest:
        raise RuntimeError("Phase 2 completion receipt content digest mismatch")
    target = payload["target_manifest"]
    target_keys = {"path", "digest", "shard_count", "trajectory_ids"}
    if not isinstance(target, dict) or set(target) != target_keys:
        raise RuntimeError("Phase 2 completion target manifest schema is invalid")
    trajectory_ids = tuple(shard.trajectory_id for shard in manifest.shards)
    if (
        target["path"] != f"{PHASE2_TARGET_DIRECTORY}/{TARGET_MANIFEST_NAME}"
        or manifest.manifest_path != absolute.parent / PHASE2_TARGET_DIRECTORY / TARGET_MANIFEST_NAME
        or target["digest"] != manifest.digest
        or target["shard_count"] != len(manifest.shards)
        or tuple(target["trajectory_ids"]) != trajectory_ids
    ):
        raise RuntimeError("Phase 2 completion target manifest identity mismatch")
    oracle = payload["eval_oracle"]
    oracle_keys = {"path", "sidecar_path", "data_digest", "sidecar_digest", "prompt_ids"}
    if not isinstance(oracle, dict) or set(oracle) != oracle_keys:
        raise RuntimeError("Phase 2 completion eval oracle schema is invalid")
    expected_eval = absolute.parent / EVAL_ORACLE_NAME
    expected_sidecar = eval_oracle_sidecar_path(expected_eval)
    if (
        oracle["path"] != EVAL_ORACLE_NAME
        or oracle["sidecar_path"] != expected_sidecar.name
        or Path(eval_path).absolute() != expected_eval
        or not _is_digest(oracle["data_digest"])
        or not _is_digest(oracle["sidecar_digest"])
        or not isinstance(oracle["prompt_ids"], list)
        or len(oracle["prompt_ids"]) != 100
    ):
        raise RuntimeError("Phase 2 completion eval oracle identity is invalid")
    oracle_manifest = EvalOracleManifest(
        path=expected_eval,
        prompt_ids=tuple(oracle["prompt_ids"]),
        provenance=actual,
        digest=oracle["data_digest"],
        sidecar_path=expected_sidecar,
        sidecar_digest=oracle["sidecar_digest"],
    )
    return Phase3CompletionReceipt(
        path=absolute,
        provenance=actual,
        target_manifest_path=manifest.manifest_path,
        target_manifest_digest=manifest.digest,
        target_shard_count=len(manifest.shards),
        target_trajectory_ids=trajectory_ids,
        oracle_manifest=oracle_manifest,
        digest=digest,
    )


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    destination = _absolute_without_symlinks(path, "Phase 3 JSON artifact")
    temporary = destination.with_name(destination.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale Phase 3 JSON temporary exists: {temporary}")
    encoded = _canonical_bytes(payload) + b"\n"
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination, follow_symlinks=False)
        _fsync_directory(destination.parent)
        temporary.unlink()
        _fsync_directory(destination.parent)
    except FileExistsError as error:
        raise FileExistsError(
            f"Phase 3 JSON destination already exists: {destination}"
        ) from error
    except OSError as error:
        raise RuntimeError(f"failed publishing Phase 3 JSON artifact: {error}") from error


def _validate_oob_report(
    payload: object,
    prompts: Sequence[object],
    provenance: Provenance,
    complete_checkpoint_sha256: str,
    *,
    max_context: int,
    tokenizer: object | None = None,
) -> None:
    expected_keys = {
        "schema_version",
        "status",
        "provenance_digest",
        "complete_checkpoint_sha256",
        "max_new_tokens",
        "prompt_count",
        "prompts",
    }
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise RuntimeError("Phase 3 OOB report top-level schema drift")
    prompt_values = tuple(prompts)
    if (
        type(payload["schema_version"]) is not int
        or payload["schema_version"] != 1
        or payload["status"] != "complete"
        or payload["provenance_digest"] != provenance.digest
        or payload["complete_checkpoint_sha256"] != complete_checkpoint_sha256
        or type(payload["max_new_tokens"]) is not int
        or payload["max_new_tokens"] != OOB_MAX_NEW_TOKENS
        or type(payload["prompt_count"]) is not int
        or payload["prompt_count"] != len(prompt_values)
        or not isinstance(payload["prompts"], list)
        or len(payload["prompts"]) != len(prompt_values)
    ):
        raise RuntimeError("Phase 3 OOB report identity drift")
    record_keys = {
        "prompt_id",
        "prompt_token_ids",
        "generated_token_ids",
        "text",
        "stop_reason",
        "elapsed_seconds",
    }
    context = _integer(max_context, "Phase 3 OOB max context", minimum=2)
    for index, (record, prompt) in enumerate(
        zip(payload["prompts"], prompt_values, strict=True)
    ):
        if not isinstance(record, dict) or set(record) != record_keys:
            raise RuntimeError(f"Phase 3 OOB record {index} schema drift")
        expected_prompt = tuple(getattr(prompt, "token_ids", ()))
        prompt_ids = record["prompt_token_ids"]
        generated = record["generated_token_ids"]
        elapsed = record["elapsed_seconds"]
        stop = record["stop_reason"]
        if record["prompt_id"] != getattr(prompt, "prompt_id", None):
            raise RuntimeError(f"Phase 3 OOB record {index} prompt identity drift")
        if (
            not isinstance(prompt_ids, list)
            or any(type(token) is not int for token in prompt_ids)
            or tuple(prompt_ids) != expected_prompt
        ):
            raise RuntimeError(f"Phase 3 OOB record {index} prompt token identity drift")
        if (
            not isinstance(generated, list)
            or not generated
            or len(generated) > OOB_MAX_NEW_TOKENS
            or any(type(token) is not int or not 0 <= token < VOCAB_SIZE for token in generated)
        ):
            raise RuntimeError(f"Phase 3 OOB record {index} generated tokens are invalid")
        if not isinstance(record["text"], str):
            raise RuntimeError(f"Phase 3 OOB record {index} text is invalid")
        if tokenizer is not None:
            decode = getattr(tokenizer, "decode", None)
            if not callable(decode):
                raise TypeError("Phase 3 OOB tokenizer has no callable decode")
            try:
                decoded = decode(generated, skip_special_tokens=True)
            except Exception as error:
                raise RuntimeError(
                    f"Phase 3 OOB record {index} decode verification failed: {error}"
                ) from error
            if not isinstance(decoded, str) or decoded != record["text"]:
                raise RuntimeError(f"Phase 3 OOB record {index} decoded text drift")
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(float(elapsed)) or float(elapsed) <= 0:
            raise RuntimeError(f"Phase 3 OOB record {index} elapsed time is invalid")
        if stop not in {"eog", "max_new_tokens", "context_exhausted"}:
            raise RuntimeError(f"Phase 3 OOB record {index} stop reason is invalid")
        if stop == "eog" and (generated[-1] != EOG_TOKEN_ID or EOG_TOKEN_ID in generated[:-1]):
            raise RuntimeError(f"Phase 3 OOB record {index} EOG invariant drift")
        if stop != "eog" and EOG_TOKEN_ID in generated:
            raise RuntimeError(f"Phase 3 OOB record {index} non-EOG invariant drift")
        if stop == "max_new_tokens" and len(generated) != OOB_MAX_NEW_TOKENS:
            raise RuntimeError(f"Phase 3 OOB record {index} token-cap invariant drift")
        if stop == "context_exhausted" and (
            len(generated) >= OOB_MAX_NEW_TOKENS
            or len(prompt_ids) + len(generated) != context
        ):
            raise RuntimeError(f"Phase 3 OOB record {index} context invariant drift")


def _append_metric_record(
    path: Path,
    boundary: Boundary,
    metrics: Mapping[str, float],
    provenance: Provenance,
) -> None:
    destination = _absolute_without_symlinks(path, "Phase 3 periodic metrics")
    if destination.is_symlink() or (destination.exists() and not destination.is_file()):
        raise RuntimeError(f"Phase 3 periodic metrics path is unsafe: {destination}")
    record = {
        "kind": boundary.kind,
        "global_tokens": boundary.global_tokens,
        "optimizer_steps": boundary.optimizer_steps,
        "metrics": dict(metrics),
        "provenance_digest": provenance.digest,
    }
    encoded = _canonical_bytes(record) + b"\n"
    descriptor: int | None = None
    try:
        descriptor = os.open(
            destination,
            os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
        )
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise RuntimeError("Phase 3 periodic metrics descriptor is unsafe")
        with os.fdopen(descriptor, "ab") as handle:
            descriptor = None
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_directory(destination.parent)
    except OSError as error:
        raise RuntimeError(f"failed appending Phase 3 periodic metrics: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _read_metric_records(
    path: Path,
    provenance: Provenance,
    *,
    maximum_tokens: int,
    allow_torn_tail: bool,
) -> tuple[list[dict[str, object]], bool]:
    destination = _absolute_without_symlinks(path, "Phase 3 periodic metrics")
    if not destination.exists() and not destination.is_symlink():
        return [], False
    if destination.is_symlink() or not destination.is_file():
        raise RuntimeError(f"Phase 3 periodic metrics path is unsafe: {destination}")
    try:
        lines = destination.read_bytes().splitlines(keepends=True)
    except OSError as error:
        raise RuntimeError(f"failed reading Phase 3 periodic metrics: {error}") from error
    torn_tail = bool(lines and not lines[-1].endswith(b"\n"))
    if torn_tail:
        if not allow_torn_tail:
            raise RuntimeError("Phase 3 periodic metrics has a torn final line")
        lines.pop()
    records: list[dict[str, object]] = []
    changed = torn_tail
    expected = {
        "kind",
        "global_tokens",
        "optimizer_steps",
        "metrics",
        "provenance_digest",
    }
    previous_tokens = -1
    for line_number, raw in enumerate(lines, start=1):
        try:
            record = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"invalid Phase 3 periodic metrics line {line_number}: {error}"
            ) from error
        if not isinstance(record, dict) or set(record) != expected:
            raise RuntimeError(
                f"Phase 3 periodic metrics schema drift at line {line_number}"
            )
        boundary = Boundary(
            record["kind"], record["global_tokens"], record["optimizer_steps"]
        )
        if boundary.global_tokens < previous_tokens:
            raise RuntimeError("Phase 3 periodic metrics token order regressed")
        previous_tokens = boundary.global_tokens
        if record["provenance_digest"] != provenance.digest:
            raise RuntimeError(
                f"Phase 3 periodic metrics provenance drift at line {line_number}"
            )
        _metric_values(record["metrics"])
        if boundary.global_tokens <= maximum_tokens:
            records.append(record)
        else:
            changed = True
    return records, changed


def _rewrite_metric_records(path: Path, records: Sequence[Mapping[str, object]]) -> None:
    destination = _absolute_without_symlinks(path, "Phase 3 periodic metrics")
    temporary = destination.with_name(destination.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale Phase 3 metric repair temporary exists: {temporary}")
    encoded = b"".join(_canonical_bytes(record) + b"\n" for record in records)
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    except OSError as error:
        raise RuntimeError(f"failed repairing Phase 3 periodic metrics: {error}") from error


def _trainable_parameters(student: nn.Module) -> tuple[Tensor, ...]:
    named = tuple((name, value) for name, value in student.named_parameters() if value.requires_grad)
    if not named:
        raise RuntimeError("Phase 3 student has no trainable parameters")
    for name, value in named:
        fp32 = name.endswith(".attention.A_log") or name.endswith(".attention.dt_bias")
        expected = torch.float32 if fp32 else torch.bfloat16
        if value.dtype is not expected:
            raise TypeError(
                f"Phase 3 trainable parameter {name} dtype drift: expected {expected}, got {value.dtype}"
            )
    return tuple(value for _, value in named)


class _FP32ParameterBF16MomentAdamW(torch.optim.Optimizer):
    def __init__(self, parameters: Sequence[Tensor], **options: object) -> None:
        learning_rate = float(options.get("lr", -1.0))
        epsilon = float(options.get("eps", -1.0))
        weight_decay = float(options.get("weight_decay", -1.0))
        betas = tuple(options.get("betas", ()))
        if learning_rate < 0 or epsilon <= 0 or weight_decay < 0:
            raise ValueError("Phase 3 AdamW scalar hyperparameters are invalid")
        if len(betas) != 2 or any(beta < 0 or beta >= 1 for beta in betas):
            raise ValueError("Phase 3 AdamW betas must lie in [0,1)")
        super().__init__(tuple(parameters), dict(options))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse or parameter.dtype is not torch.float32 or gradient.dtype is not torch.float32:
                    raise TypeError("Phase 3 FP32 AdamW requires dense FP32 parameters/gradients")
                state = self.state[parameter]
                if not state:
                    state["step"] = torch.zeros((), dtype=torch.int64, device="cpu")
                    state["exp_avg"] = torch.zeros_like(parameter, dtype=torch.bfloat16)
                    state["exp_avg_sq"] = torch.zeros_like(parameter, dtype=torch.bfloat16)
                if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
                    raise RuntimeError("Phase 3 FP32 AdamW state schema drift")
                state["step"].add_(1)
                step = int(state["step"].item())
                first = state["exp_avg"].float().mul_(beta1).add_(gradient, alpha=1 - beta1)
                second = state["exp_avg_sq"].float().mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                state["exp_avg"].copy_(first)
                state["exp_avg_sq"].copy_(second)
                learning_rate = float(group["lr"])
                if group["weight_decay"]:
                    parameter.mul_(1.0 - learning_rate * float(group["weight_decay"]))
                denominator = state["exp_avg_sq"].float().sqrt().div_(
                    math.sqrt(1.0 - beta2**step)
                ).add_(float(group["eps"]))
                parameter.addcdiv_(
                    state["exp_avg"].float(),
                    denominator,
                    value=-(learning_rate / (1.0 - beta1**step)),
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
                    or step.dtype is not torch.int64
                    or step.device.type != "cpu"
                    or int(step.item()) < 0
                ):
                    raise RuntimeError("Phase 3 FP32 AdamW restored step drift")
                for name in ("exp_avg", "exp_avg_sq"):
                    if not isinstance(state.get(name), Tensor):
                        raise RuntimeError(f"Phase 3 FP32 AdamW restored {name} is invalid")
                    state[name] = state[name].to(device=parameter.device, dtype=torch.bfloat16)


class _CompositeAdamW:
    _SCHEMA_VERSION = 1

    def __init__(self, parameters: Sequence[Tensor], **options: object) -> None:
        self._parameters = tuple(parameters)
        if not self._parameters:
            raise RuntimeError("Phase 3 optimizer received no parameters")
        if len({id(value) for value in self._parameters}) != len(self._parameters):
            raise RuntimeError("Phase 3 optimizer received duplicate parameters")
        self._body_indices = tuple(index for index, value in enumerate(self._parameters) if value.dtype is torch.bfloat16)
        self._fp32_indices = tuple(index for index, value in enumerate(self._parameters) if value.dtype is torch.float32)
        if set(self._body_indices) | set(self._fp32_indices) != set(range(len(self._parameters))):
            raise TypeError("Phase 3 optimizer supports only BF16/FP32 parameters")
        body = tuple(self._parameters[index] for index in self._body_indices)
        fp32 = tuple(self._parameters[index] for index in self._fp32_indices)
        self._body = torch.optim.AdamW(body, foreach=False, fused=False, **options) if body else None
        self._fp32 = _FP32ParameterBF16MomentAdamW(fp32, **options) if fp32 else None
        self._refresh()

    @property
    def state(self) -> dict[Tensor, dict[str, object]]:
        merged: dict[Tensor, dict[str, object]] = {}
        for child in (self._body, self._fp32):
            if child is not None:
                merged.update(child.state)
        return merged

    def _refresh(self) -> None:
        self.param_groups = [group for child in (self._body, self._fp32) if child is not None for group in child.param_groups]
        if not self.param_groups:
            raise RuntimeError("Phase 3 optimizer has no parameter groups")
        reference = self.param_groups[0]
        for key in ("lr", "betas", "eps", "weight_decay"):
            if any(group.get(key) != reference.get(key) for group in self.param_groups):
                raise RuntimeError(
                    f"Phase 3 optimizer parameter groups disagree on {key}"
                )
        flattened = tuple(
            parameter for group in self.param_groups for parameter in group["params"]
        )
        if len(flattened) != len(self._parameters) or {
            id(parameter) for parameter in flattened
        } != {id(parameter) for parameter in self._parameters}:
            raise RuntimeError("Phase 3 optimizer parameter partition drift")

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for child in (self._body, self._fp32):
            if child is not None:
                child.step()
        _validate_optimizer_moments(
            self, self._parameters, require_initialized=True
        )
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        for child in (self._body, self._fp32):
            if child is not None:
                child.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, object]:
        return {
            "schema_version": self._SCHEMA_VERSION,
            "body_indices": self._body_indices,
            "fp32_indices": self._fp32_indices,
            "body": None if self._body is None else self._body.state_dict(),
            "fp32": None if self._fp32 is None else self._fp32.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        expected = {"schema_version", "body_indices", "fp32_indices", "body", "fp32"}
        if not isinstance(state, Mapping) or set(state) != expected or state["schema_version"] != self._SCHEMA_VERSION:
            raise RuntimeError("Phase 3 composite AdamW state schema/version mismatch")
        if tuple(state["body_indices"]) != self._body_indices or tuple(state["fp32_indices"]) != self._fp32_indices:
            raise RuntimeError("Phase 3 composite AdamW parameter partition mismatch")
        for name, child in (("body", self._body), ("fp32", self._fp32)):
            child_state = state[name]
            if (child is None) != (child_state is None):
                raise RuntimeError(f"Phase 3 composite AdamW {name} presence mismatch")
            if child is not None:
                child.load_state_dict(child_state)
        self._refresh()
        _validate_optimizer_moments(
            self,
            self._parameters,
            require_initialized=any(bool(value) for value in self.state.values()),
        )


def _validate_optimizer_moments(
    optimizer: _CompositeAdamW,
    parameters: Sequence[Tensor],
    *,
    require_initialized: bool,
) -> None:
    finite_tensors: list[tuple[str, Tensor]] = []
    step_values: list[int] = []
    optimizer_state = optimizer.state
    for index, parameter in enumerate(parameters):
        finite_tensors.append((f"parameter {index}", parameter))
        state = optimizer_state.get(parameter)
        if not state:
            if require_initialized:
                raise RuntimeError(
                    f"Phase 3 optimizer state is missing for parameter {index}"
                )
            continue
        if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise RuntimeError(
                f"Phase 3 optimizer state schema drift for parameter {index}"
            )
        for name in ("exp_avg", "exp_avg_sq"):
            tensor = state[name]
            if not isinstance(tensor, Tensor) or tensor.dtype is not torch.bfloat16:
                raise TypeError(
                    f"Phase 3 optimizer {name} must use BF16 for parameter {index}"
                )
            if tensor.device != parameter.device:
                raise RuntimeError(
                    f"Phase 3 optimizer {name} device drift for parameter {index}"
                )
            finite_tensors.append((f"{name} for parameter {index}", tensor))
        step = state["step"]
        if (
            not isinstance(step, Tensor)
            or step.numel() != 1
            or step.device.type != "cpu"
            or not bool(torch.isfinite(step).item())
        ):
            raise RuntimeError(
                f"Phase 3 optimizer step state is invalid for parameter {index}"
            )
        step_value = float(step.item())
        if step_value <= 0 or not step_value.is_integer():
            raise RuntimeError(
                f"Phase 3 optimizer step must be a positive integer for parameter {index}"
            )
        if parameter.dtype is torch.float32 and step.dtype is not torch.int64:
            raise RuntimeError(
                f"Phase 3 FP32 optimizer step must be CPU int64 for parameter {index}"
            )
        step_values.append(int(step_value))
    if step_values and len(set(step_values)) != 1:
        raise RuntimeError("Phase 3 composite AdamW child step counts diverged")
    cuda_devices: set[torch.device] = set()
    try:
        for label, tensor in finite_tensors:
            finite = torch.isfinite(tensor).all()
            if tensor.device.type == "cuda":
                torch._assert_async(finite, f"Phase 3 optimizer non-finite {label}")
                cuda_devices.add(tensor.device)
            elif not bool(finite.item()):
                raise FloatingPointError(f"Phase 3 optimizer non-finite {label}")
        for device in cuda_devices:
            torch.cuda.synchronize(device)
    except (RuntimeError, AssertionError) as error:
        raise FloatingPointError(
            f"Phase 3 optimizer finite-state boundary failed: {error}"
        ) from error


def _optimizer_step_count(
    optimizer: _CompositeAdamW, parameters: Sequence[Tensor]
) -> int:
    values: set[int] = set()
    for index, parameter in enumerate(parameters):
        state = optimizer.state.get(parameter)
        if not state:
            continue
        step = state.get("step")
        if not isinstance(step, Tensor) or step.numel() != 1:
            raise RuntimeError(
                f"Phase 3 optimizer step state is invalid for parameter {index}"
            )
        values.add(int(step.item()))
    if len(values) > 1:
        raise RuntimeError("Phase 3 composite AdamW child step counts diverged")
    return 0 if not values else next(iter(values))


def _build_optimizer(context: RunContext, parameters: Sequence[Tensor]) -> _CompositeAdamW:
    config = context.config.optimizer
    if config.name != "AdamW" or config.moment_dtype != "bfloat16":
        raise RuntimeError("Phase 3 optimizer contract drift")
    return _CompositeAdamW(
        parameters,
        lr=config.peak_lr,
        betas=tuple(config.betas),
        eps=config.eps,
        weight_decay=config.weight_decay,
    )


__all__ = [
    "EVAL_ORACLE_NAME",
    "PERIODIC_METRICS_NAME",
    "PHASE2_COMPLETION_RECEIPT_NAME",
    "PHASE3_COMPLETE_CHECKPOINT_NAME",
    "PHASE3_OOB_NAME",
    "Phase3CompletionReceipt",
    "Phase3Publication",
    "Phase3Result",
    "Phase3Runtime",
    "Phase3TrainingState",
    "ProductionPhase3Runtime",
    "run_phase3",
]
