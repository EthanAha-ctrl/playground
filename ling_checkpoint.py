#!/usr/bin/env python3
"""Token scheduling, exact checkpoints, and recoverable metric publication."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import stat
import struct
from pathlib import Path
from typing import Callable, Iterable, Mapping, Protocol, Sequence, TypeVar

import torch
import numpy as np
from torch import Tensor

from ling_contract import Provenance, TrainingCursor


CHECKPOINT_SCHEMA_VERSION = 1
MILESTONE_INTERVAL_TOKENS = 10_000_000
_BOUNDARY_KIND_ORDER = ("milestone", "epoch", "phase_complete", "complete")
_BOUNDARY_KINDS = frozenset(_BOUNDARY_KIND_ORDER)
_CORPUS_ESTIMATE_KEYS = {
    "file_size",
    "mtime_ns",
    "offsets",
    "sampled_rows",
    "accepted_short_rows",
    "deferred_rows",
    "semantic_rejections",
    "token_quantiles",
    "estimated_epoch_eligible_tokens",
    "tokenizer_hashes",
}
_TOKEN_QUANTILE_KEYS = ("p0", "p25", "p50", "p75", "p100")
_SEMANTIC_REJECTION_KEYS = frozenset({"tool_sample", "over_max_context"})
_OBSERVED_T = TypeVar("_OBSERVED_T")


def _integer(value: object, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{label} must be at least {minimum}, got {value}")
    return value


def _finite_float(value: object, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if positive and result <= 0:
        raise ValueError(f"{label} must be positive, got {result}")
    return result


@dataclasses.dataclass(frozen=True)
class Boundary:
    kind: str
    global_tokens: int
    optimizer_steps: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError(f"boundary kind is unsupported: {self.kind!r}")
        kinds = self.kind.split("+")
        if (
            any(kind not in _BOUNDARY_KINDS for kind in kinds)
            or len(set(kinds)) != len(kinds)
            or kinds != sorted(kinds, key=_BOUNDARY_KIND_ORDER.index)
        ):
            raise ValueError(f"boundary kind is unsupported: {self.kind!r}")
        _integer(self.global_tokens, "boundary global_tokens")
        _integer(self.optimizer_steps, "boundary optimizer_steps")


def coalesce_boundaries(boundaries: Iterable[Boundary]) -> Boundary:
    values = tuple(boundaries)
    if not values:
        raise ValueError("cannot coalesce an empty boundary sequence")
    if any(not isinstance(boundary, Boundary) for boundary in values):
        raise TypeError("all coalesced boundaries must be Boundary values")
    token_steps = {(boundary.global_tokens, boundary.optimizer_steps) for boundary in values}
    if len(token_steps) != 1:
        raise ValueError("coalesced boundaries must share the same token and optimizer step")
    kinds = {
        kind
        for boundary in values
        for kind in boundary.kind.split("+")
    }
    combined = "+".join(kind for kind in _BOUNDARY_KIND_ORDER if kind in kinds)
    global_tokens, optimizer_steps = next(iter(token_steps))
    return Boundary(combined, global_tokens, optimizer_steps)


class TokenCosineScheduler:
    """Learning-rate schedule projected from the sampled one-epoch token count."""

    def __init__(
        self,
        estimated_epoch_tokens: int,
        warmup_fraction: float,
        peak_lr: float,
        final_fraction: float,
    ) -> None:
        estimate = _integer(
            estimated_epoch_tokens, "estimated_epoch_tokens", minimum=1
        )
        warmup = _finite_float(warmup_fraction, "warmup_fraction", positive=True)
        if warmup >= 1:
            raise ValueError("warmup_fraction must be below 1")
        peak = _finite_float(peak_lr, "peak_lr", positive=True)
        final = _finite_float(final_fraction, "final_fraction", positive=True)
        if final > 1:
            raise ValueError("final_fraction must be at most 1")
        phase1_tokens = 2 * estimate
        self.estimated_epoch_tokens = estimate
        self.total_tokens = phase1_tokens + math.ceil(phase1_tokens / 6)
        self.warmup_fraction = warmup
        self.warmup_tokens = max(1, math.ceil(self.total_tokens * warmup))
        self.peak_lr = peak
        self.final_fraction = final
        self.final_lr = peak * final
        self.last_tokens = 0

    def lr(self, global_tokens: int) -> float:
        tokens = _integer(global_tokens, "global_tokens")
        if tokens < self.warmup_tokens:
            return self.peak_lr * (tokens / self.warmup_tokens)
        if tokens >= self.total_tokens:
            return self.final_lr
        progress = (tokens - self.warmup_tokens) / (
            self.total_tokens - self.warmup_tokens
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.final_lr + (self.peak_lr - self.final_lr) * cosine

    def apply(self, optimizer: torch.optim.Optimizer, global_tokens: int) -> float:
        learning_rate = self.lr(global_tokens)
        if not optimizer.param_groups:
            raise RuntimeError("optimizer has no parameter groups")
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        self.last_tokens = global_tokens
        return learning_rate

    def state_dict(self) -> dict[str, object]:
        return {
            "estimated_epoch_tokens": self.estimated_epoch_tokens,
            "total_tokens": self.total_tokens,
            "warmup_fraction": self.warmup_fraction,
            "warmup_tokens": self.warmup_tokens,
            "peak_lr": self.peak_lr,
            "final_fraction": self.final_fraction,
            "final_lr": self.final_lr,
            "last_tokens": self.last_tokens,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        expected = set(self.state_dict())
        if not isinstance(state, Mapping) or set(state) != expected:
            raise RuntimeError("scheduler state schema mismatch")
        rebuilt = TokenCosineScheduler(
            estimated_epoch_tokens=_integer(
                state["estimated_epoch_tokens"], "scheduler estimated_epoch_tokens", minimum=1
            ),
            warmup_fraction=_finite_float(
                state["warmup_fraction"], "scheduler warmup_fraction", positive=True
            ),
            peak_lr=_finite_float(state["peak_lr"], "scheduler peak_lr", positive=True),
            final_fraction=_finite_float(
                state["final_fraction"], "scheduler final_fraction", positive=True
            ),
        )
        for name in ("total_tokens", "warmup_tokens"):
            if _integer(state[name], f"scheduler {name}", minimum=1) != getattr(rebuilt, name):
                raise RuntimeError(f"scheduler derived field drift: {name}")
        if _finite_float(state["final_lr"], "scheduler final_lr", positive=True) != rebuilt.final_lr:
            raise RuntimeError("scheduler derived field drift: final_lr")
        if rebuilt.estimated_epoch_tokens != self.estimated_epoch_tokens:
            raise RuntimeError("scheduler estimate mismatch on resume")
        if rebuilt.warmup_fraction != self.warmup_fraction:
            raise RuntimeError("scheduler warmup mismatch on resume")
        if rebuilt.peak_lr != self.peak_lr or rebuilt.final_fraction != self.final_fraction:
            raise RuntimeError("scheduler learning-rate contract mismatch on resume")
        self.last_tokens = _integer(state["last_tokens"], "scheduler last_tokens")


def _validated_scheduler_state(state: Mapping[str, object]) -> TokenCosineScheduler:
    expected = {
        "estimated_epoch_tokens",
        "total_tokens",
        "warmup_fraction",
        "warmup_tokens",
        "peak_lr",
        "final_fraction",
        "final_lr",
        "last_tokens",
    }
    if set(state) != expected:
        raise ValueError("checkpoint scheduler state schema mismatch")
    scheduler = TokenCosineScheduler(
        estimated_epoch_tokens=_integer(
            state["estimated_epoch_tokens"],
            "checkpoint scheduler estimated_epoch_tokens",
            minimum=1,
        ),
        warmup_fraction=_finite_float(
            state["warmup_fraction"],
            "checkpoint scheduler warmup_fraction",
            positive=True,
        ),
        peak_lr=_finite_float(
            state["peak_lr"], "checkpoint scheduler peak_lr", positive=True
        ),
        final_fraction=_finite_float(
            state["final_fraction"],
            "checkpoint scheduler final_fraction",
            positive=True,
        ),
    )
    try:
        scheduler.load_state_dict(state)
    except RuntimeError as error:
        raise ValueError(f"checkpoint scheduler state drift: {error}") from error
    return scheduler


def _validated_corpus_estimate(state: Mapping[str, object]) -> int:
    if set(state) != _CORPUS_ESTIMATE_KEYS:
        raise ValueError("checkpoint corpus estimate schema mismatch")
    file_size = _integer(
        state["file_size"], "checkpoint corpus estimate file_size", minimum=1
    )
    _integer(state["mtime_ns"], "checkpoint corpus estimate mtime_ns")
    offsets_value = state["offsets"]
    if isinstance(offsets_value, (str, bytes)) or not isinstance(
        offsets_value, Sequence
    ):
        raise TypeError("checkpoint corpus estimate offsets must be a sequence")
    offsets = tuple(
        _integer(offset, "checkpoint corpus estimate offset")
        for offset in offsets_value
    )
    sampled_rows = _integer(
        state["sampled_rows"], "checkpoint corpus estimate sampled_rows", minimum=1
    )
    if len(offsets) != sampled_rows:
        raise ValueError(
            "checkpoint corpus estimate offsets do not match sampled_rows"
        )
    expected_offsets = tuple(
        (file_size * (2 * index + 1)) // (2 * sampled_rows)
        for index in range(sampled_rows)
    )
    if offsets != expected_offsets:
        raise ValueError("checkpoint corpus estimate sample offsets drift")
    accepted = _integer(
        state["accepted_short_rows"],
        "checkpoint corpus estimate accepted_short_rows",
    )
    deferred = _integer(
        state["deferred_rows"], "checkpoint corpus estimate deferred_rows"
    )
    semantic = state["semantic_rejections"]
    if not isinstance(semantic, Mapping) or not set(semantic).issubset(
        _SEMANTIC_REJECTION_KEYS
    ):
        raise ValueError(
            "checkpoint corpus estimate semantic_rejections schema mismatch"
        )
    rejected = sum(
        _integer(count, f"checkpoint corpus estimate rejection {name}")
        for name, count in semantic.items()
    )
    if accepted + deferred + rejected != sampled_rows:
        raise ValueError("checkpoint corpus estimate sampled category counts drift")
    quantiles = state["token_quantiles"]
    if not isinstance(quantiles, Mapping) or set(quantiles) != set(
        _TOKEN_QUANTILE_KEYS
    ):
        raise ValueError("checkpoint corpus estimate token_quantiles schema mismatch")
    quantile_values = tuple(
        _integer(
            quantiles[name], f"checkpoint corpus estimate token quantile {name}"
        )
        for name in _TOKEN_QUANTILE_KEYS
    )
    if any(right < left for left, right in zip(quantile_values, quantile_values[1:])):
        raise ValueError("checkpoint corpus estimate token quantiles are not ordered")
    tokenizer_hashes = state["tokenizer_hashes"]
    if not isinstance(tokenizer_hashes, Mapping) or not tokenizer_hashes:
        raise ValueError("checkpoint corpus estimate tokenizer_hashes must be nonempty")
    for name, digest in tokenizer_hashes.items():
        if not isinstance(name, str) or not name:
            raise ValueError("checkpoint corpus estimate tokenizer hash name is invalid")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(
                f"checkpoint corpus estimate tokenizer hash is invalid: {name!r}"
            )
    return _integer(
        state["estimated_epoch_eligible_tokens"],
        "checkpoint corpus estimate estimated_epoch_eligible_tokens",
        minimum=1,
    )


@dataclasses.dataclass(frozen=True)
class AccumulationStep:
    valid_positions: int
    eligible_tokens: int
    forced: bool
    gradient_norm: float


class AccumulationObserver(Protocol):
    def record(
        self,
        name: str,
        operation: Callable[[], _OBSERVED_T],
    ) -> _OBSERVED_T: ...


def _observed(
    observer: AccumulationObserver | None,
    name: str,
    operation: Callable[[], _OBSERVED_T],
) -> _OBSERVED_T:
    if observer is None:
        return operation()
    record = getattr(observer, "record", None)
    if not callable(record):
        raise TypeError("token accumulator observer must expose callable record")
    return record(name, operation)


class TokenWeightedAccumulator:
    """Backpropagate valid-position weighted means and step on token boundaries."""

    def __init__(self, valid_tokens_per_step: int, grad_clip: float) -> None:
        self.valid_tokens_per_step = _integer(
            valid_tokens_per_step, "valid_tokens_per_step", minimum=1
        )
        self.grad_clip = _finite_float(grad_clip, "grad_clip", positive=True)
        self._valid_positions = 0
        self._eligible_tokens = 0

    @property
    def valid_positions(self) -> int:
        return self._valid_positions

    @property
    def eligible_tokens(self) -> int:
        return self._eligible_tokens

    @property
    def ready(self) -> bool:
        return self._valid_positions >= self.valid_tokens_per_step

    def backward(
        self,
        loss: Tensor,
        valid_positions: int,
        eligible_tokens: int,
        *,
        observer: AccumulationObserver | None = None,
    ) -> None:
        if not isinstance(loss, Tensor) or loss.numel() != 1:
            raise TypeError("loss must be a scalar torch.Tensor")
        valid = _integer(valid_positions, "valid_positions", minimum=1)
        eligible = _integer(eligible_tokens, "eligible_tokens")
        if eligible > valid:
            raise ValueError("eligible_tokens cannot exceed valid_positions")
        def require_finite_loss() -> None:
            if not bool(torch.isfinite(loss.detach().float()).all().item()):
                raise FloatingPointError("loss is non-finite")

        _observed(observer, "loss_finite_check", require_finite_loss)
        _observed(
            observer,
            "student_backward",
            lambda: (loss * (valid / self.valid_tokens_per_step)).backward(),
        )
        self._valid_positions += valid
        self._eligible_tokens += eligible

    def step(
        self,
        optimizer: torch.optim.Optimizer,
        parameters: Iterable[Tensor],
        *,
        force: bool = False,
        observer: AccumulationObserver | None = None,
    ) -> AccumulationStep:
        if self._valid_positions <= 0:
            raise RuntimeError("cannot step an empty token accumulator")
        if not self.ready and not force:
            raise RuntimeError(
                f"token accumulator has {self._valid_positions} valid positions; "
                f"requires {self.valid_tokens_per_step} or force=True"
            )
        trainable = tuple(parameter for parameter in parameters if parameter.requires_grad)
        if not trainable:
            raise RuntimeError("token accumulator received no trainable parameters")
        def require_finite_gradients() -> None:
            for index, parameter in enumerate(trainable):
                if parameter.grad is None:
                    raise RuntimeError(
                        f"missing gradient for trainable parameter {index}"
                    )
                if not bool(
                    torch.isfinite(parameter.grad.detach().float()).all().item()
                ):
                    raise FloatingPointError(
                        f"non-finite gradient for trainable parameter {index}"
                    )

        _observed(observer, "finite_checks", require_finite_gradients)

        def clip_gradients() -> float:
            correction = self.valid_tokens_per_step / self._valid_positions
            for parameter in trainable:
                parameter.grad.mul_(correction)
            norm = torch.nn.utils.clip_grad_norm_(
                trainable, self.grad_clip, error_if_nonfinite=True
            )
            gradient_norm = float(norm.detach().cpu().item())
            if not math.isfinite(gradient_norm):
                raise FloatingPointError("non-finite gradient norm")
            return gradient_norm

        gradient_norm = _observed(observer, "gradient_clip", clip_gradients)

        def step_optimizer() -> None:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        _observed(observer, "optimizer_step", step_optimizer)
        result = AccumulationStep(
            valid_positions=self._valid_positions,
            eligible_tokens=self._eligible_tokens,
            forced=bool(force and not self.ready),
            gradient_norm=gradient_norm,
        )
        self._valid_positions = 0
        self._eligible_tokens = 0
        return result


@dataclasses.dataclass(frozen=True)
class CheckpointState:
    model: Mapping[str, object]
    optimizer: Mapping[str, object]
    scheduler: Mapping[str, object]
    cursor: TrainingCursor
    provenance: Provenance
    rng_states: Mapping[str, object]
    elapsed_seconds: float
    corpus_estimate: Mapping[str, object]
    projected_total_tokens: int
    next_milestone_tokens: int
    tensorboard_purge_step: int
    publication_boundary: Boundary | None = None

    def __post_init__(self) -> None:
        for name in ("model", "optimizer", "scheduler", "rng_states", "corpus_estimate"):
            if not isinstance(getattr(self, name), Mapping):
                raise TypeError(f"checkpoint {name} must be a mapping")
        if not isinstance(self.cursor, TrainingCursor):
            raise TypeError("checkpoint cursor must be TrainingCursor")
        if self.cursor.phase not in {"phase1", "phase2", "phase3", "complete"}:
            raise ValueError(f"checkpoint cursor phase is unsupported: {self.cursor.phase!r}")
        _integer(self.cursor.epoch_index, "checkpoint cursor epoch_index")
        _integer(self.cursor.physical_row, "checkpoint cursor physical_row", minimum=-1)
        _integer(
            self.cursor.target_shard_index,
            "checkpoint cursor target_shard_index",
            minimum=-1,
        )
        _integer(
            self.cursor.global_eligible_tokens,
            "checkpoint cursor global_eligible_tokens",
        )
        _integer(
            self.cursor.phase_eligible_tokens,
            "checkpoint cursor phase_eligible_tokens",
        )
        _integer(self.cursor.optimizer_steps, "checkpoint cursor optimizer_steps")
        if self.cursor.phase_eligible_tokens > self.cursor.global_eligible_tokens:
            raise ValueError(
                "checkpoint cursor phase_eligible_tokens exceeds global_eligible_tokens"
            )
        if not isinstance(self.provenance, Provenance):
            raise TypeError("checkpoint provenance must be Provenance")
        scheduler = _validated_scheduler_state(self.scheduler)
        estimate = _validated_corpus_estimate(self.corpus_estimate)
        if scheduler.estimated_epoch_tokens != estimate:
            raise ValueError(
                "checkpoint scheduler estimate differs from corpus estimate"
            )
        if scheduler.last_tokens != self.cursor.global_eligible_tokens:
            raise ValueError(
                "checkpoint scheduler last_tokens differs from cursor global tokens"
            )
        _finite_float(self.elapsed_seconds, "checkpoint elapsed_seconds")
        if self.elapsed_seconds < 0:
            raise ValueError("checkpoint elapsed_seconds must be nonnegative")
        _integer(self.projected_total_tokens, "checkpoint projected_total_tokens", minimum=1)
        if self.projected_total_tokens != scheduler.total_tokens:
            raise ValueError(
                "checkpoint projected_total_tokens differs from scheduler total_tokens"
            )
        _integer(self.next_milestone_tokens, "checkpoint next_milestone_tokens", minimum=1)
        expected_milestone = (
            self.cursor.global_eligible_tokens // MILESTONE_INTERVAL_TOKENS + 1
        ) * MILESTONE_INTERVAL_TOKENS
        if self.next_milestone_tokens != expected_milestone:
            raise ValueError(
                "checkpoint next_milestone_tokens is not the next zero-anchored 10M boundary"
            )
        _integer(self.tensorboard_purge_step, "checkpoint tensorboard_purge_step")
        if self.tensorboard_purge_step not in {
            self.cursor.global_eligible_tokens,
            self.cursor.global_eligible_tokens + 1,
        }:
            raise ValueError(
                "checkpoint tensorboard purge step must equal global tokens or global tokens + 1"
            )
        if self.publication_boundary is not None and not isinstance(
            self.publication_boundary, Boundary
        ):
            raise TypeError("checkpoint publication_boundary must be Boundary or None")
        if self.publication_boundary is not None and (
            self.publication_boundary.global_tokens != self.cursor.global_eligible_tokens
            or self.publication_boundary.optimizer_steps != self.cursor.optimizer_steps
        ):
            raise ValueError("checkpoint publication boundary does not match its cursor")


_CHECKPOINT_KEYS = {
    "schema_version",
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
}


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return [_plain(child) for child in value]
    if isinstance(value, list):
        return [_plain(child) for child in value]
    return value


def _checkpoint_payload(state: CheckpointState) -> dict[str, object]:
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model": dict(state.model),
        "optimizer": dict(state.optimizer),
        "scheduler": dict(state.scheduler),
        "cursor": dataclasses.asdict(state.cursor),
        "provenance": {
            "payload": _plain(state.provenance.payload),
            "digest": state.provenance.digest,
        },
        "rng_states": dict(state.rng_states),
        "elapsed_seconds": float(state.elapsed_seconds),
        "corpus_estimate": _plain(state.corpus_estimate),
        "projected_total_tokens": state.projected_total_tokens,
        "next_milestone_tokens": state.next_milestone_tokens,
        "tensorboard_purge_step": state.tensorboard_purge_step,
        "publication_boundary": (
            dataclasses.asdict(state.publication_boundary)
            if state.publication_boundary is not None
            else None
        ),
    }


def checkpoint_state_digest(state: CheckpointState) -> str:
    """Hash every logical checkpoint field, including tensor bytes and RNG arrays."""

    if not isinstance(state, CheckpointState):
        raise TypeError("checkpoint state digest requires CheckpointState")
    digest = hashlib.sha256()

    def update(value: object) -> None:
        if value is None:
            digest.update(b"N")
        elif isinstance(value, bool):
            digest.update(b"B1" if value else b"B0")
        elif isinstance(value, int):
            digest.update(b"I" + str(value).encode() + b";")
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise FloatingPointError("checkpoint state contains a non-finite float")
            digest.update(b"F" + struct.pack("!d", value))
        elif isinstance(value, str):
            encoded = value.encode("utf-8")
            digest.update(b"S" + len(encoded).to_bytes(8, "big") + encoded)
        elif isinstance(value, bytes):
            digest.update(b"Y" + len(value).to_bytes(8, "big") + value)
        elif isinstance(value, Path):
            encoded = str(value).encode("utf-8")
            digest.update(b"P" + len(encoded).to_bytes(8, "big") + encoded)
        elif isinstance(value, Tensor):
            tensor = value.detach().to(device="cpu").contiguous()
            raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            digest.update(b"T")
            update(str(tensor.dtype))
            update(tuple(tensor.shape))
            digest.update(len(raw).to_bytes(8, "big") + raw)
        elif isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            digest.update(b"A")
            update(str(array.dtype))
            update(tuple(array.shape))
            raw = array.tobytes()
            digest.update(len(raw).to_bytes(8, "big") + raw)
        elif isinstance(value, np.generic):
            digest.update(b"G")
            update(str(value.dtype))
            update(value.item())
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            digest.update(b"D")
            update(type(value).__qualname__)
            for field in dataclasses.fields(value):
                update(field.name)
                update(getattr(value, field.name))
        elif isinstance(value, Mapping):
            digest.update(b"M" + len(value).to_bytes(8, "big"))
            ordered = sorted(
                value.items(),
                key=lambda item: (type(item[0]).__qualname__, repr(item[0])),
            )
            for key, child in ordered:
                update(key)
                update(child)
        elif isinstance(value, tuple):
            digest.update(b"U" + len(value).to_bytes(8, "big"))
            for child in value:
                update(child)
        elif isinstance(value, list):
            digest.update(b"L" + len(value).to_bytes(8, "big"))
            for child in value:
                update(child)
        else:
            raise TypeError(
                f"unsupported checkpoint state value for digest: {type(value).__name__}"
            )

    update(_checkpoint_payload(state))
    return digest.hexdigest()


def _temporary_path(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def create_fresh_run_dir_exclusive(destination: Path) -> Path:
    """Create one fresh run leaf and durably publish its parent entry."""

    destination = Path(destination)
    parent = destination.parent
    if parent.is_symlink() or not parent.is_dir():
        raise RuntimeError(f"fresh run parent directory is missing or unsafe: {parent}")
    try:
        os.mkdir(destination)
        _fsync_directory(parent)
    except FileExistsError as error:
        raise FileExistsError(
            f"fresh run directory already exists: {destination}"
        ) from error
    except OSError as error:
        raise RuntimeError(
            f"failed to create fresh run directory {destination}: {error}"
        ) from error
    return destination


def save_checkpoint_atomic(state: CheckpointState, destination: Path) -> None:
    if not isinstance(state, CheckpointState):
        raise TypeError("state must be CheckpointState")
    destination = Path(destination)
    temporary = _temporary_path(destination)
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale checkpoint temporary path exists: {temporary}")
    if destination.is_symlink() or (destination.exists() and not destination.is_file()):
        raise RuntimeError(f"checkpoint destination is unsafe: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.parent.is_symlink() or not destination.parent.is_dir():
        raise RuntimeError(f"checkpoint directory is unsafe: {destination.parent}")
    try:
        with temporary.open("xb") as handle:
            torch.save(_checkpoint_payload(state), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    except OSError as error:
        raise RuntimeError(f"failed to publish checkpoint {destination}: {error}") from error


def save_checkpoint_exclusive(state: CheckpointState, destination: Path) -> None:
    """Durably publish one immutable checkpoint without any overwrite path."""

    if not isinstance(state, CheckpointState):
        raise TypeError("state must be CheckpointState")
    destination = Path(destination)
    temporary = _temporary_path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(f"immutable checkpoint already exists: {destination}")
    if os.path.lexists(temporary):
        raise FileExistsError(f"stale checkpoint temporary path exists: {temporary}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.parent.is_symlink() or not destination.parent.is_dir():
        raise RuntimeError(f"checkpoint directory is unsafe: {destination.parent}")
    try:
        with temporary.open("xb") as handle:
            torch.save(_checkpoint_payload(state), handle)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination, follow_symlinks=False)
        except FileExistsError:
            raise FileExistsError(
                f"immutable checkpoint destination appeared during exclusive publish: {destination}"
            ) from None
        _fsync_directory(destination.parent)
        os.unlink(temporary)
        _fsync_directory(destination.parent)
    except FileExistsError:
        raise
    except OSError as error:
        raise RuntimeError(
            f"failed to publish immutable checkpoint {destination}: {error}"
        ) from error


def _load_checkpoint_with_link_count(
    source: Path,
    expected: Provenance,
    *,
    link_count: int,
) -> CheckpointState:
    descriptor: int | None = None
    try:
        descriptor = os.open(source, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = None
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != link_count:
                raise RuntimeError(
                    f"checkpoint recovery link count must be {link_count}: {source}"
                )
            try:
                payload = torch.load(handle, map_location="cpu", weights_only=False)
            except Exception as error:
                raise RuntimeError(
                    f"failed to load checkpoint recovery candidate {source}: {error}"
                ) from error
            after = os.fstat(handle.fileno())
        current = os.lstat(source)
        stable = (
            "st_dev",
            "st_ino",
            "st_mode",
            "st_nlink",
            "st_size",
            "st_mtime_ns",
            "st_ctime_ns",
        )
        if (
            any(getattr(before, name) != getattr(after, name) for name in stable)
            or any(getattr(before, name) != getattr(current, name) for name in stable)
        ):
            raise RuntimeError(
                f"checkpoint recovery candidate changed while loading: {source}"
            )
    except OSError as error:
        raise RuntimeError(
            f"failed to load checkpoint recovery candidate safely {source}: {error}"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return _checkpoint_state_from_payload(payload, expected)


def ensure_checkpoint_exclusive(state: CheckpointState, destination: Path) -> None:
    """Publish or recover an exact immutable checkpoint after rolling is durable."""

    if not isinstance(state, CheckpointState):
        raise TypeError("state must be CheckpointState")
    destination = Path(destination)
    temporary = _temporary_path(destination)
    destination_exists = os.path.lexists(destination)
    temporary_exists = os.path.lexists(temporary)
    expected_digest = checkpoint_state_digest(state)

    if not destination_exists and not temporary_exists:
        save_checkpoint_exclusive(state, destination)
        return

    if destination_exists and temporary_exists:
        destination_stat = os.lstat(destination)
        temporary_stat = os.lstat(temporary)
        if (
            not stat.S_ISREG(destination_stat.st_mode)
            or not stat.S_ISREG(temporary_stat.st_mode)
            or destination_stat.st_nlink != 2
            or temporary_stat.st_nlink != 2
            or (destination_stat.st_dev, destination_stat.st_ino)
            != (temporary_stat.st_dev, temporary_stat.st_ino)
        ):
            raise RuntimeError("immutable checkpoint recovery link identity drift")
        recovered = _load_checkpoint_with_link_count(
            temporary, state.provenance, link_count=2
        )
        if checkpoint_state_digest(recovered) != expected_digest:
            raise RuntimeError("immutable checkpoint recovery state identity drift")
        os.unlink(temporary)
        _fsync_directory(destination.parent)
    elif temporary_exists:
        recovered = load_checkpoint_strict(temporary, state.provenance)
        if checkpoint_state_digest(recovered) != expected_digest:
            raise RuntimeError("immutable checkpoint recovery state identity drift")
        try:
            os.link(temporary, destination, follow_symlinks=False)
        except FileExistsError:
            raise FileExistsError(
                f"immutable checkpoint destination appeared during recovery: {destination}"
            ) from None
        _fsync_directory(destination.parent)
        os.unlink(temporary)
        _fsync_directory(destination.parent)

    recovered = load_checkpoint_strict(destination, state.provenance)
    if checkpoint_state_digest(recovered) != expected_digest:
        raise RuntimeError("immutable checkpoint recovery state identity drift")


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"checkpoint {label} must be a mapping")
    return value


def _checkpoint_state_from_payload(
    payload: object, expected: Provenance
) -> CheckpointState:
    if not isinstance(payload, dict) or set(payload) != _CHECKPOINT_KEYS:
        raise RuntimeError("checkpoint root schema mismatch")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise RuntimeError("checkpoint schema version mismatch")
    provenance_payload = _mapping(payload["provenance"], "provenance")
    if set(provenance_payload) != {"payload", "digest"}:
        raise RuntimeError("checkpoint provenance schema mismatch")
    try:
        actual = Provenance(
            payload=_mapping(provenance_payload["payload"], "provenance payload"),
            digest=provenance_payload["digest"],
        )
    except Exception as error:
        raise RuntimeError(f"checkpoint provenance is invalid: {error}") from error
    if actual.digest != expected.digest or _plain(actual.payload) != _plain(expected.payload):
        raise RuntimeError(
            f"checkpoint provenance mismatch: expected {expected.digest}, got {actual.digest}"
        )
    cursor_payload = _mapping(payload["cursor"], "cursor")
    if set(cursor_payload) != {field.name for field in dataclasses.fields(TrainingCursor)}:
        raise RuntimeError("checkpoint cursor schema mismatch")
    try:
        cursor = TrainingCursor(**cursor_payload)
        boundary_payload = payload["publication_boundary"]
        boundary = None
        if boundary_payload is not None:
            mapped_boundary = _mapping(boundary_payload, "publication_boundary")
            if set(mapped_boundary) != {field.name for field in dataclasses.fields(Boundary)}:
                raise RuntimeError("checkpoint publication boundary schema mismatch")
            boundary = Boundary(**mapped_boundary)
        return CheckpointState(
            model=_mapping(payload["model"], "model"),
            optimizer=_mapping(payload["optimizer"], "optimizer"),
            scheduler=_mapping(payload["scheduler"], "scheduler"),
            cursor=cursor,
            provenance=actual,
            rng_states=_mapping(payload["rng_states"], "rng_states"),
            elapsed_seconds=payload["elapsed_seconds"],
            corpus_estimate=_mapping(payload["corpus_estimate"], "corpus_estimate"),
            projected_total_tokens=payload["projected_total_tokens"],
            next_milestone_tokens=payload["next_milestone_tokens"],
            tensorboard_purge_step=payload["tensorboard_purge_step"],
            publication_boundary=boundary,
        )
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"checkpoint field validation failed: {error}") from error


def load_checkpoint_strict(source: Path, expected: Provenance) -> CheckpointState:
    source = Path(source)
    temporary = _temporary_path(source)
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale checkpoint temporary path exists: {temporary}")
    if not isinstance(expected, Provenance):
        raise TypeError("expected provenance must be Provenance")
    try:
        descriptor = os.open(
            source,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
    except OSError as error:
        raise RuntimeError(f"failed to open checkpoint safely {source}: {error}") from error
    try:
        with os.fdopen(descriptor, "rb") as handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode):
                raise RuntimeError(f"checkpoint is not a regular file: {source}")
            if opened.st_nlink != 1:
                raise RuntimeError(
                    f"checkpoint link count must be exactly one: {source}"
                )
            try:
                payload = torch.load(handle, map_location="cpu", weights_only=False)
            except Exception as error:
                raise RuntimeError(
                    f"failed to load checkpoint {source}: {error}"
                ) from error
            after = os.fstat(handle.fileno())
            stable_fields = (
                "st_dev",
                "st_ino",
                "st_mode",
                "st_nlink",
                "st_size",
                "st_mtime_ns",
                "st_ctime_ns",
            )
            if any(
                getattr(opened, name) != getattr(after, name)
                for name in stable_fields
            ):
                raise RuntimeError(
                    f"checkpoint identity changed while loading: {source}"
                )
            current = os.stat(source, follow_symlinks=False)
            if (
                not stat.S_ISREG(current.st_mode)
                or current.st_nlink != 1
                or (current.st_dev, current.st_ino)
                != (opened.st_dev, opened.st_ino)
            ):
                raise RuntimeError(
                    f"checkpoint path identity changed before return: {source}"
                )
    except OSError as error:
        raise RuntimeError(f"failed to load checkpoint safely {source}: {error}") from error
    return _checkpoint_state_from_payload(payload, expected)


def load_checkpoint_strict_with_sha256(
    source: Path, expected: Provenance
) -> tuple[CheckpointState, str]:
    """Load and hash one immutable checkpoint through one verified descriptor."""

    source = Path(source)
    temporary = _temporary_path(source)
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale checkpoint temporary path exists: {temporary}")
    if not isinstance(expected, Provenance):
        raise TypeError("expected provenance must be Provenance")
    try:
        descriptor = os.open(
            source,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
    except OSError as error:
        raise RuntimeError(f"failed to open checkpoint safely {source}: {error}") from error
    try:
        with os.fdopen(descriptor, "rb") as handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode):
                raise RuntimeError(f"checkpoint is not a regular file: {source}")
            if opened.st_nlink != 1:
                raise RuntimeError(
                    f"checkpoint link count must be exactly one: {source}"
                )
            try:
                payload = torch.load(handle, map_location="cpu", weights_only=False)
            except Exception as error:
                raise RuntimeError(
                    f"failed to load checkpoint {source}: {error}"
                ) from error
            state = _checkpoint_state_from_payload(payload, expected)
            digest = hashlib.sha256()
            handle.seek(0)
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
            after = os.fstat(handle.fileno())
            stable_fields = (
                "st_dev",
                "st_ino",
                "st_mode",
                "st_nlink",
                "st_size",
                "st_mtime_ns",
                "st_ctime_ns",
            )
            if any(getattr(opened, name) != getattr(after, name) for name in stable_fields):
                raise RuntimeError(
                    f"checkpoint identity changed while loading and hashing: {source}"
                )
            try:
                current = os.stat(source, follow_symlinks=False)
            except OSError as error:
                raise RuntimeError(
                    f"checkpoint path identity changed before return: {source}: {error}"
                ) from error
            if (
                not stat.S_ISREG(current.st_mode)
                or current.st_nlink != 1
                or (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino)
            ):
                raise RuntimeError(
                    f"checkpoint path identity changed before return: {source}"
                )
            return state, digest.hexdigest()
    except OSError as error:
        raise RuntimeError(
            f"failed reading checkpoint securely {source}: {error}"
        ) from error


class _TensorboardWriter(Protocol):
    def add_scalar(self, name: str, value: float, step: int) -> None: ...

    def flush(self) -> None: ...


class _TensorboardWriterFactory(Protocol):
    def __call__(self, purge_step: int) -> _TensorboardWriter: ...


class PublicationCoordinator:
    """Publish checkpoint, eval, TensorBoard, then JSONL with crash repair."""

    def __init__(
        self,
        *,
        run_dir: Path,
        provenance: Provenance,
        checkpoint_factory: Callable[[Boundary], CheckpointState],
        tensorboard_writer_factory: _TensorboardWriterFactory,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        if self.run_dir.is_symlink():
            raise RuntimeError(f"publication run directory is unsafe: {self.run_dir}")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if not self.run_dir.is_dir():
            raise RuntimeError(f"publication run directory is missing: {self.run_dir}")
        if not isinstance(provenance, Provenance):
            raise TypeError("publication provenance must be Provenance")
        if not callable(checkpoint_factory):
            raise TypeError("checkpoint_factory must be callable")
        if not callable(tensorboard_writer_factory):
            raise TypeError("tensorboard_writer_factory must be callable")
        if on_event is not None and not callable(on_event):
            raise TypeError("on_event must be callable or None")
        self.provenance = provenance
        self.checkpoint_factory = checkpoint_factory
        self.tensorboard_writer_factory = tensorboard_writer_factory
        self.tensorboard_writer: _TensorboardWriter | None = None
        self.tensorboard_purge_step: int | None = None
        self.on_event = on_event
        self.checkpoint_path = self.run_dir / "rolling.pt"
        self.metrics_path = self.run_dir / "periodic_eval_metrics.jsonl"

    def _records(
        self, *, allow_torn_tail: bool = False
    ) -> tuple[list[dict[str, object]], bool]:
        if not self.metrics_path.exists() and not self.metrics_path.is_symlink():
            return [], False
        if self.metrics_path.is_symlink() or not self.metrics_path.is_file():
            raise RuntimeError(f"metrics path is unsafe: {self.metrics_path}")
        records: list[dict[str, object]] = []
        try:
            lines = self.metrics_path.read_bytes().splitlines(keepends=True)
            torn_tail = bool(lines and not lines[-1].endswith(b"\n"))
            if torn_tail:
                if not allow_torn_tail:
                    raise RuntimeError(
                        f"metrics JSONL line {len(lines)} lacks newline terminator"
                    )
                lines.pop()
            for line_number, raw_line in enumerate(lines, start=1):
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as error:
                    raise RuntimeError(
                        f"invalid metrics JSONL UTF-8 at line {line_number}: {error}"
                    ) from error
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise RuntimeError(
                        f"invalid metrics JSONL line {line_number}: {error}"
                    ) from error
                expected = {
                    "kind",
                    "global_tokens",
                    "optimizer_steps",
                    "metrics",
                    "provenance_digest",
                }
                if not isinstance(record, dict) or set(record) != expected:
                    raise RuntimeError(
                        f"metrics JSONL schema mismatch at line {line_number}"
                    )
                Boundary(
                    record["kind"], record["global_tokens"], record["optimizer_steps"]
                )
                if record["provenance_digest"] != self.provenance.digest:
                    raise RuntimeError(
                        f"metrics provenance mismatch at line {line_number}"
                    )
                self._metrics(record["metrics"])
                records.append(record)
        except OSError as error:
            raise RuntimeError(f"failed to read metrics {self.metrics_path}: {error}") from error
        return records, torn_tail

    @staticmethod
    def _metrics(value: object) -> dict[str, float]:
        if not isinstance(value, Mapping):
            raise TypeError("evaluation metrics must be a mapping")
        metrics: dict[str, float] = {}
        for name, raw_value in value.items():
            if not isinstance(name, str) or not name or "teacher_layer" in name:
                raise ValueError(f"invalid generic evaluation metric name: {name!r}")
            metrics[name] = _finite_float(raw_value, f"evaluation metric {name}")
        if not metrics:
            raise ValueError("evaluation metrics must be nonempty")
        return dict(sorted(metrics.items()))

    @staticmethod
    def _record_boundary(record: Mapping[str, object]) -> Boundary:
        return Boundary(
            kind=record["kind"],
            global_tokens=record["global_tokens"],
            optimizer_steps=record["optimizer_steps"],
        )

    def _append(self, boundary: Boundary, metrics: Mapping[str, float]) -> None:
        record = {
            "kind": boundary.kind,
            "global_tokens": boundary.global_tokens,
            "optimizer_steps": boundary.optimizer_steps,
            "metrics": dict(metrics),
            "provenance_digest": self.provenance.digest,
        }
        encoded = json.dumps(
            record, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ) + "\n"
        try:
            with self.metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            _fsync_directory(self.run_dir)
        except OSError as error:
            raise RuntimeError(f"failed to append metrics {self.metrics_path}: {error}") from error
        if self.on_event is not None:
            self.on_event("jsonl")

    def _ensure_tensorboard_writer(self, purge_step: int) -> _TensorboardWriter:
        purge = _integer(purge_step, "TensorBoard purge_step")
        if self.tensorboard_writer is None:
            writer = self.tensorboard_writer_factory(purge)
            if not callable(getattr(writer, "add_scalar", None)) or not callable(
                getattr(writer, "flush", None)
            ):
                raise TypeError(
                    "tensorboard_writer_factory returned a writer without add_scalar/flush"
                )
            self.tensorboard_writer = writer
            self.tensorboard_purge_step = purge
        return self.tensorboard_writer

    def _write_tensorboard(
        self,
        boundary: Boundary,
        metrics: Mapping[str, float],
        *,
        purge_step: int,
    ) -> None:
        writer = self._ensure_tensorboard_writer(purge_step)
        for name, value in metrics.items():
            writer.add_scalar(name, value, boundary.global_tokens)
        writer.flush()

    def publish(
        self,
        boundary: Boundary,
        evaluate: Callable[[Boundary], Mapping[str, float]],
        *,
        pending_gradients: int,
        after_checkpoint: Callable[[CheckpointState], None] | None = None,
    ) -> None:
        if not isinstance(boundary, Boundary):
            raise TypeError("publication boundary must be Boundary")
        if not callable(evaluate):
            raise TypeError("evaluate must be callable")
        if after_checkpoint is not None and not callable(after_checkpoint):
            raise TypeError("after_checkpoint must be callable or None")
        pending = _integer(pending_gradients, "publication pending_gradients")
        if pending != 0:
            raise RuntimeError(
                f"publication pending_gradients must be zero, got {pending}"
            )
        records, _ = self._records()
        tensorboard_purge_step = 0
        if self.checkpoint_path.exists() or self.checkpoint_path.is_symlink():
            checkpoint = load_checkpoint_strict(self.checkpoint_path, self.provenance)
            previous = checkpoint.publication_boundary
            if previous is None:
                raise RuntimeError("rolling checkpoint lacks a publication boundary")
            matching_previous = [
                record for record in records if self._record_boundary(record) == previous
            ]
            if len(matching_previous) != 1:
                raise RuntimeError(
                    "rolling checkpoint has an incomplete or duplicate publication; "
                    "call reconcile_and_repair"
                )
            if previous == boundary:
                self._ensure_tensorboard_writer(previous.global_tokens + 1)
                return
            if boundary.global_tokens <= previous.global_tokens:
                raise RuntimeError(
                    "publication boundary regresses behind the rolling checkpoint"
                )
            if boundary.optimizer_steps <= previous.optimizer_steps:
                raise RuntimeError(
                    "publication optimizer step must strictly increase with global tokens"
                )
            if any(self._record_boundary(record) == boundary for record in records):
                raise RuntimeError(
                    "future publication boundary already exists beyond the rolling checkpoint"
                )
            tensorboard_purge_step = previous.global_tokens + 1
        elif records:
            raise RuntimeError("metrics exist without a rolling checkpoint")
        state = self.checkpoint_factory(boundary)
        if not isinstance(state, CheckpointState):
            raise TypeError("checkpoint_factory must return CheckpointState")
        if state.provenance.digest != self.provenance.digest:
            raise RuntimeError("checkpoint_factory returned mismatched provenance")
        if state.publication_boundary != boundary:
            raise RuntimeError("checkpoint_factory returned mismatched publication boundary")
        if state.tensorboard_purge_step != boundary.global_tokens:
            raise RuntimeError(
                "checkpoint_factory must store the incomplete-boundary TensorBoard purge step"
            )
        if (
            state.cursor.global_eligible_tokens != boundary.global_tokens
            or state.cursor.optimizer_steps != boundary.optimizer_steps
        ):
            raise RuntimeError("checkpoint cursor does not match publication boundary")
        save_checkpoint_atomic(state, self.checkpoint_path)
        if after_checkpoint is not None:
            after_checkpoint(state)
        metrics = self._metrics(evaluate(boundary))
        self._write_tensorboard(
            boundary, metrics, purge_step=tensorboard_purge_step
        )
        self._append(boundary, metrics)

    def _rewrite_records(self, records: list[dict[str, object]]) -> None:
        temporary = _temporary_path(self.metrics_path)
        if temporary.exists() or temporary.is_symlink():
            raise FileExistsError(f"stale metrics temporary path exists: {temporary}")
        encoded = "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            + "\n"
            for record in records
        )
        try:
            with temporary.open("x", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.metrics_path)
            _fsync_directory(self.run_dir)
        except OSError as error:
            raise RuntimeError(f"failed to repair metrics {self.metrics_path}: {error}") from error

    def reconcile_and_repair(
        self,
        evaluate: Callable[[Boundary], Mapping[str, float]],
    ) -> None:
        if not callable(evaluate):
            raise TypeError("evaluate must be callable")
        if not self.checkpoint_path.exists() and not self.checkpoint_path.is_symlink():
            records, torn_tail = self._records(allow_torn_tail=True)
            if records or torn_tail:
                raise RuntimeError("metrics exist without a rolling checkpoint")
            return
        checkpoint = load_checkpoint_strict(self.checkpoint_path, self.provenance)
        boundary = checkpoint.publication_boundary
        if boundary is None:
            raise RuntimeError("rolling checkpoint lacks a publication boundary")
        records, torn_tail = self._records(allow_torn_tail=True)
        retained = [
            record
            for record in records
            if _integer(record["global_tokens"], "metrics global_tokens")
            <= checkpoint.cursor.global_eligible_tokens
        ]
        if retained != records or torn_tail:
            self._rewrite_records(retained)
        matching = [record for record in retained if self._record_boundary(record) == boundary]
        if len(matching) > 1:
            raise RuntimeError("duplicate completed publication boundary")
        if matching:
            self._ensure_tensorboard_writer(boundary.global_tokens + 1)
            return
        metrics = self._metrics(evaluate(boundary))
        self._write_tensorboard(
            boundary, metrics, purge_step=boundary.global_tokens
        )
        self._append(boundary, metrics)


__all__ = [
    "AccumulationStep",
    "Boundary",
    "CheckpointState",
    "PublicationCoordinator",
    "TokenCosineScheduler",
    "TokenWeightedAccumulator",
    "coalesce_boundaries",
    "checkpoint_state_digest",
    "create_fresh_run_dir_exclusive",
    "ensure_checkpoint_exclusive",
    "load_checkpoint_strict",
    "load_checkpoint_strict_with_sha256",
    "save_checkpoint_atomic",
    "save_checkpoint_exclusive",
]
