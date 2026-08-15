#!/usr/bin/env python3
"""Strict projection and reconstruction of Ling training dashboard metrics."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import stat
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol


RAW_SECONDS_TO_TPS = {
    "performance/teacher_target_seconds": "performance/teacher_target_tokens_per_second",
    "performance/student_forward_seconds": "performance/student_forward_tokens_per_second",
    "performance/loss_backward_seconds": "performance/loss_backward_tokens_per_second",
}
END_TO_END_TPS = "performance/end_to_end_tokens_per_second"


class _ScalarWriter(Protocol):
    def add_scalar(self, name: str, value: float, step: int) -> None: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


@dataclasses.dataclass(frozen=True)
class RebuildReport:
    records_seen: int
    records_written: int
    gradient_norm_points: int
    checkpoint_tokens: int
    emitted_tags: tuple[str, ...]


def _metric_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise FloatingPointError(f"{label} must be finite")
    return number


def project_training_metrics(
    values: Mapping[str, object],
    *,
    eligible_tokens: int,
    global_tokens: int | None = None,
    elapsed_seconds: float | None = None,
) -> dict[str, float]:
    """Project durable raw metrics into the requested TensorBoard units."""

    if not isinstance(values, Mapping) or not values:
        raise TypeError("training metric projection requires a nonempty mapping")
    eligible = _integer(eligible_tokens, "eligible tokens", minimum=1)
    if (global_tokens is None) != (elapsed_seconds is None):
        raise ValueError(
            "global tokens and elapsed seconds must be provided together"
        )
    global_count: int | None = None
    elapsed_total: float | None = None
    if global_tokens is not None and elapsed_seconds is not None:
        global_count = _integer(global_tokens, "global tokens", minimum=1)
        if eligible > global_count:
            raise ValueError("eligible tokens cannot exceed global tokens")
        elapsed_total = _metric_number(elapsed_seconds, "elapsed seconds")
        if elapsed_total <= 0:
            raise ValueError("elapsed seconds must be positive")
    projected: dict[str, float] = {}
    for name, value in values.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"training metric projection name is invalid: {name!r}")
        projected[name] = _metric_number(value, f"training metric {name}")
    for seconds_name, tps_name in RAW_SECONDS_TO_TPS.items():
        if seconds_name not in projected:
            continue
        if tps_name in projected:
            raise ValueError(
                "training metric projection collision between raw and derived tags: "
                f"{seconds_name!r}/{tps_name!r}"
            )
        elapsed = projected.pop(seconds_name)
        if elapsed <= 0:
            raise ValueError(f"training metric {seconds_name} must be positive")
        projected[tps_name] = eligible / elapsed
    if END_TO_END_TPS in projected:
        raise ValueError(
            "training metric projection collision with derived tag: "
            f"{END_TO_END_TPS!r}"
        )
    if global_count is not None and elapsed_total is not None:
        projected[END_TO_END_TPS] = global_count / elapsed_total
    return dict(sorted(projected.items()))


def _reject_symlink_ancestors(path: Path, label: str) -> Path:
    absolute = Path(path).absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current /= part
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            break
        except OSError as error:
            raise RuntimeError(
                f"failed inspecting {label} path component {current}: {error}"
            ) from error
        if stat.S_ISLNK(metadata.st_mode):
            raise RuntimeError(f"{label} has a symlink path component: {current}")
    return absolute


def _read_regular_file(path: Path, label: str) -> bytes:
    path = _reject_symlink_ancestors(path, label)
    if not hasattr(os, "O_NOFOLLOW"):
        raise RuntimeError(f"{label} requires O_NOFOLLOW support")
    descriptor: int | None = None
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or metadata.st_nlink != 1
        ):
            raise RuntimeError(f"{label} is not a safe regular file: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError as error:
        raise RuntimeError(f"failed reading {label} {path}: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _integer(value: object, label: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RuntimeError(f"{label} must be an integer at least {minimum}")
    return value


def _default_writer_factory(path: Path, purge_step: int) -> _ScalarWriter:
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(
        log_dir=str(path),
        purge_step=purge_step,
        max_queue=100,
        flush_secs=1,
    )


def rebuild_training_history(
    metrics_path: Path,
    destination: Path,
    *,
    checkpoint_tokens: int,
    checkpoint_elapsed_seconds: float,
    interval_tokens: int = 2_000_000,
    provenance_digest: str,
    writer_factory: Callable[[Path, int], _ScalarWriter] | None = None,
) -> RebuildReport:
    """Strictly rebuild one TensorBoard training stream through a checkpoint."""

    bound = _integer(checkpoint_tokens, "checkpoint tokens", minimum=1)
    interval = _integer(interval_tokens, "TensorBoard interval tokens", minimum=1)
    checkpoint_elapsed = _metric_number(
        checkpoint_elapsed_seconds, "checkpoint elapsed seconds"
    )
    if checkpoint_elapsed <= 0:
        raise ValueError("checkpoint elapsed seconds must be positive")
    if (
        not isinstance(provenance_digest, str)
        or len(provenance_digest) != 64
        or any(character not in "0123456789abcdef" for character in provenance_digest)
    ):
        raise ValueError("rebuild provenance digest must be lowercase SHA-256")
    source = _reject_symlink_ancestors(Path(metrics_path), "metrics source")
    destination = _reject_symlink_ancestors(
        Path(destination), "TensorBoard rebuild destination"
    )
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(
            f"TensorBoard rebuild destination already exists: {destination}"
        )
    if destination.parent.is_symlink() or not destination.parent.is_dir():
        raise FileNotFoundError(
            f"TensorBoard rebuild destination parent is missing or unsafe: "
            f"{destination.parent}"
        )

    encoded = _read_regular_file(source, "training metrics")
    if not encoded or not encoded.endswith(b"\n"):
        raise RuntimeError("training metrics must end with a complete newline")

    retained: list[tuple[int, dict[str, float]]] = []
    previous_tokens = 0
    previous_steps = 0
    checkpoint_found = False
    required_seconds = set(RAW_SECONDS_TO_TPS)
    next_emit_tokens = interval
    bucket_tokens = 0
    bucket_seconds = {name: 0.0 for name in RAW_SECONDS_TO_TPS}
    bucket_latest_metrics: dict[str, object] | None = None
    bucket_latest_norm: float | None = None
    lines = encoded.splitlines()
    for line_number, raw_line in enumerate(lines, start=1):
        try:
            record = json.loads(raw_line)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"training metrics line {line_number} is malformed JSON"
            ) from error
        expected = {
            "global_tokens",
            "optimizer_steps",
            "metrics",
            "provenance_digest",
        }
        if not isinstance(record, dict) or set(record) != expected:
            raise RuntimeError(
                f"training metrics line {line_number} schema mismatch"
            )
        if record["provenance_digest"] != provenance_digest:
            raise RuntimeError(
                f"training metrics provenance mismatch at line {line_number}"
            )
        tokens = _integer(
            record["global_tokens"],
            f"training metrics global tokens at line {line_number}",
            minimum=1,
        )
        if tokens <= previous_tokens:
            raise RuntimeError(
                f"training metrics global tokens regress at line {line_number}"
            )
        token_delta = tokens - previous_tokens
        steps = _integer(
            record["optimizer_steps"],
            f"training metrics optimizer steps at line {line_number}",
            minimum=0,
        )
        if steps not in {previous_steps, previous_steps + 1}:
            raise RuntimeError(
                f"training metrics optimizer step discontinuity at line {line_number}"
            )
        raw_metrics = record["metrics"]
        if not isinstance(raw_metrics, Mapping) or not raw_metrics:
            raise RuntimeError(
                f"training metrics payload is invalid at line {line_number}"
            )
        metrics = dict(raw_metrics)
        missing_seconds = required_seconds.difference(metrics)
        if missing_seconds:
            raise RuntimeError(
                f"training metrics raw seconds are missing at line {line_number}: "
                f"{tuple(sorted(missing_seconds))}"
            )
        for seconds_name in RAW_SECONDS_TO_TPS:
            seconds = _metric_number(metrics[seconds_name], seconds_name)
            if seconds <= 0:
                raise ValueError(
                    f"training metric {seconds_name} must be positive at "
                    f"line {line_number}"
                )
        step_increment = steps == previous_steps + 1
        norm_name = "optimization/gradient_norm"
        if step_increment:
            if norm_name not in metrics:
                raise RuntimeError(
                    f"optimizer step requires gradient norm at line {line_number}"
                )
            norm = _metric_number(metrics[norm_name], norm_name)
            if norm <= 0:
                raise ValueError(
                    f"optimizer step gradient norm must be positive at line {line_number}"
                )
        elif norm_name in metrics:
            norm = _metric_number(metrics[norm_name], norm_name)
            if norm != 0.0:
                raise RuntimeError(
                    f"non-step gradient norm must be absent or legacy zero at "
                    f"line {line_number}"
                )
            del metrics[norm_name]
        project_training_metrics(metrics, eligible_tokens=token_delta)
        if tokens <= bound:
            bucket_tokens += token_delta
            for seconds_name in RAW_SECONDS_TO_TPS:
                bucket_seconds[seconds_name] += float(metrics[seconds_name])
            bucket_latest_metrics = metrics
            if norm_name in metrics:
                bucket_latest_norm = float(metrics[norm_name])
            if tokens >= next_emit_tokens or tokens == bound:
                aggregated = dict(bucket_latest_metrics)
                for seconds_name, seconds in bucket_seconds.items():
                    aggregated[seconds_name] = seconds
                if bucket_latest_norm is not None:
                    aggregated[norm_name] = bucket_latest_norm
                projected = project_training_metrics(
                    aggregated,
                    eligible_tokens=bucket_tokens,
                    global_tokens=(tokens if tokens == bound else None),
                    elapsed_seconds=(checkpoint_elapsed if tokens == bound else None),
                )
                retained.append((tokens, projected))
                bucket_tokens = 0
                bucket_seconds = {name: 0.0 for name in RAW_SECONDS_TO_TPS}
                bucket_latest_metrics = None
                bucket_latest_norm = None
                while next_emit_tokens <= tokens:
                    next_emit_tokens += interval
        if tokens == bound:
            checkpoint_found = True
        previous_tokens = tokens
        previous_steps = steps

    if not checkpoint_found:
        raise RuntimeError(
            f"training metrics do not contain exact checkpoint tokens {bound}"
        )
    if not retained:
        raise RuntimeError("training metrics rebuild retained no records")

    destination.mkdir(mode=0o700)
    factory = _default_writer_factory if writer_factory is None else writer_factory
    writer = factory(destination, 0)
    emitted_tags: set[str] = set()
    try:
        for tokens, metrics in retained:
            for name, value in metrics.items():
                writer.add_scalar(name, value, tokens)
                emitted_tags.add(name)
        writer.flush()
    finally:
        writer.close()
    return RebuildReport(
        records_seen=len(lines),
        records_written=len(retained),
        gradient_norm_points=sum(
            1
            for ignored_tokens, metrics in retained
            if "optimization/gradient_norm" in metrics
        ),
        checkpoint_tokens=bound,
        emitted_tags=tuple(sorted(emitted_tags)),
    )


__all__ = [
    "END_TO_END_TPS",
    "RAW_SECONDS_TO_TPS",
    "RebuildReport",
    "project_training_metrics",
    "rebuild_training_history",
]
