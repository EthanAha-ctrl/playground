#!/usr/bin/env python3
"""Bounded, strict observer for the six formal Phase-1 launch conditions."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import stat
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence, runtime_checkable

from ling_contract import CONFIG_PATH, build_provenance, load_config
from ling_launch import (
    RUN_MANIFEST_NAME,
    VerifiedLaunchBundle,
    verify_launch_bundle,
)


OBSERVATION_NAME = "launch-observation.json"
TRAINING_METRICS_NAME = "metrics.jsonl"


@dataclass(frozen=True)
class LaunchSnapshot:
    session_alive: bool
    bundle: VerifiedLaunchBundle | None
    metric_global_tokens: int | None
    metric_optimizer_steps: int | None
    teacher_target_seconds: float | None
    allocated_bytes: int | None
    reserved_bytes: int | None
    tensorboard_files: tuple[tuple[str, int], ...]
    trainer_gpu_memory_mib: int | None

    @property
    def ready(self) -> bool:
        return (
            self.session_alive
            and self.bundle is not None
            and self.metric_global_tokens is not None
            and self.metric_optimizer_steps is not None
            and self.teacher_target_seconds is not None
            and self.allocated_bytes is not None
            and self.reserved_bytes is not None
            and bool(self.tensorboard_files)
            and self.trainer_gpu_memory_mib is not None
            and self.trainer_gpu_memory_mib > 0
        )

    def missing(self) -> tuple[str, ...]:
        values: list[str] = []
        if not self.session_alive:
            values.append("tmux_session")
        if self.bundle is None:
            values.append("launch_bundle")
        if self.metric_global_tokens is None:
            values.append("first_finite_metric")
        if not self.tensorboard_files:
            values.append("tensorboard_event")
        if self.trainer_gpu_memory_mib is None:
            values.append("trainer_gpu_allocation")
        return tuple(values)


@runtime_checkable
class LaunchObserverRuntime(Protocol):
    def inspect(self, timeout_seconds: float) -> LaunchSnapshot: ...

    def publish_success(self, snapshot: LaunchSnapshot, deadline: float) -> Path: ...

    def revoke_success(self, path: Path, snapshot: LaunchSnapshot) -> None: ...


def _finite_number(value: object, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number) or (positive and number <= 0):
        raise RuntimeError(f"{label} is invalid: {number!r}")
    return number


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


def _stable_regular_file(path: Path, label: str, *, hash_contents: bool) -> tuple[os.stat_result, str | None]:
    absolute = _absolute_without_symlinks(path, label)
    descriptor: int | None = None
    digest = hashlib.sha256() if hash_contents else None
    try:
        descriptor = os.open(absolute, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise RuntimeError(f"{label} is unsafe: {absolute}")
        if digest is not None:
            with os.fdopen(descriptor, "rb") as handle:
                descriptor = None
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
                after = os.fstat(handle.fileno())
        else:
            after = os.fstat(descriptor)
        current = os.lstat(absolute)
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
            raise RuntimeError(f"{label} changed while validating: {absolute}")
        return before, None if digest is None else digest.hexdigest()
    except FileNotFoundError:
        raise FileNotFoundError(f"{label} is missing: {absolute}") from None
    except OSError as error:
        raise RuntimeError(f"failed validating {label} {absolute}: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _read_stable_regular_file(path: Path, label: str) -> bytes:
    absolute = _absolute_without_symlinks(path, label)
    descriptor: int | None = None
    try:
        descriptor = os.open(absolute, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise RuntimeError(f"{label} is unsafe: {absolute}")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = None
            encoded = handle.read()
            after = os.fstat(handle.fileno())
        current = os.lstat(absolute)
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
            raise RuntimeError(f"{label} changed while reading: {absolute}")
        return encoded
    except FileNotFoundError:
        raise FileNotFoundError(f"{label} is missing: {absolute}") from None
    except OSError as error:
        raise RuntimeError(f"failed reading {label} {absolute}: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _verify_corpus_sample_inputs(
    corpus_path: Path,
    tokenizer_root: Path,
    estimate: Mapping[str, object],
) -> None:
    if not isinstance(estimate, Mapping):
        raise TypeError("launch corpus sample must be a mapping")
    metadata, _ = _stable_regular_file(
        corpus_path, "launch corpus sample input", hash_contents=False
    )
    if (
        estimate.get("file_size") != metadata.st_size
        or estimate.get("mtime_ns") != metadata.st_mtime_ns
    ):
        raise RuntimeError(
            "launch corpus sample input drift: expected size/mtime "
            f"{estimate.get('file_size')}/{estimate.get('mtime_ns')}, got "
            f"{metadata.st_size}/{metadata.st_mtime_ns}"
        )
    root = _absolute_without_symlinks(tokenizer_root, "launch tokenizer root")
    try:
        root_metadata = os.lstat(root)
    except OSError as error:
        raise RuntimeError(f"failed inspecting launch tokenizer root {root}: {error}") from error
    if not stat.S_ISDIR(root_metadata.st_mode):
        raise RuntimeError(f"launch tokenizer root is unsafe: {root}")
    hashes = estimate.get("tokenizer_hashes")
    if not isinstance(hashes, Mapping) or not hashes:
        raise RuntimeError("launch corpus sample tokenizer hashes are invalid")
    for filename, expected in hashes.items():
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise RuntimeError(f"launch tokenizer filename is unsafe: {filename!r}")
        _, actual = _stable_regular_file(
            root / filename,
            f"launch tokenizer sample input {filename}",
            hash_contents=True,
        )
        if actual != expected:
            raise RuntimeError(
                f"launch tokenizer sample input drift for {filename}: "
                f"expected {expected}, got {actual}"
            )


def _first_training_metric(path: Path, provenance_digest: str) -> dict[str, object] | None:
    if not os.path.lexists(path):
        return None
    raw = _read_stable_regular_file(path, "training metrics")
    if not raw or not raw.endswith(b"\n"):
        raise RuntimeError("training metrics is empty or has a torn tail")
    first = raw.splitlines()[0]
    try:
        record = json.loads(first)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"failed parsing first training metric: {error}") from error
    expected = {"global_tokens", "optimizer_steps", "metrics", "provenance_digest"}
    if not isinstance(record, dict) or set(record) != expected:
        raise RuntimeError("first training metric schema is invalid")
    if record["provenance_digest"] != provenance_digest:
        raise RuntimeError("first training metric provenance mismatch")
    for name in ("global_tokens", "optimizer_steps"):
        if isinstance(record[name], bool) or not isinstance(record[name], int) or record[name] < 0:
            raise RuntimeError(f"first training metric {name} is invalid")
    metrics = record["metrics"]
    if not isinstance(metrics, dict) or not metrics:
        raise RuntimeError("first training metric payload is invalid")
    for name, value in metrics.items():
        if not isinstance(name, str) or not name:
            raise RuntimeError("first training metric name is invalid")
        _finite_number(value, f"first training metric {name}")
    required = {
        "performance/teacher_target_seconds",
        "memory/allocated_bytes",
        "memory/reserved_bytes",
    }
    if not required.issubset(metrics):
        raise RuntimeError("first training metric lacks teacher/memory launch evidence")
    teacher = _finite_number(
        metrics["performance/teacher_target_seconds"],
        "teacher target seconds",
        positive=True,
    )
    allocated = _finite_number(
        metrics["memory/allocated_bytes"], "allocated bytes", positive=True
    )
    reserved = _finite_number(
        metrics["memory/reserved_bytes"], "reserved bytes", positive=True
    )
    if not allocated <= reserved:
        raise RuntimeError("first training metric memory ordering is invalid")
    return {
        "global_tokens": record["global_tokens"],
        "optimizer_steps": record["optimizer_steps"],
        "teacher_target_seconds": teacher,
        "allocated_bytes": int(allocated),
        "reserved_bytes": int(reserved),
    }


def _run_checked(
    command: Sequence[str], label: str, *, timeout_seconds: float
) -> subprocess.CompletedProcess[str]:
    timeout = _finite_number(timeout_seconds, f"{label} timeout", positive=True)
    try:
        return subprocess.run(
            tuple(command),
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"{label} timed out after {timeout:.3f}s") from error
    except OSError as error:
        raise RuntimeError(f"failed executing {label}: {error}") from error


class ProductionLaunchObserverRuntime:
    def __init__(self, run_dir: Path, config_path: Path, session_name: str) -> None:
        self.run_dir = Path(run_dir).absolute()
        self.config_path = Path(config_path).absolute()
        if not session_name or any(character.isspace() for character in session_name):
            raise ValueError("tmux session name is invalid")
        self.session_name = session_name
        self._config = None
        self._provenance = None
        self._published_observation_identity: tuple[int, int] | None = None

    def _expected(self):
        if self._config is None or self._provenance is None:
            config = load_config(self.config_path)
            config = dataclasses.replace(
                config,
                paths=dataclasses.replace(config.paths, output_root=self.run_dir),
            )
            self._config = config
            self._provenance = build_provenance(config)
        return self._config, self._provenance

    def _session_alive(self, timeout_seconds: float) -> bool:
        result = _run_checked(
            ("tmux", "has-session", "-t", self.session_name),
            "tmux session check",
            timeout_seconds=timeout_seconds,
        )
        if result.returncode not in {0, 1}:
            raise RuntimeError(
                f"tmux session check failed rc={result.returncode}: {result.stderr.strip()}"
            )
        return result.returncode == 0

    def _tensorboard(self) -> tuple[tuple[str, int], ...]:
        root = self.run_dir / "tensorboard"
        if not root.exists() and not root.is_symlink():
            return ()
        if root.is_symlink() or not root.is_dir():
            raise RuntimeError(f"TensorBoard root is unsafe: {root}")
        records: list[tuple[str, int]] = []
        for path in sorted(root.rglob("events.out.tfevents.*")):
            try:
                metadata = os.lstat(path)
            except OSError as error:
                raise RuntimeError(f"failed inspecting TensorBoard event {path}: {error}") from error
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                raise RuntimeError(f"TensorBoard event is unsafe: {path}")
            if metadata.st_size > 0:
                records.append((str(path.relative_to(self.run_dir)), metadata.st_size))
        return tuple(records)

    def _gpu_memory(self, pid: int, timeout_seconds: float) -> int | None:
        result = _run_checked(
            (
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ),
            "nvidia-smi compute process query",
            timeout_seconds=timeout_seconds,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"nvidia-smi query failed rc={result.returncode}: {result.stderr.strip()}"
            )
        matches: list[int] = []
        for line in result.stdout.splitlines():
            fields = tuple(value.strip() for value in line.split(","))
            if len(fields) != 2:
                raise RuntimeError(f"nvidia-smi output schema is invalid: {line!r}")
            try:
                process_id, memory = int(fields[0]), int(fields[1])
            except ValueError as error:
                raise RuntimeError(f"nvidia-smi output value is invalid: {line!r}") from error
            if process_id == pid:
                matches.append(memory)
        if len(matches) > 1:
            raise RuntimeError(f"nvidia-smi returned duplicate trainer PID {pid}")
        return None if not matches else matches[0]

    def inspect(self, timeout_seconds: float) -> LaunchSnapshot:
        timeout = _finite_number(timeout_seconds, "inspection timeout", positive=True)
        deadline = time.monotonic() + timeout

        def remaining(label: str) -> float:
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise TimeoutError(f"launch inspection timed out before {label}")
            return budget

        session_alive = self._session_alive(remaining("tmux session check"))
        if not session_alive:
            raise RuntimeError(f"tmux session died before launch success: {self.session_name}")
        manifest = self.run_dir / RUN_MANIFEST_NAME
        if not manifest.exists() and not manifest.is_symlink():
            for name in ("resolved_config.json.tmp", "run_manifest.json.tmp"):
                if os.path.lexists(self.run_dir / name):
                    raise FileExistsError(f"stale partial launch artifact: {self.run_dir / name}")
            return LaunchSnapshot(True, None, None, None, None, None, None, (), None)
        config, provenance = self._expected()
        bundle = verify_launch_bundle(
            self.run_dir,
            expected_config=config,
            expected_provenance=provenance,
            require_live_process=True,
        )
        _verify_corpus_sample_inputs(
            config.paths.structured_corpus,
            config.tokenizer.path,
            bundle.corpus_estimate,
        )
        metric = _first_training_metric(
            self.run_dir / TRAINING_METRICS_NAME, provenance.digest
        )
        tensorboard = self._tensorboard()
        gpu_memory = self._gpu_memory(
            bundle.pid, remaining("nvidia-smi compute process query")
        )
        return LaunchSnapshot(
            session_alive=True,
            bundle=bundle,
            metric_global_tokens=None if metric is None else int(metric["global_tokens"]),
            metric_optimizer_steps=None if metric is None else int(metric["optimizer_steps"]),
            teacher_target_seconds=None if metric is None else float(metric["teacher_target_seconds"]),
            allocated_bytes=None if metric is None else int(metric["allocated_bytes"]),
            reserved_bytes=None if metric is None else int(metric["reserved_bytes"]),
            tensorboard_files=tensorboard,
            trainer_gpu_memory_mib=gpu_memory,
        )

    def publish_success(self, snapshot: LaunchSnapshot, deadline: float) -> Path:
        if not snapshot.ready or snapshot.bundle is None:
            raise RuntimeError("cannot publish an incomplete launch observation")
        absolute_deadline = _finite_number(
            deadline, "launch publication deadline", positive=True
        )
        destination = self.run_dir / OBSERVATION_NAME
        temporary = destination.with_name(destination.name + ".tmp")
        if os.path.lexists(destination) or os.path.lexists(temporary):
            raise FileExistsError(f"launch observation destination collision: {destination}")
        payload = {
            "schema_version": 1,
            "status": "launch_verified",
            "session_name": self.session_name,
            "trainer_pid": snapshot.bundle.pid,
            "manifest_digest": snapshot.bundle.manifest_digest,
            "metric_global_tokens": snapshot.metric_global_tokens,
            "metric_optimizer_steps": snapshot.metric_optimizer_steps,
            "teacher_target_seconds": snapshot.teacher_target_seconds,
            "allocated_bytes": snapshot.allocated_bytes,
            "reserved_bytes": snapshot.reserved_bytes,
            "tensorboard_files": [list(value) for value in snapshot.tensorboard_files],
            "trainer_gpu_memory_mib": snapshot.trainer_gpu_memory_mib,
        }
        encoded = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8") + b"\n"

        linked_identity: tuple[int, int] | None = None

        def reject_if_late(stage: str) -> None:
            if time.monotonic() < absolute_deadline:
                return
            if os.path.lexists(destination):
                destination_stat = os.lstat(destination)
                temporary_stat = os.lstat(temporary) if os.path.lexists(temporary) else None
                if (
                    not stat.S_ISREG(destination_stat.st_mode)
                    or (
                        temporary_stat is not None
                        and (destination_stat.st_dev, destination_stat.st_ino)
                        != (temporary_stat.st_dev, temporary_stat.st_ino)
                    )
                    or (
                        temporary_stat is None
                        and linked_identity is not None
                        and (destination_stat.st_dev, destination_stat.st_ino)
                        != linked_identity
                    )
                ):
                    raise RuntimeError(
                        "late launch observation destination identity drift"
                    )
                os.unlink(destination)
                directory_fd = os.open(
                    self.run_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
                )
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            raise TimeoutError(
                f"Phase 1 launch observation timed out while publishing success ({stage})"
            )

        descriptor: int | None = None
        try:
            reject_if_late("before temporary write")
            descriptor = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
                0o600,
            )
            with os.fdopen(descriptor, "wb") as handle:
                descriptor = None
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            reject_if_late("before exclusive commit")
            os.link(temporary, destination, follow_symlinks=False)
            destination_stat = os.lstat(destination)
            temporary_stat = os.lstat(temporary)
            if (
                not stat.S_ISREG(destination_stat.st_mode)
                or (destination_stat.st_dev, destination_stat.st_ino)
                != (temporary_stat.st_dev, temporary_stat.st_ino)
            ):
                raise RuntimeError("launch observation exclusive commit identity drift")
            linked_identity = (destination_stat.st_dev, destination_stat.st_ino)
            reject_if_late("after exclusive commit")
            directory_fd = os.open(self.run_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                os.fsync(directory_fd)
                reject_if_late("after commit fsync")
                os.unlink(temporary)
                os.fsync(directory_fd)
                reject_if_late("after temporary cleanup")
            finally:
                os.close(directory_fd)
        except TimeoutError:
            raise
        except OSError as error:
            raise RuntimeError(f"failed publishing launch observation: {error}") from error
        finally:
            if descriptor is not None:
                os.close(descriptor)
        final_stat = os.lstat(destination)
        if (
            linked_identity is None
            or not stat.S_ISREG(final_stat.st_mode)
            or final_stat.st_nlink != 1
            or (final_stat.st_dev, final_stat.st_ino) != linked_identity
        ):
            raise RuntimeError("launch observation final identity drift")
        self._published_observation_identity = linked_identity
        return destination

    def revoke_success(self, path: Path, snapshot: LaunchSnapshot) -> None:
        if not snapshot.ready or snapshot.bundle is None:
            raise RuntimeError("cannot revoke an incomplete launch observation")
        destination = self.run_dir / OBSERVATION_NAME
        if Path(path).absolute() != destination:
            raise RuntimeError("launch observation revocation path identity drift")
        expected = self._published_observation_identity
        if expected is None:
            raise RuntimeError("launch observation revocation has no published identity")
        try:
            metadata = os.lstat(destination)
        except OSError as error:
            raise RuntimeError(f"launch observation revocation target is missing: {error}") from error
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or (metadata.st_dev, metadata.st_ino) != expected
        ):
            raise RuntimeError("launch observation revocation identity drift")
        try:
            os.unlink(destination)
            directory_fd = os.open(
                self.run_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
            )
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError as error:
            raise RuntimeError(f"failed revoking late launch observation: {error}") from error
        self._published_observation_identity = None


def observe_phase1_launch(
    runtime: LaunchObserverRuntime,
    *,
    timeout_seconds: float,
    poll_seconds: float,
) -> Path:
    if not isinstance(runtime, LaunchObserverRuntime):
        raise TypeError("launch observer runtime does not satisfy its protocol")
    timeout = _finite_number(timeout_seconds, "launch timeout", positive=True)
    poll = _finite_number(poll_seconds, "launch poll interval", positive=True)
    started = time.monotonic()
    deadline = started + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Phase 1 launch observation timed out after {timeout:.3f}s; "
                "no snapshot completed within the deadline"
            )
        snapshot = runtime.inspect(remaining)
        now = time.monotonic()
        elapsed = now - started
        if now >= deadline:
            raise TimeoutError(
                f"Phase 1 launch observation timed out after {elapsed:.3f}s; "
                f"missing={snapshot.missing()!r}"
            )
        if snapshot.ready:
            result = runtime.publish_success(snapshot, deadline)
            published_at = time.monotonic()
            if published_at >= deadline:
                runtime.revoke_success(result, snapshot)
                raise TimeoutError(
                    "Phase 1 launch observation timed out while publishing success; "
                    f"elapsed={published_at - started:.3f}s"
                )
            return result
        print(
            json.dumps(
                {"elapsed_seconds": elapsed, "missing": snapshot.missing()},
                separators=(",", ":"),
            ),
            flush=True,
        )
        time.sleep(min(poll, deadline - now))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--session", default="ling-router-phase1")
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    runtime = ProductionLaunchObserverRuntime(
        arguments.run_dir, arguments.config, arguments.session
    )
    result = observe_phase1_launch(
        runtime,
        timeout_seconds=arguments.timeout_seconds,
        poll_seconds=arguments.poll_seconds,
    )
    print(str(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "LaunchObserverRuntime",
    "LaunchSnapshot",
    "ProductionLaunchObserverRuntime",
    "observe_phase1_launch",
]
