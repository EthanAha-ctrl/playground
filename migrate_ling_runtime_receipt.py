#!/usr/bin/env python3
"""Atomically migrate the live Ling runtime receipt without signaling training."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import stat
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import install_ling_runtime as installer
from ling_contract import (
    CONFIG_PATH,
    build_provenance,
    load_config,
    migrate_runtime_receipt_v1_to_v2,
)


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    start_ticks: int
    cmdline_sha256: str


@dataclass(frozen=True)
class TrainingHealthSnapshot:
    trainer: ProcessIdentity
    engine_core: ProcessIdentity
    tensorboard: ProcessIdentity
    trainer_session_alive: bool
    tensorboard_session_alive: bool
    trainer_gpu_memory_mib: int | None
    engine_core_gpu_memory_mib: int | None
    global_tokens: int
    optimizer_steps: int
    tensorboard_runs: tuple[str, ...]


def assert_health_continuity(
    before: TrainingHealthSnapshot,
    after: TrainingHealthSnapshot,
    *,
    require_advance: bool,
) -> None:
    for name in ("trainer", "engine_core", "tensorboard"):
        if getattr(after, name) != getattr(before, name):
            raise RuntimeError(f"training health process identity changed: {name}")
    if not after.trainer_session_alive or not after.tensorboard_session_alive:
        raise RuntimeError("training health tmux session is dead")
    if (
        after.trainer_gpu_memory_mib is None
        or after.trainer_gpu_memory_mib <= 0
        or after.engine_core_gpu_memory_mib is None
        or after.engine_core_gpu_memory_mib <= 0
    ):
        raise RuntimeError("training health GPU allocation is missing")
    if "training" not in after.tensorboard_runs:
        raise RuntimeError("training health TensorBoard run 'training' is missing")
    if (
        after.global_tokens < before.global_tokens
        or after.optimizer_steps < before.optimizer_steps
    ):
        raise RuntimeError("training health metrics regressed")
    if require_advance and after.global_tokens <= before.global_tokens:
        raise RuntimeError("training health global tokens did not advance")


def _run(
    command: Sequence[str],
    label: str,
    *,
    timeout_seconds: float = 10.0,
) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            tuple(command),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"{label} failed: {error}") from error
    if result.returncode != 0:
        raise RuntimeError(
            f"{label} failed with exit {result.returncode}: {result.stderr.strip()}"
        )
    return result


def _stable_regular_bytes(path: Path, label: str) -> bytes:
    descriptor: int | None = None
    try:
        metadata = os.lstat(path)
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
            raise RuntimeError(f"{label} is unsafe: {path}")
        if metadata.st_nlink != 1:
            raise RuntimeError(f"{label} must have exactly one hard link: {path}")
        descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        before = os.fstat(descriptor)
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
        current = os.lstat(path)
        identity = lambda value: (
            value.st_dev,
            value.st_ino,
            value.st_size,
            value.st_mtime_ns,
            value.st_nlink,
        )
        if identity(metadata) != identity(before) or identity(before) != identity(after):
            raise RuntimeError(f"{label} changed while reading: {path}")
        if identity(after) != identity(current):
            raise RuntimeError(f"{label} path identity changed while reading: {path}")
        return b"".join(chunks)
    except FileNotFoundError:
        raise RuntimeError(f"{label} is missing: {path}") from None
    except OSError as error:
        raise RuntimeError(f"failed reading {label} {path}: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _json_object(path: Path, label: str) -> dict[str, object]:
    try:
        payload = json.loads(_stable_regular_bytes(path, label).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"{label} is malformed: {error}") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"{label} root is not an object")
    return payload


def _process_stat(pid: int) -> tuple[int, int]:
    try:
        raw = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8")
    except OSError as error:
        raise RuntimeError(f"process {pid} is not live: {error}") from error
    try:
        tail = raw.rsplit(")", 1)[1].split()
        return int(tail[1]), int(tail[19])
    except (IndexError, ValueError) as error:
        raise RuntimeError(f"process {pid} stat is malformed") from error


def _process_cmdline(pid: int) -> tuple[bytes, tuple[str, ...]]:
    try:
        raw = (Path("/proc") / str(pid) / "cmdline").read_bytes()
    except OSError as error:
        raise RuntimeError(f"process {pid} cmdline is unavailable: {error}") from error
    if not raw or not raw.endswith(b"\0"):
        raise RuntimeError(f"process {pid} cmdline is empty or torn")
    try:
        values = tuple(part.decode("utf-8") for part in raw[:-1].split(b"\0"))
    except UnicodeDecodeError as error:
        raise RuntimeError(f"process {pid} cmdline is not UTF-8") from error
    return raw, values


def _process_identity(pid: int) -> ProcessIdentity:
    before = _process_stat(pid)
    raw, _ = _process_cmdline(pid)
    after = _process_stat(pid)
    if after != before:
        raise RuntimeError(f"process {pid} changed while reading identity")
    _, start_ticks = after
    return ProcessIdentity(pid, start_ticks, hashlib.sha256(raw).hexdigest())


def _descendant_pids(root_pid: int) -> set[int]:
    parents: dict[int, int] = {}
    for child in Path("/proc").iterdir():
        if not child.name.isdigit():
            continue
        pid = int(child.name)
        try:
            parent, _ = _process_stat(pid)
        except RuntimeError:
            if not child.exists():
                continue
            raise
        parents[pid] = parent
    descendants = {root_pid}
    changed = True
    while changed:
        changed = False
        for pid, parent in parents.items():
            if parent in descendants and pid not in descendants:
                descendants.add(pid)
                changed = True
    return descendants


def _process_comm(pid: int) -> str:
    try:
        value = (Path("/proc") / str(pid) / "comm").read_text(
            encoding="utf-8"
        ).rstrip("\n")
    except OSError as error:
        raise RuntimeError(f"process {pid} comm is unavailable: {error}") from error
    if not value:
        raise RuntimeError(f"process {pid} comm is empty")
    return value


def _unique_matching_process(
    roots: Sequence[int],
    *,
    label: str,
    predicate,
) -> ProcessIdentity:
    candidates: list[int] = []
    for root in roots:
        for pid in sorted(_descendant_pids(root)):
            try:
                comm = _process_comm(pid)
                _, cmdline = _process_cmdline(pid)
            except RuntimeError:
                if not (Path("/proc") / str(pid)).exists():
                    continue
                raise
            if predicate(comm, cmdline):
                candidates.append(pid)
    unique = sorted(set(candidates))
    if len(unique) != 1:
        raise RuntimeError(f"expected exactly one {label} process, got {unique!r}")
    return _process_identity(unique[0])


def _is_tensorboard_process(comm: str, cmdline: Sequence[str]) -> bool:
    if comm.lower() == "tensorboard":
        return True
    if (
        len(cmdline) >= 2
        and not cmdline[1].startswith("-")
        and Path(cmdline[1]).name == "tensorboard"
    ):
        return True
    return (
        len(cmdline) >= 3
        and cmdline[1] == "-m"
        and cmdline[2] == "tensorboard.main"
    )


def _exact_tmux_target(session_name: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]+", session_name) is None:
        raise RuntimeError(f"unsafe tmux session name: {session_name!r}")
    return f"={session_name}"


def _tmux_pane_pids(session_name: str) -> tuple[int, ...]:
    target = _exact_tmux_target(session_name)
    _run(("tmux", "has-session", "-t", target), f"tmux session {session_name}")
    result = _run(
        ("tmux", "list-panes", "-t", target, "-F", "#{pane_pid}"),
        f"tmux panes {session_name}",
    )
    try:
        pids = tuple(int(line) for line in result.stdout.splitlines() if line)
    except ValueError as error:
        raise RuntimeError(f"tmux pane PID output is malformed: {result.stdout!r}") from error
    if not pids or len(set(pids)) != len(pids):
        raise RuntimeError(f"tmux session {session_name} has invalid panes: {pids!r}")
    return pids


def _latest_metric(run_dir: Path) -> tuple[int, int]:
    raw = _stable_regular_bytes(run_dir / "metrics.jsonl", "training metrics")
    if not raw or not raw.endswith(b"\n"):
        raise RuntimeError("training metrics is empty or has a torn tail")
    try:
        record = json.loads(raw.splitlines()[-1])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"latest training metric is malformed: {error}") from error
    if not isinstance(record, dict):
        raise RuntimeError("latest training metric is not an object")
    values: list[int] = []
    for name in ("global_tokens", "optimizer_steps"):
        value = record.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RuntimeError(f"latest training metric {name} is invalid: {value!r}")
        values.append(value)
    return values[0], values[1]


def _gpu_allocations() -> Mapping[int, int]:
    result = _run(
        (
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ),
        "nvidia-smi process query",
    )
    allocations: dict[int, int] = {}
    for line in result.stdout.splitlines():
        fields = tuple(field.strip() for field in line.split(","))
        if len(fields) != 2:
            raise RuntimeError(f"nvidia-smi process row is malformed: {line!r}")
        try:
            pid, memory = int(fields[0]), int(fields[1])
        except ValueError as error:
            raise RuntimeError(f"nvidia-smi process row is invalid: {line!r}") from error
        if pid in allocations:
            raise RuntimeError(f"nvidia-smi returned duplicate PID {pid}")
        allocations[pid] = memory
    return allocations


def _tensorboard_runs(url: str) -> tuple[str, ...]:
    try:
        with urllib.request.urlopen(url, timeout=10.0) as response:
            if response.status != 200:
                raise RuntimeError(f"TensorBoard HTTP status is {response.status}")
            raw = response.read()
    except (OSError, urllib.error.URLError) as error:
        raise RuntimeError(f"TensorBoard HTTP health failed: {error}") from error
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RuntimeError("TensorBoard /data/runs response is malformed") from error
    if not isinstance(payload, list) or any(not isinstance(run, str) for run in payload):
        raise RuntimeError("TensorBoard /data/runs schema is invalid")
    return tuple(sorted(payload))


class LiveTrainingGuard:
    def __init__(
        self,
        run_dir: Path,
        trainer_session: str,
        tensorboard_session: str,
        tensorboard_url: str,
    ) -> None:
        self.run_dir = Path(run_dir).absolute()
        self.trainer_session = trainer_session
        self.tensorboard_session = tensorboard_session
        self.tensorboard_url = tensorboard_url

    def snapshot(self) -> TrainingHealthSnapshot:
        _tmux_pane_pids(self.trainer_session)
        tensorboard_panes = _tmux_pane_pids(self.tensorboard_session)
        manifest = _json_object(self.run_dir / "run_manifest.json", "run manifest")
        payload = manifest.get("payload")
        if not isinstance(payload, dict):
            raise RuntimeError("run manifest payload is malformed")
        trainer_pid = payload.get("pid")
        expected_start = payload.get("process_start_ticks")
        expected_cmdline = payload.get("process_cmdline_sha256")
        if (
            isinstance(trainer_pid, bool)
            or not isinstance(trainer_pid, int)
            or isinstance(expected_start, bool)
            or not isinstance(expected_start, int)
            or not isinstance(expected_cmdline, str)
        ):
            raise RuntimeError("run manifest process identity is malformed")
        trainer = _process_identity(trainer_pid)
        if (
            trainer.start_ticks != expected_start
            or trainer.cmdline_sha256 != expected_cmdline
        ):
            raise RuntimeError("trainer process identity disagrees with run manifest")
        engine_core = _unique_matching_process(
            (trainer.pid,),
            label="vLLM EngineCore",
            predicate=lambda comm, cmdline: (
                "EngineCore" in comm
                or any("EngineCore" in argument for argument in cmdline)
            ),
        )
        tensorboard = _unique_matching_process(
            tensorboard_panes,
            label="TensorBoard",
            predicate=_is_tensorboard_process,
        )
        allocations = _gpu_allocations()
        global_tokens, optimizer_steps = _latest_metric(self.run_dir)
        return TrainingHealthSnapshot(
            trainer=trainer,
            engine_core=engine_core,
            tensorboard=tensorboard,
            trainer_session_alive=True,
            tensorboard_session_alive=True,
            trainer_gpu_memory_mib=allocations.get(trainer.pid),
            engine_core_gpu_memory_mib=allocations.get(engine_core.pid),
            global_tokens=global_tokens,
            optimizer_steps=optimizer_steps,
            tensorboard_runs=_tensorboard_runs(self.tensorboard_url),
        )

    def wait_for_advancement(
        self,
        before: TrainingHealthSnapshot,
        *,
        timeout_seconds: float,
        poll_seconds: float,
    ) -> TrainingHealthSnapshot:
        if timeout_seconds <= 0 or poll_seconds <= 0:
            raise ValueError("health timeout and poll interval must be positive")
        deadline = time.monotonic() + timeout_seconds
        latest = self.snapshot()
        while True:
            assert_health_continuity(before, latest, require_advance=False)
            if latest.global_tokens > before.global_tokens:
                assert_health_continuity(before, latest, require_advance=True)
                return latest
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                assert_health_continuity(before, latest, require_advance=True)
                raise AssertionError("unreachable")
            time.sleep(min(poll_seconds, remaining))
            latest = self.snapshot()


def _pkg_resources_smoke(python: Path) -> None:
    installer.run(
        [python, "-c", "import pkg_resources"],
        cwd=Path(__file__).resolve().parent,
        capture=True,
    )


def migrate_live(arguments: argparse.Namespace) -> dict[str, object]:
    config = load_config(arguments.config)
    receipt = Path(arguments.receipt).absolute()
    run_dir = Path(arguments.run_dir).absolute()
    python = receipt.parent / "bin" / "python"
    guard = LiveTrainingGuard(
        run_dir,
        arguments.trainer_session,
        arguments.tensorboard_session,
        arguments.tensorboard_url,
    )
    initial_health = guard.snapshot()

    installer.validate_nvcc_build_environment()
    host_compiler = installer.validate_host_compiler(config)
    cuda_toolkit = installer.validate_cuda_toolkit(config)
    installer._nvcc_compile_link_smoke(cuda_toolkit, host_compiler)
    runtime_snapshot = installer._runtime_snapshot(python)
    installer._validate_runtime_snapshot(runtime_snapshot, config)
    _pkg_resources_smoke(python)
    installer.tensorboard_cli_smoke(python, config.runtime.tensorboard)
    xformers_snapshot = installer._xformers_snapshot(python)
    installed_inventories = {
        "fla-core": installer._installed_inventory(python, "fla-core"),
        "xformers": installer._installed_inventory(python, "xformers"),
    }
    provenance = build_provenance(config)

    before_migration = guard.snapshot()
    assert_health_continuity(initial_health, before_migration, require_advance=False)
    migrated = migrate_runtime_receipt_v1_to_v2(
        config,
        receipt,
        provenance=provenance,
        xformers_snapshot=xformers_snapshot,
        installed_inventories=installed_inventories,
        cuda_toolkit=cuda_toolkit,
        runtime_snapshot=runtime_snapshot,
    )
    after_migration = guard.snapshot()
    assert_health_continuity(before_migration, after_migration, require_advance=False)
    advanced = guard.wait_for_advancement(
        before_migration,
        timeout_seconds=arguments.health_timeout_seconds,
        poll_seconds=arguments.health_poll_seconds,
    )
    return {
        "receipt": str(receipt),
        "receipt_schema_version": migrated["schema_version"],
        "before": dataclasses.asdict(before_migration),
        "after": dataclasses.asdict(advanced),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--trainer-session", required=True)
    parser.add_argument("--tensorboard-session", required=True)
    parser.add_argument(
        "--tensorboard-url",
        default="http://127.0.0.1:6006/data/runs",
    )
    parser.add_argument("--health-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--health-poll-seconds", type=float, default=5.0)
    return parser


def main() -> None:
    result = migrate_live(_parser().parse_args())
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
