from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import observe_ling_phase1_launch as observer
from observe_ling_phase1_launch import LaunchSnapshot, observe_phase1_launch


def _snapshot(*, ready: bool) -> LaunchSnapshot:
    bundle = SimpleNamespace(pid=123, manifest_digest="a" * 64) if ready else None
    return LaunchSnapshot(
        session_alive=True,
        bundle=bundle,
        metric_global_tokens=8192 if ready else None,
        metric_optimizer_steps=1 if ready else None,
        teacher_target_seconds=3.0 if ready else None,
        allocated_bytes=100 if ready else None,
        reserved_bytes=200 if ready else None,
        tensorboard_files=(("tensorboard/events.out.tfevents.x", 10),) if ready else (),
        trainer_gpu_memory_mib=4096 if ready else None,
    )


class _Runtime:
    def __init__(self, snapshots):
        self.snapshots = list(snapshots)
        self.published = 0
        self.revoked = 0

    def inspect(self, timeout_seconds):
        assert timeout_seconds > 0
        if not self.snapshots:
            raise RuntimeError("observer inspected beyond fixture timeline")
        return self.snapshots.pop(0)

    def publish_success(self, snapshot, deadline):
        assert snapshot.ready
        assert deadline > 0
        self.published += 1
        return Path("/tmp/launch-observation.json")

    def revoke_success(self, path, snapshot):
        assert path == Path("/tmp/launch-observation.json")
        assert snapshot.ready
        self.revoked += 1


def test_observer_waits_for_all_six_conditions_then_publishes(monkeypatch):
    runtime = _Runtime((_snapshot(ready=False), _snapshot(ready=True)))
    clock = iter((0.0, 1.0, 2.0, 3.0, 4.0, 5.0))
    monkeypatch.setattr(observer.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(observer.time, "sleep", lambda seconds: None)

    result = observe_phase1_launch(runtime, timeout_seconds=10, poll_seconds=1)

    assert result == Path("/tmp/launch-observation.json")
    assert runtime.published == 1
    assert runtime.revoked == 0


def test_observer_timeout_is_fatal_and_lists_missing(monkeypatch):
    runtime = _Runtime((_snapshot(ready=False),))
    clock = iter((0.0, 1.0, 10.0))
    monkeypatch.setattr(observer.time, "monotonic", lambda: next(clock))

    with pytest.raises(TimeoutError, match="launch_bundle.*first_finite_metric"):
        observe_phase1_launch(runtime, timeout_seconds=5, poll_seconds=1)

    assert runtime.published == 0


def test_observer_rejects_ready_snapshot_returned_after_deadline(monkeypatch):
    clock = SimpleNamespace(now=0.0)

    class _LateReadyRuntime(_Runtime):
        def inspect(self, timeout_seconds):
            assert timeout_seconds == pytest.approx(5.0)
            clock.now = 5.0
            return self.snapshots.pop(0)

    runtime = _LateReadyRuntime((_snapshot(ready=True),))
    monkeypatch.setattr(observer.time, "monotonic", lambda: clock.now)

    with pytest.raises(TimeoutError, match="timed out"):
        observe_phase1_launch(runtime, timeout_seconds=5, poll_seconds=1)

    assert runtime.published == 0


def test_observer_rejects_success_publication_completed_after_deadline(monkeypatch):
    clock = SimpleNamespace(now=0.0)

    class _LatePublisher(_Runtime):
        def publish_success(self, snapshot, deadline):
            result = super().publish_success(snapshot, deadline)
            clock.now = 5.0
            return result

    runtime = _LatePublisher((_snapshot(ready=True),))
    monkeypatch.setattr(observer.time, "monotonic", lambda: clock.now)

    with pytest.raises(TimeoutError, match="publishing success"):
        observe_phase1_launch(runtime, timeout_seconds=5, poll_seconds=1)

    assert runtime.published == 1
    assert runtime.revoked == 1


def test_production_publisher_never_links_success_after_deadline(
    tmp_path: Path, monkeypatch
):
    clock = SimpleNamespace(now=0.0)
    runtime = observer.ProductionLaunchObserverRuntime(
        tmp_path, Path("configs/ling_router_distillation.json"), "session"
    )
    snapshot = _snapshot(ready=True)

    def expire_on_fsync(descriptor):
        del descriptor
        clock.now = 5.0

    monkeypatch.setattr(observer.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(observer.os, "fsync", expire_on_fsync)

    with pytest.raises(TimeoutError, match="publishing success"):
        runtime.publish_success(snapshot, deadline=5.0)

    assert not (tmp_path / observer.OBSERVATION_NAME).exists()
    assert (tmp_path / f"{observer.OBSERVATION_NAME}.tmp").is_file()


def test_production_observer_revokes_success_if_return_crosses_deadline(
    tmp_path: Path, monkeypatch
):
    class _ReadyProductionRuntime(observer.ProductionLaunchObserverRuntime):
        def inspect(self, timeout_seconds):
            assert timeout_seconds > 0
            return _snapshot(ready=True)

    runtime = _ReadyProductionRuntime(
        tmp_path, Path("configs/ling_router_distillation.json"), "session"
    )
    clock = iter((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0))
    monkeypatch.setattr(observer.time, "monotonic", lambda: next(clock))

    with pytest.raises(TimeoutError, match="publishing success"):
        observe_phase1_launch(runtime, timeout_seconds=5.0, poll_seconds=1.0)

    assert not (tmp_path / observer.OBSERVATION_NAME).exists()


def test_run_checked_turns_subprocess_timeout_into_fatal_runtime_error(monkeypatch):
    def _timeout(command, **kwargs):
        assert kwargs["timeout"] == pytest.approx(2.5)
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(observer.subprocess, "run", _timeout)

    with pytest.raises(RuntimeError, match="probe timed out after 2.500s"):
        observer._run_checked(("probe",), "probe", timeout_seconds=2.5)


def test_observer_revalidates_embedded_corpus_and_tokenizer_inputs(tmp_path: Path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_bytes(b'{"row":1}\n')
    tokenizer_root = tmp_path / "tokenizer"
    tokenizer_root.mkdir()
    tokenizer_file = tokenizer_root / "tokenizer.json"
    tokenizer_file.write_bytes(b'{"fixture":true}\n')
    metadata = corpus.stat()
    estimate = {
        "file_size": metadata.st_size,
        "mtime_ns": metadata.st_mtime_ns,
        "tokenizer_hashes": {
            "tokenizer.json": hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
        },
    }

    observer._verify_corpus_sample_inputs(corpus, tokenizer_root, estimate)
    corpus.write_bytes(corpus.read_bytes() + b'{"row":2}\n')

    with pytest.raises(RuntimeError, match="corpus sample input drift"):
        observer._verify_corpus_sample_inputs(corpus, tokenizer_root, estimate)


def test_first_metric_requires_finite_teacher_and_memory_fields(tmp_path: Path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(
        json.dumps(
            {
                "global_tokens": 8192,
                "optimizer_steps": 0,
                "metrics": {
                    "performance/teacher_target_seconds": float("nan"),
                    "memory/allocated_bytes": 100,
                    "memory/reserved_bytes": 200,
                },
                "provenance_digest": "a" * 64,
            },
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="teacher_target_seconds"):
        observer._first_training_metric(path, "a" * 64)


def test_first_metric_never_reopens_a_checked_path(tmp_path: Path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    external = tmp_path / "external.jsonl"

    def record(global_tokens: int) -> bytes:
        return (
            json.dumps(
                {
                    "global_tokens": global_tokens,
                    "optimizer_steps": 1,
                    "metrics": {
                        "performance/teacher_target_seconds": 1.0,
                        "memory/allocated_bytes": 100,
                        "memory/reserved_bytes": 200,
                    },
                    "provenance_digest": "a" * 64,
                },
                separators=(",", ":"),
            )
            + "\n"
        ).encode()

    path.write_bytes(record(1))
    external.write_bytes(record(999))
    original_read_bytes = Path.read_bytes

    def swap_then_read(self):
        if self == path:
            self.unlink()
            self.symlink_to(external)
        return original_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", swap_then_read)
    parsed = observer._first_training_metric(path, "a" * 64)

    assert parsed is not None
    assert parsed["global_tokens"] == 1


def test_production_inspector_treats_dead_tmux_as_immediate_fatal(
    tmp_path: Path, monkeypatch
):
    runtime = observer.ProductionLaunchObserverRuntime(
        tmp_path / "run", Path("configs/ling_router_distillation.json"), "session"
    )
    monkeypatch.setattr(
        observer,
        "_run_checked",
        lambda command, label, timeout_seconds: SimpleNamespace(
            returncode=1, stdout="", stderr="missing"
        ),
    )

    with pytest.raises(RuntimeError, match="tmux session died"):
        runtime.inspect(5.0)
