from __future__ import annotations

import os
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from ling_teacher_producer import (
    MAX_CONTROL_MESSAGE_BYTES,
    PinnedTeacherProducerProcess,
    ProducerControlChannel,
    _teacher_cache_environment,
    _teacher_process_environment,
    create_teacher_cache_layout,
    serve_producer,
)


class _Teacher:
    handshake = {
        "schema_version": 1,
        "producer_id": 0,
        "d2h_ready_ipc_handles": ["a0" * 64, "a1" * 64],
    }

    def __init__(self) -> None:
        self.collect_calls: list[tuple[object, object]] = []
        self.runtime_calls: list[str] = []
        self.closed = False

    def collect(self, arm: object, requests: object) -> dict[str, object]:
        self.collect_calls.append((arm, requests))
        return {
            "schema_version": 1,
            "arm": arm.to_mapping(),
            "request_ids": ["a", "b", "c", "d"],
        }

    def arm_runtime_baseline(self) -> dict[str, object]:
        self.runtime_calls.append("arm_runtime_baseline")
        return {"graph_breaks": 3, "recompiles": 0}

    def runtime_evidence(self) -> dict[str, object]:
        self.runtime_calls.append("runtime_evidence")
        return {"listener": {"hits": 25, "misses": 0}}

    def close(self) -> None:
        self.closed = True


def test_producer_protocol_bootstrap_collect_and_shutdown_are_exact() -> None:
    parent_read, child_write = os.pipe()
    child_read, parent_write = os.pipe()
    parent = ProducerControlChannel(parent_read, parent_write)
    teacher = _Teacher()
    observed: list[dict[str, object]] = []

    def factory(raw: dict[str, object]) -> _Teacher:
        observed.append(raw)
        return teacher

    thread = threading.Thread(
        target=serve_producer,
        args=(ProducerControlChannel(child_read, child_write),),
        kwargs={"teacher_factory": factory},
    )
    thread.start()
    parent.send(
        {
            "schema_version": 1,
            "command": "bootstrap",
            "config_path": "/workspace/config.json",
            "connector_config": {"schema_version": 1},
            "cache_preparation_attestation": None,
        }
    )
    assert parent.receive() == {
        "schema_version": 1,
        "status": "ready",
        "handshake": teacher.handshake,
    }
    parent.send(
        {
            "schema_version": 1,
            "command": "collect",
            "arm": {
                "batch_id": 3,
                "generation": 0,
                "producer_id": 0,
                "transfer_sequence": 0,
                "buffer_index": 0,
                "request_lengths": [4096, 2048, 1024, 1024],
                "request_token_digests": ["0" * 64] * 4,
                "token_digest": "1" * 64,
            },
            "request_token_ids": [
                list(range(4096)),
                list(range(2048)),
                list(range(1024)),
                list(range(1024)),
            ],
        }
    )
    response = parent.receive()
    assert response["status"] == "complete"
    assert response["receipt"]["request_ids"] == ["a", "b", "c", "d"]
    assert len(teacher.collect_calls) == 1

    parent.send({"schema_version": 1, "command": "arm_runtime_baseline"})
    assert parent.receive() == {
        "schema_version": 1,
        "status": "complete",
        "evidence": {"graph_breaks": 3, "recompiles": 0},
    }
    parent.send({"schema_version": 1, "command": "runtime_evidence"})
    assert parent.receive() == {
        "schema_version": 1,
        "status": "complete",
        "evidence": {"listener": {"hits": 25, "misses": 0}},
    }
    assert teacher.runtime_calls == ["arm_runtime_baseline", "runtime_evidence"]

    parent.send({"schema_version": 1, "command": "shutdown"})
    assert parent.receive() == {"schema_version": 1, "status": "closed"}
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert teacher.closed is True
    assert observed == [
        {
            "config_path": "/workspace/config.json",
            "connector_config": {"schema_version": 1},
            "cache_preparation_attestation": None,
        }
    ]
    parent.close()


def test_producer_protocol_rejects_unknown_command_loudly() -> None:
    parent_read, child_write = os.pipe()
    child_read, parent_write = os.pipe()
    parent = ProducerControlChannel(parent_read, parent_write)
    teacher = _Teacher()
    thread = threading.Thread(
        target=serve_producer,
        args=(ProducerControlChannel(child_read, child_write),),
        kwargs={"teacher_factory": lambda raw: teacher},
    )
    thread.start()
    parent.send(
        {
            "schema_version": 1,
            "command": "bootstrap",
            "config_path": "/workspace/config.json",
            "connector_config": {"schema_version": 1},
            "cache_preparation_attestation": None,
        }
    )
    parent.receive()
    parent.send({"schema_version": 1, "command": "fallback"})
    fatal = parent.receive()
    assert fatal["status"] == "fatal"
    assert "command" in fatal["error"]
    thread.join(timeout=2)
    assert teacher.closed is True
    parent.close()


def test_control_channel_rejects_oversized_or_noncanonical_payload() -> None:
    read_fd, remote_write = os.pipe()
    remote_read, write_fd = os.pipe()
    channel = ProducerControlChannel(read_fd, write_fd)
    try:
        with pytest.raises(RuntimeError, match="too large"):
            channel.send(
                {
                    "schema_version": 1,
                    "padding": "x" * MAX_CONTROL_MESSAGE_BYTES,
                }
            )
        with pytest.raises(TypeError, match="mapping"):
            channel.send(SimpleNamespace())  # type: ignore[arg-type]
    finally:
        channel.close()
        os.close(remote_write)
        os.close(remote_read)


def test_teacher_cache_layout_is_private_complete_and_symlink_fatal(
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "cache"
    create_teacher_cache_layout(cache_root)
    environment = _teacher_cache_environment(cache_root)
    assert environment["VLLM_CACHE_ROOT"] == str(cache_root / "vllm")
    assert environment["TORCHINDUCTOR_CACHE_DIR"] == str(
        cache_root / "torchinductor"
    )
    assert all(
        (os.stat(path).st_mode & 0o777) == 0o700
        for path in environment.values()
    )
    (cache_root / "triton").rmdir()
    (cache_root / "triton").symlink_to(cache_root / "cuda", target_is_directory=True)
    with pytest.raises(RuntimeError, match="unsafe"):
        _teacher_cache_environment(cache_root)


def test_pinned_teacher_child_unsets_student_expandable_allocator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_root = tmp_path / "cache"
    create_teacher_cache_layout(cache_root)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    environment = _teacher_process_environment(
        cache_root,
        "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a",
    )

    assert "PYTORCH_CUDA_ALLOC_CONF" not in environment


def test_producer_close_terminates_its_child_when_shutdown_protocol_fails(
    tmp_path: Path,
) -> None:
    class _Process:
        returncode = None

        def __init__(self) -> None:
            self.terminated = False
            self.killed = False

        def poll(self):
            return None

        def wait(self, timeout=None):
            if not self.terminated and not self.killed:
                raise AssertionError("wait called before termination")
            self.returncode = -15 if self.terminated else -9
            return self.returncode

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

    class _Channel:
        def __init__(self) -> None:
            self.closed = False

        def send(self, payload):
            assert payload == {"schema_version": 1, "command": "shutdown"}

        def receive(self, *, timeout_seconds=None):
            raise TimeoutError("injected shutdown timeout")

        def close(self):
            self.closed = True

    process = _Process()
    channel = _Channel()
    log_fd = os.open(tmp_path / "producer.log", os.O_WRONLY | os.O_CREAT, 0o600)
    producer = PinnedTeacherProducerProcess(
        process=process,  # type: ignore[arg-type]
        channel=channel,  # type: ignore[arg-type]
        log_fd=log_fd,
        producer_id=0,
        timeout_seconds=1,
        handshake={},
    )
    with pytest.raises(TimeoutError, match="shutdown timeout"):
        producer.close()
    assert process.terminated is True
    assert process.returncode == -15
    assert channel.closed is True


def test_producer_abort_terminates_without_graceful_shutdown(
    tmp_path: Path,
) -> None:
    class _Process:
        returncode = None

        def __init__(self) -> None:
            self.terminated = False
            self.killed = False

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            if not self.terminated and not self.killed:
                raise AssertionError("wait called before termination")
            self.returncode = -15 if self.terminated else -9
            return self.returncode

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

    class _Channel:
        def __init__(self) -> None:
            self.closed = False

        def send(self, payload):
            raise AssertionError("abort attempted graceful shutdown")

        def close(self):
            self.closed = True

    process = _Process()
    channel = _Channel()
    log_fd = os.open(tmp_path / "producer-abort.log", os.O_WRONLY | os.O_CREAT, 0o600)
    producer = PinnedTeacherProducerProcess(
        process=process,  # type: ignore[arg-type]
        channel=channel,  # type: ignore[arg-type]
        log_fd=log_fd,
        producer_id=0,
        timeout_seconds=1,
        handshake={},
    )

    producer.abort()
    producer.abort()
    assert process.terminated is True
    assert process.returncode == -15
    assert channel.closed is True
