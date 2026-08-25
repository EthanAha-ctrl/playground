#!/usr/bin/env python3
"""Strict control process for one pinned Ling Teacher producer."""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import stat
import struct
import subprocess
import sys
import threading
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace


MAX_CONTROL_MESSAGE_BYTES = 8 * 1024 * 1024
_HEADER = struct.Struct("!Q")
_CACHE_SUBDIRECTORIES = (
    "vllm",
    "vllm/torch_compile_cache",
    "triton",
    "torchinductor",
    "cuda",
    "xdg",
    "flashinfer",
)


def create_teacher_cache_layout(cache_root: Path) -> None:
    cache_root = Path(cache_root)
    if not cache_root.is_absolute():
        raise RuntimeError("Ling producer cache root must be absolute")
    cache_root.mkdir(mode=0o700, parents=False, exist_ok=False)
    try:
        for relative in _CACHE_SUBDIRECTORIES:
            (cache_root / relative).mkdir(parents=True, exist_ok=False, mode=0o700)
    except BaseException:
        raise RuntimeError("Ling producer cache layout creation failed")


def _teacher_cache_environment(cache_root: Path) -> dict[str, str]:
    cache_root = Path(cache_root)
    if not cache_root.is_absolute():
        raise RuntimeError("Ling producer cache root must be absolute")
    for path in (cache_root, *(cache_root / item for item in _CACHE_SUBDIRECTORIES)):
        try:
            metadata = os.lstat(path)
        except FileNotFoundError as error:
            raise RuntimeError(f"Ling producer cache directory is missing: {path}") from error
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or stat.S_ISLNK(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or stat.S_IMODE(metadata.st_mode) != 0o700
        ):
            raise RuntimeError(f"Ling producer cache directory is unsafe: {path}")
    return {
        "VLLM_CACHE_ROOT": str(cache_root / "vllm"),
        "TRITON_CACHE_DIR": str(cache_root / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "torchinductor"),
        "CUDA_CACHE_PATH": str(cache_root / "cuda"),
        "XDG_CACHE_HOME": str(cache_root / "xdg"),
        "FLASHINFER_WORKSPACE_DIR": str(cache_root / "flashinfer"),
    }


def _teacher_process_environment(cache_root: Path, gpu_uuid: str) -> dict[str, str]:
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    environment["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    environment["PYTHONHASHSEED"] = "0"
    environment["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    environment["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    environment["FLA_TILELANG"] = "0"
    environment["FLA_FLASH_KDA"] = "0"
    environment["FLA_CONV_BACKEND"] = "triton"
    environment.update(_teacher_cache_environment(cache_root))
    environment.pop("CUDA_LAUNCH_BLOCKING", None)
    environment.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    return environment


class ProducerControlChannel:
    def __init__(self, read_fd: int, write_fd: int) -> None:
        if (
            type(read_fd) is not int
            or type(write_fd) is not int
            or read_fd < 0
            or write_fd < 0
            or read_fd == write_fd
        ):
            raise TypeError("Ling producer control channel requires distinct pipe fds")
        self._read_fd: int | None = read_fd
        self._write_fd: int | None = write_fd

    @staticmethod
    def _canonical_bytes(payload: Mapping[str, object]) -> bytes:
        if not isinstance(payload, Mapping):
            raise TypeError("Ling producer control payload must be a mapping")
        try:
            encoded = json.dumps(
                dict(payload),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            ).encode("ascii")
        except (TypeError, ValueError, UnicodeError) as error:
            raise TypeError("Ling producer control payload is not canonical JSON") from error
        if not encoded or len(encoded) > MAX_CONTROL_MESSAGE_BYTES:
            raise RuntimeError("Ling producer control message is too large")
        return encoded

    def send(self, payload: Mapping[str, object]) -> None:
        write_fd = self._write_fd
        if write_fd is None:
            raise RuntimeError("Ling producer control channel is closed")
        encoded = self._canonical_bytes(payload)
        framed = memoryview(_HEADER.pack(len(encoded)) + encoded)
        while framed:
            written = os.write(write_fd, framed)
            if written <= 0:
                raise RuntimeError("Ling producer control channel write failed")
            framed = framed[written:]

    @staticmethod
    def _receive_exact(read_fd: int, count: int) -> bytes:
        chunks: list[bytes] = []
        remaining = count
        while remaining:
            chunk = os.read(read_fd, remaining)
            if not chunk:
                raise RuntimeError("Ling producer control channel closed mid-message")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def receive(self, *, timeout_seconds: float | None = None) -> dict[str, object]:
        read_fd = self._read_fd
        if read_fd is None:
            raise RuntimeError("Ling producer control channel is closed")
        if timeout_seconds is not None:
            if (
                isinstance(timeout_seconds, bool)
                or not isinstance(timeout_seconds, (int, float))
                or timeout_seconds <= 0
            ):
                raise ValueError("Ling producer control timeout must be positive")
            readable, _, _ = select.select([read_fd], [], [], float(timeout_seconds))
            if readable != [read_fd]:
                raise TimeoutError("Ling producer control response timed out")
        raw_size = self._receive_exact(read_fd, _HEADER.size)
        (size,) = _HEADER.unpack(raw_size)
        if size == 0 or size > MAX_CONTROL_MESSAGE_BYTES:
            raise RuntimeError("Ling producer control message size drift")
        encoded = self._receive_exact(read_fd, size)
        try:
            payload = json.loads(encoded.decode("ascii"))
        except (UnicodeError, json.JSONDecodeError) as error:
            raise RuntimeError("Ling producer control message is invalid JSON") from error
        if not isinstance(payload, dict):
            raise RuntimeError("Ling producer control message must be an object")
        if self._canonical_bytes(payload) != encoded:
            raise RuntimeError("Ling producer control message is not canonical")
        return payload

    def close(self) -> None:
        descriptors = (self._read_fd, self._write_fd)
        self._read_fd = None
        self._write_fd = None
        for descriptor in descriptors:
            if descriptor is not None:
                os.close(descriptor)


def _default_teacher_factory(raw: dict[str, object]):
    from ling_contract import load_config
    from ling_pinned_connector import PinnedConnectorConfig
    from ling_teacher import LingPinnedTeacher

    if set(raw) != {
        "config_path",
        "connector_config",
        "cache_preparation_attestation",
    }:
        raise RuntimeError("Ling producer bootstrap payload drift")
    config_path = raw["config_path"]
    if not isinstance(config_path, str):
        raise RuntimeError("Ling producer config path drift")
    path = Path(config_path)
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise RuntimeError("Ling producer config path must be an absolute regular file")
    connector = PinnedConnectorConfig.from_extra_config(raw["connector_config"])
    attestation = raw["cache_preparation_attestation"]
    if attestation is not None and not isinstance(attestation, str):
        raise RuntimeError("Ling producer cache preparation attestation drift")
    return LingPinnedTeacher(
        load_config(path),
        connector_config=connector,
        cache_preparation_attestation=attestation,
    )


def _parse_collect(payload: dict[str, object]) -> tuple[object, tuple[object, ...]]:
    from ling_pinned_connector import PINNED_REQUEST_LENGTHS, PinnedTransferArm

    if set(payload) != {
        "schema_version",
        "command",
        "arm",
        "request_token_ids",
    }:
        raise RuntimeError("Ling producer collect payload schema drift")
    arm = PinnedTransferArm.from_mapping(payload["arm"])
    requests = payload["request_token_ids"]
    if not isinstance(requests, list) or len(requests) != 4:
        raise RuntimeError("Ling producer collect requires four requests")
    normalized: list[object] = []
    for index, (raw, length) in enumerate(
        zip(requests, PINNED_REQUEST_LENGTHS, strict=True)
    ):
        if (
            not isinstance(raw, list)
            or len(raw) != length
            or any(type(value) is not int or value < 0 for value in raw)
        ):
            raise RuntimeError(
                f"Ling producer collect request {index} token contract drift"
            )
        normalized.append(SimpleNamespace(token_ids=tuple(raw)))
    return arm, tuple(normalized)


def _parse_collect_span(payload: dict[str, object]) -> tuple[object, tuple[int, ...]]:
    from ling_pinned_connector import PinnedSpanTransferArm

    if set(payload) != {
        "schema_version",
        "command",
        "arm",
        "padded_token_ids",
    }:
        raise RuntimeError("Ling producer span payload schema drift")
    arm = PinnedSpanTransferArm.from_mapping(payload["arm"])
    raw = payload["padded_token_ids"]
    if (
        not isinstance(raw, list)
        or len(raw) != 8192
        or any(type(value) is not int or value < 0 for value in raw)
    ):
        raise RuntimeError("Ling producer padded span token contract drift")
    return arm, tuple(raw)


def serve_producer(
    channel: ProducerControlChannel,
    *,
    teacher_factory: Callable[[dict[str, object]], object] = _default_teacher_factory,
) -> int:
    if not isinstance(channel, ProducerControlChannel):
        raise TypeError("Ling producer service requires ProducerControlChannel")
    if not callable(teacher_factory):
        raise TypeError("Ling producer teacher_factory must be callable")
    teacher: object | None = None
    try:
        bootstrap = channel.receive()
        if set(bootstrap) != {
            "schema_version",
            "command",
            "config_path",
            "connector_config",
            "cache_preparation_attestation",
        } or bootstrap.get("schema_version") != 1 or bootstrap.get("command") != "bootstrap":
            raise RuntimeError("Ling producer bootstrap schema drift")
        teacher = teacher_factory(
            {
                "config_path": bootstrap["config_path"],
                "connector_config": bootstrap["connector_config"],
                "cache_preparation_attestation": bootstrap[
                    "cache_preparation_attestation"
                ],
            }
        )
        handshake = getattr(teacher, "handshake", None)
        if not isinstance(handshake, Mapping):
            raise RuntimeError("Ling producer Teacher handshake drift")
        channel.send(
            {
                "schema_version": 1,
                "status": "ready",
                "handshake": dict(handshake),
            }
        )
        while True:
            request = channel.receive()
            if request.get("schema_version") != 1:
                raise RuntimeError("Ling producer command version drift")
            command = request.get("command")
            if command == "shutdown":
                if set(request) != {"schema_version", "command"}:
                    raise RuntimeError("Ling producer shutdown schema drift")
                close = getattr(teacher, "close", None)
                if not callable(close):
                    raise RuntimeError("Ling producer Teacher close API drift")
                close()
                teacher = None
                channel.send({"schema_version": 1, "status": "closed"})
                return 0
            if command in {"arm_runtime_baseline", "runtime_evidence"}:
                if set(request) != {"schema_version", "command"}:
                    raise RuntimeError("Ling producer runtime command schema drift")
                method = getattr(teacher, command, None)
                if not callable(method):
                    raise RuntimeError(f"Ling producer Teacher {command} API drift")
                evidence = method()
                if not isinstance(evidence, Mapping):
                    raise RuntimeError("Ling producer runtime evidence drift")
                channel.send(
                    {
                        "schema_version": 1,
                        "status": "complete",
                        "evidence": dict(evidence),
                    }
                )
                continue
            if command == "collect_span":
                arm, padded = _parse_collect_span(request)
                collect_span = getattr(teacher, "collect_span", None)
                if not callable(collect_span):
                    raise RuntimeError("Ling producer Teacher collect_span API drift")
                receipt = collect_span(arm, padded)
                if not isinstance(receipt, Mapping):
                    raise RuntimeError("Ling producer span receipt drift")
                channel.send(
                    {
                        "schema_version": 1,
                        "status": "complete",
                        "receipt": dict(receipt),
                    }
                )
                continue
            if command != "collect":
                raise RuntimeError(f"Ling producer command drift: {command!r}")
            arm, requests = _parse_collect(request)
            collect = getattr(teacher, "collect", None)
            if not callable(collect):
                raise RuntimeError("Ling producer Teacher collect API drift")
            receipt = collect(arm, requests)
            if not isinstance(receipt, Mapping):
                raise RuntimeError("Ling producer collect receipt drift")
            channel.send(
                {
                    "schema_version": 1,
                    "status": "complete",
                    "receipt": dict(receipt),
                }
            )
    except BaseException as error:
        try:
            channel.send(
                {
                    "schema_version": 1,
                    "status": "fatal",
                    "error": f"{type(error).__name__}: {error}",
                }
            )
        except BaseException as send_error:
            traceback.print_exception(type(error), error, error.__traceback__)
            traceback.print_exception(
                type(send_error), send_error, send_error.__traceback__
            )
        return 1
    finally:
        if teacher is not None:
            close = getattr(teacher, "close", None)
            if callable(close):
                try:
                    close()
                except BaseException:
                    traceback.print_exc(file=sys.stderr)
        channel.close()


class PinnedTeacherProducerProcess:
    """Strict parent-side owner for one fresh single-GPU Teacher process."""

    def __init__(
        self,
        *,
        process: subprocess.Popen[bytes],
        channel: ProducerControlChannel,
        log_fd: int,
        producer_id: int,
        timeout_seconds: float,
        handshake: dict[str, object],
    ) -> None:
        self._process = process
        self._channel = channel
        self._log_fd = log_fd
        self.producer_id = producer_id
        self.timeout_seconds = timeout_seconds
        self.handshake = handshake
        self._lock = threading.Lock()
        self._abort_lock = threading.Lock()
        self._closed = False

    @classmethod
    def launch(
        cls,
        *,
        config_path: Path,
        gpu_uuid: str,
        connector_config: object,
        log_path: Path,
        cache_root: Path,
        cache_preparation_attestation: str | None = None,
        timeout_seconds: float = 1_800.0,
    ) -> "PinnedTeacherProducerProcess":
        from ling_pinned_connector import PinnedConnectorConfig

        if not isinstance(connector_config, PinnedConnectorConfig):
            raise TypeError("Ling producer launch requires PinnedConnectorConfig")
        if (
            not isinstance(gpu_uuid, str)
            or re.fullmatch(r"GPU-[0-9A-Fa-f-]{36}", gpu_uuid) is None
        ):
            raise ValueError("Ling producer launch GPU UUID drift")
        config_path = Path(config_path).resolve(strict=True)
        if not config_path.is_file() or config_path.is_symlink():
            raise RuntimeError("Ling producer launch config must be a regular file")
        log_path = Path(log_path)
        if not log_path.is_absolute():
            raise RuntimeError("Ling producer log path must be absolute")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise ValueError("Ling producer timeout must be positive")
        _teacher_cache_environment(cache_root)

        parent_read, child_write = os.pipe()
        child_read, parent_write = os.pipe()
        log_fd: int | None = None
        process: subprocess.Popen[bytes] | None = None
        channel: ProducerControlChannel | None = None
        try:
            log_fd = os.open(
                log_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
            )
            environment = _teacher_process_environment(cache_root, gpu_uuid)
            script = Path(__file__).resolve(strict=True)
            inherited = (
                child_read,
                child_write,
                connector_config.staging_descriptor.inherited_fd,
            )
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(script),
                    "--control-read-fd",
                    str(child_read),
                    "--control-write-fd",
                    str(child_write),
                ],
                cwd=str(script.parent),
                env=environment,
                pass_fds=inherited,
                stdin=subprocess.DEVNULL,
                stdout=log_fd,
                stderr=log_fd,
                close_fds=True,
            )
            os.close(child_read)
            child_read = -1
            os.close(child_write)
            child_write = -1
            channel = ProducerControlChannel(parent_read, parent_write)
            parent_read = -1
            parent_write = -1
            channel.send(
                {
                    "schema_version": 1,
                    "command": "bootstrap",
                    "config_path": str(config_path),
                    "connector_config": connector_config.to_extra_config(),
                    "cache_preparation_attestation": (
                        cache_preparation_attestation
                    ),
                }
            )
            response = channel.receive(timeout_seconds=float(timeout_seconds))
            if response.get("status") == "fatal":
                raise RuntimeError(
                    f"Ling producer bootstrap fatal: {response.get('error')!r}"
                )
            if set(response) != {"schema_version", "status", "handshake"} or (
                response["schema_version"] != 1 or response["status"] != "ready"
            ):
                raise RuntimeError("Ling producer bootstrap response drift")
            handshake = response["handshake"]
            if not isinstance(handshake, dict):
                raise RuntimeError("Ling producer bootstrap handshake drift")
            return cls(
                process=process,
                channel=channel,
                log_fd=log_fd,
                producer_id=connector_config.producer_id,
                timeout_seconds=float(timeout_seconds),
                handshake=handshake,
            )
        except BaseException:
            if channel is not None:
                channel.close()
            for descriptor in (parent_read, parent_write, child_read, child_write):
                if descriptor >= 0:
                    os.close(descriptor)
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=30)
            if log_fd is not None:
                os.close(log_fd)
            raise

    def collect(
        self,
        arm: object,
        request_token_ids: object,
    ) -> dict[str, object]:
        from ling_pinned_connector import PINNED_REQUEST_LENGTHS, PinnedTransferArm

        if not isinstance(arm, PinnedTransferArm):
            raise TypeError("Ling producer collect requires PinnedTransferArm")
        if arm.producer_id != self.producer_id:
            raise RuntimeError("Ling producer collect producer drift")
        if not isinstance(request_token_ids, tuple) or len(request_token_ids) != 4:
            raise RuntimeError("Ling producer collect requires four token tuples")
        serialized: list[list[int]] = []
        for index, (values, length) in enumerate(
            zip(request_token_ids, PINNED_REQUEST_LENGTHS, strict=True)
        ):
            if (
                not isinstance(values, tuple)
                or len(values) != length
                or any(type(value) is not int or value < 0 for value in values)
            ):
                raise RuntimeError(
                    f"Ling producer collect request {index} token contract drift"
                )
            serialized.append(list(values))
        with self._lock:
            if self._closed or self._process.poll() is not None:
                raise RuntimeError("Ling producer process is unavailable")
            self._channel.send(
                {
                    "schema_version": 1,
                    "command": "collect",
                    "arm": arm.to_mapping(),
                    "request_token_ids": serialized,
                }
            )
            response = self._channel.receive(timeout_seconds=self.timeout_seconds)
        if response.get("status") == "fatal":
            raise RuntimeError(
                f"Ling producer {self.producer_id} fatal: {response.get('error')!r}"
            )
        if set(response) != {"schema_version", "status", "receipt"} or (
            response["schema_version"] != 1 or response["status"] != "complete"
        ):
            raise RuntimeError("Ling producer collect response drift")
        receipt = response["receipt"]
        if not isinstance(receipt, dict):
            raise RuntimeError("Ling producer receipt payload drift")
        return receipt

    def collect_span(
        self,
        arm: object,
        padded_token_ids: object,
    ) -> dict[str, object]:
        from ling_pinned_connector import PinnedSpanTransferArm

        if not isinstance(arm, PinnedSpanTransferArm):
            raise TypeError("Ling producer span requires PinnedSpanTransferArm")
        if arm.producer_id != self.producer_id:
            raise RuntimeError("Ling producer span producer drift")
        if (
            not isinstance(padded_token_ids, tuple)
            or len(padded_token_ids) != 8192
            or any(type(value) is not int or value < 0 for value in padded_token_ids)
        ):
            raise RuntimeError("Ling producer padded span token contract drift")
        with self._lock:
            if self._closed or self._process.poll() is not None:
                raise RuntimeError("Ling producer process is unavailable")
            self._channel.send(
                {
                    "schema_version": 1,
                    "command": "collect_span",
                    "arm": arm.to_mapping(),
                    "padded_token_ids": list(padded_token_ids),
                }
            )
            response = self._channel.receive(timeout_seconds=self.timeout_seconds)
        if response.get("status") == "fatal":
            raise RuntimeError(
                f"Ling producer {self.producer_id} span fatal: "
                f"{response.get('error')!r}"
            )
        if set(response) != {"schema_version", "status", "receipt"} or (
            response["schema_version"] != 1 or response["status"] != "complete"
        ):
            raise RuntimeError("Ling producer span response drift")
        receipt = response["receipt"]
        if not isinstance(receipt, dict):
            raise RuntimeError("Ling producer span receipt payload drift")
        return receipt

    def _runtime_command(self, command: str) -> dict[str, object]:
        if command not in {"arm_runtime_baseline", "runtime_evidence"}:
            raise RuntimeError("Ling producer runtime command drift")
        with self._lock:
            if self._closed or self._process.poll() is not None:
                raise RuntimeError("Ling producer process is unavailable")
            self._channel.send({"schema_version": 1, "command": command})
            response = self._channel.receive(timeout_seconds=self.timeout_seconds)
        if response.get("status") == "fatal":
            raise RuntimeError(
                f"Ling producer {self.producer_id} {command} fatal: "
                f"{response.get('error')!r}"
            )
        if set(response) != {"schema_version", "status", "evidence"} or (
            response["schema_version"] != 1 or response["status"] != "complete"
        ):
            raise RuntimeError("Ling producer runtime response drift")
        evidence = response["evidence"]
        if not isinstance(evidence, dict):
            raise RuntimeError("Ling producer runtime evidence payload drift")
        return evidence

    def arm_runtime_baseline(self) -> dict[str, object]:
        return self._runtime_command("arm_runtime_baseline")

    def runtime_evidence(self) -> dict[str, object]:
        return self._runtime_command("runtime_evidence")

    def abort(self) -> None:
        """Terminate an owned producer without entering its graceful RPC path."""
        with self._abort_lock:
            if self._closed:
                return
            termination_error: BaseException | None = None
            try:
                if self._process.poll() is None:
                    self._process.terminate()
                    try:
                        self._process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        self._process.kill()
                        self._process.wait(timeout=30)
            except BaseException as error:
                termination_error = error

            cleanup_failures: list[BaseException] = []
            with self._lock:
                if not self._closed:
                    self._closed = True
                    try:
                        self._channel.close()
                    except BaseException as error:
                        cleanup_failures.append(error)
                    try:
                        os.close(self._log_fd)
                    except BaseException as error:
                        cleanup_failures.append(error)

            if termination_error is not None or cleanup_failures:
                details = []
                if termination_error is not None:
                    details.append(
                        "termination="
                        f"{type(termination_error).__name__}: {termination_error}"
                    )
                details.extend(
                    f"cleanup={type(error).__name__}: {error}"
                    for error in cleanup_failures
                )
                failure = RuntimeError(
                    "Ling producer abort failed: " + "; ".join(details)
                )
                if termination_error is not None:
                    raise failure from termination_error
                raise failure from cleanup_failures[0]

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                if self._process.poll() is not None:
                    raise RuntimeError(
                        f"Ling producer {self.producer_id} exited before shutdown: "
                        f"{self._process.returncode}"
                    )
                self._channel.send({"schema_version": 1, "command": "shutdown"})
                response = self._channel.receive(timeout_seconds=self.timeout_seconds)
                if response != {"schema_version": 1, "status": "closed"}:
                    raise RuntimeError("Ling producer shutdown response drift")
                return_code = self._process.wait(timeout=self.timeout_seconds)
                if return_code != 0:
                    raise RuntimeError(
                        f"Ling producer shutdown exit status drift: {return_code}"
                    )
            except BaseException as original:
                cleanup_error: BaseException | None = None
                try:
                    if self._process.poll() is None:
                        self._process.terminate()
                        try:
                            self._process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            self._process.kill()
                            self._process.wait(timeout=30)
                except BaseException as error:
                    cleanup_error = error
                if cleanup_error is not None:
                    raise RuntimeError(
                        "Ling producer shutdown failed and child termination failed"
                    ) from original
                raise
            finally:
                self._closed = True
                self._channel.close()
                os.close(self._log_fd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-read-fd", type=int, required=True)
    parser.add_argument("--control-write-fd", type=int, required=True)
    args = parser.parse_args(argv)
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise RuntimeError(
            "Ling producer requires VLLM_ENABLE_V1_MULTIPROCESSING=0 before imports"
        )
    if (
        args.control_read_fd < 3
        or args.control_write_fd < 3
        or args.control_read_fd == args.control_write_fd
    ):
        raise RuntimeError("Ling producer control fds are invalid")
    return serve_producer(
        ProducerControlChannel(args.control_read_fd, args.control_write_fd)
    )


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "MAX_CONTROL_MESSAGE_BYTES",
    "PinnedTeacherProducerProcess",
    "ProducerControlChannel",
    "create_teacher_cache_layout",
    "serve_producer",
]
