#!/usr/bin/env python3
"""Two-producer ordered training adapter for the fixed Ling target FIFO."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import torch
from torch import Tensor

from ling_pinned_connector import PinnedSpanTransferArm, PinnedTransferArm, token_ids_digest
from ling_pinned_pipeline import PinnedTargetPipeline
from ling_target_fifo import TARGET_SHAPE, TargetFifo, TargetSlot


LING_TEACHER_GPU_UUIDS = (
    "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a",
    "GPU-08efc851-3af7-db20-e287-24763d6d2e34",
)
_CACHE_IDENTITY_SCHEMA = "ling-pinned-production-cache-v1"


def _sha256_regular(path: Path, label: str) -> str:
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or metadata.st_nlink != 1
        ):
            raise RuntimeError(f"{label} is unsafe: {path}")
        digest = hashlib.sha256()
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        return digest.hexdigest()
    finally:
        os.close(descriptor)


def build_teacher_cache_manifest(cache_root: Path) -> tuple[tuple[str, int, str], ...]:
    cache_root = Path(cache_root)
    root_metadata = os.lstat(cache_root)
    if (
        not stat.S_ISDIR(root_metadata.st_mode)
        or stat.S_ISLNK(root_metadata.st_mode)
        or root_metadata.st_uid != os.getuid()
        or stat.S_IMODE(root_metadata.st_mode) != 0o700
    ):
        raise RuntimeError("Ling pinned cache root is unsafe")
    records: list[tuple[str, int, str]] = []
    for path in sorted(cache_root.rglob("*")):
        metadata = os.lstat(path)
        if stat.S_ISLNK(metadata.st_mode) or metadata.st_uid != os.getuid():
            raise RuntimeError(f"Ling pinned cache entry is unsafe: {path}")
        if stat.S_ISDIR(metadata.st_mode):
            continue
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise RuntimeError(f"Ling pinned cache entry is not a private regular file: {path}")
        records.append(
            (
                str(path.relative_to(cache_root)),
                metadata.st_size,
                _sha256_regular(path, "Ling pinned cache entry"),
            )
        )
    if not records:
        raise RuntimeError("Ling pinned cache manifest is empty")
    return tuple(records)


def _write_cache_identity(path: Path, payload: dict[str, object]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii") + b"\n"
    digest = hashlib.sha256(encoded).hexdigest()
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
        0o600,
    )
    try:
        view = memoryview(encoded)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise RuntimeError("Ling pinned cache identity write failed")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)
    return digest


class TeacherProducerClient(Protocol):
    producer_id: int

    def collect(
        self,
        arm: PinnedTransferArm,
        request_token_ids: tuple[tuple[int, ...], ...],
    ) -> dict[str, object]: ...

    def close(self) -> None: ...

    def abort(self) -> None: ...

    def collect_span(
        self,
        arm: PinnedSpanTransferArm,
        padded_token_ids: tuple[int, ...],
    ) -> dict[str, object]: ...

    def arm_runtime_baseline(self) -> dict[str, object]: ...

    def runtime_evidence(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class PendingPinnedBatch:
    batch_id: int
    cpu_batch: object


@dataclass(frozen=True)
class ConsumedPinnedBatch:
    batch_id: int
    cpu_batch: object
    slot: TargetSlot
    payload: Tensor


@dataclass(frozen=True)
class PlannedPinnedSpan:
    arm: PinnedSpanTransferArm
    padded_token_ids: tuple[int, ...]


def build_pinned_span_arms(
    *,
    batch_id: int,
    generation: int,
    producer_id: int,
    first_transfer_sequence: int,
    batch_sequence: int,
    logical_requests: Sequence[object],
    physical_token_ids: Tensor,
    dummy_token_id: int,
) -> tuple[PlannedPinnedSpan, ...]:
    if (
        not isinstance(physical_token_ids, Tensor)
        or physical_token_ids.device.type != "cpu"
        or physical_token_ids.dtype != torch.int64
        or tuple(physical_token_ids.shape) != (8192,)
        or not physical_token_ids.is_contiguous()
    ):
        raise RuntimeError("Ling pinned span planner physical token contract drift")
    if type(dummy_token_id) is not int or dummy_token_id < 0:
        raise ValueError("Ling pinned span planner dummy token is invalid")
    if (
        isinstance(logical_requests, (str, bytes, Tensor))
        or not isinstance(logical_requests, Sequence)
        or not 1 <= len(logical_requests) <= 256
    ):
        raise RuntimeError("Ling pinned span planner request count drift")
    batch_digest = token_ids_digest(physical_token_ids)
    offset = 0
    result: list[PlannedPinnedSpan] = []
    span_count = len(logical_requests)
    for span_index, request in enumerate(logical_requests):
        raw = getattr(request, "token_ids", None)
        if (
            isinstance(raw, (str, bytes, Tensor))
            or not isinstance(raw, Sequence)
            or not 1 <= len(raw) <= 8192
            or any(type(value) is not int or value < 0 for value in raw)
        ):
            raise RuntimeError(
                f"Ling pinned span planner request {span_index} contract drift"
            )
        real = tuple(raw)
        stop = offset + len(real)
        if stop > 8192 or tuple(physical_token_ids[offset:stop].tolist()) != real:
            raise RuntimeError("Ling pinned span planner physical prefix drift")
        padded = (*real, *((dummy_token_id,) * (8192 - len(real))))
        real_tensor = torch.tensor(real, dtype=torch.int64)
        padded_tensor = torch.tensor(padded, dtype=torch.int64)
        arm = PinnedSpanTransferArm.for_tokens(
            batch_id=batch_id,
            generation=generation,
            producer_id=producer_id,
            transfer_sequence=first_transfer_sequence + span_index,
            batch_sequence=batch_sequence,
            span_index=span_index,
            span_count=span_count,
            destination_offset=offset,
            real_token_ids=real_tensor,
            padded_token_ids=padded_tensor,
            batch_token_digest=batch_digest,
        )
        result.append(PlannedPinnedSpan(arm=arm, padded_token_ids=padded))
        offset = stop
    if any(
        int(value) != dummy_token_id for value in physical_token_ids[offset:].tolist()
    ):
        raise RuntimeError("Ling pinned span planner physical dummy suffix drift")
    return tuple(result)


@dataclass
class _Record:
    pending: PendingPinnedBatch
    producer_id: int
    future: Future[TargetSlot]
    consumed: ConsumedPinnedBatch | None = None


class LingPinnedTeacherFleet:
    """Runs exactly two serialized producer lanes into one ordered FIFO."""

    def __init__(
        self,
        pipeline: PinnedTargetPipeline,
        clients: tuple[TeacherProducerClient, TeacherProducerClient],
        *,
        generation: int,
        first_batch_id: int,
        owned_transports: tuple[object, object] | None = None,
        cache_roots: tuple[Path, Path] | None = None,
    ) -> None:
        if not isinstance(pipeline, PinnedTargetPipeline):
            raise TypeError("Ling pinned fleet requires PinnedTargetPipeline")
        if (
            not isinstance(clients, tuple)
            or len(clients) != 2
            or tuple(client.producer_id for client in clients) != (0, 1)
        ):
            raise RuntimeError("Ling pinned fleet requires producer clients 0 and 1")
        if type(generation) is not int or generation < 0:
            raise ValueError("Ling pinned fleet generation must be nonnegative")
        if type(first_batch_id) is not int or first_batch_id < 0:
            raise ValueError("Ling pinned fleet first batch_id must be nonnegative")
        if pipeline.generation != generation:
            raise RuntimeError("Ling pinned fleet pipeline generation drift")
        self.pipeline = pipeline
        self.clients = clients
        self.generation = generation
        self._next_submit_batch_id = first_batch_id
        self._next_transfer_sequence = [0, 0]
        self._next_span_batch_sequence = [0, 0]
        self._records: dict[int, _Record] = {}
        self._executors = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="ling-teacher-0"),
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="ling-teacher-1"),
        )
        self._capacity = threading.BoundedSemaphore(16)
        self._lock = threading.RLock()
        self._failure: BaseException | None = None
        self._closed = False
        self._owned_transports = owned_transports
        self._cache_roots = cache_roots
        self._sealed_manifests: tuple[
            tuple[tuple[str, int, str], ...],
            tuple[tuple[str, int, str], ...],
        ] | None = None
        self._initialization_evidence: tuple[dict[str, object], dict[str, object]] | None = None

    @classmethod
    def prepare_and_launch_production(
        cls,
        *,
        config_path: Path,
        log_directory: Path,
        cache_roots: tuple[Path, Path],
        student_device: torch.device,
        generation: int,
        first_batch_id: int,
        provenance_digest: str,
        dummy_token_id: int = 0,
        timeout_seconds: float = 1_800.0,
    ) -> "LingPinnedTeacherFleet":
        from ling_contract import load_config
        from ling_pinned_pipeline import PinnedCudaProducerTransport
        from ling_teacher import (
            LING_TEACHER_CACHE_PREPARATION_MARKER,
            build_teacher_cache_preparation_attestation,
        )
        from ling_teacher_producer import (
            PinnedTeacherProducerProcess,
            create_teacher_cache_layout,
        )

        config_path = Path(config_path).resolve(strict=True)
        log_directory = Path(log_directory).resolve(strict=True)
        if not log_directory.is_dir() or log_directory.is_symlink():
            raise RuntimeError("Ling pinned fleet log directory is unsafe")
        if (
            not isinstance(cache_roots, tuple)
            or len(cache_roots) != 2
            or cache_roots[0] == cache_roots[1]
            or any(not Path(root).is_absolute() for root in cache_roots)
        ):
            raise RuntimeError("Ling pinned fleet requires two absolute distinct cache roots")
        if (
            not isinstance(provenance_digest, str)
            or len(provenance_digest) != 64
            or any(character not in "0123456789abcdef" for character in provenance_digest)
        ):
            raise RuntimeError("Ling pinned fleet provenance digest drift")
        if type(dummy_token_id) is not int or dummy_token_id < 0:
            raise RuntimeError("Ling pinned fleet settler token drift")
        config = load_config(config_path)
        receipt_path = Path(sys.prefix) / config.runtime.runtime_receipt
        runtime_receipt_sha256 = _sha256_regular(
            receipt_path,
            "Ling pinned runtime receipt",
        )
        config_sha256 = _sha256_regular(config_path, "Ling pinned source config")
        cache_parent = Path(cache_roots[0]).parent
        if Path(cache_roots[1]).parent != cache_parent:
            raise RuntimeError("Ling pinned cache roots must share one generation directory")
        teacher_cache_parent = cache_parent.parent
        if not teacher_cache_parent.exists():
            teacher_cache_parent.mkdir(mode=0o700, parents=False, exist_ok=False)
        parent_metadata = os.lstat(teacher_cache_parent)
        if (
            not stat.S_ISDIR(parent_metadata.st_mode)
            or stat.S_ISLNK(parent_metadata.st_mode)
            or parent_metadata.st_uid != os.getuid()
            or stat.S_IMODE(parent_metadata.st_mode) != 0o700
        ):
            raise RuntimeError("Ling pinned teacher cache parent is unsafe")
        cache_parent.mkdir(mode=0o700, parents=False, exist_ok=False)
        identities: list[str] = []
        attestations: list[str] = []
        for producer_id, (cache_root, gpu_uuid) in enumerate(
            zip(cache_roots, LING_TEACHER_GPU_UUIDS, strict=True)
        ):
            cache_root = Path(cache_root)
            create_teacher_cache_layout(cache_root)
            identity_payload = {
                "schema": _CACHE_IDENTITY_SCHEMA,
                "producer_id": producer_id,
                "teacher_gpu_uuid": gpu_uuid,
                "student_device": str(student_device),
                "generation": generation,
                "first_batch_id": first_batch_id,
                "provenance_digest": provenance_digest,
                "runtime_receipt_sha256": runtime_receipt_sha256,
                "config_sha256": config_sha256,
                "cache_root": str(cache_root),
            }
            identity_sha256 = _write_cache_identity(
                cache_parent / f"producer-{producer_id}.identity.json",
                identity_payload,
            )
            identities.append(identity_sha256)
            attestations.append(
                build_teacher_cache_preparation_attestation(
                    runtime_receipt_sha256=runtime_receipt_sha256,
                    cache_identity_sha256=identity_sha256,
                )
            )

        transports: list[PinnedCudaProducerTransport] = []
        clients: list[PinnedTeacherProducerProcess] = []
        fleet: LingPinnedTeacherFleet | None = None
        try:
            for producer_id in range(2):
                transports.append(
                    PinnedCudaProducerTransport.create(
                        producer_id,
                        student_device=student_device,
                    )
                )

            def prepare(producer_id: int) -> None:
                prep = PinnedTeacherProducerProcess.launch(
                    config_path=config_path,
                    gpu_uuid=LING_TEACHER_GPU_UUIDS[producer_id],
                    connector_config=transports[producer_id].connector_config,
                    log_path=log_directory / f"ling-teacher-prep-{producer_id}-{generation}.log",
                    cache_root=cache_roots[producer_id],
                    cache_preparation_attestation=attestations[producer_id],
                    timeout_seconds=timeout_seconds,
                )
                prep.close()

            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="ling-teacher-prep") as executor:
                futures = tuple(executor.submit(prepare, producer_id) for producer_id in range(2))
                for future in futures:
                    future.result()
            for cache_root in cache_roots:
                marker = Path(cache_root) / "vllm" / LING_TEACHER_CACHE_PREPARATION_MARKER
                if marker.exists() or marker.is_symlink():
                    raise RuntimeError("Ling pinned preparation marker survived clean shutdown")

            def reload(producer_id: int) -> PinnedTeacherProducerProcess:
                return PinnedTeacherProducerProcess.launch(
                    config_path=config_path,
                    gpu_uuid=LING_TEACHER_GPU_UUIDS[producer_id],
                    connector_config=transports[producer_id].connector_config,
                    log_path=log_directory / f"ling-teacher-reload-{producer_id}-{generation}.log",
                    cache_root=cache_roots[producer_id],
                    timeout_seconds=timeout_seconds,
                )

            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="ling-teacher-reload") as executor:
                futures = tuple(executor.submit(reload, producer_id) for producer_id in range(2))
                for future in futures:
                    clients.append(future.result())
            for producer_id in range(2):
                transports[producer_id].bind_handshake(clients[producer_id].handshake)
            payloads = tuple(
                torch.empty(TARGET_SHAPE, dtype=torch.bfloat16, device=student_device)
                for _ in range(16)
            )
            pipeline = PinnedTargetPipeline(
                TargetFifo(
                    generation=generation,
                    first_batch_id=first_batch_id,
                    payloads=payloads,
                ),
                (transports[0], transports[1]),
                generation=generation,
            )
            fleet = cls(
                pipeline,
                (clients[0], clients[1]),
                generation=generation,
                first_batch_id=first_batch_id,
                owned_transports=(transports[0], transports[1]),
                cache_roots=(Path(cache_roots[0]), Path(cache_roots[1])),
            )
            fleet.settle_and_seal(dummy_token_id=dummy_token_id)
            return fleet
        except BaseException as primary:
            if fleet is not None:
                fleet.fail_and_close(primary)
                raise
            cleanup_failures: list[BaseException] = []
            for client in reversed(clients):
                try:
                    client.close()
                except BaseException as cleanup_error:
                    cleanup_failures.append(cleanup_error)
            for transport in reversed(transports):
                try:
                    transport.close()
                except BaseException as cleanup_error:
                    cleanup_failures.append(cleanup_error)
            if cleanup_failures:
                raise RuntimeError(
                    "Ling pinned production launch failed and cleanup also failed"
                ) from primary
            raise

    @classmethod
    def launch_production(
        cls,
        *,
        config_path: Path,
        log_directory: Path,
        cache_roots: tuple[Path, Path],
        student_device: torch.device,
        generation: int,
        first_batch_id: int,
        timeout_seconds: float = 1_800.0,
    ) -> "LingPinnedTeacherFleet":
        from ling_pinned_pipeline import PinnedCudaProducerTransport
        from ling_teacher_producer import PinnedTeacherProducerProcess

        config_path = Path(config_path).resolve(strict=True)
        log_directory = Path(log_directory)
        if not log_directory.is_absolute() or not log_directory.is_dir():
            raise RuntimeError("Ling pinned fleet log directory is unavailable")
        if not isinstance(student_device, torch.device) or student_device.type != "cuda":
            raise RuntimeError("Ling pinned fleet production device must be CUDA")
        if (
            not isinstance(cache_roots, tuple)
            or len(cache_roots) != 2
            or cache_roots[0] == cache_roots[1]
        ):
            raise RuntimeError("Ling pinned fleet requires two distinct cache roots")
        payloads = tuple(
            torch.empty(
                TARGET_SHAPE,
                dtype=torch.bfloat16,
                device=student_device,
            )
            for _ in range(16)
        )
        fifo = TargetFifo(
            generation=generation,
            first_batch_id=first_batch_id,
            payloads=payloads,
        )
        transports: list[PinnedCudaProducerTransport] = []
        clients: list[PinnedTeacherProducerProcess] = []
        try:
            for producer_id, gpu_uuid in enumerate(LING_TEACHER_GPU_UUIDS):
                transport = PinnedCudaProducerTransport.create(
                    producer_id,
                    student_device=student_device,
                )
                transports.append(transport)
                client = PinnedTeacherProducerProcess.launch(
                    config_path=config_path,
                    gpu_uuid=gpu_uuid,
                    connector_config=transport.connector_config,
                    cache_root=cache_roots[producer_id],
                    log_path=(
                        log_directory
                        / f"ling-teacher-producer-{producer_id}-generation-{generation}.log"
                    ),
                    timeout_seconds=timeout_seconds,
                )
                clients.append(client)
                transport.bind_handshake(client.handshake)
            pipeline = PinnedTargetPipeline(
                fifo,
                (transports[0], transports[1]),
                generation=generation,
            )
            return cls(
                pipeline,
                (clients[0], clients[1]),
                generation=generation,
                first_batch_id=first_batch_id,
                owned_transports=(transports[0], transports[1]),
            )
        except BaseException as primary:
            cleanup_failures: list[BaseException] = []
            for client in reversed(clients):
                try:
                    client.close()
                except BaseException as cleanup_error:
                    cleanup_failures.append(cleanup_error)
            for transport in reversed(transports):
                try:
                    transport.close()
                except BaseException as cleanup_error:
                    cleanup_failures.append(cleanup_error)
            if cleanup_failures:
                raise RuntimeError(
                    "Ling pinned launch failed and cleanup also failed"
                ) from primary
            raise

    @staticmethod
    def _request_tokens(logical_requests: Sequence[object]) -> tuple[tuple[int, ...], ...]:
        if (
            isinstance(logical_requests, (str, bytes, Tensor))
            or not isinstance(logical_requests, Sequence)
            or len(logical_requests) != 4
        ):
            raise RuntimeError("Ling pinned fleet requires exactly four requests")
        values: list[tuple[int, ...]] = []
        for index, request in enumerate(logical_requests):
            raw = getattr(request, "token_ids", None)
            if (
                isinstance(raw, (str, bytes, Tensor))
                or not isinstance(raw, Sequence)
                or any(type(token) is not int or token < 0 for token in raw)
            ):
                raise RuntimeError(
                    f"Ling pinned fleet request {index} token contract drift"
                )
            values.append(tuple(raw))
        return tuple(values)

    def _raise_if_unavailable(self) -> None:
        if self._closed:
            raise RuntimeError("Ling pinned fleet is closed")
        if self._failure is not None:
            raise RuntimeError("Ling pinned fleet is aborted") from self._failure

    @staticmethod
    def _validate_runtime_evidence(
        evidence: object,
        initialization: dict[str, object],
        *,
        producer_id: int,
    ) -> None:
        if not isinstance(evidence, dict):
            raise RuntimeError(
                f"Ling pinned producer {producer_id} runtime evidence drift"
            )
        if (
            evidence.get("compilation_mode") != "VLLM_COMPILE"
            or evidence.get("cudagraph_mode") != "NONE"
            or evidence.get("compile_sizes") != [8192]
            or evidence.get("compile_ranges_endpoints") != []
            or evidence.get("initialization_deltas") != initialization
        ):
            raise RuntimeError(
                f"Ling pinned producer {producer_id} static runtime contract drift"
            )
        listener = evidence.get("listener")
        if not isinstance(listener, dict) or listener.get("misses") != 0:
            raise RuntimeError(
                f"Ling pinned producer {producer_id} observed a service JIT miss"
            )
        service = evidence.get("service_deltas")
        if not isinstance(service, dict):
            raise RuntimeError(
                f"Ling pinned producer {producer_id} service evidence drift"
            )
        compilation = service.get("compilation_counter")
        if (
            not isinstance(compilation, dict)
            or any(type(value) is not int or value != 0 for value in compilation.values())
            or service.get("graph_breaks") != 0
            or service.get("recompiles") != 0
        ):
            raise RuntimeError(
                f"Ling pinned producer {producer_id} compiled during formal service"
            )

    def settle_and_seal(self, *, dummy_token_id: int) -> None:
        with self._lock:
            self._raise_if_unavailable()
            if self._records or self._sealed_manifests is not None:
                raise RuntimeError("Ling pinned fleet settle lifecycle drift")
        if type(dummy_token_id) is not int or dummy_token_id < 0:
            raise RuntimeError("Ling pinned fleet settler token drift")
        tokens = (dummy_token_id,) * 8192
        token_tensor = torch.full((8192,), dummy_token_id, dtype=torch.int64)
        token_digest = token_ids_digest(token_tensor)

        def settle(
            producer_id: int,
        ) -> tuple[dict[str, object], PinnedSpanTransferArm]:
            arm = PinnedSpanTransferArm.for_tokens(
                batch_id=0,
                generation=self.generation,
                producer_id=producer_id,
                transfer_sequence=0,
                batch_sequence=0,
                span_index=0,
                span_count=1,
                destination_offset=0,
                real_token_ids=token_tensor,
                padded_token_ids=token_tensor,
                batch_token_digest=token_digest,
            )
            receipt = self.clients[producer_id].collect_span(arm, tokens)
            if (
                not isinstance(receipt, dict)
                or receipt.get("schema_version") != 1
                or PinnedSpanTransferArm.from_mapping(receipt.get("arm")) != arm
            ):
                raise RuntimeError(
                    f"Ling pinned producer {producer_id} settler receipt drift"
                )
            request_ids = receipt.get("request_ids")
            if (
                not isinstance(request_ids, list)
                or len(request_ids) != 1
                or not isinstance(request_ids[0], str)
                or not request_ids[0]
            ):
                raise RuntimeError(
                    f"Ling pinned producer {producer_id} settler request identity drift"
                )
            initialization = self.clients[producer_id].arm_runtime_baseline()
            if not isinstance(initialization, dict):
                raise RuntimeError(
                    f"Ling pinned producer {producer_id} initialization evidence drift"
                )
            return initialization, arm

        futures = tuple(
            self._executors[producer_id].submit(settle, producer_id)
            for producer_id in range(2)
        )
        settled = tuple(future.result() for future in futures)
        initialization = (settled[0][0], settled[1][0])
        with self._lock:
            for producer_id, (_, arm) in enumerate(settled):
                if (
                    self._next_transfer_sequence[producer_id] != 0
                    or self._next_span_batch_sequence[producer_id] != 0
                ):
                    raise RuntimeError("Ling pinned fleet settler sequence drift")
                self.pipeline.record_out_of_band_span(arm)
                self._next_transfer_sequence[producer_id] += 1
                self._next_span_batch_sequence[producer_id] += 1
        if self._cache_roots is None:
            raise RuntimeError("Ling pinned production cache roots are unavailable")
        manifests = tuple(
            build_teacher_cache_manifest(cache_root)
            for cache_root in self._cache_roots
        )
        with self._lock:
            self._initialization_evidence = (initialization[0], initialization[1])
            self._sealed_manifests = (manifests[0], manifests[1])

    def submit(
        self,
        cpu_batch: object,
        logical_requests: Sequence[object],
        *,
        batch_id: int | None = None,
        timeout_seconds: float | None = None,
    ) -> PendingPinnedBatch:
        request_tokens = self._request_tokens(logical_requests)
        eligible_tokens = getattr(cpu_batch, "eligible_count", None)
        if (
            type(eligible_tokens) is not int
            or not 0 < eligible_tokens <= 8192
        ):
            raise RuntimeError("Ling pinned fleet batch eligible token drift")
        with self._lock:
            self._raise_if_unavailable()
            expected = self._next_submit_batch_id
            resolved = expected if batch_id is None else batch_id
            if type(resolved) is not int or resolved != expected:
                raise RuntimeError(
                    f"Ling pinned fleet batch_id order drift: expected {expected}, "
                    f"got {resolved}"
                )
        acquired = self._capacity.acquire(
            timeout=None if timeout_seconds is None else float(timeout_seconds)
        )
        if not acquired:
            raise TimeoutError("Ling pinned fleet capacity wait timed out")
        try:
            with self._lock:
                self._raise_if_unavailable()
                if self._next_submit_batch_id != resolved:
                    raise RuntimeError("Ling pinned fleet concurrent submission drift")
                producer_id = resolved % 2
                sequence = self._next_transfer_sequence[producer_id]
                token_tensors = tuple(
                    torch.tensor(value, dtype=torch.int64) for value in request_tokens
                )
                arm = PinnedTransferArm.for_token_ids(
                    batch_id=resolved,
                    generation=self.generation,
                    producer_id=producer_id,
                    transfer_sequence=sequence,
                    request_token_ids=token_tensors,
                )
                pending = PendingPinnedBatch(resolved, cpu_batch)

                def execute() -> TargetSlot:
                    self.pipeline.reserve(
                        arm,
                        eligible_tokens=eligible_tokens,
                        timeout_seconds=timeout_seconds,
                    )
                    receipt = self.clients[producer_id].collect(arm, request_tokens)
                    return self.pipeline.accept_receipt(producer_id, receipt)

                future = self._executors[producer_id].submit(execute)
                record = _Record(pending, producer_id, future)
                self._records[resolved] = record
                self._next_submit_batch_id += 1
                self._next_transfer_sequence[producer_id] += 1

                def observe_failure(completed: Future[TargetSlot]) -> None:
                    error = completed.exception()
                    if error is None:
                        return
                    failure = RuntimeError(
                        "Ling pinned producer failure: "
                        f"producer={producer_id} batch_id={resolved} error={error}"
                    )
                    failure.__cause__ = error
                    with self._lock:
                        if self._failure is None:
                            self._failure = failure

                future.add_done_callback(observe_failure)
                return pending
        except BaseException:
            self._capacity.release()
            raise

    def consume_next(
        self,
        expected_batch_id: int,
        *,
        timeout_seconds: float | None = None,
    ) -> ConsumedPinnedBatch:
        with self._lock:
            record = self._records.get(expected_batch_id)
            failure = self._failure
        if failure is not None:
            raise RuntimeError(str(failure)) from failure
        if record is None:
            raise RuntimeError("Ling pinned fleet has no submitted expected batch")
        try:
            record.future.result(timeout=timeout_seconds)
        except BaseException as error:
            failure = RuntimeError(
                "Ling pinned producer failure: "
                f"producer={record.producer_id} batch_id={expected_batch_id} "
                f"error={error}"
            )
            failure.__cause__ = error
            with self._lock:
                if self._failure is None:
                    self._failure = failure
            raise failure
        slot = self.pipeline.consume_next(
            expected_batch_id,
            timeout_seconds=timeout_seconds,
        )
        payload = self.pipeline.fifo.payload(slot)
        if tuple(payload.shape) != TARGET_SHAPE:
            failure = RuntimeError("Ling pinned consumed payload shape drift")
            self.abort(failure)
        consumed = ConsumedPinnedBatch(
            batch_id=expected_batch_id,
            cpu_batch=record.pending.cpu_batch,
            slot=slot,
            payload=payload,
        )
        with self._lock:
            if record.consumed is not None:
                raise RuntimeError("Ling pinned batch was consumed twice")
            record.consumed = consumed
        return consumed

    def submit_spans(
        self,
        cpu_batch: object,
        logical_requests: Sequence[object],
        *,
        dummy_token_id: int,
        batch_id: int | None = None,
        timeout_seconds: float | None = None,
    ) -> PendingPinnedBatch:
        eligible_tokens = getattr(cpu_batch, "eligible_count", None)
        physical_token_ids = getattr(cpu_batch, "input_ids", None)
        if type(eligible_tokens) is not int or not 0 < eligible_tokens <= 8192:
            raise RuntimeError("Ling pinned fleet batch eligible token drift")
        with self._lock:
            self._raise_if_unavailable()
            expected = self._next_submit_batch_id
            resolved = expected if batch_id is None else batch_id
            if type(resolved) is not int or resolved != expected:
                raise RuntimeError(
                    f"Ling pinned fleet batch_id order drift: expected {expected}, "
                    f"got {resolved}"
                )
            producer_id = resolved % 2
            plans = build_pinned_span_arms(
                batch_id=resolved,
                generation=self.generation,
                producer_id=producer_id,
                first_transfer_sequence=self._next_transfer_sequence[producer_id],
                batch_sequence=self._next_span_batch_sequence[producer_id],
                logical_requests=logical_requests,
                physical_token_ids=physical_token_ids,
                dummy_token_id=dummy_token_id,
            )
        acquired = self._capacity.acquire(
            timeout=None if timeout_seconds is None else float(timeout_seconds)
        )
        if not acquired:
            raise TimeoutError("Ling pinned fleet capacity wait timed out")
        try:
            with self._lock:
                self._raise_if_unavailable()
                if self._next_submit_batch_id != resolved:
                    raise RuntimeError("Ling pinned fleet concurrent submission drift")
                ranges = tuple(
                    (item.arm.destination_offset, item.arm.real_tokens)
                    for item in plans
                )
                pending = PendingPinnedBatch(resolved, cpu_batch)

                def execute() -> TargetSlot:
                    self.pipeline.reserve_span_batch(
                        plans[0].arm,
                        eligible_tokens=eligible_tokens,
                        ranges=ranges,
                        timeout_seconds=timeout_seconds,
                    )
                    completed: TargetSlot | None = None
                    for item in plans:
                        receipt = self.clients[producer_id].collect_span(
                            item.arm,
                            item.padded_token_ids,
                        )
                        completed = self.pipeline.accept_span_receipt(
                            producer_id,
                            receipt,
                        )
                    if completed is None:
                        raise RuntimeError("Ling pinned span batch produced no final slot")
                    return completed

                future = self._executors[producer_id].submit(execute)
                record = _Record(pending, producer_id, future)
                self._records[resolved] = record
                self._next_submit_batch_id += 1
                self._next_transfer_sequence[producer_id] += len(plans)
                self._next_span_batch_sequence[producer_id] += 1

                def observe_failure(completed: Future[TargetSlot]) -> None:
                    error = completed.exception()
                    if error is None:
                        return
                    failure = RuntimeError(
                        "Ling pinned producer failure: "
                        f"producer={producer_id} batch_id={resolved} error={error}"
                    )
                    failure.__cause__ = error
                    with self._lock:
                        if self._failure is None:
                            self._failure = failure

                future.add_done_callback(observe_failure)
                return pending
        except BaseException:
            self._capacity.release()
            raise

    def release(self, consumed: object) -> None:
        if not isinstance(consumed, ConsumedPinnedBatch):
            raise RuntimeError("Ling pinned batch is not consumed")
        with self._lock:
            record = self._records.get(consumed.batch_id)
            if record is None or record.consumed is not consumed:
                raise RuntimeError("Ling pinned consumed batch ownership drift")
        self.pipeline.release(consumed.slot)
        with self._lock:
            del self._records[consumed.batch_id]
        self._capacity.release()

    def abort(self, error: BaseException) -> None:
        if not isinstance(error, BaseException):
            raise TypeError("Ling pinned fleet abort requires an exception")
        with self._lock:
            if self._failure is None:
                self._failure = error
        self.pipeline.abort(error)

    def _shutdown_resources(self) -> tuple[BaseException, ...]:
        failures: list[BaseException] = []
        for executor in self._executors:
            try:
                executor.shutdown(wait=True, cancel_futures=False)
            except BaseException as error:
                failures.append(error)
        for client in self.clients:
            try:
                client.close()
            except BaseException as error:
                failures.append(error)
        if self._owned_transports is not None:
            for transport in self._owned_transports:
                close = getattr(transport, "close", None)
                if not callable(close):
                    failures.append(
                        RuntimeError("Ling pinned owned transport close API drift")
                    )
                    continue
                try:
                    close()
                except BaseException as error:
                    failures.append(error)
        return tuple(failures)

    def fail_and_close(self, error: BaseException) -> None:
        if not isinstance(error, BaseException):
            raise TypeError("Ling pinned fleet failure requires an exception")
        with self._lock:
            if self._closed:
                raise RuntimeError("Ling pinned fleet was already closed")
            if self._failure is None:
                self._failure = error
            self._closed = True
        abort_signal: RuntimeError | None = None
        try:
            self.pipeline.abort(error)
        except RuntimeError as observed:
            abort_signal = observed
        if abort_signal is None:
            raise AssertionError("Ling pinned FIFO abort returned unexpectedly")
        abort_failures: list[BaseException] = []
        for client in self.clients:
            try:
                client.abort()
            except BaseException as abort_error:
                abort_failures.append(abort_error)
        failures = (*abort_failures, *self._shutdown_resources())
        if failures:
            cleanup = "; ".join(
                f"{type(failure).__name__}: {failure}" for failure in failures
            )
            raise RuntimeError(
                "Ling pinned fleet failure cleanup failed after primary error: "
                f"primary={type(error).__name__}: {error}; cleanup={cleanup}"
            ) from error

    def close(self) -> None:
        validation_error: BaseException | None = None
        with self._lock:
            try:
                self._raise_if_unavailable()
                if self._records:
                    raise RuntimeError("Ling pinned fleet close has unreleased batches")
                if self._cache_roots is not None and (
                    self._sealed_manifests is None
                    or self._initialization_evidence is None
                ):
                    raise RuntimeError("Ling pinned fleet production cache was not sealed")
            except BaseException as error:
                validation_error = error
            cache_roots = self._cache_roots
            sealed_manifests = self._sealed_manifests
            initialization_evidence = self._initialization_evidence
        if validation_error is None and cache_roots is not None:
            assert sealed_manifests is not None
            assert initialization_evidence is not None
            try:
                for producer_id, client in enumerate(self.clients):
                    self._validate_runtime_evidence(
                        client.runtime_evidence(),
                        initialization_evidence[producer_id],
                        producer_id=producer_id,
                    )
                current_manifests = tuple(
                    build_teacher_cache_manifest(cache_root)
                    for cache_root in cache_roots
                )
                if current_manifests != sealed_manifests:
                    raise RuntimeError("Ling pinned production cache manifest drift")
            except BaseException as error:
                validation_error = error
        with self._lock:
            self._closed = True
        failures = self._shutdown_resources()
        if validation_error is not None:
            if failures:
                raise RuntimeError(
                    "Ling pinned fleet validation and shutdown both failed"
                ) from validation_error
            raise validation_error
        if failures:
            raise RuntimeError("Ling pinned fleet producer shutdown failed") from failures[0]


__all__ = [
    "ConsumedPinnedBatch",
    "LING_TEACHER_GPU_UUIDS",
    "LingPinnedTeacherFleet",
    "PendingPinnedBatch",
    "PlannedPinnedSpan",
    "TeacherProducerClient",
    "build_pinned_span_arms",
]
