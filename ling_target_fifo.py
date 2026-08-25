#!/usr/bin/env python3
"""Fixed-capacity ordered target FIFO contracts for Ling Phase 1."""

from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import re
import stat
import threading
import time
from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from torch import Tensor


SlotState = Literal["FREE", "FILLING", "READY", "CONSUMING"]
TARGET_SHAPE = (13, 8192, 1536)
TARGET_NUMEL = 13 * 8192 * 1536
TARGET_BYTES = TARGET_NUMEL * 2
STAGING_PAIR_BYTES = TARGET_BYTES * 2
_SHA256 = re.compile(r"[0-9a-f]{64}", flags=re.ASCII)
_F_ADD_SEALS = 1033
_F_GET_SEALS = 1034
_F_SEAL_SEAL = 0x0001
_F_SEAL_SHRINK = 0x0002
_F_SEAL_GROW = 0x0004
_REQUIRED_MEMFD_SEALS = _F_SEAL_SEAL | _F_SEAL_SHRINK | _F_SEAL_GROW
_MFD_CLOEXEC = 0x0001
_MFD_ALLOW_SEALING = 0x0002


class TransferCompletion(Protocol):
    def wait(self) -> None: ...


@dataclass(frozen=True)
class SharedPinnedDescriptor:
    schema_version: int
    producer_id: int
    owner_pid: int
    owner_uid: int
    inherited_fd: int
    device: int
    inode: int
    link_count: int
    mode: int
    size_bytes: int
    seals: int


class SharedPinnedStagingRegion:
    """Two fixed tensor views over one sealed anonymous inherited memfd."""

    def __init__(
        self,
        *,
        descriptor: SharedPinnedDescriptor,
        descriptor_fd: int,
    ) -> None:
        self._validate_descriptor(descriptor)
        owned_fd = os.dup(descriptor_fd)
        try:
            os.set_inheritable(owned_fd, False)
            self._validate_fd(owned_fd, descriptor)
            mapping = mmap.mmap(
                owned_fd,
                STAGING_PAIR_BYTES,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            storage = torch.frombuffer(
                mapping,
                dtype=torch.bfloat16,
                count=TARGET_NUMEL * 2,
            )
            buffers = (
                storage[:TARGET_NUMEL].view(TARGET_SHAPE),
                storage[TARGET_NUMEL:].view(TARGET_SHAPE),
            )
            if buffers[0].data_ptr() == buffers[1].data_ptr():
                raise RuntimeError("shared staging buffers unexpectedly alias")
        except BaseException:
            os.close(owned_fd)
            raise
        self._descriptor = replace_descriptor_fd(descriptor, owned_fd)
        self._fd = owned_fd
        self._mapping: mmap.mmap | None = mapping
        self._storage: Tensor | None = storage
        self._buffers: tuple[Tensor, Tensor] | None = buffers
        self._cuda_runtime: object | None = None
        self._cuda_device: torch.device | None = None
        self._cuda_pointer: int | None = None

    @classmethod
    def create(cls, *, producer_id: int) -> "SharedPinnedStagingRegion":
        if type(producer_id) is not int or producer_id not in {0, 1}:
            raise ValueError("shared staging producer_id must be 0 or 1")
        libc = ctypes.CDLL(None, use_errno=True)
        memfd_create = libc.memfd_create
        memfd_create.argtypes = (ctypes.c_char_p, ctypes.c_uint)
        memfd_create.restype = ctypes.c_int
        name = f"ling-target-p{producer_id}-{os.getpid()}".encode("ascii")
        descriptor_fd = int(
            memfd_create(name, _MFD_CLOEXEC | _MFD_ALLOW_SEALING)
        )
        if descriptor_fd < 0:
            error_number = ctypes.get_errno()
            raise OSError(error_number, os.strerror(error_number))
        try:
            os.fchmod(descriptor_fd, 0o600)
            os.ftruncate(descriptor_fd, STAGING_PAIR_BYTES)
            fcntl.fcntl(descriptor_fd, _F_ADD_SEALS, _REQUIRED_MEMFD_SEALS)
            metadata = os.fstat(descriptor_fd)
            descriptor = SharedPinnedDescriptor(
                schema_version=1,
                producer_id=producer_id,
                owner_pid=os.getpid(),
                owner_uid=os.getuid(),
                inherited_fd=descriptor_fd,
                device=metadata.st_dev,
                inode=metadata.st_ino,
                link_count=metadata.st_nlink,
                mode=stat.S_IMODE(metadata.st_mode),
                size_bytes=metadata.st_size,
                seals=fcntl.fcntl(descriptor_fd, _F_GET_SEALS),
            )
            return cls(descriptor=descriptor, descriptor_fd=descriptor_fd)
        finally:
            os.close(descriptor_fd)

    @classmethod
    def open_inherited(
        cls,
        descriptor: SharedPinnedDescriptor,
    ) -> "SharedPinnedStagingRegion":
        if not isinstance(descriptor, SharedPinnedDescriptor):
            raise TypeError("shared staging descriptor type drift")
        return cls(descriptor=descriptor, descriptor_fd=descriptor.inherited_fd)

    @staticmethod
    def _validate_descriptor(descriptor: SharedPinnedDescriptor) -> None:
        if descriptor.schema_version != 1:
            raise RuntimeError("shared staging descriptor schema drift")
        if type(descriptor.producer_id) is not int or descriptor.producer_id not in {
            0,
            1,
        }:
            raise RuntimeError("shared staging descriptor producer drift")
        if descriptor.owner_uid != os.getuid():
            raise RuntimeError("shared staging descriptor uid drift")
        if descriptor.link_count != 0:
            raise RuntimeError("shared staging descriptor is not an anonymous memfd")
        if descriptor.mode != 0o600:
            raise RuntimeError("shared staging descriptor mode drift")
        if descriptor.size_bytes != STAGING_PAIR_BYTES:
            raise RuntimeError("shared staging descriptor size drift")
        if descriptor.seals != _REQUIRED_MEMFD_SEALS:
            raise RuntimeError("shared staging descriptor seals drift")
        for name in ("owner_pid", "inherited_fd", "device", "inode"):
            value = getattr(descriptor, name)
            if type(value) is not int or value < 0:
                raise RuntimeError(f"shared staging descriptor {name} drift")

    @staticmethod
    def _validate_fd(fd: int, descriptor: SharedPinnedDescriptor) -> None:
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 0:
            raise RuntimeError("shared staging descriptor is not an anonymous memfd")
        if metadata.st_size != descriptor.size_bytes:
            raise RuntimeError("shared staging inherited fd size drift")
        if metadata.st_dev != descriptor.device or metadata.st_ino != descriptor.inode:
            raise RuntimeError("shared staging inherited fd inode drift")
        if metadata.st_uid != descriptor.owner_uid:
            raise RuntimeError("shared staging inherited fd uid drift")
        if stat.S_IMODE(metadata.st_mode) != descriptor.mode:
            raise RuntimeError("shared staging inherited fd mode drift")
        try:
            seals = fcntl.fcntl(fd, _F_GET_SEALS)
        except OSError as error:
            raise RuntimeError("shared staging inherited fd seals unavailable") from error
        if seals != descriptor.seals:
            raise RuntimeError("shared staging inherited fd seals drift")
        link = os.readlink(f"/proc/self/fd/{fd}")
        expected_link = (
            f"/memfd:ling-target-p{descriptor.producer_id}-{descriptor.owner_pid} "
            "(deleted)"
        )
        if link != expected_link:
            raise RuntimeError("shared staging fd name drift")

    @property
    def descriptor(self) -> SharedPinnedDescriptor:
        if self._mapping is None:
            raise RuntimeError("shared staging region is closed")
        return self._descriptor

    @property
    def buffers(self) -> tuple[Tensor, Tensor]:
        if self._buffers is None:
            raise RuntimeError("shared staging region is closed")
        return self._buffers

    @property
    def is_cuda_registered(self) -> bool:
        return self._cuda_runtime is not None

    @staticmethod
    def _check_cuda_result(runtime: object, result: object, label: str) -> None:
        try:
            error_code = int(result)  # type: ignore[arg-type]
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"{label} returned a non-integer CUDA status") from error
        if error_code != 0:
            try:
                message = runtime.cudaGetErrorString(result)  # type: ignore[attr-defined]
            except BaseException as error:
                raise RuntimeError(
                    f"{label} failed with CUDA status {error_code}"
                ) from error
            raise RuntimeError(f"{label} failed: {message} ({error_code})")

    def register_cuda(self, device: torch.device | str) -> None:
        if self._mapping is None or self._buffers is None:
            raise RuntimeError("shared staging region is closed")
        if self._cuda_runtime is not None:
            raise RuntimeError("shared staging region is already registered")
        resolved = torch.device(device)
        if resolved.type != "cuda" or resolved.index is None:
            raise ValueError("shared staging registration requires an explicit CUDA device")
        pointer = ctypes.addressof(ctypes.c_char.from_buffer(self._mapping))
        with torch.cuda.device(resolved):
            runtime = torch.cuda.cudart()
            result = runtime.cudaHostRegister(  # type: ignore[attr-defined]
                pointer,
                STAGING_PAIR_BYTES,
                1,
            )
            self._check_cuda_result(runtime, result, "cudaHostRegister")
        if not all(buffer.is_pinned() for buffer in self._buffers):
            with torch.cuda.device(resolved):
                result = runtime.cudaHostUnregister(pointer)  # type: ignore[attr-defined]
                self._check_cuda_result(runtime, result, "cudaHostUnregister")
            raise RuntimeError("registered shared staging buffers are not page-locked")
        self._cuda_runtime = runtime
        self._cuda_device = resolved
        self._cuda_pointer = pointer

    def close(self) -> None:
        mapping = self._mapping
        if mapping is None:
            return
        runtime = self._cuda_runtime
        device = self._cuda_device
        pointer = self._cuda_pointer
        if runtime is not None:
            if device is None or pointer is None:
                raise RuntimeError("shared staging CUDA registration state drift")
            with torch.cuda.device(device):
                result = runtime.cudaHostUnregister(pointer)  # type: ignore[attr-defined]
                self._check_cuda_result(runtime, result, "cudaHostUnregister")
            self._cuda_runtime = None
            self._cuda_device = None
            self._cuda_pointer = None
        self._buffers = None
        self._storage = None
        mapping.close()
        os.close(self._fd)
        self._mapping = None

    def __enter__(self) -> "SharedPinnedStagingRegion":
        if self._mapping is None:
            raise RuntimeError("shared staging region is closed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def replace_descriptor_fd(
    descriptor: SharedPinnedDescriptor,
    descriptor_fd: int,
) -> SharedPinnedDescriptor:
    return SharedPinnedDescriptor(
        schema_version=descriptor.schema_version,
        producer_id=descriptor.producer_id,
        owner_pid=descriptor.owner_pid,
        owner_uid=descriptor.owner_uid,
        inherited_fd=descriptor_fd,
        device=descriptor.device,
        inode=descriptor.inode,
        link_count=descriptor.link_count,
        mode=descriptor.mode,
        size_bytes=descriptor.size_bytes,
        seals=descriptor.seals,
    )


class PinnedStagingPair:
    """Two fixed page-locked buffers and independent transfer streams."""

    def __init__(
        self,
        producer_id: int,
        *,
        producer_device: torch.device | str | None = None,
        student_device: torch.device | str = "cuda:2",
    ) -> None:
        if type(producer_id) is not int or producer_id not in {0, 1}:
            raise ValueError("Ling staging producer_id must be 0 or 1")
        resolved_producer_device = torch.device(
            f"cuda:{producer_id}" if producer_device is None else producer_device
        )
        resolved_student_device = torch.device(student_device)
        if resolved_producer_device.type != "cuda":
            raise ValueError("Ling staging producer device must be CUDA")
        if resolved_student_device.type != "cuda":
            raise ValueError("Ling staging student device must be CUDA")

        buffers = tuple(
            torch.empty(
                TARGET_SHAPE,
                dtype=torch.bfloat16,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(2)
        )
        for index, buffer in enumerate(buffers):
            if not isinstance(buffer, Tensor):
                raise TypeError(f"Ling staging buffer {index} is not a tensor")
            if tuple(buffer.shape) != TARGET_SHAPE:
                raise RuntimeError(
                    f"Ling staging buffer {index} shape drift: {tuple(buffer.shape)}"
                )
            if buffer.dtype != torch.bfloat16 or buffer.device.type != "cpu":
                raise RuntimeError(f"Ling staging buffer {index} dtype/device drift")
            if not buffer.is_contiguous():
                raise RuntimeError(f"Ling staging buffer {index} must be contiguous")
            if not buffer.is_pinned():
                raise RuntimeError(f"Ling staging buffer {index} must be page-locked")
        if buffers[0] is buffers[1]:
            raise RuntimeError("Ling staging buffers must be distinct")
        first_pointer = buffers[0].untyped_storage().data_ptr()
        second_pointer = buffers[1].untyped_storage().data_ptr()
        if (
            type(first_pointer) is int
            and type(second_pointer) is int
            and first_pointer == second_pointer
        ):
            raise RuntimeError("Ling staging buffers must use distinct storage")

        d2h_stream = torch.cuda.Stream(device=resolved_producer_device)
        h2d_stream = torch.cuda.Stream(device=resolved_student_device)
        if d2h_stream is h2d_stream:
            raise RuntimeError("Ling staging D2H and H2D streams must be distinct")

        self.producer_id = producer_id
        self.producer_device = resolved_producer_device
        self.student_device = resolved_student_device
        self.buffers = buffers
        self.d2h_stream = d2h_stream
        self.h2d_stream = h2d_stream


@dataclass(frozen=True)
class TargetMetadata:
    batch_id: int
    generation: int
    producer_id: int
    token_digest: str
    tap_shapes: tuple[tuple[int, int], ...]
    physical_tokens: int
    eligible_tokens: int
    h2d_event: TransferCompletion

    def __post_init__(self) -> None:
        if type(self.batch_id) is not int or self.batch_id < 0:
            raise ValueError("target metadata batch_id must be a nonnegative integer")
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("target metadata generation must be a nonnegative integer")
        if type(self.producer_id) is not int or self.producer_id not in {0, 1}:
            raise ValueError("target metadata producer_id must be 0 or 1")
        if not isinstance(self.token_digest, str) or _SHA256.fullmatch(
            self.token_digest
        ) is None:
            raise ValueError("target metadata token digest must be lowercase SHA-256")
        if self.tap_shapes != ((8192, 1536),) * 13:
            raise ValueError("target metadata must describe thirteen [8192,1536] taps")
        if self.physical_tokens != 8192:
            raise ValueError("target metadata physical token count must be 8192")
        if (
            type(self.eligible_tokens) is not int
            or not 0 < self.eligible_tokens <= self.physical_tokens
        ):
            raise ValueError("target metadata eligible token count is invalid")
        if not callable(getattr(self.h2d_event, "wait", None)):
            raise TypeError("target metadata requires a recorded H2D completion")


@dataclass(frozen=True)
class TargetFifoSnapshot:
    capacity: int
    depth: int
    free: int
    filling: int
    ready: int
    consuming: int
    next_batch_id: int
    max_depth: int
    max_reorder_depth: int
    producer_reservations: tuple[int, int]
    producer_backpressure_waits: tuple[int, int]
    producer_backpressure_nanoseconds: int
    student_empty_waits: int
    student_empty_wait_nanoseconds: int


@dataclass(frozen=True)
class TargetSlot:
    index: int
    payload: Tensor | None = None
    state: SlotState = "FREE"
    generation: int = 0
    batch_id: int | None = None
    producer_id: int | None = None
    digest: str | None = None
    metadata: TargetMetadata | None = None


class TargetFifo:
    """Strict sixteen-slot state machine with monotonic consumption."""

    def __init__(
        self,
        capacity: int = 16,
        *,
        generation: int | None = None,
        first_batch_id: int = 0,
        payloads: tuple[Tensor, ...] | None = None,
    ) -> None:
        if capacity != 16:
            raise ValueError("Ling target FIFO capacity must be exactly 16")
        if type(first_batch_id) is not int or first_batch_id < 0:
            raise ValueError("Ling target FIFO first batch_id must be nonnegative")
        if generation is not None and (
            type(generation) is not int or generation < 0
        ):
            raise ValueError("Ling target FIFO generation must be nonnegative")
        if payloads is not None:
            if not isinstance(payloads, tuple) or len(payloads) != capacity:
                raise ValueError("target FIFO payloads must contain exactly 16 tensors")
            devices: set[torch.device] = set()
            concrete_storage_ptrs: set[int] = set()
            for index, payload in enumerate(payloads):
                if not isinstance(payload, Tensor):
                    raise TypeError(f"target FIFO payload {index} must be a tensor")
                if tuple(payload.shape) != TARGET_SHAPE:
                    raise ValueError(
                        f"target FIFO payload {index} must have shape {TARGET_SHAPE}"
                    )
                if payload.dtype != torch.bfloat16:
                    raise ValueError(
                        f"target FIFO payload {index} must use torch.bfloat16"
                    )
                if not payload.is_contiguous():
                    raise ValueError(f"target FIFO payload {index} must be contiguous")
                devices.add(payload.device)
                if payload.device.type != "meta":
                    pointer = payload.untyped_storage().data_ptr()
                    if pointer in concrete_storage_ptrs:
                        raise ValueError("target FIFO payload storage must not alias")
                    concrete_storage_ptrs.add(pointer)
            if len(devices) != 1:
                raise ValueError("target FIFO payloads must share one device")
        self.capacity = capacity
        self._slots = tuple(
            TargetSlot(
                index=index,
                payload=None if payloads is None else payloads[index],
            )
            for index in range(capacity)
        )
        self._ready: dict[int, TargetSlot] = {}
        self._active_batch_ids: set[int] = set()
        self._next_batch_id = first_batch_id
        self._next_release_batch_id = first_batch_id
        self._generation = generation
        self._condition = threading.Condition()
        self._failure: BaseException | None = None
        self._max_depth = 0
        self._max_reorder_depth = 0
        self._producer_reservations = [0, 0]
        self._producer_backpressure_waits = [0, 0]
        self._producer_backpressure_nanoseconds = 0
        self._student_empty_waits = 0
        self._student_empty_wait_nanoseconds = 0

    @classmethod
    def for_contract_testing(
        cls,
        *,
        capacity: int = 16,
        generation: int | None = None,
        first_batch_id: int = 0,
        payloads: tuple[Tensor, ...] | None = None,
    ) -> "TargetFifo":
        return cls(
            capacity=capacity,
            generation=generation,
            first_batch_id=first_batch_id,
            payloads=payloads,
        )

    @property
    def slots(self) -> tuple[TargetSlot, ...]:
        return self._slots

    def payload(self, slot: TargetSlot) -> Tensor:
        owned = self._owned_slot(slot)
        if owned.payload is None:
            raise RuntimeError("target FIFO slot has no bound payload")
        return owned.payload

    def snapshot(self) -> TargetFifoSnapshot:
        with self._condition:
            counts = {
                state: sum(slot.state == state for slot in self._slots)
                for state in ("FREE", "FILLING", "READY", "CONSUMING")
            }
            depth = self.capacity - counts["FREE"]
            return TargetFifoSnapshot(
                capacity=self.capacity,
                depth=depth,
                free=counts["FREE"],
                filling=counts["FILLING"],
                ready=counts["READY"],
                consuming=counts["CONSUMING"],
                next_batch_id=self._next_batch_id,
                max_depth=self._max_depth,
                max_reorder_depth=self._max_reorder_depth,
                producer_reservations=tuple(self._producer_reservations),
                producer_backpressure_waits=tuple(
                    self._producer_backpressure_waits
                ),
                producer_backpressure_nanoseconds=(
                    self._producer_backpressure_nanoseconds
                ),
                student_empty_waits=self._student_empty_waits,
                student_empty_wait_nanoseconds=self._student_empty_wait_nanoseconds,
            )

    def _raise_if_aborted(self) -> None:
        if self._failure is not None:
            raise RuntimeError("target FIFO is aborted") from self._failure

    @staticmethod
    def _deadline(timeout_seconds: float | None) -> float | None:
        if timeout_seconds is None:
            return None
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise ValueError("target FIFO timeout_seconds must be positive")
        return time.monotonic() + float(timeout_seconds)

    def _wait_locked(
        self,
        *,
        deadline: float | None,
        timeout_label: str,
    ) -> None:
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            failure = TimeoutError(f"target FIFO {timeout_label}")
            if self._failure is None:
                self._failure = failure
            self._condition.notify_all()
            raise RuntimeError(f"target FIFO fatal: {failure}") from failure
        self._condition.wait(remaining)

    def _owned_slot(self, slot: TargetSlot) -> TargetSlot:
        if (
            not isinstance(slot, TargetSlot)
            or not 0 <= slot.index < self.capacity
            or self._slots[slot.index] is not slot
        ):
            raise RuntimeError("target slot is not owned by this FIFO")
        return slot

    @staticmethod
    def _update_slot(slot: TargetSlot, **values: object) -> None:
        for name, value in values.items():
            object.__setattr__(slot, name, value)

    def reserve(
        self,
        batch_id: int,
        producer_id: int,
        generation: int,
        *,
        timeout_seconds: float | None = None,
    ) -> TargetSlot:
        if type(batch_id) is not int or batch_id < 0:
            raise ValueError("target batch_id must be a nonnegative integer")
        if producer_id not in {0, 1} or type(producer_id) is not int:
            raise ValueError("target producer_id must be 0 or 1")
        if type(generation) is not int or generation < 0:
            raise ValueError("target generation must be a nonnegative integer")
        deadline = self._deadline(timeout_seconds)
        with self._condition:
            self._raise_if_aborted()
            if self._generation is None:
                self._generation = generation
            elif generation != self._generation:
                raise RuntimeError(
                    "target FIFO reservation generation drift: expected "
                    f"{self._generation}, got {generation}"
                )
            if batch_id < self._next_batch_id:
                raise RuntimeError(
                    f"target FIFO batch_id {batch_id} was already consumed"
                )
            if batch_id in self._active_batch_ids:
                raise RuntimeError(f"target FIFO duplicate batch_id {batch_id}")
            wait_started: int | None = None
            try:
                while True:
                    slot = next(
                        (value for value in self._slots if value.state == "FREE"),
                        None,
                    )
                    if slot is not None:
                        break
                    if wait_started is None:
                        wait_started = time.monotonic_ns()
                        self._producer_backpressure_waits[producer_id] += 1
                    self._wait_locked(
                        deadline=deadline,
                        timeout_label="reservation timeout",
                    )
                    self._raise_if_aborted()
                    if batch_id in self._active_batch_ids:
                        raise RuntimeError(f"target FIFO duplicate batch_id {batch_id}")
            finally:
                if wait_started is not None:
                    self._producer_backpressure_nanoseconds += (
                        time.monotonic_ns() - wait_started
                    )
            self._update_slot(
                slot,
                state="FILLING",
                generation=generation,
                batch_id=batch_id,
                producer_id=producer_id,
                digest=None,
                metadata=None,
            )
            self._active_batch_ids.add(batch_id)
            self._producer_reservations[producer_id] += 1
            depth = sum(value.state != "FREE" for value in self._slots)
            self._max_depth = max(self._max_depth, depth)
            return slot

    def publish(self, slot: TargetSlot, metadata: TargetMetadata) -> None:
        with self._condition:
            self._raise_if_aborted()
            owned = self._owned_slot(slot)
            if owned.state != "FILLING":
                raise RuntimeError(
                    f"target FIFO publish requires FILLING slot, got {owned.state}"
                )
            if not isinstance(metadata, TargetMetadata):
                raise TypeError("target FIFO publish requires TargetMetadata")
            if metadata.batch_id != owned.batch_id:
                raise RuntimeError("target FIFO publish batch_id ownership drift")
            if metadata.generation != owned.generation:
                raise RuntimeError("target FIFO publish stale generation")
            if metadata.producer_id != owned.producer_id:
                raise RuntimeError("target FIFO publish producer ownership drift")
            if metadata.batch_id in self._ready:
                raise RuntimeError("target FIFO ready batch_id collision")
            self._update_slot(
                owned,
                digest=metadata.token_digest,
                metadata=metadata,
                state="READY",
            )
            self._ready[metadata.batch_id] = owned
            reorder_depth = sum(
                batch_id > self._next_batch_id for batch_id in self._ready
            )
            self._max_reorder_depth = max(
                self._max_reorder_depth,
                reorder_depth,
            )
            self._condition.notify_all()

    def consume_next(
        self,
        expected_batch_id: int,
        generation: int,
        *,
        timeout_seconds: float | None = None,
    ) -> TargetSlot:
        if type(expected_batch_id) is not int or expected_batch_id < 0:
            raise ValueError("expected batch_id must be a nonnegative integer")
        if type(generation) is not int or generation < 0:
            raise ValueError("expected generation must be a nonnegative integer")
        deadline = self._deadline(timeout_seconds)
        with self._condition:
            self._raise_if_aborted()
            if expected_batch_id != self._next_batch_id:
                raise RuntimeError(
                    "target FIFO consume order drift: expected internal batch_id "
                    f"{self._next_batch_id}, got {expected_batch_id}"
                )
            wait_started: int | None = None
            try:
                while expected_batch_id not in self._ready:
                    if wait_started is None:
                        wait_started = time.monotonic_ns()
                        self._student_empty_waits += 1
                    self._wait_locked(
                        deadline=deadline,
                        timeout_label="consumer timeout",
                    )
                    self._raise_if_aborted()
            finally:
                if wait_started is not None:
                    self._student_empty_wait_nanoseconds += (
                        time.monotonic_ns() - wait_started
                    )
            slot = self._ready[expected_batch_id]
            if slot.generation != generation:
                raise RuntimeError("target FIFO consume stale generation")
            metadata = slot.metadata
            if metadata is None:
                raise RuntimeError("target FIFO READY slot has no metadata")
            del self._ready[expected_batch_id]
            self._update_slot(slot, state="CONSUMING")
            self._next_batch_id += 1
        try:
            metadata.h2d_event.wait()
        except BaseException as error:
            failure = RuntimeError(
                "target FIFO H2D wait failed: "
                f"producer={slot.producer_id} batch_id={slot.batch_id} "
                f"slot={slot.index} generation={slot.generation}"
            )
            failure.__cause__ = error
            self.abort(failure)
        return slot

    def release(self, slot: TargetSlot) -> None:
        with self._condition:
            self._raise_if_aborted()
            owned = self._owned_slot(slot)
            if owned.state != "CONSUMING":
                raise RuntimeError(
                    f"target FIFO release requires CONSUMING slot, got {owned.state}"
                )
            if owned.batch_id is None:
                raise RuntimeError("target FIFO consuming slot lost batch identity")
            if owned.batch_id != self._next_release_batch_id:
                raise RuntimeError(
                    "target FIFO release order drift: expected batch_id "
                    f"{self._next_release_batch_id}, got {owned.batch_id}"
                )
            self._active_batch_ids.remove(owned.batch_id)
            self._next_release_batch_id += 1
            self._update_slot(
                owned,
                state="FREE",
                batch_id=None,
                producer_id=None,
                digest=None,
                metadata=None,
            )
            self._condition.notify_all()

    def abort(self, error: BaseException) -> None:
        if not isinstance(error, BaseException):
            raise TypeError("target FIFO abort reason must be an exception")
        with self._condition:
            if self._failure is None:
                self._failure = error
            self._condition.notify_all()
            failure = self._failure
        raise RuntimeError(f"target FIFO fatal: {failure}") from failure


__all__ = [
    "PinnedStagingPair",
    "STAGING_PAIR_BYTES",
    "SharedPinnedDescriptor",
    "SharedPinnedStagingRegion",
    "SlotState",
    "TARGET_SHAPE",
    "TargetFifo",
    "TargetFifoSnapshot",
    "TargetMetadata",
    "TargetSlot",
    "TransferCompletion",
]
