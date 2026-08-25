#!/usr/bin/env python3
"""Host-mediated, fixed-storage Teacher target pipeline for Ling Phase 1."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Protocol

import torch
from torch import Tensor

from ling_pinned_connector import (
    PinnedConnectorConfig,
    PinnedSpanTransferArm,
    PinnedTransferArm,
)
from ling_target_fifo import (
    TARGET_SHAPE,
    SharedPinnedStagingRegion,
    TargetFifo,
    TargetMetadata,
    TargetSlot,
    TransferCompletion,
)


_IPC_HANDLE = re.compile(r"[0-9a-f]{128}", flags=re.ASCII)


class ProducerTransport(Protocol):
    producer_id: int

    def copy_to_slot(
        self,
        arm: PinnedTransferArm,
        payload: Tensor,
    ) -> TransferCompletion: ...


@dataclass(frozen=True)
class CudaEventCompletion:
    event: object
    device: torch.device

    def wait(self) -> None:
        if self.device.type != "cuda":
            raise RuntimeError("Ling pinned completion device drift")
        wait_event = getattr(
            torch.cuda.current_stream(self.device),
            "wait_event",
            None,
        )
        if not callable(wait_event):
            raise RuntimeError("Ling pinned student stream cannot wait on CUDA event")
        wait_event(self.event)


class PinnedCudaProducerTransport:
    """One producer's two fixed shared host buffers and cross-device events."""

    def __init__(
        self,
        *,
        producer_id: int,
        student_device: torch.device,
        region: SharedPinnedStagingRegion,
        h2d_stream: object,
        h2d_done_events: tuple[object, object],
    ) -> None:
        if type(producer_id) is not int or producer_id not in {0, 1}:
            raise ValueError("Ling pinned CUDA transport producer must be 0 or 1")
        if not isinstance(student_device, torch.device) or student_device.type != "cuda":
            raise ValueError("Ling pinned CUDA transport requires a CUDA student")
        if not isinstance(region, SharedPinnedStagingRegion):
            raise TypeError("Ling pinned CUDA transport requires shared staging region")
        if len(h2d_done_events) != 2 or h2d_done_events[0] is h2d_done_events[1]:
            raise RuntimeError("Ling pinned CUDA transport requires two H2D events")
        self.producer_id = producer_id
        self.student_device = student_device
        self.region = region
        self.h2d_stream = h2d_stream
        self.h2d_done_events = h2d_done_events
        self._d2h_ready_events: tuple[object, object] | None = None
        self._closed = False

    @classmethod
    def create(
        cls,
        producer_id: int,
        *,
        student_device: torch.device | str,
    ) -> "PinnedCudaProducerTransport":
        device = torch.device(student_device)
        if device.type != "cuda":
            raise ValueError("Ling pinned CUDA transport requires a CUDA student")
        region = SharedPinnedStagingRegion.create(producer_id=producer_id)
        try:
            region.register_cuda(str(device))
            with torch.cuda.device(device):
                stream = torch.cuda.Stream(device=device)
                events = tuple(
                    torch.cuda.Event(interprocess=True) for _ in range(2)
                )
                handles = tuple(event.ipc_handle() for event in events)
            if (
                len(handles) != 2
                or any(
                    not isinstance(handle, bytes) or len(handle) != 64
                    for handle in handles
                )
                or handles[0] == handles[1]
            ):
                raise RuntimeError("Ling pinned H2D IPC handle drift")
        except BaseException:
            region.close()
            raise
        return cls(
            producer_id=producer_id,
            student_device=device,
            region=region,
            h2d_stream=stream,
            h2d_done_events=(events[0], events[1]),
        )

    @property
    def connector_config(self) -> PinnedConnectorConfig:
        if self._closed:
            raise RuntimeError("Ling pinned CUDA transport is closed")
        handles = tuple(event.ipc_handle() for event in self.h2d_done_events)
        return PinnedConnectorConfig(
            producer_id=self.producer_id,
            staging_descriptor=self.region.descriptor,
            h2d_done_ipc_handles=(handles[0], handles[1]),
        )

    def bind_handshake(self, raw: object) -> None:
        if self._closed:
            raise RuntimeError("Ling pinned CUDA transport is closed")
        if self._d2h_ready_events is not None:
            raise RuntimeError("Ling pinned producer handshake was already bound")
        if not isinstance(raw, Mapping) or set(raw) != {
            "schema_version",
            "producer_id",
            "d2h_ready_ipc_handles",
        }:
            raise RuntimeError("Ling pinned producer handshake schema drift")
        if raw["schema_version"] != 1 or raw["producer_id"] != self.producer_id:
            raise RuntimeError("Ling pinned producer handshake identity drift")
        handles = raw["d2h_ready_ipc_handles"]
        if (
            not isinstance(handles, list)
            or len(handles) != 2
            or any(
                not isinstance(handle, str) or _IPC_HANDLE.fullmatch(handle) is None
                for handle in handles
            )
            or handles[0] == handles[1]
        ):
            raise RuntimeError("Ling pinned producer D2H IPC handles drift")
        device_index = self.student_device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        imported = tuple(
            torch.cuda.Event.from_ipc_handle(device_index, bytes.fromhex(handle))
            for handle in handles
        )
        self._d2h_ready_events = (imported[0], imported[1])

    def copy_to_slot(
        self,
        arm: PinnedTransferArm,
        payload: Tensor,
    ) -> CudaEventCompletion:
        if self._closed:
            raise RuntimeError("Ling pinned CUDA transport is closed")
        if not isinstance(arm, PinnedTransferArm) or arm.producer_id != self.producer_id:
            raise RuntimeError("Ling pinned CUDA transfer arm identity drift")
        if self._d2h_ready_events is None:
            raise RuntimeError("Ling pinned CUDA transport has no producer handshake")
        if (
            not isinstance(payload, Tensor)
            or payload.device != self.student_device
            or payload.dtype != torch.bfloat16
            or tuple(payload.shape) != TARGET_SHAPE
            or not payload.is_contiguous()
        ):
            raise RuntimeError("Ling pinned CUDA target slot contract drift")
        index = arm.buffer_index
        d2h_event = self._d2h_ready_events[index]
        h2d_event = self.h2d_done_events[index]
        wait_event = getattr(self.h2d_stream, "wait_event", None)
        if not callable(wait_event):
            raise RuntimeError("Ling pinned H2D stream cannot wait on producer event")
        record = getattr(h2d_event, "record", None)
        if not callable(record):
            raise RuntimeError("Ling pinned H2D completion event cannot record")
        with torch.cuda.device(self.student_device):
            wait_event(d2h_event)
            with torch.cuda.stream(self.h2d_stream):
                payload.copy_(self.region.buffers[index], non_blocking=True)
            record(self.h2d_stream)
        return CudaEventCompletion(h2d_event, self.student_device)

    def copy_spans_to_slot(
        self,
        arm: PinnedSpanTransferArm,
        payload: Tensor,
        ranges: tuple[tuple[int, int], ...],
    ) -> CudaEventCompletion:
        if self._closed:
            raise RuntimeError("Ling pinned CUDA transport is closed")
        if (
            not isinstance(arm, PinnedSpanTransferArm)
            or arm.producer_id != self.producer_id
            or not arm.final_span
        ):
            raise RuntimeError("Ling pinned CUDA span transfer arm drift")
        if self._d2h_ready_events is None:
            raise RuntimeError("Ling pinned CUDA transport has no producer handshake")
        if (
            not isinstance(payload, Tensor)
            or payload.device != self.student_device
            or payload.dtype != torch.bfloat16
            or tuple(payload.shape) != TARGET_SHAPE
            or not payload.is_contiguous()
        ):
            raise RuntimeError("Ling pinned CUDA span target contract drift")
        offset = 0
        for start, length in ranges:
            if start != offset or length <= 0 or start + length > 8192:
                raise RuntimeError("Ling pinned CUDA span range contract drift")
            offset += length
        index = arm.buffer_index
        wait_event = getattr(self.h2d_stream, "wait_event", None)
        if not callable(wait_event):
            raise RuntimeError("Ling pinned H2D stream cannot wait on producer event")
        staging = self.region.buffers[index]
        h2d_event = self.h2d_done_events[index]
        record = getattr(h2d_event, "record", None)
        if not callable(record):
            raise RuntimeError("Ling pinned H2D completion event cannot record")
        with torch.cuda.device(self.student_device):
            wait_event(self._d2h_ready_events[index])
            with torch.cuda.stream(self.h2d_stream):
                payload.zero_()
                for start, length in ranges:
                    payload[:, start : start + length].copy_(
                        staging[:, start : start + length],
                        non_blocking=True,
                    )
            record(self.h2d_stream)
        return CudaEventCompletion(h2d_event, self.student_device)

    def close(self) -> None:
        if self._closed:
            return
        self.region.close()
        self._d2h_ready_events = None
        self._closed = True


@dataclass(frozen=True)
class _ActiveTransfer:
    arm: PinnedTransferArm
    slot: TargetSlot
    eligible_tokens: int


@dataclass(frozen=True)
class _ActiveSpanBatch:
    first_arm: PinnedSpanTransferArm
    slot: TargetSlot
    eligible_tokens: int
    ranges: tuple[tuple[int, int], ...]
    next_span_index: int


class PinnedTargetPipeline:
    """Binds producer receipts to fixed Ada slots and ordered FIFO publication."""

    def __init__(
        self,
        fifo: TargetFifo,
        transports: tuple[ProducerTransport, ProducerTransport],
        *,
        generation: int,
    ) -> None:
        if not isinstance(fifo, TargetFifo):
            raise TypeError("Ling pinned pipeline requires TargetFifo")
        if type(generation) is not int or generation < 0:
            raise ValueError("Ling pinned pipeline generation must be nonnegative")
        if (
            not isinstance(transports, tuple)
            or len(transports) != 2
            or tuple(transport.producer_id for transport in transports) != (0, 1)
        ):
            raise RuntimeError("Ling pinned pipeline requires producers 0 and 1")
        self.fifo = fifo
        self.transports = transports
        self.generation = generation
        self._active: dict[int, _ActiveTransfer] = {}
        self._active_spans: dict[int, _ActiveSpanBatch] = {}
        self._next_transfer_sequence = [0, 0]
        self._next_span_batch_sequence = [0, 0]

    def reserve(
        self,
        arm: PinnedTransferArm,
        *,
        eligible_tokens: int,
        timeout_seconds: float | None = None,
    ) -> TargetSlot:
        if not isinstance(arm, PinnedTransferArm):
            raise TypeError("Ling pinned pipeline reserve requires PinnedTransferArm")
        if arm.generation != self.generation:
            raise RuntimeError("Ling pinned pipeline arm generation drift")
        if arm.producer_id in self._active:
            raise RuntimeError(
                f"Ling pinned producer {arm.producer_id} already active"
            )
        if arm.transfer_sequence != self._next_transfer_sequence[arm.producer_id]:
            raise RuntimeError("Ling pinned pipeline transfer sequence drift")
        if (
            type(eligible_tokens) is not int
            or not 0 < eligible_tokens <= 8192
        ):
            raise ValueError("Ling pinned pipeline eligible token count is invalid")
        slot = self.fifo.reserve(
            arm.batch_id,
            arm.producer_id,
            arm.generation,
            timeout_seconds=timeout_seconds,
        )
        self._active[arm.producer_id] = _ActiveTransfer(
            arm=arm,
            slot=slot,
            eligible_tokens=eligible_tokens,
        )
        return slot

    @staticmethod
    def _parse_receipt(raw: object) -> tuple[PinnedTransferArm, tuple[str, ...]]:
        if not isinstance(raw, Mapping) or set(raw) != {
            "schema_version",
            "arm",
            "request_ids",
        }:
            raise RuntimeError("Ling pinned transfer receipt schema drift")
        if raw["schema_version"] != 1:
            raise RuntimeError("Ling pinned transfer receipt version drift")
        arm = PinnedTransferArm.from_mapping(raw["arm"])
        request_ids = raw["request_ids"]
        if (
            not isinstance(request_ids, list)
            or len(request_ids) != 4
            or any(not isinstance(value, str) or not value for value in request_ids)
            or len(set(request_ids)) != 4
        ):
            raise RuntimeError("Ling pinned transfer receipt request IDs drift")
        return arm, tuple(request_ids)

    def accept_receipt(self, producer_id: int, raw: object) -> TargetSlot:
        try:
            if type(producer_id) is not int or producer_id not in {0, 1}:
                raise RuntimeError("Ling pinned receipt producer drift")
            active = self._active.get(producer_id)
            if active is None:
                raise RuntimeError("Ling pinned receipt has no active transfer")
            receipt_arm, _ = self._parse_receipt(raw)
            if receipt_arm != active.arm:
                raise RuntimeError("Ling pinned receipt arm drift")
            completion = self.transports[producer_id].copy_to_slot(
                active.arm,
                self.fifo.payload(active.slot),
            )
            metadata = TargetMetadata(
                batch_id=active.arm.batch_id,
                generation=active.arm.generation,
                producer_id=producer_id,
                token_digest=active.arm.token_digest,
                tap_shapes=((8192, 1536),) * 13,
                physical_tokens=8192,
                eligible_tokens=active.eligible_tokens,
                h2d_event=completion,
            )
            self.fifo.publish(active.slot, metadata)
            del self._active[producer_id]
            self._next_transfer_sequence[producer_id] += 1
            return active.slot
        except BaseException as error:
            failure = RuntimeError(
                "Ling pinned pipeline fatal: "
                f"producer={producer_id} error={error}"
            )
            failure.__cause__ = error
            self.fifo.abort(failure)

    def reserve_span_batch(
        self,
        first_arm: PinnedSpanTransferArm,
        *,
        eligible_tokens: int,
        ranges: tuple[tuple[int, int], ...],
        timeout_seconds: float | None = None,
    ) -> TargetSlot:
        if not isinstance(first_arm, PinnedSpanTransferArm) or first_arm.span_index != 0:
            raise RuntimeError("Ling pinned span batch requires first span arm")
        producer_id = first_arm.producer_id
        if producer_id in self._active or producer_id in self._active_spans:
            raise RuntimeError(f"Ling pinned producer {producer_id} already active")
        if first_arm.generation != self.generation:
            raise RuntimeError("Ling pinned span batch generation drift")
        if (
            first_arm.transfer_sequence
            != self._next_transfer_sequence[producer_id]
            or first_arm.batch_sequence
            != self._next_span_batch_sequence[producer_id]
        ):
            raise RuntimeError("Ling pinned span batch sequence drift")
        if len(ranges) != first_arm.span_count:
            raise RuntimeError("Ling pinned span batch range count drift")
        offset = 0
        for start, length in ranges:
            if start != offset or length <= 0 or start + length > 8192:
                raise RuntimeError("Ling pinned span batch ranges drift")
            offset += length
        if type(eligible_tokens) is not int or not 0 < eligible_tokens <= offset:
            raise ValueError("Ling pinned span batch eligible token count is invalid")
        slot = self.fifo.reserve(
            first_arm.batch_id,
            producer_id,
            first_arm.generation,
            timeout_seconds=timeout_seconds,
        )
        self._active_spans[producer_id] = _ActiveSpanBatch(
            first_arm=first_arm,
            slot=slot,
            eligible_tokens=eligible_tokens,
            ranges=ranges,
            next_span_index=0,
        )
        return slot

    @staticmethod
    def _parse_span_receipt(
        raw: object,
    ) -> tuple[PinnedSpanTransferArm, tuple[str, ...]]:
        if not isinstance(raw, Mapping) or set(raw) != {
            "schema_version",
            "arm",
            "request_ids",
        } or raw["schema_version"] != 1:
            raise RuntimeError("Ling pinned span receipt schema drift")
        arm = PinnedSpanTransferArm.from_mapping(raw["arm"])
        request_ids = raw["request_ids"]
        if (
            not isinstance(request_ids, list)
            or len(request_ids) != 1
            or not isinstance(request_ids[0], str)
            or not request_ids[0]
        ):
            raise RuntimeError("Ling pinned span receipt request ID drift")
        return arm, (request_ids[0],)

    def accept_span_receipt(
        self,
        producer_id: int,
        raw: object,
    ) -> TargetSlot | None:
        try:
            if type(producer_id) is not int or producer_id not in {0, 1}:
                raise RuntimeError("Ling pinned span receipt producer drift")
            active = self._active_spans.get(producer_id)
            if active is None:
                raise RuntimeError("Ling pinned span receipt has no active batch")
            arm, _ = self._parse_span_receipt(raw)
            first = active.first_arm
            if (
                arm.batch_id != first.batch_id
                or arm.generation != first.generation
                or arm.producer_id != producer_id
                or arm.batch_sequence != first.batch_sequence
                or arm.buffer_index != first.buffer_index
                or arm.span_count != first.span_count
                or arm.batch_token_digest != first.batch_token_digest
                or arm.span_index != active.next_span_index
                or arm.transfer_sequence
                != self._next_transfer_sequence[producer_id]
                or (arm.destination_offset, arm.real_tokens)
                != active.ranges[arm.span_index]
            ):
                raise RuntimeError("Ling pinned span receipt identity drift")
            self._next_transfer_sequence[producer_id] += 1
            if not arm.final_span:
                self._active_spans[producer_id] = _ActiveSpanBatch(
                    first_arm=first,
                    slot=active.slot,
                    eligible_tokens=active.eligible_tokens,
                    ranges=active.ranges,
                    next_span_index=active.next_span_index + 1,
                )
                return None
            copy_spans = getattr(
                self.transports[producer_id],
                "copy_spans_to_slot",
                None,
            )
            if not callable(copy_spans):
                raise RuntimeError("Ling pinned transport span copy API is missing")
            completion = copy_spans(
                arm,
                self.fifo.payload(active.slot),
                active.ranges,
            )
            self.fifo.publish(
                active.slot,
                TargetMetadata(
                    batch_id=arm.batch_id,
                    generation=arm.generation,
                    producer_id=producer_id,
                    token_digest=arm.batch_token_digest,
                    tap_shapes=((8192, 1536),) * 13,
                    physical_tokens=8192,
                    eligible_tokens=active.eligible_tokens,
                    h2d_event=completion,
                ),
            )
            del self._active_spans[producer_id]
            self._next_span_batch_sequence[producer_id] += 1
            return active.slot
        except BaseException as error:
            failure = RuntimeError(
                "Ling pinned span pipeline fatal: "
                f"producer={producer_id} error={error}"
            )
            failure.__cause__ = error
            self.fifo.abort(failure)

    def record_out_of_band_span(self, arm: PinnedSpanTransferArm) -> None:
        if (
            not isinstance(arm, PinnedSpanTransferArm)
            or not arm.final_span
            or arm.span_index != 0
            or arm.span_count != 1
        ):
            raise RuntimeError("Ling pinned out-of-band span contract drift")
        producer_id = arm.producer_id
        if producer_id in self._active or producer_id in self._active_spans:
            raise RuntimeError("Ling pinned out-of-band span overlaps active work")
        if (
            arm.generation != self.generation
            or arm.transfer_sequence != self._next_transfer_sequence[producer_id]
            or arm.batch_sequence != self._next_span_batch_sequence[producer_id]
        ):
            raise RuntimeError("Ling pinned out-of-band span sequence drift")
        self._next_transfer_sequence[producer_id] += 1
        self._next_span_batch_sequence[producer_id] += 1

    def consume_next(
        self,
        expected_batch_id: int,
        *,
        timeout_seconds: float | None = None,
    ) -> TargetSlot:
        return self.fifo.consume_next(
            expected_batch_id,
            self.generation,
            timeout_seconds=timeout_seconds,
        )

    def release(self, slot: TargetSlot) -> None:
        self.fifo.release(slot)

    def abort(self, error: BaseException) -> None:
        self.fifo.abort(error)


__all__ = [
    "CudaEventCompletion",
    "PinnedCudaProducerTransport",
    "PinnedTargetPipeline",
    "ProducerTransport",
]
