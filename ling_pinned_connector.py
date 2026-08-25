#!/usr/bin/env python3
"""Strict control-plane contracts for the Ling pinned target connector."""

from __future__ import annotations

import dataclasses
import hashlib
import re
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import torch
from torch import Tensor

from ling_target_fifo import SharedPinnedDescriptor, SharedPinnedStagingRegion
from vllm.config import get_layers_from_vllm_config
from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)


PINNED_REQUEST_LENGTHS = (4096, 2048, 1024, 1024)
_SHA256 = re.compile(r"[0-9a-f]{64}", flags=re.ASCII)
_IPC_HANDLE = re.compile(r"[0-9a-f]{128}", flags=re.ASCII)


def _nonnegative_integer(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _digest(value: object, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def token_ids_digest(token_ids: Tensor) -> str:
    if (
        not isinstance(token_ids, Tensor)
        or token_ids.device.type != "cpu"
        or token_ids.dtype != torch.int64
        or token_ids.ndim != 1
        or token_ids.numel() <= 0
        or not token_ids.is_contiguous()
    ):
        raise ValueError("pinned connector token IDs must be contiguous CPU int64")
    return hashlib.sha256(memoryview(token_ids.numpy())).hexdigest()


@dataclass(frozen=True)
class PinnedConnectorConfig:
    producer_id: int
    staging_descriptor: SharedPinnedDescriptor
    h2d_done_ipc_handles: tuple[bytes, bytes]

    def __post_init__(self) -> None:
        if type(self.producer_id) is not int or self.producer_id not in {0, 1}:
            raise ValueError("pinned connector producer_id must be 0 or 1")
        if not isinstance(self.staging_descriptor, SharedPinnedDescriptor):
            raise TypeError("pinned connector staging descriptor type drift")
        SharedPinnedStagingRegion._validate_descriptor(self.staging_descriptor)
        if self.staging_descriptor.producer_id != self.producer_id:
            raise ValueError("pinned connector descriptor producer drift")
        if (
            not isinstance(self.h2d_done_ipc_handles, tuple)
            or len(self.h2d_done_ipc_handles) != 2
            or any(
                not isinstance(handle, bytes) or len(handle) != 64
                for handle in self.h2d_done_ipc_handles
            )
        ):
            raise ValueError("pinned connector requires exactly two 64-byte IPC handles")
        if self.h2d_done_ipc_handles[0] == self.h2d_done_ipc_handles[1]:
            raise ValueError("pinned connector IPC handles must be distinct")

    @classmethod
    def from_extra_config(cls, raw: object) -> "PinnedConnectorConfig":
        if not isinstance(raw, Mapping) or set(raw) != {
            "schema_version",
            "producer_id",
            "staging_descriptor",
            "h2d_done_ipc_handles",
        }:
            raise RuntimeError("pinned connector config schema drift")
        if raw["schema_version"] != 1:
            raise RuntimeError("pinned connector config schema version drift")
        descriptor_raw = raw["staging_descriptor"]
        descriptor_fields = {field.name for field in dataclasses.fields(SharedPinnedDescriptor)}
        if not isinstance(descriptor_raw, Mapping) or set(descriptor_raw) != descriptor_fields:
            raise RuntimeError("pinned connector staging descriptor schema drift")
        descriptor = SharedPinnedDescriptor(**dict(descriptor_raw))
        raw_handles = raw["h2d_done_ipc_handles"]
        if (
            isinstance(raw_handles, (str, bytes))
            or not isinstance(raw_handles, Sequence)
            or len(raw_handles) != 2
        ):
            raise ValueError("pinned connector requires exactly two IPC handles")
        handles: list[bytes] = []
        for value in raw_handles:
            if not isinstance(value, str) or _IPC_HANDLE.fullmatch(value) is None:
                raise ValueError("pinned connector IPC handle encoding drift")
            handles.append(bytes.fromhex(value))
        return cls(
            producer_id=raw["producer_id"],  # type: ignore[arg-type]
            staging_descriptor=descriptor,
            h2d_done_ipc_handles=(handles[0], handles[1]),
        )

    def to_extra_config(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "producer_id": self.producer_id,
            "staging_descriptor": dataclasses.asdict(self.staging_descriptor),
            "h2d_done_ipc_handles": [
                handle.hex() for handle in self.h2d_done_ipc_handles
            ],
        }


@dataclass(frozen=True)
class PinnedTransferArm:
    batch_id: int
    generation: int
    producer_id: int
    transfer_sequence: int
    buffer_index: int
    request_lengths: tuple[int, int, int, int]
    request_token_digests: tuple[str, str, str, str]
    token_digest: str

    def __post_init__(self) -> None:
        _nonnegative_integer(self.batch_id, "pinned transfer batch_id")
        _nonnegative_integer(self.generation, "pinned transfer generation")
        _nonnegative_integer(
            self.transfer_sequence,
            "pinned transfer sequence",
        )
        if type(self.producer_id) is not int or self.producer_id not in {0, 1}:
            raise ValueError("pinned transfer producer_id must be 0 or 1")
        if self.request_lengths != PINNED_REQUEST_LENGTHS:
            raise ValueError("pinned transfer request schedule drift")
        if self.buffer_index != self.transfer_sequence % 2:
            raise ValueError("pinned transfer buffer epoch drift")
        if (
            not isinstance(self.request_token_digests, tuple)
            or len(self.request_token_digests) != 4
        ):
            raise ValueError("pinned transfer requires four request token digests")
        for index, value in enumerate(self.request_token_digests):
            _digest(value, f"pinned transfer request digest {index}")
        _digest(self.token_digest, "pinned transfer combined token digest")

    @classmethod
    def for_token_ids(
        cls,
        *,
        batch_id: int,
        generation: int,
        producer_id: int,
        transfer_sequence: int,
        request_token_ids: Sequence[Tensor],
    ) -> "PinnedTransferArm":
        if (
            isinstance(request_token_ids, (str, bytes, Tensor))
            or not isinstance(request_token_ids, Sequence)
            or len(request_token_ids) != 4
        ):
            raise ValueError("pinned transfer requires four token tensors")
        values = tuple(request_token_ids)
        lengths = tuple(int(value.numel()) for value in values)
        if lengths != PINNED_REQUEST_LENGTHS:
            raise ValueError("pinned transfer request schedule drift")
        combined = hashlib.sha256()
        for value in values:
            token_ids_digest(value)
            combined.update(memoryview(value.numpy()))
        digests = tuple(token_ids_digest(value) for value in values)
        return cls(
            batch_id=batch_id,
            generation=generation,
            producer_id=producer_id,
            transfer_sequence=transfer_sequence,
            buffer_index=transfer_sequence % 2,
            request_lengths=PINNED_REQUEST_LENGTHS,
            request_token_digests=digests,  # type: ignore[arg-type]
            token_digest=combined.hexdigest(),
        )

    @classmethod
    def from_mapping(cls, raw: object) -> "PinnedTransferArm":
        field_names = {field.name for field in dataclasses.fields(cls)}
        if not isinstance(raw, Mapping) or set(raw) != field_names:
            raise RuntimeError("pinned transfer arm schema drift")
        return cls(
            batch_id=raw["batch_id"],  # type: ignore[arg-type]
            generation=raw["generation"],  # type: ignore[arg-type]
            producer_id=raw["producer_id"],  # type: ignore[arg-type]
            transfer_sequence=raw["transfer_sequence"],  # type: ignore[arg-type]
            buffer_index=raw["buffer_index"],  # type: ignore[arg-type]
            request_lengths=tuple(raw["request_lengths"]),  # type: ignore[arg-type]
            request_token_digests=tuple(raw["request_token_digests"]),  # type: ignore[arg-type]
            token_digest=raw["token_digest"],  # type: ignore[arg-type]
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "batch_id": self.batch_id,
            "generation": self.generation,
            "producer_id": self.producer_id,
            "transfer_sequence": self.transfer_sequence,
            "buffer_index": self.buffer_index,
            "request_lengths": list(self.request_lengths),
            "request_token_digests": list(self.request_token_digests),
            "token_digest": self.token_digest,
        }


@dataclass(frozen=True)
class PinnedSpanTransferArm:
    batch_id: int
    generation: int
    producer_id: int
    transfer_sequence: int
    batch_sequence: int
    buffer_index: int
    span_index: int
    span_count: int
    destination_offset: int
    real_tokens: int
    padded_token_digest: str
    real_token_digest: str
    batch_token_digest: str
    final_span: bool

    def __post_init__(self) -> None:
        for value, label in (
            (self.batch_id, "pinned span batch_id"),
            (self.generation, "pinned span generation"),
            (self.transfer_sequence, "pinned span transfer sequence"),
            (self.batch_sequence, "pinned span batch sequence"),
            (self.span_index, "pinned span index"),
            (self.destination_offset, "pinned span destination offset"),
        ):
            _nonnegative_integer(value, label)
        if type(self.producer_id) is not int or self.producer_id not in {0, 1}:
            raise ValueError("pinned span producer_id must be 0 or 1")
        if self.buffer_index != self.batch_sequence % 2:
            raise ValueError("pinned span buffer epoch drift")
        if type(self.span_count) is not int or not 1 <= self.span_count <= 256:
            raise ValueError("pinned span count must be within [1,256]")
        if self.span_index >= self.span_count:
            raise ValueError("pinned span index exceeds span count")
        if type(self.real_tokens) is not int or not 1 <= self.real_tokens <= 8192:
            raise ValueError("pinned span real token count must be within [1,8192]")
        if self.destination_offset + self.real_tokens > 8192:
            raise ValueError("pinned span destination exceeds physical batch")
        if self.final_span is not (self.span_index == self.span_count - 1):
            raise ValueError("pinned span final marker drift")
        _digest(self.padded_token_digest, "pinned span padded token digest")
        _digest(self.real_token_digest, "pinned span real token digest")
        _digest(self.batch_token_digest, "pinned span batch token digest")

    @classmethod
    def for_tokens(
        cls,
        *,
        batch_id: int,
        generation: int,
        producer_id: int,
        transfer_sequence: int,
        batch_sequence: int,
        span_index: int,
        span_count: int,
        destination_offset: int,
        real_token_ids: Tensor,
        padded_token_ids: Tensor,
        batch_token_digest: str,
    ) -> "PinnedSpanTransferArm":
        if real_token_ids.numel() > 8192 or padded_token_ids.numel() != 8192:
            raise ValueError("pinned span padded request length drift")
        if not torch.equal(padded_token_ids[: real_token_ids.numel()], real_token_ids):
            raise ValueError("pinned span padded request prefix drift")
        return cls(
            batch_id=batch_id,
            generation=generation,
            producer_id=producer_id,
            transfer_sequence=transfer_sequence,
            batch_sequence=batch_sequence,
            buffer_index=batch_sequence % 2,
            span_index=span_index,
            span_count=span_count,
            destination_offset=destination_offset,
            real_tokens=int(real_token_ids.numel()),
            padded_token_digest=token_ids_digest(padded_token_ids),
            real_token_digest=token_ids_digest(real_token_ids),
            batch_token_digest=batch_token_digest,
            final_span=span_index == span_count - 1,
        )

    @classmethod
    def from_mapping(cls, raw: object) -> "PinnedSpanTransferArm":
        field_names = {field.name for field in dataclasses.fields(cls)}
        if not isinstance(raw, Mapping) or set(raw) != field_names:
            raise RuntimeError("pinned span transfer arm schema drift")
        return cls(**dict(raw))  # type: ignore[arg-type]

    def to_mapping(self) -> dict[str, object]:
        return dataclasses.asdict(self)


def match_pinned_requests(
    pending: Sequence[tuple[str, Tensor]],
    arm: PinnedTransferArm,
) -> tuple[tuple[str, Tensor], ...]:
    if not isinstance(arm, PinnedTransferArm):
        raise TypeError("pinned request matching requires PinnedTransferArm")
    if (
        isinstance(pending, (str, bytes, Tensor))
        or not isinstance(pending, Sequence)
        or len(pending) != 4
    ):
        raise RuntimeError("pinned request count drift")
    values = tuple(pending)
    request_ids = tuple(item[0] for item in values)
    if any(not isinstance(value, str) or not value for value in request_ids):
        raise RuntimeError("pinned request ID drift")
    if len(set(request_ids)) != 4:
        raise RuntimeError("pinned connector duplicate request ID")
    identities = tuple(
        (int(token_ids.numel()), token_ids_digest(token_ids))
        for _, token_ids in values
    )
    used: set[int] = set()
    ordered: list[tuple[str, Tensor]] = []
    for expected_length, expected_digest in zip(
        arm.request_lengths,
        arm.request_token_digests,
        strict=True,
    ):
        matches = [
            index
            for index, identity in enumerate(identities)
            if index not in used
            and identity == (expected_length, expected_digest)
        ]
        if not matches:
            raise RuntimeError("pinned request token identity drift")
        selected = matches[0]
        used.add(selected)
        ordered.append(values[selected])
    combined = hashlib.sha256()
    for _, token_ids in ordered:
        combined.update(memoryview(token_ids.numpy()))
    if combined.hexdigest() != arm.token_digest:
        raise RuntimeError("pinned request combined token identity drift")
    return tuple(ordered)


@dataclass
class PendingPinnedSave:
    req_id: str
    token_ids: Tensor
    block_ids: list[int]


@dataclass
class LingPinnedConnectorMetadata(KVConnectorMetadata):
    pending_saves: list[PendingPinnedSave] = field(default_factory=list)


class LingPinnedTargetConnector(KVConnectorBase_V1, SupportsHMA):
    """External vLLM connector; runtime paths stay fatal until explicitly armed."""

    def __init__(
        self,
        vllm_config: object,
        role: KVConnectorRole,
        kv_cache_config: object,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,  # type: ignore[arg-type]
            role=role,
            kv_cache_config=kv_cache_config,  # type: ignore[arg-type]
        )
        if role not in {KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER}:
            raise RuntimeError("Ling pinned connector role drift")
        raw_config = self._kv_transfer_config.get_from_extra_config(
            "ling_pinned_target",
            None,
        )
        self._pinned_config = PinnedConnectorConfig.from_extra_config(raw_config)
        if (
            self._kv_transfer_config.get_from_extra_config(
                "enable_cross_layers_blocks",
                None,
            )
            is not True
        ):
            raise RuntimeError(
                "Ling pinned connector requires native-page cross-layer blocks"
            )
        speculative = getattr(vllm_config, "speculative_config", None)
        try:
            layer_ids = tuple(
                speculative.draft_model_config.hf_config.eagle_aux_hidden_state_layer_ids
            )
        except AttributeError as error:
            raise RuntimeError("Ling pinned connector tap configuration is missing") from error
        if len(layer_ids) != 13:
            raise RuntimeError("Ling pinned connector requires exactly 13 taps")
        if kv_cache_config is None:
            self._cache_kv_group_id = 0
            self._expected_kv_group_count = 1
            self._block_size = getattr(vllm_config.cache_config, "block_size", None)
        else:
            from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (  # noqa: E501
                ExampleHiddenStatesConnector,
            )

            self._cache_kv_group_id = ExampleHiddenStatesConnector._find_cache_kv_group_id(
                kv_cache_config
            )
            self._expected_kv_group_count = len(kv_cache_config.kv_cache_groups)
            self._block_size = ExampleHiddenStatesConnector._get_cache_block_size(
                vllm_config,
                kv_cache_config,
                self._cache_kv_group_id,
            )
        if type(self._block_size) is not int or self._block_size <= 0:
            raise RuntimeError("Ling pinned connector block size drift")
        self._pending_saves: dict[str, PendingPinnedSave] = {}
        self._shared_region: SharedPinnedStagingRegion | None = None
        self._kv_cache: Tensor | None = None
        self._copy_stream: object | None = None
        self._h2d_done_events: tuple[object, object] | None = None
        self._d2h_ready_events: tuple[object, object] | None = None
        self._armed_batch: PinnedTransferArm | None = None
        self._armed_span: PinnedSpanTransferArm | None = None
        self._worker_pending: dict[str, PendingPinnedSave] = {}
        self._active_transfer_event: object | None = None
        self._active_request_ids: tuple[str, ...] | None = None
        self._completed_receipt: dict[str, object] | None = None
        self._finished_request_ids: set[str] = set()
        self._next_transfer_sequence = 0
        self._next_batch_sequence = 0
        self._span_batch_identity: tuple[int, int, int, str, int] | None = None
        self._generation: int | None = None
        self._closed = False

    @classmethod
    def requires_piecewise_for_cudagraph(
        cls,
        extra_config: dict[str, object],
    ) -> bool:
        del extra_config
        return False

    def start_load_kv(self, *args: object, **kwargs: object) -> None:
        del args, kwargs

    def wait_for_layer_load(self, layer_name: str) -> None:
        del layer_name

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: Tensor,
        attn_metadata: object,
        **kwargs: object,
    ) -> None:
        del layer_name, kv_layer, attn_metadata, kwargs

    def wait_for_save(self) -> None:
        return None

    def register_kv_caches(self, kv_caches: dict[str, Tensor]) -> None:
        if self.role is not KVConnectorRole.WORKER:
            raise RuntimeError("Ling pinned cache registration requires worker role")
        if self._closed:
            raise RuntimeError("Ling pinned connector is closed")
        if self._shared_region is not None or self._kv_cache is not None:
            raise RuntimeError("Ling pinned connector caches were already registered")
        if get_tensor_model_parallel_rank() != 0:
            raise RuntimeError("Ling pinned connector requires TP rank zero")
        from vllm.model_executor.models.extract_hidden_states import (
            CacheOnlyAttentionLayer,
        )

        layers = get_layers_from_vllm_config(
            self._vllm_config,
            CacheOnlyAttentionLayer,
            list(kv_caches.keys()),
        )
        if len(layers) != 1:
            raise RuntimeError(
                "Ling pinned connector requires exactly one CacheOnly cache layer"
            )
        layer_name = next(iter(layers))
        cache = kv_caches.get(layer_name)
        if (
            not isinstance(cache, Tensor)
            or cache.dtype != torch.bfloat16
            or cache.device.type != "cuda"
            or cache.ndim < 2
            or cache.shape[1] != self._block_size
        ):
            raise RuntimeError("Ling pinned connector hidden-state cache contract drift")
        region = SharedPinnedStagingRegion.open_inherited(
            self._pinned_config.staging_descriptor
        )
        try:
            region.register_cuda("cuda:0")
            h2d_done_events = tuple(
                torch.cuda.Event.from_ipc_handle(0, handle)
                for handle in self._pinned_config.h2d_done_ipc_handles
            )
            d2h_ready_events = tuple(
                torch.cuda.Event(interprocess=True) for _ in range(2)
            )
            copy_stream = torch.cuda.Stream(device=0)
            handles = tuple(event.ipc_handle() for event in d2h_ready_events)
            if (
                len(handles) != 2
                or any(not isinstance(handle, bytes) or len(handle) != 64 for handle in handles)
                or handles[0] == handles[1]
            ):
                raise RuntimeError("Ling pinned connector D2H IPC event drift")
        except BaseException:
            region.close()
            raise
        self._shared_region = region
        self._kv_cache = cache
        self._h2d_done_events = h2d_done_events  # type: ignore[assignment]
        self._d2h_ready_events = d2h_ready_events  # type: ignore[assignment]
        self._copy_stream = copy_stream

    def pinned_handshake(self) -> dict[str, object]:
        if self.role is not KVConnectorRole.WORKER:
            raise RuntimeError("Ling pinned handshake requires worker role")
        events = self._d2h_ready_events
        if events is None:
            raise RuntimeError("Ling pinned handshake requires registered caches")
        handles = [event.ipc_handle().hex() for event in events]  # type: ignore[attr-defined]
        if any(_IPC_HANDLE.fullmatch(handle) is None for handle in handles):
            raise RuntimeError("Ling pinned handshake IPC handle drift")
        return {
            "schema_version": 1,
            "producer_id": self._pinned_config.producer_id,
            "d2h_ready_ipc_handles": handles,
        }

    def arm_pinned_batch(self, raw: object) -> None:
        if self.role is not KVConnectorRole.WORKER:
            raise RuntimeError("Ling pinned arm requires worker role")
        if self._closed or self._shared_region is None:
            raise RuntimeError("Ling pinned arm requires registered worker transport")
        if (
            self._armed_batch is not None
            or self._armed_span is not None
            or self._active_transfer_event is not None
            or self._completed_receipt is not None
            or self._worker_pending
        ):
            raise RuntimeError("Ling pinned connector is already armed")
        arm = PinnedTransferArm.from_mapping(raw)
        if arm.producer_id != self._pinned_config.producer_id:
            raise RuntimeError("Ling pinned arm producer drift")
        if arm.transfer_sequence != self._next_transfer_sequence:
            raise RuntimeError("Ling pinned arm transfer sequence drift")
        if self._generation is None:
            self._generation = arm.generation
        elif arm.generation != self._generation:
            raise RuntimeError("Ling pinned arm generation drift")
        self._armed_batch = arm

    def arm_pinned_span(self, raw: object) -> None:
        if self.role is not KVConnectorRole.WORKER:
            raise RuntimeError("Ling pinned span arm requires worker role")
        if self._closed or self._shared_region is None:
            raise RuntimeError("Ling pinned span arm requires registered worker transport")
        if (
            self._armed_batch is not None
            or self._armed_span is not None
            or self._active_transfer_event is not None
            or self._completed_receipt is not None
            or self._worker_pending
        ):
            raise RuntimeError("Ling pinned connector is already armed")
        arm = PinnedSpanTransferArm.from_mapping(raw)
        if arm.producer_id != self._pinned_config.producer_id:
            raise RuntimeError("Ling pinned span arm producer drift")
        if arm.transfer_sequence != self._next_transfer_sequence:
            raise RuntimeError("Ling pinned span arm transfer sequence drift")
        if self._generation is None:
            self._generation = arm.generation
        elif arm.generation != self._generation:
            raise RuntimeError("Ling pinned span arm generation drift")
        expected_identity = (
            arm.batch_id,
            arm.batch_sequence,
            arm.span_count,
            arm.batch_token_digest,
            arm.span_index,
        )
        if arm.span_index == 0:
            if self._span_batch_identity is not None:
                raise RuntimeError("Ling pinned span previous batch is incomplete")
            if arm.batch_sequence != self._next_batch_sequence:
                raise RuntimeError("Ling pinned span batch sequence drift")
        else:
            if self._span_batch_identity != expected_identity:
                raise RuntimeError("Ling pinned span batch continuation drift")
        self._armed_span = arm

    def _start_pinned_transfer(
        self,
        ordered: tuple[PendingPinnedSave, ...],
        arm: PinnedTransferArm,
    ) -> object:
        region = self._shared_region
        copy_stream = self._copy_stream
        h2d_events = self._h2d_done_events
        d2h_events = self._d2h_ready_events
        if (
            region is None
            or copy_stream is None
            or h2d_events is None
            or d2h_events is None
            or self._kv_cache is None
        ):
            raise RuntimeError("Ling pinned CUDA transport is not initialized")
        if len(ordered) != 4 or arm.request_lengths != PINNED_REQUEST_LENGTHS:
            raise RuntimeError("Ling pinned CUDA packing schedule drift")
        index = arm.buffer_index
        if index not in {0, 1}:
            raise RuntimeError("Ling pinned CUDA packing buffer drift")
        if arm.transfer_sequence >= 2:
            copy_stream.wait_event(h2d_events[index])  # type: ignore[attr-defined]
        ready = self._record_default_ready_event()
        copy_stream.wait_event(ready)  # type: ignore[attr-defined]
        offset = 0
        staging = region.buffers[index]
        with torch.cuda.stream(copy_stream):  # type: ignore[arg-type]
            for pending, length in zip(ordered, arm.request_lengths, strict=True):
                if pending.token_ids.numel() != length:
                    raise RuntimeError("Ling pinned CUDA packing token length drift")
                hidden = self._extract_request_hidden(pending)
                self._copy_request_hidden(
                    staging,
                    hidden,
                    offset=offset,
                    length=length,
                )
                offset += length
        if offset != 8192:
            raise RuntimeError("Ling pinned CUDA packing physical-token drift")
        event = d2h_events[index]
        event.record(copy_stream)  # type: ignore[attr-defined]
        return event

    def _start_pinned_span_transfer(
        self,
        pending: PendingPinnedSave,
        arm: PinnedSpanTransferArm,
    ) -> object:
        region = self._shared_region
        copy_stream = self._copy_stream
        h2d_events = self._h2d_done_events
        d2h_events = self._d2h_ready_events
        if (
            region is None
            or copy_stream is None
            or h2d_events is None
            or d2h_events is None
            or self._kv_cache is None
        ):
            raise RuntimeError("Ling pinned span CUDA transport is not initialized")
        index = arm.buffer_index
        if arm.span_index == 0 and arm.batch_sequence >= 2:
            copy_stream.wait_event(h2d_events[index])  # type: ignore[attr-defined]
        ready = self._record_default_ready_event()
        copy_stream.wait_event(ready)  # type: ignore[attr-defined]
        hidden = self._extract_request_hidden(pending)
        if tuple(hidden.shape) != (8192, 13, 1536):
            raise RuntimeError("Ling pinned span hidden-state shape drift")
        staging = region.buffers[index]
        destination = arm.destination_offset
        length = arm.real_tokens
        with torch.cuda.stream(copy_stream):  # type: ignore[arg-type]
            for tap in range(13):
                staging[tap, destination : destination + length].copy_(
                    hidden[:length, tap, :],
                    non_blocking=True,
                )
        event = d2h_events[index]
        event.record(copy_stream)  # type: ignore[attr-defined]
        return event

    @staticmethod
    def _record_default_ready_event() -> object:
        event = torch.cuda.Event()
        event.record()
        return event

    def _extract_request_hidden(self, pending: PendingPinnedSave) -> Tensor:
        cache = self._kv_cache
        if cache is None:
            raise RuntimeError("Ling pinned hidden-state cache is unavailable")
        block_ids = torch.tensor(pending.block_ids, dtype=torch.long)
        block_offsets = torch.arange(0, self._block_size, dtype=torch.long)
        slot_mapping = (
            block_offsets.reshape((1, self._block_size))
            + block_ids.reshape((len(pending.block_ids), 1)) * self._block_size
        ).flatten()
        slot_mapping_gpu = slot_mapping.to(device=cache.device, non_blocking=True)
        from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (  # noqa: E501
            extract_from_kv_cache,
        )

        hidden = extract_from_kv_cache(
            cache,
            slot_mapping_gpu,
            pending.token_ids.numel(),
        )
        expected_shape = (pending.token_ids.numel(), 13, 1536)
        if (
            not isinstance(hidden, Tensor)
            or hidden.device.type != "cuda"
            or hidden.dtype != torch.bfloat16
            or tuple(hidden.shape) != expected_shape
            or not hidden.is_contiguous()
        ):
            raise RuntimeError("Ling pinned extracted hidden-state contract drift")
        return hidden

    @staticmethod
    def _copy_request_hidden(
        staging: Tensor,
        hidden: Tensor,
        *,
        offset: int,
        length: int,
    ) -> None:
        if (
            not isinstance(staging, Tensor)
            or staging.device.type != "cpu"
            or staging.dtype != torch.bfloat16
            or tuple(staging.shape) != (13, 8192, 1536)
            or not staging.is_contiguous()
            or not staging.is_pinned()
        ):
            raise RuntimeError("Ling pinned staging tensor contract drift")
        if (
            not isinstance(hidden, Tensor)
            or hidden.device.type != "cuda"
            or hidden.dtype != torch.bfloat16
            or tuple(hidden.shape) != (length, 13, 1536)
            or not hidden.is_contiguous()
            or type(offset) is not int
            or offset < 0
            or offset + length > 8192
        ):
            raise RuntimeError("Ling pinned source hidden-state contract drift")
        for tap in range(13):
            staging[tap, offset : offset + length].copy_(
                hidden[:, tap, :],
                non_blocking=True,
            )

    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        if self.role is not KVConnectorRole.WORKER:
            raise RuntimeError("Ling pinned completion polling requires worker role")
        if self._closed:
            raise RuntimeError("Ling pinned connector is closed")
        if not isinstance(finished_req_ids, set) or any(
            not isinstance(value, str) for value in finished_req_ids
        ):
            raise RuntimeError("Ling pinned finished request IDs drift")
        self._finished_request_ids.update(finished_req_ids)
        if self.has_connector_metadata():
            metadata = self._get_connector_metadata()
            if not isinstance(metadata, LingPinnedConnectorMetadata):
                raise RuntimeError("Ling pinned worker metadata type drift")
            pending_saves = list(metadata.pending_saves)
            metadata.pending_saves.clear()
            for pending in pending_saves:
                if not isinstance(pending, PendingPinnedSave):
                    raise RuntimeError("Ling pinned pending save type drift")
                if pending.req_id in self._worker_pending:
                    raise RuntimeError("Ling pinned duplicate pending request")
                self._worker_pending[pending.req_id] = pending
        arm = self._armed_batch
        span_arm = self._armed_span
        if self._active_transfer_event is None:
            if arm is None and span_arm is None:
                if self._worker_pending:
                    raise RuntimeError("Ling pinned pending requests arrived before arm")
                return None, None
            expected_pending = 1 if span_arm is not None else 4
            if len(self._worker_pending) < expected_pending:
                return None, None
            if len(self._worker_pending) != expected_pending:
                raise RuntimeError("Ling pinned worker request count drift")
            if span_arm is not None:
                pending = next(iter(self._worker_pending.values()))
                if (
                    pending.token_ids.numel() != 8192
                    or token_ids_digest(pending.token_ids)
                    != span_arm.padded_token_digest
                ):
                    raise RuntimeError("Ling pinned span request token identity drift")
                event = self._start_pinned_span_transfer(pending, span_arm)
                request_ids = (pending.req_id,)
            else:
                if arm is None:
                    raise RuntimeError("Ling pinned batch arm state drift")
                matched = match_pinned_requests(
                    tuple(
                        (pending.req_id, pending.token_ids)
                        for pending in self._worker_pending.values()
                    ),
                    arm,
                )
                ordered = tuple(
                    self._worker_pending[request_id] for request_id, _ in matched
                )
                event = self._start_pinned_transfer(ordered, arm)
                request_ids = tuple(value.req_id for value in ordered)
            if not callable(getattr(event, "query", None)):
                raise RuntimeError("Ling pinned transfer returned no CUDA event")
            self._active_transfer_event = event
            self._active_request_ids = request_ids
        event = self._active_transfer_event
        request_ids = self._active_request_ids
        active_arm: PinnedTransferArm | PinnedSpanTransferArm | None = (
            span_arm if span_arm is not None else arm
        )
        if event is None or request_ids is None or active_arm is None:
            raise RuntimeError("Ling pinned active transfer state drift")
        if not bool(event.query()):  # type: ignore[attr-defined]
            return None, None
        request_id_set = set(request_ids)
        if not request_id_set.issubset(self._finished_request_ids):
            raise RuntimeError("Ling pinned D2H completed before request completion")
        self._completed_receipt = {
            "schema_version": 1,
            "arm": active_arm.to_mapping(),
            "request_ids": list(request_ids),
        }
        self._active_transfer_event = None
        self._active_request_ids = None
        self._armed_batch = None
        self._armed_span = None
        self._worker_pending.clear()
        self._finished_request_ids.difference_update(request_id_set)
        self._next_transfer_sequence += 1
        if span_arm is not None:
            if span_arm.final_span:
                self._next_batch_sequence += 1
                self._span_batch_identity = None
            else:
                self._span_batch_identity = (
                    span_arm.batch_id,
                    span_arm.batch_sequence,
                    span_arm.span_count,
                    span_arm.batch_token_digest,
                    span_arm.span_index + 1,
                )
        return request_id_set, None

    def consume_pinned_receipt(self) -> dict[str, object]:
        receipt = self._completed_receipt
        if receipt is None:
            raise RuntimeError("Ling pinned transfer receipt is unavailable")
        self._completed_receipt = None
        return receipt

    def pinned_receipt_ready(self) -> bool:
        if self.role is not KVConnectorRole.WORKER:
            raise RuntimeError("Ling pinned receipt readiness requires worker role")
        if self._closed:
            raise RuntimeError("Ling pinned receipt readiness requires open connector")
        if self._completed_receipt is not None:
            return True
        if (
            self._armed_batch is not None
            or self._armed_span is not None
            or self._active_transfer_event is not None
            or self._worker_pending
        ):
            return False
        raise RuntimeError("Ling pinned receipt readiness has no active transfer")

    def get_num_new_matched_tokens(
        self,
        request: object,
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        del request, num_computed_tokens
        return 0, False

    def update_state_after_alloc(
        self,
        request: object,
        blocks: object,
        num_external_tokens: int,
    ) -> None:
        del request, blocks
        if num_external_tokens != 0:
            raise RuntimeError("Ling pinned connector is store-only")

    def build_connector_meta(self, scheduler_output: object) -> KVConnectorMetadata:
        del scheduler_output
        if self.role is not KVConnectorRole.SCHEDULER:
            raise RuntimeError("Ling pinned metadata build requires scheduler role")
        if self._closed:
            raise RuntimeError("Ling pinned connector is closed")
        metadata = LingPinnedConnectorMetadata(
            pending_saves=list(self._pending_saves.values())
        )
        self._pending_saves.clear()
        return metadata

    def request_finished_all_groups(
        self,
        request: object,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, object] | None]:
        if self.role is not KVConnectorRole.SCHEDULER:
            raise RuntimeError("Ling pinned request completion requires scheduler role")
        if self._closed:
            raise RuntimeError("Ling pinned connector is closed")
        if (
            not isinstance(block_ids, tuple)
            or len(block_ids) != self._expected_kv_group_count
            or any(not isinstance(group, list) for group in block_ids)
        ):
            raise RuntimeError("Ling pinned connector cache groups drift")
        request_id = getattr(request, "request_id", None)
        if (
            not isinstance(request_id, str)
            or not request_id
            or request_id in self._pending_saves
        ):
            raise RuntimeError("Ling pinned connector request ID drift")
        transfer_params = getattr(request, "kv_transfer_params", None) or {}
        if transfer_params:
            raise RuntimeError("Ling pinned connector forbids request transfer params")
        raw_token_ids = getattr(request, "prompt_token_ids", None)
        if (
            isinstance(raw_token_ids, (str, bytes, Tensor))
            or not isinstance(raw_token_ids, Sequence)
            or not raw_token_ids
            or any(type(value) is not int for value in raw_token_ids)
        ):
            raise RuntimeError("Ling pinned connector request token IDs drift")
        token_ids = torch.tensor(tuple(raw_token_ids), dtype=torch.int64)
        token_ids_digest(token_ids)
        hidden_group = block_ids[self._cache_kv_group_id]
        if not hidden_group or any(type(value) is not int or value < 0 for value in hidden_group):
            raise RuntimeError("Ling pinned connector hidden-state block IDs drift")
        self._pending_saves[request_id] = PendingPinnedSave(
            req_id=request_id,
            token_ids=token_ids,
            block_ids=list(hidden_group),
        )
        return True, {"ling_pinned_target": {"schema_version": 1}}

    def request_finished(
        self,
        request: object,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, object] | None]:
        del request, block_ids
        raise RuntimeError("Ling pinned connector requires HMA all-group completion")

    def shutdown(self) -> None:
        if self._closed:
            return
        if self._pending_saves:
            raise RuntimeError("Ling pinned connector shutdown has pending saves")
        if (
            self._armed_batch is not None
            or self._armed_span is not None
            or self._worker_pending
            or self._active_transfer_event is not None
            or self._active_request_ids is not None
            or self._completed_receipt is not None
            or self._finished_request_ids
            or self._span_batch_identity is not None
        ):
            raise RuntimeError("Ling pinned connector shutdown has active transfer state")
        region = self._shared_region
        if region is not None:
            region.close()
            self._shared_region = None
        self._kv_cache = None
        self._copy_stream = None
        self._h2d_done_events = None
        self._d2h_ready_events = None
        self._closed = True


__all__ = [
    "PINNED_REQUEST_LENGTHS",
    "LingPinnedTargetConnector",
    "LingPinnedConnectorMetadata",
    "PendingPinnedSave",
    "PinnedConnectorConfig",
    "PinnedSpanTransferArm",
    "PinnedTransferArm",
    "match_pinned_requests",
    "token_ids_digest",
]
