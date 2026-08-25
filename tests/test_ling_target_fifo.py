from __future__ import annotations

import threading
from contextlib import nullcontext
from dataclasses import replace
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from ling_target_fifo import (
    TARGET_SHAPE,
    PinnedStagingPair,
    STAGING_PAIR_BYTES,
    SharedPinnedStagingRegion,
    TargetFifo,
    TargetMetadata,
)


class _CompletedTransfer:
    def __init__(self) -> None:
        self.wait_count = 0

    def wait(self) -> None:
        self.wait_count += 1


class _FailedTransfer:
    def wait(self) -> None:
        raise RuntimeError("copy engine failed")


def _metadata(
    batch_id: int,
    generation: int,
    *,
    producer_id: int | None = None,
    transfer: _CompletedTransfer | _FailedTransfer | None = None,
) -> TargetMetadata:
    return TargetMetadata(
        batch_id=batch_id,
        generation=generation,
        producer_id=batch_id % 2 if producer_id is None else producer_id,
        token_digest=f"{batch_id:064x}",
        tap_shapes=((8192, 1536),) * 13,
        physical_tokens=8192,
        eligible_tokens=4096,
        h2d_event=_CompletedTransfer() if transfer is None else transfer,
    )


def test_fifo_permits_only_the_complete_ordered_slot_lifecycle() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16)

    slot = fifo.reserve(batch_id=0, producer_id=1, generation=7)
    assert slot.state == "FILLING"

    fifo.publish(
        slot,
        _metadata(batch_id=0, generation=7, producer_id=1),
    )
    assert slot.state == "READY"

    consumed = fifo.consume_next(expected_batch_id=0, generation=7)
    assert consumed is slot
    assert consumed.state == "CONSUMING"

    fifo.release(consumed)
    assert consumed.state == "FREE"
    assert consumed.batch_id is None
    assert consumed.producer_id is None
    assert consumed.digest is None

    with pytest.raises(RuntimeError, match="release.*FREE"):
        fifo.release(consumed)


def test_fifo_waits_for_expected_id_and_never_consumes_arrival_order() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16)
    slot_0 = fifo.reserve(batch_id=0, producer_id=0, generation=4)
    slot_1 = fifo.reserve(batch_id=1, producer_id=1, generation=4)
    fifo.publish(slot_1, _metadata(batch_id=1, generation=4))

    completed = threading.Event()
    observed: list[int | None] = []

    def consume_zero() -> None:
        observed.append(fifo.consume_next(expected_batch_id=0, generation=4).batch_id)
        completed.set()

    thread = threading.Thread(target=consume_zero)
    thread.start()
    assert not completed.wait(0.05)

    fifo.publish(slot_0, _metadata(batch_id=0, generation=4))
    assert completed.wait(1.0)
    thread.join(timeout=1.0)
    assert not thread.is_alive()
    assert observed == [0]

    fifo.release(slot_0)
    assert fifo.consume_next(expected_batch_id=1, generation=4) is slot_1


def test_fifo_blocks_the_seventeenth_reservation_until_one_slot_is_released() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16)
    occupied = [
        fifo.reserve(batch_id=index, producer_id=index % 2, generation=9)
        for index in range(16)
    ]
    reserved = threading.Event()
    overflow: list[object] = []

    def reserve_next() -> None:
        overflow.append(fifo.reserve(batch_id=16, producer_id=0, generation=9))
        reserved.set()

    thread = threading.Thread(target=reserve_next)
    thread.start()
    assert not reserved.wait(0.05)
    assert len(fifo.slots) == 16

    fifo.publish(occupied[0], _metadata(batch_id=0, generation=9))
    fifo.release(fifo.consume_next(expected_batch_id=0, generation=9))

    assert reserved.wait(1.0)
    thread.join(timeout=1.0)
    assert not thread.is_alive()
    assert len(overflow) == 1
    assert overflow[0].batch_id == 16
    assert len(fifo.slots) == 16


def test_fifo_abort_wakes_a_blocked_producer_and_remains_fatal() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16)
    for index in range(16):
        fifo.reserve(batch_id=index, producer_id=index % 2, generation=2)
    stopped = threading.Event()
    failures: list[BaseException] = []

    def reserve_after_abort() -> None:
        try:
            fifo.reserve(batch_id=16, producer_id=0, generation=2)
        except BaseException as error:
            failures.append(error)
            stopped.set()

    thread = threading.Thread(target=reserve_after_abort)
    thread.start()
    assert not stopped.wait(0.05)

    with pytest.raises(RuntimeError, match="producer 1 failed"):
        fifo.abort(RuntimeError("producer 1 failed"))

    assert stopped.wait(1.0)
    thread.join(timeout=1.0)
    assert not thread.is_alive()
    assert len(failures) == 1
    assert isinstance(failures[0], RuntimeError)
    assert "aborted" in str(failures[0])
    assert isinstance(failures[0].__cause__, RuntimeError)
    with pytest.raises(RuntimeError, match="aborted"):
        fifo.consume_next(expected_batch_id=0, generation=2)


def test_fifo_rejects_duplicate_identity_and_stale_generation() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16)
    slot = fifo.reserve(batch_id=3, producer_id=0, generation=4)

    with pytest.raises(RuntimeError, match="duplicate batch_id"):
        fifo.reserve(batch_id=3, producer_id=1, generation=4)
    with pytest.raises(RuntimeError, match="stale generation"):
        fifo.publish(
            slot,
            _metadata(batch_id=3, generation=3, producer_id=0),
        )


def test_fifo_waits_for_each_recorded_h2d_completion_exactly_once() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16)
    transfer = _CompletedTransfer()
    slot = fifo.reserve(batch_id=0, producer_id=0, generation=1)

    fifo.publish(
        slot,
        _metadata(batch_id=0, generation=1, transfer=transfer),
    )
    assert transfer.wait_count == 0

    assert fifo.consume_next(expected_batch_id=0, generation=1) is slot
    assert transfer.wait_count == 1


def test_fifo_rejects_mixed_generation_and_wrong_producer_publication() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16, generation=5)

    with pytest.raises(RuntimeError, match="generation"):
        fifo.reserve(batch_id=0, producer_id=0, generation=4)

    slot = fifo.reserve(batch_id=0, producer_id=0, generation=5)
    with pytest.raises(RuntimeError, match="producer.*ownership"):
        fifo.publish(
            slot,
            _metadata(batch_id=0, generation=5, producer_id=1),
        )


def test_fifo_rejects_consumer_attempt_to_skip_the_internal_next_id() -> None:
    fifo = TargetFifo.for_contract_testing(
        capacity=16,
        generation=3,
        first_batch_id=10,
    )
    slot = fifo.reserve(batch_id=11, producer_id=1, generation=3)
    fifo.publish(
        slot,
        _metadata(batch_id=11, generation=3, producer_id=1),
    )

    with pytest.raises(RuntimeError, match="consume order drift"):
        fifo.consume_next(expected_batch_id=11, generation=3)


def test_fifo_rejects_a_slot_owned_by_another_fifo() -> None:
    first = TargetFifo.for_contract_testing(capacity=16)
    second = TargetFifo.for_contract_testing(capacity=16)
    foreign = first.reserve(batch_id=0, producer_id=0, generation=0)

    with pytest.raises(RuntimeError, match="not owned"):
        second.publish(foreign, _metadata(batch_id=0, generation=0))


def test_slot_ownership_fields_cannot_be_mutated_by_a_producer() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16)
    slot = fifo.reserve(batch_id=0, producer_id=0, generation=0)

    with pytest.raises(FrozenInstanceError):
        slot.state = "READY"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        slot.batch_id = 99  # type: ignore[misc]


def test_fifo_binds_exactly_sixteen_fixed_payloads_without_overflow_storage() -> None:
    payloads = tuple(
        torch.empty(TARGET_SHAPE, dtype=torch.bfloat16, device="meta")
        for _ in range(16)
    )
    fifo = TargetFifo.for_contract_testing(payloads=payloads)

    assert len(fifo.slots) == 16
    assert tuple(slot.payload for slot in fifo.slots) == payloads
    assert len({id(slot.payload) for slot in fifo.slots}) == 16

    slot = fifo.reserve(batch_id=0, producer_id=0, generation=0)
    assert fifo.payload(slot) is payloads[0]


@pytest.mark.parametrize(
    "payloads",
    [
        tuple(
            torch.empty(TARGET_SHAPE, dtype=torch.bfloat16, device="meta")
            for _ in range(15)
        ),
        tuple(
            torch.empty(
                (13, 8191, 1536) if index == 0 else TARGET_SHAPE,
                dtype=torch.bfloat16,
                device="meta",
            )
            for index in range(16)
        ),
        tuple(
            torch.empty(
                TARGET_SHAPE,
                dtype=torch.float32 if index == 0 else torch.bfloat16,
                device="meta",
            )
            for index in range(16)
        ),
    ],
    ids=("fifteen", "wrong-shape", "wrong-dtype"),
)
def test_fifo_rejects_nonexact_preallocated_payloads(
    payloads: tuple[torch.Tensor, ...],
) -> None:
    with pytest.raises((TypeError, ValueError), match="payload"):
        TargetFifo.for_contract_testing(payloads=payloads)


def _pinned_buffer() -> Mock:
    value = Mock(spec=torch.Tensor)
    value.shape = TARGET_SHAPE
    value.dtype = torch.bfloat16
    value.device = torch.device("cpu")
    value.is_contiguous.return_value = True
    value.is_pinned.return_value = True
    return value


def test_staging_pair_allocates_exactly_two_pinned_buffers_and_two_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffers = (_pinned_buffer(), _pinned_buffer())
    streams = (object(), object())
    empty_calls: list[tuple[tuple[int, ...], dict[str, object]]] = []
    stream_calls: list[torch.device] = []

    def fake_empty(shape: tuple[int, ...], **kwargs: object) -> Mock:
        empty_calls.append((shape, kwargs))
        return buffers[len(empty_calls) - 1]

    def fake_stream(*, device: torch.device) -> object:
        stream_calls.append(device)
        return streams[len(stream_calls) - 1]

    monkeypatch.setattr("ling_target_fifo.torch.empty", fake_empty)
    monkeypatch.setattr("ling_target_fifo.torch.cuda.Stream", fake_stream)

    pair = PinnedStagingPair(producer_id=1)

    assert pair.buffers == buffers
    assert pair.d2h_stream is streams[0]
    assert pair.h2d_stream is streams[1]
    assert empty_calls == [
        (
            TARGET_SHAPE,
            {"dtype": torch.bfloat16, "device": "cpu", "pin_memory": True},
        ),
        (
            TARGET_SHAPE,
            {"dtype": torch.bfloat16, "device": "cpu", "pin_memory": True},
        ),
    ]
    assert stream_calls == [torch.device("cuda:1"), torch.device("cuda:2")]


@pytest.mark.parametrize("producer_id", [-1, 2, True])
def test_staging_pair_rejects_unknown_producer(producer_id: object) -> None:
    with pytest.raises(ValueError, match="producer_id"):
        PinnedStagingPair(producer_id=producer_id)  # type: ignore[arg-type]


def test_staging_pair_rejects_pageable_or_aliased_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pageable = _pinned_buffer()
    pageable.is_pinned.return_value = False
    monkeypatch.setattr(
        "ling_target_fifo.torch.empty",
        Mock(side_effect=[pageable, _pinned_buffer()]),
    )
    monkeypatch.setattr("ling_target_fifo.torch.cuda.Stream", Mock())
    with pytest.raises(RuntimeError, match="page-locked"):
        PinnedStagingPair(producer_id=0)

    aliased = _pinned_buffer()
    monkeypatch.setattr(
        "ling_target_fifo.torch.empty",
        Mock(side_effect=[aliased, aliased]),
    )
    with pytest.raises(RuntimeError, match="distinct"):
        PinnedStagingPair(producer_id=0)


def test_fifo_reports_bounded_depth_reorder_and_wait_metrics() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16)
    slots = [
        fifo.reserve(batch_id=index, producer_id=index % 2, generation=6)
        for index in range(16)
    ]
    fifo.publish(slots[1], _metadata(batch_id=1, generation=6))

    producer_done = threading.Event()
    consumer_done = threading.Event()

    def blocked_producer() -> None:
        fifo.reserve(batch_id=16, producer_id=0, generation=6)
        producer_done.set()

    def blocked_consumer() -> None:
        fifo.consume_next(expected_batch_id=0, generation=6)
        consumer_done.set()

    producer = threading.Thread(target=blocked_producer)
    consumer = threading.Thread(target=blocked_consumer)
    producer.start()
    consumer.start()
    assert not producer_done.wait(0.05)
    assert not consumer_done.wait(0.05)

    snapshot = fifo.snapshot()
    assert snapshot.capacity == 16
    assert snapshot.depth == 16
    assert snapshot.free == 0
    assert snapshot.filling == 15
    assert snapshot.ready == 1
    assert snapshot.consuming == 0
    assert snapshot.max_depth == 16
    assert snapshot.max_reorder_depth == 1
    assert snapshot.producer_backpressure_waits == (1, 0)
    assert snapshot.student_empty_waits == 1

    fifo.publish(slots[0], _metadata(batch_id=0, generation=6))
    assert consumer_done.wait(1.0)
    fifo.release(slots[0])
    assert producer_done.wait(1.0)
    producer.join(timeout=1.0)
    consumer.join(timeout=1.0)
    assert not producer.is_alive()
    assert not consumer.is_alive()

    final = fifo.snapshot()
    assert final.producer_backpressure_nanoseconds > 0
    assert final.student_empty_wait_nanoseconds > 0
    assert final.producer_reservations == (9, 8)


def test_fifo_backpressure_timeout_aborts_every_future_operation() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16)
    for index in range(16):
        fifo.reserve(batch_id=index, producer_id=index % 2, generation=8)

    with pytest.raises(RuntimeError, match="reservation timeout") as raised:
        fifo.reserve(
            batch_id=16,
            producer_id=0,
            generation=8,
            timeout_seconds=0.01,
        )
    assert isinstance(raised.value.__cause__, TimeoutError)
    with pytest.raises(RuntimeError, match="aborted"):
        fifo.consume_next(expected_batch_id=0, generation=8)


def test_fifo_empty_wait_timeout_is_fatal_and_never_skips_the_batch() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16)

    with pytest.raises(RuntimeError, match="consumer timeout") as raised:
        fifo.consume_next(
            expected_batch_id=0,
            generation=3,
            timeout_seconds=0.01,
        )
    assert isinstance(raised.value.__cause__, TimeoutError)
    assert fifo.snapshot().next_batch_id == 0


def test_fifo_rejects_reusing_an_already_consumed_batch_id() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16)
    slot = fifo.reserve(batch_id=0, producer_id=0, generation=1)
    fifo.publish(slot, _metadata(batch_id=0, generation=1))
    fifo.release(fifo.consume_next(expected_batch_id=0, generation=1))

    with pytest.raises(RuntimeError, match="already consumed"):
        fifo.reserve(batch_id=0, producer_id=0, generation=1)


def test_fifo_rejects_out_of_order_release() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16)
    slot_0 = fifo.reserve(batch_id=0, producer_id=0, generation=1)
    slot_1 = fifo.reserve(batch_id=1, producer_id=1, generation=1)
    fifo.publish(slot_0, _metadata(batch_id=0, generation=1))
    fifo.publish(slot_1, _metadata(batch_id=1, generation=1))
    fifo.consume_next(expected_batch_id=0, generation=1)
    fifo.consume_next(expected_batch_id=1, generation=1)

    with pytest.raises(RuntimeError, match="release order drift"):
        fifo.release(slot_1)
    fifo.release(slot_0)
    fifo.release(slot_1)


def test_h2d_wait_failure_aborts_with_complete_slot_identity() -> None:
    fifo = TargetFifo.for_contract_testing(capacity=16)
    slot = fifo.reserve(batch_id=0, producer_id=1, generation=12)
    metadata = _metadata(
        batch_id=0,
        generation=12,
        producer_id=1,
        transfer=_FailedTransfer(),
    )
    fifo.publish(slot, metadata)

    with pytest.raises(
        RuntimeError,
        match=r"producer=1.*batch_id=0.*slot=0.*generation=12",
    ):
        fifo.consume_next(expected_batch_id=0, generation=12)
    with pytest.raises(RuntimeError, match="aborted"):
        fifo.reserve(batch_id=1, producer_id=0, generation=12)


def test_shared_staging_region_is_fixed_anonymous_and_reopenable() -> None:
    owner = SharedPinnedStagingRegion.create(producer_id=0)
    peer: SharedPinnedStagingRegion | None = None
    try:
        descriptor = owner.descriptor
        assert descriptor.size_bytes == STAGING_PAIR_BYTES
        assert descriptor.link_count == 0
        assert descriptor.seals == 7
        assert len(owner.buffers) == 2
        assert all(tuple(value.shape) == TARGET_SHAPE for value in owner.buffers)
        assert all(value.dtype == torch.bfloat16 for value in owner.buffers)
        assert owner.buffers[0].data_ptr() != owner.buffers[1].data_ptr()

        peer = SharedPinnedStagingRegion.open_inherited(descriptor)
        owner.buffers[0].view(-1)[:4].copy_(
            torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)
        )
        assert torch.equal(
            peer.buffers[0].view(-1)[:4],
            torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16),
        )
    finally:
        if peer is not None:
            peer.close()
        owner.close()


def test_shared_staging_region_rejects_descriptor_identity_drift() -> None:
    owner = SharedPinnedStagingRegion.create(producer_id=1)
    try:
        with pytest.raises(RuntimeError, match="size"):
            SharedPinnedStagingRegion.open_inherited(
                replace(owner.descriptor, size_bytes=STAGING_PAIR_BYTES - 1)
            )
        with pytest.raises(RuntimeError, match="inode"):
            SharedPinnedStagingRegion.open_inherited(
                replace(owner.descriptor, inode=owner.descriptor.inode + 1)
            )
        with pytest.raises(RuntimeError, match="seals"):
            SharedPinnedStagingRegion.open_inherited(
                replace(owner.descriptor, seals=0)
            )
    finally:
        owner.close()


def test_shared_staging_region_rejects_a_regular_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "fake-staging.bin"
    path.touch()
    with path.open("r+b") as stream:
        stream.truncate(STAGING_PAIR_BYTES)
        owner = SharedPinnedStagingRegion.create(producer_id=0)
        try:
            forged = replace(owner.descriptor, inherited_fd=stream.fileno())
            with pytest.raises(RuntimeError, match="anonymous memfd"):
                SharedPinnedStagingRegion.open_inherited(forged)
        finally:
            owner.close()


def test_shared_staging_region_close_is_explicit_and_idempotent() -> None:
    region = SharedPinnedStagingRegion.create(producer_id=0)
    region.close()
    region.close()
    with pytest.raises(RuntimeError, match="closed"):
        _ = region.buffers


class _FakeCudaRuntime:
    def __init__(self, *, register_error: int = 0) -> None:
        self.register_error = register_error
        self.register_calls: list[tuple[int, int, int]] = []
        self.unregister_calls: list[int] = []

    def cudaHostRegister(self, pointer: int, size: int, flags: int) -> int:
        self.register_calls.append((pointer, size, flags))
        return self.register_error

    def cudaHostUnregister(self, pointer: int) -> int:
        self.unregister_calls.append(pointer)
        return 0

    @staticmethod
    def cudaGetErrorString(error: int) -> str:
        return f"fake CUDA error {error}"


def test_shared_region_registers_and_unregisters_the_entire_mapping_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _FakeCudaRuntime()
    monkeypatch.setattr("ling_target_fifo.torch.cuda.cudart", lambda: runtime)
    monkeypatch.setattr("ling_target_fifo.torch.cuda.device", lambda ignored: nullcontext())
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda ignored: True)
    region = SharedPinnedStagingRegion.create(producer_id=0)
    try:
        region.register_cuda("cuda:0")
        assert region.is_cuda_registered
        assert len(runtime.register_calls) == 1
        pointer, size, flags = runtime.register_calls[0]
        assert pointer > 0
        assert size == STAGING_PAIR_BYTES
        assert flags == 1
        with pytest.raises(RuntimeError, match="already registered"):
            region.register_cuda("cuda:0")
    finally:
        region.close()
    assert runtime.unregister_calls == [pointer]


def test_shared_region_cuda_registration_failure_is_fatal_and_not_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _FakeCudaRuntime(register_error=999)
    monkeypatch.setattr("ling_target_fifo.torch.cuda.cudart", lambda: runtime)
    monkeypatch.setattr("ling_target_fifo.torch.cuda.device", lambda ignored: nullcontext())
    region = SharedPinnedStagingRegion.create(producer_id=1)
    try:
        with pytest.raises(RuntimeError, match="fake CUDA error 999"):
            region.register_cuda("cuda:1")
        assert not region.is_cuda_registered
    finally:
        region.close()
