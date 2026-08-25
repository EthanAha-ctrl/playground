from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from ling_pinned_connector import (
    PINNED_REQUEST_LENGTHS,
    PinnedSpanTransferArm,
    PinnedTransferArm,
)
from ling_pinned_pipeline import PinnedCudaProducerTransport, PinnedTargetPipeline
from ling_target_fifo import SharedPinnedStagingRegion, TARGET_SHAPE, TargetFifo


def test_cuda_transport_passes_keyword_only_producer_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_after_binding(cls, *, producer_id: int):
        assert producer_id == 1
        raise RuntimeError("producer identity bound")

    monkeypatch.setattr(
        SharedPinnedStagingRegion,
        "create",
        classmethod(fail_after_binding),
    )
    with pytest.raises(RuntimeError, match="producer identity bound"):
        PinnedCudaProducerTransport.create(1, student_device="cuda:0")


def test_cuda_transport_span_copy_enters_student_device_before_cuda_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_pinned_pipeline

    active = False
    order: list[str] = []

    @contextmanager
    def cuda_device(device):  # type: ignore[no-untyped-def]
        nonlocal active
        assert device == torch.device("cuda:2")
        assert not active
        active = True
        order.append("device-enter")
        try:
            yield
        finally:
            order.append("device-exit")
            active = False

    @contextmanager
    def cuda_stream(stream):  # type: ignore[no-untyped-def]
        assert active
        order.append("stream-enter")
        try:
            yield
        finally:
            order.append("stream-exit")

    class FakeTensor:
        def __init__(self, *, device: str, shape: tuple[int, ...]) -> None:
            self.device = torch.device(device)
            self.dtype = torch.bfloat16
            self.shape = shape

        def is_contiguous(self) -> bool:
            return True

        def zero_(self):  # type: ignore[no-untyped-def]
            assert active
            order.append("zero")
            return self

        def __getitem__(self, key):  # type: ignore[no-untyped-def]
            assert active
            return self

        def copy_(self, source, *, non_blocking: bool):  # type: ignore[no-untyped-def]
            assert active and non_blocking
            order.append("copy")
            return self

    class FakeStream:
        def wait_event(self, event) -> None:  # type: ignore[no-untyped-def]
            assert active
            order.append("wait")

    class FakeEvent:
        def record(self, stream) -> None:  # type: ignore[no-untyped-def]
            assert active
            order.append("record")

    monkeypatch.setattr(ling_pinned_pipeline, "Tensor", FakeTensor)
    monkeypatch.setattr(torch.cuda, "device", cuda_device)
    monkeypatch.setattr(torch.cuda, "stream", cuda_stream)
    transport = PinnedCudaProducerTransport.__new__(PinnedCudaProducerTransport)
    transport.producer_id = 0
    transport.student_device = torch.device("cuda:2")
    transport.region = SimpleNamespace(
        buffers=(
            FakeTensor(device="cpu", shape=TARGET_SHAPE),
            FakeTensor(device="cpu", shape=TARGET_SHAPE),
        )
    )
    transport.h2d_stream = FakeStream()
    transport.h2d_done_events = (FakeEvent(), FakeEvent())
    transport._d2h_ready_events = (FakeEvent(), FakeEvent())
    transport._closed = False
    arm = PinnedSpanTransferArm(
        batch_id=0,
        generation=1,
        producer_id=0,
        transfer_sequence=0,
        batch_sequence=0,
        buffer_index=0,
        span_index=0,
        span_count=1,
        destination_offset=0,
        real_tokens=8192,
        padded_token_digest="a" * 64,
        real_token_digest="a" * 64,
        batch_token_digest="a" * 64,
        final_span=True,
    )

    transport.copy_spans_to_slot(
        arm,
        FakeTensor(device="cuda:2", shape=TARGET_SHAPE),
        ((0, 8192),),
    )

    assert order == [
        "device-enter",
        "wait",
        "stream-enter",
        "zero",
        "copy",
        "stream-exit",
        "record",
        "device-exit",
    ]


def _tokens(offset: int) -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.arange(offset, offset + length, dtype=torch.int64)
        for length in PINNED_REQUEST_LENGTHS
    )


@dataclass
class _Completion:
    waits: int = 0

    def wait(self) -> None:
        self.waits += 1


class _Transport:
    def __init__(self, producer_id: int) -> None:
        self.producer_id = producer_id
        self.copies: list[tuple[PinnedTransferArm, object]] = []
        self.completions: list[_Completion] = []

    def copy_to_slot(self, arm: PinnedTransferArm, payload: object) -> _Completion:
        completion = _Completion()
        self.copies.append((arm, payload))
        self.completions.append(completion)
        return completion


def _arm(batch_id: int, producer_id: int, sequence: int) -> PinnedTransferArm:
    return PinnedTransferArm.for_token_ids(
        batch_id=batch_id,
        generation=3,
        producer_id=producer_id,
        transfer_sequence=sequence,
        request_token_ids=_tokens(batch_id * 20_000),
    )


def _receipt(arm: PinnedTransferArm) -> dict[str, object]:
    return {
        "schema_version": 1,
        "arm": arm.to_mapping(),
        "request_ids": [f"request-{arm.batch_id}-{index}" for index in range(4)],
    }


def _pipeline() -> tuple[PinnedTargetPipeline, _Transport, _Transport]:
    payloads = tuple(
        torch.empty(TARGET_SHAPE, dtype=torch.bfloat16, device="meta")
        for _ in range(16)
    )
    fifo = TargetFifo(generation=3, payloads=payloads)
    first = _Transport(0)
    second = _Transport(1)
    return PinnedTargetPipeline(fifo, (first, second), generation=3), first, second


def test_pipeline_publishes_out_of_order_but_consumes_in_batch_order() -> None:
    pipeline, first, second = _pipeline()
    arm0 = _arm(0, 0, 0)
    arm1 = _arm(1, 1, 0)
    slot0 = pipeline.reserve(arm0, eligible_tokens=7000)
    slot1 = pipeline.reserve(arm1, eligible_tokens=7100)

    pipeline.accept_receipt(1, _receipt(arm1))
    assert slot1.state == "READY"
    assert slot0.state == "FILLING"
    pipeline.accept_receipt(0, _receipt(arm0))

    consumed0 = pipeline.consume_next(0)
    assert consumed0 is slot0
    assert first.completions[0].waits == 1
    pipeline.release(consumed0)
    consumed1 = pipeline.consume_next(1)
    assert consumed1 is slot1
    assert second.completions[0].waits == 1


def test_pipeline_rejects_receipt_arm_or_producer_drift_and_aborts_fifo() -> None:
    pipeline, _, _ = _pipeline()
    arm = _arm(0, 0, 0)
    pipeline.reserve(arm, eligible_tokens=4096)
    bad = _receipt(arm)
    bad["arm"] = _arm(1, 1, 0).to_mapping()

    with pytest.raises(RuntimeError, match="pinned pipeline fatal"):
        pipeline.accept_receipt(0, bad)
    with pytest.raises(RuntimeError, match="aborted"):
        pipeline.consume_next(0)


def test_pipeline_rejects_double_arm_per_producer_and_sequence_drift() -> None:
    pipeline, _, _ = _pipeline()
    pipeline.reserve(_arm(0, 0, 0), eligible_tokens=4096)
    with pytest.raises(RuntimeError, match="already active"):
        pipeline.reserve(_arm(2, 0, 1), eligible_tokens=4096)


@pytest.mark.parametrize("eligible", [0, 8193, True])
def test_pipeline_rejects_invalid_eligible_tokens(eligible: object) -> None:
    pipeline, _, _ = _pipeline()
    with pytest.raises(ValueError, match="eligible"):
        pipeline.reserve(
            _arm(0, 0, 0),
            eligible_tokens=eligible,  # type: ignore[arg-type]
        )
