from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
import torch

from ling_pinned_pipeline import PinnedTargetPipeline
from ling_pinned_training import LingPinnedTeacherFleet, build_pinned_span_arms
from ling_target_fifo import TARGET_SHAPE, TargetFifo


class _Completion:
    def wait(self) -> None:
        return None


class _Transport:
    def __init__(self, producer_id: int) -> None:
        self.producer_id = producer_id

    def copy_to_slot(self, arm, payload):
        return _Completion()

    def copy_spans_to_slot(self, arm, payload, ranges):
        assert arm.final_span
        assert len(ranges) == arm.span_count
        return _Completion()


class _Client:
    def __init__(self, producer_id: int, delay: float = 0.0) -> None:
        self.producer_id = producer_id
        self.delay = delay
        self.calls: list[object] = []
        self.closed = False
        self.aborted = False
        self.initialization = {"graph_breaks": 9}

    def collect(self, arm, token_ids):
        if self.delay:
            time.sleep(self.delay)
        self.calls.append(arm)
        return {
            "schema_version": 1,
            "arm": arm.to_mapping(),
            "request_ids": [f"p{self.producer_id}-{index}" for index in range(4)],
        }

    def close(self) -> None:
        self.closed = True

    def abort(self) -> None:
        self.aborted = True
        self.closed = True

    def collect_span(self, arm, padded_token_ids):
        if self.delay:
            time.sleep(self.delay)
        assert len(padded_token_ids) == 8192
        self.calls.append(arm)
        return {
            "schema_version": 1,
            "arm": arm.to_mapping(),
            "request_ids": [f"p{self.producer_id}-span-{arm.span_index}"],
        }

    def arm_runtime_baseline(self):
        return dict(self.initialization)

    def runtime_evidence(self):
        return {
            "compilation_mode": "VLLM_COMPILE",
            "cudagraph_mode": "NONE",
            "compile_sizes": [8192],
            "compile_ranges_endpoints": [],
            "initialization_deltas": dict(self.initialization),
            "listener": {"hits": 25, "misses": 0},
            "service_deltas": {
                "compilation_counter": {"inductor": 0},
                "graph_breaks": 0,
                "recompiles": 0,
            },
        }


def _requests(offset: int):
    return tuple(
        SimpleNamespace(token_ids=tuple(range(offset, offset + length)))
        for length in (4096, 2048, 1024, 1024)
    )


def _fleet(*, delay0: float = 0.0, delay1: float = 0.0):
    payloads = tuple(
        torch.empty(TARGET_SHAPE, dtype=torch.bfloat16, device="meta")
        for _ in range(16)
    )
    pipeline = PinnedTargetPipeline(
        TargetFifo(generation=4, payloads=payloads),
        (_Transport(0), _Transport(1)),
        generation=4,
    )
    clients = (_Client(0, delay0), _Client(1, delay1))
    fleet = LingPinnedTeacherFleet(
        pipeline,
        clients,
        generation=4,
        first_batch_id=0,
    )
    return fleet, clients


def test_fleet_overlaps_two_producers_and_exposes_ordered_fixed_payloads() -> None:
    fleet, clients = _fleet(delay0=0.03, delay1=0.0)
    batch0 = SimpleNamespace(eligible_count=7000, name="batch-0")
    batch1 = SimpleNamespace(eligible_count=7100, name="batch-1")
    fleet.submit(batch0, _requests(0))
    fleet.submit(batch1, _requests(20_000))

    first = fleet.consume_next(0, timeout_seconds=2)
    assert first.cpu_batch is batch0
    assert first.slot.batch_id == 0
    assert tuple(first.payload.shape) == TARGET_SHAPE
    fleet.release(first)
    second = fleet.consume_next(1, timeout_seconds=2)
    assert second.cpu_batch is batch1
    assert second.slot.batch_id == 1
    fleet.release(second)
    assert [call.batch_id for call in clients[0].calls] == [0]
    assert [call.batch_id for call in clients[1].calls] == [1]
    fleet.close()
    assert all(client.closed for client in clients)


def test_fleet_rejects_submission_or_release_order_drift() -> None:
    fleet, _ = _fleet()
    with pytest.raises(RuntimeError, match="batch_id"):
        fleet.submit(
            SimpleNamespace(eligible_count=10),
            _requests(0),
            batch_id=2,
        )
    item = fleet.submit(SimpleNamespace(eligible_count=10), _requests(0))
    with pytest.raises(RuntimeError, match="not consumed"):
        fleet.release(item)
    with pytest.raises(RuntimeError, match="test cleanup"):
        fleet.abort(RuntimeError("test cleanup"))


def test_fleet_producer_failure_aborts_consumer_without_fallback() -> None:
    fleet, clients = _fleet()

    def fail(arm, token_ids):
        raise RuntimeError("injected producer death")

    clients[0].collect = fail  # type: ignore[method-assign]
    fleet.submit(SimpleNamespace(eligible_count=10), _requests(0))
    with pytest.raises(RuntimeError, match="producer.*batch_id=0"):
        fleet.consume_next(0, timeout_seconds=2)
    with pytest.raises(RuntimeError, match="aborted"):
        fleet.submit(SimpleNamespace(eligible_count=10), _requests(20_000))


def test_span_planner_preserves_every_real_stream_and_pads_only_the_suffix() -> None:
    lengths = (4498, 565, 12, 1024, 2000)
    requests = tuple(
        SimpleNamespace(token_ids=tuple(range(index * 10_000, index * 10_000 + length)))
        for index, length in enumerate(lengths)
    )
    physical = torch.full((8192,), 1, dtype=torch.int64)
    offset = 0
    for request in requests:
        values = torch.tensor(request.token_ids, dtype=torch.int64)
        physical[offset : offset + values.numel()].copy_(values)
        offset += values.numel()

    planned = build_pinned_span_arms(
        batch_id=7,
        generation=4,
        producer_id=1,
        first_transfer_sequence=20,
        batch_sequence=3,
        logical_requests=requests,
        physical_token_ids=physical,
        dummy_token_id=1,
    )

    assert len(planned) == len(lengths)
    assert [item.arm.destination_offset for item in planned] == [0, 4498, 5063, 5075, 6099]
    assert [item.arm.real_tokens for item in planned] == list(lengths)
    assert [item.arm.transfer_sequence for item in planned] == list(range(20, 25))
    assert all(len(item.padded_token_ids) == 8192 for item in planned)
    assert all(
        item.padded_token_ids[:length] == requests[index].token_ids
        for index, (item, length) in enumerate(zip(planned, lengths, strict=True))
    )
    assert all(
        set(item.padded_token_ids[length:]) <= {1}
        for item, length in zip(planned, lengths, strict=True)
    )
    assert planned[-1].arm.final_span is True


def test_fleet_aggregates_variable_spans_into_one_ordered_fifo_item() -> None:
    fleet, clients = _fleet()
    lengths = (4498, 565, 12, 1024, 2000)
    requests = tuple(
        SimpleNamespace(token_ids=tuple(range(index * 10_000, index * 10_000 + length)))
        for index, length in enumerate(lengths)
    )
    physical = torch.full((8192,), 1, dtype=torch.int64)
    offset = 0
    for request in requests:
        stop = offset + len(request.token_ids)
        physical[offset:stop] = torch.tensor(request.token_ids)
        offset = stop
    batch = SimpleNamespace(eligible_count=7000, input_ids=physical)

    fleet.submit_spans(batch, requests, dummy_token_id=1)
    consumed = fleet.consume_next(0, timeout_seconds=2)
    assert consumed.cpu_batch is batch
    assert len(clients[0].calls) == 5
    assert all(call.batch_id == 0 for call in clients[0].calls)
    fleet.release(consumed)
    fleet.close()


def test_production_fleet_settles_both_lanes_and_seals_cache_manifests(
    tmp_path,
) -> None:
    payloads = tuple(
        torch.empty(TARGET_SHAPE, dtype=torch.bfloat16, device="meta")
        for _ in range(16)
    )
    pipeline = PinnedTargetPipeline(
        TargetFifo(generation=4, payloads=payloads),
        (_Transport(0), _Transport(1)),
        generation=4,
    )
    clients = (_Client(0), _Client(1))
    roots = (tmp_path / "producer-0", tmp_path / "producer-1")
    for root in roots:
        root.mkdir(mode=0o700)
        (root / "kernel.bin").write_bytes(b"sealed")
    fleet = LingPinnedTeacherFleet(
        pipeline,
        clients,
        generation=4,
        first_batch_id=0,
        cache_roots=roots,
    )

    fleet.settle_and_seal(dummy_token_id=1)
    assert [call.transfer_sequence for call in clients[0].calls] == [0]
    assert [call.transfer_sequence for call in clients[1].calls] == [0]

    physical = torch.ones(8192, dtype=torch.int64)
    batch = SimpleNamespace(eligible_count=8192, input_ids=physical)
    request = SimpleNamespace(token_ids=(1,) * 8192)
    fleet.submit_spans(batch, (request,), dummy_token_id=1)
    consumed = fleet.consume_next(0)
    fleet.release(consumed)
    assert [call.transfer_sequence for call in clients[0].calls] == [0, 1]
    assert [call.batch_sequence for call in clients[0].calls] == [0, 1]
    fleet.close()
    assert all(client.closed for client in clients)


def test_fleet_uses_one_transfer_sequence_across_batch_and_span_paths() -> None:
    fleet, clients = _fleet()
    first = fleet.submit(SimpleNamespace(eligible_count=10), _requests(0))
    second = fleet.submit(SimpleNamespace(eligible_count=10), _requests(20_000))
    consumed0 = fleet.consume_next(first.batch_id, timeout_seconds=2)
    fleet.release(consumed0)
    consumed1 = fleet.consume_next(second.batch_id, timeout_seconds=2)
    fleet.release(consumed1)

    physical = torch.ones(8192, dtype=torch.int64)
    request = SimpleNamespace(token_ids=(1,) * 8192)
    third = fleet.submit_spans(
        SimpleNamespace(eligible_count=8192, input_ids=physical),
        (request,),
        dummy_token_id=1,
    )
    fourth = fleet.submit_spans(
        SimpleNamespace(eligible_count=8192, input_ids=physical),
        (request,),
        dummy_token_id=1,
    )
    consumed2 = fleet.consume_next(third.batch_id, timeout_seconds=2)
    fleet.release(consumed2)
    consumed3 = fleet.consume_next(fourth.batch_id, timeout_seconds=2)
    fleet.release(consumed3)

    assert [call.transfer_sequence for call in clients[0].calls] == [0, 1]
    assert [call.transfer_sequence for call in clients[1].calls] == [0, 1]
    fleet.close()


def test_production_fleet_runtime_drift_is_fatal_and_still_closes_clients(
    tmp_path,
) -> None:
    payloads = tuple(
        torch.empty(TARGET_SHAPE, dtype=torch.bfloat16, device="meta")
        for _ in range(16)
    )
    pipeline = PinnedTargetPipeline(
        TargetFifo(generation=4, payloads=payloads),
        (_Transport(0), _Transport(1)),
        generation=4,
    )
    clients = (_Client(0), _Client(1))
    roots = (tmp_path / "producer-0", tmp_path / "producer-1")
    for root in roots:
        root.mkdir(mode=0o700)
        (root / "kernel.bin").write_bytes(b"sealed")
    fleet = LingPinnedTeacherFleet(
        pipeline,
        clients,
        generation=4,
        first_batch_id=0,
        cache_roots=roots,
    )
    fleet.settle_and_seal(dummy_token_id=1)
    original = clients[1].runtime_evidence

    def drift():
        evidence = original()
        evidence["listener"] = {"hits": 25, "misses": 1}
        return evidence

    clients[1].runtime_evidence = drift  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="service JIT miss"):
        fleet.close()
    assert all(client.closed for client in clients)


def test_fail_and_close_preserves_primary_and_reports_cleanup_failure() -> None:
    fleet, clients = _fleet()
    primary = RuntimeError("injected producer sequence failure")

    def fail_close() -> None:
        raise RuntimeError("injected closed-channel cleanup failure")

    clients[0].close = fail_close  # type: ignore[method-assign]
    with pytest.raises(RuntimeError) as observed:
        fleet.fail_and_close(primary)

    message = str(observed.value)
    assert "injected producer sequence failure" in message
    assert "injected closed-channel cleanup failure" in message
    assert observed.value.__cause__ is primary
    assert clients[1].closed is True
    assert all(client.aborted for client in clients)
