#!/usr/bin/env python3

from __future__ import annotations

import concurrent.futures
import gc
import hashlib
import json
import threading
import time
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import torch

import ling_targets as materialization
from ling_contract import Provenance
from ling_data import LogicalConversation, pack_short
from ling_loss import TeacherTargets
from ling_targets import (
    BF16TrajectoryRecord,
    OrderedTargetWriter,
    PrefetchStats,
    assemble_physical_targets,
    choose_complete_prefix,
    iter_prefetched_targets,
    read_record,
    shard_filename,
    verify_target_manifest,
    write_record,
)


HIDDEN_SIZE = 1_536
EXPECTED_COLUMNS = (
    "schema_version",
    "codec",
    "sequence_number",
    "source_row",
    "trajectory_id",
    "token_count",
    "eligible_count",
    "token_ids",
    "positions",
    "valid_mask",
    "eligible_mask",
    "provenance_json",
    "provenance_digest",
    "tensor_metadata_json",
    "content_digest",
    *(f"hidden_layer_{index:02d}" for index in range(1, 13)),
    "final_output",
)


def fixture_provenance(label: str = "fixture") -> Provenance:
    payload = {"run": label, "schema": 1}
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    return Provenance(payload=payload, digest=hashlib.sha256(encoded).hexdigest())


def fixture_record(
    *,
    sequence_number: int = 0,
    source_row: int = 17,
    provenance: Provenance | None = None,
) -> BF16TrajectoryRecord:
    token_count = 3
    base = (
        torch.arange(token_count * HIDDEN_SIZE, dtype=torch.float32)
        .reshape(token_count, HIDDEN_SIZE)
        .to(torch.bfloat16)
    )
    return BF16TrajectoryRecord(
        sequence_number=sequence_number,
        source_row=source_row,
        trajectory_id=f"trajectory-{source_row:06d}",
        token_ids=torch.tensor([2, 4, 5], dtype=torch.int64),
        positions=torch.tensor([0, 1, 2], dtype=torch.int64),
        valid_mask=torch.tensor([True, True, False]),
        eligible_mask=torch.tensor([True, False, False]),
        hidden=tuple((base + index).to(torch.bfloat16) for index in range(12)),
        final_output=(base + 100).to(torch.bfloat16),
        provenance=fixture_provenance() if provenance is None else provenance,
    )


def logical(ids: tuple[int, ...], *, row: int) -> LogicalConversation:
    return LogicalConversation(
        input_ids=ids,
        valid_mask=(True,) * len(ids),
        eligible_mask=(True,) * len(ids),
        assistant_prefix_ids=(12, 201, 202),
        physical_row=row,
    )


def logical_targets(ids: tuple[int, ...], value: float) -> TeacherTargets:
    shape = (len(ids), HIDDEN_SIZE)
    return TeacherTargets(
        router_inputs=tuple(
            torch.full(shape, value + index, dtype=torch.bfloat16)
            for index in range(12)
        ),
        final_output=torch.full(shape, value + 100, dtype=torch.bfloat16),
        token_ids=torch.tensor(ids, dtype=torch.int64),
    )


def test_physical_assembly_matches_spans_by_request_index_and_zeros_dummy() -> None:
    first_ids = (2, 4, 5)
    second_ids = (2, 4, 5)
    batch = pack_short(
        [logical(first_ids, row=7), logical(second_ids, row=9)],
        dummy_id=1,
    )

    assembled = assemble_physical_targets(
        batch,
        [logical_targets(first_ids, 1.0), logical_targets(second_ids, 20.0)],
    )

    assert len(assembled.router_inputs) == 12
    assert assembled.router_inputs[0].shape == (8_192, HIDDEN_SIZE)
    assert assembled.router_inputs[0].dtype is torch.bfloat16
    assert assembled.router_inputs[0][0, 0].item() == 1.0
    assert assembled.router_inputs[0][3, 0].item() == 20.0
    assert not assembled.router_inputs[0][6:].view(torch.uint16).any().item()
    assert assembled.final_output[0, 0].item() == 101.0
    assert assembled.final_output[3, 0].item() == 120.0
    assert not assembled.final_output[6:].view(torch.uint16).any().item()
    assert torch.equal(assembled.token_ids, batch.input_ids)
    del assembled
    gc.collect()


def test_physical_assembly_rejects_count_token_order_and_dtype_before_allocation() -> None:
    ids = (2, 4, 5)
    batch = pack_short([logical(ids, row=7)], dummy_id=1)
    valid = logical_targets(ids, 1.0)
    with pytest.raises(ValueError, match="one teacher output per real span"):
        assemble_physical_targets(batch, [])
    with pytest.raises(RuntimeError, match="token identity"):
        assemble_physical_targets(
            batch,
            [
                TeacherTargets(
                    router_inputs=valid.router_inputs,
                    final_output=valid.final_output,
                    token_ids=torch.tensor([2, 4, 6], dtype=torch.int64),
                )
            ],
        )
    with pytest.raises(TypeError, match="bfloat16"):
        assemble_physical_targets(
            batch,
            [
                TeacherTargets(
                    router_inputs=(valid.router_inputs[0].float(), *valid.router_inputs[1:]),
                    final_output=valid.final_output,
                    token_ids=valid.token_ids,
                )
            ],
        )


def test_bf16_parquet_round_trip_is_bitwise(tmp_path: Path) -> None:
    record = fixture_record()
    shard = write_record(tmp_path / shard_filename(record), record)

    loaded = read_record(tmp_path / shard.filename, expected=shard)

    assert torch.equal(loaded.token_ids, record.token_ids)
    assert torch.equal(loaded.positions, record.positions)
    assert torch.equal(loaded.valid_mask, record.valid_mask)
    assert torch.equal(loaded.eligible_mask, record.eligible_mask)
    for actual, expected in zip(loaded.hidden, record.hidden, strict=True):
        assert actual.view(torch.uint8).equal(expected.view(torch.uint8))
    assert loaded.final_output.view(torch.uint8).equal(record.final_output.view(torch.uint8))
    assert loaded.provenance == record.provenance


def test_record_rejects_any_non_native_bf16_or_nonfinite_tensor() -> None:
    record = fixture_record()
    with pytest.raises(TypeError, match="bfloat16"):
        BF16TrajectoryRecord(
            **{
                **record.__dict__,
                "hidden": (record.hidden[0].float(), *record.hidden[1:]),
            }
        )
    corrupted = record.hidden[0].clone()
    corrupted[0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="non-finite"):
        BF16TrajectoryRecord(
            **{
                **record.__dict__,
                "hidden": (corrupted, *record.hidden[1:]),
            }
        )


def test_parquet_is_literal_one_row_uncompressed_nondictionary_schema(tmp_path: Path) -> None:
    record = fixture_record()
    path = tmp_path / shard_filename(record)
    write_record(path, record)

    parquet = pq.ParquetFile(path)
    assert parquet.num_row_groups == 1
    assert parquet.metadata.num_rows == 1
    assert tuple(parquet.schema_arrow.names) == EXPECTED_COLUMNS
    row_group = parquet.metadata.row_group(0)
    for index in range(row_group.num_columns):
        column = row_group.column(index)
        assert column.compression == "UNCOMPRESSED"
        assert "RLE_DICTIONARY" not in column.encodings
    scalar = {name: values[0] for name, values in parquet.read().to_pydict().items()}
    tensor_metadata = json.loads(scalar["tensor_metadata_json"])
    assert len(tensor_metadata) == 13
    assert tensor_metadata[0] == {
        "block_key": "student_block_01",
        "dtype": "bfloat16",
        "name": "hidden_layer_01",
        "shape": [3, 1536],
        "token_range": [0, 3],
    }
    assert tensor_metadata[-1]["block_key"] == "final_output"
    assert scalar["provenance_digest"] == record.provenance.digest
    assert len(scalar["content_digest"]) == 64


def test_writer_serializes_each_large_bf16_tensor_exactly_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = fixture_record()
    calls = 0
    original = materialization._tensor_bytes

    def counting_tensor_bytes(tensor):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return original(tensor)

    monkeypatch.setattr(materialization, "_tensor_bytes", counting_tensor_bytes)
    write_record(tmp_path / shard_filename(record), record)

    assert calls == 13


def test_threshold_crossing_keeps_complete_trajectory_and_insufficient_source_fails() -> None:
    assert choose_complete_prefix([6, 6, 6], threshold=13) == [6, 6, 6]
    assert choose_complete_prefix([10, 20, 30], threshold=30) == [10, 20]
    with pytest.raises(RuntimeError, match="cannot reach threshold"):
        choose_complete_prefix([6, 6], threshold=13)
    with pytest.raises(ValueError, match="at least 1"):
        choose_complete_prefix([6, 0], threshold=1)


def test_ordered_writer_publishes_continuous_prefix_when_workers_finish_out_of_order(
    tmp_path: Path,
) -> None:
    expected_provenance = fixture_provenance()
    writer = OrderedTargetWriter(
        tmp_path,
        expected_provenance,
        max_pending=2,
    )
    second = fixture_record(
        sequence_number=1,
        source_row=23,
        provenance=expected_provenance,
    )
    first = fixture_record(
        sequence_number=0,
        source_row=17,
        provenance=expected_provenance,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        second_future = executor.submit(writer.publish, second)
        time.sleep(0.05)
        first_future = executor.submit(writer.publish, first)
        first_shard = first_future.result(timeout=10)
        second_shard = second_future.result(timeout=10)

    assert first_shard.sequence_number == 0
    assert second_shard.sequence_number == 1
    in_progress = verify_target_manifest(writer.manifest_path, expected_provenance)
    assert [shard.sequence_number for shard in in_progress.shards] == [0, 1]
    assert in_progress.status == "in_progress"
    completed = writer.complete()
    assert completed.status == "complete"
    assert verify_target_manifest(
        writer.manifest_path,
        expected_provenance,
        require_complete=True,
    ).shards == (first_shard, second_shard)


@pytest.mark.parametrize("failure_kind", ("type", "provenance", "window"))
def test_prefix_hole_admission_failure_poisons_and_wakes_waiter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
) -> None:
    expected = fixture_provenance("expected")
    writer = OrderedTargetWriter(tmp_path, expected, max_pending=2)
    second_prepared = threading.Event()
    original = materialization._write_record_temporary

    def observed(path, record):  # type: ignore[no-untyped-def]
        metadata = original(path, record)
        if record.sequence_number == 1:
            second_prepared.set()
        return metadata

    monkeypatch.setattr(materialization, "_write_record_temporary", observed)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    waiting = executor.submit(
        writer.publish,
        fixture_record(sequence_number=1, source_row=23, provenance=expected),
    )
    try:
        assert second_prepared.wait(timeout=2)
        with pytest.raises((TypeError, ValueError, RuntimeError)):
            if failure_kind == "type":
                writer.publish(object())  # type: ignore[arg-type]
            elif failure_kind == "provenance":
                writer.publish(
                    fixture_record(
                        sequence_number=0,
                        source_row=17,
                        provenance=fixture_provenance("wrong"),
                    )
                )
            else:
                writer.publish(
                    fixture_record(
                        sequence_number=2,
                        source_row=29,
                        provenance=expected,
                    )
                )
        with pytest.raises(RuntimeError, match="writer failed"):
            waiting.result(timeout=1)
    finally:
        writer._poison(RuntimeError("test cleanup"))
        executor.shutdown(wait=True, cancel_futures=True)


def test_external_abort_poisons_writer_and_wakes_prefix_waiter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = fixture_provenance()
    writer = OrderedTargetWriter(tmp_path, expected, max_pending=2)
    second_prepared = threading.Event()
    original = materialization._write_record_temporary

    def observed(path, record):  # type: ignore[no-untyped-def]
        metadata = original(path, record)
        if record.sequence_number == 1:
            second_prepared.set()
        return metadata

    monkeypatch.setattr(materialization, "_write_record_temporary", observed)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    waiting = executor.submit(
        writer.publish,
        fixture_record(sequence_number=1, source_row=23, provenance=expected),
    )
    try:
        assert second_prepared.wait(timeout=2)
        writer.abort(RuntimeError("teacher worker failed"))
        with pytest.raises(RuntimeError, match="writer failed") as error:
            waiting.result(timeout=1)
        assert isinstance(error.value.__cause__, RuntimeError)
        assert str(error.value.__cause__) == "teacher worker failed"
        with pytest.raises(RuntimeError, match="writer failed"):
            writer.publish(
                fixture_record(
                    sequence_number=0,
                    source_row=17,
                    provenance=expected,
                )
            )
    finally:
        writer._poison(RuntimeError("test cleanup"))
        executor.shutdown(wait=True, cancel_futures=True)


def test_verified_manifest_prefetches_in_order_with_a_hard_bound(tmp_path: Path) -> None:
    expected_provenance = fixture_provenance()
    writer = OrderedTargetWriter(tmp_path, expected_provenance, max_pending=2)
    for sequence, row in enumerate((17, 23, 29)):
        writer.publish(
            fixture_record(
                sequence_number=sequence,
                source_row=row,
                provenance=expected_provenance,
            )
        )
    manifest = writer.complete()
    stats = PrefetchStats()

    loaded = list(iter_prefetched_targets(manifest, bound=2, stats=stats))

    assert [record.sequence_number for record in loaded] == [0, 1, 2]
    assert [record.source_row for record in loaded] == [17, 23, 29]
    assert stats.maximum_inflight == 2
    assert stats.executor_shutdown
