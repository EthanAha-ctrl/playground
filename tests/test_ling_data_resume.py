#!/usr/bin/env python3

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from ling_contract import Provenance, TrainingCursor
from ling_data import (
    DeferredLongRow,
    iter_phase1_batches,
    verify_deferred_manifest,
    write_deferred_manifest_atomic,
)
from tests.test_ling_data import FakeLingTokenizer, one_turn_row, tokenizer_files, write_jsonl


def provenance(label: str = "fixture") -> Provenance:
    payload = {"run": label, "schema": 1}
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    return Provenance(payload=payload, digest=hashlib.sha256(encoded).hexdigest())


def cursor(*, epoch: int, row: int) -> TrainingCursor:
    return TrainingCursor(
        phase="phase1",
        epoch_index=epoch,
        physical_row=row,
        target_shard_index=-1,
        global_eligible_tokens=0,
        phase_eligible_tokens=0,
        optimizer_steps=0,
    )


def deferred(row: int, suffix: str = "0") -> DeferredLongRow:
    return DeferredLongRow(
        physical_row=row,
        token_count=8_193,
        eligible_count=8_193,
        token_digest=("a" * 63) + suffix,
        mask_digest=("b" * 64),
    )


def test_manifest_atomic_roundtrip_and_only_allows_prefix_extension(tmp_path: Path) -> None:
    path = tmp_path / "deferred.json"
    expected_provenance = provenance()
    first = deferred(3)
    second = deferred(9, "1")

    write_deferred_manifest_atomic(path, [first], expected_provenance)
    initial = verify_deferred_manifest(path, expected_provenance)
    write_deferred_manifest_atomic(path, [first, second], expected_provenance)
    extended = verify_deferred_manifest(path, expected_provenance)

    assert initial.rows == (first,)
    assert extended.rows == (first, second)
    assert extended.provenance == expected_provenance
    assert extended.digest != initial.digest
    with pytest.raises(RuntimeError, match="continuous prefix"):
        write_deferred_manifest_atomic(path, [second], expected_provenance)
    with pytest.raises(RuntimeError, match="provenance"):
        verify_deferred_manifest(path, provenance("drift"))


def test_manifest_rejects_stale_temporary_and_schema_drift(tmp_path: Path) -> None:
    path = tmp_path / "deferred.json"
    expected_provenance = provenance()
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("stale", encoding="utf-8")
    with pytest.raises(FileExistsError, match="temporary"):
        write_deferred_manifest_atomic(path, [], expected_provenance)
    temporary.unlink()

    write_deferred_manifest_atomic(path, [], expected_provenance)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["unknown"] = 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="schema"):
        verify_deferred_manifest(path, expected_provenance)


def phase_rows() -> list[dict[str, object]]:
    rows = [
        one_turn_row(assistant="@total:5000"),
        one_turn_row(assistant="@total:8193"),
        one_turn_row(),
        one_turn_row(assistant="@total:4000"),
    ]
    tool_messages = rows[2]["conversations"]
    assert isinstance(tool_messages, list) and isinstance(tool_messages[-1], dict)
    tool_messages[-1]["tool_calls"] = [{"name": "x"}]
    return rows


def test_epoch0_greedy_pack_publishes_deferred_and_tracks_last_consumed_row(
    tmp_path: Path,
    tokenizer_files: Path,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, phase_rows())
    expected_provenance = provenance()

    batches = list(
        iter_phase1_batches(
            source,
            FakeLingTokenizer(tokenizer_files),
            cursor(epoch=0, row=-1),
            deferred_manifest_path=manifest_path,
            provenance=expected_provenance,
            dummy_id=1,
        )
    )

    assert len(batches) == 2
    assert [batch.epoch_index for batch in batches] == [0, 0]
    assert [batch.last_row for batch in batches] == [2, 3]
    assert [[span.physical_row for span in batch.spans] for batch in batches] == [[0], [3]]
    assert batches[0].eligible_mask.sum().item() == 5_000
    assert batches[1].eligible_mask.sum().item() == 4_000
    manifest = verify_deferred_manifest(manifest_path, expected_provenance)
    assert [(row.physical_row, row.token_count) for row in manifest.rows] == [(1, 8_193)]


def test_epoch0_resume_starts_at_next_row_and_reuses_manifest_prefix(
    tmp_path: Path,
    tokenizer_files: Path,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, phase_rows())
    expected_provenance = provenance()
    # Publish the prefix by running through the first yielded optimizer boundary.
    stream = iter_phase1_batches(
        source,
        FakeLingTokenizer(tokenizer_files),
        cursor(epoch=0, row=-1),
        deferred_manifest_path=manifest_path,
        provenance=expected_provenance,
        dummy_id=1,
    )
    first = next(stream)
    assert first.last_row == 2
    stream.close()

    resumed = list(
        iter_phase1_batches(
            source,
            FakeLingTokenizer(tokenizer_files),
            cursor(epoch=0, row=2),
            deferred_manifest_path=manifest_path,
            provenance=expected_provenance,
            dummy_id=1,
        )
    )

    assert len(resumed) == 1
    assert resumed[0].last_row == 3
    assert [span.physical_row for span in resumed[0].spans] == [3]
    assert len(verify_deferred_manifest(manifest_path, expected_provenance).rows) == 1


def test_epoch1_recomputes_and_verifies_without_republishing_duplicates(
    tmp_path: Path,
    tokenizer_files: Path,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, phase_rows())
    expected_provenance = provenance()
    list(
        iter_phase1_batches(
            source,
            FakeLingTokenizer(tokenizer_files),
            cursor(epoch=0, row=-1),
            deferred_manifest_path=manifest_path,
            provenance=expected_provenance,
            dummy_id=1,
        )
    )
    before = manifest_path.read_bytes()

    batches = list(
        iter_phase1_batches(
            source,
            FakeLingTokenizer(tokenizer_files),
            cursor(epoch=1, row=-1),
            deferred_manifest_path=manifest_path,
            provenance=expected_provenance,
            dummy_id=1,
        )
    )

    assert [batch.epoch_index for batch in batches] == [1, 1]
    assert manifest_path.read_bytes() == before


def test_epoch1_detects_changed_or_missing_deferred_rows(
    tmp_path: Path,
    tokenizer_files: Path,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    expected_provenance = provenance()
    write_jsonl(source, phase_rows())
    list(
        iter_phase1_batches(
            source,
            FakeLingTokenizer(tokenizer_files),
            cursor(epoch=0, row=-1),
            deferred_manifest_path=manifest_path,
            provenance=expected_provenance,
            dummy_id=1,
        )
    )

    changed = phase_rows()
    changed[1] = one_turn_row(assistant="@total:8194")
    write_jsonl(source, changed)
    with pytest.raises(RuntimeError, match="deferred row mismatch"):
        list(
            iter_phase1_batches(
                source,
                FakeLingTokenizer(tokenizer_files),
                cursor(epoch=1, row=-1),
                deferred_manifest_path=manifest_path,
                provenance=expected_provenance,
                dummy_id=1,
            )
        )

    missing = phase_rows()
    missing[1] = one_turn_row(assistant="@total:8000")
    write_jsonl(source, missing)
    with pytest.raises(RuntimeError, match="expected deferred row 1"):
        list(
            iter_phase1_batches(
                source,
                FakeLingTokenizer(tokenizer_files),
                cursor(epoch=1, row=-1),
                deferred_manifest_path=manifest_path,
                provenance=expected_provenance,
                dummy_id=1,
            )
        )


def test_epoch1_resume_uses_next_physical_row_and_remaining_manifest_suffix(
    tmp_path: Path,
    tokenizer_files: Path,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    rows = phase_rows() + [one_turn_row(assistant="@total:9000"), one_turn_row(assistant="@total:30")]
    write_jsonl(source, rows)
    expected_provenance = provenance()
    list(
        iter_phase1_batches(
            source,
            FakeLingTokenizer(tokenizer_files),
            cursor(epoch=0, row=-1),
            deferred_manifest_path=manifest_path,
            provenance=expected_provenance,
            dummy_id=1,
        )
    )

    resumed = list(
        iter_phase1_batches(
            source,
            FakeLingTokenizer(tokenizer_files),
            cursor(epoch=1, row=3),
            deferred_manifest_path=manifest_path,
            provenance=expected_provenance,
            dummy_id=1,
        )
    )

    assert len(resumed) == 1
    assert resumed[0].last_row == 5
    assert [span.physical_row for span in resumed[0].spans] == [5]


@pytest.mark.parametrize(
    "bad_cursor",
    (
        dataclasses.replace(cursor(epoch=0, row=-1), phase="phase3"),
        cursor(epoch=-1, row=-1),
        cursor(epoch=3, row=-1),
        cursor(epoch=2, row=0),
        dataclasses.replace(cursor(epoch=0, row=-1), target_shard_index=0),
    ),
)
def test_phase1_cursor_contract_fails_loudly(
    tmp_path: Path,
    tokenizer_files: Path,
    bad_cursor: TrainingCursor,
) -> None:
    source = tmp_path / "corpus.jsonl"
    write_jsonl(source, [one_turn_row()])
    with pytest.raises((TypeError, ValueError), match="cursor"):
        list(
            iter_phase1_batches(
                source,
                FakeLingTokenizer(tokenizer_files),
                bad_cursor,
                deferred_manifest_path=tmp_path / "deferred.json",
                provenance=provenance(),
                dummy_id=1,
            )
        )


def test_resume_cursor_beyond_eof_fails_loudly(
    tmp_path: Path,
    tokenizer_files: Path,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, [one_turn_row()])
    expected_provenance = provenance()
    write_deferred_manifest_atomic(manifest_path, [], expected_provenance)

    with pytest.raises(RuntimeError, match="outside.*ending at 0"):
        list(
            iter_phase1_batches(
                source,
                FakeLingTokenizer(tokenizer_files),
                cursor(epoch=0, row=7),
                deferred_manifest_path=manifest_path,
                provenance=expected_provenance,
                dummy_id=1,
            )
        )
