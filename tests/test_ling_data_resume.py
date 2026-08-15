#!/usr/bin/env python3

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

import ling_data
from ling_contract import Provenance, TrainingCursor
from ling_data import (
    DeferredLongRow,
    iter_phase1_batches,
    render_training_row,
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


def _all_deferred_rows(count: int) -> list[dict[str, object]]:
    return [
        one_turn_row(assistant=f"@total:{8_193 + index}")
        for index in range(count)
    ]


def test_epoch0_uses_n_journal_appends_and_one_eof_compaction(
    tmp_path: Path,
    tokenizer_files: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, _all_deferred_rows(8))
    expected_provenance = provenance()
    write_deferred_manifest_atomic(manifest_path, (), expected_provenance)
    append_calls = 0
    compact_calls = 0
    real_append = ling_data._append_deferred_journal
    real_compact = ling_data.write_deferred_manifest_atomic

    def counted_append(*args, **kwargs):
        nonlocal append_calls
        append_calls += 1
        return real_append(*args, **kwargs)

    def counted_compact(*args, **kwargs):
        nonlocal compact_calls
        compact_calls += 1
        return real_compact(*args, **kwargs)

    monkeypatch.setattr(ling_data, "_append_deferred_journal", counted_append)
    monkeypatch.setattr(ling_data, "write_deferred_manifest_atomic", counted_compact)

    assert list(
        iter_phase1_batches(
            source,
            FakeLingTokenizer(tokenizer_files),
            cursor(epoch=0, row=-1),
            deferred_manifest_path=manifest_path,
            provenance=expected_provenance,
            dummy_id=1,
        )
    ) == []

    assert append_calls == 8
    assert compact_calls == 1
    assert len(verify_deferred_manifest(manifest_path, expected_provenance).rows) == 8
    assert not manifest_path.with_name(manifest_path.name + ".journal").exists()


def test_epoch0_resume_replays_fsynced_journal_prefix_without_duplicate_appends(
    tmp_path: Path,
    tokenizer_files: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, _all_deferred_rows(5))
    expected_provenance = provenance()
    write_deferred_manifest_atomic(manifest_path, (), expected_provenance)
    real_append = ling_data._append_deferred_journal
    crash_append_calls = 0

    def crash_after_second_fsync(*args, **kwargs):
        nonlocal crash_append_calls
        crash_append_calls += 1
        digest = real_append(*args, **kwargs)
        if crash_append_calls == 2:
            raise RuntimeError("injected post-fsync crash")
        return digest

    monkeypatch.setattr(
        ling_data,
        "_append_deferred_journal",
        crash_after_second_fsync,
    )
    with pytest.raises(RuntimeError, match="post-fsync crash"):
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

    journal_path = manifest_path.with_name(manifest_path.name + ".journal")
    assert journal_path.is_file()
    resumed_appends = 0

    def counted_resume_append(*args, **kwargs):
        nonlocal resumed_appends
        resumed_appends += 1
        return real_append(*args, **kwargs)

    monkeypatch.setattr(
        ling_data,
        "_append_deferred_journal",
        counted_resume_append,
    )
    assert list(
        iter_phase1_batches(
            source,
            FakeLingTokenizer(tokenizer_files),
            cursor(epoch=0, row=-1),
            deferred_manifest_path=manifest_path,
            provenance=expected_provenance,
            dummy_id=1,
        )
    ) == []

    assert resumed_appends == 3
    assert len(verify_deferred_manifest(manifest_path, expected_provenance).rows) == 5
    assert not journal_path.exists()


def _write_journal(
    manifest_path: Path,
    rows: list[DeferredLongRow],
    expected_provenance: Provenance,
) -> Path:
    journal_path = manifest_path.with_name(manifest_path.name + ".journal")
    previous_digest = "0" * 64
    size = 0
    for sequence_number, row in enumerate(rows):
        previous_digest, size = ling_data._append_deferred_journal(
            journal_path,
            row,
            expected_provenance,
            sequence_number=sequence_number,
            previous_digest=previous_digest,
            expected_size=size,
        )
    return journal_path


def test_journal_stores_provenance_once_and_each_append_adds_only_one_row_record(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "deferred.json"
    payload = {"run": "fixture", "large_config": "x" * 16_384}
    expected_provenance = Provenance(
        payload=payload,
        digest=hashlib.sha256(
            json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode()
        ).hexdigest(),
    )
    journal_path = manifest_path.with_name(manifest_path.name + ".journal")

    first_digest, first_size = ling_data._append_deferred_journal(
        journal_path,
        deferred(0),
        expected_provenance,
        sequence_number=0,
        previous_digest="0" * 64,
        expected_size=0,
    )
    second_digest, second_size = ling_data._append_deferred_journal(
        journal_path,
        deferred(1, "1"),
        expected_provenance,
        sequence_number=1,
        previous_digest=first_digest,
        expected_size=first_size,
    )

    lines = journal_path.read_bytes().splitlines(keepends=True)
    assert len(lines) == 3
    header, first_row, second_row = (json.loads(line) for line in lines)
    assert set(header) == {"schema_version", "provenance", "digest"}
    assert header["provenance"] == {
        "payload": payload,
        "digest": expected_provenance.digest,
    }
    expected_row_keys = {
        "schema_version",
        "sequence_number",
        "previous_digest",
        "row",
        "digest",
    }
    assert set(first_row) == expected_row_keys
    assert set(second_row) == expected_row_keys
    assert first_row["previous_digest"] == header["digest"]
    assert second_row["previous_digest"] == first_digest
    assert second_size - first_size == len(lines[-1])
    assert second_size == sum(map(len, lines))
    assert second_digest == second_row["digest"]


@pytest.mark.parametrize(
    "damage",
    (
        "truncated",
        "digest",
        "duplicate",
        "out_of_order",
        "schema",
        "header_digest",
        "header_schema",
    ),
)
def test_epoch0_resume_rejects_corrupt_or_noncontinuous_journal(
    tmp_path: Path,
    tokenizer_files: Path,
    damage: str,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, _all_deferred_rows(2))
    expected_provenance = provenance()
    write_deferred_manifest_atomic(manifest_path, (), expected_provenance)
    journal_path = _write_journal(
        manifest_path,
        [deferred(0), deferred(1, "1")],
        expected_provenance,
    )
    lines = journal_path.read_bytes().splitlines(keepends=True)
    if damage == "truncated":
        journal_path.write_bytes(b"".join(lines)[:-1])
    elif damage == "duplicate":
        journal_path.write_bytes(b"".join((*lines, lines[0])))
    elif damage == "out_of_order":
        journal_path.write_bytes(b"".join(reversed(lines)))
    else:
        record_index = 0 if damage.startswith("header_") else -1
        record = json.loads(lines[record_index])
        if damage == "digest":
            record["digest"] = "f" * 64
        elif damage == "header_digest":
            record["digest"] = "f" * 64
        else:
            record["unknown"] = 1
        lines[record_index] = (
            json.dumps(record, separators=(",", ":"), sort_keys=True).encode() + b"\n"
        )
        journal_path.write_bytes(b"".join(lines))

    with pytest.raises(RuntimeError, match="journal"):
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


def test_epoch0_resume_rejects_journal_provenance_drift(
    tmp_path: Path,
    tokenizer_files: Path,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, _all_deferred_rows(1))
    expected_provenance = provenance()
    write_deferred_manifest_atomic(manifest_path, (), expected_provenance)
    _write_journal(manifest_path, [deferred(0)], provenance("drift"))

    with pytest.raises(RuntimeError, match="journal provenance mismatch"):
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


def test_epoch1_rejects_residual_journal_before_replay(
    tmp_path: Path,
    tokenizer_files: Path,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, _all_deferred_rows(1))
    expected_provenance = provenance()
    write_deferred_manifest_atomic(manifest_path, (), expected_provenance)
    _write_journal(manifest_path, [deferred(0)], expected_provenance)

    with pytest.raises(RuntimeError, match="epoch 1 refuses residual deferred journal"):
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


def test_epoch0_fresh_rejects_orphan_journal_without_manifest(
    tmp_path: Path,
    tokenizer_files: Path,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, _all_deferred_rows(1))
    expected_provenance = provenance()
    _write_journal(manifest_path, [deferred(0)], expected_provenance)

    with pytest.raises(FileExistsError, match="orphan deferred journal"):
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


def test_epoch0_resume_replays_journal_records_after_cursor_then_appends_suffix(
    tmp_path: Path,
    tokenizer_files: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    rows = [
        one_turn_row(assistant="short-0"),
        one_turn_row(assistant="@total:8193"),
        one_turn_row(assistant="short-2"),
        one_turn_row(assistant="@total:8194"),
        one_turn_row(assistant="@total:8195"),
    ]
    write_jsonl(source, rows)
    expected_provenance = provenance()
    tokenizer = FakeLingTokenizer(tokenizer_files)
    rendered = [
        render_training_row(tokenizer, row, physical_row=index)
        for index, row in enumerate(rows)
    ]
    journal_rows = [
        ling_data._deferred_row(rendered[index])
        for index in (1, 3)
    ]
    write_deferred_manifest_atomic(manifest_path, (), expected_provenance)
    _write_journal(manifest_path, journal_rows, expected_provenance)
    real_append = ling_data._append_deferred_journal
    append_calls = 0

    def counted_append(*args, **kwargs):
        nonlocal append_calls
        append_calls += 1
        return real_append(*args, **kwargs)

    monkeypatch.setattr(ling_data, "_append_deferred_journal", counted_append)
    batches = list(
        iter_phase1_batches(
            source,
            FakeLingTokenizer(tokenizer_files),
            cursor(epoch=0, row=1),
            deferred_manifest_path=manifest_path,
            provenance=expected_provenance,
            dummy_id=1,
        )
    )

    assert append_calls == 1
    assert len(batches) == 1
    assert [span.physical_row for span in batches[0].spans] == [2]
    manifest = verify_deferred_manifest(manifest_path, expected_provenance)
    assert [row.physical_row for row in manifest.rows] == [1, 3, 4]


def _leave_complete_compact_temporary_before_replace(
    *,
    source: Path,
    manifest_path: Path,
    tokenizer_files: Path,
    expected_provenance: Provenance,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    real_replace = ling_data.os.replace

    def crash_before_compact_replace(source_path, destination_path):
        if Path(source_path) == temporary and Path(destination_path) == manifest_path:
            raise OSError("injected crash before compact replace")
        return real_replace(source_path, destination_path)

    with monkeypatch.context() as crash:
        crash.setattr(ling_data.os, "replace", crash_before_compact_replace)
        with pytest.raises(RuntimeError, match="injected crash before compact replace"):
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
    assert temporary.is_file()
    return temporary


def test_epoch0_resume_finishes_complete_compact_tmp_then_removes_matching_journal(
    tmp_path: Path,
    tokenizer_files: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, _all_deferred_rows(2))
    expected_provenance = provenance()
    write_deferred_manifest_atomic(manifest_path, (), expected_provenance)
    temporary = _leave_complete_compact_temporary_before_replace(
        source=source,
        manifest_path=manifest_path,
        tokenizer_files=tokenizer_files,
        expected_provenance=expected_provenance,
        monkeypatch=monkeypatch,
    )
    journal_path = manifest_path.with_name(manifest_path.name + ".journal")
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["rows"] == []
    assert journal_path.is_file()

    assert list(
        iter_phase1_batches(
            source,
            FakeLingTokenizer(tokenizer_files),
            cursor(epoch=0, row=-1),
            deferred_manifest_path=manifest_path,
            provenance=expected_provenance,
            dummy_id=1,
        )
    ) == []

    assert not temporary.exists()
    assert not journal_path.exists()
    assert len(verify_deferred_manifest(manifest_path, expected_provenance).rows) == 2


def test_epoch0_resume_removes_matching_journal_after_compact_replace_crash(
    tmp_path: Path,
    tokenizer_files: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, _all_deferred_rows(2))
    expected_provenance = provenance()
    write_deferred_manifest_atomic(manifest_path, (), expected_provenance)
    journal_path = manifest_path.with_name(manifest_path.name + ".journal")
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    real_directory_fsync = ling_data._fsync_deferred_directory

    def crash_after_replace_before_directory_fsync(path: Path) -> None:
        if (
            Path(path) == manifest_path.parent
            and journal_path.is_file()
            and not temporary.exists()
            and json.loads(manifest_path.read_text(encoding="utf-8"))["rows"]
        ):
            raise RuntimeError("injected crash after compact replace")
        real_directory_fsync(path)

    with monkeypatch.context() as crash:
        crash.setattr(
            ling_data,
            "_fsync_deferred_directory",
            crash_after_replace_before_directory_fsync,
        )
        with pytest.raises(RuntimeError, match="injected crash after compact replace"):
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

    assert journal_path.is_file()
    assert len(verify_deferred_manifest(manifest_path, expected_provenance).rows) == 2

    assert list(
        iter_phase1_batches(
            source,
            FakeLingTokenizer(tokenizer_files),
            cursor(epoch=0, row=-1),
            deferred_manifest_path=manifest_path,
            provenance=expected_provenance,
            dummy_id=1,
        )
    ) == []

    assert not journal_path.exists()
    assert len(verify_deferred_manifest(manifest_path, expected_provenance).rows) == 2


def test_artifact_reconcile_finishes_valid_compact_temporary_without_opening_corpus(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "deferred.json"
    expected_provenance = provenance()
    rows = [deferred(0), deferred(3, "1")]
    write_deferred_manifest_atomic(manifest_path, (), expected_provenance)
    journal_path = _write_journal(manifest_path, rows, expected_provenance)
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    write_deferred_manifest_atomic(temporary, rows, expected_provenance)

    reconciled = ling_data.reconcile_phase1_deferred_artifacts(
        manifest_path,
        expected_provenance,
        cursor(epoch=0, row=3),
    )

    assert reconciled.rows == tuple(rows)
    assert verify_deferred_manifest(manifest_path, expected_provenance).rows == tuple(rows)
    assert not temporary.exists()
    assert not journal_path.exists()


def test_artifact_reconcile_removes_matching_journal_after_compact_replace(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "deferred.json"
    expected_provenance = provenance()
    rows = [deferred(0), deferred(3, "1")]
    write_deferred_manifest_atomic(manifest_path, (), expected_provenance)
    journal_path = _write_journal(manifest_path, rows, expected_provenance)
    write_deferred_manifest_atomic(manifest_path, rows, expected_provenance)

    reconciled = ling_data.reconcile_phase1_deferred_artifacts(
        manifest_path,
        expected_provenance,
        cursor(epoch=0, row=3),
    )

    assert reconciled.rows == tuple(rows)
    assert not journal_path.exists()


def test_artifact_reconcile_rejects_temporary_that_does_not_match_journal(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "deferred.json"
    expected_provenance = provenance()
    write_deferred_manifest_atomic(manifest_path, (), expected_provenance)
    _write_journal(manifest_path, [deferred(0)], expected_provenance)
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    write_deferred_manifest_atomic(temporary, [deferred(1, "1")], expected_provenance)

    with pytest.raises(RuntimeError, match="compact temporary does not match"):
        ling_data.reconcile_phase1_deferred_artifacts(
            manifest_path,
            expected_provenance,
            cursor(epoch=0, row=0),
        )


def test_artifact_reconcile_does_not_silently_initialize_a_missing_manifest(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "deferred.json"

    with pytest.raises(FileNotFoundError, match="deferred manifest"):
        ling_data.reconcile_phase1_deferred_artifacts(
            manifest_path,
            provenance(),
            cursor(epoch=0, row=-1),
        )

    assert not manifest_path.exists()


@pytest.mark.parametrize("damage", ("truncated", "mismatch"))
def test_epoch0_resume_rejects_unproven_compact_temporary_recovery(
    tmp_path: Path,
    tokenizer_files: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, _all_deferred_rows(2))
    expected_provenance = provenance()
    write_deferred_manifest_atomic(manifest_path, (), expected_provenance)
    temporary = _leave_complete_compact_temporary_before_replace(
        source=source,
        manifest_path=manifest_path,
        tokenizer_files=tokenizer_files,
        expected_provenance=expected_provenance,
        monkeypatch=monkeypatch,
    )
    if damage == "truncated":
        encoded = temporary.read_bytes()
        temporary.write_bytes(encoded[: len(encoded) // 2])
    else:
        journal_path = manifest_path.with_name(manifest_path.name + ".journal")
        journal = ling_data._load_deferred_journal(
            journal_path,
            expected_provenance,
        )
        assert journal is not None
        mismatched = dataclasses.replace(
            journal.rows[0],
            token_digest="f" * 64,
        )
        replacement = tmp_path / "mismatched.json"
        write_deferred_manifest_atomic(
            replacement,
            [mismatched, *journal.rows[1:]],
            expected_provenance,
        )
        replacement.replace(temporary)

    with pytest.raises(RuntimeError, match="compact temporary.*(invalid|does not match)"):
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


def test_epoch0_resume_rejects_compact_manifest_that_does_not_match_journal(
    tmp_path: Path,
    tokenizer_files: Path,
) -> None:
    source = tmp_path / "corpus.jsonl"
    manifest_path = tmp_path / "deferred.json"
    write_jsonl(source, _all_deferred_rows(1))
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
    _write_journal(manifest_path, [deferred(0)], expected_provenance)

    with pytest.raises(RuntimeError, match="compact manifest does not match deferred journal"):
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


@pytest.mark.parametrize(
    "operation",
    ("manifest_write", "manifest_read", "journal_write", "journal_read"),
)
def test_deferred_artifacts_reject_symlink_in_any_ancestor(
    tmp_path: Path,
    operation: str,
) -> None:
    real_root = tmp_path / "real"
    real_parent = real_root / "nested"
    real_parent.mkdir(parents=True)
    alias_root = tmp_path / "alias"
    alias_root.symlink_to(real_root, target_is_directory=True)
    real_manifest = real_parent / "deferred.json"
    alias_manifest = alias_root / "nested" / "deferred.json"
    expected_provenance = provenance()

    if operation == "manifest_read":
        write_deferred_manifest_atomic(real_manifest, (), expected_provenance)
    elif operation == "journal_read":
        _write_journal(real_manifest, [deferred(0)], expected_provenance)

    with pytest.raises(RuntimeError, match="unsafe deferred .* ancestor"):
        if operation == "manifest_write":
            write_deferred_manifest_atomic(
                alias_manifest,
                (),
                expected_provenance,
            )
        elif operation == "manifest_read":
            verify_deferred_manifest(alias_manifest, expected_provenance)
        elif operation == "journal_write":
            _write_journal(alias_manifest, [deferred(0)], expected_provenance)
        else:
            journal = ling_data._load_deferred_journal(
                alias_manifest.with_name(alias_manifest.name + ".journal"),
                expected_provenance,
            )
            assert journal is not None


@pytest.mark.parametrize(
    "operation",
    ("manifest_write", "manifest_read", "journal_write", "journal_read"),
)
def test_deferred_artifact_ancestor_lstat_errors_are_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    blocked_ancestor = tmp_path / "blocked"
    parent = blocked_ancestor / "nested"
    parent.mkdir(parents=True)
    manifest_path = parent / "deferred.json"
    expected_provenance = provenance()
    if operation == "manifest_read":
        write_deferred_manifest_atomic(manifest_path, (), expected_provenance)
    elif operation == "journal_read":
        _write_journal(manifest_path, [deferred(0)], expected_provenance)
    real_lstat = ling_data.os.lstat

    def denied_lstat(path, *args, **kwargs):
        if Path(path) == blocked_ancestor:
            raise PermissionError("injected ancestor denial")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(ling_data.os, "lstat", denied_lstat)
    with pytest.raises(RuntimeError, match="failed to inspect deferred .* ancestor"):
        if operation == "manifest_write":
            write_deferred_manifest_atomic(
                manifest_path,
                (),
                expected_provenance,
            )
        elif operation == "manifest_read":
            verify_deferred_manifest(manifest_path, expected_provenance)
        elif operation == "journal_write":
            _write_journal(manifest_path, [deferred(0)], expected_provenance)
        else:
            journal = ling_data._load_deferred_journal(
                manifest_path.with_name(manifest_path.name + ".journal"),
                expected_provenance,
            )
            assert journal is not None
