#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import pytest

import ling_targets as materialization
from ling_contract import Provenance
from ling_targets import (
    OrderedTargetWriter,
    iter_prefetched_targets,
    shard_filename,
    verify_target_manifest,
)
from tests.test_ling_targets import fixture_record


def provenance(label: str = "fixture") -> Provenance:
    payload = {"run": label, "schema": 1}
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    return Provenance(payload=payload, digest=hashlib.sha256(encoded).hexdigest())


def completed_manifest(tmp_path: Path, count: int = 2):
    expected = provenance()
    writer = OrderedTargetWriter(tmp_path, expected, max_pending=2)
    for sequence in range(count):
        writer.publish(
            fixture_record(
                sequence_number=sequence,
                source_row=17 + sequence * 6,
                provenance=expected,
            )
        )
    return expected, writer.complete()


def test_stale_temporary_is_fatal_for_writer_and_verifier(tmp_path: Path) -> None:
    expected = provenance()
    stale = tmp_path / "trajectory-00000000-row-000000000017.parquet.tmp"
    stale.write_bytes(b"partial")

    with pytest.raises(FileExistsError, match="temporary"):
        OrderedTargetWriter(tmp_path, expected)
    manifest = tmp_path / "targets.json"
    manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="temporary"):
        verify_target_manifest(manifest, expected)


def test_manifest_and_output_directory_symlinks_are_rejected(tmp_path: Path) -> None:
    real = tmp_path / "real"
    expected, manifest = completed_manifest(real, count=1)
    manifest_link = tmp_path / "linked-targets.json"
    manifest_link.symlink_to(manifest.manifest_path)
    with pytest.raises(RuntimeError, match="symlink|unsafe"):
        verify_target_manifest(manifest_link, expected)

    directory_link = tmp_path / "linked-directory"
    directory_link.symlink_to(real, target_is_directory=True)
    with pytest.raises(RuntimeError, match="symlink|unsafe"):
        OrderedTargetWriter(directory_link, expected)


def test_any_parquet_symlink_and_any_symlink_ancestor_are_rejected(
    tmp_path: Path,
) -> None:
    real = tmp_path / "real"
    nested = real / "nested"
    expected, manifest = completed_manifest(nested, count=1)
    rogue = nested / "trajectory-99999999-row-999999999999.parquet"
    rogue.symlink_to(nested / manifest.shards[0].filename)
    with pytest.raises(RuntimeError, match="symlink|unsafe"):
        verify_target_manifest(manifest.manifest_path, expected)
    rogue.unlink()

    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    through_ancestor = linked / "nested" / manifest.manifest_path.name
    with pytest.raises(RuntimeError, match="symlink|unsafe"):
        verify_target_manifest(through_ancestor, expected)
    with pytest.raises(RuntimeError, match="symlink|unsafe"):
        OrderedTargetWriter(linked / "new-output", expected)


def test_missing_unlisted_and_corrupt_shards_all_fail_preflight(tmp_path: Path) -> None:
    expected, manifest = completed_manifest(tmp_path)
    first_path = tmp_path / manifest.shards[0].filename
    first_payload = first_path.read_bytes()

    first_path.unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        verify_target_manifest(manifest.manifest_path, expected)
    first_path.write_bytes(first_payload)

    unlisted = tmp_path / "trajectory-99999999-row-999999999999.parquet"
    unlisted.write_bytes(first_payload)
    with pytest.raises(RuntimeError, match="unlisted"):
        verify_target_manifest(manifest.manifest_path, expected)
    unlisted.unlink()

    corrupted = bytearray(first_payload)
    corrupted[len(corrupted) // 2] ^= 1
    first_path.write_bytes(corrupted)
    with pytest.raises(RuntimeError, match="SHA-256"):
        verify_target_manifest(manifest.manifest_path, expected)


def test_provenance_and_manifest_reordering_drift_fail_loudly(tmp_path: Path) -> None:
    expected, manifest = completed_manifest(tmp_path)
    with pytest.raises(RuntimeError, match="provenance"):
        verify_target_manifest(manifest.manifest_path, provenance("wrong"))

    payload = json.loads(manifest.manifest_path.read_text(encoding="utf-8"))
    payload["shards"] = list(reversed(payload["shards"]))
    body = {key: value for key, value in payload.items() if key != "digest"}
    payload["digest"] = hashlib.sha256(
        json.dumps(body, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    manifest.manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="continuous sequence|source rows"):
        verify_target_manifest(manifest.manifest_path, expected)


def test_destination_collision_poisoning_is_loud_and_persistent(tmp_path: Path) -> None:
    expected = provenance()
    writer = OrderedTargetWriter(tmp_path, expected)
    record = fixture_record(provenance=expected)
    (tmp_path / shard_filename(record)).write_bytes(b"collision")

    with pytest.raises(FileExistsError, match="collision|overwrite"):
        writer.publish(record)
    with pytest.raises(RuntimeError, match="writer failed"):
        writer.publish(
            fixture_record(sequence_number=1, source_row=23, provenance=expected)
        )


def test_crash_after_shard_rename_before_manifest_replace_is_detected_as_unlisted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = provenance()
    writer = OrderedTargetWriter(tmp_path, expected)
    original = materialization._write_manifest_atomic

    def crash(path, *, status, provenance, shards):  # type: ignore[no-untyped-def]
        if shards:
            raise OSError("simulated manifest crash")
        return original(path, status=status, provenance=provenance, shards=shards)

    monkeypatch.setattr(materialization, "_write_manifest_atomic", crash)
    with pytest.raises(RuntimeError, match="simulated manifest crash"):
        writer.publish(fixture_record(provenance=expected))
    assert any(tmp_path.glob("*.parquet"))
    with pytest.raises(RuntimeError, match="unlisted"):
        verify_target_manifest(writer.manifest_path, expected)


def test_prefetch_surfaces_completed_later_failure_without_waiting_for_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected, manifest = completed_manifest(tmp_path)
    release_first = threading.Event()
    original = materialization._read_published_shard

    def controlled(path, expected):  # type: ignore[no-untyped-def]
        if expected.sequence_number == 0:
            release_first.wait(timeout=2)
            return original(path, expected)
        raise RuntimeError("later shard failed")

    monkeypatch.setattr(materialization, "_read_published_shard", controlled)
    iterator = iter_prefetched_targets(manifest, bound=2)
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="later shard failed"):
            next(iterator)
        assert time.monotonic() - started < 1.0
    finally:
        release_first.set()
        iterator.close()


def test_prefetch_never_waits_on_an_already_completed_out_of_order_future(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected, manifest = completed_manifest(tmp_path)
    release_first = threading.Event()
    later_finished = threading.Event()
    original_read = materialization._read_published_shard
    original_wait = materialization.concurrent.futures.wait
    completed_later = None

    def controlled(path, expected):  # type: ignore[no-untyped-def]
        if expected.sequence_number == 0:
            assert release_first.wait(timeout=2)
        record = original_read(path, expected)
        if expected.sequence_number == 1:
            later_finished.set()
        return record

    def guarded_wait(futures, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal completed_later
        submitted = tuple(futures)
        if completed_later is not None:
            assert completed_later not in submitted
            release_first.set()
        elif later_finished.is_set():
            for future in submitted:
                if future.done() and future.exception() is None:
                    assert future.result().sequence_number != 1
            release_first.set()
        completed, remaining = original_wait(submitted, **kwargs)
        for future in completed:
            if future.exception() is None and future.result().sequence_number == 1:
                completed_later = future
        return completed, remaining

    monkeypatch.setattr(materialization, "_read_published_shard", controlled)
    monkeypatch.setattr(materialization.concurrent.futures, "wait", guarded_wait)
    iterator = iter_prefetched_targets(manifest, bound=2)
    try:
        loaded = list(iterator)
    finally:
        release_first.set()
        iterator.close()
    assert [record.sequence_number for record in loaded] == [0, 1]
