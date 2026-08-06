#!/usr/bin/env python3
"""Deterministic data and statistics policy for Project01 teacher PCA."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from build_project01_tokenizer import SOURCE_WEIGHTS, allocate_token_quotas


RAW_STAGE_TARGET = 3_000_000
REASONING_STAGE_TARGET = 500_000
STAGE_COUNT = 5
RAW_PCA_TARGET = RAW_STAGE_TARGET * STAGE_COUNT
REASONING_PCA_TARGET = REASONING_STAGE_TARGET * STAGE_COUNT
RAW_HELDOUT_TARGET = 65_536
REASONING_HELDOUT_TARGET = 65_536
MAX_DOCUMENT_TOKENS = 2_048
LOGICAL_BATCH_TOKENS = 4_096
CUDA_CHUNK_TOKENS = 512
# llama.cpp shares n_ctx across n_seq_max; 131072 / 64 leaves the required
# 2048 positions for every raw document sequence.
MAX_LOGICAL_SEQUENCES = 64
PCA_LAYERS = tuple(range(2, 31, 2))


@dataclasses.dataclass(frozen=True)
class RawSequence:
    student_ids: np.ndarray
    teacher_ids: np.ndarray
    eligible_mask: np.ndarray
    source: str = ""
    locator: str = ""


@dataclasses.dataclass(frozen=True)
class PackedBatch:
    student_ids: np.ndarray
    teacher_ids: np.ndarray
    positions: np.ndarray
    sequence_ids: np.ndarray
    eligible_mask: np.ndarray
    document_lengths: tuple[int, ...]
    document_sources: tuple[str, ...]
    document_locators: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class RawSelection:
    stages: tuple[tuple[PackedBatch, ...], ...]
    heldout: tuple[PackedBatch, ...]
    source_stage_counts: tuple[dict[str, int], ...]
    source_heldout_counts: dict[str, int]


@dataclasses.dataclass(frozen=True)
class SelectedReasoningRecord:
    shard: str
    record_index: int
    physical_row_index: int
    student_ids: np.ndarray
    eligible_mask: np.ndarray
    pre_mask_eligible_count: int
    selected_eligible_count: int


@dataclasses.dataclass(frozen=True)
class ReasoningSelection:
    provenance_sha256: str
    fit: tuple[SelectedReasoningRecord, ...]
    heldout: tuple[SelectedReasoningRecord, ...]
    fit_eligible_count: int
    fit_pre_mask_eligible_count: int
    heldout_eligible_count: int
    heldout_pre_mask_eligible_count: int


def allocate_stage_quotas(
    source_weights: Mapping[str, int] = SOURCE_WEIGHTS,
) -> dict[str, int]:
    """Allocate one exact 3M raw convergence increment by release weight."""

    return allocate_token_quotas(RAW_STAGE_TARGET, source_weights)


def _validate_tokenizer_mapping(
    student_ids: np.ndarray,
    teacher_ids: np.ndarray,
    student_tokenizer: Any,
    gemma_tokenizer: Any,
) -> None:
    for position, (student_id, teacher_id) in enumerate(zip(student_ids, teacher_ids)):
        student_piece = student_tokenizer.id_to_piece(int(student_id))
        teacher_piece = gemma_tokenizer.id_to_piece(int(teacher_id))
        if student_piece != teacher_piece:
            raise RuntimeError(
                "student/Gemma piece mapping mismatch at raw position "
                f"{position}: {student_piece!r} != {teacher_piece!r}"
            )


def build_raw_sequence(
    text: str,
    student_tokenizer: Any,
    gemma_tokenizer: Any,
    new_to_gemma: np.ndarray,
    special_student_ids: frozenset[int],
    *,
    source: str = "",
    locator: str = "",
) -> RawSequence | None:
    """Build one `[BOS] + text` sequence and permanently discard its long tail."""

    if not isinstance(text, str):
        raise TypeError("raw document text must be a string")
    if new_to_gemma.ndim != 1 or new_to_gemma.dtype.kind not in "iu":
        raise TypeError("new_to_gemma must be a one-dimensional integer array")
    if any(type(token_id) is not int for token_id in special_student_ids):
        raise TypeError("special_student_ids must contain only integers")

    encoded = student_tokenizer.encode(
        text,
        out_type=int,
        add_bos=False,
        add_eos=False,
    )
    if not isinstance(encoded, list) or any(type(token_id) is not int for token_id in encoded):
        raise RuntimeError("student tokenizer returned invalid raw token IDs")
    if not encoded:
        return None

    bos_id = int(student_tokenizer.bos_id())
    if bos_id < 0:
        raise RuntimeError("student tokenizer has no BOS token")
    retained = [bos_id, *encoded[: MAX_DOCUMENT_TOKENS - 1]]
    student_ids = np.ascontiguousarray(retained, dtype=np.int32)
    if np.any(student_ids < 0) or np.any(student_ids >= new_to_gemma.shape[0]):
        raise RuntimeError("raw sequence contains student ID outside new_to_gemma")
    teacher_ids = np.ascontiguousarray(new_to_gemma[student_ids], dtype=np.int32)
    _validate_tokenizer_mapping(
        student_ids,
        teacher_ids,
        student_tokenizer,
        gemma_tokenizer,
    )
    eligible_mask = np.ascontiguousarray(
        [int(token_id) not in special_student_ids for token_id in student_ids],
        dtype=np.bool_,
    )
    return RawSequence(
        student_ids=student_ids,
        teacher_ids=teacher_ids,
        eligible_mask=eligible_mask,
        source=source,
        locator=locator,
    )


def _publish_packed_batch(
    sequences: Sequence[RawSequence],
) -> PackedBatch:
    if not sequences:
        raise ValueError("cannot publish an empty packed batch")
    if len(sequences) > MAX_LOGICAL_SEQUENCES:
        raise ValueError(
            f"packed batch has {len(sequences)} sequences; maximum is {MAX_LOGICAL_SEQUENCES}"
        )
    document_lengths = tuple(int(sequence.student_ids.shape[0]) for sequence in sequences)
    student_ids = np.ascontiguousarray(
        np.concatenate([sequence.student_ids for sequence in sequences]), dtype=np.int32
    )
    teacher_ids = np.ascontiguousarray(
        np.concatenate([sequence.teacher_ids for sequence in sequences]), dtype=np.int32
    )
    eligible_mask = np.ascontiguousarray(
        np.concatenate([sequence.eligible_mask for sequence in sequences]), dtype=np.bool_
    )
    positions = np.ascontiguousarray(
        np.concatenate([np.arange(length, dtype=np.int32) for length in document_lengths]),
        dtype=np.int32,
    )
    sequence_ids = np.ascontiguousarray(
        np.concatenate(
            [np.full(length, sequence_id, dtype=np.int32) for sequence_id, length in enumerate(document_lengths)]
        ),
        dtype=np.int32,
    )
    return PackedBatch(
        student_ids=student_ids,
        teacher_ids=teacher_ids,
        positions=positions,
        sequence_ids=sequence_ids,
        eligible_mask=eligible_mask,
        document_lengths=document_lengths,
        document_sources=tuple(sequence.source for sequence in sequences),
        document_locators=tuple(sequence.locator for sequence in sequences),
    )


def pack_raw_sequences(
    sequences: Iterable[RawSequence],
    *,
    capacity: int = LOGICAL_BATCH_TOKENS,
) -> Iterator[PackedBatch]:
    """Pack independent documents and discard every prefix-excluded tail."""

    capacity = int(capacity)
    if capacity < 2 or capacity > LOGICAL_BATCH_TOKENS:
        raise ValueError(f"capacity must be in [2, {LOGICAL_BATCH_TOKENS}]")

    pending: list[RawSequence] = []
    used = 0
    for sequence in sequences:
        if not isinstance(sequence, RawSequence):
            raise TypeError("pack_raw_sequences accepts RawSequence values only")
        length = int(sequence.student_ids.shape[0])
        if length < 2 or length > MAX_DOCUMENT_TOKENS:
            raise ValueError("raw sequence length must be in [2, 2048]")
        if not (
            sequence.teacher_ids.shape == sequence.student_ids.shape
            and sequence.eligible_mask.shape == sequence.student_ids.shape
        ):
            raise ValueError("raw sequence arrays must have equal one-dimensional shapes")

        if len(pending) == MAX_LOGICAL_SEQUENCES:
            yield _publish_packed_batch(pending)
            pending = []
            used = 0
        remaining = capacity - used
        if remaining < 2:
            yield _publish_packed_batch(pending)
            pending = []
            used = 0
            remaining = capacity

        take = min(length, remaining)
        retained = RawSequence(
            student_ids=np.ascontiguousarray(sequence.student_ids[:take], dtype=np.int32),
            teacher_ids=np.ascontiguousarray(sequence.teacher_ids[:take], dtype=np.int32),
            eligible_mask=np.ascontiguousarray(sequence.eligible_mask[:take], dtype=np.bool_),
            source=sequence.source,
            locator=sequence.locator,
        )
        pending.append(retained)
        used += take
        if used == capacity:
            yield _publish_packed_batch(pending)
            pending = []
            used = 0

    if pending:
        yield _publish_packed_batch(pending)


def build_raw_stages(
    rows_factory: Any,
    student_tokenizer: Any,
    gemma_tokenizer: Any,
    new_to_gemma: np.ndarray,
    special_student_ids: frozenset[int],
    *,
    stage_quotas: Mapping[str, int],
    heldout_quotas: Mapping[str, int],
    stage_count: int = STAGE_COUNT,
    capacity: int = LOGICAL_BATCH_TOKENS,
) -> RawSelection:
    """Build exact source-weighted stages with deterministic per-source cursors."""

    if not callable(rows_factory):
        raise TypeError("rows_factory must be callable")
    if stage_count <= 0 or capacity < 2 or capacity > LOGICAL_BATCH_TOKENS:
        raise ValueError("invalid raw stage count or logical batch capacity")
    sources = tuple(sorted(stage_quotas))
    if (
        not sources
        or set(heldout_quotas) != set(sources)
        or any(type(value) is not int or value <= 0 for value in stage_quotas.values())
        or any(type(value) is not int or value <= 0 for value in heldout_quotas.values())
    ):
        raise ValueError("raw stage and held-out quotas must cover identical sources positively")

    next_ordinal = {source: 0 for source in sources}
    carry: dict[str, RawSequence | None] = {source: None for source in sources}

    def build_population(quotas: Mapping[str, int]) -> tuple[tuple[PackedBatch, ...], dict[str, int]]:
        remaining = dict(quotas)
        selected_counts = {source: 0 for source in sources}
        source_ordinals = {source: 0 for source in sources}
        batches: list[PackedBatch] = []
        pending: list[RawSequence] = []
        used = 0

        for raw_row in rows_factory():
            if not isinstance(raw_row, tuple) or len(raw_row) != 3:
                raise RuntimeError("raw row must be a (source, text, locator) tuple")
            source, text, locator = raw_row
            if source not in remaining or not isinstance(locator, str) or not locator:
                raise RuntimeError(f"unknown source or invalid locator in raw row: {raw_row!r}")
            ordinal = source_ordinals[source]
            source_ordinals[source] += 1
            if ordinal < next_ordinal[source] or remaining[source] == 0:
                continue
            if ordinal != next_ordinal[source]:
                raise RuntimeError(
                    f"raw source cursor gap for {source}: expected {next_ordinal[source]}, got {ordinal}"
                )

            carried = carry[source]
            if carried is not None:
                if carried.locator != locator:
                    raise RuntimeError(
                        f"raw carry locator drift for {source}: {carried.locator!r} != {locator!r}"
                    )
                sequence = carried
                carry[source] = None
            else:
                sequence = build_raw_sequence(
                    text,
                    student_tokenizer,
                    gemma_tokenizer,
                    new_to_gemma,
                    special_student_ids,
                    source=source,
                    locator=locator,
                )
            next_ordinal[source] = ordinal + 1
            if sequence is None:
                continue

            if len(pending) == MAX_LOGICAL_SEQUENCES:
                batches.append(_publish_packed_batch(pending))
                pending = []
                used = 0
            batch_remaining = capacity - used
            if batch_remaining < 2:
                batches.append(_publish_packed_batch(pending))
                pending = []
                used = 0
                batch_remaining = capacity
            take = min(int(sequence.student_ids.shape[0]), batch_remaining)
            student_ids = np.ascontiguousarray(sequence.student_ids[:take], dtype=np.int32)
            teacher_ids = np.ascontiguousarray(sequence.teacher_ids[:take], dtype=np.int32)
            available_mask = np.ascontiguousarray(sequence.eligible_mask[:take], dtype=np.bool_)
            available_positions = np.flatnonzero(available_mask)
            selected_count = min(remaining[source], int(available_positions.size))
            selected_mask = np.zeros(available_mask.shape, dtype=np.bool_)
            selected_mask[available_positions[:selected_count]] = True
            remaining[source] -= selected_count
            selected_counts[source] += selected_count
            pending.append(
                RawSequence(
                    student_ids=student_ids,
                    teacher_ids=teacher_ids,
                    eligible_mask=np.ascontiguousarray(selected_mask, dtype=np.bool_),
                    source=source,
                    locator=locator,
                )
            )
            used += take

            if remaining[source] == 0 and selected_count < available_positions.size:
                remainder_mask = np.zeros(available_mask.shape, dtype=np.bool_)
                remainder_mask[available_positions[selected_count:]] = True
                carry[source] = RawSequence(
                    student_ids=student_ids,
                    teacher_ids=teacher_ids,
                    eligible_mask=np.ascontiguousarray(remainder_mask, dtype=np.bool_),
                    source=source,
                    locator=locator,
                )
                next_ordinal[source] = ordinal

            if used == capacity:
                batches.append(_publish_packed_batch(pending))
                pending = []
                used = 0
            if not any(remaining.values()):
                break

        if any(remaining.values()):
            raise RuntimeError(f"raw corpus exhausted before exact quotas: remaining={remaining}")
        if pending:
            batches.append(_publish_packed_batch(pending))
        if selected_counts != dict(quotas):
            raise RuntimeError(
                f"raw population count mismatch: expected={dict(quotas)}, observed={selected_counts}"
            )
        return tuple(batches), selected_counts

    stages: list[tuple[PackedBatch, ...]] = []
    stage_counts: list[dict[str, int]] = []
    for _ in range(stage_count):
        batches, counts = build_population(stage_quotas)
        stages.append(batches)
        stage_counts.append(counts)
    heldout, heldout_counts = build_population(heldout_quotas)
    return RawSelection(
        stages=tuple(stages),
        heldout=heldout,
        source_stage_counts=tuple(stage_counts),
        source_heldout_counts=heldout_counts,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclasses.dataclass(frozen=True)
class _ReasoningCandidate:
    shard: str
    record_index: int
    record: dict[str, Any]


def _load_reasoning_candidates(
    manifest: dict[str, Any],
    trajectory_dir: Path,
) -> list[list[_ReasoningCandidate]]:
    published = manifest.get("published_shards")
    if not isinstance(published, list) or not published:
        raise RuntimeError("reasoning manifest has no published shards")
    ordered_shards: list[list[_ReasoningCandidate]] = []
    provenance_sha256 = manifest["provenance_sha256"]
    for shard_metadata in published:
        if not isinstance(shard_metadata, dict):
            raise RuntimeError("reasoning shard metadata must be an object")
        filename = shard_metadata.get("filename")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise RuntimeError(f"invalid reasoning shard filename: {filename!r}")
        shard_path = trajectory_dir / filename
        if not shard_path.is_file():
            raise FileNotFoundError(f"reasoning shard is missing: {shard_path}")
        actual_sha256 = _sha256_file(shard_path)
        if actual_sha256 != shard_metadata.get("sha256"):
            raise RuntimeError(
                f"reasoning shard SHA-256 mismatch for {filename}: "
                f"expected {shard_metadata.get('sha256')}, got {actual_sha256}"
            )
        if shard_path.stat().st_size != shard_metadata.get("size_bytes"):
            raise RuntimeError(f"reasoning shard size mismatch for {filename}")

        candidates: list[_ReasoningCandidate] = []
        with shard_path.open("r", encoding="utf-8") as source:
            for record_index, line in enumerate(source):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise RuntimeError(
                        f"invalid reasoning JSON at {filename}:{record_index + 1}"
                    ) from error
                if not isinstance(record, dict):
                    raise RuntimeError(f"reasoning record must be an object: {filename}:{record_index}")
                candidates.append(
                    _ReasoningCandidate(
                        shard=filename,
                        record_index=record_index,
                        record=record,
                    )
                )
        if len(candidates) != shard_metadata.get("record_count"):
            raise RuntimeError(f"reasoning shard record-count mismatch for {filename}")
        candidates.sort(
            key=lambda candidate: int.from_bytes(
                hashlib.sha256(
                    f"{provenance_sha256}:{filename}:{candidate.record_index}".encode("ascii")
                ).digest(),
                "big",
            )
        )
        ordered_shards.append(candidates)
    return ordered_shards


def _round_robin_candidates(
    ordered_shards: Sequence[Sequence[_ReasoningCandidate]],
) -> Iterator[_ReasoningCandidate]:
    round_index = 0
    while True:
        emitted = False
        for shard in ordered_shards:
            if round_index < len(shard):
                emitted = True
                yield shard[round_index]
        if not emitted:
            return
        round_index += 1


def _select_reasoning_candidate(
    candidate: _ReasoningCandidate,
    special_student_ids: frozenset[int],
    remaining: int,
) -> SelectedReasoningRecord:
    student_replay_ids = candidate.record.get("student_replay_ids")
    if not isinstance(student_replay_ids, list) or not student_replay_ids or any(
        type(token_id) is not int for token_id in student_replay_ids
    ):
        raise RuntimeError(
            f"invalid student_replay_ids in {candidate.shard}:{candidate.record_index}"
        )
    student_ids = np.ascontiguousarray(student_replay_ids, dtype=np.int32)
    full_mask = np.ascontiguousarray(
        [token_id not in special_student_ids for token_id in student_replay_ids],
        dtype=np.bool_,
    )
    pre_mask_count = int(full_mask.sum(dtype=np.int64))
    if candidate.record.get("eligible_count") != pre_mask_count:
        raise RuntimeError(
            "reasoning eligible_count mismatch at "
            f"{candidate.shard}:{candidate.record_index}: "
            f"stored={candidate.record.get('eligible_count')}, actual={pre_mask_count}"
        )
    if pre_mask_count <= 0:
        raise RuntimeError(
            f"reasoning record has no eligible positions: {candidate.shard}:{candidate.record_index}"
        )
    selected_count = min(remaining, pre_mask_count)
    selected_mask = full_mask.copy()
    if selected_count < pre_mask_count:
        eligible_positions = np.flatnonzero(selected_mask)
        selected_mask[eligible_positions[selected_count:]] = False
    physical_row_index = candidate.record.get("physical_row_index")
    if type(physical_row_index) is not int or physical_row_index < 0:
        raise RuntimeError(
            f"invalid physical_row_index in {candidate.shard}:{candidate.record_index}"
        )
    return SelectedReasoningRecord(
        shard=candidate.shard,
        record_index=candidate.record_index,
        physical_row_index=physical_row_index,
        student_ids=student_ids,
        eligible_mask=np.ascontiguousarray(selected_mask, dtype=np.bool_),
        pre_mask_eligible_count=pre_mask_count,
        selected_eligible_count=selected_count,
    )


def select_reasoning_records(
    manifest_path: Path,
    trajectory_dir: Path,
    special_student_ids: frozenset[int],
    *,
    fit_target: int = REASONING_PCA_TARGET,
    heldout_target: int = REASONING_HELDOUT_TARGET,
    enforce_live_contract: bool = True,
) -> ReasoningSelection:
    """Select disjoint fit/held-out trajectory records with no runtime RNG."""

    manifest_path = Path(manifest_path)
    trajectory_dir = Path(trajectory_dir)
    fit_target = int(fit_target)
    heldout_target = int(heldout_target)
    if fit_target <= 0 or heldout_target <= 0:
        raise ValueError("reasoning fit and held-out targets must be positive")
    if any(type(token_id) is not int for token_id in special_student_ids):
        raise TypeError("special_student_ids must contain only integers")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"reasoning manifest is missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"invalid reasoning manifest JSON: {manifest_path}") from error
    if not isinstance(manifest, dict) or manifest.get("status") != "complete":
        raise RuntimeError("reasoning manifest must have complete status")
    provenance_sha256 = manifest.get("provenance_sha256")
    if not isinstance(provenance_sha256, str) or len(provenance_sha256) != 64:
        raise RuntimeError("reasoning manifest has invalid provenance_sha256")

    ordered_shards = _load_reasoning_candidates(manifest, trajectory_dir)
    candidate_stream = iter(_round_robin_candidates(ordered_shards))
    populations: list[tuple[SelectedReasoningRecord, ...]] = []
    pre_mask_totals: list[int] = []
    for target in (fit_target, heldout_target):
        selected: list[SelectedReasoningRecord] = []
        accepted = 0
        pre_mask = 0
        while accepted < target:
            try:
                candidate = next(candidate_stream)
            except StopIteration as error:
                raise RuntimeError(
                    f"reasoning reservoir exhausted at {accepted:,} of {target:,} positions"
                ) from error
            record = _select_reasoning_candidate(
                candidate,
                special_student_ids,
                target - accepted,
            )
            selected.append(record)
            accepted += record.selected_eligible_count
            pre_mask += record.pre_mask_eligible_count
        if accepted != target:
            raise RuntimeError(f"reasoning selection failed exact target: {accepted} != {target}")
        populations.append(tuple(selected))
        pre_mask_totals.append(pre_mask)

    fit, heldout = populations
    selection = ReasoningSelection(
        provenance_sha256=provenance_sha256,
        fit=fit,
        heldout=heldout,
        fit_eligible_count=fit_target,
        fit_pre_mask_eligible_count=pre_mask_totals[0],
        heldout_eligible_count=heldout_target,
        heldout_pre_mask_eligible_count=pre_mask_totals[1],
    )
    if enforce_live_contract:
        observed = (
            len(selection.fit),
            selection.fit_pre_mask_eligible_count,
            len({record.shard for record in selection.fit}),
            len(selection.heldout),
            selection.heldout_pre_mask_eligible_count,
        )
        expected = (1_100, 2_501_619, 165, 29, 71_415)
        if observed != expected:
            raise RuntimeError(
                f"reasoning selection live contract mismatch: expected={expected}, observed={observed}"
            )
    return selection


def split_reasoning_fit_stages(
    selection: ReasoningSelection,
    *,
    stage_target: int = REASONING_STAGE_TARGET,
    stage_count: int = STAGE_COUNT,
) -> tuple[tuple[SelectedReasoningRecord, ...], ...]:
    """Partition the selected eligible positions while retaining full trajectory context."""

    if not isinstance(selection, ReasoningSelection):
        raise TypeError("selection must be a ReasoningSelection")
    stage_target = int(stage_target)
    stage_count = int(stage_count)
    if stage_target <= 0 or stage_count <= 0:
        raise ValueError("reasoning stage target and count must be positive")
    required = stage_target * stage_count
    if selection.fit_eligible_count < required:
        raise RuntimeError(
            f"reasoning fit selection has {selection.fit_eligible_count} positions, needs {required}"
        )

    record_index = 0
    consumed_by_record = 0
    stages: list[tuple[SelectedReasoningRecord, ...]] = []
    for _ in range(stage_count):
        remaining = stage_target
        stage: list[SelectedReasoningRecord] = []
        while remaining:
            if record_index >= len(selection.fit):
                raise RuntimeError("reasoning fit records exhausted while splitting stages")
            record = selection.fit[record_index]
            eligible_positions = np.flatnonzero(record.eligible_mask)
            available = eligible_positions[consumed_by_record:]
            if not available.size:
                record_index += 1
                consumed_by_record = 0
                continue
            take = min(remaining, int(available.size))
            stage_mask = np.zeros(record.eligible_mask.shape, dtype=np.bool_)
            stage_mask[available[:take]] = True
            stage.append(
                dataclasses.replace(
                    record,
                    eligible_mask=np.ascontiguousarray(stage_mask, dtype=np.bool_),
                    selected_eligible_count=take,
                )
            )
            remaining -= take
            consumed_by_record += take
            if consumed_by_record == eligible_positions.size:
                record_index += 1
                consumed_by_record = 0
        stages.append(tuple(stage))
    return tuple(stages)
