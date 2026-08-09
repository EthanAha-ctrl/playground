#!/usr/bin/env python3
"""Deterministic varlen training data for the Project 01 student."""

from __future__ import annotations

import dataclasses
import concurrent.futures
import hashlib
import json
from collections import deque
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from build_project01_tokenizer import (
    CORPUS_ROOT,
    SOURCE_WEIGHTS,
    allocate_token_quotas,
    striped_row_group_order,
)
from project01_student_model import VarlenAttentionMetadata


RAW_MAX_SEQUENCE_TOKENS = 2_048
PHYSICAL_BATCH_TOKENS = 131_072
RAW_MAX_SEQUENCES = 64
SHORT_SEQUENCE_TOKENS = 8_192
STATIC_SEQUENCE_SLOTS = 64
STATIC_BUCKET_TOKENS = (8_192, 16_384, 32_768, 65_536, 131_072)


def _validate_mapping(new_to_gemma: np.ndarray) -> np.ndarray:
    mapping = np.asarray(new_to_gemma)
    if mapping.ndim != 1 or not np.issubdtype(mapping.dtype, np.integer):
        raise TypeError("new_to_gemma must be a one-dimensional integer array")
    if mapping.size != 8_000:
        raise ValueError(f"new_to_gemma must contain 8,000 entries, got {mapping.size}")
    if np.any(mapping < 0):
        raise ValueError("new_to_gemma contains a negative teacher token id")
    return mapping.astype(np.int64, copy=False)


def _budget_mask(
    eligible_mask: Sequence[bool],
    base_valid_mask: Sequence[bool],
    remaining_eligible_budget: int,
) -> tuple[tuple[bool, ...], int]:
    if remaining_eligible_budget < 0:
        raise ValueError("remaining eligible budget must be nonnegative")
    if len(eligible_mask) != len(base_valid_mask):
        raise ValueError("eligible and valid masks have different lengths")
    available = sum(
        bool(eligible) and bool(valid)
        for eligible, valid in zip(eligible_mask, base_valid_mask)
    )
    take = min(available, remaining_eligible_budget)
    if take == available:
        return tuple(bool(value) for value in base_valid_mask), take
    if take == 0:
        return (False,) * len(base_valid_mask), 0

    seen = 0
    cutoff = -1
    for position, (eligible, valid) in enumerate(zip(eligible_mask, base_valid_mask)):
        if eligible and valid:
            seen += 1
            if seen == take:
                cutoff = position
                break
    if cutoff < 0:
        raise RuntimeError("failed to locate the exact eligible-token cutoff")
    return tuple(bool(base_valid_mask[i]) and i <= cutoff for i in range(len(base_valid_mask))), take


@dataclasses.dataclass(frozen=True)
class LogicalSequence:
    student_ids: tuple[int, ...]
    teacher_ids: tuple[int, ...]
    eligible_mask: tuple[bool, ...]
    valid_loss_mask: tuple[bool, ...]
    source: str | None = None
    physical_row: int | None = None
    is_dummy: bool = False

    def __post_init__(self) -> None:
        length = len(self.student_ids)
        if length == 0:
            raise ValueError("logical sequence must not be empty")
        if not (
            len(self.teacher_ids)
            == len(self.eligible_mask)
            == len(self.valid_loss_mask)
            == length
        ):
            raise ValueError("logical sequence fields have different lengths")
        if length > PHYSICAL_BATCH_TOKENS:
            raise ValueError(
                f"logical sequence has {length} tokens, exceeding {PHYSICAL_BATCH_TOKENS}"
            )
        if self.is_dummy and (any(self.eligible_mask) or any(self.valid_loss_mask)):
            raise ValueError("dummy logical sequence must have false eligible and valid masks")
        if any(eligible and not valid for eligible, valid in zip(self.eligible_mask, self.valid_loss_mask)):
            # A source-level exact quota may mask an eligible tail, so it must be a suffix.
            first_masked = next(
                i
                for i, (eligible, valid) in enumerate(zip(self.eligible_mask, self.valid_loss_mask))
                if eligible and not valid
            )
            if any(self.valid_loss_mask[first_masked:]):
                raise ValueError("valid loss mask resumes after an eligible quota cutoff")

    @property
    def positions(self) -> np.ndarray:
        return np.arange(len(self.student_ids), dtype=np.int64)

    @property
    def eligible_count(self) -> int:
        return sum(
            eligible and valid
            for eligible, valid in zip(self.eligible_mask, self.valid_loss_mask)
        )

    @classmethod
    def from_student_ids(
        cls,
        student_ids: Sequence[int],
        new_to_gemma: np.ndarray,
        *,
        special_student_ids: frozenset[int],
        source: str | None = None,
        physical_row: int | None = None,
        valid_loss_mask: Sequence[bool] | None = None,
    ) -> "LogicalSequence":
        mapping = np.asarray(new_to_gemma)
        if mapping.ndim != 1 or not np.issubdtype(mapping.dtype, np.integer):
            raise TypeError("new_to_gemma must be a one-dimensional integer array")
        ids = tuple(int(token_id) for token_id in student_ids)
        if not ids or min(ids) < 0 or max(ids) >= mapping.size:
            raise ValueError("student token id is outside new_to_gemma")
        special = frozenset(int(token_id) for token_id in special_student_ids)
        eligible = tuple(token_id not in special for token_id in ids)
        valid = (True,) * len(ids) if valid_loss_mask is None else tuple(valid_loss_mask)
        return cls(
            student_ids=ids,
            teacher_ids=tuple(int(mapping[token_id]) for token_id in ids),
            eligible_mask=eligible,
            valid_loss_mask=valid,
            source=source,
            physical_row=physical_row,
        )


@dataclasses.dataclass(frozen=True)
class StudentPhysicalBatch:
    student_ids: torch.Tensor
    teacher_ids: torch.Tensor
    positions: torch.Tensor
    sequence_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    valid_loss_mask: torch.Tensor
    eligible_mask: torch.Tensor
    max_seqlen: int
    eligible_positions: int
    phase: str
    physical_rows: tuple[int, ...]

    @property
    def attention_metadata(self) -> VarlenAttentionMetadata:
        return VarlenAttentionMetadata(
            cu_seqlens=self.cu_seqlens,
            positions=self.positions,
            max_seqlen=self.max_seqlen,
        )

    @property
    def valid_positions(self) -> int:
        return int(self.valid_loss_mask.sum().item())

    def to(self, device: torch.device | str) -> "StudentPhysicalBatch":
        target = torch.device(device)
        return dataclasses.replace(
            self,
            student_ids=self.student_ids.to(target),
            teacher_ids=self.teacher_ids.to(target),
            positions=self.positions.to(target),
            sequence_ids=self.sequence_ids.to(target),
            cu_seqlens=self.cu_seqlens.to(target),
            valid_loss_mask=self.valid_loss_mask.to(target),
            eligible_mask=self.eligible_mask.to(target),
        )


@dataclasses.dataclass(frozen=True)
class ReasoningRouting:
    short: tuple[LogicalSequence, ...]
    deferred: tuple[LogicalSequence, ...]
    accepted_eligible_positions: int


def apply_sequence_budget(
    sequence: LogicalSequence,
    *,
    remaining_eligible_budget: int,
) -> tuple[LogicalSequence, int]:
    local_valid, taken = _budget_mask(
        sequence.eligible_mask,
        sequence.valid_loss_mask,
        remaining_eligible_budget,
    )
    return dataclasses.replace(sequence, valid_loss_mask=local_valid), taken


def route_reasoning_sequences(
    sequences: Sequence[LogicalSequence],
    *,
    remaining_eligible_budget: int,
) -> ReasoningRouting:
    """Apply the exact budget, then route complete trajectories by literal token length."""
    if remaining_eligible_budget <= 0:
        raise ValueError("remaining reasoning budget must be positive")
    short: list[LogicalSequence] = []
    deferred: list[LogicalSequence] = []
    remaining = int(remaining_eligible_budget)
    accepted = 0
    last_physical_row = -1
    for sequence in sequences:
        physical_row = sequence.physical_row
        if not isinstance(physical_row, int) or physical_row <= last_physical_row:
            raise ValueError("reasoning physical rows must be present and strictly increasing")
        routed, taken = apply_sequence_budget(
            sequence,
            remaining_eligible_budget=remaining,
        )
        if taken == 0:
            break
        if len(routed.student_ids) <= SHORT_SEQUENCE_TOKENS:
            short.append(routed)
        else:
            deferred.append(routed)
        accepted += taken
        remaining -= taken
        last_physical_row = physical_row
        if remaining == 0:
            break
    return ReasoningRouting(
        short=tuple(short),
        deferred=tuple(deferred),
        accepted_eligible_positions=accepted,
    )


def select_static_bucket(token_count: int) -> int:
    if token_count <= 0:
        raise ValueError("static bucket token count must be positive")
    for bucket_tokens in STATIC_BUCKET_TOKENS:
        if token_count <= bucket_tokens:
            return bucket_tokens
    raise ValueError(
        f"no static bucket can hold {token_count} tokens; maximum is {STATIC_BUCKET_TOKENS[-1]}"
    )


def pack_static_student_bucket(
    sequences: Sequence[LogicalSequence],
    *,
    phase: str,
    remaining_eligible_budget: int,
    dummy_student_id: int,
    dummy_teacher_id: int,
) -> StudentPhysicalBatch:
    """Pack real sequences plus isolated padding into one fixed token/slot bucket."""
    if not sequences:
        raise ValueError("cannot pack an empty static bucket")
    if len(sequences) > STATIC_SEQUENCE_SLOTS:
        raise ValueError(f"static bucket has more than {STATIC_SEQUENCE_SLOTS} real sequences")
    total_real_tokens = sum(len(sequence.student_ids) for sequence in sequences)
    bucket_tokens = select_static_bucket(total_real_tokens)
    padding_tokens = bucket_tokens - total_real_tokens
    dummy_slots = STATIC_SEQUENCE_SLOTS - len(sequences)
    if padding_tokens and dummy_slots == 0:
        raise ValueError("under-filled static bucket has no isolated padding slot")

    dummy_sequences: list[LogicalSequence] = []
    zero_length_slots = dummy_slots
    if padding_tokens:
        base_length, longer_slots = divmod(padding_tokens, dummy_slots)
        for slot in range(dummy_slots):
            length = base_length + int(slot < longer_slots)
            if length == 0:
                continue
            dummy_sequences.append(
                LogicalSequence(
                    student_ids=(int(dummy_student_id),) * length,
                    teacher_ids=(int(dummy_teacher_id),) * length,
                    eligible_mask=(False,) * length,
                    valid_loss_mask=(False,) * length,
                    is_dummy=True,
                )
            )
        zero_length_slots -= len(dummy_sequences)

    packed = pack_student_batch(
        [*sequences, *dummy_sequences],
        phase=phase,
        max_tokens=bucket_tokens,
        remaining_eligible_budget=remaining_eligible_budget,
    )
    if packed.student_ids.numel() != bucket_tokens:
        raise RuntimeError("static bucket packer did not fill the selected token shape")
    if zero_length_slots:
        packed = dataclasses.replace(
            packed,
            cu_seqlens=torch.cat(
                [
                    packed.cu_seqlens,
                    torch.full((zero_length_slots,), bucket_tokens, dtype=torch.int32),
                ]
            ),
            physical_rows=packed.physical_rows + (-1,) * zero_length_slots,
        )
    if packed.cu_seqlens.numel() != STATIC_SEQUENCE_SLOTS + 1:
        raise RuntimeError("static bucket packer did not produce exactly 64 sequence slots")
    return packed

def build_raw_training_sequence(
    text: str,
    tokenizer: Any,
    new_to_gemma: np.ndarray,
    *,
    special_student_ids: frozenset[int],
    source: str | None = None,
    physical_row: int | None = None,
) -> LogicalSequence:
    if not isinstance(text, str):
        raise TypeError("raw corpus text must be a string")
    mapping = _validate_mapping(new_to_gemma)
    bos_id = int(tokenizer.bos_id())
    encoded = tokenizer.encode(text, out_type=int, add_bos=False, add_eos=False)
    ids = [bos_id, *(int(token_id) for token_id in encoded[: RAW_MAX_SEQUENCE_TOKENS - 1])]
    return LogicalSequence.from_student_ids(
        ids,
        mapping,
        special_student_ids=special_student_ids,
        source=source,
        physical_row=physical_row,
    )


def pack_student_batch(
    sequences: Sequence[LogicalSequence],
    *,
    phase: str,
    max_tokens: int = PHYSICAL_BATCH_TOKENS,
    remaining_eligible_budget: int,
) -> StudentPhysicalBatch:
    if phase not in {"raw", "reasoning"}:
        raise ValueError(f"invalid training phase: {phase!r}")
    if not sequences:
        raise ValueError("cannot pack an empty sequence list")
    if max_tokens <= 0 or max_tokens > PHYSICAL_BATCH_TOKENS:
        raise ValueError(f"invalid physical token limit: {max_tokens}")
    if phase == "raw" and len(sequences) > RAW_MAX_SEQUENCES:
        raise ValueError(f"raw batch has more than {RAW_MAX_SEQUENCES} logical sequences")
    total_tokens = sum(len(sequence.student_ids) for sequence in sequences)
    if total_tokens > max_tokens:
        raise ValueError(
            f"physical token count {total_tokens} exceeds configured limit {max_tokens}"
        )
    if phase == "raw" and any(
        len(sequence.student_ids) > RAW_MAX_SEQUENCE_TOKENS
        for sequence in sequences
        if not sequence.is_dummy
    ):
        raise ValueError("raw logical sequence exceeds 2,048 tokens")

    student_ids: list[int] = []
    teacher_ids: list[int] = []
    positions: list[int] = []
    sequence_ids: list[int] = []
    eligible: list[bool] = []
    valid: list[bool] = []
    cu_seqlens = [0]
    remaining = int(remaining_eligible_budget)
    accepted_eligible = 0
    max_seqlen = 0
    for sequence_index, sequence in enumerate(sequences):
        length = len(sequence.student_ids)
        local_valid, taken = _budget_mask(
            sequence.eligible_mask,
            sequence.valid_loss_mask,
            remaining,
        )
        student_ids.extend(sequence.student_ids)
        teacher_ids.extend(sequence.teacher_ids)
        positions.extend(range(length))
        sequence_ids.extend([sequence_index] * length)
        eligible.extend(sequence.eligible_mask)
        valid.extend(local_valid)
        cu_seqlens.append(cu_seqlens[-1] + length)
        remaining -= taken
        accepted_eligible += taken
        max_seqlen = max(max_seqlen, length)

    return StudentPhysicalBatch(
        student_ids=torch.tensor(student_ids, dtype=torch.int64),
        teacher_ids=torch.tensor(teacher_ids, dtype=torch.int64),
        positions=torch.tensor(positions, dtype=torch.int64),
        sequence_ids=torch.tensor(sequence_ids, dtype=torch.int32),
        cu_seqlens=torch.tensor(cu_seqlens, dtype=torch.int32),
        valid_loss_mask=torch.tensor(valid, dtype=torch.bool),
        eligible_mask=torch.tensor(eligible, dtype=torch.bool),
        max_seqlen=max_seqlen,
        eligible_positions=accepted_eligible,
        phase=phase,
        physical_rows=tuple(
            -1 if sequence.physical_row is None else sequence.physical_row
            for sequence in sequences
        ),
    )


class RawTrainingStream:
    """Replay SmolLM2 parquet row groups in the tokenizer-reduction order."""

    def __init__(
        self,
        tokenizer: Any,
        new_to_gemma: np.ndarray,
        *,
        special_student_ids: frozenset[int],
        target_eligible_positions: int,
        corpus_root: Path = CORPUS_ROOT,
        source_weights: Mapping[str, int] = SOURCE_WEIGHTS,
    ) -> None:
        if target_eligible_positions <= 0:
            raise ValueError("raw target eligible positions must be positive")
        self.tokenizer = tokenizer
        self.new_to_gemma = _validate_mapping(new_to_gemma)
        self.special_student_ids = frozenset(int(x) for x in special_student_ids)
        self.target_eligible_positions = int(target_eligible_positions)
        self.source_quotas = allocate_token_quotas(
            self.target_eligible_positions,
            source_weights,
        )
        data_dir = Path(corpus_root) / "data"
        expected = [data_dir / f"train-{index:05d}-of-00085.parquet" for index in range(85)]
        if any(not path.is_file() for path in expected):
            missing = next(path for path in expected if not path.is_file())
            raise FileNotFoundError(f"required raw corpus shard is missing: {missing}")
        self.shards = tuple(expected)

    def __iter__(self) -> Iterator[LogicalSequence]:
        parquet_files = [pq.ParquetFile(path) for path in self.shards]
        for path, parquet_file in zip(self.shards, parquet_files):
            schema = parquet_file.schema_arrow
            if schema.names != ["text", "source"] or any(
                schema.field(name).type != pa.string() for name in ("text", "source")
            ):
                raise RuntimeError(f"unexpected raw parquet schema: {path}")
        remaining = dict(self.source_quotas)
        physical_row = 0
        counts = [parquet_file.num_row_groups for parquet_file in parquet_files]
        for shard_index, row_group_index in striped_row_group_order(counts):
            table = parquet_files[shard_index].read_row_group(
                row_group_index,
                columns=["text", "source"],
            )
            for text, source in zip(table["text"].to_pylist(), table["source"].to_pylist()):
                row = physical_row
                physical_row += 1
                if not isinstance(text, str) or not isinstance(source, str):
                    raise RuntimeError(f"null raw corpus value at striped physical row {row}")
                if source not in remaining:
                    raise RuntimeError(f"unexpected raw corpus source {source!r} at row {row}")
                if remaining[source] == 0:
                    continue
                sequence = build_raw_training_sequence(
                    text,
                    self.tokenizer,
                    self.new_to_gemma,
                    special_student_ids=self.special_student_ids,
                    source=source,
                    physical_row=row,
                )
                if sequence.eligible_count == 0:
                    continue
                valid, taken = _budget_mask(
                    sequence.eligible_mask,
                    sequence.valid_loss_mask,
                    remaining[source],
                )
                remaining[source] -= taken
                yield dataclasses.replace(sequence, valid_loss_mask=valid)
                if not any(remaining.values()):
                    return
        raise RuntimeError(f"raw corpus exhausted before exact source quotas: {remaining}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_reasoning_shard(path: Path, metadata: Mapping[str, Any]) -> None:
    if path.stat().st_size != metadata.get("size_bytes"):
        raise RuntimeError(f"reasoning shard size mismatch: {path}")
    if _sha256_file(path) != metadata.get("sha256"):
        raise RuntimeError(f"reasoning shard SHA-256 mismatch: {path}")
    with path.open("rb") as handle:
        row_count = sum(1 for _ in handle)
    if row_count != metadata.get("record_count"):
        raise RuntimeError(f"reasoning shard row-count mismatch: {path}")


def _read_reasoning_shard(
    path: Path,
    mapping: np.ndarray,
    special_student_ids: frozenset[int],
) -> tuple[LogicalSequence, ...]:
    sequences: list[LogicalSequence] = []
    last_physical_row = -1
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise RuntimeError(f"invalid reasoning JSON at {path}:{line_number}") from error
            physical_row = record.get("physical_row_index")
            ids = record.get("student_replay_ids")
            if not isinstance(physical_row, int) or physical_row <= last_physical_row:
                raise RuntimeError("reasoning physical rows are duplicated or regress")
            if not isinstance(ids, list) or any(not isinstance(x, int) for x in ids):
                raise RuntimeError("reasoning student_replay_ids are malformed")
            if not ids or len(ids) > PHYSICAL_BATCH_TOKENS:
                raise RuntimeError("reasoning trajectory length is outside [1, 131072]")
            if ids[0] not in special_student_ids:
                raise RuntimeError("reasoning trajectory lacks its initial special token")
            markers = record.get("generated_marker_records")
            if markers is not None:
                pieces = [marker.get("piece") for marker in markers]
                if pieces != ["<|channel>", "<channel|>", "<turn|>"]:
                    raise RuntimeError("reasoning trajectory special-marker structure is invalid")
            sequence = LogicalSequence.from_student_ids(
                ids,
                mapping,
                special_student_ids=special_student_ids,
                physical_row=physical_row,
            )
            if record.get("eligible_count") != sequence.eligible_count:
                raise RuntimeError(
                    f"reasoning eligible count mismatch at physical row {physical_row}"
                )
            sequences.append(sequence)
            last_physical_row = physical_row
    return tuple(sequences)


def _ordered_bounded_map(function, items, *, max_workers: int):
    if type(max_workers) is not int or max_workers <= 0:
        raise ValueError("ordered worker count must be a positive integer")
    item_iterator = iter(items)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    pending: deque[concurrent.futures.Future] = deque()

    def submit_one() -> bool:
        try:
            arguments = next(item_iterator)
        except StopIteration:
            return False
        pending.append(executor.submit(function, *arguments))
        return True

    try:
        for _ in range(max_workers):
            if not submit_one():
                break
        while pending:
            for future in pending:
                if future.done() and future.exception() is not None:
                    raise future.exception()
            result = pending.popleft().result()
            for future in pending:
                if future.done() and future.exception() is not None:
                    raise future.exception()
            submit_one()
            yield result
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


class ReasoningTrainingStream:
    """Verified deterministic replay of complete materialized trajectories."""

    def __init__(
        self,
        manifest_path: Path,
        new_to_gemma: np.ndarray,
        *,
        required_eligible_positions: int,
        loader_workers: int,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"reasoning manifest is missing: {self.manifest_path}")
        self.mapping = _validate_mapping(new_to_gemma)
        self.required_eligible_positions = int(required_eligible_positions)
        if self.required_eligible_positions <= 0:
            raise ValueError("required reasoning capacity must be positive")
        if type(loader_workers) is not int or loader_workers <= 0:
            raise ValueError("reasoning loader_workers must be a positive integer")
        self.loader_workers = loader_workers
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != 1 or self.manifest.get("status") != "complete":
            raise RuntimeError("reasoning manifest is not a complete schema-v1 artifact")
        available = self.manifest.get("eligible_count")
        if not isinstance(available, int) or available < self.required_eligible_positions:
            raise RuntimeError(
                f"reasoning reservoir capacity {available!r} is below required "
                f"{self.required_eligible_positions}"
            )
        runtime = self.manifest.get("provenance", {}).get("runtime", {})
        special = runtime.get("special_student_ids")
        if not isinstance(special, list) or any(not isinstance(x, int) for x in special):
            raise RuntimeError("reasoning manifest lacks exact special_student_ids")
        self.special_student_ids = frozenset(special)
        trajectory_dir = Path(self.manifest.get("trajectory_dir", ""))
        if not trajectory_dir.is_absolute():
            trajectory_dir = self.manifest_path.parent / trajectory_dir
        if not trajectory_dir.is_dir():
            raise FileNotFoundError(f"reasoning trajectory directory is missing: {trajectory_dir}")
        self.trajectory_dir = trajectory_dir
        shards = self.manifest.get("published_shards")
        if not isinstance(shards, list):
            raise RuntimeError("reasoning manifest published_shards must be a list")
        self.shards: list[Path] = []
        self.shard_metadata: list[Mapping[str, Any]] = []
        for index, metadata in enumerate(shards):
            if not isinstance(metadata, dict):
                raise RuntimeError(f"reasoning shard metadata {index} is invalid")
            filename = metadata.get("filename")
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise RuntimeError(f"reasoning shard filename {filename!r} is invalid")
            path = trajectory_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"reasoning shard is missing: {path}")
            self.shards.append(path)
            self.shard_metadata.append(metadata)
        tuple(
            _ordered_bounded_map(
                _validate_reasoning_shard,
                zip(self.shards, self.shard_metadata),
                max_workers=self.loader_workers,
            )
        )

    def __iter__(self) -> Iterator[LogicalSequence]:
        last_physical_row = -1
        observed_eligible = 0
        shard_sequences = _ordered_bounded_map(
            _read_reasoning_shard,
            (
                (shard, self.mapping, self.special_student_ids)
                for shard in self.shards
            ),
            max_workers=self.loader_workers,
        )
        for sequences in shard_sequences:
            for sequence in sequences:
                    physical_row = sequence.physical_row
                    if physical_row is None or physical_row <= last_physical_row:
                        raise RuntimeError("reasoning physical rows are duplicated or regress")
                    last_physical_row = physical_row
                    observed_eligible += sequence.eligible_count
                    yield sequence
                    if observed_eligible >= self.required_eligible_positions:
                        return
        raise RuntimeError(
            "verified reasoning shards ended before the required eligible-position capacity"
        )
