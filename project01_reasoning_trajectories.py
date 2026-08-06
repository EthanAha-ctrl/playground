#!/usr/bin/env python3
"""Fixed contracts for Project01 complete-reasoning trajectories."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np


CONTEXT_LENGTH = 131_072
RAW_PCA_TARGET = 300_000_000
REASONING_PCA_TARGET = 50_000_000
MAX_GATE_GPU_MEMORY_MIB = 45_000
EXPECTED_GENERATED_MARKERS = ("<|channel>", "<channel|>", "<turn|>")
AUDITED_MARKERS = frozenset(
    ("<bos>", "<|think|>", "<|channel>", "<channel|>", "<|turn>", "<turn|>")
)


@dataclasses.dataclass(frozen=True)
class TrajectoryAudit:
    generated_text: str
    student_ids: tuple[int, ...]
    generated_marker_records: tuple[dict[str, Any], ...]
    student_marker_records: tuple[dict[str, Any], ...]
    eligible_count: int
    rejection_reasons: tuple[str, ...]
    materializable: bool


@dataclasses.dataclass(frozen=True)
class MaterializationState:
    provenance_sha256: str
    trajectory_dir: str
    next_byte_offset: int
    next_physical_row: int
    accepted_count: int
    rejected_count: int
    eligible_count: int
    next_shard_index: int
    published_shards: tuple[dict[str, Any], ...]
    status: str = "running"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            block = source.read(16 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


class AtomicTrajectoryShardWriter:
    def __init__(
        self,
        output_dir: Path,
        *,
        shard_size: int = 128,
        next_shard_index: int = 0,
        resume: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.shard_size = int(shard_size)
        self.next_shard_index = int(next_shard_index)
        if self.shard_size <= 0:
            raise ValueError("shard_size must be positive")
        if self.next_shard_index < 0:
            raise ValueError("next_shard_index must be nonnegative")
        if resume:
            if not self.output_dir.is_dir():
                raise FileNotFoundError(f"resume trajectory directory is missing: {self.output_dir}")
        else:
            self.output_dir.mkdir(parents=True, exist_ok=False)
        self._records: list[dict[str, Any]] = []

    @property
    def buffered_count(self) -> int:
        return len(self._records)

    def append(self, record: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(record, dict):
            raise TypeError("trajectory shard record must be a dictionary")
        self._records.append(record)
        if len(self._records) == self.shard_size:
            return self.publish_full_shard()
        if len(self._records) > self.shard_size:
            raise RuntimeError("trajectory shard buffer exceeded its fixed size")
        return None

    def publish_full_shard(self) -> dict[str, Any]:
        if len(self._records) != self.shard_size:
            raise RuntimeError(
                f"full shard requires {self.shard_size} records, got {len(self._records)}"
            )
        return self._publish_buffer()

    def publish_final_shard(self) -> dict[str, Any]:
        if not self._records:
            raise RuntimeError("cannot publish an empty final trajectory shard")
        return self._publish_buffer()

    def _publish_buffer(self) -> dict[str, Any]:
        filename = f"shard-{self.next_shard_index:05d}.jsonl"
        destination = self.output_dir / filename
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite trajectory shard: {destination}")
        if temporary.exists():
            raise FileExistsError(f"stale trajectory shard temporary file exists: {temporary}")
        encoded = "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            for record in self._records
        ).encode("utf-8")
        with temporary.open("xb") as output:
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
        metadata: dict[str, Any] = {
            "filename": filename,
            "record_count": len(self._records),
            "size_bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest(),
        }
        self._records.clear()
        self.next_shard_index += 1
        return metadata


def publish_state(path: Path, state: MaterializationState) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"stale materialization state temporary file exists: {temporary}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(dataclasses.asdict(state), indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    with temporary.open("xb") as output:
        output.write(encoded)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def load_resume_state(path: Path, expected_provenance: str) -> MaterializationState:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"materialization state is missing: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"stale materialization state temporary file exists: {temporary}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["published_shards"] = tuple(payload["published_shards"])
    state = MaterializationState(**payload)
    if state.provenance_sha256 != expected_provenance:
        raise RuntimeError(
            "materialization provenance mismatch: expected "
            f"{expected_provenance}, got {state.provenance_sha256}"
        )
    if any(
        value < 0
        for value in (
            state.next_byte_offset,
            state.next_physical_row,
            state.accepted_count,
            state.rejected_count,
            state.eligible_count,
            state.next_shard_index,
        )
    ):
        raise RuntimeError("materialization state contains a negative counter")
    if state.next_shard_index != len(state.published_shards):
        raise RuntimeError("materialization next shard index does not match published shards")
    if state.status not in {"running", "failed", "complete"}:
        raise RuntimeError(f"invalid materialization status: {state.status!r}")

    trajectory_dir = Path(state.trajectory_dir)
    if not trajectory_dir.is_absolute() or not trajectory_dir.is_dir():
        raise RuntimeError(f"materialization trajectory directory is invalid: {trajectory_dir}")
    for shard in state.published_shards:
        filename = shard.get("filename")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise RuntimeError(f"invalid published trajectory shard filename: {filename!r}")
        shard_path = trajectory_dir / filename
        if not shard_path.is_file():
            raise RuntimeError(f"published trajectory shard is missing: {shard_path}")
        actual_hash = _sha256_file(shard_path)
        if actual_hash != shard.get("sha256"):
            raise RuntimeError(
                f"published trajectory shard SHA-256 mismatch for {shard_path}: "
                f"expected {shard.get('sha256')}, got {actual_hash}"
            )
        with shard_path.open("rb") as source:
            actual_records = sum(1 for _ in source)
        if actual_records != shard.get("record_count"):
            raise RuntimeError(
                f"published trajectory shard row-count mismatch for {shard_path}: "
                f"expected {shard.get('record_count')}, got {actual_records}"
            )
    return state


def merge_population_weights(raw_count: int, reasoning_count: int) -> tuple[float, float]:
    raw_count = int(raw_count)
    reasoning_count = int(reasoning_count)
    if raw_count < 0 or reasoning_count < 0 or raw_count + reasoning_count <= 0:
        raise ValueError("population counts must be nonnegative with a positive total")
    total = raw_count + reasoning_count
    return raw_count / total, reasoning_count / total


def _encode_replay(tokenizer: Any, text: str) -> list[int]:
    bos_id = int(tokenizer.bos_id())
    bos_piece = tokenizer.id_to_piece(bos_id)
    if not text.startswith(bos_piece):
        raise ValueError(f"serialized replay must start with {bos_piece!r}")
    return [bos_id] + [
        int(token_id) for token_id in tokenizer.encode(text[len(bos_piece) :], out_type=int)
    ]


def _marker_records(
    token_ids: Sequence[int],
    tokenizer: Any,
    *,
    gemma_id_by_token: np.ndarray | None,
) -> tuple[dict[str, Any], ...]:
    records: list[dict[str, Any]] = []
    for position, raw_token_id in enumerate(token_ids):
        token_id = int(raw_token_id)
        piece = tokenizer.id_to_piece(token_id)
        if piece not in AUDITED_MARKERS:
            continue
        gemma_token_id = (
            token_id if gemma_id_by_token is None else int(gemma_id_by_token[token_id])
        )
        records.append(
            {
                "position": position,
                "token_id": token_id,
                "gemma_token_id": gemma_token_id,
                "piece": piece,
            }
        )
    return tuple(records)


def audit_trajectory(
    prompt_text: str,
    generated_ids: Sequence[int],
    stopped_on_eog: bool,
    original: Any,
    student: Any,
    new_to_gemma: np.ndarray,
    special_student_ids: frozenset[int],
) -> TrajectoryAudit:
    if not generated_ids:
        raise ValueError("generated trajectory must contain at least one token")
    if new_to_gemma.ndim != 1 or new_to_gemma.dtype.kind not in "iu":
        raise TypeError("new_to_gemma must be a one-dimensional integer array")
    if any(type(token_id) is not int for token_id in special_student_ids):
        raise TypeError("special_student_ids must contain only integers")

    normalized_generated = tuple(int(token_id) for token_id in generated_ids)
    generated_text = original.decode(list(normalized_generated))
    replay_text = prompt_text + generated_text
    student_ids = tuple(_encode_replay(student, replay_text))
    if not student_ids:
        raise RuntimeError("student tokenizer returned an empty replay")
    if max(student_ids) >= new_to_gemma.shape[0] or min(student_ids) < 0:
        raise RuntimeError("student replay contains an ID outside new_to_gemma")

    for position, student_id in enumerate(student_ids):
        gemma_id = int(new_to_gemma[student_id])
        student_piece = student.id_to_piece(student_id)
        gemma_piece = original.id_to_piece(gemma_id)
        if student_piece != gemma_piece:
            raise RuntimeError(
                "student/Gemma piece mapping mismatch at replay position "
                f"{position}: {student_piece!r} != {gemma_piece!r}"
            )

    generated_markers = _marker_records(
        normalized_generated,
        original,
        gemma_id_by_token=None,
    )
    student_markers = _marker_records(
        student_ids,
        student,
        gemma_id_by_token=new_to_gemma,
    )
    generated_marker_sequence = tuple(record["piece"] for record in generated_markers)

    rejection_reasons: list[str] = []
    if not stopped_on_eog:
        rejection_reasons.append("context_exhausted_without_eog")
    if not generated_text.startswith("<|channel>thought\n"):
        rejection_reasons.append("missing_exact_thought_channel_start")
    if generated_marker_sequence != EXPECTED_GENERATED_MARKERS:
        rejection_reasons.append("unexpected_generated_marker_sequence")
    if len(student_ids) > CONTEXT_LENGTH:
        rejection_reasons.append("student_replay_exceeds_131072")

    eligible_count = sum(token_id not in special_student_ids for token_id in student_ids)
    reasons = tuple(rejection_reasons)
    return TrajectoryAudit(
        generated_text=generated_text,
        student_ids=student_ids,
        generated_marker_records=generated_markers,
        student_marker_records=student_markers,
        eligible_count=eligible_count,
        rejection_reasons=reasons,
        materializable=not reasons,
    )
