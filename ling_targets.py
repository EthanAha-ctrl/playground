#!/usr/bin/env python3
"""Native-BF16 trajectory Parquet, crash-safe manifests, and bounded prefetch."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import json
import os
import re
import stat
import threading
from pathlib import Path
from types import MappingProxyType
from typing import Iterator, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import Tensor

from ling_contract import Provenance
from ling_data import MAX_CONTEXT, PhysicalBatch, VOCAB_SIZE
from ling_loss import HIDDEN_ALIGNMENT_COUNT, TeacherTargets


HIDDEN_SIZE = 1_536
PHYSICAL_TOKENS = 8_192
TARGET_SCHEMA_VERSION = 1
TARGET_CODEC = "native_bfloat16_router12_final1_hidden1536_v1"
TARGET_MANIFEST_NAME = "targets.json"
_SHA256 = re.compile(r"[0-9a-f]{64}", flags=re.ASCII)
_TRAJECTORY_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,255}", flags=re.ASCII)
_SHARD_FILENAME = re.compile(
    r"trajectory-([0-9]{8})-row-([0-9]{12})\.parquet", flags=re.ASCII
)
_HIDDEN_COLUMNS = tuple(
    f"hidden_layer_{index:02d}" for index in range(1, HIDDEN_ALIGNMENT_COUNT + 1)
)
_RAW_COLUMNS = (
    "token_ids",
    "positions",
    "valid_mask",
    "eligible_mask",
    *_HIDDEN_COLUMNS,
    "final_output",
)


def _integer(value: object, label: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}, got {value}")
    return value


def _digest(value: object, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _jsonable(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(child) for child in value]
    return value


def _canonical_json(payload: object) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _canonical_bytes(payload: object) -> bytes:
    return _canonical_json(payload).encode("utf-8")


def _same_provenance(left: Provenance, right: Provenance) -> bool:
    return left.digest == right.digest and _jsonable(left.payload) == _jsonable(right.payload)


def _absolute_without_symlinks(path: Path, label: str) -> Path:
    absolute = Path(path).absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current /= part
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            break
        except OSError as error:
            raise RuntimeError(
                f"failed to inspect {label} path component {current}: {error}"
            ) from error
        if stat.S_ISLNK(metadata.st_mode):
            raise RuntimeError(f"{label} symlink path component is unsafe: {current}")
    return absolute


def _require_cpu_tensor(
    value: object,
    *,
    label: str,
    dtype: torch.dtype,
    shape: tuple[int, ...],
) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{label} must be a torch.Tensor")
    if value.dtype is not dtype:
        raise TypeError(f"{label} must use {dtype}, got {value.dtype}")
    if tuple(value.shape) != shape:
        raise ValueError(f"{label} shape must be {shape}, got {tuple(value.shape)}")
    if value.device.type != "cpu":
        raise TypeError(f"{label} must be an owned CPU tensor")
    if value.requires_grad:
        raise ValueError(f"{label} must not require gradients")
    if not value.is_contiguous():
        raise ValueError(f"{label} must be contiguous")
    return value


def _require_bf16_hidden(value: object, *, label: str, tokens: int) -> Tensor:
    tensor = _require_cpu_tensor(
        value,
        label=label,
        dtype=torch.bfloat16,
        shape=(tokens, HIDDEN_SIZE),
    )
    if not bool(torch.isfinite(tensor).all().item()):
        raise FloatingPointError(f"{label} contains non-finite values")
    return tensor


def _teacher_slots(
    target: TeacherTargets,
    *,
    tokens: int,
    label: str,
) -> tuple[tuple[Tensor, ...], Tensor, Tensor]:
    if not isinstance(target, TeacherTargets):
        raise TypeError(f"{label} must be TeacherTargets")
    if isinstance(target.router_inputs, (str, bytes, Tensor)) or not isinstance(
        target.router_inputs, Sequence
    ):
        raise TypeError(f"{label} router_inputs must be a tensor sequence")
    hidden = tuple(target.router_inputs)
    if len(hidden) != HIDDEN_ALIGNMENT_COUNT:
        raise ValueError(
            f"{label} must contain exactly {HIDDEN_ALIGNMENT_COUNT} router inputs"
        )
    validated = tuple(
        _require_bf16_hidden(
            tensor,
            label=f"{label} hidden_layer_{index:02d}",
            tokens=tokens,
        )
        for index, tensor in enumerate(hidden, start=1)
    )
    final = _require_bf16_hidden(
        target.final_output,
        label=f"{label} final_output",
        tokens=tokens,
    )
    token_ids = _require_cpu_tensor(
        target.token_ids,
        label=f"{label} token_ids",
        dtype=torch.int64,
        shape=(tokens,),
    )
    return validated, final, token_ids


def assemble_physical_targets(
    batch: PhysicalBatch,
    logical: Sequence[TeacherTargets],
) -> TeacherTargets:
    """Assemble span-indexed logical targets and zero-fill the isolated dummy tail."""
    if not isinstance(batch, PhysicalBatch):
        raise TypeError("batch must be a PhysicalBatch")
    if batch.input_ids.device.type != "cpu":
        raise TypeError("physical target assembly requires a CPU batch")
    if isinstance(logical, (str, bytes, Tensor)) or not isinstance(logical, Sequence):
        raise TypeError("logical targets must be a sequence")
    targets = tuple(logical)
    if len(targets) != len(batch.spans):
        raise ValueError(
            "physical assembly requires one teacher output per real span: "
            f"got {len(targets)} outputs for {len(batch.spans)} spans"
        )

    validated: list[tuple[tuple[Tensor, ...], Tensor]] = []
    for request_index, (span, target) in enumerate(
        zip(batch.spans, targets, strict=True)
    ):
        tokens = span.stop - span.start
        hidden, final, token_ids = _teacher_slots(
            target,
            tokens=tokens,
            label=f"logical target {request_index}",
        )
        expected_ids = batch.input_ids[span.start : span.stop]
        if not torch.equal(token_ids, expected_ids):
            raise RuntimeError(
                f"logical target {request_index} token identity/order mismatch"
            )
        validated.append((hidden, final))

    storage = torch.zeros(
        (HIDDEN_ALIGNMENT_COUNT + 1, PHYSICAL_TOKENS, HIDDEN_SIZE),
        dtype=torch.bfloat16,
    )
    for span, (hidden, final) in zip(batch.spans, validated, strict=True):
        for index, tensor in enumerate(hidden):
            storage[index, span.start : span.stop].copy_(tensor)
        storage[-1, span.start : span.stop].copy_(final)
    return TeacherTargets(
        router_inputs=tuple(storage[index] for index in range(HIDDEN_ALIGNMENT_COUNT)),
        final_output=storage[-1],
        token_ids=batch.input_ids.detach().clone(),
    )


@dataclasses.dataclass(frozen=True)
class BF16TrajectoryRecord:
    sequence_number: int
    source_row: int
    trajectory_id: str
    token_ids: Tensor
    positions: Tensor
    valid_mask: Tensor
    eligible_mask: Tensor
    hidden: Sequence[Tensor]
    final_output: Tensor
    provenance: Provenance

    def __post_init__(self) -> None:
        _integer(self.sequence_number, "trajectory sequence_number", minimum=0)
        _integer(self.source_row, "trajectory source_row", minimum=0)
        if not isinstance(self.trajectory_id, str) or _TRAJECTORY_ID.fullmatch(
            self.trajectory_id
        ) is None:
            raise ValueError(f"invalid trajectory_id: {self.trajectory_id!r}")
        if not isinstance(self.provenance, Provenance):
            raise TypeError("trajectory provenance must be Provenance")
        if not isinstance(self.token_ids, Tensor) or self.token_ids.ndim != 1:
            raise TypeError("trajectory token_ids must be one-dimensional int64")
        tokens = int(self.token_ids.numel())
        if tokens <= 0 or tokens > MAX_CONTEXT:
            raise ValueError(
                f"trajectory token count must be within [1, {MAX_CONTEXT}], got {tokens}"
            )
        token_ids = _require_cpu_tensor(
            self.token_ids,
            label="trajectory token_ids",
            dtype=torch.int64,
            shape=(tokens,),
        )
        if bool(((token_ids < 0) | (token_ids >= VOCAB_SIZE)).any().item()):
            raise ValueError("trajectory token_ids contain an out-of-vocabulary value")
        positions = _require_cpu_tensor(
            self.positions,
            label="trajectory positions",
            dtype=torch.int64,
            shape=(tokens,),
        )
        if not torch.equal(positions, torch.arange(tokens, dtype=torch.int64)):
            raise ValueError("trajectory positions must be the complete range [0, tokens)")
        valid = _require_cpu_tensor(
            self.valid_mask,
            label="trajectory valid_mask",
            dtype=torch.bool,
            shape=(tokens,),
        )
        eligible = _require_cpu_tensor(
            self.eligible_mask,
            label="trajectory eligible_mask",
            dtype=torch.bool,
            shape=(tokens,),
        )
        if bool((eligible & ~valid).any().item()):
            raise ValueError("trajectory eligible_mask cannot select an invalid token")
        if isinstance(self.hidden, (str, bytes, Tensor)) or not isinstance(
            self.hidden, Sequence
        ):
            raise TypeError("trajectory hidden must be a sequence of tensors")
        hidden = tuple(self.hidden)
        if len(hidden) != HIDDEN_ALIGNMENT_COUNT:
            raise ValueError(
                f"trajectory hidden must contain {HIDDEN_ALIGNMENT_COUNT} tensors"
            )
        for index, tensor in enumerate(hidden, start=1):
            _require_bf16_hidden(
                tensor,
                label=f"trajectory hidden_layer_{index:02d}",
                tokens=tokens,
            )
        _require_bf16_hidden(
            self.final_output,
            label="trajectory final_output",
            tokens=tokens,
        )
        object.__setattr__(self, "hidden", hidden)

    @property
    def token_count(self) -> int:
        return int(self.token_ids.numel())

    @property
    def eligible_count(self) -> int:
        return int((self.valid_mask & self.eligible_mask).sum().item())


@dataclasses.dataclass(frozen=True)
class PublishedShard:
    filename: str
    sequence_number: int
    source_row: int
    trajectory_id: str
    token_count: int
    eligible_count: int
    size_bytes: int
    sha256: str
    content_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.filename, str) or Path(self.filename).name != self.filename:
            raise ValueError("published shard filename must be a basename")
        match = _SHARD_FILENAME.fullmatch(self.filename)
        if match is None:
            raise ValueError(f"published shard filename is invalid: {self.filename!r}")
        sequence = _integer(self.sequence_number, "published sequence_number", minimum=0)
        row = _integer(self.source_row, "published source_row", minimum=0)
        if int(match.group(1)) != sequence or int(match.group(2)) != row:
            raise ValueError("published shard filename metadata mismatch")
        if not isinstance(self.trajectory_id, str) or _TRAJECTORY_ID.fullmatch(
            self.trajectory_id
        ) is None:
            raise ValueError("published shard trajectory_id is invalid")
        tokens = _integer(self.token_count, "published token_count", minimum=1)
        eligible = _integer(self.eligible_count, "published eligible_count", minimum=0)
        if tokens > MAX_CONTEXT or eligible > tokens:
            raise ValueError("published shard token counts are invalid")
        _integer(self.size_bytes, "published size_bytes", minimum=1)
        _digest(self.sha256, "published SHA-256")
        _digest(self.content_digest, "published content digest")


def _validate_shard_prefix(shards: Sequence[PublishedShard]) -> tuple[PublishedShard, ...]:
    records = tuple(shards)
    previous_row = -1
    trajectory_ids: set[str] = set()
    filenames: set[str] = set()
    for expected_sequence, shard in enumerate(records):
        if not isinstance(shard, PublishedShard):
            raise TypeError("target manifest shards must be PublishedShard values")
        if shard.sequence_number != expected_sequence:
            raise RuntimeError(
                "target manifest is not a continuous sequence prefix: "
                f"expected {expected_sequence}, got {shard.sequence_number}"
            )
        if shard.source_row <= previous_row:
            raise RuntimeError("target manifest source rows must be strictly increasing")
        if shard.trajectory_id in trajectory_ids or shard.filename in filenames:
            raise RuntimeError("target manifest trajectory IDs and filenames must be unique")
        previous_row = shard.source_row
        trajectory_ids.add(shard.trajectory_id)
        filenames.add(shard.filename)
    return records


@dataclasses.dataclass(frozen=True)
class VerifiedManifest:
    status: str
    provenance: Provenance
    shards: tuple[PublishedShard, ...]
    digest: str
    directory: Path
    manifest_path: Path

    def __post_init__(self) -> None:
        if self.status not in {"in_progress", "complete"}:
            raise ValueError(f"invalid target manifest status: {self.status!r}")
        if not isinstance(self.provenance, Provenance):
            raise TypeError("target manifest provenance must be Provenance")
        _validate_shard_prefix(self.shards)
        _digest(self.digest, "target manifest digest")
        if not self.directory.is_absolute() or not self.manifest_path.is_absolute():
            raise ValueError("verified target manifest paths must be absolute")
        if self.manifest_path.parent != self.directory:
            raise ValueError("verified target manifest directory mismatch")


@dataclasses.dataclass
class PrefetchStats:
    maximum_inflight: int = 0
    executor_shutdown: bool = False


def choose_complete_prefix(token_counts: Sequence[int], *, threshold: int) -> list[int]:
    """Select complete trajectories until their literal eligible count crosses threshold."""
    required = _integer(threshold, "trajectory threshold", minimum=1)
    counts = [
        _integer(raw_count, "trajectory token count", minimum=1)
        for raw_count in token_counts
    ]
    selected: list[int] = []
    cumulative = 0
    for count in counts:
        selected.append(count)
        cumulative += count
        if cumulative >= required:
            return selected
    raise RuntimeError(
        f"complete deferred trajectories cannot reach threshold {required}: got {cumulative}"
    )


def _tensor_metadata(token_count: int) -> list[dict[str, object]]:
    records = [
        {
            "name": name,
            "dtype": "bfloat16",
            "shape": [token_count, HIDDEN_SIZE],
            "block_key": f"student_block_{index:02d}",
            "token_range": [0, token_count],
        }
        for index, name in enumerate(_HIDDEN_COLUMNS, start=1)
    ]
    records.append(
        {
            "name": "final_output",
            "dtype": "bfloat16",
            "shape": [token_count, HIDDEN_SIZE],
            "block_key": "final_output",
            "token_range": [0, token_count],
        }
    )
    return records


def _tensor_bytes(tensor: Tensor) -> bytes:
    return tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()


def _int64_bytes(tensor: Tensor) -> bytes:
    return np.asarray(tensor.numpy(), dtype="<i8").tobytes()


def _mask_bytes(tensor: Tensor) -> bytes:
    return np.asarray(tensor.numpy(), dtype=np.uint8).tobytes()


def _provenance_json(provenance: Provenance) -> str:
    return _canonical_json(_jsonable(provenance.payload))


def _content_digest(scalar: Mapping[str, object]) -> str:
    header_names = (
        "schema_version",
        "codec",
        "sequence_number",
        "source_row",
        "trajectory_id",
        "token_count",
        "eligible_count",
        "provenance_json",
        "provenance_digest",
        "tensor_metadata_json",
    )
    header = {name: scalar[name] for name in header_names}
    digest = hashlib.sha256(_canonical_bytes(header))
    for name in _RAW_COLUMNS:
        value = scalar[name]
        if not isinstance(value, bytes):
            raise TypeError(f"raw target column {name} must be bytes")
        encoded_name = name.encode("ascii")
        digest.update(len(encoded_name).to_bytes(4, "little"))
        digest.update(encoded_name)
        digest.update(len(value).to_bytes(8, "little"))
        digest.update(value)
    return digest.hexdigest()


def _record_scalar(record: BF16TrajectoryRecord) -> dict[str, object]:
    scalar: dict[str, object] = {
        "schema_version": TARGET_SCHEMA_VERSION,
        "codec": TARGET_CODEC,
        "sequence_number": record.sequence_number,
        "source_row": record.source_row,
        "trajectory_id": record.trajectory_id,
        "token_count": record.token_count,
        "eligible_count": record.eligible_count,
        "token_ids": _int64_bytes(record.token_ids),
        "positions": _int64_bytes(record.positions),
        "valid_mask": _mask_bytes(record.valid_mask),
        "eligible_mask": _mask_bytes(record.eligible_mask),
        "provenance_json": _provenance_json(record.provenance),
        "provenance_digest": record.provenance.digest,
        "tensor_metadata_json": _canonical_json(_tensor_metadata(record.token_count)),
    }
    for name, tensor in zip(_HIDDEN_COLUMNS, record.hidden, strict=True):
        scalar[name] = _tensor_bytes(tensor)
    scalar["final_output"] = _tensor_bytes(record.final_output)
    scalar["content_digest"] = _content_digest(scalar)
    return scalar


def _schema() -> pa.Schema:
    fields = [
        pa.field("schema_version", pa.int32()),
        pa.field("codec", pa.string()),
        pa.field("sequence_number", pa.int64()),
        pa.field("source_row", pa.int64()),
        pa.field("trajectory_id", pa.string()),
        pa.field("token_count", pa.int32()),
        pa.field("eligible_count", pa.int32()),
        pa.field("token_ids", pa.binary()),
        pa.field("positions", pa.binary()),
        pa.field("valid_mask", pa.binary()),
        pa.field("eligible_mask", pa.binary()),
        pa.field("provenance_json", pa.string()),
        pa.field("provenance_digest", pa.string()),
        pa.field("tensor_metadata_json", pa.string()),
        pa.field("content_digest", pa.string()),
    ]
    fields.extend(pa.field(name, pa.binary()) for name in _HIDDEN_COLUMNS)
    fields.append(pa.field("final_output", pa.binary()))
    return pa.schema(fields)


def _record_table(scalar: Mapping[str, object]) -> pa.Table:
    return pa.Table.from_pydict(
        {name: [scalar[name]] for name in _schema().names},
        schema=_schema(),
    )


def _sha256_file(path: Path) -> str:
    path = _absolute_without_symlinks(path, "target shard")
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise RuntimeError(f"failed to hash target shard {path}: {error}") from error
    return digest.hexdigest()


def _temporary(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def shard_filename(record: BF16TrajectoryRecord) -> str:
    if not isinstance(record, BF16TrajectoryRecord):
        raise TypeError("shard filename source must be BF16TrajectoryRecord")
    return (
        f"trajectory-{record.sequence_number:08d}-"
        f"row-{record.source_row:012d}.parquet"
    )


def _validate_output_parent(path: Path) -> None:
    path = _absolute_without_symlinks(path, "target output")
    parent = path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise RuntimeError(f"failed to create target directory {parent}: {error}") from error
    _absolute_without_symlinks(parent, "target output directory")
    if not parent.is_dir():
        raise RuntimeError(f"target directory is unsafe: {parent}")


def _write_record_temporary(path: Path, record: BF16TrajectoryRecord) -> PublishedShard:
    path = _absolute_without_symlinks(Path(path), "target shard")
    if path.suffix != ".parquet":
        raise ValueError(f"target shard must use .parquet suffix: {path}")
    _validate_output_parent(path)
    temporary = _temporary(path)
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale target temporary file exists: {temporary}")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite target shard collision: {path}")
    scalar = _record_scalar(record)
    table = _record_table(scalar)
    try:
        with temporary.open("xb") as handle:
            pq.write_table(
                table,
                handle,
                row_group_size=1,
                compression="NONE",
                use_dictionary=False,
                write_statistics=False,
            )
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as error:
        raise RuntimeError(f"failed to write target temporary shard {temporary}: {error}") from error
    metadata = PublishedShard(
        filename=path.name,
        sequence_number=record.sequence_number,
        source_row=record.source_row,
        trajectory_id=record.trajectory_id,
        token_count=record.token_count,
        eligible_count=record.eligible_count,
        size_bytes=temporary.stat().st_size,
        sha256=_sha256_file(temporary),
        content_digest=scalar["content_digest"],
    )
    return metadata


def _fsync_directory(directory: Path) -> None:
    directory = _absolute_without_symlinks(directory, "target directory")
    try:
        descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as error:
        raise RuntimeError(f"failed to fsync target directory {directory}: {error}") from error


def _publish_temporary(path: Path, metadata: PublishedShard) -> None:
    path = _absolute_without_symlinks(Path(path), "target shard")
    temporary = _temporary(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite target shard collision: {path}")
    if temporary.is_symlink() or not temporary.is_file():
        raise FileNotFoundError(f"target temporary shard is missing or unsafe: {temporary}")
    if path.name != metadata.filename:
        raise RuntimeError("target temporary shard filename mismatch")
    if temporary.stat().st_size != metadata.size_bytes:
        raise RuntimeError("target temporary shard size drift")
    if _sha256_file(temporary) != metadata.sha256:
        raise RuntimeError("target temporary shard SHA-256 drift")
    try:
        os.replace(temporary, path)
    except OSError as error:
        raise RuntimeError(f"failed to publish target shard {path}: {error}") from error
    _fsync_directory(path.parent)


def write_record(path: Path, record: BF16TrajectoryRecord) -> PublishedShard:
    metadata = _write_record_temporary(path, record)
    _publish_temporary(Path(path), metadata)
    return metadata


def _decode_int64(payload: object, tokens: int, label: str) -> Tensor:
    if not isinstance(payload, bytes) or len(payload) != tokens * 8:
        length = len(payload) if isinstance(payload, bytes) else type(payload).__name__
        raise RuntimeError(f"{label} byte length mismatch: got {length}, expected {tokens * 8}")
    return torch.from_numpy(np.frombuffer(payload, dtype="<i8").copy())


def _decode_mask(payload: object, tokens: int, label: str) -> Tensor:
    if not isinstance(payload, bytes) or len(payload) != tokens:
        length = len(payload) if isinstance(payload, bytes) else type(payload).__name__
        raise RuntimeError(f"{label} byte length mismatch: got {length}, expected {tokens}")
    values = np.frombuffer(payload, dtype=np.uint8).copy()
    if np.any((values != 0) & (values != 1)):
        raise RuntimeError(f"{label} contains a value outside {{0,1}}")
    return torch.from_numpy(values).bool()


def _decode_bf16(payload: object, tokens: int, label: str) -> Tensor:
    expected = tokens * HIDDEN_SIZE * 2
    if not isinstance(payload, bytes) or len(payload) != expected:
        length = len(payload) if isinstance(payload, bytes) else type(payload).__name__
        raise RuntimeError(f"{label} byte length mismatch: got {length}, expected {expected}")
    return (
        torch.frombuffer(bytearray(payload), dtype=torch.bfloat16)
        .clone()
        .reshape(tokens, HIDDEN_SIZE)
    )


def _verify_shard_stat(path: Path, expected: PublishedShard) -> None:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"target shard is missing or unsafe: {path}")
    if _temporary(path).exists() or _temporary(path).is_symlink():
        raise FileExistsError(f"stale target temporary file exists: {_temporary(path)}")
    if path.name != expected.filename:
        raise RuntimeError("target shard filename mismatch")
    if path.stat().st_size != expected.size_bytes:
        raise RuntimeError("target shard size mismatch")


def read_record(
    path: Path,
    *,
    expected: PublishedShard | None = None,
    expected_provenance: Provenance | None = None,
    verify_digest: bool = True,
) -> BF16TrajectoryRecord:
    path = _absolute_without_symlinks(Path(path), "target shard")
    if expected is not None:
        if not isinstance(expected, PublishedShard):
            raise TypeError("expected shard metadata must be PublishedShard")
        _verify_shard_stat(path, expected)
        if verify_digest and _sha256_file(path) != expected.sha256:
            raise RuntimeError("target shard SHA-256 mismatch")
    elif path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"target shard is missing or unsafe: {path}")
    if _temporary(path).exists() or _temporary(path).is_symlink():
        raise FileExistsError(f"stale target temporary file exists: {_temporary(path)}")

    try:
        parquet = pq.ParquetFile(path)
    except (OSError, pa.ArrowException) as error:
        raise RuntimeError(f"failed to open target Parquet shard {path}: {error}") from error
    if parquet.schema_arrow != _schema():
        raise RuntimeError("target Parquet literal schema is invalid")
    if parquet.num_row_groups != 1 or parquet.metadata.num_rows != 1:
        raise RuntimeError("target Parquet must have exactly one row group and one row")
    row_group = parquet.metadata.row_group(0)
    for index in range(row_group.num_columns):
        column = row_group.column(index)
        if column.compression != "UNCOMPRESSED" or "RLE_DICTIONARY" in column.encodings:
            raise RuntimeError("target Parquet compression/dictionary contract is invalid")
    try:
        payload = parquet.read().to_pydict()
    except (OSError, pa.ArrowException) as error:
        raise RuntimeError(f"failed to read target Parquet shard {path}: {error}") from error
    if set(payload) != set(_schema().names) or any(
        not isinstance(values, list) or len(values) != 1 for values in payload.values()
    ):
        raise RuntimeError("target Parquet row payload schema is invalid")
    scalar = {name: values[0] for name, values in payload.items()}
    if type(scalar["schema_version"]) is not int or scalar["schema_version"] != TARGET_SCHEMA_VERSION:
        raise RuntimeError("target shard schema version is unsupported")
    if scalar["codec"] != TARGET_CODEC:
        raise RuntimeError("target shard codec is unsupported")
    token_count = scalar["token_count"]
    if type(token_count) is not int or token_count <= 0 or token_count > MAX_CONTEXT:
        raise RuntimeError("target shard token_count is invalid")
    if scalar["tensor_metadata_json"] != _canonical_json(_tensor_metadata(token_count)):
        raise RuntimeError("target shard tensor dtype/shape/block/range metadata drift")
    try:
        provenance_payload = json.loads(scalar["provenance_json"])
        provenance = Provenance(
            payload=provenance_payload,
            digest=scalar["provenance_digest"],
        )
    except (TypeError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"target shard provenance is invalid: {error}") from error
    if expected_provenance is not None and not _same_provenance(
        provenance, expected_provenance
    ):
        raise RuntimeError("target shard provenance mismatch")
    actual_content_digest = _content_digest(scalar)
    stored_content_digest = _digest(scalar["content_digest"], "target content digest")
    if actual_content_digest != stored_content_digest:
        raise RuntimeError("target shard content digest mismatch")

    record = BF16TrajectoryRecord(
        sequence_number=scalar["sequence_number"],
        source_row=scalar["source_row"],
        trajectory_id=scalar["trajectory_id"],
        token_ids=_decode_int64(scalar["token_ids"], token_count, "token_ids"),
        positions=_decode_int64(scalar["positions"], token_count, "positions"),
        valid_mask=_decode_mask(scalar["valid_mask"], token_count, "valid_mask"),
        eligible_mask=_decode_mask(
            scalar["eligible_mask"], token_count, "eligible_mask"
        ),
        hidden=tuple(
            _decode_bf16(scalar[name], token_count, name) for name in _HIDDEN_COLUMNS
        ),
        final_output=_decode_bf16(
            scalar["final_output"], token_count, "final_output"
        ),
        provenance=provenance,
    )
    if scalar["eligible_count"] != record.eligible_count:
        raise RuntimeError("target shard eligible_count mismatch")
    if expected is not None and (
        record.sequence_number != expected.sequence_number
        or record.source_row != expected.source_row
        or record.trajectory_id != expected.trajectory_id
        or record.token_count != expected.token_count
        or record.eligible_count != expected.eligible_count
        or stored_content_digest != expected.content_digest
    ):
        raise RuntimeError("target shard scalar/content metadata mismatch")
    return record


def _manifest_body(
    *,
    status: str,
    provenance: Provenance,
    shards: Sequence[PublishedShard],
) -> dict[str, object]:
    if status not in {"in_progress", "complete"}:
        raise ValueError(f"invalid target manifest status: {status!r}")
    if not isinstance(provenance, Provenance):
        raise TypeError("target manifest provenance must be Provenance")
    records = _validate_shard_prefix(shards)
    payload = _jsonable(provenance.payload)
    if not isinstance(payload, dict):
        raise RuntimeError("target manifest provenance payload must be an object")
    return {
        "schema_version": TARGET_SCHEMA_VERSION,
        "status": status,
        "provenance": {"payload": payload, "digest": provenance.digest},
        "shards": [_jsonable(shard) for shard in records],
    }


def _write_manifest_atomic(
    path: Path,
    *,
    status: str,
    provenance: Provenance,
    shards: Sequence[PublishedShard],
) -> str:
    path = _absolute_without_symlinks(Path(path), "target manifest")
    _validate_output_parent(path)
    temporary = _temporary(path)
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale target manifest temporary file exists: {temporary}")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise RuntimeError(f"target manifest path is unsafe: {path}")
    body = _manifest_body(status=status, provenance=provenance, shards=shards)
    digest = hashlib.sha256(_canonical_bytes(body)).hexdigest()
    encoded = _canonical_bytes({**body, "digest": digest}) + b"\n"
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except OSError as error:
        raise RuntimeError(f"failed to publish target manifest {path}: {error}") from error
    return digest


def verify_target_manifest(
    path: Path,
    expected: Provenance,
    *,
    require_complete: bool = False,
) -> VerifiedManifest:
    path = _absolute_without_symlinks(Path(path), "target manifest")
    if not isinstance(expected, Provenance):
        raise TypeError("expected target provenance must be Provenance")
    temporary = _temporary(path)
    stale_shards = sorted(candidate.name for candidate in path.parent.glob("*.parquet.tmp"))
    if temporary.exists() or temporary.is_symlink() or stale_shards:
        raise FileExistsError(
            "stale target temporary files exist: "
            f"manifest={temporary.exists()}, shards={stale_shards!r}"
        )
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"target manifest is missing or unsafe: {path}")
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"failed to parse target manifest {path}: {error}") from error
    expected_keys = {"schema_version", "status", "provenance", "shards", "digest"}
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise RuntimeError("target manifest top-level schema is invalid")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != TARGET_SCHEMA_VERSION:
        raise RuntimeError("target manifest schema version is unsupported")
    provenance_payload = payload["provenance"]
    if not isinstance(provenance_payload, dict) or set(provenance_payload) != {
        "payload",
        "digest",
    }:
        raise RuntimeError("target manifest provenance schema is invalid")
    try:
        actual_provenance = Provenance(
            payload=provenance_payload["payload"],
            digest=provenance_payload["digest"],
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"target manifest provenance is invalid: {error}") from error
    if not _same_provenance(actual_provenance, expected):
        raise RuntimeError("target manifest provenance mismatch")
    shard_payload = payload["shards"]
    shard_keys = {field.name for field in dataclasses.fields(PublishedShard)}
    if not isinstance(shard_payload, list) or any(
        not isinstance(record, dict) or set(record) != shard_keys
        for record in shard_payload
    ):
        raise RuntimeError("target manifest shard schema is invalid")
    try:
        shards = _validate_shard_prefix(
            tuple(PublishedShard(**record) for record in shard_payload)
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"target manifest continuous prefix is invalid: {error}") from error
    body = _manifest_body(
        status=payload["status"], provenance=actual_provenance, shards=shards
    )
    digest = _digest(payload["digest"], "target manifest digest")
    expected_digest = hashlib.sha256(_canonical_bytes(body)).hexdigest()
    if digest != expected_digest:
        raise RuntimeError("target manifest content digest mismatch")
    if require_complete and payload["status"] != "complete":
        raise RuntimeError("target manifest is not complete")

    expected_filenames = {shard.filename for shard in shards}
    actual_filenames: set[str] = set()
    try:
        candidates = tuple(path.parent.glob("*.parquet"))
    except OSError as error:
        raise RuntimeError(
            f"failed to enumerate target shards in {path.parent}: {error}"
        ) from error
    for candidate in candidates:
        candidate = _absolute_without_symlinks(candidate, "target shard")
        try:
            candidate_stat = os.lstat(candidate)
        except OSError as error:
            raise RuntimeError(f"failed to inspect target shard {candidate}: {error}") from error
        if not stat.S_ISREG(candidate_stat.st_mode):
            raise RuntimeError(f"target shard path is unsafe: {candidate}")
        actual_filenames.add(candidate.name)
    missing = sorted(expected_filenames - actual_filenames)
    unlisted = sorted(actual_filenames - expected_filenames)
    if missing:
        raise FileNotFoundError(f"target manifest lists missing shards: {missing!r}")
    if unlisted:
        raise RuntimeError(f"target directory contains unlisted shards: {unlisted!r}")
    for shard in shards:
        read_record(
            path.parent / shard.filename,
            expected=shard,
            expected_provenance=expected,
            verify_digest=True,
        )
    return VerifiedManifest(
        status=payload["status"],
        provenance=actual_provenance,
        shards=shards,
        digest=digest,
        directory=path.parent,
        manifest_path=path,
    )


class OrderedTargetWriter:
    """Concurrent preparation with publication serialized by sequence number."""

    def __init__(
        self,
        directory: Path,
        provenance: Provenance,
        *,
        max_pending: int = 4,
    ) -> None:
        self.directory = _absolute_without_symlinks(
            Path(directory), "ordered target directory"
        )
        self.manifest_path = self.directory / TARGET_MANIFEST_NAME
        if not isinstance(provenance, Provenance):
            raise TypeError("ordered writer provenance must be Provenance")
        self.provenance = provenance
        self.max_pending = _integer(max_pending, "max_pending", minimum=1)
        _validate_output_parent(self.manifest_path)
        stale = sorted(candidate.name for candidate in self.directory.glob("*.tmp"))
        if stale:
            raise FileExistsError(f"stale target temporary files exist: {stale!r}")
        if self.manifest_path.exists() or self.manifest_path.is_symlink():
            verified = verify_target_manifest(self.manifest_path, provenance)
            self._status = verified.status
            self._shards = list(verified.shards)
        else:
            unlisted = sorted(candidate.name for candidate in self.directory.glob("*.parquet"))
            if unlisted:
                raise RuntimeError(
                    f"target directory contains unlisted shards without manifest: {unlisted!r}"
                )
            _write_manifest_atomic(
                self.manifest_path,
                status="in_progress",
                provenance=provenance,
                shards=(),
            )
            self._status = "in_progress"
            self._shards: list[PublishedShard] = []
        self._next_sequence = len(self._shards)
        self._condition = threading.Condition(threading.RLock())
        self._claimed: set[int] = set()
        self._failure: BaseException | None = None

    def _raise_if_failed(self) -> None:
        if self._failure is not None:
            raise RuntimeError("ordered target writer failed") from self._failure

    def _poison(self, error: BaseException) -> None:
        with self._condition:
            if self._failure is None:
                self._failure = error
            self._condition.notify_all()

    def abort(self, error: BaseException) -> None:
        if not isinstance(error, BaseException):
            raise TypeError("ordered target writer abort reason must be an exception")
        self._poison(error)

    def publish(self, record: BF16TrajectoryRecord) -> PublishedShard:
        try:
            if not isinstance(record, BF16TrajectoryRecord):
                raise TypeError("ordered writer record must be BF16TrajectoryRecord")
            if not _same_provenance(record.provenance, self.provenance):
                raise RuntimeError("ordered writer record provenance mismatch")
            sequence = record.sequence_number
            with self._condition:
                self._raise_if_failed()
                if self._status == "complete":
                    raise RuntimeError("ordered target writer is already complete")
                if sequence < self._next_sequence:
                    raise FileExistsError(
                        f"refusing to overwrite already published sequence {sequence}"
                    )
                if sequence in self._claimed:
                    raise FileExistsError(f"target sequence {sequence} is already in flight")
                if sequence >= self._next_sequence + self.max_pending:
                    raise ValueError(
                        f"target sequence {sequence} exceeds bounded publication window "
                        f"[{self._next_sequence}, {self._next_sequence + self.max_pending})"
                    )
                self._claimed.add(sequence)

            destination = self.directory / shard_filename(record)
            metadata = _write_record_temporary(destination, record)
            with self._condition:
                while sequence != self._next_sequence and self._failure is None:
                    self._condition.wait()
                self._raise_if_failed()
                if self._shards and record.source_row <= self._shards[-1].source_row:
                    raise RuntimeError(
                        "ordered publication source rows must be strictly increasing"
                    )
                if any(
                    shard.trajectory_id == record.trajectory_id for shard in self._shards
                ):
                    raise RuntimeError("ordered publication trajectory_id collision")
                _publish_temporary(destination, metadata)
                proposed = (*self._shards, metadata)
                _write_manifest_atomic(
                    self.manifest_path,
                    status="in_progress",
                    provenance=self.provenance,
                    shards=proposed,
                )
                self._shards.append(metadata)
                self._next_sequence += 1
                self._claimed.remove(sequence)
                self._condition.notify_all()
                return metadata
        except BaseException as error:
            self._poison(error)
            if isinstance(error, FileExistsError):
                raise
            if isinstance(error, (TypeError, ValueError, RuntimeError)):
                raise
            raise RuntimeError(f"ordered target publication failed: {error}") from error

    def complete(self) -> VerifiedManifest:
        with self._condition:
            self._raise_if_failed()
            if self._claimed:
                raise RuntimeError(
                    f"cannot complete target manifest with in-flight sequences: {sorted(self._claimed)!r}"
                )
            if self._status == "complete":
                return verify_target_manifest(
                    self.manifest_path,
                    self.provenance,
                    require_complete=True,
                )
            _write_manifest_atomic(
                self.manifest_path,
                status="complete",
                provenance=self.provenance,
                shards=self._shards,
            )
            self._status = "complete"
        return verify_target_manifest(
            self.manifest_path,
            self.provenance,
            require_complete=True,
        )


def _read_published_shard(path: Path, expected: PublishedShard) -> BF16TrajectoryRecord:
    return read_record(
        path,
        expected=expected,
        expected_provenance=None,
        verify_digest=True,
    )


def iter_prefetched_targets(
    manifest: VerifiedManifest,
    bound: int,
    *,
    stats: PrefetchStats | None = None,
) -> Iterator[BF16TrajectoryRecord]:
    if not isinstance(manifest, VerifiedManifest):
        raise TypeError("prefetch manifest must be VerifiedManifest")
    if manifest.status != "complete":
        raise RuntimeError("prefetch requires a complete verified target manifest")
    limit = _integer(bound, "prefetch bound", minimum=1)
    if stats is None:
        stats = PrefetchStats()
    if not isinstance(stats, PrefetchStats):
        raise TypeError("prefetch stats must be PrefetchStats")
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=limit)
    pending: dict[int, concurrent.futures.Future[BF16TrajectoryRecord]] = {}
    next_submit = 0
    next_yield = 0
    failed = False

    def submit_one() -> bool:
        nonlocal next_submit
        if next_submit >= len(manifest.shards):
            return False
        shard = manifest.shards[next_submit]
        pending[next_submit] = executor.submit(
            _read_published_shard,
            manifest.directory / shard.filename,
            shard,
        )
        next_submit += 1
        stats.maximum_inflight = max(stats.maximum_inflight, len(pending))
        return True

    try:
        for _ in range(min(limit, len(manifest.shards))):
            submit_one()
        while pending:
            for future in tuple(pending.values()):
                if future.done() and future.exception() is not None:
                    raise future.exception()  # type: ignore[misc]
            next_future = pending[next_yield]
            if not next_future.done():
                unfinished = tuple(
                    future for future in pending.values() if not future.done()
                )
                if not unfinished:
                    continue
                completed, _ = concurrent.futures.wait(
                    unfinished,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for future in completed:
                    if future.exception() is not None:
                        raise future.exception()  # type: ignore[misc]
                continue
            record = next_future.result()
            if record.sequence_number != next_yield:
                raise RuntimeError(
                    f"prefetched target order drift: expected {next_yield}, "
                    f"got {record.sequence_number}"
                )
            del pending[next_yield]
            next_yield += 1
            submit_one()
            yield record
    except BaseException:
        failed = True
        raise
    finally:
        for future in pending.values():
            future.cancel()
        executor.shutdown(wait=not failed, cancel_futures=True)
        stats.executor_shutdown = True
