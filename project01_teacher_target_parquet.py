#!/usr/bin/env python3
"""Strict scaled-FP8 Parquet shards for Project01 long teacher targets."""

from __future__ import annotations

import dataclasses
import concurrent.futures
import hashlib
import json
import os
import re
from collections import deque
from pathlib import Path
from typing import Mapping

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from project01_teacher_target_fp8 import FP8_DTYPE, ScaledFP8Tensor


TARGET_SHARD_SCHEMA_VERSION = 1
TARGET_CODEC = "scaled_fp8_e4m3fn_bf16_per_row_v1"
TEACHER_LAYERS = tuple(range(2, 31, 2))
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclasses.dataclass(frozen=True)
class LongTeacherTargetRecord:
    physical_row_index: int
    student_ids: torch.Tensor
    teacher_ids: torch.Tensor
    valid_loss_mask: torch.Tensor
    eligible_mask: torch.Tensor
    projected_hidden: Mapping[int, ScaledFP8Tensor]
    logits_8k: ScaledFP8Tensor

    def __post_init__(self) -> None:
        if self.physical_row_index < 0:
            raise ValueError("teacher-target physical row index must be nonnegative")
        if self.student_ids.ndim != 1 or self.student_ids.dtype != torch.int32:
            raise TypeError("teacher-target student_ids must be one-dimensional int32")
        token_count = self.student_ids.numel()
        if token_count <= 0:
            raise ValueError("teacher-target record must contain at least one token")
        if self.teacher_ids.shape != (token_count,) or self.teacher_ids.dtype != torch.int32:
            raise TypeError("teacher-target teacher_ids must be one-dimensional int32")
        for name, mask in (
            ("valid_loss_mask", self.valid_loss_mask),
            ("eligible_mask", self.eligible_mask),
        ):
            if mask.shape != (token_count,) or mask.dtype != torch.bool:
                raise TypeError(f"teacher-target {name} must be one-dimensional bool")
        if set(self.projected_hidden) != set(TEACHER_LAYERS):
            raise ValueError("teacher-target projected_hidden must contain layers 2,4,...,30")
        for layer in TEACHER_LAYERS:
            target = self.projected_hidden[layer]
            if not isinstance(target, ScaledFP8Tensor) or target.shape != (token_count, 768):
                raise ValueError(
                    f"teacher-target hidden layer {layer} must have shape ({token_count}, 768)"
                )
        if not isinstance(self.logits_8k, ScaledFP8Tensor):
            raise TypeError("teacher-target logits_8k must be a ScaledFP8Tensor")
        if self.logits_8k.shape != (token_count, 8_000):
            raise ValueError(
                f"teacher-target logits must have shape ({token_count}, 8000)"
            )
        devices = {
            self.student_ids.device,
            self.teacher_ids.device,
            self.valid_loss_mask.device,
            self.eligible_mask.device,
            self.logits_8k.device,
            *(self.projected_hidden[layer].device for layer in TEACHER_LAYERS),
        }
        if len(devices) != 1:
            raise ValueError("all teacher-target record tensors must share one device")

    @property
    def token_count(self) -> int:
        return self.student_ids.numel()

    @property
    def eligible_count(self) -> int:
        return int((self.eligible_mask & self.valid_loss_mask).sum().item())


@dataclasses.dataclass(frozen=True)
class TeacherTargetShardMetadata:
    filename: str
    physical_row_index: int
    token_count: int
    eligible_count: int
    size_bytes: int
    sha256: str

    def validate(self) -> None:
        if not isinstance(self.filename, str) or Path(self.filename).name != self.filename:
            raise ValueError("teacher-target shard filename must be a basename")
        if self.physical_row_index < 0 or self.token_count <= 0:
            raise ValueError("teacher-target shard scalar metadata is invalid")
        if self.eligible_count < 0 or self.eligible_count > self.token_count:
            raise ValueError("teacher-target shard eligible_count is invalid")
        if self.size_bytes <= 0:
            raise ValueError("teacher-target shard size must be positive")
        if not isinstance(self.sha256, str) or _SHA256_PATTERN.fullmatch(self.sha256) is None:
            raise ValueError("teacher-target shard SHA-256 is invalid")


@dataclasses.dataclass(frozen=True)
class TeacherTargetManifest:
    status: str
    profile_name: str
    deferred_manifest_sha256: str
    shards: tuple[TeacherTargetShardMetadata, ...]

    def validate(self) -> None:
        if self.status not in {"in_progress", "complete"}:
            raise ValueError(f"invalid teacher-target manifest status: {self.status!r}")
        if not isinstance(self.profile_name, str) or not self.profile_name:
            raise ValueError("teacher-target manifest profile_name must be nonempty")
        if (
            not isinstance(self.deferred_manifest_sha256, str)
            or _SHA256_PATTERN.fullmatch(self.deferred_manifest_sha256) is None
        ):
            raise ValueError("teacher-target deferred manifest SHA-256 is invalid")
        last_row = -1
        filenames: set[str] = set()
        for shard in self.shards:
            if not isinstance(shard, TeacherTargetShardMetadata):
                raise TypeError("teacher-target manifest shards have the wrong type")
            shard.validate()
            if shard.physical_row_index <= last_row:
                raise ValueError("teacher-target physical rows must be strictly increasing")
            if shard.filename in filenames:
                raise ValueError("teacher-target shard filenames must be unique")
            filenames.add(shard.filename)
            last_row = shard.physical_row_index


def _owned_cpu_copy(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to(device="cpu", copy=True).contiguous()


def _offload_scaled_fp8_to_cpu(target: ScaledFP8Tensor) -> ScaledFP8Tensor:
    return ScaledFP8Tensor(
        values=_owned_cpu_copy(target.values),
        scales=_owned_cpu_copy(target.scales),
    )


def offload_teacher_target_record_to_cpu(
    record: LongTeacherTargetRecord,
) -> LongTeacherTargetRecord:
    if not isinstance(record, LongTeacherTargetRecord):
        raise TypeError("record must be a LongTeacherTargetRecord")
    return LongTeacherTargetRecord(
        physical_row_index=record.physical_row_index,
        student_ids=_owned_cpu_copy(record.student_ids),
        teacher_ids=_owned_cpu_copy(record.teacher_ids),
        valid_loss_mask=_owned_cpu_copy(record.valid_loss_mask),
        eligible_mask=_owned_cpu_copy(record.eligible_mask),
        projected_hidden={
            layer: _offload_scaled_fp8_to_cpu(record.projected_hidden[layer])
            for layer in TEACHER_LAYERS
        },
        logits_8k=_offload_scaled_fp8_to_cpu(record.logits_8k),
    )


def _binary_tensor(tensor: torch.Tensor) -> bytes:
    return tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def _int32_binary(tensor: torch.Tensor) -> bytes:
    return np.asarray(tensor.detach().cpu().numpy(), dtype="<i4").tobytes()


def _mask_binary(tensor: torch.Tensor) -> bytes:
    return np.asarray(tensor.detach().cpu().numpy(), dtype=np.uint8).tobytes()


def _schema() -> pa.Schema:
    fields = [
        pa.field("schema_version", pa.int32()),
        pa.field("codec", pa.string()),
        pa.field("physical_row_index", pa.int64()),
        pa.field("token_count", pa.int32()),
        pa.field("eligible_count", pa.int32()),
        pa.field("student_ids", pa.binary()),
        pa.field("teacher_ids", pa.binary()),
        pa.field("valid_loss_mask", pa.binary()),
        pa.field("eligible_mask", pa.binary()),
    ]
    for layer in TEACHER_LAYERS:
        fields.extend(
            [
                pa.field(f"hidden_l{layer:02d}_values", pa.binary()),
                pa.field(f"hidden_l{layer:02d}_scales", pa.binary()),
            ]
        )
    fields.extend(
        [
            pa.field("logits_8k_values", pa.binary()),
            pa.field("logits_8k_scales", pa.binary()),
        ]
    )
    return pa.schema(fields)


def _record_table(record: LongTeacherTargetRecord) -> pa.Table:
    payload: dict[str, list[object]] = {
        "schema_version": [TARGET_SHARD_SCHEMA_VERSION],
        "codec": [TARGET_CODEC],
        "physical_row_index": [record.physical_row_index],
        "token_count": [record.token_count],
        "eligible_count": [record.eligible_count],
        "student_ids": [_int32_binary(record.student_ids)],
        "teacher_ids": [_int32_binary(record.teacher_ids)],
        "valid_loss_mask": [_mask_binary(record.valid_loss_mask)],
        "eligible_mask": [_mask_binary(record.eligible_mask)],
    }
    for layer in TEACHER_LAYERS:
        target = record.projected_hidden[layer]
        payload[f"hidden_l{layer:02d}_values"] = [_binary_tensor(target.values)]
        payload[f"hidden_l{layer:02d}_scales"] = [_binary_tensor(target.scales)]
    payload["logits_8k_values"] = [_binary_tensor(record.logits_8k.values)]
    payload["logits_8k_scales"] = [_binary_tensor(record.logits_8k.scales)]
    return pa.Table.from_pydict(payload, schema=_schema())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _temporary_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".tmp")


def verify_teacher_target_shard_metadata(
    path: Path,
    metadata: TeacherTargetShardMetadata,
) -> None:
    verify_teacher_target_shard_stat(path, metadata)
    if _sha256_file(path) != metadata.sha256:
        raise RuntimeError("teacher-target shard SHA-256 mismatch")


def verify_teacher_target_shard_stat(
    path: Path,
    metadata: TeacherTargetShardMetadata,
) -> None:
    path = Path(path)
    metadata.validate()
    temporary = _temporary_path(path)
    if temporary.exists():
        raise FileExistsError(f"stale teacher-target temporary file exists: {temporary}")
    if not path.is_file():
        raise FileNotFoundError(f"teacher-target shard is missing: {path}")
    if path.name != metadata.filename:
        raise RuntimeError("teacher-target shard filename mismatch")
    if path.stat().st_size != metadata.size_bytes:
        raise RuntimeError("teacher-target shard size mismatch")


def write_teacher_target_manifest_atomic(
    path: Path,
    manifest: TeacherTargetManifest,
) -> None:
    path = Path(path)
    temporary = _temporary_path(path)
    if temporary.exists():
        raise FileExistsError(f"stale teacher-target manifest temporary file exists: {temporary}")
    manifest.validate()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": TARGET_SHARD_SCHEMA_VERSION,
        "status": manifest.status,
        "profile_name": manifest.profile_name,
        "deferred_manifest_sha256": manifest.deferred_manifest_sha256,
        "shards": [dataclasses.asdict(shard) for shard in manifest.shards],
    }
    encoded = (
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    with temporary.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def load_teacher_target_manifest_strict(
    path: Path,
    *,
    target_dir: Path,
    expected_profile_name: str,
    expected_deferred_manifest_sha256: str,
    require_complete: bool = False,
    verification_workers: int = 1,
) -> TeacherTargetManifest:
    path = Path(path)
    temporary = _temporary_path(path)
    if temporary.exists():
        raise FileExistsError(f"stale teacher-target manifest temporary file exists: {temporary}")
    if not path.is_file():
        raise FileNotFoundError(f"teacher-target manifest is missing: {path}")
    target_dir = Path(target_dir)
    if not target_dir.is_dir():
        raise FileNotFoundError(f"teacher-target directory is missing: {target_dir}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_keys = {
        "schema_version",
        "status",
        "profile_name",
        "deferred_manifest_sha256",
        "shards",
    }
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise RuntimeError("teacher-target manifest top-level schema is invalid")
    if payload["schema_version"] != TARGET_SHARD_SCHEMA_VERSION:
        raise RuntimeError("teacher-target manifest schema version is unsupported")
    if payload["profile_name"] != expected_profile_name:
        raise RuntimeError("teacher-target manifest profile mismatch")
    if payload["deferred_manifest_sha256"] != expected_deferred_manifest_sha256:
        raise RuntimeError("teacher-target deferred manifest SHA-256 mismatch")
    shard_fields = {field.name for field in dataclasses.fields(TeacherTargetShardMetadata)}
    shards_payload = payload["shards"]
    if not isinstance(shards_payload, list) or any(
        not isinstance(item, dict) or set(item) != shard_fields for item in shards_payload
    ):
        raise RuntimeError("teacher-target manifest shard schema is invalid")
    manifest = TeacherTargetManifest(
        status=payload["status"],
        profile_name=payload["profile_name"],
        deferred_manifest_sha256=payload["deferred_manifest_sha256"],
        shards=tuple(TeacherTargetShardMetadata(**item) for item in shards_payload),
    )
    manifest.validate()
    stale_temporaries = sorted(path.name for path in target_dir.glob("*.parquet.tmp"))
    if stale_temporaries:
        raise FileExistsError(
            "stale teacher-target shard temporary files exist: "
            f"{stale_temporaries}"
        )
    expected_filenames = {shard.filename for shard in manifest.shards}
    actual_filenames = {path.name for path in target_dir.glob("*.parquet")}
    unlisted_filenames = sorted(actual_filenames - expected_filenames)
    if unlisted_filenames:
        raise RuntimeError(
            "teacher-target directory contains unlisted published shards: "
            f"{unlisted_filenames}"
        )
    missing_filenames = sorted(expected_filenames - actual_filenames)
    if missing_filenames:
        raise FileNotFoundError(
            "teacher-target manifest lists missing shards: "
            f"{missing_filenames}"
        )
    if require_complete and manifest.status != "complete":
        raise RuntimeError("teacher-target manifest is not complete")
    if type(verification_workers) is not int or verification_workers <= 0:
        raise ValueError("verification_workers must be a positive integer")
    shard_iterator = iter(manifest.shards)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=verification_workers)
    pending: set[concurrent.futures.Future] = set()

    def submit_one() -> bool:
        try:
            shard = next(shard_iterator)
        except StopIteration:
            return False
        pending.add(
            executor.submit(
                verify_teacher_target_shard_metadata,
                target_dir / shard.filename,
                shard,
            )
        )
        return True

    try:
        for _ in range(verification_workers):
            if not submit_one():
                break
        while pending:
            completed, _ = concurrent.futures.wait(
                pending,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in completed:
                pending.remove(future)
                future.result()
                submit_one()
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
    return manifest


def write_teacher_target_shard_temporary(
    path: Path,
    record: LongTeacherTargetRecord,
) -> TeacherTargetShardMetadata:
    path = Path(path)
    temporary = _temporary_path(path)
    if temporary.exists():
        raise FileExistsError(f"stale teacher-target temporary file exists: {temporary}")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite teacher-target shard: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    table = _record_table(record)
    pq.write_table(
        table,
        temporary,
        row_group_size=1,
        compression="NONE",
        use_dictionary=False,
        write_statistics=False,
    )
    file_descriptor = os.open(temporary, os.O_RDONLY)
    try:
        os.fsync(file_descriptor)
    finally:
        os.close(file_descriptor)
    metadata = TeacherTargetShardMetadata(
        filename=path.name,
        physical_row_index=record.physical_row_index,
        token_count=record.token_count,
        eligible_count=record.eligible_count,
        size_bytes=temporary.stat().st_size,
        sha256=_sha256_file(temporary),
    )
    metadata.validate()
    return metadata


def publish_teacher_target_shard_temporary(
    path: Path,
    metadata: TeacherTargetShardMetadata,
) -> None:
    path = Path(path)
    temporary = _temporary_path(path)
    metadata.validate()
    if path.exists():
        raise FileExistsError(f"refusing to overwrite teacher-target shard: {path}")
    if not temporary.is_file():
        raise FileNotFoundError(f"teacher-target temporary shard is missing: {temporary}")
    if path.name != metadata.filename:
        raise RuntimeError("teacher-target temporary filename mismatch")
    if temporary.stat().st_size != metadata.size_bytes:
        raise RuntimeError("teacher-target temporary size mismatch")
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def write_teacher_target_shard_atomic(
    path: Path,
    record: LongTeacherTargetRecord,
) -> TeacherTargetShardMetadata:
    metadata = write_teacher_target_shard_temporary(path, record)
    publish_teacher_target_shard_temporary(path, metadata)
    return metadata


def _decode_fp8(payload: bytes, rows: int, columns: int) -> torch.Tensor:
    expected = rows * columns
    if len(payload) != expected:
        raise RuntimeError(f"FP8 payload has {len(payload)} bytes, expected {expected}")
    raw = torch.frombuffer(bytearray(payload), dtype=torch.uint8).clone()
    return raw.view(FP8_DTYPE).reshape(rows, columns)


def _decode_bf16(payload: bytes, rows: int) -> torch.Tensor:
    expected = rows * 2
    if len(payload) != expected:
        raise RuntimeError(f"BF16 scale payload has {len(payload)} bytes, expected {expected}")
    return torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).clone().reshape(rows, 1)


def _decode_int32(payload: bytes, rows: int) -> torch.Tensor:
    if len(payload) != rows * 4:
        raise RuntimeError("int32 token payload has the wrong byte length")
    array = np.frombuffer(payload, dtype="<i4").copy()
    return torch.from_numpy(array)


def _decode_mask(payload: bytes, rows: int) -> torch.Tensor:
    if len(payload) != rows:
        raise RuntimeError("mask payload has the wrong byte length")
    array = np.frombuffer(payload, dtype=np.uint8).copy()
    if np.any((array != 0) & (array != 1)):
        raise RuntimeError("mask payload contains a value outside {0,1}")
    return torch.from_numpy(array).bool()


def read_teacher_target_shard_strict(
    path: Path,
    *,
    expected_metadata: TeacherTargetShardMetadata | None = None,
    verify_digest: bool = True,
) -> LongTeacherTargetRecord:
    path = Path(path)
    temporary = _temporary_path(path)
    if temporary.exists():
        raise FileExistsError(f"stale teacher-target temporary file exists: {temporary}")
    if not path.is_file():
        raise FileNotFoundError(f"teacher-target shard is missing: {path}")
    if expected_metadata is not None:
        if verify_digest:
            verify_teacher_target_shard_metadata(path, expected_metadata)
        else:
            verify_teacher_target_shard_stat(path, expected_metadata)

    parquet = pq.ParquetFile(path)
    if parquet.schema_arrow != _schema():
        raise RuntimeError("teacher-target Parquet schema is invalid")
    if parquet.num_row_groups != 1 or parquet.metadata.num_rows != 1:
        raise RuntimeError("teacher-target Parquet must contain exactly one row group and one row")
    row_group = parquet.metadata.row_group(0)
    for index in range(row_group.num_columns):
        column = row_group.column(index)
        if column.compression != "UNCOMPRESSED" or "RLE_DICTIONARY" in column.encodings:
            raise RuntimeError("teacher-target Parquet compression/dictionary contract is invalid")
    payload = parquet.read().to_pydict()
    scalar = {name: values[0] for name, values in payload.items()}
    if scalar["schema_version"] != TARGET_SHARD_SCHEMA_VERSION:
        raise RuntimeError("teacher-target shard schema version is unsupported")
    if scalar["codec"] != TARGET_CODEC:
        raise RuntimeError("teacher-target shard codec is unsupported")
    token_count = scalar["token_count"]
    if not isinstance(token_count, int) or token_count <= 0:
        raise RuntimeError("teacher-target token_count is invalid")
    hidden = {
        layer: ScaledFP8Tensor(
            values=_decode_fp8(scalar[f"hidden_l{layer:02d}_values"], token_count, 768),
            scales=_decode_bf16(scalar[f"hidden_l{layer:02d}_scales"], token_count),
        )
        for layer in TEACHER_LAYERS
    }
    record = LongTeacherTargetRecord(
        physical_row_index=scalar["physical_row_index"],
        student_ids=_decode_int32(scalar["student_ids"], token_count),
        teacher_ids=_decode_int32(scalar["teacher_ids"], token_count),
        valid_loss_mask=_decode_mask(scalar["valid_loss_mask"], token_count),
        eligible_mask=_decode_mask(scalar["eligible_mask"], token_count),
        projected_hidden=hidden,
        logits_8k=ScaledFP8Tensor(
            values=_decode_fp8(scalar["logits_8k_values"], token_count, 8_000),
            scales=_decode_bf16(scalar["logits_8k_scales"], token_count),
        ),
    )
    if scalar["eligible_count"] != record.eligible_count:
        raise RuntimeError("teacher-target eligible_count mismatch")
    if expected_metadata is not None and (
        record.physical_row_index != expected_metadata.physical_row_index
        or record.token_count != expected_metadata.token_count
        or record.eligible_count != expected_metadata.eligible_count
    ):
        raise RuntimeError("teacher-target shard scalar metadata mismatch")
    return record


@dataclasses.dataclass
class TeacherTargetPrefetchStats:
    maximum_inflight_records: int = 0


def iter_teacher_target_shards_prefetched(
    manifest: TeacherTargetManifest,
    *,
    target_dir: Path,
    reader_workers: int,
    max_prefetched_records: int,
    stats: TeacherTargetPrefetchStats,
):
    manifest.validate()
    if type(reader_workers) is not int or reader_workers <= 0:
        raise ValueError("reader_workers must be a positive integer")
    if type(max_prefetched_records) is not int or max_prefetched_records <= 0:
        raise ValueError("max_prefetched_records must be a positive integer")
    if reader_workers > max_prefetched_records:
        raise ValueError("reader workers exceed the prefetch bound")
    if not isinstance(stats, TeacherTargetPrefetchStats):
        raise TypeError("stats must be a TeacherTargetPrefetchStats")
    target_dir = Path(target_dir)
    shard_iterator = iter(manifest.shards)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=reader_workers)
    pending: deque[concurrent.futures.Future] = deque()

    def submit_one() -> bool:
        try:
            shard = next(shard_iterator)
        except StopIteration:
            return False
        pending.append(
            executor.submit(
                read_teacher_target_shard_strict,
                target_dir / shard.filename,
                expected_metadata=shard,
                verify_digest=False,
            )
        )
        stats.maximum_inflight_records = max(
            stats.maximum_inflight_records,
            len(pending),
        )
        return True

    try:
        for _ in range(max_prefetched_records):
            if not submit_one():
                break
        while pending:
            for future in pending:
                if future.done() and future.exception() is not None:
                    raise future.exception()
            record = pending.popleft().result()
            for future in pending:
                if future.done() and future.exception() is not None:
                    raise future.exception()
            submit_one()
            yield record
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
