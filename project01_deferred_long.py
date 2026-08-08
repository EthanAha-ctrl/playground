#!/usr/bin/env python3
"""Atomic deterministic manifest for deferred Project01 long trajectories."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from project01_student_data import LogicalSequence


DEFERRED_MANIFEST_SCHEMA_VERSION = 1
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def _validate_sha256(value: str, name: str) -> None:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")


@dataclasses.dataclass(frozen=True)
class DeferredLongRow:
    physical_row_index: int
    token_count: int
    eligible_count: int
    student_ids_sha256: str
    valid_loss_mask_sha256: str

    def validate(self) -> None:
        if self.physical_row_index < 0:
            raise ValueError("deferred physical row index must be nonnegative")
        if self.token_count <= 8_192 or self.token_count > 131_072:
            raise ValueError("deferred token count must be within [8193, 131072]")
        if self.eligible_count <= 0 or self.eligible_count > self.token_count:
            raise ValueError("deferred eligible count must be within [1, token_count]")
        _validate_sha256(self.student_ids_sha256, "student_ids_sha256")
        _validate_sha256(self.valid_loss_mask_sha256, "valid_loss_mask_sha256")


@dataclasses.dataclass(frozen=True)
class DeferredLongManifest:
    status: str
    profile_name: str
    config_sha256: str
    source_sha256: str
    rows: tuple[DeferredLongRow, ...]

    def validate(self) -> None:
        if self.status not in {"in_progress", "complete"}:
            raise ValueError(f"invalid deferred manifest status: {self.status!r}")
        if not isinstance(self.profile_name, str) or not self.profile_name:
            raise ValueError("deferred manifest profile_name must be nonempty")
        _validate_sha256(self.config_sha256, "config_sha256")
        _validate_sha256(self.source_sha256, "source_sha256")
        last_row = -1
        for item in self.rows:
            if not isinstance(item, DeferredLongRow):
                raise TypeError("deferred manifest rows must be DeferredLongRow values")
            item.validate()
            if item.physical_row_index <= last_row:
                raise ValueError("deferred physical rows must be strictly increasing")
            last_row = item.physical_row_index


def deferred_long_row_from_sequence(sequence: LogicalSequence) -> DeferredLongRow:
    if not isinstance(sequence, LogicalSequence):
        raise TypeError("deferred row source must be a LogicalSequence")
    if sequence.physical_row is None or sequence.physical_row < 0:
        raise ValueError("deferred logical sequence requires a nonnegative physical row")
    if len(sequence.student_ids) <= 8_192:
        raise ValueError("deferred logical sequence must contain more than 8,192 tokens")
    student_bytes = np.asarray(sequence.student_ids, dtype="<i4").tobytes()
    valid_bytes = np.asarray(sequence.valid_loss_mask, dtype=np.uint8).tobytes()
    result = DeferredLongRow(
        physical_row_index=sequence.physical_row,
        token_count=len(sequence.student_ids),
        eligible_count=sequence.eligible_count,
        student_ids_sha256=hashlib.sha256(student_bytes).hexdigest(),
        valid_loss_mask_sha256=hashlib.sha256(valid_bytes).hexdigest(),
    )
    result.validate()
    return result


def _temporary_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".tmp")


def write_deferred_manifest_atomic(path: Path, manifest: DeferredLongManifest) -> None:
    path = Path(path)
    temporary = _temporary_path(path)
    if temporary.exists():
        raise FileExistsError(f"stale deferred-manifest temporary file exists: {temporary}")
    manifest.validate()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": DEFERRED_MANIFEST_SCHEMA_VERSION,
        "status": manifest.status,
        "profile_name": manifest.profile_name,
        "config_sha256": manifest.config_sha256,
        "source_sha256": manifest.source_sha256,
        "rows": [dataclasses.asdict(item) for item in manifest.rows],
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


def load_deferred_manifest_strict(
    path: Path,
    *,
    expected_profile_name: str,
    expected_config_sha256: str,
    expected_source_sha256: str,
    require_complete: bool = False,
) -> DeferredLongManifest:
    path = Path(path)
    temporary = _temporary_path(path)
    if temporary.exists():
        raise FileExistsError(f"stale deferred-manifest temporary file exists: {temporary}")
    if not path.is_file():
        raise FileNotFoundError(f"deferred manifest is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_keys = {
        "schema_version",
        "status",
        "profile_name",
        "config_sha256",
        "source_sha256",
        "rows",
    }
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise RuntimeError("deferred manifest top-level schema is invalid")
    if payload["schema_version"] != DEFERRED_MANIFEST_SCHEMA_VERSION:
        raise RuntimeError("deferred manifest schema version is unsupported")
    if payload["profile_name"] != expected_profile_name:
        raise RuntimeError("deferred manifest profile mismatch")
    if payload["config_sha256"] != expected_config_sha256:
        raise RuntimeError("deferred manifest config SHA-256 mismatch")
    if payload["source_sha256"] != expected_source_sha256:
        raise RuntimeError("deferred manifest source SHA-256 mismatch")
    rows_payload = payload["rows"]
    row_fields = {field.name for field in dataclasses.fields(DeferredLongRow)}
    if not isinstance(rows_payload, list) or any(
        not isinstance(item, dict) or set(item) != row_fields for item in rows_payload
    ):
        raise RuntimeError("deferred manifest row schema is invalid")
    manifest = DeferredLongManifest(
        status=payload["status"],
        profile_name=payload["profile_name"],
        config_sha256=payload["config_sha256"],
        source_sha256=payload["source_sha256"],
        rows=tuple(DeferredLongRow(**item) for item in rows_payload),
    )
    manifest.validate()
    if require_complete and manifest.status != "complete":
        raise RuntimeError("deferred manifest is not complete")
    return manifest
