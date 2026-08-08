#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from project01_deferred_long import (
    DeferredLongManifest,
    DeferredLongRow,
    deferred_long_row_from_sequence,
    load_deferred_manifest_strict,
    write_deferred_manifest_atomic,
)
from project01_student_data import LogicalSequence


def row(index: int) -> DeferredLongRow:
    digit = format(index % 16, "x")
    return DeferredLongRow(
        physical_row_index=index,
        token_count=9000 + index,
        eligible_count=8000 + index,
        student_ids_sha256=digit * 64,
        valid_loss_mask_sha256=format((index + 1) % 16, "x") * 64,
    )


def manifest(*rows: DeferredLongRow) -> DeferredLongManifest:
    return DeferredLongManifest(
        status="complete",
        profile_name="local_100m",
        config_sha256="a" * 64,
        source_sha256="b" * 64,
        rows=rows,
    )


class DeferredLongManifestTests(unittest.TestCase):
    def test_row_hashes_use_literal_little_endian_ids_and_uint8_mask(self) -> None:
        student_ids = (2,) + (4,) * 8192
        valid_mask = (True,) * 8192 + (False,)
        sequence = LogicalSequence(
            student_ids=student_ids,
            teacher_ids=(102,) + (104,) * 8192,
            eligible_mask=(False,) + (True,) * 8192,
            valid_loss_mask=valid_mask,
            physical_row=7,
        )
        result = deferred_long_row_from_sequence(sequence)
        self.assertEqual(result.physical_row_index, 7)
        self.assertEqual(result.token_count, 8193)
        self.assertEqual(result.eligible_count, 8191)
        self.assertEqual(
            result.student_ids_sha256,
            hashlib.sha256(np.asarray(student_ids, dtype="<i4").tobytes()).hexdigest(),
        )
        self.assertEqual(
            result.valid_loss_mask_sha256,
            hashlib.sha256(np.asarray(valid_mask, dtype=np.uint8).tobytes()).hexdigest(),
        )

    def test_atomic_round_trip_preserves_strict_row_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "deferred.json"
            expected = manifest(row(3), row(9))
            write_deferred_manifest_atomic(path, expected)
            loaded = load_deferred_manifest_strict(
                path,
                expected_profile_name="local_100m",
                expected_config_sha256="a" * 64,
                expected_source_sha256="b" * 64,
                require_complete=True,
            )
            self.assertEqual(loaded, expected)
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_stale_temporary_file_is_fatal_for_write_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "deferred.json"
            temporary_path = path.with_suffix(".json.tmp")
            temporary_path.write_bytes(b"partial")
            with self.assertRaisesRegex(FileExistsError, "stale"):
                write_deferred_manifest_atomic(path, manifest(row(3)))
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "stale"):
                load_deferred_manifest_strict(
                    path,
                    expected_profile_name="local_100m",
                    expected_config_sha256="a" * 64,
                    expected_source_sha256="b" * 64,
                )

    def test_duplicate_or_regressing_physical_rows_are_fatal(self) -> None:
        with self.assertRaisesRegex(ValueError, "physical rows"):
            manifest(row(9), row(9)).validate()
        with self.assertRaisesRegex(ValueError, "physical rows"):
            manifest(row(9), row(3)).validate()

    def test_profile_config_and_source_drift_are_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "deferred.json"
            write_deferred_manifest_atomic(path, manifest(row(3)))
            for keyword, value, message in (
                ("expected_profile_name", "server_350m", "profile"),
                ("expected_config_sha256", "c" * 64, "config"),
                ("expected_source_sha256", "d" * 64, "source"),
            ):
                arguments = {
                    "expected_profile_name": "local_100m",
                    "expected_config_sha256": "a" * 64,
                    "expected_source_sha256": "b" * 64,
                }
                arguments[keyword] = value
                with self.assertRaisesRegex(RuntimeError, message):
                    load_deferred_manifest_strict(path, **arguments)


if __name__ == "__main__":
    unittest.main()
