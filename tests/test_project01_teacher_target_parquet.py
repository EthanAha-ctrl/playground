#!/usr/bin/env python3

from __future__ import annotations

import dataclasses
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import pyarrow.parquet as pq
import torch

import project01_teacher_target_parquet as target_parquet

from project01_teacher_target_fp8 import quantize_teacher_target_fp8
from project01_teacher_target_parquet import (
    TARGET_CODEC,
    LongTeacherTargetRecord,
    TeacherTargetManifest,
    load_teacher_target_manifest_strict,
    read_teacher_target_shard_strict,
    write_teacher_target_manifest_atomic,
    write_teacher_target_shard_atomic,
)


TEACHER_LAYERS = tuple(range(2, 31, 2))


def fixture_record() -> LongTeacherTargetRecord:
    token_count = 3
    hidden = {
        layer: quantize_teacher_target_fp8(
            torch.arange(token_count * 768, dtype=torch.float32).reshape(token_count, 768)
            * (layer / 1000.0)
        )
        for layer in TEACHER_LAYERS
    }
    logits = quantize_teacher_target_fp8(
        torch.linspace(-4.0, 5.0, token_count * 8000, dtype=torch.float32).reshape(
            token_count, 8000
        )
    )
    return LongTeacherTargetRecord(
        physical_row_index=17,
        student_ids=torch.tensor([2, 4, 5], dtype=torch.int32),
        teacher_ids=torch.tensor([102, 104, 105], dtype=torch.int32),
        valid_loss_mask=torch.tensor([True, True, False]),
        eligible_mask=torch.tensor([False, True, True]),
        projected_hidden=hidden,
        logits_8k=logits,
    )


class TeacherTargetParquetTests(unittest.TestCase):
    def test_record_offload_owns_detached_cpu_tensor_copies(self) -> None:
        source = fixture_record()
        offloaded = target_parquet.offload_teacher_target_record_to_cpu(source)

        tensors = [
            offloaded.student_ids,
            offloaded.teacher_ids,
            offloaded.valid_loss_mask,
            offloaded.eligible_mask,
            offloaded.logits_8k.values,
            offloaded.logits_8k.scales,
            *(
                tensor
                for layer in TEACHER_LAYERS
                for tensor in (
                    offloaded.projected_hidden[layer].values,
                    offloaded.projected_hidden[layer].scales,
                )
            ),
        ]
        self.assertTrue(all(tensor.device.type == "cpu" for tensor in tensors))
        self.assertTrue(all(not tensor.requires_grad for tensor in tensors))
        self.assertNotEqual(offloaded.student_ids.data_ptr(), source.student_ids.data_ptr())
        self.assertNotEqual(
            offloaded.logits_8k.values.data_ptr(), source.logits_8k.values.data_ptr()
        )
    def test_parallel_manifest_verification_hashes_each_shard_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shards = tuple(
                write_teacher_target_shard_atomic(
                    root / f"row-{row}.parquet",
                    dataclasses.replace(fixture_record(), physical_row_index=row),
                )
                for row in (17, 23, 29, 31)
            )
            manifest_path = root / "targets.json"
            expected = TeacherTargetManifest(
                status="complete",
                profile_name="local_100m",
                deferred_manifest_sha256="a" * 64,
                shards=shards,
            )
            write_teacher_target_manifest_atomic(manifest_path, expected)
            original = target_parquet._sha256_file
            counts: dict[str, int] = {}
            lock = threading.Lock()

            def counting_sha(path):
                with lock:
                    counts[Path(path).name] = counts.get(Path(path).name, 0) + 1
                return original(path)

            with mock.patch(
                "project01_teacher_target_parquet._sha256_file",
                side_effect=counting_sha,
            ):
                actual = load_teacher_target_manifest_strict(
                    manifest_path,
                    target_dir=root,
                    expected_profile_name="local_100m",
                    expected_deferred_manifest_sha256="a" * 64,
                    require_complete=True,
                    verification_workers=4,
                )

            self.assertEqual(actual, expected)
            self.assertEqual(counts, {shard.filename: 1 for shard in shards})

    def test_prefetched_records_complete_out_of_order_and_yield_in_manifest_order(self) -> None:
        shards = tuple(
            target_parquet.TeacherTargetShardMetadata(
                filename=f"row-{row}.parquet",
                physical_row_index=row,
                token_count=3,
                eligible_count=1,
                size_bytes=100,
                sha256=f"{row:064x}",
            )
            for row in (1, 2, 3, 4)
        )
        manifest = TeacherTargetManifest(
            status="complete",
            profile_name="local_100m",
            deferred_manifest_sha256="a" * 64,
            shards=shards,
        )
        completion_order: list[int] = []
        active = 0
        maximum_active = 0
        lock = threading.Lock()

        def delayed_read(path, *, expected_metadata, verify_digest):
            nonlocal active, maximum_active
            self.assertFalse(verify_digest)
            row = expected_metadata.physical_row_index
            with lock:
                active += 1
                maximum_active = max(maximum_active, active)
            time.sleep(0.01 * (5 - row))
            with lock:
                active -= 1
                completion_order.append(row)
            return dataclasses.replace(fixture_record(), physical_row_index=row)

        stats = target_parquet.TeacherTargetPrefetchStats()
        with tempfile.TemporaryDirectory() as temporary, mock.patch(
            "project01_teacher_target_parquet.read_teacher_target_shard_strict",
            side_effect=delayed_read,
        ):
            records = list(
                target_parquet.iter_teacher_target_shards_prefetched(
                    manifest,
                    target_dir=Path(temporary),
                    reader_workers=4,
                    max_prefetched_records=4,
                    stats=stats,
                )
            )

        self.assertGreaterEqual(maximum_active, 2)
        self.assertNotEqual(completion_order, [1, 2, 3, 4])
        self.assertEqual([record.physical_row_index for record in records], [1, 2, 3, 4])
        self.assertEqual(stats.maximum_inflight_records, 4)

    def test_temporary_shard_is_invisible_until_explicit_publication(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "row-000000017.parquet"
            metadata = target_parquet.write_teacher_target_shard_temporary(
                path, fixture_record()
            )
            temporary_path = path.with_suffix(".parquet.tmp")
            self.assertFalse(path.exists())
            self.assertTrue(temporary_path.is_file())

            target_parquet.publish_teacher_target_shard_temporary(path, metadata)

            self.assertTrue(path.is_file())
            self.assertFalse(temporary_path.exists())
            target_parquet.verify_teacher_target_shard_metadata(path, metadata)

    def test_round_trip_preserves_raw_fp8_bf16_ids_and_masks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "row-000000017.parquet"
            expected = fixture_record()
            metadata = write_teacher_target_shard_atomic(path, expected)
            actual = read_teacher_target_shard_strict(path, expected_metadata=metadata)

            self.assertEqual(actual.physical_row_index, 17)
            self.assertTrue(torch.equal(actual.student_ids, expected.student_ids))
            self.assertTrue(torch.equal(actual.teacher_ids, expected.teacher_ids))
            self.assertTrue(torch.equal(actual.valid_loss_mask, expected.valid_loss_mask))
            self.assertTrue(torch.equal(actual.eligible_mask, expected.eligible_mask))
            for layer in TEACHER_LAYERS:
                self.assertTrue(
                    torch.equal(
                        actual.projected_hidden[layer].values.view(torch.uint8),
                        expected.projected_hidden[layer].values.view(torch.uint8),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        actual.projected_hidden[layer].scales.view(torch.uint8),
                        expected.projected_hidden[layer].scales.view(torch.uint8),
                    )
                )
            self.assertTrue(
                torch.equal(
                    actual.logits_8k.values.view(torch.uint8),
                    expected.logits_8k.values.view(torch.uint8),
                )
            )
            self.assertTrue(
                torch.equal(
                    actual.logits_8k.scales.view(torch.uint8),
                    expected.logits_8k.scales.view(torch.uint8),
                )
            )

    def test_file_is_one_uncompressed_nondictionary_row_group_with_literal_schema(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "row.parquet"
            write_teacher_target_shard_atomic(path, fixture_record())
            parquet = pq.ParquetFile(path)
            self.assertEqual(parquet.num_row_groups, 1)
            self.assertEqual(parquet.metadata.num_rows, 1)
            self.assertEqual(parquet.schema_arrow.field("codec").type.__str__(), "string")
            self.assertEqual(parquet.read(columns=["codec"])["codec"][0].as_py(), TARGET_CODEC)
            row_group = parquet.metadata.row_group(0)
            for index in range(row_group.num_columns):
                column = row_group.column(index)
                self.assertEqual(column.compression, "UNCOMPRESSED")
                self.assertNotIn("RLE_DICTIONARY", column.encodings)

    def test_stale_temporary_and_published_corruption_fail_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stale_path = root / "stale.parquet"
            stale_path.with_suffix(".parquet.tmp").write_bytes(b"partial")
            with self.assertRaisesRegex(FileExistsError, "stale"):
                write_teacher_target_shard_atomic(stale_path, fixture_record())

            path = root / "row.parquet"
            metadata = write_teacher_target_shard_atomic(path, fixture_record())
            payload = bytearray(path.read_bytes())
            payload[len(payload) // 2] ^= 0x01
            path.write_bytes(payload)
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                read_teacher_target_shard_strict(path, expected_metadata=metadata)

    def test_manifest_resume_verifies_every_published_shard(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first_record = fixture_record()
            second_record = dataclasses.replace(first_record, physical_row_index=23)
            first = write_teacher_target_shard_atomic(root / "row-17.parquet", first_record)
            second = write_teacher_target_shard_atomic(root / "row-23.parquet", second_record)
            manifest_path = root / "targets.json"
            expected = TeacherTargetManifest(
                status="complete",
                profile_name="local_100m",
                deferred_manifest_sha256="a" * 64,
                shards=(first, second),
            )
            write_teacher_target_manifest_atomic(manifest_path, expected)
            actual = load_teacher_target_manifest_strict(
                manifest_path,
                target_dir=root,
                expected_profile_name="local_100m",
                expected_deferred_manifest_sha256="a" * 64,
                require_complete=True,
            )
            self.assertEqual(actual, expected)

            payload = bytearray((root / second.filename).read_bytes())
            payload[len(payload) // 2] ^= 0x01
            (root / second.filename).write_bytes(payload)
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                load_teacher_target_manifest_strict(
                    manifest_path,
                    target_dir=root,
                    expected_profile_name="local_100m",
                    expected_deferred_manifest_sha256="a" * 64,
                )

    def test_manifest_resume_rejects_unlisted_final_or_temporary_shards(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            listed = write_teacher_target_shard_atomic(
                root / "row-17.parquet", fixture_record()
            )
            manifest_path = root / "targets.json"
            manifest = TeacherTargetManifest(
                status="in_progress",
                profile_name="local_100m",
                deferred_manifest_sha256="a" * 64,
                shards=(listed,),
            )
            write_teacher_target_manifest_atomic(manifest_path, manifest)
            write_teacher_target_shard_atomic(
                root / "row-23.parquet",
                dataclasses.replace(fixture_record(), physical_row_index=23),
            )
            with self.assertRaisesRegex(RuntimeError, "unlisted"):
                load_teacher_target_manifest_strict(
                    manifest_path,
                    target_dir=root,
                    expected_profile_name="local_100m",
                    expected_deferred_manifest_sha256="a" * 64,
                )

            (root / "row-23.parquet").unlink()
            (root / "row-23.parquet.tmp").write_bytes(b"partial")
            with self.assertRaisesRegex(FileExistsError, "temporary"):
                load_teacher_target_manifest_strict(
                    manifest_path,
                    target_dir=root,
                    expected_profile_name="local_100m",
                    expected_deferred_manifest_sha256="a" * 64,
                )

    def test_manifest_rejects_reordered_shards_and_stale_temporary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = fixture_record()
            first = write_teacher_target_shard_atomic(root / "row-17.parquet", record)
            earlier = dataclasses.replace(first, filename="row-03.parquet", physical_row_index=3)
            with self.assertRaisesRegex(ValueError, "physical rows"):
                TeacherTargetManifest(
                    status="complete",
                    profile_name="local_100m",
                    deferred_manifest_sha256="a" * 64,
                    shards=(first, earlier),
                ).validate()

            manifest_path = root / "targets.json"
            manifest_path.with_suffix(".json.tmp").write_bytes(b"partial")
            with self.assertRaisesRegex(FileExistsError, "stale"):
                write_teacher_target_manifest_atomic(
                    manifest_path,
                    TeacherTargetManifest(
                        status="in_progress",
                        profile_name="local_100m",
                        deferred_manifest_sha256="a" * 64,
                        shards=(first,),
                    ),
                )


if __name__ == "__main__":
    unittest.main()
