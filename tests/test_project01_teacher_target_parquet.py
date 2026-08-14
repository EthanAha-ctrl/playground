#!/usr/bin/env python3

from __future__ import annotations

import dataclasses
import inspect
import json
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
    TARGET_SHARD_SCHEMA_VERSION,
    LongTeacherTargetRecord,
    TeacherTargetManifest,
    load_teacher_target_manifest_strict,
    read_teacher_target_shard_strict,
    write_teacher_target_manifest_atomic,
    write_teacher_target_shard_atomic,
)


EXPECTED_ROUTER_TEACHER_LAYERS = tuple(range(2, 25, 2))
TEACHER_MODEL_REVISION = "94219734724fb6be94c2d5574333b499cf8cb632"
RUNTIME_COMMIT = "92c1041123ddd8b40ae6faf7eafabac71a4c0b34"
EXPECTED_MANIFEST_FIELDS = (
    "status",
    "profile_name",
    "teacher_model_revision",
    "runtime_commit",
    "shards",
)
EXPECTED_MANIFEST_JSON_KEYS = {
    "schema_version",
    *EXPECTED_MANIFEST_FIELDS,
}
EXPECTED_MANIFEST_LOADER_SIGNATURE = (
    ("path", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
    ("target_dir", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
    ("expected_profile_name", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
    (
        "expected_teacher_model_revision",
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.empty,
    ),
    ("expected_runtime_commit", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
    ("require_complete", inspect.Parameter.KEYWORD_ONLY, False),
    ("verification_workers", inspect.Parameter.KEYWORD_ONLY, 1),
)
EXPECTED_PARQUET_COLUMNS = (
    "schema_version",
    "codec",
    "physical_row_index",
    "token_count",
    "eligible_count",
    "token_ids",
    "valid_loss_mask",
    "eligible_mask",
    *(
        column
        for layer in EXPECTED_ROUTER_TEACHER_LAYERS
        for column in (
            f"router_l{layer:02d}_values",
            f"router_l{layer:02d}_scales",
        )
    ),
    "final_output_values",
    "final_output_scales",
)


def manifest_loader_signature_contract() -> tuple[tuple[str, object, object], ...]:
    return tuple(
        (parameter.name, parameter.kind, parameter.default)
        for parameter in inspect.signature(
            load_teacher_target_manifest_strict
        ).parameters.values()
    )


def require_ling_target_schema() -> None:
    mismatches: list[str] = []
    if tuple(target_parquet.ROUTER_TEACHER_LAYERS) != EXPECTED_ROUTER_TEACHER_LAYERS:
        mismatches.append(
            "router layers are "
            f"{tuple(target_parquet.ROUTER_TEACHER_LAYERS)!r}, expected "
            f"{EXPECTED_ROUTER_TEACHER_LAYERS!r}"
        )
    manifest_fields = tuple(
        field.name for field in dataclasses.fields(TeacherTargetManifest)
    )
    if manifest_fields != EXPECTED_MANIFEST_FIELDS:
        mismatches.append(
            f"manifest fields are {manifest_fields!r}, expected "
            f"{EXPECTED_MANIFEST_FIELDS!r}"
        )
    loader_signature = manifest_loader_signature_contract()
    if loader_signature != EXPECTED_MANIFEST_LOADER_SIGNATURE:
        mismatches.append(
            f"manifest loader signature is {loader_signature!r}, expected "
            f"{EXPECTED_MANIFEST_LOADER_SIGNATURE!r}"
        )
    if mismatches:
        raise AssertionError("Ling target schema mismatch: " + "; ".join(mismatches))


def fixture_record() -> LongTeacherTargetRecord:
    require_ling_target_schema()
    token_count = 3
    router_inputs = {
        layer: quantize_teacher_target_fp8(
            torch.arange(token_count * 1536, dtype=torch.float32).reshape(token_count, 1536)
            * (layer / 1000.0)
        )
        for layer in EXPECTED_ROUTER_TEACHER_LAYERS
    }
    final_output = quantize_teacher_target_fp8(
        torch.arange(token_count * 1536, dtype=torch.float32).reshape(token_count, 1536)
        * 0.031
    )
    return LongTeacherTargetRecord(
        physical_row_index=17,
        token_ids=torch.tensor([2, 4, 5], dtype=torch.int32),
        valid_loss_mask=torch.tensor([True, True, False]),
        eligible_mask=torch.tensor([True, True, True]),
        router_inputs=router_inputs,
        final_output=final_output,
    )


class TeacherTargetParquetTests(unittest.TestCase):
    def test_schema_identifies_router12_plus_final1_contract(self) -> None:
        self.assertEqual(TARGET_SHARD_SCHEMA_VERSION, 5)
        self.assertEqual(
            TARGET_CODEC,
            "scaled_fp8_e4m3fn_bf16_per_row_router12_final1_1536_v5",
        )

    def test_manifest_loader_only_accepts_ling_provenance_parameters(self) -> None:
        loader_signature = manifest_loader_signature_contract()
        self.assertEqual(
            loader_signature,
            EXPECTED_MANIFEST_LOADER_SIGNATURE,
            f"manifest loader signature is {loader_signature!r}, expected "
            f"{EXPECTED_MANIFEST_LOADER_SIGNATURE!r}",
        )

    def test_record_offload_owns_detached_cpu_tensor_copies(self) -> None:
        source = fixture_record()
        offloaded = target_parquet.offload_teacher_target_record_to_cpu(source)

        tensors = [
            offloaded.token_ids,
            offloaded.valid_loss_mask,
            offloaded.eligible_mask,
            *(
                tensor
                for layer in EXPECTED_ROUTER_TEACHER_LAYERS
                for tensor in (
                    offloaded.router_inputs[layer].values,
                    offloaded.router_inputs[layer].scales,
                )
            ),
            offloaded.final_output.values,
            offloaded.final_output.scales,
        ]
        self.assertTrue(all(tensor.device.type == "cpu" for tensor in tensors))
        self.assertTrue(all(not tensor.requires_grad for tensor in tensors))
        self.assertNotEqual(offloaded.token_ids.data_ptr(), source.token_ids.data_ptr())

    def test_record_rejects_non_ling_width_and_extra_router_layers(self) -> None:
        record = fixture_record()
        non_ling_width = quantize_teacher_target_fp8(
            torch.arange(record.token_count * 1535, dtype=torch.float32).reshape(
                record.token_count, 1535
            )
        )
        for label, mutation in (
            (
                "non-Ling router width",
                {
                    "router_inputs": {
                        **record.router_inputs,
                        2: non_ling_width,
                    }
                },
            ),
            ("non-Ling final width", {"final_output": non_ling_width}),
            (
                "legacy router layers 26/28/30",
                {
                    "router_inputs": {
                        **record.router_inputs,
                        26: record.router_inputs[24],
                        28: record.router_inputs[24],
                        30: record.router_inputs[24],
                    }
                },
            ),
        ):
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, "shape|router inputs"):
                    dataclasses.replace(record, **mutation)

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
                profile_name="ling_phase1",
                teacher_model_revision=TEACHER_MODEL_REVISION,
                runtime_commit=RUNTIME_COMMIT,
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
                    expected_profile_name="ling_phase1",
                    expected_teacher_model_revision=TEACHER_MODEL_REVISION,
                    expected_runtime_commit=RUNTIME_COMMIT,
                    require_complete=True,
                    verification_workers=4,
                )

            self.assertEqual(actual, expected)
            self.assertEqual(counts, {shard.filename: 1 for shard in shards})

    def test_prefetched_records_complete_out_of_order_and_yield_in_manifest_order(self) -> None:
        require_ling_target_schema()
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
            profile_name="ling_phase1",
            teacher_model_revision=TEACHER_MODEL_REVISION,
            runtime_commit=RUNTIME_COMMIT,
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
            self.assertTrue(torch.equal(actual.token_ids, expected.token_ids))
            self.assertTrue(torch.equal(actual.valid_loss_mask, expected.valid_loss_mask))
            self.assertTrue(torch.equal(actual.eligible_mask, expected.eligible_mask))
            self.assertEqual(
                tuple(actual.router_inputs),
                EXPECTED_ROUTER_TEACHER_LAYERS,
            )
            for layer in EXPECTED_ROUTER_TEACHER_LAYERS:
                self.assertTrue(
                    torch.equal(
                        actual.router_inputs[layer].values.view(torch.uint8),
                        expected.router_inputs[layer].values.view(torch.uint8),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        actual.router_inputs[layer].scales.view(torch.uint8),
                        expected.router_inputs[layer].scales.view(torch.uint8),
                    )
                )
            self.assertTrue(
                torch.equal(
                    actual.final_output.values.view(torch.uint8),
                    expected.final_output.values.view(torch.uint8),
                )
            )
            self.assertTrue(
                torch.equal(
                    actual.final_output.scales.view(torch.uint8),
                    expected.final_output.scales.view(torch.uint8),
                )
            )

    def test_file_is_one_uncompressed_nondictionary_row_group_with_literal_schema(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "row.parquet"
            write_teacher_target_shard_atomic(path, fixture_record())
            parquet = pq.ParquetFile(path)
            self.assertEqual(parquet.num_row_groups, 1)
            self.assertEqual(parquet.metadata.num_rows, 1)
            self.assertEqual(
                tuple(parquet.schema_arrow.names),
                EXPECTED_PARQUET_COLUMNS,
            )
            self.assertEqual(parquet.schema_arrow.field("codec").type.__str__(), "string")
            self.assertEqual(parquet.read(columns=["codec"])["codec"][0].as_py(), TARGET_CODEC)
            row_group = parquet.metadata.row_group(0)
            for index in range(row_group.num_columns):
                column = row_group.column(index)
                self.assertEqual(column.compression, "UNCOMPRESSED")
                self.assertNotIn("RLE_DICTIONARY", column.encodings)

    def test_manifest_json_has_exact_v7_schema_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shard = write_teacher_target_shard_atomic(
                root / "row-17.parquet", fixture_record()
            )
            manifest_path = root / "targets.json"
            manifest = TeacherTargetManifest(
                status="complete",
                profile_name="ling_phase1",
                teacher_model_revision=TEACHER_MODEL_REVISION,
                runtime_commit=RUNTIME_COMMIT,
                shards=(shard,),
            )
            write_teacher_target_manifest_atomic(manifest_path, manifest)

            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(set(payload), EXPECTED_MANIFEST_JSON_KEYS)
            self.assertEqual(payload["schema_version"], 7)
            self.assertEqual(payload["status"], "complete")
            self.assertEqual(payload["profile_name"], "ling_phase1")
            self.assertEqual(
                payload["teacher_model_revision"],
                TEACHER_MODEL_REVISION,
            )
            self.assertEqual(payload["runtime_commit"], RUNTIME_COMMIT)
            self.assertEqual(payload["shards"], [dataclasses.asdict(shard)])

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
                profile_name="ling_phase1",
                teacher_model_revision=TEACHER_MODEL_REVISION,
                runtime_commit=RUNTIME_COMMIT,
                shards=(first, second),
            )
            write_teacher_target_manifest_atomic(manifest_path, expected)
            actual = load_teacher_target_manifest_strict(
                manifest_path,
                target_dir=root,
                expected_profile_name="ling_phase1",
                expected_teacher_model_revision=TEACHER_MODEL_REVISION,
                expected_runtime_commit=RUNTIME_COMMIT,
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
                    expected_profile_name="ling_phase1",
                    expected_teacher_model_revision=TEACHER_MODEL_REVISION,
                    expected_runtime_commit=RUNTIME_COMMIT,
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
                profile_name="ling_phase1",
                teacher_model_revision=TEACHER_MODEL_REVISION,
                runtime_commit=RUNTIME_COMMIT,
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
                    expected_profile_name="ling_phase1",
                    expected_teacher_model_revision=TEACHER_MODEL_REVISION,
                    expected_runtime_commit=RUNTIME_COMMIT,
                )

            (root / "row-23.parquet").unlink()
            (root / "row-23.parquet.tmp").write_bytes(b"partial")
            with self.assertRaisesRegex(FileExistsError, "temporary"):
                load_teacher_target_manifest_strict(
                    manifest_path,
                    target_dir=root,
                    expected_profile_name="ling_phase1",
                    expected_teacher_model_revision=TEACHER_MODEL_REVISION,
                    expected_runtime_commit=RUNTIME_COMMIT,
                )

    def test_manifest_rejects_teacher_and_runtime_provenance_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            listed = write_teacher_target_shard_atomic(
                root / "row-17.parquet", fixture_record()
            )
            manifest_path = root / "targets.json"
            manifest = TeacherTargetManifest(
                status="complete",
                profile_name="ling_phase1",
                teacher_model_revision=TEACHER_MODEL_REVISION,
                runtime_commit=RUNTIME_COMMIT,
                shards=(listed,),
            )
            write_teacher_target_manifest_atomic(manifest_path, manifest)

            for expected_teacher_revision, expected_runtime_commit, pattern in (
                ("0" * 40, RUNTIME_COMMIT, "teacher model revision"),
                (TEACHER_MODEL_REVISION, "0" * 40, "runtime commit"),
            ):
                with self.assertRaisesRegex(RuntimeError, pattern):
                    load_teacher_target_manifest_strict(
                        manifest_path,
                        target_dir=root,
                        expected_profile_name="ling_phase1",
                        expected_teacher_model_revision=expected_teacher_revision,
                        expected_runtime_commit=expected_runtime_commit,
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
                    profile_name="ling_phase1",
                    teacher_model_revision=TEACHER_MODEL_REVISION,
                    runtime_commit=RUNTIME_COMMIT,
                    shards=(first, earlier),
                ).validate()

            manifest_path = root / "targets.json"
            manifest_path.with_suffix(".json.tmp").write_bytes(b"partial")
            with self.assertRaisesRegex(FileExistsError, "stale"):
                write_teacher_target_manifest_atomic(
                    manifest_path,
                    TeacherTargetManifest(
                        status="in_progress",
                        profile_name="ling_phase1",
                        teacher_model_revision=TEACHER_MODEL_REVISION,
                        runtime_commit=RUNTIME_COMMIT,
                        shards=(first,),
                    ),
                )


if __name__ == "__main__":
    unittest.main()
