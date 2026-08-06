from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from collect_project01_teacher_pca import (
    CollectorPaths,
    PCACollectionState,
    initialize_collection,
    parse_cli,
    publish_collection_state,
)

from project01_teacher_pca import (
    LOGICAL_BATCH_TOKENS,
    MAX_LOGICAL_SEQUENCES,
    MAX_DOCUMENT_TOKENS,
    PCA_LAYERS,
    RAW_STAGE_TARGET,
    REASONING_STAGE_TARGET,
    STAGE_COUNT,
    allocate_stage_quotas,
    build_raw_sequence,
    build_raw_stages,
    pack_raw_sequences,
    select_reasoning_records,
    split_reasoning_fit_stages,
)


class _FakeTokenizer:
    def __init__(self, encoded: dict[str, list[int]], pieces: dict[int, str]) -> None:
        self._encoded = encoded
        self._pieces = pieces

    def bos_id(self) -> int:
        return 2

    def eos_id(self) -> int:
        return 1

    def encode(self, text: str, *, out_type: type[int], add_bos: bool, add_eos: bool) -> list[int]:
        if out_type is not int or add_bos or add_eos:
            raise AssertionError("raw encoding must request integer IDs without automatic BOS/EOS")
        return list(self._encoded[text])

    def id_to_piece(self, token_id: int) -> str:
        return self._pieces[token_id]


class RawPolicyTests(unittest.TestCase):
    def test_fixed_budget_and_hamilton_stage_quotas(self) -> None:
        self.assertEqual(RAW_STAGE_TARGET, 3_000_000)
        self.assertEqual(REASONING_STAGE_TARGET, 500_000)
        self.assertEqual(STAGE_COUNT, 5)
        self.assertEqual(MAX_DOCUMENT_TOKENS, 2_048)
        self.assertEqual(LOGICAL_BATCH_TOKENS, 4_096)
        self.assertEqual(PCA_LAYERS, tuple(range(2, 31, 2)))
        self.assertEqual(
            allocate_stage_quotas(),
            {
                "cosmopedia_v2": 44_888,
                "dclm_edu": 1_594_414,
                "finemath": 50_873,
                "fineweb_edu": 1_062_943,
                "infimm_webmath": 59_850,
                "stack_edu": 187_032,
            },
        )

    def test_raw_sequence_has_one_bos_no_eos_exact_mapping_and_dynamic_mask(self) -> None:
        student = _FakeTokenizer(
            {"alpha": [4, 5, 1, 6]},
            {1: "<eos>", 2: "<bos>", 4: "a", 5: "<special>", 6: "b"},
        )
        gemma = _FakeTokenizer(
            {},
            {1: "<eos>", 2: "<bos>", 10: "a", 11: "<special>", 12: "b"},
        )
        mapping = np.asarray([0, 1, 2, 3, 10, 11, 12], dtype=np.int32)

        sequence = build_raw_sequence(
            "alpha",
            student,
            gemma,
            mapping,
            frozenset({1, 2, 5}),
        )

        self.assertIsNotNone(sequence)
        assert sequence is not None
        self.assertEqual(sequence.student_ids.tolist(), [2, 4, 5, 1, 6])
        self.assertEqual(sequence.teacher_ids.tolist(), [2, 10, 11, 1, 12])
        self.assertEqual(sequence.eligible_mask.tolist(), [False, True, False, False, True])
        self.assertEqual(sequence.student_ids.tolist().count(2), 1)

    def test_empty_tokenization_is_skipped_and_long_document_tail_is_discarded(self) -> None:
        long_ids = list(range(4, 4 + 2_100))
        pieces = {1: "<eos>", 2: "<bos>", **{token_id: f"p{token_id}" for token_id in long_ids}}
        student = _FakeTokenizer({"": [], "long": long_ids}, pieces)
        gemma = _FakeTokenizer({}, pieces)
        mapping = np.arange(max(long_ids) + 1, dtype=np.int32)

        self.assertIsNone(
            build_raw_sequence("", student, gemma, mapping, frozenset({1, 2}))
        )
        sequence = build_raw_sequence(
            "long", student, gemma, mapping, frozenset({1, 2})
        )
        assert sequence is not None
        self.assertEqual(len(sequence.student_ids), 2_048)
        self.assertEqual(sequence.student_ids[0], 2)
        self.assertEqual(sequence.student_ids[-1], long_ids[2_046])

    def test_piece_mapping_mismatch_is_fatal(self) -> None:
        student = _FakeTokenizer({"x": [4]}, {2: "<bos>", 4: "x"})
        gemma = _FakeTokenizer({}, {2: "<bos>", 8: "y"})
        mapping = np.asarray([0, 1, 2, 3, 8], dtype=np.int32)
        with self.assertRaisesRegex(RuntimeError, "piece mapping mismatch"):
            build_raw_sequence("x", student, gemma, mapping, frozenset({2}))


class PackingTests(unittest.TestCase):
    @staticmethod
    def _sequence(ids: list[int]):
        pieces = {token_id: str(token_id) for token_id in set(ids) | {2}}
        student = _FakeTokenizer({"doc": ids}, pieces)
        gemma = _FakeTokenizer({}, pieces)
        mapping = np.arange(max(pieces) + 1, dtype=np.int32)
        sequence = build_raw_sequence("doc", student, gemma, mapping, frozenset({2}))
        assert sequence is not None
        return sequence

    def test_positions_restart_and_documents_have_disjoint_sequence_ids(self) -> None:
        batches = list(
            pack_raw_sequences(
                [self._sequence([4, 5]), self._sequence([6])],
                capacity=5,
            )
        )
        self.assertEqual(len(batches), 1)
        batch = batches[0]
        self.assertEqual(batch.student_ids.tolist(), [2, 4, 5, 2, 6])
        self.assertEqual(batch.positions.tolist(), [0, 1, 2, 0, 1])
        self.assertEqual(batch.sequence_ids.tolist(), [0, 0, 0, 1, 1])
        self.assertEqual(batch.document_lengths, (3, 2))

    def test_fewer_than_two_remaining_slots_dispatches_before_next_document(self) -> None:
        batches = list(
            pack_raw_sequences(
                [self._sequence([4, 5, 6]), self._sequence([7])],
                capacity=4,
            )
        )
        self.assertEqual([batch.document_lengths for batch in batches], [(4,), (2,)])
        self.assertEqual(batches[1].sequence_ids.tolist(), [0, 0])

    def test_document_prefix_fills_remaining_capacity_and_tail_never_resumes(self) -> None:
        batches = list(
            pack_raw_sequences(
                [self._sequence([4, 5]), self._sequence([6, 7, 8, 9])],
                capacity=6,
            )
        )
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].student_ids.tolist(), [2, 4, 5, 2, 6, 7])
        self.assertNotIn(8, batches[0].student_ids)
        self.assertNotIn(9, batches[0].student_ids)

    def test_65th_document_starts_a_new_llama_sequence_batch(self) -> None:
        sequence = self._sequence([4])
        batches = list(
            pack_raw_sequences(
                [sequence] * (MAX_LOGICAL_SEQUENCES + 1),
                capacity=LOGICAL_BATCH_TOKENS,
            )
        )
        self.assertEqual([len(batch.document_lengths) for batch in batches], [64, 1])
        self.assertEqual(int(batches[0].sequence_ids.max()), 63)
        self.assertEqual(batches[1].sequence_ids.tolist(), [0, 0])


class RawStageSelectionTests(unittest.TestCase):
    def test_source_quotas_boundary_replay_and_heldout_are_exact(self) -> None:
        encoded = {
            "a0": [4, 5, 6, 7],
            "b0": [8, 9],
            "a1": [10, 11, 12],
            "b1": [13, 14, 15],
            "a2": [16, 17],
            "b2": [18, 19],
        }
        pieces = {1: "<eos>", 2: "<bos>", **{token: f"p{token}" for ids in encoded.values() for token in ids}}
        student = _FakeTokenizer(encoded, pieces)
        gemma = _FakeTokenizer({}, pieces)
        mapping = np.arange(20, dtype=np.int32)
        rows = [
            ("a", "a0", "r0"),
            ("b", "b0", "r1"),
            ("a", "a1", "r2"),
            ("b", "b1", "r3"),
            ("a", "a2", "r4"),
            ("b", "b2", "r5"),
        ]

        selection = build_raw_stages(
            lambda: iter(rows),
            student,
            gemma,
            mapping,
            frozenset({1, 2}),
            stage_quotas={"a": 3, "b": 2},
            heldout_quotas={"a": 1, "b": 1},
            stage_count=2,
            capacity=5,
        )

        self.assertEqual(
            [sum(int(batch.eligible_mask.sum()) for batch in stage) for stage in selection.stages],
            [5, 5],
        )
        self.assertEqual(sum(int(batch.eligible_mask.sum()) for batch in selection.heldout), 2)
        stage0_token4 = sum(
            int(batch.eligible_mask[batch.student_ids == 4].sum()) for batch in selection.stages[0]
        )
        stage1_token4 = sum(
            int(batch.eligible_mask[batch.student_ids == 4].sum()) for batch in selection.stages[1]
        )
        self.assertEqual((stage0_token4, stage1_token4), (1, 0))
        selected_stage0 = {
            int(token)
            for batch in selection.stages[0]
            for token in batch.student_ids[batch.eligible_mask]
        }
        selected_stage1 = {
            int(token)
            for batch in selection.stages[1]
            for token in batch.student_ids[batch.eligible_mask]
        }
        self.assertTrue(selected_stage0.isdisjoint(selected_stage1))
        self.assertEqual(selection.source_stage_counts, ({"a": 3, "b": 2}, {"a": 3, "b": 2}))
        self.assertEqual(selection.source_heldout_counts, {"a": 1, "b": 1})


class ReasoningSelectionTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path]:
        trajectory_dir = root / "trajectories"
        trajectory_dir.mkdir()
        counts = {
            "shard-00000.jsonl": [4, 6, 3],
            "shard-00001.jsonl": [2, 5, 7],
        }
        published = []
        for filename, record_counts in counts.items():
            path = trajectory_dir / filename
            with path.open("w", encoding="utf-8") as output:
                for record_index, count in enumerate(record_counts):
                    record = {
                        "student_replay_ids": list(range(10, 10 + count)),
                        "eligible_count": count,
                        "physical_row_index": record_index,
                    }
                    output.write(json.dumps(record, separators=(",", ":")) + "\n")
            published.append(
                {
                    "filename": filename,
                    "record_count": len(record_counts),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "size_bytes": path.stat().st_size,
                }
            )
        manifest = {
            "schema_version": 1,
            "status": "complete",
            "provenance_sha256": "a" * 64,
            "published_shards": published,
        }
        manifest_path = root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest_path, trajectory_dir

    def test_digest_sorted_shard_round_robin_and_disjoint_exact_masks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path, trajectory_dir = self._fixture(Path(temporary))
            selection = select_reasoning_records(
                manifest_path,
                trajectory_dir,
                frozenset(),
                fit_target=7,
                heldout_target=4,
                enforce_live_contract=False,
            )

        self.assertEqual(
            [(record.shard, record.record_index) for record in selection.fit],
            [
                ("shard-00000.jsonl", 2),
                ("shard-00001.jsonl", 0),
                ("shard-00000.jsonl", 0),
            ],
        )
        self.assertEqual([record.selected_eligible_count for record in selection.fit], [3, 2, 2])
        self.assertEqual(
            [(record.shard, record.record_index) for record in selection.heldout],
            [("shard-00001.jsonl", 1)],
        )
        self.assertEqual(selection.heldout[0].selected_eligible_count, 4)
        self.assertEqual(selection.fit_eligible_count, 7)
        self.assertEqual(selection.fit_pre_mask_eligible_count, 9)
        self.assertEqual(selection.heldout_eligible_count, 4)
        self.assertEqual(selection.heldout_pre_mask_eligible_count, 5)
        self.assertTrue(
            set((record.shard, record.record_index) for record in selection.fit).isdisjoint(
                (record.shard, record.record_index) for record in selection.heldout
            )
        )

    def test_manifest_hash_or_record_eligible_count_drift_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path, trajectory_dir = self._fixture(root)
            shard = trajectory_dir / "shard-00000.jsonl"
            shard.write_bytes(shard.read_bytes() + b" ")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                select_reasoning_records(
                    manifest_path,
                    trajectory_dir,
                    frozenset(),
                    fit_target=1,
                    heldout_target=1,
                    enforce_live_contract=False,
                )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path, trajectory_dir = self._fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            shard = trajectory_dir / "shard-00000.jsonl"
            records = [json.loads(line) for line in shard.read_text(encoding="utf-8").splitlines()]
            records[2]["eligible_count"] += 1
            shard.write_text(
                "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records),
                encoding="utf-8",
            )
            manifest["published_shards"][0]["sha256"] = hashlib.sha256(shard.read_bytes()).hexdigest()
            manifest["published_shards"][0]["size_bytes"] = shard.stat().st_size
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "eligible_count mismatch"):
                select_reasoning_records(
                    manifest_path,
                    trajectory_dir,
                    frozenset(),
                    fit_target=1,
                    heldout_target=1,
                    enforce_live_contract=False,
                )

    def test_fit_masks_split_into_exact_disjoint_stages_with_boundary_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path, trajectory_dir = self._fixture(Path(temporary))
            selection = select_reasoning_records(
                manifest_path,
                trajectory_dir,
                frozenset(),
                fit_target=13,
                heldout_target=2,
                enforce_live_contract=False,
            )
            stages = split_reasoning_fit_stages(
                selection,
                stage_target=4,
                stage_count=2,
            )

        self.assertEqual(
            [sum(record.selected_eligible_count for record in stage) for stage in stages],
            [4, 4],
        )
        first_origins = {(record.shard, record.record_index) for record in stages[0]}
        second_origins = {(record.shard, record.record_index) for record in stages[1]}
        shared = first_origins & second_origins
        self.assertTrue(shared)
        for origin in shared:
            first = next(record for record in stages[0] if (record.shard, record.record_index) == origin)
            second = next(record for record in stages[1] if (record.shard, record.record_index) == origin)
            self.assertFalse(bool(np.any(first.eligible_mask & second.eligible_mask)))


class CollectorStateTests(unittest.TestCase):
    def test_new_run_is_exclusive_and_resume_verifies_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths = CollectorPaths.for_root(Path(temporary), smoke=True)
            state = initialize_collection(paths, "a" * 64, resume=False)
            self.assertEqual(state.status, "running")
            self.assertEqual(state.stage_index, 0)
            with self.assertRaises(FileExistsError):
                initialize_collection(paths, "a" * 64, resume=False)
            resumed = initialize_collection(paths, "a" * 64, resume=True)
            self.assertEqual(resumed, state)
            with self.assertRaisesRegex(RuntimeError, "provenance"):
                initialize_collection(paths, "b" * 64, resume=True)

    def test_atomic_publication_refuses_stale_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths = CollectorPaths.for_root(Path(temporary), smoke=True)
            state = initialize_collection(paths, "a" * 64, resume=False)
            stale = paths.state_path.with_name(paths.state_path.name + ".tmp")
            stale.write_text("stale", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "temporary"):
                publish_collection_state(paths, state)

    def test_cli_accepts_only_new_resume_or_smoke(self) -> None:
        self.assertEqual(parse_cli([]), (False, False))
        self.assertEqual(parse_cli(["--resume"]), (True, False))
        self.assertEqual(parse_cli(["--smoke"]), (False, True))
        for argv in (["--resume", "--smoke"], ["--unknown"], ["value"]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit):
                    parse_cli(argv)

    def test_state_rejects_invalid_counts_before_publication(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths = CollectorPaths.for_root(Path(temporary), smoke=True)
            state = initialize_collection(paths, "a" * 64, resume=False)
            invalid = PCACollectionState(
                provenance_sha256=state.provenance_sha256,
                status="running",
                stage_index=1,
                raw_eligible_count=2_999_999,
                reasoning_eligible_count=500_000,
                raw_batch_cursor=0,
                reasoning_slice_cursor=0,
            )
            with self.assertRaisesRegex(RuntimeError, "stage count"):
                publish_collection_state(paths, invalid)


if __name__ == "__main__":
    unittest.main()
