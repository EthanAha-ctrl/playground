#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from project01_student_data import (
    LogicalSequence,
    ReasoningTrainingStream,
    build_raw_training_sequence,
    pack_student_batch,
)


class FakeTokenizer:
    def bos_id(self) -> int:
        return 2

    def encode(self, text: str, *, out_type: type[int], add_bos: bool, add_eos: bool) -> list[int]:
        self.options = (out_type, add_bos, add_eos)
        return [4] * len(text)


def sequence(ids: list[int], *, special: frozenset[int] = frozenset({2})) -> LogicalSequence:
    mapping = np.arange(32, dtype=np.int64) + 100
    return LogicalSequence.from_student_ids(ids, mapping, special_student_ids=special)


class RawSequenceTests(unittest.TestCase):
    def test_raw_sequence_uses_bos_and_discards_tail(self) -> None:
        tokenizer = FakeTokenizer()
        mapping = np.arange(8000, dtype=np.int64) + 100
        result = build_raw_training_sequence(
            "x" * 5000,
            tokenizer,
            mapping,
            special_student_ids=frozenset({2}),
        )
        self.assertEqual(result.student_ids[0], 2)
        self.assertEqual(len(result.student_ids), 2048)
        self.assertEqual(result.positions.tolist(), list(range(2048)))
        self.assertEqual(tokenizer.options, (int, False, False))
        self.assertEqual(result.teacher_ids[0], 102)


class PackingTests(unittest.TestCase):
    def test_packed_sequences_restart_positions_and_never_cross(self) -> None:
        batch = pack_student_batch(
            [sequence([2, 4, 5]), sequence([2, 7])],
            phase="raw",
            max_tokens=8,
            remaining_eligible_budget=10,
        )
        self.assertEqual(batch.positions.tolist(), [0, 1, 2, 0, 1])
        self.assertEqual(batch.cu_seqlens.tolist(), [0, 3, 5])
        self.assertEqual(batch.sequence_ids.tolist(), [0, 0, 0, 1, 1])
        self.assertEqual(batch.valid_loss_mask.tolist(), [True] * 5)
        self.assertEqual(batch.eligible_positions, 3)

    def test_exact_budget_keeps_complete_context_and_masks_after_cutoff(self) -> None:
        batch = pack_student_batch(
            [sequence([2, 4, 2, 5, 6])],
            phase="reasoning",
            max_tokens=8,
            remaining_eligible_budget=2,
        )
        self.assertEqual(batch.student_ids.tolist(), [2, 4, 2, 5, 6])
        self.assertEqual(batch.valid_loss_mask.tolist(), [True, True, True, True, False])
        self.assertEqual(batch.eligible_positions, 2)

    def test_overflow_and_invalid_phase_fail_loudly(self) -> None:
        with self.assertRaisesRegex(ValueError, "physical token"):
            pack_student_batch(
                [sequence([2, 4, 5])],
                phase="raw",
                max_tokens=2,
                remaining_eligible_budget=2,
            )
        with self.assertRaisesRegex(ValueError, "phase"):
            pack_student_batch(
                [sequence([2, 4])],
                phase="mixed",
                max_tokens=8,
                remaining_eligible_budget=1,
            )


class ReasoningStreamTests(unittest.TestCase):
    def test_manifest_and_shards_are_verified_and_rows_are_ordered(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shard_dir = root / "trajectories"
            shard_dir.mkdir()
            records = [
                {"physical_row_index": 3, "student_replay_ids": [2, 4, 5], "eligible_count": 2},
                {"physical_row_index": 9, "student_replay_ids": [2, 6], "eligible_count": 1},
            ]
            encoded = "".join(json.dumps(row, sort_keys=True) + "\n" for row in records).encode()
            shard = shard_dir / "shard-00000.jsonl"
            shard.write_bytes(encoded)
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "status": "complete",
                        "eligible_count": 3,
                        "trajectory_dir": str(shard_dir),
                        "provenance": {"runtime": {"special_student_ids": [2]}},
                        "published_shards": [
                            {
                                "filename": shard.name,
                                "record_count": 2,
                                "size_bytes": len(encoded),
                                "sha256": hashlib.sha256(encoded).hexdigest(),
                            }
                        ],
                    }
                )
            )
            mapping = np.arange(8000, dtype=np.int64) + 100
            stream = ReasoningTrainingStream(manifest, mapping, required_eligible_positions=3)
            sequences = list(stream)
            self.assertEqual([seq.physical_row for seq in sequences], [3, 9])
            self.assertEqual(sequences[1].teacher_ids, (102, 106))

            tampered = bytearray(encoded)
            tampered[0] = ord("[")
            shard.write_bytes(tampered)
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                ReasoningTrainingStream(manifest, mapping, required_eligible_positions=3)

    def test_short_reservoir_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shard_dir = root / "trajectories"
            shard_dir.mkdir()
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "status": "complete",
                        "eligible_count": 2,
                        "trajectory_dir": str(shard_dir),
                        "provenance": {"runtime": {"special_student_ids": [2]}},
                        "published_shards": [],
                    }
                )
            )
            with self.assertRaisesRegex(RuntimeError, "capacity"):
                ReasoningTrainingStream(
                    manifest,
                    np.arange(8000, dtype=np.int64),
                    required_eligible_positions=3,
                )


if __name__ == "__main__":
    unittest.main()
