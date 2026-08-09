#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import threading
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from project01_student_data import (
    LogicalSequence,
    ReasoningTrainingStream,
    STATIC_BUCKET_TOKENS,
    build_raw_training_sequence,
    pack_student_batch,
    pack_static_student_bucket,
    route_reasoning_sequences,
    select_static_bucket,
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


class ReasoningRoutingTests(unittest.TestCase):
    def test_short_boundary_and_long_deferral_are_literal(self) -> None:
        short = sequence([4] * 8192)
        long = sequence([5] * 8193)
        short = LogicalSequence(**{**short.__dict__, "physical_row": 3})
        long = LogicalSequence(**{**long.__dict__, "physical_row": 9})

        routed = route_reasoning_sequences(
            [short, long],
            remaining_eligible_budget=20_000,
        )

        self.assertEqual([item.physical_row for item in routed.short], [3])
        self.assertEqual([item.physical_row for item in routed.deferred], [9])
        self.assertEqual(routed.accepted_eligible_positions, 16_385)

    def test_exact_budget_masks_complete_long_context_before_classification(self) -> None:
        long = sequence([2, 4, 5, 6] + [2] * 8189)
        long = LogicalSequence(**{**long.__dict__, "physical_row": 11})

        routed = route_reasoning_sequences([long], remaining_eligible_budget=2)

        self.assertEqual(routed.short, ())
        self.assertEqual(len(routed.deferred), 1)
        self.assertEqual(len(routed.deferred[0].student_ids), 8193)
        self.assertEqual(routed.deferred[0].valid_loss_mask[:4], (True, True, True, False))
        self.assertFalse(any(routed.deferred[0].valid_loss_mask[4:]))
        self.assertEqual(routed.accepted_eligible_positions, 2)

    def test_deferred_rows_must_remain_strictly_ordered(self) -> None:
        first = sequence([4] * 8193)
        second = sequence([5] * 8193)
        first = LogicalSequence(**{**first.__dict__, "physical_row": 9})
        second = LogicalSequence(**{**second.__dict__, "physical_row": 7})

        with self.assertRaisesRegex(ValueError, "physical rows"):
            route_reasoning_sequences(
                [first, second],
                remaining_eligible_budget=20_000,
            )


class StaticBucketPackingTests(unittest.TestCase):
    def test_smallest_fitting_bucket_is_mandatory(self) -> None:
        self.assertEqual(STATIC_BUCKET_TOKENS, (8192, 16384, 32768, 65536, 131072))
        self.assertEqual(select_static_bucket(1), 8192)
        self.assertEqual(select_static_bucket(8192), 8192)
        self.assertEqual(select_static_bucket(8193), 16384)
        self.assertEqual(select_static_bucket(131072), 131072)
        with self.assertRaisesRegex(ValueError, "bucket"):
            select_static_bucket(131073)

    def test_static_pack_has_64_slots_restarted_positions_and_false_dummy_masks(self) -> None:
        batch = pack_static_student_bucket(
            [sequence([2, 4, 5]), sequence([2, 7])],
            phase="reasoning",
            remaining_eligible_budget=10,
            dummy_student_id=2,
            dummy_teacher_id=102,
        )

        self.assertEqual(batch.student_ids.numel(), 8192)
        self.assertEqual(batch.cu_seqlens.numel(), 65)
        self.assertEqual(batch.cu_seqlens[0].item(), 0)
        self.assertEqual(batch.cu_seqlens[-1].item(), 8192)
        self.assertEqual(batch.positions[:5].tolist(), [0, 1, 2, 0, 1])
        self.assertEqual(batch.positions[5].item(), 0)
        self.assertEqual(batch.valid_loss_mask[:5].tolist(), [True] * 5)
        self.assertFalse(batch.valid_loss_mask[5:].any().item())
        self.assertFalse(batch.eligible_mask[5:].any().item())
        self.assertEqual(batch.eligible_positions, 3)
        batch.attention_metadata.validate(8192)

    def test_exactly_full_bucket_uses_zero_length_trailing_slots(self) -> None:
        full = sequence([4] * 8192)
        batch = pack_static_student_bucket(
            [full],
            phase="reasoning",
            remaining_eligible_budget=8192,
            dummy_student_id=2,
            dummy_teacher_id=102,
        )
        self.assertEqual(batch.cu_seqlens.tolist()[:2], [0, 8192])
        self.assertEqual(batch.cu_seqlens.tolist()[2:], [8192] * 63)
        batch.attention_metadata.validate(8192)

    def test_underfilled_64_real_sequences_fail_loudly(self) -> None:
        with self.assertRaisesRegex(ValueError, "padding slot"):
            pack_static_student_bucket(
                [sequence([4]) for _ in range(64)],
                phase="raw",
                remaining_eligible_budget=64,
                dummy_student_id=2,
                dummy_teacher_id=102,
            )


class ReasoningStreamTests(unittest.TestCase):
    def test_parallel_loader_surfaces_completed_later_failure_before_yield(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shard_dir = root / "trajectories"
            shard_dir.mkdir()
            published = []
            for index in range(2):
                record = {
                    "physical_row_index": index + 1,
                    "student_replay_ids": [2, index + 4],
                    "eligible_count": 1,
                }
                encoded = (json.dumps(record) + "\n").encode()
                path = shard_dir / f"shard-{index:05d}.jsonl"
                path.write_bytes(encoded)
                published.append(
                    {
                        "filename": path.name,
                        "record_count": 1,
                        "size_bytes": len(encoded),
                        "sha256": hashlib.sha256(encoded).hexdigest(),
                    }
                )
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "status": "complete",
                        "eligible_count": 2,
                        "trajectory_dir": str(shard_dir),
                        "provenance": {"runtime": {"special_student_ids": [2]}},
                        "published_shards": published,
                    }
                )
            )
            mapping = np.arange(8000, dtype=np.int64) + 100
            stream = ReasoningTrainingStream(
                manifest,
                mapping,
                required_eligible_positions=2,
                loader_workers=2,
            )
            failed = threading.Event()

            def failing_reader(path, mapping, special_student_ids):
                index = int(path.stem.rsplit("-", 1)[1])
                if index == 1:
                    time.sleep(0.05)
                    failed.set()
                    raise RuntimeError("loader boom")
                self.assertTrue(failed.wait(timeout=1.0))
                return (
                    LogicalSequence.from_student_ids(
                        [2, 4],
                        mapping,
                        special_student_ids=special_student_ids,
                        physical_row=1,
                    ),
                )

            with mock.patch(
                "project01_student_data._read_reasoning_shard",
                side_effect=failing_reader,
            ):
                with self.assertRaisesRegex(RuntimeError, "loader boom"):
                    next(iter(stream))

    def test_parallel_shard_loader_completes_out_of_order_but_yields_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shard_dir = root / "trajectories"
            shard_dir.mkdir()
            published = []
            for index in range(4):
                record = {
                    "physical_row_index": index + 1,
                    "student_replay_ids": [2, index + 4],
                    "eligible_count": 1,
                }
                encoded = (json.dumps(record, sort_keys=True) + "\n").encode()
                path = shard_dir / f"shard-{index:05d}.jsonl"
                path.write_bytes(encoded)
                published.append(
                    {
                        "filename": path.name,
                        "record_count": 1,
                        "size_bytes": len(encoded),
                        "sha256": hashlib.sha256(encoded).hexdigest(),
                    }
                )
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "status": "complete",
                        "eligible_count": 4,
                        "trajectory_dir": str(shard_dir),
                        "provenance": {"runtime": {"special_student_ids": [2]}},
                        "published_shards": published,
                    }
                )
            )
            mapping = np.arange(8000, dtype=np.int64) + 100
            stream = ReasoningTrainingStream(
                manifest,
                mapping,
                required_eligible_positions=4,
                loader_workers=4,
            )
            active = 0
            maximum_active = 0
            completion_order: list[int] = []
            lock = threading.Lock()

            def delayed_reader(path, mapping, special_student_ids):
                nonlocal active, maximum_active
                index = int(path.stem.rsplit("-", 1)[1])
                with lock:
                    active += 1
                    maximum_active = max(maximum_active, active)
                time.sleep(0.01 * (4 - index))
                sequence = LogicalSequence.from_student_ids(
                    [2, index + 4],
                    mapping,
                    special_student_ids=special_student_ids,
                    physical_row=index + 1,
                )
                with lock:
                    active -= 1
                    completion_order.append(index + 1)
                return (sequence,)

            with mock.patch(
                "project01_student_data._read_reasoning_shard",
                side_effect=delayed_reader,
                create=True,
            ):
                rows = [sequence.physical_row for sequence in stream]

            self.assertGreaterEqual(maximum_active, 2)
            self.assertNotEqual(completion_order, [1, 2, 3, 4])
            self.assertEqual(rows, [1, 2, 3, 4])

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
            stream = ReasoningTrainingStream(
                manifest, mapping, required_eligible_positions=3, loader_workers=1
            )
            sequences = list(stream)
            self.assertEqual([seq.physical_row for seq in sequences], [3, 9])
            self.assertEqual(sequences[1].teacher_ids, (102, 106))

            tampered = bytearray(encoded)
            tampered[0] = ord("[")
            shard.write_bytes(tampered)
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                ReasoningTrainingStream(
                    manifest, mapping, required_eligible_positions=3, loader_workers=1
                )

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
                    loader_workers=1,
                )


if __name__ == "__main__":
    unittest.main()
