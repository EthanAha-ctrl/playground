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
    StructuredChatTrainingStream,
    pack_student_batch,
    pack_static_student_bucket,
    route_reasoning_sequences,
    select_static_bucket,
)


class FakeGemmaTokenizer:
    BOS = "<bos>"
    TURN_START = "<|turn>"
    TURN_END = "<turn|>"

    def bos_id(self) -> int:
        return 2

    def id_to_piece(self, token_id: int) -> str:
        pieces = {2: self.BOS, 3: self.TURN_START, 4: self.TURN_END}
        return pieces.get(token_id, f"piece-{token_id}")

    def piece_to_id(self, piece: str) -> int:
        return {self.BOS: 2, self.TURN_START: 3, self.TURN_END: 4}.get(piece, 0)

    def encode(
        self,
        text: str,
        *,
        out_type: type[int],
        add_bos: bool,
        add_eos: bool,
    ) -> list[int]:
        if (out_type, add_bos, add_eos) != (int, False, False):
            raise AssertionError("structured encoding must disable implicit BOS/EOS")
        ids: list[int] = []
        cursor = 0
        while cursor < len(text):
            if text.startswith(self.TURN_START, cursor):
                ids.append(3)
                cursor += len(self.TURN_START)
            elif text.startswith(self.TURN_END, cursor):
                ids.append(4)
                cursor += len(self.TURN_END)
            else:
                ids.append(100 + ord(text[cursor]))
                cursor += 1
        return ids


STRUCTURED_TEMPLATE = (
    "{{ bos_token }}"
    "{% if enable_thinking %}BAD_THINK{% endif %}"
    "{% if tools %}BAD_TOOLS{% endif %}"
    "{% if add_generation_prompt %}BAD_PROMPT{% endif %}"
    "{% for message in messages %}<|turn>{{ message.role }}\n"
    "{{ message.content }}"
    "{% if message.reasoning is defined %}BAD_REASONING={{ message.reasoning }}{% endif %}"
    "{% if message.reasoning_content is defined %}"
    "BAD_REASONING_CONTENT={{ message.reasoning_content }}{% endif %}"
    "<turn|>\n{% endfor %}"
)


def write_jsonl(path: Path, rows: list[object]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def sequence(ids: list[int], *, special: frozenset[int] = frozenset({2})) -> LogicalSequence:
    token_ids = tuple(ids)
    eligible = tuple(token_id not in special for token_id in token_ids)
    return LogicalSequence(
        student_ids=token_ids,
        teacher_ids=token_ids,
        eligible_mask=eligible,
        valid_loss_mask=(True,) * len(token_ids),
    )


class StructuredChatStreamTests(unittest.TestCase):
    @staticmethod
    def _valid_rows(count: int) -> list[dict[str, object]]:
        return [
            {
                "conversations": [
                    {"role": "user", "content": f"Question {index}"},
                    {"role": "assistant", "content": f"Answer {index}"},
                ]
            }
            for index in range(count)
        ]

    def test_resume_cursor_yields_only_later_physical_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, self._valid_rows(4))
            stream = StructuredChatTrainingStream(
                path,
                FakeGemmaTokenizer(),
                STRUCTURED_TEMPLATE,
                required_eligible_positions=1,
                start_after_physical_row=1,
            )
            sequences = list(stream)

        self.assertEqual([sequence.physical_row for sequence in sequences], [2])

    def test_default_resume_cursor_preserves_first_physical_row(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, self._valid_rows(2))
            sequences = list(
                StructuredChatTrainingStream(
                    path,
                    FakeGemmaTokenizer(),
                    STRUCTURED_TEMPLATE,
                    required_eligible_positions=1,
                )
            )

        self.assertEqual([sequence.physical_row for sequence in sequences], [0])

    def test_resume_cursor_type_and_range_fail_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, self._valid_rows(2))
            for invalid in (True, 1.5, -2):
                with self.assertRaisesRegex((TypeError, ValueError), "resume cursor"):
                    StructuredChatTrainingStream(
                        path,
                        FakeGemmaTokenizer(),
                        STRUCTURED_TEMPLATE,
                        required_eligible_positions=1,
                        start_after_physical_row=invalid,
                    )

    def test_resume_cursor_beyond_eof_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, self._valid_rows(2))
            stream = StructuredChatTrainingStream(
                path,
                FakeGemmaTokenizer(),
                STRUCTURED_TEMPLATE,
                required_eligible_positions=1,
                start_after_physical_row=7,
            )
            with self.assertRaisesRegex(RuntimeError, "resume cursor 7.*outside"):
                list(stream)

    def test_multiturn_is_identity_encoded_without_reasoning_and_all_positions_train(self) -> None:
        rows = [
            {
                "conversations": [
                    {"role": "system", "content": "Be exact."},
                    {"role": "user", "content": "Two plus two?"},
                    {
                        "role": "assistant",
                        "content": "Four.",
                        "reasoning": "secret chain one",
                        "reasoning_content": "secret chain two",
                    },
                    {"role": "user", "content": "And three?"},
                    {"role": "assistant", "content": "Seven."},
                ]
            }
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, rows)
            sequences = list(
                StructuredChatTrainingStream(
                    path,
                    FakeGemmaTokenizer(),
                    STRUCTURED_TEMPLATE,
                    required_eligible_positions=1,
                )
            )

        self.assertEqual(len(sequences), 1)
        result = sequences[0]
        self.assertEqual(result.physical_row, 0)
        self.assertEqual(result.student_ids, result.teacher_ids)
        self.assertEqual(result.student_ids[0], 2)
        self.assertEqual(result.student_ids.count(3), 5)
        self.assertEqual(result.student_ids.count(4), 5)
        decoded_characters = "".join(
            chr(token_id - 100) for token_id in result.student_ids[1:] if token_id >= 100
        )
        self.assertNotIn("secret chain", decoded_characters)
        self.assertTrue(all(result.eligible_mask))
        self.assertTrue(result.valid_loss_mask[0])
        self.assertEqual(result.eligible_count, 1)

    def test_complete_conversation_ends_at_final_turn_eog_without_newline(self) -> None:
        rows = [
            {
                "conversations": [
                    {"role": "user", "content": "First question"},
                    {"role": "assistant", "content": "First answer"},
                    {"role": "user", "content": "Second question"},
                    {"role": "assistant", "content": "Second answer"},
                ]
            }
        ]
        tokenizer = FakeGemmaTokenizer()
        newline_id = 100 + ord("\n")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, rows)
            result = next(
                iter(
                    StructuredChatTrainingStream(
                        path,
                        tokenizer,
                        STRUCTURED_TEMPLATE,
                        required_eligible_positions=1,
                    )
                )
            )

        self.assertEqual(result.teacher_ids[-1], tokenizer.piece_to_id("<turn|>"))
        self.assertNotEqual(result.teacher_ids[-1], newline_id)
        self.assertEqual(
            sum(
                result.teacher_ids[index : index + 3] == (4, newline_id, 3)
                for index in range(len(result.teacher_ids) - 2)
            ),
            3,
        )

    def test_unexpected_complete_conversation_suffix_fails_loudly(self) -> None:
        rows = self._valid_rows(1)
        malformed_template = STRUCTURED_TEMPLATE + "unexpected"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, rows)
            stream = StructuredChatTrainingStream(
                path,
                FakeGemmaTokenizer(),
                malformed_template,
                required_eligible_positions=1,
            )
            with self.assertRaisesRegex(RuntimeError, "final turn terminator"):
                list(stream)

    def test_tool_samples_are_skipped_and_overlength_is_counted(self) -> None:
        rows = [
            {
                "tools": [{"name": "weather"}],
                "conversations": [
                    {"role": "user", "content": "Weather?"},
                    {"role": "assistant", "content": "Sunny."},
                ],
            },
            {
                "conversations": [
                    {"role": "user", "content": "Call it."},
                    {
                        "role": "assistant",
                        "content": "Calling.",
                        "tool_calls": [{"name": "x"}],
                    },
                ]
            },
            {
                "conversations": [
                    {"role": "user", "content": "x" * 8_300},
                    {"role": "assistant", "content": "Too long."},
                ]
            },
            {
                "conversations": [
                    {"role": "user", "content": "Valid?"},
                    {"role": "assistant", "content": "Yes."},
                ]
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, rows)
            stream = StructuredChatTrainingStream(
                path,
                FakeGemmaTokenizer(),
                STRUCTURED_TEMPLATE,
                required_eligible_positions=1,
            )
            sequences = list(stream)

        self.assertEqual([sequence.physical_row for sequence in sequences], [3])
        self.assertEqual(stream.rejection_counts, {"tool_sample": 2, "overlength": 1})

    def test_exact_budget_masks_only_the_final_sequence_suffix_in_physical_order(self) -> None:
        rows = [
            {
                "conversations": [
                    {"role": "user", "content": "A"},
                    {"role": "assistant", "content": "B"},
                ]
            },
            {
                "conversations": [
                    {"role": "user", "content": "C"},
                    {"role": "assistant", "content": "D"},
                ]
            },
        ]
        tokenizer = FakeGemmaTokenizer()
        first_rendered = "<bos><|turn>user\nA<turn|>\n<|turn>assistant\nB<turn|>\n"
        first_length = 1 + len(
            tokenizer.encode(
                first_rendered[len(tokenizer.BOS) :],
                out_type=int,
                add_bos=False,
                add_eos=False,
            )
        ) - 1
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, rows)
            sequences = list(
                StructuredChatTrainingStream(
                    path,
                    tokenizer,
                    STRUCTURED_TEMPLATE,
                    required_eligible_positions=first_length + 2,
                )
            )

        self.assertEqual([sequence.physical_row for sequence in sequences], [0, 1])
        self.assertTrue(all(sequences[0].valid_loss_mask))
        self.assertEqual(sequences[1].valid_loss_mask[:3], (True, True, False))
        self.assertFalse(any(sequences[1].valid_loss_mask[3:]))
        self.assertEqual(sum(sequence.eligible_count for sequence in sequences), first_length + 2)

    def test_missing_turn_terminators_fail_loudly(self) -> None:
        rows = [
            {
                "conversations": [
                    {"role": "user", "content": "Question"},
                    {"role": "assistant", "content": "Answer"},
                ]
            }
        ]
        broken_template = "{{ bos_token }}{% for message in messages %}{{ message.content }}{% endfor %}"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, rows)
            stream = StructuredChatTrainingStream(
                path,
                FakeGemmaTokenizer(),
                broken_template,
                required_eligible_positions=1,
            )
            with self.assertRaisesRegex(RuntimeError, "turn terminator"):
                list(stream)

    def test_malformed_rows_messages_and_role_order_fail_loudly(self) -> None:
        invalid_rows = (
            (["not", "an", "object"], "object"),
            ({"conversations": "not-a-list"}, "conversations"),
            ({"conversations": ["not-a-message"]}, "message"),
            ({"conversations": [{"role": "user", "content": 7}]}, "content"),
            ({"conversations": [{"role": ["user"], "content": "x"}]}, "invalid role"),
            (
                {
                    "conversations": [
                        {"role": "user", "content": "one"},
                        {"role": "user", "content": "two"},
                    ]
                },
                "role order",
            ),
        )
        for row, expected_error in invalid_rows:
            with self.subTest(expected_error=expected_error):
                with tempfile.TemporaryDirectory() as temporary:
                    path = Path(temporary) / "sft_t2t.jsonl"
                    write_jsonl(path, [row])
                    stream = StructuredChatTrainingStream(
                        path,
                        FakeGemmaTokenizer(),
                        STRUCTURED_TEMPLATE,
                        required_eligible_positions=1,
                    )
                    with self.assertRaisesRegex(RuntimeError, expected_error):
                        list(stream)

    def test_file_exhaustion_before_capacity_is_fatal(self) -> None:
        rows = [
            {
                "conversations": [
                    {"role": "user", "content": "Short"},
                    {"role": "assistant", "content": "Answer"},
                ]
            }
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, rows)
            stream = StructuredChatTrainingStream(
                path,
                FakeGemmaTokenizer(),
                STRUCTURED_TEMPLATE,
                required_eligible_positions=100_000,
            )
            with self.assertRaisesRegex(RuntimeError, "capacity"):
                list(stream)

    def test_phase1_ceiling_mode_completes_cleanly_at_source_eof(self) -> None:
        rows = self._valid_rows(2)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, rows)
            stream = StructuredChatTrainingStream(
                path,
                FakeGemmaTokenizer(),
                STRUCTURED_TEMPLATE,
                required_eligible_positions=None,
                stop_at_eof=True,
            )

            sequences = list(stream)

        self.assertEqual([sequence.physical_row for sequence in sequences], [0, 1])
        self.assertTrue(stream.source_exhausted)
        self.assertGreater(stream.accepted_eligible_positions, 0)
        self.assertLess(stream.accepted_eligible_positions, 100_000)

class PackingTests(unittest.TestCase):
    def test_packed_sequences_restart_positions_and_never_cross(self) -> None:
        batch = pack_student_batch(
            [sequence([2, 4, 5]), sequence([2, 7])],
            phase="structured",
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
                phase="structured",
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

    def test_phase1_short_structured_label_is_preserved(self) -> None:
        batch = pack_static_student_bucket(
            [sequence([2, 4, 5])],
            phase="short_structured",
            remaining_eligible_budget=3,
            dummy_student_id=2,
            dummy_teacher_id=102,
        )

        self.assertEqual(batch.phase, "short_structured")
        self.assertEqual(batch.valid_loss_mask[:3].tolist(), [True, True, True])
        self.assertFalse(batch.valid_loss_mask[3:].any().item())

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
                phase="structured",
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
                    "prompt_gemma_ids": [2],
                    "generated_gemma_ids": [index + 4],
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
            stream = ReasoningTrainingStream(
                manifest,
                required_eligible_positions=4,
                loader_workers=2,
            )
            failed = threading.Event()

            def failing_reader(path):
                index = int(path.stem.rsplit("-", 1)[1])
                if index == 1:
                    time.sleep(0.05)
                    failed.set()
                    raise RuntimeError("loader boom")
                self.assertTrue(failed.wait(timeout=1.0))
                return (
                    LogicalSequence.from_identity_ids(
                        [2, 4],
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
                    "prompt_gemma_ids": [2],
                    "generated_gemma_ids": [index + 4],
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
            stream = ReasoningTrainingStream(
                manifest,
                required_eligible_positions=8,
                loader_workers=4,
            )
            active = 0
            maximum_active = 0
            completion_order: list[int] = []
            lock = threading.Lock()

            def delayed_reader(path):
                nonlocal active, maximum_active
                index = int(path.stem.rsplit("-", 1)[1])
                with lock:
                    active += 1
                    maximum_active = max(maximum_active, active)
                time.sleep(0.01 * (4 - index))
                sequence = LogicalSequence.from_identity_ids(
                    [2, index + 4],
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
                {"physical_row_index": 3, "prompt_gemma_ids": [2, 4], "generated_gemma_ids": [5]},
                {"physical_row_index": 9, "prompt_gemma_ids": [2], "generated_gemma_ids": [6]},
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
            stream = ReasoningTrainingStream(
                manifest, required_eligible_positions=5, loader_workers=1
            )
            sequences = list(stream)
            self.assertEqual([seq.physical_row for seq in sequences], [3, 9])
            self.assertEqual(sequences[1].teacher_ids, (2, 6))

            tampered = bytearray(encoded)
            tampered[0] = ord("[")
            shard.write_bytes(tampered)
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                ReasoningTrainingStream(
                    manifest, required_eligible_positions=5, loader_workers=1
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
            stream = ReasoningTrainingStream(
                    manifest,
                    required_eligible_positions=3,
                    loader_workers=1,
                )
            with self.assertRaisesRegex(RuntimeError, "capacity"):
                list(stream)


if __name__ == "__main__":
    unittest.main()
