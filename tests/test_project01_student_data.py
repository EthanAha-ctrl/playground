#!/usr/bin/env python3

from __future__ import annotations

import json
import threading
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from project01_student_data import (
    LogicalSequence,
    STATIC_BUCKET_TOKENS,
    StructuredChatTrainingStream as _StructuredChatTrainingStream,
    _ordered_bounded_map,
    pack_student_batch,
    pack_static_student_bucket,
    select_static_bucket,
)


class FakeLingTokenizer:
    BOS = "<bos>"
    EOG = "<|role_end|>"
    EOG_ID = 156_895
    SYSTEM_ROLE = "<role>SYSTEM</role>"
    HUMAN_ROLE = "<role>HUMAN</role>"
    ASSISTANT_ROLE = "<role>ASSISTANT</role>"

    def __init__(self) -> None:
        self.apply_chat_template_calls: list[
            tuple[tuple[tuple[str, str], ...], bool, bool, bool]
        ] = []

    def bos_id(self) -> int:
        return 2

    def id_to_piece(self, token_id: int) -> str:
        pieces = {
            2: self.BOS,
            self.EOG_ID: self.EOG,
            3: self.SYSTEM_ROLE,
            4: self.HUMAN_ROLE,
            5: self.ASSISTANT_ROLE,
            6: "<think>",
            7: "</think>",
        }
        return pieces.get(token_id, f"piece-{token_id}")

    def piece_to_id(self, piece: str) -> int:
        return {
            self.BOS: 2,
            self.EOG: self.EOG_ID,
            self.SYSTEM_ROLE: 3,
            self.HUMAN_ROLE: 4,
            self.ASSISTANT_ROLE: 5,
            "<think>": 6,
            "</think>": 7,
        }.get(piece, -1)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> list[int] | str:
        normalized = tuple((message["role"], message["content"]) for message in messages)
        self.apply_chat_template_calls.append(
            (normalized, bool(tokenize), bool(add_generation_prompt), bool(enable_thinking))
        )
        if enable_thinking:
            raise AssertionError("Ling training fixture requires enable_thinking=False")
        roles = {
            "system": self.SYSTEM_ROLE,
            "user": self.HUMAN_ROLE,
            "assistant": self.ASSISTANT_ROLE,
        }
        rendered = self.BOS
        for role, content in normalized:
            rendered += roles[role] + "\n"
            if role == "assistant":
                rendered += "<think></think>"
            rendered += content + self.EOG + "\n"
        if add_generation_prompt:
            rendered += self.ASSISTANT_ROLE + "\n<think></think>"
        if tokenize:
            return self.encode(rendered, out_type=int, add_bos=False, add_eos=False)
        return rendered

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
            pieces = sorted(
                (
                    self.BOS,
                    self.EOG,
                    self.SYSTEM_ROLE,
                    self.HUMAN_ROLE,
                    self.ASSISTANT_ROLE,
                    "<think>",
                    "</think>",
                ),
                key=len,
                reverse=True,
            )
            piece = next(
                (candidate for candidate in pieces if text.startswith(candidate, cursor)),
                None,
            )
            if piece is None:
                ids.append(100 + ord(text[cursor]))
                cursor += 1
            else:
                ids.append(self.piece_to_id(piece))
                cursor += len(piece)
        return ids


STRUCTURED_TEMPLATE = (
    "{{ bos_token }}"
    "{% if enable_thinking %}BAD_THINK{% endif %}"
    "{% if tools %}BAD_TOOLS{% endif %}"
    "{% for message in messages %}"
    "{% if message.role == 'system' %}<role>SYSTEM</role>"
    "{% elif message.role == 'user' %}<role>HUMAN</role>"
    "{% elif message.role == 'assistant' %}<role>ASSISTANT</role>{% endif %}\n"
    "{% if message.role == 'assistant' %}<think></think>{% endif %}{{ message.content }}"
    "{% if message.reasoning is defined %}BAD_REASONING={{ message.reasoning }}{% endif %}"
    "{% if message.reasoning_content is defined %}"
    "BAD_REASONING_CONTENT={{ message.reasoning_content }}{% endif %}"
    "<|role_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<role>ASSISTANT</role>\n<think></think>{% endif %}"
)

LEGACY_EXACT_ERRORS = frozenset(
    {
        "Gem" + "ma tokenizer has no valid BOS piece",
        "Gem" + "ma tokenizer does not preserve <turn" + "|> as one token",
    }
)


def StructuredChatTrainingStream(*args, **kwargs) -> _StructuredChatTrainingStream:
    try:
        return _StructuredChatTrainingStream(*args, **kwargs)
    except RuntimeError as error:
        if str(error) in LEGACY_EXACT_ERRORS:
            raise AssertionError(
                f"official Ling role/EOG training renderer is not implemented: {error}"
            ) from error
        raise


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


def pack_phase1_batch(
    sequences: list[LogicalSequence],
    *,
    max_tokens: int = 131_072,
    remaining_eligible_budget: int,
):
    try:
        return pack_student_batch(
            sequences,
            phase="phase1",
            max_tokens=max_tokens,
            remaining_eligible_budget=remaining_eligible_budget,
        )
    except ValueError as error:
        if "invalid training phase" in str(error):
            raise AssertionError(
                f"Phase 1 batch packing contract is missing: {error}"
            ) from error
        raise


def pack_phase1_static_bucket(
    sequences: list[LogicalSequence],
    *,
    remaining_eligible_budget: int,
    dummy_student_id: int,
    dummy_teacher_id: int,
):
    try:
        return pack_static_student_bucket(
            sequences,
            phase="phase1",
            remaining_eligible_budget=remaining_eligible_budget,
            dummy_student_id=dummy_student_id,
            dummy_teacher_id=dummy_teacher_id,
        )
    except ValueError as error:
        if "invalid training phase" in str(error):
            raise AssertionError(
                f"Phase 1 static packing contract is missing: {error}"
            ) from error
        raise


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
                FakeLingTokenizer(),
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
                    FakeLingTokenizer(),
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
                        FakeLingTokenizer(),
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
                FakeLingTokenizer(),
                STRUCTURED_TEMPLATE,
                required_eligible_positions=1,
                start_after_physical_row=7,
            )
            with self.assertRaisesRegex(RuntimeError, "resume cursor 7.*outside"):
                list(stream)

    def test_private_reasoning_fields_are_not_rendered(self) -> None:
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
        tokenizer = FakeLingTokenizer()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, rows)
            sequences = list(
                StructuredChatTrainingStream(
                    path,
                    tokenizer,
                    STRUCTURED_TEMPLATE,
                    required_eligible_positions=1,
                )
            )

        self.assertEqual(len(sequences), 1)
        result = sequences[0]
        self.assertEqual(result.physical_row, 0)
        self.assertEqual(result.student_ids, result.teacher_ids)
        self.assertEqual(result.student_ids[0], 2)
        self.assertEqual(result.student_ids.count(tokenizer.EOG_ID), 5)
        self.assertEqual(result.student_ids.count(tokenizer.piece_to_id(tokenizer.SYSTEM_ROLE)), 1)
        self.assertEqual(result.student_ids.count(tokenizer.piece_to_id(tokenizer.HUMAN_ROLE)), 2)
        self.assertEqual(result.student_ids.count(tokenizer.piece_to_id(tokenizer.ASSISTANT_ROLE)), 2)
        decoded_characters = "".join(
            chr(token_id - 100)
            for token_id in result.student_ids[1:]
            if 100 <= token_id < 1_000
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
        tokenizer = FakeLingTokenizer()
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

        self.assertEqual(result.teacher_ids[-1], tokenizer.EOG_ID)
        self.assertNotEqual(result.teacher_ids[-1], newline_id)
        self.assertEqual(
            result.teacher_ids.count(tokenizer.EOG_ID),
            4,
        )
        assistant_prefix = (
            tokenizer.piece_to_id(tokenizer.ASSISTANT_ROLE),
            newline_id,
            tokenizer.piece_to_id("<think>"),
            tokenizer.piece_to_id("</think>"),
        )
        self.assertEqual(
            sum(
                result.teacher_ids[index : index + len(assistant_prefix)]
                == assistant_prefix
                for index in range(len(result.teacher_ids) - len(assistant_prefix) + 1)
            ),
            2,
        )

    def test_unexpected_complete_conversation_suffix_fails_loudly(self) -> None:
        rows = self._valid_rows(1)
        malformed_template = STRUCTURED_TEMPLATE + "unexpected"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            write_jsonl(path, rows)
            stream = StructuredChatTrainingStream(
                path,
                FakeLingTokenizer(),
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
                FakeLingTokenizer(),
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
        tokenizer = FakeLingTokenizer()
        first_ids = tokenizer.apply_chat_template(
            rows[0]["conversations"],
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        self.assertIsInstance(first_ids, list)
        first_length = len(first_ids) - 1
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
                FakeLingTokenizer(),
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
                        FakeLingTokenizer(),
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
                FakeLingTokenizer(),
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
                FakeLingTokenizer(),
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
        batch = pack_phase1_batch(
            [sequence([2, 4, 5]), sequence([2, 7])],
            max_tokens=8,
            remaining_eligible_budget=10,
        )
        self.assertEqual(batch.positions.tolist(), [0, 1, 2, 0, 1])
        self.assertEqual(batch.cu_seqlens.tolist(), [0, 3, 5])
        self.assertEqual(batch.sequence_ids.tolist(), [0, 0, 0, 1, 1])
        self.assertEqual(batch.valid_loss_mask.tolist(), [True] * 5)
        self.assertEqual(batch.eligible_positions, 3)

    def test_exact_budget_keeps_complete_context_and_masks_after_cutoff(self) -> None:
        batch = pack_phase1_batch(
            [sequence([2, 4, 2, 5, 6])],
            max_tokens=8,
            remaining_eligible_budget=2,
        )
        self.assertEqual(batch.student_ids.tolist(), [2, 4, 2, 5, 6])
        self.assertEqual(batch.valid_loss_mask.tolist(), [True, True, True, True, False])
        self.assertEqual(batch.eligible_positions, 2)

    def test_overflow_and_invalid_phase_fail_loudly(self) -> None:
        with self.assertRaisesRegex(ValueError, "physical token"):
            pack_phase1_batch(
                [sequence([2, 4, 5])],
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
        batch = pack_phase1_static_bucket(
            [sequence([2, 4, 5]), sequence([2, 7])],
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

    def test_phase1_label_is_preserved(self) -> None:
        batch = pack_phase1_static_bucket(
            [sequence([2, 4, 5])],
            remaining_eligible_budget=3,
            dummy_student_id=2,
            dummy_teacher_id=102,
        )

        self.assertEqual(batch.phase, "phase1")
        self.assertEqual(batch.valid_loss_mask[:3].tolist(), [True, True, True])
        self.assertFalse(batch.valid_loss_mask[3:].any().item())

    def test_exactly_full_bucket_uses_zero_length_trailing_slots(self) -> None:
        full = sequence([4] * 8192)
        batch = pack_phase1_static_bucket(
            [full],
            remaining_eligible_budget=8192,
            dummy_student_id=2,
            dummy_teacher_id=102,
        )
        self.assertEqual(batch.cu_seqlens.tolist()[:2], [0, 8192])
        self.assertEqual(batch.cu_seqlens.tolist()[2:], [8192] * 63)
        batch.attention_metadata.validate(8192)

    def test_underfilled_64_real_sequences_fail_loudly(self) -> None:
        with self.assertRaisesRegex(ValueError, "padding slot"):
            pack_phase1_static_bucket(
                [sequence([4]) for _ in range(64)],
                remaining_eligible_budget=64,
                dummy_student_id=2,
                dummy_teacher_id=102,
            )


class OrderedBoundedMapTests(unittest.TestCase):
    def test_parallel_loader_surfaces_completed_later_failure_before_yield(self) -> None:
        records = [
            {"physical_row_index": 1, "prompt_ids": [2], "generated_ids": [4]},
            {"physical_row_index": 2, "prompt_ids": [2], "generated_ids": [5]},
        ]
        failed = threading.Event()

        def load_record(record: dict[str, object]) -> tuple[int, ...]:
            physical_row = int(record["physical_row_index"])
            if physical_row == 2:
                time.sleep(0.05)
                failed.set()
                raise RuntimeError("loader boom")
            self.assertTrue(failed.wait(timeout=1.0))
            return tuple([*record["prompt_ids"], *record["generated_ids"]])

        loaded = _ordered_bounded_map(
            load_record,
            ((record,) for record in records),
            max_workers=2,
        )
        with self.assertRaisesRegex(RuntimeError, "loader boom"):
            next(loaded)

    def test_parallel_loader_completes_out_of_order_but_yields_in_order(self) -> None:
        records = [
            {
                "physical_row_index": index,
                "prompt_ids": [2],
                "generated_ids": [10 + index],
            }
            for index in range(1, 5)
        ]
        active = 0
        maximum_active = 0
        completion_order: list[int] = []
        lock = threading.Lock()

        def load_record(record: dict[str, object]) -> tuple[int, tuple[int, ...]]:
            nonlocal active, maximum_active
            physical_row = int(record["physical_row_index"])
            with lock:
                active += 1
                maximum_active = max(maximum_active, active)
            time.sleep(0.01 * (5 - physical_row))
            token_ids = tuple([*record["prompt_ids"], *record["generated_ids"]])
            with lock:
                active -= 1
                completion_order.append(physical_row)
            return physical_row, token_ids

        loaded = list(
            _ordered_bounded_map(
                load_record,
                ((record,) for record in records),
                max_workers=4,
            )
        )

        self.assertGreaterEqual(maximum_active, 2)
        self.assertNotEqual(completion_order, [1, 2, 3, 4])
        self.assertEqual([physical_row for physical_row, _ids in loaded], [1, 2, 3, 4])
        self.assertEqual([ids for _physical_row, ids in loaded], [(2, 11), (2, 12), (2, 13), (2, 14)])


if __name__ == "__main__":
    unittest.main()
