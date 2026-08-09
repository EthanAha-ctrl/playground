#!/usr/bin/env python3

from __future__ import annotations

import unittest
from pathlib import Path

import sentencepiece as spm

from project01_student_generation import (
    MAX_CONTEXT_TOKENS,
    build_out_of_box_prompt_ids,
    decode_visible_tokens,
    run_autoregressive_loop,
)
from preflight_project01_teacher_reasoning_prompts import load_special_student_ids


TOKENIZER_PATH = Path("artifacts/project01/tokenizer/tokenizer.model")


class StudentGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not TOKENIZER_PATH.is_file():
            raise FileNotFoundError(f"student tokenizer is missing: {TOKENIZER_PATH}")
        cls.tokenizer = spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))
        cls.special_ids = load_special_student_ids(TOKENIZER_PATH)

    def test_raw_prompt_matches_training_format(self) -> None:
        prompt = "What is the capital of France?"
        token_ids = build_out_of_box_prompt_ids(self.tokenizer, prompt, mode="raw")

        self.assertEqual(token_ids[0], self.tokenizer.bos_id())
        self.assertEqual(self.tokenizer.decode(token_ids[1:]), prompt)
        self.assertFalse(any(token_id in self.special_ids for token_id in token_ids[1:]))

    def test_reasoning_prompt_matches_training_format(self) -> None:
        prompt = "What is the capital of France?"
        token_ids = build_out_of_box_prompt_ids(self.tokenizer, prompt, mode="reasoning")
        expected_after_bos = (
            "<|turn>system\n"
            "<|think|>\n"
            "<turn|>\n"
            "<|turn>user\n"
            "What is the capital of France?<turn|>\n"
            "<|turn>model\n"
        )

        self.assertEqual(token_ids[0], self.tokenizer.bos_id())
        self.assertEqual(self.tokenizer.decode(token_ids[1:]), expected_after_bos)

    def test_generation_stops_on_eog(self) -> None:
        calls: list[tuple[int, ...]] = []

        def next_token(token_ids: tuple[int, ...]) -> int:
            calls.append(tuple(token_ids))
            return 7

        result = run_autoregressive_loop(
            (1, 2, 3),
            next_token=next_token,
            eog_ids=frozenset({7}),
            max_context_tokens=MAX_CONTEXT_TOKENS,
        )

        self.assertEqual(result.generated_ids, (7,))
        self.assertEqual(result.stop_reason, "eog")
        self.assertEqual(calls, [(1, 2, 3)])

    def test_generation_uses_full_128k_context_budget(self) -> None:
        prompt_ids = tuple([1] * (MAX_CONTEXT_TOKENS - 1))
        calls = 0

        def next_token(token_ids: tuple[int, ...]) -> int:
            nonlocal calls
            calls += 1
            self.assertEqual(len(token_ids), MAX_CONTEXT_TOKENS - 1)
            return 2

        result = run_autoregressive_loop(
            prompt_ids,
            next_token=next_token,
            eog_ids=frozenset({7}),
            max_context_tokens=MAX_CONTEXT_TOKENS,
        )

        self.assertEqual(result.generated_ids, (2,))
        self.assertEqual(result.stop_reason, "context_exhausted")
        self.assertEqual(calls, 1)

    def test_visible_decode_removes_special_tokens(self) -> None:
        think_id = self.tokenizer.encode("<|think|>", out_type=int)
        turn_id = self.tokenizer.encode("<turn|>", out_type=int)
        self.assertEqual(len(think_id), 1)
        self.assertEqual(len(turn_id), 1)
        token_ids = [*think_id, *self.tokenizer.encode("Paris", out_type=int), *turn_id]

        self.assertEqual(
            decode_visible_tokens(self.tokenizer, token_ids, self.special_ids),
            "Paris",
        )

    def test_unknown_prompt_mode_fails_loudly(self) -> None:
        with self.assertRaisesRegex(ValueError, "prompt mode"):
            build_out_of_box_prompt_ids(self.tokenizer, "hello", mode="chat")


if __name__ == "__main__":
    unittest.main()
