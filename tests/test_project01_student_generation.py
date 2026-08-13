#!/usr/bin/env python3

from __future__ import annotations

import unittest
from pathlib import Path

import sentencepiece as spm
from jinja2 import Template

from gguf_reader import GGUFReader

from project01_student_generation import (
    MAX_CONTEXT_TOKENS,
    build_out_of_box_prompt_ids,
    decode_visible_tokens,
    load_special_student_ids,
    run_autoregressive_loop,
)
from run_project01_student_out_of_box import CHECKPOINT_PATH, MAX_NEW_TOKENS


TOKENIZER_PATH = Path("cache/gemma/tokenizer/tokenizer_gemma4.model")
TEACHER_GGUF = Path(
    "/mnt/s8t/lm_studio/models/lmstudio-community/"
    "gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf"
)


class StudentGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not TOKENIZER_PATH.is_file():
            raise FileNotFoundError(f"student tokenizer is missing: {TOKENIZER_PATH}")
        cls.tokenizer = spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))
        cls.special_ids = load_special_student_ids(TOKENIZER_PATH)
        cls.chat_template = GGUFReader(TEACHER_GGUF, max_array_values=0).metadata[
            "tokenizer.chat_template"
        ]

    def test_non_thinking_prompt_matches_structured_training_format(self) -> None:
        prompt = "What is the capital of France?"
        answer = "Paris is the capital of France."
        token_ids = build_out_of_box_prompt_ids(
            self.tokenizer,
            prompt,
            chat_template_source=self.chat_template,
        )

        bos_id = int(self.tokenizer.bos_id())
        bos_piece = self.tokenizer.id_to_piece(bos_id)
        completed_training_example = Template(self.chat_template).render(
            messages=[
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ],
            tools=None,
            bos_token=bos_piece,
            enable_thinking=False,
            add_generation_prompt=False,
        )
        self.assertEqual(completed_training_example.count(answer), 1)
        expected_rendered = completed_training_example[: completed_training_example.index(answer)]
        expected_ids = [bos_id] + [
            int(token_id)
            for token_id in self.tokenizer.encode(
                expected_rendered[len(bos_piece) :],
                out_type=int,
                add_bos=False,
                add_eos=False,
            )
        ]

        self.assertEqual(token_ids, expected_ids)
        pieces = [self.tokenizer.id_to_piece(token_id) for token_id in token_ids]
        self.assertTrue(expected_rendered.endswith("<|turn>model\n"))
        self.assertTrue(
            {"<|channel>", "<channel|>", "thought", "final"}.isdisjoint(pieces)
        )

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

    def test_out_of_box_generation_stops_after_exactly_16_new_tokens(self) -> None:
        result = run_autoregressive_loop(
            (1, 2, 3),
            next_token=lambda _token_ids: 4,
            eog_ids=frozenset({7}),
            max_context_tokens=MAX_CONTEXT_TOKENS,
            max_new_tokens=MAX_NEW_TOKENS,
        )

        self.assertEqual(MAX_NEW_TOKENS, 16)
        self.assertEqual(result.generated_ids, (4,) * 16)
        self.assertEqual(result.stop_reason, "max_new_tokens")

    def test_out_of_box_uses_latest_pre_final_norm_checkpoint(self) -> None:
        self.assertEqual(
            CHECKPOINT_PATH,
            Path(
                "artifacts/project01/"
                "student_full_random_pre_final_norm_mse_cosine_50m_78948d8/"
                "checkpoints/short-complete.pt"
            ),
        )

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

    def test_empty_or_missing_template_fails_loudly(self) -> None:
        with self.assertRaises(ValueError):
            build_out_of_box_prompt_ids(
                self.tokenizer,
                "hello",
                chat_template_source="",
            )


if __name__ == "__main__":
    unittest.main()
