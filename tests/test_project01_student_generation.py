#!/usr/bin/env python3

from __future__ import annotations

import unittest
from pathlib import Path

from project01_student_generation import (
    MAX_CONTEXT_TOKENS,
    build_out_of_box_prompt_ids,
    decode_visible_tokens,
    run_autoregressive_loop,
)
from run_project01_student_out_of_box import CHECKPOINT_PATH, MAX_NEW_TOKENS


LING_CHAT_TEMPLATE = (
    "{{ bos_token }}<|system|>\nYou are Ling.\n"
    "{% for message in messages %}"
    "<|{{ message.role }}|><|turn>"
    "{% if message.role == 'assistant' %}model{% else %}user{% endif %}\n"
    "{{ message.content }}<turn|>\n"
    "{% endfor %}"
)


class FakeLingTokenizer:
    bos_token_id = 1
    eos_token_id = 3
    eog_token_id = 4
    system_token_id = 5
    user_token_id = 6
    assistant_token_id = 7
    turn_start_token_id = 8
    ling_template_only_token_id = 42

    _PIECE_TO_ID = {
        "<bos>": bos_token_id,
        "<eos>": eos_token_id,
        "<turn|>": eog_token_id,
        "<|system|>": system_token_id,
        "<|user|>": user_token_id,
        "<|assistant|>": assistant_token_id,
        "<|turn>": turn_start_token_id,
    }
    _ID_TO_PIECE = {token_id: piece for piece, token_id in _PIECE_TO_ID.items()}
    special_token_ids = frozenset(_ID_TO_PIECE)

    def __init__(self) -> None:
        self.apply_chat_template_calls: list[tuple[tuple[tuple[str, str], ...], bool, bool]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> list[int] | str:
        normalized = tuple((message["role"], message["content"]) for message in messages)
        self.apply_chat_template_calls.append(
            (normalized, bool(tokenize), bool(add_generation_prompt))
        )
        rendered = "<bos><|system|>\nYou are Ling.\n"
        for role, content in normalized:
            role_label = "model" if role == "assistant" else "user"
            rendered += f"<|{role}|><|turn>{role_label}\n{content}<turn|>\n"
        if add_generation_prompt:
            rendered += "<|assistant|><|turn>model\n"
        if tokenize:
            return [
                self.bos_token_id,
                self.system_token_id,
                self.user_token_id,
                self.eog_token_id,
                self.assistant_token_id,
                self.ling_template_only_token_id,
            ]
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
            raise AssertionError("Ling fixture encoding must be explicit and identity-like")
        token_ids: list[int] = []
        cursor = 0
        pieces = sorted(self._PIECE_TO_ID, key=len, reverse=True)
        while cursor < len(text):
            piece = next(
                (candidate for candidate in pieces if text.startswith(candidate, cursor)),
                None,
            )
            if piece is None:
                token_ids.append(1_000 + ord(text[cursor]))
                cursor += 1
            else:
                token_ids.append(self._PIECE_TO_ID[piece])
                cursor += len(piece)
        return token_ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        decoded: list[str] = []
        for token_id in ids:
            if token_id in self._ID_TO_PIECE:
                if not skip_special_tokens:
                    decoded.append(self._ID_TO_PIECE[token_id])
            elif token_id >= 1_000:
                decoded.append(chr(token_id - 1_000))
            else:
                raise ValueError(f"unknown fake Ling token ID: {token_id}")
        return "".join(decoded)

    def bos_id(self) -> int:
        return self.bos_token_id

    def id_to_piece(self, token_id: int) -> str:
        return self._ID_TO_PIECE.get(token_id, f"piece-{token_id}")

    def piece_to_id(self, piece: str) -> int:
        return self._PIECE_TO_ID.get(piece, 0)


class StudentGenerationTests(unittest.TestCase):
    def test_ling_prompt_matches_structured_training_template_tokens(self) -> None:
        tokenizer = FakeLingTokenizer()
        prompt = "What is the capital of France?"
        messages = [{"role": "user", "content": prompt}]
        expected_call = ((("user", prompt),), True, True)
        expected_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        self.assertIsInstance(expected_ids, list)
        self.assertTrue(
            {
                tokenizer.system_token_id,
                tokenizer.user_token_id,
                tokenizer.assistant_token_id,
            }.issubset(expected_ids)
        )

        try:
            prompt_ids = build_out_of_box_prompt_ids(
                tokenizer,
                prompt,
                chat_template_source=LING_CHAT_TEMPLATE,
            )
        except (AttributeError, RuntimeError, TypeError) as error:
            self.fail(f"Ling OOB chat-template contract is missing: {error}")

        self.assertEqual(
            tokenizer.apply_chat_template_calls,
            [expected_call, expected_call],
            "training and OOB must call Ling apply_chat_template with identical arguments",
        )
        self.assertEqual(
            prompt_ids,
            expected_ids,
            "OOB must use the token IDs returned by Ling apply_chat_template",
        )

    def test_generation_stops_on_eog(self) -> None:
        calls: list[tuple[int, ...]] = []

        def next_token(token_ids: tuple[int, ...]) -> int:
            calls.append(tuple(token_ids))
            return FakeLingTokenizer.eog_token_id

        result = run_autoregressive_loop(
            (1, 2, 3),
            next_token=next_token,
            eog_ids=frozenset({FakeLingTokenizer.eog_token_id}),
            max_context_tokens=MAX_CONTEXT_TOKENS,
        )

        self.assertEqual(result.generated_ids, (FakeLingTokenizer.eog_token_id,))
        self.assertEqual(result.stop_reason, "eog")
        self.assertEqual(calls, [(1, 2, 3)])

    def test_generation_uses_full_131072_token_context_budget(self) -> None:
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
            eog_ids=frozenset({FakeLingTokenizer.eog_token_id}),
            max_context_tokens=MAX_CONTEXT_TOKENS,
        )

        self.assertEqual(MAX_CONTEXT_TOKENS, 131_072)
        self.assertEqual(result.generated_ids, (2,))
        self.assertEqual(result.stop_reason, "context_exhausted")
        self.assertEqual(calls, 1)

    def test_out_of_box_generation_stops_after_exactly_16_new_tokens(self) -> None:
        result = run_autoregressive_loop(
            (1, 2, 3),
            next_token=lambda _token_ids: 9,
            eog_ids=frozenset({FakeLingTokenizer.eog_token_id}),
            max_context_tokens=MAX_CONTEXT_TOKENS,
            max_new_tokens=MAX_NEW_TOKENS,
        )

        self.assertEqual(MAX_NEW_TOKENS, 16)
        self.assertEqual(result.generated_ids, (9,) * 16)
        self.assertEqual(result.stop_reason, "max_new_tokens")

    def test_out_of_box_uses_phase1_rolling_checkpoint(self) -> None:
        self.assertEqual(
            CHECKPOINT_PATH,
            Path("artifacts/project01/run/checkpoints/phase1-rolling.pt"),
        )

    def test_visible_decode_removes_special_tokens(self) -> None:
        tokenizer = FakeLingTokenizer()
        paris_ids = tokenizer.encode(
            "Paris",
            out_type=int,
            add_bos=False,
            add_eos=False,
        )
        token_ids = [
            tokenizer.system_token_id,
            *paris_ids,
            tokenizer.eos_token_id,
            tokenizer.eog_token_id,
        ]

        self.assertEqual(
            decode_visible_tokens(tokenizer, token_ids, tokenizer.special_token_ids),
            "Paris",
        )

    def test_empty_template_fails_loudly(self) -> None:
        with self.assertRaises(ValueError):
            build_out_of_box_prompt_ids(
                FakeLingTokenizer(),
                "hello",
                chat_template_source="",
            )


if __name__ == "__main__":
    unittest.main()
