#!/usr/bin/env python3

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from project01_student_data import StructuredChatTrainingStream
from project01_student_generation import (
    MAX_CONTEXT_TOKENS,
    build_out_of_box_prompt_ids,
    decode_visible_tokens,
    run_autoregressive_loop,
)
from run_project01_student_out_of_box import CHECKPOINT_PATH, MAX_NEW_TOKENS


EOG_TOKEN = "<|role_end|>"
EOG_TOKEN_ID = 156_895
SYSTEM_ROLE = "<role>SYSTEM</role>"
HUMAN_ROLE = "<role>HUMAN</role>"
ASSISTANT_ROLE = "<role>ASSISTANT</role>"
THINK_PREFIX = "\n<think></think>"

LING_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message.role == 'system' %}<role>SYSTEM</role>"
    "{% elif message.role == 'user' %}<role>HUMAN</role>"
    "{% elif message.role == 'assistant' %}<role>ASSISTANT</role>"
    "{% else %}{{ raise_exception('unsupported role') }}{% endif %}"
    "\n{% if message.role == 'assistant' %}<think></think>{% endif %}"
    "{{ message.content }}<|role_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<role>ASSISTANT</role>\n<think></think>{% endif %}"
)


class FakeLingTokenizer:
    bos_token_id = 1
    eos_token_id = EOG_TOKEN_ID
    eog_token_id = EOG_TOKEN_ID
    ling_template_only_token_id = 42

    _PIECE_TO_ID = {
        "<bos>": bos_token_id,
        EOG_TOKEN: eog_token_id,
        SYSTEM_ROLE: 5,
        HUMAN_ROLE: 6,
        ASSISTANT_ROLE: 7,
        "<think>": 8,
        "</think>": 9,
    }
    _ID_TO_PIECE = {token_id: piece for piece, token_id in _PIECE_TO_ID.items()}
    special_token_ids = frozenset(_ID_TO_PIECE)

    def __init__(self) -> None:
        self.apply_chat_template_calls: list[
            tuple[tuple[tuple[str, str], ...], bool, bool, bool]
        ] = []

    def _render(
        self,
        messages: tuple[tuple[str, str], ...],
        *,
        add_generation_prompt: bool,
    ) -> str:
        rendered = "<bos>"
        roles = {
            "system": SYSTEM_ROLE,
            "user": HUMAN_ROLE,
            "assistant": ASSISTANT_ROLE,
        }
        for role, content in messages:
            if role not in roles:
                raise ValueError(f"unsupported fake Ling role: {role}")
            rendered += roles[role] + "\n"
            if role == "assistant":
                rendered += "<think></think>"
            rendered += content + EOG_TOKEN + "\n"
        if add_generation_prompt:
            rendered += ASSISTANT_ROLE + THINK_PREFIX
        return rendered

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
            raise AssertionError("Ling non-thinking fixture requires enable_thinking=False")
        rendered = self._render(normalized, add_generation_prompt=add_generation_prompt)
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
            raise AssertionError("Ling fixture encoding must disable implicit BOS/EOS")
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
        return self._PIECE_TO_ID.get(piece, -1)


class StudentGenerationTests(unittest.TestCase):
    def test_training_stream_and_oob_share_official_renderer_tokens(self) -> None:
        tokenizer = FakeLingTokenizer()
        prompt = "What is the capital of France?"
        answer = "Paris."
        row = {
            "conversations": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sft_t2t.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            try:
                training = next(
                    iter(
                        StructuredChatTrainingStream(
                            path,
                            tokenizer,
                            LING_CHAT_TEMPLATE,
                            required_eligible_positions=1,
                        )
                    )
                )
            except (AttributeError, RuntimeError, TypeError) as error:
                self.fail(f"Ling training renderer contract is missing: {error}")
            try:
                prompt_ids = build_out_of_box_prompt_ids(
                    tokenizer,
                    prompt,
                    chat_template_source=LING_CHAT_TEMPLATE,
                )
            except (AttributeError, RuntimeError, TypeError) as error:
                self.fail(f"Ling OOB renderer contract is missing: {error}")

        expected_training_call = (
            (("user", prompt), ("assistant", answer)),
            True,
            False,
            False,
        )
        expected_oob_call = ((("user", prompt),), True, True, False)
        self.assertEqual(
            tokenizer.apply_chat_template_calls,
            [expected_training_call, expected_oob_call],
            "training and OOB must both call the official renderer with non-thinking mode",
        )
        self.assertEqual(
            training.teacher_ids[: len(prompt_ids)],
            tuple(prompt_ids),
            "OOB generation suffix must be the exact prefix of an assistant training turn",
        )
        self.assertEqual(prompt_ids[-4:], tokenizer.encode(
            ASSISTANT_ROLE + THINK_PREFIX,
            out_type=int,
            add_bos=False,
            add_eos=False,
        ))

    def test_generation_stops_on_official_eog(self) -> None:
        calls: list[tuple[int, ...]] = []

        def next_token(token_ids: tuple[int, ...]) -> int:
            calls.append(tuple(token_ids))
            return EOG_TOKEN_ID

        result = run_autoregressive_loop(
            (1, 2, 3),
            next_token=next_token,
            eog_ids=frozenset({EOG_TOKEN_ID}),
            max_context_tokens=MAX_CONTEXT_TOKENS,
        )
        self.assertEqual(result.generated_ids, (EOG_TOKEN_ID,))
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
            eog_ids=frozenset({EOG_TOKEN_ID}),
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
            eog_ids=frozenset({EOG_TOKEN_ID}),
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

    def test_visible_decode_removes_official_role_and_eog_tokens(self) -> None:
        tokenizer = FakeLingTokenizer()
        paris_ids = tokenizer.encode("Paris", out_type=int, add_bos=False, add_eos=False)
        token_ids = [
            tokenizer._PIECE_TO_ID[SYSTEM_ROLE],
            tokenizer._PIECE_TO_ID[HUMAN_ROLE],
            tokenizer._PIECE_TO_ID[ASSISTANT_ROLE],
            *paris_ids,
            EOG_TOKEN_ID,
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
