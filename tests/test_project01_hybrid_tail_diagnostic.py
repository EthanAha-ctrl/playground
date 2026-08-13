#!/usr/bin/env python3

from __future__ import annotations

import importlib
import types
import unittest

import torch

from project01_student_config import StudentArchitecture
from project01_student_model import Project01Student


def tiny_student() -> Project01Student:
    architecture = StudentArchitecture(
        layers=15,
        hidden_size=8,
        q_heads=2,
        local_kv_heads=1,
        full_kv_heads=1,
        local_head_dim=4,
        full_head_dim=4,
        intermediate_size=12,
        vocab_size=16,
        max_physical_tokens=32,
        short_max_sequence_tokens=16,
        sliding_window=8,
    )

    def unused_attention(*_args):
        raise AssertionError("checkpoint loading must not run attention")

    return Project01Student(
        architecture,
        frozen_embedding=torch.zeros(16, 8, dtype=torch.bfloat16),
        sliding_attention_impl=unused_attention,
        full_attention_impl=unused_attention,
    )


def load_prefix_function():
    try:
        module = importlib.import_module("project01_hybrid_tail_diagnostic")
    except ModuleNotFoundError:
        raise AssertionError("hybrid diagnostic module is missing") from None
    function = getattr(module, "load_completed_prefix14_strict", None)
    if not callable(function):
        raise AssertionError("strict prefix loader is missing")
    return function


def completed_prefix_state(source: Project01Student) -> dict[str, torch.Tensor]:
    state = {
        f"blocks.{name}": tensor.detach().clone()
        for name, tensor in source.blocks.state_dict().items()
        if int(name.split(".", 1)[0]) < 14
    }
    state["blocks.14.layer_output_scale"] = torch.ones((), dtype=torch.bfloat16)
    state["final_norm.weight"] = torch.ones(8, dtype=torch.bfloat16)
    return state


class PrefixCheckpointTests(unittest.TestCase):
    def test_loads_every_prefix_tensor_and_ignores_standard_block15(self) -> None:
        load_prefix = load_prefix_function()
        source = tiny_student()
        target = tiny_student()
        state = completed_prefix_state(source)

        load_prefix(target, state)

        for name, expected in source.blocks.state_dict().items():
            if int(name.split(".", 1)[0]) < 14:
                torch.testing.assert_close(target.blocks.state_dict()[name], expected)

    def test_missing_unexpected_dtype_and_shape_mismatches_are_fatal(self) -> None:
        load_prefix = load_prefix_function()
        source = tiny_student()
        base = completed_prefix_state(source)
        first_name = next(name for name in base if name.startswith("blocks.0."))
        cases: list[tuple[str, dict[str, torch.Tensor]]] = []

        missing = dict(base)
        missing.pop(first_name)
        cases.append(("missing", missing))

        unexpected = dict(base)
        unexpected["tail_blocks.0.layer_output_scale"] = torch.ones(
            (), dtype=torch.bfloat16
        )
        cases.append(("unexpected", unexpected))

        wrong_dtype = dict(base)
        wrong_dtype[first_name] = wrong_dtype[first_name].float()
        cases.append(("dtype", wrong_dtype))

        wrong_shape = dict(base)
        wrong_shape[first_name] = torch.zeros(1, dtype=torch.bfloat16)
        cases.append(("shape", wrong_shape))

        for message, state in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex((RuntimeError, TypeError), message):
                    load_prefix(tiny_student(), state)


class FakeTokenizer:
    def vocab_size(self) -> int:
        return 16

    def eos_id(self) -> int:
        return 2

    def encode(self, text, out_type=int):
        if text != "<turn|>" or out_type is not int:
            raise AssertionError("unexpected tokenizer encode request")
        return [3]

    def id_to_piece(self, token_id: int) -> str:
        return "<turn|>" if token_id == 3 else f"token-{token_id}"


def generation_student(*, max_physical_tokens: int = 131_072) -> Project01Student:
    architecture = StudentArchitecture(
        layers=15,
        hidden_size=8,
        q_heads=2,
        local_kv_heads=1,
        full_kv_heads=1,
        local_head_dim=4,
        full_head_dim=4,
        intermediate_size=12,
        vocab_size=16,
        max_physical_tokens=max_physical_tokens,
        short_max_sequence_tokens=16,
        sliding_window=8,
    )

    def fake_attention(q, _k, v, _metadata, _window_size):
        return v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)

    return Project01Student(
        architecture,
        frozen_embedding=torch.zeros(16, 8, dtype=torch.bfloat16),
        sliding_attention_impl=fake_attention,
        full_attention_impl=fake_attention,
    )


class HybridGenerationTests(unittest.TestCase):
    def test_prefill_and_each_decode_receive_student_prefix_hidden(self) -> None:
        module = importlib.import_module("project01_hybrid_tail_diagnostic")
        generate = getattr(module, "run_hybrid_generation", None)
        self.assertTrue(callable(generate), "hybrid generation loop is missing")

        class Teacher:
            def __init__(self) -> None:
                self.prefill_hidden: torch.Tensor | None = None
                self.decode_calls: list[tuple[int, int, torch.Tensor]] = []

            def hybrid_prefill_argmax(self, tokens, hidden) -> int:
                self.prefill_hidden = hidden.detach().clone()
                self.prompt_tokens = tuple(tokens)
                return 5

            def hybrid_decode_argmax(self, token_id, position, hidden) -> int:
                self.decode_calls.append((token_id, position, hidden.detach().clone()))
                return 2

        teacher = Teacher()
        observed_tokens: list[int] = []

        result = generate(
            generation_student(),
            teacher,
            [1, 4],
            FakeTokenizer(),
            on_token=observed_tokens.append,
        )

        self.assertEqual(result.generated_ids, (5, 2))
        self.assertEqual(observed_tokens, [5, 2])
        self.assertEqual(result.stop_reason, "eog")
        self.assertEqual(teacher.prompt_tokens, (1, 4))
        self.assertEqual(teacher.prefill_hidden.shape, (2, 8))
        self.assertEqual(len(teacher.decode_calls), 1)
        token_id, position, hidden = teacher.decode_calls[0]
        self.assertEqual((token_id, position), (5, 2))
        self.assertEqual(hidden.shape, (1, 8))
        self.assertEqual(hidden.dtype, torch.float32)
        self.assertTrue(hidden.is_contiguous())

    def test_rejects_any_student_context_other_than_131072(self) -> None:
        module = importlib.import_module("project01_hybrid_tail_diagnostic")
        generate = getattr(module, "run_hybrid_generation", None)
        self.assertTrue(callable(generate), "hybrid generation loop is missing")
        teacher = types.SimpleNamespace()
        with self.assertRaisesRegex(RuntimeError, "131072"):
            generate(
                generation_student(max_physical_tokens=32),
                teacher,
                [1, 4],
                FakeTokenizer(),
            )


if __name__ == "__main__":
    unittest.main()
