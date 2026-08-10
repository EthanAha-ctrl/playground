#!/usr/bin/env python3

from __future__ import annotations

import unittest

import torch

from project01_eval_logits import (
    full_vocab_distribution_metrics,
    select_fixed_prompts,
)


class FullVocabularyDistributionTests(unittest.TestCase):
    def test_softcapped_entropy_and_top1_match_hand_derived_values(self) -> None:
        hidden = torch.tensor([1.0, 0.0], dtype=torch.float32)
        embedding = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
            dtype=torch.bfloat16,
        )

        result = full_vocab_distribution_metrics(hidden, embedding)

        self.assertEqual(result.top1_id, 0)
        self.assertAlmostEqual(result.entropy, 0.8325526936017725, places=6)

    def test_invalid_distribution_inputs_fail_loudly(self) -> None:
        hidden = torch.ones(2, dtype=torch.float32)
        embedding = torch.ones(3, 2, dtype=torch.bfloat16)
        invalid_calls = (
            lambda: full_vocab_distribution_metrics(hidden.bfloat16(), embedding),
            lambda: full_vocab_distribution_metrics(hidden.reshape(1, 2), embedding),
            lambda: full_vocab_distribution_metrics(hidden, embedding.reshape(1, 3, 2)),
            lambda: full_vocab_distribution_metrics(hidden, embedding[:, :1]),
            lambda: full_vocab_distribution_metrics(hidden, embedding, softcap=0.0),
            lambda: full_vocab_distribution_metrics(
                torch.tensor([float("nan"), 0.0]),
                embedding,
            ),
        )
        for call in invalid_calls:
            with self.assertRaises((TypeError, ValueError, FloatingPointError)):
                call()


class PromptSelectionTests(unittest.TestCase):
    def test_explicit_prompt_ids_preserve_requested_order(self) -> None:
        rows = [
            {"id": 1, "prompt": "one"},
            {"id": 2, "prompt": "two"},
            {"id": 3, "prompt": "three"},
        ]
        selected = select_fixed_prompts(rows, [3, 1])
        self.assertEqual([row["id"] for row in selected], [3, 1])
        self.assertEqual(select_fixed_prompts(rows, None), rows)

    def test_duplicate_or_unknown_prompt_ids_fail_loudly(self) -> None:
        rows = [{"id": 1, "prompt": "one"}, {"id": 2, "prompt": "two"}]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            select_fixed_prompts(rows, [1, 1])
        with self.assertRaisesRegex(ValueError, "unknown"):
            select_fixed_prompts(rows, [3])


if __name__ == "__main__":
    unittest.main()
