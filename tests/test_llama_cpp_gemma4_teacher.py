from __future__ import annotations

import unittest

import torch

from llama_cpp_gemma4_teacher import (
    LlamaCppGenerationResult,
    NUM_LAYERS,
    _merge_mean_m2,
    _normalize_hidden_layer_numbers,
    _validate_generation_parameters,
)


class HiddenLayerContractTests(unittest.TestCase):
    def test_layer_numbers_preserve_requested_order(self) -> None:
        self.assertEqual(
            _normalize_hidden_layer_numbers([2, 4, NUM_LAYERS]),
            (2, 4, NUM_LAYERS),
        )

    def test_layer_numbers_must_be_nonempty_unique_and_in_range(self) -> None:
        for invalid in ([], [0], [NUM_LAYERS + 1], [2, 2]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    _normalize_hidden_layer_numbers(invalid)


class ChanMergeTests(unittest.TestCase):
    def test_merged_mean_and_m2_match_direct_statistics(self) -> None:
        first = torch.tensor(
            [[1.0, 2.0, 4.0], [3.0, 8.0, 5.0]],
            dtype=torch.float64,
        )
        second = torch.tensor(
            [[7.0, 1.0, 9.0], [2.0, 6.0, 3.0], [5.0, 4.0, 8.0]],
            dtype=torch.float64,
        )

        first_mean = first.mean(dim=0)
        first_centered = first - first_mean
        first_m2 = first_centered.T @ first_centered
        second_mean = second.mean(dim=0)
        second_centered = second - second_mean
        second_m2 = second_centered.T @ second_centered

        count, mean, m2 = _merge_mean_m2(
            first.shape[0],
            first_mean,
            first_m2,
            second.shape[0],
            second_mean,
            second_m2,
        )

        combined = torch.cat((first, second), dim=0)
        expected_mean = combined.mean(dim=0)
        expected_centered = combined - expected_mean
        expected_m2 = expected_centered.T @ expected_centered
        self.assertEqual(count, combined.shape[0])
        torch.testing.assert_close(mean, expected_mean)
        torch.testing.assert_close(m2, expected_m2)


class SampledGenerationContractTests(unittest.TestCase):
    def test_result_contract(self) -> None:
        result = LlamaCppGenerationResult(
            generated_token_ids=[1, 2],
            stopped_on_eog=True,
            prompt_ms=3.0,
            decode_ms=4.0,
        )
        self.assertEqual(result.generated_token_ids, [1, 2])
        self.assertTrue(result.stopped_on_eog)

    def test_sampling_parameters_accept_fixed_project_values(self) -> None:
        _validate_generation_parameters(
            max_new_tokens=1024,
            top_k=64,
            top_p=0.95,
            temperature=1.0,
            seed=0xFFFFFFFF,
            vocab_size=262144,
        )

    def test_sampling_parameters_fail_loudly(self) -> None:
        cases = (
            {"max_new_tokens": 0, "top_k": 64, "top_p": 0.95, "temperature": 1.0, "seed": 0},
            {"max_new_tokens": 1, "top_k": 0, "top_p": 0.95, "temperature": 1.0, "seed": 0},
            {"max_new_tokens": 1, "top_k": 64, "top_p": 0.0, "temperature": 1.0, "seed": 0},
            {"max_new_tokens": 1, "top_k": 64, "top_p": 1.01, "temperature": 1.0, "seed": 0},
            {"max_new_tokens": 1, "top_k": 64, "top_p": 0.95, "temperature": 0.0, "seed": 0},
            {"max_new_tokens": 1, "top_k": 64, "top_p": 0.95, "temperature": 1.0, "seed": -1},
            {"max_new_tokens": 1, "top_k": 64, "top_p": 0.95, "temperature": 1.0, "seed": 0x100000000},
        )
        for values in cases:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    _validate_generation_parameters(vocab_size=262144, **values)


if __name__ == "__main__":
    unittest.main()
