from __future__ import annotations

import unittest

import torch

from llama_cpp_gemma4_teacher import (
    NUM_LAYERS,
    _merge_mean_m2,
    _normalize_hidden_layer_numbers,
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


if __name__ == "__main__":
    unittest.main()
