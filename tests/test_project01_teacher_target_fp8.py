#!/usr/bin/env python3

from __future__ import annotations

import unittest
from unittest import mock

import torch

from project01_teacher_target_fp8 import (
    ScaledFP8Tensor,
    _validate_fp8_values_finite_chunked,
    quantize_teacher_target_fp8,
)


class TeacherTargetFP8Tests(unittest.TestCase):
    def test_fp8_finite_validation_is_chunked_and_detects_sentinel(self) -> None:
        raw = torch.zeros(10, dtype=torch.uint8)
        with mock.patch("torch.any", wraps=torch.any) as any_call:
            _validate_fp8_values_finite_chunked(raw, chunk_elements=3)
        self.assertEqual(any_call.call_count, 4)
        self.assertTrue(all(call.args[0].numel() <= 3 for call in any_call.call_args_list))

        raw[7] = 0x7F
        with self.assertRaisesRegex(FloatingPointError, "non-finite"):
            _validate_fp8_values_finite_chunked(raw, chunk_elements=3)

    def test_quantize_uses_fp8_values_and_one_bf16_scale_per_row(self) -> None:
        source = torch.tensor(
            [[-3.0, -0.5, 0.0, 2.0], [0.125, 1.0, 4.0, 9.0]],
            dtype=torch.float32,
        )

        encoded = quantize_teacher_target_fp8(source)

        self.assertEqual(encoded.values.dtype, torch.float8_e4m3fn)
        self.assertEqual(encoded.values.shape, source.shape)
        self.assertEqual(encoded.scales.dtype, torch.bfloat16)
        self.assertEqual(encoded.scales.shape, (2, 1))
        self.assertEqual(encoded.device, source.device)
        self.assertFalse(encoded.values.requires_grad)
        self.assertFalse(encoded.scales.requires_grad)

    def test_round_trip_preserves_deterministic_rows_with_fp8_accuracy(self) -> None:
        source = torch.tensor(
            [[-3.0, -0.5, 0.0, 2.0], [0.125, 1.0, 4.0, 9.0]],
            dtype=torch.float32,
        )

        decoded = quantize_teacher_target_fp8(source).to_fp32()

        torch.testing.assert_close(decoded, source, rtol=0.07, atol=0.01)
        self.assertEqual(decoded.dtype, torch.float32)

    def test_zero_row_uses_unit_scale_and_round_trips_exactly(self) -> None:
        source = torch.zeros(2, 5, dtype=torch.float32)

        encoded = quantize_teacher_target_fp8(source)

        torch.testing.assert_close(encoded.scales.float(), torch.ones(2, 1))
        torch.testing.assert_close(encoded.to_fp32(), source)

    def test_wrong_source_dtype_and_nonfinite_source_fail_loudly(self) -> None:
        with self.assertRaisesRegex(TypeError, "FP32"):
            quantize_teacher_target_fp8(torch.ones(2, 3, dtype=torch.bfloat16))
        with self.assertRaisesRegex(FloatingPointError, "non-finite"):
            quantize_teacher_target_fp8(
                torch.tensor([[1.0, float("nan")]], dtype=torch.float32)
            )

    def test_malformed_encoded_tensor_fails_loudly(self) -> None:
        with self.assertRaisesRegex(TypeError, "E4M3FN"):
            ScaledFP8Tensor(
                values=torch.ones(2, 3, dtype=torch.float32),
                scales=torch.ones(2, 1, dtype=torch.bfloat16),
            )
        with self.assertRaisesRegex(ValueError, "positive"):
            ScaledFP8Tensor(
                values=torch.ones(2, 3, dtype=torch.float8_e4m3fn),
                scales=torch.zeros(2, 1, dtype=torch.bfloat16),
            )


if __name__ == "__main__":
    unittest.main()
