#!/usr/bin/env python3

from __future__ import annotations

import unittest

import torch

from project01_student_loss import (
    chunked_project01_hidden_alignment,
    direct_hidden_alignment,
)
from project01_teacher_target_fp8 import quantize_teacher_target_fp8


TEACHER_LAYERS = tuple(range(2, 31, 2))
STUDENT_LAYERS = tuple(range(1, 16))


class StudentLossTests(unittest.TestCase):
    def test_direct_hidden_alignment_is_exact_half_mse_half_cosine(self) -> None:
        mask = torch.tensor([True, False, True])
        teacher_layer = torch.tensor(
            [[1.0, 2.0], [100.0, 100.0], [-1.0, 3.0]],
            dtype=torch.float32,
        )
        student_layer = torch.tensor(
            [[2.0, 4.0], [-100.0, -100.0], [1.0, 2.0]],
            dtype=torch.float32,
            requires_grad=True,
        )
        teacher = {layer: teacher_layer.clone() for layer in TEACHER_LAYERS}
        student = {layer: student_layer.clone() for layer in STUDENT_LAYERS}

        result = direct_hidden_alignment(teacher, student, mask)

        expected_mse = torch.tensor(2.5)
        valid_teacher = teacher_layer[mask]
        valid_student = student_layer[mask]
        expected_cosine_loss = 1.0 - torch.nn.functional.cosine_similarity(
            valid_student,
            valid_teacher,
            dim=-1,
        ).mean()
        expected_total = 0.5 * expected_mse + 0.5 * expected_cosine_loss
        torch.testing.assert_close(result.mse, expected_mse)
        torch.testing.assert_close(result.cosine_loss, expected_cosine_loss)
        torch.testing.assert_close(result.total, expected_total)
        torch.testing.assert_close(result.mse, torch.stack(result.per_layer_mse).mean())
        torch.testing.assert_close(
            result.cosine_loss,
            torch.stack(result.per_layer_cosine_loss).mean(),
        )
        self.assertEqual(len(result.per_layer_mse), 15)
        self.assertEqual(len(result.per_layer_cosine_loss), 15)

    def test_all_valid_positions_including_special_tokens_receive_gradients(self) -> None:
        # Position 0 represents a special token. The loss API has no special-token exclusion.
        mask = torch.tensor([True, True, False])
        teacher = {
            layer: torch.zeros(3, 4, dtype=torch.float32)
            for layer in TEACHER_LAYERS
        }
        student = {
            layer: torch.ones(3, 4, dtype=torch.float32, requires_grad=True)
            for layer in STUDENT_LAYERS
        }

        result = direct_hidden_alignment(teacher, student, mask)
        result.total.backward()

        for layer in STUDENT_LAYERS:
            self.assertGreater(student[layer].grad[0].abs().sum().item(), 0.0)
            self.assertGreater(student[layer].grad[1].abs().sum().item(), 0.0)
            self.assertEqual(student[layer].grad[2].abs().sum().item(), 0.0)

    def test_chunked_fp8_loss_matches_direct_loss_and_gradient(self) -> None:
        torch.manual_seed(7)
        token_count = 5
        width = 11
        mask = torch.tensor([True, True, False, True, False])
        teacher_fp32 = {
            layer: torch.randn(token_count, width, dtype=torch.float32)
            for layer in TEACHER_LAYERS
        }
        teacher_fp8 = {
            layer: quantize_teacher_target_fp8(value)
            for layer, value in teacher_fp32.items()
        }
        baseline_student = {
            layer: torch.randn(token_count, width, requires_grad=True)
            for layer in STUDENT_LAYERS
        }
        chunked_student = {
            layer: value.detach().clone().requires_grad_(True)
            for layer, value in baseline_student.items()
        }

        baseline = direct_hidden_alignment(
            {layer: teacher_fp8[layer].to_fp32() for layer in TEACHER_LAYERS},
            baseline_student,
            mask,
        )
        baseline.total.backward()
        chunked = chunked_project01_hidden_alignment(
            teacher_fp8,
            chunked_student,
            mask,
            chunk_size=2,
            checkpoint_chunks=True,
        )
        chunked.total.backward()

        torch.testing.assert_close(chunked.total, baseline.total)
        torch.testing.assert_close(chunked.mse, baseline.mse)
        torch.testing.assert_close(chunked.cosine_loss, baseline.cosine_loss)
        for layer in STUDENT_LAYERS:
            torch.testing.assert_close(
                chunked_student[layer].grad,
                baseline_student[layer].grad,
            )

    def test_wrong_layer_keys_shapes_masks_and_nonfinite_values_fail_loudly(self) -> None:
        teacher = {
            layer: torch.zeros(2, 3, dtype=torch.float32)
            for layer in TEACHER_LAYERS
        }
        student = {
            layer: torch.zeros(2, 3, dtype=torch.float32)
            for layer in STUDENT_LAYERS
        }
        mask = torch.ones(2, dtype=torch.bool)

        with self.assertRaisesRegex(ValueError, "teacher hidden keys"):
            direct_hidden_alignment({2: teacher[2]}, student, mask)
        with self.assertRaisesRegex(ValueError, "hidden shape mismatch"):
            direct_hidden_alignment(
                teacher,
                {**student, 15: torch.zeros(2, 4)},
                mask,
            )
        with self.assertRaisesRegex(ValueError, "at least one valid position"):
            direct_hidden_alignment(teacher, student, torch.zeros(2, dtype=torch.bool))
        with self.assertRaisesRegex(FloatingPointError, "teacher_hidden\[2\]"):
            direct_hidden_alignment(
                {**teacher, 2: torch.tensor([[float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0]])},
                student,
                mask,
            )


if __name__ == "__main__":
    unittest.main()
