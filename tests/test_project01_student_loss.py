#!/usr/bin/env python3

from __future__ import annotations

import unittest

import torch

from project01_student_loss import (
    combine_losses,
    hidden_channel_ce,
    output_logit_kd,
)


class StudentLossTests(unittest.TestCase):
    def test_hidden_loss_is_equal_mean_of_fifteen_layers(self) -> None:
        torch.manual_seed(1)
        mask = torch.tensor([True, True, False])
        teacher = {2 * i: torch.randn(3, 7) for i in range(1, 16)}
        student = {i: torch.randn(3, 7, requires_grad=True) for i in range(1, 16)}
        result = hidden_channel_ce(teacher, student, mask)
        torch.testing.assert_close(result.mean, torch.stack(result.per_layer).mean())
        self.assertEqual(len(result.per_layer), 15)

    def test_output_kd_matches_manual_soft_target_ce_and_backpropagates(self) -> None:
        teacher = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 2.0]])
        student = torch.tensor([[1.0, 0.5, -0.5], [0.0, 0.0, 0.0]], requires_grad=True)
        mask = torch.tensor([True, False])
        actual = output_logit_kd(teacher, student, mask)
        expected = -(
            torch.softmax(teacher[0], dim=-1) * torch.log_softmax(student[0], dim=-1)
        ).sum()
        torch.testing.assert_close(actual.loss, expected)
        actual.loss.backward()
        self.assertGreater(student.grad[0].abs().sum().item(), 0.0)
        self.assertEqual(student.grad[1].abs().sum().item(), 0.0)

    def test_total_loss_is_fixed_convex_combination(self) -> None:
        torch.testing.assert_close(
            combine_losses(torch.tensor(4.0), torch.tensor(2.0)),
            torch.tensor(3.8),
        )

    def test_empty_mask_and_nonfinite_targets_fail_loudly(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one valid position"):
            output_logit_kd(torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(2, dtype=torch.bool))
        with self.assertRaisesRegex(FloatingPointError, "teacher_logits contains non-finite"):
            output_logit_kd(
                torch.tensor([[float("nan"), 0.0]]),
                torch.zeros(1, 2),
                torch.ones(1, dtype=torch.bool),
            )


if __name__ == "__main__":
    unittest.main()
