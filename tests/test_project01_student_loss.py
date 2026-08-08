#!/usr/bin/env python3

from __future__ import annotations

import unittest
from unittest import mock

import torch

import project01_student_loss
from project01_student_loss import (
    chunked_project01_distillation_loss,
    combine_losses,
    output_logit_kd,
    project01_distillation_loss,
)
from project01_teacher_target_fp8 import quantize_teacher_target_fp8


class StudentLossTests(unittest.TestCase):
    def test_chunked_loss_matches_direct_loss_and_masks_dummy_gradients(self) -> None:
        torch.manual_seed(7)
        token_count = 5
        width = 7
        vocab = 11
        teacher_hidden = {
            2 * layer: torch.randn(token_count, width, dtype=torch.float32)
            for layer in range(1, 16)
        }
        teacher_logits = torch.randn(token_count, vocab, dtype=torch.float32)
        valid_mask = torch.tensor([True, False, True, True, False])

        direct_hidden = {
            layer: torch.randn(token_count, width, requires_grad=True)
            for layer in range(1, 16)
        }
        direct_embedding = torch.randn(vocab, width, requires_grad=True)
        direct_final = direct_hidden[15]
        direct_logits = torch.tanh(
            (direct_final.float() @ direct_embedding.float().T) / 30.0
        ).mul(30.0)
        direct = project01_distillation_loss(
            teacher_hidden,
            direct_hidden,
            teacher_logits,
            direct_logits,
            valid_mask,
        )
        direct.total.backward()

        chunked_hidden = {
            layer: value.detach().clone().requires_grad_(True)
            for layer, value in direct_hidden.items()
        }
        chunked_embedding = direct_embedding.detach().clone().requires_grad_(True)
        chunked = chunked_project01_distillation_loss(
            teacher_hidden,
            chunked_hidden,
            teacher_logits,
            chunked_hidden[15],
            chunked_embedding,
            valid_mask,
            chunk_size=2,
            checkpoint_chunks=True,
        )
        chunked.total.backward()

        torch.testing.assert_close(chunked.total, direct.total)
        torch.testing.assert_close(chunked.hidden.mean, direct.hidden.mean)
        torch.testing.assert_close(chunked.output.loss, direct.output.loss)
        torch.testing.assert_close(chunked_embedding.grad, direct_embedding.grad)
        for layer in range(1, 16):
            torch.testing.assert_close(chunked_hidden[layer].grad, direct_hidden[layer].grad)
            self.assertGreater(chunked_hidden[layer].grad[0].abs().sum().item(), 0.0)
            self.assertEqual(chunked_hidden[layer].grad[[1, 4]].abs().sum().item(), 0.0)

    def test_chunked_scaled_fp8_decodes_only_active_slices(self) -> None:
        token_count = 5
        width = 4
        vocab = 6
        teacher_hidden = {
            2 * layer: quantize_teacher_target_fp8(torch.randn(token_count, width))
            for layer in range(1, 16)
        }
        teacher_logits = quantize_teacher_target_fp8(torch.randn(token_count, vocab))
        student_hidden = {
            layer: torch.randn(token_count, width, requires_grad=True)
            for layer in range(1, 16)
        }
        embedding = torch.randn(vocab, width, requires_grad=True)
        valid_mask = torch.tensor([True, True, False, True, False])

        with mock.patch(
            "project01_student_loss._output_chunk_terms",
            wraps=__import__("project01_student_loss")._output_chunk_terms,
        ) as output_chunk:
            result = chunked_project01_distillation_loss(
                teacher_hidden,
                student_hidden,
                teacher_logits,
                student_hidden[15],
                embedding,
                valid_mask,
                chunk_size=2,
                checkpoint_chunks=True,
            )
            result.total.backward()

        self.assertEqual(output_chunk.call_count, 4)
        self.assertTrue(
            all(call.args[0].shape[0] <= 2 for call in output_chunk.call_args_list)
        )
        self.assertTrue(torch.isfinite(result.total))

    def test_hidden_loss_is_equal_mean_of_fifteen_layers(self) -> None:
        torch.manual_seed(1)
        mask = torch.tensor([True, True, False])
        teacher = {2 * i: torch.randn(3, 7) for i in range(1, 16)}
        student = {i: torch.randn(3, 7, requires_grad=True) for i in range(1, 16)}
        result = project01_student_loss.hidden_projected_mse(teacher, student, mask)
        torch.testing.assert_close(result.mean, torch.stack(result.per_layer).mean())
        self.assertEqual(len(result.per_layer), 15)

    def test_hidden_projected_mse_matches_literal_valid_position_mean(self) -> None:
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
        teacher = {2 * layer: teacher_layer.clone() for layer in range(1, 16)}
        student = {layer: student_layer.clone() for layer in range(1, 16)}

        result = project01_student_loss.hidden_projected_mse(teacher, student, mask)

        # Valid-token squared errors are [1, 4] and [4, 1]: mean = 2.5.
        torch.testing.assert_close(result.mean, torch.tensor(2.5))
        for layer_loss in result.per_layer:
            torch.testing.assert_close(layer_loss, torch.tensor(2.5))

    def test_hidden_projected_mse_penalizes_common_channel_shift(self) -> None:
        mask = torch.tensor([True])
        teacher = {2 * layer: torch.zeros(1, 4) for layer in range(1, 16)}
        student = {
            layer: torch.full((1, 4), 3.0, requires_grad=True)
            for layer in range(1, 16)
        }

        result = project01_student_loss.hidden_projected_mse(teacher, student, mask)

        torch.testing.assert_close(result.mean, torch.tensor(9.0))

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

    def test_scaled_fp8_teacher_targets_preserve_loss_and_student_gradient(self) -> None:
        teacher_hidden_fp32 = {
            2 * layer: torch.tensor(
                [[-3.0, -0.5, 0.0, 2.0], [0.125, 1.0, 4.0, 9.0]],
                dtype=torch.float32,
            )
            for layer in range(1, 16)
        }
        teacher_logits_fp32 = torch.tensor(
            [[-4.0, -1.0, 0.5, 3.0], [0.0, 1.0, 2.0, 4.0]],
            dtype=torch.float32,
        )
        student_hidden_fp32 = {
            layer: torch.tensor(
                [[-2.0, 0.0, 1.0, 2.5], [0.5, 1.5, 2.5, 3.5]],
                dtype=torch.float32,
                requires_grad=True,
            )
            for layer in range(1, 16)
        }
        student_logits_fp32 = torch.tensor(
            [[-3.0, -0.5, 0.0, 2.0], [0.5, 1.0, 1.5, 3.0]],
            dtype=torch.float32,
            requires_grad=True,
        )
        mask = torch.tensor([True, True])
        baseline_hidden = project01_student_loss.hidden_projected_mse(
            teacher_hidden_fp32,
            student_hidden_fp32,
            mask,
        ).mean
        baseline_output = output_logit_kd(
            teacher_logits_fp32,
            student_logits_fp32,
            mask,
        ).loss
        baseline_total = combine_losses(baseline_hidden, baseline_output)
        baseline_total.backward()
        baseline_logit_gradient = student_logits_fp32.grad.detach().clone()

        student_hidden_fp8 = {
            layer: value.detach().clone().requires_grad_(True)
            for layer, value in student_hidden_fp32.items()
        }
        student_logits_fp8 = student_logits_fp32.detach().clone().requires_grad_(True)
        encoded_hidden = {
            layer: quantize_teacher_target_fp8(value)
            for layer, value in teacher_hidden_fp32.items()
        }
        encoded_logits = quantize_teacher_target_fp8(teacher_logits_fp32)
        fp8_hidden = project01_student_loss.hidden_projected_mse(
            encoded_hidden,
            student_hidden_fp8,
            mask,
        ).mean
        fp8_output = output_logit_kd(encoded_logits, student_logits_fp8, mask).loss
        fp8_total = combine_losses(fp8_hidden, fp8_output)
        fp8_total.backward()

        torch.testing.assert_close(fp8_total, baseline_total, rtol=0.02, atol=0.02)
        torch.testing.assert_close(
            student_logits_fp8.grad,
            baseline_logit_gradient,
            rtol=0.08,
            atol=0.01,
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
