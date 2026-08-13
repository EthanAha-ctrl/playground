#!/usr/bin/env python3

from __future__ import annotations

import unittest
from unittest import mock

import torch

import project01_student_loss as student_loss_module
from project01_student_loss import (
    chunked_project01_alignment,
    direct_project01_alignment,
)
from project01_teacher_target_fp8 import quantize_teacher_target_fp8


ROUTER_TEACHER_LAYERS = tuple(range(2, 25, 2))
ROUTER_STUDENT_BLOCKS = tuple(range(1, 13))


class StudentLossTests(unittest.TestCase):
    def ling_supervision_contract(self):
        return mock.patch.multiple(
            student_loss_module,
            ROUTER_TEACHER_LAYERS=ROUTER_TEACHER_LAYERS,
            ROUTER_STUDENT_BLOCKS=ROUTER_STUDENT_BLOCKS,
        )

    def test_direct_alignment_weights_all_thirteen_supervision_points_equally(self) -> None:
        self.assertEqual(
            student_loss_module.ROUTER_TEACHER_LAYERS,
            ROUTER_TEACHER_LAYERS,
            "Ling loss must supervise teacher layers 2,4,...,24",
        )
        self.assertEqual(
            student_loss_module.ROUTER_STUDENT_BLOCKS,
            ROUTER_STUDENT_BLOCKS,
            "Ling loss must supervise student blocks 1,...,12",
        )
        mask = torch.tensor([True])
        teacher_router_value = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
        teacher_router = {
            layer: teacher_router_value.clone() for layer in ROUTER_TEACHER_LAYERS
        }
        student_router = {
            block: torch.tensor(
                [[float(block + 1), 0.0]],
                dtype=torch.float32,
                requires_grad=True,
            )
            for block in ROUTER_STUDENT_BLOCKS
        }
        teacher_final = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
        student_final = torch.tensor(
            [[0.0, 1.0]], dtype=torch.float32, requires_grad=True
        )

        result = direct_project01_alignment(
            teacher_router,
            student_router,
            teacher_final,
            student_final,
            mask,
        )

        torch.testing.assert_close(result.router_mse, torch.tensor(325.0 / 12.0))
        torch.testing.assert_close(result.router_cosine_loss, torch.tensor(0.0))
        torch.testing.assert_close(result.final_mse, torch.tensor(1.0))
        torch.testing.assert_close(result.final_cosine_loss, torch.tensor(1.0))
        torch.testing.assert_close(result.router_total, torch.tensor(325.0 / 24.0))
        torch.testing.assert_close(result.final_total, torch.tensor(1.0))
        torch.testing.assert_close(result.mse, torch.tensor(326.0 / 13.0))
        torch.testing.assert_close(result.cosine_loss, torch.tensor(1.0 / 13.0))
        torch.testing.assert_close(result.total, torch.tensor(327.0 / 26.0))
        self.assertEqual(len(result.per_router_mse), 12)
        self.assertEqual(len(result.per_router_cosine_loss), 12)

    def test_all_valid_positions_including_special_tokens_receive_gradients(self) -> None:
        # Position 0 represents a special token. The loss API has no special-token exclusion.
        mask = torch.tensor([True, True, False])
        teacher_router = {
            layer: torch.zeros(3, 4, dtype=torch.float32)
            for layer in ROUTER_TEACHER_LAYERS
        }
        student_router = {
            layer: torch.ones(3, 4, dtype=torch.float32, requires_grad=True)
            for layer in ROUTER_STUDENT_BLOCKS
        }
        teacher_final = torch.zeros(3, 4, dtype=torch.float32)
        student_final = torch.ones(3, 4, dtype=torch.float32, requires_grad=True)

        with self.ling_supervision_contract():
            result = direct_project01_alignment(
                teacher_router,
                student_router,
                teacher_final,
                student_final,
                mask,
            )
        result.total.backward()

        for block in ROUTER_STUDENT_BLOCKS:
            self.assertGreater(student_router[block].grad[0].abs().sum().item(), 0.0)
            self.assertGreater(student_router[block].grad[1].abs().sum().item(), 0.0)
            self.assertEqual(student_router[block].grad[2].abs().sum().item(), 0.0)
        self.assertGreater(student_final.grad[0].abs().sum().item(), 0.0)
        self.assertGreater(student_final.grad[1].abs().sum().item(), 0.0)
        self.assertEqual(student_final.grad[2].abs().sum().item(), 0.0)

    def test_chunked_fp8_loss_matches_direct_loss_and_gradient(self) -> None:
        torch.manual_seed(7)
        token_count = 5
        width = 11
        mask = torch.tensor([True, True, False, True, False])
        teacher_router_fp32 = {
            layer: torch.randn(token_count, width, dtype=torch.float32)
            for layer in ROUTER_TEACHER_LAYERS
        }
        teacher_router_fp8 = {
            layer: quantize_teacher_target_fp8(value)
            for layer, value in teacher_router_fp32.items()
        }
        teacher_final_fp32 = torch.randn(token_count, width, dtype=torch.float32)
        teacher_final_fp8 = quantize_teacher_target_fp8(teacher_final_fp32)
        baseline_student_router = {
            layer: torch.randn(token_count, width, requires_grad=True)
            for layer in ROUTER_STUDENT_BLOCKS
        }
        chunked_student_router = {
            layer: value.detach().clone().requires_grad_(True)
            for layer, value in baseline_student_router.items()
        }
        baseline_student_final = torch.randn(token_count, width, requires_grad=True)
        chunked_student_final = baseline_student_final.detach().clone().requires_grad_(True)

        with self.ling_supervision_contract():
            baseline = direct_project01_alignment(
                {
                    layer: teacher_router_fp8[layer].to_fp32()
                    for layer in ROUTER_TEACHER_LAYERS
                },
                baseline_student_router,
                teacher_final_fp8.to_fp32(),
                baseline_student_final,
                mask,
            )
            baseline.total.backward()
            chunked = chunked_project01_alignment(
                teacher_router_fp8,
                chunked_student_router,
                teacher_final_fp8,
                chunked_student_final,
                mask,
                chunk_size=2,
                checkpoint_chunks=True,
            )
            chunked.total.backward()

        torch.testing.assert_close(chunked.total, baseline.total)
        torch.testing.assert_close(chunked.mse, baseline.mse)
        torch.testing.assert_close(chunked.cosine_loss, baseline.cosine_loss)
        for layer in ROUTER_STUDENT_BLOCKS:
            torch.testing.assert_close(
                chunked_student_router[layer].grad,
                baseline_student_router[layer].grad,
            )
        torch.testing.assert_close(chunked_student_final.grad, baseline_student_final.grad)

    def test_wrong_layer_keys_shapes_masks_and_nonfinite_values_fail_loudly(self) -> None:
        teacher_router = {
            layer: torch.zeros(2, 3, dtype=torch.float32)
            for layer in ROUTER_TEACHER_LAYERS
        }
        student_router = {
            layer: torch.zeros(2, 3, dtype=torch.float32)
            for layer in ROUTER_STUDENT_BLOCKS
        }
        teacher_final = torch.zeros(2, 3, dtype=torch.float32)
        student_final = torch.zeros(2, 3, dtype=torch.float32)
        mask = torch.ones(2, dtype=torch.bool)

        with self.ling_supervision_contract():
            with self.assertRaisesRegex(ValueError, "teacher router keys"):
                direct_project01_alignment(
                    {2: teacher_router[2]}, student_router, teacher_final, student_final, mask
                )
            with self.assertRaisesRegex(ValueError, "router shape mismatch"):
                direct_project01_alignment(
                    teacher_router,
                    {**student_router, 12: torch.zeros(2, 4)},
                    teacher_final,
                    student_final,
                    mask,
                )
            with self.assertRaisesRegex(ValueError, "at least one valid position"):
                direct_project01_alignment(
                    teacher_router,
                    student_router,
                    teacher_final,
                    student_final,
                    torch.zeros(2, dtype=torch.bool),
                )
            with self.assertRaisesRegex(FloatingPointError, r"teacher_router_input\[2\]"):
                direct_project01_alignment(
                    {
                        **teacher_router,
                        2: torch.tensor(
                            [[float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0]]
                        ),
                    },
                    student_router,
                    teacher_final,
                    student_final,
                    mask,
                )


if __name__ == "__main__":
    unittest.main()
