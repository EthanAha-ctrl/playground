#!/usr/bin/env python3
"""CUDA gate for Ling teacher-target collection and FP32 release."""

from __future__ import annotations

import gc
from dataclasses import dataclass
import unittest

import torch

from project01_student_data import LogicalSequence, pack_student_batch
from project01_teacher_target_fp8 import FP8_DTYPE, ScaledFP8Tensor
from train_project01_student import collect_teacher_targets


TOKEN_COUNT = 512
TEACHER_HIDDEN = 1_536
TEACHER_VOCAB = 157_184
CHUNK_SIZE = 256
ROUTER_LAYERS = tuple(range(2, 25, 2))
FINAL_LAYER = 24


@dataclass(frozen=True)
class TeacherDistillationTargets:
    router_inputs: dict[int, torch.Tensor]
    final_output: torch.Tensor


class TinyCudaTeacher:
    def __init__(self) -> None:
        self.capture_requests: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def distillation_chunks_for_packed_batch(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        sequence_ids: torch.Tensor,
        *,
        hidden_layer_numbers: tuple[int, ...],
        router_input_layer_numbers: tuple[int, ...],
        chunk_size: int,
    ):
        del positions, sequence_ids
        request = (
            tuple(router_input_layer_numbers),
            tuple(hidden_layer_numbers),
        )
        self.capture_requests.append(request)
        if tuple(router_input_layer_numbers) != ROUTER_LAYERS:
            raise AssertionError("expected Ling router capture layers 2,4,...,24")
        if tuple(hidden_layer_numbers) != (FINAL_LAYER,):
            raise AssertionError("expected an independent Ling T24 final capture")
        if chunk_size != CHUNK_SIZE:
            raise AssertionError("unexpected teacher chunk size")
        for start in range(0, tokens.numel(), chunk_size):
            end = min(start + chunk_size, tokens.numel())
            hidden = torch.linspace(
                -2.0,
                2.0,
                steps=(end - start) * TEACHER_HIDDEN,
                dtype=torch.float32,
                device="cuda:0",
            ).reshape(1, end - start, TEACHER_HIDDEN)
            yield start, end, TeacherDistillationTargets(
                router_inputs={
                    layer: hidden + float(layer) / 100.0 for layer in ROUTER_LAYERS
                },
                final_output=hidden + 0.75,
            )


class TeacherTargetFP8CudaIntegration(unittest.TestCase):
    def test_collector_keeps_only_thirteen_scaled_fp8_targets_after_return(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the FP8 teacher-target integration gate")
        sequence = LogicalSequence.from_identity_ids(
            [index % TEACHER_VOCAB for index in range(TOKEN_COUNT)],
            physical_row=0,
        )
        batch = pack_student_batch(
            [sequence],
            phase="phase1",
            max_tokens=TOKEN_COUNT,
            remaining_eligible_budget=TOKEN_COUNT,
        ).to("cuda:0")
        gc.collect()
        torch.cuda.synchronize()
        baseline_allocated = torch.cuda.memory_allocated()

        teacher = TinyCudaTeacher()
        targets = collect_teacher_targets(
            teacher,
            batch,
            chunk_size=CHUNK_SIZE,
        )
        gc.collect()
        torch.cuda.synchronize()

        self.assertEqual(
            teacher.capture_requests,
            [(ROUTER_LAYERS, (FINAL_LAYER,))],
        )
        self.assertEqual(tuple(targets.router_inputs), ROUTER_LAYERS)
        encoded = [*targets.router_inputs.values(), targets.final_output]
        self.assertEqual(len(encoded), 13)
        for target in encoded:
            self.assertIsInstance(target, ScaledFP8Tensor)
            self.assertEqual(target.shape, (TOKEN_COUNT, TEACHER_HIDDEN))
            self.assertEqual(target.values.dtype, FP8_DTYPE)
            self.assertEqual(target.scales.dtype, torch.bfloat16)
            self.assertFalse(target.values.is_inference())
            self.assertFalse(target.scales.is_inference())
        storage_bytes = sum(
            target.values.numel() * target.values.element_size()
            + target.scales.numel() * target.scales.element_size()
            for target in encoded
        )
        live_delta = torch.cuda.memory_allocated() - baseline_allocated
        self.assertLessEqual(
            live_delta,
            storage_bytes + 4 * 1024 * 1024,
            "collector retained FP32 teacher temporaries after return",
        )


if __name__ == "__main__":
    unittest.main()
