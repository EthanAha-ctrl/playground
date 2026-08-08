#!/usr/bin/env python3
"""Tiny CUDA gate for chunked FP8 teacher-target collection and FP32 release."""

from __future__ import annotations

import gc
import unittest

import numpy as np
import torch

from llama_cpp_gemma4_teacher import LlamaCppDistillationBuffers
from project01_student_data import LogicalSequence, pack_student_batch
from project01_teacher_target_fp8 import FP8_DTYPE, ScaledFP8Tensor
from train_project01_student import TEACHER_LAYERS, collect_teacher_targets


TOKEN_COUNT = 2_048
TEACHER_HIDDEN = 32
STUDENT_HIDDEN = 16
CHUNK_SIZE = 256


class TinyCudaTeacher:
    def distillation_chunks_for_packed_batch(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        sequence_ids: torch.Tensor,
        *,
        hidden_layer_numbers: tuple[int, ...],
        chunk_size: int,
    ):
        del positions, sequence_ids
        if tuple(hidden_layer_numbers) != TEACHER_LAYERS:
            raise AssertionError("unexpected teacher layer request")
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
            yield start, end, LlamaCppDistillationBuffers(
                hidden_states={layer: hidden for layer in TEACHER_LAYERS}
            )


class TeacherTargetFP8CudaIntegration(unittest.TestCase):
    def test_collector_keeps_only_scaled_fp8_targets_after_return(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the FP8 teacher-target integration gate")
        mapping = np.arange(8_000, dtype=np.int64)
        sequence = LogicalSequence.from_student_ids(
            [index % 8_000 for index in range(TOKEN_COUNT)],
            mapping,
            special_student_ids=frozenset(),
        )
        batch = pack_student_batch(
            [sequence],
            phase="reasoning",
            max_tokens=TOKEN_COUNT,
            remaining_eligible_budget=TOKEN_COUNT,
        ).to("cuda:0")
        generator = torch.Generator(device="cuda:0").manual_seed(7)
        bases = {
            layer: torch.randn(
                TEACHER_HIDDEN,
                STUDENT_HIDDEN,
                dtype=torch.float32,
                device="cuda:0",
                generator=generator,
            )
            for layer in TEACHER_LAYERS
        }
        selected_embedding = torch.randn(
            8_000,
            TEACHER_HIDDEN,
            dtype=torch.float32,
            device="cuda:0",
            generator=generator,
        )
        warmup_hidden = torch.zeros(1, TEACHER_HIDDEN, dtype=torch.float32, device="cuda:0")
        warmup_logits = warmup_hidden @ selected_embedding.T
        del warmup_hidden, warmup_logits
        gc.collect()
        torch.cuda.synchronize()
        baseline_allocated = torch.cuda.memory_allocated()

        targets = collect_teacher_targets(
            TinyCudaTeacher(),
            batch,
            bases,
            selected_embedding,
            chunk_size=CHUNK_SIZE,
        )
        gc.collect()
        torch.cuda.synchronize()

        encoded = [*targets.projected_hidden.values(), targets.logits_8k]
        for target in encoded:
            self.assertIsInstance(target, ScaledFP8Tensor)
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
        self.assertLessEqual(live_delta, storage_bytes + 4 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
