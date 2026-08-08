#!/usr/bin/env python3

from __future__ import annotations

import tempfile
import unittest
import hashlib
import json
from pathlib import Path
from unittest import mock

import torch
import numpy as np

from project01_student_config import OptimizerConfig
from project01_student_data import LogicalSequence
from train_project01_student import (
    _prepare_teacher_cpu_inputs,
    _split_teacher_cpu_sequences,
    _validate_compile_gate_metrics,
    TokenCosineScheduler,
    _load_passing_gate,
    build_optimizer,
    compile_student_strict,
    iter_physical_batches,
    load_teacher_pca_bases,
    TeacherTargets,
)
from project01_teacher_target_fp8 import quantize_teacher_target_fp8


class SchedulerTests(unittest.TestCase):
    def test_scheduler_is_global_and_phase_transparent(self) -> None:
        scheduler = TokenCosineScheduler(
            total_tokens=100_000_000,
            warmup_fraction=0.02,
            peak_lr=3e-4,
            final_lr_fraction=0.1,
        )
        before = scheduler.lr_at(49_999_999)
        after = scheduler.lr_at(50_000_000)
        self.assertLess(abs(after - before), 1e-10)
        self.assertEqual(scheduler.lr_at(0), 0.0)
        self.assertAlmostEqual(scheduler.lr_at(100_000_000), 3e-5)

    def test_scheduler_rejects_out_of_range_progress(self) -> None:
        scheduler = TokenCosineScheduler(100, 0.02, 3e-4, 0.1)
        for progress in (-1, 101):
            with self.assertRaises(ValueError):
                scheduler.lr_at(progress)


class GateBatchTests(unittest.TestCase):
    def test_reasoning_gate_uses_largest_complete_prefix_without_splitting(self) -> None:
        mapping = np.arange(32, dtype=np.int64)
        sequences = [
            LogicalSequence.from_student_ids(
                list(range(length)),
                mapping,
                special_student_ids=frozenset(),
                physical_row=row,
            )
            for row, length in enumerate((6, 4, 3))
        ]
        batch = next(
            iter_physical_batches(
                sequences,
                phase="reasoning",
                eligible_budget=13,
                max_tokens=10,
            )
        )
        self.assertEqual(batch.student_ids.numel(), 10)
        self.assertEqual(batch.physical_rows, (0, 1))
        self.assertEqual(batch.cu_seqlens.tolist(), [0, 6, 10])

    def test_passing_gate_accepts_near_capacity_complete_trajectories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "profile.json"
            config.write_text("{}\n", encoding="utf-8")
            report = root / "gate.json"
            report.write_text(
                json.dumps(
                    {
                        "status": "passed",
                        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                        "full_128k_step": {"physical_tokens": 129_963},
                    }
                ),
                encoding="utf-8",
            )
            loaded = _load_passing_gate(report, config)
            self.assertEqual(loaded["full_128k_step"]["physical_tokens"], 129_963)


class CompileMetricTests(unittest.TestCase):
    def test_late_layer_drift_is_reported_without_rejecting_healthy_first_layer(self) -> None:
        _validate_compile_gate_metrics(
            eager_repeat_error=0.0,
            layer_cosines={1: 0.9999, 15: 0.25},
            compiled_values_finite=True,
            compiled_gradients_finite=True,
        )

    def test_low_first_layer_cosine_is_fatal(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "first-layer cosine"):
            _validate_compile_gate_metrics(
                eager_repeat_error=0.0,
                layer_cosines={1: 0.998, 15: 0.998},
                compiled_values_finite=True,
                compiled_gradients_finite=True,
            )


class TeacherBoundaryTests(unittest.TestCase):
    def test_teacher_targets_reject_fp32_storage(self) -> None:
        fp32 = torch.ones(2, 3, dtype=torch.float32)
        with self.assertRaisesRegex(TypeError, "scaled FP8"):
            TeacherTargets(
                projected_hidden={layer: fp32 for layer in range(2, 31, 2)},
                logits_8k=fp32,
            )

        encoded = quantize_teacher_target_fp8(fp32)
        targets = TeacherTargets(
            projected_hidden={layer: encoded for layer in range(2, 31, 2)},
            logits_8k=encoded,
        )
        self.assertEqual(targets.logits_8k.values.dtype, torch.float8_e4m3fn)

    def test_teacher_metadata_is_explicit_contiguous_cpu_int32(self) -> None:
        teacher_ids, positions, sequence_ids = _prepare_teacher_cpu_inputs(
            torch.tensor([10, 11, 12], dtype=torch.long),
            torch.tensor([0, 1, 0], dtype=torch.long),
            torch.tensor([0, 0, 1], dtype=torch.long),
        )
        for tensor in (teacher_ids, positions, sequence_ids):
            self.assertEqual(tensor.device.type, "cpu")
            self.assertEqual(tensor.dtype, torch.int32)
            self.assertTrue(tensor.is_contiguous())

    def test_teacher_sequences_are_serialized_with_local_sequence_zero(self) -> None:
        teacher_ids = torch.tensor([10, 11, 12, 13, 14], dtype=torch.int32)
        positions = torch.tensor([0, 1, 2, 0, 1], dtype=torch.int32)
        sequence_ids = torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32)
        sequences = _split_teacher_cpu_sequences(
            teacher_ids,
            positions,
            sequence_ids,
            torch.tensor([0, 3, 5], dtype=torch.int32),
        )
        self.assertEqual(len(sequences), 2)
        self.assertEqual(sequences[0][0].tolist(), [10, 11, 12])
        self.assertEqual(sequences[1][1].tolist(), [0, 1])
        self.assertEqual(sequences[0][2].tolist(), [0, 0, 0])
        self.assertEqual(sequences[1][2].tolist(), [0, 0])


class OptimizerTests(unittest.TestCase):
    def test_adam_moments_are_bf16_after_first_step(self) -> None:
        model = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
        config = OptimizerConfig("AdamW", 3e-4, (0.9, 0.95), 1e-8, 0.01, 1.0)
        optimizer = build_optimizer(model, config)
        model(torch.ones(2, 4, dtype=torch.bfloat16)).float().sum().backward()
        optimizer.step()
        for state in optimizer.state.values():
            self.assertEqual(state["exp_avg"].dtype, torch.bfloat16)
            self.assertEqual(state["exp_avg_sq"].dtype, torch.bfloat16)

    def test_compile_contract_has_no_eager_fallback(self) -> None:
        model = torch.nn.Linear(2, 2)
        with mock.patch("torch.compile", return_value="compiled") as compile_mock:
            self.assertEqual(compile_student_strict(model), "compiled")
        compile_mock.assert_called_once_with(
            model,
            backend="inductor",
            mode="default",
            fullgraph=True,
            dynamic=True,
        )


class PCALoaderTests(unittest.TestCase):
    def test_loader_requires_direct_projection_and_exact_layers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pca.pt"
            pca = {
                layer: {
                    "mean": torch.zeros(5, dtype=torch.float64),
                    "eigenvalues": torch.ones(5, dtype=torch.float64),
                    "basis": torch.eye(5, 3, dtype=torch.float64),
                }
                for layer in range(2, 31, 2)
            }
            torch.save(
                {
                    "schema_version": 1,
                    "projection": "teacher_hidden @ teacher_pca",
                    "mean_subtracted_in_projection": False,
                    "provenance_sha256": "a" * 64,
                    "pca": pca,
                },
                path,
            )
            bases, provenance = load_teacher_pca_bases(
                path,
                device="cpu",
                teacher_hidden_size=5,
                student_hidden_size=3,
            )
            self.assertEqual(tuple(bases), tuple(range(2, 31, 2)))
            self.assertEqual(bases[2].dtype, torch.float32)
            self.assertEqual(provenance, "a" * 64)


if __name__ == "__main__":
    unittest.main()
