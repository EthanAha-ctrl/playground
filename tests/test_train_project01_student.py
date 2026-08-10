#!/usr/bin/env python3

from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from project01_student_config import OptimizerConfig
from project01_student_loss import HiddenMSEOutput
from project01_teacher_target_fp8 import quantize_teacher_target_fp8
from train_project01_student import (
    GradientStepResult,
    TeacherTargets,
    TokenCosineScheduler,
    TokenWeightedGradientAccumulator,
    _prepare_teacher_cpu_inputs,
    _require_xformers_cutlass,
    _split_teacher_cpu_sequences,
    _write_optimizer_metric,
    build_optimizer,
    compile_student_buckets_strict,
    run_short_distill_stage,
)


class SchedulerAndMetricTests(unittest.TestCase):
    def test_scheduler_is_global_and_phase_transparent(self) -> None:
        scheduler = TokenCosineScheduler(100_000_000, 0.02, 3e-4, 0.1)
        self.assertLess(abs(scheduler.lr_at(50_000_000) - scheduler.lr_at(49_999_999)), 1e-10)
        self.assertEqual(scheduler.lr_at(0), 0.0)
        self.assertAlmostEqual(scheduler.lr_at(100_000_000), 3e-5)
        for invalid in (-1, 100_000_001):
            with self.assertRaises(ValueError):
                scheduler.lr_at(invalid)

    def test_metric_contains_only_direct_hidden_objective(self) -> None:
        class Capture:
            def __init__(self) -> None:
                self.rows: list[dict[str, object]] = []

            def write(self, row) -> None:
                self.rows.append(dict(row))

        left, right = Capture(), Capture()
        loss = HiddenMSEOutput(
            total=torch.tensor(1.25),
            per_layer=tuple(torch.tensor(float(layer)) for layer in range(1, 16)),
        )
        step = GradientStepResult(131_072, 129_000, 3e-4, 1.5)
        with mock.patch("train_project01_student.time.monotonic", return_value=12.0), mock.patch(
            "train_project01_student.torch.cuda.memory_allocated", return_value=800 * 2**20
        ), mock.patch(
            "train_project01_student.torch.cuda.memory_reserved", return_value=2400 * 2**20
        ):
            _write_optimizer_metric(
                left,
                right,
                objective="full_gemma_direct_hidden_mse_v1",
                step_number=7,
                phase="short_structured",
                step=step,
                global_eligible_tokens=917_504,
                loss=loss,
                phase_eligible_tokens=917_504,
                started=2.0,
            )
        self.assertEqual(left.rows, right.rows)
        row = left.rows[0]
        self.assertEqual(row["hidden_mse"], 1.25)
        self.assertEqual(row["hidden_layer_15_mse"], 15.0)
        for retired in ("output_kd", "teacher_entropy", "student_entropy", "top1_agreement"):
            self.assertNotIn(retired, row)


class TeacherTargetBoundaryTests(unittest.TestCase):
    def test_teacher_targets_are_direct_width_2816_scaled_fp8(self) -> None:
        fp32 = torch.ones(2, 2_816, dtype=torch.float32)
        with self.assertRaisesRegex(TypeError, "scaled FP8"):
            TeacherTargets(hidden={layer: fp32 for layer in range(2, 31, 2)})
        encoded = quantize_teacher_target_fp8(fp32)
        targets = TeacherTargets(hidden={layer: encoded for layer in range(2, 31, 2)})
        self.assertEqual(targets.token_count, 2)
        self.assertEqual(targets.hidden[30].shape, (2, 2_816))

    def test_teacher_metadata_is_explicit_contiguous_cpu_int32(self) -> None:
        teacher_ids, positions, sequence_ids = _prepare_teacher_cpu_inputs(
            torch.tensor([10, 11, 12]),
            torch.tensor([0, 1, 0]),
            torch.tensor([0, 0, 1]),
        )
        for tensor in (teacher_ids, positions, sequence_ids):
            self.assertEqual(tensor.device.type, "cpu")
            self.assertEqual(tensor.dtype, torch.int32)
            self.assertTrue(tensor.is_contiguous())

    def test_teacher_sequences_are_serialized_with_local_sequence_zero(self) -> None:
        result = _split_teacher_cpu_sequences(
            torch.tensor([10, 11, 12], dtype=torch.int32),
            torch.tensor([0, 1, 0], dtype=torch.int32),
            torch.tensor([0, 0, 1], dtype=torch.int32),
            torch.tensor([0, 2, 3], dtype=torch.int32),
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0][0].tolist(), [10, 11])
        self.assertEqual(result[1][2].tolist(), [0])


class OptimizerTests(unittest.TestCase):
    def test_token_weighted_accumulation_normalizes_once(self) -> None:
        parameter = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16))
        optimizer = torch.optim.SGD([parameter], lr=1.0)

        class Schedule:
            def apply(self, local_optimizer, progress):
                local_optimizer.param_groups[0]["lr"] = 1.0
                return 1.0

        accumulator = TokenWeightedGradientAccumulator(
            parameters=[parameter],
            optimizer=optimizer,
            scheduler=Schedule(),
            target_valid_positions=4,
        )
        self.assertIsNone(accumulator.backward(parameter.float().sum(), valid_positions=1, eligible_positions=1))
        result = accumulator.backward(parameter.float().sum(), valid_positions=3, eligible_positions=2)
        self.assertIsNotNone(result)
        self.assertEqual(result.valid_positions, 4)
        self.assertEqual(result.eligible_positions, 3)

    def test_frozen_buffers_are_absent_from_optimizer(self) -> None:
        class Tiny(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
                self.register_buffer("frozen_embedding", torch.ones(3, dtype=torch.bfloat16), persistent=False)

        model = Tiny()
        optimizer = build_optimizer(
            model,
            OptimizerConfig("AdamW", 3e-4, (0.9, 0.95), 1e-8, 0.01, 1.0),
        )
        parameters = [item for group in optimizer.param_groups for item in group["params"]]
        self.assertEqual(parameters, [model.weight])
        self.assertNotIn("frozen_embedding", model.state_dict())


class RuntimeDependencyTests(unittest.TestCase):
    def test_xformers_cutlass_dependency_is_exact_and_available(self) -> None:
        self.assertEqual(_require_xformers_cutlass(), "0.0.35")
        with mock.patch("xformers.__version__", "0.0.34"):
            with self.assertRaisesRegex(RuntimeError, "requires xFormers 0.0.35"):
                _require_xformers_cutlass()

    def test_static_buckets_allow_only_explicit_attention_graph_breaks(self) -> None:
        with mock.patch(
            "train_project01_student.torch.compile",
            side_effect=lambda module, **_kwargs: module,
        ) as compile_call:
            compiled = compile_student_buckets_strict(torch.nn.Identity())

        self.assertEqual(tuple(compiled.runners), (8_192, 16_384, 32_768, 65_536, 131_072))
        self.assertEqual(compile_call.call_count, 5)
        for call in compile_call.call_args_list:
            self.assertEqual(call.kwargs["backend"], "inductor")
            self.assertFalse(call.kwargs["fullgraph"])
            self.assertFalse(call.kwargs["dynamic"])


class StageSourceContractTests(unittest.TestCase):
    def test_phase1_source_has_no_pca_output_kd_or_raw_stream(self) -> None:
        source = inspect.getsource(run_short_distill_stage)
        for retired in (
            "load_teacher_pca_bases",
            "load_selected_teacher_embedding",
            "RawTrainingStream",
            "ReasoningTrainingStream",
            "teacher_logits_8k",
            "output_kd",
        ):
            self.assertNotIn(retired, source)
        self.assertIn("StructuredChatTrainingStream", source)
        self.assertIn("structured_tokens", source)
        self.assertIn('phase="short_structured"', source)


if __name__ == "__main__":
    unittest.main()
