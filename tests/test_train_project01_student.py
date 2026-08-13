#!/usr/bin/env python3

from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

import train_project01_student
from project01_distillation_contract import (
    HIDDEN_OBJECTIVE,
    ROUTER_STUDENT_BLOCKS,
    ROUTER_TEACHER_LAYERS,
)
from project01_student_checkpoint import (
    CheckpointState,
    TrainingCursor,
    save_short_rolling_checkpoint_atomic,
)
from project01_student_config import OptimizerConfig, StudentArchitecture
from project01_student_loss import HiddenAlignmentOutput
from project01_student_model import Project01Student
from project01_teacher_target_fp8 import quantize_teacher_target_fp8
from train_project01_student import (
    GradientStepResult,
    TeacherTargets,
    TokenCosineScheduler,
    TokenWeightedGradientAccumulator,
    ShortStageStopController,
    _prepare_teacher_cpu_inputs,
    _require_distinct_router_and_final_capture,
    _require_xformers_cutlass,
    _split_teacher_cpu_sequences,
    _write_optimizer_metric,
    build_optimizer,
    compile_student_buckets_strict,
    load_short_resume_checkpoint,
    parse_cli,
    reconcile_short_resume_metrics,
    rolling_checkpoint_due,
    short_periodic_eval_due_after_step,
    short_resume_tensorboard_purge_step,
    run_short_distill_stage,
)


class SchedulerAndMetricTests(unittest.TestCase):
    @staticmethod
    def _resume_checkpoint(path: Path) -> dict[str, str]:
        provenance = {"config_sha256": "a" * 64}
        state = CheckpointState(
            model_state={"weight": torch.ones(2, dtype=torch.bfloat16)},
            optimizer_state={
                "state": {
                    0: {
                        "exp_avg": torch.ones(2, dtype=torch.bfloat16),
                        "exp_avg_sq": torch.ones(2, dtype=torch.bfloat16),
                    }
                },
                "param_groups": [{"params": [0]}],
            },
            scheduler_state={
                "global_eligible_tokens": 20_000_000,
                "optimizer_steps": 147,
                "elapsed_seconds": 13_000.5,
            },
            cursor=TrainingCursor(
                phase="short_structured",
                global_eligible_tokens=20_000_000,
                phase_eligible_tokens=20_000_000,
                structured_physical_row=91,
                reasoning_physical_row=-1,
            ),
            profile_name="local_100m",
            provenance=provenance,
            software_versions={"torch": torch.__version__},
        )
        save_short_rolling_checkpoint_atomic(path, state)
        return provenance

    def test_short_resume_metadata_restores_exact_progress(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "short-rolling.pt"
            provenance = self._resume_checkpoint(path)
            resume = load_short_resume_checkpoint(
                path,
                expected_provenance=provenance,
                expected_profile_name="local_100m",
                structured_token_budget=50_000_000,
            )

        self.assertEqual(resume.optimizer_steps, 147)
        self.assertEqual(resume.elapsed_seconds, 13_000.5)
        self.assertEqual(resume.remaining_structured_tokens, 30_000_000)
        self.assertEqual(resume.last_checkpoint_tokens, 20_000_000)
        self.assertEqual(resume.state.cursor.structured_physical_row, 91)

    def test_epoch_driven_resume_has_no_synthetic_remaining_token_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "short-rolling.pt"
            provenance = self._resume_checkpoint(path)

            resume = load_short_resume_checkpoint(
                path,
                expected_provenance=provenance,
                expected_profile_name="local_100m",
                structured_token_budget=None,
            )

        self.assertIsNone(resume.remaining_structured_tokens)
        self.assertEqual(resume.state.cursor.structured_physical_row, 91)

    def test_short_resume_rejects_profile_phase_and_completed_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "short-rolling.pt"
            provenance = self._resume_checkpoint(path)
            with self.assertRaisesRegex(RuntimeError, "profile"):
                load_short_resume_checkpoint(
                    path,
                    expected_provenance=provenance,
                    expected_profile_name="server_350m",
                    structured_token_budget=50_000_000,
                )
            with self.assertRaisesRegex(RuntimeError, "remaining"):
                load_short_resume_checkpoint(
                    path,
                    expected_provenance=provenance,
                    expected_profile_name="local_100m",
                    structured_token_budget=20_000_000,
                )

    def test_short_resume_metrics_are_trimmed_to_the_checkpoint_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics.jsonl"
            rows = [
                {"step": 1, "global_eligible_tokens": 10_000_000},
                {"step": 2, "global_eligible_tokens": 20_000_000},
                {"step": 3, "global_eligible_tokens": 21_000_000},
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )

            boundary = reconcile_short_resume_metrics(
                path,
                checkpoint_global_tokens=20_000_000,
                checkpoint_optimizer_steps=2,
            )

            remaining = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(remaining, rows[:2])
            self.assertEqual(boundary, rows[1])
            self.assertFalse(path.with_suffix(".jsonl.tmp").exists())

    def test_short_resume_metrics_require_an_exact_monotonic_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics.jsonl"
            path.write_text(
                json.dumps({"step": 1, "global_eligible_tokens": 10}) + "\n"
                + json.dumps({"step": 2, "global_eligible_tokens": 30}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "checkpoint boundary"):
                reconcile_short_resume_metrics(
                    path,
                    checkpoint_global_tokens=20,
                    checkpoint_optimizer_steps=2,
                )

            path.write_text(
                json.dumps({"step": 1, "global_eligible_tokens": 20}) + "\n"
                + json.dumps({"step": 2, "global_eligible_tokens": 10}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "strictly increasing"):
                reconcile_short_resume_metrics(
                    path,
                    checkpoint_global_tokens=20,
                    checkpoint_optimizer_steps=1,
                )

    def test_rolling_checkpoint_threshold_is_monotonic_and_exact(self) -> None:
        self.assertFalse(rolling_checkpoint_due(9_999_999, 0, 10_000_000))
        self.assertTrue(rolling_checkpoint_due(10_000_000, 0, 10_000_000))
        self.assertTrue(rolling_checkpoint_due(10_000_000, 2_223_817, 10_000_000))
        self.assertFalse(rolling_checkpoint_due(10_500_000, 10_000_000, 10_000_000))
        self.assertTrue(rolling_checkpoint_due(20_000_000, 10_000_000, 10_000_000))
        for values in ((-1, 0, 1), (1, 2, 1), (1, 0, 0)):
            with self.assertRaises(ValueError):
                rolling_checkpoint_due(*values)

    def test_stop_signal_defers_crossed_milestone_evaluation_to_resume(self) -> None:
        common = {
            "phase_eligible_tokens": 10_100_000,
            "global_eligible_tokens": 10_100_000,
            "last_checkpoint_tokens": 2_223_817,
            "last_eval_tokens": 0,
            "interval_tokens": 10_000_000,
        }
        self.assertTrue(
            short_periodic_eval_due_after_step(stop_requested=False, **common)
        )
        self.assertFalse(
            short_periodic_eval_due_after_step(stop_requested=True, **common)
        )

    def test_resume_purges_checkpoint_step_only_when_eval_is_missing(self) -> None:
        self.assertEqual(
            short_resume_tensorboard_purge_step(2_223_817, 0, 10_000_000),
            2_223_818,
        )
        self.assertEqual(
            short_resume_tensorboard_purge_step(10_100_000, 0, 10_000_000),
            10_100_000,
        )
        self.assertEqual(
            short_resume_tensorboard_purge_step(
                10_100_000, 10_100_000, 10_000_000
            ),
            10_100_001,
        )

    def test_first_stop_signal_defers_and_second_aborts(self) -> None:
        controller = ShortStageStopController()
        controller.request(15)
        self.assertTrue(controller.stop_requested)
        self.assertEqual(controller.signal_number, 15)
        with self.assertRaises(KeyboardInterrupt):
            controller.request(2)

    def test_scheduler_is_global_and_phase_transparent(self) -> None:
        scheduler = TokenCosineScheduler(100_000_000, 0.02, 3e-4, 0.1)
        self.assertLess(abs(scheduler.lr_at(50_000_000) - scheduler.lr_at(49_999_999)), 1e-10)
        self.assertEqual(scheduler.lr_at(0), 0.0)
        self.assertAlmostEqual(scheduler.lr_at(100_000_000), 3e-5)
        with self.assertRaises(ValueError):
            scheduler.lr_at(-1)

    def test_scheduler_holds_final_lr_after_estimated_one_pass_horizon(self) -> None:
        scheduler = TokenCosineScheduler(1_870_000_000, 0.02, 3e-4, 0.1)

        self.assertEqual(scheduler.warmup_tokens, 37_400_000)
        self.assertAlmostEqual(scheduler.lr_at(1_870_000_000), 3e-5)
        self.assertAlmostEqual(scheduler.lr_at(1_950_000_000), 3e-5)
        with self.assertRaises(ValueError):
            scheduler.lr_at(-1)

    def test_short_completion_requires_source_eof(self) -> None:
        self.assertEqual(
            train_project01_student.resolve_short_completion(
                phase_eligible_tokens=1_860_000_000,
                global_eligible_tokens=1_860_000_000,
                source_exhausted=True,
            ),
            "source_exhausted",
        )
        with self.assertRaisesRegex(RuntimeError, "source EOF"):
            train_project01_student.resolve_short_completion(
                phase_eligible_tokens=1_870_000_000,
                global_eligible_tokens=1_870_000_000,
                source_exhausted=False,
            )

    def test_metric_contains_mse_and_cosine_alignment(self) -> None:
        class Capture:
            def __init__(self) -> None:
                self.rows: list[dict[str, object]] = []

            def write(self, row) -> None:
                self.rows.append(dict(row))

        left, right = Capture(), Capture()
        loss = HiddenAlignmentOutput(
            total=torch.tensor(0.875),
            mse=torch.tensor(1.25),
            cosine_loss=torch.tensor(0.5),
            router_total=torch.tensor(0.75),
            router_mse=torch.tensor(1.0),
            router_cosine_loss=torch.tensor(0.5),
            final_total=torch.tensor(1.0),
            final_mse=torch.tensor(1.5),
            final_cosine_loss=torch.tensor(0.5),
            per_router_mse=tuple(
                torch.tensor(float(block)) for block in ROUTER_STUDENT_BLOCKS
            ),
            per_router_cosine_loss=tuple(
                torch.tensor(block / 100.0) for block in ROUTER_STUDENT_BLOCKS
            ),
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
                objective=HIDDEN_OBJECTIVE,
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
        self.assertEqual(row["total_loss"], 0.875)
        self.assertEqual(row["hidden_mse"], 1.25)
        self.assertEqual(row["hidden_cosine_loss"], 0.5)
        self.assertEqual(row["hidden_cosine_similarity"], 0.5)
        self.assertEqual(row["router_mse"], 1.0)
        self.assertEqual(row["final_output_mse"], 1.5)
        self.assertEqual(row["router_teacher_layer_30_mse"], 15.0)
        self.assertAlmostEqual(row["router_teacher_layer_30_cosine_similarity"], 0.85)
        for retired in ("output_kd", "teacher_entropy", "student_entropy", "top1_agreement"):
            self.assertNotIn(retired, row)


class TeacherTargetBoundaryTests(unittest.TestCase):
    def test_layer30_router_and_final_capture_must_be_distinct(self) -> None:
        router_input = torch.ones(2, 3, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "same tensor values"):
            _require_distinct_router_and_final_capture(router_input, router_input.clone())
        _require_distinct_router_and_final_capture(
            router_input,
            router_input + torch.tensor([0.0, 0.0, 1.0]),
        )

    def test_teacher_targets_are_router15_plus_final_width_2816_scaled_fp8(self) -> None:
        fp32 = torch.ones(2, 2_816, dtype=torch.float32)
        with self.assertRaisesRegex(TypeError, "scaled FP8"):
            TeacherTargets(
                router_inputs={layer: fp32 for layer in ROUTER_TEACHER_LAYERS},
                final_output=fp32,
            )
        encoded = quantize_teacher_target_fp8(fp32)
        targets = TeacherTargets(
            router_inputs={layer: encoded for layer in ROUTER_TEACHER_LAYERS},
            final_output=encoded,
        )
        self.assertEqual(targets.token_count, 2)
        self.assertEqual(targets.router_inputs[30].shape, (2, 2_816))
        self.assertEqual(targets.final_output.shape, (2, 2_816))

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
    def test_gradient_accumulator_rejects_frozen_parameters(self) -> None:
        trainable = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
        frozen = torch.nn.Parameter(
            torch.ones(1, dtype=torch.bfloat16),
            requires_grad=False,
        )
        optimizer = torch.optim.SGD([trainable], lr=1.0)

        class Schedule:
            def apply(self, local_optimizer, _progress):
                return local_optimizer.param_groups[0]["lr"]

        with self.assertRaisesRegex(ValueError, "requires_grad"):
            TokenWeightedGradientAccumulator(
                parameters=[trainable, frozen],
                optimizer=optimizer,
                scheduler=Schedule(),
            )

    @staticmethod
    def _tail_student() -> Project01Student:
        architecture = StudentArchitecture(
            layers=15,
            hidden_size=8,
            q_heads=2,
            local_kv_heads=1,
            full_kv_heads=1,
            local_head_dim=4,
            full_head_dim=4,
            intermediate_size=12,
            vocab_size=16,
            max_physical_tokens=32,
            short_max_sequence_tokens=16,
            sliding_window=8,
        )

        def unused_attention(*_args):
            raise AssertionError("optimizer construction must not run attention")

        return Project01Student(
            architecture,
            frozen_embedding=torch.zeros(16, 8, dtype=torch.bfloat16),
            sliding_attention_impl=unused_attention,
            full_attention_impl=unused_attention,
        )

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
                self.frozen_weight = torch.nn.Parameter(
                    torch.ones(2, dtype=torch.bfloat16), requires_grad=False
                )
                self.register_buffer("frozen_embedding", torch.ones(3, dtype=torch.bfloat16), persistent=False)

        model = Tiny()
        optimizer = build_optimizer(
            model,
            OptimizerConfig("AdamW", 3e-4, (0.9, 0.95), 1e-8, 0.01, 1.0),
        )
        parameters = [item for group in optimizer.param_groups for item in group["params"]]
        self.assertEqual(len(parameters), 1)
        self.assertIs(parameters[0], model.weight)
        self.assertTrue(all(parameter is not model.frozen_weight for parameter in parameters))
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
    def test_training_cli_defaults_to_canonical_phase1_profile(self) -> None:
        parsed = parse_cli(["--gate-only"])

        self.assertEqual(parsed.profile, Path("configs/project01_student_phase1.json"))

    def test_short_distill_rejects_legacy_profile_before_gate_or_cuda(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "unified_phase1"):
                run_short_distill_stage(
                    Path("configs/project01_student_100m.json"),
                    root / "missing-gate.json",
                    root / "output",
                )

    def test_resume_checkpoint_cli_is_valid_only_for_short_distill(self) -> None:
        common = [
            "--profile",
            "configs/project01_student_100m.json",
            "--stage",
            "short-distill",
            "--output-dir",
            "artifacts/project01/run",
            "--resume-checkpoint",
            "artifacts/project01/run/checkpoints/short-rolling.pt",
        ]
        parsed = parse_cli(common)
        self.assertEqual(parsed.stage, "short-distill")
        self.assertEqual(parsed.resume_checkpoint.name, "short-rolling.pt")
        invalid = [
            value if value != "short-distill" else "long-distill"
            for value in common
        ]
        with self.assertRaisesRegex(ValueError, "short-distill"):
            parse_cli(invalid)

    def test_phase1_source_has_no_pca_or_output_kd(self) -> None:
        source = inspect.getsource(run_short_distill_stage)
        for retired in (
            "load_teacher_pca_bases",
            "load_selected_teacher_embedding",
            "ReasoningTrainingStream",
            "teacher_logits_8k",
            "output_kd",
            "load_checkpoint_strict",
            "freeze_prefix_for_tail_retraining",
        ):
            self.assertNotIn(retired, source)
        self.assertIn("StructuredChatTrainingStream", source)
        self.assertIn("stop_at_eof=True", source)
        self.assertIn('phase="short_structured"', source)

    def test_phase1_source_integrates_periodic_eval_and_history_repair(self) -> None:
        source = inspect.getsource(run_short_distill_stage)
        for required in (
            "periodic_eval_metrics.jsonl",
            "reconcile_periodic_eval_metrics",
            "PeriodicEvalJsonlWriter",
            "run_periodic_training_evaluation",
            "publish_periodic_training_evaluation",
        ):
            self.assertIn(required, source)


if __name__ == "__main__":
    unittest.main()
