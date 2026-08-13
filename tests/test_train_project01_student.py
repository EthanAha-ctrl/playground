#!/usr/bin/env python3

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

import train_project01_student
from project01_distillation_contract import (
    FINAL_OUTPUT_TEACHER_LAYER,
    HIDDEN_OBJECTIVE,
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
    _split_teacher_cpu_sequences,
    _write_optimizer_metric,
    build_optimizer,
    compile_student_buckets_strict,
    collect_teacher_targets,
    load_short_resume_checkpoint,
    parse_cli,
    reconcile_short_resume_metrics,
    rolling_checkpoint_due,
    short_periodic_eval_due_after_step,
    short_resume_tensorboard_purge_step,
)


LING_ROUTER_TEACHER_LAYERS = tuple(range(2, 25, 2))
LING_ROUTER_STUDENT_BLOCKS = tuple(range(1, 13))
LING_PROFILE_NAME = "ling_phase1"
LING_TEACHER_MODEL_REVISION = "94219734724fb6be94c2d5574333b499cf8cb632"
LING_RUNTIME_COMMIT = "92c1041123ddd8b40ae6faf7eafabac71a4c0b34"
PHASE1_ELIGIBLE_TOKEN_BUDGET = 1_870_000_000


def phase1_cursor(
    *,
    global_eligible_tokens: int,
    phase_eligible_tokens: int,
    structured_physical_row: int,
) -> TrainingCursor:
    try:
        return TrainingCursor(
            phase="phase1",
            global_eligible_tokens=global_eligible_tokens,
            phase_eligible_tokens=phase_eligible_tokens,
            structured_physical_row=structured_physical_row,
        )
    except TypeError as error:
        raise AssertionError(
            f"Ling Phase 1 training cursor schema is not implemented: {error}"
        ) from error


class SchedulerAndMetricTests(unittest.TestCase):
    @staticmethod
    def _resume_checkpoint(path: Path) -> dict[str, str]:
        provenance = {
            "config_sha256": "a" * 64,
            "teacher_model_revision": LING_TEACHER_MODEL_REVISION,
            "runtime_commit": LING_RUNTIME_COMMIT,
        }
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
            cursor=phase1_cursor(
                global_eligible_tokens=20_000_000,
                phase_eligible_tokens=20_000_000,
                structured_physical_row=91,
            ),
            profile_name=LING_PROFILE_NAME,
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
                expected_profile_name=LING_PROFILE_NAME,
                structured_token_budget=PHASE1_ELIGIBLE_TOKEN_BUDGET,
            )

        self.assertEqual(resume.optimizer_steps, 147)
        self.assertEqual(resume.elapsed_seconds, 13_000.5)
        self.assertEqual(resume.remaining_structured_tokens, 1_850_000_000)
        self.assertEqual(resume.last_checkpoint_tokens, 20_000_000)
        self.assertEqual(resume.state.cursor.structured_physical_row, 91)

    def test_epoch_driven_resume_has_no_synthetic_remaining_token_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "short-rolling.pt"
            provenance = self._resume_checkpoint(path)

            resume = load_short_resume_checkpoint(
                path,
                expected_provenance=provenance,
                expected_profile_name=LING_PROFILE_NAME,
                structured_token_budget=None,
            )

        self.assertIsNone(resume.remaining_structured_tokens)
        self.assertEqual(resume.state.cursor.structured_physical_row, 91)

    def test_phase1_resume_rejects_profile_and_completed_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "short-rolling.pt"
            provenance = self._resume_checkpoint(path)
            with self.assertRaisesRegex(RuntimeError, "profile"):
                load_short_resume_checkpoint(
                    path,
                    expected_provenance=provenance,
                    expected_profile_name="retired_profile",
                    structured_token_budget=PHASE1_ELIGIBLE_TOKEN_BUDGET,
                )
            with self.assertRaisesRegex(RuntimeError, "remaining"):
                load_short_resume_checkpoint(
                    path,
                    expected_provenance=provenance,
                    expected_profile_name=LING_PROFILE_NAME,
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
                torch.tensor(float(block)) for block in LING_ROUTER_STUDENT_BLOCKS
            ),
            per_router_cosine_loss=tuple(
                torch.tensor(block / 100.0) for block in LING_ROUTER_STUDENT_BLOCKS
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
                phase="phase1",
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
        self.assertEqual(row["router_teacher_layer_24_mse"], 12.0)
        self.assertAlmostEqual(row["router_teacher_layer_24_cosine_similarity"], 0.88)
        self.assertNotIn("router_teacher_layer_26_mse", row)
        for retired in (
            "output" + "_kd",
            "teacher_entropy",
            "student_entropy",
            "top1_agreement",
        ):
            self.assertNotIn(retired, row)


class TeacherTargetBoundaryTests(unittest.TestCase):
    def test_collector_requests_twelve_router_inputs_and_t24_prefinal_output(self) -> None:
        allocated_target_widths: set[int] = set()

        class CudaLikeCpuDevice:
            type = "cuda"

            def __eq__(self, other: object) -> bool:
                return other == torch.device("cpu")

            def __ne__(self, other: object) -> bool:
                return not self == other

        class CudaVector:
            device = CudaLikeCpuDevice()

            @staticmethod
            def numel() -> int:
                return 2

        class FakeTeacher:
            def __init__(self) -> None:
                self.calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
                self.router_inputs: dict[int, torch.Tensor] = {}
                self.prefinal_outputs: dict[int, torch.Tensor] = {}
                self.final_output: torch.Tensor | None = None

            def distillation_chunks_for_packed_batch(
                self,
                tokens: torch.Tensor,
                _positions: torch.Tensor,
                _sequence_ids: torch.Tensor,
                *,
                hidden_layer_numbers: tuple[int, ...],
                router_input_layer_numbers: tuple[int, ...],
                chunk_size: int,
            ):
                self.calls.append(
                    (tuple(router_input_layer_numbers), tuple(hidden_layer_numbers))
                )
                self.assert_chunk_size = chunk_size
                if len(allocated_target_widths) != 1:
                    raise AssertionError(
                        "collector must allocate exactly one teacher target width before "
                        f"requesting chunks, got {allocated_target_widths!r}"
                    )
                collector_width = next(iter(allocated_target_widths))
                base = torch.linspace(
                    -0.75,
                    0.75,
                    steps=tokens.numel() * collector_width,
                    dtype=torch.float32,
                ).reshape(1, tokens.numel(), collector_width)
                router_inputs = {
                    layer: base + float(layer) / 100.0
                    for layer in router_input_layer_numbers
                }
                final_output = 1.5 - base / 2.0
                self.router_inputs = router_inputs
                self.prefinal_outputs[hidden_layer_numbers[0]] = final_output
                self.final_output = final_output
                yield 0, tokens.numel(), SimpleNamespace(
                    hidden_states={hidden_layer_numbers[0]: final_output},
                    router_inputs=router_inputs,
                )

        batch = SimpleNamespace(
            teacher_ids=CudaVector(),
            positions=mock.sentinel.positions,
            sequence_ids=mock.sentinel.sequence_ids,
            cu_seqlens=mock.sentinel.cu_seqlens,
            physical_rows=(0,),
        )
        teacher = FakeTeacher()
        tokens = torch.tensor([10, 11], dtype=torch.int32)
        positions = torch.tensor([0, 1], dtype=torch.int32)
        sequence_ids = torch.zeros(2, dtype=torch.int32)
        real_zeros, real_ones = torch.zeros, torch.ones

        def cpu_zeros(*args, **kwargs):
            shape = args[0]
            if len(shape) == 2 and shape[1] >= 1_024:
                allocated_target_widths.add(shape[1])
            return real_zeros(*args, **{**kwargs, "device": "cpu"})

        def cpu_ones(*args, **kwargs):
            return real_ones(*args, **{**kwargs, "device": "cpu"})

        with mock.patch(
            "train_project01_student._prepare_teacher_cpu_inputs",
            return_value=(tokens, positions, sequence_ids),
        ), mock.patch(
            "train_project01_student._split_teacher_cpu_sequences",
            return_value=((tokens, positions, sequence_ids),),
        ), mock.patch(
            "train_project01_student.torch.zeros",
            side_effect=cpu_zeros,
        ), mock.patch(
            "train_project01_student.torch.ones",
            side_effect=cpu_ones,
        ):
            targets = collect_teacher_targets(teacher, batch, chunk_size=2)

        problems: list[str] = []
        if FINAL_OUTPUT_TEACHER_LAYER != 24:
            problems.append(
                f"final-output layer is {FINAL_OUTPUT_TEACHER_LAYER}, expected 24"
            )
        if ROUTER_TEACHER_LAYERS != LING_ROUTER_TEACHER_LAYERS:
            problems.append(
                f"router layers are {ROUTER_TEACHER_LAYERS!r}, "
                f"expected {LING_ROUTER_TEACHER_LAYERS!r}"
            )
        expected_calls = [(LING_ROUTER_TEACHER_LAYERS, (24,))]
        if teacher.calls != expected_calls:
            problems.append(
                f"collector requests are {teacher.calls!r}, expected {expected_calls!r}"
            )
        if allocated_target_widths != {1_536}:
            problems.append(
                f"collector target widths are {allocated_target_widths!r}, expected {{1536}}"
            )
        layer24_router_input = teacher.router_inputs.get(24)
        layer24_prefinal_output = teacher.prefinal_outputs.get(24)
        if layer24_router_input is None or layer24_prefinal_output is None:
            problems.append("collector did not request both teacher layer-24 tape-out points")
        elif torch.equal(layer24_router_input, layer24_prefinal_output):
            problems.append("teacher layer-24 router input and pre-final output are equal")
        if tuple(targets.router_inputs) != LING_ROUTER_TEACHER_LAYERS:
            problems.append(
                f"collected router keys are {tuple(targets.router_inputs)!r}, "
                f"expected {LING_ROUTER_TEACHER_LAYERS!r}"
            )
        if targets.final_output.shape != (2, 1_536):
            problems.append(
                f"collected final-output shape is {tuple(targets.final_output.shape)!r}"
            )
        returned_router24 = targets.router_inputs.get(24)
        if returned_router24 is None or layer24_router_input is None:
            problems.append("collector returned no decodable teacher layer-24 router target")
        else:
            decoded_router24 = returned_router24.to_fp32()
            try:
                torch.testing.assert_close(
                    decoded_router24,
                    layer24_router_input.squeeze(0),
                    rtol=0.08,
                    atol=0.02,
                )
            except AssertionError as error:
                problems.append(
                    f"returned layer-24 router values mismatch fake tape-out: {error}"
                )

        if teacher.final_output is None:
            problems.append("fake teacher produced no pre-final output oracle")
        else:
            decoded_final = targets.final_output.to_fp32()
            expected_final = teacher.final_output.squeeze(0)
            try:
                torch.testing.assert_close(
                    decoded_final,
                    expected_final,
                    rtol=0.08,
                    atol=0.02,
                )
            except AssertionError as error:
                problems.append(
                    f"returned final values mismatch fake pre-final tape-out: {error}"
                )
            if returned_router24 is not None:
                decoded_router24 = returned_router24.to_fp32()
                try:
                    torch.testing.assert_close(
                        decoded_final,
                        decoded_router24,
                        rtol=0.0,
                        atol=0.0,
                    )
                except AssertionError:
                    pass
                else:
                    problems.append(
                        "collector copied the layer-24 router target into final_output"
                    )
        if problems:
            self.fail("Ling teacher-target collection mismatch: " + "; ".join(problems))

    def test_teacher_targets_are_router12_plus_final_width1536_scaled_fp8(self) -> None:
        self.assertEqual(
            ROUTER_TEACHER_LAYERS,
            LING_ROUTER_TEACHER_LAYERS,
            "Ling training requires twelve router targets through teacher layer 24",
        )
        fp32 = torch.ones(2, 1_536, dtype=torch.float32)
        with self.assertRaisesRegex(TypeError, "scaled FP8"):
            TeacherTargets(
                router_inputs={layer: fp32 for layer in LING_ROUTER_TEACHER_LAYERS},
                final_output=fp32,
            )
        encoded = quantize_teacher_target_fp8(fp32)
        targets = TeacherTargets(
            router_inputs={layer: encoded for layer in LING_ROUTER_TEACHER_LAYERS},
            final_output=encoded,
        )
        self.assertEqual(targets.token_count, 2)
        self.assertEqual(tuple(targets.router_inputs), LING_ROUTER_TEACHER_LAYERS)
        self.assertEqual(targets.router_inputs[24].shape, (2, 1_536))
        self.assertEqual(targets.final_output.shape, (2, 1_536))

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
            layers=12,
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

    def test_phase1_ast_and_cli_have_no_retired_training_contracts(self) -> None:
        module_path = Path(train_project01_student.__file__)
        tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
        structural_names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        }
        structural_names.update(
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        )
        structural_names.update(
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        )
        structural_names.update(
            node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)
        )
        structural_names.update(
            node.arg
            for node in ast.walk(tree)
            if isinstance(node, ast.keyword) and node.arg is not None
        )
        structural_names.update(
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        )

        docstring_nodes = {
            id(owner.body[0].value)
            for owner in ast.walk(tree)
            if isinstance(
                owner,
                (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
            )
            and owner.body
            and isinstance(owner.body[0], ast.Expr)
            and isinstance(owner.body[0].value, ast.Constant)
            and isinstance(owner.body[0].value.value, str)
        }
        operational_strings = {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstring_nodes
        }

        retired_api_names = {
            "load_teacher_" + "pca_bases",
            "load_selected_" + "teacher_embedding",
            "teacher_" + "logits_8k",
            "output" + "_kd",
            "freeze_prefix_" + "for_tail_retraining",
            "Reasoning" + "TrainingStream",
            "load_" + "deferred" + "_manifest_strict",
            "write_" + "deferred" + "_manifest_atomic",
            "load_teacher_target_" + "manifest_strict",
            "write_teacher_target_" + "manifest_atomic",
            "run_materialize_" + "long_stage",
            "run_" + "long_distill_stage",
            "_PendingTarget" + "Write",
            "_OrderedTargetWriter" + "Pipeline",
        }
        remaining_api_names = sorted(
            (structural_names | operational_strings) & retired_api_names
        )
        if remaining_api_names:
            self.fail(f"retired training APIs remain bound: {remaining_api_names!r}")

        retired_cli_constants = {
            "materialize" + "-long",
            "long" + "-distill",
            "--include-" + "deferred" + "-h100-gates",
        }
        remaining_cli_constants = sorted(
            operational_strings & retired_cli_constants
        )
        if remaining_cli_constants:
            self.fail(
                f"retired training CLI branches remain: {remaining_cli_constants!r}"
            )

        parsed = parse_cli(["--gate-only"])
        retired_namespace_field = "include_" + "deferred" + "_h100_gates"
        self.assertFalse(
            hasattr(parsed, retired_namespace_field),
            f"retired CLI namespace field remains: {retired_namespace_field}",
        )


if __name__ == "__main__":
    unittest.main()
