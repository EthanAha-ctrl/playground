#!/usr/bin/env python3

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from project01_distillation_contract import HIDDEN_OBJECTIVE, ROUTER_TEACHER_LAYERS
from project01_student_checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointState,
    JsonlMetricWriter,
    TensorBoardMetricWriter,
    TrainingCursor,
    UpdateStallGuard,
    changed_fraction,
    load_checkpoint_strict,
    save_checkpoint_atomic,
    save_short_rolling_checkpoint_atomic,
)


def alignment_metric_fields() -> dict[str, float]:
    return {
        "router_mse": 1.0,
        "router_cosine_loss": 0.2,
        "router_cosine_similarity": 0.8,
        "final_output_mse": 1.5,
        "final_output_cosine_loss": 0.3,
        "final_output_cosine_similarity": 0.7,
        **{
            f"router_teacher_layer_{layer}_mse": layer / 10
            for layer in ROUTER_TEACHER_LAYERS
        },
        **{
            f"router_teacher_layer_{layer}_cosine_similarity": 1.0 - layer / 100
            for layer in ROUTER_TEACHER_LAYERS
        },
    }


def periodic_alignment_metric_fields() -> dict[str, float]:
    fields = alignment_metric_fields()
    fields.pop("router_cosine_loss")
    fields.pop("final_output_cosine_loss")
    return fields


def fixture_state() -> CheckpointState:
    return CheckpointState(
        model_state={"weight": torch.ones(2, 3, dtype=torch.bfloat16)},
        optimizer_state={
            "state": {
                0: {
                    "step": torch.tensor(1.0, dtype=torch.bfloat16),
                    "exp_avg": torch.ones(2, 3, dtype=torch.bfloat16),
                    "exp_avg_sq": torch.ones(2, 3, dtype=torch.bfloat16),
                }
            },
            "param_groups": [{"params": [0], "lr": 3e-4}],
        },
        scheduler_state={
            "global_eligible_tokens": 12,
            "optimizer_steps": 1,
            "elapsed_seconds": 3.5,
        },
        cursor=TrainingCursor(
            phase="short_structured",
            global_eligible_tokens=12,
            phase_eligible_tokens=12,
            structured_physical_row=7,
            reasoning_physical_row=-1,
        ),
        profile_name="local_100m",
        provenance={"config_sha256": "a" * 64, "teacher_gguf_sha256": "b" * 64},
        software_versions={"torch": torch.__version__},
    )


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_schema_is_strict_2to1_generation(self) -> None:
        self.assertEqual(CHECKPOINT_SCHEMA_VERSION, 6)

    def test_unified_phase1_checkpoint_profile_is_valid(self) -> None:
        state = fixture_state()
        unified = CheckpointState(
            **{**state.__dict__, "profile_name": "unified_phase1"}
        )

        unified.validate()

    def test_short_rolling_checkpoint_atomically_replaces_older_progress(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "short-rolling.pt"
            first = fixture_state()
            save_short_rolling_checkpoint_atomic(path, first)
            second = CheckpointState(
                **{
                    **first.__dict__,
                    "scheduler_state": {
                        **first.scheduler_state,
                        "global_eligible_tokens": 20,
                        "optimizer_steps": 2,
                        "elapsed_seconds": 7.0,
                    },
                    "cursor": TrainingCursor(
                        phase="short_structured",
                        global_eligible_tokens=20,
                        phase_eligible_tokens=20,
                        structured_physical_row=11,
                        reasoning_physical_row=-1,
                    ),
                }
            )
            save_short_rolling_checkpoint_atomic(path, second)
            loaded = load_checkpoint_strict(path, second.provenance)

        self.assertEqual(loaded.cursor.global_eligible_tokens, 20)
        self.assertEqual(loaded.scheduler_state["optimizer_steps"], 2)

    def test_short_rolling_checkpoint_rejects_complete_or_long_phase(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "short-rolling.pt"
            state = fixture_state()
            complete = CheckpointState(
                **{
                    **state.__dict__,
                    "cursor": TrainingCursor(
                        phase="short_complete",
                        global_eligible_tokens=12,
                        phase_eligible_tokens=12,
                        structured_physical_row=7,
                        reasoning_physical_row=-1,
                    ),
                }
            )
            with self.assertRaisesRegex(ValueError, "short_structured"):
                save_short_rolling_checkpoint_atomic(path, complete)

    def test_scheduler_state_requires_resume_complete_fields(self) -> None:
        state = fixture_state()
        invalid = CheckpointState(
            **{
                **state.__dict__,
                "scheduler_state": {"global_eligible_tokens": 12},
            }
        )
        with self.assertRaisesRegex(ValueError, "scheduler_state"):
            invalid.validate()

    def test_round_trip_preserves_bf16_adam_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "step.pt"
            state = fixture_state()
            save_checkpoint_atomic(path, state)
            loaded = load_checkpoint_strict(path, state.provenance)
            self.assertEqual(loaded.cursor.global_eligible_tokens, 12)
            self.assertTrue(
                all(tensor.dtype == torch.bfloat16 for tensor in loaded.optimizer_tensors())
            )

    def test_stale_temporary_checkpoint_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "step.pt"
            path.with_suffix(".pt.tmp").write_bytes(b"partial")
            with self.assertRaisesRegex(FileExistsError, "stale checkpoint temporary"):
                save_checkpoint_atomic(path, fixture_state())

    def test_provenance_mismatch_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "step.pt"
            save_checkpoint_atomic(path, fixture_state())
            with self.assertRaisesRegex(RuntimeError, "provenance"):
                load_checkpoint_strict(path, {"config_sha256": "c" * 64})

    def test_checkpoint_phases_are_explicit_and_pending_gradients_are_fatal(self) -> None:
        for phase in (
            "short_structured",
            "short_complete",
            "long_reasoning",
            "long_complete",
        ):
            cursor = TrainingCursor(
                phase=phase,
                global_eligible_tokens=12,
                phase_eligible_tokens=12,
                structured_physical_row=7,
                reasoning_physical_row=9,
            )
            cursor.validate()
        with self.assertRaisesRegex(ValueError, "phase"):
            TrainingCursor(
                phase="reasoning",
                global_eligible_tokens=12,
                phase_eligible_tokens=12,
                structured_physical_row=7,
                reasoning_physical_row=9,
            ).validate()

        state = fixture_state()
        state = CheckpointState(
            **{**state.__dict__, "pending_gradient_positions": 1}
        )
        with self.assertRaisesRegex(ValueError, "pending gradient"):
            state.validate()

    def test_only_long_boundaries_require_manifest_hashes(self) -> None:
        state = fixture_state()
        short = CheckpointState(
            **{
                **state.__dict__,
                "cursor": TrainingCursor(
                    phase="short_complete",
                    global_eligible_tokens=12,
                    phase_eligible_tokens=12,
                    structured_physical_row=7,
                    reasoning_physical_row=9,
                ),
            }
        )
        short.validate()

        long = CheckpointState(
            **{
                **short.__dict__,
                "deferred_manifest_sha256": "c" * 64,
                "scheduler_state": {
                    **short.scheduler_state,
                    "global_eligible_tokens": 20,
                },
                "cursor": TrainingCursor(
                    phase="long_complete",
                    global_eligible_tokens=20,
                    phase_eligible_tokens=8,
                    structured_physical_row=7,
                    reasoning_physical_row=9,
                ),
            }
        )
        with self.assertRaisesRegex(ValueError, "target manifest"):
            long.validate()

        complete = CheckpointState(
            **{**long.__dict__, "target_manifest_sha256": "d" * 64}
        )
        complete.validate()


class UpdateAndMetricsTests(unittest.TestCase):
    def test_changed_fraction_requires_bf16(self) -> None:
        before = torch.tensor([1, 2, 3], dtype=torch.bfloat16)
        after = torch.tensor([1, 4, 3], dtype=torch.bfloat16)
        self.assertAlmostEqual(changed_fraction(before, after), 1 / 3)
        with self.assertRaises(TypeError):
            changed_fraction(before.float(), after.float())

    def test_three_zero_update_steps_are_fatal(self) -> None:
        guard = UpdateStallGuard(max_zero_steps=3)
        guard.observe({"embedding": 0.0, "attention": 0.0})
        guard.observe({"embedding": 0.0, "attention": 0.0})
        with self.assertRaisesRegex(RuntimeError, "three consecutive"):
            guard.observe({"embedding": 0.0, "attention": 0.0})

    def test_metric_writer_rejects_unknown_and_nonfinite_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics.jsonl"
            with JsonlMetricWriter(path) as writer:
                writer.write(
                    {
                        "step": 1,
                        "phase": "short_structured",
                        "objective": HIDDEN_OBJECTIVE,
                        "global_eligible_tokens": 10,
                        "total_loss": 2.0,
                        "hidden_mse": 2.1,
                        "hidden_cosine_loss": 0.4,
                        "hidden_cosine_similarity": 0.6,
                        "learning_rate": 3e-4,
                        "gradient_norm": 0.5,
                    }
                )
                with self.assertRaisesRegex(ValueError, "unknown"):
                    writer.write({"step": 2, "mystery": 1})
                with self.assertRaisesRegex(FloatingPointError, "non-finite"):
                    writer.write({"step": 2, "total_loss": float("nan")})
            self.assertEqual(len(path.read_text().splitlines()), 1)

    def test_tensorboard_writer_emits_required_scalars_at_token_step(self) -> None:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        metrics = {
            "step": 7,
            "phase": "short_structured",
            "objective": HIDDEN_OBJECTIVE,
            "global_eligible_tokens": 917_504,
            "phase_eligible_tokens": 917_504,
            "physical_tokens": 131_072,
            "total_loss": 1.25,
            "hidden_mse": 0.75,
            "hidden_cosine_loss": 0.5,
            "hidden_cosine_similarity": 0.5,
            "learning_rate": 3e-4,
            "gradient_norm": 1.5,
            "tokens_per_second": 2_000.0,
            "elapsed_seconds": 10.0,
            "gpu_memory_allocated_mib": 800.0,
            "gpu_memory_reserved_mib": 2_400.0,
            **alignment_metric_fields(),
        }
        expected = {
            "loss/total": 1.25,
            "loss/hidden_mse": 0.75,
            "loss/hidden_cosine_loss": 0.5,
            "alignment/hidden_cosine_similarity": 0.5,
            "loss/router_mse": 1.0,
            "loss/router_cosine_loss": 0.2,
            "alignment/router_cosine_similarity": 0.8,
            "loss/final_output_mse": 1.5,
            "loss/final_output_cosine_loss": 0.3,
            "alignment/final_output_cosine_similarity": 0.7,
            "optimization/learning_rate": 3e-4,
            "optimization/gradient_norm": 1.5,
            "performance/tokens_per_second": 2_000.0,
            "memory/allocated_mib": 800.0,
            "memory/reserved_mib": 2_400.0,
            "progress/optimizer_step": 7.0,
            **{
                f"loss/router_teacher_layer_{layer}_mse": layer / 10
                for layer in ROUTER_TEACHER_LAYERS
            },
            **{
                f"alignment/router_teacher_layer_{layer}_cosine_similarity": 1.0 - layer / 100
                for layer in ROUTER_TEACHER_LAYERS
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            log_dir = Path(temporary) / "tensorboard"
            with TensorBoardMetricWriter(log_dir) as writer:
                writer.write(metrics)
            accumulator = EventAccumulator(str(log_dir)).Reload()
            self.assertEqual(set(accumulator.Tags()["scalars"]), set(expected))
            for tag, expected_value in expected.items():
                events = accumulator.Scalars(tag)
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0].step, 917_504)
                self.assertAlmostEqual(events[0].value, expected_value, places=6)

    def test_tensorboard_writer_rejects_nonfinite_and_unwritable_log_dir(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            invalid_path = root / "already-a-file"
            invalid_path.write_text("x", encoding="utf-8")
            with self.assertRaises(Exception):
                TensorBoardMetricWriter(invalid_path)

            with TensorBoardMetricWriter(root / "events") as writer:
                with self.assertRaisesRegex(FloatingPointError, "non-finite"):
                    writer.write(
                        {
                            "step": 1,
                            "global_eligible_tokens": 10,
                            "total_loss": float("nan"),
                        }
                    )

    def test_tensorboard_resume_passes_the_explicit_purge_boundary(self) -> None:
        with mock.patch("project01_student_checkpoint.SummaryWriter") as writer_type:
            writer = TensorBoardMetricWriter(
                Path("events"),
                purge_step=20_000_001,
            )
            writer.close()

        writer_type.assert_called_once_with(
            log_dir="events",
            max_queue=1,
            purge_step=20_000_001,
        )
        with self.assertRaisesRegex(ValueError, "purge_step"):
            TensorBoardMetricWriter(Path("events"), purge_step=-1)

    def test_tensorboard_writer_emits_strict_periodic_eval_scalars(self) -> None:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        metrics = {
            "schema_version": 1,
            "objective": HIDDEN_OBJECTIVE,
            "global_eligible_tokens": 10_000_000,
            "prompt_count": 10,
            "teacher_entropy": 2.0,
            "student_entropy": 2.5,
            "top1_agreement": 0.4,
            "hidden_mse": 1.25,
            "hidden_cosine_similarity": 0.75,
            **periodic_alignment_metric_fields(),
        }
        expected_tags = {
            "eval/teacher_entropy",
            "eval/student_entropy",
            "eval/top1_agreement",
            "eval/hidden_mse",
            "eval/hidden_cosine_similarity",
            "eval/router_mse",
            "eval/router_cosine_similarity",
            "eval/final_output_mse",
            "eval/final_output_cosine_similarity",
            *{
                f"eval/router_teacher_layer_{layer}_mse"
                for layer in ROUTER_TEACHER_LAYERS
            },
            *{
                f"eval/router_teacher_layer_{layer}_cosine_similarity"
                for layer in ROUTER_TEACHER_LAYERS
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            log_dir = Path(temporary) / "events"
            with TensorBoardMetricWriter(log_dir) as writer:
                writer.write_periodic_eval(metrics)
                with self.assertRaisesRegex(ValueError, "unknown"):
                    writer.write_periodic_eval({**metrics, "mystery": 1.0})
                with self.assertRaisesRegex(FloatingPointError, "non-finite"):
                    writer.write_periodic_eval(
                        {**metrics, "student_entropy": float("nan")}
                    )
            accumulator = EventAccumulator(str(log_dir)).Reload()
            self.assertEqual(set(accumulator.Tags()["scalars"]), expected_tags)
            for tag in expected_tags:
                events = accumulator.Scalars(tag)
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0].step, 10_000_000)

    def test_tensorboard_checkpoint_step_purge_removes_partial_eval_before_replay(self) -> None:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        step = 10_100_000
        training = {
            "step": 77,
            "phase": "short_structured",
            "objective": HIDDEN_OBJECTIVE,
            "global_eligible_tokens": step,
            "total_loss": 1.25,
            "hidden_mse": 0.75,
            "hidden_cosine_loss": 0.5,
            "hidden_cosine_similarity": 0.5,
            "learning_rate": 3e-4,
            "gradient_norm": 1.5,
            "tokens_per_second": 2_000.0,
            "gpu_memory_allocated_mib": 800.0,
            "gpu_memory_reserved_mib": 2_400.0,
            **alignment_metric_fields(),
        }
        periodic = {
            "schema_version": 1,
            "objective": HIDDEN_OBJECTIVE,
            "global_eligible_tokens": step,
            "prompt_count": 10,
            "teacher_entropy": 2.0,
            "student_entropy": 9.0,
            "top1_agreement": 0.0,
            "hidden_mse": 8.0,
            "hidden_cosine_similarity": 0.1,
            **periodic_alignment_metric_fields(),
        }
        with tempfile.TemporaryDirectory() as temporary:
            log_dir = Path(temporary) / "events"
            with TensorBoardMetricWriter(log_dir) as writer:
                writer.write(training)
                writer.write_periodic_eval(periodic)
            replayed = {**periodic, "student_entropy": 2.5}
            with TensorBoardMetricWriter(log_dir, purge_step=step) as writer:
                writer.write(training)
                writer.write_periodic_eval(replayed)
            accumulator = EventAccumulator(str(log_dir)).Reload()
            self.assertEqual(len(accumulator.Scalars("loss/total")), 1)
            student_entropy = accumulator.Scalars("eval/student_entropy")
            self.assertEqual(len(student_entropy), 1)
            self.assertAlmostEqual(student_entropy[0].value, 2.5)


if __name__ == "__main__":
    unittest.main()
