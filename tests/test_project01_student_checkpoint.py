#!/usr/bin/env python3

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from project01_student_checkpoint import (
    CheckpointState,
    JsonlMetricWriter,
    TensorBoardMetricWriter,
    TrainingCursor,
    UpdateStallGuard,
    changed_fraction,
    load_checkpoint_strict,
    save_checkpoint_atomic,
)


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
        scheduler_state={"global_eligible_tokens": 12},
        cursor=TrainingCursor(
            phase="short_raw",
            global_eligible_tokens=12,
            phase_eligible_tokens=12,
            raw_physical_row=7,
            reasoning_physical_row=-1,
        ),
        profile_name="local_100m",
        provenance={"config_sha256": "a" * 64, "pca_sha256": "b" * 64},
        software_versions={"torch": torch.__version__},
    )


class CheckpointTests(unittest.TestCase):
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
            "short_raw",
            "short_reasoning",
            "short_complete",
            "long_reasoning",
            "long_complete",
        ):
            cursor = TrainingCursor(
                phase=phase,
                global_eligible_tokens=12,
                phase_eligible_tokens=12,
                raw_physical_row=7,
                reasoning_physical_row=9,
            )
            cursor.validate()
        with self.assertRaisesRegex(ValueError, "phase"):
            TrainingCursor(
                phase="reasoning",
                global_eligible_tokens=12,
                phase_eligible_tokens=12,
                raw_physical_row=7,
                reasoning_physical_row=9,
            ).validate()

        state = fixture_state()
        state = CheckpointState(
            **{**state.__dict__, "pending_gradient_positions": 1}
        )
        with self.assertRaisesRegex(ValueError, "pending gradient"):
            state.validate()

    def test_short_and_long_boundaries_require_manifest_hashes(self) -> None:
        state = fixture_state()
        short = CheckpointState(
            **{
                **state.__dict__,
                "cursor": TrainingCursor(
                    phase="short_complete",
                    global_eligible_tokens=12,
                    phase_eligible_tokens=12,
                    raw_physical_row=7,
                    reasoning_physical_row=9,
                ),
            }
        )
        with self.assertRaisesRegex(ValueError, "deferred manifest"):
            short.validate()

        long = CheckpointState(
            **{
                **short.__dict__,
                "deferred_manifest_sha256": "c" * 64,
                "cursor": TrainingCursor(
                    phase="long_complete",
                    global_eligible_tokens=20,
                    phase_eligible_tokens=8,
                    raw_physical_row=7,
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
                        "phase": "raw",
                        "objective": "raw_projected_hidden_mse_v1",
                        "global_eligible_tokens": 10,
                        "total_loss": 2.0,
                        "hidden_mse": 2.1,
                        "output_kd": 1.1,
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
            "phase": "short_raw",
            "objective": "raw_projected_hidden_mse_v1",
            "global_eligible_tokens": 917_504,
            "phase_eligible_tokens": 917_504,
            "physical_tokens": 131_072,
            "total_loss": 1.25,
            "hidden_mse": 0.75,
            "output_kd": 5.75,
            "teacher_entropy": 0.5,
            "student_entropy": 4.5,
            "top1_agreement": 0.25,
            "learning_rate": 3e-4,
            "gradient_norm": 1.5,
            "tokens_per_second": 2_000.0,
            "elapsed_seconds": 10.0,
            "gpu_memory_allocated_mib": 800.0,
            "gpu_memory_reserved_mib": 2_400.0,
        }
        expected = {
            "loss/total": 1.25,
            "loss/hidden_mse": 0.75,
            "loss/output_kd": 5.75,
            "output/teacher_entropy": 0.5,
            "output/student_entropy": 4.5,
            "output/top1_agreement": 0.25,
            "optimization/learning_rate": 3e-4,
            "optimization/gradient_norm": 1.5,
            "performance/tokens_per_second": 2_000.0,
            "memory/allocated_mib": 800.0,
            "memory/reserved_mib": 2_400.0,
            "progress/optimizer_step": 7.0,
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


if __name__ == "__main__":
    unittest.main()
