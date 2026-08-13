#!/usr/bin/env python3

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from project01_distillation_contract import HIDDEN_OBJECTIVE, ROUTER_TEACHER_LAYERS
from evaluate_project01_student import (
    build_evaluation_report,
    render_summary_png,
    write_evaluation_tensorboard,
    write_report_atomic,
)


def fake_records() -> list[dict[str, object]]:
    return [
        {
            "prompt_id": index,
            "objective": HIDDEN_OBJECTIVE,
            "router_layer_mse": {
                str(layer): 1.0 + layer / 100 for layer in ROUTER_TEACHER_LAYERS
            },
            "final_output_mse": 1.5,
            "teacher_entropy": 2.0 + index / 10,
            "student_entropy": 3.0 + index / 10,
            "teacher_top1_id": 100 + index,
            "teacher_top1_piece": f"teacher-{index}",
            "student_top1_id": 100 + index if index % 2 == 0 else 200 + index,
            "student_top1_piece": f"student-{index}",
            "top1_agreement": index % 2 == 0,
            "terminated": index % 2 == 0,
            "stop_reason": "eog" if index % 2 == 0 else "context_exhausted",
            "generated_token_ids": [2, 3, 4],
            "generated_text": "answer",
            "markers": ["<turn|>"],
            "non_finite_count": 0,
        }
        for index in range(1, 4)
    ]


class EvaluationReportTests(unittest.TestCase):
    def test_evaluation_tensorboard_writes_entropy_and_top1_at_checkpoint_tokens(self) -> None:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        with tempfile.TemporaryDirectory() as temporary:
            log_dir = Path(temporary) / "tensorboard"
            report = build_evaluation_report(fake_records())
            write_evaluation_tensorboard(log_dir, report, global_eligible_tokens=20_000_000)
            accumulator = EventAccumulator(str(log_dir)).Reload()

        expected = {
            "eval/teacher_entropy": 2.2,
            "eval/student_entropy": 3.2,
            "eval/top1_agreement": 1 / 3,
        }
        self.assertEqual(set(accumulator.Tags()["scalars"]), set(expected))
        for tag, value in expected.items():
            event = accumulator.Scalars(tag)[0]
            self.assertEqual(event.step, 20_000_000)
            self.assertAlmostEqual(event.value, value, places=6)

    def test_report_requires_direct_hidden_and_generation_sections(self) -> None:
        report = build_evaluation_report(fake_records())
        self.assertTrue(
            {
                "objective",
                "router_layer_mse",
                "mean_final_output_mse",
                "termination_rate",
                "generation_records",
            }.issubset(report)
        )
        self.assertEqual(report["prompt_count"], 3)
        self.assertAlmostEqual(report["mean_teacher_entropy"], 2.2)
        self.assertAlmostEqual(report["mean_student_entropy"], 3.2)
        self.assertAlmostEqual(report["top1_agreement_rate"], 1 / 3)
        self.assertAlmostEqual(report["termination_rate"], 1 / 3)
        self.assertEqual(
            [record["stop_reason"] for record in report["generation_records"]],
            ["context_exhausted", "eog", "context_exhausted"],
        )

    def test_atomic_report_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "report.json"
            report = build_evaluation_report(fake_records())
            write_report_atomic(path, report)
            self.assertEqual(json.loads(path.read_text()), report)
            with self.assertRaises(FileExistsError):
                write_report_atomic(path, report)

    def test_summary_png_requires_fixed_metric_columns(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metrics = root / "metrics.jsonl"
            rows = []
            for step, phase in ((1, "short_structured"), (2, "long_reasoning")):
                row = {
                    "step": step,
                    "phase": phase,
                    "objective": HIDDEN_OBJECTIVE,
                    "global_eligible_tokens": step * 10,
                    "total_loss": 2.0,
                    "hidden_mse": 2.1,
                    "hidden_cosine_loss": 0.4,
                    "hidden_cosine_similarity": 0.6,
                    "learning_rate": 3e-4,
                    "gradient_norm": 0.5,
                    "tokens_per_second": 100.0,
                    "gpu_memory_reserved_mib": 1000.0,
                }
                row.update(
                    {
                        f"router_teacher_layer_{layer}_mse": 2.0
                        for layer in ROUTER_TEACHER_LAYERS
                    }
                )
                rows.append(row)
            metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
            output = root / "summary.png"
            render_summary_png(metrics, build_evaluation_report(fake_records()), output)
            self.assertGreater(output.stat().st_size, 1000)

    def test_summary_png_rejects_mixed_hidden_objectives(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metrics = root / "metrics.jsonl"
            common = {
                "step": 1,
                "phase": "short_structured",
                "global_eligible_tokens": 10,
                "total_loss": 2.0,
                "learning_rate": 3e-4,
                "gradient_norm": 0.5,
                "tokens_per_second": 100.0,
                "gpu_memory_reserved_mib": 1000.0,
            }
            rows = [
                {
                    **common,
                    "objective": HIDDEN_OBJECTIVE,
                    "hidden_mse": 2.1,
                    **{
                        f"router_teacher_layer_{layer}_mse": 2.0
                        for layer in ROUTER_TEACHER_LAYERS
                    },
                },
                {
                    **common,
                    "step": 2,
                    "objective": "retired_objective",
                    "hidden_mse": 2.1,
                    **{
                        f"router_teacher_layer_{layer}_mse": 2.0
                        for layer in ROUTER_TEACHER_LAYERS
                    },
                },
            ]
            metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(RuntimeError, "mixed metric objectives"):
                render_summary_png(
                    metrics,
                    build_evaluation_report(fake_records()),
                    root / "summary.png",
                )


if __name__ == "__main__":
    unittest.main()
