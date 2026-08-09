#!/usr/bin/env python3

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluate_project01_student import (
    build_evaluation_report,
    render_summary_png,
    write_report_atomic,
)


def fake_records() -> list[dict[str, object]]:
    return [
        {
            "prompt_id": index,
            "objective": "raw_projected_hidden_mse_v1",
            "layer_hidden_mse": {str(layer): 1.0 + layer / 100 for layer in range(1, 16)},
            "output_kd": 2.0,
            "teacher_entropy": 1.5,
            "student_entropy": 1.7,
            "top_k_overlap": 0.8,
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
    def test_report_requires_hidden_output_and_generation_sections(self) -> None:
        report = build_evaluation_report(fake_records())
        self.assertTrue(
            {
                "objective",
                "layer_hidden_mse",
                "output_kd",
                "teacher_entropy",
                "student_entropy",
                "top_k_overlap",
                "termination_rate",
                "generation_records",
            }.issubset(report)
        )
        self.assertEqual(report["prompt_count"], 3)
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
            for step, phase in ((1, "raw"), (2, "reasoning")):
                row = {
                    "step": step,
                    "phase": phase,
                    "objective": "raw_projected_hidden_mse_v1",
                    "global_eligible_tokens": step * 10,
                    "total_loss": 2.0,
                    "hidden_mse": 2.1,
                    "output_kd": 1.1,
                    "teacher_entropy": 0.5,
                    "student_entropy": 4.5,
                    "learning_rate": 3e-4,
                    "gradient_norm": 0.5,
                    "top1_agreement": 0.2,
                    "tokens_per_second": 100.0,
                    "gpu_memory_reserved_mib": 1000.0,
                }
                row.update({f"hidden_layer_{layer}_mse": 2.0 for layer in range(1, 16)})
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
                "phase": "short_raw",
                "global_eligible_tokens": 10,
                "total_loss": 2.0,
                "output_kd": 1.1,
                "teacher_entropy": 0.5,
                "student_entropy": 4.5,
                "learning_rate": 3e-4,
                "gradient_norm": 0.5,
                "top1_agreement": 0.2,
                "tokens_per_second": 100.0,
                "gpu_memory_reserved_mib": 1000.0,
            }
            rows = [
                {
                    **common,
                    "objective": "raw_projected_hidden_mse_v1",
                    "hidden_mse": 2.1,
                    **{f"hidden_layer_{layer}_mse": 2.0 for layer in range(1, 16)},
                },
                {**common, "step": 2, "hidden_ce": 2.1},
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
