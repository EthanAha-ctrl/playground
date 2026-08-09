#!/usr/bin/env python3

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from project01_student_config import load_student_config


class StudentConfigTests(unittest.TestCase):
    def test_three_profiles_have_exact_fixed_contracts(self) -> None:
        expected = {
            "project01_student_100m.json": (50_000_000, 50_000_000, 10_000_000),
            "project01_student_350m.json": (300_000_000, 50_000_000, 25_000_000),
            "project01_student_10b.json": (8_571_428_571, 1_428_571_429, 100_000_000),
        }
        for filename, budgets in expected.items():
            with self.subTest(filename=filename):
                config = load_student_config(Path("configs") / filename)
                self.assertEqual(
                    (
                        config.profile.raw_tokens,
                        config.profile.reasoning_tokens,
                        config.profile.rolling_checkpoint_tokens,
                    ),
                    budgets,
                )
                self.assertEqual(config.architecture.layers, 15)
                self.assertEqual(config.architecture.hidden_size, 768)
                self.assertEqual(config.hidden_loss_weight, 0.9)
                self.assertEqual(config.output_kd_weight, 0.1)
                self.assertEqual(config.output_temperature, 1.0)
                self.assertEqual(
                    config.hidden_objective,
                    "raw_projected_hidden_mse_v1",
                )
                self.assertEqual(config.optimizer.name, "AdamW")
                self.assertEqual(config.precision.parameter_dtype, "bfloat16")
                self.assertEqual(
                    (
                        config.pipeline.phase2_input_workers,
                        config.pipeline.phase2_writer_workers,
                        config.pipeline.phase2_max_inflight_targets,
                        config.pipeline.phase3_verification_workers,
                        config.pipeline.phase3_reader_workers,
                        config.pipeline.phase3_max_prefetched_records,
                    ),
                    (4, 4, 4, 4, 4, 4),
                )

    def test_unknown_keys_and_wrong_optimizer_fail_loudly(self) -> None:
        payload = json.loads(Path("configs/project01_student_100m.json").read_text())
        cases = (
            ("unknown root key", {**payload, "mystery": 1}, "unknown keys"),
            (
                "missing hidden objective",
                {
                    **payload,
                    "loss": {
                        key: value
                        for key, value in payload["loss"].items()
                        if key != "hidden_objective"
                    },
                },
                "loss keys must be exactly",
            ),
            (
                "wrong optimizer",
                {**payload, "optimizer": {**payload["optimizer"], "name": "Muon"}},
                "optimizer.name must be AdamW",
            ),
            (
                "stale hidden objective",
                {
                    **payload,
                    "loss": {
                        **payload["loss"],
                        "hidden_objective": "hidden_channel_ce_v1",
                    },
                },
                "loss.hidden_objective must be 'raw_projected_hidden_mse_v1'",
            ),
        )
        for label, invalid, message in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad.json"
                path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_student_config(path)

    def test_pipeline_rejects_noninteger_and_invalid_worker_bounds(self) -> None:
        payload = json.loads(Path("configs/project01_student_100m.json").read_text())
        cases = (
            (
                "noninteger worker",
                {**payload["pipeline"], "phase2_input_workers": 4.0},
                TypeError,
                "positive integer",
            ),
            (
                "writer bound",
                {
                    **payload["pipeline"],
                    "phase2_max_inflight_targets": 3,
                },
                ValueError,
                "writers exceed",
            ),
            (
                "reader bound",
                {
                    **payload["pipeline"],
                    "phase3_max_prefetched_records": 3,
                },
                ValueError,
                "readers exceed",
            ),
        )
        for label, pipeline, error_type, message in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad.json"
                path.write_text(json.dumps({**payload, "pipeline": pipeline}), encoding="utf-8")
                with self.assertRaisesRegex(error_type, message):
                    load_student_config(path)


if __name__ == "__main__":
    unittest.main()
