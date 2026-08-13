#!/usr/bin/env python3

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from project01_distillation_contract import HIDDEN_OBJECTIVE, ROUTER_TEACHER_LAYERS
from project01_periodic_eval import (
    PeriodicEvalJsonlWriter,
    build_periodic_eval_report,
    periodic_milestone_due,
    publish_periodic_training_evaluation,
    reconcile_periodic_eval_metrics,
)


def fixture_periodic_metrics(global_tokens: int) -> dict[str, object]:
    metrics: dict[str, object] = {
        "schema_version": 1,
        "objective": HIDDEN_OBJECTIVE,
        "global_eligible_tokens": global_tokens,
        "prompt_count": 10,
        "teacher_entropy": 2.0,
        "student_entropy": 2.5,
        "top1_agreement": 0.4,
        "hidden_mse": 1.25,
        "hidden_cosine_similarity": 0.75,
        "router_mse": 1.0,
        "router_cosine_similarity": 0.8,
        "final_output_mse": 1.5,
        "final_output_cosine_similarity": 0.7,
    }
    metrics.update(
        {
            f"router_teacher_layer_{layer}_mse": layer / 10
            for layer in ROUTER_TEACHER_LAYERS
        }
    )
    metrics.update(
        {
            f"router_teacher_layer_{layer}_cosine_similarity": 1.0 - layer / 100
            for layer in ROUTER_TEACHER_LAYERS
        }
    )
    return metrics


class PeriodicMilestoneTests(unittest.TestCase):
    def test_milestones_are_anchored_to_global_zero(self) -> None:
        self.assertFalse(periodic_milestone_due(9_999_999, 2_223_817, 10_000_000))
        self.assertTrue(periodic_milestone_due(10_000_000, 2_223_817, 10_000_000))
        self.assertFalse(periodic_milestone_due(10_999_999, 10_000_000, 10_000_000))
        self.assertTrue(periodic_milestone_due(20_000_000, 10_100_000, 10_000_000))

    def test_milestone_inputs_fail_loudly(self) -> None:
        for values in ((-1, 0, 1), (1, 2, 1), (1, 0, 0)):
            with self.assertRaises(ValueError):
                periodic_milestone_due(*values)
        with self.assertRaises(TypeError):
            periodic_milestone_due(10.0, 0, 10)


class PeriodicHistoryTests(unittest.TestCase):
    def test_writer_accepts_negative_cosine_similarity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "periodic_eval_metrics.jsonl"
            metrics = fixture_periodic_metrics(10)
            metrics["hidden_cosine_similarity"] = -0.01
            metrics["router_teacher_layer_4_cosine_similarity"] = -0.02
            with PeriodicEvalJsonlWriter(path, resume=False) as writer:
                writer.write(metrics)

    def test_writer_creates_and_resumes_strictly_increasing_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "periodic_eval_metrics.jsonl"
            with PeriodicEvalJsonlWriter(path, resume=False) as writer:
                writer.write(fixture_periodic_metrics(10_000_000))
            with PeriodicEvalJsonlWriter(path, resume=True) as writer:
                writer.write(fixture_periodic_metrics(20_000_000))
                with self.assertRaisesRegex(ValueError, "strictly increasing"):
                    writer.write(fixture_periodic_metrics(20_000_000))
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(
                [row["global_eligible_tokens"] for row in rows],
                [10_000_000, 20_000_000],
            )

    def test_writer_rejects_existing_fresh_file_and_invalid_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "periodic_eval_metrics.jsonl"
            path.write_text("", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                PeriodicEvalJsonlWriter(path, resume=False)
            path.unlink()
            with PeriodicEvalJsonlWriter(path, resume=False) as writer:
                invalid = fixture_periodic_metrics(10)
                invalid["teacher_entropy"] = float("nan")
                with self.assertRaises(FloatingPointError):
                    writer.write(invalid)

    def test_reconcile_trims_future_rows_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "periodic_eval_metrics.jsonl"
            rows = [fixture_periodic_metrics(step) for step in (10, 20, 30)]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            last = reconcile_periodic_eval_metrics(path, 20)
            self.assertEqual(last, 20)
            remaining = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(remaining, rows[:2])
            self.assertFalse(path.with_suffix(".jsonl.tmp").exists())

    def test_reconcile_handles_absent_history_before_first_milestone(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "periodic_eval_metrics.jsonl"
            self.assertEqual(reconcile_periodic_eval_metrics(path, 2_223_817), 0)

    def test_reconcile_rejects_malformed_or_nonmonotonic_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "periodic_eval_metrics.jsonl"
            path.write_text("not json\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "malformed"):
                reconcile_periodic_eval_metrics(path, 20)
            rows = [fixture_periodic_metrics(step) for step in (20, 10)]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "strictly increasing"):
                reconcile_periodic_eval_metrics(path, 20)


def fixture_prompt_record(prompt_id: int, offset: float) -> dict[str, object]:
    return {
        "prompt_id": prompt_id,
        "objective": HIDDEN_OBJECTIVE,
        "teacher_entropy": 2.0 + offset,
        "student_entropy": 3.0 + offset,
        "teacher_top1_id": 10 + prompt_id,
        "student_top1_id": 10 + prompt_id if prompt_id % 2 else 20 + prompt_id,
        "top1_agreement": bool(prompt_id % 2),
        "hidden_mse": 1.0 + offset,
        "hidden_cosine_similarity": 0.8 - offset,
        "router_mse": 1.2 + offset,
        "router_cosine_similarity": 0.7 - offset,
        "final_output_mse": 0.8 + offset,
        "final_output_cosine_similarity": 0.9 - offset,
        "router_layer_mse": {
            str(layer): layer / 10 + offset for layer in ROUTER_TEACHER_LAYERS
        },
        "router_layer_cosine_similarity": {
            str(layer): 0.9 - layer / 100 - offset
            for layer in ROUTER_TEACHER_LAYERS
        },
    }


class PeriodicReportTests(unittest.TestCase):
    def test_report_aggregates_exact_prompt_set(self) -> None:
        records = [
            fixture_prompt_record(prompt_id, prompt_id / 1000)
            for prompt_id in range(1, 11)
        ]
        report = build_periodic_eval_report(records, 10_000_000)
        self.assertEqual(report["global_eligible_tokens"], 10_000_000)
        self.assertEqual(report["prompt_count"], 10)
        self.assertEqual(report["objective"], HIDDEN_OBJECTIVE)
        self.assertAlmostEqual(report["teacher_entropy"], 2.0055)
        self.assertAlmostEqual(report["student_entropy"], 3.0055)
        self.assertAlmostEqual(report["top1_agreement"], 0.5)
        self.assertAlmostEqual(report["hidden_mse"], 1.0055)
        self.assertAlmostEqual(report["hidden_cosine_similarity"], 0.7945)
        self.assertAlmostEqual(report["router_mse"], 1.2055)
        self.assertAlmostEqual(report["final_output_mse"], 0.8055)
        self.assertAlmostEqual(report["router_teacher_layer_30_mse"], 3.0055)
        self.assertAlmostEqual(
            report["router_teacher_layer_30_cosine_similarity"], 0.5945
        )

    def test_report_accepts_an_explicit_gate_prompt_subset(self) -> None:
        report = build_periodic_eval_report(
            [fixture_prompt_record(1, 0.0)],
            8_192,
            expected_prompt_ids=(1,),
        )
        self.assertEqual(report["prompt_count"], 1)

    def test_report_rejects_invalid_records(self) -> None:
        records = [
            fixture_prompt_record(prompt_id, 0.0) for prompt_id in range(1, 11)
        ]
        for mutation, pattern in (
            (lambda rows: rows[0].pop("router_layer_mse"), "misses"),
            (lambda rows: rows[1].update(prompt_id=1), "prompt IDs"),
            (lambda rows: rows[0].update(top1_agreement=False), "agreement"),
            (lambda rows: rows[0].update(teacher_entropy=float("inf")), "non-finite"),
        ):
            altered = [dict(row) for row in records]
            altered[0]["router_layer_mse"] = dict(records[0]["router_layer_mse"])
            altered[0]["router_layer_cosine_similarity"] = dict(
                records[0]["router_layer_cosine_similarity"]
            )
            with self.assertRaisesRegex((ValueError, FloatingPointError), pattern):
                mutation(altered)
                build_periodic_eval_report(altered, 10_000_000)
        with self.assertRaisesRegex(ValueError, "prompt IDs"):
            build_periodic_eval_report(records[:-1], 10_000_000)

    def test_publication_orders_checkpoint_eval_tensorboard_then_history(self) -> None:
        events: list[str] = []
        report = fixture_periodic_metrics(10_000_000)
        published = publish_periodic_training_evaluation(
            save_checkpoint=lambda: events.append("checkpoint"),
            evaluate=lambda: events.append("evaluate") or report,
            write_tensorboard=lambda _row: events.append("tensorboard"),
            write_history=lambda _row: events.append("history"),
        )
        self.assertIs(published, report)
        self.assertEqual(
            events, ["checkpoint", "evaluate", "tensorboard", "history"]
        )

    def test_final_publication_skips_rolling_checkpoint(self) -> None:
        events: list[str] = []
        publish_periodic_training_evaluation(
            save_checkpoint=None,
            evaluate=lambda: events.append("evaluate")
            or fixture_periodic_metrics(50_000_000),
            write_tensorboard=lambda _row: events.append("tensorboard"),
            write_history=lambda _row: events.append("history"),
        )
        self.assertEqual(events, ["evaluate", "tensorboard", "history"])

    def test_evaluation_failure_propagates_after_checkpoint(self) -> None:
        events: list[str] = []

        def fail() -> dict[str, object]:
            events.append("evaluate")
            raise RuntimeError("periodic eval failed")

        with self.assertRaisesRegex(RuntimeError, "periodic eval failed"):
            publish_periodic_training_evaluation(
                save_checkpoint=lambda: events.append("checkpoint"),
                evaluate=fail,
                write_tensorboard=lambda _row: events.append("tensorboard"),
                write_history=lambda _row: events.append("history"),
            )
        self.assertEqual(events, ["checkpoint", "evaluate"])

    def test_stop_arriving_during_checkpoint_defers_evaluation(self) -> None:
        events: list[str] = []
        stop_requested = False

        def save() -> None:
            nonlocal stop_requested
            events.append("checkpoint")
            stop_requested = True

        report = publish_periodic_training_evaluation(
            save_checkpoint=save,
            evaluation_allowed_after_checkpoint=lambda: not stop_requested,
            evaluate=lambda: events.append("evaluate")
            or fixture_periodic_metrics(10_000_000),
            write_tensorboard=lambda _row: events.append("tensorboard"),
            write_history=lambda _row: events.append("history"),
        )
        self.assertIsNone(report)
        self.assertEqual(events, ["checkpoint"])


if __name__ == "__main__":
    unittest.main()
