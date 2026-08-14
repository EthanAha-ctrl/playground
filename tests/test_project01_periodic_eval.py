#!/usr/bin/env python3

from __future__ import annotations

import json
import math
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from unittest import mock

import project01_periodic_eval as periodic_eval

from project01_distillation_contract import HIDDEN_OBJECTIVE
from project01_periodic_eval import (
    PeriodicEvalJsonlWriter,
    build_periodic_eval_report,
    periodic_milestone_due,
    publish_periodic_training_evaluation,
    reconcile_periodic_eval_metrics,
)


EXPECTED_ROUTER_TEACHER_LAYERS = tuple(range(2, 25, 2))
EXPECTED_PERIODIC_BASE_FIELDS = {
    "schema_version",
    "objective",
    "global_eligible_tokens",
    "prompt_count",
    "teacher_entropy",
    "student_entropy",
    "top1_agreement",
    "hidden_mse",
    "hidden_cosine_similarity",
    "router_mse",
    "router_cosine_similarity",
    "final_output_mse",
    "final_output_cosine_similarity",
}


def require_ling_periodic_schema() -> None:
    expected_layer_fields = {
        f"router_teacher_layer_{layer}_{metric}"
        for layer in EXPECTED_ROUTER_TEACHER_LAYERS
        for metric in ("mse", "cosine_similarity")
    }
    actual_layer_fields = {
        field
        for field in periodic_eval.PERIODIC_EVAL_FIELDS
        if field.startswith("router_teacher_layer_")
    }
    if actual_layer_fields != expected_layer_fields:
        missing = sorted(expected_layer_fields - actual_layer_fields)
        unknown = sorted(actual_layer_fields - expected_layer_fields)
        raise AssertionError(
            "Ling periodic-eval layer schema mismatch: "
            f"missing={missing!r}, unknown={unknown!r}"
        )


def validate_ling_periodic_payload(metrics: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(metrics, Mapping):
        raise TypeError("publication payload must be a mapping")
    row = dict(metrics)
    expected_layer_fields = {
        f"router_teacher_layer_{layer}_{metric}"
        for layer in EXPECTED_ROUTER_TEACHER_LAYERS
        for metric in ("mse", "cosine_similarity")
    }
    if set(row) != EXPECTED_PERIODIC_BASE_FIELDS | expected_layer_fields:
        raise ValueError(
            "publication payload must contain exactly the Ling periodic-eval schema"
        )
    if row["objective"] != HIDDEN_OBJECTIVE:
        raise ValueError("publication payload has the wrong objective")
    if row["schema_version"] != 7:
        raise ValueError("publication payload schema_version must be 7")
    for field in ("global_eligible_tokens", "prompt_count"):
        value = row[field]
        if type(value) is not int or value <= 0:
            raise TypeError(f"publication payload {field} must be a positive integer")
    metric_fields = set(row) - {
        "schema_version",
        "objective",
        "global_eligible_tokens",
        "prompt_count",
    }
    for field in metric_fields:
        value = row[field]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f"publication payload {field} must be numeric")
        if not math.isfinite(float(value)):
            raise FloatingPointError(f"publication payload {field} is non-finite")
    if not 0.0 <= float(row["top1_agreement"]) <= 1.0:
        raise ValueError("publication payload top1_agreement must be in [0, 1]")
    cosine_fields = {
        "hidden_cosine_similarity",
        "router_cosine_similarity",
        "final_output_cosine_similarity",
        *(
            f"router_teacher_layer_{layer}_cosine_similarity"
            for layer in EXPECTED_ROUTER_TEACHER_LAYERS
        ),
    }
    for field in cosine_fields:
        if not -1.0 <= float(row[field]) <= 1.0:
            raise ValueError(f"publication payload {field} must be in [-1, 1]")
    return row


def ling_periodic_metrics_payload(global_tokens: int) -> dict[str, object]:
    metrics: dict[str, object] = {
        "schema_version": 7,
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
            for layer in EXPECTED_ROUTER_TEACHER_LAYERS
        }
    )
    metrics.update(
        {
            f"router_teacher_layer_{layer}_cosine_similarity": 1.0 - layer / 100
            for layer in EXPECTED_ROUTER_TEACHER_LAYERS
        }
    )
    return metrics


def fixture_periodic_metrics(global_tokens: int) -> dict[str, object]:
    require_ling_periodic_schema()
    return ling_periodic_metrics_payload(global_tokens)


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
    require_ling_periodic_schema()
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
            str(layer): layer / 10 + offset
            for layer in EXPECTED_ROUTER_TEACHER_LAYERS
        },
        "router_layer_cosine_similarity": {
            str(layer): 0.9 - layer / 100 - offset
            for layer in EXPECTED_ROUTER_TEACHER_LAYERS
        },
    }


class PeriodicReportTests(unittest.TestCase):
    def test_publication_propagates_invalid_ling_payloads_before_writers(self) -> None:
        valid = ling_periodic_metrics_payload(10_000_000)
        mutations = (
            ("missing key", lambda row: row.pop("teacher_entropy")),
            ("unknown key", lambda row: row.update(legacy_metric=1.0)),
            ("wrong objective", lambda row: row.update(objective="legacy")),
            ("schema version", lambda row: row.update(schema_version=2)),
            ("global token count", lambda row: row.update(global_eligible_tokens=0)),
            ("prompt count", lambda row: row.update(prompt_count=True)),
            ("numeric metric", lambda row: row.update(teacher_entropy="2.0")),
            ("finite metric", lambda row: row.update(hidden_mse=float("nan"))),
            ("top-1 range", lambda row: row.update(top1_agreement=1.01)),
            (
                "cosine range",
                lambda row: row.update(
                    router_teacher_layer_24_cosine_similarity=-1.01
                ),
            ),
        )
        for label, mutation in mutations:
            with self.subTest(label=label):
                invalid = dict(valid)
                mutation(invalid)
                events: list[str] = []
                validation_errors: list[BaseException] = []

                def capture_validation_error(row):
                    try:
                        return validate_ling_periodic_payload(row)
                    except (TypeError, ValueError, FloatingPointError) as error:
                        validation_errors.append(error)
                        raise

                with mock.patch(
                    "project01_periodic_eval.validate_periodic_eval_metrics",
                    side_effect=capture_validation_error,
                ) as validate, self.assertRaises(
                    (TypeError, ValueError, FloatingPointError)
                ) as published_error:
                    publish_periodic_training_evaluation(
                        save_checkpoint=lambda: events.append("checkpoint"),
                        evaluate=lambda: events.append("evaluate") or invalid,
                        write_tensorboard=lambda _row: events.append("tensorboard"),
                        write_history=lambda _row: events.append("history"),
                    )
                validate.assert_called_once_with(invalid)
                self.assertEqual(len(validation_errors), 1)
                self.assertIs(published_error.exception, validation_errors[0])
                self.assertEqual(events, ["checkpoint", "evaluate"])

    def test_production_validator_rejects_legacy_router_layers_26_to_30(self) -> None:
        legacy = ling_periodic_metrics_payload(10_000_000)
        for layer in (26, 28, 30):
            legacy[f"router_teacher_layer_{layer}_mse"] = layer / 10
            legacy[f"router_teacher_layer_{layer}_cosine_similarity"] = (
                1.0 - layer / 100
            )
        with self.assertRaisesRegex(ValueError, "unknown"):
            periodic_eval.validate_periodic_eval_metrics(legacy)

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
        self.assertAlmostEqual(report["router_teacher_layer_24_mse"], 2.4055)
        self.assertAlmostEqual(
            report["router_teacher_layer_24_cosine_similarity"], 0.6545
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
        tensorboard_reports: list[dict[str, object]] = []
        history_reports: list[dict[str, object]] = []

        def write_tensorboard(row) -> None:
            events.append("tensorboard")
            tensorboard_reports.append(row)

        def write_history(row) -> None:
            events.append("history")
            history_reports.append(row)

        with mock.patch(
            "project01_periodic_eval.validate_periodic_eval_metrics",
            side_effect=validate_ling_periodic_payload,
        ) as validate:
            report = ling_periodic_metrics_payload(10_000_000)
            published = publish_periodic_training_evaluation(
                save_checkpoint=lambda: events.append("checkpoint"),
                evaluate=lambda: events.append("evaluate") or report,
                write_tensorboard=write_tensorboard,
                write_history=write_history,
            )
        self.assertIs(published, report)
        validate.assert_called_once_with(report)
        self.assertEqual(
            events, ["checkpoint", "evaluate", "tensorboard", "history"]
        )
        self.assertEqual(tensorboard_reports, [report])
        self.assertEqual(history_reports, [report])
        self.assertIs(tensorboard_reports[0], report)
        self.assertIs(history_reports[0], report)

    def test_final_publication_skips_rolling_checkpoint(self) -> None:
        events: list[str] = []
        tensorboard_reports: list[dict[str, object]] = []
        history_reports: list[dict[str, object]] = []

        def write_tensorboard(row) -> None:
            events.append("tensorboard")
            tensorboard_reports.append(row)

        def write_history(row) -> None:
            events.append("history")
            history_reports.append(row)

        with mock.patch(
            "project01_periodic_eval.validate_periodic_eval_metrics",
            side_effect=validate_ling_periodic_payload,
        ) as validate:
            report = ling_periodic_metrics_payload(50_000_000)
            publish_periodic_training_evaluation(
                save_checkpoint=None,
                evaluate=lambda: events.append("evaluate") or report,
                write_tensorboard=write_tensorboard,
                write_history=write_history,
            )
        validate.assert_called_once_with(report)
        self.assertEqual(events, ["evaluate", "tensorboard", "history"])
        self.assertEqual(tensorboard_reports, [report])
        self.assertEqual(history_reports, [report])
        self.assertIs(tensorboard_reports[0], report)
        self.assertIs(history_reports[0], report)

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
