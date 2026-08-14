#!/usr/bin/env python3

from __future__ import annotations

import ast
import dataclasses
import math
import tempfile
import unittest
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, cast
from unittest import mock

import torch

import project01_student_checkpoint as student_checkpoint
from project01_distillation_contract import HIDDEN_OBJECTIVE, ROUTER_TEACHER_LAYERS
from project01_student_checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointState,
    JsonlMetricWriter,
    TensorBoardMetricWriter,
    TrainingCursor,
    changed_fraction,
    load_checkpoint_strict,
    save_checkpoint_atomic,
    save_short_rolling_checkpoint_atomic,
)


LING_ROUTER_TEACHER_LAYERS = tuple(range(2, 25, 2))
LING_PROFILE_NAME = "ling_phase1"
LING_SCHEMA_VERSION = 7
ROLLING_CHECKPOINT_NAME = "phase1-rolling.pt"
KNOWN_RETIRED_PHASES = frozenset(
    {
        "short_structured",
        "short_complete",
        "long_reasoning",
        "long_complete",
    }
)
KNOWN_RETIRED_PROFILES = frozenset(
    {
        "unified_phase1",
        "server_350m",
        "full_10b",
    }
)
UNKNOWN_PHASES = frozenset({"unknown_phase", "phase_after_phase1"})
UNKNOWN_PROFILES = frozenset({"unknown_profile", "ling_phase1_preview"})
LING_TEACHER_MODEL_REVISION = "94219734724fb6be94c2d5574333b499cf8cb632"
LING_RUNTIME_COMMIT = "92c1041123ddd8b40ae6faf7eafabac71a4c0b34"
PHASE1_ELIGIBLE_TOKEN_BUDGET = 1_870_000_000
LING_PERIODIC_BASE_FIELDS = frozenset(
    {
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
)
LING_PERIODIC_EVAL_FIELDS = LING_PERIODIC_BASE_FIELDS | frozenset(
    f"router_teacher_layer_{layer}_{metric}"
    for layer in LING_ROUTER_TEACHER_LAYERS
    for metric in ("mse", "cosine_similarity")
)


@dataclasses.dataclass(frozen=True)
class _Phase1CursorFixture:
    phase: str
    global_eligible_tokens: int
    phase_eligible_tokens: int
    structured_physical_row: int

    def validate(self) -> None:
        if self.phase != "phase1":
            raise ValueError(f"invalid Ling checkpoint phase: {self.phase!r}")
        if self.global_eligible_tokens < 0 or self.phase_eligible_tokens < 0:
            raise ValueError("checkpoint token counters must be nonnegative")
        if self.structured_physical_row < -1:
            raise ValueError("checkpoint physical-row cursor must be at least -1")


@contextmanager
def ling_cursor_constructor_boundary() -> Iterator[None]:
    import project01_student_checkpoint as checkpoint

    with mock.patch.object(
        checkpoint,
        "FIXED_PROFILES",
        checkpoint.FIXED_PROFILES | {LING_PROFILE_NAME},
    ), mock.patch.object(checkpoint, "TrainingCursor", _Phase1CursorFixture):
        yield


def _ling_scalar_mapping(mapping: Mapping[str, str]) -> dict[str, str]:
    return {
        **{
            tag: field
            for tag, field in mapping.items()
            if "router_teacher_layer_" not in field
        },
        **{
            f"loss/router_teacher_layer_{layer}_mse": (
                f"router_teacher_layer_{layer}_mse"
            )
            for layer in LING_ROUTER_TEACHER_LAYERS
        },
        **{
            f"alignment/router_teacher_layer_{layer}_cosine_similarity": (
                f"router_teacher_layer_{layer}_cosine_similarity"
            )
            for layer in LING_ROUTER_TEACHER_LAYERS
        },
    }


def _ling_periodic_scalar_mapping(mapping: Mapping[str, str]) -> dict[str, str]:
    return {
        **{
            tag: field
            for tag, field in mapping.items()
            if "router_teacher_layer_" not in field
        },
        **{
            f"eval/router_teacher_layer_{layer}_mse": (
                f"router_teacher_layer_{layer}_mse"
            )
            for layer in LING_ROUTER_TEACHER_LAYERS
        },
        **{
            f"eval/router_teacher_layer_{layer}_cosine_similarity": (
                f"router_teacher_layer_{layer}_cosine_similarity"
            )
            for layer in LING_ROUTER_TEACHER_LAYERS
        },
    }


def validate_ling_periodic_metrics(
    metrics: Mapping[str, object],
) -> dict[str, object]:
    row = dict(metrics)
    unknown = set(row) - set(LING_PERIODIC_EVAL_FIELDS)
    if unknown:
        raise ValueError(f"periodic metrics contain unknown fields: {sorted(unknown)}")
    missing = set(LING_PERIODIC_EVAL_FIELDS) - set(row)
    if missing:
        raise ValueError("periodic metrics must use the exact Ling 12-router schema")
    if row["schema_version"] != 7 or row["objective"] != HIDDEN_OBJECTIVE:
        raise ValueError("periodic metrics have invalid Ling metadata")
    for field in ("global_eligible_tokens", "prompt_count"):
        if type(row[field]) is not int or row[field] <= 0:
            raise TypeError(f"periodic metric {field} must be a positive integer")
    for field, value in row.items():
        if field in {
            "schema_version",
            "objective",
            "global_eligible_tokens",
            "prompt_count",
        }:
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f"periodic metric {field} must be numeric")
        if not math.isfinite(float(value)):
            raise FloatingPointError(f"periodic metric {field} is non-finite")
    return row


@contextmanager
def ling_metric_schema_boundary() -> Iterator[None]:
    import project01_student_checkpoint as checkpoint

    with mock.patch.object(
        checkpoint,
        "TENSORBOARD_SCALARS",
        _ling_scalar_mapping(checkpoint.TENSORBOARD_SCALARS),
    ), mock.patch.object(
        checkpoint,
        "PERIODIC_TENSORBOARD_SCALARS",
        _ling_periodic_scalar_mapping(checkpoint.PERIODIC_TENSORBOARD_SCALARS),
    ), mock.patch.object(
        checkpoint,
        "PERIODIC_EVAL_FIELDS",
        LING_PERIODIC_EVAL_FIELDS,
    ), mock.patch.object(
        checkpoint,
        "validate_periodic_eval_metrics",
        validate_ling_periodic_metrics,
    ):
        yield


def phase1_cursor(
    *,
    global_eligible_tokens: int,
    phase_eligible_tokens: int,
    structured_physical_row: int,
) -> TrainingCursor:
    return cast(
        TrainingCursor,
        _Phase1CursorFixture(
            phase="phase1",
            global_eligible_tokens=global_eligible_tokens,
            phase_eligible_tokens=phase_eligible_tokens,
            structured_physical_row=structured_physical_row,
        ),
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
            for layer in LING_ROUTER_TEACHER_LAYERS
        },
        **{
            f"router_teacher_layer_{layer}_cosine_similarity": 1.0 - layer / 100
            for layer in LING_ROUTER_TEACHER_LAYERS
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
        cursor=phase1_cursor(
            global_eligible_tokens=12,
            phase_eligible_tokens=12,
            structured_physical_row=7,
        ),
        profile_name=LING_PROFILE_NAME,
        provenance={
            "config_sha256": "a" * 64,
            "teacher_model_revision": LING_TEACHER_MODEL_REVISION,
            "runtime_commit": LING_RUNTIME_COMMIT,
        },
        software_versions={"torch": torch.__version__},
    )


def production_cursor_phases() -> frozenset[str]:
    module_path = Path(student_checkpoint.__file__)
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    cursor_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "TrainingCursor"
    )
    validator = next(
        node
        for node in cursor_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "validate"
    )
    phase_comparators = [
        comparator
        for node in ast.walk(validator)
        if isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Attribute)
        and isinstance(node.left.value, ast.Name)
        and node.left.value.id == "self"
        and node.left.attr == "phase"
        and len(node.ops) == 1
        and isinstance(node.ops[0], (ast.Eq, ast.NotEq, ast.In, ast.NotIn))
        for comparator in node.comparators
        if isinstance(comparator, (ast.Constant, ast.Set, ast.Tuple, ast.List))
    ]
    if len(phase_comparators) != 1:
        raise AssertionError(
            "production TrainingCursor.validate must expose one explicit phase contract, "
            f"found {len(phase_comparators)}"
        )
    comparator = phase_comparators[0]
    elements = (
        comparator.elts
        if isinstance(comparator, (ast.Set, ast.Tuple, ast.List))
        else [comparator]
    )
    values = {
        element.value
        for element in elements
        if isinstance(element, ast.Constant) and isinstance(element.value, str)
    }
    if len(values) != len(elements):
        raise AssertionError("production cursor phases must be explicit string literals")
    return frozenset(values)


def production_cursor_for_phase(phase: str) -> TrainingCursor:
    values: dict[str, object] = {
        "phase": phase,
        "global_eligible_tokens": 12,
        "phase_eligible_tokens": 12,
        "structured_physical_row": 7,
    }
    for field in dataclasses.fields(TrainingCursor):
        if field.name not in values:
            values[field.name] = -1
    return TrainingCursor(**values)


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_schema_is_strict_ling_phase1_generation(self) -> None:
        self.assertEqual(CHECKPOINT_SCHEMA_VERSION, LING_SCHEMA_VERSION)
        self.assertEqual(
            tuple(field.name for field in dataclasses.fields(TrainingCursor)),
            (
                "phase",
                "global_eligible_tokens",
                "phase_eligible_tokens",
                "structured_physical_row",
            ),
        )

    def test_production_phase1_cursor_is_valid(self) -> None:
        try:
            cursor = TrainingCursor(
                phase="phase1",
                global_eligible_tokens=12,
                phase_eligible_tokens=12,
                structured_physical_row=7,
            )
        except TypeError as error:
            self.fail(
                "production TrainingCursor cannot construct the exact Ling Phase 1 "
                f"cursor schema: {error}"
            )
        try:
            cursor.validate()
        except ValueError as error:
            self.fail(f"production TrainingCursor rejected phase1: {error}")

    def test_production_ling_phase1_profile_is_valid(self) -> None:
        state = fixture_state()
        try:
            state.validate()
        except ValueError as error:
            self.fail(f"production checkpoint rejected ling_phase1: {error}")

    def test_production_checkpoint_accepts_only_phase1(self) -> None:
        rejected_phases = KNOWN_RETIRED_PHASES | UNKNOWN_PHASES
        for phase in sorted(rejected_phases):
            with self.subTest(rejected_phase=phase):
                cursor = production_cursor_for_phase(phase)
                with self.assertRaisesRegex(ValueError, "phase"):
                    cursor.validate()

        exposed_phases = production_cursor_phases()
        self.assertEqual(
            exposed_phases,
            frozenset({"phase1"}),
            "production TrainingCursor must expose phase1 as its only allowed phase",
        )

    def test_production_checkpoint_accepts_only_ling_phase1_profile(self) -> None:
        rejected_profiles = KNOWN_RETIRED_PROFILES | UNKNOWN_PROFILES
        for profile in sorted(rejected_profiles):
            with self.subTest(rejected_profile=profile):
                rejected_state = CheckpointState(
                    **{
                        **fixture_state().__dict__,
                        "profile_name": profile,
                    }
                )
                with self.assertRaisesRegex(ValueError, "profile"):
                    rejected_state.validate()

        exposed_profiles = frozenset(student_checkpoint.FIXED_PROFILES)
        self.assertEqual(
            exposed_profiles,
            frozenset({LING_PROFILE_NAME}),
            "production checkpoint must expose ling_phase1 as its only profile",
        )

    def test_checkpoint_provenance_requires_exact_ling_revisions(self) -> None:
        state = fixture_state()
        required = {
            "config_sha256",
            "teacher_model_revision",
            "runtime_commit",
        }
        self.assertEqual(set(state.provenance), required)
        invalid_provenance = {
            "missing_teacher_model_revision": {
                key: value
                for key, value in state.provenance.items()
                if key != "teacher_model_revision"
            },
            "missing_runtime_commit": {
                key: value
                for key, value in state.provenance.items()
                if key != "runtime_commit"
            },
            "unknown_provenance_field": {
                **state.provenance,
                "retired_provenance": "b" * 64,
            },
        }
        for case, provenance in invalid_provenance.items():
            with self.subTest(case=case):
                invalid = CheckpointState(
                    **{
                        **state.__dict__,
                        "provenance": provenance,
                    }
                )
                with ling_cursor_constructor_boundary():
                    with self.assertRaisesRegex(ValueError, "provenance"):
                        invalid.validate()

    def test_checkpoint_payload_has_exact_phase1_keys(self) -> None:
        expected_keys = {
            "schema_version",
            "model_state",
            "optimizer_state",
            "scheduler_state",
            "cursor",
            "profile_name",
            "provenance",
            "software_versions",
            "pending_gradient_positions",
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "phase1.pt"
            with ling_cursor_constructor_boundary():
                save_checkpoint_atomic(path, fixture_state())
            payload = torch.load(path, map_location="cpu", weights_only=False)

        self.assertIsInstance(payload, dict)
        self.assertEqual(set(payload), expected_keys)
        self.assertEqual(
            set(payload["cursor"]),
            {
                "phase",
                "global_eligible_tokens",
                "phase_eligible_tokens",
                "structured_physical_row",
            },
        )

    def test_short_rolling_checkpoint_atomically_replaces_older_progress(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ROLLING_CHECKPOINT_NAME
            first = fixture_state()
            second = CheckpointState(
                **{
                    **first.__dict__,
                    "scheduler_state": {
                        **first.scheduler_state,
                        "global_eligible_tokens": 20,
                        "optimizer_steps": 2,
                        "elapsed_seconds": 7.0,
                    },
                    "cursor": phase1_cursor(
                        global_eligible_tokens=20,
                        phase_eligible_tokens=20,
                        structured_physical_row=11,
                    ),
                }
            )
            failures: list[str] = []
            for state in (first, second):
                try:
                    save_short_rolling_checkpoint_atomic(path, state)
                except ValueError as error:
                    failures.append(str(error))
            if failures:
                self.fail(
                    "Phase 1 rolling checkpoint API rejected explicit phase1 states: "
                    f"{failures!r}"
                )
            with ling_cursor_constructor_boundary():
                loaded = load_checkpoint_strict(path, second.provenance)

        self.assertEqual(loaded.cursor.global_eligible_tokens, 20)
        self.assertEqual(loaded.scheduler_state["optimizer_steps"], 2)

    def test_short_rolling_checkpoint_rejects_complete_phase1_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ROLLING_CHECKPOINT_NAME
            state = fixture_state()
            complete_budget = CheckpointState(
                **{
                    **state.__dict__,
                    "scheduler_state": {
                        **state.scheduler_state,
                        "global_eligible_tokens": PHASE1_ELIGIBLE_TOKEN_BUDGET,
                    },
                    "cursor": phase1_cursor(
                        global_eligible_tokens=PHASE1_ELIGIBLE_TOKEN_BUDGET,
                        phase_eligible_tokens=PHASE1_ELIGIBLE_TOKEN_BUDGET,
                        structured_physical_row=7,
                    ),
                }
            )
            with self.assertRaisesRegex(ValueError, "complete|budget"):
                save_short_rolling_checkpoint_atomic(path, complete_budget)

    def test_scheduler_state_requires_resume_complete_fields(self) -> None:
        state = fixture_state()
        invalid = CheckpointState(
            **{
                **state.__dict__,
                "scheduler_state": {"global_eligible_tokens": 12},
            }
        )
        with ling_cursor_constructor_boundary():
            with self.assertRaisesRegex(ValueError, "scheduler_state"):
                invalid.validate()

    def test_round_trip_preserves_bf16_adam_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "step.pt"
            state = fixture_state()
            with ling_cursor_constructor_boundary():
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
                save_checkpoint_atomic(path, mock.sentinel.unvalidated_state)

    def _assert_provenance_field_mismatch_is_fatal(self, field: str) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "step.pt"
            state = fixture_state()
            with ling_cursor_constructor_boundary():
                save_checkpoint_atomic(path, state)
                expected = dict(state.provenance)
                expected[field] = "c" * 64
                with self.assertRaisesRegex(RuntimeError, "provenance"):
                    load_checkpoint_strict(path, expected)

    def test_teacher_model_revision_mismatch_is_fatal(self) -> None:
        self._assert_provenance_field_mismatch_is_fatal("teacher_model_revision")

    def test_runtime_commit_mismatch_is_fatal(self) -> None:
        self._assert_provenance_field_mismatch_is_fatal("runtime_commit")

    def test_pending_gradients_are_fatal(self) -> None:
        state = fixture_state()
        state = CheckpointState(
            **{**state.__dict__, "pending_gradient_positions": 1}
        )
        with ling_cursor_constructor_boundary():
            with self.assertRaisesRegex(ValueError, "pending gradient"):
                state.validate()


class UpdateAndMetricsTests(unittest.TestCase):
    def test_checkpoint_metric_schema_uses_twelve_router_targets(self) -> None:
        self.assertEqual(
            ROUTER_TEACHER_LAYERS,
            LING_ROUTER_TEACHER_LAYERS,
            "Ling metrics require exactly twelve router targets through teacher layer 24",
        )

    def test_changed_fraction_requires_bf16(self) -> None:
        before = torch.tensor([1, 2, 3], dtype=torch.bfloat16)
        after = torch.tensor([1, 4, 3], dtype=torch.bfloat16)
        self.assertAlmostEqual(changed_fraction(before, after), 1 / 3)
        with self.assertRaises(TypeError):
            changed_fraction(before.float(), after.float())

    def test_metric_writer_rejects_unknown_and_nonfinite_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics.jsonl"
            with JsonlMetricWriter(path) as writer:
                writer.write(
                    {
                        "step": 1,
                        "phase": "phase1",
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
            "phase": "phase1",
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
                for layer in LING_ROUTER_TEACHER_LAYERS
            },
            **{
                f"alignment/router_teacher_layer_{layer}_cosine_similarity": 1.0 - layer / 100
                for layer in LING_ROUTER_TEACHER_LAYERS
            },
        }
        with tempfile.TemporaryDirectory() as temporary, ling_metric_schema_boundary():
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
            "schema_version": LING_SCHEMA_VERSION,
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
                for layer in LING_ROUTER_TEACHER_LAYERS
            },
            *{
                f"eval/router_teacher_layer_{layer}_cosine_similarity"
                for layer in LING_ROUTER_TEACHER_LAYERS
            },
        }
        with tempfile.TemporaryDirectory() as temporary, ling_metric_schema_boundary():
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
            "phase": "phase1",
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
            "schema_version": LING_SCHEMA_VERSION,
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
        with tempfile.TemporaryDirectory() as temporary, ling_metric_schema_boundary():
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
