#!/usr/bin/env python3
"""Strict periodic prefill evaluation for Project01 Phase-1 training."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import sentencepiece as spm
import torch

from project01_eval_logits import full_vocab_distribution_metrics, select_fixed_prompts
from project01_distillation_contract import (
    FINAL_OUTPUT_TEACHER_LAYER,
    HIDDEN_OBJECTIVE,
    ROUTER_TEACHER_LAYERS,
)
from project01_student_data import LogicalSequence, pack_student_batch
from project01_student_generation import build_out_of_box_prompt_ids
from project01_student_loss import direct_project01_alignment


PERIODIC_PROMPT_IDS = tuple(range(1, 11))
FIXED_PROMPTS_PATH = Path("prompts/gemma4_26b_a4b_100.jsonl")
PERIODIC_EVAL_OBJECTIVE = HIDDEN_OBJECTIVE
_PERIODIC_BASE_FIELDS = frozenset(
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
_PERIODIC_LAYER_FIELDS = frozenset(
    {
        f"router_teacher_layer_{layer}_mse"
        for layer in ROUTER_TEACHER_LAYERS
    }
    | {
        f"router_teacher_layer_{layer}_cosine_similarity"
        for layer in ROUTER_TEACHER_LAYERS
    }
)
PERIODIC_EVAL_FIELDS = _PERIODIC_BASE_FIELDS | _PERIODIC_LAYER_FIELDS


def periodic_milestone_due(
    global_tokens: int,
    last_tokens: int,
    interval_tokens: int,
) -> bool:
    """Return whether progress crossed a global-zero-anchored interval boundary."""

    values = (global_tokens, last_tokens, interval_tokens)
    if any(type(value) is not int for value in values):
        raise TypeError("periodic milestone counters must be integers")
    if global_tokens < 0 or last_tokens < 0:
        raise ValueError("periodic milestone counters must be nonnegative")
    if global_tokens < last_tokens:
        raise ValueError("periodic milestone progress must be monotonic")
    if interval_tokens <= 0:
        raise ValueError("periodic milestone interval must be positive")
    return global_tokens // interval_tokens > last_tokens // interval_tokens


def validate_periodic_eval_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(metrics, Mapping):
        raise TypeError("periodic evaluation metrics must be a mapping")
    row = dict(metrics)
    missing = PERIODIC_EVAL_FIELDS - set(row)
    unknown = set(row) - PERIODIC_EVAL_FIELDS
    if missing:
        raise ValueError(f"periodic evaluation metrics miss fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"periodic evaluation metrics contain unknown fields: {sorted(unknown)}")
    if row["schema_version"] != 1:
        raise ValueError("periodic evaluation schema_version must be 1")
    if row["objective"] != PERIODIC_EVAL_OBJECTIVE:
        raise ValueError(
            f"periodic evaluation objective must be {PERIODIC_EVAL_OBJECTIVE!r}"
        )
    for field in ("global_eligible_tokens", "prompt_count"):
        value = row[field]
        if type(value) is not int or value <= 0:
            raise TypeError(f"periodic evaluation {field} must be a positive integer")
    for field in PERIODIC_EVAL_FIELDS - {
        "schema_version",
        "objective",
        "global_eligible_tokens",
        "prompt_count",
    }:
        value = row[field]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f"periodic evaluation {field} must be numeric")
        if not math.isfinite(float(value)):
            raise FloatingPointError(f"periodic evaluation {field} is non-finite")
    if not 0.0 <= float(row["top1_agreement"]) <= 1.0:
        raise ValueError("periodic evaluation top1_agreement must be in [0, 1]")
    if not -1.0 <= float(row["hidden_cosine_similarity"]) <= 1.0:
        raise ValueError(
            "periodic evaluation hidden_cosine_similarity must be in [-1, 1]"
        )
    for field in (
        "hidden_cosine_similarity",
        "router_cosine_similarity",
        "final_output_cosine_similarity",
        *(f"router_teacher_layer_{layer}_cosine_similarity" for layer in ROUTER_TEACHER_LAYERS),
    ):
        if not -1.0 <= float(row[field]) <= 1.0:
            raise ValueError(f"periodic evaluation {field} must be in [-1, 1]")
    return row


def _read_periodic_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    previous = 0
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"periodic evaluation history line {index + 1} is malformed JSON"
            ) from error
        try:
            row = validate_periodic_eval_metrics(decoded)
        except (TypeError, ValueError, FloatingPointError) as error:
            raise RuntimeError(
                f"periodic evaluation history line {index + 1} is malformed: {error}"
            ) from error
        step = row["global_eligible_tokens"]
        if step <= previous:
            raise RuntimeError(
                "periodic evaluation history global tokens must be strictly increasing"
            )
        previous = step
        rows.append(row)
    return rows


def reconcile_periodic_eval_metrics(
    path: Path,
    checkpoint_global_tokens: int,
) -> int:
    """Atomically trim evaluation rows newer than the selected resume checkpoint."""

    path = Path(path)
    if type(checkpoint_global_tokens) is not int or checkpoint_global_tokens < 0:
        raise ValueError("periodic evaluation checkpoint tokens must be nonnegative integer")
    if not path.exists():
        return 0
    if not path.is_file():
        raise FileNotFoundError(f"periodic evaluation history is not a file: {path}")
    rows = _read_periodic_rows(path)
    kept = [row for row in rows if row["global_eligible_tokens"] <= checkpoint_global_tokens]
    if len(kept) != len(rows):
        temporary = path.with_suffix(path.suffix + ".tmp")
        if temporary.exists():
            raise FileExistsError(
                f"stale periodic evaluation history temporary exists: {temporary}"
            )
        with temporary.open("x", encoding="utf-8") as handle:
            for row in kept:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    return int(kept[-1]["global_eligible_tokens"]) if kept else 0


class PeriodicEvalJsonlWriter:
    """Append-only, fsynced writer for one aggregate row per evaluation milestone."""

    def __init__(self, path: Path, *, resume: bool) -> None:
        self.path = Path(path)
        if type(resume) is not bool:
            raise TypeError("periodic evaluation resume flag must be Boolean")
        if not resume and self.path.exists():
            raise FileExistsError(
                f"periodic evaluation history already exists: {self.path}"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existing = _read_periodic_rows(self.path) if self.path.exists() else []
        self._last_tokens = (
            int(existing[-1]["global_eligible_tokens"]) if existing else 0
        )
        self._handle = self.path.open("a", encoding="utf-8")
        self._closed = False

    @property
    def last_global_tokens(self) -> int:
        return self._last_tokens

    def write(self, metrics: Mapping[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("periodic evaluation writer is closed")
        row = validate_periodic_eval_metrics(metrics)
        step = int(row["global_eligible_tokens"])
        if step <= self._last_tokens:
            raise ValueError(
                "periodic evaluation global tokens must be strictly increasing"
            )
        self._handle.write(json.dumps(row, sort_keys=True) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._last_tokens = step

    def close(self) -> None:
        if not self._closed:
            self._handle.flush()
            self._handle.close()
            self._closed = True

    def __enter__(self) -> "PeriodicEvalJsonlWriter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def publish_periodic_training_evaluation(
    *,
    save_checkpoint: Callable[[], None] | None,
    evaluation_allowed_after_checkpoint: Callable[[], bool] | None = None,
    evaluate: Callable[[], dict[str, Any]],
    write_tensorboard: Callable[[Mapping[str, Any]], None],
    write_history: Callable[[Mapping[str, Any]], None],
) -> dict[str, Any] | None:
    """Publish one milestone with checkpoint safety and a durable completion marker."""

    for label, callback in (
        ("evaluate", evaluate),
        ("write_tensorboard", write_tensorboard),
        ("write_history", write_history),
    ):
        if not callable(callback):
            raise TypeError(f"periodic evaluation {label} callback must be callable")
    if save_checkpoint is not None and not callable(save_checkpoint):
        raise TypeError("periodic evaluation checkpoint callback must be callable")
    if evaluation_allowed_after_checkpoint is not None and not callable(
        evaluation_allowed_after_checkpoint
    ):
        raise TypeError(
            "periodic evaluation post-checkpoint permission must be callable"
        )
    if save_checkpoint is not None:
        save_checkpoint()
    if evaluation_allowed_after_checkpoint is not None:
        allowed = evaluation_allowed_after_checkpoint()
        if type(allowed) is not bool:
            raise TypeError(
                "periodic evaluation post-checkpoint permission must return Boolean"
            )
        if not allowed:
            return None
    report = evaluate()
    validate_periodic_eval_metrics(report)
    write_tensorboard(report)
    write_history(report)
    return report


def _finite_mean(values: Sequence[float], label: str) -> float:
    if not values or any(not math.isfinite(float(value)) for value in values):
        raise FloatingPointError(f"periodic evaluation {label} is empty or non-finite")
    return float(sum(float(value) for value in values) / len(values))


def build_periodic_eval_report(
    prompt_records: Sequence[Mapping[str, Any]],
    global_eligible_tokens: int,
    *,
    expected_prompt_ids: Sequence[int] = PERIODIC_PROMPT_IDS,
) -> dict[str, Any]:
    if type(global_eligible_tokens) is not int or global_eligible_tokens <= 0:
        raise ValueError("periodic evaluation global tokens must be a positive integer")
    expected_ids = tuple(expected_prompt_ids)
    if not expected_ids or any(type(prompt_id) is not int for prompt_id in expected_ids):
        raise TypeError("periodic evaluation expected prompt IDs must be nonempty integers")
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("periodic evaluation expected prompt IDs contain a duplicate")
    records = [dict(record) for record in prompt_records]
    actual_ids = [record.get("prompt_id") for record in records]
    if actual_ids != list(expected_ids):
        raise ValueError(
            f"periodic evaluation prompt IDs must be exactly {list(expected_ids)}, "
            f"got {actual_ids}"
        )
    required = {
        "prompt_id",
        "objective",
        "teacher_entropy",
        "student_entropy",
        "teacher_top1_id",
        "student_top1_id",
        "top1_agreement",
        "hidden_mse",
        "hidden_cosine_similarity",
        "router_mse",
        "router_cosine_similarity",
        "final_output_mse",
        "final_output_cosine_similarity",
        "router_layer_mse",
        "router_layer_cosine_similarity",
    }
    scalar_values: dict[str, list[float]] = {
        "teacher_entropy": [],
        "student_entropy": [],
        "hidden_mse": [],
        "hidden_cosine_similarity": [],
        "router_mse": [],
        "router_cosine_similarity": [],
        "final_output_mse": [],
        "final_output_cosine_similarity": [],
    }
    layer_mse: dict[str, list[float]] = {
        str(layer): [] for layer in ROUTER_TEACHER_LAYERS
    }
    layer_cosine: dict[str, list[float]] = {
        str(layer): [] for layer in ROUTER_TEACHER_LAYERS
    }
    agreements: list[bool] = []
    for index, record in enumerate(records):
        missing = required - set(record)
        unknown = set(record) - required
        if missing:
            raise ValueError(
                f"periodic evaluation record {index} misses fields: {sorted(missing)}"
            )
        if unknown:
            raise ValueError(
                f"periodic evaluation record {index} has unknown fields: {sorted(unknown)}"
            )
        if record["objective"] != PERIODIC_EVAL_OBJECTIVE:
            raise ValueError(f"periodic evaluation record {index} has wrong objective")
        for field in ("teacher_top1_id", "student_top1_id"):
            if type(record[field]) is not int or record[field] < 0:
                raise ValueError(f"periodic evaluation record {index} has invalid {field}")
        if type(record["top1_agreement"]) is not bool:
            raise TypeError(
                f"periodic evaluation record {index} agreement must be Boolean"
            )
        expected_agreement = record["teacher_top1_id"] == record["student_top1_id"]
        if record["top1_agreement"] != expected_agreement:
            raise ValueError(
                f"periodic evaluation record {index} has inconsistent agreement"
            )
        agreements.append(record["top1_agreement"])
        for field in scalar_values:
            value = record[field]
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(
                    f"periodic evaluation record {index} {field} must be numeric"
                )
            if not math.isfinite(float(value)):
                raise FloatingPointError(
                    f"periodic evaluation record {index} {field} is non-finite"
                )
            scalar_values[field].append(float(value))
        for field, destination in (
            ("router_layer_mse", layer_mse),
            ("router_layer_cosine_similarity", layer_cosine),
        ):
            values = record[field]
            if not isinstance(values, Mapping) or set(values) != set(destination):
                raise ValueError(
                    f"periodic evaluation record {index} has invalid {field} layers"
                )
            for layer, value in values.items():
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise TypeError(
                        f"periodic evaluation record {index} {field}[{layer}] must be numeric"
                    )
                if not math.isfinite(float(value)):
                    raise FloatingPointError(
                        f"periodic evaluation record {index} {field}[{layer}] is non-finite"
                    )
                destination[layer].append(float(value))
    report: dict[str, Any] = {
        "schema_version": 1,
        "objective": PERIODIC_EVAL_OBJECTIVE,
        "global_eligible_tokens": global_eligible_tokens,
        "prompt_count": len(records),
        "teacher_entropy": _finite_mean(
            scalar_values["teacher_entropy"], "teacher entropy"
        ),
        "student_entropy": _finite_mean(
            scalar_values["student_entropy"], "student entropy"
        ),
        "top1_agreement": float(sum(agreements) / len(agreements)),
        "hidden_mse": _finite_mean(scalar_values["hidden_mse"], "hidden MSE"),
        "hidden_cosine_similarity": _finite_mean(
            scalar_values["hidden_cosine_similarity"], "hidden cosine similarity"
        ),
        "router_mse": _finite_mean(scalar_values["router_mse"], "router MSE"),
        "router_cosine_similarity": _finite_mean(
            scalar_values["router_cosine_similarity"], "router cosine similarity"
        ),
        "final_output_mse": _finite_mean(
            scalar_values["final_output_mse"], "final-output MSE"
        ),
        "final_output_cosine_similarity": _finite_mean(
            scalar_values["final_output_cosine_similarity"],
            "final-output cosine similarity",
        ),
    }
    report.update(
        {
            f"router_teacher_layer_{layer}_mse": _finite_mean(
                layer_mse[str(layer)], f"teacher layer {layer} router MSE"
            )
            for layer in ROUTER_TEACHER_LAYERS
        }
    )
    report.update(
        {
            f"router_teacher_layer_{layer}_cosine_similarity": _finite_mean(
                layer_cosine[str(layer)],
                f"teacher layer {layer} router cosine similarity",
            )
            for layer in ROUTER_TEACHER_LAYERS
        }
    )
    return validate_periodic_eval_metrics(report)


def _load_fixed_prompts(path: Path = FIXED_PROMPTS_PATH) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"fixed periodic evaluation prompts are missing: {path}")
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"fixed prompt line {index + 1} is malformed JSON") from error
        if not isinstance(row, dict):
            raise RuntimeError(f"fixed prompt line {index + 1} must be an object")
        rows.append(row)
    if len(rows) != 100 or [row.get("id") for row in rows] != list(range(1, 101)):
        raise RuntimeError("fixed periodic evaluation prompt IDs must be exactly 1..100")
    if any(not isinstance(row.get("prompt"), str) or not row["prompt"] for row in rows):
        raise RuntimeError("fixed periodic evaluation contains an empty prompt")
    return rows


@torch.inference_mode()
def run_periodic_training_evaluation(
    teacher: Any,
    student: torch.nn.Module,
    tokenizer: spm.SentencePieceProcessor,
    chat_template_source: str,
    frozen_embedding: torch.Tensor,
    global_eligible_tokens: int,
    *,
    prompt_ids: Sequence[int] = PERIODIC_PROMPT_IDS,
) -> dict[str, Any]:
    """Run fixed, prefill-only evaluation using the models resident in training."""

    selected_ids = tuple(prompt_ids)
    prompts = select_fixed_prompts(_load_fixed_prompts(), selected_ids)
    if not isinstance(frozen_embedding, torch.Tensor) or frozen_embedding.ndim != 2:
        raise TypeError("periodic evaluation frozen embedding must be a matrix")
    if frozen_embedding.device.type != "cuda":
        raise RuntimeError("periodic evaluation frozen embedding must reside on CUDA")
    was_training = student.training
    student.eval()
    records: list[dict[str, Any]] = []
    try:
        for prompt in prompts:
            prompt_token_ids = build_out_of_box_prompt_ids(
                tokenizer,
                prompt["prompt"],
                chat_template_source=chat_template_source,
            )
            sequence = LogicalSequence.from_identity_ids(prompt_token_ids)
            batch = pack_student_batch(
                [sequence],
                phase="structured",
                remaining_eligible_budget=len(prompt_token_ids),
            ).to(frozen_embedding.device)
            teacher_buffers = teacher.distillation_buffers_for_tokens(
                prompt_token_ids,
                hidden_layer_numbers=(FINAL_OUTPUT_TEACHER_LAYER,),
                router_input_layer_numbers=ROUTER_TEACHER_LAYERS,
                return_final_hidden_states=True,
            )
            teacher_router_inputs = {
                layer: teacher_buffers.router_inputs[layer].squeeze(0)
                for layer in ROUTER_TEACHER_LAYERS
            }
            output = student(
                batch.student_ids,
                batch.attention_metadata,
                return_logits=False,
            )
            if output.logits is not None:
                raise RuntimeError("periodic evaluation unexpectedly materialized logits")
            losses = direct_project01_alignment(
                teacher_router_inputs,
                output.router_inputs,
                teacher_buffers.hidden_states[FINAL_OUTPUT_TEACHER_LAYER].squeeze(0),
                output.final_output,
                batch.valid_loss_mask,
            )
            teacher_distribution = full_vocab_distribution_metrics(
                teacher_buffers.final_hidden.squeeze(0)[-1].float(),
                frozen_embedding,
            )
            student_distribution = full_vocab_distribution_metrics(
                output.final_hidden[-1].float(),
                frozen_embedding,
            )
            records.append(
                {
                    "prompt_id": prompt["id"],
                    "objective": PERIODIC_EVAL_OBJECTIVE,
                    "teacher_entropy": teacher_distribution.entropy,
                    "student_entropy": student_distribution.entropy,
                    "teacher_top1_id": teacher_distribution.top1_id,
                    "student_top1_id": student_distribution.top1_id,
                    "top1_agreement": (
                        teacher_distribution.top1_id == student_distribution.top1_id
                    ),
                    "hidden_mse": float(losses.mse.detach().item()),
                    "hidden_cosine_similarity": float(
                        1.0 - losses.cosine_loss.detach().item()
                    ),
                    "router_mse": float(losses.router_mse.detach().item()),
                    "router_cosine_similarity": float(
                        1.0 - losses.router_cosine_loss.detach().item()
                    ),
                    "final_output_mse": float(losses.final_mse.detach().item()),
                    "final_output_cosine_similarity": float(
                        1.0 - losses.final_cosine_loss.detach().item()
                    ),
                    "router_layer_mse": {
                        str(layer): float(value.detach().item())
                        for layer, value in zip(
                            ROUTER_TEACHER_LAYERS,
                            losses.per_router_mse,
                        )
                    },
                    "router_layer_cosine_similarity": {
                        str(layer): float(1.0 - value.detach().item())
                        for layer, value in zip(
                            ROUTER_TEACHER_LAYERS,
                            losses.per_router_cosine_loss,
                        )
                    },
                }
            )
            del (
                student_distribution,
                teacher_distribution,
                losses,
                output,
                teacher_router_inputs,
                teacher_buffers,
                batch,
                sequence,
            )
    finally:
        student.train(was_training)
    return build_periodic_eval_report(
        records,
        global_eligible_tokens,
        expected_prompt_ids=selected_ids,
    )
