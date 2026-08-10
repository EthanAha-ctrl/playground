#!/usr/bin/env python3
"""Direct-hidden Project01 evaluation and compact training summary."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sentencepiece as spm
import torch

from gguf_reader import GGUFReader
from llama_cpp_gemma4_teacher import LlamaCppGemma4Teacher
from preflight_project01_teacher_reasoning_prompts import load_special_student_ids
from project01_frozen_vocabulary import load_frozen_teacher_embedding
from project01_student_checkpoint import load_checkpoint_strict
from project01_student_config import load_student_config
from project01_student_data import LogicalSequence, pack_student_batch
from project01_student_generation import (
    build_out_of_box_prompt_ids,
    decode_visible_tokens,
    greedy_student_generation,
)
from project01_student_loss import direct_hidden_mse
from project01_student_model import build_student
from train_project01_student import collect_teacher_targets


FIXED_PROMPTS = Path("prompts/gemma4_26b_a4b_100.jsonl")
DIRECT_HIDDEN_OBJECTIVE = "full_gemma_direct_hidden_mse_v1"
REQUIRED_METRIC_FIELDS = frozenset(
    {
        "step",
        "phase",
        "objective",
        "global_eligible_tokens",
        "total_loss",
        "hidden_mse",
        "learning_rate",
        "gradient_norm",
        "tokens_per_second",
        "gpu_memory_reserved_mib",
    }
    | {f"hidden_layer_{layer}_mse" for layer in range(1, 16)}
)


def _finite_mean(values: Sequence[float], label: str) -> float:
    if not values or any(not math.isfinite(float(value)) for value in values):
        raise FloatingPointError(f"evaluation {label} is empty or non-finite")
    return float(sum(float(value) for value in values) / len(values))


def build_evaluation_report(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("evaluation records must not be empty")
    required = {
        "prompt_id",
        "objective",
        "layer_hidden_mse",
        "terminated",
        "stop_reason",
        "generated_token_ids",
        "generated_text",
        "markers",
        "non_finite_count",
    }
    layer_values = {str(layer): [] for layer in range(1, 16)}
    generation_records: list[dict[str, Any]] = []
    for record_index, raw_record in enumerate(records):
        record = dict(raw_record)
        missing = required - set(record)
        if missing:
            raise ValueError(f"evaluation record {record_index} misses {sorted(missing)}")
        if record["objective"] != DIRECT_HIDDEN_OBJECTIVE:
            raise ValueError(
                f"evaluation record {record_index} objective must be "
                f"{DIRECT_HIDDEN_OBJECTIVE!r}"
            )
        layers = record["layer_hidden_mse"]
        if not isinstance(layers, dict) or set(layers) != set(layer_values):
            raise ValueError(f"evaluation record {record_index} has an invalid layer map")
        for layer in layer_values:
            layer_values[layer].append(float(layers[layer]))
        if record["non_finite_count"] != 0:
            raise FloatingPointError(
                f"evaluation record {record_index} reports non-finite tensors"
            )
        if record["stop_reason"] not in {"eog", "context_exhausted"}:
            raise ValueError(
                f"evaluation record {record_index} has invalid generation stop reason"
            )
        if bool(record["terminated"]) != (record["stop_reason"] == "eog"):
            raise ValueError(
                f"evaluation record {record_index} has inconsistent termination fields"
            )
        generation_records.append(
            {
                "prompt_id": record["prompt_id"],
                "terminated": bool(record["terminated"]),
                "stop_reason": record["stop_reason"],
                "generated_token_ids": list(record["generated_token_ids"]),
                "generated_text": str(record["generated_text"]),
                "markers": list(record["markers"]),
            }
        )
    return {
        "schema_version": 2,
        "objective": DIRECT_HIDDEN_OBJECTIVE,
        "prompt_count": len(records),
        "layer_hidden_mse": {
            layer: _finite_mean(values, f"layer {layer} hidden MSE")
            for layer, values in layer_values.items()
        },
        "mean_hidden_mse": _finite_mean(
            [value for values in layer_values.values() for value in values],
            "mean hidden MSE",
        ),
        "termination_rate": sum(bool(record["terminated"]) for record in records)
        / len(records),
        "non_finite_value_count": 0,
        "generation_records": generation_records,
    }


def write_report_atomic(path: Path, report: Mapping[str, Any]) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite evaluation report: {path}")
    if temporary.exists():
        raise FileExistsError(f"stale evaluation report temporary exists: {temporary}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(dict(report), indent=2, sort_keys=True) + "\n").encode()
    with temporary.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _read_metrics(path: Path) -> list[dict[str, Any]]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"training metrics are missing: {path}")
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise RuntimeError("training metrics file is empty")
    for index, row in enumerate(rows):
        missing = REQUIRED_METRIC_FIELDS - set(row)
        if missing:
            raise RuntimeError(f"metrics row {index} misses fixed fields: {sorted(missing)}")
        if row["objective"] != DIRECT_HIDDEN_OBJECTIVE:
            raise RuntimeError(
                f"mixed metric objectives are forbidden: row {index} has "
                f"{row['objective']!r}"
            )
    return rows


def render_summary_png(
    metrics_path: Path,
    evaluation_report: Mapping[str, Any],
    output_path: Path,
) -> None:
    rows = _read_metrics(metrics_path)
    if evaluation_report.get("objective") != DIRECT_HIDDEN_OBJECTIVE:
        raise ValueError("evaluation report must declare direct full-width hidden MSE")
    tokens = np.asarray([row["global_eligible_tokens"] for row in rows], dtype=np.float64)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    panels = (
        ("Direct hidden MSE", ("total_loss", "hidden_mse")),
        ("Learning rate", ("learning_rate",)),
        ("Gradient norm", ("gradient_norm",)),
        ("Throughput", ("tokens_per_second",)),
        ("Reserved VRAM MiB", ("gpu_memory_reserved_mib",)),
    )
    for axis, (title, fields) in zip(axes.flat[:5], panels):
        for field in fields:
            axis.plot(tokens, [row[field] for row in rows], label=field)
        axis.set_title(title)
        axis.set_xlabel("eligible tokens")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    layer_report = evaluation_report["layer_hidden_mse"]
    axes.flat[5].bar(range(1, 16), [layer_report[str(layer)] for layer in range(1, 16)])
    axes.flat[5].set_title("Prompt hidden MSE by layer")
    axes.flat[5].set_xlabel("student layer")
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite summary PNG: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _load_prompts(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if len(rows) != 100 or [row.get("id") for row in rows] != list(range(1, 101)):
        raise RuntimeError("fixed evaluation prompt IDs must be exactly 1..100")
    if any(not isinstance(row.get("prompt"), str) or not row["prompt"] for row in rows):
        raise RuntimeError("fixed evaluation contains an empty prompt")
    return rows


def run_evaluation(
    config_path: Path,
    checkpoint_path: Path,
    metrics_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    config = load_student_config(config_path)
    raw_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    provenance = raw_checkpoint.get("provenance") if isinstance(raw_checkpoint, dict) else None
    if not isinstance(provenance, dict):
        raise RuntimeError("student checkpoint lacks provenance")
    checkpoint = load_checkpoint_strict(checkpoint_path, provenance)
    tokenizer = spm.SentencePieceProcessor(model_file=str(config.paths.tokenizer_model))
    special_ids = load_special_student_ids(config.paths.tokenizer_model)
    chat_template = GGUFReader(config.paths.teacher_gguf, max_array_values=0).metadata.get(
        "tokenizer.chat_template"
    )
    if not isinstance(chat_template, str) or not chat_template:
        raise RuntimeError("teacher GGUF tokenizer.chat_template metadata is missing")
    frozen = load_frozen_teacher_embedding(
        config.paths.teacher_gguf, config.architecture, device="cuda:0"
    )
    student = build_student(
        config.architecture, frozen_embedding=frozen, device="cuda:0"
    )
    student.load_state_dict(checkpoint.model_state, strict=True)
    student.eval()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite evaluation directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    records: list[dict[str, Any]] = []
    with LlamaCppGemma4Teacher(
        config.paths.teacher_gguf,
        n_ctx=131_072,
        n_batch=4_096,
        n_ubatch=512,
        n_seq_max=1,
    ) as teacher:
        for prompt in _load_prompts(FIXED_PROMPTS):
            prompt_ids = build_out_of_box_prompt_ids(
                tokenizer,
                prompt["prompt"],
                chat_template_source=chat_template,
            )
            sequence = LogicalSequence.from_identity_ids(prompt_ids)
            batch = pack_student_batch(
                [sequence],
                phase="structured",
                remaining_eligible_budget=len(prompt_ids),
            ).to("cuda:0")
            targets = collect_teacher_targets(teacher, batch)
            output = student(batch.student_ids, batch.attention_metadata, return_logits=False)
            losses = direct_hidden_mse(targets.hidden, output.layer_hidden, batch.valid_loss_mask)
            generation = greedy_student_generation(student, prompt_ids, tokenizer)
            pieces = [tokenizer.id_to_piece(token_id) for token_id in generation.generated_ids]
            records.append(
                {
                    "prompt_id": prompt["id"],
                    "objective": config.hidden_objective,
                    "layer_hidden_mse": {
                        str(layer): float(value.detach().item())
                        for layer, value in enumerate(losses.per_layer, start=1)
                    },
                    "terminated": generation.stop_reason == "eog",
                    "stop_reason": generation.stop_reason,
                    "generated_token_ids": list(generation.generated_ids),
                    "generated_text": decode_visible_tokens(
                        tokenizer, generation.generated_ids, special_ids
                    ),
                    "markers": [
                        piece
                        for token_id, piece in zip(generation.generated_ids, pieces)
                        if token_id in special_ids
                    ],
                    "non_finite_count": 0,
                }
            )
    report = build_evaluation_report(records)
    write_report_atomic(output_dir / "report.json", report)
    render_summary_png(metrics_path, report, output_dir / "summary.png")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    report = run_evaluation(args.profile, args.checkpoint, args.metrics, args.output_dir)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
