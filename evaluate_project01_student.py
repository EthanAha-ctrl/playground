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
from torch.utils.tensorboard import SummaryWriter

from gguf_reader import GGUFReader
from llama_cpp_gemma4_teacher import LlamaCppGemma4Teacher
from project01_distillation_contract import (
    FINAL_OUTPUT_TEACHER_LAYER,
    HIDDEN_OBJECTIVE,
    ROUTER_TEACHER_LAYERS,
)
from project01_eval_logits import (
    full_vocab_distribution_metrics,
    select_fixed_prompts,
)
from project01_frozen_vocabulary import (
    load_frozen_teacher_embedding,
    load_frozen_teacher_final_norm,
)
from project01_student_checkpoint import load_checkpoint_strict
from project01_student_config import load_student_config
from project01_student_data import LogicalSequence, pack_student_batch
from project01_student_generation import (
    build_out_of_box_prompt_ids,
    decode_visible_tokens,
    greedy_student_generation,
    load_special_student_ids,
)
from project01_student_loss import direct_project01_alignment
from project01_student_model import build_student


FIXED_PROMPTS = Path("prompts/gemma4_26b_a4b_100.jsonl")
DIRECT_HIDDEN_OBJECTIVE = HIDDEN_OBJECTIVE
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
    | {
        f"router_teacher_layer_{layer}_mse"
        for layer in ROUTER_TEACHER_LAYERS
    }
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
        "router_layer_mse",
        "final_output_mse",
        "teacher_entropy",
        "student_entropy",
        "teacher_top1_id",
        "teacher_top1_piece",
        "student_top1_id",
        "student_top1_piece",
        "top1_agreement",
        "terminated",
        "stop_reason",
        "generated_token_ids",
        "generated_text",
        "markers",
        "non_finite_count",
    }
    layer_values = {str(layer): [] for layer in ROUTER_TEACHER_LAYERS}
    final_output_mse_values: list[float] = []
    generation_records: list[dict[str, Any]] = []
    teacher_entropies: list[float] = []
    student_entropies: list[float] = []
    agreements: list[bool] = []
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
        layers = record["router_layer_mse"]
        if not isinstance(layers, dict) or set(layers) != set(layer_values):
            raise ValueError(f"evaluation record {record_index} has an invalid layer map")
        for layer in layer_values:
            layer_values[layer].append(float(layers[layer]))
        final_output_mse = float(record["final_output_mse"])
        if not math.isfinite(final_output_mse):
            raise FloatingPointError(
                f"evaluation record {record_index} final-output MSE is non-finite"
            )
        final_output_mse_values.append(final_output_mse)
        if record["non_finite_count"] != 0:
            raise FloatingPointError(
                f"evaluation record {record_index} reports non-finite tensors"
            )
        teacher_entropy = float(record["teacher_entropy"])
        student_entropy = float(record["student_entropy"])
        if not math.isfinite(teacher_entropy) or not math.isfinite(student_entropy):
            raise FloatingPointError(
                f"evaluation record {record_index} contains non-finite entropy"
            )
        for field in ("teacher_top1_id", "student_top1_id"):
            if type(record[field]) is not int or record[field] < 0 or record[field] >= 262_144:
                raise ValueError(
                    f"evaluation record {record_index} has invalid {field}"
                )
        if type(record["top1_agreement"]) is not bool:
            raise TypeError(
                f"evaluation record {record_index} top1_agreement must be Boolean"
            )
        expected_agreement = record["teacher_top1_id"] == record["student_top1_id"]
        if record["top1_agreement"] != expected_agreement:
            raise ValueError(
                f"evaluation record {record_index} has inconsistent top-1 agreement"
            )
        teacher_entropies.append(teacher_entropy)
        student_entropies.append(student_entropy)
        agreements.append(record["top1_agreement"])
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
                "teacher_entropy": teacher_entropy,
                "student_entropy": student_entropy,
                "teacher_top1_id": record["teacher_top1_id"],
                "teacher_top1_piece": str(record["teacher_top1_piece"]),
                "student_top1_id": record["student_top1_id"],
                "student_top1_piece": str(record["student_top1_piece"]),
                "top1_agreement": record["top1_agreement"],
            }
        )
    return {
        "schema_version": 3,
        "objective": DIRECT_HIDDEN_OBJECTIVE,
        "prompt_count": len(records),
        "router_layer_mse": {
            layer: _finite_mean(values, f"teacher layer {layer} router MSE")
            for layer, values in layer_values.items()
        },
        "mean_hidden_mse": _finite_mean(
            [value for values in layer_values.values() for value in values],
            "mean hidden MSE",
        ),
        "mean_final_output_mse": _finite_mean(
            final_output_mse_values,
            "mean final-output MSE",
        ),
        "termination_rate": sum(bool(record["terminated"]) for record in records)
        / len(records),
        "mean_teacher_entropy": _finite_mean(
            teacher_entropies,
            "mean teacher entropy",
        ),
        "mean_student_entropy": _finite_mean(
            student_entropies,
            "mean student entropy",
        ),
        "top1_agreement_rate": sum(agreements) / len(agreements),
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


def write_evaluation_tensorboard(
    log_dir: Path,
    report: Mapping[str, Any],
    *,
    global_eligible_tokens: int,
) -> None:
    if type(global_eligible_tokens) is not int or global_eligible_tokens < 0:
        raise ValueError("evaluation TensorBoard token step must be a nonnegative integer")
    fields = {
        "eval/teacher_entropy": report.get("mean_teacher_entropy"),
        "eval/student_entropy": report.get("mean_student_entropy"),
        "eval/top1_agreement": report.get("top1_agreement_rate"),
    }
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        for value in fields.values()
    ):
        raise FloatingPointError("evaluation TensorBoard metrics are missing or non-finite")
    with SummaryWriter(log_dir=str(Path(log_dir)), max_queue=1) as writer:
        for tag, value in fields.items():
            writer.add_scalar(tag, float(value), global_eligible_tokens)
        writer.flush()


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
    fig, axes = plt.subplots(2, 4, figsize=(20, 9), constrained_layout=True)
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
    layer_report = evaluation_report["router_layer_mse"]
    axes.flat[5].bar(
        range(len(ROUTER_TEACHER_LAYERS)),
        [layer_report[str(layer)] for layer in ROUTER_TEACHER_LAYERS],
    )
    axes.flat[5].set_xticks(
        range(len(ROUTER_TEACHER_LAYERS)),
        [str(layer) for layer in ROUTER_TEACHER_LAYERS],
        rotation=45,
    )
    axes.flat[5].set_title("Prompt router-input MSE")
    axes.flat[5].set_xlabel("teacher layer")
    axes.flat[6].bar(
        ("teacher", "student"),
        (
            evaluation_report["mean_teacher_entropy"],
            evaluation_report["mean_student_entropy"],
        ),
    )
    axes.flat[6].set_title("Final-position entropy")
    axes.flat[7].bar(("top-1 agreement",), (evaluation_report["top1_agreement_rate"],))
    axes.flat[7].set_ylim(0.0, 1.0)
    axes.flat[7].set_title("Teacher/student top-1")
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


@torch.inference_mode()
def run_evaluation(
    config_path: Path,
    checkpoint_path: Path,
    metrics_path: Path,
    output_dir: Path,
    prompt_ids: Sequence[int] | None = None,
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
    frozen_final_norm_weight = load_frozen_teacher_final_norm(
        config.paths.teacher_gguf, config.architecture, device="cuda:0"
    )
    student = build_student(
        config.architecture,
        frozen_embedding=frozen,
        frozen_final_norm_weight=frozen_final_norm_weight,
        device="cuda:0",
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
        prompts = select_fixed_prompts(_load_prompts(FIXED_PROMPTS), prompt_ids)
        for prompt in prompts:
            prompt_token_ids = build_out_of_box_prompt_ids(
                tokenizer,
                prompt["prompt"],
                chat_template_source=chat_template,
            )
            sequence = LogicalSequence.from_identity_ids(prompt_token_ids)
            batch = pack_student_batch(
                [sequence],
                phase="structured",
                remaining_eligible_budget=len(prompt_token_ids),
            ).to("cuda:0")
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
            output = student(batch.student_ids, batch.attention_metadata, return_logits=False)
            losses = direct_project01_alignment(
                teacher_router_inputs,
                output.router_inputs,
                teacher_buffers.hidden_states[FINAL_OUTPUT_TEACHER_LAYER].squeeze(0),
                output.final_output,
                batch.valid_loss_mask,
            )
            teacher_distribution = full_vocab_distribution_metrics(
                teacher_buffers.final_hidden.squeeze(0)[-1],
                frozen,
            )
            student_distribution = full_vocab_distribution_metrics(
                output.final_hidden[-1].float(),
                frozen,
            )
            generation = greedy_student_generation(student, prompt_token_ids, tokenizer)
            pieces = [tokenizer.id_to_piece(token_id) for token_id in generation.generated_ids]
            records.append(
                {
                    "prompt_id": prompt["id"],
                    "objective": config.hidden_objective,
                    "router_layer_mse": {
                        str(layer): float(value.detach().item())
                        for layer, value in zip(
                            ROUTER_TEACHER_LAYERS,
                            losses.per_router_mse,
                        )
                    },
                    "final_output_mse": float(losses.final_mse.detach().item()),
                    "teacher_entropy": teacher_distribution.entropy,
                    "student_entropy": student_distribution.entropy,
                    "teacher_top1_id": teacher_distribution.top1_id,
                    "teacher_top1_piece": tokenizer.id_to_piece(
                        teacher_distribution.top1_id
                    ),
                    "student_top1_id": student_distribution.top1_id,
                    "student_top1_piece": tokenizer.id_to_piece(
                        student_distribution.top1_id
                    ),
                    "top1_agreement": (
                        teacher_distribution.top1_id == student_distribution.top1_id
                    ),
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
            del (
                generation,
                student_distribution,
                teacher_distribution,
                losses,
                output,
                teacher_router_inputs,
                teacher_buffers,
                batch,
                sequence,
            )
    report = build_evaluation_report(records)
    write_report_atomic(output_dir / "report.json", report)
    render_summary_png(metrics_path, report, output_dir / "summary.png")
    write_evaluation_tensorboard(
        output_dir / "tensorboard",
        report,
        global_eligible_tokens=checkpoint.cursor.global_eligible_tokens,
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-id", type=int, action="append")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    report = run_evaluation(
        args.profile,
        args.checkpoint,
        args.metrics,
        args.output_dir,
        prompt_ids=args.prompt_id,
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
