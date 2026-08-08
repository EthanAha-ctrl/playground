#!/usr/bin/env python3
"""Fixed 100-prompt Project 01 student evaluation and summary plot."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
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

from llama_cpp_gemma4_teacher import LlamaCppGemma4Teacher
from preflight_project01_teacher_reasoning_prompts import (
    encode_template_text,
    load_special_student_ids,
)
from project01_reasoning_prompt_capacity import render_reasoning_prompt
from project01_reasoning_trajectories import audit_trajectory
from project01_student_checkpoint import load_checkpoint_strict
from project01_student_config import load_student_config
from project01_student_data import LogicalSequence, pack_student_batch
from project01_student_loss import project01_distillation_loss
from project01_student_model import build_student
from project01_teacher_logits import (
    load_selected_teacher_embedding,
    load_tokenizer_mappings,
)
from torch_gemma4_fp16 import DEFAULT_TOKENIZER
from train_project01_student import (
    PHYSICAL_BATCH_TOKENS,
    collect_teacher_targets,
    load_teacher_pca_bases,
)


FIXED_PROMPTS = Path("prompts/gemma4_26b_a4b_100.jsonl")
STUDENT_GENERATION_LIMIT = 4_096
REQUIRED_METRIC_FIELDS = frozenset(
    {
        "step",
        "phase",
        "global_eligible_tokens",
        "total_loss",
        "output_kd",
        "teacher_entropy",
        "student_entropy",
        "learning_rate",
        "gradient_norm",
        "top1_agreement",
        "tokens_per_second",
        "gpu_memory_reserved_mib",
    }
)
RAW_MSE_OBJECTIVE = "raw_projected_hidden_mse_v1"
CHANNEL_CE_BASELINE_OBJECTIVE = "hidden_channel_ce_v1"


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
        "output_kd",
        "teacher_entropy",
        "student_entropy",
        "top_k_overlap",
        "terminated",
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
        if record["objective"] != RAW_MSE_OBJECTIVE:
            raise ValueError(
                f"evaluation record {record_index} objective must be {RAW_MSE_OBJECTIVE!r}"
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
        generation_records.append(
            {
                "prompt_id": record["prompt_id"],
                "terminated": bool(record["terminated"]),
                "generated_token_ids": list(record["generated_token_ids"]),
                "generated_text": str(record["generated_text"]),
                "markers": list(record["markers"]),
            }
        )
    return {
        "schema_version": 1,
        "objective": RAW_MSE_OBJECTIVE,
        "prompt_count": len(records),
        "layer_hidden_mse": {
            layer: _finite_mean(values, f"layer {layer} hidden MSE")
            for layer, values in layer_values.items()
        },
        "mean_hidden_mse": _finite_mean(
            [value for values in layer_values.values() for value in values],
            "mean hidden MSE",
        ),
        "output_kd": _finite_mean([float(record["output_kd"]) for record in records], "output KD"),
        "teacher_entropy": _finite_mean(
            [float(record["teacher_entropy"]) for record in records],
            "teacher entropy",
        ),
        "student_entropy": _finite_mean(
            [float(record["student_entropy"]) for record in records],
            "student entropy",
        ),
        "top_k_overlap": _finite_mean(
            [float(record["top_k_overlap"]) for record in records],
            "top-k overlap",
        ),
        "termination_rate": sum(bool(record["terminated"]) for record in records) / len(records),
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
    objectives = []
    for index, row in enumerate(rows):
        if row.get("objective") == RAW_MSE_OBJECTIVE and "hidden_mse" in row:
            objectives.append(RAW_MSE_OBJECTIVE)
        elif "objective" not in row and "hidden_ce" in row:
            objectives.append(CHANNEL_CE_BASELINE_OBJECTIVE)
        else:
            raise RuntimeError(f"metrics row {index} has an invalid hidden objective schema")
    if len(set(objectives)) != 1:
        raise RuntimeError(f"mixed metric objectives are forbidden: {sorted(set(objectives))}")
    return rows


def render_summary_png(
    metrics_path: Path,
    evaluation_report: Mapping[str, Any],
    output_path: Path,
) -> None:
    rows = _read_metrics(metrics_path)
    objective = (
        RAW_MSE_OBJECTIVE if rows[0].get("objective") == RAW_MSE_OBJECTIVE
        else CHANNEL_CE_BASELINE_OBJECTIVE
    )
    hidden_field = "hidden_mse" if objective == RAW_MSE_OBJECTIVE else "hidden_ce"
    if evaluation_report.get("objective") != RAW_MSE_OBJECTIVE:
        raise ValueError("evaluation report must declare the raw projected-hidden MSE objective")
    if objective != RAW_MSE_OBJECTIVE:
        raise RuntimeError("channel-CE baseline metrics require their frozen baseline evaluator")
    tokens = np.asarray([row["global_eligible_tokens"] for row in rows], dtype=np.float64)
    phase_boundary = next(
        (
            tokens[index]
            for index, row in enumerate(rows)
            if row["phase"] in {"short_reasoning", "long_reasoning", "reasoning"}
        ),
        None,
    )
    fig, axes = plt.subplots(3, 3, figsize=(18, 13), constrained_layout=True)
    panels = (
        ("Losses", ("total_loss", hidden_field, "output_kd")),
        ("Learning rate", ("learning_rate",)),
        ("Gradient norm", ("gradient_norm",)),
        ("Top-1 agreement", ("top1_agreement",)),
        ("Throughput", ("tokens_per_second",)),
        ("Reserved VRAM MiB", ("gpu_memory_reserved_mib",)),
    )
    for axis, (title, fields) in zip(axes.flat[:6], panels):
        for field in fields:
            axis.plot(tokens, [row[field] for row in rows], label=field)
        if phase_boundary is not None:
            axis.axvline(phase_boundary, color="black", linestyle="--", linewidth=1)
        axis.set_title(title)
        axis.set_xlabel("eligible tokens")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    entropy_axis = axes.flat[6]
    entropy_axis.plot(tokens, [row["teacher_entropy"] for row in rows], label="teacher_entropy")
    entropy_axis.plot(tokens, [row["student_entropy"] for row in rows], label="student_entropy")
    entropy_axis.set_title("Output entropy")
    entropy_axis.set_xlabel("eligible tokens")
    entropy_axis.grid(alpha=0.25)
    entropy_axis.legend(fontsize=8)

    evaluation_axis = axes.flat[7]
    evaluation_axis.bar(
        ["termination", "top-k overlap", "top-1 train"],
        [
            evaluation_report["termination_rate"],
            evaluation_report["top_k_overlap"],
            rows[-1]["top1_agreement"],
        ],
    )
    evaluation_axis.set_ylim(0, 1)
    evaluation_axis.set_title("Generation / output alignment")
    hidden_axis = axes.flat[8]
    layer_report = evaluation_report["layer_hidden_mse"]
    hidden_axis.bar(range(1, 16), [layer_report[str(layer)] for layer in range(1, 16)])
    hidden_axis.set_title("100-prompt raw hidden MSE by layer")
    hidden_axis.set_xlabel("student layer")
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite summary PNG: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _load_prompts(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if len(rows) != 100:
        raise RuntimeError(f"fixed evaluation requires exactly 100 prompts, got {len(rows)}")
    if [row.get("id") for row in rows] != list(range(1, 101)):
        raise RuntimeError("fixed evaluation prompt IDs must be exactly 1..100")
    if any(not isinstance(row.get("prompt"), str) or not row["prompt"] for row in rows):
        raise RuntimeError("fixed evaluation contains an empty prompt")
    return rows


@torch.inference_mode()
def _greedy_student_generation(
    student: torch.nn.Module,
    prompt_ids: Sequence[int],
    tokenizer: spm.SentencePieceProcessor,
) -> tuple[list[int], bool]:
    ids = [int(token_id) for token_id in prompt_ids]
    eog_ids = {
        int(tokenizer.eos_id()),
        *(
            int(token_id)
            for marker in ("<turn|>",)
            for token_id in tokenizer.encode(marker, out_type=int)
        ),
    }
    generated: list[int] = []
    for _ in range(STUDENT_GENERATION_LIMIT):
        sequence = LogicalSequence.from_student_ids(
            ids,
            np.arange(tokenizer.vocab_size(), dtype=np.int64),
            special_student_ids=frozenset(),
        )
        batch = pack_student_batch(
            [sequence],
            phase="reasoning",
            remaining_eligible_budget=len(ids),
        ).to("cuda:0")
        output = student(batch.student_ids, batch.attention_metadata, return_logits=False)
        logits = output.final_hidden[-1].float() @ student.embedding.weight.float().T
        logits = torch.tanh(logits / 30.0) * 30.0
        next_id = int(torch.argmax(logits).item())
        generated.append(next_id)
        ids.append(next_id)
        if next_id in eog_ids:
            return generated, True
        if len(ids) >= PHYSICAL_BATCH_TOKENS:
            return generated, False
    return generated, False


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
    student = build_student(config.architecture, device="cuda:0")
    student.load_state_dict(checkpoint.model_state, strict=True)
    student.eval()
    new_to_gemma, _ = load_tokenizer_mappings(config.paths.tokenizer_dir)
    student_tokenizer_path = config.paths.tokenizer_dir / "tokenizer.model"
    student_tokenizer = spm.SentencePieceProcessor(model_file=str(student_tokenizer_path))
    original = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER))
    special_ids = load_special_student_ids(student_tokenizer_path)
    pca_bases, _ = load_teacher_pca_bases(config.paths.teacher_pca, device="cuda:0")
    selected_embedding = load_selected_teacher_embedding(
        config.paths.teacher_gguf,
        new_to_gemma,
        device="cuda:0",
    )
    prompts = _load_prompts(FIXED_PROMPTS)
    records: list[dict[str, Any]] = []
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite evaluation directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    with LlamaCppGemma4Teacher(
        config.paths.teacher_gguf,
        n_ctx=PHYSICAL_BATCH_TOKENS,
        n_batch=4096,
        n_ubatch=512,
        n_seq_max=1,
    ) as teacher:
        for prompt in prompts:
            prompt_text = render_reasoning_prompt(
                ({"role": "user", "content": prompt["prompt"]},)
            )
            prompt_teacher_ids = encode_template_text(original, prompt_text)
            seed = int.from_bytes(
                hashlib.sha256(f"project01-eval:{prompt['id']}".encode()).digest()[:4],
                "big",
            )
            generated_teacher = teacher.generate_for_tokens(
                prompt_teacher_ids,
                max_new_tokens=PHYSICAL_BATCH_TOKENS - len(prompt_teacher_ids),
                top_k=64,
                top_p=0.95,
                temperature=1.0,
                seed=seed,
            )
            audit = audit_trajectory(
                prompt_text,
                generated_teacher.generated_token_ids,
                generated_teacher.stopped_on_eog,
                original,
                student_tokenizer,
                new_to_gemma,
                special_ids,
            )
            if not audit.materializable:
                raise RuntimeError(
                    f"evaluation prompt {prompt['id']} produced an invalid teacher trajectory: "
                    f"{audit.rejection_reasons}"
                )
            replay = LogicalSequence.from_student_ids(
                audit.student_ids,
                new_to_gemma,
                special_student_ids=special_ids,
            )
            replay_batch = pack_student_batch(
                [replay],
                phase="reasoning",
                remaining_eligible_budget=replay.eligible_count,
            ).to("cuda:0")
            targets = collect_teacher_targets(
                teacher,
                replay_batch,
                pca_bases,
                selected_embedding,
            )
            student_output = student(
                replay_batch.student_ids,
                replay_batch.attention_metadata,
                return_logits=True,
            )
            if student_output.logits is None:
                raise RuntimeError("evaluation student did not produce logits")
            losses = project01_distillation_loss(
                targets.projected_hidden,
                student_output.layer_hidden,
                targets.logits_8k,
                student_output.logits,
                replay_batch.valid_loss_mask,
            )
            teacher_top = targets.logits_8k.to_fp32().topk(5, dim=-1).indices
            student_top = student_output.logits.topk(5, dim=-1).indices
            top_overlap = float(
                (teacher_top[:, :, None] == student_top[:, None, :])
                .any(dim=-1)
                .float()
                .mean()
                .item()
            )
            prompt_student_ids = encode_template_text(student_tokenizer, prompt_text)
            generated_ids, terminated = _greedy_student_generation(
                student,
                prompt_student_ids,
                student_tokenizer,
            )
            pieces = [student_tokenizer.id_to_piece(token_id) for token_id in generated_ids]
            records.append(
                {
                    "prompt_id": prompt["id"],
                    "objective": config.hidden_objective,
                    "layer_hidden_mse": {
                        str(layer): float(value.detach().item())
                        for layer, value in enumerate(losses.hidden.per_layer, start=1)
                    },
                    "output_kd": float(losses.output.loss.detach().item()),
                    "teacher_entropy": float(losses.output.teacher_entropy.item()),
                    "student_entropy": float(losses.output.student_entropy.item()),
                    "top_k_overlap": top_overlap,
                    "terminated": terminated,
                    "generated_token_ids": generated_ids,
                    "generated_text": student_tokenizer.decode(generated_ids),
                    "markers": [
                        piece
                        for piece in pieces
                        if piece in {"<|think|>", "<|channel>", "<channel|>", "<|turn>", "<turn|>"}
                    ],
                    "non_finite_count": 0,
                }
            )
            del replay_batch, targets, student_output, losses
    report = build_evaluation_report(records)
    report.update(
        {
            "student_checkpoint": str(Path(checkpoint_path).resolve()),
            "teacher_runtime": "llama.cpp-cuda-q4",
            "prompt_file": str(FIXED_PROMPTS),
        }
    )
    records_path = output_dir / "generation_records.jsonl"
    with records_path.open("xb") as handle:
        encoded = "".join(
            json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n" for record in records
        ).encode()
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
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
