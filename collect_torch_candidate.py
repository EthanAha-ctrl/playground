#!/usr/bin/env python3
"""Collect PyTorch CPU fp16 candidate outputs for the Project 01 teacher gate."""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any

from gate_common import (
    DEFAULT_CACHE_LENGTH,
    DEFAULT_FP16_BASELINE_CHECKPOINT,
    DEFAULT_PROMPTS,
    DEFAULT_RESUME,
    DEFAULT_SETTINGS,
    DEFAULT_TOKENIZER,
    DEFAULT_TORCH_CANDIDATE,
    load_prompts,
    render_gguf_chat_prompt,
    read_jsonl,
    write_jsonl,
)
from torch_gemma4_fp16 import (
    DEFAULT_TORCH_CPU_THREADS,
    SentencePieceGemma4Tokenizer,
    TorchGemma4ForCausalLM,
    configure_torch_cpu_threads,
    load_torch_npy_tree_checkpoint,
)


def validate_greedy_settings(settings: dict[str, Any]) -> None:
    if settings["temperature"] != 0.0 or settings["top_p"] != 1.0:
        raise ValueError("PyTorch candidate collector is pinned to greedy decoding.")


def existing_rows(path: Path, *, resume: bool) -> list[dict[str, Any]]:
    if not resume or not path.exists():
        return []
    return [row for row in read_jsonl(path) if "generated_token_ids" in row]


def main() -> None:
    threads = configure_torch_cpu_threads(DEFAULT_TORCH_CPU_THREADS)

    settings = dict(DEFAULT_SETTINGS)
    validate_greedy_settings(settings)

    prompts = load_prompts(DEFAULT_PROMPTS)

    rows = existing_rows(DEFAULT_TORCH_CANDIDATE, resume=DEFAULT_RESUME)
    completed_ids = {row["id"] for row in rows}
    prompts = [record for record in prompts if record["id"] not in completed_ids]

    if not DEFAULT_FP16_BASELINE_CHECKPOINT.exists():
        raise FileNotFoundError(f"checkpoint not found: {DEFAULT_FP16_BASELINE_CHECKPOINT}")

    print(f"[torch-candidate] loading tokenizer {DEFAULT_TOKENIZER}", flush=True)
    tokenizer = SentencePieceGemma4Tokenizer(DEFAULT_TOKENIZER)
    print(f"[torch-candidate] loading checkpoint {DEFAULT_FP16_BASELINE_CHECKPOINT}", flush=True)
    params = load_torch_npy_tree_checkpoint(DEFAULT_FP16_BASELINE_CHECKPOINT, mmap_mode="r")
    model = TorchGemma4ForCausalLM(params)

    source = {
        "checkpoint": str(DEFAULT_FP16_BASELINE_CHECKPOINT),
        "weight_source": "LM Studio GGUF converted to fp16 baseline npy-tree",
        "prompt_template": "GGUF Gemma 4 chat template, text-only user turn, reasoning/thought channel opened",
        "numeric_policy": "fp16 weights; fp32 RMSNorm and fp32 QK logits/softmax in PyTorch Gemma4 modules",
        "torch_compile": "embed, all transformer blocks, and final logits compiled with torch.compile",
        "torch_num_threads": threads,
    }

    total = len(rows) + len(prompts)
    for record in prompts:
        prompt_text = render_gguf_chat_prompt(record["prompt"], system_prompt=settings["system_prompt"])
        token_ids = tokenizer.encode(prompt_text, add_bos=True)
        started = time.perf_counter()
        predicted_ids = model.generate(
            token_ids,
            max_new_tokens=settings["max_new_tokens"],
            cache_length=DEFAULT_CACHE_LENGTH,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        response = tokenizer.decode(predicted_ids)
        row = {
            "id": record["id"],
            "category": record.get("category", ""),
            "prompt": record["prompt"],
            "prompt_text": prompt_text,
            "model": "gemma4-26b-a4b-it-gguf-derived-torch-fp16",
            "runtime": "torch-cpu-fp16",
            "candidate_source": source,
            "settings": settings,
            "response": response,
            "finish_reason": "stop_or_length",
            "latency_ms": latency_ms,
            "prompt_token_count": len(token_ids),
            "prompt_token_ids": token_ids,
            "generated_token_count": len(predicted_ids),
            "generated_token_ids": [int(token_id) for token_id in predicted_ids],
            "finish_token_id": int(predicted_ids[-1]) if predicted_ids else None,
        }
        rows.append(row)
        write_jsonl(DEFAULT_TORCH_CANDIDATE, rows)
        print(
            f"[torch-candidate] {len(rows):03d}/{total:03d} id={record['id']} "
            f"{latency_ms}ms response={response[:80]!r}",
            flush=True,
        )

    print(f"Wrote {len(rows)} candidate rows to {DEFAULT_TORCH_CANDIDATE}")


if __name__ == "__main__":
    sys.exit(main())
