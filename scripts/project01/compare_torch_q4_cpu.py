#!/usr/bin/env python3
"""Compare Project01 Q4 CPU inference against the existing fp16 CPU baseline."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

from gate_common import (
    DEFAULT_CACHE_LENGTH,
    DEFAULT_COMPARISON_PROMPT,
    DEFAULT_Q4_GGUF,
    DEFAULT_Q4_DERIVED_FP16_CHECKPOINT,
    DEFAULT_SETTINGS,
    DEFAULT_TOKENIZER,
    DEFAULT_TOP_K,
    DEFAULT_TORCH_Q4_COMPARE,
    render_gguf_chat_prompt,
)
from torch_gemma4_fp16 import (
    DEFAULT_TORCH_CPU_THREADS,
    SentencePieceGemma4Tokenizer,
    TorchGemma4ForCausalLM,
    configure_torch_cpu_threads,
    load_torch_npy_tree_checkpoint,
    topk_payload,
)
from torch_gemma4_q4 import TorchGemma4Q4ForCausalLM, load_torch_q4_gguf_checkpoint


DEFAULT_CACHE_GENERATE_TOKENS = 100
DEFAULT_PROMPT_TOKEN_CAP = 0


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


def compare_logits(fp16_logits: torch.Tensor, q4_logits: torch.Tensor) -> dict[str, Any]:
    fp16 = fp16_logits.detach().to(torch.float32).cpu()
    q4 = q4_logits.detach().to(torch.float32).cpu()
    diff = q4 - fp16
    fp16_top1 = int(torch.argmax(fp16, dim=-1).item())
    q4_top1 = int(torch.argmax(q4, dim=-1).item())
    return {
        "max_abs": float(torch.max(torch.abs(diff)).item()),
        "mean_abs": float(torch.mean(torch.abs(diff)).item()),
        "rmse": float(torch.sqrt(torch.mean(diff * diff)).item()),
        "fp16_argmax_token_id": fp16_top1,
        "q4_argmax_token_id": q4_top1,
        "argmax_match": fp16_top1 == q4_top1,
    }


def topk_overlap(fp16_topk: dict[str, Any], q4_topk: dict[str, Any]) -> dict[str, Any]:
    fp16_ids = set(int(token_id) for token_id in fp16_topk["top_token_ids"])
    q4_ids = set(int(token_id) for token_id in q4_topk["top_token_ids"])
    return {
        "count": len(fp16_ids & q4_ids),
        "fp16_only": sorted(fp16_ids - q4_ids),
        "q4_only": sorted(q4_ids - fp16_ids),
    }


def generated_token_comparison(fp16_tokens: list[int], q4_tokens: list[int]) -> dict[str, Any]:
    paired = list(zip(fp16_tokens, q4_tokens))
    matching_prefix = 0
    for fp16_token, q4_token in paired:
        if fp16_token != q4_token:
            break
        matching_prefix += 1
    first_mismatch_index = None
    if matching_prefix < min(len(fp16_tokens), len(q4_tokens)):
        first_mismatch_index = matching_prefix
    return {
        "lengths_match": len(fp16_tokens) == len(q4_tokens),
        "matching_prefix_length": matching_prefix,
        "first_mismatch_index": first_mismatch_index,
        "position_match_count": sum(1 for fp16_token, q4_token in paired if fp16_token == q4_token),
        "compared_length": len(paired),
    }


def progress_printer(label: str):
    def _progress(generated_count: int, last_token_id: int, generated_token_ids: list[int]) -> None:
        print(
            f"[q4-compare] {label} generated {generated_count:03d} token(s), "
            f"last_token_id={last_token_id}",
            file=sys.stderr,
            flush=True,
        )

    return _progress


def main() -> None:
    settings = dict(DEFAULT_SETTINGS)
    threads = configure_torch_cpu_threads(DEFAULT_TORCH_CPU_THREADS)
    cache_generate_tokens = _env_int("PROJECT01_Q4_COMPARE_CACHE_GENERATE_TOKENS", DEFAULT_CACHE_GENERATE_TOKENS)
    prompt_token_cap = _env_int("PROJECT01_Q4_COMPARE_PROMPT_TOKEN_CAP", DEFAULT_PROMPT_TOKEN_CAP)
    fp16_checkpoint = _env_path("PROJECT01_FP16_BASELINE_CHECKPOINT", DEFAULT_Q4_DERIVED_FP16_CHECKPOINT)

    if not fp16_checkpoint.exists():
        raise FileNotFoundError(f"fp16 checkpoint not found: {fp16_checkpoint}")
    if not DEFAULT_Q4_GGUF.exists():
        raise FileNotFoundError(f"Q4 GGUF not found: {DEFAULT_Q4_GGUF}")

    print("[q4-compare] loading tokenizer", file=sys.stderr, flush=True)
    tokenizer = SentencePieceGemma4Tokenizer(DEFAULT_TOKENIZER)
    prompt_text = render_gguf_chat_prompt(
        DEFAULT_COMPARISON_PROMPT,
        system_prompt=str(settings["system_prompt"]),
    )
    full_token_ids = tokenizer.encode(prompt_text, add_bos=True)
    if prompt_token_cap > 0:
        token_ids = full_token_ids[:prompt_token_cap]
    else:
        token_ids = full_token_ids
    tokens = torch.tensor([token_ids], dtype=torch.long)

    print("[q4-compare] loading fp16 baseline with torch.compile", file=sys.stderr, flush=True)
    started = time.perf_counter()
    fp16_params = load_torch_npy_tree_checkpoint(fp16_checkpoint, mmap_mode="r")
    fp16_model = TorchGemma4ForCausalLM(fp16_params, compile_model=True)
    fp16_load_ms = int((time.perf_counter() - started) * 1000)

    print("[q4-compare] loading Q4 GGUF mapping", file=sys.stderr, flush=True)
    started = time.perf_counter()
    q4_params = load_torch_q4_gguf_checkpoint(
        DEFAULT_Q4_GGUF,
        mapping_checkpoint=fp16_checkpoint,
    )
    q4_model = TorchGemma4Q4ForCausalLM(q4_params)
    q4_load_ms = int((time.perf_counter() - started) * 1000)

    with torch.inference_mode():
        print(
            f"[q4-compare] fp16 logits forward, prompt_tokens={len(token_ids)}",
            file=sys.stderr,
            flush=True,
        )
        started = time.perf_counter()
        fp16_logits = fp16_model.logits_for_tokens(tokens, return_last_only=True)
        fp16_forward_ms = int((time.perf_counter() - started) * 1000)

        print(
            f"[q4-compare] Q4 W4A32 logits forward, prompt_tokens={len(token_ids)}",
            file=sys.stderr,
            flush=True,
        )
        started = time.perf_counter()
        q4_logits = q4_model.logits_for_tokens(tokens, return_last_only=True)
        q4_forward_ms = int((time.perf_counter() - started) * 1000)

    fp16_topk = topk_payload(fp16_logits, k=DEFAULT_TOP_K)
    q4_topk = topk_payload(q4_logits, k=DEFAULT_TOP_K)
    fp16_next = int(fp16_topk["top_token_ids"][0])
    q4_next = int(q4_topk["top_token_ids"][0])

    cache_generation: dict[str, Any] | None = None
    if cache_generate_tokens > 0:
        print(
            f"[q4-compare] fp16 greedy generate, max_new_tokens={cache_generate_tokens}",
            file=sys.stderr,
            flush=True,
        )
        started = time.perf_counter()
        fp16_generated = fp16_model.generate(
            token_ids,
            max_new_tokens=cache_generate_tokens,
            cache_length=DEFAULT_CACHE_LENGTH,
            progress_callback=progress_printer("fp16"),
        )
        fp16_generate_ms = int((time.perf_counter() - started) * 1000)

        print(
            f"[q4-compare] Q4 W4A32 greedy generate, max_new_tokens={cache_generate_tokens}",
            file=sys.stderr,
            flush=True,
        )
        started = time.perf_counter()
        q4_generated = q4_model.generate(
            token_ids,
            max_new_tokens=cache_generate_tokens,
            cache_length=DEFAULT_CACHE_LENGTH,
            progress_callback=progress_printer("Q4"),
        )
        q4_generate_ms = int((time.perf_counter() - started) * 1000)
        cache_generation = {
            "max_new_tokens": cache_generate_tokens,
            "fp16_generated_token_ids": [int(token_id) for token_id in fp16_generated],
            "q4_generated_token_ids": [int(token_id) for token_id in q4_generated],
            "match": [int(token_id) for token_id in fp16_generated]
            == [int(token_id) for token_id in q4_generated],
            "comparison": generated_token_comparison(
                [int(token_id) for token_id in fp16_generated],
                [int(token_id) for token_id in q4_generated],
            ),
            "fp16_latency_ms": fp16_generate_ms,
            "q4_latency_ms": q4_generate_ms,
        }

    result = {
        "prompt": DEFAULT_COMPARISON_PROMPT,
        "prompt_text": prompt_text,
        "full_prompt_token_count": len(full_token_ids),
        "prompt_token_count": len(token_ids),
        "prompt_token_cap": prompt_token_cap,
        "prompt_token_ids": [int(token_id) for token_id in token_ids],
        "runtime": {
            "baseline": "torch-cpu-fp16-npy-tree",
            "candidate": "torch-cpu-q4-gguf-w4a32",
            "torch_num_threads": threads,
            "fp16_torch_compile": True,
            "q4_torch_compile": False,
        },
        "sources": {
            "fp16_checkpoint": str(fp16_checkpoint),
            "q4_gguf": str(DEFAULT_Q4_GGUF),
            "q4_mapping_manifest": str(fp16_checkpoint / "manifest.json"),
        },
        "latency_ms": {
            "fp16_load": fp16_load_ms,
            "q4_load": q4_load_ms,
            "fp16_forward": fp16_forward_ms,
            "q4_forward": q4_forward_ms,
        },
        "logits": compare_logits(fp16_logits, q4_logits),
        "top_k": {
            "k": DEFAULT_TOP_K,
            "fp16": fp16_topk,
            "q4": q4_topk,
            "overlap": topk_overlap(fp16_topk, q4_topk),
        },
        "greedy_next_token": {
            "method": "argmax of last-position logits",
            "fp16_token_id": fp16_next,
            "q4_token_id": q4_next,
            "match": fp16_next == q4_next,
            "fp16_text": tokenizer.decode([fp16_next]),
            "q4_text": tokenizer.decode([q4_next]),
        },
        "cache_generation": cache_generation,
    }

    DEFAULT_TORCH_Q4_COMPARE.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_TORCH_Q4_COMPARE.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
