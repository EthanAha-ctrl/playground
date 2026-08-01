#!/usr/bin/env python3
"""Diagnose the first greedy-token mismatch between fp16 and Q4 CPU paths."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from gate_common import (
    DEFAULT_CACHE_LENGTH,
    DEFAULT_FP16_BASELINE_CHECKPOINT,
    DEFAULT_Q4_GGUF,
    DEFAULT_TOKENIZER,
    DEFAULT_TORCH_Q4_COMPARE,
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


DEFAULT_REPORT = Path("reports/gemma4_26b_a4b_torch_q4_first_mismatch_diag.json")


def tensor_stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    diff = a.detach().to(torch.float32).cpu() - b.detach().to(torch.float32).cpu()
    return {
        "max_abs": float(torch.max(torch.abs(diff)).item()),
        "mean_abs": float(torch.mean(torch.abs(diff)).item()),
        "rmse": float(torch.sqrt(torch.mean(diff * diff)).item()),
    }


def token_rank(logits: torch.Tensor, token_id: int) -> dict[str, Any]:
    values = logits.detach().to(torch.float32).reshape(-1).cpu()
    value = values[int(token_id)]
    return {
        "token_id": int(token_id),
        "logit": float(value.item()),
        "rank": int(torch.sum(values > value).item()) + 1,
    }


def top_margin(logits: torch.Tensor) -> dict[str, Any]:
    values, indices = torch.topk(logits.detach().to(torch.float32).reshape(-1).cpu(), 2)
    return {
        "top1_token_id": int(indices[0].item()),
        "top1_logit": float(values[0].item()),
        "top2_token_id": int(indices[1].item()),
        "top2_logit": float(values[1].item()),
        "top1_minus_top2": float((values[0] - values[1]).item()),
    }


def full_forward_logits(model: TorchGemma4ForCausalLM, tokens: list[int], label: str) -> tuple[torch.Tensor, int]:
    print(f"[first-mismatch] {label} full forward tokens={len(tokens)}", file=sys.stderr, flush=True)
    started = time.perf_counter()
    logits = model.logits_for_tokens(torch.tensor([tokens], dtype=torch.long), return_last_only=True)
    return logits, int((time.perf_counter() - started) * 1000)


def cache_decode_logits(
    model: TorchGemma4ForCausalLM,
    prompt_tokens: list[int],
    generated_prefix: list[int],
    label: str,
) -> tuple[torch.Tensor, int]:
    print(
        f"[first-mismatch] {label} cache decode prefix_len={len(generated_prefix)}",
        file=sys.stderr,
        flush=True,
    )
    started = time.perf_counter()
    cache = model.init_cache(batch_size=1, cache_length=DEFAULT_CACHE_LENGTH)
    _, cache = model.run_prefill_with_cache(torch.tensor([prompt_tokens], dtype=torch.long), cache)
    cache = model._set_cache_end_index(cache, len(prompt_tokens) - 1)

    last_token = prompt_tokens[-1]
    last_token_pos = len(prompt_tokens) - 1
    full_attention_mask = torch.ones((1, DEFAULT_CACHE_LENGTH), dtype=torch.bool)
    logits: torch.Tensor | None = None

    for token_to_feed_after_this_step in [*generated_prefix, None]:
        used_cache_length = int(next(iter(cache.values()))["end_index"][0].item())
        step_mask = torch.arange(DEFAULT_CACHE_LENGTH) < (used_cache_length + 1)
        attention_mask = (full_attention_mask & step_mask)[None, :, :]
        logits, cache = model.run_decode_one_token(
            torch.tensor([[last_token]], dtype=torch.long),
            torch.tensor([[last_token_pos]], dtype=torch.long),
            attention_mask,
            cache,
        )
        if token_to_feed_after_this_step is None:
            break
        last_token = int(token_to_feed_after_this_step)
        last_token_pos += 1

    if logits is None:
        raise AssertionError("cache decode did not produce logits")
    return logits, int((time.perf_counter() - started) * 1000)


def summarize_distribution(
    logits: torch.Tensor,
    *,
    fp16_token_id: int,
    q4_token_id: int,
    tokenizer: SentencePieceGemma4Tokenizer,
) -> dict[str, Any]:
    return {
        "top20": topk_payload(logits, k=20),
        "margin": top_margin(logits),
        "fp16_choice": token_rank(logits, fp16_token_id),
        "q4_choice": token_rank(logits, q4_token_id),
        "fp16_choice_text": tokenizer.decode([fp16_token_id]),
        "q4_choice_text": tokenizer.decode([q4_token_id]),
    }


def main() -> None:
    configure_torch_cpu_threads(DEFAULT_TORCH_CPU_THREADS)
    compare = json.loads(DEFAULT_TORCH_Q4_COMPARE.read_text(encoding="utf-8"))
    prompt_tokens = [int(token_id) for token_id in compare["prompt_token_ids"]]
    fp16_generated = [int(token_id) for token_id in compare["cache_generation"]["fp16_generated_token_ids"]]
    q4_generated = [int(token_id) for token_id in compare["cache_generation"]["q4_generated_token_ids"]]
    mismatch_index = int(compare["cache_generation"]["comparison"]["first_mismatch_index"])
    common_prefix = fp16_generated[:mismatch_index]
    fp16_choice = fp16_generated[mismatch_index]
    q4_choice = q4_generated[mismatch_index]
    context_tokens = prompt_tokens + common_prefix

    tokenizer = SentencePieceGemma4Tokenizer(DEFAULT_TOKENIZER)

    print("[first-mismatch] loading fp16 compiled baseline", file=sys.stderr, flush=True)
    fp16_params = load_torch_npy_tree_checkpoint(DEFAULT_FP16_BASELINE_CHECKPOINT, mmap_mode="r")
    fp16_model = TorchGemma4ForCausalLM(fp16_params, compile_model=True)

    print("[first-mismatch] loading Q4 W4A32 model", file=sys.stderr, flush=True)
    q4_params = load_torch_q4_gguf_checkpoint(
        DEFAULT_Q4_GGUF,
        mapping_checkpoint=DEFAULT_FP16_BASELINE_CHECKPOINT,
    )
    q4_model = TorchGemma4Q4ForCausalLM(q4_params)

    with torch.inference_mode():
        fp16_full, fp16_full_ms = full_forward_logits(fp16_model, context_tokens, "fp16")
        q4_full, q4_full_ms = full_forward_logits(q4_model, context_tokens, "Q4")
        fp16_cache, fp16_cache_ms = cache_decode_logits(fp16_model, prompt_tokens, common_prefix, "fp16")
        q4_cache, q4_cache_ms = cache_decode_logits(q4_model, prompt_tokens, common_prefix, "Q4")

    report = {
        "mismatch_index": mismatch_index,
        "context_token_count": len(context_tokens),
        "context_text": tokenizer.decode(context_tokens),
        "fp16_next_token_id": fp16_choice,
        "fp16_next_text": tokenizer.decode([fp16_choice]),
        "q4_next_token_id": q4_choice,
        "q4_next_text": tokenizer.decode([q4_choice]),
        "latency_ms": {
            "fp16_full_forward": fp16_full_ms,
            "q4_full_forward": q4_full_ms,
            "fp16_cache_decode_to_step": fp16_cache_ms,
            "q4_cache_decode_to_step": q4_cache_ms,
        },
        "full_forward": {
            "fp16": summarize_distribution(
                fp16_full,
                fp16_token_id=fp16_choice,
                q4_token_id=q4_choice,
                tokenizer=tokenizer,
            ),
            "q4": summarize_distribution(
                q4_full,
                fp16_token_id=fp16_choice,
                q4_token_id=q4_choice,
                tokenizer=tokenizer,
            ),
            "fp16_vs_q4_logits": tensor_stats(fp16_full, q4_full),
        },
        "cache_decode": {
            "fp16": summarize_distribution(
                fp16_cache,
                fp16_token_id=fp16_choice,
                q4_token_id=q4_choice,
                tokenizer=tokenizer,
            ),
            "q4": summarize_distribution(
                q4_cache,
                fp16_token_id=fp16_choice,
                q4_token_id=q4_choice,
                tokenizer=tokenizer,
            ),
            "fp16_vs_q4_logits": tensor_stats(fp16_cache, q4_cache),
        },
        "full_vs_cache_same_model": {
            "fp16": tensor_stats(fp16_full, fp16_cache),
            "q4": tensor_stats(q4_full, q4_cache),
        },
    }
    DEFAULT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
