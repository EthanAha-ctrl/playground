#!/usr/bin/env python3
"""Fixed llama.cpp CUDA teacher gate for Project01."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from gate_common import DEFAULT_CACHE_LENGTH, DEFAULT_Q4_GGUF, DEFAULT_TOKENIZER, DEFAULT_TORCH_Q4_COMPARE
from llama_cpp_gemma4_teacher import (
    DEFAULT_LLAMA_CPP_CUDA_BUILD,
    DEFAULT_LLAMA_CPP_DIR,
    DEFAULT_MODEL_PATH,
    LlamaCppBuildConfig,
    LlamaCppGemma4Teacher,
)
from torch_gemma4_fp16 import SentencePieceGemma4Tokenizer


GATE_MAX_NEW_TOKENS = 100
GATE_TOP_K = 20
GATE_PREFILL_BENCH_TOKENS = 2048
GATE_N_BATCH = 4096
GATE_N_UBATCH = 512
GATE_N_THREADS = 32
GATE_N_GPU_LAYERS = -1
EXPECTED_TOP20_OVERLAP = 18
PROMPT_TPS_MIN_RATIO = 0.85
DECODE_TPS_MIN_RATIO = 0.85

SPEED_BASELINE_PATH = Path("scripts/project01/gate_baselines/llama_cpp_cuda_teacher_speed_baseline.json")
REPORT_PATH = Path("reports/gemma4_26b_a4b_llama_cpp_cuda_teacher_gate.json")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def decode_token(tokenizer: SentencePieceGemma4Tokenizer, token_id: int) -> str:
    try:
        return tokenizer.decode([int(token_id)])
    except Exception:  # pragma: no cover - token text is diagnostic only
        return ""


def top_k_payload(
    tokenizer: SentencePieceGemma4Tokenizer,
    token_ids: list[int],
    logits: list[float],
) -> list[dict[str, Any]]:
    return [
        {
            "rank": rank,
            "token_id": int(token_id),
            "logit": float(logit),
            "token_text": decode_token(tokenizer, int(token_id)),
        }
        for rank, (token_id, logit) in enumerate(zip(token_ids, logits), start=1)
    ]


def repeat_tokens(token_ids: list[int], target_length: int) -> list[int]:
    if not token_ids:
        raise ValueError("token_ids must not be empty")
    repeated: list[int] = []
    while len(repeated) < target_length:
        repeated.extend(token_ids)
    return repeated[:target_length]


def load_cpu_w4a32_oracle() -> dict[str, Any]:
    if not DEFAULT_TORCH_Q4_COMPARE.exists():
        raise FileNotFoundError(f"CPU W4A32 oracle JSON not found: {DEFAULT_TORCH_Q4_COMPARE}")
    oracle = json.loads(DEFAULT_TORCH_Q4_COMPARE.read_text(encoding="utf-8"))
    if "prompt_token_ids" not in oracle:
        raise ValueError(f"{DEFAULT_TORCH_Q4_COMPARE}: missing prompt_token_ids")
    if "top_k" not in oracle or "q4" not in oracle["top_k"]:
        raise ValueError(f"{DEFAULT_TORCH_Q4_COMPARE}: missing top_k.q4")
    if "cache_generation" not in oracle or "q4_generated_token_ids" not in oracle["cache_generation"]:
        raise ValueError(f"{DEFAULT_TORCH_Q4_COMPARE}: missing cache_generation.q4_generated_token_ids")
    return oracle


def run_gate(cpu_oracle: dict[str, Any]) -> dict[str, Any]:
    if not DEFAULT_Q4_GGUF.exists():
        raise FileNotFoundError(f"Q4 GGUF not found: {DEFAULT_Q4_GGUF}")
    if DEFAULT_MODEL_PATH != DEFAULT_Q4_GGUF:
        raise RuntimeError(
            f"llama.cpp default model path drifted: {DEFAULT_MODEL_PATH} != {DEFAULT_Q4_GGUF}"
        )

    build_config = LlamaCppBuildConfig(
        llama_cpp_dir=DEFAULT_LLAMA_CPP_DIR,
        llama_cpp_build=DEFAULT_LLAMA_CPP_CUDA_BUILD,
    )
    if not build_config.has_cuda_backend:
        raise RuntimeError(f"llama.cpp CUDA build is missing libggml-cuda.so: {build_config.build_bin_dir}")

    tokenizer = SentencePieceGemma4Tokenizer(DEFAULT_TOKENIZER)
    prompt_token_ids = [int(token_id) for token_id in cpu_oracle["prompt_token_ids"]]
    prefill_benchmark_token_ids = repeat_tokens(prompt_token_ids, GATE_PREFILL_BENCH_TOKENS)
    n_ctx = max(
        DEFAULT_CACHE_LENGTH,
        len(prompt_token_ids) + GATE_MAX_NEW_TOKENS,
        len(prefill_benchmark_token_ids) + 1,
    )

    with LlamaCppGemma4Teacher(
        DEFAULT_Q4_GGUF,
        n_ctx=n_ctx,
        n_batch=GATE_N_BATCH,
        n_ubatch=GATE_N_UBATCH,
        n_threads=GATE_N_THREADS,
        n_threads_batch=GATE_N_THREADS,
        n_gpu_layers=GATE_N_GPU_LAYERS,
        build_config=build_config,
    ) as teacher:
        result = teacher.generation_gate_for_tokens(
            prompt_token_ids,
            max_new_tokens=GATE_MAX_NEW_TOKENS,
            top_k=GATE_TOP_K,
        )
        prefill_benchmark = teacher.generation_gate_for_tokens(
            prefill_benchmark_token_ids,
            max_new_tokens=1,
            top_k=1,
        )

    return {
        "schema_version": 1,
        "runtime": "llama.cpp-cuda-q4-teacher",
        "model_path": str(DEFAULT_Q4_GGUF),
        "llama_cpp_dir": str(DEFAULT_LLAMA_CPP_DIR),
        "llama_cpp_cuda_build": str(DEFAULT_LLAMA_CPP_CUDA_BUILD),
        "oracle_path": str(DEFAULT_TORCH_Q4_COMPARE),
        "oracle_runtime": cpu_oracle.get("runtime", "torch-cpu-q4-gguf-w4a32"),
        "prompt": cpu_oracle.get("prompt"),
        "prompt_text": cpu_oracle.get("prompt_text"),
        "prompt_token_ids": result.prompt_token_ids,
        "prompt_token_count": len(result.prompt_token_ids),
        "prefill_benchmark_token_count": GATE_PREFILL_BENCH_TOKENS,
        "max_new_tokens": GATE_MAX_NEW_TOKENS,
        "top_k": GATE_TOP_K,
        "last_token_top_k": top_k_payload(tokenizer, result.top_token_ids, result.top_logits),
        "generated_token_ids": result.generated_token_ids,
        "generated_text": tokenizer.decode(result.generated_token_ids),
        "timing": {
            "prompt_ms": result.prompt_ms,
            "decode_ms": result.decode_ms,
            "prompt_tokens_per_second": result.prompt_tokens_per_second,
            "decode_tokens_per_second": result.decode_tokens_per_second,
            "decode_steps": GATE_MAX_NEW_TOKENS,
            "n_threads": GATE_N_THREADS,
            "n_gpu_layers": GATE_N_GPU_LAYERS,
        },
        "prefill_benchmark": {
            "token_count": GATE_PREFILL_BENCH_TOKENS,
            "prompt_ms": prefill_benchmark.prompt_ms,
            "prompt_tokens_per_second": prefill_benchmark.prompt_tokens_per_second,
            "max_new_tokens_after_prefill": 1,
        },
    }


def compare_lists(name: str, current: list[int], reference: list[int], checks: list[dict[str, Any]]) -> None:
    matching_prefix = 0
    for left, right in zip(current, reference):
        if left != right:
            break
        matching_prefix += 1
    checks.append(
        {
            "name": name,
            "passed": current == reference,
            "current_length": len(current),
            "reference_length": len(reference),
            "matching_prefix_length": matching_prefix,
            "first_mismatch_index": None if current == reference else matching_prefix,
        }
    )


def generated_token_comparison(reference_tokens: list[int], candidate_tokens: list[int]) -> dict[str, Any]:
    paired = list(zip(reference_tokens, candidate_tokens))
    matching_prefix = 0
    for reference_token, candidate_token in paired:
        if reference_token != candidate_token:
            break
        matching_prefix += 1
    mismatch_indices = [
        idx
        for idx, (reference_token, candidate_token) in enumerate(paired)
        if reference_token != candidate_token
    ]
    return {
        "lengths_match": len(reference_tokens) == len(candidate_tokens),
        "matching_prefix_length": matching_prefix,
        "first_mismatch_index": mismatch_indices[0] if mismatch_indices else None,
        "last_mismatch_index": mismatch_indices[-1] if mismatch_indices else None,
        "position_match_count": sum(
            1
            for reference_token, candidate_token in paired
            if reference_token == candidate_token
        ),
        "mismatch_count": len(mismatch_indices),
        "compared_length": len(paired),
    }


def compare_to_cpu_oracle(current: dict[str, Any], cpu_oracle: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    current_top_ids = [int(item["token_id"]) for item in current["last_token_top_k"]]
    reference_top_ids = [int(token_id) for token_id in cpu_oracle["top_k"]["q4"]["top_token_ids"]]
    current_top_set = set(current_top_ids)
    reference_top_set = set(reference_top_ids)
    overlap_count = len(current_top_set & reference_top_set)
    checks.append(
        {
            "name": "last_token_top20_overlap_against_cpu_w4a32",
            "passed": overlap_count == EXPECTED_TOP20_OVERLAP,
            "overlap": overlap_count,
            "expected_overlap": EXPECTED_TOP20_OVERLAP,
            "reference_only": sorted(reference_top_set - current_top_set),
            "candidate_only": sorted(current_top_set - reference_top_set),
        }
    )

    current_logit_by_id = {
        int(item["token_id"]): float(item["logit"])
        for item in current["last_token_top_k"]
    }
    reference_logit_by_id = {
        int(token_id): float(logit)
        for token_id, logit in zip(
            cpu_oracle["top_k"]["q4"]["top_token_ids"],
            cpu_oracle["top_k"]["q4"]["top_logits"],
        )
    }
    shared_token_ids = sorted(current_top_set & reference_top_set)
    shared_abs_diffs = [
        abs(current_logit_by_id[token_id] - reference_logit_by_id[token_id])
        for token_id in shared_token_ids
    ]
    checks.append(
        {
            "name": "last_token_top20_shared_logit_diagnostics",
            "passed": True,
            "shared_token_count": len(shared_token_ids),
            "max_abs": max(shared_abs_diffs) if shared_abs_diffs else None,
            "mean_abs": (
                sum(shared_abs_diffs) / len(shared_abs_diffs)
                if shared_abs_diffs
                else None
            ),
            "note": "diagnostic only; the existing Project01 top20 method gates overlap count",
        }
    )

    reference_generated = [
        int(token_id)
        for token_id in cpu_oracle["cache_generation"]["q4_generated_token_ids"]
    ]
    candidate_generated = [int(token_id) for token_id in current["generated_token_ids"]]
    generated_comparison = generated_token_comparison(reference_generated, candidate_generated)
    checks.append(
        {
            "name": "generated_100_token_ids",
            "passed": (
                generated_comparison["lengths_match"]
                and generated_comparison["position_match_count"] == GATE_MAX_NEW_TOKENS
                and generated_comparison["compared_length"] == GATE_MAX_NEW_TOKENS
            ),
            **generated_comparison,
        }
    )

    return {
        "reference_path": str(DEFAULT_TORCH_Q4_COMPARE),
        "reference_runtime": "torch-cpu-q4-gguf-w4a32",
        "passed": all(bool(check["passed"]) for check in checks),
        "checks": checks,
    }


def compare_speed(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    current_prompt_tps = float(current["prefill_benchmark"]["prompt_tokens_per_second"])
    baseline_prompt_tps = float(baseline["prefill_benchmark_tokens_per_second"])
    current_decode_tps = float(current["timing"]["decode_tokens_per_second"])
    baseline_decode_tps = float(baseline["decode_tokens_per_second"])
    checks.append(
        {
            "name": "prompt_processing_speed",
            "passed": current_prompt_tps >= baseline_prompt_tps * PROMPT_TPS_MIN_RATIO,
            "current_tokens_per_second": current_prompt_tps,
            "baseline_tokens_per_second": baseline_prompt_tps,
            "min_ratio": PROMPT_TPS_MIN_RATIO,
        }
    )
    checks.append(
        {
            "name": "single_token_decode_speed",
            "passed": current_decode_tps >= baseline_decode_tps * DECODE_TPS_MIN_RATIO,
            "current_tokens_per_second": current_decode_tps,
            "baseline_tokens_per_second": baseline_decode_tps,
            "min_ratio": DECODE_TPS_MIN_RATIO,
        }
    )

    return {
        "baseline_path": str(SPEED_BASELINE_PATH),
        "passed": all(bool(check["passed"]) for check in checks),
        "checks": checks,
    }


def current_speed_baseline_payload(current: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "runtime": current["runtime"],
        "model_path": current["model_path"],
        "llama_cpp_cuda_build": current["llama_cpp_cuda_build"],
        "prompt_token_count": current["prompt_token_count"],
        "prefill_benchmark_token_count": current["prefill_benchmark_token_count"],
        "prefill_benchmark_tokens_per_second": current["prefill_benchmark"][
            "prompt_tokens_per_second"
        ],
        "decode_steps": current["timing"]["decode_steps"],
        "decode_tokens_per_second": current["timing"]["decode_tokens_per_second"],
    }


def main() -> int:
    cpu_oracle = load_cpu_w4a32_oracle()
    current = run_gate(cpu_oracle)
    numeric_comparison = compare_to_cpu_oracle(current, cpu_oracle)
    if SPEED_BASELINE_PATH.exists():
        speed_baseline = json.loads(SPEED_BASELINE_PATH.read_text(encoding="utf-8"))
        speed_comparison = compare_speed(current, speed_baseline)
        speed_baseline_created = False
    else:
        write_json(SPEED_BASELINE_PATH, current_speed_baseline_payload(current))
        speed_comparison = {
            "baseline_path": str(SPEED_BASELINE_PATH),
            "passed": True,
            "checks": [],
            "note": "speed baseline created from this run",
        }
        speed_baseline_created = True

    passed = bool(numeric_comparison["passed"]) and bool(speed_comparison["passed"])

    report = {
        "speed_baseline_created": speed_baseline_created,
        "numeric_comparison": numeric_comparison,
        "speed_comparison": speed_comparison,
        "current": current,
    }
    write_json(REPORT_PATH, report)

    top20_check = next(
        check
        for check in numeric_comparison["checks"]
        if check["name"] == "last_token_top20_overlap_against_cpu_w4a32"
    )
    generated_check = next(
        check
        for check in numeric_comparison["checks"]
        if check["name"] == "generated_100_token_ids"
    )

    print(json.dumps(
        {
            "passed": passed,
            "speed_baseline_created": speed_baseline_created,
            "report": str(REPORT_PATH),
            "cpu_w4a32_oracle": str(DEFAULT_TORCH_Q4_COMPARE),
            "speed_baseline": str(SPEED_BASELINE_PATH),
            "top20_comparison": top20_check,
            "generated_token_comparison": generated_check,
            "generated_token_match": (
                f"{generated_check['position_match_count']}/"
                f"{generated_check['compared_length']}"
            ),
            "short_prompt_tokens_per_second": current["timing"]["prompt_tokens_per_second"],
            "prefill_benchmark_tokens_per_second": current["prefill_benchmark"][
                "prompt_tokens_per_second"
            ],
            "decode_tokens_per_second": current["timing"]["decode_tokens_per_second"],
        },
        indent=2,
    ))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
