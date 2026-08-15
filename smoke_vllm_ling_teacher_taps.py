#!/usr/bin/env python3
"""Real Ling FP8 13-slot extraction gate with deterministic repeated input."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ling_contract import load_config, validate_runtime
from ling_teacher import LingTeacher


REPO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = REPO_ROOT / "configs/ling_router_distillation.json"


@dataclass(frozen=True)
class SmokeRequest:
    token_ids: tuple[int, ...]


def _require_environment(name: str, expected: str) -> None:
    actual = os.environ.get(name)
    if actual != expected:
        raise RuntimeError(
            f"Ling teacher smoke environment drift for {name}: "
            f"expected {expected!r}, got {actual!r}"
        )


def _render(tokenizer, messages: list[dict[str, str]]) -> tuple[int, ...]:
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
        enable_thinking=False,
    )
    if not isinstance(token_ids, list) or not all(
        type(token_id) is int for token_id in token_ids
    ):
        raise RuntimeError(
            "Ling non-thinking chat template did not return a list of integer IDs"
        )
    return tuple(token_ids)


def _repeat_to_exact_length(seed: tuple[int, ...], length: int) -> tuple[int, ...]:
    if not seed:
        raise ValueError("Ling teacher boundary seed must be nonempty")
    if type(length) is not int or length <= 0:
        raise ValueError("Ling teacher boundary length must be a positive integer")
    repeats = (length + len(seed) - 1) // len(seed)
    result = (seed * repeats)[:length]
    if len(result) != length:
        raise RuntimeError("Ling teacher boundary token construction drift")
    return result


def run_smoke(*, include_boundary_8192: bool = False) -> list[dict[str, object]]:
    config = load_config(CONFIG_PATH)
    _require_environment("VLLM_USE_V2_MODEL_RUNNER", "0")
    _require_environment("VLLM_USE_FLASHINFER_SAMPLER", "0")
    _require_environment("FLA_TILELANG", "0")
    _require_environment("FLA_FLASH_KDA", "0")
    _require_environment("FLA_CONV_BACKEND", "triton")
    _require_environment("CUDA_HOME", str(config.runtime.cuda_toolkit_home))
    validate_runtime(config, require_cuda=True)

    tokenizer = AutoTokenizer.from_pretrained(
        config.tokenizer.path,
        trust_remote_code=True,
    )
    first = _render(
        tokenizer,
        [{"role": "user", "content": "Answer with one word: sky color?"}],
    )
    second = _render(
        tokenizer,
        [{"role": "user", "content": "Answer with one word: grass color?"}],
    )
    if first == second:
        raise RuntimeError("Ling smoke distinct prompts rendered to identical token IDs")

    boundary_target = None
    with LingTeacher(config) as teacher:
        targets = teacher.collect(
            [SmokeRequest(first), SmokeRequest(second), SmokeRequest(first)]
        )
        if include_boundary_8192:
            boundary_ids = _repeat_to_exact_length(first, config.schedule.short_tokens)
            boundary_target = teacher.collect([SmokeRequest(boundary_ids)])[0]

    for slot in range(12):
        torch.testing.assert_close(
            targets[0].router_inputs[slot],
            targets[2].router_inputs[slot],
            rtol=0,
            atol=0,
        )
    torch.testing.assert_close(
        targets[0].final_output,
        targets[2].final_output,
        rtol=0,
        atol=0,
    )
    if bool(torch.equal(targets[0].router_inputs[0], targets[1].router_inputs[0])):
        raise RuntimeError("Ling smoke distinct prompts produced identical first targets")

    summaries: list[dict[str, object]] = []
    for index, target in enumerate(targets):
        slots = (*target.router_inputs, target.final_output)
        summaries.append(
            {
                "index": index,
                "tokens": int(target.final_output.shape[0]),
                "slots": len(slots),
                "hidden_size": int(target.final_output.shape[1]),
                "dtype": str(target.final_output.dtype),
                "router_24_final_max_abs_diff": float(
                    (target.router_inputs[-1].float() - target.final_output.float())
                    .abs()
                    .max()
                    .item()
                ),
            }
        )
    if boundary_target is not None:
        slots = (*boundary_target.router_inputs, boundary_target.final_output)
        if any(tuple(slot.shape) != (8_192, 1_536) for slot in slots):
            raise RuntimeError("Ling teacher 8192-token boundary target shape drift")
        summaries.append(
            {
                "index": "boundary-8192",
                "tokens": int(boundary_target.final_output.shape[0]),
                "slots": len(slots),
                "hidden_size": int(boundary_target.final_output.shape[1]),
                "dtype": str(boundary_target.final_output.dtype),
                "router_24_final_max_abs_diff": float(
                    (
                        boundary_target.router_inputs[-1].float()
                        - boundary_target.final_output.float()
                    )
                    .abs()
                    .max()
                    .item()
                ),
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--boundary-8192", action="store_true")
    arguments = parser.parse_args()
    try:
        print(
            json.dumps(
                run_smoke(include_boundary_8192=arguments.boundary_8192),
                sort_keys=True,
            )
        )
    except Exception:
        print("FATAL: real Ling teacher tap smoke failed", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
