#!/usr/bin/env python3
"""Run fixed English Project01 student generation in both training formats."""

from __future__ import annotations

import time
from pathlib import Path

import sentencepiece as spm
import torch

from preflight_project01_teacher_reasoning_prompts import load_special_student_ids
from project01_student_checkpoint import load_checkpoint_strict
from project01_student_config import load_student_config
from project01_student_generation import (
    MAX_CONTEXT_TOKENS,
    build_out_of_box_prompt_ids,
    decode_visible_tokens,
    greedy_student_generation,
)
from project01_student_model import build_student


CONFIG_PATH = Path("configs/project01_student_100m.json")
CHECKPOINT_PATH = Path(
    "artifacts/project01/student_local_100m_mse_7fc7213b/checkpoints/long-complete.pt"
)
PROMPTS = (
    "What is the capital of France?",
    "What is 2 + 2?",
    "Which planet is the largest in the Solar System?",
    "Translate the word 'hello' into French.",
    "Who wrote Pride and Prejudice?",
    "At sea level, at what temperature does water boil in Celsius?",
    "What color do you get by mixing blue and yellow paint?",
    "Which animal is commonly called man's best friend?",
    "Complete the sentence: The opposite of hot is ___.",
    "In one short sentence, explain why plants need sunlight.",
)


def main() -> int:
    config = load_student_config(CONFIG_PATH)
    if config.architecture.max_physical_tokens != MAX_CONTEXT_TOKENS:
        raise RuntimeError("Project01 out-of-box testing requires a 131072-token context")
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"completed student checkpoint is missing; run dvc pull first: {CHECKPOINT_PATH}"
        )
    raw_checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    provenance = raw_checkpoint.get("provenance") if isinstance(raw_checkpoint, dict) else None
    if not isinstance(provenance, dict):
        raise RuntimeError("student checkpoint lacks provenance")
    checkpoint = load_checkpoint_strict(CHECKPOINT_PATH, provenance)
    if checkpoint.cursor.phase != "long_complete":
        raise RuntimeError(
            f"out-of-box testing requires long_complete, got {checkpoint.cursor.phase!r}"
        )

    tokenizer_path = config.paths.tokenizer_dir / "tokenizer.model"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"student tokenizer is missing: {tokenizer_path}")
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    special_ids = load_special_student_ids(tokenizer_path)
    student = build_student(config.architecture, device="cuda:0")
    student.load_state_dict(checkpoint.model_state, strict=True)
    student.eval()

    for mode in ("raw", "reasoning"):
        print(f"\n=== {mode} ===\n", flush=True)
        for prompt in PROMPTS:
            prompt_ids = build_out_of_box_prompt_ids(tokenizer, prompt, mode=mode)
            started = time.monotonic()
            result = greedy_student_generation(student, prompt_ids, tokenizer)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            visible = decode_visible_tokens(tokenizer, result.generated_ids, special_ids)
            print(f"💬: {prompt}")
            print(f"🧠: {visible}")
            print(
                f"[{result.stop_reason}; {len(result.generated_ids)} tokens; "
                f"{len(result.generated_ids) / elapsed:.2f} tokens/s]",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
