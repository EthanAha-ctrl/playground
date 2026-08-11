#!/usr/bin/env python3
"""Run fixed English Project01 student generation in structured non-thinking format."""

from __future__ import annotations

import time
from pathlib import Path

import sentencepiece as spm
import torch

from gguf_reader import GGUFReader
from project01_out_of_box_prompts import OUT_OF_BOX_PROMPTS
from project01_student_checkpoint import load_checkpoint_strict
from project01_student_config import UNIFIED_PHASE1_CONFIG_PATH, load_student_config
from project01_student_generation import (
    MAX_CONTEXT_TOKENS,
    build_out_of_box_prompt_ids,
    decode_visible_tokens,
    greedy_student_generation,
    load_special_student_ids,
)
from project01_student_model import build_student
from project01_frozen_vocabulary import (
    load_frozen_teacher_embedding,
    load_frozen_teacher_final_norm,
)


CONFIG_PATH = UNIFIED_PHASE1_CONFIG_PATH
MAX_NEW_TOKENS = 16
CHECKPOINT_PATH = Path(
    "artifacts/project01/"
    "student_full_random_pre_final_norm_mse_cosine_50m_78948d8/"
    "checkpoints/short-complete.pt"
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
    if checkpoint.cursor.phase not in {"short_complete", "long_complete"}:
        raise RuntimeError(
            "out-of-box testing requires a complete phase checkpoint, got "
            f"{checkpoint.cursor.phase!r}"
        )

    tokenizer_path = config.paths.tokenizer_model
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"student tokenizer is missing: {tokenizer_path}")
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    special_ids = load_special_student_ids(tokenizer_path)
    chat_template = GGUFReader(config.paths.teacher_gguf, max_array_values=0).metadata.get(
        "tokenizer.chat_template"
    )
    if not isinstance(chat_template, str) or not chat_template:
        raise RuntimeError("teacher GGUF tokenizer.chat_template metadata is missing")
    frozen_embedding = load_frozen_teacher_embedding(
        config.paths.teacher_gguf,
        config.architecture,
        device="cuda:0",
    )
    frozen_final_norm_weight = load_frozen_teacher_final_norm(
        config.paths.teacher_gguf,
        config.architecture,
        device="cuda:0",
    )
    student = build_student(
        config.architecture,
        frozen_embedding=frozen_embedding,
        frozen_final_norm_weight=frozen_final_norm_weight,
        device="cuda:0",
    )
    student.load_state_dict(checkpoint.model_state, strict=True)
    student.eval()

    for prompt in OUT_OF_BOX_PROMPTS:
        prompt_ids = build_out_of_box_prompt_ids(
            tokenizer,
            prompt,
            chat_template_source=chat_template,
        )
        started = time.monotonic()
        result = greedy_student_generation(
            student,
            prompt_ids,
            tokenizer,
            max_new_tokens=MAX_NEW_TOKENS,
        )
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
