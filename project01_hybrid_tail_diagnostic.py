#!/usr/bin/env python3
"""Student-prefix / original-teacher-tail hybrid generation diagnostic."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from pathlib import Path

import sentencepiece as spm
import torch

from gguf_reader import GGUFReader
from llama_cpp_gemma4_teacher import LlamaCppGemma4Teacher
from preflight_project01_teacher_reasoning_prompts import load_special_student_ids
from project01_frozen_vocabulary import load_frozen_teacher_embedding
from project01_out_of_box_prompts import OUT_OF_BOX_PROMPTS
from project01_student_checkpoint import load_checkpoint_strict
from project01_student_config import load_student_config
from project01_student_data import LogicalSequence, pack_student_batch
from project01_student_generation import (
    MAX_CONTEXT_TOKENS,
    GenerationResult,
    _single_token_id,
    build_out_of_box_prompt_ids,
    decode_visible_tokens,
)
from project01_student_model import Project01Student


CONFIG_PATH = Path("configs/project01_student_100m.json")
CHECKPOINT_PATH = Path(
    "artifacts/project01/student_full_width_100m/checkpoints/short-complete.pt"
)


def load_completed_prefix14_strict(
    student: Project01Student,
    checkpoint_state: Mapping[str, torch.Tensor],
) -> None:
    if student.architecture.layers != 15 or len(student.blocks) != 14:
        raise RuntimeError("completed prefix loading requires exactly 14 prefix blocks")
    expected_local = student.blocks.state_dict()
    expected = {f"blocks.{name}": tensor for name, tensor in expected_local.items()}
    provided_names = set(checkpoint_state)
    missing = sorted(set(expected) - provided_names)
    if missing:
        raise RuntimeError(f"completed prefix checkpoint is missing tensors: {missing[:8]}")
    allowed_ignored = {
        name
        for name in provided_names
        if name.startswith("blocks.14.") or name.startswith("final_norm.")
    }
    unexpected = sorted(provided_names - set(expected) - allowed_ignored)
    if unexpected:
        raise RuntimeError(
            f"completed prefix checkpoint contains unexpected tensors: {unexpected[:8]}"
        )
    prefix_state: dict[str, torch.Tensor] = {}
    for full_name, destination in expected.items():
        source = checkpoint_state[full_name]
        if not isinstance(source, torch.Tensor):
            raise TypeError(f"completed prefix checkpoint tensor {full_name} is not a tensor")
        if source.dtype != destination.dtype:
            raise TypeError(
                f"completed prefix checkpoint dtype mismatch for {full_name}: "
                f"{source.dtype} != {destination.dtype}"
            )
        if source.shape != destination.shape:
            raise RuntimeError(
                f"completed prefix checkpoint shape mismatch for {full_name}: "
                f"{tuple(source.shape)} != {tuple(destination.shape)}"
            )
        prefix_state[full_name.removeprefix("blocks.")] = source
    student.blocks.load_state_dict(prefix_state, strict=True)


@torch.inference_mode()
def _prefix14_hidden_for_ids(
    student: Project01Student,
    token_ids: list[int],
) -> torch.Tensor:
    if not token_ids:
        raise ValueError("hybrid student prefix requires at least one token")
    device = student.embedding.weight.device
    sequence = LogicalSequence.from_identity_ids(token_ids)
    batch = pack_student_batch(
        [sequence],
        phase="reasoning",
        remaining_eligible_budget=len(token_ids),
    ).to(device)
    hidden = student.forward_prefix14(batch.student_ids, batch.attention_metadata)
    expected_shape = (len(token_ids), student.architecture.hidden_size)
    if hidden.shape != expected_shape:
        raise RuntimeError(
            f"student prefix returned shape {tuple(hidden.shape)}, expected {expected_shape}"
        )
    result = hidden.float().contiguous()
    if not torch.isfinite(result).all():
        raise FloatingPointError("student prefix hidden14 contains NaN or Inf")
    return result


@torch.inference_mode()
def run_hybrid_generation(
    student: Project01Student,
    teacher: LlamaCppGemma4Teacher,
    prompt_ids: list[int],
    tokenizer: spm.SentencePieceProcessor,
    *,
    on_token: Callable[[int], None] | None = None,
) -> GenerationResult:
    if student.architecture.max_physical_tokens != MAX_CONTEXT_TOKENS:
        raise RuntimeError("hybrid generation requires exactly the 131072-token context")
    if student.architecture.vocab_size != int(tokenizer.vocab_size()):
        raise RuntimeError("hybrid student and tokenizer vocabulary sizes differ")
    ids = [int(token_id) for token_id in prompt_ids]
    if not ids or min(ids) < 0 or max(ids) >= student.architecture.vocab_size:
        raise ValueError("hybrid prompt contains an out-of-vocabulary token")
    if len(ids) >= MAX_CONTEXT_TOKENS:
        raise ValueError("hybrid prompt leaves no generation position in the 131072-token context")
    if on_token is not None and not callable(on_token):
        raise TypeError("hybrid token observer must be callable")
    eog_ids = frozenset(
        {
            int(tokenizer.eos_id()),
            _single_token_id(tokenizer, "<turn|>"),
        }
    )
    next_token = teacher.hybrid_prefill_argmax(
        ids,
        _prefix14_hidden_for_ids(student, ids),
    )
    generated: list[int] = []
    while len(ids) < MAX_CONTEXT_TOKENS:
        if type(next_token) is not int or next_token < 0:
            raise TypeError("hybrid teacher must return a nonnegative integer token ID")
        generated.append(next_token)
        if on_token is not None:
            on_token(next_token)
        if next_token in eog_ids:
            return GenerationResult(tuple(generated), "eog")
        ids.append(next_token)
        if len(ids) == MAX_CONTEXT_TOKENS:
            return GenerationResult(tuple(generated), "context_exhausted")
        hidden = _prefix14_hidden_for_ids(student, ids)
        next_token = teacher.hybrid_decode_argmax(
            next_token,
            len(ids) - 1,
            hidden[-1:].contiguous(),
        )
    raise RuntimeError("hybrid generation loop reached an unreachable state")


def main() -> int:
    config = load_student_config(CONFIG_PATH)
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"completed student checkpoint is missing; run dvc pull first: {CHECKPOINT_PATH}"
        )
    raw_checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    provenance = raw_checkpoint.get("provenance") if isinstance(raw_checkpoint, dict) else None
    if not isinstance(provenance, dict):
        raise RuntimeError("completed student checkpoint lacks provenance")
    checkpoint = load_checkpoint_strict(CHECKPOINT_PATH, provenance)
    if checkpoint.cursor.phase not in {"short_complete", "long_complete"}:
        raise RuntimeError(
            "hybrid diagnostic requires a completed student checkpoint, got "
            f"{checkpoint.cursor.phase!r}"
        )
    tokenizer = spm.SentencePieceProcessor(model_file=str(config.paths.tokenizer_model))
    special_ids = load_special_student_ids(config.paths.tokenizer_model)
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
    student = Project01Student(
        config.architecture,
        frozen_embedding=frozen_embedding,
    ).to("cuda:0")
    load_completed_prefix14_strict(student, checkpoint.model_state)
    student.eval()
    with LlamaCppGemma4Teacher(
        config.paths.teacher_gguf,
        n_ctx=MAX_CONTEXT_TOKENS,
        n_batch=4_096,
        n_ubatch=512,
        n_seq_max=1,
    ) as teacher:
        if teacher.vocab_size != config.architecture.vocab_size:
            raise RuntimeError("hybrid teacher and student vocabulary sizes differ")
        for prompt in OUT_OF_BOX_PROMPTS:
            prompt_ids = build_out_of_box_prompt_ids(
                tokenizer,
                prompt,
                chat_template_source=chat_template,
            )
            started = time.monotonic()
            generated_count = 0

            def report_token(token_id: int) -> None:
                nonlocal generated_count
                generated_count += 1
                print(
                    f"[hybrid token {generated_count}: {token_id} "
                    f"{tokenizer.id_to_piece(token_id)!r}]",
                    flush=True,
                )

            result = run_hybrid_generation(
                student,
                teacher,
                prompt_ids,
                tokenizer,
                on_token=report_token,
            )
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            visible = decode_visible_tokens(tokenizer, result.generated_ids, special_ids)
            print(f"💬: {prompt}")
            print(f"🧠: {visible}")
            print(
                f"[{result.stop_reason}; {len(result.generated_ids)} tokens; "
                f"{elapsed:.2f} seconds]",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
