#!/usr/bin/env python3
"""Strict Project01 student prompt construction and greedy generation."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import sentencepiece as spm
import torch

from preflight_project01_teacher_reasoning_prompts import encode_template_text
from project01_reasoning_prompt_capacity import render_reasoning_prompt
from project01_student_data import LogicalSequence, pack_student_batch


MAX_CONTEXT_TOKENS = 131_072
PromptMode = Literal["raw", "reasoning"]


@dataclasses.dataclass(frozen=True)
class GenerationResult:
    generated_ids: tuple[int, ...]
    stop_reason: Literal["eog", "context_exhausted"]


def build_out_of_box_prompt_ids(
    tokenizer: spm.SentencePieceProcessor,
    prompt: str,
    *,
    mode: PromptMode,
) -> list[int]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("out-of-box prompt must be a nonempty string")
    if mode == "raw":
        return [int(tokenizer.bos_id())] + [
            int(token_id)
            for token_id in tokenizer.encode(
                prompt,
                out_type=int,
                add_bos=False,
                add_eos=False,
            )
        ]
    if mode == "reasoning":
        rendered = render_reasoning_prompt(
            ({"role": "user", "content": prompt},)
        )
        return encode_template_text(tokenizer, rendered)
    raise ValueError(f"invalid out-of-box prompt mode: {mode!r}")


def decode_visible_tokens(
    tokenizer: spm.SentencePieceProcessor,
    token_ids: Sequence[int],
    special_ids: frozenset[int],
) -> str:
    visible = [int(token_id) for token_id in token_ids if int(token_id) not in special_ids]
    return tokenizer.decode(visible)


def run_autoregressive_loop(
    prompt_ids: Sequence[int],
    *,
    next_token: Callable[[Sequence[int]], int],
    eog_ids: frozenset[int],
    max_context_tokens: int,
) -> GenerationResult:
    ids = [int(token_id) for token_id in prompt_ids]
    if not ids:
        raise ValueError("generation prompt must contain at least one token")
    if max_context_tokens < 2:
        raise ValueError("generation context must contain at least two tokens")
    if len(ids) >= max_context_tokens:
        raise ValueError(
            f"generation prompt has {len(ids)} tokens and leaves no room in the "
            f"{max_context_tokens}-token context"
        )
    if not eog_ids or any(int(token_id) < 0 for token_id in eog_ids):
        raise ValueError("generation EOG IDs must be a nonempty set of nonnegative IDs")

    generated: list[int] = []
    while len(ids) < max_context_tokens:
        token_id = next_token(ids)
        if not isinstance(token_id, int) or token_id < 0:
            raise TypeError("next-token function must return a nonnegative integer ID")
        generated.append(token_id)
        ids.append(token_id)
        if token_id in eog_ids:
            return GenerationResult(tuple(generated), "eog")
    return GenerationResult(tuple(generated), "context_exhausted")


def _single_token_id(
    tokenizer: spm.SentencePieceProcessor,
    marker: str,
) -> int:
    token_ids = [int(token_id) for token_id in tokenizer.encode(marker, out_type=int)]
    if len(token_ids) != 1 or tokenizer.id_to_piece(token_ids[0]) != marker:
        raise RuntimeError(
            f"student tokenizer must encode {marker!r} as exactly one token, got {token_ids}"
        )
    return token_ids[0]


@torch.inference_mode()
def greedy_student_generation(
    student: torch.nn.Module,
    prompt_ids: Sequence[int],
    tokenizer: spm.SentencePieceProcessor,
) -> GenerationResult:
    architecture = getattr(student, "architecture", None)
    if architecture is None:
        raise TypeError("student model does not expose its architecture")
    if int(architecture.max_physical_tokens) != MAX_CONTEXT_TOKENS:
        raise RuntimeError(
            "out-of-box generation requires the fixed 131072-token student context"
        )
    if int(architecture.vocab_size) != int(tokenizer.vocab_size()):
        raise RuntimeError("student model and tokenizer vocabulary sizes differ")
    embedding = getattr(student, "embedding", None)
    if embedding is None or not hasattr(embedding, "weight"):
        raise TypeError("student model does not expose its tied embedding weight")
    if embedding.weight.device.type != "cuda":
        raise RuntimeError("student out-of-box generation requires CUDA")
    if embedding.weight.dtype != torch.bfloat16:
        raise TypeError("student out-of-box generation requires BF16 weights")

    vocab_size = int(architecture.vocab_size)
    ids = [int(token_id) for token_id in prompt_ids]
    if not ids or min(ids) < 0 or max(ids) >= vocab_size:
        raise ValueError("generation prompt contains an out-of-vocabulary student token")
    identity_mapping = np.arange(vocab_size, dtype=np.int64)
    eog_ids = frozenset(
        {
            int(tokenizer.eos_id()),
            _single_token_id(tokenizer, "<turn|>"),
        }
    )
    device = embedding.weight.device

    def next_token(current_ids: Sequence[int]) -> int:
        sequence = LogicalSequence.from_student_ids(
            current_ids,
            identity_mapping,
            special_student_ids=frozenset(),
        )
        batch = pack_student_batch(
            [sequence],
            phase="reasoning",
            remaining_eligible_budget=len(current_ids),
        ).to(device)
        output = student(
            batch.student_ids,
            batch.attention_metadata,
            return_logits=False,
        )
        final_hidden = output.final_hidden[-1].float()
        logits = final_hidden @ embedding.weight.float().T
        logits = torch.tanh(logits / 30.0).mul(30.0)
        return int(torch.argmax(logits).item())

    return run_autoregressive_loop(
        ids,
        next_token=next_token,
        eog_ids=eog_ids,
        max_context_tokens=MAX_CONTEXT_TOKENS,
    )
