#!/usr/bin/env python3
"""Strict Project01 student prompt construction and greedy generation."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import sentencepiece as spm
import torch
from jinja2 import Template
from sentencepiece import sentencepiece_model_pb2

from project01_student_data import LogicalSequence, pack_student_batch


MAX_CONTEXT_TOKENS = 131_072


@dataclasses.dataclass(frozen=True)
class GenerationResult:
    generated_ids: tuple[int, ...]
    stop_reason: Literal["eog", "max_new_tokens", "context_exhausted"]


def load_special_student_ids(model_path: Path) -> frozenset[int]:
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Gemma tokenizer is missing: {model_path}")
    model = sentencepiece_model_pb2.ModelProto()
    model.ParseFromString(model_path.read_bytes())
    excluded_types = {
        sentencepiece_model_pb2.ModelProto.SentencePiece.UNKNOWN,
        sentencepiece_model_pb2.ModelProto.SentencePiece.CONTROL,
        sentencepiece_model_pb2.ModelProto.SentencePiece.USER_DEFINED,
    }
    result = {
        index for index, piece in enumerate(model.pieces) if piece.type in excluded_types
    }
    pad_id = int(model.trainer_spec.pad_id)
    if pad_id >= 0:
        result.add(pad_id)
    if not result:
        raise RuntimeError("Gemma tokenizer has no special-token IDs")
    return frozenset(result)


def build_out_of_box_prompt_ids(
    tokenizer: spm.SentencePieceProcessor,
    prompt: str,
    *,
    chat_template_source: str,
) -> list[int]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("out-of-box prompt must be a nonempty string")
    if not isinstance(chat_template_source, str) or not chat_template_source:
        raise ValueError("GGUF chat template source must be a nonempty string")
    bos_id = int(tokenizer.bos_id())
    bos_piece = tokenizer.id_to_piece(bos_id)
    rendered = Template(chat_template_source).render(
        messages=[
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ""},
        ],
        tools=None,
        bos_token=bos_piece,
        enable_thinking=False,
        add_generation_prompt=False,
    )
    if not rendered.startswith(bos_piece):
        raise RuntimeError("non-thinking prompt rendered without initial BOS")
    empty_model_turn_suffix = "<turn|>\n"
    if not rendered.endswith(empty_model_turn_suffix):
        raise RuntimeError(
            "non-thinking empty model turn lacks the expected final terminator"
        )
    rendered = rendered[: -len(empty_model_turn_suffix)]
    if not rendered.endswith("<|turn>model\n"):
        raise RuntimeError("non-thinking prompt does not end at the model answer prefix")
    if "<|channel>" in rendered or "<channel|>" in rendered:
        raise RuntimeError("non-thinking prompt unexpectedly contains channel markers")
    token_ids = [bos_id] + [
        int(token_id)
        for token_id in tokenizer.encode(
            rendered[len(bos_piece) :],
            out_type=int,
            add_bos=False,
            add_eos=False,
        )
    ]
    if token_ids.count(bos_id) != 1:
        raise RuntimeError("non-thinking prompt must contain exactly one BOS")
    turn_end_id = int(tokenizer.piece_to_id("<turn|>"))
    if tokenizer.id_to_piece(turn_end_id) != "<turn|>":
        raise RuntimeError("Gemma tokenizer does not preserve <turn|> as one token")
    if token_ids.count(turn_end_id) != 1:
        raise RuntimeError("non-thinking prompt must contain one completed user turn")
    return token_ids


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
    max_new_tokens: int | None = None,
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
    if max_new_tokens is not None and (
        type(max_new_tokens) is not int or max_new_tokens <= 0
    ):
        raise ValueError("max_new_tokens must be a positive integer when provided")

    generated: list[int] = []
    while len(ids) < max_context_tokens:
        token_id = next_token(ids)
        if not isinstance(token_id, int) or token_id < 0:
            raise TypeError("next-token function must return a nonnegative integer ID")
        generated.append(token_id)
        ids.append(token_id)
        if token_id in eog_ids:
            return GenerationResult(tuple(generated), "eog")
        if max_new_tokens is not None and len(generated) == max_new_tokens:
            return GenerationResult(tuple(generated), "max_new_tokens")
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
    *,
    max_new_tokens: int | None = None,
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
    eog_ids = frozenset(
        {
            int(tokenizer.eos_id()),
            _single_token_id(tokenizer, "<turn|>"),
        }
    )
    device = embedding.weight.device

    def next_token(current_ids: Sequence[int]) -> int:
        sequence = LogicalSequence.from_identity_ids(
            current_ids,
        )
        batch = pack_student_batch(
            [sequence],
            phase="reasoning",
            remaining_eligible_budget=len(current_ids),
        ).to(device)
        output = student(
            batch.student_ids,
            batch.attention_metadata,
            return_logits=True,
        )
        if output.logits is None or output.logits.shape != (1, vocab_size):
            raise RuntimeError("student generation did not return one full-vocabulary logit row")
        return int(torch.argmax(output.logits[0]).item())

    return run_autoregressive_loop(
        ids,
        next_token=next_token,
        eog_ids=eog_ids,
        max_context_tokens=MAX_CONTEXT_TOKENS,
        max_new_tokens=max_new_tokens,
    )
