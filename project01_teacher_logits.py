#!/usr/bin/env python3
"""Direct retained-vocabulary teacher logits for Project 01 distillation."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from gguf_reader import GGUFReader


TEACHER_VOCAB_SIZE = 262_144
STUDENT_VOCAB_SIZE = 8_000
TEACHER_HIDDEN_SIZE = 2_816
LOGIT_SOFTCAP = 30.0


@dataclasses.dataclass(frozen=True)
class TeacherLogitParityReport:
    max_abs_error: float
    rmse: float
    argmax_agreement: float


def load_tokenizer_mappings(tokenizer_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    tokenizer_dir = Path(tokenizer_dir)
    new_to_gemma_path = tokenizer_dir / "new_to_gemma.npy"
    gemma_to_new_path = tokenizer_dir / "gemma_to_new.json"
    if not new_to_gemma_path.is_file():
        raise FileNotFoundError(new_to_gemma_path)
    if not gemma_to_new_path.is_file():
        raise FileNotFoundError(gemma_to_new_path)

    new_to_gemma = np.load(new_to_gemma_path, allow_pickle=False)
    gemma_to_new = np.asarray(
        json.loads(gemma_to_new_path.read_text(encoding="utf-8")),
        dtype=np.int64,
    )
    if new_to_gemma.shape != (STUDENT_VOCAB_SIZE,):
        raise ValueError(
            f"new_to_gemma shape must be ({STUDENT_VOCAB_SIZE},), got {new_to_gemma.shape}"
        )
    if gemma_to_new.shape != (TEACHER_VOCAB_SIZE,):
        raise ValueError(
            f"gemma_to_new shape must be ({TEACHER_VOCAB_SIZE},), got {gemma_to_new.shape}"
        )
    new_to_gemma = new_to_gemma.astype(np.int64, copy=False)
    if np.any(new_to_gemma < 0) or np.any(new_to_gemma >= TEACHER_VOCAB_SIZE):
        raise ValueError("new_to_gemma contains an out-of-range teacher token id")
    if np.unique(new_to_gemma).size != STUDENT_VOCAB_SIZE:
        raise ValueError("new_to_gemma must contain 8,000 unique teacher token ids")
    if not np.array_equal(
        gemma_to_new[new_to_gemma],
        np.arange(STUDENT_VOCAB_SIZE, dtype=np.int64),
    ):
        raise ValueError("tokenizer mappings are not exact partial inverses")
    retained = gemma_to_new >= 0
    if int(retained.sum()) != STUDENT_VOCAB_SIZE:
        raise ValueError("gemma_to_new must retain exactly 8,000 teacher token ids")
    return new_to_gemma, gemma_to_new


def load_selected_teacher_embedding(
    gguf_path: Path,
    new_to_gemma: np.ndarray,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    mapping = np.asarray(new_to_gemma)
    if mapping.shape != (STUDENT_VOCAB_SIZE,) or not np.issubdtype(mapping.dtype, np.integer):
        raise ValueError("new_to_gemma must be an integer array with shape (8000,)")
    reader = GGUFReader(Path(gguf_path), max_array_values=0)
    rows = reader.read_tensor_rows("token_embd.weight", mapping, dtype=np.float32)
    if rows.shape != (STUDENT_VOCAB_SIZE, TEACHER_HIDDEN_SIZE):
        raise ValueError(
            "selected teacher embedding has unexpected shape: "
            f"{rows.shape}"
        )
    if not np.isfinite(rows).all():
        raise FloatingPointError("selected teacher embedding contains NaN or Inf")
    embedding = torch.from_numpy(rows).to(device=torch.device(device), dtype=torch.float32)
    embedding.requires_grad_(False)
    return embedding


def teacher_logits_8k(
    final_hidden: torch.Tensor,
    selected_embedding: torch.Tensor,
    *,
    apply_softcap: bool = True,
) -> torch.Tensor:
    if final_hidden.dtype != torch.float32 or selected_embedding.dtype != torch.float32:
        raise TypeError("teacher hidden states and selected embedding must both be FP32")
    if final_hidden.ndim != 2:
        raise ValueError(f"final_hidden must have shape [tokens, hidden], got {final_hidden.shape}")
    if selected_embedding.ndim != 2:
        raise ValueError(
            f"selected_embedding must have shape [vocab, hidden], got {selected_embedding.shape}"
        )
    if final_hidden.shape[1] != selected_embedding.shape[1]:
        raise ValueError("teacher hidden and embedding dimensions do not match")
    if final_hidden.device != selected_embedding.device:
        raise ValueError("teacher hidden and selected embedding must share one device")
    if not torch.isfinite(final_hidden).all() or not torch.isfinite(selected_embedding).all():
        raise FloatingPointError("teacher logit inputs contain NaN or Inf")
    logits = final_hidden @ selected_embedding.T
    if apply_softcap:
        logits = torch.tanh(logits / LOGIT_SOFTCAP) * LOGIT_SOFTCAP
    if not torch.isfinite(logits).all():
        raise FloatingPointError("teacher 8K logits contain NaN or Inf")
    return logits


def teacher_logit_parity(
    direct_logits: torch.Tensor,
    gathered_logits: torch.Tensor,
) -> TeacherLogitParityReport:
    if direct_logits.shape != gathered_logits.shape or direct_logits.ndim != 2:
        raise ValueError("parity inputs must have the same [tokens, vocab] shape")
    if direct_logits.device != gathered_logits.device:
        raise ValueError("parity inputs must share one device")
    if not torch.isfinite(direct_logits).all() or not torch.isfinite(gathered_logits).all():
        raise FloatingPointError("parity inputs contain NaN or Inf")
    difference = direct_logits.float() - gathered_logits.float()
    return TeacherLogitParityReport(
        max_abs_error=float(difference.abs().max().item()),
        rmse=float(difference.square().mean().sqrt().item()),
        argmax_agreement=float(
            (direct_logits.argmax(dim=-1) == gathered_logits.argmax(dim=-1))
            .float()
            .mean()
            .item()
        ),
    )
