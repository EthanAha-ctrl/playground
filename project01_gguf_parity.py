#!/usr/bin/env python3
"""Numerical helpers for Project01 PyTorch versus llama.cpp logit parity."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from project01_student_model import VarlenAttentionMetadata


LOGITS_PROBE_MAGIC = b"P01LOGIT"


def eager_reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    metadata: VarlenAttentionMetadata,
    window_size: tuple[int, int],
) -> torch.Tensor:
    """Small-sequence FP32 attention used only for mathematical export parity."""
    if q.dtype != torch.float32 or k.dtype != torch.float32 or v.dtype != torch.float32:
        raise TypeError("GGUF parity reference attention requires FP32 q, k, and v")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("GGUF parity q, k, and v must have shape [tokens, heads, dim]")
    if k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2]:
        raise ValueError("GGUF parity q, k, and v shapes are incompatible")
    if q.shape[1] % k.shape[1]:
        raise ValueError("GGUF parity query heads must be divisible by KV heads")
    if window_size != (-1, -1) and (
        len(window_size) != 2 or window_size[0] < 0 or window_size[1] != 0
    ):
        raise ValueError(f"unsupported GGUF parity attention window: {window_size}")
    metadata.validate(q.shape[0])

    expansion = q.shape[1] // k.shape[1]
    expanded_k = k.repeat_interleave(expansion, dim=1)
    expanded_v = v.repeat_interleave(expansion, dim=1)
    output = torch.empty_like(q)
    boundaries = metadata.cu_seqlens.detach().cpu().tolist()
    for start, end in zip(boundaries, boundaries[1:]):
        if end <= start:
            continue
        q_sequence = q[start:end]
        k_sequence = expanded_k[start:end]
        v_sequence = expanded_v[start:end]
        scores = torch.einsum("thd,shd->hts", q_sequence, k_sequence)
        length = end - start
        row = torch.arange(length, device=q.device)[:, None]
        column = torch.arange(length, device=q.device)[None, :]
        allowed = column <= row
        if window_size != (-1, -1):
            allowed &= column >= row - window_size[0]
        scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
        probabilities = torch.softmax(scores, dim=-1)
        output[start:end] = torch.einsum(
            "hts,shd->thd", probabilities, v_sequence
        )
    return output


def read_logits_probe_output(path: Path, *, expected_vocab_size: int) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"llama.cpp logits output is missing: {path}")
    if type(expected_vocab_size) is not int or expected_vocab_size <= 0:
        raise ValueError("expected_vocab_size must be a positive integer")
    payload = path.read_bytes()
    header_size = len(LOGITS_PROBE_MAGIC) + 8
    if len(payload) < header_size:
        raise ValueError("llama.cpp logits output is shorter than its header")
    if payload[: len(LOGITS_PROBE_MAGIC)] != LOGITS_PROBE_MAGIC:
        raise ValueError("llama.cpp logits output magic is invalid")
    stored_vocab_size = int.from_bytes(
        payload[len(LOGITS_PROBE_MAGIC) : header_size], "little"
    )
    if stored_vocab_size != expected_vocab_size:
        raise ValueError(
            "llama.cpp logits vocabulary size differs from the expected model vocabulary: "
            f"{stored_vocab_size} != {expected_vocab_size}"
        )
    expected_bytes = header_size + expected_vocab_size * np.dtype("<f4").itemsize
    if len(payload) != expected_bytes:
        raise ValueError(
            f"llama.cpp logits payload size must be {expected_bytes} bytes, got {len(payload)}"
        )
    logits = np.frombuffer(payload, dtype="<f4", offset=header_size).copy()
    if not np.isfinite(logits).all():
        raise FloatingPointError("llama.cpp logits contain NaN or Inf")
    return logits


def compare_logits(
    pytorch_logits: np.ndarray,
    llama_cpp_logits: np.ndarray,
    *,
    top_k: int = 10,
) -> dict[str, int | float | bool]:
    pytorch = np.asarray(pytorch_logits, dtype=np.float64)
    llama_cpp = np.asarray(llama_cpp_logits, dtype=np.float64)
    if pytorch.ndim != 1 or llama_cpp.ndim != 1 or pytorch.shape != llama_cpp.shape:
        raise ValueError("PyTorch and llama.cpp logits must be equal-length vectors")
    if pytorch.size < 2:
        raise ValueError("logit vectors must contain at least two vocabulary entries")
    if type(top_k) is not int or top_k <= 0 or top_k > pytorch.size:
        raise ValueError("top_k must be a positive integer no larger than the vocabulary")
    if not np.isfinite(pytorch).all() or not np.isfinite(llama_cpp).all():
        raise FloatingPointError("parity logits contain NaN or Inf")
    delta = llama_cpp - pytorch
    rmse = float(np.sqrt(np.mean(np.square(delta))))
    reference_rms = float(np.sqrt(np.mean(np.square(pytorch))))
    if reference_rms == 0.0:
        raise ValueError("PyTorch reference logits have zero RMS")
    denominator = float(np.linalg.norm(pytorch) * np.linalg.norm(llama_cpp))
    if denominator == 0.0 or not math.isfinite(denominator):
        raise ValueError("logit cosine denominator is zero or non-finite")
    cosine = float(np.dot(pytorch, llama_cpp) / denominator)
    pytorch_top = np.argpartition(pytorch, -top_k)[-top_k:]
    llama_top = np.argpartition(llama_cpp, -top_k)[-top_k:]
    pytorch_top1 = int(np.argmax(pytorch))
    llama_top1 = int(np.argmax(llama_cpp))
    return {
        "vocab_size": int(pytorch.size),
        "cosine_similarity": cosine,
        "rmse": rmse,
        "normalized_rmse": rmse / reference_rms,
        "max_absolute_error": float(np.max(np.abs(delta))),
        "pytorch_top1_id": pytorch_top1,
        "llama_cpp_top1_id": llama_top1,
        "top1_agreement": pytorch_top1 == llama_top1,
        "top_k": top_k,
        "top_k_overlap": int(np.intersect1d(pytorch_top, llama_top).size),
    }
