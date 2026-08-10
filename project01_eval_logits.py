#!/usr/bin/env python3
"""Strict full-vocabulary distribution metrics for Project01 evaluation."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch


@dataclasses.dataclass(frozen=True)
class DistributionMetrics:
    entropy: float
    top1_id: int


@torch.inference_mode()
def full_vocab_distribution_metrics(
    hidden: torch.Tensor,
    embedding: torch.Tensor,
    *,
    softcap: float = 30.0,
) -> DistributionMetrics:
    if not isinstance(hidden, torch.Tensor) or hidden.dtype != torch.float32:
        raise TypeError("evaluation hidden must be an FP32 tensor")
    if hidden.ndim != 1 or hidden.numel() == 0:
        raise ValueError("evaluation hidden must have shape [hidden_width]")
    if not isinstance(embedding, torch.Tensor) or embedding.dtype not in {
        torch.bfloat16,
        torch.float32,
    }:
        raise TypeError("evaluation embedding must be BF16 or FP32")
    if embedding.ndim != 2 or embedding.shape[0] < 2:
        raise ValueError("evaluation embedding must have shape [vocab, hidden_width]")
    if embedding.shape[1] != hidden.shape[0]:
        raise ValueError("evaluation hidden and embedding widths differ")
    if embedding.device != hidden.device:
        raise ValueError("evaluation hidden and embedding must share one device")
    if not isinstance(softcap, (int, float)) or isinstance(softcap, bool):
        raise TypeError("evaluation softcap must be numeric")
    softcap = float(softcap)
    if not math.isfinite(softcap) or softcap <= 0.0:
        raise ValueError("evaluation softcap must be finite and positive")
    if not bool(torch.isfinite(hidden).all().item()) or not bool(
        torch.isfinite(embedding).all().item()
    ):
        raise FloatingPointError("evaluation logit inputs contain NaN or Inf")
    logits = torch.mv(embedding.float(), hidden)
    logits = torch.tanh(logits / softcap) * softcap
    if not bool(torch.isfinite(logits).all().item()):
        raise FloatingPointError("evaluation logits contain NaN or Inf")
    log_probabilities = torch.log_softmax(logits, dim=0)
    probabilities = log_probabilities.exp()
    entropy_tensor = -(probabilities * log_probabilities).sum()
    if not bool(torch.isfinite(entropy_tensor).item()):
        raise FloatingPointError("evaluation entropy is NaN or Inf")
    top1_id = int(torch.argmax(logits).item())
    if top1_id < 0 or top1_id >= embedding.shape[0]:
        raise RuntimeError("evaluation top-1 token is outside the vocabulary")
    return DistributionMetrics(
        entropy=float(entropy_tensor.item()),
        top1_id=top1_id,
    )


def select_fixed_prompts(
    rows: Sequence[Mapping[str, Any]],
    prompt_ids: Sequence[int] | None,
) -> list[dict[str, Any]]:
    normalized_rows = [dict(row) for row in rows]
    row_map = {row.get("id"): row for row in normalized_rows}
    if len(row_map) != len(normalized_rows) or any(type(key) is not int for key in row_map):
        raise ValueError("fixed evaluation prompt IDs must be unique integers")
    if prompt_ids is None:
        return normalized_rows
    normalized_ids = list(prompt_ids)
    if any(type(prompt_id) is not int for prompt_id in normalized_ids):
        raise TypeError("requested prompt IDs must be integers")
    if len(set(normalized_ids)) != len(normalized_ids):
        raise ValueError("requested prompt IDs contain a duplicate")
    unknown = [prompt_id for prompt_id in normalized_ids if prompt_id not in row_map]
    if unknown:
        raise ValueError(f"requested prompt IDs are unknown: {unknown}")
    if not normalized_ids:
        raise ValueError("requested prompt IDs must not be empty")
    return [row_map[prompt_id] for prompt_id in normalized_ids]
