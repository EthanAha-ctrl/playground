#!/usr/bin/env python3
"""Frozen full Gemma vocabulary used by the Project01 student."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gguf_reader import GGUFReader
from project01_student_config import StudentArchitecture


class FrozenVocabulary(nn.Module):
    """Embedding lookup backed by one frozen, non-checkpointed teacher table."""

    def __init__(self, weight: torch.Tensor, architecture: StudentArchitecture) -> None:
        super().__init__()
        expected_shape = (architecture.vocab_size, architecture.hidden_size)
        if weight.shape != expected_shape:
            raise ValueError(
                f"frozen embedding shape must be {expected_shape}, got {tuple(weight.shape)}"
            )
        if weight.dtype != torch.bfloat16:
            raise TypeError(f"frozen embedding must be BF16, got {weight.dtype}")
        if weight.requires_grad:
            raise ValueError("frozen embedding must have requires_grad=False")
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.weight)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.shape[-1] != self.weight.shape[1]:
            raise ValueError(
                "hidden width must match frozen embedding width: "
                f"{hidden.shape[-1]} != {self.weight.shape[1]}"
            )
        return F.linear(hidden.float(), self.weight.float())


def load_frozen_teacher_embedding(
    gguf_path: Path,
    architecture: StudentArchitecture,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Load and dequantize the complete GGUF token embedding table as frozen BF16."""
    path = Path(gguf_path)
    if not path.is_file():
        raise FileNotFoundError(f"teacher GGUF is missing: {path}")
    reader = GGUFReader(path, max_array_values=0)
    if "token_embd.weight" not in reader.tensor_map:
        raise KeyError(f"teacher GGUF has no token_embd.weight tensor: {path}")
    values = reader.read_tensor("token_embd.weight", dtype=np.float32)
    expected_shape = (architecture.vocab_size, architecture.hidden_size)
    if values.shape != expected_shape:
        raise ValueError(
            "teacher token_embd.weight has an unexpected shape; "
            f"expected {expected_shape}, got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise FloatingPointError("teacher token_embd.weight contains NaN or Inf")
    embedding = torch.from_numpy(values).to(
        device=torch.device(device),
        dtype=torch.bfloat16,
    )
    embedding.requires_grad_(False)
    return embedding


def load_frozen_teacher_final_norm(
    gguf_path: Path,
    architecture: StudentArchitecture,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Load the teacher output RMSNorm scale as a frozen BF16 vector."""
    path = Path(gguf_path)
    if not path.is_file():
        raise FileNotFoundError(f"teacher GGUF is missing: {path}")
    reader = GGUFReader(path, max_array_values=0)
    tensor_name = "output_norm.weight"
    if tensor_name not in reader.tensor_map:
        raise KeyError(f"teacher GGUF has no {tensor_name} tensor: {path}")
    values = reader.read_tensor(tensor_name, dtype=np.float32)
    expected_shape = (architecture.hidden_size,)
    if values.shape != expected_shape:
        raise ValueError(
            "teacher output_norm.weight has an unexpected shape; "
            f"expected {expected_shape}, got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise FloatingPointError("teacher output_norm.weight contains NaN or Inf")
    weight = torch.from_numpy(values).to(
        device=torch.device(device),
        dtype=torch.bfloat16,
    )
    weight.requires_grad_(False)
    return weight
