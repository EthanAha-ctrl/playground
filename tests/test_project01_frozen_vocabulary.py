#!/usr/bin/env python3

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from project01_frozen_vocabulary import (
    load_frozen_teacher_embedding,
    load_frozen_teacher_final_norm,
)
from project01_student_config import StudentArchitecture


def tiny_architecture() -> StudentArchitecture:
    return StudentArchitecture(
        layers=3,
        hidden_size=8,
        q_heads=2,
        local_kv_heads=1,
        full_kv_heads=1,
        local_head_dim=4,
        full_head_dim=8,
        intermediate_size=16,
        vocab_size=32,
        max_physical_tokens=16,
        short_max_sequence_tokens=8,
        sliding_window=4,
    )


def write_f32_gguf(path: Path, name: str, values: np.ndarray) -> None:
    encoded_name = name.encode("utf-8")
    header = b"".join(
        (
            b"GGUF",
            struct.pack("<IQQ", 3, 1, 0),
            struct.pack("<Q", len(encoded_name)),
            encoded_name,
            struct.pack("<I", 2),
            struct.pack("<QQ", values.shape[1], values.shape[0]),
            struct.pack("<IQ", 0, 0),
        )
    )
    header += bytes((-len(header)) % 32)
    path.write_bytes(header + values.astype("<f4", copy=False).tobytes())


def write_f32_vector_gguf(path: Path, name: str, values: np.ndarray) -> None:
    encoded_name = name.encode("utf-8")
    header = b"".join(
        (
            b"GGUF",
            struct.pack("<IQQ", 3, 1, 0),
            struct.pack("<Q", len(encoded_name)),
            encoded_name,
            struct.pack("<I", 1),
            struct.pack("<Q", values.shape[0]),
            struct.pack("<IQ", 0, 0),
        )
    )
    header += bytes((-len(header)) % 32)
    path.write_bytes(header + values.astype("<f4", copy=False).tobytes())


class FrozenVocabularyTests(unittest.TestCase):
    def test_loader_reads_teacher_final_norm_as_frozen_bf16(self) -> None:
        architecture = tiny_architecture()
        values = np.linspace(0.5, 1.5, 8, dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.gguf"
            write_f32_vector_gguf(path, "output_norm.weight", values)
            weight = load_frozen_teacher_final_norm(path, architecture, device="cpu")

        self.assertEqual(weight.shape, (8,))
        self.assertEqual(weight.dtype, torch.bfloat16)
        self.assertFalse(weight.requires_grad)
        torch.testing.assert_close(weight.float(), torch.from_numpy(values).bfloat16().float())

    def test_loader_reads_complete_embedding_as_frozen_bf16(self) -> None:
        architecture = tiny_architecture()
        values = np.arange(32 * 8, dtype=np.float32).reshape(32, 8) / 16
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.gguf"
            write_f32_gguf(path, "token_embd.weight", values)
            embedding = load_frozen_teacher_embedding(path, architecture, device="cpu")

        self.assertEqual(embedding.shape, (32, 8))
        self.assertEqual(embedding.dtype, torch.bfloat16)
        self.assertFalse(embedding.requires_grad)
        torch.testing.assert_close(embedding.float(), torch.from_numpy(values).bfloat16().float())

    def test_loader_rejects_wrong_embedding_shape(self) -> None:
        architecture = tiny_architecture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.gguf"
            write_f32_gguf(path, "token_embd.weight", np.zeros((31, 8), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "expected.*32.*8"):
                load_frozen_teacher_embedding(path, architecture, device="cpu")

    def test_loader_rejects_nonfinite_embedding(self) -> None:
        architecture = tiny_architecture()
        values = np.zeros((32, 8), dtype=np.float32)
        values[7, 3] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nan.gguf"
            write_f32_gguf(path, "token_embd.weight", values)
            with self.assertRaisesRegex(FloatingPointError, "NaN or Inf"):
                load_frozen_teacher_embedding(path, architecture, device="cpu")


if __name__ == "__main__":
    unittest.main()
