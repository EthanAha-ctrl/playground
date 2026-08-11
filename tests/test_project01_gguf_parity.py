from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from project01_gguf_parity import (
    compare_logits,
    eager_reference_attention,
    read_logits_probe_output,
)
from project01_student_model import VarlenAttentionMetadata


class Project01GGUFParityTests(unittest.TestCase):
    def test_eager_reference_attention_is_causal_and_isolates_sequences(self) -> None:
        q = torch.ones((4, 1, 1), dtype=torch.float32)
        k = torch.ones((4, 1, 1), dtype=torch.float32)
        v = torch.tensor([1.0, 3.0, 10.0, 14.0], dtype=torch.float32).view(4, 1, 1)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 2, 4], dtype=torch.int32),
            positions=torch.tensor([0, 1, 0, 1], dtype=torch.long),
            max_seqlen=2,
        )

        output = eager_reference_attention(q, k, v, metadata, (-1, -1))

        torch.testing.assert_close(
            output[:, 0, 0],
            torch.tensor([1.0, 2.0, 10.0, 12.0]),
        )

    def test_eager_reference_attention_applies_left_window(self) -> None:
        q = torch.ones((3, 1, 1), dtype=torch.float32)
        k = torch.ones((3, 1, 1), dtype=torch.float32)
        v = torch.tensor([1.0, 3.0, 9.0], dtype=torch.float32).view(3, 1, 1)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 3], dtype=torch.int32),
            positions=torch.arange(3, dtype=torch.long),
            max_seqlen=3,
        )

        output = eager_reference_attention(q, k, v, metadata, (1, 0))

        torch.testing.assert_close(
            output[:, 0, 0],
            torch.tensor([1.0, 2.0, 6.0]),
        )

    def test_compare_logits_uses_complete_vectors_and_reports_topk_overlap(self) -> None:
        pytorch = np.array([0.0, 1.0, 3.0, -2.0], dtype=np.float32)
        llama = np.array([0.0, 1.1, 2.9, -2.0], dtype=np.float32)

        metrics = compare_logits(pytorch, llama, top_k=2)

        self.assertEqual(metrics["vocab_size"], 4)
        self.assertEqual(metrics["pytorch_top1_id"], 2)
        self.assertEqual(metrics["llama_cpp_top1_id"], 2)
        self.assertEqual(metrics["top_k_overlap"], 2)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(0.02 / 4), places=7)

    def test_probe_reader_rejects_truncated_full_vocabulary_logits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "logits.bin"
            path.write_bytes(b"P01LOGIT" + (4).to_bytes(8, "little") + np.ones(3, dtype=np.float32).tobytes())

            with self.assertRaisesRegex(ValueError, "payload size"):
                read_logits_probe_output(path, expected_vocab_size=4)

    def test_probe_reader_accepts_exact_little_endian_f32_payload(self) -> None:
        expected = np.array([1.5, -2.0, 0.25], dtype="<f4")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "logits.bin"
            path.write_bytes(
                b"P01LOGIT" + (3).to_bytes(8, "little") + expected.tobytes()
            )

            actual = read_logits_probe_output(path, expected_vocab_size=3)

        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
