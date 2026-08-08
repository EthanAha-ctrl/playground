#!/usr/bin/env python3

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import torch

from gguf_reader import GGUFReader
from project01_teacher_logits import (
    load_tokenizer_mappings,
    teacher_logits_8k,
    teacher_logit_parity,
)


TOKENIZER_DIR = Path("artifacts/project01/tokenizer")
GGUF = Path(
    "/mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/"
    "gemma-4-26B-A4B-it-QAT-Q4_0.gguf"
)


class TeacherLogitTests(unittest.TestCase):
    def test_mapping_artifacts_are_exact_partial_inverses(self) -> None:
        new_to_gemma, gemma_to_new = load_tokenizer_mappings(TOKENIZER_DIR)
        self.assertEqual(new_to_gemma.shape, (8000,))
        self.assertEqual(gemma_to_new.shape, (262144,))
        np.testing.assert_array_equal(gemma_to_new[new_to_gemma], np.arange(8000))
        self.assertEqual(np.count_nonzero(gemma_to_new == -1), 254144)

    @unittest.skipUnless(GGUF.is_file(), "teacher GGUF is required")
    def test_q6_row_reader_preserves_requested_order(self) -> None:
        reader = GGUFReader(GGUF, max_array_values=0)
        rows = reader.read_tensor_rows("token_embd.weight", [7, 0, 7], dtype=np.float32)
        self.assertEqual(rows.shape, (3, 2816))
        np.testing.assert_array_equal(rows[0], rows[2])
        self.assertFalse(np.array_equal(rows[0], rows[1]))

    def test_direct_eight_k_logits_equal_full_gather(self) -> None:
        hidden = torch.randn(7, 11, dtype=torch.float32)
        embedding = torch.randn(19, 11, dtype=torch.float32)
        mapping = torch.tensor([0, 3, 7, 18])
        direct = teacher_logits_8k(hidden, embedding[mapping], apply_softcap=False)
        gathered = (hidden @ embedding.T)[:, mapping]
        report = teacher_logit_parity(direct, gathered)
        torch.testing.assert_close(direct, gathered)
        self.assertEqual(report.argmax_agreement, 1.0)
        self.assertEqual(report.max_abs_error, 0.0)

    def test_mapping_loader_rejects_drift(self) -> None:
        mapping = json.loads((TOKENIZER_DIR / "gemma_to_new.json").read_text())
        self.assertEqual(mapping[6], -1)


if __name__ == "__main__":
    unittest.main()
