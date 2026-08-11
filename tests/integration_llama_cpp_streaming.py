from __future__ import annotations

import unittest

import numpy as np
import torch

from gguf_reader import GGUFReader
from llama_cpp_gemma4_teacher import (
    DEFAULT_MODEL_PATH,
    LlamaCppGemma4Teacher,
)


@unittest.skipUnless(
    torch.cuda.is_available() and DEFAULT_MODEL_PATH.is_file(),
    "local CUDA teacher model is required",
)
class DirectHiddenIntegrationTests(unittest.TestCase):
    def test_layer30_is_pre_norm_and_final_hidden_is_post_norm(self) -> None:
        token_ids = [2, 105, 107, 9259, 236881, 106, 105, 108, 107]
        with LlamaCppGemma4Teacher(
            n_ctx=16,
            n_batch=16,
            n_ubatch=16,
        ) as teacher:
            buffers = teacher.distillation_buffers_for_tokens(
                token_ids,
                hidden_layer_numbers=[30],
                return_final_hidden_states=True,
            )
            pre_norm = buffers.hidden_states[30]
            post_norm = buffers.final_hidden

        scale_values = GGUFReader(DEFAULT_MODEL_PATH, max_array_values=0).read_tensor(
            "output_norm.weight",
            dtype=np.float32,
        )
        scale = torch.from_numpy(scale_values).to(device=pre_norm.device)
        expected = pre_norm * torch.rsqrt(pre_norm.square().mean(dim=-1, keepdim=True) + 1e-6)
        expected = expected * scale
        self.assertFalse(torch.equal(pre_norm, post_norm))
        torch.testing.assert_close(post_norm, expected, rtol=2e-4, atol=2e-4)

    def test_document_isolated_packed_hidden_matches_separate_execution(self) -> None:
        document_a = [2, 105, 107, 9259]
        changed_document_a = [2, 106, 108, 107]
        document_b = [2, 236881, 106]
        packed = document_a + document_b
        positions = [0, 1, 2, 3, 0, 1, 2]
        sequence_ids = [0, 0, 0, 0, 1, 1, 1]
        with LlamaCppGemma4Teacher(
            n_ctx=16,
            n_batch=8,
            n_ubatch=8,
            n_seq_max=2,
        ) as teacher:
            packed_hidden = teacher._hidden_batch_chunk_cuda(
                packed,
                positions,
                sequence_ids,
                clear_kv=True,
                hidden_layer_numbers=[2],
            ).hidden_states[2]
            separate_a = teacher.distillation_buffers_for_tokens(
                document_a, hidden_layer_numbers=[2]
            ).hidden_states[2]
            separate_b = teacher.distillation_buffers_for_tokens(
                document_b, hidden_layer_numbers=[2]
            ).hidden_states[2]
            changed_packed_hidden = teacher._hidden_batch_chunk_cuda(
                changed_document_a + document_b,
                positions,
                sequence_ids,
                clear_kv=True,
                hidden_layer_numbers=[2],
            ).hidden_states[2]

        separate = torch.cat((separate_a, separate_b), dim=1)
        drift = (packed_hidden - separate).float()
        self.assertLess(float(drift.norm() / separate.float().norm()), 0.02)
        self.assertLess(float(drift.abs().max()), 1.0)
        torch.testing.assert_close(
            changed_packed_hidden[:, len(document_a) :],
            packed_hidden[:, len(document_a) :],
        )


if __name__ == "__main__":
    unittest.main()
