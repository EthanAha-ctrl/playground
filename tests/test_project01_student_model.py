#!/usr/bin/env python3

from __future__ import annotations

import unittest
from unittest import mock

import torch

from project01_student_config import StudentArchitecture
from project01_student_model import Project01Student, VarlenAttentionMetadata


def fake_varlen_attention(q, _k, v, _metadata, _window_size):
    groups = q.shape[1] // v.shape[1]
    return v.repeat_interleave(groups, dim=1)


class StudentModelTests(unittest.TestCase):
    def test_compiled_metadata_validation_does_not_read_offset_values(self) -> None:
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([5, 2], dtype=torch.int32),
            positions=torch.tensor([0, 1], dtype=torch.long),
            max_seqlen=2,
        )
        with self.assertRaisesRegex(ValueError, "start at zero"):
            metadata.validate(2)
        with mock.patch("torch.compiler.is_compiling", return_value=True):
            metadata.validate_for_model_forward(2)

    def test_tied_embedding_exact_parameter_count_and_pattern(self) -> None:
        model = Project01Student(StudentArchitecture(), attention_impl=fake_varlen_attention)
        self.assertIs(model.lm_head.weight, model.embedding.weight)
        self.assertTrue(model.embedding.weight.requires_grad)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 103_513_743)
        self.assertEqual(
            [block.attention_kind for block in model.blocks],
            ["sliding", "sliding", "full"] * 5,
        )
        self.assertTrue(
            all(block.layer_output_scale.shape == torch.Size([]) for block in model.blocks)
        )
        self.assertTrue(all(block.layer_output_scale.item() == 1.0 for block in model.blocks))

    def test_forward_returns_fifteen_taps_and_optional_logits(self) -> None:
        model = Project01Student(StudentArchitecture(), attention_impl=fake_varlen_attention)
        input_ids = torch.tensor([2, 4, 5, 2, 7], dtype=torch.long)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 3, 5], dtype=torch.int32),
            positions=torch.tensor([0, 1, 2, 0, 1], dtype=torch.long),
            max_seqlen=3,
        )
        output = model(input_ids, metadata, return_logits=True)
        self.assertEqual(set(output.layer_hidden), set(range(1, 16)))
        self.assertEqual(output.layer_hidden[1].shape, (5, 768))
        self.assertEqual(output.layer_hidden[15].shape, (5, 768))
        self.assertEqual(output.logits.shape, (5, 8000))
        no_logits = model(input_ids, metadata, return_logits=False)
        self.assertIsNone(no_logits.logits)

    def test_ffn_down_is_zero_and_attention_output_is_nonzero(self) -> None:
        model = Project01Student(StudentArchitecture(), attention_impl=fake_varlen_attention)
        for block in model.blocks:
            self.assertEqual(torch.count_nonzero(block.ffn.down.weight).item(), 0)
            self.assertGreater(torch.count_nonzero(block.attention.o_proj.weight).item(), 0)

    def test_attention_preparation_is_reused_by_forward(self) -> None:
        model = Project01Student(StudentArchitecture(), attention_impl=fake_varlen_attention)
        attention = model.blocks[0].attention
        hidden = torch.randn(5, 768, dtype=torch.bfloat16)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 3, 5], dtype=torch.int32),
            positions=torch.tensor([0, 1, 2, 0, 1], dtype=torch.long),
            max_seqlen=3,
        )
        _q, _k, value, window = attention.prepare_qkv(hidden, metadata)
        expected = attention.o_proj(value.repeat_interleave(2, dim=1).reshape(5, -1))
        torch.testing.assert_close(attention(hidden, metadata), expected)
        self.assertEqual(window, (1023, 0))

    def test_nonreentrant_block_checkpointing_preserves_outputs_and_gradients(self) -> None:
        architecture = StudentArchitecture(
            layers=3,
            hidden_size=8,
            q_heads=2,
            kv_heads=1,
            head_dim=4,
            intermediate_size=16,
            vocab_size=32,
            max_physical_tokens=16,
            raw_max_sequence_tokens=8,
            sliding_window=4,
        )
        model = Project01Student(architecture, attention_impl=fake_varlen_attention)
        input_ids = torch.tensor([2, 4, 5, 7], dtype=torch.long)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 4], dtype=torch.int32),
            positions=torch.arange(4, dtype=torch.long),
            max_seqlen=4,
        )

        ordinary = model(
            input_ids,
            metadata,
            return_logits=False,
            activation_checkpointing=False,
        )
        ordinary.final_hidden.float().square().sum().backward()
        ordinary_gradient = model.embedding.weight.grad.detach().clone()
        model.zero_grad(set_to_none=True)

        with mock.patch(
            "project01_student_model.checkpoint",
            wraps=__import__("project01_student_model").checkpoint,
        ) as checkpoint_call:
            checkpointed = model(
                input_ids,
                metadata,
                return_logits=False,
                activation_checkpointing=True,
            )
            checkpointed.final_hidden.float().square().sum().backward()

        torch.testing.assert_close(checkpointed.final_hidden, ordinary.final_hidden)
        torch.testing.assert_close(model.embedding.weight.grad, ordinary_gradient)
        self.assertEqual(checkpoint_call.call_count, 3)
        self.assertTrue(
            all(call.kwargs.get("use_reentrant") is False for call in checkpoint_call.call_args_list)
        )


if __name__ == "__main__":
    unittest.main()
