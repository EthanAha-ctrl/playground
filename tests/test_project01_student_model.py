#!/usr/bin/env python3

from __future__ import annotations

import math
import unittest
from unittest import mock

import torch

from project01_student_config import StudentArchitecture
from project01_student_model import (
    Project01Student,
    VarlenAttentionMetadata,
    build_student,
    xformers_cutlass_varlen,
)


def fake_varlen_attention(q, _k, v, _metadata, _window_size):
    groups = q.shape[1] // v.shape[1]
    return v.repeat_interleave(groups, dim=1)


def tiny_architecture(*, layers: int = 3) -> StudentArchitecture:
    return StudentArchitecture(
        layers=layers,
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


def frozen_embedding(architecture: StudentArchitecture) -> torch.Tensor:
    return torch.randn(
        architecture.vocab_size,
        architecture.hidden_size,
        dtype=torch.bfloat16,
    )


def fake_attention_kwargs() -> dict[str, object]:
    return {
        "sliding_attention_impl": fake_varlen_attention,
        "full_attention_impl": fake_varlen_attention,
    }


class StudentModelTests(unittest.TestCase):
    def test_build_student_copies_and_freezes_teacher_final_norm(self) -> None:
        architecture = tiny_architecture()
        final_norm_weight = torch.linspace(
            0.5,
            1.5,
            architecture.hidden_size,
            dtype=torch.bfloat16,
        )
        model = build_student(
            architecture,
            frozen_embedding=frozen_embedding(architecture),
            frozen_final_norm_weight=final_norm_weight,
            device="cpu",
        )
        torch.testing.assert_close(model.final_norm.weight, final_norm_weight)
        self.assertFalse(model.final_norm.weight.requires_grad)

    def test_forward_prefix14_stops_before_tail(self) -> None:
        architecture = tiny_architecture(layers=15)
        model = Project01Student(
            architecture,
            frozen_embedding=frozen_embedding(architecture),
            **fake_attention_kwargs(),
        )

        class AddOne(torch.nn.Module):
            def forward(self, hidden, _metadata):
                return hidden + 1

        class ForbiddenTail(torch.nn.Module):
            def forward(self, *_args):
                raise AssertionError("prefix forward evaluated a tail block")

        model.blocks = torch.nn.ModuleList(AddOne() for _ in range(14))
        model.tail_blocks = torch.nn.ModuleList([ForbiddenTail(), ForbiddenTail()])
        input_ids = torch.tensor([1, 2], dtype=torch.long)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
            positions=torch.arange(2, dtype=torch.long),
            max_seqlen=2,
        )
        embedded = model.embedding(input_ids) * math.sqrt(architecture.hidden_size)

        actual = model.forward_prefix14(input_ids, metadata)

        torch.testing.assert_close(actual, embedded + 14)

    def test_semantic_layer_15_expands_to_sliding_then_full_tail(self) -> None:
        architecture = tiny_architecture(layers=15)
        model = Project01Student(
            architecture,
            frozen_embedding=frozen_embedding(architecture),
            **fake_attention_kwargs(),
        )

        self.assertEqual(len(model.blocks), 14)
        self.assertEqual(
            [block.attention_kind for block in model.tail_blocks],
            ["sliding", "full"],
        )

    def test_tail_shared_ffn_uses_inner_and_combined_post_norms(self) -> None:
        architecture = tiny_architecture(layers=15)
        model = Project01Student(
            architecture,
            frozen_embedding=frozen_embedding(architecture),
            **fake_attention_kwargs(),
        )
        block = model.tail_blocks[0]

        self.assertTrue(hasattr(block, "shared_post_ffn_norm"))
        self.assertTrue(hasattr(block, "combined_post_ffn_norm"))

        class ZeroAttention(torch.nn.Module):
            def forward(self, x, _metadata):
                return torch.zeros_like(x)

        class Multiply(torch.nn.Module):
            def __init__(self, factor: float) -> None:
                super().__init__()
                self.factor = factor

            def forward(self, x):
                return x * self.factor

        block.pre_attention_norm = torch.nn.Identity()
        block.attention = ZeroAttention()
        block.post_attention_norm = torch.nn.Identity()
        block.pre_ffn_norm = torch.nn.Identity()
        block.ffn = Multiply(2.0)
        block.shared_post_ffn_norm = Multiply(3.0)
        block.combined_post_ffn_norm = Multiply(5.0)
        with torch.no_grad():
            block.layer_output_scale.fill_(1.0)
        hidden = torch.ones(2, architecture.hidden_size, dtype=torch.bfloat16)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
            positions=torch.arange(2, dtype=torch.long),
            max_seqlen=2,
        )

        torch.testing.assert_close(block(hidden, metadata), hidden * 31.0)

    def test_tail_retraining_freezes_prefix_only(self) -> None:
        architecture = tiny_architecture(layers=15)
        model = Project01Student(
            architecture,
            frozen_embedding=frozen_embedding(architecture),
            **fake_attention_kwargs(),
        )

        model.freeze_prefix_for_tail_retraining()

        self.assertTrue(model.blocks)
        self.assertTrue(
            all(not parameter.requires_grad for block in model.blocks for parameter in block.parameters())
        )
        self.assertTrue(
            all(parameter.requires_grad for block in model.tail_blocks for parameter in block.parameters())
        )
        self.assertTrue(
            all(not parameter.requires_grad for parameter in model.final_norm.parameters())
        )

    def test_xformers_full_attention_rejects_non_full_window(self) -> None:
        tensor = torch.empty(2, 1, 4, dtype=torch.bfloat16)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
            positions=torch.arange(2, dtype=torch.long),
            max_seqlen=2,
        )
        with self.assertRaisesRegex(ValueError, "full causal"):
            xformers_cutlass_varlen(tensor, tensor, tensor, metadata, (1, 0))

    def test_xformers_full_attention_requires_cuda_bf16(self) -> None:
        tensor = torch.empty(2, 1, 4, dtype=torch.bfloat16)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
            positions=torch.arange(2, dtype=torch.long),
            max_seqlen=2,
        )
        with self.assertRaisesRegex(RuntimeError, "CUDA BF16"):
            xformers_cutlass_varlen(tensor, tensor, tensor, metadata, (-1, -1))

    def test_attention_dispatches_by_layer_kind(self) -> None:
        architecture = tiny_architecture()
        calls: list[str] = []

        def sliding_attention(q, _k, v, _metadata, _window_size):
            calls.append("sliding")
            return v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)

        def full_attention(q, _k, v, _metadata, _window_size):
            calls.append("full")
            return v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)

        model = Project01Student(
            architecture,
            frozen_embedding=frozen_embedding(architecture),
            sliding_attention_impl=sliding_attention,
            full_attention_impl=full_attention,
        )
        input_ids = torch.tensor([2, 4, 5], dtype=torch.long)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 3], dtype=torch.int32),
            positions=torch.arange(3, dtype=torch.long),
            max_seqlen=3,
        )

        model(input_ids, metadata)

        self.assertEqual(calls, ["sliding", "sliding", "full"])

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

    def test_production_trainable_parameter_count_excludes_frozen_vocabulary(self) -> None:
        architecture = StudentArchitecture()
        with torch.device("meta"):
            vocabulary = torch.empty(
                architecture.vocab_size,
                architecture.hidden_size,
                dtype=torch.bfloat16,
            )
            model = Project01Student(
                architecture,
                frozen_embedding=vocabulary,
                **fake_attention_kwargs(),
            )

        # Fourteen prefix blocks plus the teacher-faithful sliding/full tail.
        # Each tail block adds a fifth RMSNorm for the shared-path inner post norm.
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 925_829_904)
        self.assertTrue(
            all(parameter.dtype == torch.bfloat16 for parameter in model.parameters())
        )
        self.assertNotIn("embedding.weight", dict(model.named_parameters()))
        self.assertNotIn("embedding.weight", model.state_dict())
        self.assertEqual(
            [block.attention_kind for block in model.blocks],
            (["sliding", "sliding", "full"] * 4) + ["sliding", "sliding"],
        )
        self.assertEqual(
            [block.attention_kind for block in model.tail_blocks],
            ["sliding", "full"],
        )

    def test_attention_uses_kind_specific_kv_heads_and_head_dimensions(self) -> None:
        architecture = tiny_architecture()
        model = Project01Student(
            architecture,
            frozen_embedding=frozen_embedding(architecture),
            **fake_attention_kwargs(),
        )
        sliding = model.blocks[0].attention
        full = model.blocks[2].attention
        self.assertEqual(sliding.q_proj.out_features, 8)
        self.assertEqual(sliding.k_proj.out_features, 4)
        self.assertEqual(sliding.o_proj.in_features, 8)
        self.assertEqual(full.q_proj.out_features, 16)
        self.assertEqual(full.k_proj.out_features, 8)
        self.assertEqual(full.o_proj.in_features, 16)

    def test_forward_returns_layer_taps_and_skips_logits_by_default(self) -> None:
        architecture = tiny_architecture(layers=15)
        vocabulary = frozen_embedding(architecture)
        model = Project01Student(
            architecture,
            frozen_embedding=vocabulary,
            **fake_attention_kwargs(),
        )
        with torch.no_grad():
            model.final_norm.weight.copy_(
                torch.linspace(0.5, 1.5, architecture.hidden_size, dtype=torch.bfloat16)
            )
        input_ids = torch.tensor([2, 4, 5, 2, 7], dtype=torch.long)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 3, 5], dtype=torch.int32),
            positions=torch.tensor([0, 1, 2, 0, 1], dtype=torch.long),
            max_seqlen=3,
        )
        output = model(input_ids, metadata)
        self.assertEqual(set(output.layer_hidden), set(range(1, 16)))
        self.assertEqual(output.layer_hidden[1].shape, (5, 8))
        self.assertEqual(output.layer_hidden[15].shape, (5, 8))
        self.assertIsNot(output.layer_hidden[15], output.final_hidden)
        torch.testing.assert_close(
            output.final_hidden,
            model.final_norm(output.layer_hidden[15]),
        )
        self.assertFalse(torch.equal(output.layer_hidden[15], output.final_hidden))
        self.assertIsNone(output.logits)
        self.assertIs(model.embedding.weight, vocabulary)
        self.assertFalse(model.embedding.weight.requires_grad)
        self.assertEqual(model.embedding.weight.dtype, torch.bfloat16)

        generated = model(input_ids[-1:], VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 1], dtype=torch.int32),
            positions=torch.tensor([0], dtype=torch.long),
            max_seqlen=1,
        ), return_logits=True)
        self.assertEqual(generated.logits.shape, (1, 32))

    def test_frozen_embedding_contract_fails_loudly(self) -> None:
        architecture = tiny_architecture()
        with self.assertRaisesRegex(ValueError, "shape"):
            Project01Student(
                architecture,
                frozen_embedding=torch.empty(31, 8, dtype=torch.bfloat16),
                **fake_attention_kwargs(),
            )
        with self.assertRaisesRegex(TypeError, "BF16"):
            Project01Student(
                architecture,
                frozen_embedding=torch.empty(32, 8, dtype=torch.float32),
                **fake_attention_kwargs(),
            )
        trainable = torch.empty(32, 8, dtype=torch.bfloat16, requires_grad=True)
        with self.assertRaisesRegex(ValueError, "requires_grad"):
            Project01Student(
                architecture,
                frozen_embedding=trainable,
                **fake_attention_kwargs(),
            )

    def test_ffn_down_is_zero_and_other_matrices_are_nonzero(self) -> None:
        architecture = tiny_architecture()
        model = Project01Student(
            architecture,
            frozen_embedding=frozen_embedding(architecture),
            **fake_attention_kwargs(),
        )
        for block in model.blocks:
            self.assertEqual(torch.count_nonzero(block.ffn.down.weight).item(), 0)
            self.assertGreater(torch.count_nonzero(block.ffn.gate.weight).item(), 0)
            self.assertGreater(torch.count_nonzero(block.ffn.up.weight).item(), 0)
            self.assertGreater(torch.count_nonzero(block.attention.q_proj.weight).item(), 0)
            self.assertGreater(torch.count_nonzero(block.attention.k_proj.weight).item(), 0)
            self.assertGreater(torch.count_nonzero(block.attention.v_proj.weight).item(), 0)
            self.assertGreater(torch.count_nonzero(block.attention.o_proj.weight).item(), 0)
            self.assertEqual(block.layer_output_scale.item(), 1.0)

    def test_attention_preparation_is_reused_by_forward(self) -> None:
        architecture = tiny_architecture()
        model = Project01Student(
            architecture,
            frozen_embedding=frozen_embedding(architecture),
            **fake_attention_kwargs(),
        )
        attention = model.blocks[0].attention
        hidden = torch.randn(5, 8, dtype=torch.bfloat16)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 3, 5], dtype=torch.int32),
            positions=torch.tensor([0, 1, 2, 0, 1], dtype=torch.long),
            max_seqlen=3,
        )
        _q, _k, value, window = attention.prepare_qkv(hidden, metadata)
        expected = attention.o_proj(value.repeat_interleave(2, dim=1).reshape(5, -1))
        torch.testing.assert_close(attention(hidden, metadata), expected)
        self.assertEqual(window, (3, 0))

    def test_nonreentrant_block_checkpointing_preserves_outputs_and_gradients(self) -> None:
        architecture = tiny_architecture()
        vocabulary = frozen_embedding(architecture)
        model = Project01Student(
            architecture,
            frozen_embedding=vocabulary,
            **fake_attention_kwargs(),
        )
        input_ids = torch.tensor([2, 4, 5, 7], dtype=torch.long)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 4], dtype=torch.int32),
            positions=torch.arange(4, dtype=torch.long),
            max_seqlen=4,
        )

        ordinary = model(input_ids, metadata, activation_checkpointing=False)
        ordinary.final_hidden.float().square().sum().backward()
        ordinary_gradient = model.blocks[0].attention.v_proj.weight.grad.detach().clone()
        model.zero_grad(set_to_none=True)

        with mock.patch(
            "project01_student_model.checkpoint",
            wraps=__import__("project01_student_model").checkpoint,
        ) as checkpoint_call:
            checkpointed = model(input_ids, metadata, activation_checkpointing=True)
            checkpointed.final_hidden.float().square().sum().backward()

        torch.testing.assert_close(checkpointed.final_hidden, ordinary.final_hidden)
        torch.testing.assert_close(
            model.blocks[0].attention.v_proj.weight.grad,
            ordinary_gradient,
        )
        self.assertEqual(checkpoint_call.call_count, 3)
        self.assertTrue(
            all(call.kwargs.get("use_reentrant") is False for call in checkpoint_call.call_args_list)
        )


if __name__ == "__main__":
    unittest.main()
