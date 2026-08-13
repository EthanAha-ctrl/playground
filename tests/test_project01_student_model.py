#!/usr/bin/env python3

from __future__ import annotations

import dataclasses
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


def tiny_architecture(*, layers: int = 12) -> StudentArchitecture:
    kwargs: dict[str, object] = {
        "layers": layers,
        "hidden_size": 8,
        "q_heads": 2,
        "local_kv_heads": 1,
        "full_kv_heads": 1,
        "local_head_dim": 4,
        "full_head_dim": 8,
        "intermediate_size": 16,
        "vocab_size": 32,
        "max_physical_tokens": 16,
        "short_max_sequence_tokens": 8,
        "sliding_window": 4,
    }
    architecture_fields = {field.name for field in dataclasses.fields(StudentArchitecture)}
    if "attention_pattern" in architecture_fields:
        kwargs["attention_pattern"] = ("KDA", "KDA", "KDA", "MLA")
    if "attention_groups" in architecture_fields:
        kwargs["attention_groups"] = 3
    return StudentArchitecture(**kwargs)


def frozen_vocabulary_tables(
    architecture: StudentArchitecture,
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (architecture.vocab_size, architecture.hidden_size)
    values = torch.arange(
        architecture.vocab_size * architecture.hidden_size,
        dtype=torch.float32,
    ).reshape(shape)
    input_embedding = values.to(torch.bfloat16)
    lm_head = (-values - 1.0).to(torch.bfloat16)
    if torch.equal(input_embedding, lm_head):
        raise AssertionError("Ling vocabulary fixtures must contain different values")
    if (
        input_embedding.untyped_storage().data_ptr()
        == lm_head.untyped_storage().data_ptr()
    ):
        raise AssertionError("Ling vocabulary fixtures must use independent storage")
    return input_embedding, lm_head


def project01_student(
    architecture: StudentArchitecture,
    *,
    frozen_embedding: torch.Tensor | None = None,
    frozen_lm_head: torch.Tensor | None = None,
    **kwargs: object,
) -> Project01Student:
    if frozen_embedding is None or frozen_lm_head is None:
        if frozen_embedding is not None or frozen_lm_head is not None:
            raise AssertionError("Ling student tests must provide both vocabulary tables")
        frozen_embedding, frozen_lm_head = frozen_vocabulary_tables(architecture)
    try:
        return Project01Student(
            architecture,
            frozen_embedding=frozen_embedding,
            frozen_lm_head=frozen_lm_head,
            **kwargs,
        )
    except TypeError as exc:
        if "frozen_lm_head" in str(exc):
            raise AssertionError(
                f"Ling student frozen LM-head interface is missing: {exc}"
            ) from exc
        raise


def build_ling_student(
    architecture: StudentArchitecture,
    *,
    frozen_embedding: torch.Tensor,
    frozen_lm_head: torch.Tensor,
    frozen_final_norm_weight: torch.Tensor,
    device: torch.device | str,
) -> Project01Student:
    try:
        return build_student(
            architecture,
            frozen_embedding=frozen_embedding,
            frozen_lm_head=frozen_lm_head,
            frozen_final_norm_weight=frozen_final_norm_weight,
            device=device,
        )
    except TypeError as exc:
        if "frozen_lm_head" in str(exc):
            raise AssertionError(
                f"Ling build_student frozen LM-head interface is missing: {exc}"
            ) from exc
        raise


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
        input_embedding, lm_head = frozen_vocabulary_tables(architecture)
        model = build_ling_student(
            architecture,
            frozen_embedding=input_embedding,
            frozen_lm_head=lm_head,
            frozen_final_norm_weight=final_norm_weight,
            device="cpu",
        )
        torch.testing.assert_close(model.final_norm.weight, final_norm_weight)
        self.assertFalse(model.final_norm.weight.requires_grad)
        self.assertTrue(
            all(
                parameter.requires_grad
                for block in model.blocks
                for parameter in block.ffn.parameters()
            )
        )

    def test_student_has_twelve_blocks_with_three_to_one_kda_mla_pattern(self) -> None:
        architecture = tiny_architecture()
        self.assertEqual(
            getattr(architecture, "attention_pattern", None),
            ("KDA", "KDA", "KDA", "MLA"),
            "Ling student architecture must declare the KDA/KDA/KDA/MLA pattern",
        )
        self.assertEqual(
            getattr(architecture, "attention_groups", None),
            3,
            "Ling student architecture must declare exactly three attention groups",
        )
        model = project01_student(
            architecture,
            **fake_attention_kwargs(),
        )

        self.assertEqual(len(model.blocks), 12)
        self.assertEqual(
            [block.attention_kind for block in model.blocks],
            ["KDA", "KDA", "KDA", "MLA"] * 3,
        )
        self.assertFalse(hasattr(model, "tail_blocks"))

    def test_block_router_input_is_after_attention_residual_before_ffn_norm(self) -> None:
        architecture = tiny_architecture()
        model = project01_student(
            architecture,
            **fake_attention_kwargs(),
        )

        class Multiply(torch.nn.Module):
            def __init__(self, factor: float) -> None:
                super().__init__()
                self.factor = factor

            def forward(self, x):
                return x * self.factor

        class MultiplyAttention(torch.nn.Module):
            def forward(self, x, _metadata):
                return x * 2.0

        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
            positions=torch.arange(2, dtype=torch.long),
            max_seqlen=2,
        )
        hidden = torch.ones(2, architecture.hidden_size, dtype=torch.bfloat16)
        for block in (model.blocks[0], model.blocks[11]):
            block.pre_attention_norm = torch.nn.Identity()
            block.attention = MultiplyAttention()
            block.post_attention_norm = Multiply(3.0)
            block.pre_ffn_norm = Multiply(5.0)
            block.ffn = Multiply(7.0)
            block.post_ffn_norm = torch.nn.Identity()
            with torch.no_grad():
                block.layer_output_scale.fill_(1.0)

            output, router_input = block.forward_with_router_input(hidden, metadata)

            torch.testing.assert_close(router_input, hidden * 7.0)
            torch.testing.assert_close(output, hidden * 252.0)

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

        def kda_attention(q, _k, v, _metadata, _window_size):
            calls.append("KDA")
            return v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)

        def mla_attention(q, _k, v, _metadata, _window_size):
            calls.append("MLA")
            return v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)

        model = project01_student(
            architecture,
            sliding_attention_impl=kda_attention,
            full_attention_impl=mla_attention,
        )
        input_ids = torch.tensor([2, 4, 5], dtype=torch.long)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 3], dtype=torch.int32),
            positions=torch.arange(3, dtype=torch.long),
            max_seqlen=3,
        )

        model(input_ids, metadata)

        self.assertEqual(calls, ["KDA", "KDA", "KDA", "MLA"] * 3)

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

    def test_production_trainable_parameters_exclude_both_vocabulary_tables(
        self,
    ) -> None:
        architecture = StudentArchitecture()
        expected_shape = (architecture.vocab_size, architecture.hidden_size)
        with torch.device("meta"):
            input_embedding = torch.empty(expected_shape, dtype=torch.bfloat16)
            lm_head = torch.empty(expected_shape, dtype=torch.bfloat16)
            model = project01_student(
                architecture,
                frozen_embedding=input_embedding,
                frozen_lm_head=lm_head,
                **fake_attention_kwargs(),
            )

        self.assertFalse(
            any(
                parameter.requires_grad and tuple(parameter.shape) == expected_shape
                for parameter in model.parameters()
            )
        )

    def test_untied_frozen_lm_head_makes_logits_independently_of_embedding(
        self,
    ) -> None:
        architecture = tiny_architecture()
        input_embedding = torch.zeros(
            architecture.vocab_size,
            architecture.hidden_size,
            dtype=torch.bfloat16,
        )
        input_embedding[3] = torch.arange(
            1,
            architecture.hidden_size + 1,
            dtype=torch.bfloat16,
        )
        lm_head = (
            torch.arange(
                architecture.vocab_size * architecture.hidden_size,
                dtype=torch.float32,
            )
            .reshape(architecture.vocab_size, architecture.hidden_size)
            .to(torch.bfloat16)
        )
        model = project01_student(
            architecture,
            frozen_embedding=input_embedding,
            frozen_lm_head=lm_head,
            **fake_attention_kwargs(),
        )

        expected_shape = (architecture.vocab_size, architecture.hidden_size)
        vocabulary_buffers = [
            buffer
            for _name, buffer in model.named_buffers()
            if tuple(buffer.shape) == expected_shape
        ]
        self.assertEqual(len(vocabulary_buffers), 2)
        input_matches = [
            buffer for buffer in vocabulary_buffers if torch.equal(buffer, input_embedding)
        ]
        lm_head_matches = [
            buffer for buffer in vocabulary_buffers if torch.equal(buffer, lm_head)
        ]
        self.assertEqual(len(input_matches), 1)
        self.assertEqual(len(lm_head_matches), 1)
        self.assertFalse(input_matches[0].requires_grad)
        self.assertFalse(lm_head_matches[0].requires_grad)
        self.assertNotEqual(
            input_matches[0].untyped_storage().data_ptr(),
            lm_head_matches[0].untyped_storage().data_ptr(),
        )
        self.assertFalse(
            any(
                parameter.requires_grad and tuple(parameter.shape) == expected_shape
                for parameter in model.parameters()
            )
        )

        class PassThroughBlock(torch.nn.Module):
            def forward_with_router_input(self, hidden, _metadata):
                return hidden, hidden

        model.blocks = torch.nn.ModuleList(
            PassThroughBlock() for _ in range(architecture.layers)
        )
        model.final_norm = torch.nn.Identity()
        input_ids = torch.tensor([3], dtype=torch.long)
        metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 1], dtype=torch.int32),
            positions=torch.tensor([0], dtype=torch.long),
            max_seqlen=1,
        )
        output = model(input_ids, metadata, return_logits=True)
        expected_hidden = input_embedding[input_ids] * math.sqrt(
            architecture.hidden_size
        )
        expected_logits = torch.tanh(
            torch.nn.functional.linear(expected_hidden.float(), lm_head.float()) / 30.0
        ).mul(30.0)
        tied_logits = torch.tanh(
            torch.nn.functional.linear(
                expected_hidden.float(),
                input_embedding.float(),
            )
            / 30.0
        ).mul(30.0)
        self.assertFalse(torch.equal(expected_logits, tied_logits))
        torch.testing.assert_close(output.logits, expected_logits)

    def test_attention_uses_kind_specific_kv_heads_and_head_dimensions(self) -> None:
        architecture = tiny_architecture()
        model = project01_student(
            architecture,
            **fake_attention_kwargs(),
        )
        kda = model.blocks[0].attention
        mla = model.blocks[3].attention
        self.assertEqual(kda.q_proj.out_features, 8)
        self.assertEqual(kda.k_proj.out_features, 4)
        self.assertEqual(kda.o_proj.in_features, 8)
        self.assertEqual(mla.q_proj.out_features, 16)
        self.assertEqual(mla.k_proj.out_features, 8)
        self.assertEqual(mla.o_proj.in_features, 16)

    def test_forward_returns_all_physical_router_taps_and_final_output(self) -> None:
        architecture = tiny_architecture()
        vocabulary, lm_head = frozen_vocabulary_tables(architecture)
        model = project01_student(
            architecture,
            frozen_embedding=vocabulary,
            frozen_lm_head=lm_head,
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
        self.assertEqual(set(output.router_inputs), set(range(1, 13)))
        self.assertEqual(output.router_inputs[1].shape, (5, 8))
        self.assertEqual(output.router_inputs[12].shape, (5, 8))
        self.assertNotIn(13, output.router_inputs)
        self.assertEqual(output.final_output.shape, (5, 8))
        self.assertIsNot(output.final_output, output.final_hidden)
        torch.testing.assert_close(
            output.final_hidden,
            model.final_norm(output.final_output),
        )
        self.assertFalse(torch.equal(output.final_output, output.final_hidden))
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
        _embedding, lm_head = frozen_vocabulary_tables(architecture)
        with self.assertRaisesRegex(ValueError, "shape"):
            project01_student(
                architecture,
                frozen_embedding=torch.empty(31, 8, dtype=torch.bfloat16),
                frozen_lm_head=lm_head,
                **fake_attention_kwargs(),
            )
        with self.assertRaisesRegex(TypeError, "BF16"):
            project01_student(
                architecture,
                frozen_embedding=torch.empty(32, 8, dtype=torch.float32),
                frozen_lm_head=lm_head,
                **fake_attention_kwargs(),
            )
        trainable = torch.empty(32, 8, dtype=torch.bfloat16, requires_grad=True)
        with self.assertRaisesRegex(ValueError, "requires_grad"):
            project01_student(
                architecture,
                frozen_embedding=trainable,
                frozen_lm_head=lm_head,
                **fake_attention_kwargs(),
            )

    def test_ffn_down_is_zero_and_other_matrices_are_nonzero(self) -> None:
        architecture = tiny_architecture()
        model = project01_student(
            architecture,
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
        model = project01_student(
            architecture,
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
        vocabulary, lm_head = frozen_vocabulary_tables(architecture)
        model = project01_student(
            architecture,
            frozen_embedding=vocabulary,
            frozen_lm_head=lm_head,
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
        self.assertEqual(checkpoint_call.call_count, 12)
        self.assertTrue(
            all(call.kwargs.get("use_reentrant") is False for call in checkpoint_call.call_args_list)
        )


if __name__ == "__main__":
    unittest.main()
