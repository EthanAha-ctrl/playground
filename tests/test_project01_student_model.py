#!/usr/bin/env python3

from __future__ import annotations

import math
import unittest
from unittest import mock

import torch

from project01_student_config import StudentArchitecture
from project01_student_model import Project01Student, VarlenAttentionMetadata, build_student


KDA_STATE = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "q_conv1d",
        "k_conv1d",
        "v_conv1d",
        "A_log",
        "f_proj",
        "dt_bias",
        "b_proj",
        "g_proj",
        "o_norm",
        "o_proj",
    }
)
MLA_STATE = frozenset(
    {
        "q_a_proj",
        "q_a_layernorm",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "kv_a_layernorm",
        "kv_b_proj",
        "g_proj",
        "dense",
    }
)


def tiny_architecture(*, layers: int = 12) -> StudentArchitecture:
    try:
        return StudentArchitecture(
            layers=layers,
            hidden_size=8,
            intermediate_size=16,
            vocab_size=32,
            max_context_tokens=16,
            attention_pattern=("KDA", "KDA", "KDA", "MLA"),
            attention_groups=3,
            layer_group_size=4,
            short_conv_kernel_size=4,
            head_dim=4,
            num_attention_heads=2,
            no_kda_lora=True,
            kda_safe_gate=True,
            kda_lower_bound=-5,
            q_lora_rank=4,
            kv_lora_rank=4,
            qk_nope_head_dim=2,
            qk_rope_head_dim=2,
            qk_head_dim=4,
            v_head_dim=4,
            gated_attention_proj_granularity_type="head_wise",
        )
    except TypeError as error:
        raise AssertionError(
            f"real Ling KDA/MLA StudentArchitecture fields are missing: {error}"
        ) from error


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
    if input_embedding.untyped_storage().data_ptr() == lm_head.untyped_storage().data_ptr():
        raise AssertionError("Ling vocabulary fixtures must use independent storage")
    return input_embedding, lm_head


def project01_student(
    architecture: StudentArchitecture,
    *,
    frozen_embedding: torch.Tensor | None = None,
    frozen_lm_head: torch.Tensor | None = None,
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
        )
    except TypeError as error:
        if "unexpected keyword argument 'frozen_lm_head'" in str(error):
            raise AssertionError(
                f"real Ling KDA/MLA student interface is missing: {error}"
            ) from error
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
    except TypeError as error:
        if "unexpected keyword argument 'frozen_lm_head'" in str(error):
            raise AssertionError(f"real Ling build_student interface is missing: {error}") from error
        raise


def metadata(tokens: int) -> VarlenAttentionMetadata:
    return VarlenAttentionMetadata(
        cu_seqlens=torch.tensor([0, tokens], dtype=torch.int32),
        positions=torch.arange(tokens, dtype=torch.long),
        max_seqlen=tokens,
    )


def attention_state_roots(attention: torch.nn.Module) -> frozenset[str]:
    return frozenset(key.split(".", 1)[0] for key in attention.state_dict())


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

    def test_student_has_physical_three_to_one_kda_mla_state_pattern(self) -> None:
        architecture = tiny_architecture()
        model = project01_student(architecture)
        self.assertEqual(len(model.blocks), 12)
        physical_state = [attention_state_roots(block.attention) for block in model.blocks]
        self.assertEqual(physical_state, [KDA_STATE, KDA_STATE, KDA_STATE, MLA_STATE] * 3)
        for index, block in enumerate(model.blocks):
            expected = KDA_STATE if index % 4 < 3 else MLA_STATE
            self.assertEqual(
                {name for name in expected if hasattr(block.attention, name)},
                set(expected),
            )

    def test_kda_and_mla_execute_distinct_production_paths(self) -> None:
        architecture = tiny_architecture()
        model = project01_student(architecture)
        calls = {"KDA": 0, "MLA": 0}

        def counted(kind: str):
            def hook(_module, _inputs, _output):
                calls[kind] += 1
            return hook

        handles = []
        for index, block in enumerate(model.blocks):
            if index % 4 < 3:
                handles.append(block.attention.q_conv1d.register_forward_hook(counted("KDA")))
            else:
                handles.append(block.attention.q_a_proj.register_forward_hook(counted("MLA")))
        try:
            model(torch.tensor([2, 4, 5], dtype=torch.long), metadata(3))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(calls, {"KDA": 9, "MLA": 3})

    def test_kda_and_mla_projection_shapes_are_structurally_distinct(self) -> None:
        model = project01_student(tiny_architecture())
        kda = model.blocks[0].attention
        mla = model.blocks[3].attention
        self.assertEqual(kda.q_proj.out_features, 8)
        self.assertEqual(kda.k_proj.out_features, 8)
        self.assertEqual(kda.v_proj.out_features, 8)
        self.assertEqual(kda.q_conv1d.kernel_size, (4,))
        self.assertEqual(mla.q_a_proj.out_features, 4)
        self.assertEqual(mla.q_b_proj.out_features, 8)
        self.assertEqual(mla.kv_a_proj_with_mqa.out_features, 8)
        self.assertEqual(mla.kv_b_proj.out_features, 12)
        self.assertEqual(mla.dense.in_features, 8)

    def test_block_router_input_is_after_attention_residual_before_ffn_norm(self) -> None:
        model = project01_student(tiny_architecture())

        class Multiply(torch.nn.Module):
            def __init__(self, factor: float) -> None:
                super().__init__()
                self.factor = factor

            def forward(self, x, *_args):
                return x * self.factor

        hidden = torch.ones(2, 8, dtype=torch.bfloat16)
        for block in (model.blocks[0], model.blocks[11]):
            block.pre_attention_norm = torch.nn.Identity()
            block.attention = Multiply(2.0)
            block.post_attention_norm = Multiply(3.0)
            block.pre_ffn_norm = Multiply(5.0)
            block.ffn = Multiply(7.0)
            block.post_ffn_norm = torch.nn.Identity()
            output, router_input = block.forward_with_router_input(hidden, metadata(2))
            torch.testing.assert_close(router_input, hidden * 7.0)
            torch.testing.assert_close(output, hidden * 252.0)

    def test_forward_returns_twelve_router_taps_and_prefinal_output(self) -> None:
        architecture = tiny_architecture()
        vocabulary, lm_head = frozen_vocabulary_tables(architecture)
        model = project01_student(
            architecture,
            frozen_embedding=vocabulary,
            frozen_lm_head=lm_head,
        )
        with torch.no_grad():
            model.final_norm.weight.copy_(
                torch.linspace(0.5, 1.5, architecture.hidden_size, dtype=torch.bfloat16)
            )
        input_ids = torch.tensor([2, 4, 5, 2, 7], dtype=torch.long)
        packed_metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([0, 3, 5], dtype=torch.int32),
            positions=torch.tensor([0, 1, 2, 0, 1], dtype=torch.long),
            max_seqlen=3,
        )
        output = model(input_ids, packed_metadata)
        self.assertEqual(tuple(output.router_inputs), tuple(range(1, 13)))
        self.assertTrue(all(value.shape == (5, 8) for value in output.router_inputs.values()))
        self.assertEqual(output.final_output.shape, (5, 8))
        self.assertIsNot(output.final_output, output.final_hidden)
        torch.testing.assert_close(output.final_hidden, model.final_norm(output.final_output))
        self.assertFalse(torch.equal(output.final_output, output.final_hidden))
        self.assertIsNone(output.logits)

    def test_untied_frozen_lm_head_controls_logits_independently(self) -> None:
        architecture = tiny_architecture()
        input_embedding = torch.zeros(32, 8, dtype=torch.bfloat16)
        input_embedding[3] = torch.arange(1, 9, dtype=torch.bfloat16)
        lm_head = torch.arange(256, dtype=torch.float32).reshape(32, 8).to(torch.bfloat16)
        model = project01_student(
            architecture,
            frozen_embedding=input_embedding,
            frozen_lm_head=lm_head,
        )
        vocabulary_buffers = [
            buffer for _name, buffer in model.named_buffers() if tuple(buffer.shape) == (32, 8)
        ]
        self.assertEqual(len(vocabulary_buffers), 2)
        self.assertTrue(all(not buffer.requires_grad for buffer in vocabulary_buffers))
        self.assertNotEqual(
            vocabulary_buffers[0].untyped_storage().data_ptr(),
            vocabulary_buffers[1].untyped_storage().data_ptr(),
        )

        class PassThroughBlock(torch.nn.Module):
            def forward_with_router_input(self, hidden, _metadata):
                return hidden, hidden

        model.blocks = torch.nn.ModuleList(PassThroughBlock() for _ in range(12))
        model.final_norm = torch.nn.Identity()
        output = model(torch.tensor([3]), metadata(1), return_logits=True)
        expected_hidden = input_embedding[[3]] * math.sqrt(8)
        expected_logits = torch.tanh(
            torch.nn.functional.linear(expected_hidden.float(), lm_head.float()) / 30.0
        ).mul(30.0)
        tied_logits = torch.tanh(
            torch.nn.functional.linear(expected_hidden.float(), input_embedding.float()) / 30.0
        ).mul(30.0)
        self.assertFalse(torch.equal(expected_logits, tied_logits))
        torch.testing.assert_close(output.logits, expected_logits)

    def test_frozen_vocabulary_shape_dtype_and_gradient_errors_are_loud(self) -> None:
        architecture = tiny_architecture()
        embedding, lm_head = frozen_vocabulary_tables(architecture)
        invalid_cases = (
            (torch.empty(31, 8, dtype=torch.bfloat16), lm_head, ValueError, "shape"),
            (embedding, torch.empty(32, 7, dtype=torch.bfloat16), ValueError, "shape"),
            (torch.empty(32, 8, dtype=torch.float32), lm_head, TypeError, "BF16|bfloat16"),
            (embedding, torch.empty(32, 8, dtype=torch.float32), TypeError, "BF16|bfloat16"),
            (
                torch.empty(32, 8, dtype=torch.bfloat16, requires_grad=True),
                lm_head,
                ValueError,
                "requires_grad|frozen",
            ),
        )
        for bad_embedding, bad_head, error_type, message in invalid_cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(error_type, message):
                    project01_student(
                        architecture,
                        frozen_embedding=bad_embedding,
                        frozen_lm_head=bad_head,
                    )

    def test_ffn_output_is_zero_initialized_while_input_matrices_are_nonzero(self) -> None:
        model = project01_student(tiny_architecture())
        for block in model.blocks:
            self.assertEqual(torch.count_nonzero(block.ffn.down.weight).item(), 0)
            self.assertGreater(torch.count_nonzero(block.ffn.gate.weight).item(), 0)
            self.assertGreater(torch.count_nonzero(block.ffn.up.weight).item(), 0)

    def test_nonreentrant_checkpointing_preserves_kda_mla_gradients(self) -> None:
        model = project01_student(tiny_architecture())
        input_ids = torch.tensor([2, 4, 5, 7], dtype=torch.long)
        ordinary = model(input_ids, metadata(4), activation_checkpointing=False)
        ordinary.final_hidden.float().square().sum().backward()
        kda_gradient = model.blocks[0].attention.q_proj.weight.grad.detach().clone()
        mla_gradient = model.blocks[3].attention.q_a_proj.weight.grad.detach().clone()
        model.zero_grad(set_to_none=True)
        with mock.patch(
            "project01_student_model.checkpoint",
            wraps=__import__("project01_student_model").checkpoint,
        ) as checkpoint_call:
            checkpointed = model(input_ids, metadata(4), activation_checkpointing=True)
            checkpointed.final_hidden.float().square().sum().backward()
        torch.testing.assert_close(checkpointed.final_hidden, ordinary.final_hidden)
        torch.testing.assert_close(model.blocks[0].attention.q_proj.weight.grad, kda_gradient)
        torch.testing.assert_close(model.blocks[3].attention.q_a_proj.weight.grad, mla_gradient)
        self.assertEqual(checkpoint_call.call_count, 12)
        self.assertTrue(
            all(call.kwargs.get("use_reentrant") is False for call in checkpoint_call.call_args_list)
        )

    def test_compiled_metadata_validation_does_not_read_offset_values(self) -> None:
        packed_metadata = VarlenAttentionMetadata(
            cu_seqlens=torch.tensor([5, 2], dtype=torch.int32),
            positions=torch.tensor([0, 1], dtype=torch.long),
            max_seqlen=2,
        )
        with self.assertRaisesRegex(ValueError, "start at zero"):
            packed_metadata.validate(2)
        with mock.patch("torch.compiler.is_compiling", return_value=True):
            packed_metadata.validate_for_model_forward(2)


if __name__ == "__main__":
    unittest.main()
