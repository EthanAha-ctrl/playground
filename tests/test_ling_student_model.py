from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn

import ling_student
from ling_student import (
    ATTENTION_PATTERN,
    LingStudent,
    LingStudentConfig,
    MLAAttention,
    PackedAttention,
    StudentForward,
    validate_packed_attention,
    validate_training_backends,
)


def _tiny_config() -> LingStudentConfig:
    return LingStudentConfig(
        vocab_size=37,
        hidden_size=8,
        num_heads=2,
        head_dim=4,
        q_lora_rank=4,
        kv_lora_rank=4,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        shared_intermediate_size=6,
        max_position_embeddings=32,
        short_conv_kernel_size=3,
    )


def _cpu_meta(lengths: tuple[int, ...]) -> PackedAttention:
    starts = [0]
    positions: list[int] = []
    for length in lengths:
        starts.append(starts[-1] + length)
        positions.extend(range(length))
    return PackedAttention(
        cu_seqlens=torch.tensor(starts, dtype=torch.int32),
        positions=torch.tensor(positions, dtype=torch.int64),
        max_seqlen=max(lengths),
    )


def test_student_has_exact_attention_pattern_and_no_router() -> None:
    student = LingStudent(_tiny_config())

    assert tuple(block.kind for block in student.blocks) == ATTENTION_PATTERN
    assert len(student.blocks) == 12
    names = tuple(name.lower() for name, _ in student.named_parameters())
    assert not any(
        "router" in name or ".experts." in name or "expert_bias" in name
        for name in names
    )
    assert all(hasattr(block, "shared_expert") for block in student.blocks)


def test_default_config_is_the_approved_ling_student() -> None:
    config = LingStudentConfig()

    assert config.vocab_size == 157_184
    assert config.hidden_size == 1_536
    assert config.num_blocks == 12
    assert config.max_position_embeddings == 131_072
    assert config.safe_gate is True
    assert config.lower_bound == -5.0
    assert config.attention_pattern == ("KDA", "KDA", "KDA", "MLA") * 3


def test_mla_rope_matches_native_gptj_pair_interleaved_oracle() -> None:
    attention = MLAAttention(_tiny_config())
    query = torch.tensor(
        [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]],
        dtype=torch.bfloat16,
    )
    key = torch.tensor([[[9.0, 10.0, 11.0, 12.0]]], dtype=torch.bfloat16)
    positions = torch.tensor([7], dtype=torch.int64)

    actual_query, actual_key = attention._apply_interleaved_rope(
        query, key, positions
    )

    frequencies = torch.outer(
        positions.float(), attention.inv_frequency.float()
    )
    cosine = frequencies.cos().to(torch.bfloat16).unsqueeze(1)
    sine = frequencies.sin().to(torch.bfloat16).unsqueeze(1)

    def native_gptj(hidden: torch.Tensor) -> torch.Tensor:
        pairs = hidden.reshape(*hidden.shape[:-1], -1, 2)
        even = pairs[..., 0]
        odd = pairs[..., 1]
        return torch.stack(
            (even * cosine - odd * sine, odd * cosine + even * sine), dim=-1
        ).flatten(-2)

    torch.testing.assert_close(
        actual_query, native_gptj(query), rtol=0, atol=0
    )
    torch.testing.assert_close(actual_key, native_gptj(key), rtol=0, atol=0)


def test_backend_report_requires_every_real_attention_path_to_execute() -> None:
    student = LingStudent(_tiny_config())

    with pytest.raises(RuntimeError, match="student block 1 KDA backend has not executed"):
        _ = student.backend_report


def test_backend_report_detects_execution_backend_drift() -> None:
    student = LingStudent(_tiny_config())
    for block in student.blocks:
        block.attention._executed_backend = block.kind.lower()  # type: ignore[attr-defined]
    student.blocks[0].attention._executed_backend = "flash"  # type: ignore[attr-defined]

    with pytest.raises(RuntimeError, match="student block 1 KDA backend drift"):
        _ = student.backend_report


def test_backend_report_aggregates_successful_execution_records() -> None:
    student = LingStudent(_tiny_config())
    for block in student.blocks:
        expected = "triton" if block.kind == "KDA" else "cutlass"
        block.attention._executed_backend = expected  # type: ignore[attr-defined]

    assert student.backend_report == {"kda": "triton", "mla": "cutlass"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"num_blocks": 11}, "num_blocks"),
        ({"attention_pattern": ("MLA",) * 12}, "attention_pattern"),
        ({"safe_gate": False}, "safe_gate"),
        ({"lower_bound": -4.0}, "lower_bound"),
        ({"dtype": torch.float32}, "dtype"),
    ],
)
def test_config_rejects_architecture_drift(change: dict[str, object], message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        replace(_tiny_config(), **change)


def test_frozen_vocabulary_and_final_norm_are_independent() -> None:
    student = LingStudent(_tiny_config())

    assert not student.embedding.weight.requires_grad
    assert not student.lm_head.weight.requires_grad
    assert not student.final_norm.weight.requires_grad
    assert student.embedding.weight.data_ptr() != student.lm_head.weight.data_ptr()
    trainable = {name for name, parameter in student.named_parameters() if parameter.requires_grad}
    assert trainable
    assert all(
        name not in {"embedding.weight", "lm_head.weight", "final_norm.weight"}
        for name in trainable
    )


def test_block_tap_is_parameterized_post_attention_norm_output() -> None:
    student = LingStudent(_tiny_config())
    block = student.blocks[0]

    class ConstantAttention(nn.Module):
        def forward(self, hidden: torch.Tensor, attention: PackedAttention) -> torch.Tensor:
            del attention
            return torch.full_like(hidden, 0.25)

    block.attention = ConstantAttention()
    for parameter in block.shared_expert.parameters():
        nn.init.zeros_(parameter)
    hidden = torch.arange(24, dtype=torch.bfloat16).reshape(3, 8) / 8
    expected_residual = hidden + torch.full_like(hidden, 0.25)
    expected_router = block.post_attention_layernorm(expected_residual)

    output, router_input = block(hidden, _cpu_meta((3,)))

    torch.testing.assert_close(router_input, expected_router, rtol=0, atol=0)
    torch.testing.assert_close(output, expected_residual, rtol=0, atol=0)
    assert router_input.data_ptr() != output.data_ptr()


@pytest.mark.parametrize(
    ("cu", "positions", "max_seqlen", "message"),
    [
        ([1, 3], [0, 1, 2], 3, "start at zero"),
        ([0, 2, 2, 3], [0, 1, 0], 2, "strict"),
        ([0, 2], [0, 1, 2], 2, "complete partition"),
        ([0, 2, 3], [0, 1, 2], 2, "positions"),
        ([0, 2, 3], [0, 1, 0], 1, "max_seqlen"),
    ],
)
def test_packed_metadata_rejects_boundary_drift_before_backend_use(
    cu: list[int], positions: list[int], max_seqlen: int, message: str
) -> None:
    meta = PackedAttention(
        cu_seqlens=torch.tensor(cu, dtype=torch.int32),
        positions=torch.tensor(positions, dtype=torch.int64),
        max_seqlen=max_seqlen,
    )
    with pytest.raises((TypeError, ValueError), match=message):
        validate_packed_attention(meta, token_count=3)


def test_valid_cpu_metadata_is_rejected_because_training_requires_cuda() -> None:
    with pytest.raises(TypeError, match="CUDA int32"):
        validate_packed_attention(_cpu_meta((2, 1)), token_count=3)


def test_non_triton_kda_backends_are_fatal_configuration_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FLA_FLASH_KDA", raising=False)
    with pytest.raises(RuntimeError, match="FLA_FLASH_KDA=0"):
        validate_training_backends()

    monkeypatch.setenv("FLA_FLASH_KDA", "1")
    with pytest.raises(RuntimeError, match="FlashKDA"):
        validate_training_backends()

    monkeypatch.setenv("FLA_FLASH_KDA", "0")
    monkeypatch.delenv("FLA_TILELANG", raising=False)
    with pytest.raises(RuntimeError, match="FLA_TILELANG=0"):
        validate_training_backends()

    monkeypatch.setenv("FLA_TILELANG", "1")
    with pytest.raises(RuntimeError, match="TileLang"):
        validate_training_backends()

    monkeypatch.setenv("FLA_TILELANG", "0")
    validate_training_backends()


def test_training_forward_checkpoints_every_block_non_reentrant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    student = LingStudent(_tiny_config()).train()

    class ZeroAttention(nn.Module):
        def forward(self, hidden: torch.Tensor, attention: PackedAttention) -> torch.Tensor:
            del attention
            return torch.zeros_like(hidden)

    for block in student.blocks:
        block.attention = ZeroAttention()

    monkeypatch.setattr(ling_student, "validate_packed_attention", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ling_student, "validate_training_backends", lambda: None)
    original = torch.utils.checkpoint.checkpoint
    calls: list[bool] = []

    def recording_checkpoint(function, *args, **kwargs):
        calls.append(kwargs.get("use_reentrant"))
        return original(function, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", recording_checkpoint)
    result = student(
        torch.tensor([1, 2, 3], dtype=torch.int64),
        _cpu_meta((2, 1)),
    )

    assert isinstance(result, StudentForward)
    assert len(result.router_inputs) == 12
    assert all(tensor.shape == (3, 8) for tensor in result.router_inputs)
    assert result.final_output.shape == (3, 8)
    assert result.logits is None
    assert calls == [False] * 12


def test_checkpoint_recomputation_remains_bound_to_its_own_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    student = LingStudent(_tiny_config()).train()

    class ScaleAttention(nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(value, dtype=torch.bfloat16))

        def forward(self, hidden: torch.Tensor, attention: PackedAttention) -> torch.Tensor:
            del attention
            return hidden * self.scale

    for index, block in enumerate(student.blocks, start=1):
        block.attention = ScaleAttention(index / 32)
        for parameter in block.shared_expert.parameters():
            nn.init.zeros_(parameter)
    monkeypatch.setattr(ling_student, "validate_packed_attention", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ling_student, "validate_training_backends", lambda: None)

    result = student(torch.tensor([1, 2, 3]), _cpu_meta((3,)))
    result.final_output.float().sum().backward()

    for index, block in enumerate(student.blocks, start=1):
        assert block.attention.scale.grad is not None, index
        assert torch.isfinite(block.attention.scale.grad), index


def test_eval_forward_skips_checkpoint_and_logits_use_frozen_final_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    student = LingStudent(_tiny_config()).eval()

    class ZeroAttention(nn.Module):
        def forward(self, hidden: torch.Tensor, attention: PackedAttention) -> torch.Tensor:
            del attention
            return torch.zeros_like(hidden)

    for block in student.blocks:
        block.attention = ZeroAttention()
        for parameter in block.shared_expert.parameters():
            nn.init.zeros_(parameter)
    monkeypatch.setattr(ling_student, "validate_packed_attention", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ling_student, "validate_training_backends", lambda: None)

    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    result = student(input_ids, _cpu_meta((3,)), return_logits=True)
    expected = student.lm_head(student.final_norm(result.final_output))

    assert result.logits is not None
    torch.testing.assert_close(result.logits, expected, rtol=0, atol=0)


def test_student_forward_rejects_wrong_tap_count() -> None:
    hidden = torch.zeros((2, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="12 router inputs"):
        StudentForward(router_inputs=(hidden,) * 11, final_output=hidden, logits=None)
