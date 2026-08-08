#!/usr/bin/env python3
"""BF16 Project01 student model with explicit FA2 varlen attention."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from project01_student_config import StudentArchitecture


AttentionImpl = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, "VarlenAttentionMetadata", tuple[int, int]],
    torch.Tensor,
]


@dataclasses.dataclass(frozen=True)
class VarlenAttentionMetadata:
    cu_seqlens: torch.Tensor
    positions: torch.Tensor
    max_seqlen: int

    def _validate_structure(self, token_count: int) -> None:
        if self.cu_seqlens.ndim != 1 or self.cu_seqlens.dtype != torch.int32:
            raise TypeError("cu_seqlens must be one-dimensional int32")
        if self.cu_seqlens.numel() < 2:
            raise ValueError("cu_seqlens needs two boundaries")
        if self.positions.shape != (token_count,) or self.positions.dtype != torch.long:
            raise TypeError("positions must be one-dimensional int64 with one entry per token")
        if self.max_seqlen <= 0:
            raise ValueError("max_seqlen must be positive")

    def _validate_values(self, token_count: int) -> None:
        values = self.cu_seqlens.detach().cpu().tolist()
        if values[0] != 0 or values[-1] != token_count:
            raise ValueError("cu_seqlens must start at zero and end at token_count")
        if any(right < left for left, right in zip(values, values[1:])):
            raise ValueError("cu_seqlens must be nondecreasing")
        actual_max = max(right - left for left, right in zip(values, values[1:]))
        if actual_max == 0:
            raise ValueError("cu_seqlens must contain at least one positive-length sequence")
        if self.max_seqlen != actual_max:
            raise ValueError(f"max_seqlen must be {actual_max}, got {self.max_seqlen}")

    def validate(self, token_count: int) -> None:
        """Perform the complete eager boundary validation, including offset values."""
        self._validate_structure(token_count)
        self._validate_values(token_count)

    def validate_for_model_forward(self, token_count: int) -> None:
        """Avoid data-dependent offset reads inside a strict fullgraph compile."""
        self._validate_structure(token_count)
        if not torch.compiler.is_compiling():
            self._validate_values(token_count)


@dataclasses.dataclass(frozen=True)
class StudentOutput:
    layer_hidden: dict[int, torch.Tensor]
    final_hidden: torch.Tensor
    logits: torch.Tensor | None


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=torch.bfloat16))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().square().mean(dim=-1, keepdim=True)
        output = x.float() * torch.rsqrt(variance + self.eps)
        return (output * self.weight.float()).to(x.dtype)


def scale_free_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    variance = x.float().square().mean(dim=-1, keepdim=True)
    return (x.float() * torch.rsqrt(variance + eps)).to(x.dtype)


def apply_teacher_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    base_frequency: float,
    rope_proportion: float,
) -> torch.Tensor:
    head_dim = x.shape[-1]
    if head_dim % 2:
        raise ValueError(f"RoPE head dim must be even, got {head_dim}")
    half = head_dim // 2
    rope_pairs = int(rope_proportion * half)
    exponents = (2.0 / head_dim) * torch.arange(rope_pairs, device=x.device, dtype=torch.float32)
    timescale = torch.pow(torch.tensor(base_frequency, device=x.device), exponents)
    if rope_pairs < half:
        timescale = torch.cat(
            [timescale, torch.full((half - rope_pairs,), float("inf"), device=x.device)]
        )
    angles = positions.float()[:, None] / timescale[None, :]
    sin = torch.sin(angles)[:, None, :]
    cos = torch.cos(angles)[:, None, :]
    first, second = torch.chunk(x.float(), 2, dim=-1)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1).to(x.dtype)


def flash_attn_2_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    metadata: VarlenAttentionMetadata,
    window_size: tuple[int, int],
) -> torch.Tensor:
    if not q.is_cuda or q.dtype != torch.bfloat16:
        raise RuntimeError("FA2 student attention requires CUDA BF16 tensors")
    try:
        from flash_attn import flash_attn_varlen_func
    except ImportError as exc:
        raise RuntimeError("FlashAttention 2 is required; no attention fallback is allowed") from exc
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=metadata.cu_seqlens,
        cu_seqlens_k=metadata.cu_seqlens,
        max_seqlen_q=metadata.max_seqlen,
        max_seqlen_k=metadata.max_seqlen,
        causal=True,
        softmax_scale=1.0,
        window_size=window_size,
    )


class Project01Attention(nn.Module):
    def __init__(
        self,
        architecture: StudentArchitecture,
        *,
        attention_kind: str,
        attention_impl: AttentionImpl,
    ) -> None:
        super().__init__()
        if attention_kind not in {"sliding", "full"}:
            raise ValueError(f"unknown attention kind: {attention_kind}")
        self.kind = attention_kind
        self.q_heads = architecture.q_heads
        self.kv_heads = architecture.kv_heads
        self.head_dim = architecture.head_dim
        self.sliding_window = architecture.sliding_window
        self.attention_impl = attention_impl
        self.q_proj = nn.Linear(
            architecture.hidden_size,
            architecture.q_heads * architecture.head_dim,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.k_proj = nn.Linear(
            architecture.hidden_size,
            architecture.kv_heads * architecture.head_dim,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.v_proj = nn.Linear(
            architecture.hidden_size,
            architecture.kv_heads * architecture.head_dim,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.o_proj = nn.Linear(
            architecture.q_heads * architecture.head_dim,
            architecture.hidden_size,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.q_norm = nn.Parameter(torch.ones(architecture.head_dim, dtype=torch.bfloat16))
        self.k_norm = nn.Parameter(torch.ones(architecture.head_dim, dtype=torch.bfloat16))

    def prepare_qkv(
        self,
        x: torch.Tensor,
        metadata: VarlenAttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int]]:
        tokens = x.shape[0]
        q = self.q_proj(x).view(tokens, self.q_heads, self.head_dim)
        k = self.k_proj(x).view(tokens, self.kv_heads, self.head_dim)
        v = self.v_proj(x).view(tokens, self.kv_heads, self.head_dim)
        q = scale_free_rms_norm(q) * self.q_norm
        k = scale_free_rms_norm(k) * self.k_norm
        v = scale_free_rms_norm(v)
        if self.kind == "full":
            base, proportion, window = 1_000_000.0, 0.25, (-1, -1)
        else:
            base, proportion, window = 10_000.0, 1.0, (self.sliding_window - 1, 0)
        q = apply_teacher_rope(q, metadata.positions, base_frequency=base, rope_proportion=proportion)
        k = apply_teacher_rope(k, metadata.positions, base_frequency=base, rope_proportion=proportion)
        return q, k, v, window

    def forward(self, x: torch.Tensor, metadata: VarlenAttentionMetadata) -> torch.Tensor:
        tokens = x.shape[0]
        q, k, v, window = self.prepare_qkv(x, metadata)
        encoded = self.attention_impl(q, k, v, metadata, window)
        expected = (tokens, self.q_heads, self.head_dim)
        if encoded.shape != expected:
            raise RuntimeError(f"attention output shape must be {expected}, got {tuple(encoded.shape)}")
        return self.o_proj(encoded.reshape(tokens, -1))


class GatedFFN(nn.Module):
    def __init__(self, architecture: StudentArchitecture) -> None:
        super().__init__()
        self.gate = nn.Linear(
            architecture.hidden_size,
            architecture.intermediate_size,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.up = nn.Linear(
            architecture.hidden_size,
            architecture.intermediate_size,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.down = nn.Linear(
            architecture.intermediate_size,
            architecture.hidden_size,
            bias=False,
            dtype=torch.bfloat16,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.gate(x), approximate="tanh") * self.up(x))


class Project01Block(nn.Module):
    def __init__(
        self,
        architecture: StudentArchitecture,
        *,
        attention_kind: str,
        attention_impl: AttentionImpl,
    ) -> None:
        super().__init__()
        self.attention_kind = attention_kind
        self.pre_attention_norm = RMSNorm(architecture.hidden_size)
        self.attention = Project01Attention(
            architecture,
            attention_kind=attention_kind,
            attention_impl=attention_impl,
        )
        self.post_attention_norm = RMSNorm(architecture.hidden_size)
        self.pre_ffn_norm = RMSNorm(architecture.hidden_size)
        self.ffn = GatedFFN(architecture)
        self.post_ffn_norm = RMSNorm(architecture.hidden_size)
        self.layer_output_scale = nn.Parameter(torch.ones((), dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor, metadata: VarlenAttentionMetadata) -> torch.Tensor:
        attention_output = self.attention(self.pre_attention_norm(x), metadata)
        x = x + self.post_attention_norm(attention_output)
        ffn_output = self.ffn(self.pre_ffn_norm(x))
        return (x + self.post_ffn_norm(ffn_output)) * self.layer_output_scale


class Project01Student(nn.Module):
    def __init__(
        self,
        architecture: StudentArchitecture = StudentArchitecture(),
        *,
        attention_impl: AttentionImpl = flash_attn_2_varlen,
    ) -> None:
        super().__init__()
        if architecture.q_heads * architecture.head_dim != architecture.hidden_size:
            raise ValueError("q_heads * head_dim must equal hidden_size")
        if architecture.q_heads % architecture.kv_heads:
            raise ValueError("q_heads must be divisible by kv_heads")
        self.architecture = architecture
        self.embedding = nn.Embedding(
            architecture.vocab_size,
            architecture.hidden_size,
            dtype=torch.bfloat16,
        )
        pattern = (["sliding", "sliding", "full"] * 5)[: architecture.layers]
        if len(pattern) != architecture.layers:
            raise ValueError("student architecture cannot exceed the 15-layer teacher pull-down")
        self.blocks = nn.ModuleList(
            Project01Block(
                architecture,
                attention_kind=kind,
                attention_impl=attention_impl,
            )
            for kind in pattern
        )
        self.final_norm = RMSNorm(architecture.hidden_size)
        self.lm_head = nn.Linear(
            architecture.hidden_size,
            architecture.vocab_size,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.lm_head.weight = self.embedding.weight
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = 0.5 / math.sqrt(self.architecture.hidden_size)
        bound = math.sqrt(3.0) * std
        with torch.no_grad():
            nn.init.normal_(self.embedding.weight, mean=0.0, std=0.005)
            for block in self.blocks:
                for projection in (
                    block.attention.q_proj,
                    block.attention.k_proj,
                    block.attention.v_proj,
                    block.attention.o_proj,
                    block.ffn.gate,
                    block.ffn.up,
                ):
                    nn.init.uniform_(projection.weight, -bound, bound)
                nn.init.zeros_(block.ffn.down.weight)
                block.layer_output_scale.fill_(1.0)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_metadata: VarlenAttentionMetadata,
        *,
        return_logits: bool = True,
        activation_checkpointing: bool = False,
    ) -> StudentOutput:
        if input_ids.ndim != 1 or input_ids.dtype != torch.long:
            raise TypeError("input_ids must be one-dimensional int64")
        attention_metadata.validate_for_model_forward(input_ids.numel())
        if input_ids.numel() > self.architecture.max_physical_tokens:
            raise ValueError("student physical batch exceeds 131072 tokens")
        x = self.embedding(input_ids) * math.sqrt(self.architecture.hidden_size)
        layer_hidden: dict[int, torch.Tensor] = {}
        for layer_number, block in enumerate(self.blocks, start=1):
            if activation_checkpointing and torch.is_grad_enabled():
                x = checkpoint(
                    block,
                    x,
                    attention_metadata,
                    use_reentrant=False,
                )
            else:
                x = block(x, attention_metadata)
            if layer_number < self.architecture.layers:
                layer_hidden[layer_number] = x
        x = self.final_norm(x)
        layer_hidden[self.architecture.layers] = x
        logits = None
        if return_logits:
            logits = self.lm_head(x)
            logits = torch.tanh(logits.float() / 30.0).mul(30.0)
        return StudentOutput(layer_hidden=layer_hidden, final_hidden=x, logits=logits)


def assert_bf16_training_state(model: nn.Module) -> None:
    invalid = [(name, parameter.dtype) for name, parameter in model.named_parameters() if parameter.dtype != torch.bfloat16]
    if invalid:
        raise TypeError(f"student parameters must all be BF16: {invalid[:8]}")


def build_student(
    architecture: StudentArchitecture,
    *,
    device: torch.device | str,
) -> Project01Student:
    model = Project01Student(architecture).to(device)
    assert_bf16_training_state(model)
    return model
