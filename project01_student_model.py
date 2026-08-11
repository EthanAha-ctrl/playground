#!/usr/bin/env python3
"""BF16 Project01 student with explicit kind-specific varlen attention."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from project01_frozen_vocabulary import FrozenVocabulary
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
        """Avoid data-dependent offset reads inside compiled graph segments."""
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


@torch.compiler.disable
def xformers_cutlass_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    metadata: VarlenAttentionMetadata,
    window_size: tuple[int, int],
) -> torch.Tensor:
    """Run causal varlen full attention with an explicit xFormers CUTLASS op pair."""
    if window_size != (-1, -1):
        raise ValueError("xFormers CUTLASS is reserved for full causal attention")
    if not q.is_cuda or q.dtype != torch.bfloat16:
        raise RuntimeError("xFormers CUTLASS student attention requires CUDA BF16 tensors")
    if k.device != q.device or v.device != q.device:
        raise RuntimeError("xFormers CUTLASS q, k, and v must share one CUDA device")
    if k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise TypeError("xFormers CUTLASS q, k, and v must all be BF16")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("xFormers CUTLASS q, k, and v must have shape [tokens, heads, dim]")
    if k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2]:
        raise ValueError("xFormers CUTLASS q, k, and v shapes are incompatible")
    if q.shape[1] % k.shape[1]:
        raise ValueError("xFormers CUTLASS query heads must be divisible by KV heads")

    metadata._validate_structure(q.shape[0])
    boundaries = metadata.cu_seqlens.detach().cpu().tolist()
    if boundaries[0] != 0 or boundaries[-1] != q.shape[0]:
        raise ValueError("cu_seqlens must start at zero and end at token_count")
    if any(right < left for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError("cu_seqlens must be nondecreasing")
    sequence_lengths = [
        right - left
        for left, right in zip(boundaries, boundaries[1:])
        if right > left
    ]
    if not sequence_lengths:
        raise ValueError("cu_seqlens must contain at least one positive-length sequence")
    if max(sequence_lengths) > metadata.max_seqlen:
        raise ValueError("metadata max_seqlen is smaller than an actual sequence")

    try:
        import xformers
        from xformers.ops import memory_efficient_attention
        from xformers.ops.fmha import cutlass
        from xformers.ops.fmha.attn_bias import BlockDiagonalMask
    except ImportError as exc:
        raise RuntimeError(
            "xFormers 0.0.35 is required; no full-attention fallback is allowed"
        ) from exc
    if xformers.__version__ != "0.0.35":
        raise RuntimeError(f"Project01 requires xFormers 0.0.35, got {xformers.__version__!r}")
    if cutlass.FwOp.OPERATOR is None or cutlass.BwOp.OPERATOR is None:
        raise RuntimeError("xFormers CUTLASS forward/backward operators are unavailable")

    expansion = q.shape[1] // k.shape[1]
    expanded_k = k.repeat_interleave(expansion, dim=1)
    expanded_v = v.repeat_interleave(expansion, dim=1)
    attention_bias = BlockDiagonalMask.from_seqlens(
        sequence_lengths,
        device=q.device,
    ).make_causal()
    output = memory_efficient_attention(
        q.unsqueeze(0),
        expanded_k.unsqueeze(0),
        expanded_v.unsqueeze(0),
        attn_bias=attention_bias,
        p=0.0,
        scale=1.0,
        op=(cutlass.FwOp, cutlass.BwOp),
    )
    return output.squeeze(0)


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
        if attention_kind == "full":
            self.kv_heads = architecture.full_kv_heads
            self.head_dim = architecture.full_head_dim
        else:
            self.kv_heads = architecture.local_kv_heads
            self.head_dim = architecture.local_head_dim
        if self.q_heads % self.kv_heads:
            raise ValueError(
                f"{attention_kind} q_heads must be divisible by kv_heads: "
                f"{self.q_heads} % {self.kv_heads}"
            )
        self.sliding_window = architecture.sliding_window
        self.attention_impl = attention_impl
        self.q_proj = nn.Linear(
            architecture.hidden_size,
            self.q_heads * self.head_dim,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.k_proj = nn.Linear(
            architecture.hidden_size,
            self.kv_heads * self.head_dim,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.v_proj = nn.Linear(
            architecture.hidden_size,
            self.kv_heads * self.head_dim,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.o_proj = nn.Linear(
            self.q_heads * self.head_dim,
            architecture.hidden_size,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.q_norm = nn.Parameter(torch.ones(self.head_dim, dtype=torch.bfloat16))
        self.k_norm = nn.Parameter(torch.ones(self.head_dim, dtype=torch.bfloat16))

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


class TeacherFaithfulTailBlock(nn.Module):
    """Gemma 4 block with the routed branch removed after the shared-path norms."""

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
        self.shared_post_ffn_norm = RMSNorm(architecture.hidden_size)
        self.combined_post_ffn_norm = RMSNorm(architecture.hidden_size)
        self.layer_output_scale = nn.Parameter(torch.ones((), dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor, metadata: VarlenAttentionMetadata) -> torch.Tensor:
        attention_output = self.attention(self.pre_attention_norm(x), metadata)
        x = x + self.post_attention_norm(attention_output)
        shared_output = self.ffn(self.pre_ffn_norm(x))
        shared_output = self.shared_post_ffn_norm(shared_output)
        return (x + self.combined_post_ffn_norm(shared_output)) * self.layer_output_scale


class Project01Student(nn.Module):
    def __init__(
        self,
        architecture: StudentArchitecture = StudentArchitecture(),
        *,
        frozen_embedding: torch.Tensor,
        sliding_attention_impl: AttentionImpl = flash_attn_2_varlen,
        full_attention_impl: AttentionImpl = xformers_cutlass_varlen,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.embedding = FrozenVocabulary(frozen_embedding, architecture)
        pattern = (["sliding", "sliding", "full"] * 5)[: architecture.layers]
        if len(pattern) != architecture.layers:
            raise ValueError("student architecture cannot exceed the 15-layer teacher pull-down")
        prefix_pattern = pattern[:-1] if architecture.layers == 15 else pattern
        self.blocks = nn.ModuleList(
            Project01Block(
                architecture,
                attention_kind=kind,
                attention_impl=(
                    full_attention_impl if kind == "full" else sliding_attention_impl
                ),
            )
            for kind in prefix_pattern
        )
        self.tail_blocks = nn.ModuleList(
            TeacherFaithfulTailBlock(
                architecture,
                attention_kind=kind,
                attention_impl=(
                    full_attention_impl if kind == "full" else sliding_attention_impl
                ),
            )
            for kind in (("sliding", "full") if architecture.layers == 15 else ())
        )
        self.final_norm = RMSNorm(architecture.hidden_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = 0.5 / math.sqrt(self.architecture.hidden_size)
        bound = math.sqrt(3.0) * std
        with torch.no_grad():
            for block in (*self.blocks, *self.tail_blocks):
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

    def freeze_prefix_for_tail_retraining(self) -> None:
        if self.architecture.layers != 15 or len(self.blocks) != 14 or len(self.tail_blocks) != 2:
            raise RuntimeError("tail retraining requires 14 prefix blocks and two tail blocks")
        for block in self.blocks:
            block.requires_grad_(False)
        for block in self.tail_blocks:
            block.requires_grad_(True)
        self.final_norm.requires_grad_(False)
        frozen_prefix = [
            parameter.requires_grad
            for block in self.blocks
            for parameter in block.parameters()
        ]
        trainable_tail = [
            parameter.requires_grad
            for block in self.tail_blocks
            for parameter in block.parameters()
        ]
        frozen_final_norm = [
            parameter.requires_grad for parameter in self.final_norm.parameters()
        ]
        if not frozen_prefix or any(frozen_prefix):
            raise RuntimeError("student prefix freeze did not cover every prefix parameter")
        if not trainable_tail or not all(trainable_tail):
            raise RuntimeError("student tail freeze left a tail parameter non-trainable")
        if not frozen_final_norm or any(frozen_final_norm):
            raise RuntimeError("student tail freeze made final RMSNorm trainable")

    def forward_prefix14(
        self,
        input_ids: torch.Tensor,
        attention_metadata: VarlenAttentionMetadata,
    ) -> torch.Tensor:
        if self.architecture.layers != 15 or len(self.blocks) != 14:
            raise RuntimeError("prefix14 forward requires exactly 14 student prefix blocks")
        if input_ids.ndim != 1 or input_ids.dtype != torch.long:
            raise TypeError("input_ids must be one-dimensional int64")
        attention_metadata.validate_for_model_forward(input_ids.numel())
        if input_ids.numel() > self.architecture.max_physical_tokens:
            raise ValueError("student physical batch exceeds 131072 tokens")
        hidden = self.embedding(input_ids) * math.sqrt(self.architecture.hidden_size)
        for block in self.blocks:
            hidden = block(hidden, attention_metadata)
        return hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_metadata: VarlenAttentionMetadata,
        *,
        return_logits: bool = False,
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
        for block in self.tail_blocks:
            if activation_checkpointing and torch.is_grad_enabled():
                x = checkpoint(
                    block,
                    x,
                    attention_metadata,
                    use_reentrant=False,
                )
            else:
                x = block(x, attention_metadata)
        layer_hidden[self.architecture.layers] = x
        final_hidden = self.final_norm(x)
        logits = None
        if return_logits:
            last_token_indices = attention_metadata.cu_seqlens[1:].to(dtype=torch.long) - 1
            logits = self.embedding.logits(final_hidden.index_select(0, last_token_indices))
            logits = torch.tanh(logits.float() / 30.0).mul(30.0)
        return StudentOutput(
            layer_hidden=layer_hidden,
            final_hidden=final_hidden,
            logits=logits,
        )


def assert_bf16_training_state(model: nn.Module) -> None:
    invalid = [(name, parameter.dtype) for name, parameter in model.named_parameters() if parameter.dtype != torch.bfloat16]
    if invalid:
        raise TypeError(f"student parameters must all be BF16: {invalid[:8]}")


def build_student(
    architecture: StudentArchitecture,
    *,
    frozen_embedding: torch.Tensor,
    frozen_final_norm_weight: torch.Tensor,
    device: torch.device | str,
) -> Project01Student:
    expected_shape = (architecture.hidden_size,)
    if frozen_final_norm_weight.shape != expected_shape:
        raise ValueError(
            "frozen final norm shape must be "
            f"{expected_shape}, got {tuple(frozen_final_norm_weight.shape)}"
        )
    if frozen_final_norm_weight.dtype != torch.bfloat16:
        raise TypeError(
            "frozen final norm must be BF16, got "
            f"{frozen_final_norm_weight.dtype}"
        )
    if frozen_final_norm_weight.requires_grad:
        raise ValueError("frozen final norm must have requires_grad=False")
    target_device = torch.device(device)
    if frozen_final_norm_weight.device != target_device:
        raise RuntimeError(
            "frozen final norm must already reside on the student device: "
            f"{frozen_final_norm_weight.device} != {target_device}"
        )
    model = Project01Student(
        architecture,
        frozen_embedding=frozen_embedding,
    ).to(target_device)
    with torch.no_grad():
        model.final_norm.weight.copy_(frozen_final_norm_weight)
    model.final_norm.weight.requires_grad_(False)
    assert_bf16_training_state(model)
    return model
