#!/usr/bin/env python3
"""PyTorch CPU fp16 inference for the Project 01 Gemma 4 26B A4B teacher."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    torch._dynamo.config.capture_scalar_outputs = True
    torch._dynamo.config.capture_dynamic_output_shape_ops = True
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    torch._dynamo.config.accumulated_recompile_limit = max(
        torch._dynamo.config.accumulated_recompile_limit,
        256,
    )
except AttributeError:
    pass


NUM_LAYERS = 30
EMBED_DIM = 2816
VOCAB_SIZE = 262144
NUM_HEADS = 16
LOCAL_NUM_KV_HEADS = 8
GLOBAL_NUM_KV_HEADS = 2
LOCAL_HEAD_DIM = 256
GLOBAL_HEAD_DIM = 512
DENSE_HIDDEN_DIM = 2112
NUM_EXPERTS = 128
EXPERT_DIM = 704
TOP_K_EXPERTS = 8
VECTORIZED_MOE_ROUTE_LIMIT = 256
SLIDING_WINDOW_SIZE = 1024
FINAL_LOGIT_SOFTCAP = 30.0
K_MASK = -2.3819763e38
DEFAULT_COMPILE_MODE = "reduce-overhead"
DEFAULT_TORCH_CPU_THREADS = max(1, min(8, os.cpu_count() or 1))

PAD_ID = 0
BOS_ID = 2
EOS_ID = 1
END_OF_TURN_ID = 106
BEGIN_OF_TOOL_RESPONSE_ID = 50

DEFAULT_TOKENIZER = Path("cache/gemma/tokenizer/tokenizer_gemma4.model")


def configure_torch_cpu_threads(num_threads: int | None = None) -> int:
    threads = int(num_threads or DEFAULT_TORCH_CPU_THREADS)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(threads, 8)))
    except RuntimeError:
        pass
    return threads


def is_global_layer(layer: int) -> bool:
    return layer % 6 == 5


def render_gguf_chat_prompt(prompt: str, *, system_prompt: str = "") -> str:
    turns: list[str] = []
    if system_prompt.strip():
        turns.append(f"<|turn>system\n{system_prompt.strip()}<turn|>")
    turns.append(f"<|turn>user\n{prompt.strip()}<turn|>")
    turns.append("<|turn>model\n<|channel>thought\n<channel|>")
    return "\n".join(turns)


class SentencePieceGemma4Tokenizer:
    """Minimal Gemma 4 tokenizer wrapper."""

    def __init__(self, model_path: Path = DEFAULT_TOKENIZER):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Gemma 4 tokenizer model not found: {model_path}. "
                "Expected the cached Gemma 4 tokenizer model."
            )
        import sentencepiece as spm  # pylint: disable=import-outside-toplevel

        self._sp = spm.SentencePieceProcessor()
        self._sp.Load(str(model_path))

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        token_ids = list(self._sp.EncodeAsIds(text))
        if add_bos:
            token_ids.insert(0, BOS_ID)
        if add_eos:
            token_ids.append(EOS_ID)
        return token_ids

    def decode(self, token_ids: list[int] | tuple[int, ...] | np.ndarray) -> str:
        if isinstance(token_ids, np.ndarray):
            token_ids = token_ids.astype(np.int64).tolist()
        return self._sp.DecodeIds([int(token_id) for token_id in token_ids])


def build_positions_from_mask(input_mask: torch.Tensor) -> torch.Tensor:
    positions = torch.cumsum(input_mask.to(torch.int64), dim=-1)
    return positions - (positions >= 1).to(torch.int64)


def make_causal_attention_mask(input_mask: torch.Tensor) -> torch.Tensor:
    if input_mask.ndim != 2:
        raise ValueError(f"input mask must be 2D [B, L], got {tuple(input_mask.shape)}")
    seq_len = input_mask.shape[-1]
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=input_mask.device))
    return input_mask[:, None, :] & causal[None, :, :]


def make_sliding_mask(
    positions: torch.Tensor,
    *,
    cache_positions: torch.Tensor | None,
    sliding_window_size: int,
) -> torch.Tensor:
    if cache_positions is None:
        cache_positions = positions
    cache_positions = cache_positions[:, None, :]
    positions = positions[:, :, None]
    return (cache_positions > positions - sliding_window_size) & (
        cache_positions < positions + sliding_window_size
    )


def rms_norm(x: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    var = torch.mean(x_f32 * x_f32, dim=-1, keepdim=True)
    y = x_f32 * torch.rsqrt(var + 1e-6)
    if scale is not None:
        y = y * scale.to(torch.float32)
    return y.to(x.dtype)


def apply_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    base_frequency: int,
    rope_proportion: float,
    scale_factor: float = 1.0,
) -> torch.Tensor:
    head_dim = x.shape[-1]
    rope_angles = int(rope_proportion * head_dim // 2)
    nope_angles = head_dim // 2 - rope_angles
    exponents = (2.0 / head_dim) * torch.arange(
        0, rope_angles, dtype=torch.float32, device=x.device
    )
    timescale = torch.pow(torch.tensor(float(base_frequency), dtype=torch.float32), exponents)
    if nope_angles:
        timescale = torch.cat(
            [timescale, torch.full((nope_angles,), float("inf"), dtype=torch.float32, device=x.device)]
        )
    sinusoid_inp = positions.to(torch.float32)[..., None] / timescale[None, None, :]
    sinusoid_inp = sinusoid_inp[..., None, :]
    if scale_factor < 1.0:
        raise ValueError(f"scale_factor must be >= 1.0, got {scale_factor}")
    sinusoid_inp = sinusoid_inp / scale_factor
    sin = torch.sin(sinusoid_inp)
    cos = torch.cos(sinusoid_inp)
    first_half, second_half = torch.chunk(x, 2, dim=-1)
    first_part = first_half * cos - second_half * sin
    second_part = second_half * cos + first_half * sin
    return torch.cat([first_part, second_part], dim=-1).to(x.dtype)


def _nested_get(tree: dict[str, Any], path: str) -> torch.Tensor:
    node: Any = tree
    for part in path.split("/"):
        node = node[part]
    return node


def load_torch_npy_tree_checkpoint(
    checkpoint: Path,
    *,
    mmap_mode: str | None = "r",
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    manifest_path = checkpoint / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "project01-npy-tree":
        raise ValueError(f"{checkpoint} is not a Project01 npy-tree checkpoint")

    params: dict[str, Any] = {}
    for row in manifest["arrays"]:
        array = np.load(checkpoint / row["file"], mmap_mode=mmap_mode, allow_pickle=False)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The given NumPy array is not writable.*",
                category=UserWarning,
            )
            tensor = torch.from_numpy(array)
        if str(device) != "cpu":
            tensor = tensor.to(device)
        node = params
        target = row["target"]
        for key in target[:-1]:
            node = node.setdefault(key, {})
        node[target[-1]] = tensor
    return params


@dataclasses.dataclass
class TorchGemma4DistillationBuffers:
    logits: torch.Tensor
    hidden_states: dict[int, torch.Tensor]
    final_hidden_states: torch.Tensor | None = None


@dataclasses.dataclass
class TorchGemma4Output:
    logits: torch.Tensor
    cache: dict[str, dict[str, torch.Tensor]] | None = None
    hidden_states: torch.Tensor | None = None
    layer_hidden_states: dict[int, torch.Tensor] | None = None


class TorchGemma4ForCausalLM:
    """Text-only Gemma4_26B_A4B forward using the Project01 npy-tree tensor layout."""

    def __init__(
        self,
        params: dict[str, Any],
        *,
        device: torch.device | str = "cpu",
        compile_model: bool = True,
        compile_mode: str = DEFAULT_COMPILE_MODE,
    ):
        self.params = params
        self.device = torch.device(device)
        self.compile_model = compile_model
        self.compile_mode = compile_mode
        self._compiled_embed = None
        self._compiled_blocks = []
        self._compiled_final_logits = None
        if self.compile_model:
            self.compile()

    def compile(self) -> "TorchGemma4ForCausalLM":
        self._compiled_embed = torch.compile(
            self.embed,
            mode=self.compile_mode,
            fullgraph=False,
            dynamic=False,
        )
        self._compiled_blocks = [
            torch.compile(
                self._block_compile_target(layer),
                mode=self.compile_mode,
                fullgraph=False,
                dynamic=False,
            )
            for layer in range(NUM_LAYERS)
        ]
        self._compiled_final_logits = torch.compile(
            self.final_logits,
            mode=self.compile_mode,
            fullgraph=False,
            dynamic=False,
        )
        return self

    def _block_compile_target(self, layer: int):
        def block_fn(
            x: torch.Tensor,
            positions: torch.Tensor,
            cache: dict[str, torch.Tensor] | None,
            attention_mask: torch.Tensor,
        ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
            return self.block(layer, x, positions, cache, attention_mask)

        return block_fn

    def init_cache(
        self,
        *,
        batch_size: int,
        cache_length: int,
        dtype: torch.dtype = torch.float16,
    ) -> dict[str, dict[str, torch.Tensor]]:
        cache: dict[str, dict[str, torch.Tensor]] = {}
        for layer in range(NUM_LAYERS):
            kv_heads = GLOBAL_NUM_KV_HEADS if is_global_layer(layer) else LOCAL_NUM_KV_HEADS
            head_dim = GLOBAL_HEAD_DIM if is_global_layer(layer) else LOCAL_HEAD_DIM
            cache[f"layer_{layer}"] = {
                "k": torch.zeros(
                    (batch_size, cache_length, kv_heads, head_dim),
                    dtype=dtype,
                    device=self.device,
                ),
                "v": torch.zeros(
                    (batch_size, cache_length, kv_heads, head_dim),
                    dtype=dtype,
                    device=self.device,
                ),
                "end_index": torch.zeros((batch_size,), dtype=torch.int64, device=self.device),
                "positions": torch.zeros((batch_size, cache_length), dtype=torch.int64, device=self.device),
            }
        return cache

    @torch.inference_mode()
    def __call__(
        self,
        tokens: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        cache: dict[str, dict[str, torch.Tensor]] | None = None,
        return_last_only: bool = False,
        return_hidden_states: bool = False,
        hidden_layer_numbers: tuple[int, ...] | list[int] | None = None,
        logit_token_ids: torch.Tensor | np.ndarray | list[int] | tuple[int, ...] | None = None,
    ) -> TorchGemma4Output:
        tokens = tokens.to(self.device, dtype=torch.long)
        normalized_hidden_layer_numbers = self._normalize_hidden_layer_numbers(hidden_layer_numbers)
        normalized_logit_token_ids = self._normalize_logit_token_ids(logit_token_ids)
        inputs_mask = tokens != PAD_ID
        if positions is None:
            positions = build_positions_from_mask(inputs_mask)
        else:
            positions = positions.to(self.device, dtype=torch.long)
        if attention_mask is None:
            attention_mask = make_causal_attention_mask(inputs_mask)
        else:
            attention_mask = attention_mask.to(self.device, dtype=torch.bool)
        if cache is not None:
            cache_len = next(iter(cache.values()))["k"].shape[1]
            if attention_mask.shape[-1] < cache_len:
                attention_mask = F.pad(attention_mask, (0, cache_len - attention_mask.shape[-1]), value=False)
            elif attention_mask.shape[-1] > cache_len:
                attention_mask = attention_mask[..., :cache_len]

        x = self.run_embed(tokens)
        x, new_cache, layer_hidden_states = self.apply_blocks(
            x,
            positions,
            attention_mask,
            cache,
            hidden_layer_numbers=normalized_hidden_layer_numbers,
        )
        logits, x = self.run_final_logits(
            x,
            inputs_mask,
            return_last_only=return_last_only,
            logit_token_ids=normalized_logit_token_ids,
        )
        return TorchGemma4Output(
            logits=logits,
            cache=None if cache is None else new_cache,
            hidden_states=x if return_hidden_states else None,
            layer_hidden_states=layer_hidden_states or None,
        )

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        embedding = _nested_get(self.params, "embedder/input_embedding")
        x = embedding[tokens]
        return (x * math.sqrt(EMBED_DIM)).to(torch.float16)

    def decode(self, x: torch.Tensor, logit_token_ids: torch.Tensor | None = None) -> torch.Tensor:
        embedding = _nested_get(self.params, "embedder/input_embedding")
        if logit_token_ids is not None:
            selected_embedding = embedding.index_select(0, logit_token_ids.to(embedding.device))
            if selected_embedding.device != x.device:
                selected_embedding = selected_embedding.to(x.device)
            return torch.matmul(x, selected_embedding.T)
        logits = torch.matmul(x, embedding.T)
        return logits

    def final_logits(
        self,
        x: torch.Tensor,
        inputs_mask: torch.Tensor,
        *,
        return_last_only: bool,
        logit_token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = rms_norm(x, _nested_get(self.params, "final_norm/scale"))

        if return_last_only:
            last_input_token_idx = torch.sum(inputs_mask.to(torch.long), dim=-1) - 1
            x = x[torch.arange(x.shape[0], device=x.device), last_input_token_idx, :]

        logits = self.decode(x, logit_token_ids=logit_token_ids)
        logits = torch.tanh(logits / FINAL_LOGIT_SOFTCAP) * FINAL_LOGIT_SOFTCAP
        return logits, x

    def run_embed(self, tokens: torch.Tensor) -> torch.Tensor:
        fn = self._compiled_embed or self.embed
        return fn(tokens)

    def run_final_logits(
        self,
        x: torch.Tensor,
        inputs_mask: torch.Tensor,
        *,
        return_last_only: bool,
        logit_token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fn = self._compiled_final_logits or self.final_logits
        return fn(x, inputs_mask, return_last_only=return_last_only, logit_token_ids=logit_token_ids)

    def run_block(
        self,
        layer: int,
        x: torch.Tensor,
        positions: torch.Tensor,
        cache: dict[str, torch.Tensor] | None,
        attention_mask: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        if self._compiled_blocks:
            return self._compiled_blocks[layer](x, positions, cache, attention_mask)
        return self.block(layer, x, positions, cache, attention_mask)

    def apply_blocks(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor,
        cache: dict[str, dict[str, torch.Tensor]] | None,
        *,
        hidden_layer_numbers: tuple[int, ...] = (),
    ) -> tuple[torch.Tensor, dict[str, dict[str, torch.Tensor]], dict[int, torch.Tensor]]:
        old_cache = cache or {}
        new_cache: dict[str, dict[str, torch.Tensor]] = {}
        layer_hidden_states: dict[int, torch.Tensor] = {}
        hidden_layer_set = set(hidden_layer_numbers)
        for layer in range(NUM_LAYERS):
            layer_cache, x = self.run_block(
                layer,
                x,
                positions,
                old_cache.get(f"layer_{layer}"),
                attention_mask,
            )
            new_cache[f"layer_{layer}"] = layer_cache
            layer_number = layer + 1
            if layer_number in hidden_layer_set:
                layer_hidden_states[layer_number] = x
        return x, new_cache, layer_hidden_states

    def block(
        self,
        layer: int,
        x: torch.Tensor,
        positions: torch.Tensor,
        cache: dict[str, torch.Tensor] | None,
        attention_mask: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        prefix = f"layer_{layer}"
        p = self.params[prefix]

        inputs_normalized = rms_norm(x, p["pre_attention_norm"]["scale"])
        layer_cache, attn_output = self.attention(layer, inputs_normalized, positions, cache, attention_mask)
        attn_output = rms_norm(attn_output, p["post_attention_norm"]["scale"])
        attn_output = attn_output + x

        dense_out = rms_norm(attn_output, p["pre_ffw2_norm"]["scale"])
        dense_out = self.feed_forward(dense_out, p["mlp2"]["gating_einsum"], p["mlp2"]["linear"])
        dense_out = rms_norm(dense_out, p["post_ffw2_norm"]["scale"])

        moe_in = rms_norm(attn_output, p["pre_ffw_norm"]["scale"])
        moe_out = self.moe(layer, moe_in, attn_output)
        moe_out = rms_norm(moe_out, p["post_ffw1_norm"]["scale"])

        outputs = rms_norm(dense_out + moe_out, p["post_ffw_norm"]["scale"])
        outputs = outputs + attn_output
        outputs = outputs * p["skip_scale"].to(outputs.dtype)
        return layer_cache, outputs

    def attention(
        self,
        layer: int,
        x: torch.Tensor,
        positions: torch.Tensor,
        cache: dict[str, torch.Tensor] | None,
        attention_mask: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        p = self.params[f"layer_{layer}"]["attn"]
        global_layer = is_global_layer(layer)
        kv_heads = GLOBAL_NUM_KV_HEADS if global_layer else LOCAL_NUM_KV_HEADS
        head_dim = GLOBAL_HEAD_DIM if global_layer else LOCAL_HEAD_DIM
        base_frequency = 1_000_000 if global_layer else 10_000
        rope_proportion = 0.25 if global_layer else 1.0

        query_proj = torch.einsum("btd,ndh->btnh", x, p["q_einsum"]["w"])
        query_proj = rms_norm(query_proj, p["query_norm"]["scale"])
        query_proj = apply_rope(
            query_proj,
            positions,
            base_frequency=base_frequency,
            rope_proportion=rope_proportion,
        )

        if global_layer:
            output = torch.einsum("bsd,kdh->bskh", x, p["k_einsum"]["w"])
            key_proj = output
            value_proj = output
        else:
            key_proj, value_proj = torch.einsum("bsd,ckdh->cbskh", x, p["kv_einsum"]["w"])

        key_proj = rms_norm(key_proj, p["key_norm"]["scale"])
        value_proj = rms_norm(value_proj, None)
        key_proj = apply_rope(
            key_proj,
            positions,
            base_frequency=base_frequency,
            rope_proportion=rope_proportion,
        )

        cache_positions: torch.Tensor | None
        if cache is not None:
            end_index = cache["end_index"]
            cache_size = cache["v"].shape[1]
            seq_len = x.shape[1]
            indices = (end_index[:, None] + torch.arange(seq_len, device=x.device)[None, :]) % cache_size
            batch_indices = torch.arange(x.shape[0], device=x.device)[:, None]

            value_cache = cache["v"].clone()
            key_cache = cache["k"].clone()
            positions_cache = cache["positions"].clone()
            value_cache[batch_indices, indices] = value_proj
            key_cache[batch_indices, indices] = key_proj
            positions_cache[batch_indices, indices] = positions

            value_proj = value_cache
            key_proj = key_cache
            cache_positions = positions_cache
        else:
            cache_positions = None

        bsz, query_len, _, _ = query_proj.shape
        query_for_logits = query_proj.to(torch.float32).reshape(
            bsz,
            query_len,
            kv_heads,
            NUM_HEADS // kv_heads,
            head_dim,
        )
        logits = torch.einsum("btkgh,bskh->btkgs", query_for_logits, key_proj.to(torch.float32))
        logits = logits.reshape(bsz, query_len, NUM_HEADS, key_proj.shape[1])

        attn_mask = attention_mask
        if not global_layer:
            attn_mask = attn_mask & make_sliding_mask(
                positions,
                cache_positions=cache_positions,
                sliding_window_size=SLIDING_WINDOW_SIZE,
            )

        padded_logits = torch.where(
            attn_mask[:, :, None, :],
            logits,
            torch.tensor(K_MASK, dtype=logits.dtype, device=logits.device),
        )
        probs = torch.softmax(padded_logits, dim=-1).to(key_proj.dtype)

        probs_grouped = probs.reshape(
            bsz,
            query_len,
            kv_heads,
            NUM_HEADS // kv_heads,
            key_proj.shape[1],
        )
        encoded = torch.einsum("btkgs,bskh->btkgh", probs_grouped, value_proj)
        encoded = encoded.reshape(bsz, query_len, NUM_HEADS, head_dim)
        attn_output = torch.einsum("btnh,nhd->btd", encoded, p["attn_vec_einsum"]["w"])

        new_cache = {"v": value_proj, "k": key_proj}
        if cache is not None:
            new_cache["end_index"] = cache["end_index"] + x.shape[1]
            if cache_positions is None:
                raise AssertionError("cache_positions should be set when cache is used")
            new_cache["positions"] = cache_positions
        return new_cache, attn_output

    @staticmethod
    def feed_forward(x: torch.Tensor, gating_weight: torch.Tensor, linear_weight: torch.Tensor) -> torch.Tensor:
        gate = torch.einsum("...f,nhf->...nh", x, gating_weight)
        activations = F.gelu(gate[..., 0, :], approximate="tanh") * gate[..., 1, :]
        return torch.einsum("...h,hf->...f", activations, linear_weight)

    def moe(self, layer: int, x: torch.Tensor, unnormalized_x: torch.Tensor) -> torch.Tensor:
        p = self.params[f"layer_{layer}"]["mlp"]
        router_input = rms_norm(unnormalized_x, None)
        router_input = router_input * torch.rsqrt(
            torch.tensor(float(EMBED_DIM), dtype=router_input.dtype, device=router_input.device)
        )
        router_input = router_input * p["router_scale"].to(router_input.dtype)
        router_logits = torch.einsum("bsd,de->bse", router_input, p["router_logits"]["w"])
        router_probs = torch.softmax(router_logits.to(torch.float32), dim=-1)
        top_probs, choices = torch.topk(router_probs, TOP_K_EXPERTS, dim=-1)
        weights = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(top_probs.dtype).tiny)

        flat_x = x.reshape(-1, x.shape[-1])
        flat_choices = choices.reshape(-1, TOP_K_EXPERTS)
        flat_weights = weights.reshape(-1, TOP_K_EXPERTS).to(x.dtype)

        gate_w = p["gating_einsum"]["w"]
        linear_w = p["linear"]["w"]
        per_expert_scale = p["per_expert_scale"].to(x.dtype)

        route_token_idx = (
            torch.arange(flat_x.shape[0], device=x.device)[:, None]
            .expand(-1, TOP_K_EXPERTS)
            .reshape(-1)
        )
        route_expert_idx = flat_choices.reshape(-1)
        route_weights = flat_weights.reshape(-1)

        if route_expert_idx.numel() <= VECTORIZED_MOE_ROUTE_LIMIT:
            return self._moe_vectorized_routes(
                flat_x,
                route_token_idx,
                route_expert_idx,
                route_weights,
                gate_w,
                linear_w,
                per_expert_scale,
                out_shape=x.shape,
            )

        return self._moe_static_expert_loop(
            flat_x,
            route_token_idx,
            route_expert_idx,
            route_weights,
            gate_w,
            linear_w,
            per_expert_scale,
            out_shape=x.shape,
        )

    @staticmethod
    def _moe_static_expert_loop(
        flat_x: torch.Tensor,
        route_token_idx: torch.Tensor,
        route_expert_idx: torch.Tensor,
        route_weights: torch.Tensor,
        gate_w: torch.Tensor,
        linear_w: torch.Tensor,
        per_expert_scale: torch.Tensor,
        *,
        out_shape: torch.Size,
    ) -> torch.Tensor:
        output = torch.zeros_like(flat_x)
        for expert in range(NUM_EXPERTS):
            selected = route_expert_idx == expert
            token_idx = route_token_idx[selected]
            expert_x = flat_x[token_idx]
            gate = torch.einsum("bd,khd->bkh", expert_x, gate_w[expert])
            activation = F.gelu(gate[:, 0, :], approximate="tanh") * gate[:, 1, :]
            expert_out = torch.matmul(activation, linear_w[expert])
            expert_out = expert_out * per_expert_scale[expert]
            expert_out = expert_out * route_weights[selected, None]
            output.index_add_(0, token_idx, expert_out)
        return output.reshape(out_shape)

    @staticmethod
    def _moe_vectorized_routes(
        flat_x: torch.Tensor,
        route_token_idx: torch.Tensor,
        route_expert_idx: torch.Tensor,
        route_weights: torch.Tensor,
        gate_w: torch.Tensor,
        linear_w: torch.Tensor,
        per_expert_scale: torch.Tensor,
        *,
        out_shape: torch.Size,
    ) -> torch.Tensor:
        selected_x = flat_x[route_token_idx]
        selected_gate_w = gate_w[route_expert_idx]
        gate = torch.einsum("rd,rkhd->rkh", selected_x, selected_gate_w)
        activation = F.gelu(gate[:, 0, :], approximate="tanh") * gate[:, 1, :]
        selected_linear_w = linear_w[route_expert_idx]
        expert_out = torch.bmm(activation[:, None, :], selected_linear_w).squeeze(1)
        expert_out = expert_out * per_expert_scale[route_expert_idx, None]
        expert_out = expert_out * route_weights[:, None]
        output = torch.zeros_like(flat_x)
        output.index_add_(0, route_token_idx, expert_out)
        return output.reshape(out_shape)

    @torch.inference_mode()
    def logits_for_tokens(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        *,
        return_last_only: bool = True,
        logit_token_ids: torch.Tensor | np.ndarray | list[int] | tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        return self(
            tokens,
            positions=positions,
            attention_mask=attention_mask,
            return_last_only=return_last_only,
            logit_token_ids=logit_token_ids,
        ).logits

    @torch.inference_mode()
    def prefill_with_cache(
        self,
        tokens: torch.Tensor,
        cache: dict[str, dict[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, dict[str, dict[str, torch.Tensor]]]:
        out = self(tokens, cache=cache, return_last_only=True)
        if out.cache is None:
            raise AssertionError("cache was provided but model returned no cache")
        return out.logits, out.cache

    @torch.inference_mode()
    def decode_one_token(
        self,
        token: torch.Tensor,
        position: torch.Tensor,
        attention_mask: torch.Tensor,
        cache: dict[str, dict[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, dict[str, dict[str, torch.Tensor]]]:
        out = self(
            token,
            positions=position,
            attention_mask=attention_mask,
            cache=cache,
            return_last_only=False,
        )
        if out.cache is None:
            raise AssertionError("cache was provided but model returned no cache")
        return out.logits[:, 0, :], out.cache

    def run_logits_for_tokens(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        *,
        return_last_only: bool = True,
        logit_token_ids: torch.Tensor | np.ndarray | list[int] | tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        return self.logits_for_tokens(
            tokens,
            positions=positions,
            attention_mask=attention_mask,
            return_last_only=return_last_only,
            logit_token_ids=logit_token_ids,
        )

    @torch.inference_mode()
    def distillation_buffers_for_tokens(
        self,
        tokens: torch.Tensor,
        *,
        hidden_layer_numbers: tuple[int, ...] | list[int],
        logit_token_ids: torch.Tensor | np.ndarray | list[int] | tuple[int, ...] | None = None,
        positions: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        return_last_only: bool = False,
        return_final_hidden_states: bool = False,
    ) -> TorchGemma4DistillationBuffers:
        out = self(
            tokens,
            positions=positions,
            attention_mask=attention_mask,
            return_last_only=return_last_only,
            return_hidden_states=return_final_hidden_states,
            hidden_layer_numbers=hidden_layer_numbers,
            logit_token_ids=logit_token_ids,
        )
        if out.layer_hidden_states is None:
            raise AssertionError("distillation buffer request did not capture any hidden states")
        return TorchGemma4DistillationBuffers(
            logits=out.logits,
            hidden_states=out.layer_hidden_states,
            final_hidden_states=out.hidden_states,
        )

    def run_prefill_with_cache(
        self,
        tokens: torch.Tensor,
        cache: dict[str, dict[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, dict[str, dict[str, torch.Tensor]]]:
        return self.prefill_with_cache(tokens, cache)

    def run_decode_one_token(
        self,
        token: torch.Tensor,
        position: torch.Tensor,
        attention_mask: torch.Tensor,
        cache: dict[str, dict[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, dict[str, dict[str, torch.Tensor]]]:
        return self.decode_one_token(token, position, attention_mask, cache)

    @torch.inference_mode()
    def generate(
        self,
        token_ids: list[int],
        *,
        max_new_tokens: int,
        cache_length: int,
        end_tokens: tuple[int, ...] = (EOS_ID, END_OF_TURN_ID, BEGIN_OF_TOOL_RESPONSE_ID),
        progress_callback: Callable[[int, int, list[int]], None] | None = None,
    ) -> list[int]:
        if not token_ids:
            raise ValueError("token_ids must not be empty")
        if len(token_ids) > cache_length:
            raise ValueError(f"prompt length {len(token_ids)} exceeds cache length {cache_length}")

        tokens = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        cache = self.init_cache(batch_size=1, cache_length=cache_length, dtype=torch.float16)
        _, cache = self.run_prefill_with_cache(tokens, cache)
        cache = self._set_cache_end_index(cache, len(token_ids) - 1)

        last_token = token_ids[-1]
        last_token_pos = len(token_ids) - 1
        predicted: list[int] = []
        full_attention_mask = torch.ones((1, cache_length), dtype=torch.bool, device=self.device)

        for _ in range(max_new_tokens):
            used_cache_length = int(next(iter(cache.values()))["end_index"][0].item())
            if used_cache_length >= cache_length - 1:
                break
            step_mask = torch.arange(cache_length, device=self.device) < (used_cache_length + 1)
            attention_mask = (full_attention_mask & step_mask)[None, :, :]
            token_tensor = torch.tensor([[last_token]], dtype=torch.long, device=self.device)
            pos_tensor = torch.tensor([[last_token_pos]], dtype=torch.long, device=self.device)
            logits, cache = self.run_decode_one_token(token_tensor, pos_tensor, attention_mask, cache)
            next_token = int(torch.argmax(logits, dim=-1).item())
            predicted.append(next_token)
            if progress_callback is not None:
                progress_callback(len(predicted), next_token, predicted.copy())
            if next_token in end_tokens:
                break
            last_token = next_token
            last_token_pos += 1

        return predicted

    @staticmethod
    def _set_cache_end_index(
        cache: dict[str, dict[str, torch.Tensor]],
        value: int,
    ) -> dict[str, dict[str, torch.Tensor]]:
        updated: dict[str, dict[str, torch.Tensor]] = {}
        for layer_name, layer_cache in cache.items():
            layer_updated = dict(layer_cache)
            layer_updated["end_index"] = torch.full_like(layer_cache["end_index"], fill_value=value)
            updated[layer_name] = layer_updated
        return updated

    @staticmethod
    def _normalize_hidden_layer_numbers(
        hidden_layer_numbers: tuple[int, ...] | list[int] | None,
    ) -> tuple[int, ...]:
        if hidden_layer_numbers is None:
            return ()
        normalized = tuple(int(layer_number) for layer_number in hidden_layer_numbers)
        seen: set[int] = set()
        for layer_number in normalized:
            if layer_number < 1 or layer_number > NUM_LAYERS:
                raise ValueError(
                    f"hidden layer number must be in [1, {NUM_LAYERS}], got {layer_number}"
                )
            if layer_number in seen:
                raise ValueError(f"duplicate hidden layer number: {layer_number}")
            seen.add(layer_number)
        return normalized

    def _normalize_logit_token_ids(
        self,
        logit_token_ids: torch.Tensor | np.ndarray | list[int] | tuple[int, ...] | None,
    ) -> torch.Tensor | None:
        if logit_token_ids is None:
            return None
        if isinstance(logit_token_ids, torch.Tensor):
            token_ids = logit_token_ids.to(self.device, dtype=torch.long)
        else:
            token_ids = torch.as_tensor(logit_token_ids, dtype=torch.long, device=self.device)
        if token_ids.ndim != 1:
            raise ValueError(f"logit_token_ids must be 1D, got {tuple(token_ids.shape)}")
        if token_ids.numel() == 0:
            raise ValueError("logit_token_ids must not be empty")
        min_id = int(torch.min(token_ids).item())
        max_id = int(torch.max(token_ids).item())
        if min_id < 0 or max_id >= VOCAB_SIZE:
            raise ValueError(f"logit_token_ids out of range: min={min_id}, max={max_id}")
        return token_ids


def topk_payload(logits: torch.Tensor, *, k: int) -> dict[str, Any]:
    if logits.ndim == 3:
        logits = logits[:, -1, :]
    if logits.ndim != 2 or logits.shape[0] != 1:
        raise ValueError(f"expected logits shape [1, V] or [1, L, V], got {tuple(logits.shape)}")
    values, indices = torch.topk(logits[0].to(torch.float32), k)
    return {
        "top_token_ids": [int(x) for x in indices.cpu().tolist()],
        "top_logits": [float(x) for x in values.cpu().tolist()],
    }
