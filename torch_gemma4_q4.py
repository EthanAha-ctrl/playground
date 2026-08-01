#!/usr/bin/env python3
"""PyTorch CPU Q4 inference for the Project 01 Gemma 4 26B A4B teacher."""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from gguf_reader import (
    GGUFReader,
    Q4_0_BLOCK_BYTES,
    Q6_K_BLOCK_BYTES,
    QK4_0,
    QK_K,
    TensorInfo,
    dequantize_q4_0,
    dequantize_q6_k,
)
from torch_gemma4_fp16 import (
    DEFAULT_COMPILE_MODE,
    EMBED_DIM,
    FINAL_LOGIT_SOFTCAP,
    GLOBAL_HEAD_DIM,
    GLOBAL_NUM_KV_HEADS,
    K_MASK,
    LOCAL_HEAD_DIM,
    LOCAL_NUM_KV_HEADS,
    NUM_EXPERTS,
    NUM_HEADS,
    SLIDING_WINDOW_SIZE,
    TOP_K_EXPERTS,
    TorchGemma4ForCausalLM,
    VOCAB_SIZE,
    apply_rope,
    is_global_layer,
    make_sliding_mask,
    rms_norm,
    _nested_get,
)


QUANTIZED_GGML_TYPES = {"Q4_0", "Q6_K"}
DEFAULT_DECODE_CHUNK_ROWS = 8192
DEFAULT_EXPERT_CACHE_LIMIT_BYTES = 16 * 1024**3


def _as_contiguous_float32(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.float32)


def _qkv_matrix_to_jax(array: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    heads, input_dim, head_dim = target_shape
    return array.reshape(heads, head_dim, input_dim).transpose(0, 2, 1)


def _attn_output_to_jax(array: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    heads, head_dim, output_dim = target_shape
    return array.reshape(output_dim, heads, head_dim).transpose(1, 2, 0)


def _apply_project01_transform(
    transform: str,
    arrays: list[np.ndarray],
    target_shape: tuple[int, ...],
) -> np.ndarray:
    if transform == "identity":
        result = arrays[0]
    elif transform == "qkv_matrix_to_jax":
        result = _qkv_matrix_to_jax(arrays[0], target_shape)
    elif transform == "kv_pair_to_jax":
        result = np.stack(
            [_qkv_matrix_to_jax(arrays[0], target_shape[1:]), _qkv_matrix_to_jax(arrays[1], target_shape[1:])],
            axis=0,
        )
    elif transform == "attn_output_to_jax":
        result = _attn_output_to_jax(arrays[0], target_shape)
    elif transform == "dense_gating_to_jax":
        result = np.stack(arrays, axis=0)
    elif transform == "dense_down_to_jax":
        result = arrays[0].T
    elif transform == "router_to_jax":
        result = arrays[0].T
    elif transform == "expert_gating_to_jax":
        result = arrays[0].reshape(target_shape)
    elif transform == "expert_down_to_jax":
        result = arrays[0].transpose(0, 2, 1)
    else:
        raise ValueError(f"unsupported Project01 GGUF transform: {transform}")

    if tuple(result.shape) != target_shape:
        raise ValueError(f"{transform}: expected {target_shape}, got {tuple(result.shape)}")
    return _as_contiguous_float32(result)


def _qkv_matrix_to_project01_torch(tensor: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    heads, input_dim, head_dim = target_shape
    return tensor.reshape(heads, head_dim, input_dim).transpose(1, 2)


def _attn_output_to_project01_torch(tensor: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    heads, head_dim, output_dim = target_shape
    return tensor.reshape(output_dim, heads, head_dim).permute(1, 2, 0)


def _apply_project01_transform_torch(
    transform: str,
    tensors: list[torch.Tensor],
    target_shape: tuple[int, ...],
) -> torch.Tensor:
    if transform == "identity":
        result = tensors[0]
    elif transform == "qkv_matrix_to_jax":
        result = _qkv_matrix_to_project01_torch(tensors[0], target_shape)
    elif transform == "kv_pair_to_jax":
        result = torch.stack(
            [
                _qkv_matrix_to_project01_torch(tensors[0], target_shape[1:]),
                _qkv_matrix_to_project01_torch(tensors[1], target_shape[1:]),
            ],
            dim=0,
        )
    elif transform == "attn_output_to_jax":
        result = _attn_output_to_project01_torch(tensors[0], target_shape)
    elif transform == "dense_gating_to_jax":
        result = torch.stack(tensors, dim=0)
    elif transform == "dense_down_to_jax":
        result = tensors[0].T
    elif transform == "router_to_jax":
        result = tensors[0].T
    elif transform == "expert_gating_to_jax":
        result = tensors[0].reshape(target_shape)
    elif transform == "expert_down_to_jax":
        result = tensors[0].transpose(1, 2)
    else:
        raise ValueError(f"unsupported Project01 GGUF transform: {transform}")

    if tuple(result.shape) != target_shape:
        raise ValueError(f"{transform}: expected {target_shape}, got {tuple(result.shape)}")
    return result.contiguous().to(torch.float32)


def _half_from_payload_bytes(payload: torch.Tensor) -> torch.Tensor:
    return payload.contiguous().view(torch.float16).to(torch.float32)


def _dequantize_q4_0_torch(payload: torch.Tensor, n_elements: int) -> torch.Tensor:
    if n_elements % QK4_0 != 0:
        raise ValueError(f"Q4_0 element count is not divisible by {QK4_0}: {n_elements}")
    block_count = n_elements // QK4_0
    blocks = payload.reshape(block_count, Q4_0_BLOCK_BYTES)
    scales = _half_from_payload_bytes(blocks[:, :2]).reshape(block_count, 1)
    qs = blocks[:, 2:].to(torch.int16)
    values = torch.empty((block_count, QK4_0), dtype=torch.float32, device=payload.device)
    values[:, : QK4_0 // 2] = ((qs & 0x0F) - 8).to(torch.float32)
    values[:, QK4_0 // 2 :] = ((qs >> 4) - 8).to(torch.float32)
    values *= scales
    return values.reshape(n_elements)


def _dequantize_q6_k_torch(payload: torch.Tensor, n_elements: int) -> torch.Tensor:
    if n_elements % QK_K != 0:
        raise ValueError(f"Q6_K element count is not divisible by {QK_K}: {n_elements}")
    block_count = n_elements // QK_K
    blocks = payload.reshape(block_count, Q6_K_BLOCK_BYTES)
    ql = blocks[:, : QK_K // 2].to(torch.int16)
    qh = blocks[:, QK_K // 2 : QK_K // 2 + QK_K // 4].to(torch.int16)
    scales = blocks[:, QK_K // 2 + QK_K // 4 : QK_K // 2 + QK_K // 4 + QK_K // 16]
    scales = scales.contiguous().view(torch.int8).to(torch.int16)
    block_scales = _half_from_payload_bytes(blocks[:, -2:]).reshape(block_count, 1)
    values = torch.empty((block_count, QK_K), dtype=torch.float32, device=payload.device)

    lane = torch.arange(32, device=payload.device)
    scale_lane = lane // 16
    for half in range(2):
        ql_offset = half * 64
        qh_offset = half * 32
        scale_offset = half * 8
        out_offset = half * 128
        qh_part = qh[:, qh_offset : qh_offset + 32]
        ql_low = ql[:, ql_offset : ql_offset + 32]
        ql_high = ql[:, ql_offset + 32 : ql_offset + 64]

        q1 = ((ql_low & 0x0F) | (((qh_part >> 0) & 0x03) << 4)) - 32
        q2 = ((ql_high & 0x0F) | (((qh_part >> 2) & 0x03) << 4)) - 32
        q3 = ((ql_low >> 4) | (((qh_part >> 4) & 0x03) << 4)) - 32
        q4 = ((ql_high >> 4) | (((qh_part >> 6) & 0x03) << 4)) - 32

        values[:, out_offset + lane] = (
            q1.to(torch.float32) * scales[:, scale_offset + scale_lane].to(torch.float32)
        )
        values[:, out_offset + 32 + lane] = (
            q2.to(torch.float32) * scales[:, scale_offset + 2 + scale_lane].to(torch.float32)
        )
        values[:, out_offset + 64 + lane] = (
            q3.to(torch.float32) * scales[:, scale_offset + 4 + scale_lane].to(torch.float32)
        )
        values[:, out_offset + 96 + lane] = (
            q4.to(torch.float32) * scales[:, scale_offset + 6 + scale_lane].to(torch.float32)
        )

    values *= block_scales
    return values.reshape(n_elements)


class GGUFQuantizedTensor:
    """Memory-mapped GGUF tensor with whole-tensor and first-dimension dequant helpers."""

    def __init__(self, reader: GGUFReader, info: TensorInfo):
        if info.type_name not in QUANTIZED_GGML_TYPES:
            raise ValueError(f"{info.name}: expected quantized GGML type, got {info.type_name}")
        self.reader = reader
        self.info = info
        self.logical_shape = info.logical_shape
        self.n_elements = info.n_elements
        self._payload = np.memmap(
            reader.path,
            mode="r",
            dtype=np.uint8,
            offset=reader.data_start + info.offset,
            shape=(info.payload_nbytes,),
        )
        self._cuda_payloads: dict[str, torch.Tensor] = {}

    @property
    def block_size(self) -> int:
        if self.info.type_name == "Q4_0":
            return QK4_0
        if self.info.type_name == "Q6_K":
            return QK_K
        raise AssertionError(f"unsupported quantized type: {self.info.type_name}")

    @property
    def block_nbytes(self) -> int:
        if self.info.type_name == "Q4_0":
            return Q4_0_BLOCK_BYTES
        if self.info.type_name == "Q6_K":
            return Q6_K_BLOCK_BYTES
        raise AssertionError(f"unsupported quantized type: {self.info.type_name}")

    @property
    def row_elements(self) -> int:
        total = 1
        for dim in self.logical_shape[1:]:
            total *= dim
        return total

    @property
    def row_blocks(self) -> int:
        if self.row_elements % self.block_size != 0:
            raise ValueError(
                f"{self.info.name}: first-dimension row size {self.row_elements} "
                f"is not divisible by block size {self.block_size}"
            )
        return self.row_elements // self.block_size

    def _dequant_payload(self, payload: np.ndarray, n_elements: int) -> np.ndarray:
        if self.info.type_name == "Q4_0":
            return dequantize_q4_0(payload, n_elements, dtype=np.float32)
        if self.info.type_name == "Q6_K":
            return dequantize_q6_k(payload, n_elements, dtype=np.float32)
        raise AssertionError(f"unsupported quantized type: {self.info.type_name}")

    def _payload_for_blocks(self, start_block: int, block_count: int) -> np.ndarray:
        start = start_block * self.block_nbytes
        end = start + block_count * self.block_nbytes
        return self._payload[start:end]

    def payload_tensor(self, device: torch.device | str) -> torch.Tensor:
        device_obj = torch.device(device)
        if device_obj.type != "cuda":
            raise ValueError(f"{self.info.name}: packed payload residency is only supported on CUDA")
        key = str(device_obj)
        cached = self._cuda_payloads.get(key)
        if cached is None:
            cached = torch.tensor(self._payload, dtype=torch.uint8, device=device_obj)
            self._cuda_payloads[key] = cached
        return cached

    def _payload_tensor_for_blocks(
        self,
        start_block: int,
        block_count: int,
        *,
        device: torch.device | str,
    ) -> torch.Tensor:
        start = start_block * self.block_nbytes
        end = start + block_count * self.block_nbytes
        return self.payload_tensor(device)[start:end]

    def dequantize_torch(self, *, device: torch.device | str) -> torch.Tensor:
        payload = self.payload_tensor(device)
        if self.info.type_name == "Q4_0":
            return _dequantize_q4_0_torch(payload, self.n_elements).reshape(self.logical_shape)
        if self.info.type_name == "Q6_K":
            return _dequantize_q6_k_torch(payload, self.n_elements).reshape(self.logical_shape)
        raise AssertionError(f"unsupported quantized type: {self.info.type_name}")

    def dequantize_first_dim_range_torch(
        self,
        start: int,
        stop: int,
        *,
        device: torch.device | str,
    ) -> torch.Tensor:
        if len(self.logical_shape) < 2:
            raise ValueError(f"{self.info.name}: first-dimension slicing requires rank >= 2")
        if start < 0 or stop < start or stop > self.logical_shape[0]:
            raise IndexError(f"{self.info.name}: invalid row range [{start}, {stop})")
        row_count = stop - start
        payload = self._payload_tensor_for_blocks(
            start * self.row_blocks,
            row_count * self.row_blocks,
            device=device,
        )
        n_elements = row_count * self.row_elements
        if self.info.type_name == "Q4_0":
            values = _dequantize_q4_0_torch(payload, n_elements)
        elif self.info.type_name == "Q6_K":
            values = _dequantize_q6_k_torch(payload, n_elements)
        else:
            raise AssertionError(f"unsupported quantized type: {self.info.type_name}")
        return values.reshape((row_count, *self.logical_shape[1:]))

    def dequantize_first_dim_torch(
        self,
        indices: np.ndarray | list[int] | int,
        *,
        device: torch.device | str,
    ) -> torch.Tensor:
        if isinstance(indices, int):
            row = self.dequantize_first_dim_range_torch(indices, indices + 1, device=device)
            return row[0]

        index_array = np.asarray(indices, dtype=np.int64)
        flat_indices = index_array.reshape(-1)
        if flat_indices.size == 0:
            return torch.empty(
                (*index_array.shape, *self.logical_shape[1:]),
                dtype=torch.float32,
                device=torch.device(device),
            )

        rows = [
            self.dequantize_first_dim_range_torch(int(row_id), int(row_id) + 1, device=device)[0]
            for row_id in flat_indices
        ]
        stacked = torch.stack(rows, dim=0)
        return stacked.reshape((*index_array.shape, *self.logical_shape[1:]))

    def dequantize(self) -> np.ndarray:
        return self._dequant_payload(self._payload, self.n_elements).reshape(self.logical_shape)

    def dequantize_first_dim_range(self, start: int, stop: int) -> np.ndarray:
        if len(self.logical_shape) < 2:
            raise ValueError(f"{self.info.name}: first-dimension slicing requires rank >= 2")
        if start < 0 or stop < start or stop > self.logical_shape[0]:
            raise IndexError(f"{self.info.name}: invalid row range [{start}, {stop})")
        row_count = stop - start
        payload = self._payload_for_blocks(start * self.row_blocks, row_count * self.row_blocks)
        values = self._dequant_payload(payload, row_count * self.row_elements)
        return values.reshape((row_count, *self.logical_shape[1:]))

    def dequantize_first_dim(self, indices: np.ndarray | list[int] | int) -> np.ndarray:
        if isinstance(indices, int):
            row = self.dequantize_first_dim_range(indices, indices + 1)
            return row[0]

        index_array = np.asarray(indices, dtype=np.int64)
        flat_indices = index_array.reshape(-1)
        if flat_indices.size == 0:
            return np.empty((*index_array.shape, *self.logical_shape[1:]), dtype=np.float32)

        rows = [self.dequantize_first_dim_range(int(row_id), int(row_id) + 1)[0] for row_id in flat_indices]
        stacked = np.stack(rows, axis=0)
        return stacked.reshape((*index_array.shape, *self.logical_shape[1:]))


class Q4Project01Tensor:
    """A Project01-layout tensor backed by one or more quantized GGUF tensors."""

    def __init__(
        self,
        sources: list[GGUFQuantizedTensor],
        *,
        transform: str,
        target_shape: tuple[int, ...],
        target_text: str,
    ):
        self.sources = sources
        self.transform = transform
        self.target_shape = target_shape
        self.target_text = target_text

    @property
    def shape(self) -> tuple[int, ...]:
        return self.target_shape

    def dequantize(self, *, device: torch.device | str = "cpu") -> torch.Tensor:
        device_obj = torch.device(device)
        if device_obj.type == "cuda":
            tensors = [source.dequantize_torch(device=device_obj) for source in self.sources]
            return _apply_project01_transform_torch(self.transform, tensors, self.target_shape)
        arrays = [source.dequantize() for source in self.sources]
        transformed = _apply_project01_transform(self.transform, arrays, self.target_shape)
        return torch.from_numpy(transformed).to(device=device_obj, dtype=torch.float32)

    def dequantize_rows(
        self,
        indices: np.ndarray | list[int],
        *,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        if self.transform != "identity" or len(self.sources) != 1:
            raise ValueError(f"{self.target_text}: row dequant is only supported for identity tensors")
        device_obj = torch.device(device)
        if device_obj.type == "cuda":
            return self.sources[0].dequantize_first_dim_torch(indices, device=device_obj)
        rows = self.sources[0].dequantize_first_dim(indices)
        if tuple(rows.shape[-len(self.target_shape[1:]) :]) != self.target_shape[1:]:
            raise ValueError(f"{self.target_text}: unexpected row shape {rows.shape}")
        return torch.from_numpy(_as_contiguous_float32(rows)).to(device=device_obj, dtype=torch.float32)

    def dequantize_row_range(
        self,
        start: int,
        stop: int,
        *,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        if self.transform != "identity" or len(self.sources) != 1:
            raise ValueError(f"{self.target_text}: row-range dequant is only supported for identity tensors")
        device_obj = torch.device(device)
        if device_obj.type == "cuda":
            return self.sources[0].dequantize_first_dim_range_torch(start, stop, device=device_obj)
        rows = self.sources[0].dequantize_first_dim_range(start, stop)
        return torch.from_numpy(_as_contiguous_float32(rows)).to(device=device_obj, dtype=torch.float32)

    def dequantize_expert(self, expert: int, *, device: torch.device | str = "cpu") -> torch.Tensor:
        if len(self.sources) != 1:
            raise ValueError(f"{self.target_text}: expert dequant expects exactly one source tensor")
        device_obj = torch.device(device)
        if device_obj.type == "cuda":
            source_row = self.sources[0].dequantize_first_dim_torch(expert, device=device_obj)
            if self.transform == "expert_gating_to_jax":
                transformed = source_row.reshape(self.target_shape[1:])
            elif self.transform == "expert_down_to_jax":
                transformed = source_row.T
            else:
                raise ValueError(f"{self.target_text}: expert dequant is not supported for {self.transform}")
            return transformed.contiguous().to(torch.float32)

        source_row = self.sources[0].dequantize_first_dim(expert)
        if self.transform == "expert_gating_to_jax":
            transformed = source_row.reshape(self.target_shape[1:])
        elif self.transform == "expert_down_to_jax":
            transformed = source_row.T
        else:
            raise ValueError(f"{self.target_text}: expert dequant is not supported for {self.transform}")
        return torch.from_numpy(_as_contiguous_float32(transformed)).to(device=device_obj, dtype=torch.float32)

    def make_payloads_resident(self, *, device: torch.device | str) -> int:
        resident_bytes = 0
        for source in self.sources:
            before = len(source._cuda_payloads)
            source.payload_tensor(device)
            if len(source._cuda_payloads) > before:
                resident_bytes += source.info.payload_nbytes
        return resident_bytes


def _set_nested(tree: dict[str, Any], path: list[str], value: Any) -> None:
    node = tree
    for key in path[:-1]:
        node = node.setdefault(key, {})
    node[path[-1]] = value


def _materialize_float_sources(
    reader: GGUFReader,
    sources: list[str],
    transform: str,
    target_shape: tuple[int, ...],
) -> torch.Tensor:
    arrays = [reader.read_tensor(source, dtype=np.float32) for source in sources]
    transformed = _apply_project01_transform(transform, arrays, target_shape)
    return torch.from_numpy(transformed)


def load_torch_q4_gguf_checkpoint(
    gguf_path: Path,
    *,
    mapping_checkpoint: Path,
) -> dict[str, Any]:
    """Build a Project01 parameter tree backed by a QAT Q4 GGUF file.

    ``mapping_checkpoint`` is the existing fp16 npy-tree checkpoint. Its manifest is the
    source of truth for GGUF source names and Project01 target transforms.
    """

    reader = GGUFReader(gguf_path, max_array_values=0)
    manifest_path = mapping_checkpoint / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    params: dict[str, Any] = {}
    quantized_sources: dict[str, GGUFQuantizedTensor] = {}

    for row in manifest["arrays"]:
        sources = [str(source) for source in row["sources"]]
        target_shape = tuple(int(dim) for dim in row["shape"])
        infos = [reader.tensor_map[source] for source in sources]
        if any(info.type_name in QUANTIZED_GGML_TYPES for info in infos):
            if not all(info.type_name in QUANTIZED_GGML_TYPES for info in infos):
                raise ValueError(f"{row['target_text']}: mixed quantized and float sources are unsupported")
            source_tensors = [
                quantized_sources.setdefault(info.name, GGUFQuantizedTensor(reader, info)) for info in infos
            ]
            value: Any = Q4Project01Tensor(
                source_tensors,
                transform=str(row["transform"]),
                target_shape=target_shape,
                target_text=str(row["target_text"]),
            )
        else:
            value = _materialize_float_sources(reader, sources, str(row["transform"]), target_shape)
        _set_nested(params, [str(part) for part in row["target"]], value)

    return params


def _iter_project01_quantized_tensors(tree: Any):
    if isinstance(tree, Q4Project01Tensor):
        yield tree
    elif isinstance(tree, dict):
        for value in tree.values():
            yield from _iter_project01_quantized_tensors(value)


class TorchGemma4Q4ForCausalLM(TorchGemma4ForCausalLM):
    """Text-only Gemma4_26B_A4B W4A32 forward from QAT Q4 GGUF weights."""

    def __init__(
        self,
        params: dict[str, Any],
        *,
        device: torch.device | str = "cpu",
        compile_model: bool = False,
        compile_mode: str = DEFAULT_COMPILE_MODE,
        decode_chunk_rows: int = DEFAULT_DECODE_CHUNK_ROWS,
        cache_dequantized_weights: bool = True,
        expert_cache_limit_bytes: int = DEFAULT_EXPERT_CACHE_LIMIT_BYTES,
    ):
        if compile_model:
            raise ValueError("Q4 inference uses lazy GGUF dequantization and does not support torch.compile")
        self.decode_chunk_rows = int(decode_chunk_rows)
        self.cache_dequantized_weights = bool(cache_dequantized_weights)
        self.expert_cache_limit_bytes = int(expert_cache_limit_bytes)
        self._weight_cache: dict[str, torch.Tensor] = {}
        self._expert_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._expert_cache_bytes = 0
        self._embedding_cache: torch.Tensor | None = None
        super().__init__(
            params,
            device=device,
            compile_model=False,
            compile_mode=compile_mode,
        )

    def init_cache(
        self,
        *,
        batch_size: int,
        cache_length: int,
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, dict[str, torch.Tensor]]:
        return super().init_cache(batch_size=batch_size, cache_length=cache_length, dtype=torch.float32)

    def _weight(self, value: torch.Tensor | Q4Project01Tensor) -> torch.Tensor:
        if isinstance(value, Q4Project01Tensor):
            if not self.cache_dequantized_weights or self._is_expert_tensor(value):
                return value.dequantize(device=self.device)
            cached = self._weight_cache.get(value.target_text)
            if cached is None:
                cached = value.dequantize(device=self.device)
                self._weight_cache[value.target_text] = cached
            return cached
        return value.to(device=self.device, dtype=torch.float32)

    def _expert_weight(self, value: Q4Project01Tensor, expert: int) -> torch.Tensor:
        if not self.cache_dequantized_weights or self.expert_cache_limit_bytes <= 0:
            return value.dequantize_expert(expert, device=self.device)
        key = f"{value.target_text}:{expert}"
        cached = self._expert_cache.get(key)
        if cached is not None:
            self._expert_cache.move_to_end(key)
            return cached
        cached = value.dequantize_expert(expert, device=self.device)
        self._cache_expert_tensor(key, cached)
        return cached

    @staticmethod
    def _is_expert_tensor(value: Q4Project01Tensor) -> bool:
        return value.target_text.endswith("/mlp/gating_einsum/w") or value.target_text.endswith(
            "/mlp/linear/w"
        )

    def _cache_expert_tensor(self, key: str, tensor: torch.Tensor) -> None:
        tensor_bytes = tensor.numel() * tensor.element_size()
        if tensor_bytes > self.expert_cache_limit_bytes:
            return
        while (
            self._expert_cache
            and self._expert_cache_bytes + tensor_bytes > self.expert_cache_limit_bytes
        ):
            _, evicted = self._expert_cache.popitem(last=False)
            self._expert_cache_bytes -= evicted.numel() * evicted.element_size()
        self._expert_cache[key] = tensor
        self._expert_cache_bytes += tensor_bytes

    def _embedding_weight(self) -> torch.Tensor:
        embedding = _nested_get(self.params, "embedder/input_embedding")
        if not isinstance(embedding, Q4Project01Tensor):
            return embedding.to(device=self.device, dtype=torch.float32)
        if not self.cache_dequantized_weights:
            return embedding.dequantize(device=self.device)
        if self._embedding_cache is None:
            self._embedding_cache = embedding.dequantize(device=self.device)
        return self._embedding_cache

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        embedding = _nested_get(self.params, "embedder/input_embedding")
        if not isinstance(embedding, Q4Project01Tensor) or self._embedding_cache is not None:
            x = self._embedding_weight()[tokens]
            return x * math.sqrt(EMBED_DIM)
        if self.cache_dequantized_weights and tokens.numel() > 8:
            x = self._embedding_weight()[tokens]
            return x * math.sqrt(EMBED_DIM)
        token_ids = tokens.detach().cpu().numpy()
        rows = embedding.dequantize_rows(token_ids.reshape(-1), device=self.device)
        x = rows.reshape((*tokens.shape, EMBED_DIM))
        return x * math.sqrt(EMBED_DIM)

    def decode(self, x: torch.Tensor, logit_token_ids: torch.Tensor | None = None) -> torch.Tensor:
        embedding = _nested_get(self.params, "embedder/input_embedding")
        flat_x = x.reshape(-1, x.shape[-1]).to(device=self.device, dtype=torch.float32)

        if logit_token_ids is not None:
            if isinstance(embedding, Q4Project01Tensor):
                if self.cache_dequantized_weights and self._embedding_cache is not None:
                    rows = self._embedding_cache.index_select(0, logit_token_ids)
                else:
                    rows = embedding.dequantize_rows(
                        logit_token_ids.detach().cpu().numpy(),
                        device=self.device,
                    )
            else:
                rows = embedding.index_select(0, logit_token_ids.to(embedding.device))
                rows = rows.to(device=self.device, dtype=torch.float32)
            logits = torch.matmul(flat_x, rows.T)
            return logits.reshape((*x.shape[:-1], logit_token_ids.numel()))

        logits = torch.empty((flat_x.shape[0], self._vocab_size()), dtype=torch.float32, device=self.device)

        if isinstance(embedding, Q4Project01Tensor) and self.cache_dequantized_weights:
            logits = torch.matmul(flat_x, self._embedding_weight().T)
        elif isinstance(embedding, Q4Project01Tensor):
            for start in range(0, self._vocab_size(), self.decode_chunk_rows):
                stop = min(start + self.decode_chunk_rows, self._vocab_size())
                chunk = embedding.dequantize_row_range(start, stop, device=self.device)
                logits[:, start:stop] = torch.matmul(flat_x, chunk.T)
        else:
            logits = torch.matmul(flat_x, embedding.to(device=self.device, dtype=torch.float32).T)
        return logits.reshape((*x.shape[:-1], self._vocab_size()))

    @staticmethod
    def _vocab_size() -> int:
        return VOCAB_SIZE

    def final_logits(
        self,
        x: torch.Tensor,
        inputs_mask: torch.Tensor,
        *,
        return_last_only: bool,
        logit_token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = rms_norm(x, self._weight(_nested_get(self.params, "final_norm/scale")))

        if return_last_only:
            last_input_token_idx = torch.sum(inputs_mask.to(torch.long), dim=-1) - 1
            x = x[torch.arange(x.shape[0], device=x.device), last_input_token_idx, :]

        logits = self.decode(x, logit_token_ids=logit_token_ids)
        logits = torch.tanh(logits / FINAL_LOGIT_SOFTCAP) * FINAL_LOGIT_SOFTCAP
        return logits, x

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

        inputs_normalized = rms_norm(x, self._weight(p["pre_attention_norm"]["scale"]))
        layer_cache, attn_output = self.attention(layer, inputs_normalized, positions, cache, attention_mask)
        attn_output = rms_norm(attn_output, self._weight(p["post_attention_norm"]["scale"]))
        attn_output = attn_output + x

        dense_out = rms_norm(attn_output, self._weight(p["pre_ffw2_norm"]["scale"]))
        dense_out = self.feed_forward(dense_out, p["mlp2"]["gating_einsum"], p["mlp2"]["linear"])
        dense_out = rms_norm(dense_out, self._weight(p["post_ffw2_norm"]["scale"]))

        moe_in = rms_norm(attn_output, self._weight(p["pre_ffw_norm"]["scale"]))
        moe_out = self.moe(layer, moe_in, attn_output)
        moe_out = rms_norm(moe_out, self._weight(p["post_ffw1_norm"]["scale"]))

        outputs = rms_norm(dense_out + moe_out, self._weight(p["post_ffw_norm"]["scale"]))
        outputs = outputs + attn_output
        outputs = outputs * self._weight(p["skip_scale"]).to(outputs.dtype)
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

        query_proj = torch.einsum("btd,ndh->btnh", x, self._weight(p["q_einsum"]["w"]))
        query_proj = rms_norm(query_proj, self._weight(p["query_norm"]["scale"]))
        query_proj = apply_rope(
            query_proj,
            positions,
            base_frequency=base_frequency,
            rope_proportion=rope_proportion,
        )

        if global_layer:
            output = torch.einsum("bsd,kdh->bskh", x, self._weight(p["k_einsum"]["w"]))
            key_proj = output
            value_proj = output
        else:
            key_proj, value_proj = torch.einsum("bsd,ckdh->cbskh", x, self._weight(p["kv_einsum"]["w"]))

        key_proj = rms_norm(key_proj, self._weight(p["key_norm"]["scale"]))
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
        attn_output = torch.einsum("btnh,nhd->btd", encoded, self._weight(p["attn_vec_einsum"]["w"]))

        new_cache = {"v": value_proj, "k": key_proj}
        if cache is not None:
            new_cache["end_index"] = cache["end_index"] + x.shape[1]
            if cache_positions is None:
                raise AssertionError("cache_positions should be set when cache is used")
            new_cache["positions"] = cache_positions
        return new_cache, attn_output

    def feed_forward(
        self,
        x: torch.Tensor,
        gating_weight: torch.Tensor | Q4Project01Tensor,
        linear_weight: torch.Tensor | Q4Project01Tensor,
    ) -> torch.Tensor:
        gate = torch.einsum("...f,nhf->...nh", x, self._weight(gating_weight))
        activations = F.gelu(gate[..., 0, :], approximate="tanh") * gate[..., 1, :]
        return torch.einsum("...h,hf->...f", activations, self._weight(linear_weight))

    def moe(self, layer: int, x: torch.Tensor, unnormalized_x: torch.Tensor) -> torch.Tensor:
        p = self.params[f"layer_{layer}"]["mlp"]
        router_input = rms_norm(unnormalized_x, None)
        router_input = router_input * torch.rsqrt(
            torch.tensor(float(EMBED_DIM), dtype=router_input.dtype, device=router_input.device)
        )
        router_input = router_input * self._weight(p["router_scale"]).to(router_input.dtype)
        router_logits = torch.einsum("bsd,de->bse", router_input, self._weight(p["router_logits"]["w"]))
        router_probs = torch.softmax(router_logits.to(torch.float32), dim=-1)
        top_probs, choices = torch.topk(router_probs, TOP_K_EXPERTS, dim=-1)
        weights = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(top_probs.dtype).tiny)

        flat_x = x.reshape(-1, x.shape[-1])
        flat_choices = choices.reshape(-1, TOP_K_EXPERTS)
        flat_weights = weights.reshape(-1, TOP_K_EXPERTS).to(torch.float32)

        gate_w = p["gating_einsum"]["w"]
        linear_w = p["linear"]["w"]
        if not isinstance(gate_w, Q4Project01Tensor) or not isinstance(linear_w, Q4Project01Tensor):
            raise TypeError("Q4 MoE path expects quantized expert tensors")
        per_expert_scale = self._weight(p["per_expert_scale"])

        route_token_idx = (
            torch.arange(flat_x.shape[0], device=x.device)[:, None]
            .expand(-1, TOP_K_EXPERTS)
            .reshape(-1)
        )
        route_expert_idx = flat_choices.reshape(-1)
        route_weights = flat_weights.reshape(-1)

        output = torch.zeros_like(flat_x, dtype=torch.float32)
        for expert in range(NUM_EXPERTS):
            selected = route_expert_idx == expert
            if not bool(torch.any(selected).item()):
                continue
            token_idx = route_token_idx[selected]
            expert_x = flat_x[token_idx]
            gate = torch.einsum("bd,khd->bkh", expert_x, self._expert_weight(gate_w, expert))
            activation = F.gelu(gate[:, 0, :], approximate="tanh") * gate[:, 1, :]
            expert_out = torch.matmul(activation, self._expert_weight(linear_w, expert))
            expert_out = expert_out * per_expert_scale[expert]
            expert_out = expert_out * route_weights[selected, None]
            output.index_add_(0, token_idx, expert_out)
        return output.reshape(x.shape)


class TorchGemma4Q4W4ABF16Reference(TorchGemma4Q4ForCausalLM):
    """CUDA W4ABF16 reference with packed quantized payloads resident on GPU."""

    def __init__(
        self,
        params: dict[str, Any],
        *,
        device: torch.device | str = "cuda",
        compile_model: bool = False,
        compile_mode: str = DEFAULT_COMPILE_MODE,
        decode_chunk_rows: int = DEFAULT_DECODE_CHUNK_ROWS,
        cache_dequantized_weights: bool = False,
        expert_cache_limit_bytes: int = 0,
    ):
        device_obj = torch.device(device)
        if device_obj.type != "cuda":
            raise ValueError(f"W4ABF16 reference requires a CUDA device, got {device_obj}")
        if not torch.cuda.is_available():
            raise RuntimeError("W4ABF16 reference requested but CUDA is not available")
        self.compute_dtype = torch.bfloat16
        super().__init__(
            params,
            device=device_obj,
            compile_model=compile_model,
            compile_mode=compile_mode,
            decode_chunk_rows=decode_chunk_rows,
            cache_dequantized_weights=cache_dequantized_weights,
            expert_cache_limit_bytes=expert_cache_limit_bytes,
        )
        self.resident_quantized_payload_bytes = self._make_quantized_payloads_resident()

    @property
    def numeric_mode(self) -> str:
        return "W4ABF16"

    def _to_compute_dtype(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.is_floating_point():
            return tensor.to(device=self.device, dtype=self.compute_dtype)
        return tensor.to(device=self.device)

    def _rms_norm(self, x: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
        x = x.to(self.compute_dtype)
        var = torch.mean(x * x, dim=-1, keepdim=True)
        eps = torch.tensor(1e-6, dtype=self.compute_dtype, device=x.device)
        y = x * torch.rsqrt(var + eps)
        if scale is not None:
            y = y * scale.to(device=x.device, dtype=self.compute_dtype)
        return y.to(self.compute_dtype)

    def _apply_rope(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        *,
        base_frequency: int,
        rope_proportion: float,
    ) -> torch.Tensor:
        x = x.to(self.compute_dtype)
        head_dim = x.shape[-1]
        rope_angles = int(rope_proportion * head_dim // 2)
        nope_angles = head_dim // 2 - rope_angles
        exponents = (2.0 / head_dim) * torch.arange(
            0,
            rope_angles,
            dtype=self.compute_dtype,
            device=x.device,
        )
        timescale = torch.pow(
            torch.tensor(float(base_frequency), dtype=self.compute_dtype, device=x.device),
            exponents,
        )
        if nope_angles:
            timescale = torch.cat(
                [
                    timescale,
                    torch.full(
                        (nope_angles,),
                        float("inf"),
                        dtype=self.compute_dtype,
                        device=x.device,
                    ),
                ]
            )
        sinusoid_inp = positions.to(self.compute_dtype)[..., None] / timescale[None, None, :]
        sinusoid_inp = sinusoid_inp[..., None, :]
        sin = torch.sin(sinusoid_inp)
        cos = torch.cos(sinusoid_inp)
        first_half, second_half = torch.chunk(x, 2, dim=-1)
        first_part = first_half * cos - second_half * sin
        second_part = second_half * cos + first_half * sin
        return torch.cat([first_part, second_part], dim=-1).to(self.compute_dtype)

    def _matmul(self, lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        lhs = lhs.to(device=self.device, dtype=self.compute_dtype)
        rhs = rhs.to(device=self.device, dtype=self.compute_dtype)
        if lhs.shape[-1] != rhs.shape[0]:
            raise ValueError(f"matmul shape mismatch: {tuple(lhs.shape)} x {tuple(rhs.shape)}")

        out_shape = (*lhs.shape[:-1], rhs.shape[1])
        lhs_2d = lhs.reshape(-1, lhs.shape[-1]).contiguous()
        rhs_2d = rhs.reshape(rhs.shape[0], rhs.shape[1])
        out = torch.matmul(lhs_2d, rhs_2d)
        return out.reshape(out_shape).to(self.compute_dtype)

    def init_cache(
        self,
        *,
        batch_size: int,
        cache_length: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, dict[str, torch.Tensor]]:
        del dtype
        return TorchGemma4ForCausalLM.init_cache(
            self,
            batch_size=batch_size,
            cache_length=cache_length,
            dtype=self.compute_dtype,
        )

    def _make_quantized_payloads_resident(self) -> int:
        resident_sources: dict[int, GGUFQuantizedTensor] = {}
        for tensor in _iter_project01_quantized_tensors(self.params):
            for source in tensor.sources:
                resident_sources[id(source)] = source
        for source in resident_sources.values():
            source.payload_tensor(self.device)
        return sum(source.info.payload_nbytes for source in resident_sources.values())

    def _weight(self, value: torch.Tensor | Q4Project01Tensor) -> torch.Tensor:
        if isinstance(value, Q4Project01Tensor):
            if not self.cache_dequantized_weights or self._is_expert_tensor(value):
                return value.dequantize(device=self.device).to(self.compute_dtype)
            cached = self._weight_cache.get(value.target_text)
            if cached is None:
                cached = value.dequantize(device=self.device).to(self.compute_dtype)
                self._weight_cache[value.target_text] = cached
            return cached
        return self._to_compute_dtype(value)

    def _expert_weight(self, value: Q4Project01Tensor, expert: int) -> torch.Tensor:
        if not self.cache_dequantized_weights or self.expert_cache_limit_bytes <= 0:
            return value.dequantize_expert(expert, device=self.device).to(self.compute_dtype)
        key = f"{value.target_text}:{expert}"
        cached = self._expert_cache.get(key)
        if cached is not None:
            self._expert_cache.move_to_end(key)
            return cached
        cached = value.dequantize_expert(expert, device=self.device).to(self.compute_dtype)
        self._cache_expert_tensor(key, cached)
        return cached

    def _embedding_weight(self) -> torch.Tensor:
        embedding = _nested_get(self.params, "embedder/input_embedding")
        if not isinstance(embedding, Q4Project01Tensor):
            return embedding.to(device=self.device, dtype=self.compute_dtype)
        if not self.cache_dequantized_weights:
            return embedding.dequantize(device=self.device).to(self.compute_dtype)
        if self._embedding_cache is None:
            self._embedding_cache = embedding.dequantize(device=self.device).to(self.compute_dtype)
        return self._embedding_cache

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        embedding = _nested_get(self.params, "embedder/input_embedding")
        if not isinstance(embedding, Q4Project01Tensor) or self._embedding_cache is not None:
            x = self._embedding_weight()[tokens]
            return (x * math.sqrt(EMBED_DIM)).to(self.compute_dtype)
        if self.cache_dequantized_weights and tokens.numel() > 8:
            x = self._embedding_weight()[tokens]
            return (x * math.sqrt(EMBED_DIM)).to(self.compute_dtype)
        token_ids = tokens.detach().cpu().numpy()
        rows = embedding.dequantize_rows(token_ids.reshape(-1), device=self.device).to(self.compute_dtype)
        x = rows.reshape((*tokens.shape, EMBED_DIM))
        return (x * math.sqrt(EMBED_DIM)).to(self.compute_dtype)

    def decode(self, x: torch.Tensor, logit_token_ids: torch.Tensor | None = None) -> torch.Tensor:
        embedding = _nested_get(self.params, "embedder/input_embedding")
        flat_x = x.reshape(-1, x.shape[-1]).to(device=self.device, dtype=self.compute_dtype)

        if logit_token_ids is not None:
            if isinstance(embedding, Q4Project01Tensor):
                if self.cache_dequantized_weights and self._embedding_cache is not None:
                    rows = self._embedding_cache.index_select(0, logit_token_ids)
                else:
                    rows = embedding.dequantize_rows(
                        logit_token_ids.detach().cpu().numpy(),
                        device=self.device,
                    ).to(self.compute_dtype)
            else:
                rows = embedding.index_select(0, logit_token_ids.to(embedding.device))
                rows = rows.to(device=self.device, dtype=self.compute_dtype)
            logits = self._matmul(flat_x, rows.T)
            return logits.reshape((*x.shape[:-1], logit_token_ids.numel()))

        logits = torch.empty(
            (flat_x.shape[0], self._vocab_size()),
            dtype=self.compute_dtype,
            device=self.device,
        )

        if isinstance(embedding, Q4Project01Tensor) and self.cache_dequantized_weights:
            logits = self._matmul(flat_x, self._embedding_weight().T)
        elif isinstance(embedding, Q4Project01Tensor):
            for start in range(0, self._vocab_size(), self.decode_chunk_rows):
                stop = min(start + self.decode_chunk_rows, self._vocab_size())
                chunk = embedding.dequantize_row_range(start, stop, device=self.device).to(self.compute_dtype)
                logits[:, start:stop] = self._matmul(flat_x, chunk.T)
        else:
            logits = self._matmul(flat_x, embedding.to(device=self.device, dtype=self.compute_dtype).T)
        return logits.reshape((*x.shape[:-1], self._vocab_size()))

    def final_logits(
        self,
        x: torch.Tensor,
        inputs_mask: torch.Tensor,
        *,
        return_last_only: bool,
        logit_token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._rms_norm(x, self._weight(_nested_get(self.params, "final_norm/scale")))

        if return_last_only:
            last_input_token_idx = torch.sum(inputs_mask.to(torch.long), dim=-1) - 1
            x = x[torch.arange(x.shape[0], device=x.device), last_input_token_idx, :]

        logits = self.decode(x, logit_token_ids=logit_token_ids)
        softcap = torch.tensor(FINAL_LOGIT_SOFTCAP, dtype=self.compute_dtype, device=logits.device)
        logits = torch.tanh(logits / softcap) * softcap
        return logits.to(self.compute_dtype), x.to(self.compute_dtype)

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

        inputs_normalized = self._rms_norm(x, self._weight(p["pre_attention_norm"]["scale"]))
        layer_cache, attn_output = self.attention(layer, inputs_normalized, positions, cache, attention_mask)
        attn_output = self._rms_norm(attn_output, self._weight(p["post_attention_norm"]["scale"]))
        attn_output = (attn_output + x.to(self.compute_dtype)).to(self.compute_dtype)

        dense_out = self._rms_norm(attn_output, self._weight(p["pre_ffw2_norm"]["scale"]))
        dense_out = self.feed_forward(dense_out, p["mlp2"]["gating_einsum"], p["mlp2"]["linear"])
        dense_out = self._rms_norm(dense_out, self._weight(p["post_ffw2_norm"]["scale"]))

        moe_in = self._rms_norm(attn_output, self._weight(p["pre_ffw_norm"]["scale"]))
        moe_out = self.moe(layer, moe_in, attn_output)
        moe_out = self._rms_norm(moe_out, self._weight(p["post_ffw1_norm"]["scale"]))

        outputs = self._rms_norm(dense_out + moe_out, self._weight(p["post_ffw_norm"]["scale"]))
        outputs = (outputs + attn_output).to(self.compute_dtype)
        outputs = outputs * self._weight(p["skip_scale"]).to(outputs.dtype)
        return layer_cache, outputs.to(self.compute_dtype)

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

        q_w = self._weight(p["q_einsum"]["w"])
        q_rhs = q_w.permute(1, 0, 2).reshape(q_w.shape[1], q_w.shape[0] * q_w.shape[2])
        query_proj = self._matmul(x, q_rhs).reshape(x.shape[0], x.shape[1], q_w.shape[0], q_w.shape[2])
        query_proj = self._rms_norm(query_proj, self._weight(p["query_norm"]["scale"]))
        query_proj = self._apply_rope(
            query_proj,
            positions,
            base_frequency=base_frequency,
            rope_proportion=rope_proportion,
        )

        if global_layer:
            k_w = self._weight(p["k_einsum"]["w"])
            k_rhs = k_w.permute(1, 0, 2).reshape(k_w.shape[1], k_w.shape[0] * k_w.shape[2])
            output = self._matmul(x, k_rhs).reshape(
                x.shape[0],
                x.shape[1],
                k_w.shape[0],
                k_w.shape[2],
            )
            key_proj = output
            value_proj = output
        else:
            kv_w = self._weight(p["kv_einsum"]["w"])
            kv_rhs = kv_w.permute(2, 0, 1, 3).reshape(
                kv_w.shape[2],
                kv_w.shape[0] * kv_w.shape[1] * kv_w.shape[3],
            )
            kv = self._matmul(x, kv_rhs).reshape(
                x.shape[0],
                x.shape[1],
                kv_w.shape[0],
                kv_w.shape[1],
                kv_w.shape[3],
            )
            key_proj, value_proj = kv.permute(2, 0, 1, 3, 4)

        key_proj = self._rms_norm(key_proj, self._weight(p["key_norm"]["scale"]))
        value_proj = self._rms_norm(value_proj, None)
        key_proj = self._apply_rope(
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
        groups = NUM_HEADS // kv_heads
        query_grouped = query_proj.reshape(bsz, query_len, kv_heads, groups, head_dim)

        logits_per_batch: list[torch.Tensor] = []
        for batch in range(bsz):
            logits_per_kv: list[torch.Tensor] = []
            for kv_head in range(kv_heads):
                lhs = query_grouped[batch, :, kv_head, :, :].reshape(query_len * groups, head_dim)
                rhs = key_proj[batch, :, kv_head, :].T
                logits_kv = self._matmul(lhs, rhs).reshape(query_len, groups, key_proj.shape[1])
                logits_per_kv.append(logits_kv)
            logits_per_batch.append(torch.stack(logits_per_kv, dim=1))
        logits = torch.stack(logits_per_batch, dim=0).reshape(
            bsz,
            query_len,
            NUM_HEADS,
            key_proj.shape[1],
        )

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
            torch.tensor(K_MASK, dtype=self.compute_dtype, device=logits.device),
        )
        probs = torch.softmax(padded_logits, dim=-1).to(self.compute_dtype)

        probs_grouped = probs.reshape(
            bsz,
            query_len,
            kv_heads,
            groups,
            key_proj.shape[1],
        )
        encoded_per_batch: list[torch.Tensor] = []
        for batch in range(bsz):
            encoded_per_kv: list[torch.Tensor] = []
            for kv_head in range(kv_heads):
                lhs = probs_grouped[batch, :, kv_head, :, :].reshape(query_len * groups, key_proj.shape[1])
                rhs = value_proj[batch, :, kv_head, :]
                encoded_kv = self._matmul(lhs, rhs).reshape(query_len, groups, head_dim)
                encoded_per_kv.append(encoded_kv)
            encoded_per_batch.append(torch.stack(encoded_per_kv, dim=1))
        encoded = torch.stack(encoded_per_batch, dim=0).reshape(bsz, query_len, NUM_HEADS, head_dim)

        out_w = self._weight(p["attn_vec_einsum"]["w"])
        out_rhs = out_w.reshape(out_w.shape[0] * out_w.shape[1], out_w.shape[2])
        attn_output = self._matmul(encoded.reshape(bsz, query_len, NUM_HEADS * head_dim), out_rhs)

        new_cache = {"v": value_proj, "k": key_proj}
        if cache is not None:
            new_cache["end_index"] = cache["end_index"] + x.shape[1]
            if cache_positions is None:
                raise AssertionError("cache_positions should be set when cache is used")
            new_cache["positions"] = cache_positions
        return new_cache, attn_output.to(self.compute_dtype)

    def feed_forward(
        self,
        x: torch.Tensor,
        gating_weight: torch.Tensor | Q4Project01Tensor,
        linear_weight: torch.Tensor | Q4Project01Tensor,
    ) -> torch.Tensor:
        gate_w = self._weight(gating_weight)
        gate_rhs = gate_w.reshape(gate_w.shape[0] * gate_w.shape[1], gate_w.shape[2]).T
        gate = self._matmul(x, gate_rhs).reshape(*x.shape[:-1], gate_w.shape[0], gate_w.shape[1])
        activations = F.gelu(gate[..., 0, :], approximate="tanh") * gate[..., 1, :]
        return self._matmul(activations, self._weight(linear_weight)).to(self.compute_dtype)

    def moe(self, layer: int, x: torch.Tensor, unnormalized_x: torch.Tensor) -> torch.Tensor:
        p = self.params[f"layer_{layer}"]["mlp"]
        router_input = self._rms_norm(unnormalized_x, None)
        router_input = router_input * torch.rsqrt(
            torch.tensor(float(EMBED_DIM), dtype=router_input.dtype, device=router_input.device)
        )
        router_input = router_input * self._weight(p["router_scale"]).to(router_input.dtype)
        router_logits = self._matmul(router_input, self._weight(p["router_logits"]["w"]))
        router_probs = torch.softmax(router_logits, dim=-1).to(self.compute_dtype)
        top_probs, choices = torch.topk(router_probs, TOP_K_EXPERTS, dim=-1)
        weights = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(top_probs.dtype).tiny)

        flat_x = x.reshape(-1, x.shape[-1]).to(self.compute_dtype)
        flat_choices = choices.reshape(-1, TOP_K_EXPERTS)
        flat_weights = weights.reshape(-1, TOP_K_EXPERTS).to(self.compute_dtype)

        gate_w = p["gating_einsum"]["w"]
        linear_w = p["linear"]["w"]
        if not isinstance(gate_w, Q4Project01Tensor) or not isinstance(linear_w, Q4Project01Tensor):
            raise TypeError("Q4 MoE path expects quantized expert tensors")
        per_expert_scale = self._weight(p["per_expert_scale"])

        route_token_idx = (
            torch.arange(flat_x.shape[0], device=x.device)[:, None]
            .expand(-1, TOP_K_EXPERTS)
            .reshape(-1)
        )
        route_expert_idx = flat_choices.reshape(-1)
        route_weights = flat_weights.reshape(-1)

        output = torch.zeros_like(flat_x, dtype=self.compute_dtype)
        for expert in range(NUM_EXPERTS):
            selected = route_expert_idx == expert
            if not bool(torch.any(selected).item()):
                continue
            token_idx = route_token_idx[selected]
            expert_x = flat_x[token_idx]
            expert_gate_w = self._expert_weight(gate_w, expert)
            gate_rhs = expert_gate_w.reshape(
                expert_gate_w.shape[0] * expert_gate_w.shape[1],
                expert_gate_w.shape[2],
            ).T
            gate = self._matmul(expert_x, gate_rhs).reshape(
                expert_x.shape[0],
                expert_gate_w.shape[0],
                expert_gate_w.shape[1],
            )
            activation = F.gelu(gate[:, 0, :], approximate="tanh") * gate[:, 1, :]
            expert_out = self._matmul(activation, self._expert_weight(linear_w, expert))
            expert_out = expert_out * per_expert_scale[expert]
            expert_out = expert_out * route_weights[selected, None]
            output.index_add_(0, token_idx, expert_out)
        return output.reshape(x.shape)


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
