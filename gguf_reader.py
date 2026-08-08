#!/usr/bin/env python3
"""Small GGUF reader for Project 01 conversion scripts."""

from __future__ import annotations

import dataclasses
import struct
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np


GGUF_VALUE_TYPES = {
    0: "uint8",
    1: "int8",
    2: "uint16",
    3: "int16",
    4: "uint32",
    5: "int32",
    6: "float32",
    7: "bool",
    8: "string",
    9: "array",
    10: "uint64",
    11: "int64",
    12: "float64",
}

GGML_TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    31: "Q4_0_4_4",
    32: "Q4_0_4_8",
    33: "Q4_0_8_8",
    34: "TQ1_0",
    35: "TQ2_0",
}

SCALARS = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}

QK8_0 = 32
Q8_0_BLOCK_BYTES = 2 + QK8_0
QK4_0 = 32
Q4_0_BLOCK_BYTES = 2 + QK4_0 // 2
QK_K = 256
Q6_K_BLOCK_BYTES = QK_K // 2 + QK_K // 4 + QK_K // 16 + 2


@dataclasses.dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    type_id: int
    type_name: str
    offset: int

    @property
    def logical_shape(self) -> tuple[int, ...]:
        return tuple(reversed(self.shape))

    @property
    def n_elements(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    @property
    def payload_nbytes(self) -> int:
        if self.type_name == "F32":
            return self.n_elements * 4
        if self.type_name in {"F16", "BF16"}:
            return self.n_elements * 2
        if self.type_name == "Q8_0":
            if self.n_elements % QK8_0 != 0:
                raise ValueError(f"{self.name}: Q8_0 element count is not divisible by {QK8_0}")
            return (self.n_elements // QK8_0) * Q8_0_BLOCK_BYTES
        if self.type_name == "Q4_0":
            if self.n_elements % QK4_0 != 0:
                raise ValueError(f"{self.name}: Q4_0 element count is not divisible by {QK4_0}")
            return (self.n_elements // QK4_0) * Q4_0_BLOCK_BYTES
        if self.type_name == "Q6_K":
            if self.n_elements % QK_K != 0:
                raise ValueError(f"{self.name}: Q6_K element count is not divisible by {QK_K}")
            return (self.n_elements // QK_K) * Q6_K_BLOCK_BYTES
        raise NotImplementedError(f"{self.name}: unsupported GGML type {self.type_name}")

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "logical_shape": list(self.logical_shape),
            "type": self.type_name,
            "type_id": self.type_id,
            "offset": self.offset,
            "payload_nbytes": self.payload_nbytes,
        }


def read_exact(handle: BinaryIO, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise EOFError(f"Expected {size} bytes, got {len(data)}")
    return data


def read_u32(handle: BinaryIO) -> int:
    return struct.unpack("<I", read_exact(handle, 4))[0]


def read_u64(handle: BinaryIO) -> int:
    return struct.unpack("<Q", read_exact(handle, 8))[0]


def read_string(handle: BinaryIO) -> str:
    size = read_u64(handle)
    return read_exact(handle, size).decode("utf-8", errors="replace")


def read_scalar(handle: BinaryIO, value_type: int) -> Any:
    fmt, size = SCALARS[value_type]
    return struct.unpack(fmt, read_exact(handle, size))[0]


def read_value(handle: BinaryIO, value_type: int, max_array_values: int) -> Any:
    if value_type == 8:
        return read_string(handle)
    if value_type == 9:
        item_type = read_u32(handle)
        count = read_u64(handle)
        values = []
        keep = min(count, max_array_values)
        for _ in range(keep):
            values.append(read_value(handle, item_type, max_array_values))
        for _ in range(count - keep):
            read_value(handle, item_type, 0)
        result: dict[str, Any] = {
            "type": GGUF_VALUE_TYPES.get(item_type, f"unknown_{item_type}"),
            "count": count,
            "values": values,
        }
        if count > keep:
            result["truncated"] = True
        return result
    if value_type in SCALARS:
        return read_scalar(handle, value_type)
    raise ValueError(f"Unsupported GGUF metadata type {value_type}")


def align_offset(offset: int, alignment: int) -> int:
    return offset + ((alignment - offset % alignment) % alignment)


class GGUFReader:
    """Reads GGUF metadata and selected tensor payloads."""

    def __init__(self, path: Path, *, max_array_values: int = 0):
        self.path = Path(path)
        self.version = 0
        self.tensor_count = 0
        self.metadata_kv_count = 0
        self.metadata: dict[str, Any] = {}
        self.metadata_types: dict[str, str] = {}
        self.tensor_infos: list[TensorInfo] = []
        self.tensor_map: dict[str, TensorInfo] = {}
        self.alignment = 32
        self.data_start = 0
        self._parse(max_array_values=max_array_values)

    def _parse(self, *, max_array_values: int) -> None:
        with self.path.open("rb") as handle:
            magic = read_exact(handle, 4)
            if magic != b"GGUF":
                raise ValueError(f"{self.path} is not a GGUF file; magic={magic!r}")
            self.version = read_u32(handle)
            self.tensor_count = read_u64(handle)
            self.metadata_kv_count = read_u64(handle)
            for _ in range(self.metadata_kv_count):
                key = read_string(handle)
                value_type = read_u32(handle)
                self.metadata_types[key] = GGUF_VALUE_TYPES.get(value_type, f"unknown_{value_type}")
                self.metadata[key] = read_value(handle, value_type, max_array_values)
            self.alignment = int(self.metadata.get("general.alignment", 32))
            for _ in range(self.tensor_count):
                name = read_string(handle)
                n_dimensions = read_u32(handle)
                shape = tuple(read_u64(handle) for _ in range(n_dimensions))
                tensor_type = read_u32(handle)
                offset = read_u64(handle)
                info = TensorInfo(
                    name=name,
                    shape=shape,
                    type_id=tensor_type,
                    type_name=GGML_TYPES.get(tensor_type, f"unknown_{tensor_type}"),
                    offset=offset,
                )
                self.tensor_infos.append(info)
                self.tensor_map[name] = info
            self.data_start = align_offset(handle.tell(), self.alignment)

    def metadata_json(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "version": self.version,
            "tensor_count": self.tensor_count,
            "metadata_kv_count": self.metadata_kv_count,
            "alignment": self.alignment,
            "data_start": self.data_start,
            "metadata_types": self.metadata_types,
            "metadata": self.metadata,
            "tensor_infos": [info.to_json() for info in self.tensor_infos],
        }

    def read_payload(self, info: TensorInfo) -> bytes:
        with self.path.open("rb") as handle:
            handle.seek(self.data_start + info.offset)
            return read_exact(handle, info.payload_nbytes)

    def read_tensor(self, name: str, *, dtype: np.dtype = np.float16) -> np.ndarray:
        info = self.tensor_map[name]
        payload = self.read_payload(info)
        flat = decode_payload(payload, info, dtype=dtype)
        return flat.reshape(info.logical_shape)

    def read_tensor_rows(
        self,
        name: str,
        row_indices: list[int] | tuple[int, ...] | np.ndarray,
        *,
        dtype: np.dtype = np.float16,
    ) -> np.ndarray:
        """Read selected rows from a row-major 2-D GGUF tensor.

        The returned rows preserve the caller's order and duplicates.  Reading is
        row-local, so a vocabulary subset does not require decoding the full
        embedding tensor.
        """
        info = self.tensor_map[name]
        if len(info.logical_shape) != 2:
            raise ValueError(
                f"{name}: row reads require a 2-D tensor, got {info.logical_shape}"
            )
        rows, columns = info.logical_shape
        indices = np.asarray(row_indices)
        if indices.ndim != 1:
            raise ValueError(f"{name}: row_indices must be one-dimensional")
        if not np.issubdtype(indices.dtype, np.integer):
            raise TypeError(f"{name}: row_indices must contain integers")
        indices = indices.astype(np.int64, copy=False)
        if np.any(indices < 0) or np.any(indices >= rows):
            bad = indices[(indices < 0) | (indices >= rows)][0]
            raise IndexError(f"{name}: row index {int(bad)} is outside [0, {rows})")
        if info.payload_nbytes % rows != 0:
            raise ValueError(
                f"{name}: payload size {info.payload_nbytes} cannot be split into {rows} rows"
            )
        row_nbytes = info.payload_nbytes // rows
        row_info = TensorInfo(
            name=f"{name}[row]",
            shape=(columns,),
            type_id=info.type_id,
            type_name=info.type_name,
            offset=0,
        )
        if row_info.payload_nbytes != row_nbytes:
            raise ValueError(
                f"{name}: row encoding crosses row boundaries; expected {row_nbytes} bytes, "
                f"decoder requires {row_info.payload_nbytes}"
            )

        output = np.empty((indices.size, columns), dtype=dtype)
        with self.path.open("rb") as handle:
            tensor_start = self.data_start + info.offset
            for output_row, source_row in enumerate(indices):
                handle.seek(tensor_start + int(source_row) * row_nbytes)
                payload = read_exact(handle, row_nbytes)
                output[output_row] = decode_payload(payload, row_info, dtype=dtype)
        return output


def decode_payload(payload: bytes, info: TensorInfo, *, dtype: np.dtype) -> np.ndarray:
    if info.type_name == "F32":
        return np.frombuffer(payload, dtype="<f4").astype(dtype, copy=True)
    if info.type_name == "F16":
        return np.frombuffer(payload, dtype="<f2").astype(dtype, copy=True)
    if info.type_name == "BF16":
        raw = np.frombuffer(payload, dtype="<u2").astype(np.uint32)
        return (raw << 16).view(np.float32).astype(dtype, copy=False)
    if info.type_name == "Q8_0":
        return dequantize_q8_0(payload, info.n_elements, dtype=dtype)
    if info.type_name == "Q4_0":
        return dequantize_q4_0(payload, info.n_elements, dtype=dtype)
    if info.type_name == "Q6_K":
        return dequantize_q6_k(payload, info.n_elements, dtype=dtype)
    raise NotImplementedError(f"{info.name}: unsupported GGML type {info.type_name}")


def dequantize_q8_0(payload: bytes, n_elements: int, *, dtype: np.dtype) -> np.ndarray:
    if n_elements % QK8_0 != 0:
        raise ValueError(f"Q8_0 element count is not divisible by {QK8_0}: {n_elements}")
    block_count = n_elements // QK8_0
    block_dtype = np.dtype([("d", "<f2"), ("qs", "i1", (QK8_0,))])
    blocks = np.frombuffer(payload, dtype=block_dtype, count=block_count)
    values = blocks["qs"].astype(np.float32) * blocks["d"].astype(np.float32)[:, None]
    return values.reshape(n_elements).astype(dtype, copy=False)


def dequantize_q4_0(payload: bytes, n_elements: int, *, dtype: np.dtype) -> np.ndarray:
    if n_elements % QK4_0 != 0:
        raise ValueError(f"Q4_0 element count is not divisible by {QK4_0}: {n_elements}")
    block_count = n_elements // QK4_0
    block_dtype = np.dtype([("d", "<f2"), ("qs", "u1", (QK4_0 // 2,))])
    blocks = np.frombuffer(payload, dtype=block_dtype, count=block_count)
    scales = blocks["d"].astype(np.float32)[:, None]
    qs = blocks["qs"]
    values = np.empty((block_count, QK4_0), dtype=np.float32)
    values[:, : QK4_0 // 2] = (qs & 0x0F).astype(np.int16) - 8
    values[:, QK4_0 // 2 :] = (qs >> 4).astype(np.int16) - 8
    values *= scales
    return values.reshape(n_elements).astype(dtype, copy=False)


def dequantize_q6_k(payload: bytes, n_elements: int, *, dtype: np.dtype) -> np.ndarray:
    if n_elements % QK_K != 0:
        raise ValueError(f"Q6_K element count is not divisible by {QK_K}: {n_elements}")
    block_count = n_elements // QK_K
    block_dtype = np.dtype(
        [
            ("ql", "u1", (QK_K // 2,)),
            ("qh", "u1", (QK_K // 4,)),
            ("scales", "i1", (QK_K // 16,)),
            ("d", "<f2"),
        ]
    )
    blocks = np.frombuffer(payload, dtype=block_dtype, count=block_count)
    ql = blocks["ql"].astype(np.uint16)
    qh = blocks["qh"].astype(np.uint16)
    scales = blocks["scales"].astype(np.int16)
    block_scales = blocks["d"].astype(np.float32)
    values = np.empty((block_count, QK_K), dtype=np.float32)

    lane = np.arange(32)
    scale_lane = lane // 16
    for half in range(2):
        ql_offset = half * 64
        qh_offset = half * 32
        scale_offset = half * 8
        out_offset = half * 128
        qh_part = qh[:, qh_offset : qh_offset + 32]
        ql_low = ql[:, ql_offset : ql_offset + 32]
        ql_high = ql[:, ql_offset + 32 : ql_offset + 64]

        q1 = ((ql_low & 0x0F) | (((qh_part >> 0) & 0x03) << 4)).astype(np.int16) - 32
        q2 = ((ql_high & 0x0F) | (((qh_part >> 2) & 0x03) << 4)).astype(np.int16) - 32
        q3 = ((ql_low >> 4) | (((qh_part >> 4) & 0x03) << 4)).astype(np.int16) - 32
        q4 = ((ql_high >> 4) | (((qh_part >> 6) & 0x03) << 4)).astype(np.int16) - 32

        values[:, out_offset + lane] = q1 * scales[:, scale_offset + scale_lane]
        values[:, out_offset + 32 + lane] = q2 * scales[:, scale_offset + 2 + scale_lane]
        values[:, out_offset + 64 + lane] = q3 * scales[:, scale_offset + 4 + scale_lane]
        values[:, out_offset + 96 + lane] = q4 * scales[:, scale_offset + 6 + scale_lane]

    values *= block_scales[:, None]
    return values.reshape(n_elements).astype(dtype, copy=False)
