#!/usr/bin/env python3
"""Strict Ling student architecture and FP8 checkpoint loading."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Iterable, Iterator, Mapping, Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn
from torch.utils import checkpoint as activation_checkpoint

from ling_static_kda import static_kda


_STATIC_CAUSAL_CONV: object | None = None


ATTENTION_SOURCES: tuple[int, ...] = (
    2,
    3,
    6,
    8,
    10,
    11,
    14,
    16,
    18,
    19,
    22,
    24,
)
POST_ATTENTION_SOURCES: tuple[int, ...] = tuple(range(2, 25, 2))
ATTENTION_PATTERN: tuple[str, ...] = ("KDA", "KDA", "KDA", "MLA") * 3

KDA_ATTENTION_SUFFIXES: tuple[str, ...] = (
    "A_log",
    "b_proj.weight",
    "dt_bias",
    "f_proj.weight",
    "g_proj.weight",
    "k_conv1d.weight",
    "k_proj.weight",
    "o_norm.weight",
    "o_proj.weight",
    "q_conv1d.weight",
    "q_proj.weight",
    "v_conv1d.weight",
    "v_proj.weight",
)
MLA_ATTENTION_SUFFIXES: tuple[str, ...] = (
    "dense.weight",
    "g_proj.weight",
    "kv_a_layernorm.weight",
    "kv_a_proj_with_mqa.weight",
    "kv_b_proj.weight",
    "q_a_layernorm.weight",
    "q_a_proj.weight",
    "q_b_proj.weight",
)
KDA_FP8_SUFFIXES = frozenset(
    {
        "f_proj.weight",
        "g_proj.weight",
        "k_proj.weight",
        "o_proj.weight",
        "q_proj.weight",
        "v_proj.weight",
    }
)
MLA_FP8_SUFFIXES = frozenset({"dense.weight"})
SHARED_EXPERT_SUFFIXES: tuple[str, ...] = (
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)

_INDEX_FILENAME = "model.safetensors.index.json"
_SHARD_PATTERN = re.compile(
    r"model-([0-9]{5})-of-([0-9]{5})\.safetensors", flags=re.ASCII
)
_FROZEN_DESTINATIONS = frozenset(
    {"embedding.weight", "final_norm.weight", "lm_head.weight"}
)


@dataclass(frozen=True)
class LoadReport:
    loaded_destination_count: int
    direct_copy_count: int
    dequantized_matrix_count: int
    consumed_source_tensor_count: int
    attention_sources: tuple[int, ...]
    post_attention_sources: tuple[int, ...]
    consumed_teacher_keys: tuple[str, ...]
    consumed_teacher_key_digest: str


@dataclass(frozen=True)
class _WeightSpec:
    destination: str
    source: str
    source_dtype: torch.dtype
    destination_dtype: torch.dtype
    dequantize: bool

    @property
    def scale_source(self) -> str | None:
        if not self.dequantize:
            return None
        if not self.source.endswith(".weight"):
            raise RuntimeError(
                f"internal FP8 source does not end in .weight: {self.source}"
            )
        return self.source + "_scale_inv"


def _validate_block(block: object) -> tuple[int, int]:
    if not isinstance(block, tuple) or len(block) != 2:
        raise TypeError(f"block must be a two-integer tuple, got {block!r}")
    rows, columns = block
    for value in (rows, columns):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"block values must be integers, got {block!r}")
        if value <= 0:
            raise ValueError(f"block values must be positive, got {block!r}")
    return rows, columns


def _require_tensor(value: object, label: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{label} must be a torch.Tensor, got {type(value).__name__}")
    return value


def dequantize_block_fp8(
    weight: Tensor,
    scale_inv: Tensor,
    block: tuple[int, int] = (128, 128),
) -> Tensor:
    """Dequantize one E4M3/E8M0 block-scaled matrix to contiguous CPU BF16."""

    weight = _require_tensor(weight, "weight")
    scale_inv = _require_tensor(scale_inv, "scale")
    block_rows, block_columns = _validate_block(block)
    if weight.ndim != 2:
        raise ValueError(f"expected 2-D weight, got shape {tuple(weight.shape)}")
    if scale_inv.ndim != 2:
        raise ValueError(f"expected 2-D scale, got shape {tuple(scale_inv.shape)}")
    if weight.dtype is not torch.float8_e4m3fn:
        raise TypeError(f"expected E4M3 weight, got {weight.dtype}")
    if scale_inv.dtype is not torch.float8_e8m0fnu:
        raise TypeError(f"expected E8M0 scale, got {scale_inv.dtype}")

    expected_scale_shape = (
        math.ceil(weight.shape[0] / block_rows),
        math.ceil(weight.shape[1] / block_columns),
    )
    if tuple(scale_inv.shape) != expected_scale_shape:
        raise ValueError(
            "scale grid mismatch: "
            f"expected {expected_scale_shape}, got {tuple(scale_inv.shape)}"
        )

    weight_float = weight.float()
    scale_float = scale_inv.float()
    if not bool(torch.isfinite(weight_float).all().item()):
        raise FloatingPointError("non-finite FP8 weight")
    if not bool(torch.isfinite(scale_float).all().item()):
        raise FloatingPointError("non-finite FP8 scale")
    if not bool((scale_float > 0).all().item()):
        raise FloatingPointError("non-positive FP8 inverse scale")

    expanded_scale = scale_float.repeat_interleave(
        block_rows, dim=0
    ).repeat_interleave(block_columns, dim=1)
    result_float = weight_float * expanded_scale[
        : weight.shape[0], : weight.shape[1]
    ]
    if not bool(torch.isfinite(result_float).all().item()):
        raise FloatingPointError("non-finite FP8 dequantization result")
    result = result_float.to(device="cpu", dtype=torch.bfloat16).contiguous()
    if not bool(torch.isfinite(result.float()).all().item()):
        raise FloatingPointError("non-finite BF16 dequantization result")
    return result


def _reject_duplicate_json_keys(pairs: Sequence[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise RuntimeError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_index(index_path: Path) -> tuple[int, dict[str, str]]:
    try:
        text = index_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise RuntimeError(f"failed reading safetensors index {index_path}: {exc}") from exc
    try:
        payload = json.loads(text, object_pairs_hook=_reject_duplicate_json_keys)
    except RuntimeError as exc:
        raise RuntimeError(f"invalid safetensors index {index_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"malformed JSON in safetensors index {index_path}: {exc}") from exc

    if not isinstance(payload, dict) or set(payload) != {"metadata", "weight_map"}:
        actual = sorted(payload) if isinstance(payload, dict) else type(payload).__name__
        raise RuntimeError(
            f"safetensors index root schema mismatch at {index_path}: {actual!r}"
        )
    metadata = payload["metadata"]
    if not isinstance(metadata, dict) or set(metadata) != {"total_size"}:
        raise RuntimeError(
            f"safetensors index metadata schema mismatch at {index_path}: {metadata!r}"
        )
    total_size = metadata["total_size"]
    if isinstance(total_size, bool) or not isinstance(total_size, int) or total_size <= 0:
        raise RuntimeError(
            f"safetensors index metadata total_size is invalid at {index_path}: "
            f"{total_size!r}"
        )
    weight_map = payload["weight_map"]
    if not isinstance(weight_map, dict) or not weight_map:
        raise RuntimeError(
            f"safetensors index weight_map must be a non-empty object at {index_path}"
        )
    normalized: dict[str, str] = {}
    for tensor_key, shard_name in weight_map.items():
        if not isinstance(tensor_key, str) or not tensor_key:
            raise RuntimeError(
                f"safetensors index weight_map has invalid tensor key at {index_path}: "
                f"{tensor_key!r}"
            )
        if not isinstance(shard_name, str) or not shard_name:
            raise RuntimeError(
                f"safetensors index weight_map entry for {tensor_key!r} must map "
                f"string-to-string at {index_path}, got {shard_name!r}"
            )
        normalized[tensor_key] = shard_name
    return total_size, normalized


def _validate_shard_name(shard_name: str, index_path: Path) -> tuple[int, int]:
    pure_name = PurePosixPath(shard_name)
    if (
        pure_name.name != shard_name
        or pure_name.is_absolute()
        or "/" in shard_name
        or "\\" in shard_name
        or shard_name in {".", ".."}
    ):
        raise RuntimeError(
            f"unsafe shard name {shard_name!r} in safetensors index {index_path}"
        )
    match = _SHARD_PATTERN.fullmatch(shard_name)
    if match is None:
        raise RuntimeError(
            f"unsafe shard name {shard_name!r} in safetensors index {index_path}: "
            "expected model-NNNNN-of-NNNNN.safetensors"
        )
    index, count = (int(value) for value in match.groups())
    if count <= 0 or index < 0 or index >= count:
        raise RuntimeError(
            f"invalid shard inventory name {shard_name!r} in {index_path}"
        )
    return index, count


def _forbidden_source_reason(key: str) -> str | None:
    lowered = key.lower()
    if ".mlp.experts." in lowered or ".mlp.gate." in lowered:
        return "routed expert"
    if "expert_bias" in lowered or "routed_expert" in lowered:
        return "routed expert"
    if "router" in lowered:
        return "router"
    return None


class IndexedSafetensorReader:
    """Fail-closed indexed safetensors reader with one-shard-at-a-time access."""

    def __init__(self, model_dir: Path) -> None:
        raw_model_dir = Path(model_dir)
        if raw_model_dir.is_symlink():
            raise RuntimeError(f"model directory may not be a symlink: {raw_model_dir}")
        if not raw_model_dir.is_dir():
            raise RuntimeError(f"model directory does not exist: {raw_model_dir}")
        self.model_dir = raw_model_dir.resolve(strict=True)
        index_path = self.model_dir / _INDEX_FILENAME
        if index_path.is_symlink():
            raise RuntimeError(f"safetensors index may not be a symlink: {index_path}")
        if not index_path.is_file():
            raise RuntimeError(f"missing safetensors index: {index_path}")
        self.index_path = index_path
        self.total_size, parsed_weight_map = _read_index(index_path)

        shard_coordinates: dict[str, tuple[int, int]] = {}
        for shard_name in parsed_weight_map.values():
            shard_coordinates.setdefault(
                shard_name, _validate_shard_name(shard_name, index_path)
            )
        coordinate_owners: dict[tuple[int, int], str] = {}
        for shard_name, coordinate in shard_coordinates.items():
            previous = coordinate_owners.setdefault(coordinate, shard_name)
            if previous != shard_name:
                raise RuntimeError(
                    f"duplicate shard coordinate {coordinate!r} in {index_path}: "
                    f"{previous!r} and {shard_name!r}"
                )
        referenced = set(shard_coordinates)
        disk_shards = {path.name for path in self.model_dir.glob("model-*.safetensors")}
        missing = sorted(referenced - disk_shards)
        if missing:
            raise RuntimeError(
                f"missing referenced shard(s) in {self.model_dir}: {missing!r}"
            )
        unexpected = sorted(disk_shards - referenced)
        if unexpected:
            raise RuntimeError(
                f"unexpected unreferenced shard(s) in {self.model_dir}: {unexpected!r}"
            )

        shard_counts = {count for _, count in shard_coordinates.values()}
        if len(shard_counts) != 1:
            raise RuntimeError(
                f"shard inventory count mismatch in {index_path}: {sorted(shard_counts)!r}"
            )
        declared_count = next(iter(shard_counts))
        if len(referenced) != declared_count:
            raise RuntimeError(
                f"shard inventory file count mismatch in {index_path}: expected "
                f"{declared_count}, got {len(referenced)}"
            )
        actual_indices = {index for index, _ in shard_coordinates.values()}
        expected_indices = set(range(declared_count))
        if actual_indices != expected_indices:
            raise RuntimeError(
                f"shard inventory is not a contiguous zero-based set in {index_path}: "
                f"expected {sorted(expected_indices)!r}, got {sorted(actual_indices)!r}"
            )

        for shard_name in referenced:
            shard_path = self.model_dir / shard_name
            if shard_path.is_symlink():
                raise RuntimeError(f"referenced safetensors shard is a symlink: {shard_path}")
            if not shard_path.is_file():
                raise RuntimeError(f"referenced shard is not a regular file: {shard_path}")

        self._weight_map: Mapping[str, str] = MappingProxyType(parsed_weight_map)
        self._shard_names = tuple(
            sorted(referenced, key=lambda name: shard_coordinates[name][0])
        )
        self._requested_keys: tuple[str, ...] = ()
        self._consumed_keys: list[str] = []
        self._request_started = False
        self._finalized = False

    @property
    def weight_map(self) -> Mapping[str, str]:
        return self._weight_map

    @property
    def requested_keys(self) -> tuple[str, ...]:
        return self._requested_keys

    @property
    def consumed_keys(self) -> tuple[str, ...]:
        return tuple(self._consumed_keys)

    def shard_for(self, tensor_key: str) -> str:
        try:
            return self._weight_map[tensor_key]
        except KeyError as exc:
            raise RuntimeError(
                f"requested tensor key is missing from {self.index_path}: {tensor_key}"
            ) from exc

    def iter_shards(
        self, requested_keys: Iterable[str]
    ) -> Iterator[tuple[Path, Mapping[str, Tensor]]]:
        if self._request_started or self._finalized:
            raise RuntimeError(
                f"reader for {self.index_path} has already requested tensors"
            )
        if isinstance(requested_keys, (str, bytes)):
            raise TypeError("requested_keys must be an iterable of tensor-key strings")
        keys = tuple(requested_keys)
        if not keys:
            raise RuntimeError(f"requested tensor key set is empty for {self.index_path}")
        seen: set[str] = set()
        for key in keys:
            if not isinstance(key, str) or not key:
                raise TypeError(f"requested tensor key must be a non-empty string: {key!r}")
            if key in seen:
                raise RuntimeError(f"duplicate requested key: {key}")
            seen.add(key)
            forbidden_reason = _forbidden_source_reason(key)
            if forbidden_reason is not None:
                raise RuntimeError(
                    f"forbidden {forbidden_reason} tensor request: {key}"
                )

        for key in keys:
            self.shard_for(key)
        self._request_started = True
        self._requested_keys = keys

        by_shard: dict[str, list[str]] = {name: [] for name in self._shard_names}
        for key in keys:
            by_shard[self._weight_map[key]].append(key)
        for shard_name in self._shard_names:
            shard_keys = by_shard[shard_name]
            if not shard_keys:
                continue
            shard_path = self.model_dir / shard_name
            try:
                with safe_open(
                    str(shard_path), framework="pt", device="cpu"
                ) as handle:
                    available = set(handle.keys())
                    missing = [key for key in shard_keys if key not in available]
                    if missing:
                        raise RuntimeError(
                            f"tensor key(s) {missing!r} mapped to {shard_path} "
                            "but absent from the shard"
                        )
                    tensors: dict[str, Tensor] = {}
                    for key in shard_keys:
                        try:
                            tensor = handle.get_tensor(key)
                        except Exception as exc:
                            raise RuntimeError(
                                f"failed reading tensor {key} from {shard_path}: {exc}"
                            ) from exc
                        if tensor.device.type != "cpu":
                            raise RuntimeError(
                                f"safetensors reader returned non-CPU tensor {key} "
                                f"from {shard_path}: {tensor.device}"
                            )
                        tensors[key] = tensor
                    self._consumed_keys.extend(shard_keys)
                    yield shard_path, MappingProxyType(tensors)
            except RuntimeError:
                raise
            except Exception as exc:
                raise RuntimeError(
                    f"failed opening safetensors shard {shard_path}: {exc}"
                ) from exc

    def finalize(self) -> None:
        if self._finalized:
            return
        requested = set(self._requested_keys)
        consumed = set(self._consumed_keys)
        missing = [key for key in self._requested_keys if key not in consumed]
        extra = [key for key in self._consumed_keys if key not in requested]
        duplicate_consumption = sorted(
            key for key in consumed if self._consumed_keys.count(key) != 1
        )
        if missing or extra or duplicate_consumption:
            details: list[str] = []
            if missing:
                details.append(f"unconsumed requested keys: {missing!r}")
            if extra:
                details.append(f"unrequested consumed keys: {extra!r}")
            if duplicate_consumption:
                details.append(
                    f"duplicate consumed keys: {duplicate_consumption!r}"
                )
            raise RuntimeError(
                f"safetensors reader audit failed for {self.index_path}: "
                + "; ".join(details)
            )
        self._finalized = True


def _direct_spec(destination: str, source: str, dtype: torch.dtype) -> _WeightSpec:
    return _WeightSpec(destination, source, dtype, dtype, False)


def _fp8_spec(destination: str, source: str) -> _WeightSpec:
    return _WeightSpec(
        destination,
        source,
        torch.float8_e4m3fn,
        torch.bfloat16,
        True,
    )


def _student_weight_plan() -> tuple[_WeightSpec, ...]:
    specs: list[_WeightSpec] = [
        _direct_spec(
            "embedding.weight", "model.word_embeddings.weight", torch.bfloat16
        )
    ]
    for student_index, (kind, attention_source, post_source) in enumerate(
        zip(ATTENTION_PATTERN, ATTENTION_SOURCES, POST_ATTENTION_SOURCES)
    ):
        attention_layer = attention_source - 1
        post_layer = post_source - 1
        specs.append(
            _direct_spec(
                f"blocks.{student_index}.input_layernorm.weight",
                f"model.layers.{attention_layer}.input_layernorm.weight",
                torch.bfloat16,
            )
        )
        attention_suffixes = (
            KDA_ATTENTION_SUFFIXES if kind == "KDA" else MLA_ATTENTION_SUFFIXES
        )
        fp8_suffixes = KDA_FP8_SUFFIXES if kind == "KDA" else MLA_FP8_SUFFIXES
        for suffix in attention_suffixes:
            destination = f"blocks.{student_index}.attention.{suffix}"
            source = f"model.layers.{attention_layer}.attention.{suffix}"
            if suffix in fp8_suffixes:
                specs.append(_fp8_spec(destination, source))
            else:
                direct_dtype = (
                    torch.float32
                    if kind == "KDA" and suffix in {"A_log", "dt_bias"}
                    else torch.bfloat16
                )
                specs.append(_direct_spec(destination, source, direct_dtype))
        specs.append(
            _direct_spec(
                f"blocks.{student_index}.post_attention_layernorm.weight",
                f"model.layers.{post_layer}.post_attention_layernorm.weight",
                torch.bfloat16,
            )
        )
        for suffix in SHARED_EXPERT_SUFFIXES:
            specs.append(
                _fp8_spec(
                    f"blocks.{student_index}.shared_expert.{suffix}",
                    f"model.layers.{post_layer}.mlp.shared_experts.{suffix}",
                )
            )
    specs.extend(
        (
            _direct_spec("final_norm.weight", "model.norm.weight", torch.bfloat16),
            _direct_spec("lm_head.weight", "lm_head.weight", torch.bfloat16),
        )
    )
    destinations = [spec.destination for spec in specs]
    sources = [spec.source for spec in specs]
    if len(destinations) != len(set(destinations)):
        raise RuntimeError("internal student destination plan contains duplicates")
    if len(sources) != len(set(sources)):
        raise RuntimeError("internal teacher source plan contains duplicates")
    return tuple(specs)


def _validate_student_parameters(
    student: nn.Module, specs: Sequence[_WeightSpec]
) -> dict[str, nn.Parameter]:
    if not isinstance(student, nn.Module):
        raise TypeError(f"student must be torch.nn.Module, got {type(student).__name__}")
    parameters = dict(student.named_parameters())
    for name in parameters:
        forbidden_reason = _forbidden_source_reason(name)
        if forbidden_reason is not None or ".experts." in name.lower():
            reason = forbidden_reason or "routed expert"
            raise RuntimeError(f"forbidden student parameter ({reason}): {name}")
    expected = {spec.destination for spec in specs}
    actual = set(parameters)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise RuntimeError(
            "student parameter set mismatch: "
            f"missing={missing!r}, extra={extra!r}"
        )
    for spec in specs:
        parameter = parameters[spec.destination]
        if parameter.dtype is not spec.destination_dtype:
            raise TypeError(
                f"student parameter dtype mismatch for {spec.destination}: "
                f"expected {spec.destination_dtype}, got {parameter.dtype}"
            )
    return parameters


def _requested_sources(
    specs: Sequence[_WeightSpec], reader: IndexedSafetensorReader
) -> tuple[str, ...]:
    requested: list[str] = []
    for spec in specs:
        requested.append(spec.source)
        if spec.dequantize:
            scale_source = spec.scale_source
            assert scale_source is not None
            weight_shard = reader.shard_for(spec.source)
            scale_shard = reader.shard_for(scale_source)
            if weight_shard != scale_shard:
                raise RuntimeError(
                    "FP8 weight and inverse scale must be in the same shard for "
                    f"{spec.source}: weight={weight_shard}, scale={scale_shard}"
                )
            requested.append(scale_source)
    if len(requested) != len(set(requested)):
        raise RuntimeError("generated teacher source request contains duplicates")
    return tuple(requested)


def _validate_direct_source(
    spec: _WeightSpec, tensor: Tensor, destination: nn.Parameter
) -> None:
    if tensor.dtype is not spec.source_dtype:
        raise TypeError(
            f"source dtype mismatch for {spec.source}: expected {spec.source_dtype}, "
            f"got {tensor.dtype}"
        )
    if tuple(tensor.shape) != tuple(destination.shape):
        raise ValueError(
            f"source shape mismatch for {spec.source}: expected "
            f"{tuple(destination.shape)}, got {tuple(tensor.shape)}"
        )
    if not bool(torch.isfinite(tensor.float()).all().item()):
        raise FloatingPointError(f"non-finite source tensor: {spec.source}")


def _copy_spec(
    spec: _WeightSpec,
    shard_tensors: Mapping[str, Tensor],
    destination: nn.Parameter,
) -> None:
    try:
        source = shard_tensors[spec.source]
    except KeyError as exc:
        raise RuntimeError(
            f"requested source {spec.source} missing from streamed shard batch"
        ) from exc
    if spec.dequantize:
        scale_source = spec.scale_source
        assert scale_source is not None
        try:
            scale = shard_tensors[scale_source]
        except KeyError as exc:
            raise RuntimeError(
                f"FP8 inverse scale {scale_source} missing beside {spec.source}"
            ) from exc
        value = dequantize_block_fp8(source, scale)
        if tuple(value.shape) != tuple(destination.shape):
            raise ValueError(
                f"source shape mismatch for {spec.source}: expected "
                f"{tuple(destination.shape)}, got {tuple(value.shape)}"
            )
    else:
        _validate_direct_source(spec, source, destination)
        value = source
    with torch.no_grad():
        destination.copy_(value.to(device=destination.device))
    if not bool(torch.isfinite(destination.detach().float()).all().item()):
        raise FloatingPointError(
            f"non-finite destination after copying {spec.source} to {spec.destination}"
        )


def _finalize_reader_preserving_error(
    reader: IndexedSafetensorReader, original_error: Exception
) -> None:
    try:
        reader.finalize()
    except Exception as audit_error:
        raise original_error from audit_error


def load_student_weights(
    student: nn.Module, reader: IndexedSafetensorReader
) -> LoadReport:
    """Load the exact router-free 24→12 initialization plan into ``student``."""

    if not isinstance(reader, IndexedSafetensorReader):
        raise TypeError(
            "reader must be IndexedSafetensorReader, got "
            f"{type(reader).__name__}"
        )
    stream: Iterator[tuple[Path, Mapping[str, Tensor]]] | None = None
    try:
        specs = _student_weight_plan()
        parameters = _validate_student_parameters(student, specs)
        requested = _requested_sources(specs, reader)
        specs_by_source = {spec.source: spec for spec in specs}
        copied_destinations: set[str] = set()
        stream = reader.iter_shards(requested)
        for _shard_path, shard_tensors in stream:
            for source_key in shard_tensors:
                spec = specs_by_source.get(source_key)
                if spec is None:
                    if source_key.endswith(".weight_scale_inv"):
                        continue
                    raise RuntimeError(
                        f"streamed unplanned teacher source tensor: {source_key}"
                    )
                _copy_spec(spec, shard_tensors, parameters[spec.destination])
                if spec.destination in copied_destinations:
                    raise RuntimeError(
                        f"destination copied more than once: {spec.destination}"
                    )
                copied_destinations.add(spec.destination)
        missing_destinations = [
            spec.destination
            for spec in specs
            if spec.destination not in copied_destinations
        ]
        if missing_destinations:
            raise RuntimeError(
                f"student destinations were not loaded: {missing_destinations!r}"
            )
        reader.finalize()

        for name, parameter in parameters.items():
            parameter.requires_grad_(name not in _FROZEN_DESTINATIONS)
        if student.embedding.weight.data_ptr() == student.lm_head.weight.data_ptr():
            raise RuntimeError("embedding and LM head must have independent storage")

        consumed_keys = reader.consumed_keys
        inventory_payload = json.dumps(
            consumed_keys, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        return LoadReport(
            loaded_destination_count=len(copied_destinations),
            direct_copy_count=sum(not spec.dequantize for spec in specs),
            dequantized_matrix_count=sum(spec.dequantize for spec in specs),
            consumed_source_tensor_count=len(consumed_keys),
            attention_sources=ATTENTION_SOURCES,
            post_attention_sources=POST_ATTENTION_SOURCES,
            consumed_teacher_keys=consumed_keys,
            consumed_teacher_key_digest=hashlib.sha256(inventory_payload).hexdigest(),
        )
    except Exception as exc:
        if stream is not None and hasattr(stream, "close"):
            stream.close()  # type: ignore[attr-defined]
        _finalize_reader_preserving_error(reader, exc)
        raise


@dataclass(frozen=True)
class LingStudentConfig:
    """Shape contract for the fixed 12-block Ling student.

    Non-default dimensions exist only so structural CPU tests can instantiate a
    faithful miniature.  The depth, hybrid pattern, BF16 precision, and KDA gate
    semantics are invariant.
    """

    vocab_size: int = 157_184
    hidden_size: int = 1_536
    num_blocks: int = 12
    attention_pattern: tuple[str, ...] = ATTENTION_PATTERN
    num_heads: int = 16
    head_dim: int = 128
    q_lora_rank: int = 256
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    shared_intermediate_size: int = 512
    short_conv_kernel_size: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 6_000_000.0
    max_position_embeddings: int = 131_072
    safe_gate: bool = True
    lower_bound: float = -5.0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if self.num_blocks != 12:
            raise ValueError(f"num_blocks must remain 12, got {self.num_blocks}")
        if self.attention_pattern != ATTENTION_PATTERN:
            raise ValueError(
                "attention_pattern must remain [KDA,KDA,KDA,MLA]x3, got "
                f"{self.attention_pattern!r}"
            )
        if self.safe_gate is not True:
            raise ValueError(f"safe_gate must remain true, got {self.safe_gate!r}")
        if self.lower_bound != -5.0:
            raise ValueError(
                f"lower_bound must remain -5.0, got {self.lower_bound!r}"
            )
        if self.dtype is not torch.bfloat16:
            raise TypeError(f"dtype must remain torch.bfloat16, got {self.dtype}")
        integer_fields = {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "q_lora_rank": self.q_lora_rank,
            "kv_lora_rank": self.kv_lora_rank,
            "qk_nope_head_dim": self.qk_nope_head_dim,
            "qk_rope_head_dim": self.qk_rope_head_dim,
            "v_head_dim": self.v_head_dim,
            "shared_intermediate_size": self.shared_intermediate_size,
            "short_conv_kernel_size": self.short_conv_kernel_size,
            "max_position_embeddings": self.max_position_embeddings,
        }
        for name, value in integer_fields.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer, got {value!r}")
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value!r}")
        if self.qk_rope_head_dim % 2 != 0:
            raise ValueError(
                "qk_rope_head_dim must be even for interleaved RoPE, got "
                f"{self.qk_rope_head_dim}"
            )
        if not isinstance(self.rms_norm_eps, float) or self.rms_norm_eps <= 0:
            raise ValueError(
                f"rms_norm_eps must be a positive float, got {self.rms_norm_eps!r}"
            )
        if not isinstance(self.rope_theta, float) or self.rope_theta <= 0:
            raise ValueError(
                f"rope_theta must be a positive float, got {self.rope_theta!r}"
            )


@dataclass(frozen=True)
class PackedAttention:
    cu_seqlens: Tensor
    positions: Tensor
    max_seqlen: int


@dataclass(frozen=True)
class StudentForward:
    router_inputs: Sequence[Tensor]
    final_output: Tensor
    logits: Tensor | None

    def __post_init__(self) -> None:
        router_inputs = tuple(self.router_inputs)
        object.__setattr__(self, "router_inputs", router_inputs)
        if len(router_inputs) != 12:
            raise ValueError(
                f"StudentForward requires 12 router inputs, got {len(router_inputs)}"
            )
        if not isinstance(self.final_output, Tensor) or self.final_output.ndim != 2:
            raise TypeError("final_output must be a two-dimensional torch.Tensor")
        expected_shape = tuple(self.final_output.shape)
        expected_device = self.final_output.device
        for index, hidden in enumerate(router_inputs, start=1):
            if not isinstance(hidden, Tensor):
                raise TypeError(f"router input {index} must be a torch.Tensor")
            if tuple(hidden.shape) != expected_shape:
                raise ValueError(
                    f"router input {index} shape drift: expected {expected_shape}, "
                    f"got {tuple(hidden.shape)}"
                )
            if hidden.device != expected_device:
                raise ValueError(
                    f"router input {index} device drift: expected {expected_device}, "
                    f"got {hidden.device}"
                )
            if hidden.dtype is not torch.bfloat16:
                raise TypeError(
                    f"router input {index} must be BF16, got {hidden.dtype}"
                )
        if self.final_output.dtype is not torch.bfloat16:
            raise TypeError(
                f"final_output must be BF16, got {self.final_output.dtype}"
            )
        if self.logits is not None:
            if not isinstance(self.logits, Tensor) or self.logits.ndim != 2:
                raise TypeError("logits must be None or a two-dimensional torch.Tensor")
            if self.logits.shape[0] != expected_shape[0]:
                raise ValueError(
                    "logits token dimension drift: expected "
                    f"{expected_shape[0]}, got {self.logits.shape[0]}"
                )
            if self.logits.device != expected_device:
                raise ValueError(
                    f"logits device drift: expected {expected_device}, "
                    f"got {self.logits.device}"
                )


def _require_tensor_metadata(meta: PackedAttention) -> None:
    if not isinstance(meta, PackedAttention):
        raise TypeError(
            f"attention must be PackedAttention, got {type(meta).__name__}"
        )
    if not isinstance(meta.cu_seqlens, Tensor):
        raise TypeError("cu_seqlens must be a torch.Tensor")
    if not isinstance(meta.positions, Tensor):
        raise TypeError("positions must be a torch.Tensor")
    if meta.cu_seqlens.ndim != 1:
        raise ValueError(
            f"cu_seqlens must be one-dimensional, got {tuple(meta.cu_seqlens.shape)}"
        )
    if meta.positions.ndim != 1:
        raise ValueError(
            f"positions must be one-dimensional, got {tuple(meta.positions.shape)}"
        )
    if meta.cu_seqlens.dtype is not torch.int32:
        raise TypeError(
            f"cu_seqlens must be CUDA int32, got {meta.cu_seqlens.dtype}"
        )
    if meta.positions.dtype is not torch.int64:
        raise TypeError(f"positions must be CUDA int64, got {meta.positions.dtype}")
    if isinstance(meta.max_seqlen, bool) or not isinstance(meta.max_seqlen, int):
        raise TypeError(f"max_seqlen must be an integer, got {meta.max_seqlen!r}")


def validate_packed_attention(meta: PackedAttention, token_count: int) -> None:
    """Validate one positive, complete, causal packed-sequence partition."""

    _require_tensor_metadata(meta)
    if isinstance(token_count, bool) or not isinstance(token_count, int):
        raise TypeError(f"token_count must be an integer, got {token_count!r}")
    if token_count <= 0:
        raise ValueError(f"token_count must be positive, got {token_count}")
    if meta.positions.numel() != token_count:
        raise ValueError(
            "positions length must equal token_count: "
            f"{meta.positions.numel()} != {token_count}"
        )
    if meta.cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must contain at least one sequence")
    values = tuple(int(value) for value in meta.cu_seqlens.detach().cpu().tolist())
    if values[0] != 0:
        raise ValueError(f"cu_seqlens must start at zero, got {values[0]}")
    if any(right <= left for left, right in zip(values, values[1:])):
        raise ValueError(f"cu_seqlens must be a strict positive partition: {values}")
    if values[-1] != token_count:
        raise ValueError(
            "cu_seqlens must be a strict complete partition ending at token_count: "
            f"{values[-1]} != {token_count}"
        )
    lengths = tuple(right - left for left, right in zip(values, values[1:]))
    expected_positions = tuple(
        position for length in lengths for position in range(length)
    )
    positions = tuple(int(value) for value in meta.positions.detach().cpu().tolist())
    if positions != expected_positions:
        raise ValueError(
            "positions must reset to zero at every packed boundary: "
            f"expected {expected_positions}, got {positions}"
        )
    expected_max = max(lengths)
    if meta.max_seqlen != expected_max:
        raise ValueError(
            f"max_seqlen drift: expected {expected_max}, got {meta.max_seqlen}"
        )
    if meta.cu_seqlens.device.type != "cuda":
        raise TypeError(
            "cu_seqlens must be CUDA int32; CPU metadata is unsupported"
        )
    if meta.positions.device.type != "cuda":
        raise TypeError("positions must be CUDA int64; CPU metadata is unsupported")
    if meta.positions.device != meta.cu_seqlens.device:
        raise ValueError(
            "positions and cu_seqlens must share one CUDA device: "
            f"{meta.positions.device} != {meta.cu_seqlens.device}"
        )


def validate_training_backends() -> None:
    """Require the explicitly approved training kernels before any model work."""

    validate_static_attention_runtime()
    flash_kda = os.environ.get("FLA_FLASH_KDA")
    if flash_kda is None:
        raise RuntimeError(
            "FLA_FLASH_KDA=0 is required for the Triton KDA training backend"
        )
    if flash_kda != "0":
        raise RuntimeError(
            f"FlashKDA is forbidden for training; require FLA_FLASH_KDA=0, got {flash_kda!r}"
        )
    tilelang = os.environ.get("FLA_TILELANG")
    if tilelang is None:
        raise RuntimeError(
            "FLA_TILELANG=0 is required for the Triton KDA training backend"
        )
    if tilelang != "0":
        raise RuntimeError(
            f"TileLang is forbidden for training; require FLA_TILELANG=0, got {tilelang!r}"
        )


def validate_static_attention_runtime() -> None:
    """Require the opaque KDA registration and sealed FLA environment."""

    from ling_static_kda import validate_kda_environment

    validate_kda_environment()
    expected = {
        "kda_fwd": (
            "ling::kda_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
            "Tensor A_log, Tensor dt_bias, Tensor cu_seqlens) -> Tensor"
        ),
        "kda_bwd": (
            "ling::kda_bwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
            "Tensor A_log, Tensor dt_bias, Tensor cu_seqlens, Tensor grad_output) "
            "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
        ),
    }
    for name, expected_schema in expected.items():
        try:
            schema = str(getattr(torch.ops.ling, name).default._schema)
        except (AttributeError, RuntimeError) as error:
            raise RuntimeError(f"required static attention op is missing: ling::{name}") from error
        if schema != expected_schema:
            raise RuntimeError(
                f"static attention op schema drift for ling::{name}: {schema!r}"
            )


def prepare_static_student_runtime() -> None:
    """Resolve the last Python runtime dependency before Dynamo graph entry."""

    global _STATIC_CAUSAL_CONV
    if _STATIC_CAUSAL_CONV is not None:
        return
    from ling_static_student import (
        prepare_static_causal_conv_runtime,
        static_student_causal_conv,
    )

    prepare_static_causal_conv_runtime()
    _STATIC_CAUSAL_CONV = static_student_causal_conv


def _assert_finite(hidden: Tensor, message: str) -> None:
    finite = torch.isfinite(hidden).all()
    if hidden.device.type == "cuda":
        torch._assert_async(finite, message)
        return
    if not bool(finite.item()):
        raise FloatingPointError(message)


class _RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=dtype))
        self.eps = eps

    def forward(self, hidden: Tensor) -> Tensor:
        input_dtype = hidden.dtype
        normalized = hidden.float()
        normalized = normalized * torch.rsqrt(
            normalized.square().mean(dim=-1, keepdim=True) + self.eps
        )
        return normalized.to(input_dtype) * self.weight


class _SharedExpert(nn.Module):
    def __init__(self, config: LingStudentConfig) -> None:
        super().__init__()
        factory = {"bias": False, "dtype": config.dtype}
        self.gate_proj = nn.Linear(
            config.hidden_size, config.shared_intermediate_size, **factory
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.shared_intermediate_size, **factory
        )
        self.down_proj = nn.Linear(
            config.shared_intermediate_size, config.hidden_size, **factory
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


def _triton_causal_short_conv(
    hidden: Tensor, convolution: nn.Conv1d, attention: PackedAttention
) -> Tensor:
    try:
        from fla.modules.conv.causal_conv1d import causal_conv1d
    except Exception as exc:
        raise RuntimeError(
            f"failed importing FLA Triton short convolution: {exc}"
        ) from exc
    output, final_state = causal_conv1d(
        x=hidden.unsqueeze(0),
        weight=convolution.weight.reshape(hidden.shape[-1], -1),
        bias=None,
        output_final_state=False,
        activation="silu",
        backend="triton",
        cu_seqlens=attention.cu_seqlens,
    )
    if final_state is not None:
        raise RuntimeError(
            "Triton short convolution returned an unexpected final state"
        )
    expected = (1, hidden.shape[0], hidden.shape[1])
    if tuple(output.shape) != expected:
        raise RuntimeError(
            "Triton short convolution output shape drift: "
            f"expected {expected}, got {tuple(output.shape)}"
        )
    return output.squeeze(0)


def _static_causal_short_conv(
    hidden: Tensor,
    convolution: nn.Conv1d,
    attention: PackedAttention,
) -> Tensor:
    if _STATIC_CAUSAL_CONV is None:
        raise RuntimeError("static Student causal convolution was not prepared")
    output = _STATIC_CAUSAL_CONV(
        hidden.unsqueeze(0),
        convolution.weight.reshape(hidden.shape[-1], -1),
        attention.cu_seqlens,
    )
    return output.squeeze(0)


class KDAAttention(nn.Module):
    kind = "KDA"

    def __init__(self, config: LingStudentConfig) -> None:
        super().__init__()
        self.config = config
        self._executed_backend: str | None = None
        projection = config.num_heads * config.head_dim
        factory = {"bias": False, "dtype": config.dtype}
        self.q_proj = nn.Linear(config.hidden_size, projection, **factory)
        self.k_proj = nn.Linear(config.hidden_size, projection, **factory)
        self.v_proj = nn.Linear(config.hidden_size, projection, **factory)
        conv_factory = {
            "in_channels": projection,
            "out_channels": projection,
            "kernel_size": config.short_conv_kernel_size,
            "groups": projection,
            "bias": False,
            "dtype": config.dtype,
        }
        self.q_conv1d = nn.Conv1d(**conv_factory)
        self.k_conv1d = nn.Conv1d(**conv_factory)
        self.v_conv1d = nn.Conv1d(**conv_factory)
        self.A_log = nn.Parameter(torch.zeros(config.num_heads, dtype=torch.float32))
        self.f_proj = nn.Linear(config.hidden_size, projection, **factory)
        self.dt_bias = nn.Parameter(torch.zeros(projection, dtype=torch.float32))
        self.b_proj = nn.Linear(config.hidden_size, config.num_heads, **factory)
        self.g_proj = nn.Linear(config.hidden_size, projection, **factory)
        self.o_norm = _RMSNorm(config.head_dim, config.rms_norm_eps, config.dtype)
        self.o_proj = nn.Linear(projection, config.hidden_size, **factory)

    def _compute(
        self,
        hidden: Tensor,
        attention: PackedAttention,
        causal_convolution: object,
    ) -> Tensor:
        tokens = hidden.shape[0]
        q = causal_convolution(self.q_proj(hidden), self.q_conv1d, attention)
        k = causal_convolution(self.k_proj(hidden), self.k_conv1d, attention)
        v = causal_convolution(self.v_proj(hidden), self.v_conv1d, attention)
        raw_gate = self.f_proj(hidden)
        beta = self.b_proj(hidden).float().sigmoid().to(hidden.dtype)
        q = q.view(1, tokens, self.config.num_heads, self.config.head_dim)
        k = k.view(1, tokens, self.config.num_heads, self.config.head_dim)
        v = v.view(1, tokens, self.config.num_heads, self.config.head_dim)
        raw_gate = raw_gate.view(
            1, tokens, self.config.num_heads, self.config.head_dim
        )
        beta = beta.view(1, tokens, self.config.num_heads)
        output = static_kda(
            q,
            k,
            v,
            raw_gate,
            beta,
            self.A_log,
            self.dt_bias,
            attention.cu_seqlens,
        )
        expected = (1, tokens, self.config.num_heads, self.config.head_dim)
        if tuple(output.shape) != expected:
            raise RuntimeError(
                f"KDA output shape drift: expected {expected}, got {tuple(output.shape)}"
            )
        output = self.o_norm(output)
        output_gate = self.g_proj(hidden).view(
            1, tokens, self.config.num_heads, self.config.head_dim
        )
        output = output * output_gate.float().sigmoid().to(output.dtype)
        return self.o_proj(output.reshape(tokens, -1))

    def forward_static(
        self,
        hidden: Tensor,
        positions: Tensor,
        cu_seqlens: Tensor,
    ) -> Tensor:
        return self._compute(
            hidden,
            PackedAttention(cu_seqlens, positions, 8_192),
            _static_causal_short_conv,
        )

    def forward(self, hidden: Tensor, attention: PackedAttention) -> Tensor:
        self._executed_backend = None
        if hidden.device.type != "cuda" or hidden.dtype is not torch.bfloat16:
            raise RuntimeError(
                "KDA training requires CUDA BF16 hidden states, got "
                f"{hidden.device}/{hidden.dtype}"
            )
        result = self._compute(hidden, attention, _triton_causal_short_conv)
        self._executed_backend = "triton"
        return result


def _rotate_half(hidden: Tensor) -> Tensor:
    first, second = hidden.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _validate_cutlass_grad_bias_placeholder(grad_bias: Tensor | None) -> None:
    if grad_bias is None:
        return
    if grad_bias.ndim != 0:
        raise RuntimeError(
            "static CUTLASS attention bias-gradient placeholder shape drift: "
            f"got {tuple(grad_bias.shape)}"
        )


class _StaticCutlassAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: object,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        cu_seqlens: Tensor,
        scale: float,
    ) -> Tensor:
        output, logsumexp, seed, offset, _, _ = (
            torch.ops.aten._efficient_attention_forward.default(
                query,
                key,
                value,
                None,
                cu_seqlens,
                cu_seqlens,
                8192,
                8192,
                0.0,
                1,
                True,
                scale=scale,
                seqlen_k=None,
                window_size=None,
            )
        )
        ctx.save_for_backward(  # type: ignore[attr-defined]
            query,
            key,
            value,
            output,
            cu_seqlens,
            logsumexp,
            seed,
            offset,
        )
        ctx.scale = scale  # type: ignore[attr-defined]
        return output

    @staticmethod
    def backward(
        ctx: object,
        grad_output: Tensor,
    ) -> tuple[Tensor | None, ...]:
        (
            query,
            key,
            value,
            output,
            cu_seqlens,
            logsumexp,
            seed,
            offset,
        ) = ctx.saved_tensors  # type: ignore[attr-defined]
        grad_query, grad_key, grad_value, grad_bias = (
            torch.ops.aten._efficient_attention_backward.default(
                grad_output.contiguous(),
                query,
                key,
                value,
                None,
                output,
                cu_seqlens,
                cu_seqlens,
                8192,
                8192,
                logsumexp,
                0.0,
                seed,
                offset,
                1,
                False,
                scale=ctx.scale,  # type: ignore[attr-defined]
                num_splits_key=None,
                window_size=None,
                shared_storage_dqdkdv=False,
            )
        )
        _validate_cutlass_grad_bias_placeholder(grad_bias)
        return grad_query, grad_key, grad_value, None, None


def _static_cutlass_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    cu_seqlens: Tensor,
    scale: float,
) -> Tensor:
    return _StaticCutlassAttentionFunction.apply(
        query,
        key,
        value,
        cu_seqlens,
        scale,
    )


class MLAAttention(nn.Module):
    kind = "MLA"

    def __init__(self, config: LingStudentConfig) -> None:
        super().__init__()
        self.config = config
        self._executed_backend: str | None = None
        qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        factory = {"bias": False, "dtype": config.dtype}
        self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, **factory)
        self.q_a_layernorm = _RMSNorm(
            config.q_lora_rank, config.rms_norm_eps, config.dtype
        )
        self.q_b_proj = nn.Linear(
            config.q_lora_rank, config.num_heads * qk_head_dim, **factory
        )
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            config.kv_lora_rank + config.qk_rope_head_dim,
            **factory,
        )
        self.kv_a_layernorm = _RMSNorm(
            config.kv_lora_rank, config.rms_norm_eps, config.dtype
        )
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            config.num_heads * (config.qk_nope_head_dim + config.v_head_dim),
            **factory,
        )
        self.g_proj = nn.Linear(config.hidden_size, config.num_heads, **factory)
        self.dense = nn.Linear(
            config.num_heads * config.v_head_dim, config.hidden_size, **factory
        )
        inv_frequency = 1.0 / (
            config.rope_theta
            ** (
                torch.arange(0, config.qk_rope_head_dim, 2, dtype=torch.float32)
                / config.qk_rope_head_dim
            )
        )
        self.register_buffer("inv_frequency", inv_frequency, persistent=False)
        self.scaling = qk_head_dim**-0.5

    def _apply_interleaved_rope(
        self, q: Tensor, k: Tensor, positions: Tensor
    ) -> tuple[Tensor, Tensor]:
        tokens = q.shape[0]
        rope_width = self.config.qk_rope_head_dim
        q = q.reshape(tokens, self.config.num_heads, rope_width // 2, 2)
        q = q.transpose(-1, -2).reshape(tokens, self.config.num_heads, rope_width)
        k = k.reshape(tokens, 1, rope_width // 2, 2)
        k = k.transpose(-1, -2).reshape(tokens, 1, rope_width)
        frequencies = torch.outer(positions.float(), self.inv_frequency.float())
        embeddings = torch.cat((frequencies, frequencies), dim=-1)
        cosine = embeddings.cos().to(q.dtype).unsqueeze(1)
        sine = embeddings.sin().to(q.dtype).unsqueeze(1)
        q_rotated = q * cosine + _rotate_half(q) * sine
        k_rotated = k * cosine + _rotate_half(k) * sine
        q_pair_interleaved = (
            q_rotated.reshape(
                tokens, self.config.num_heads, 2, rope_width // 2
            )
            .transpose(-1, -2)
            .reshape(tokens, self.config.num_heads, rope_width)
        )
        k_pair_interleaved = (
            k_rotated.reshape(tokens, 1, 2, rope_width // 2)
            .transpose(-1, -2)
            .reshape(tokens, 1, rope_width)
        )
        return (
            q_pair_interleaved,
            k_pair_interleaved,
        )

    def _compute(self, hidden: Tensor, attention: PackedAttention) -> Tensor:
        tokens = hidden.shape[0]
        qk_head_dim = self.config.qk_nope_head_dim + self.config.qk_rope_head_dim
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden)))
        q = q.view(tokens, self.config.num_heads, qk_head_dim)
        q_nope, q_rope = q.split(
            (self.config.qk_nope_head_dim, self.config.qk_rope_head_dim), dim=-1
        )
        compressed = self.kv_a_proj_with_mqa(hidden)
        latent, k_rope = compressed.split(
            (self.config.kv_lora_rank, self.config.qk_rope_head_dim), dim=-1
        )
        kv = self.kv_b_proj(self.kv_a_layernorm(latent)).view(
            tokens,
            self.config.num_heads,
            self.config.qk_nope_head_dim + self.config.v_head_dim,
        )
        k_nope, value = kv.split(
            (self.config.qk_nope_head_dim, self.config.v_head_dim), dim=-1
        )
        q_rope, k_rope = self._apply_interleaved_rope(
            q_rope, k_rope.view(tokens, 1, -1), attention.positions
        )
        key = torch.cat(
            (k_nope, k_rope.expand(-1, self.config.num_heads, -1)), dim=-1
        )
        query = torch.cat((q_nope, q_rope), dim=-1)
        output = _static_cutlass_attention(
            query.unsqueeze(0),
            key.unsqueeze(0),
            value.unsqueeze(0),
            attention.cu_seqlens,
            self.scaling,
        )
        expected = (1, tokens, self.config.num_heads, self.config.v_head_dim)
        if tuple(output.shape) != expected:
            raise RuntimeError(
                f"MLA output shape drift: expected {expected}, got {tuple(output.shape)}"
            )
        gate = self.g_proj(hidden).float().sigmoid().to(hidden.dtype)
        output = output.squeeze(0) * gate.unsqueeze(-1)
        return self.dense(output.reshape(tokens, -1))

    def forward_static(
        self,
        hidden: Tensor,
        positions: Tensor,
        cu_seqlens: Tensor,
    ) -> Tensor:
        return self._compute(
            hidden,
            PackedAttention(cu_seqlens, positions, 8_192),
        )

    def forward(self, hidden: Tensor, attention: PackedAttention) -> Tensor:
        self._executed_backend = None
        if hidden.device.type != "cuda" or hidden.dtype is not torch.bfloat16:
            raise RuntimeError(
                "MLA training requires CUDA BF16 hidden states, got "
                f"{hidden.device}/{hidden.dtype}"
            )
        result = self._compute(hidden, attention)
        self._executed_backend = "cutlass"
        return result


class LingStudentBlock(nn.Module):
    def __init__(self, config: LingStudentConfig, kind: str) -> None:
        super().__init__()
        if kind not in {"KDA", "MLA"}:
            raise ValueError(f"unsupported student attention kind: {kind!r}")
        self.kind = kind
        self.input_layernorm = _RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.dtype
        )
        self.attention = (
            KDAAttention(config) if kind == "KDA" else MLAAttention(config)
        )
        self.post_attention_layernorm = _RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.dtype
        )
        self.shared_expert = _SharedExpert(config)

    def forward(
        self, hidden: Tensor, attention: PackedAttention
    ) -> tuple[Tensor, Tensor]:
        attention_output = self.attention(self.input_layernorm(hidden), attention)
        attention_residual = hidden + attention_output
        router_input = self.post_attention_layernorm(attention_residual)
        block_output = attention_residual + self.shared_expert(router_input)
        return block_output, router_input

    def forward_static(
        self,
        hidden: Tensor,
        positions: Tensor,
        cu_seqlens: Tensor,
    ) -> tuple[Tensor, Tensor]:
        attention_output = self.attention.forward_static(
            self.input_layernorm(hidden),
            positions,
            cu_seqlens,
        )
        attention_residual = hidden + attention_output
        router_input = self.post_attention_layernorm(attention_residual)
        block_output = attention_residual + self.shared_expert(router_input)
        return block_output, router_input


class LingStudent(nn.Module):
    """Router-free, 12-block Ling student with future MoE attachment taps."""

    def __init__(self, config: LingStudentConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else LingStudentConfig()
        self.embedding = nn.Embedding(
            self.config.vocab_size,
            self.config.hidden_size,
            dtype=self.config.dtype,
        )
        self.blocks = nn.ModuleList(
            LingStudentBlock(self.config, kind)
            for kind in self.config.attention_pattern
        )
        self.final_norm = _RMSNorm(
            self.config.hidden_size, self.config.rms_norm_eps, self.config.dtype
        )
        self.lm_head = nn.Linear(
            self.config.hidden_size,
            self.config.vocab_size,
            bias=False,
            dtype=self.config.dtype,
        )
        self.embedding.weight.requires_grad_(False)
        self.final_norm.weight.requires_grad_(False)
        self.lm_head.weight.requires_grad_(False)
        if self.embedding.weight.data_ptr() == self.lm_head.weight.data_ptr():
            raise RuntimeError("embedding and LM head must have independent storage")
        self._static_execution_sealed = False

    def seal_for_static_execution(self) -> None:
        if self._static_execution_sealed:
            raise RuntimeError("Student static execution is already sealed")
        self._static_execution_sealed = True

    def static_forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        cu_seqlens: Tensor,
    ) -> tuple[Tensor, ...]:
        if not torch.compiler.is_compiling():
            raise RuntimeError(
                "static Student graph entry cannot execute eagerly"
            )
        hidden = self.embedding(input_ids)
        router_inputs: tuple[Tensor, ...] = ()
        for block in self.blocks:
            hidden, router_input = activation_checkpoint.checkpoint(
                block.forward_static,
                hidden,
                positions,
                cu_seqlens,
                use_reentrant=False,
            )
            router_inputs = (*router_inputs, router_input)
        return (*router_inputs, hidden)

    @property
    def backend_report(self) -> dict[str, str]:
        report: dict[str, str] = {}
        for block_index, block in enumerate(self.blocks, start=1):
            if block.kind == "KDA":
                expected_module = KDAAttention
                expected_backend = "triton"
                report_key = "kda"
            elif block.kind == "MLA":
                expected_module = MLAAttention
                expected_backend = "cutlass"
                report_key = "mla"
            else:
                raise RuntimeError(
                    f"student block {block_index} attention kind drift: {block.kind!r}"
                )
            if not isinstance(block.attention, expected_module):
                raise RuntimeError(
                    f"student block {block_index} {block.kind} attention module drift: "
                    f"got {type(block.attention).__name__}"
                )
            actual_backend = block.attention._executed_backend
            if actual_backend is None:
                raise RuntimeError(
                    f"student block {block_index} {block.kind} backend has not executed"
                )
            if actual_backend != expected_backend:
                raise RuntimeError(
                    f"student block {block_index} {block.kind} backend drift: "
                    f"expected {expected_backend!r}, got {actual_backend!r}"
                )
            report[report_key] = expected_backend
        if report != {"kda": "triton", "mla": "cutlass"}:
            raise RuntimeError(f"student backend coverage drift: {report!r}")
        return report

    def forward(
        self,
        input_ids: Tensor,
        attention: PackedAttention,
        *,
        return_logits: bool = False,
    ) -> StudentForward:
        if self._static_execution_sealed and (
            self.training or not torch.is_inference_mode_enabled()
        ):
            raise RuntimeError(
                "raw/eager Student forward is sealed after static compilation; "
                "only eval mode inside torch.inference_mode() is allowed"
            )
        if not isinstance(input_ids, Tensor):
            raise TypeError(f"input_ids must be a torch.Tensor, got {type(input_ids).__name__}")
        if input_ids.ndim == 2:
            if input_ids.shape[0] != 1:
                raise ValueError(
                    "packed input_ids may only have a singleton batch dimension, got "
                    f"{tuple(input_ids.shape)}"
                )
            input_ids = input_ids.reshape(-1)
        elif input_ids.ndim != 1:
            raise ValueError(
                f"input_ids must have shape [tokens] or [1,tokens], got {tuple(input_ids.shape)}"
            )
        if input_ids.dtype is not torch.int64:
            raise TypeError(f"input_ids must be int64, got {input_ids.dtype}")
        validate_packed_attention(attention, int(input_ids.numel()))
        if input_ids.device != attention.cu_seqlens.device:
            raise ValueError(
                "input_ids and packed metadata must share one CUDA device: "
                f"{input_ids.device} != {attention.cu_seqlens.device}"
            )
        if attention.max_seqlen > self.config.max_position_embeddings:
            raise ValueError(
                "packed sequence exceeds student context: "
                f"{attention.max_seqlen} > {self.config.max_position_embeddings}"
            )
        validate_training_backends()

        hidden = self.embedding(input_ids)
        router_inputs: list[Tensor] = []
        for block_index, block in enumerate(self.blocks, start=1):
            if self.training:
                def block_call(
                    states: Tensor, current_block: LingStudentBlock = block
                ) -> tuple[Tensor, Tensor]:
                    return current_block(states, attention)

                hidden, router_input = activation_checkpoint.checkpoint(
                    block_call, hidden, use_reentrant=False
                )
            else:
                hidden, router_input = block(hidden, attention)
            if hidden.dtype is not torch.bfloat16 or router_input.dtype is not torch.bfloat16:
                raise RuntimeError(
                    f"student block {block_index} dtype drift: "
                    f"output={hidden.dtype}, router_input={router_input.dtype}"
                )
            _assert_finite(
                hidden, f"student block {block_index} produced non-finite output"
            )
            _assert_finite(
                router_input,
                f"student block {block_index} produced non-finite router input",
            )
            router_inputs.append(router_input)

        final_output = hidden
        logits = None
        if return_logits:
            logits = self.lm_head(self.final_norm(final_output))
            _assert_finite(logits, "student logits contain non-finite values")
        return StudentForward(tuple(router_inputs), final_output, logits)


__all__ = [
    "ATTENTION_PATTERN",
    "ATTENTION_SOURCES",
    "IndexedSafetensorReader",
    "KDAAttention",
    "LingStudent",
    "LingStudentBlock",
    "LingStudentConfig",
    "LoadReport",
    "MLAAttention",
    "PackedAttention",
    "POST_ATTENTION_SOURCES",
    "StudentForward",
    "dequantize_block_fp8",
    "load_student_weights",
    "prepare_static_student_runtime",
    "validate_packed_attention",
    "validate_training_backends",
]
