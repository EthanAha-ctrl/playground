#!/usr/bin/env python3
"""Strict FP8 checkpoint loading for the Ling distillation student.

This module deliberately owns weight inventory, dequantization, mapping, copying,
and freeze policy only.  The trainable KDA/MLA implementations are added by the
student-model task and must not be imported here.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Iterable, Iterator, Mapping, Sequence

import torch
from safetensors import safe_open
from torch import Tensor, nn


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


__all__ = [
    "ATTENTION_PATTERN",
    "ATTENTION_SOURCES",
    "IndexedSafetensorReader",
    "LoadReport",
    "POST_ATTENTION_SOURCES",
    "dequantize_block_fp8",
    "load_student_weights",
]
