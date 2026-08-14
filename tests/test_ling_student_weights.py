from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Iterable

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    scaled_dequantize,
)

from ling_student import (
    ATTENTION_SOURCES,
    POST_ATTENTION_SOURCES,
    IndexedSafetensorReader,
    dequantize_block_fp8,
    load_student_weights,
)


REAL_MODEL_DIR = Path("/mnt/s8t/lm_studio/models/Ling-3.0-tiny-fp8")

EXPECTED_ATTENTION_SOURCES = (2, 3, 6, 8, 10, 11, 14, 16, 18, 19, 22, 24)
EXPECTED_POST_ATTENTION_SOURCES = tuple(range(2, 25, 2))
EXPECTED_KINDS = ("KDA", "KDA", "KDA", "MLA") * 3

KDA_SUFFIXES = (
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
MLA_SUFFIXES = (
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
SHARED_SUFFIXES = ("gate_proj.weight", "up_proj.weight", "down_proj.weight")


def _holder(shape: tuple[int, ...], dtype: torch.dtype) -> nn.Module:
    module = nn.Module()
    module.register_parameter("weight", nn.Parameter(torch.zeros(shape, dtype=dtype)))
    return module


def _attention(kind: str) -> nn.Module:
    module = nn.Module()
    if kind == "KDA":
        shapes = {
            "A_log": ((2,), torch.float32),
            "b_proj.weight": ((2, 3), torch.bfloat16),
            "dt_bias": ((2,), torch.float32),
            "f_proj.weight": ((2, 3), torch.bfloat16),
            "g_proj.weight": ((2, 3), torch.bfloat16),
            "k_conv1d.weight": ((2, 1, 2), torch.bfloat16),
            "k_proj.weight": ((2, 3), torch.bfloat16),
            "o_norm.weight": ((2,), torch.bfloat16),
            "o_proj.weight": ((3, 2), torch.bfloat16),
            "q_conv1d.weight": ((2, 1, 2), torch.bfloat16),
            "q_proj.weight": ((2, 3), torch.bfloat16),
            "v_conv1d.weight": ((2, 1, 2), torch.bfloat16),
            "v_proj.weight": ((2, 3), torch.bfloat16),
        }
    else:
        shapes = {
            "dense.weight": ((3, 2), torch.bfloat16),
            "g_proj.weight": ((2, 3), torch.bfloat16),
            "kv_a_layernorm.weight": ((2,), torch.bfloat16),
            "kv_a_proj_with_mqa.weight": ((2, 3), torch.bfloat16),
            "kv_b_proj.weight": ((2, 2), torch.bfloat16),
            "q_a_layernorm.weight": ((2,), torch.bfloat16),
            "q_a_proj.weight": ((2, 3), torch.bfloat16),
            "q_b_proj.weight": ((2, 2), torch.bfloat16),
        }

    for suffix, (shape, dtype) in shapes.items():
        if "." not in suffix:
            module.register_parameter(suffix, nn.Parameter(torch.zeros(shape, dtype=dtype)))
        else:
            child_name, parameter_name = suffix.split(".")
            assert parameter_name == "weight"
            setattr(module, child_name, _holder(shape, dtype))
    return module


class _TinyStudent(nn.Module):
    def __init__(self, *, add_router: bool = False) -> None:
        super().__init__()
        self.embedding = _holder((5, 3), torch.bfloat16)
        self.blocks = nn.ModuleList()
        for kind in EXPECTED_KINDS:
            block = nn.Module()
            block.input_layernorm = _holder((3,), torch.bfloat16)
            block.attention = _attention(kind)
            block.post_attention_layernorm = _holder((3,), torch.bfloat16)
            block.shared_expert = nn.Module()
            block.shared_expert.gate_proj = _holder((2, 3), torch.bfloat16)
            block.shared_expert.up_proj = _holder((2, 3), torch.bfloat16)
            block.shared_expert.down_proj = _holder((3, 2), torch.bfloat16)
            self.blocks.append(block)
        self.final_norm = _holder((3,), torch.bfloat16)
        self.lm_head = _holder((5, 3), torch.bfloat16)
        if add_router:
            self.blocks[0].router = _holder((2, 3), torch.bfloat16)


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _write_index(
    root: Path,
    tensors_by_shard: dict[str, dict[str, torch.Tensor]],
    *,
    weight_map: dict[str, str] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for shard_name, tensors in tensors_by_shard.items():
        save_file(tensors, str(root / shard_name))
    if weight_map is None:
        weight_map = {
            key: shard_name
            for shard_name, tensors in tensors_by_shard.items()
            for key in tensors
        }
    payload = {
        "metadata": {
            "total_size": sum(
                _tensor_bytes(tensor)
                for tensors in tensors_by_shard.values()
                for tensor in tensors.values()
            )
        },
        "weight_map": weight_map,
    }
    index_path = root / "model.safetensors.index.json"
    index_path.write_text(json.dumps(payload), encoding="utf-8")
    return index_path


def _filled_like(parameter: nn.Parameter, value: int) -> torch.Tensor:
    return torch.full(parameter.shape, float(value), dtype=parameter.dtype)


def _add_source(
    tensors: dict[str, torch.Tensor],
    source_key: str,
    destination: nn.Parameter,
    value: int,
    *,
    fp8: bool,
) -> None:
    if fp8:
        assert destination.ndim == 2
        tensors[source_key] = torch.full(
            destination.shape, float(value), dtype=torch.float8_e4m3fn
        )
        scale_shape = (
            math.ceil(destination.shape[0] / 128),
            math.ceil(destination.shape[1] / 128),
        )
        tensors[source_key + "_scale_inv"] = torch.ones(
            scale_shape, dtype=torch.float8_e8m0fnu
        )
    else:
        tensors[source_key] = _filled_like(destination, value)


def _teacher_fixture_tensors(student: nn.Module) -> dict[str, torch.Tensor]:
    destinations = dict(student.named_parameters())
    tensors: dict[str, torch.Tensor] = {}
    global_plan = (
        ("embedding.weight", "model.word_embeddings.weight", 1),
        ("final_norm.weight", "model.norm.weight", 2),
        ("lm_head.weight", "lm_head.weight", 3),
    )
    for destination_key, source_key, value in global_plan:
        _add_source(
            tensors, source_key, destinations[destination_key], value, fp8=False
        )

    for student_index, (kind, attention_source, post_source) in enumerate(
        zip(EXPECTED_KINDS, EXPECTED_ATTENTION_SOURCES, EXPECTED_POST_ATTENTION_SOURCES)
    ):
        attention_layer = attention_source - 1
        post_layer = post_source - 1
        input_destination = f"blocks.{student_index}.input_layernorm.weight"
        _add_source(
            tensors,
            f"model.layers.{attention_layer}.input_layernorm.weight",
            destinations[input_destination],
            attention_source,
            fp8=False,
        )
        suffixes = KDA_SUFFIXES if kind == "KDA" else MLA_SUFFIXES
        fp8_suffixes = KDA_FP8_SUFFIXES if kind == "KDA" else MLA_FP8_SUFFIXES
        for suffix in suffixes:
            destination_key = f"blocks.{student_index}.attention.{suffix}"
            source_key = f"model.layers.{attention_layer}.attention.{suffix}"
            _add_source(
                tensors,
                source_key,
                destinations[destination_key],
                attention_source,
                fp8=suffix in fp8_suffixes,
            )

        post_destination = f"blocks.{student_index}.post_attention_layernorm.weight"
        _add_source(
            tensors,
            f"model.layers.{post_layer}.post_attention_layernorm.weight",
            destinations[post_destination],
            post_source,
            fp8=False,
        )
        for suffix in SHARED_SUFFIXES:
            destination_key = f"blocks.{student_index}.shared_expert.{suffix}"
            source_key = (
                f"model.layers.{post_layer}.mlp.shared_experts.{suffix}"
            )
            _add_source(
                tensors,
                source_key,
                destinations[destination_key],
                post_source,
                fp8=True,
            )
    return tensors


def _canonical_requested_teacher_keys() -> tuple[str, ...]:
    keys = ["model.word_embeddings.weight"]
    for kind, attention_source, post_source in zip(
        EXPECTED_KINDS, EXPECTED_ATTENTION_SOURCES, EXPECTED_POST_ATTENTION_SOURCES
    ):
        attention_layer = attention_source - 1
        post_layer = post_source - 1
        keys.append(f"model.layers.{attention_layer}.input_layernorm.weight")
        suffixes = KDA_SUFFIXES if kind == "KDA" else MLA_SUFFIXES
        fp8_suffixes = KDA_FP8_SUFFIXES if kind == "KDA" else MLA_FP8_SUFFIXES
        for suffix in suffixes:
            source_key = f"model.layers.{attention_layer}.attention.{suffix}"
            keys.append(source_key)
            if suffix in fp8_suffixes:
                keys.append(source_key + "_scale_inv")
        keys.append(f"model.layers.{post_layer}.post_attention_layernorm.weight")
        for suffix in SHARED_SUFFIXES:
            source_key = f"model.layers.{post_layer}.mlp.shared_experts.{suffix}"
            keys.extend((source_key, source_key + "_scale_inv"))
    keys.extend(("model.norm.weight", "lm_head.weight"))
    return tuple(keys)


def _fixture_shard_number(key: str, shard_count: int) -> int:
    base_key = key.removesuffix("_scale_inv")
    match = re.match(r"model\.layers\.([0-9]+)\.", base_key)
    if match is not None:
        return int(match.group(1)) % shard_count
    return {
        "model.word_embeddings.weight": 0,
        "model.norm.weight": shard_count - 2,
        "lm_head.weight": shard_count - 1,
    }[base_key]


def _canonical_consumed_teacher_keys(shard_count: int) -> tuple[str, ...]:
    requested = _canonical_requested_teacher_keys()
    return tuple(
        key
        for shard_number in range(shard_count)
        for key in requested
        if _fixture_shard_number(key, shard_count) == shard_number
    )


def _write_teacher_fixture(
    root: Path, student: nn.Module, *, shard_count: int = 1
) -> IndexedSafetensorReader:
    tensors = _teacher_fixture_tensors(student)
    tensors_by_shard = {
        f"model-{shard_number:05d}-of-{shard_count:05d}.safetensors": {
            key: tensor
            for key, tensor in tensors.items()
            if _fixture_shard_number(key, shard_count) == shard_number
        }
        for shard_number in range(shard_count)
    }
    _write_index(root, tensors_by_shard)
    return IndexedSafetensorReader(root)


def _collect(reader: IndexedSafetensorReader, keys: Iterable[str]) -> dict[str, torch.Tensor]:
    collected: dict[str, torch.Tensor] = {}
    for shard_path, tensors in reader.iter_shards(tuple(keys)):
        assert shard_path.parent == reader.model_dir
        assert not (set(collected) & set(tensors))
        collected.update(tensors)
    reader.finalize()
    return collected


def test_block_fp8_matches_vllm_oracle_for_real_t2_q_projection() -> None:
    weight_key = "model.layers.1.attention.q_proj.weight"
    scale_key = weight_key + "_scale_inv"
    reader = IndexedSafetensorReader(REAL_MODEL_DIR)
    tensors = _collect(reader, (weight_key, scale_key))

    actual = dequantize_block_fp8(tensors[weight_key], tensors[scale_key])
    expected = scaled_dequantize(
        tensors[weight_key], tensors[scale_key], (128, 128), torch.bfloat16
    )

    assert actual.device.type == "cpu"
    assert actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "block",
    [
        (0, 128),
        (-1, 128),
        (True, 128),
        (128, 1.5),
        (128,),
        [128, 128],
    ],
)
def test_dequantizer_rejects_malformed_block(block: object) -> None:
    weight = torch.ones((2, 3), dtype=torch.float8_e4m3fn)
    scale = torch.ones((1, 1), dtype=torch.float8_e8m0fnu)
    with pytest.raises((TypeError, ValueError), match="block"):
        dequantize_block_fp8(weight, scale, block)  # type: ignore[arg-type]


def test_dequantizer_rejects_non_matrix_inputs() -> None:
    weight = torch.ones((2, 3, 1), dtype=torch.float8_e4m3fn)
    scale = torch.ones((1, 1), dtype=torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="2-D weight"):
        dequantize_block_fp8(weight, scale)

    weight = torch.ones((2, 3), dtype=torch.float8_e4m3fn)
    scale = torch.ones((1,), dtype=torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="2-D scale"):
        dequantize_block_fp8(weight, scale)


@pytest.mark.parametrize(
    ("weight_dtype", "scale_dtype", "message"),
    [
        (torch.bfloat16, torch.float8_e8m0fnu, "E4M3"),
        (torch.float8_e4m3fn, torch.float32, "E8M0"),
    ],
)
def test_dequantizer_rejects_dtype_drift(
    weight_dtype: torch.dtype, scale_dtype: torch.dtype, message: str
) -> None:
    weight = torch.ones((2, 3), dtype=weight_dtype)
    scale = torch.ones((1, 1), dtype=scale_dtype)
    with pytest.raises(TypeError, match=message):
        dequantize_block_fp8(weight, scale)


def test_dequantizer_rejects_scale_grid_drift() -> None:
    weight = torch.ones((129, 3), dtype=torch.float8_e4m3fn)
    scale = torch.ones((1, 1), dtype=torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match=r"expected \(2, 1\).+got \(1, 1\)"):
        dequantize_block_fp8(weight, scale)


@pytest.mark.parametrize("bad_input", ["weight", "scale"])
def test_dequantizer_rejects_nonfinite_inputs(bad_input: str) -> None:
    weight = torch.ones((2, 3), dtype=torch.float8_e4m3fn)
    scale = torch.ones((1, 1), dtype=torch.float8_e8m0fnu)
    if bad_input == "weight":
        weight[0, 0] = float("nan")
    else:
        scale[0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match=bad_input):
        dequantize_block_fp8(weight, scale)


def test_reader_streams_requested_keys_and_audits_completion(tmp_path: Path) -> None:
    shard0 = "model-00000-of-00002.safetensors"
    shard1 = "model-00001-of-00002.safetensors"
    _write_index(
        tmp_path,
        {
            shard0: {"first": torch.tensor([1.0])},
            shard1: {"second": torch.tensor([2.0])},
        },
    )
    reader = IndexedSafetensorReader(tmp_path)
    batches = list(reader.iter_shards(("second", "first")))
    reader.finalize()

    assert [path.name for path, _ in batches] == [shard0, shard1]
    assert tuple(batches[0][1]) == ("first",)
    assert tuple(batches[1][1]) == ("second",)
    assert batches[0][1]["first"].device.type == "cpu"
    assert reader.requested_keys == ("second", "first")
    assert reader.consumed_keys == ("first", "second")


def test_reader_rejects_unconsumed_and_duplicate_requests(tmp_path: Path) -> None:
    shard0 = "model-00000-of-00002.safetensors"
    shard1 = "model-00001-of-00002.safetensors"
    _write_index(
        tmp_path,
        {
            shard0: {"first": torch.tensor([1.0])},
            shard1: {"second": torch.tensor([2.0])},
        },
    )
    reader = IndexedSafetensorReader(tmp_path)
    stream = reader.iter_shards(("first", "second"))
    next(stream)
    stream.close()
    with pytest.raises(RuntimeError, match="unconsumed.+second"):
        reader.finalize()

    duplicate_reader = IndexedSafetensorReader(tmp_path)
    with pytest.raises(RuntimeError, match="duplicate requested key.+first"):
        list(duplicate_reader.iter_shards(("first", "first")))


def test_reader_rejects_second_consumption(tmp_path: Path) -> None:
    _write_index(
        tmp_path,
        {"model-00000-of-00001.safetensors": {"first": torch.tensor([1.0])}},
    )
    reader = IndexedSafetensorReader(tmp_path)
    list(reader.iter_shards(("first",)))
    reader.finalize()
    with pytest.raises(RuntimeError, match="already requested"):
        list(reader.iter_shards(("first",)))


def test_reader_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(
        '{"metadata":{"total_size":1},"metadata":{"total_size":1},"weight_map":{}}',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="duplicate JSON key.+metadata"):
        IndexedSafetensorReader(tmp_path)


@pytest.mark.parametrize(
    "payload",
    [
        {"metadata": {"total_size": 1}, "weight_map": {}, "extra": {}},
        {"metadata": {}, "weight_map": {}},
        {"metadata": {"total_size": True}, "weight_map": {}},
        {"metadata": {"total_size": 1}, "weight_map": []},
        {"metadata": {"total_size": 1}, "weight_map": {"key": 7}},
    ],
)
def test_reader_rejects_index_schema_drift(tmp_path: Path, payload: object) -> None:
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="index|metadata|weight_map"):
        IndexedSafetensorReader(tmp_path)


def test_reader_rejects_unsafe_missing_and_unreferenced_shards(tmp_path: Path) -> None:
    unsafe = tmp_path / "unsafe"
    unsafe.mkdir()
    (unsafe / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1},
                "weight_map": {"key": "../outside.safetensors"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="unsafe shard"):
        IndexedSafetensorReader(unsafe)

    missing = tmp_path / "missing"
    missing.mkdir()
    (missing / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1},
                "weight_map": {
                    "key": "model-00000-of-00001.safetensors"
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="missing referenced shard"):
        IndexedSafetensorReader(missing)

    unreferenced = tmp_path / "unreferenced"
    _write_index(
        unreferenced,
        {
            "model-00000-of-00002.safetensors": {"key": torch.tensor([1.0])},
            "model-00001-of-00002.safetensors": {"extra": torch.tensor([2.0])},
        },
        weight_map={"key": "model-00000-of-00002.safetensors"},
    )
    with pytest.raises(RuntimeError, match="unexpected unreferenced shard"):
        IndexedSafetensorReader(unreferenced)


def test_reader_rejects_symlink_and_wrong_shard_inventory(tmp_path: Path) -> None:
    symlinked = tmp_path / "symlinked"
    symlinked.mkdir()
    target = symlinked / "payload.safetensors"
    save_file({"key": torch.tensor([1.0])}, str(target))
    shard = symlinked / "model-00000-of-00001.safetensors"
    shard.symlink_to(target.name)
    (symlinked / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 4},
                "weight_map": {"key": shard.name},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="symlink"):
        IndexedSafetensorReader(symlinked)

    noncontiguous = tmp_path / "noncontiguous"
    _write_index(
        noncontiguous,
        {"model-00001-of-00002.safetensors": {"key": torch.tensor([1.0])}},
    )
    with pytest.raises(RuntimeError, match="shard inventory"):
        IndexedSafetensorReader(noncontiguous)


@pytest.mark.parametrize(
    "shard_name",
    (
        "model-٠٠٠٠٠-of-٠٠٠٠١.safetensors",
        "model-0٠0٠0-of-00001.safetensors",
    ),
)
def test_reader_rejects_unicode_and_mixed_digit_shard_names(
    tmp_path: Path, shard_name: str
) -> None:
    _write_index(tmp_path, {shard_name: {"key": torch.tensor([1.0])}})

    with pytest.raises(RuntimeError, match="unsafe shard name"):
        IndexedSafetensorReader(tmp_path)


def test_reader_rejects_distinct_filenames_with_duplicate_shard_coordinates(
    tmp_path: Path,
) -> None:
    _write_index(
        tmp_path,
        {
            "model-00000-of-00002.safetensors": {"ascii-zero": torch.tensor([1.0])},
            "model-٠٠٠٠٠-of-٠٠٠٠٢.safetensors": {
                "unicode-zero": torch.tensor([2.0])
            },
            "model-00001-of-00002.safetensors": {"ascii-one": torch.tensor([3.0])},
        },
    )

    with pytest.raises(RuntimeError, match="unsafe shard name|duplicate shard coordinate"):
        IndexedSafetensorReader(tmp_path)


def test_reader_rejects_index_key_absent_from_mapped_shard(tmp_path: Path) -> None:
    shard = "model-00000-of-00001.safetensors"
    _write_index(
        tmp_path,
        {shard: {"present": torch.tensor([1.0])}},
        weight_map={"absent": shard},
    )
    reader = IndexedSafetensorReader(tmp_path)
    with pytest.raises(RuntimeError, match=r"absent.+model-00000"):
        list(reader.iter_shards(("absent",)))


@pytest.mark.parametrize(
    "forbidden_key",
    [
        "model.layers.1.mlp.experts.0.gate_proj.weight",
        "model.layers.1.mlp.gate.weight",
        "model.layers.1.mlp.expert_bias",
        "model.layers.1.router.weight",
        "model.layers.1.routed_expert.weight",
    ],
)
def test_reader_rejects_forbidden_request_before_opening_shard(
    tmp_path: Path, forbidden_key: str
) -> None:
    shard_name = "model-00000-of-00001.safetensors"
    (tmp_path / shard_name).write_bytes(b"intentionally not a safetensors file")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1},
                "weight_map": {forbidden_key: shard_name},
            }
        ),
        encoding="utf-8",
    )
    reader = IndexedSafetensorReader(tmp_path)
    with pytest.raises(RuntimeError, match="routed expert|router"):
        list(reader.iter_shards((forbidden_key,)))


def test_loader_uses_canonical_mappings_and_freezes_only_global_weights(
    tmp_path: Path,
) -> None:
    student = _TinyStudent()
    shard_count = 4
    reader = _write_teacher_fixture(tmp_path, student, shard_count=shard_count)
    report = load_student_weights(student, reader)
    parameters = dict(student.named_parameters())
    expected_consumed_keys = _canonical_consumed_teacher_keys(shard_count)
    expected_inventory_bytes = json.dumps(
        expected_consumed_keys, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    expected_inventory_digest = hashlib.sha256(expected_inventory_bytes).hexdigest()

    assert ATTENTION_SOURCES == EXPECTED_ATTENTION_SOURCES
    assert POST_ATTENTION_SOURCES == EXPECTED_POST_ATTENTION_SOURCES
    assert report.attention_sources == EXPECTED_ATTENTION_SOURCES
    assert report.post_attention_sources == EXPECTED_POST_ATTENTION_SOURCES
    assert report.loaded_destination_count == len(parameters) == 204
    assert report.direct_copy_count == 111
    assert report.dequantized_matrix_count == 93
    assert report.consumed_source_tensor_count == 297
    assert len(expected_consumed_keys) == 297
    assert report.consumed_teacher_keys == expected_consumed_keys
    assert report.consumed_teacher_key_digest == expected_inventory_digest

    for student_index, (attention_source, post_source) in enumerate(
        zip(EXPECTED_ATTENTION_SOURCES, EXPECTED_POST_ATTENTION_SOURCES)
    ):
        torch.testing.assert_close(
            parameters[f"blocks.{student_index}.input_layernorm.weight"],
            torch.full((3,), attention_source, dtype=torch.bfloat16),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            parameters[f"blocks.{student_index}.post_attention_layernorm.weight"],
            torch.full((3,), post_source, dtype=torch.bfloat16),
            rtol=0,
            atol=0,
        )

    frozen = {"embedding.weight", "final_norm.weight", "lm_head.weight"}
    assert {name for name, parameter in parameters.items() if not parameter.requires_grad} == frozen
    assert student.embedding.weight.data_ptr() != student.lm_head.weight.data_ptr()
    assert not any(
        ".mlp.experts." in key
        or ".mlp.gate." in key
        or "expert_bias" in key
        or "router" in key
        for key in report.consumed_teacher_keys
    )


def test_loader_rejects_forbidden_student_parameter_before_reading(
    tmp_path: Path,
) -> None:
    student = _TinyStudent(add_router=True)
    reader = _write_teacher_fixture(tmp_path, student)
    with pytest.raises(RuntimeError, match=r"forbidden student parameter.+router"):
        load_student_weights(student, reader)
    assert reader.requested_keys == ()


def test_loader_rejects_missing_student_parameter(tmp_path: Path) -> None:
    student = _TinyStudent()
    del student.lm_head
    tensors = _teacher_fixture_tensors(_TinyStudent())
    _write_index(
        tmp_path,
        {"model-00000-of-00001.safetensors": tensors},
    )
    reader = IndexedSafetensorReader(tmp_path)
    with pytest.raises(RuntimeError, match=r"student parameter set mismatch.+lm_head.weight"):
        load_student_weights(student, reader)


def test_loader_rejects_direct_dtype_shape_and_finite_drift(tmp_path: Path) -> None:
    cases = (
        ("dtype", torch.ones((3,), dtype=torch.float32), TypeError, "model.norm.weight"),
        ("shape", torch.ones((4,), dtype=torch.bfloat16), ValueError, "model.norm.weight"),
        (
            "finite",
            torch.tensor([1.0, float("nan"), 1.0], dtype=torch.bfloat16),
            FloatingPointError,
            "model.norm.weight",
        ),
    )
    for case_name, replacement, exception, message in cases:
        case_dir = tmp_path / case_name
        student = _TinyStudent()
        tensors = _teacher_fixture_tensors(student)
        tensors["model.norm.weight"] = replacement
        _write_index(
            case_dir,
            {"model-00000-of-00001.safetensors": tensors},
        )
        reader = IndexedSafetensorReader(case_dir)
        with pytest.raises(exception, match=message):
            load_student_weights(student, reader)


def test_loader_requires_fp8_companion_in_same_shard(tmp_path: Path) -> None:
    student = _TinyStudent()
    tensors = _teacher_fixture_tensors(student)
    weight_key = "model.layers.1.attention.q_proj.weight"
    scale_key = weight_key + "_scale_inv"
    scale = tensors.pop(scale_key)
    shard0 = "model-00000-of-00002.safetensors"
    shard1 = "model-00001-of-00002.safetensors"
    _write_index(
        tmp_path,
        {shard0: tensors, shard1: {scale_key: scale}},
    )
    reader = IndexedSafetensorReader(tmp_path)
    with pytest.raises(RuntimeError, match=r"same shard.+q_proj.weight"):
        load_student_weights(student, reader)


def test_loader_preserves_copy_failure_type_and_reader_audit_cause(
    tmp_path: Path,
) -> None:
    student = _TinyStudent()
    tensors = _teacher_fixture_tensors(student)
    bad_norm = tensors.pop("model.norm.weight").float()
    _write_index(
        tmp_path,
        {
            "model-00000-of-00002.safetensors": {"model.norm.weight": bad_norm},
            "model-00001-of-00002.safetensors": tensors,
        },
    )
    reader = IndexedSafetensorReader(tmp_path)

    with pytest.raises(TypeError, match="model.norm.weight") as failure:
        load_student_weights(student, reader)

    assert isinstance(failure.value.__cause__, RuntimeError)
    assert "unconsumed requested keys" in str(failure.value.__cause__)
