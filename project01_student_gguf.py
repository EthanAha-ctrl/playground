#!/usr/bin/env python3
"""Strict Project01 student checkpoint to llama.cpp Gemma 4 GGUF mapping."""

from __future__ import annotations

import os
import sys
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from project01_student_config import StudentArchitecture


GGUF_PHYSICAL_BLOCKS = 16
GGUF_DENSE_BLOCKS = 14
GGUF_TAIL_BLOCKS = 2
GGUF_DUMMY_EXPERTS = 1
GGUF_DUMMY_EXPERTS_USED = 1
GGUF_DUMMY_EXPERT_INTERMEDIATE_SIZE = 1


def physical_attention_kinds(architecture: StudentArchitecture) -> tuple[str, ...]:
    if architecture.layers != 15:
        raise ValueError(
            "Project01 GGUF export requires the 15-layer semantic architecture, "
            f"got {architecture.layers}"
        )
    semantic = ("sliding", "sliding", "full") * 5
    return semantic[:-1] + ("sliding", "full")


def _expected_state_shapes(
    architecture: StudentArchitecture,
) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    kinds = physical_attention_kinds(architecture)
    for physical_layer, kind in enumerate(kinds):
        if physical_layer < GGUF_DENSE_BLOCKS:
            prefix = f"blocks.{physical_layer}"
            tail = False
        else:
            prefix = f"tail_blocks.{physical_layer - GGUF_DENSE_BLOCKS}"
            tail = True
        head_dim = (
            architecture.full_head_dim
            if kind == "full"
            else architecture.local_head_dim
        )
        kv_heads = (
            architecture.full_kv_heads
            if kind == "full"
            else architecture.local_kv_heads
        )
        hidden = architecture.hidden_size
        intermediate = architecture.intermediate_size
        shapes.update(
            {
                f"{prefix}.layer_output_scale": (),
                f"{prefix}.pre_attention_norm.weight": (hidden,),
                f"{prefix}.attention.q_norm": (head_dim,),
                f"{prefix}.attention.k_norm": (head_dim,),
                f"{prefix}.attention.q_proj.weight": (
                    architecture.q_heads * head_dim,
                    hidden,
                ),
                f"{prefix}.attention.k_proj.weight": (kv_heads * head_dim, hidden),
                f"{prefix}.attention.v_proj.weight": (kv_heads * head_dim, hidden),
                f"{prefix}.attention.o_proj.weight": (
                    hidden,
                    architecture.q_heads * head_dim,
                ),
                f"{prefix}.post_attention_norm.weight": (hidden,),
                f"{prefix}.pre_ffn_norm.weight": (hidden,),
                f"{prefix}.ffn.gate.weight": (intermediate, hidden),
                f"{prefix}.ffn.up.weight": (intermediate, hidden),
                f"{prefix}.ffn.down.weight": (hidden, intermediate),
            }
        )
        if tail:
            shapes[f"{prefix}.shared_post_ffn_norm.weight"] = (hidden,)
            shapes[f"{prefix}.combined_post_ffn_norm.weight"] = (hidden,)
        else:
            shapes[f"{prefix}.post_ffn_norm.weight"] = (hidden,)
    shapes["final_norm.weight"] = (architecture.hidden_size,)
    return shapes


def _validated_numpy(
    name: str,
    tensor: torch.Tensor,
    expected_shape: tuple[int, ...],
) -> np.ndarray:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"checkpoint tensor {name!r} is not a torch.Tensor")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"checkpoint tensor {name!r} shape must be {expected_shape}, "
            f"got {tuple(tensor.shape)}"
        )
    if tensor.dtype != torch.bfloat16:
        raise TypeError(
            f"checkpoint tensor {name!r} must be BF16, got {tensor.dtype}"
        )
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(f"checkpoint tensor {name!r} contains NaN or Inf")
    array = tensor.detach().cpu().float().numpy()
    return np.ascontiguousarray(array, dtype=np.float32)


def build_project01_gguf_tensor_map(
    *,
    architecture: StudentArchitecture,
    model_state: Mapping[str, torch.Tensor],
    frozen_embedding: torch.Tensor,
) -> OrderedDict[str, np.ndarray]:
    """Build the complete unquantized llama.cpp tensor map with strict coverage."""
    expected_shapes = _expected_state_shapes(architecture)
    actual_names = set(model_state)
    expected_names = set(expected_shapes)
    missing = expected_names - actual_names
    unexpected = actual_names - expected_names
    if missing:
        raise ValueError(f"missing checkpoint tensors: {sorted(missing)}")
    if unexpected:
        raise ValueError(f"unexpected checkpoint tensors: {sorted(unexpected)}")

    embedding = _validated_numpy(
        "frozen_embedding",
        frozen_embedding,
        (architecture.vocab_size, architecture.hidden_size),
    )
    source = {
        name: _validated_numpy(name, model_state[name], shape)
        for name, shape in expected_shapes.items()
    }

    tensors: OrderedDict[str, np.ndarray] = OrderedDict()
    tensors["token_embd.weight"] = embedding
    tensors["output_norm.weight"] = source["final_norm.weight"]

    kinds = physical_attention_kinds(architecture)
    for physical_layer, kind in enumerate(kinds):
        if physical_layer < GGUF_DENSE_BLOCKS:
            prefix = f"blocks.{physical_layer}"
            tail = False
        else:
            prefix = f"tail_blocks.{physical_layer - GGUF_DENSE_BLOCKS}"
            tail = True
        target = f"blk.{physical_layer}"
        tensors[f"{target}.attn_norm.weight"] = source[
            f"{prefix}.pre_attention_norm.weight"
        ]
        tensors[f"{target}.attn_q_norm.weight"] = source[f"{prefix}.attention.q_norm"]
        tensors[f"{target}.attn_k_norm.weight"] = source[f"{prefix}.attention.k_norm"]
        tensors[f"{target}.attn_q.weight"] = source[f"{prefix}.attention.q_proj.weight"]
        tensors[f"{target}.attn_k.weight"] = source[f"{prefix}.attention.k_proj.weight"]
        tensors[f"{target}.attn_v.weight"] = source[f"{prefix}.attention.v_proj.weight"]
        tensors[f"{target}.attn_output.weight"] = source[
            f"{prefix}.attention.o_proj.weight"
        ]
        tensors[f"{target}.post_attention_norm.weight"] = source[
            f"{prefix}.post_attention_norm.weight"
        ]
        tensors[f"{target}.ffn_norm.weight"] = source[f"{prefix}.pre_ffn_norm.weight"]
        tensors[f"{target}.ffn_gate.weight"] = source[f"{prefix}.ffn.gate.weight"]
        tensors[f"{target}.ffn_up.weight"] = source[f"{prefix}.ffn.up.weight"]
        tensors[f"{target}.ffn_down.weight"] = source[f"{prefix}.ffn.down.weight"]
        if tail:
            tensors[f"{target}.post_ffw_norm_1.weight"] = source[
                f"{prefix}.shared_post_ffn_norm.weight"
            ]
            tensors[f"{target}.post_ffw_norm.weight"] = source[
                f"{prefix}.combined_post_ffn_norm.weight"
            ]
            tensors[f"{target}.ffn_gate_inp.weight"] = np.zeros(
                (GGUF_DUMMY_EXPERTS, architecture.hidden_size), dtype=np.float32
            )
            tensors[f"{target}.ffn_gate_inp.scale"] = np.ones(
                (architecture.hidden_size,), dtype=np.float32
            )
            tensors[f"{target}.pre_ffw_norm_2.weight"] = np.ones(
                (architecture.hidden_size,), dtype=np.float32
            )
            tensors[f"{target}.post_ffw_norm_2.weight"] = np.ones(
                (architecture.hidden_size,), dtype=np.float32
            )
            tensors[f"{target}.ffn_gate_exps.weight"] = np.zeros(
                (
                    GGUF_DUMMY_EXPERTS,
                    GGUF_DUMMY_EXPERT_INTERMEDIATE_SIZE,
                    architecture.hidden_size,
                ),
                dtype=np.float32,
            )
            tensors[f"{target}.ffn_up_exps.weight"] = np.zeros(
                (
                    GGUF_DUMMY_EXPERTS,
                    GGUF_DUMMY_EXPERT_INTERMEDIATE_SIZE,
                    architecture.hidden_size,
                ),
                dtype=np.float32,
            )
            tensors[f"{target}.ffn_down_exps.weight"] = np.zeros(
                (
                    GGUF_DUMMY_EXPERTS,
                    architecture.hidden_size,
                    GGUF_DUMMY_EXPERT_INTERMEDIATE_SIZE,
                ),
                dtype=np.float32,
            )
        else:
            tensors[f"{target}.post_ffw_norm.weight"] = source[
                f"{prefix}.post_ffn_norm.weight"
            ]
        tensors[f"{target}.layer_output_scale.weight"] = source[
            f"{prefix}.layer_output_scale"
        ].reshape(1)

    full_half = architecture.full_head_dim // 2
    rotated_pairs = int(0.25 * full_half)
    tensors["rope_freqs.weight"] = np.concatenate(
        (
            np.ones(rotated_pairs, dtype=np.float32),
            np.full(full_half - rotated_pairs, 1.0e30, dtype=np.float32),
        )
    )
    return tensors


def _load_local_gguf() -> Any:
    gguf_python = Path(__file__).resolve().parent / "reference" / "llama.cpp" / "gguf-py"
    if not gguf_python.is_dir():
        raise FileNotFoundError(f"checked-in llama.cpp gguf-py is missing: {gguf_python}")
    if str(gguf_python) not in sys.path:
        sys.path.insert(0, str(gguf_python))
    try:
        import gguf
    except ImportError as exc:
        raise RuntimeError(f"failed to import checked-in gguf-py from {gguf_python}") from exc
    return gguf


def _copy_tokenizer_metadata(*, teacher_gguf_path: Path, writer: Any, gguf: Any) -> None:
    teacher = gguf.GGUFReader(teacher_gguf_path)
    tokenizer_fields = {
        key: field
        for key, field in teacher.fields.items()
        if key.startswith("tokenizer.")
    }
    required = {
        "tokenizer.ggml.model",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.scores",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
    }
    missing = required - set(tokenizer_fields)
    if missing:
        raise KeyError(f"teacher GGUF tokenizer metadata is incomplete: {sorted(missing)}")
    for key, field in tokenizer_fields.items():
        value_type = field.types[0]
        sub_type = field.types[-1] if value_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(key, field.contents(), value_type, sub_type=sub_type)


def _add_project01_metadata(*, writer: Any, architecture: StudentArchitecture, gguf: Any) -> None:
    kinds = physical_attention_kinds(architecture)
    writer.add_type("model")
    writer.add_name("Project01 full-width student")
    writer.add_file_type(int(gguf.LlamaFileType.ALL_F32))
    writer.add_context_length(architecture.max_physical_tokens)
    writer.add_embedding_length(architecture.hidden_size)
    writer.add_block_count(GGUF_PHYSICAL_BLOCKS)
    writer.add_feed_forward_length(architecture.intermediate_size)
    writer.add_head_count(architecture.q_heads)
    writer.add_head_count_kv(
        [
            architecture.full_kv_heads if kind == "full" else architecture.local_kv_heads
            for kind in kinds
        ]
    )
    writer.add_key_length(architecture.full_head_dim)
    writer.add_value_length(architecture.full_head_dim)
    writer.add_key_length_swa(architecture.local_head_dim)
    writer.add_value_length_swa(architecture.local_head_dim)
    writer.add_layer_norm_rms_eps(1.0e-6)
    writer.add_shared_kv_layers(0)
    writer.add_sliding_window(architecture.sliding_window)
    writer.add_sliding_window_pattern([kind == "sliding" for kind in kinds])
    writer.add_embedding_length_per_layer_input(0)
    writer.add_expert_count(GGUF_DUMMY_EXPERTS)
    writer.add_expert_used_count(GGUF_DUMMY_EXPERTS_USED)
    writer.add_expert_feed_forward_length(GGUF_DUMMY_EXPERT_INTERMEDIATE_SIZE)
    writer.add_rope_dimension_count(architecture.full_head_dim)
    writer.add_rope_dimension_count_swa(architecture.local_head_dim)
    writer.add_rope_freq_base(1_000_000.0)
    writer.add_rope_freq_base_swa(10_000.0)
    writer.add_final_logit_softcapping(30.0)


def write_project01_gguf(
    *,
    output_path: Path,
    teacher_gguf_path: Path,
    architecture: StudentArchitecture,
    tensors: Mapping[str, np.ndarray],
) -> Path:
    """Write one F32 GGUF atomically, preserving the teacher tokenizer contract."""
    output_path = Path(output_path)
    teacher_gguf_path = Path(teacher_gguf_path)
    temporary = Path(f"{output_path}.tmp")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite GGUF: {output_path}")
    if temporary.exists():
        raise FileExistsError(f"stale GGUF temporary file exists: {temporary}")
    if not teacher_gguf_path.is_file():
        raise FileNotFoundError(f"teacher GGUF is missing: {teacher_gguf_path}")
    if not tensors:
        raise ValueError("Project01 GGUF tensor map is empty")
    for name, array in tensors.items():
        if not isinstance(name, str) or not name:
            raise TypeError("GGUF tensor names must be nonempty strings")
        if not isinstance(array, np.ndarray) or array.dtype != np.float32:
            raise TypeError(f"GGUF tensor {name!r} must be a NumPy FP32 array")
        if not array.flags.c_contiguous:
            raise ValueError(f"GGUF tensor {name!r} must be C-contiguous")
        if not np.isfinite(array).all():
            raise FloatingPointError(f"GGUF tensor {name!r} contains NaN or Inf")

    gguf = _load_local_gguf()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(temporary, "gemma4")
    try:
        _add_project01_metadata(writer=writer, architecture=architecture, gguf=gguf)
        _copy_tokenizer_metadata(
            teacher_gguf_path=teacher_gguf_path,
            writer=writer,
            gguf=gguf,
        )
        for name, array in tensors.items():
            writer.add_tensor(name, array)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=True)
        writer.close()
        os.replace(temporary, output_path)
    except BaseException:
        writer.close()
        if temporary.exists():
            temporary.unlink()
        raise
    return output_path
