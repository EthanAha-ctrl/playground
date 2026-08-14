#!/usr/bin/env python3
"""Exact immutable contract for Ling router distillation."""

from __future__ import annotations

import hashlib
import json
import platform
import re
from dataclasses import dataclass, fields, is_dataclass
from importlib import metadata
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence


CONFIG_PATH = Path(__file__).resolve().parent / "configs/ling_router_distillation.json"


@dataclass(frozen=True)
class TeacherContract:
    path: Path
    revision: str
    layers: int
    tap_layers: Sequence[int]
    tap_semantics: str
    final_target_semantics: str
    final_sentinel: int
    hidden_size: int
    vocab_size: int
    weight_precision: str
    compute_dtype: str


@dataclass(frozen=True)
class StudentContract:
    layers: int
    hidden_size: int
    vocab_size: int
    max_context: int
    dtype: str
    attention_pattern: Sequence[str]
    attention_sources: Sequence[int]
    ffn_sources: Sequence[int]
    router_input_taps: Sequence[int]


@dataclass(frozen=True)
class TokenizerContract:
    path: Path
    revision: str
    eog_token: str
    eog_token_id: int
    enable_thinking: bool
    training_add_generation_prompt: bool
    oob_add_generation_prompt: bool


@dataclass(frozen=True)
class OptimizerContract:
    name: str
    peak_lr: float
    betas: Sequence[float]
    eps: float
    weight_decay: float
    grad_clip: float
    moment_dtype: str


@dataclass(frozen=True)
class ScheduleContract:
    epochs: int
    short_tokens: int
    max_context: int
    valid_tokens_per_step: int
    census_sample_rows: int
    warmup_fraction: float
    final_lr_fraction: float
    checkpoint_interval_tokens: int
    phase2_ratio_denominator: int
    deferred_min_tokens: int
    deferred_max_tokens: int
    complete_last_phase2_trajectory: bool


@dataclass(frozen=True)
class PathContract:
    structured_corpus: Path
    eval_prompts: Path
    output_root: Path


@dataclass(frozen=True)
class RuntimeContract:
    python: str
    torch: str
    torch_cuda: str
    transformers: str
    triton: str
    fla_core: str
    fla_core_wheel: str
    fla_core_url: str
    fla_core_sha256: str
    xformers: str
    xformers_repository: str
    xformers_commit: str
    vllm_commit: str
    flashinfer: str
    safetensors: str
    pyarrow: str
    tensorboard: str
    pytest: str
    vllm_patch: Path
    vllm_patch_preimages: Mapping[str, str]
    allowed_dirty_files: Mapping[str, str]


@dataclass(frozen=True)
class CheckpointContract:
    schema_version: int
    run_identity: str
    rolling_filename: str
    resume_requires_exact_provenance: bool


@dataclass(frozen=True)
class FailurePolicy:
    allow_fallback: bool
    allow_silent_retry: bool
    unsupported_is_fatal: bool


@dataclass(frozen=True)
class LingConfig:
    teacher: TeacherContract
    student: StudentContract
    tokenizer: TokenizerContract
    optimizer: OptimizerContract
    schedule: ScheduleContract
    paths: PathContract
    runtime: RuntimeContract
    checkpoint: CheckpointContract
    policy: FailurePolicy


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(child) for key, child in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(child) for child in value)
    return value


@dataclass(frozen=True)
class Provenance:
    payload: Mapping[str, object]
    digest: str

    def __post_init__(self) -> None:
        if re.fullmatch(r"[0-9a-f]{64}", self.digest) is None:
            raise RuntimeError(f"invalid provenance digest: {self.digest!r}")
        object.__setattr__(self, "payload", _freeze(self.payload))


@dataclass(frozen=True)
class TrainingCursor:
    phase: str
    epoch_index: int
    physical_row: int
    target_shard_index: int
    global_eligible_tokens: int
    phase_eligible_tokens: int
    optimizer_steps: int


@dataclass(frozen=True)
class RunContext:
    config: LingConfig
    run_dir: Path
    provenance: Provenance


@dataclass(frozen=True)
class RuntimeReport:
    python_version: str
    torch_version: str
    torch_cuda_version: str
    cuda_available: bool
    device_name: str | None
    package_versions: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "package_versions", _freeze(self.package_versions))


_CANONICAL_PAYLOAD: dict[str, object] = {
    "teacher": {
        "path": "/mnt/s8t/lm_studio/models/Ling-3.0-tiny-fp8",
        "revision": "94219734724fb6be94c2d5574333b499cf8cb632",
        "layers": 24,
        "tap_layers": list(range(2, 25, 2)),
        "tap_semantics": "post_attention_layernorm_output",
        "final_target_semantics": "t24_complete_block_output_before_final_norm",
        "final_sentinel": 25,
        "hidden_size": 1536,
        "vocab_size": 157184,
        "weight_precision": "fp8_e4m3_block_quantized",
        "compute_dtype": "bfloat16",
    },
    "student": {
        "layers": 12,
        "hidden_size": 1536,
        "vocab_size": 157184,
        "max_context": 131072,
        "dtype": "bfloat16",
        "attention_pattern": ["KDA", "KDA", "KDA", "MLA"] * 3,
        "attention_sources": [2, 3, 6, 8, 10, 11, 14, 16, 18, 19, 22, 24],
        "ffn_sources": list(range(2, 25, 2)),
        "router_input_taps": list(range(2, 25, 2)),
    },
    "tokenizer": {
        "path": "/mnt/s8t/lm_studio/models/Ling-3.0-tiny-fp8",
        "revision": "94219734724fb6be94c2d5574333b499cf8cb632",
        "eog_token": "<|role_end|>",
        "eog_token_id": 156895,
        "enable_thinking": False,
        "training_add_generation_prompt": False,
        "oob_add_generation_prompt": True,
    },
    "optimizer": {
        "name": "AdamW",
        "peak_lr": 3e-4,
        "betas": [0.9, 0.95],
        "eps": 1e-8,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "moment_dtype": "bfloat16",
    },
    "schedule": {
        "epochs": 2,
        "short_tokens": 8192,
        "max_context": 131072,
        "valid_tokens_per_step": 131072,
        "census_sample_rows": 4096,
        "warmup_fraction": 0.02,
        "final_lr_fraction": 0.1,
        "checkpoint_interval_tokens": 10000000,
        "phase2_ratio_denominator": 6,
        "deferred_min_tokens": 8193,
        "deferred_max_tokens": 131072,
        "complete_last_phase2_trajectory": True,
    },
    "paths": {
        "structured_corpus": "/mnt/s8t/dataset-corpus/jingyaogong/minimind_dataset/sft_t2t.jsonl",
        "eval_prompts": "prompts/ling_router_eval_100.jsonl",
        "output_root": "/mnt/s8t/scratch-up-llm/playground/runs/ling-router-distill",
    },
    "runtime": {
        "python": "3.10.16",
        "torch": "2.13.0+cu130",
        "torch_cuda": "13.0",
        "transformers": "5.15.0",
        "triton": "3.7.1",
        "fla_core": "0.5.2",
        "fla_core_wheel": "fla_core-0.5.2-py3-none-any.whl",
        "fla_core_url": "https://github.com/fla-org/flash-linear-attention/releases/download/v0.5.2/fla_core-0.5.2-py3-none-any.whl",
        "fla_core_sha256": "5e830c85bad3d0d34677f98ac7074d08687a3756f0f0499d95ceb96eb6920761",
        "xformers": "0.0.35",
        "xformers_repository": "https://github.com/facebookresearch/xformers.git",
        "xformers_commit": "03b91d7",
        "vllm_commit": "ba1cdcfcf05f581d1f58cc911644fed62317c8c6",
        "flashinfer": "0.6.16.post4",
        "safetensors": "0.8.0",
        "pyarrow": "24.0.0",
        "tensorboard": "2.20.0",
        "pytest": "8.4.2",
        "vllm_patch": "patches/vllm_bailing_moe_v3_taps.patch",
        "vllm_patch_preimages": {
            "vllm/model_executor/models/bailing_moe_v3.py": "da00743087b350e5c9f734df7f957e5d19c3309362587e4868914612d55c4aa9",
            "vllm/distributed/kv_transfer/kv_connector/v1/example_hidden_states_connector.py": "f7addcd445c0e55581d475beba99351f67d1539608ff73d1d5b158db84f160a7",
        },
        "allowed_dirty_files": {
            "requirements/cuda.txt": "b9e6be351509b7a05a0411338f25763a23315d3fef821c9476766b14e386f732",
        },
    },
    "checkpoint": {
        "schema_version": 1,
        "run_identity": "ling-router-distillation-v1",
        "rolling_filename": "rolling.pt",
        "resume_requires_exact_provenance": True,
    },
    "policy": {
        "allow_fallback": False,
        "allow_silent_retry": False,
        "unsupported_is_fatal": True,
    },
}


_LABELS = {
    "teacher.revision": "teacher revision",
    "student.attention_sources": "attention source mapping",
    "student.ffn_sources": "FFN source mapping",
    "student.router_input_taps": "router input tap mapping",
    "schedule.phase2_ratio_denominator": "phase 2 ratio",
    "policy.allow_fallback": "fallback policy",
    "runtime.vllm_patch_preimages": "patch preimage contract",
}


def _label(path: tuple[str, ...]) -> str:
    dotted = ".".join(path)
    for prefix, label in _LABELS.items():
        if dotted == prefix or dotted.startswith(prefix + "."):
            return label
    return dotted or "root"


def _validate_payload(
    actual: object,
    expected: object,
    path: tuple[str, ...] = (),
) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise RuntimeError(f"{_label(path)} drift: expected an object, got {actual!r}")
        unknown = sorted(set(actual) - set(expected))
        missing = sorted(set(expected) - set(actual))
        if unknown:
            raise RuntimeError(f"unknown keys in {_label(path)}: {unknown!r}")
        if missing:
            raise RuntimeError(f"missing keys in {_label(path)}: {missing!r}")
        for key, expected_value in expected.items():
            _validate_payload(actual[key], expected_value, (*path, key))
        return
    if isinstance(expected, list):
        if not isinstance(actual, list):
            raise RuntimeError(f"{_label(path)} drift: expected a list, got {actual!r}")
        if len(actual) != len(expected):
            raise RuntimeError(
                f"{_label(path)} drift: expected {expected!r}, got {actual!r}"
            )
        for index, expected_value in enumerate(expected):
            _validate_payload(actual[index], expected_value, (*path, str(index)))
        return
    _require_exact(actual, expected, _label(path))


def _require_exact(actual: object, expected: object, label: str) -> None:
    if type(actual) is not type(expected) or actual != expected:
        raise RuntimeError(f"{label} drift: expected {expected!r}, got {actual!r}")


def _mapping(payload: Mapping[str, object], key: str) -> dict[str, Any]:
    value = payload[key]
    if not isinstance(value, dict):
        raise RuntimeError(f"{key} drift: expected an object, got {value!r}")
    return value


def load_config(path: Path) -> LingConfig:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"failed to load Ling config {path}: {error}") from error
    if not isinstance(raw, dict):
        raise RuntimeError(f"root drift: expected an object, got {raw!r}")
    _validate_payload(raw, _CANONICAL_PAYLOAD)

    teacher = _mapping(raw, "teacher")
    student = _mapping(raw, "student")
    tokenizer = _mapping(raw, "tokenizer")
    optimizer = _mapping(raw, "optimizer")
    schedule = _mapping(raw, "schedule")
    paths = _mapping(raw, "paths")
    runtime = _mapping(raw, "runtime")
    checkpoint = _mapping(raw, "checkpoint")
    policy = _mapping(raw, "policy")
    return LingConfig(
        teacher=TeacherContract(
            path=Path(teacher["path"]),
            revision=teacher["revision"],
            layers=teacher["layers"],
            tap_layers=tuple(teacher["tap_layers"]),
            tap_semantics=teacher["tap_semantics"],
            final_target_semantics=teacher["final_target_semantics"],
            final_sentinel=teacher["final_sentinel"],
            hidden_size=teacher["hidden_size"],
            vocab_size=teacher["vocab_size"],
            weight_precision=teacher["weight_precision"],
            compute_dtype=teacher["compute_dtype"],
        ),
        student=StudentContract(
            layers=student["layers"],
            hidden_size=student["hidden_size"],
            vocab_size=student["vocab_size"],
            max_context=student["max_context"],
            dtype=student["dtype"],
            attention_pattern=tuple(student["attention_pattern"]),
            attention_sources=tuple(student["attention_sources"]),
            ffn_sources=tuple(student["ffn_sources"]),
            router_input_taps=tuple(student["router_input_taps"]),
        ),
        tokenizer=TokenizerContract(
            path=Path(tokenizer["path"]),
            revision=tokenizer["revision"],
            eog_token=tokenizer["eog_token"],
            eog_token_id=tokenizer["eog_token_id"],
            enable_thinking=tokenizer["enable_thinking"],
            training_add_generation_prompt=tokenizer[
                "training_add_generation_prompt"
            ],
            oob_add_generation_prompt=tokenizer["oob_add_generation_prompt"],
        ),
        optimizer=OptimizerContract(
            name=optimizer["name"],
            peak_lr=optimizer["peak_lr"],
            betas=tuple(optimizer["betas"]),
            eps=optimizer["eps"],
            weight_decay=optimizer["weight_decay"],
            grad_clip=optimizer["grad_clip"],
            moment_dtype=optimizer["moment_dtype"],
        ),
        schedule=ScheduleContract(**schedule),
        paths=PathContract(
            structured_corpus=Path(paths["structured_corpus"]),
            eval_prompts=Path(paths["eval_prompts"]),
            output_root=Path(paths["output_root"]),
        ),
        runtime=RuntimeContract(
            **{
                **runtime,
                "vllm_patch": Path(runtime["vllm_patch"]),
                "vllm_patch_preimages": MappingProxyType(
                    dict(runtime["vllm_patch_preimages"])
                ),
                "allowed_dirty_files": MappingProxyType(
                    dict(runtime["allowed_dirty_files"])
                ),
            }
        ),
        checkpoint=CheckpointContract(**checkpoint),
        policy=FailurePolicy(**policy),
    )


def _jsonable(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(child) for child in value]
    return value


def _canonical_digest(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_provenance(config: LingConfig) -> Provenance:
    config_payload = _jsonable(config)
    if not isinstance(config_payload, dict):
        raise RuntimeError("Ling config did not serialize to an object")
    config_sha256 = _canonical_digest(config_payload)
    payload: dict[str, object] = {
        "config": config_payload,
        "config_sha256": config_sha256,
        "teacher_model_revision": config.teacher.revision,
        "tokenizer_revision": config.tokenizer.revision,
        "vllm_commit": config.runtime.vllm_commit,
    }
    return Provenance(payload=payload, digest=_canonical_digest(payload))


def validate_runtime(config: LingConfig, *, require_cuda: bool) -> RuntimeReport:
    import torch

    python_version = platform.python_version()
    _require_exact(python_version, config.runtime.python, "python version")
    torch_version = str(torch.__version__)
    _require_exact(torch_version, config.runtime.torch, "torch version")
    torch_cuda_version = str(torch.version.cuda)
    _require_exact(torch_cuda_version, config.runtime.torch_cuda, "Torch CUDA version")
    cuda_available = bool(torch.cuda.is_available())
    if require_cuda and not cuda_available:
        raise RuntimeError("CUDA is required by the Ling runtime")

    expected_versions = {
        "transformers": config.runtime.transformers,
        "triton": config.runtime.triton,
        "fla-core": config.runtime.fla_core,
        "xformers": config.runtime.xformers,
        "safetensors": config.runtime.safetensors,
        "pyarrow": config.runtime.pyarrow,
        "tensorboard": config.runtime.tensorboard,
        "pytest": config.runtime.pytest,
        "flashinfer-python": config.runtime.flashinfer,
    }
    actual_versions: dict[str, str] = {}
    for distribution, expected in expected_versions.items():
        try:
            actual = metadata.version(distribution)
        except metadata.PackageNotFoundError as error:
            raise RuntimeError(
                f"required runtime package is missing: {distribution}"
            ) from error
        _require_exact(actual, expected, f"{distribution} version")
        actual_versions[distribution] = actual

    device_name = torch.cuda.get_device_name(0) if cuda_available else None
    return RuntimeReport(
        python_version=python_version,
        torch_version=torch_version,
        torch_cuda_version=torch_cuda_version,
        cuda_available=cuda_available,
        device_name=device_name,
        package_versions=actual_versions,
    )
