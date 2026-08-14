#!/usr/bin/env python3
"""Exact immutable contract for Ling router distillation."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import stat
import subprocess
import sys
from dataclasses import dataclass, fields, is_dataclass
from importlib import metadata
from pathlib import Path, PurePosixPath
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
    cuda_toolkit_version: str
    cuda_toolkit_home: Path
    host_toolchain_root: Path
    host_c_compiler: Path
    host_cxx_compiler: Path
    host_compiler_version: str
    cuda_max_host_compiler_major: int
    host_toolchain_inventory_digest: str
    host_toolchain_file_count: int
    host_toolchain_total_size: int
    host_toolchain_symlink_count: int
    host_toolchain_signing_fingerprint: str
    host_toolchain_rpms: Mapping[str, Mapping[str, str]]
    xformers_cuda_arch_list: str
    transformers: str
    triton: str
    fla_core: str
    fla_core_wheel: str
    fla_core_url: str
    fla_core_sha256: str
    xformers: str
    xformers_repository: str
    xformers_commit: str
    xformers_source_sha256: str
    xformers_submodules: Mapping[str, str]
    vllm_source: Path
    vllm_commit: str
    flashinfer: str
    safetensors: str
    pyarrow: str
    tensorboard: str
    pytest: str
    runtime_receipt: Path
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
        frozen_payload = _freeze(self.payload)
        object.__setattr__(self, "payload", frozen_payload)
        serialized = _jsonable(frozen_payload)
        if not isinstance(serialized, dict):
            raise RuntimeError("provenance payload must be an object")
        expected = _canonical_digest(serialized)
        if self.digest != expected:
            raise RuntimeError(
                f"provenance digest mismatch: expected {expected}, got {self.digest}"
            )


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


@dataclass(frozen=True)
class HostCompilerSnapshot:
    c_compiler: Path
    c_version: str
    cuda_max_supported_major: int
    cxx_compiler: Path
    cxx_version: str
    toolchain_root: Path
    inventory_digest: str
    inventory_file_count: int
    inventory_total_size: int
    inventory_symlink_count: int
    source_rpm_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_rpm_sha256", _freeze(self.source_rpm_sha256))


@dataclass(frozen=True)
class HostToolchainFile:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class HostToolchainSymlink:
    path: str
    target: str


@dataclass(frozen=True)
class HostToolchainInventory:
    files: Sequence[HostToolchainFile]
    symlinks: Sequence[HostToolchainSymlink]
    digest: str
    file_count: int
    total_size: int
    symlink_count: int


@dataclass(frozen=True)
class TeacherArtifactFile:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class TeacherArtifactInventory:
    files: Sequence[TeacherArtifactFile]
    digest: str


@dataclass(frozen=True)
class InstalledDistributionFile:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class InstalledDistributionInventory:
    distribution: str
    roots: Sequence[str]
    files: Sequence[InstalledDistributionFile]
    digest: str


RUNTIME_RECEIPT_SCHEMA_VERSION = 1


_TEACHER_METADATA_FILES = (
    ".gitattributes",
    "README.md",
    "chat_template.jinja",
    "config.json",
    "configuration_bailing_moe_v3.py",
    "conversion_manifest.json",
    "conversion_state.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "modeling_bailing_moe_v3.py",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
_TEACHER_SHARDS = tuple(
    f"model-{index:05d}-of-00032.safetensors" for index in range(32)
)
_TEACHER_FILES = frozenset((*_TEACHER_METADATA_FILES, *_TEACHER_SHARDS))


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
        "cuda_toolkit_version": "13.1",
        "cuda_toolkit_home": "/usr/local/cuda-13.1",
        "host_toolchain_root": "/mnt/s8t/scratch-up-llm/playground/cache/toolchains/gcc15-15.3.1",
        "host_c_compiler": "/mnt/s8t/scratch-up-llm/playground/cache/toolchains/gcc15-15.3.1/usr/bin/gcc-15",
        "host_cxx_compiler": "/mnt/s8t/scratch-up-llm/playground/cache/toolchains/gcc15-15.3.1/usr/bin/g++-15",
        "host_compiler_version": "15.3.1",
        "cuda_max_host_compiler_major": 15,
        "host_toolchain_inventory_digest": "f3af3fa4194d942e7d95ac05517297ff50c0c44015832bc8b7bf9a0f8315cd76",
        "host_toolchain_file_count": 1118,
        "host_toolchain_total_size": 352652585,
        "host_toolchain_symlink_count": 30,
        "host_toolchain_signing_fingerprint": "36f612dcf27f7d1a48a835e4dbfcf71c6d9f90a6",
        "host_toolchain_rpms": {
            "gcc15": {
                "filename": "gcc15-15.3.1-1.fc44.x86_64.rpm",
                "url": "https://kojipkgs.fedoraproject.org/packages/gcc15/15.3.1/1.fc44/x86_64/gcc15-15.3.1-1.fc44.x86_64.rpm",
                "sha256": "cd6c958ff06a3b6c687f7cf28c597891617b7ba40d42cac0e321663be322b360",
            },
            "gcc15-c++": {
                "filename": "gcc15-c++-15.3.1-1.fc44.x86_64.rpm",
                "url": "https://kojipkgs.fedoraproject.org/packages/gcc15/15.3.1/1.fc44/x86_64/gcc15-c++-15.3.1-1.fc44.x86_64.rpm",
                "sha256": "3429e00cd34573dcd1ade65fd8b9d220422cb413a2caa2792a1fc91447c9848d",
            },
        },
        "xformers_cuda_arch_list": "8.9",
        "transformers": "5.15.0",
        "triton": "3.7.1",
        "fla_core": "0.5.1",
        "fla_core_wheel": "fla_core-0.5.1-py3-none-any.whl",
        "fla_core_url": "https://files.pythonhosted.org/packages/ce/78/a55ee7a62515dcb9220770dd99dfe59ac6599da8af84ad1d20f9f407df4d/fla_core-0.5.1-py3-none-any.whl",
        "fla_core_sha256": "02150d34aa1e37f6b8ed9b2feec5d29af93680573e5077ed981238179c11fb06",
        "xformers": "0.0.35",
        "xformers_repository": "https://github.com/facebookresearch/xformers.git",
        "xformers_commit": "03b91d7d9ff295ae68a320e2e733dd6c2ef8f342",
        "xformers_source_sha256": "685e57c23111cfec622f3297f2cba10308496fd513bda46813159309cfc667fb",
        "xformers_submodules": {
            "third_party/composable_kernel_tiled": "50fad035248b154cdfa4505cf5de7465ce146149",
            "third_party/cutlass": "8afb19d9047afc26816a046059afe66763e68aa5",
        },
        "vllm_source": "/mnt/s8t/scratch-up-llm/playground/cache/vllm-ling-v3",
        "vllm_commit": "ba1cdcfcf05f581d1f58cc911644fed62317c8c6",
        "flashinfer": "0.6.16.post4",
        "safetensors": "0.8.0",
        "pyarrow": "24.0.0",
        "tensorboard": "2.20.0",
        "pytest": "8.4.2",
        "runtime_receipt": "ling-runtime.json",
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
                "cuda_toolkit_home": Path(runtime["cuda_toolkit_home"]),
                "host_toolchain_root": Path(runtime["host_toolchain_root"]),
                "host_c_compiler": Path(runtime["host_c_compiler"]),
                "host_cxx_compiler": Path(runtime["host_cxx_compiler"]),
                "host_toolchain_rpms": MappingProxyType(
                    {
                        str(name): MappingProxyType(dict(rpm))
                        for name, rpm in runtime["host_toolchain_rpms"].items()
                    }
                ),
                "vllm_source": Path(runtime["vllm_source"]),
                "runtime_receipt": Path(runtime["runtime_receipt"]),
                "vllm_patch": Path(runtime["vllm_patch"]),
                "vllm_patch_preimages": MappingProxyType(
                    dict(runtime["vllm_patch_preimages"])
                ),
                "xformers_submodules": MappingProxyType(
                    dict(runtime["xformers_submodules"])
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


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise RuntimeError(f"failed to hash teacher artifact {path}: {error}") from error
    return digest.hexdigest()


def _required_file_sha256(path: Path, label: str) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise RuntimeError(f"failed to hash {label} {path}: {error}") from error
    return digest.hexdigest()


def build_host_toolchain_inventory(root: Path) -> HostToolchainInventory:
    if not root.is_absolute():
        raise RuntimeError(f"host toolchain root must be absolute: {root}")
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"host toolchain root is missing or unsafe: {root}")
    resolved_root = root.resolve(strict=True)
    files: list[HostToolchainFile] = []
    symlinks: list[HostToolchainSymlink] = []

    def visit(directory: Path) -> None:
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError as error:
            raise RuntimeError(
                f"failed to enumerate host toolchain directory {directory}: {error}"
            ) from error
        for entry in entries:
            candidate = Path(entry.path)
            relative = candidate.relative_to(root).as_posix()
            try:
                mode = entry.stat(follow_symlinks=False).st_mode
            except OSError as error:
                raise RuntimeError(
                    f"failed to inspect host toolchain entry {candidate}: {error}"
                ) from error
            if stat.S_ISLNK(mode):
                try:
                    target = os.readlink(candidate)
                except OSError as error:
                    raise RuntimeError(
                        f"failed to read host toolchain symlink {candidate}: {error}"
                    ) from error
                if not target or Path(target).is_absolute():
                    raise RuntimeError(
                        f"host toolchain symlink target is unsafe: {relative} -> {target!r}"
                    )
                try:
                    resolved_target = candidate.resolve(strict=True)
                    resolved_target.relative_to(resolved_root)
                except (OSError, RuntimeError, ValueError) as error:
                    raise RuntimeError(
                        f"host toolchain symlink is broken or escaping: "
                        f"{relative} -> {target!r}"
                    ) from error
                symlinks.append(HostToolchainSymlink(path=relative, target=target))
                continue
            if stat.S_ISDIR(mode):
                visit(candidate)
                continue
            if not stat.S_ISREG(mode):
                raise RuntimeError(
                    f"host toolchain contains unsupported file type: {candidate}"
                )
            size = entry.stat(follow_symlinks=False).st_size
            files.append(
                HostToolchainFile(
                    path=relative,
                    size=size,
                    sha256=_required_file_sha256(candidate, "host toolchain file"),
                )
            )

    visit(root)
    files.sort(key=lambda record: record.path)
    symlinks.sort(key=lambda record: record.path)
    if not files:
        raise RuntimeError(f"host toolchain has no regular files: {root}")
    payload = {
        "files": [
            {"path": record.path, "size": record.size, "sha256": record.sha256}
            for record in files
        ],
        "symlinks": [
            {"path": record.path, "target": record.target} for record in symlinks
        ],
    }
    return HostToolchainInventory(
        files=tuple(files),
        symlinks=tuple(symlinks),
        digest=_canonical_digest(payload),
        file_count=len(files),
        total_size=sum(record.size for record in files),
        symlink_count=len(symlinks),
    )


def build_installed_distribution_inventory(
    distribution: str,
    *,
    roots: Mapping[str, Path] | None = None,
) -> InstalledDistributionInventory:
    if roots is None:
        roots = _installed_distribution_roots(distribution)
    if not roots:
        raise RuntimeError(f"{distribution} installed distribution has no package roots")
    records: list[InstalledDistributionFile] = []
    for logical_root, root in sorted(roots.items()):
        pure_root = PurePosixPath(logical_root)
        if (
            pure_root.is_absolute()
            or ".." in pure_root.parts
            or not pure_root.parts
            or str(pure_root) != logical_root
        ):
            raise RuntimeError(
                f"unsafe {distribution} installed package root: {logical_root!r}"
            )
        if root.is_symlink() or not root.exists():
            raise RuntimeError(
                f"{distribution} installed package root is missing or unsafe: {root}"
            )
        candidates = (root,) if root.is_file() else tuple(root.rglob("*"))
        for candidate in candidates:
            relative_parts = (
                () if candidate == root and root.is_file() else candidate.relative_to(root).parts
            )
            if "__pycache__" in relative_parts or candidate.suffix in {".pyc", ".pyo"}:
                continue
            if candidate.is_symlink():
                raise RuntimeError(
                    f"{distribution} installed distribution contains a symlink: {candidate}"
                )
            if candidate.is_dir():
                continue
            if not candidate.is_file():
                raise RuntimeError(
                    f"{distribution} installed distribution contains a non-file: {candidate}"
                )
            relative = PurePosixPath(logical_root, *relative_parts).as_posix()
            records.append(
                InstalledDistributionFile(
                    path=relative,
                    size=candidate.stat().st_size,
                    sha256=_required_file_sha256(
                        candidate,
                        f"{distribution} installed file",
                    ),
                )
            )
    records.sort(key=lambda record: record.path)
    if not records:
        raise RuntimeError(f"{distribution} installed distribution has no files")
    inventory_payload = {
        "distribution": distribution,
        "roots": sorted(roots),
        "files": [
            {"path": record.path, "size": record.size, "sha256": record.sha256}
            for record in records
        ],
    }
    return InstalledDistributionInventory(
        distribution=distribution,
        roots=tuple(sorted(roots)),
        files=tuple(records),
        digest=_canonical_digest(inventory_payload),
    )


def _installed_distribution_roots(distribution: str) -> Mapping[str, Path]:
    try:
        installed = metadata.distribution(distribution)
    except metadata.PackageNotFoundError as error:
        raise RuntimeError(
            f"required runtime package is missing: {distribution}"
        ) from error
    if installed.files is None:
        raise RuntimeError(
            f"{distribution} installed distribution has no file manifest"
        )
    top_levels: set[str] = set()
    for entry in installed.files:
        parts = PurePosixPath(str(entry)).parts
        if not parts or parts[0] in {"..", "."}:
            continue
        top_level = parts[0]
        if top_level.endswith((".dist-info", ".data", ".egg-info")):
            continue
        top_levels.add(top_level)
    roots = {
        top_level: Path(installed.locate_file(top_level))
        for top_level in sorted(top_levels)
    }
    if not roots:
        raise RuntimeError(
            f"{distribution} installed distribution has no importable package roots"
        )
    return MappingProxyType(roots)


def build_teacher_artifact_inventory(path: Path) -> TeacherArtifactInventory:
    if not path.is_dir() or path.is_symlink():
        raise RuntimeError(f"teacher artifact directory is missing or unsafe: {path}")
    try:
        entries = tuple(path.iterdir())
    except OSError as error:
        raise RuntimeError(f"failed to enumerate teacher artifacts at {path}: {error}") from error
    actual_names = {entry.name for entry in entries}
    cache_entry = next((entry for entry in entries if entry.name == ".cache"), None)
    if cache_entry is not None and (
        cache_entry.is_symlink() or not cache_entry.is_dir()
    ):
        raise RuntimeError(
            f"teacher artifact cache is not a safe directory: {cache_entry}"
        )
    missing = sorted(_TEACHER_FILES - actual_names)
    unexpected = sorted(actual_names - _TEACHER_FILES - {".cache"})
    if missing or unexpected:
        raise RuntimeError(
            "teacher artifact file-set drift: "
            f"missing={missing!r}, unexpected={unexpected!r}"
        )
    for entry in entries:
        if entry.name == ".cache":
            continue
        if entry.is_symlink() or not entry.is_file():
            raise RuntimeError(f"teacher artifact is not a regular file: {entry}")

    index_path = path / "model.safetensors.index.json"
    try:
        index_payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"teacher safetensors index is malformed: {error}") from error
    if not isinstance(index_payload, dict) or set(index_payload) != {
        "metadata",
        "weight_map",
    }:
        raise RuntimeError("teacher safetensors index schema drift")
    weight_map = index_payload.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise RuntimeError("teacher safetensors index weight_map is missing")
    if any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in weight_map.items()
    ):
        raise RuntimeError("teacher safetensors index weight_map is malformed")
    indexed_shards = set(weight_map.values())
    if indexed_shards != set(_TEACHER_SHARDS):
        raise RuntimeError(
            "teacher shard set drift: "
            f"expected={list(_TEACHER_SHARDS)!r}, got={sorted(indexed_shards)!r}"
        )

    records = tuple(
        TeacherArtifactFile(
            path=name,
            size=(path / name).stat().st_size,
            sha256=_file_sha256(path / name),
        )
        for name in sorted(_TEACHER_FILES)
    )
    inventory_payload = {
        "files": [
            {"path": record.path, "size": record.size, "sha256": record.sha256}
            for record in records
        ]
    }
    return TeacherArtifactInventory(
        files=records,
        digest=_canonical_digest(inventory_payload),
    )


def build_provenance(config: LingConfig) -> Provenance:
    config_payload = _jsonable(config)
    if not isinstance(config_payload, dict):
        raise RuntimeError("Ling config did not serialize to an object")
    config_sha256 = _canonical_digest(config_payload)
    teacher_artifacts = build_teacher_artifact_inventory(config.teacher.path)
    payload: dict[str, object] = {
        "config": config_payload,
        "config_sha256": config_sha256,
        "teacher_model_revision": config.teacher.revision,
        "teacher_artifacts": _jsonable(teacher_artifacts),
        "tokenizer_revision": config.tokenizer.revision,
        "vllm_commit": config.runtime.vllm_commit,
        "host_compiler_snapshot": _jsonable(
            expected_host_compiler_snapshot(config)
        ),
    }
    return Provenance(payload=payload, digest=_canonical_digest(payload))


def expected_host_compiler_snapshot(config: LingConfig) -> HostCompilerSnapshot:
    source_rpm_sha256 = {
        rpm["filename"]: rpm["sha256"]
        for rpm in config.runtime.host_toolchain_rpms.values()
    }
    return HostCompilerSnapshot(
        c_compiler=config.runtime.host_c_compiler,
        c_version=config.runtime.host_compiler_version,
        cuda_max_supported_major=config.runtime.cuda_max_host_compiler_major,
        cxx_compiler=config.runtime.host_cxx_compiler,
        cxx_version=config.runtime.host_compiler_version,
        toolchain_root=config.runtime.host_toolchain_root,
        inventory_digest=config.runtime.host_toolchain_inventory_digest,
        inventory_file_count=config.runtime.host_toolchain_file_count,
        inventory_total_size=config.runtime.host_toolchain_total_size,
        inventory_symlink_count=config.runtime.host_toolchain_symlink_count,
        source_rpm_sha256=source_rpm_sha256,
    )


def _host_compiler_version(path: Path, label: str) -> str:
    if not path.is_absolute():
        raise RuntimeError(f"pinned {label} host compiler path must be absolute: {path}")
    if path.is_symlink() or not path.is_file() or not os.access(path, os.X_OK):
        raise RuntimeError(
            f"pinned {label} host compiler is not a regular non-symlink executable: "
            f"{path}"
        )
    try:
        result = subprocess.run(
            [str(path), "-dumpfullversion", "-dumpversion"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"failed to execute pinned {label} host compiler: {path}"
        ) from error
    version = result.stdout.strip()
    if re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version) is None:
        raise RuntimeError(
            f"pinned {label} host compiler version output is malformed: "
            f"{result.stdout!r}"
        )
    return version


def validate_host_compiler(config: LingConfig) -> HostCompilerSnapshot:
    expected = expected_host_compiler_snapshot(config)
    if not expected.toolchain_root.is_absolute():
        raise RuntimeError(
            f"pinned host toolchain root must be absolute: {expected.toolchain_root}"
        )
    if expected.c_compiler != expected.toolchain_root / "usr/bin/gcc-15" or (
        expected.cxx_compiler != expected.toolchain_root / "usr/bin/g++-15"
    ):
        raise RuntimeError(
            "host compiler paths must be the pinned files beneath the toolchain root"
        )
    inventory = build_host_toolchain_inventory(expected.toolchain_root)
    actual_inventory_summary = (
        inventory.digest,
        inventory.file_count,
        inventory.total_size,
        inventory.symlink_count,
    )
    expected_inventory_summary = (
        expected.inventory_digest,
        expected.inventory_file_count,
        expected.inventory_total_size,
        expected.inventory_symlink_count,
    )
    if actual_inventory_summary != expected_inventory_summary:
        raise RuntimeError(
            "host toolchain inventory drift: "
            f"expected {expected_inventory_summary!r}, got {actual_inventory_summary!r}"
        )
    actual_source_hashes: dict[str, str] = {}
    sources = expected.toolchain_root / "sources"
    for filename, expected_sha256 in sorted(expected.source_rpm_sha256.items()):
        pure = PurePosixPath(filename)
        if pure.is_absolute() or len(pure.parts) != 1 or pure.name != filename:
            raise RuntimeError(f"unsafe host toolchain source RPM filename: {filename!r}")
        source = sources / filename
        if source.is_symlink() or not source.is_file():
            raise RuntimeError(f"host toolchain source RPM is missing or unsafe: {source}")
        actual_sha256 = _required_file_sha256(source, "host toolchain source RPM")
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                "host toolchain source RPM hash drift: "
                f"expected {expected_sha256}, got {actual_sha256} for {filename}"
            )
        actual_source_hashes[filename] = actual_sha256
    if type(expected.cuda_max_supported_major) is not int or (
        expected.cuda_max_supported_major < 1
    ):
        raise RuntimeError(
            "CUDA-supported maximum host compiler major is malformed: "
            f"{expected.cuda_max_supported_major!r}"
        )
    if re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", expected.c_version) is None:
        raise RuntimeError(
            f"configured host compiler version is malformed: {expected.c_version!r}"
        )
    c_version = _host_compiler_version(expected.c_compiler, "C")
    cxx_version = _host_compiler_version(expected.cxx_compiler, "C++")
    if c_version != expected.c_version or cxx_version != expected.cxx_version:
        raise RuntimeError(
            "host compiler version drift: "
            f"expected C/C++ {expected.c_version}, got C {c_version}, "
            f"C++ {cxx_version}"
        )
    actual_major = int(c_version.split(".", 1)[0])
    if actual_major > expected.cuda_max_supported_major:
        raise RuntimeError(
            "host compiler exceeds CUDA-supported maximum major: "
            f"compiler {actual_major}, maximum {expected.cuda_max_supported_major}"
        )
    return HostCompilerSnapshot(
        c_compiler=expected.c_compiler,
        c_version=c_version,
        cuda_max_supported_major=expected.cuda_max_supported_major,
        cxx_compiler=expected.cxx_compiler,
        cxx_version=cxx_version,
        toolchain_root=expected.toolchain_root,
        inventory_digest=inventory.digest,
        inventory_file_count=inventory.file_count,
        inventory_total_size=inventory.total_size,
        inventory_symlink_count=inventory.symlink_count,
        source_rpm_sha256=actual_source_hashes,
    )


def _expected_xformers_abi(config: LingConfig) -> dict[str, object]:
    cuda_match = re.fullmatch(
        r"([0-9]+)\.([0-9]+)",
        config.runtime.cuda_toolkit_version,
    )
    if cuda_match is None:
        raise RuntimeError(
            "invalid configured CUDA toolkit version: "
            f"{config.runtime.cuda_toolkit_version!r}"
        )
    cuda_build = int(cuda_match.group(1)) * 100 + int(cuda_match.group(2))
    return {
        "xformers_version": config.runtime.xformers,
        "runtime_torch": config.runtime.torch,
        "runtime_cuda": config.runtime.torch_cuda,
        "runtime_python": config.runtime.python,
        "build_torch": config.runtime.torch,
        "build_cuda": cuda_build,
        "build_python": config.runtime.python,
        "extension_loaded": True,
    }


def validate_xformers_snapshot(
    snapshot: Mapping[str, object],
    config: LingConfig,
) -> None:
    expected = _expected_xformers_abi(config)
    _require_runtime_receipt_exact(
        dict(snapshot),
        expected,
        "xFormers ABI",
    )


def _expected_runtime_snapshot(config: LingConfig) -> dict[str, object]:
    return {
        "python": config.runtime.python,
        "torch": config.runtime.torch,
        "torch_cuda": config.runtime.torch_cuda,
        "cuda_available": True,
        "packages": {
            "transformers": config.runtime.transformers,
            "triton": config.runtime.triton,
            "fla-core": config.runtime.fla_core,
            "xformers": config.runtime.xformers,
            "safetensors": config.runtime.safetensors,
            "pyarrow": config.runtime.pyarrow,
            "tensorboard": config.runtime.tensorboard,
            "pytest": config.runtime.pytest,
            "flashinfer-python": config.runtime.flashinfer,
        },
    }


def _runtime_contract_path(path: Path) -> Path:
    return path if path.is_absolute() else Path(__file__).resolve().parent / path


def _git_text(repository: Path, *arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"vLLM repository command failed: git {' '.join(arguments)}"
        ) from error
    return result.stdout.rstrip("\r\n")


def _repository_dirty_paths(repository: Path) -> set[str]:
    output = _git_text(
        repository,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
    )
    if not output:
        return set()
    tokens = output.split("\0")
    dirty: set[str] = set()
    index = 0
    while index < len(tokens):
        entry = tokens[index]
        index += 1
        if not entry:
            continue
        if len(entry) < 4 or entry[2] != " ":
            raise RuntimeError(f"unexpected vLLM git status record: {entry!r}")
        status = entry[:2]
        relative = entry[3:]
        if "R" in status or "C" in status:
            raise RuntimeError(
                f"renamed/copied dirty vLLM path is unsupported: {relative}"
            )
        dirty.add(relative)
    return dirty


def _safe_runtime_repository_path(repository: Path, relative: str) -> Path:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise RuntimeError(f"unsafe vLLM repository-relative path: {relative!r}")
    path = repository.joinpath(*pure.parts)
    if path.is_symlink():
        raise RuntimeError(f"required vLLM file may not be a symlink: {relative}")
    return path


def _require_receipt_keys(
    payload: Mapping[str, object],
    expected: set[str],
    label: str,
) -> None:
    actual = set(payload)
    if actual != expected:
        raise RuntimeError(
            f"runtime receipt {label} schema drift: "
            f"missing={sorted(expected - actual)!r}, unknown={sorted(actual - expected)!r}"
        )


def _require_runtime_receipt_exact(
    actual: object,
    expected: object,
    label: str,
) -> None:
    if type(actual) is not type(expected):
        raise RuntimeError(
            f"{label} type drift: expected {type(expected).__name__}, "
            f"got {type(actual).__name__}"
        )
    if isinstance(expected, dict):
        actual_mapping = actual
        if not isinstance(actual_mapping, dict):
            raise AssertionError("type-exact dict narrowing failed")
        if set(actual_mapping) != set(expected):
            raise RuntimeError(
                f"{label} schema drift: expected {sorted(expected)!r}, "
                f"got {sorted(actual_mapping)!r}"
            )
        for key, expected_value in expected.items():
            _require_runtime_receipt_exact(
                actual_mapping[key],
                expected_value,
                f"{label}.{key}",
            )
        return
    if isinstance(expected, list):
        actual_sequence = actual
        if not isinstance(actual_sequence, list):
            raise AssertionError("type-exact list narrowing failed")
        if len(actual_sequence) != len(expected):
            raise RuntimeError(
                f"{label} length drift: expected {len(expected)}, "
                f"got {len(actual_sequence)}"
            )
        for index, expected_value in enumerate(expected):
            _require_runtime_receipt_exact(
                actual_sequence[index],
                expected_value,
                f"{label}[{index}]",
            )
        return
    if actual != expected:
        raise RuntimeError(
            f"{label} drift: expected {expected!r}, got {actual!r}"
        )


def _validate_runtime_receipt_payload(
    payload: Mapping[str, object],
    config: LingConfig,
    *,
    provenance: Provenance,
    xformers_snapshot: Mapping[str, object],
    installed_inventories: Mapping[str, InstalledDistributionInventory],
) -> None:
    _require_receipt_keys(
        payload,
        {
            "provenance_digest",
            "fla_core",
            "xformers",
            "xformers_abi",
            "host_compiler",
            "vllm_patch",
            "runtime",
        },
        "payload",
    )
    if type(payload["provenance_digest"]) is not str or payload[
        "provenance_digest"
    ] != provenance.digest:
        raise RuntimeError(
            "runtime receipt provenance digest drift: "
            f"expected {provenance.digest}, got {payload['provenance_digest']!r}"
        )
    if set(installed_inventories) != {"fla-core", "xformers"}:
        raise RuntimeError(
            "runtime receipt current installed inventory schema drift: "
            f"got {sorted(installed_inventories)!r}"
        )
    expected_fla = {
        "wheel": config.runtime.fla_core_wheel,
        "sha256": config.runtime.fla_core_sha256,
        "installed_files": _jsonable(installed_inventories["fla-core"]),
    }
    _require_runtime_receipt_exact(
        payload["fla_core"],
        expected_fla,
        "FLA runtime receipt or installed file inventory",
    )
    expected_xformers = {
        "commit": config.runtime.xformers_commit,
        "source_sha256": config.runtime.xformers_source_sha256,
        "submodules": dict(config.runtime.xformers_submodules),
        "installed_files": _jsonable(installed_inventories["xformers"]),
    }
    _require_runtime_receipt_exact(
        payload["xformers"],
        expected_xformers,
        "xFormers runtime receipt or installed file inventory",
    )
    receipt_abi = payload["xformers_abi"]
    if not isinstance(receipt_abi, dict):
        raise RuntimeError("runtime receipt xFormers ABI snapshot is not an object")
    validate_xformers_snapshot(receipt_abi, config)
    validate_xformers_snapshot(xformers_snapshot, config)
    _require_runtime_receipt_exact(
        receipt_abi,
        dict(xformers_snapshot),
        "xFormers current ABI versus atomic runtime receipt",
    )
    _require_runtime_receipt_exact(
        payload["host_compiler"],
        _jsonable(expected_host_compiler_snapshot(config)),
        "host compiler runtime receipt",
    )

    vllm_patch = payload["vllm_patch"]
    if not isinstance(vllm_patch, dict):
        raise RuntimeError("runtime receipt vLLM patch section is not an object")
    _require_receipt_keys(
        vllm_patch,
        {
            "repository_head",
            "patch_sha256",
            "preimage_sha256",
            "postimage_sha256",
            "allowed_dirty_sha256",
        },
        "vLLM patch",
    )
    _require_runtime_receipt_exact(
        vllm_patch["repository_head"],
        config.runtime.vllm_commit,
        "vLLM runtime receipt HEAD",
    )
    _require_runtime_receipt_exact(
        vllm_patch["preimage_sha256"],
        dict(config.runtime.vllm_patch_preimages),
        "vLLM runtime receipt preimages",
    )
    _require_runtime_receipt_exact(
        vllm_patch["allowed_dirty_sha256"],
        dict(config.runtime.allowed_dirty_files),
        "vLLM runtime receipt allowed-dirty files",
    )
    postimages = vllm_patch["postimage_sha256"]
    if not isinstance(postimages, dict) or set(postimages) != set(
        config.runtime.vllm_patch_preimages
    ):
        raise RuntimeError("vLLM runtime receipt postimage schema drift")
    for relative, sha256 in postimages.items():
        if not isinstance(relative, str) or not isinstance(sha256, str) or re.fullmatch(
            r"[0-9a-f]{64}", sha256
        ) is None:
            raise RuntimeError("vLLM runtime receipt postimage digest is malformed")
    patch_sha256 = vllm_patch["patch_sha256"]
    if not isinstance(patch_sha256, str) or re.fullmatch(
        r"[0-9a-f]{64}", patch_sha256
    ) is None:
        raise RuntimeError("vLLM runtime receipt patch digest is malformed")

    runtime = payload["runtime"]
    _require_runtime_receipt_exact(
        runtime,
        _expected_runtime_snapshot(config),
        "runtime receipt installed package snapshot",
    )


def _validate_current_vllm_state(
    config: LingConfig,
    vllm_patch_receipt: Mapping[str, object],
) -> None:
    repository = config.runtime.vllm_source
    if not repository.is_dir() or repository.is_symlink():
        raise RuntimeError(f"vLLM source directory is missing or unsafe: {repository}")
    head = _git_text(repository, "rev-parse", "HEAD")
    if head != config.runtime.vllm_commit:
        raise RuntimeError(
            f"vLLM current HEAD drift: expected {config.runtime.vllm_commit}, got {head}"
        )
    patch = _runtime_contract_path(config.runtime.vllm_patch)
    patch_sha256 = _required_file_sha256(patch, "vLLM patch")
    if patch_sha256 != vllm_patch_receipt["patch_sha256"]:
        raise RuntimeError(
            "vLLM current patch SHA256 drift: "
            f"expected {vllm_patch_receipt['patch_sha256']}, got {patch_sha256}"
        )
    postimages = vllm_patch_receipt["postimage_sha256"]
    if not isinstance(postimages, dict):
        raise RuntimeError("vLLM runtime receipt postimages are malformed")
    expected_dirty = set(config.runtime.allowed_dirty_files) | set(postimages)
    actual_dirty = _repository_dirty_paths(repository)
    if actual_dirty != expected_dirty:
        raise RuntimeError(
            "vLLM current dirty path drift: "
            f"expected {sorted(expected_dirty)!r}, got {sorted(actual_dirty)!r}"
        )
    for relative, expected_sha256 in config.runtime.allowed_dirty_files.items():
        path = _safe_runtime_repository_path(repository, relative)
        actual_sha256 = _required_file_sha256(path, "allowed dirty vLLM file")
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"vLLM current allowed-dirty file hash drift for {relative}"
            )
    for relative, expected_sha256 in postimages.items():
        path = _safe_runtime_repository_path(repository, relative)
        actual_sha256 = _required_file_sha256(path, "patched vLLM postimage")
        if actual_sha256 != expected_sha256:
            raise RuntimeError(f"vLLM current postimage hash drift for {relative}")


def build_runtime_receipt(
    config: LingConfig,
    provenance: Provenance,
    *,
    fla_core: Mapping[str, object],
    xformers: Mapping[str, object],
    xformers_abi: Mapping[str, object],
    host_compiler: Mapping[str, object] | HostCompilerSnapshot,
    vllm_patch: Mapping[str, object],
    runtime: Mapping[str, object],
) -> dict[str, object]:
    fla_inventory = fla_core.get("installed_files")
    xformers_inventory = xformers.get("installed_files")
    if not isinstance(fla_inventory, InstalledDistributionInventory):
        raise RuntimeError("FLA installed file inventory is missing")
    if not isinstance(xformers_inventory, InstalledDistributionInventory):
        raise RuntimeError("xFormers installed file inventory is missing")
    payload = {
        "provenance_digest": provenance.digest,
        "fla_core": _jsonable(fla_core),
        "xformers": _jsonable(xformers),
        "xformers_abi": _jsonable(xformers_abi),
        "host_compiler": _jsonable(host_compiler),
        "vllm_patch": _jsonable(vllm_patch),
        "runtime": _jsonable(runtime),
    }
    if not isinstance(payload["fla_core"], dict) or not isinstance(
        payload["xformers"], dict
    ):
        raise RuntimeError("runtime receipt distributions did not serialize")
    current_inventories = {
        "fla-core": fla_inventory,
        "xformers": xformers_inventory,
    }
    _validate_runtime_receipt_payload(
        payload,
        config,
        provenance=provenance,
        xformers_snapshot=xformers_abi,
        installed_inventories=current_inventories,
    )
    vllm_payload = payload["vllm_patch"]
    if not isinstance(vllm_payload, dict):
        raise RuntimeError("runtime receipt vLLM patch did not serialize")
    _validate_current_vllm_state(config, vllm_payload)
    envelope_body = {
        "schema_version": RUNTIME_RECEIPT_SCHEMA_VERSION,
        "payload": payload,
    }
    return {**envelope_body, "digest": _canonical_digest(envelope_body)}


def validate_runtime_receipt(
    config: LingConfig,
    receipt_path: Path,
    *,
    provenance: Provenance,
    xformers_snapshot: Mapping[str, object],
    installed_inventories: Mapping[str, InstalledDistributionInventory],
) -> None:
    try:
        envelope = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"required atomic runtime receipt is missing or malformed: {receipt_path}"
        ) from error
    if not isinstance(envelope, dict):
        raise RuntimeError("runtime receipt root is not an object")
    _require_receipt_keys(
        envelope,
        {"schema_version", "payload", "digest"},
        "envelope",
    )
    if type(envelope["schema_version"]) is not int or envelope[
        "schema_version"
    ] != RUNTIME_RECEIPT_SCHEMA_VERSION:
        raise RuntimeError(
            f"runtime receipt schema version drift: {envelope['schema_version']!r}"
        )
    payload = envelope["payload"]
    digest = envelope["digest"]
    if not isinstance(payload, dict) or not isinstance(digest, str):
        raise RuntimeError("runtime receipt payload or digest is malformed")
    expected_digest = _canonical_digest(
        {
            "schema_version": envelope["schema_version"],
            "payload": payload,
        }
    )
    if digest != expected_digest:
        raise RuntimeError(
            f"runtime receipt digest mismatch: expected {expected_digest}, got {digest!r}"
        )
    _validate_runtime_receipt_payload(
        payload,
        config,
        provenance=provenance,
        xformers_snapshot=xformers_snapshot,
        installed_inventories=installed_inventories,
    )
    vllm_patch = payload["vllm_patch"]
    if not isinstance(vllm_patch, dict):
        raise RuntimeError("runtime receipt vLLM patch section is malformed")
    _validate_current_vllm_state(config, vllm_patch)


def _current_xformers_snapshot() -> dict[str, object]:
    import torch

    try:
        from xformers import _cpp_lib
    except (ImportError, OSError) as error:
        raise RuntimeError("xFormers extension metadata could not be loaded") from error
    build = _cpp_lib._build_metadata
    return {
        "xformers_version": metadata.version("xformers"),
        "runtime_torch": str(torch.__version__),
        "runtime_cuda": str(torch.version.cuda),
        "runtime_python": platform.python_version(),
        "build_torch": build.torch_version if build is not None else None,
        "build_cuda": build.cuda_version if build is not None else None,
        "build_python": build.python_version if build is not None else None,
        "extension_loaded": build is not None,
    }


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

    if require_cuda:
        receipt_path = (
            config.runtime.runtime_receipt
            if config.runtime.runtime_receipt.is_absolute()
            else Path(sys.prefix) / config.runtime.runtime_receipt
        )
        if not receipt_path.is_file():
            raise RuntimeError(
                f"required atomic runtime receipt is missing: {receipt_path}"
            )
        validate_host_compiler(config)
        provenance = build_provenance(config)
        xformers_snapshot = _current_xformers_snapshot()
        installed_inventories = {
            "fla-core": build_installed_distribution_inventory("fla-core"),
            "xformers": build_installed_distribution_inventory("xformers"),
        }
        validate_runtime_receipt(
            config,
            receipt_path,
            provenance=provenance,
            xformers_snapshot=xformers_snapshot,
            installed_inventories=installed_inventories,
        )

    device_name = torch.cuda.get_device_name(0) if cuda_available else None
    return RuntimeReport(
        python_version=python_version,
        torch_version=torch_version,
        torch_cuda_version=torch_cuda_version,
        cuda_available=cuda_available,
        device_name=device_name,
        package_versions=actual_versions,
    )
