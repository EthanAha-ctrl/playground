#!/usr/bin/env python3
"""Exact immutable contract for Ling router distillation."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import platform
import re
import stat
import subprocess
import sys
import weakref
from dataclasses import dataclass, fields, is_dataclass
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence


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
    cuda_nvcc_version: str
    cuda_toolchain_root: Path
    cuda_toolkit_home: Path
    cuda_toolchain_inventory_digest: str
    cuda_toolchain_file_count: int
    cuda_toolchain_total_size: int
    cuda_toolchain_symlink_count: int
    cuda_toolchain_signing_key: Mapping[str, str]
    cuda_toolchain_rpms: Mapping[str, Mapping[str, str]]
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
    torch_attention_meta_patch: Path
    torch_attention_meta_patch_sha256: str
    torch_attention_meta_relative_path: str
    torch_attention_meta_preimage_sha256: str
    torch_attention_meta_postimage_sha256: str
    static_kda_source: Path
    static_kda_source_digest: str
    static_attention_backend: Mapping[str, object]
    vllm_source: Path
    vllm_commit: str
    flashinfer: str
    apache_tvm_ffi: str
    tilelang: str
    nvidia_cutlass_dsl: str
    nvidia_cutlass_dsl_libs_base: str
    nvidia_cutlass_dsl_libs_core: str
    nvidia_cutlass_dsl_libs_cu12: str
    nvidia_cutlass_dsl_libs_cu13: str
    protobuf: str
    packaging: str
    pillow: str
    fsspec: str
    safetensors: str
    pyarrow: str
    tensorboard: str
    pytest: str
    runtime_receipt: Path
    vllm_patch: Path
    vllm_patch_preimages: Mapping[str, str]
    allowed_dirty_files: Mapping[str, str]


_HARDWARE_PEAK_SEAL = object()


@dataclass(frozen=True, init=False)
class HardwarePeak:
    device_uuid: str
    gpu_name: str
    precision: str
    dense_peak_flop_s: int
    source_url: str
    source_sha256: str
    verified: bool
    peak_basis: str
    unit: str
    verification_note: str
    _config_sha256: str
    _peak_sha256: str
    _seal: object


_TRUSTED_HARDWARE_PEAKS: dict[int, weakref.ReferenceType[HardwarePeak]] = {}


def _register_hardware_peak(peak: HardwarePeak) -> None:
    identifier = id(peak)

    def remove(reference: weakref.ReferenceType[HardwarePeak]) -> None:
        if _TRUSTED_HARDWARE_PEAKS.get(identifier) is reference:
            _TRUSTED_HARDWARE_PEAKS.pop(identifier, None)

    _TRUSTED_HARDWARE_PEAKS[identifier] = weakref.ref(peak, remove)


@dataclass(frozen=True)
class ObservabilityContract:
    schema_version: int
    hardware_peaks: Mapping[str, Mapping[str, HardwarePeak]]

    def hardware_peak(
        self,
        device_uuid: str,
        precision: str,
    ) -> HardwarePeak:
        if not isinstance(device_uuid, str) or not device_uuid:
            raise RuntimeError(
                f"hardware peak device UUID must be nonempty, got {device_uuid!r}"
            )
        device_peaks = self.hardware_peaks.get(device_uuid)
        if device_peaks is None:
            raise RuntimeError(
                f"hardware peak has no exact device UUID entry: {device_uuid!r}"
            )
        if not isinstance(precision, str) or not precision:
            raise RuntimeError(
                f"hardware peak precision must be nonempty, got {precision!r}"
            )
        peak = device_peaks.get(precision)
        if peak is None:
            raise RuntimeError(
                "hardware peak has no exact precision entry: "
                f"device_uuid={device_uuid!r}, precision={precision!r}"
            )
        if peak.device_uuid != device_uuid or peak.precision != precision:
            raise RuntimeError(
                "hardware peak nested key drift: "
                f"device_uuid={device_uuid!r}, precision={precision!r}, "
                f"peak={peak!r}"
            )
        _require_config_bound_hardware_peak(peak)
        return peak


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
    observability: ObservabilityContract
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
class CudaToolkitSnapshot:
    toolchain_root: Path
    cuda_toolkit_home: Path
    nvcc_path: Path
    release: str
    version: str
    inventory_digest: str
    inventory_file_count: int
    inventory_total_size: int
    inventory_symlink_count: int
    signing_key_sha256: str
    signing_fingerprint: str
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


LEGACY_RUNTIME_RECEIPT_SCHEMA_VERSION = 1
STATIC_ATTENTION_RUNTIME_RECEIPT_SCHEMA_VERSION = 2
RUNTIME_RECEIPT_SCHEMA_VERSION = 3
SETUPTOOLS_VERSION = "80.9.0"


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


_CUDA_REPOSITORY_BASE = (
    "https://developer.download.nvidia.com/compute/cuda/repos/fedora44/x86_64/"
)
_CUDA_RPM_SPECS = (
    ("cccl-13-3", "cccl-13-3-13.3.3.4.1-1.x86_64.rpm", "0df9394fb732843df3591da2ff5dd63f2a55ebc2894166d01d6be06c5ccfb362"),
    ("cuda-compiler-13-3", "cuda-compiler-13-3-13.3.1-1.x86_64.rpm", "1be93af1bbb6f21bc276ba7c559e9036fd5eeb302742c9684cf67cf01e776407"),
    ("cuda-crt-13-3", "cuda-crt-13-3-13.3.73-1.x86_64.rpm", "1952c8f88e3db2637f026821fee509d154f521e190375062b4b9a436fd45081b"),
    ("cuda-ctadvisor-13-3", "cuda-ctadvisor-13-3-13.3.33-1.x86_64.rpm", "195fa1d54fc28654afd517c336943b2c85a4eb017005e7006415f49a13c3f478"),
    ("cuda-cudart-13-3", "cuda-cudart-13-3-13.3.29-1.x86_64.rpm", "97f82e2dc23f0d302f165d5dd3cca9344caa0ba4dbb8ecf26a58dfefdfe02fbb"),
    ("cuda-cudart-devel-13-3", "cuda-cudart-devel-13-3-13.3.29-1.x86_64.rpm", "5c2b5db3ed1eb67488b670233b64cd1828e52670b92d9180ed7186066f5b07d8"),
    ("cuda-culibos-devel-13-3", "cuda-culibos-devel-13-3-13.3.33-1.x86_64.rpm", "5346a47139021abfc41df7dc972efe25ae15b7046166bc5c6e9dabb58ee67cea"),
    ("cuda-cuobjdump-13-3", "cuda-cuobjdump-13-3-13.3.73-1.x86_64.rpm", "f9afb3fdbd1a181fb51e1c229bb66c6d993d51c71609b2f10d2c36c994d0286f"),
    ("cuda-cuxxfilt-13-3", "cuda-cuxxfilt-13-3-13.3.29-1.x86_64.rpm", "f729bd7b13d12afec9b0b99c3c93b11661ef49f12f377e035df35946520caf7a"),
    ("cuda-minimal-build-13-3", "cuda-minimal-build-13-3-13.3.1-1.x86_64.rpm", "35f1f1fc70dce2e36e72f7cd3da9e3eccae9d2454159fdd806da0759d1572bfb"),
    ("cuda-nvcc-13-3", "cuda-nvcc-13-3-13.3.73-1.x86_64.rpm", "7ed9896f0d92b0f7bf1c2ab5838e67642f0e8031e46a4b618b5007b43d38446e"),
    ("cuda-nvprune-13-3", "cuda-nvprune-13-3-13.3.29-1.x86_64.rpm", "dc7764ab99bde14cba2cfdd443020f21ede76739ce17b7c960171d5bee647a3f"),
    ("cuda-profiler-api-13-3", "cuda-profiler-api-13-3-13.3.27-1.x86_64.rpm", "aa5fe4f55ff4df24707de206b4235b29ae9a862f29ee8f57abf67e9bb51deba6"),
    ("cuda-tileiras-13-3", "cuda-tileiras-13-3-13.3.36-1.x86_64.rpm", "618c2170859f0ec6917e046039e0cd5d876be1e0522a822223cfebbac66a7c1c"),
    ("cuda-toolkit-13-3-config-common", "cuda-toolkit-13-3-config-common-13.3.29-1.noarch.rpm", "04322651f65094352d3097e93d065319c215e086252a8a4522fcb356e1f04e75"),
    ("cuda-toolkit-13-config-common", "cuda-toolkit-13-config-common-13.3.29-1.noarch.rpm", "082ab83410b172d2ded20f6be12783ccc0cad13e9e3dc80f075f52fd3e74ab58"),
    ("cuda-toolkit-config-common", "cuda-toolkit-config-common-13.3.29-1.noarch.rpm", "dd5dcba8554d72d65fe9f7099bd2d5fe966e5d1ab6c30d7022bd0ce8a74c56b9"),
    ("libnvptxcompiler-13-3", "libnvptxcompiler-13-3-13.3.73-1.x86_64.rpm", "e545a14ae9b65450cb2936957907236d968d42a89f61a95b774f013848c0641a"),
    ("libnvvm-13-3", "libnvvm-13-3-13.3.73-1.x86_64.rpm", "da0c1cb9ffabf37ceb476ea7b1d004c23c6c6fcd241226c1c35a63307f84c183"),
)
_CUDA_TOOLCHAIN_RPMS = {
    key: {
        "filename": filename,
        "url": _CUDA_REPOSITORY_BASE + filename,
        "sha256": sha256,
    }
    for key, filename, sha256 in _CUDA_RPM_SPECS
}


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
        "cuda_toolkit_version": "13.3",
        "cuda_nvcc_version": "13.3.73",
        "cuda_toolchain_root": "/mnt/s8t/scratch-up-llm/playground/cache/toolchains/cuda-13.3.73",
        "cuda_toolkit_home": "/mnt/s8t/scratch-up-llm/playground/cache/toolchains/cuda-13.3.73/usr/local/cuda-13.3",
        "cuda_toolchain_inventory_digest": "0d19581c67cc4f299db155f9304e46cad40690a362a17e0581a0cc7dbeb6c36d",
        "cuda_toolchain_file_count": 2195,
        "cuda_toolchain_total_size": 653163382,
        "cuda_toolchain_symlink_count": 6,
        "cuda_toolchain_signing_key": {
            "filename": "73CD9B30.pub",
            "url": _CUDA_REPOSITORY_BASE + "73CD9B30.pub",
            "sha256": "9221458f62030a18d5a28eecf44496016ff9c11548492ac2ce428f75c7513cab",
            "fingerprint": "129994480ec63d2789bc98e490dfed2f73cd9b30",
            "rpm_key_id": "90dfed2f73cd9b30",
        },
        "cuda_toolchain_rpms": _CUDA_TOOLCHAIN_RPMS,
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
        "torch_attention_meta_patch": "patches/torch-2.13-efficient-attention-backward-meta.patch",
        "torch_attention_meta_patch_sha256": "475809ebf80cde189f44c54ad43c55467ac37b613c016cf959c800fbd97c0de4",
        "torch_attention_meta_relative_path": "torch/_meta_registrations.py",
        "torch_attention_meta_preimage_sha256": "382cfd231f3d8ca0de04aae57e9a523e23eb7d8055c9485f4effb046eb7807d0",
        "torch_attention_meta_postimage_sha256": "1eeb2396f3ef545711c5518ec251ad7c9be267d642872e11fcbc01abef598afd",
        "static_kda_source": "ling_static_kda.py",
        "static_kda_source_digest": "6fda53edd4b30da50ec3d5406b7eb9f37274f58432f188a56bc2dc908594621f",
        "static_attention_backend": {
            "kda_provider_sha256": "5b6aef8b3d3c50b37e86aa8337e4e0329ca33328847b0e68ff2fb7a00c71f6e4",
            "mla_provider_sha256": "1dc2ebd5b71fdc5150ab5ce4343d6f7e1b703826f753a12c6919dbef8de7243f",
            "compute_capability": [8, 9],
            "kda_chunk_size": 64,
            "max_seqlen": 8192,
            "numeric_oracle_sha256": "957c558533ec45397d74c4c88549decaac94fb176815bc42856d1e305d1c1c97",
        },
        "vllm_source": "/mnt/s8t/scratch-up-llm/playground/cache/vllm-ling-v3",
        "vllm_commit": "ba1cdcfcf05f581d1f58cc911644fed62317c8c6",
        "flashinfer": "0.6.16.post4",
        "apache_tvm_ffi": "0.1.11",
        "tilelang": "0.1.12",
        "nvidia_cutlass_dsl": "4.6.0",
        "nvidia_cutlass_dsl_libs_base": "4.6.0",
        "nvidia_cutlass_dsl_libs_core": "4.6.0",
        "nvidia_cutlass_dsl_libs_cu12": "4.6.0",
        "nvidia_cutlass_dsl_libs_cu13": "4.6.0",
        "protobuf": "6.33.6",
        "packaging": "25.0",
        "pillow": "11.3.0",
        "fsspec": "2025.3.0",
        "safetensors": "0.8.0",
        "pyarrow": "24.0.0",
        "tensorboard": "2.20.0",
        "pytest": "8.4.2",
        "runtime_receipt": "ling-runtime.json",
        "vllm_patch": "patches/vllm_bailing_moe_v3_taps.patch",
        "vllm_patch_preimages": {
            "vllm/compilation/compiler_interface.py": "8d84e2864bf83f754bae9e9f77119e0287cca9f97f5fa5ec2535e07b5ad88944",
            "vllm/compilation/decorators.py": "dd7167637a478aeaea3f2410a727ddefc702bda1d9bf632831c2a8b4811ebb1e",
            "vllm/config/scheduler.py": "3cf5d41a5d662ab0eada6f3128e2538abc0a250d6aef82acab7df7dd84e498bc",
            "vllm/config/vllm.py": "e5998e73e1ca0b2de5e4eb1c8ec898b6e1fe65d658f13b3e8971b28b4f87d9bc",
            "vllm/engine/arg_utils.py": "b469c8356b1df4ed9d9ef40767938f6b2bfe372c0279df4369732962bee7c721",
            "vllm/model_executor/models/bailing_moe_v3.py": "da00743087b350e5c9f734df7f957e5d19c3309362587e4868914612d55c4aa9",
            "vllm/distributed/kv_transfer/kv_connector/v1/example_hidden_states_connector.py": "f7addcd445c0e55581d475beba99351f67d1539608ff73d1d5b158db84f160a7",
            "vllm/v1/core/kv_cache_utils.py": "7789a6c9f1f0663f2d0a199909ee9699d045c08782cd7f9c978ad0d6ed0ac7da",
            "vllm/v1/worker/gpu/attn_utils.py": "5f889b6694eb83cdfa1f2d099e646e2c985d5213a68168edc821038de58946a0",
            "vllm/v1/worker/gpu_worker.py": "b07bf9e21c2ec380e9be874bd2df57ba672189bde404d61816ca92b003b799ab",
            "vllm/v1/worker/gpu_model_runner.py": "36dc040b14a00ee787243082f6596f33fb631f89ed85acf06e1822a531d55c9a",
        },
        "allowed_dirty_files": {
            "requirements/cuda.txt": "b9e6be351509b7a05a0411338f25763a23315d3fef821c9476766b14e386f732",
        },
    },
    "observability": {
        "schema_version": 1,
        "hardware_peaks": {
            "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a": {
                "fp8_e4m3_fp32_accumulate": {
                    "gpu_name": "NVIDIA GeForce RTX 5070 Ti",
                    "precision": "fp8_e4m3_fp32_accumulate",
                    "dense_peak_flop_s": 175_800_000_000_000,
                    "source_url": (
                        "https://images.nvidia.com/aem-dam/Solutions/geforce/"
                        "blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf"
                    ),
                    "source_sha256": (
                        "906ff2a409d7a7e4cbc56f5d3a179d574120d19aaba99520670e1a0c064595fa"
                    ),
                    "verified": True,
                    "peak_basis": "dense_non_sparsity",
                    "unit": "FLOP/s",
                    "verification_note": (
                        "NVIDIA RTX Blackwell GPU Architecture Table 5; first "
                        "FP8-with-FP32-accumulate value is dense and the second "
                        "uses sparsity."
                    ),
                },
                "bfloat16_fp32_accumulate": {
                    "gpu_name": "NVIDIA GeForce RTX 5070 Ti",
                    "precision": "bfloat16_fp32_accumulate",
                    "dense_peak_flop_s": 87_900_000_000_000,
                    "source_url": (
                        "https://images.nvidia.com/aem-dam/Solutions/geforce/"
                        "blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf"
                    ),
                    "source_sha256": (
                        "906ff2a409d7a7e4cbc56f5d3a179d574120d19aaba99520670e1a0c064595fa"
                    ),
                    "verified": True,
                    "peak_basis": "dense_non_sparsity",
                    "unit": "FLOP/s",
                    "verification_note": (
                        "NVIDIA RTX Blackwell GPU Architecture Table 5; first "
                        "BF16-with-FP32-accumulate value is dense and the second "
                        "uses sparsity."
                    ),
                },
            },
            "GPU-08efc851-3af7-db20-e287-24763d6d2e34": {
                "fp8_e4m3_fp32_accumulate": {
                    "gpu_name": "NVIDIA GeForce RTX 5070 Ti",
                    "precision": "fp8_e4m3_fp32_accumulate",
                    "dense_peak_flop_s": 175_800_000_000_000,
                    "source_url": (
                        "https://images.nvidia.com/aem-dam/Solutions/geforce/"
                        "blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf"
                    ),
                    "source_sha256": (
                        "906ff2a409d7a7e4cbc56f5d3a179d574120d19aaba99520670e1a0c064595fa"
                    ),
                    "verified": True,
                    "peak_basis": "dense_non_sparsity",
                    "unit": "FLOP/s",
                    "verification_note": (
                        "NVIDIA RTX Blackwell GPU Architecture Table 5; first "
                        "FP8-with-FP32-accumulate value is dense and the second "
                        "uses sparsity."
                    ),
                },
                "bfloat16_fp32_accumulate": {
                    "gpu_name": "NVIDIA GeForce RTX 5070 Ti",
                    "precision": "bfloat16_fp32_accumulate",
                    "dense_peak_flop_s": 87_900_000_000_000,
                    "source_url": (
                        "https://images.nvidia.com/aem-dam/Solutions/geforce/"
                        "blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf"
                    ),
                    "source_sha256": (
                        "906ff2a409d7a7e4cbc56f5d3a179d574120d19aaba99520670e1a0c064595fa"
                    ),
                    "verified": True,
                    "peak_basis": "dense_non_sparsity",
                    "unit": "FLOP/s",
                    "verification_note": (
                        "NVIDIA RTX Blackwell GPU Architecture Table 5; first "
                        "BF16-with-FP32-accumulate value is dense and the second "
                        "uses sparsity."
                    ),
                },
            },
            "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9": {
                "bfloat16_fp32_accumulate": {
                    "gpu_name": "NVIDIA RTX 6000 Ada Generation",
                    "precision": "bfloat16_fp32_accumulate",
                    "dense_peak_flop_s": 364_200_000_000_000,
                    "source_url": (
                        "https://images.nvidia.com/aem-dam/en-zz/Solutions/"
                        "technologies/NVIDIA-ADA-GPU-PROVIZ-Architecture-"
                        "Whitepaper_1.1.pdf"
                    ),
                    "source_sha256": (
                        "a1f178f3362fbe6690d1c092e8d44898626f5ad9f502e330cf9665fd909939ef"
                    ),
                    "verified": True,
                    "peak_basis": "dense_non_sparsity",
                    "unit": "FLOP/s",
                    "verification_note": (
                        "NVIDIA Ada GPU ProViz Architecture Whitepaper 1.1 "
                        "Appendix A; first BF16-with-FP32-accumulate value is "
                        "dense and the second uses sparsity."
                    ),
                },
            },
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
    "observability.hardware_peaks": "hardware peak receipt",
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


def _hardware_peak_payload(peak: HardwarePeak) -> dict[str, object]:
    return {
        "device_uuid": peak.device_uuid,
        "gpu_name": peak.gpu_name,
        "precision": peak.precision,
        "dense_peak_flop_s": peak.dense_peak_flop_s,
        "source_url": peak.source_url,
        "source_sha256": peak.source_sha256,
        "verified": peak.verified,
        "peak_basis": peak.peak_basis,
        "unit": peak.unit,
        "verification_note": peak.verification_note,
    }


def _hardware_peak_from_canonical_config(
    *,
    device_uuid: str,
    precision: str,
    payload: Mapping[str, object],
    config_sha256: str,
) -> HardwarePeak:
    if payload.get("precision") != precision:
        raise RuntimeError(
            "hardware peak precision key drift after canonical validation: "
            f"key={precision!r}, payload={payload.get('precision')!r}"
        )
    peak = object.__new__(HardwarePeak)
    for field_name, value in {"device_uuid": device_uuid, **dict(payload)}.items():
        object.__setattr__(peak, field_name, value)
    peak_sha256 = _canonical_digest(_hardware_peak_payload(peak))
    object.__setattr__(peak, "_config_sha256", config_sha256)
    object.__setattr__(peak, "_peak_sha256", peak_sha256)
    object.__setattr__(peak, "_seal", _HARDWARE_PEAK_SEAL)
    _register_hardware_peak(peak)
    return peak


def _require_config_bound_hardware_peak(peak: object) -> HardwarePeak:
    if type(peak) is not HardwarePeak or getattr(
        peak,
        "_seal",
        None,
    ) is not _HARDWARE_PEAK_SEAL:
        raise RuntimeError(
            "hardware peak lacks load_config exact-canonical config provenance"
        )
    trusted_reference = _TRUSTED_HARDWARE_PEAKS.get(id(peak))
    if trusted_reference is None or trusted_reference() is not peak:
        raise RuntimeError(
            "hardware peak lacks load_config exact-canonical config provenance"
        )
    expected_config_sha256 = _canonical_digest(_CANONICAL_PAYLOAD)
    if peak._config_sha256 != expected_config_sha256:
        raise RuntimeError(
            "hardware peak config provenance digest mismatch: "
            f"expected={expected_config_sha256}, got={peak._config_sha256}"
        )
    actual_payload = _hardware_peak_payload(peak)
    actual_peak_sha256 = _canonical_digest(actual_payload)
    if peak._peak_sha256 != actual_peak_sha256:
        raise RuntimeError(
            "hardware peak config provenance was modified after loading: "
            f"expected={peak._peak_sha256}, got={actual_peak_sha256}"
        )
    observability = _CANONICAL_PAYLOAD["observability"]
    if not isinstance(observability, dict):
        raise RuntimeError("internal canonical observability payload is malformed")
    hardware_peaks = observability["hardware_peaks"]
    if not isinstance(hardware_peaks, dict):
        raise RuntimeError("internal canonical hardware peak payload is malformed")
    device_peaks = hardware_peaks.get(peak.device_uuid)
    if not isinstance(device_peaks, dict):
        raise RuntimeError(
            f"hardware peak config provenance has unknown device: {peak.device_uuid!r}"
        )
    canonical_peak = device_peaks.get(peak.precision)
    if not isinstance(canonical_peak, dict):
        raise RuntimeError(
            "hardware peak config provenance has unknown precision: "
            f"device={peak.device_uuid!r}, precision={peak.precision!r}"
        )
    expected_payload = {"device_uuid": peak.device_uuid, **canonical_peak}
    if actual_payload != expected_payload:
        raise RuntimeError(
            "hardware peak does not match its exact canonical config entry"
        )
    return peak


def load_config(path: Path) -> LingConfig:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"failed to load Ling config {path}: {error}") from error
    if not isinstance(raw, dict):
        raise RuntimeError(f"root drift: expected an object, got {raw!r}")
    _validate_payload(raw, _CANONICAL_PAYLOAD)
    config_sha256 = _canonical_digest(raw)

    teacher = _mapping(raw, "teacher")
    student = _mapping(raw, "student")
    tokenizer = _mapping(raw, "tokenizer")
    optimizer = _mapping(raw, "optimizer")
    schedule = _mapping(raw, "schedule")
    paths = _mapping(raw, "paths")
    runtime = _mapping(raw, "runtime")
    observability = _mapping(raw, "observability")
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
                "cuda_toolchain_root": Path(runtime["cuda_toolchain_root"]),
                "cuda_toolkit_home": Path(runtime["cuda_toolkit_home"]),
                "cuda_toolchain_signing_key": MappingProxyType(
                    dict(runtime["cuda_toolchain_signing_key"])
                ),
                "cuda_toolchain_rpms": MappingProxyType(
                    {
                        str(name): MappingProxyType(dict(rpm))
                        for name, rpm in runtime["cuda_toolchain_rpms"].items()
                    }
                ),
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
                "torch_attention_meta_patch": Path(
                    runtime["torch_attention_meta_patch"]
                ),
                "static_kda_source": Path(runtime["static_kda_source"]),
                "vllm_patch_preimages": MappingProxyType(
                    dict(runtime["vllm_patch_preimages"])
                ),
                "xformers_submodules": MappingProxyType(
                    dict(runtime["xformers_submodules"])
                ),
                "allowed_dirty_files": MappingProxyType(
                    dict(runtime["allowed_dirty_files"])
                ),
                "static_attention_backend": MappingProxyType(
                    dict(runtime["static_attention_backend"])
                ),
            }
        ),
        observability=ObservabilityContract(
            schema_version=observability["schema_version"],
            hardware_peaks=MappingProxyType(
                {
                    str(device_uuid): MappingProxyType(
                        {
                            str(precision): _hardware_peak_from_canonical_config(
                                device_uuid=str(device_uuid),
                                precision=str(precision),
                                payload=dict(peak),
                                config_sha256=config_sha256,
                            )
                            for precision, peak in device_peaks.items()
                        }
                    )
                    for device_uuid, device_peaks in observability[
                        "hardware_peaks"
                    ].items()
                }
            ),
        ),
        checkpoint=CheckpointContract(**checkpoint),
        policy=FailurePolicy(**policy),
    )


def _jsonable(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, HardwarePeak):
        return {
            key: child
            for key, child in _hardware_peak_payload(value).items()
            if key != "device_uuid"
        }
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(child) for child in value]
    return value


def resolved_config_payload(config: LingConfig) -> dict[str, object]:
    """Return the complete JSON representation of an already resolved config."""

    if not isinstance(config, LingConfig):
        raise TypeError("resolved config must be LingConfig")
    payload = _jsonable(config)
    if not isinstance(payload, dict):
        raise RuntimeError("resolved Ling config did not serialize to an object")
    return payload


def provenance_payload(provenance: Provenance) -> dict[str, object]:
    """Return the complete self-authenticating JSON provenance envelope."""

    if not isinstance(provenance, Provenance):
        raise TypeError("provenance payload requires Provenance")
    payload = _jsonable(provenance.payload)
    if not isinstance(payload, dict):
        raise RuntimeError("Ling provenance did not serialize to an object")
    return {"payload": payload, "digest": provenance.digest}


def _canonical_digest(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _configured_static_attention_provider_payload(value: object) -> object:
    if type(value) in {type(None), bool, int, str}:
        return value
    if isinstance(value, list):
        return [
            _configured_static_attention_provider_payload(item) for item in value
        ]
    if isinstance(value, dict):
        return {
            key: _configured_static_attention_provider_payload(item)
            for key, item in value.items()
            if key not in {
                "configured_identity_sha256",
                "device",
                "inode",
            }
        }
    raise RuntimeError(
        "static attention provider identity contains a non-canonical value of "
        f"type {type(value).__module__}.{type(value).__qualname__}"
    )


def _configured_static_attention_provider_digest(
    provider: Mapping[str, object],
) -> str:
    payload = _configured_static_attention_provider_payload(dict(provider))
    if not isinstance(payload, dict):
        raise AssertionError("static attention configured provider is not an object")
    return _canonical_digest(payload)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise RuntimeError(f"failed to hash teacher artifact {path}: {error}") from error
    return digest.hexdigest()


def _file_git_blob_oid(path: Path) -> str:
    try:
        size = os.lstat(path).st_size
        digest = hashlib.sha1(usedforsecurity=False)
        digest.update(f"blob {size}\0".encode("ascii"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise RuntimeError(
            f"failed to hash teacher artifact Git blob {path}: {error}"
        ) from error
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


def _secure_regular_file_identity(
    path: Path,
    label: str,
    *,
    relative_path: str,
) -> dict[str, object]:
    try:
        before = os.lstat(path)
    except OSError as error:
        raise RuntimeError(f"failed inspecting {label} {path}: {error}") from error
    if stat.S_ISLNK(before.st_mode):
        raise RuntimeError(f"{label} is an unsafe symlink: {path}")
    if not stat.S_ISREG(before.st_mode):
        raise RuntimeError(f"{label} is not a regular file: {path}")
    if before.st_uid != os.getuid():
        raise RuntimeError(
            f"{label} owner drift: expected uid {os.getuid()}, got {before.st_uid}"
        )
    if before.st_nlink != 1:
        raise RuntimeError(f"{label} link-count drift: expected 1, got {before.st_nlink}")
    identity = lambda value: (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_uid,
        value.st_nlink,
        stat.S_IFMT(value.st_mode),
    )
    descriptor: int | None = None
    digest = hashlib.sha256()
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        opened = os.fstat(descriptor)
        if identity(opened) != identity(before):
            raise RuntimeError(f"{label} identity changed while opening: {path}")
        while True:
            block = os.read(descriptor, 1024 * 1024)
            if not block:
                break
            digest.update(block)
        after_read = os.fstat(descriptor)
        after_path = os.lstat(path)
        if (
            identity(after_read) != identity(before)
            or identity(after_path) != identity(before)
        ):
            raise RuntimeError(f"{label} identity changed while reading: {path}")
    except OSError as error:
        raise RuntimeError(f"failed securely reading {label} {path}: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return {
        "relative_path": relative_path,
        "sha256": digest.hexdigest(),
        "device": before.st_dev,
        "inode": before.st_ino,
        "size": before.st_size,
        "owner_uid": before.st_uid,
        "nlink": before.st_nlink,
        "regular": True,
    }


def _secure_regular_file_sha256(path: Path, label: str) -> str:
    identity = _secure_regular_file_identity(
        path,
        label,
        relative_path=path.name,
    )
    sha256 = identity["sha256"]
    if not isinstance(sha256, str):
        raise AssertionError("secure regular-file digest is malformed")
    return sha256


def build_toolchain_inventory(
    root: Path,
    *,
    label: str,
) -> HostToolchainInventory:
    if not root.is_absolute():
        raise RuntimeError(f"{label} root must be absolute: {root}")
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"{label} root is missing or unsafe: {root}")
    resolved_root = root.resolve(strict=True)
    files: list[HostToolchainFile] = []
    symlinks: list[HostToolchainSymlink] = []

    def visit(directory: Path) -> None:
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError as error:
            raise RuntimeError(
                f"failed to enumerate {label} directory {directory}: {error}"
            ) from error
        for entry in entries:
            candidate = Path(entry.path)
            relative = candidate.relative_to(root).as_posix()
            try:
                mode = entry.stat(follow_symlinks=False).st_mode
            except OSError as error:
                raise RuntimeError(
                    f"failed to inspect {label} entry {candidate}: {error}"
                ) from error
            if stat.S_ISLNK(mode):
                try:
                    target = os.readlink(candidate)
                except OSError as error:
                    raise RuntimeError(
                        f"failed to read {label} symlink {candidate}: {error}"
                    ) from error
                if not target or Path(target).is_absolute():
                    raise RuntimeError(
                        f"{label} symlink target is unsafe: {relative} -> {target!r}"
                    )
                try:
                    resolved_target = candidate.resolve(strict=True)
                    resolved_target.relative_to(resolved_root)
                except (OSError, RuntimeError, ValueError) as error:
                    raise RuntimeError(
                        f"{label} symlink is broken or escaping: "
                        f"{relative} -> {target!r}"
                    ) from error
                symlinks.append(HostToolchainSymlink(path=relative, target=target))
                continue
            if stat.S_ISDIR(mode):
                visit(candidate)
                continue
            if not stat.S_ISREG(mode):
                raise RuntimeError(
                    f"{label} contains unsupported file type: {candidate}"
                )
            size = entry.stat(follow_symlinks=False).st_size
            files.append(
                HostToolchainFile(
                    path=relative,
                    size=size,
                    sha256=_required_file_sha256(candidate, f"{label} file"),
                )
            )

    visit(root)
    files.sort(key=lambda record: record.path)
    symlinks.sort(key=lambda record: record.path)
    if not files:
        raise RuntimeError(f"{label} has no regular files: {root}")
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


def build_host_toolchain_inventory(root: Path) -> HostToolchainInventory:
    return build_toolchain_inventory(root, label="host toolchain")


def build_cuda_toolchain_inventory(root: Path) -> HostToolchainInventory:
    return build_toolchain_inventory(root, label="CUDA toolchain")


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


def build_teacher_artifact_inventory(
    path: Path,
    *,
    teacher_revision: str,
    tokenizer_revision: str,
) -> TeacherArtifactInventory:
    if teacher_revision != tokenizer_revision:
        raise RuntimeError(
            "teacher/tokenizer revision mismatch: "
            f"teacher={teacher_revision!r}, tokenizer={tokenizer_revision!r}"
        )
    if not path.is_dir() or path.is_symlink():
        raise RuntimeError(f"teacher artifact directory is missing or unsafe: {path}")
    try:
        entries = tuple(path.iterdir())
    except OSError as error:
        raise RuntimeError(f"failed to enumerate teacher artifacts at {path}: {error}") from error
    actual_names = {entry.name for entry in entries}
    metadata_cache = path / ".cache" / "huggingface" / "download"
    for directory in (
        path / ".cache",
        path / ".cache" / "huggingface",
        metadata_cache,
    ):
        try:
            directory_metadata = os.lstat(directory)
        except OSError as error:
            raise RuntimeError(
                f"teacher artifact metadata cache is missing or unsafe: {directory}"
            ) from error
        if not stat.S_ISDIR(directory_metadata.st_mode):
            raise RuntimeError(
                f"teacher artifact metadata cache is missing or unsafe: {directory}"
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

    expected_metadata_names = {
        f"{name}.metadata" for name in _TEACHER_FILES
    }
    try:
        metadata_entries = tuple(metadata_cache.iterdir())
    except OSError as error:
        raise RuntimeError(
            f"failed to enumerate teacher artifact metadata at {metadata_cache}: {error}"
        ) from error
    actual_metadata_names = {
        entry.name
        for entry in metadata_entries
        if entry.name.endswith(".metadata")
    }
    missing_metadata = sorted(expected_metadata_names - actual_metadata_names)
    unexpected_metadata = sorted(actual_metadata_names - expected_metadata_names)
    if missing_metadata or unexpected_metadata:
        raise RuntimeError(
            "teacher artifact metadata file-set drift: "
            f"missing={missing_metadata!r}, unexpected={unexpected_metadata!r}"
        )

    artifact_sha256: dict[str, str] = {}
    for name in sorted(_TEACHER_FILES):
        metadata_path = metadata_cache / f"{name}.metadata"
        try:
            metadata_stat = os.lstat(metadata_path)
        except OSError as error:
            raise RuntimeError(
                f"teacher artifact metadata is missing or unsafe: {metadata_path}"
            ) from error
        if not stat.S_ISREG(metadata_stat.st_mode) or metadata_stat.st_nlink != 1:
            raise RuntimeError(
                f"teacher artifact metadata is missing or unsafe: {metadata_path}"
            )
        try:
            metadata_lines = metadata_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as error:
            raise RuntimeError(
                f"failed reading teacher artifact metadata {metadata_path}: {error}"
            ) from error
        if len(metadata_lines) < 2:
            raise RuntimeError(
                f"teacher artifact metadata is malformed: {metadata_path}"
            )
        if metadata_lines[0] != teacher_revision:
            raise RuntimeError(
                "teacher artifact metadata revision drift: "
                f"{metadata_path}: expected={teacher_revision!r}, "
                f"got={metadata_lines[0]!r}"
            )

        object_id = metadata_lines[1]
        artifact_path = path / name
        if re.fullmatch(r"[0-9a-f]{64}", object_id):
            actual_object_id = _file_sha256(artifact_path)
            artifact_sha256[name] = actual_object_id
        elif re.fullmatch(r"[0-9a-f]{40}", object_id):
            actual_object_id = _file_git_blob_oid(artifact_path)
        else:
            raise RuntimeError(
                "teacher artifact metadata object identity is malformed: "
                f"{metadata_path}: {object_id!r}"
            )
        if object_id != actual_object_id:
            raise RuntimeError(
                "teacher artifact metadata object identity drift: "
                f"{metadata_path}: expected={object_id}, got={actual_object_id}"
            )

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
            sha256=artifact_sha256.get(name) or _file_sha256(path / name),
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
    teacher_artifacts = build_teacher_artifact_inventory(
        config.teacher.path,
        teacher_revision=config.teacher.revision,
        tokenizer_revision=config.tokenizer.revision,
    )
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
        "cuda_toolkit_snapshot": _jsonable(
            expected_cuda_toolkit_snapshot(config)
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


def expected_cuda_toolkit_snapshot(config: LingConfig) -> CudaToolkitSnapshot:
    key = config.runtime.cuda_toolchain_signing_key
    return CudaToolkitSnapshot(
        toolchain_root=config.runtime.cuda_toolchain_root,
        cuda_toolkit_home=config.runtime.cuda_toolkit_home,
        nvcc_path=config.runtime.cuda_toolkit_home / "bin/nvcc",
        release=config.runtime.cuda_toolkit_version,
        version=config.runtime.cuda_nvcc_version,
        inventory_digest=config.runtime.cuda_toolchain_inventory_digest,
        inventory_file_count=config.runtime.cuda_toolchain_file_count,
        inventory_total_size=config.runtime.cuda_toolchain_total_size,
        inventory_symlink_count=config.runtime.cuda_toolchain_symlink_count,
        signing_key_sha256=key["sha256"],
        signing_fingerprint=key["fingerprint"],
        source_rpm_sha256={
            rpm["filename"]: rpm["sha256"]
            for rpm in config.runtime.cuda_toolchain_rpms.values()
        },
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


def validate_cuda_toolkit(config: LingConfig) -> CudaToolkitSnapshot:
    expected = expected_cuda_toolkit_snapshot(config)
    root = expected.toolchain_root
    home = expected.cuda_toolkit_home
    if not root.is_absolute() or root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"pinned CUDA toolchain root is missing or unsafe: {root}")
    expected_home = root / "usr/local" / f"cuda-{expected.release}"
    if home != expected_home or home.is_symlink() or not home.is_dir():
        raise RuntimeError(
            "CUDA toolkit home must be the pinned directory beneath the toolchain root: "
            f"expected {expected_home}, got {home}"
        )
    inventory = build_cuda_toolchain_inventory(root)
    actual_inventory = (
        inventory.digest,
        inventory.file_count,
        inventory.total_size,
        inventory.symlink_count,
    )
    expected_inventory = (
        expected.inventory_digest,
        expected.inventory_file_count,
        expected.inventory_total_size,
        expected.inventory_symlink_count,
    )
    if actual_inventory != expected_inventory:
        raise RuntimeError(
            "CUDA toolchain inventory drift: "
            f"expected {expected_inventory!r}, got {actual_inventory!r}"
        )

    key = config.runtime.cuda_toolchain_signing_key
    if set(key) != {"filename", "url", "sha256", "fingerprint", "rpm_key_id"}:
        raise RuntimeError("CUDA signing key contract schema drift")
    if len(config.runtime.cuda_toolchain_rpms) != 19:
        raise RuntimeError(
            "CUDA toolchain RPM contract count drift: "
            f"expected 19, got {len(config.runtime.cuda_toolchain_rpms)}"
        )
    source_records = (key, *config.runtime.cuda_toolchain_rpms.values())
    source_names: list[str] = []
    source_hashes: dict[str, str] = {}
    for record in source_records:
        required = {"filename", "url", "sha256"}
        if record is key:
            required |= {"fingerprint", "rpm_key_id"}
        if set(record) != required or any(
            type(value) is not str for value in record.values()
        ):
            raise RuntimeError("CUDA toolchain source record schema drift")
        filename = record["filename"]
        pure = PurePosixPath(filename)
        if pure.is_absolute() or len(pure.parts) != 1 or pure.name != filename:
            raise RuntimeError(f"CUDA toolchain source filename is unsafe: {filename!r}")
        if filename in source_hashes:
            raise RuntimeError(f"duplicate CUDA toolchain source filename: {filename}")
        if re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None:
            raise RuntimeError(f"CUDA toolchain source SHA256 is malformed: {filename}")
        source = root / "sources" / filename
        if source.is_symlink() or not source.is_file():
            raise RuntimeError(f"CUDA toolchain source is missing or unsafe: {source}")
        actual_sha256 = _required_file_sha256(source, "CUDA toolchain source")
        if actual_sha256 != record["sha256"]:
            raise RuntimeError(
                f"CUDA toolchain source SHA256 drift for {filename}: "
                f"expected {record['sha256']}, got {actual_sha256}"
            )
        source_names.append(filename)
        source_hashes[filename] = actual_sha256
    sources_directory = root / "sources"
    try:
        actual_source_names = {entry.name for entry in sources_directory.iterdir()}
    except OSError as error:
        raise RuntimeError(
            f"failed to enumerate CUDA toolchain sources: {sources_directory}"
        ) from error
    if actual_source_names != set(source_names):
        raise RuntimeError(
            "CUDA toolchain source file-set drift: "
            f"expected {sorted(source_names)!r}, got {sorted(actual_source_names)!r}"
        )

    nvcc = expected.nvcc_path
    if nvcc != home / "bin/nvcc" or nvcc.is_symlink() or not nvcc.is_file() or (
        not os.access(nvcc, os.X_OK)
    ):
        raise RuntimeError(
            f"CUDA toolkit nvcc is not a regular non-symlink executable: {nvcc}"
        )
    try:
        result = subprocess.run(
            [str(nvcc), "--version"],
            cwd=home,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"failed to execute pinned CUDA nvcc: {nvcc}") from error
    release_matches = re.findall(r"\brelease\s+([0-9]+\.[0-9]+)\s*,", result.stdout)
    version_matches = re.findall(r"\bV([0-9]+\.[0-9]+\.[0-9]+)\b", result.stdout)
    if len(release_matches) != 1 or len(version_matches) != 1:
        raise RuntimeError(
            f"CUDA toolkit nvcc version output is malformed: {result.stdout!r}"
        )
    release = release_matches[0]
    version = version_matches[0]
    if release != expected.release or version != expected.version:
        raise RuntimeError(
            "CUDA toolkit version drift: "
            f"expected release {expected.release}, V{expected.version}; "
            f"got release {release}, V{version}"
        )
    return CudaToolkitSnapshot(
        toolchain_root=root,
        cuda_toolkit_home=home,
        nvcc_path=nvcc,
        release=release,
        version=version,
        inventory_digest=inventory.digest,
        inventory_file_count=inventory.file_count,
        inventory_total_size=inventory.total_size,
        inventory_symlink_count=inventory.symlink_count,
        signing_key_sha256=source_hashes[key["filename"]],
        signing_fingerprint=key["fingerprint"],
        source_rpm_sha256={
            record["filename"]: source_hashes[record["filename"]]
            for record in config.runtime.cuda_toolchain_rpms.values()
        },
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


def _expected_runtime_snapshot(
    config: LingConfig,
    *,
    schema_version: int = RUNTIME_RECEIPT_SCHEMA_VERSION,
) -> dict[str, object]:
    if schema_version not in {
        LEGACY_RUNTIME_RECEIPT_SCHEMA_VERSION,
        STATIC_ATTENTION_RUNTIME_RECEIPT_SCHEMA_VERSION,
        RUNTIME_RECEIPT_SCHEMA_VERSION,
    }:
        raise RuntimeError(
            f"unsupported runtime receipt schema version: {schema_version!r}"
        )
    packages = {
        "transformers": config.runtime.transformers,
        "triton": config.runtime.triton,
        "fla-core": config.runtime.fla_core,
        "xformers": config.runtime.xformers,
        "safetensors": config.runtime.safetensors,
        "pyarrow": config.runtime.pyarrow,
        "tensorboard": config.runtime.tensorboard,
        "pytest": config.runtime.pytest,
        "flashinfer-python": config.runtime.flashinfer,
        "apache-tvm-ffi": config.runtime.apache_tvm_ffi,
        "tilelang": config.runtime.tilelang,
        "nvidia-cutlass-dsl": config.runtime.nvidia_cutlass_dsl,
        "nvidia-cutlass-dsl-libs-base": (
            config.runtime.nvidia_cutlass_dsl_libs_base
        ),
        "nvidia-cutlass-dsl-libs-core": (
            config.runtime.nvidia_cutlass_dsl_libs_core
        ),
        "nvidia-cutlass-dsl-libs-cu12": (
            config.runtime.nvidia_cutlass_dsl_libs_cu12
        ),
        "nvidia-cutlass-dsl-libs-cu13": (
            config.runtime.nvidia_cutlass_dsl_libs_cu13
        ),
        "protobuf": config.runtime.protobuf,
        "packaging": config.runtime.packaging,
        "pillow": config.runtime.pillow,
        "fsspec": config.runtime.fsspec,
    }
    if schema_version >= STATIC_ATTENTION_RUNTIME_RECEIPT_SCHEMA_VERSION:
        packages["setuptools"] = SETUPTOOLS_VERSION
    return {
        "python": config.runtime.python,
        "torch": config.runtime.torch,
        "torch_cuda": config.runtime.torch_cuda,
        "cuda_available": True,
        "packages": packages,
    }


def _runtime_contract_path(path: Path) -> Path:
    return path if path.is_absolute() else Path(__file__).resolve().parent / path


def current_static_attention_patched_file_hashes(
    config: LingConfig,
) -> dict[str, str]:
    installed = metadata.distribution("torch")
    runtime_root = Path(installed.locate_file("")).resolve()
    relative = config.runtime.torch_attention_meta_relative_path
    pure = PurePosixPath(relative)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise RuntimeError(f"unsafe patched Torch runtime path: {relative!r}")
    target = runtime_root.joinpath(*pure.parts)
    return {
        relative: _secure_regular_file_sha256(
            target,
            "patched Torch runtime file",
        )
    }


def current_static_cutlass_backend(config: LingConfig) -> dict[str, object]:
    import torch

    installed = metadata.distribution("torch")
    runtime_root = Path(installed.locate_file("")).absolute()
    try:
        root_metadata = os.lstat(runtime_root)
        root_relative = runtime_root.relative_to(
            Path(sys.prefix).absolute()
        ).as_posix()
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"Torch distribution root is unsafe: {runtime_root}"
        ) from error
    if (
        stat.S_ISLNK(root_metadata.st_mode)
        or not stat.S_ISDIR(root_metadata.st_mode)
        or root_metadata.st_uid != os.getuid()
    ):
        raise RuntimeError(
            f"Torch distribution root identity drift: {runtime_root}"
        )
    relative = config.runtime.torch_attention_meta_relative_path
    pure = PurePosixPath(relative)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise RuntimeError(f"unsafe patched Torch runtime path: {relative!r}")
    patched_meta = _secure_regular_file_identity(
        runtime_root.joinpath(*pure.parts),
        "patched Torch runtime file",
        relative_path=relative,
    )
    forward = "aten::_efficient_attention_forward"
    backward = "aten::_efficient_attention_backward"
    evidence = {
        "backend": (
            f"{installed.metadata['Name']}=={installed.version}:"
            "aten-efficient-attention"
        ),
        "distribution": {
            "name": installed.metadata["Name"],
            "version": installed.version,
            "root_relative_path": root_relative,
            "device": root_metadata.st_dev,
            "inode": root_metadata.st_ino,
            "owner_uid": root_metadata.st_uid,
            "directory": True,
        },
        "forward_schema": str(
            torch.ops.aten._efficient_attention_forward.default._schema
        ),
        "backward_schema": str(
            torch.ops.aten._efficient_attention_backward.default._schema
        ),
        "cuda_dispatch": {
            forward: torch._C._dispatch_has_kernel_for_dispatch_key(
                forward,
                "CUDA",
            ),
            backward: torch._C._dispatch_has_kernel_for_dispatch_key(
                backward,
                "CUDA",
            ),
        },
        "patched_meta_source": patched_meta,
    }
    return {
        **evidence,
        "configured_identity_sha256": (
            _configured_static_attention_provider_digest(evidence)
        ),
    }


def _reject_pending_runtime_artifacts(receipt_path: Path) -> None:
    pending = {
        "transition": receipt_path.parent / ".ling-runtime-transition.json",
        "receipt candidate": receipt_path.with_name(
            f".{receipt_path.name}.candidate"
        ),
    }
    for label, path in pending.items():
        if os.path.lexists(path):
            raise RuntimeError(f"pending runtime {label} artifact is fatal: {path}")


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


def _validate_static_attention_probe(
    probe: object,
    config: LingConfig,
) -> None:
    if not isinstance(probe, dict):
        raise RuntimeError("static attention fresh probe is not an object")
    _require_receipt_keys(
        probe,
        {"schema_version", "device", "provider", "executions", "oracle"},
        "static attention fresh probe",
    )
    provider = probe["provider"]
    if not isinstance(provider, dict):
        raise RuntimeError("static attention fresh probe provider is not an object")
    _require_receipt_keys(provider, {"kda", "mla"}, "static attention provider")
    for name in ("kda", "mla"):
        if not isinstance(provider[name], dict):
            raise RuntimeError(
                f"static attention {name} provider evidence is not an object"
            )
    backend = dict(config.runtime.static_attention_backend)
    _require_receipt_keys(
        backend,
        {
            "kda_provider_sha256",
            "mla_provider_sha256",
            "compute_capability",
            "kda_chunk_size",
            "max_seqlen",
            "numeric_oracle_sha256",
        },
        "configured static attention backend",
    )
    kda_provider = provider["kda"]
    mla_provider = provider["mla"]
    if not isinstance(kda_provider, dict) or not isinstance(mla_provider, dict):
        raise AssertionError("static attention provider narrowing failed")
    for name, evidence, configured_digest in (
        ("KDA", kda_provider, backend["kda_provider_sha256"]),
        ("MLA", mla_provider, backend["mla_provider_sha256"]),
    ):
        actual_digest = evidence.get("configured_identity_sha256")
        if not isinstance(actual_digest, str) or re.fullmatch(
            r"[0-9a-f]{64}", actual_digest
        ) is None:
            raise RuntimeError(
                f"static {name} provider identity digest is malformed"
            )
        _require_runtime_receipt_exact(
            actual_digest,
            _configured_static_attention_provider_digest(evidence),
            f"static {name} provider identity digest evidence",
        )
        _require_runtime_receipt_exact(
            actual_digest,
            configured_digest,
            f"static {name} provider identity digest",
        )
    _require_runtime_receipt_exact(
        kda_provider.get("compute_capability"),
        backend["compute_capability"],
        "static KDA provider compute capability",
    )
    _require_runtime_receipt_exact(
        kda_provider.get("chunk_size"),
        backend["kda_chunk_size"],
        "static KDA provider chunk size",
    )
    _require_runtime_receipt_exact(
        mla_provider.get("cuda_dispatch"),
        {
            "aten::_efficient_attention_forward": True,
            "aten::_efficient_attention_backward": True,
        },
        "static MLA CUDA dispatch",
    )
    patched_meta = mla_provider.get("patched_meta_source")
    if not isinstance(patched_meta, dict):
        raise RuntimeError("static MLA patched meta provider is malformed")
    _require_runtime_receipt_exact(
        patched_meta.get("sha256"),
        config.runtime.torch_attention_meta_postimage_sha256,
        "static MLA patched meta source digest",
    )
    oracle = probe["oracle"]
    if not isinstance(oracle, dict):
        raise RuntimeError("static attention numeric oracle is not an object")
    _require_receipt_keys(
        oracle,
        {
            "schema_version",
            "tensor_digest_algorithm",
            "seed",
            "cu_seqlens",
            "inputs",
            "executions",
            "canonical_sha256",
        },
        "static attention numeric oracle",
    )
    _require_runtime_receipt_exact(
        oracle["schema_version"],
        2,
        "static attention numeric oracle schema",
    )
    _require_runtime_receipt_exact(
        oracle["tensor_digest_algorithm"],
        "sha256-canonical-tensor-v3",
        "static attention numeric oracle tensor digest algorithm",
    )
    _require_runtime_receipt_exact(
        oracle["seed"],
        20260823,
        "static attention numeric oracle seed",
    )
    _require_runtime_receipt_exact(
        oracle["cu_seqlens"],
        [0, 0, 2048, 6144, 8192, 8192],
        "static attention numeric oracle packed layout",
    )
    oracle_inputs = oracle["inputs"]
    oracle_executions = oracle["executions"]
    if not isinstance(oracle_inputs, dict) or not isinstance(
        oracle_executions, dict
    ):
        raise RuntimeError("static attention numeric oracle evidence is malformed")
    _require_receipt_keys(
        oracle_inputs,
        {"kda", "mla"},
        "static attention numeric oracle inputs",
    )
    _require_receipt_keys(
        oracle_executions,
        {"kda", "mla"},
        "static attention numeric oracle executions",
    )

    def require_digests(value: object, count: int, label: str) -> None:
        if not isinstance(value, list) or len(value) != count:
            raise RuntimeError(f"{label} count drift")
        for digest in value:
            if not isinstance(digest, str) or re.fullmatch(
                r"[0-9a-f]{64}", digest
            ) is None:
                raise RuntimeError(f"{label} contains a malformed digest")

    for name, count in (("kda", 7), ("mla", 3)):
        require_digests(
            oracle_inputs[name],
            count,
            f"static attention {name} numeric oracle input digest",
        )
        execution = oracle_executions[name]
        if not isinstance(execution, dict):
            raise RuntimeError(
                f"static attention {name} numeric oracle execution is malformed"
            )
        _require_receipt_keys(
            execution,
            {
                "output_digest_mode",
                "output_sha256",
                "gradient_digest_modes",
                "gradient_sha256",
            },
            f"static attention {name} numeric oracle execution",
        )
        _require_runtime_receipt_exact(
            execution["output_digest_mode"],
            "raw-bytes-v1",
            f"static attention {name} numeric oracle output digest mode",
        )
        _require_runtime_receipt_exact(
            execution["gradient_digest_modes"],
            (
                ["raw-bytes-v1"] * count
                if name == "kda"
                else ["ordered-quantized-elements-v1"] * count
            ),
            f"static attention {name} numeric oracle gradient digest modes",
        )
        output_digest = execution["output_sha256"]
        if not isinstance(output_digest, str) or re.fullmatch(
            r"[0-9a-f]{64}", output_digest
        ) is None:
            raise RuntimeError(
                f"static attention {name} numeric oracle output digest is malformed"
            )
        require_digests(
            execution["gradient_sha256"],
            count,
            f"static attention {name} numeric oracle gradient digest",
        )
    canonical_sha256 = oracle["canonical_sha256"]
    if not isinstance(canonical_sha256, str) or re.fullmatch(
        r"[0-9a-f]{64}", canonical_sha256
    ) is None:
        raise RuntimeError("static attention numeric oracle digest is malformed")
    oracle_body = {
        name: value
        for name, value in oracle.items()
        if name != "canonical_sha256"
    }
    _require_runtime_receipt_exact(
        canonical_sha256,
        _canonical_digest(oracle_body),
        "static attention numeric oracle canonical digest",
    )
    _require_runtime_receipt_exact(
        canonical_sha256,
        backend["numeric_oracle_sha256"],
        "static attention numeric oracle digest",
    )
    expected_runtime_evidence = {
        "schema_version": 1,
        "device": {
            "type": "cuda",
            "uuid": "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9",
            "compute_capability": [8, 9],
        },
        "executions": {
            "kda": {
                "output_shape": [1, 8192, 2, 32],
                "output_dtype": "torch.bfloat16",
                "gradient_shapes": [
                    [1, 8192, 2, 32],
                    [1, 8192, 2, 32],
                    [1, 8192, 2, 32],
                    [1, 8192, 2, 32],
                    [1, 8192, 2],
                    [2],
                    [64],
                ],
                "gradient_dtypes": [
                    "torch.bfloat16",
                    "torch.bfloat16",
                    "torch.bfloat16",
                    "torch.bfloat16",
                    "torch.bfloat16",
                    "torch.float32",
                    "torch.float32",
                ],
                "all_finite": True,
                **oracle_executions["kda"],
            },
            "mla": {
                "output_shape": [1, 8192, 2, 32],
                "output_dtype": "torch.bfloat16",
                "gradient_shapes": [
                    [1, 8192, 2, 64],
                    [1, 8192, 2, 64],
                    [1, 8192, 2, 32],
                ],
                "gradient_dtypes": [
                    "torch.bfloat16",
                    "torch.bfloat16",
                    "torch.bfloat16",
                ],
                "all_finite": True,
                **oracle_executions["mla"],
            },
        },
        "oracle": oracle,
    }
    for key, expected in expected_runtime_evidence.items():
        _require_runtime_receipt_exact(
            probe[key],
            expected,
            f"static attention fresh forward/backward probe.{key}",
        )


def validate_static_attention_probe(
    probe: object,
    config: LingConfig,
) -> None:
    """Validate one fresh real CUDA static-attention forward/backward probe."""
    _validate_static_attention_probe(probe, config)


def _validate_runtime_receipt_payload(
    payload: Mapping[str, object],
    config: LingConfig,
    *,
    provenance: Provenance,
    xformers_snapshot: Mapping[str, object],
    installed_inventories: Mapping[str, InstalledDistributionInventory],
    cuda_toolkit: Mapping[str, object] | CudaToolkitSnapshot,
    patched_file_hashes: Mapping[str, str],
    schema_version: int = RUNTIME_RECEIPT_SCHEMA_VERSION,
) -> None:
    if schema_version not in {
        LEGACY_RUNTIME_RECEIPT_SCHEMA_VERSION,
        STATIC_ATTENTION_RUNTIME_RECEIPT_SCHEMA_VERSION,
        RUNTIME_RECEIPT_SCHEMA_VERSION,
    }:
        raise RuntimeError(
            f"unsupported runtime receipt payload schema: {schema_version!r}"
        )
    expected_payload_keys = {
        "provenance_digest",
        "fla_core",
        "xformers",
        "xformers_abi",
        "host_compiler",
        "cuda_toolkit",
        "vllm_patch",
        "runtime",
    }
    if schema_version >= STATIC_ATTENTION_RUNTIME_RECEIPT_SCHEMA_VERSION:
        expected_payload_keys.update(
            {
                "torch_attention_meta_patch",
                "static_kda_source_digest",
                "patched_file_hashes",
                "static_attention_backend",
            }
        )
    if schema_version == RUNTIME_RECEIPT_SCHEMA_VERSION:
        expected_payload_keys.add("static_attention_probe")
    _require_receipt_keys(
        payload,
        expected_payload_keys,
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
    expected_cuda = _jsonable(expected_cuda_toolkit_snapshot(config))
    current_cuda = _jsonable(cuda_toolkit)
    _require_runtime_receipt_exact(
        current_cuda,
        expected_cuda,
        "current CUDA toolchain snapshot",
    )
    _require_runtime_receipt_exact(
        payload["cuda_toolkit"],
        expected_cuda,
        "CUDA toolchain runtime receipt",
    )
    _require_runtime_receipt_exact(
        payload["cuda_toolkit"],
        current_cuda,
        "CUDA current snapshot versus atomic runtime receipt",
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

    if schema_version == LEGACY_RUNTIME_RECEIPT_SCHEMA_VERSION:
        _require_runtime_receipt_exact(
            payload["runtime"],
            _expected_runtime_snapshot(config, schema_version=schema_version),
            "legacy runtime receipt installed package snapshot",
        )
        return

    expected_torch_patch = {
        "relative_path": config.runtime.torch_attention_meta_relative_path,
        "patch_sha256": config.runtime.torch_attention_meta_patch_sha256,
        "preimage_sha256": (
            config.runtime.torch_attention_meta_preimage_sha256
        ),
        "postimage_sha256": (
            config.runtime.torch_attention_meta_postimage_sha256
        ),
    }
    _require_runtime_receipt_exact(
        payload["torch_attention_meta_patch"],
        expected_torch_patch,
        "Torch efficient-attention meta patch receipt",
    )
    torch_patch = _runtime_contract_path(
        config.runtime.torch_attention_meta_patch
    )
    actual_torch_patch_sha256 = _secure_regular_file_sha256(
        torch_patch,
        "Torch efficient-attention meta patch",
    )
    _require_runtime_receipt_exact(
        actual_torch_patch_sha256,
        config.runtime.torch_attention_meta_patch_sha256,
        "Torch efficient-attention current patch digest",
    )
    static_kda_source = _runtime_contract_path(config.runtime.static_kda_source)
    actual_static_kda_digest = _secure_regular_file_sha256(
        static_kda_source,
        "static KDA source",
    )
    _require_runtime_receipt_exact(
        payload["static_kda_source_digest"],
        config.runtime.static_kda_source_digest,
        "static KDA receipt source digest",
    )
    _require_runtime_receipt_exact(
        actual_static_kda_digest,
        config.runtime.static_kda_source_digest,
        "static KDA current source digest",
    )
    expected_patched_files = {
        config.runtime.torch_attention_meta_relative_path: (
            config.runtime.torch_attention_meta_postimage_sha256
        )
    }
    _require_runtime_receipt_exact(
        dict(patched_file_hashes),
        expected_patched_files,
        "current patched runtime files",
    )
    _require_runtime_receipt_exact(
        payload["patched_file_hashes"],
        expected_patched_files,
        "runtime receipt patched files",
    )
    _require_runtime_receipt_exact(
        payload["static_attention_backend"],
        dict(config.runtime.static_attention_backend),
        "static attention backend receipt",
    )
    if schema_version == RUNTIME_RECEIPT_SCHEMA_VERSION:
        _validate_static_attention_probe(
            payload["static_attention_probe"],
            config,
        )

    runtime = payload["runtime"]
    _require_runtime_receipt_exact(
        runtime,
        _expected_runtime_snapshot(config, schema_version=schema_version),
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
    cuda_toolkit: Mapping[str, object] | CudaToolkitSnapshot,
    vllm_patch: Mapping[str, object],
    torch_attention_meta_patch: Mapping[str, object],
    static_kda_source_digest: str,
    patched_file_hashes: Mapping[str, str],
    static_attention_backend: Mapping[str, object],
    static_attention_probe: Mapping[str, object],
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
        "cuda_toolkit": _jsonable(cuda_toolkit),
        "vllm_patch": _jsonable(vllm_patch),
        "torch_attention_meta_patch": _jsonable(torch_attention_meta_patch),
        "static_kda_source_digest": static_kda_source_digest,
        "patched_file_hashes": dict(patched_file_hashes),
        "static_attention_backend": _jsonable(static_attention_backend),
        "static_attention_probe": _jsonable(static_attention_probe),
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
        cuda_toolkit=cuda_toolkit,
        patched_file_hashes=patched_file_hashes,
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
    cuda_toolkit: Mapping[str, object] | CudaToolkitSnapshot,
    patched_file_hashes: Mapping[str, str],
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
    schema_version = envelope["schema_version"]
    if type(schema_version) is int and (
        schema_version == STATIC_ATTENTION_RUNTIME_RECEIPT_SCHEMA_VERSION
    ):
        raise RuntimeError(
            "runtime receipt schema v2 lacks a fresh static-attention "
            "forward/backward probe and requires fresh versioned reinstall"
        )
    if type(schema_version) is not int or (
        schema_version != RUNTIME_RECEIPT_SCHEMA_VERSION
    ):
        raise RuntimeError(
            f"runtime receipt schema version drift: {schema_version!r}"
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
        cuda_toolkit=cuda_toolkit,
        patched_file_hashes=patched_file_hashes,
    )
    vllm_patch = payload["vllm_patch"]
    if not isinstance(vllm_patch, dict):
        raise RuntimeError("runtime receipt vLLM patch section is malformed")
    _validate_current_vllm_state(config, vllm_patch)


def _runtime_receipt_identity(path: Path) -> tuple[int, int, int, int, int]:
    try:
        metadata = os.lstat(path)
    except OSError as error:
        raise RuntimeError(f"failed inspecting runtime receipt {path}: {error}") from error
    if stat.S_ISLNK(metadata.st_mode):
        raise RuntimeError(f"runtime receipt is an unsafe symlink: {path}")
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise RuntimeError(f"runtime receipt is unsafe: {path}")
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_nlink,
    )


def _runtime_receipt_fstat_identity(
    metadata: os.stat_result,
) -> tuple[int, int, int, int, int]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_nlink,
    )


@contextmanager
def runtime_receipt_transaction_lock(receipt_path: Path) -> Iterator[None]:
    """Hold the cooperative lock used by every project receipt writer."""

    receipt = Path(receipt_path).absolute()
    lock_path = receipt.with_name(receipt.name + ".lock")
    descriptor: int | None = None
    try:
        descriptor = os.open(
            lock_path,
            os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
        )
        opened = os.fstat(descriptor)
        current = os.lstat(lock_path)
        opened_identity = (
            opened.st_dev,
            opened.st_ino,
            opened.st_nlink,
        )
        current_identity = (
            current.st_dev,
            current.st_ino,
            current.st_nlink,
        )
        if (
            not stat.S_ISREG(opened.st_mode)
            or not stat.S_ISREG(current.st_mode)
            or opened.st_nlink != 1
            or opened_identity != current_identity
        ):
            raise RuntimeError(
                f"runtime receipt transaction lock is unsafe: {lock_path}"
            )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                f"runtime receipt transaction lock is busy: {lock_path}"
            ) from None
    except OSError as error:
        if descriptor is not None:
            os.close(descriptor)
        raise RuntimeError(
            f"runtime receipt transaction lock failed: {lock_path}: {error}"
        ) from error
    except BaseException:
        if descriptor is not None:
            os.close(descriptor)
        raise
    if descriptor is None:
        raise AssertionError("runtime receipt transaction lock descriptor is missing")
    try:
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _read_all_descriptor(descriptor: int) -> bytes:
    os.lseek(descriptor, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    while True:
        chunk = os.read(descriptor, 1024 * 1024)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def _validate_receipt_envelope_digest(
    envelope: object,
    *,
    expected_schema_version: int,
) -> Mapping[str, object]:
    if not isinstance(envelope, dict):
        raise RuntimeError("runtime receipt root is not an object")
    _require_receipt_keys(
        envelope,
        {"schema_version", "payload", "digest"},
        "envelope",
    )
    schema_version = envelope["schema_version"]
    if type(schema_version) is not int or schema_version != expected_schema_version:
        raise RuntimeError(
            "runtime receipt schema version drift: "
            f"expected {expected_schema_version}, got {schema_version!r}"
        )
    payload = envelope["payload"]
    digest = envelope["digest"]
    if not isinstance(payload, dict) or not isinstance(digest, str):
        raise RuntimeError("runtime receipt payload or digest is malformed")
    expected_digest = _canonical_digest(
        {"schema_version": schema_version, "payload": payload}
    )
    if digest != expected_digest:
        raise RuntimeError(
            f"runtime receipt digest mismatch: expected {expected_digest}, got {digest!r}"
        )
    return payload


def migrate_runtime_receipt_v1_to_v2(
    config: LingConfig,
    receipt_path: Path,
    *,
    provenance: Provenance,
    xformers_snapshot: Mapping[str, object],
    installed_inventories: Mapping[str, InstalledDistributionInventory],
    cuda_toolkit: Mapping[str, object] | CudaToolkitSnapshot,
    runtime_snapshot: Mapping[str, object],
) -> Mapping[str, object]:
    """Atomically migrate one exact legacy runtime receipt to schema v2."""

    with runtime_receipt_transaction_lock(receipt_path):
        return _migrate_runtime_receipt_v1_to_v2_locked(
            config,
            receipt_path,
            provenance=provenance,
            xformers_snapshot=xformers_snapshot,
            installed_inventories=installed_inventories,
            cuda_toolkit=cuda_toolkit,
            runtime_snapshot=runtime_snapshot,
        )


def _migrate_runtime_receipt_v1_to_v2_locked(
    config: LingConfig,
    receipt_path: Path,
    *,
    provenance: Provenance,
    xformers_snapshot: Mapping[str, object],
    installed_inventories: Mapping[str, InstalledDistributionInventory],
    cuda_toolkit: Mapping[str, object] | CudaToolkitSnapshot,
    runtime_snapshot: Mapping[str, object],
) -> Mapping[str, object]:

    path = Path(receipt_path).absolute()
    temporary = path.with_name(path.name + ".v2.tmp")
    initial_identity = _runtime_receipt_identity(path)
    source_descriptor: int | None = None
    temporary_descriptor: int | None = None
    temporary_created = False
    published = False
    try:
        source_descriptor = os.open(
            path,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        if _runtime_receipt_fstat_identity(os.fstat(source_descriptor)) != initial_identity:
            raise RuntimeError("runtime receipt source identity changed while opening")
        source_bytes = _read_all_descriptor(source_descriptor)
        if _runtime_receipt_fstat_identity(os.fstat(source_descriptor)) != initial_identity:
            raise RuntimeError("runtime receipt source identity changed while reading")
        try:
            legacy_envelope = json.loads(source_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError("legacy runtime receipt is malformed") from error
        legacy_payload = _validate_receipt_envelope_digest(
            legacy_envelope,
            expected_schema_version=LEGACY_RUNTIME_RECEIPT_SCHEMA_VERSION,
        )
        _validate_runtime_receipt_payload(
            legacy_payload,
            config,
            provenance=provenance,
            xformers_snapshot=xformers_snapshot,
            installed_inventories=installed_inventories,
            cuda_toolkit=cuda_toolkit,
            patched_file_hashes=current_static_attention_patched_file_hashes(
                config
            ),
            schema_version=LEGACY_RUNTIME_RECEIPT_SCHEMA_VERSION,
        )
        legacy_vllm_patch = legacy_payload["vllm_patch"]
        if not isinstance(legacy_vllm_patch, dict):
            raise RuntimeError("legacy runtime receipt vLLM patch is malformed")
        _validate_current_vllm_state(config, legacy_vllm_patch)
        _require_runtime_receipt_exact(
            dict(runtime_snapshot),
            _expected_runtime_snapshot(config),
            "current runtime snapshot for receipt migration",
        )

        migrated_payload = copy.deepcopy(dict(legacy_payload))
        migrated_runtime = migrated_payload.get("runtime")
        if not isinstance(migrated_runtime, dict):
            raise RuntimeError("legacy runtime receipt runtime section is malformed")
        migrated_packages = migrated_runtime.get("packages")
        if not isinstance(migrated_packages, dict):
            raise RuntimeError("legacy runtime receipt package section is malformed")
        migrated_packages["setuptools"] = SETUPTOOLS_VERSION
        migrated_payload.update(
            {
                "torch_attention_meta_patch": {
                    "relative_path": (
                        config.runtime.torch_attention_meta_relative_path
                    ),
                    "patch_sha256": (
                        config.runtime.torch_attention_meta_patch_sha256
                    ),
                    "preimage_sha256": (
                        config.runtime.torch_attention_meta_preimage_sha256
                    ),
                    "postimage_sha256": (
                        config.runtime.torch_attention_meta_postimage_sha256
                    ),
                },
                "static_kda_source_digest": (
                    config.runtime.static_kda_source_digest
                ),
                "patched_file_hashes": (
                    current_static_attention_patched_file_hashes(config)
                ),
                "static_attention_backend": dict(
                    config.runtime.static_attention_backend
                ),
            }
        )
        _validate_runtime_receipt_payload(
            migrated_payload,
            config,
            provenance=provenance,
            xformers_snapshot=xformers_snapshot,
            installed_inventories=installed_inventories,
            cuda_toolkit=cuda_toolkit,
            patched_file_hashes=current_static_attention_patched_file_hashes(
                config
            ),
            schema_version=STATIC_ATTENTION_RUNTIME_RECEIPT_SCHEMA_VERSION,
        )
        migrated_vllm_patch = migrated_payload["vllm_patch"]
        if not isinstance(migrated_vllm_patch, dict):
            raise RuntimeError("migrated runtime receipt vLLM patch is malformed")
        _validate_current_vllm_state(config, migrated_vllm_patch)

        envelope_body = {
            "schema_version": STATIC_ATTENTION_RUNTIME_RECEIPT_SCHEMA_VERSION,
            "payload": migrated_payload,
        }
        migrated_envelope: dict[str, object] = {
            **envelope_body,
            "digest": _canonical_digest(envelope_body),
        }
        encoded = (
            json.dumps(
                migrated_envelope,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
            + b"\n"
        )
        try:
            temporary_descriptor = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
                stat.S_IMODE(os.fstat(source_descriptor).st_mode),
            )
        except FileExistsError:
            raise FileExistsError(
                f"runtime receipt migration temporary already exists: {temporary}"
            ) from None
        temporary_created = True
        offset = 0
        while offset < len(encoded):
            written = os.write(temporary_descriptor, encoded[offset:])
            if written <= 0:
                raise RuntimeError("runtime receipt migration temporary write stalled")
            offset += written
        os.fsync(temporary_descriptor)

        if _runtime_receipt_identity(path) != initial_identity:
            raise RuntimeError("runtime receipt source identity changed before replace")
        current_source = _read_all_descriptor(source_descriptor)
        if (
            _runtime_receipt_fstat_identity(os.fstat(source_descriptor))
            != initial_identity
            or hashlib.sha256(current_source).digest()
            != hashlib.sha256(source_bytes).digest()
        ):
            raise RuntimeError("runtime receipt source identity changed before replace")
        temporary_identity = _runtime_receipt_fstat_identity(
            os.fstat(temporary_descriptor)
        )
        if _runtime_receipt_identity(temporary) != temporary_identity:
            raise RuntimeError("runtime receipt migration temporary identity changed")

        os.replace(temporary, path)
        published = True
        parent_descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            os.fsync(parent_descriptor)
        finally:
            os.close(parent_descriptor)
        published_payload = _validate_receipt_envelope_digest(
            json.loads(path.read_text(encoding="utf-8")),
            expected_schema_version=(
                STATIC_ATTENTION_RUNTIME_RECEIPT_SCHEMA_VERSION
            ),
        )
        _validate_runtime_receipt_payload(
            published_payload,
            config,
            provenance=provenance,
            xformers_snapshot=xformers_snapshot,
            installed_inventories=installed_inventories,
            cuda_toolkit=cuda_toolkit,
            patched_file_hashes=current_static_attention_patched_file_hashes(
                config
            ),
            schema_version=STATIC_ATTENTION_RUNTIME_RECEIPT_SCHEMA_VERSION,
        )
        return migrated_envelope
    finally:
        if temporary_descriptor is not None:
            os.close(temporary_descriptor)
        if source_descriptor is not None:
            os.close(source_descriptor)
        if temporary_created and not published and os.path.lexists(temporary):
            os.unlink(temporary)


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
        "setuptools": SETUPTOOLS_VERSION,
        "pytest": config.runtime.pytest,
        "flashinfer-python": config.runtime.flashinfer,
        "apache-tvm-ffi": config.runtime.apache_tvm_ffi,
        "tilelang": config.runtime.tilelang,
        "nvidia-cutlass-dsl": config.runtime.nvidia_cutlass_dsl,
        "nvidia-cutlass-dsl-libs-base": config.runtime.nvidia_cutlass_dsl_libs_base,
        "nvidia-cutlass-dsl-libs-core": config.runtime.nvidia_cutlass_dsl_libs_core,
        "nvidia-cutlass-dsl-libs-cu12": config.runtime.nvidia_cutlass_dsl_libs_cu12,
        "nvidia-cutlass-dsl-libs-cu13": config.runtime.nvidia_cutlass_dsl_libs_cu13,
        "protobuf": config.runtime.protobuf,
        "packaging": config.runtime.packaging,
        "pillow": config.runtime.pillow,
        "fsspec": config.runtime.fsspec,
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
        _reject_pending_runtime_artifacts(receipt_path)
        if not receipt_path.is_file():
            raise RuntimeError(
                f"required atomic runtime receipt is missing: {receipt_path}"
            )
        validate_host_compiler(config)
        cuda_toolkit = validate_cuda_toolkit(config)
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
            cuda_toolkit=cuda_toolkit,
            patched_file_hashes=current_static_attention_patched_file_hashes(
                config
            ),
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
