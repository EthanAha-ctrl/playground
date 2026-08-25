#!/usr/bin/env python3
"""Strict Ling FP8 teacher extraction into thirteen native-BF16 targets."""

from __future__ import annotations

import fcntl
import hashlib
import math
import os
import re
import shutil
import stat
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import torch
from torch import Tensor

from ling_contract import LingConfig
from ling_loss import TeacherTargets


LING_AUX_LAYERS = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25)
LING_STORAGE_PATH = Path("/dev/shm/ling-router-teacher")
LING_STORAGE_LEASE_PATH = Path("/dev/shm/ling-router-teacher.lease")
LING_ARTIFACT_WINDOWS = 2
LING_NATIVE_BF16_BYTES = 2
LING_MIN_FREE_BYTES = (
    LING_ARTIFACT_WINDOWS
    * 8_192
    * len(LING_AUX_LAYERS)
    * 1_536
    * LING_NATIVE_BF16_BYTES
)
LING_ENGINE_SHUTDOWN_TIMEOUT_SECONDS = 120
LING_PINNED_RECEIPT_DRAIN_TIMEOUT_SECONDS = 120
LING_TEACHER_KV_CACHE_BYTES = 1 << 30
LING_TEACHER_CACHE_PREPARATION_MARKER = (
    ".ling-teacher-cache-preparation-attestation"
)
_LING_TEACHER_CACHE_PREPARATION_ATTESTATION_PATTERN = re.compile(
    r"ling-teacher-prep-v1:[0-9a-f]{64}:[0-9a-f]{64}"
)
_ARTIFACT_IDENTITY_LOCK = threading.Lock()


@dataclass(frozen=True)
class _ArtifactFileIdentity:
    device: int
    inode: int
    mode: int
    uid: int
    links: int
    size: int


_OPENED_ARTIFACT_IDENTITIES: dict[
    Path,
    tuple[_ArtifactFileIdentity, _ArtifactFileIdentity],
] = {}


@dataclass(frozen=True)
class TeacherExecutionMode:
    compilation: Literal["eager", "compile"]
    cudagraph: Literal["NONE", "PIECEWISE"]

    def __post_init__(self) -> None:
        if self.compilation not in {"eager", "compile"}:
            raise ValueError(
                "Ling teacher compilation must be eager or compile, got "
                f"{self.compilation!r}"
            )
        if self.cudagraph not in {"NONE", "PIECEWISE"}:
            raise ValueError(
                "Ling teacher CUDA Graph mode must be NONE or PIECEWISE, got "
                f"{self.cudagraph!r}"
            )
        if self.compilation == "eager" and self.cudagraph != "NONE":
            raise ValueError("Ling eager teacher requires CUDA Graph NONE")


@dataclass(frozen=True)
class ResolvedTeacherExecutionMode:
    compilation: str
    cudagraph: str

    def __post_init__(self) -> None:
        if not isinstance(self.compilation, str) or not self.compilation:
            raise ValueError("resolved Ling teacher compilation must be nonempty")
        if not isinstance(self.cudagraph, str) or not self.cudagraph:
            raise ValueError("resolved Ling teacher CUDA Graph mode must be nonempty")


EAGER_BASELINE = TeacherExecutionMode("eager", "NONE")
COMPILE_ONLY = TeacherExecutionMode("compile", "NONE")
PIECEWISE = TeacherExecutionMode("compile", "PIECEWISE")
FULL = ResolvedTeacherExecutionMode("compile", "FULL")


@dataclass(frozen=True)
class TeacherArtifactStageTimings:
    identity_wall_seconds: float
    load_wall_seconds: float
    validate_wall_seconds: float
    contract_wall_seconds: float
    finite_scan_wall_seconds: float
    cleanup_wall_seconds: float
    storage_validation_wall_seconds: float
    content_attestation_wall_seconds: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "identity_wall_seconds",
            "load_wall_seconds",
            "validate_wall_seconds",
            "contract_wall_seconds",
            "finite_scan_wall_seconds",
            "cleanup_wall_seconds",
            "storage_validation_wall_seconds",
            "content_attestation_wall_seconds",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or value < 0
            ):
                raise RuntimeError(f"Ling teacher artifact {name} drift")
        for name in (
            "identity_wall_seconds",
            "load_wall_seconds",
            "validate_wall_seconds",
            "contract_wall_seconds",
            "cleanup_wall_seconds",
            "storage_validation_wall_seconds",
        ):
            if getattr(self, name) <= 0:
                raise RuntimeError(f"Ling teacher artifact {name} drift")
        if (self.finite_scan_wall_seconds > 0) == (
            self.content_attestation_wall_seconds > 0
        ):
            raise RuntimeError("Ling teacher artifact requires exactly one finite proof")


@dataclass(frozen=True)
class TeacherBatchStageTimings:
    scheduler_sleep_wall_seconds: float
    enqueue_wall_seconds: float
    wake_wall_seconds: float
    engine_wait_wall_seconds: float

    def __post_init__(self) -> None:
        for name in (
            "scheduler_sleep_wall_seconds",
            "enqueue_wall_seconds",
            "wake_wall_seconds",
            "engine_wait_wall_seconds",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or value <= 0
            ):
                raise RuntimeError(f"Ling teacher batch {name} drift")


@dataclass(frozen=True)
class TeacherArtifactValidationTimings:
    contract_wall_seconds: float
    finite_scan_wall_seconds: float
    content_attestation_wall_seconds: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "contract_wall_seconds",
            "finite_scan_wall_seconds",
            "content_attestation_wall_seconds",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or value < 0
            ):
                raise RuntimeError(f"Ling teacher artifact validation {name} drift")
        if self.contract_wall_seconds <= 0:
            raise RuntimeError("Ling teacher artifact validation contract timing drift")
        if (self.finite_scan_wall_seconds > 0) == (
            self.content_attestation_wall_seconds > 0
        ):
            raise RuntimeError(
                "Ling teacher artifact validation requires exactly one finite proof"
            )


_ARTIFACT_CONTENT_ATTESTATION_ISSUER = object()
_TARGET_FINITE_ATTESTATION_ISSUER = object()


@dataclass(frozen=True)
class TeacherArtifactContentAttestation:
    _issuer: object
    path: Path
    tensors: tuple[tuple[str, tuple[object, ...]], ...]
    gpu_validation_delta: tuple[int, int, int, int]


@dataclass(frozen=True)
class TeacherTargetFiniteAttestation:
    _issuer: object
    bindings: tuple[tuple[object, ...], ...]


def validate_teacher_mode(
    *,
    requested: TeacherExecutionMode,
    resolved: ResolvedTeacherExecutionMode,
) -> None:
    if not isinstance(requested, TeacherExecutionMode):
        raise TypeError("requested Ling teacher mode must be TeacherExecutionMode")
    if not isinstance(resolved, ResolvedTeacherExecutionMode):
        raise TypeError(
            "resolved Ling teacher mode must be ResolvedTeacherExecutionMode"
        )
    if resolved.cudagraph == "FULL":
        raise RuntimeError(
            f"Ling teacher {requested.cudagraph} request resolved to forbidden FULL"
        )
    if (
        resolved.compilation != requested.compilation
        or resolved.cudagraph != requested.cudagraph
    ):
        raise RuntimeError(
            "Ling teacher requested/resolved mode mismatch: "
            f"requested={requested.compilation}/{requested.cudagraph}, "
            f"resolved={resolved.compilation}/{resolved.cudagraph}"
        )


class LogicalTeacherRequest(Protocol):
    token_ids: Sequence[int]


class TeacherStorageLease:
    """Process-wide exclusive ownership of the fixed teacher artifact directory."""

    def __init__(self, fd: int) -> None:
        self._fd: int | None = fd

    def release(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
        except OSError as error:
            raise RuntimeError("failed to release Ling teacher storage lease") from error
        self._fd = None


def acquire_teacher_storage_lease() -> TeacherStorageLease:
    flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC
    if not hasattr(os, "O_NOFOLLOW"):
        raise RuntimeError("Ling teacher storage lease requires O_NOFOLLOW support")
    flags |= os.O_NOFOLLOW
    try:
        fd = os.open(LING_STORAGE_LEASE_PATH, flags, 0o600)
    except OSError as error:
        raise RuntimeError(
            f"failed to open Ling teacher storage lease: {LING_STORAGE_LEASE_PATH}"
        ) from error
    try:
        lease_stat = os.fstat(fd)
        if (
            not stat.S_ISREG(lease_stat.st_mode)
            or lease_stat.st_uid != os.geteuid()
            or stat.S_IMODE(lease_stat.st_mode) != 0o600
            or lease_stat.st_nlink != 1
        ):
            raise RuntimeError(
                "Ling teacher storage lease must be one owner-only regular file"
            )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Ling teacher storage is already owned") from error
    except BaseException:
        os.close(fd)
        raise
    return TeacherStorageLease(fd)


def teacher_min_free_bytes(max_request_tokens: int, hidden_size: int) -> int:
    if (
        type(max_request_tokens) is not int
        or max_request_tokens <= 0
        or type(hidden_size) is not int
        or hidden_size <= 0
    ):
        raise ValueError("Ling teacher storage dimensions must be positive integers")
    return (
        LING_ARTIFACT_WINDOWS
        * max_request_tokens
        * len(LING_AUX_LAYERS)
        * hidden_size
        * LING_NATIVE_BF16_BYTES
    )


def validate_teacher_storage(*, require_empty: bool, min_free_bytes: int) -> None:
    if type(min_free_bytes) is not int or min_free_bytes <= 0:
        raise ValueError("Ling teacher minimum free bytes must be a positive integer")
    try:
        path_stat = os.lstat(LING_STORAGE_PATH)
    except OSError as error:
        raise RuntimeError(
            "Ling teacher storage must be an existing non-symlink directory: "
            f"{LING_STORAGE_PATH}"
        ) from error
    if stat.S_ISLNK(path_stat.st_mode) or not stat.S_ISDIR(path_stat.st_mode):
        raise RuntimeError(
            "Ling teacher storage must be an existing non-symlink directory: "
            f"{LING_STORAGE_PATH}"
        )
    if (
        path_stat.st_uid != os.geteuid()
        or stat.S_IMODE(path_stat.st_mode) != 0o700
    ):
        raise RuntimeError(
            "Ling teacher storage must be one owner-private 0700 directory"
        )
    free_bytes = shutil.disk_usage(LING_STORAGE_PATH).free
    if free_bytes < min_free_bytes:
        raise RuntimeError(
            "Ling teacher storage free space is insufficient: expected at least "
            f"{min_free_bytes} bytes, got {free_bytes}"
        )
    if require_empty:
        entries = tuple(sorted(path.name for path in LING_STORAGE_PATH.iterdir()))
        if entries:
            raise RuntimeError(
                "Ling teacher storage contains stale artifacts; refusing cleanup or "
                f"fallback: {entries!r}"
            )


def _resolve_max_request_tokens(
    config: LingConfig,
    max_request_tokens: int | None,
) -> int:
    resolved = (
        config.schedule.short_tokens
        if max_request_tokens is None
        else max_request_tokens
    )
    allowed = {
        config.schedule.short_tokens,
        config.schedule.deferred_max_tokens,
    }
    if type(resolved) is not int or resolved not in allowed:
        raise ValueError(
            "Ling teacher max_request_tokens must select the exact Phase 1 or "
            f"Phase 2 window {tuple(sorted(allowed))}, got {resolved!r}"
        )
    return resolved


def _pin_teacher_triton_libdevice(config: LingConfig) -> Path:
    """Bind every teacher kernel to the receipt-pinned CUDA libdevice."""
    path = (
        config.runtime.cuda_toolkit_home
        / "nvvm"
        / "libdevice"
        / "libdevice.10.bc"
    )
    if not path.is_absolute():
        raise RuntimeError("Ling teacher CUDA libdevice path must be absolute")
    try:
        metadata = os.lstat(path)
    except OSError as error:
        raise RuntimeError(
            f"Ling teacher CUDA libdevice is unavailable: {path}"
        ) from error
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError(
            f"Ling teacher CUDA libdevice must be a real regular file: {path}"
        )
    expected = str(path)
    configured = os.environ.get("TRITON_LIBDEVICE_PATH")
    if configured is not None and configured != expected:
        raise RuntimeError(
            "Ling teacher TRITON_LIBDEVICE_PATH drift: "
            f"expected {expected!r}, got {configured!r}"
        )
    os.environ["TRITON_LIBDEVICE_PATH"] = expected
    return path


def build_teacher_engine_kwargs(
    config: LingConfig,
    *,
    max_request_tokens: int | None = None,
    mode: TeacherExecutionMode = EAGER_BASELINE,
) -> dict[str, Any]:
    if not isinstance(mode, TeacherExecutionMode):
        raise TypeError("Ling teacher mode must be TeacherExecutionMode")
    expected_layers = (*config.teacher.tap_layers, config.teacher.final_sentinel)
    if expected_layers != LING_AUX_LAYERS:
        raise RuntimeError(
            f"Ling teacher auxiliary layer drift: expected {LING_AUX_LAYERS}, "
            f"got {expected_layers}"
        )
    if (
        config.schedule.short_tokens != 8_192
        or config.schedule.deferred_max_tokens != 131_072
    ):
        raise RuntimeError(
            "Ling teacher extraction requires exact 8192/131072 token windows"
        )
    request_window = _resolve_max_request_tokens(config, max_request_tokens)
    if mode != EAGER_BASELINE and request_window != config.schedule.short_tokens:
        raise RuntimeError(
            "compiled Ling teacher gate supports only the exact 8192-token window"
        )
    engine_context = request_window + 1
    gpu_memory_utilization = (
        0.35 if request_window == config.schedule.short_tokens else 0.85
    )
    compilation_config: dict[str, object]
    if mode == EAGER_BASELINE:
        compilation_config = {
            "mode": 0,
            "cudagraph_mode": "NONE",
        }
    else:
        compilation_config = {
            "mode": 3,
            "cudagraph_mode": mode.cudagraph,
            "compile_sizes": [8_192],
            "cudagraph_capture_sizes": (
                [] if mode == COMPILE_ONLY else [8_192]
            ),
            "use_inductor_graph_partition": True,
            "inductor_compile_config": {
                "max_autotune": True,
                "coordinate_descent_tuning": False,
                "dynamic_scale_rblock": False,
                "emulate_precision_casts": True,
            },
            "pass_config": {
                "fuse_norm_quant": False,
                "fuse_act_quant": False,
            },
        }
        if mode == PIECEWISE:
            compilation_config["cudagraph_copy_inputs"] = True
            compilation_config["splitting_ops"] = [
                "vllm::unified_mla_attention_with_output"
            ]
    kwargs: dict[str, Any] = {
        "model": str(config.teacher.path),
        "trust_remote_code": True,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "dtype": "bfloat16",
        "quantization": "fp8",
        "max_model_len": engine_context,
        "max_num_batched_tokens": request_window,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enforce_eager": mode == EAGER_BASELINE,
        "compilation_config": compilation_config,
        "jit_monitor_mode": "error",
        "jit_monitor_verbose": True,
        "kernel_config": {
            "ir_op_priority": {
                "rms_norm": ["vllm_c"],
                "fused_add_rms_norm": ["vllm_c"],
            },
            "linear_backend": "triton",
            "moe_backend": "triton",
        },
        "worker_extension_cls": (
            "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
        ),
        "enable_prefix_caching": False,
        "enable_chunked_prefill": False,
        "speculative_config": {
            "method": "extract_hidden_states",
            "num_speculative_tokens": 1,
            "draft_model_config": {
                "hf_config": {
                    "eagle_aux_hidden_state_layer_ids": list(LING_AUX_LAYERS)
                }
            },
        },
        "kv_transfer_config": {
            "kv_connector": "ExampleHiddenStatesConnector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {
                "shared_storage_path": str(LING_STORAGE_PATH),
                "use_synchronization_lock": True,
                "num_writer_threads": 4,
                "enable_cross_layers_blocks": True,
            },
        },
    }
    if request_window == config.schedule.short_tokens:
        kwargs["kv_cache_memory_bytes"] = LING_TEACHER_KV_CACHE_BYTES
    return kwargs


def build_fifo_teacher_engine_kwargs(
    config: LingConfig,
    *,
    connector_config: object,
    mode: TeacherExecutionMode = COMPILE_ONLY,
) -> dict[str, Any]:
    """Build the exact production Teacher kwargs for the pinned FIFO path."""
    from ling_pinned_connector import PinnedConnectorConfig

    if not isinstance(connector_config, PinnedConnectorConfig):
        raise TypeError(
            "Ling FIFO teacher connector_config must be PinnedConnectorConfig"
        )
    if mode != COMPILE_ONLY:
        raise RuntimeError("Ling FIFO teacher requires selected COMPILE_ONLY mode")
    kwargs = build_teacher_engine_kwargs(config, mode=mode)
    kwargs["kv_transfer_config"] = {
        "kv_connector": "LingPinnedTargetConnector",
        "kv_connector_module_path": "ling_pinned_connector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "ling_pinned_target": connector_config.to_extra_config(),
            "enable_cross_layers_blocks": True,
        },
    }
    return kwargs


def _tensor_content_descriptor(tensor: Tensor) -> tuple[object, ...]:
    if not isinstance(tensor, Tensor) or tensor.device.type != "cpu":
        raise RuntimeError("Ling artifact content tensor must be on CPU")
    if not tensor.is_contiguous() or tensor.storage_offset() != 0:
        raise RuntimeError("Ling artifact content tensor layout drift")
    view = memoryview(tensor.view(torch.uint8).reshape(-1).numpy())
    return (
        tuple(tensor.shape),
        str(tensor.dtype),
        tuple(tensor.stride()),
        tensor.storage_offset(),
        len(view),
        hashlib.sha256(view).hexdigest(),
    )


def _parse_raw_tensor_content_descriptor(
    name: str,
    raw: object,
) -> tuple[object, ...]:
    if not isinstance(raw, Mapping) or set(raw) != {
        "shape",
        "dtype",
        "stride",
        "storage_offset",
        "nbytes",
        "sha256",
    }:
        raise RuntimeError(f"Ling artifact attestation tensor contract drift: {name}")
    shape = raw["shape"]
    stride = raw["stride"]
    expected_dtype = {
        "hidden_states": "torch.bfloat16",
        "token_ids": "torch.int64",
    }[name]
    if (
        not isinstance(shape, (list, tuple))
        or not shape
        or any(type(value) is not int or value <= 0 for value in shape)
        or not isinstance(stride, (list, tuple))
        or len(stride) != len(shape)
        or any(type(value) is not int or value <= 0 for value in stride)
        or raw["dtype"] != expected_dtype
        or raw["storage_offset"] != 0
        or type(raw["nbytes"]) is not int
        or raw["nbytes"] <= 0
        or not isinstance(raw["sha256"], str)
        or re.fullmatch(r"[0-9a-f]{64}", raw["sha256"]) is None
    ):
        raise RuntimeError(f"Ling artifact attestation tensor contract drift: {name}")
    element_size = 2 if name == "hidden_states" else 8
    expected_nbytes = math.prod(shape) * element_size
    expected_stride: list[int] = []
    running = 1
    for extent in reversed(shape):
        expected_stride.append(running)
        running *= extent
    if tuple(stride) != tuple(reversed(expected_stride)) or raw["nbytes"] != expected_nbytes:
        raise RuntimeError(f"Ling artifact attestation tensor contract drift: {name}")
    return (
        tuple(shape),
        raw["dtype"],
        tuple(stride),
        0,
        expected_nbytes,
        raw["sha256"],
    )


def _issue_teacher_artifact_content_attestation(
    *,
    path: Path,
    raw: object,
    gpu_validation_delta: tuple[int, int, int, int],
) -> TeacherArtifactContentAttestation:
    if not isinstance(path, Path):
        raise TypeError("Ling artifact attestation path must be Path")
    if not isinstance(raw, Mapping) or set(raw) != {
        "filename",
        "dtoh_wall_seconds",
        "content_digest_wall_seconds",
        "publish_wall_seconds",
        "tensors",
    }:
        raise RuntimeError("Ling artifact attestation schema drift")
    if raw["filename"] != str(path):
        raise RuntimeError("Ling artifact attestation filename drift")
    for name in (
        "dtoh_wall_seconds",
        "content_digest_wall_seconds",
        "publish_wall_seconds",
    ):
        value = raw[name]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or value <= 0
        ):
            raise RuntimeError(f"Ling artifact attestation {name} drift")
    tensors = raw["tensors"]
    if not isinstance(tensors, Mapping) or set(tensors) != {
        "hidden_states",
        "token_ids",
    }:
        raise RuntimeError("Ling artifact attestation tensor contract drift")
    if gpu_validation_delta not in {(1, 0, 0, 0), (0, 0, 0, 1)}:
        raise RuntimeError("Ling artifact attestation GPU validation delta drift")
    return TeacherArtifactContentAttestation(
        _issuer=_ARTIFACT_CONTENT_ATTESTATION_ISSUER,
        path=path,
        tensors=tuple(
            (name, _parse_raw_tensor_content_descriptor(name, tensors[name]))
            for name in ("hidden_states", "token_ids")
        ),
        gpu_validation_delta=gpu_validation_delta,
    )


def _validate_teacher_artifact_content_attestation(
    payload: Mapping[str, Tensor],
    *,
    path: Path,
    attestation: TeacherArtifactContentAttestation,
) -> None:
    if (
        not isinstance(attestation, TeacherArtifactContentAttestation)
        or attestation._issuer is not _ARTIFACT_CONTENT_ATTESTATION_ISSUER
        or attestation.path != path
        or attestation.gpu_validation_delta not in {(1, 0, 0, 0), (0, 0, 0, 1)}
    ):
        raise RuntimeError("Ling artifact content attestation identity drift")
    expected = dict(attestation.tensors)
    if set(expected) != {"hidden_states", "token_ids"}:
        raise RuntimeError("Ling artifact content attestation tensor schema drift")
    for name in ("hidden_states", "token_ids"):
        observed = _tensor_content_descriptor(payload[name])
        if observed[:-1] != expected[name][:-1]:
            raise RuntimeError(f"Ling artifact content tensor contract drift: {name}")
        if observed[-1] != expected[name][-1]:
            raise RuntimeError(f"Ling artifact content digest drift: {name}")


def _target_slot_binding(tensor: Tensor) -> tuple[object, ...]:
    return (
        id(tensor),
        tensor.untyped_storage().data_ptr(),
        tensor._version,
        tuple(tensor.shape),
        str(tensor.dtype),
        str(tensor.device),
        tuple(tensor.stride()),
        tensor.storage_offset(),
        tensor.numel() * tensor.element_size(),
    )


def validate_teacher_target_finite_attestation(
    targets: TeacherTargets,
    attestation: TeacherTargetFiniteAttestation,
) -> None:
    if (
        not isinstance(attestation, TeacherTargetFiniteAttestation)
        or attestation._issuer is not _TARGET_FINITE_ATTESTATION_ISSUER
    ):
        raise RuntimeError("Ling target finite attestation identity drift")
    slots = (*targets.router_inputs, targets.final_output)
    if tuple(_target_slot_binding(slot) for slot in slots) != attestation.bindings:
        raise RuntimeError("Ling target finite attestation binding drift")


def validate_teacher_artifact(
    payload: Mapping[str, Tensor],
    *,
    expected_token_ids: Sequence[int],
    hidden_size: int,
    path: Path | None = None,
    content_attestation: TeacherArtifactContentAttestation | None = None,
    target_finite_attestation_observer: Callable[
        [TeacherTargetFiniteAttestation], None
    ]
    | None = None,
    timing_observer: Callable[[TeacherArtifactValidationTimings], None] | None = None,
) -> TeacherTargets:
    if timing_observer is not None and not callable(timing_observer):
        raise TypeError("Ling teacher artifact validation timing observer must be callable")
    if target_finite_attestation_observer is not None and not callable(
        target_finite_attestation_observer
    ):
        raise TypeError("Ling teacher target finite attestation observer must be callable")
    if (path is None) != (content_attestation is None):
        raise RuntimeError(
            "Ling artifact path and content attestation must be provided together"
        )
    contract_started = time.perf_counter()
    if not isinstance(payload, Mapping) or set(payload) != {
        "hidden_states",
        "token_ids",
    }:
        keys = sorted(payload) if isinstance(payload, Mapping) else type(payload).__name__
        raise RuntimeError(f"Ling teacher artifact schema drift: {keys!r}")
    token_ids = payload["token_ids"]
    hidden_states = payload["hidden_states"]
    if not isinstance(token_ids, Tensor) or not isinstance(hidden_states, Tensor):
        raise TypeError("Ling teacher artifact values must be torch tensors")
    if token_ids.dtype is not torch.int64:
        raise TypeError(
            f"Ling teacher token_ids dtype drift: expected torch.int64, got {token_ids.dtype}"
        )
    if token_ids.device.type != "cpu":
        raise RuntimeError(
            f"Ling teacher token_ids device drift: expected cpu, got {token_ids.device}"
        )
    if token_ids.ndim != 1:
        raise RuntimeError(
            f"Ling teacher token_ids shape drift: expected 1-D, got {tuple(token_ids.shape)}"
        )
    expected_ids = tuple(expected_token_ids)
    actual_ids = tuple(token_ids.tolist())
    if actual_ids != expected_ids:
        raise RuntimeError(
            "Ling teacher token_ids value drift: expected "
            f"{expected_ids!r}, got {actual_ids!r}"
        )
    expected_shape = (len(expected_ids), len(LING_AUX_LAYERS), hidden_size)
    if tuple(hidden_states.shape) != expected_shape:
        raise RuntimeError(
            f"Ling teacher hidden_states shape drift: expected {expected_shape}, "
            f"got {tuple(hidden_states.shape)}"
        )
    if hidden_states.dtype is not torch.bfloat16:
        raise TypeError(
            "Ling teacher hidden_states dtype drift: expected torch.bfloat16, "
            f"got {hidden_states.dtype}"
        )
    if hidden_states.device.type != "cpu":
        raise RuntimeError(
            "Ling teacher hidden_states device drift: expected cpu, "
            f"got {hidden_states.device}"
        )
    contract_wall_seconds = time.perf_counter() - contract_started
    finite_scan_wall_seconds = 0.0
    content_attestation_wall_seconds = 0.0
    if content_attestation is None:
        finite_started = time.perf_counter()
        if not bool(torch.isfinite(hidden_states).all().item()):
            raise FloatingPointError("Ling teacher hidden_states contain non-finite values")
        finite_scan_wall_seconds = time.perf_counter() - finite_started
    else:
        attestation_started = time.perf_counter()
        assert path is not None
        _validate_teacher_artifact_content_attestation(
            payload,
            path=path,
            attestation=content_attestation,
        )
        content_attestation_wall_seconds = time.perf_counter() - attestation_started

    contract_started = time.perf_counter()
    slots = tuple(
        hidden_states[:, slot_index, :].clone()
        for slot_index in range(len(LING_AUX_LAYERS))
    )
    pointers = tuple(tensor.untyped_storage().data_ptr() for tensor in slots)
    if len(set(pointers)) != len(LING_AUX_LAYERS):
        raise RuntimeError("Ling teacher split target storage aliases another slot")
    targets = TeacherTargets(
        router_inputs=slots[:-1],
        final_output=slots[-1],
        token_ids=token_ids.clone(),
    )
    if target_finite_attestation_observer is not None:
        if content_attestation is None:
            raise RuntimeError(
                "Ling target finite attestation requires artifact content attestation"
            )
        target_finite_attestation_observer(
            TeacherTargetFiniteAttestation(
                _issuer=_TARGET_FINITE_ATTESTATION_ISSUER,
                bindings=tuple(_target_slot_binding(slot) for slot in slots),
            )
        )
    contract_wall_seconds += time.perf_counter() - contract_started
    if timing_observer is not None:
        timing_observer(
            TeacherArtifactValidationTimings(
                contract_wall_seconds=contract_wall_seconds,
                finite_scan_wall_seconds=finite_scan_wall_seconds,
                content_attestation_wall_seconds=content_attestation_wall_seconds,
            )
        )
    return targets


def build_teacher_cache_preparation_attestation(
    *,
    runtime_receipt_sha256: str,
    cache_identity_sha256: str,
) -> str:
    for label, digest in (
        ("runtime receipt", runtime_receipt_sha256),
        ("cache identity", cache_identity_sha256),
    ):
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise RuntimeError(
                f"Ling teacher cache preparation {label} must be one lowercase SHA-256"
            )
    return (
        "ling-teacher-prep-v1:"
        f"{runtime_receipt_sha256}:{cache_identity_sha256}"
    )


def _teacher_cache_preparation_marker_path(*, required: bool) -> Path | None:
    raw_root = os.environ.get("VLLM_CACHE_ROOT")
    if raw_root is None:
        if required:
            raise RuntimeError(
                "Ling teacher cache preparation requires an explicit VLLM_CACHE_ROOT"
            )
        return None
    root = Path(raw_root)
    if not root.is_absolute():
        raise RuntimeError("Ling teacher VLLM_CACHE_ROOT must be absolute")
    try:
        metadata = os.lstat(root)
    except FileNotFoundError as error:
        raise RuntimeError("Ling teacher VLLM_CACHE_ROOT does not exist") from error
    if not stat.S_ISDIR(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
        raise RuntimeError("Ling teacher VLLM_CACHE_ROOT must be a real directory")
    if metadata.st_uid != os.getuid():
        raise RuntimeError("Ling teacher VLLM_CACHE_ROOT must be owned by this uid")
    return root / LING_TEACHER_CACHE_PREPARATION_MARKER


def _marker_identity(path: Path) -> tuple[int, int] | None:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return None
    return metadata.st_dev, metadata.st_ino


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _create_teacher_cache_preparation_marker(attestation: str) -> tuple[Path, tuple[int, int]]:
    path = _teacher_cache_preparation_marker_path(required=True)
    assert path is not None
    if _marker_identity(path) is not None:
        raise RuntimeError("Ling teacher launch found a stale preparation marker")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) != 0o600
            or metadata.st_uid != os.getuid()
            or metadata.st_nlink != 1
        ):
            raise RuntimeError("Ling teacher preparation marker is unsafe")
        payload = (attestation + "\n").encode("ascii")
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise RuntimeError("Ling teacher preparation marker write failed")
            offset += written
        os.fsync(descriptor)
        identity = metadata.st_dev, metadata.st_ino
    except BaseException:
        os.close(descriptor)
        if _marker_identity(path) is not None:
            os.unlink(path)
            _fsync_directory(path.parent)
        raise
    os.close(descriptor)
    _fsync_directory(path.parent)
    return path, identity


def _remove_owned_teacher_cache_preparation_marker(
    path: Path,
    identity: tuple[int, int],
) -> bool:
    observed = _marker_identity(path)
    if observed is None:
        return False
    if observed != identity:
        raise RuntimeError("Ling teacher preparation marker identity was modified")
    os.unlink(path)
    _fsync_directory(path.parent)
    return True


def _build_vllm_engine(
    *,
    cache_preparation_attestation: str | None = None,
    **kwargs: Any,
):
    marker_path = _teacher_cache_preparation_marker_path(required=False)
    if marker_path is not None and _marker_identity(marker_path) is not None:
        raise RuntimeError("Ling teacher launch found a stale preparation marker")
    owned_marker: tuple[Path, tuple[int, int]] | None = None
    if cache_preparation_attestation is not None:
        if (
            not isinstance(cache_preparation_attestation, str)
            or _LING_TEACHER_CACHE_PREPARATION_ATTESTATION_PATTERN.fullmatch(
                cache_preparation_attestation
            )
            is None
        ):
            raise RuntimeError("Ling teacher cache preparation attestation is invalid")
        compilation_config = kwargs.get("compilation_config")
        compile_preparation = (
            isinstance(compilation_config, dict)
            and compilation_config.get("mode") == 3
            and kwargs.get("enforce_eager") is False
        )
        eager_oracle_preparation = (
            isinstance(compilation_config, dict)
            and compilation_config == {"mode": 0, "cudagraph_mode": "NONE"}
            and kwargs.get("enforce_eager") is True
        )
        if (
            kwargs.get("jit_monitor_mode") != "error"
            or not (compile_preparation or eager_oracle_preparation)
        ):
            raise RuntimeError(
                "Ling teacher cache preparation requires an exact compile or "
                "eager-oracle mode with jit_monitor_mode=error"
            )
        owned_marker = _create_teacher_cache_preparation_marker(
            cache_preparation_attestation
        )

    from vllm import LLM

    try:
        engine = LLM(**kwargs)
    except BaseException:
        if owned_marker is not None:
            _remove_owned_teacher_cache_preparation_marker(*owned_marker)
        raise
    if owned_marker is not None:
        if _remove_owned_teacher_cache_preparation_marker(*owned_marker):
            raise RuntimeError(
                "Ling teacher cache preparation marker was not consumed by the worker"
            )
    return engine


def _open_teacher_storage_directory() -> int:
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY
    if not hasattr(os, "O_NOFOLLOW"):
        raise RuntimeError("Ling teacher artifacts require O_NOFOLLOW support")
    flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(LING_STORAGE_PATH, flags)
    except OSError as error:
        raise RuntimeError("failed to securely open Ling teacher storage") from error
    metadata = os.fstat(descriptor)
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_uid != os.geteuid()
        or stat.S_IMODE(metadata.st_mode) != 0o700
    ):
        os.close(descriptor)
        raise RuntimeError(
            "Ling teacher storage must be one owner-private 0700 directory"
        )
    return descriptor


def _artifact_file_identity(
    descriptor: int,
    *,
    label: str,
) -> _ArtifactFileIdentity:
    metadata = os.fstat(descriptor)
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != os.geteuid()
        or stat.S_IMODE(metadata.st_mode) != 0o600
        or metadata.st_nlink != 1
    ):
        raise RuntimeError(f"Ling teacher {label} must be one owner-only regular file")
    return _ArtifactFileIdentity(
        device=metadata.st_dev,
        inode=metadata.st_ino,
        mode=metadata.st_mode,
        uid=metadata.st_uid,
        links=metadata.st_nlink,
        size=metadata.st_size,
    )


def _open_artifact_file(
    directory_descriptor: int,
    name: str,
    *,
    label: str,
) -> tuple[int, _ArtifactFileIdentity]:
    try:
        descriptor = os.open(
            name,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=directory_descriptor,
        )
    except OSError as error:
        raise RuntimeError(f"failed to securely open Ling teacher {label}") from error
    try:
        identity = _artifact_file_identity(descriptor, label=label)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor, identity


def _require_artifact_path(path: Path) -> str:
    if path.parent != LING_STORAGE_PATH or path.name in {"", ".", ".."}:
        raise RuntimeError(f"Ling teacher artifact path escaped storage: {path}")
    return path.name


def _load_hidden_artifact(path: Path) -> Mapping[str, Tensor]:
    from safetensors.torch import load_file

    name = _require_artifact_path(path)
    directory_descriptor = _open_teacher_storage_directory()
    lock_descriptor: int | None = None
    artifact_descriptor: int | None = None
    try:
        lock_descriptor, lock_identity = _open_artifact_file(
            directory_descriptor,
            name + ".lock",
            label="artifact lock",
        )
        fcntl.flock(lock_descriptor, fcntl.LOCK_SH)
        artifact_descriptor, artifact_identity = _open_artifact_file(
            directory_descriptor,
            name,
            label="artifact",
        )
        if artifact_identity.size <= 0 or artifact_identity.size > LING_MIN_FREE_BYTES:
            raise RuntimeError("Ling teacher artifact size is invalid")
        tensors = load_file(
            f"/proc/self/fd/{artifact_descriptor}",
            device="cpu",
        )
        if _artifact_file_identity(
            artifact_descriptor,
            label="artifact",
        ) != artifact_identity:
            raise RuntimeError("Ling teacher artifact inode changed while loading")
        named = os.stat(
            name,
            dir_fd=directory_descriptor,
            follow_symlinks=False,
        )
        if (named.st_dev, named.st_ino) != (
            artifact_identity.device,
            artifact_identity.inode,
        ):
            raise RuntimeError("Ling teacher artifact inode changed while loading")
        with _ARTIFACT_IDENTITY_LOCK:
            if path in _OPENED_ARTIFACT_IDENTITIES:
                raise RuntimeError("Ling teacher artifact identity was already registered")
            _OPENED_ARTIFACT_IDENTITIES[path] = (
                artifact_identity,
                lock_identity,
            )
        return tensors
    finally:
        if artifact_descriptor is not None:
            os.close(artifact_descriptor)
        if lock_descriptor is not None:
            os.close(lock_descriptor)
        os.close(directory_descriptor)


def _cleanup_hidden_artifact(path: Path) -> None:
    name = _require_artifact_path(path)
    with _ARTIFACT_IDENTITY_LOCK:
        expected = _OPENED_ARTIFACT_IDENTITIES.get(path)
    if expected is None:
        raise RuntimeError("Ling teacher artifact cleanup has no opened inode identity")
    directory_descriptor = _open_teacher_storage_directory()
    descriptors: list[int] = []
    try:
        observed: list[_ArtifactFileIdentity] = []
        for child_name, label in (
            (name, "artifact"),
            (name + ".lock", "artifact lock"),
        ):
            descriptor, identity = _open_artifact_file(
                directory_descriptor,
                child_name,
                label=label,
            )
            descriptors.append(descriptor)
            observed.append(identity)
        if tuple(observed) != expected:
            raise RuntimeError("Ling teacher artifact inode changed before cleanup")
        for child_name in (name, name + ".lock"):
            current = os.stat(
                child_name,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
            expected_identity = expected[0 if child_name == name else 1]
            if (current.st_dev, current.st_ino) != (
                expected_identity.device,
                expected_identity.inode,
            ):
                raise RuntimeError("Ling teacher artifact inode changed before unlink")
        os.unlink(name, dir_fd=directory_descriptor)
        os.unlink(name + ".lock", dir_fd=directory_descriptor)
        os.fsync(directory_descriptor)
        with _ARTIFACT_IDENTITY_LOCK:
            removed = _OPENED_ARTIFACT_IDENTITIES.pop(path, None)
        if removed != expected:
            raise RuntimeError("Ling teacher artifact identity registry drift")
    finally:
        for descriptor in descriptors:
            os.close(descriptor)
        os.close(directory_descriptor)


def _execute_teacher_batch(
    engine: Any,
    *,
    prompts: Sequence[Any],
    sampling_params: Any,
    mode: TeacherExecutionMode,
    timing_observer: Callable[[TeacherBatchStageTimings], None] | None = None,
) -> Sequence[Any]:
    del mode
    if timing_observer is not None and not callable(timing_observer):
        raise TypeError("Ling teacher batch timing observer must be callable")
    started = time.perf_counter()
    engine.sleep(level=0, mode="keep")
    scheduler_sleep_wall_seconds = time.perf_counter() - started
    try:
        started = time.perf_counter()
        request_ids = engine.enqueue(
            prompts,
            sampling_params,
            use_tqdm=False,
        )
        if (
            not isinstance(request_ids, list)
            or len(request_ids) != len(prompts)
            or any(not isinstance(request_id, str) or not request_id for request_id in request_ids)
            or len(set(request_ids)) != len(request_ids)
        ):
            raise RuntimeError(
                "Ling teacher failed to enqueue the complete request batch"
            )
        enqueue_wall_seconds = time.perf_counter() - started
    except BaseException as enqueue_error:
        try:
            engine.wake_up(tags=["scheduling"])
        except BaseException as wake_error:
            raise RuntimeError(
                "Ling teacher enqueue and scheduler resume both failed"
            ) from wake_error
        raise enqueue_error
    started = time.perf_counter()
    engine.wake_up(tags=["scheduling"])
    wake_wall_seconds = time.perf_counter() - started
    started = time.perf_counter()
    outputs = engine.wait_for_completion(use_tqdm=False)
    engine_wait_wall_seconds = time.perf_counter() - started
    if timing_observer is not None:
        timing_observer(
            TeacherBatchStageTimings(
                scheduler_sleep_wall_seconds=scheduler_sleep_wall_seconds,
                enqueue_wall_seconds=enqueue_wall_seconds,
                wake_wall_seconds=wake_wall_seconds,
                engine_wait_wall_seconds=engine_wait_wall_seconds,
            )
        )
    return outputs


def _validate_request_token_ids(
    request: LogicalTeacherRequest,
    *,
    request_index: int,
    max_tokens: int,
    vocab_size: int,
) -> tuple[int, ...]:
    try:
        raw_ids = request.token_ids
    except AttributeError as error:
        raise TypeError(
            f"Ling teacher request {request_index} does not expose token_ids"
        ) from error
    if isinstance(raw_ids, (str, bytes, Tensor)) or not isinstance(raw_ids, Sequence):
        raise TypeError(
            f"Ling teacher request {request_index} token_ids must be an integer sequence"
        )
    token_ids = tuple(raw_ids)
    if not token_ids or len(token_ids) > max_tokens:
        raise ValueError(
            f"Ling teacher request {request_index} token count must be in [1,{max_tokens}], "
            f"got {len(token_ids)}"
        )
    if any(
        type(token_id) is not int or not 0 <= token_id < vocab_size
        for token_id in token_ids
    ):
        raise TypeError(
            f"Ling teacher request {request_index} contains invalid token IDs"
        )
    return token_ids


class LingTeacher:
    """One strict vLLM teacher engine with synchronous artifact validation."""

    def __init__(
        self,
        config: LingConfig,
        *,
        engine_factory: Callable[..., Any] = _build_vllm_engine,
        artifact_loader: Callable[[Path], Mapping[str, Tensor]] = _load_hidden_artifact,
        artifact_cleanup: Callable[[Path], None] = _cleanup_hidden_artifact,
        artifact_wall_observer: Callable[
            [Callable[[], tuple[TeacherTargets, ...]]],
            tuple[TeacherTargets, ...],
        ]
        | None = None,
        storage_lease_factory: Callable[[], TeacherStorageLease] = (
            acquire_teacher_storage_lease
        ),
        max_request_tokens: int | None = None,
        mode: TeacherExecutionMode = EAGER_BASELINE,
    ) -> None:
        if artifact_wall_observer is not None and not callable(
            artifact_wall_observer
        ):
            raise TypeError("Ling teacher artifact wall observer must be callable")
        _pin_teacher_triton_libdevice(config)
        request_window = _resolve_max_request_tokens(config, max_request_tokens)
        min_free_bytes = teacher_min_free_bytes(
            request_window,
            config.teacher.hidden_size,
        )
        lease = storage_lease_factory()
        try:
            validate_teacher_storage(
                require_empty=True,
                min_free_bytes=min_free_bytes,
            )
            engine = engine_factory(
                **build_teacher_engine_kwargs(
                    config,
                    max_request_tokens=request_window,
                    mode=mode,
                )
            )
        except BaseException:
            lease.release()
            raise
        self.config = config
        self.max_request_tokens = request_window
        self.mode = mode
        self._min_free_bytes = min_free_bytes
        self._storage_lease = lease
        self._artifact_loader = artifact_loader
        self._artifact_cleanup = artifact_cleanup
        self._artifact_wall_observer = artifact_wall_observer
        self._artifact_stage_timings: TeacherArtifactStageTimings | None = None
        self._batch_stage_timings: TeacherBatchStageTimings | None = None
        self._artifact_attestation_phase: str | None = None
        self._target_finite_attestations: tuple[
            TeacherTargetFiniteAttestation, ...
        ] | None = None
        self._engine = engine
        self._engine_shutdown = False
        self._lease_released = False
        self._closed = False

    def collect(
        self,
        logical_requests: Sequence[LogicalTeacherRequest],
    ) -> tuple[TeacherTargets, ...]:
        if self._closed:
            raise RuntimeError("Ling teacher engine is closed")
        if self._target_finite_attestations is not None:
            raise RuntimeError("Ling teacher target finite attestations were not consumed")
        self._artifact_stage_timings = None
        self._batch_stage_timings = None
        if not logical_requests:
            raise ValueError("Ling teacher collect requires at least one logical request")
        token_streams = tuple(
            _validate_request_token_ids(
                request,
                request_index=index,
                max_tokens=self.max_request_tokens,
                vocab_size=self.config.teacher.vocab_size,
            )
            for index, request in enumerate(logical_requests)
        )
        total_tokens = sum(map(len, token_streams))
        if total_tokens > self.max_request_tokens:
            raise ValueError(
                "Ling teacher logical-request total token count exceeds engine "
                f"window: expected at most {self.max_request_tokens}, got {total_tokens}"
            )
        if self.mode != EAGER_BASELINE and total_tokens != self.max_request_tokens:
            raise ValueError(
                "compiled Ling teacher requires exactly 8192 total request tokens, "
                f"got {total_tokens}"
            )

        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        prompts = [
            TokensPrompt(prompt_token_ids=list(token_ids)) for token_ids in token_streams
        ]
        batch_timings: list[TeacherBatchStageTimings] = []
        outputs = _execute_teacher_batch(
            self._engine,
            prompts=prompts,
            sampling_params=SamplingParams(temperature=0.0, max_tokens=1),
            mode=self.mode,
            timing_observer=batch_timings.append,
        )
        if len(batch_timings) != 1:
            raise RuntimeError("Ling teacher batch timing observer count drift")
        self._batch_stage_timings = batch_timings[0]
        identity_started = time.perf_counter()
        if len(outputs) != len(token_streams):
            raise RuntimeError(
                "Ling teacher output count drift: expected "
                f"{len(token_streams)}, got {len(outputs)}"
            )

        artifact_identities: list[tuple[int, Any, tuple[int, ...], str, Path]] = []
        request_ids: set[str] = set()
        paths: set[Path] = set()
        for index, (output, expected_ids) in enumerate(
            zip(outputs, token_streams, strict=True)
        ):
            if tuple(output.prompt_token_ids) != expected_ids:
                raise RuntimeError(
                    f"Ling teacher request {index} output prompt token IDs drifted"
                )
            request_id = getattr(output, "request_id", None)
            if (
                not isinstance(request_id, str)
                or not request_id
                or Path(request_id).name != request_id
                or request_id in {".", ".."}
            ):
                raise RuntimeError(
                    f"Ling teacher request {index} has invalid output request ID"
                )
            if request_id in request_ids:
                raise RuntimeError(
                    f"Ling teacher output has duplicate request ID: {request_id}"
                )
            params = output.kv_transfer_params
            if not isinstance(params, dict):
                raise RuntimeError(
                    f"Ling teacher request {index} has no kv_transfer_params"
                )
            raw_path = params.get("hidden_states_path")
            if not isinstance(raw_path, str):
                raise RuntimeError(
                    f"Ling teacher request {index} has no hidden_states_path"
                )
            path = Path(raw_path)
            expected_prefix = f"{request_id}-"
            if (
                path.parent != LING_STORAGE_PATH
                or not path.name.startswith(expected_prefix)
                or re.fullmatch(
                    re.escape(request_id) + r"-[0-9a-f]{8}\.safetensors",
                    path.name,
                )
                is None
            ):
                raise RuntimeError(
                    "Ling teacher request ID/path drift: expected fixed storage, "
                    f"external ID {request_id!r}, and one 8-hex internal nonce; got {path}"
                )
            if path in paths:
                raise RuntimeError(
                    f"Ling teacher output has duplicate artifact path: {path}"
                )
            request_ids.add(request_id)
            paths.add(path)
            artifact_identities.append(
                (index, output, expected_ids, request_id, path)
            )
        identity_wall_seconds = time.perf_counter() - identity_started

        phase = self._artifact_attestation_phase

        def collect_content_attestations() -> dict[
            Path, TeacherArtifactContentAttestation
        ]:
            if phase is None:
                return {}
            replies = self._engine.collective_rpc(
                "ling_teacher_collect_artifact_attestations",
                args=(phase,),
                timeout=120,
            )
            self._artifact_attestation_phase = None
            if (
                not isinstance(replies, list)
                or len(replies) != 1
                or not isinstance(replies[0], Mapping)
                or set(replies[0]) != {
                    "phase",
                    "gpu_validation_delta",
                    "artifacts",
                }
                or replies[0]["phase"] != phase
                or not isinstance(replies[0]["artifacts"], (list, tuple))
                or len(replies[0]["artifacts"]) != len(artifact_identities)
            ):
                raise RuntimeError("Ling teacher artifact attestation RPC drift")
            delta = replies[0]["gpu_validation_delta"]
            if not isinstance(delta, (list, tuple)) or len(delta) != 4:
                raise RuntimeError("Ling teacher artifact attestation GPU delta drift")
            normalized_delta = tuple(delta)
            content_attestations: dict[
                Path, TeacherArtifactContentAttestation
            ] = {}
            for raw in replies[0]["artifacts"]:
                if not isinstance(raw, Mapping):
                    raise RuntimeError("Ling teacher artifact attestation payload drift")
                raw_filename = raw.get("filename")
                if not isinstance(raw_filename, str):
                    raise RuntimeError("Ling teacher artifact attestation filename drift")
                path = Path(raw_filename)
                if path in content_attestations:
                    raise RuntimeError("Ling teacher artifact attestation path duplicated")
                content_attestations[path] = (
                    _issue_teacher_artifact_content_attestation(
                        path=path,
                        raw=raw,
                        gpu_validation_delta=normalized_delta,
                    )
                )
            if set(content_attestations) != paths:
                raise RuntimeError("Ling teacher artifact attestation path set drift")
            return content_attestations

        observed_result: tuple[TeacherTargets, ...] | None = None
        artifact_components: tuple[
            float, float, float, float, float, float, float
        ] | None = None

        def load_validate_cleanup() -> tuple[TeacherTargets, ...]:
            nonlocal artifact_components, observed_result
            if observed_result is not None:
                raise RuntimeError(
                    "Ling teacher artifact wall observer invoked its operation twice"
                )
            validated: list[tuple[TeacherTargets, Path]] = []
            load_wall_seconds = 0.0
            validate_wall_seconds = 0.0
            contract_wall_seconds = 0.0
            finite_scan_wall_seconds = 0.0
            content_attestation_wall_seconds = 0.0
            cleanup_wall_seconds = 0.0
            target_finite_attestations: list[TeacherTargetFiniteAttestation] = []
            loaded: list[
                tuple[tuple[int, ...], Path, Mapping[str, Tensor]]
            ] = []
            for _, _, expected_ids, _, path in artifact_identities:
                started = time.perf_counter()
                payload = self._artifact_loader(path)
                load_wall_seconds += time.perf_counter() - started
                loaded.append((expected_ids, path, payload))
            validation_started = time.perf_counter()
            content_attestations = collect_content_attestations()
            for expected_ids, path, payload in loaded:
                validation_timings: list[TeacherArtifactValidationTimings] = []
                targets = validate_teacher_artifact(
                    payload,
                    expected_token_ids=expected_ids,
                    hidden_size=self.config.teacher.hidden_size,
                    path=path if content_attestations else None,
                    content_attestation=content_attestations.get(path),
                    target_finite_attestation_observer=(
                        target_finite_attestations.append
                        if content_attestations
                        else None
                    ),
                    timing_observer=validation_timings.append,
                )
                if len(validation_timings) != 1:
                    raise RuntimeError(
                        "Ling teacher artifact validation timing count drift"
                    )
                contract_wall_seconds += validation_timings[0].contract_wall_seconds
                finite_scan_wall_seconds += (
                    validation_timings[0].finite_scan_wall_seconds
                )
                content_attestation_wall_seconds += (
                    validation_timings[0].content_attestation_wall_seconds
                )
                validated.append((targets, path))
            validate_wall_seconds = time.perf_counter() - validation_started
            for _, path in validated:
                started = time.perf_counter()
                self._artifact_cleanup(path)
                cleanup_wall_seconds += time.perf_counter() - started
            observed_result = tuple(targets for targets, _ in validated)
            if content_attestations:
                if len(target_finite_attestations) != len(observed_result):
                    raise RuntimeError(
                        "Ling teacher target finite attestation count drift"
                    )
                self._target_finite_attestations = tuple(target_finite_attestations)
            artifact_components = (
                identity_wall_seconds,
                load_wall_seconds,
                validate_wall_seconds,
                contract_wall_seconds,
                finite_scan_wall_seconds,
                content_attestation_wall_seconds,
                cleanup_wall_seconds,
            )
            return observed_result

        observer = self._artifact_wall_observer
        if observer is None:
            targets = load_validate_cleanup()
        else:
            targets = observer(load_validate_cleanup)
            if observed_result is None:
                raise RuntimeError(
                    "Ling teacher artifact wall observer did not execute its operation"
                )
            if targets is not observed_result:
                raise RuntimeError(
                    "Ling teacher artifact wall observer replaced its operation result"
                )
        storage_started = time.perf_counter()
        validate_teacher_storage(
            require_empty=True,
            min_free_bytes=self._min_free_bytes,
        )
        storage_validation_wall_seconds = time.perf_counter() - storage_started
        if artifact_components is None:
            raise RuntimeError("Ling teacher artifact timing components are unavailable")
        self._artifact_stage_timings = TeacherArtifactStageTimings(
            identity_wall_seconds=artifact_components[0],
            load_wall_seconds=artifact_components[1],
            validate_wall_seconds=artifact_components[2],
            contract_wall_seconds=artifact_components[3],
            finite_scan_wall_seconds=artifact_components[4],
            cleanup_wall_seconds=artifact_components[6],
            storage_validation_wall_seconds=storage_validation_wall_seconds,
            content_attestation_wall_seconds=artifact_components[5],
        )
        return targets

    def arm_artifact_attestations(self, phase: str) -> None:
        if (
            not isinstance(phase, str)
            or re.fullmatch(r"(?:warmup|sample)-[0-9]+", phase) is None
        ):
            raise RuntimeError("Ling teacher artifact attestation phase drift")
        if self._artifact_attestation_phase is not None:
            raise RuntimeError("Ling teacher artifact attestations are already armed")
        if self._target_finite_attestations is not None:
            raise RuntimeError("Ling teacher target finite attestations were not consumed")
        self._artifact_attestation_phase = phase

    def consume_target_finite_attestations(
        self,
    ) -> tuple[TeacherTargetFiniteAttestation, ...]:
        attestations = self._target_finite_attestations
        if attestations is None:
            raise RuntimeError("Ling teacher target finite attestations are unavailable")
        self._target_finite_attestations = None
        return attestations

    def consume_batch_stage_timings(self) -> TeacherBatchStageTimings:
        timings = self._batch_stage_timings
        if timings is None:
            raise RuntimeError("Ling teacher batch stage timings are not available")
        self._batch_stage_timings = None
        return timings

    def consume_artifact_stage_timings(self) -> TeacherArtifactStageTimings:
        timings = self._artifact_stage_timings
        if timings is None:
            raise RuntimeError("Ling teacher artifact stage timings are not available")
        self._artifact_stage_timings = None
        return timings

    def close(self) -> None:
        if self._closed:
            return
        if not self._engine_shutdown:
            self._engine.llm_engine.engine_core.shutdown(
                timeout=LING_ENGINE_SHUTDOWN_TIMEOUT_SECONDS
            )
            self._engine_shutdown = True
        if not self._lease_released:
            self._storage_lease.release()
            self._lease_released = True
        self._closed = True

    def __enter__(self) -> "LingTeacher":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class LingPinnedTeacher:
    """One COMPILE_ONLY Teacher whose outputs enter the fixed pinned FIFO."""

    def __init__(
        self,
        config: LingConfig,
        *,
        connector_config: object,
        cache_preparation_attestation: str | None = None,
        engine_factory: Callable[..., Any] = _build_vllm_engine,
    ) -> None:
        from ling_pinned_connector import PinnedConnectorConfig

        if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
            raise RuntimeError(
                "Ling pinned Teacher requires VLLM_ENABLE_V1_MULTIPROCESSING=0 "
                "before engine construction"
            )
        if not isinstance(connector_config, PinnedConnectorConfig):
            raise TypeError(
                "Ling pinned Teacher connector_config must be PinnedConnectorConfig"
            )
        _pin_teacher_triton_libdevice(config)
        engine = engine_factory(
            cache_preparation_attestation=cache_preparation_attestation,
            **build_fifo_teacher_engine_kwargs(
                config,
                connector_config=connector_config,
                mode=COMPILE_ONLY,
            )
        )
        try:
            handshake = self._single_worker_rpc(
                engine,
                "ling_teacher_pinned_handshake",
            )
            if (
                not isinstance(handshake, Mapping)
                or set(handshake) != {
                    "schema_version",
                    "producer_id",
                    "d2h_ready_ipc_handles",
                }
                or handshake.get("schema_version") != 1
                or handshake.get("producer_id") != connector_config.producer_id
                or not isinstance(handshake.get("d2h_ready_ipc_handles"), list)
                or len(handshake["d2h_ready_ipc_handles"]) != 2
                or any(
                    not isinstance(value, str)
                    or re.fullmatch(r"[0-9a-f]{128}", value) is None
                    for value in handshake["d2h_ready_ipc_handles"]
                )
            ):
                raise RuntimeError("Ling pinned Teacher handshake identity drift")
        except BaseException:
            engine.llm_engine.engine_core.shutdown(
                timeout=LING_ENGINE_SHUTDOWN_TIMEOUT_SECONDS
            )
            raise
        self.config = config
        self.connector_config = connector_config
        self.handshake = dict(handshake)
        self._engine = engine
        self._closed = False

    @staticmethod
    def _single_worker_rpc(
        engine: Any,
        method: str,
        *,
        args: tuple[object, ...] = (),
    ) -> object:
        replies = engine.collective_rpc(method, args=args, timeout=120)
        if not isinstance(replies, list) or len(replies) != 1:
            raise RuntimeError(f"Ling pinned Teacher {method} RPC cardinality drift")
        return replies[0]

    @classmethod
    def _drain_pinned_connector(cls, engine: Any) -> None:
        llm_engine = getattr(engine, "llm_engine", None)
        step = getattr(llm_engine, "step", None)
        if not callable(step):
            raise RuntimeError("Ling pinned Teacher connector drain API drift")
        deadline = time.monotonic() + LING_PINNED_RECEIPT_DRAIN_TIMEOUT_SECONDS
        while True:
            outputs = step()
            if outputs != []:
                raise RuntimeError(
                    "Ling pinned Teacher connector drain produced request outputs"
                )
            ready = cls._single_worker_rpc(
                engine,
                "ling_teacher_pinned_receipt_ready",
            )
            if ready is True:
                return
            if ready is not False:
                raise RuntimeError(
                    "Ling pinned Teacher connector readiness payload drift"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("Ling pinned Teacher connector drain timed out")

    @staticmethod
    def _validate_internal_request_ids(raw: object, *, expected_count: int) -> None:
        if (
            not isinstance(raw, list)
            or len(raw) != expected_count
            or any(not isinstance(value, str) or not value for value in raw)
            or len(set(raw)) != expected_count
        ):
            raise RuntimeError("Ling pinned Teacher internal request IDs drift")

    def collect(
        self,
        arm: object,
        logical_requests: Sequence[LogicalTeacherRequest],
    ) -> dict[str, object]:
        from ling_pinned_connector import PinnedTransferArm

        if self._closed:
            raise RuntimeError("Ling pinned Teacher is closed")
        if not isinstance(arm, PinnedTransferArm):
            raise TypeError("Ling pinned Teacher collect requires PinnedTransferArm")
        if arm.producer_id != self.connector_config.producer_id:
            raise RuntimeError("Ling pinned Teacher arm producer drift")
        if (
            isinstance(logical_requests, (str, bytes, Tensor))
            or not isinstance(logical_requests, Sequence)
            or len(logical_requests) != 4
        ):
            raise RuntimeError("Ling pinned Teacher requires exactly four requests")
        token_streams = tuple(
            _validate_request_token_ids(
                request,
                request_index=index,
                max_tokens=8_192,
                vocab_size=self.config.teacher.vocab_size,
            )
            for index, request in enumerate(logical_requests)
        )
        token_tensors = tuple(
            torch.tensor(value, dtype=torch.int64) for value in token_streams
        )
        expected_arm = PinnedTransferArm.for_token_ids(
            batch_id=arm.batch_id,
            generation=arm.generation,
            producer_id=arm.producer_id,
            transfer_sequence=arm.transfer_sequence,
            request_token_ids=token_tensors,
        )
        if expected_arm != arm:
            raise RuntimeError("Ling pinned Teacher request/arm identity drift")

        armed = self._single_worker_rpc(
            self._engine,
            "ling_teacher_arm_pinned_batch",
            args=(arm.to_mapping(),),
        )
        if armed is not None:
            raise RuntimeError("Ling pinned Teacher arm RPC returned a payload")
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        outputs = _execute_teacher_batch(
            self._engine,
            prompts=[
                TokensPrompt(prompt_token_ids=list(token_ids))
                for token_ids in token_streams
            ],
            sampling_params=SamplingParams(temperature=0.0, max_tokens=1),
            mode=COMPILE_ONLY,
        )
        if len(outputs) != 4:
            raise RuntimeError("Ling pinned Teacher output count drift")
        output_ids: list[str] = []
        for index, (output, token_ids) in enumerate(
            zip(outputs, token_streams, strict=True)
        ):
            if tuple(getattr(output, "prompt_token_ids", ())) != token_ids:
                raise RuntimeError(
                    f"Ling pinned Teacher request {index} output token drift"
                )
            request_id = getattr(output, "request_id", None)
            if not isinstance(request_id, str) or not request_id:
                raise RuntimeError("Ling pinned Teacher output request ID drift")
            params = getattr(output, "kv_transfer_params", None)
            if params != {"ling_pinned_target": {"schema_version": 1}}:
                raise RuntimeError("Ling pinned Teacher output transfer metadata drift")
            output_ids.append(request_id)
        if len(set(output_ids)) != 4:
            raise RuntimeError("Ling pinned Teacher output request IDs duplicated")

        self._drain_pinned_connector(self._engine)

        receipt = self._single_worker_rpc(
            self._engine,
            "ling_teacher_consume_pinned_receipt",
        )
        if not isinstance(receipt, Mapping) or set(receipt) != {
            "schema_version",
            "arm",
            "request_ids",
        }:
            raise RuntimeError("Ling pinned Teacher receipt schema drift")
        if receipt["schema_version"] != 1:
            raise RuntimeError("Ling pinned Teacher receipt version drift")
        receipt_arm = PinnedTransferArm.from_mapping(receipt["arm"])
        self._validate_internal_request_ids(receipt["request_ids"], expected_count=4)
        if receipt_arm != arm:
            raise RuntimeError("Ling pinned Teacher receipt identity drift")
        return dict(receipt)

    def collect_span(
        self,
        arm: object,
        padded_token_ids: Sequence[int],
    ) -> dict[str, object]:
        from ling_pinned_connector import PinnedSpanTransferArm, token_ids_digest

        if self._closed:
            raise RuntimeError("Ling pinned Teacher is closed")
        if not isinstance(arm, PinnedSpanTransferArm):
            raise TypeError("Ling pinned Teacher span requires PinnedSpanTransferArm")
        if arm.producer_id != self.connector_config.producer_id:
            raise RuntimeError("Ling pinned Teacher span producer drift")
        if (
            isinstance(padded_token_ids, (str, bytes, Tensor))
            or not isinstance(padded_token_ids, Sequence)
            or len(padded_token_ids) != 8192
            or any(
                type(token_id) is not int
                or not 0 <= token_id < self.config.teacher.vocab_size
                for token_id in padded_token_ids
            )
        ):
            raise RuntimeError("Ling pinned Teacher padded span token contract drift")
        token_tensor = torch.tensor(tuple(padded_token_ids), dtype=torch.int64)
        if token_ids_digest(token_tensor) != arm.padded_token_digest:
            raise RuntimeError("Ling pinned Teacher padded span digest drift")
        armed = self._single_worker_rpc(
            self._engine,
            "ling_teacher_arm_pinned_span",
            args=(arm.to_mapping(),),
        )
        if armed is not None:
            raise RuntimeError("Ling pinned Teacher span arm RPC returned a payload")
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        outputs = _execute_teacher_batch(
            self._engine,
            prompts=[TokensPrompt(prompt_token_ids=list(padded_token_ids))],
            sampling_params=SamplingParams(temperature=0.0, max_tokens=1),
            mode=COMPILE_ONLY,
        )
        if len(outputs) != 1:
            raise RuntimeError("Ling pinned Teacher span output count drift")
        output = outputs[0]
        if tuple(getattr(output, "prompt_token_ids", ())) != tuple(padded_token_ids):
            raise RuntimeError("Ling pinned Teacher span output token drift")
        request_id = getattr(output, "request_id", None)
        if not isinstance(request_id, str) or not request_id:
            raise RuntimeError("Ling pinned Teacher span request ID drift")
        if getattr(output, "kv_transfer_params", None) != {
            "ling_pinned_target": {"schema_version": 1}
        }:
            raise RuntimeError("Ling pinned Teacher span transfer metadata drift")
        self._drain_pinned_connector(self._engine)
        receipt = self._single_worker_rpc(
            self._engine,
            "ling_teacher_consume_pinned_receipt",
        )
        if not isinstance(receipt, Mapping) or set(receipt) != {
            "schema_version",
            "arm",
            "request_ids",
        }:
            raise RuntimeError("Ling pinned Teacher span receipt schema drift")
        receipt_arm = PinnedSpanTransferArm.from_mapping(receipt["arm"])
        self._validate_internal_request_ids(receipt.get("request_ids"), expected_count=1)
        if (
            receipt.get("schema_version") != 1
            or receipt_arm != arm
        ):
            raise RuntimeError(
                "Ling pinned Teacher span receipt identity drift: "
                f"schema={receipt.get('schema_version')!r} "
                f"arm_equal={receipt_arm == arm!r} "
                f"receipt_request_ids={receipt.get('request_ids')!r} "
                f"output_request_id={request_id!r}"
            )
        return dict(receipt)

    def arm_runtime_baseline(self) -> dict[str, object]:
        if self._closed:
            raise RuntimeError("Ling pinned Teacher is closed")
        raw = self._single_worker_rpc(
            self._engine,
            "ling_teacher_arm_pinned_runtime_baseline",
        )
        if not isinstance(raw, Mapping):
            raise RuntimeError("Ling pinned Teacher runtime baseline drift")
        return dict(raw)

    def runtime_evidence(self) -> dict[str, object]:
        if self._closed:
            raise RuntimeError("Ling pinned Teacher is closed")
        raw = self._single_worker_rpc(
            self._engine,
            "ling_teacher_runtime_evidence",
        )
        if not isinstance(raw, Mapping):
            raise RuntimeError("Ling pinned Teacher runtime evidence drift")
        return dict(raw)

    def close(self) -> None:
        if self._closed:
            return
        self._engine.llm_engine.engine_core.shutdown(
            timeout=LING_ENGINE_SHUTDOWN_TIMEOUT_SECONDS
        )
        self._closed = True

    def __enter__(self) -> "LingPinnedTeacher":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
