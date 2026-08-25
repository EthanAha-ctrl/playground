#!/usr/bin/env python3
"""Fail-closed Ling teacher prefill compile and CUDA Graph gate."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Callable, Sequence

import torch

from ling_contract import LingConfig
from ling_loss import TeacherTargets
from ling_teacher import (
    COMPILE_ONLY,
    EAGER_BASELINE,
    PIECEWISE,
    ResolvedTeacherExecutionMode,
    TeacherTargetFiniteAttestation,
    TeacherExecutionMode,
    validate_teacher_target_finite_attestation,
    validate_teacher_mode,
)


LING_TEACHER_WORKLOAD_VERSION = "ling-teacher-prefill-v1"
LING_TEACHER_REQUEST_LENGTHS = (4_096, 2_048, 1_024, 1_024)
LING_TEACHER_PHYSICAL_TOKENS = 8_192
LING_TEACHER_WARMUPS = 2
LING_TEACHER_SAMPLE_COUNT = 7
LING_TEACHER_TAP_COUNT = 13
LING_TEACHER_HIDDEN_SIZE = 1_536
LING_TEACHER_PAYLOAD_BYTES = (
    LING_TEACHER_PHYSICAL_TOKENS
    * LING_TEACHER_TAP_COUNT
    * LING_TEACHER_HIDDEN_SIZE
    * 2
)
LING_TEACHER_MIN_FREE_BYTES = 1 << 30
LING_TEACHER_COMPILATION_COUNTER_FIELDS = (
    "num_models_seen",
    "num_graphs_seen",
    "num_piecewise_graphs_seen",
    "num_piecewise_capturable_graphs_seen",
    "num_backend_compilations",
    "num_gpu_runner_capture_triggers",
    "num_cudagraph_captured",
    "num_inductor_compiles",
    "num_eager_compiles",
    "num_cache_entries_updated",
    "num_compiled_artifacts_saved",
    "num_compiled_artifacts_loaded",
    "num_aot_compiles",
    "num_aot_artifacts_saved",
    "num_aot_artifacts_loaded",
    "stock_torch_compile_count",
)
LING_TEACHER_PLATFORM_ATTENTION_OPS = (
    "vllm::unified_attention_with_output",
    "vllm::unified_mla_attention_with_output",
    "vllm::mamba_mixer2",
    "vllm::mamba_mixer",
    "vllm::short_conv",
    "vllm::linear_attention",
    "vllm::qwen_gdn_attention_core",
    "vllm::gdn_attention_core_xpu",
    "vllm::olmo_hybrid_gdn_full_forward",
    "vllm::sparse_attn_indexer",
    "vllm::rocm_aiter_sparse_attn_indexer",
    "vllm::deepseek_v4_attention",
    "vllm::hpc_rope_norm_forward",
)
LING_TEACHER_MLA_ATTENTION_OPS = ("vllm::unified_mla_attention_with_output",)
_GPU_UUID_PATTERN = __import__("re").compile(
    r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)
_DIGEST_PATTERN = __import__("re").compile(r"[0-9a-f]{64}")


def _require_int(value: object, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise RuntimeError(f"{label} must be an integer >= {minimum}, got {value!r}")
    return value


def _require_digest(value: object, label: str) -> str:
    if not isinstance(value, str) or _DIGEST_PATTERN.fullmatch(value) is None:
        raise RuntimeError(f"{label} must be one lowercase SHA-256 digest")
    return value


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")


def _canonical_digest(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _mode_payload(mode: TeacherExecutionMode) -> dict[str, str]:
    return {"compilation": mode.compilation, "cudagraph": mode.cudagraph}


def _expected_synchronizations() -> tuple[str, ...]:
    phases: list[str] = []
    for index in range(LING_TEACHER_WARMUPS):
        phases.extend((f"warmup-{index}-before", f"warmup-{index}-after"))
    for index in range(LING_TEACHER_SAMPLE_COUNT):
        phases.extend((f"sample-{index}-before", f"sample-{index}-after"))
    return tuple(phases)


@dataclass(frozen=True)
class TeacherRuntimeDeltas:
    specializations: int
    graph_breaks: int
    recompiles: int
    eager_fallbacks: int
    cudagraph_captures: int
    cudagraph_replays: int

    def __post_init__(self) -> None:
        for name in (
            "specializations",
            "graph_breaks",
            "recompiles",
            "eager_fallbacks",
            "cudagraph_captures",
            "cudagraph_replays",
        ):
            _require_int(getattr(self, name), f"Ling teacher runtime delta {name}")


@dataclass(frozen=True)
class TeacherCounterDeltas:
    compilation_counter: tuple[tuple[str, int], ...]
    graph_breaks: int
    recompiles: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.compilation_counter, tuple)
            or tuple(name for name, _ in self.compilation_counter)
            != LING_TEACHER_COMPILATION_COUNTER_FIELDS
            or any(type(value) is not int or value < 0 for _, value in self.compilation_counter)
        ):
            raise RuntimeError("Ling teacher counter-delta evidence drift")
        _require_int(self.graph_breaks, "Ling teacher counter-delta graph breaks")
        _require_int(self.recompiles, "Ling teacher counter-delta recompiles")


@dataclass(frozen=True)
class TeacherProviderEvidence:
    fp8_linear: str
    fp8_moe: str
    rms_norm: tuple[str, ...]
    fused_add_rms_norm: tuple[str, ...]
    attention_ops: tuple[str, ...]
    splitting_ops: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.fp8_linear != "triton" or self.fp8_moe != "triton":
            raise RuntimeError("Ling teacher FP8 provider identity drift")
        for name, values in (
            ("rms_norm", self.rms_norm),
            ("fused_add_rms_norm", self.fused_add_rms_norm),
        ):
            if (
                not isinstance(values, tuple)
                or not values
                or any(not isinstance(value, str) or not value for value in values)
            ):
                raise RuntimeError(f"Ling teacher provider identity drift for {name}")
        for name, values in (
            ("attention_ops", self.attention_ops),
            ("splitting_ops", self.splitting_ops),
        ):
            if not isinstance(values, tuple) or any(
                not isinstance(value, str) or not value for value in values
            ):
                raise RuntimeError(f"Ling teacher provider identity drift for {name}")
        if self.rms_norm[0] != "vllm_c" or self.fused_add_rms_norm[0] != "vllm_c":
            raise RuntimeError("Ling teacher RMS provider identity drift")


@dataclass(frozen=True)
class TeacherDeviceEvidence:
    uuid: str
    total_memory_bytes: int
    free_memory_bytes: int
    used_memory_bytes: int
    compute_process_pids: tuple[int, ...]

    def __post_init__(self) -> None:
        if _GPU_UUID_PATTERN.fullmatch(self.uuid) is None:
            raise RuntimeError("Ling teacher device evidence UUID drift")
        for name in ("total_memory_bytes", "free_memory_bytes", "used_memory_bytes"):
            _require_int(getattr(self, name), f"Ling teacher device evidence {name}")
        if self.free_memory_bytes + self.used_memory_bytes != self.total_memory_bytes:
            raise RuntimeError("Ling teacher NVML memory accounting drift")
        if (
            not isinstance(self.compute_process_pids, tuple)
            or any(type(pid) is not int or pid < 1 for pid in self.compute_process_pids)
            or len(set(self.compute_process_pids)) != len(self.compute_process_pids)
        ):
            raise RuntimeError("Ling teacher compute-process evidence drift")


@dataclass(frozen=True)
class TeacherPrefillSample:
    phase: str
    index: int
    host_wall_seconds: float
    cuda_event_seconds: float
    model_execute_cuda_seconds: float
    artifact_dtoh_wall_seconds: tuple[float, ...]
    artifact_content_digest_wall_seconds: tuple[float, ...]
    artifact_publish_wall_seconds_by_artifact: tuple[float, ...]
    artifact_publish_wall_seconds: float
    scheduler_sleep_wall_seconds: float
    enqueue_wall_seconds: float
    wake_wall_seconds: float
    engine_wait_wall_seconds: float
    artifact_identity_wall_seconds: float
    artifact_load_wall_seconds: float
    artifact_validate_wall_seconds: float
    artifact_contract_wall_seconds: float
    artifact_finite_scan_wall_seconds: float
    artifact_cleanup_wall_seconds: float
    storage_validation_wall_seconds: float
    target_contract_wall_seconds: float
    target_finite_scan_wall_seconds: float
    target_digest_wall_seconds: float
    post_collect_evidence_wall_seconds: float
    post_collect_evidence_unattributed_wall_seconds: float
    unattributed_wall_seconds: float
    device_uuid: str
    engine_pid: int
    sm_clock_mhz_before: int
    sm_clock_mhz_after: int
    power_watts_before: float
    power_watts_after: float
    temperature_c_before: int
    temperature_c_after: int
    validation_delta: tuple[int, int, int, int]
    compilation_counter_delta: tuple[tuple[str, int], ...]
    dynamo_graph_break_delta: int
    dynamo_recompile_delta: int
    artifact_content_attestation_wall_seconds: float = 0.0
    target_finite_attestation_wall_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.phase not in {"warmup", "sample"}:
            raise RuntimeError("Ling teacher sample phase drift")
        _require_int(self.index, "Ling teacher sample index")
        for name in (
            "host_wall_seconds",
            "cuda_event_seconds",
            "model_execute_cuda_seconds",
            "artifact_publish_wall_seconds",
            "scheduler_sleep_wall_seconds",
            "enqueue_wall_seconds",
            "wake_wall_seconds",
            "engine_wait_wall_seconds",
            "artifact_identity_wall_seconds",
            "artifact_load_wall_seconds",
            "artifact_validate_wall_seconds",
            "artifact_contract_wall_seconds",
            "artifact_cleanup_wall_seconds",
            "storage_validation_wall_seconds",
            "target_contract_wall_seconds",
            "target_digest_wall_seconds",
            "post_collect_evidence_wall_seconds",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or value <= 0
            ):
                raise RuntimeError(f"Ling teacher sample {name} drift")
        if (
            not isinstance(
                self.post_collect_evidence_unattributed_wall_seconds,
                (int, float),
            )
            or isinstance(self.post_collect_evidence_unattributed_wall_seconds, bool)
            or not math.isfinite(
                float(self.post_collect_evidence_unattributed_wall_seconds)
            )
            or self.post_collect_evidence_unattributed_wall_seconds < 0
        ):
            raise RuntimeError("Ling teacher sample evidence accounting drift")
        for scan_name, attestation_name in (
            (
                "artifact_finite_scan_wall_seconds",
                "artifact_content_attestation_wall_seconds",
            ),
            (
                "target_finite_scan_wall_seconds",
                "target_finite_attestation_wall_seconds",
            ),
        ):
            scan = getattr(self, scan_name)
            attestation = getattr(self, attestation_name)
            if (
                not isinstance(scan, (int, float))
                or isinstance(scan, bool)
                or not math.isfinite(float(scan))
                or scan < 0
                or not isinstance(attestation, (int, float))
                or isinstance(attestation, bool)
                or not math.isfinite(float(attestation))
                or attestation < 0
                or (scan > 0) == (attestation > 0)
            ):
                raise RuntimeError(
                    f"Ling teacher sample {scan_name}/{attestation_name} drift"
                )
        for name in (
            "artifact_dtoh_wall_seconds",
            "artifact_content_digest_wall_seconds",
            "artifact_publish_wall_seconds_by_artifact",
        ):
            values = getattr(self, name)
            if (
                not isinstance(values, tuple)
                or len(values) != len(LING_TEACHER_REQUEST_LENGTHS)
                or any(
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(float(value))
                    or value <= 0
                    for value in values
                )
            ):
                raise RuntimeError(f"Ling teacher sample {name} drift")
        if not math.isclose(
            self.artifact_publish_wall_seconds,
            sum(self.artifact_publish_wall_seconds_by_artifact),
            rel_tol=0,
            abs_tol=1e-9,
        ):
            raise RuntimeError("Ling teacher sample artifact publish aggregate drift")
        if self.artifact_validate_wall_seconds + 1e-9 < (
            self.artifact_contract_wall_seconds
            + self.artifact_finite_scan_wall_seconds
            + self.artifact_content_attestation_wall_seconds
        ):
            raise RuntimeError("Ling teacher sample artifact validation accounting drift")
        accounted = sum(
            (
                self.scheduler_sleep_wall_seconds,
                self.enqueue_wall_seconds,
                self.wake_wall_seconds,
                self.engine_wait_wall_seconds,
                self.artifact_identity_wall_seconds,
                self.artifact_load_wall_seconds,
                self.artifact_validate_wall_seconds,
                self.artifact_cleanup_wall_seconds,
                self.storage_validation_wall_seconds,
            )
        )
        expected_unattributed = self.host_wall_seconds - accounted
        if (
            not isinstance(self.unattributed_wall_seconds, (int, float))
            or isinstance(self.unattributed_wall_seconds, bool)
            or not math.isfinite(float(self.unattributed_wall_seconds))
            or self.unattributed_wall_seconds < 0
            or not math.isclose(
                self.unattributed_wall_seconds,
                expected_unattributed,
                rel_tol=0,
                abs_tol=1e-6,
            )
            or self.unattributed_wall_seconds
            > max(0.05, self.host_wall_seconds * 0.05) + 1e-9
        ):
            raise RuntimeError("Ling teacher sample host-wall accounting drift")
        evidence_accounted = sum(
            (
                self.target_contract_wall_seconds,
                self.target_finite_scan_wall_seconds,
                self.target_finite_attestation_wall_seconds,
                self.target_digest_wall_seconds,
                self.post_collect_evidence_unattributed_wall_seconds,
            )
        )
        if not math.isclose(
            self.post_collect_evidence_wall_seconds,
            evidence_accounted,
            rel_tol=0,
            abs_tol=1e-6,
        ) or self.post_collect_evidence_unattributed_wall_seconds > max(
            0.05, self.post_collect_evidence_wall_seconds * 0.05
        ) + 1e-9:
            raise RuntimeError("Ling teacher sample evidence-wall accounting drift")
        if _GPU_UUID_PATTERN.fullmatch(self.device_uuid) is None:
            raise RuntimeError("Ling teacher sample UUID drift")
        _require_int(self.engine_pid, "Ling teacher sample PID", minimum=1)
        for name in (
            "sm_clock_mhz_before",
            "sm_clock_mhz_after",
            "temperature_c_before",
            "temperature_c_after",
        ):
            _require_int(getattr(self, name), f"Ling teacher sample {name}", minimum=1)
        for name in ("power_watts_before", "power_watts_after"):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or value <= 0
            ):
                raise RuntimeError(f"Ling teacher sample {name} drift")
        if (
            not isinstance(self.validation_delta, tuple)
            or len(self.validation_delta) != 4
            or any(type(value) is not int or value < 0 for value in self.validation_delta)
        ):
            raise RuntimeError("Ling teacher sample validation delta drift")
        if (
            not isinstance(self.compilation_counter_delta, tuple)
            or tuple(name for name, _ in self.compilation_counter_delta)
            != LING_TEACHER_COMPILATION_COUNTER_FIELDS
            or any(type(value) is not int or value < 0 for _, value in self.compilation_counter_delta)
        ):
            raise RuntimeError("Ling teacher sample compilation-counter delta drift")
        _require_int(self.dynamo_graph_break_delta, "Ling teacher sample graph-break delta")
        _require_int(self.dynamo_recompile_delta, "Ling teacher sample recompile delta")


@dataclass(frozen=True)
class TeacherTargetEvidence:
    request_lengths: tuple[int, ...]
    hidden_size: int
    tap_count: int
    dtype: str
    payload_bytes: int
    target_digests: tuple[str, ...]


@dataclass(frozen=True)
class TeacherTargetStageTimings:
    contract_wall_seconds: float
    finite_scan_wall_seconds: float
    digest_wall_seconds: float
    finite_attestation_wall_seconds: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "contract_wall_seconds",
            "finite_scan_wall_seconds",
            "finite_attestation_wall_seconds",
            "digest_wall_seconds",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or value < 0
            ):
                raise RuntimeError(f"Ling teacher target {name} drift")
        if self.contract_wall_seconds <= 0 or self.digest_wall_seconds <= 0:
            raise RuntimeError("Ling teacher target required timing drift")
        if (self.finite_scan_wall_seconds > 0) == (
            self.finite_attestation_wall_seconds > 0
        ):
            raise RuntimeError("Ling teacher target requires exactly one finite proof")


_TEACHER_RECEIPT_ISSUER = object()


@dataclass(frozen=True)
class TeacherPrefillEvidence:
    resolved: ResolvedTeacherExecutionMode
    specializations: int
    graph_breaks: int
    recompiles: int
    cudagraph_captures: int
    cudagraph_replays: int
    eager_fallbacks: int
    real_validations: int
    dummy_validations: int
    capture_validations: int
    replay_validations: int
    cuda_synchronizations: tuple[str, ...]
    engine_pid: int
    runtime_deltas: TeacherRuntimeDeltas | None = None
    initialization_deltas: TeacherCounterDeltas | None = None
    service_deltas: TeacherCounterDeltas | None = None
    device: TeacherDeviceEvidence | None = None
    providers: TeacherProviderEvidence | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.resolved, ResolvedTeacherExecutionMode):
            raise RuntimeError("Ling teacher resolved execution evidence is missing")
        for field in (
            "specializations",
            "graph_breaks",
            "recompiles",
            "cudagraph_captures",
            "cudagraph_replays",
            "eager_fallbacks",
            "real_validations",
            "dummy_validations",
            "capture_validations",
            "replay_validations",
        ):
            _require_int(getattr(self, field), f"Ling teacher {field}")
        if not isinstance(self.cuda_synchronizations, tuple) or any(
            not isinstance(value, str) or not value
            for value in self.cuda_synchronizations
        ):
            raise RuntimeError("Ling teacher CUDA synchronization evidence is malformed")
        _require_int(self.engine_pid, "Ling teacher engine PID", minimum=1)


@dataclass(frozen=True)
class TeacherPrefillReceipt:
    device_uuid: str
    mode: TeacherExecutionMode
    samples_seconds: tuple[float, ...]
    target_digests: tuple[str, ...]
    peak_memory_bytes: int
    total_memory_bytes: int
    physical_tokens: int
    payload_bytes: int
    workload_digest: str
    provenance_digest: str
    engine_kwargs_digest: str
    evidence: TeacherPrefillEvidence
    execution_samples: tuple[TeacherPrefillSample, ...] = ()
    _issuer: object = field(default=None, repr=False, compare=False)

    @property
    def p50_seconds(self) -> float:
        return float(median(self.samples_seconds))

    @property
    def p95_seconds(self) -> float:
        ordered = sorted(self.samples_seconds)
        position = (len(ordered) - 1) * 0.95
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return float(ordered[lower])
        fraction = position - lower
        return float(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction)

    @property
    def median_target_tokens_per_second(self) -> float:
        return self.physical_tokens / self.p50_seconds

    def __post_init__(self) -> None:
        if self._issuer is not _TEACHER_RECEIPT_ISSUER:
            raise RuntimeError(
                "Ling teacher receipt must be issued from worker runtime evidence"
            )
        validate_teacher_receipt(self)


def build_teacher_prefill_workload(config: LingConfig) -> tuple[tuple[int, ...], ...]:
    if config.teacher.hidden_size != LING_TEACHER_HIDDEN_SIZE:
        raise RuntimeError(
            "Ling teacher prefill hidden size drift: expected "
            f"{LING_TEACHER_HIDDEN_SIZE}, got {config.teacher.hidden_size}"
        )
    if config.schedule.short_tokens != LING_TEACHER_PHYSICAL_TOKENS:
        raise RuntimeError(
            "Ling teacher prefill physical-token window drift: expected "
            f"{LING_TEACHER_PHYSICAL_TOKENS}, got {config.schedule.short_tokens}"
        )
    vocab_size = _require_int(
        config.teacher.vocab_size,
        "Ling teacher vocabulary size",
        minimum=1,
    )
    streams: list[tuple[int, ...]] = []
    for stream_index, length in enumerate(LING_TEACHER_REQUEST_LENGTHS):
        state = int.from_bytes(
            hashlib.sha256(
                f"{LING_TEACHER_WORKLOAD_VERSION}:{stream_index}".encode("ascii")
            ).digest()[:8],
            "big",
        )
        values: list[int] = []
        for _ in range(length):
            state = (6_364_136_223_846_793_005 * state + 1_442_695_040_888_963_407) & (
                (1 << 64) - 1
            )
            values.append(state % vocab_size)
        streams.append(tuple(values))
    workload = tuple(streams)
    if tuple(map(len, workload)) != LING_TEACHER_REQUEST_LENGTHS:
        raise RuntimeError("Ling teacher versioned workload length drift")
    if len(set(workload)) != len(workload):
        raise RuntimeError("Ling teacher versioned workload sequences alias")
    return workload


def _tensor_digest(hasher: Any, tensor: torch.Tensor) -> None:
    contiguous = tensor.detach().cpu().contiguous()
    hasher.update(str(tuple(contiguous.shape)).encode("ascii"))
    hasher.update(str(contiguous.dtype).encode("ascii"))
    hasher.update(memoryview(contiguous.view(torch.uint8).numpy()))


def teacher_target_digests(
    targets: Sequence[TeacherTargets],
) -> tuple[str, ...]:
    return teacher_target_evidence(targets).target_digests


def teacher_target_evidence(
    targets: Sequence[TeacherTargets],
    *,
    expected_request_lengths: tuple[int, ...] | None = None,
    expected_hidden_size: int | None = None,
    finite_attestations: Sequence[TeacherTargetFiniteAttestation] | None = None,
    timing_observer: Callable[[TeacherTargetStageTimings], None] | None = None,
) -> TeacherTargetEvidence:
    if timing_observer is not None and not callable(timing_observer):
        raise TypeError("Ling teacher target timing observer must be callable")
    contract_wall_seconds = 0.0
    finite_scan_wall_seconds = 0.0
    finite_attestation_wall_seconds = 0.0
    digest_wall_seconds = 0.0
    started = time.perf_counter()
    if not isinstance(targets, Sequence) or len(targets) != 4:
        raise RuntimeError("Ling teacher digest requires exactly four target requests")
    if finite_attestations is not None and (
        not isinstance(finite_attestations, Sequence)
        or len(finite_attestations) != len(targets)
    ):
        raise RuntimeError("Ling teacher target finite attestation count drift")
    hashers = [hashlib.sha256() for _ in range(LING_TEACHER_TAP_COUNT)]
    request_lengths: list[int] = []
    hidden_size: int | None = None
    payload_bytes = 0
    contract_wall_seconds += time.perf_counter() - started
    for request_index, target in enumerate(targets):
        started = time.perf_counter()
        slots = (*target.router_inputs, target.final_output)
        if len(slots) != LING_TEACHER_TAP_COUNT:
            raise RuntimeError(
                "Ling teacher target count drift: expected 13, got "
                f"{len(slots)} for request {request_index}"
            )
        pointers: set[int] = set()
        expected_tokens = slots[0].shape[0]
        request_lengths.append(expected_tokens)
        contract_wall_seconds += time.perf_counter() - started
        if finite_attestations is not None:
            started = time.perf_counter()
            validate_teacher_target_finite_attestation(
                target, finite_attestations[request_index]
            )
            finite_attestation_wall_seconds += time.perf_counter() - started
        for slot_index, slot in enumerate(slots):
            started = time.perf_counter()
            if not isinstance(slot, torch.Tensor):
                raise TypeError("Ling teacher target slot must be a tensor")
            if slot.dtype is not torch.bfloat16:
                raise TypeError(
                    f"Ling teacher target {slot_index} must be native BF16"
                )
            if (
                slot.ndim != 2
                or slot.shape[0] != expected_tokens
                or (hidden_size is not None and slot.shape[1] != hidden_size)
            ):
                raise RuntimeError(
                    f"Ling teacher target {slot_index} shape drift: {tuple(slot.shape)}"
                )
            if hidden_size is None:
                hidden_size = int(slot.shape[1])
            pointer = slot.untyped_storage().data_ptr()
            if pointer in pointers:
                raise RuntimeError(
                    f"Ling teacher target {slot_index} aliases another slot"
                )
            pointers.add(pointer)
            payload_bytes += slot.numel() * slot.element_size()
            contract_wall_seconds += time.perf_counter() - started
            if finite_attestations is None:
                started = time.perf_counter()
                if not bool(torch.isfinite(slot).all().item()):
                    raise FloatingPointError(
                        f"Ling teacher target {slot_index} contains non-finite values"
                    )
                finite_scan_wall_seconds += time.perf_counter() - started
            started = time.perf_counter()
            _tensor_digest(hashers[slot_index], slot)
            digest_wall_seconds += time.perf_counter() - started
    started = time.perf_counter()
    actual_lengths = tuple(request_lengths)
    if (
        expected_request_lengths is not None
        and actual_lengths != expected_request_lengths
    ):
        raise RuntimeError(
            "Ling teacher target request lengths drift: "
            f"expected {expected_request_lengths}, got {actual_lengths}"
        )
    if hidden_size is None:
        raise RuntimeError("Ling teacher target hidden size is missing")
    if expected_hidden_size is not None and hidden_size != expected_hidden_size:
        raise RuntimeError(
            "Ling teacher target hidden size drift: "
            f"expected {expected_hidden_size}, got {hidden_size}"
        )
    evidence = TeacherTargetEvidence(
        request_lengths=actual_lengths,
        hidden_size=hidden_size,
        tap_count=LING_TEACHER_TAP_COUNT,
        dtype=str(torch.bfloat16),
        payload_bytes=payload_bytes,
        target_digests=tuple(hasher.hexdigest() for hasher in hashers),
    )
    contract_wall_seconds += time.perf_counter() - started
    if timing_observer is not None:
        timing_observer(
            TeacherTargetStageTimings(
                contract_wall_seconds=contract_wall_seconds,
                finite_scan_wall_seconds=finite_scan_wall_seconds,
                digest_wall_seconds=digest_wall_seconds,
                finite_attestation_wall_seconds=finite_attestation_wall_seconds,
            )
        )
    return evidence


def issue_teacher_prefill_receipt(
    *,
    device_uuid: str,
    mode: TeacherExecutionMode,
    execution_samples: tuple[TeacherPrefillSample, ...],
    target_digests: tuple[str, ...],
    peak_memory_bytes: int,
    total_memory_bytes: int,
    physical_tokens: int,
    payload_bytes: int,
    workload_digest: str,
    provenance_digest: str,
    engine_kwargs_digest: str,
    worker_runtime_evidence: dict[str, object],
) -> TeacherPrefillReceipt:
    if not isinstance(execution_samples, tuple) or len(execution_samples) != 9:
        raise RuntimeError("Ling teacher receipt issuer requires exactly nine executions")
    expected_order = tuple(
        [("warmup", index) for index in range(2)]
        + [("sample", index) for index in range(7)]
    )
    actual_order = tuple((sample.phase, sample.index) for sample in execution_samples)
    if actual_order != expected_order:
        raise RuntimeError(
            f"Ling teacher receipt execution order drift: {actual_order!r}"
        )
    if any(
        sample.device_uuid != device_uuid
        or sample.engine_pid != execution_samples[0].engine_pid
        for sample in execution_samples
    ):
        raise RuntimeError("Ling teacher receipt sample device/PID drift")
    if not isinstance(worker_runtime_evidence, dict):
        raise RuntimeError("Ling teacher worker runtime evidence is missing")
    compilation_counter = worker_runtime_evidence.get("compilation_counter")
    dynamo_counters = worker_runtime_evidence.get("dynamo_counters")
    provider_values = worker_runtime_evidence.get("providers")
    validations = worker_runtime_evidence.get("validations")
    device_values = worker_runtime_evidence.get("device")
    initialization_values = worker_runtime_evidence.get("initialization_deltas")
    service_values = worker_runtime_evidence.get("service_deltas")
    if (
        not isinstance(compilation_counter, dict)
        or set(compilation_counter) != set(LING_TEACHER_COMPILATION_COUNTER_FIELDS)
        or any(type(value) is not int or value < 0 for value in compilation_counter.values())
        or not isinstance(dynamo_counters, dict)
        or set(dynamo_counters) != {"graph_breaks", "recompiles"}
        or any(type(value) is not int or value < 0 for value in dynamo_counters.values())
        or not isinstance(provider_values, dict)
        or set(provider_values)
        != {
            "fp8_linear",
            "fp8_moe",
            "rms_norm",
            "fused_add_rms_norm",
            "attention_ops",
            "splitting_ops",
        }
        or any(
            not isinstance(provider_values[name], list)
            or not provider_values[name]
            or any(
                not isinstance(value, str) or not value
                for value in provider_values[name]
            )
            for name in (
                "rms_norm",
                "fused_add_rms_norm",
            )
        )
        or any(
            not isinstance(provider_values[name], list)
            or any(
                not isinstance(value, str) or not value
                for value in provider_values[name]
            )
            for name in ("attention_ops", "splitting_ops")
        )
        or not isinstance(validations, dict)
        or set(validations) != {"real", "dummy", "capture", "replay"}
        or any(type(value) is not int or value < 0 for value in validations.values())
        or not isinstance(device_values, dict)
        or set(device_values)
        != {
            "uuid",
            "total_memory_bytes",
            "free_memory_bytes",
            "used_memory_bytes",
            "compute_process_pids",
        }
        or not isinstance(initialization_values, dict)
        or set(initialization_values)
        != {"compilation_counter", "graph_breaks", "recompiles"}
        or not isinstance(service_values, dict)
        or set(service_values)
        != {"compilation_counter", "graph_breaks", "recompiles"}
        or any(
            not isinstance(values["compilation_counter"], dict)
            or set(values["compilation_counter"])
            != set(LING_TEACHER_COMPILATION_COUNTER_FIELDS)
            or any(
                type(value) is not int or value < 0
                for value in values["compilation_counter"].values()
            )
            or type(values["graph_breaks"]) is not int
            or values["graph_breaks"] < 0
            or type(values["recompiles"]) is not int
            or values["recompiles"] < 0
            for values in (initialization_values, service_values)
        )
    ):
        raise RuntimeError("Ling teacher worker runtime evidence schema drift")
    for sample in execution_samples:
        nonzero_counters = tuple(
            (name, value)
            for name, value in sample.compilation_counter_delta
            if value != 0
        )
        if (
            sample.dynamo_graph_break_delta != 0
            or sample.dynamo_recompile_delta != 0
            or nonzero_counters
        ):
            counter_text = ",".join(
                f"{name}={value}" for name, value in nonzero_counters
            )
            raise RuntimeError(
                "Ling teacher service execution contains dynamic runtime activity: "
                f"{sample.phase}-{sample.index} "
                f"graph_breaks={sample.dynamo_graph_break_delta} "
                f"recompiles={sample.dynamo_recompile_delta} "
                f"counters={counter_text or 'none'}"
            )
    initialization_deltas = TeacherCounterDeltas(
        compilation_counter=tuple(
            (name, initialization_values["compilation_counter"][name])
            for name in LING_TEACHER_COMPILATION_COUNTER_FIELDS
        ),
        graph_breaks=initialization_values["graph_breaks"],
        recompiles=initialization_values["recompiles"],
    )
    service_deltas = TeacherCounterDeltas(
        compilation_counter=tuple(
            (name, service_values["compilation_counter"][name])
            for name in LING_TEACHER_COMPILATION_COUNTER_FIELDS
        ),
        graph_breaks=service_values["graph_breaks"],
        recompiles=service_values["recompiles"],
    )
    absolute_compilation_counter = tuple(
        (name, compilation_counter[name])
        for name in LING_TEACHER_COMPILATION_COUNTER_FIELDS
    )
    reconstructed_compilation_counter = tuple(
        (
            name,
            dict(initialization_deltas.compilation_counter)[name]
            + dict(service_deltas.compilation_counter)[name],
        )
        for name in LING_TEACHER_COMPILATION_COUNTER_FIELDS
    )
    if absolute_compilation_counter != reconstructed_compilation_counter:
        raise RuntimeError(
            "Ling teacher process-lifetime compilation counters do not equal "
            "initialization plus service deltas"
        )
    if dynamo_counters != {
        "graph_breaks": (
            initialization_deltas.graph_breaks + service_deltas.graph_breaks
        ),
        "recompiles": (
            initialization_deltas.recompiles + service_deltas.recompiles
        ),
    }:
        raise RuntimeError(
            "Ling teacher process-lifetime Dynamo counters do not equal "
            "initialization plus service deltas"
        )
    summed_service_counters = tuple(
        (
            name,
            sum(dict(sample.compilation_counter_delta)[name] for sample in execution_samples),
        )
        for name in LING_TEACHER_COMPILATION_COUNTER_FIELDS
    )
    if service_deltas != TeacherCounterDeltas(
        compilation_counter=summed_service_counters,
        graph_breaks=sum(sample.dynamo_graph_break_delta for sample in execution_samples),
        recompiles=sum(sample.dynamo_recompile_delta for sample in execution_samples),
    ):
        raise RuntimeError("Ling teacher worker service baseline delta drift")
    observed_validation_delta = tuple(
        sum(sample.validation_delta[index] for sample in execution_samples)
        for index in range(4)
    )
    expected_validation_delta = (
        validations["real"],
        0,
        0,
        validations["replay"],
    )
    if observed_validation_delta != expected_validation_delta:
        raise RuntimeError(
            "Ling teacher worker validation delta drift: "
            f"observed={observed_validation_delta!r}, expected={expected_validation_delta!r}"
        )
    runtime_deltas = TeacherRuntimeDeltas(
        specializations=compilation_counter["num_models_seen"],
        graph_breaks=service_deltas.graph_breaks,
        recompiles=service_deltas.recompiles,
        eager_fallbacks=dict(service_deltas.compilation_counter)[
            "num_eager_compiles"
        ],
        cudagraph_captures=compilation_counter["num_cudagraph_captured"],
        cudagraph_replays=validations["replay"],
    )
    providers = TeacherProviderEvidence(
        fp8_linear=provider_values["fp8_linear"],
        fp8_moe=provider_values["fp8_moe"],
        rms_norm=tuple(provider_values["rms_norm"]),
        fused_add_rms_norm=tuple(provider_values["fused_add_rms_norm"]),
        attention_ops=tuple(provider_values["attention_ops"]),
        splitting_ops=tuple(provider_values["splitting_ops"]),
    )
    if mode == EAGER_BASELINE:
        expected_attention_ops = LING_TEACHER_PLATFORM_ATTENTION_OPS
        expected_splitting_ops: tuple[str, ...] = ()
    elif mode == COMPILE_ONLY:
        expected_attention_ops = LING_TEACHER_PLATFORM_ATTENTION_OPS
        expected_splitting_ops = LING_TEACHER_PLATFORM_ATTENTION_OPS
    else:
        expected_attention_ops = LING_TEACHER_MLA_ATTENTION_OPS
        expected_splitting_ops = LING_TEACHER_MLA_ATTENTION_OPS
    if (
        providers.attention_ops != expected_attention_ops
        or providers.splitting_ops != expected_splitting_ops
    ):
        if mode == EAGER_BASELINE:
            raise RuntimeError(
                "Ling teacher EAGER attention registry/splitting-op identity drift: "
                f"attention_ops={providers.attention_ops!r}, "
                f"splitting_ops={providers.splitting_ops!r}"
            )
        raise RuntimeError(
            "Ling teacher compiled attention registry/splitting-op identity drift: "
            f"attention_ops={providers.attention_ops!r}, "
            f"splitting_ops={providers.splitting_ops!r}"
        )
    device = TeacherDeviceEvidence(
        uuid=device_values["uuid"],
        total_memory_bytes=device_values["total_memory_bytes"],
        free_memory_bytes=device_values["free_memory_bytes"],
        used_memory_bytes=device_values["used_memory_bytes"],
        compute_process_pids=tuple(device_values["compute_process_pids"]),
    )
    if device.uuid != device_uuid:
        raise RuntimeError("Ling teacher worker device UUID drift")
    if device.compute_process_pids != (execution_samples[0].engine_pid,):
        raise RuntimeError(
            "Ling teacher GPU is not exclusive to the measured worker process"
        )
    synchronizations = tuple(
        boundary
        for sample in execution_samples
        for boundary in (
            f"{sample.phase}-{sample.index}-before",
            f"{sample.phase}-{sample.index}-after",
        )
    )
    evidence = TeacherPrefillEvidence(
        resolved=ResolvedTeacherExecutionMode(mode.compilation, mode.cudagraph),
        specializations=runtime_deltas.specializations,
        graph_breaks=runtime_deltas.graph_breaks,
        recompiles=runtime_deltas.recompiles,
        cudagraph_captures=runtime_deltas.cudagraph_captures,
        cudagraph_replays=runtime_deltas.cudagraph_replays,
        eager_fallbacks=runtime_deltas.eager_fallbacks,
        real_validations=validations["real"],
        dummy_validations=validations["dummy"],
        capture_validations=validations["capture"],
        replay_validations=validations["replay"],
        cuda_synchronizations=synchronizations,
        engine_pid=execution_samples[0].engine_pid,
        runtime_deltas=runtime_deltas,
        initialization_deltas=initialization_deltas,
        service_deltas=service_deltas,
        device=device,
        providers=providers,
    )
    return TeacherPrefillReceipt(
        device_uuid=device_uuid,
        mode=mode,
        samples_seconds=tuple(
            sample.host_wall_seconds for sample in execution_samples[2:]
        ),
        target_digests=target_digests,
        peak_memory_bytes=peak_memory_bytes,
        total_memory_bytes=total_memory_bytes,
        physical_tokens=physical_tokens,
        payload_bytes=payload_bytes,
        workload_digest=workload_digest,
        provenance_digest=provenance_digest,
        engine_kwargs_digest=engine_kwargs_digest,
        evidence=evidence,
        execution_samples=execution_samples,
        _issuer=_TEACHER_RECEIPT_ISSUER,
    )


def validate_teacher_receipt(receipt: TeacherPrefillReceipt) -> None:
    if not isinstance(receipt.device_uuid, str) or _GPU_UUID_PATTERN.fullmatch(
        receipt.device_uuid
    ) is None:
        raise RuntimeError(f"Ling teacher GPU UUID is missing or invalid: {receipt.device_uuid!r}")
    if receipt.mode not in {EAGER_BASELINE, COMPILE_ONLY, PIECEWISE}:
        raise RuntimeError(f"unsupported Ling teacher mode: {receipt.mode!r}")
    if (
        not isinstance(receipt.samples_seconds, tuple)
        or len(receipt.samples_seconds) != LING_TEACHER_SAMPLE_COUNT
        or any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or value <= 0
            for value in receipt.samples_seconds
        )
    ):
        raise RuntimeError("Ling teacher receipt requires seven finite positive samples")
    if (
        not isinstance(receipt.target_digests, tuple)
        or len(receipt.target_digests) != LING_TEACHER_TAP_COUNT
    ):
        raise RuntimeError("Ling teacher receipt requires exactly 13 target digests")
    for index, digest in enumerate(receipt.target_digests):
        _require_digest(digest, f"Ling teacher target digest {index}")
    _require_digest(receipt.workload_digest, "Ling teacher workload digest")
    _require_digest(receipt.provenance_digest, "Ling teacher provenance digest")
    _require_digest(receipt.engine_kwargs_digest, "Ling teacher engine kwargs digest")
    _require_int(receipt.peak_memory_bytes, "Ling teacher peak memory", minimum=1)
    _require_int(receipt.total_memory_bytes, "Ling teacher total memory", minimum=1)
    if receipt.peak_memory_bytes > receipt.total_memory_bytes:
        raise RuntimeError("Ling teacher peak memory exceeds physical GPU memory")
    if receipt.total_memory_bytes - receipt.peak_memory_bytes < LING_TEACHER_MIN_FREE_BYTES:
        raise RuntimeError("Ling teacher receipt leaves fewer than the required 1 GiB free")
    if receipt.physical_tokens != LING_TEACHER_PHYSICAL_TOKENS:
        raise RuntimeError("Ling teacher receipt physical-token count drift")
    if receipt.payload_bytes != LING_TEACHER_PAYLOAD_BYTES:
        raise RuntimeError("Ling teacher receipt payload byte count drift")
    evidence = receipt.evidence
    if not isinstance(evidence, TeacherPrefillEvidence):
        raise RuntimeError("Ling teacher runtime evidence is missing")
    if (
        not isinstance(receipt.execution_samples, tuple)
        or len(receipt.execution_samples) != 9
        or receipt.samples_seconds
        != tuple(sample.host_wall_seconds for sample in receipt.execution_samples[2:])
    ):
        raise RuntimeError("Ling teacher receipt typed execution samples drift")
    validate_teacher_mode(requested=receipt.mode, resolved=evidence.resolved)
    if evidence.cuda_synchronizations != _expected_synchronizations():
        raise RuntimeError("Ling teacher CUDA synchronization evidence is incomplete")
    if evidence.graph_breaks != 0:
        raise RuntimeError("Ling teacher runtime evidence contains a graph break")
    if evidence.recompiles != 0:
        raise RuntimeError("Ling teacher runtime evidence contains a recompile")
    if evidence.eager_fallbacks != 0:
        raise RuntimeError("Ling teacher runtime evidence contains an eager fallback")
    if evidence.dummy_validations < 1:
        raise RuntimeError("Ling teacher dummy output validation evidence is missing")

    def validate_issuer_binding() -> None:
        zero_service_deltas = TeacherCounterDeltas(
            compilation_counter=tuple(
                (name, 0) for name in LING_TEACHER_COMPILATION_COUNTER_FIELDS
            ),
            graph_breaks=0,
            recompiles=0,
        )
        if (
            not isinstance(evidence.runtime_deltas, TeacherRuntimeDeltas)
            or evidence.runtime_deltas
            != TeacherRuntimeDeltas(
                specializations=evidence.specializations,
                graph_breaks=evidence.graph_breaks,
                recompiles=evidence.recompiles,
                eager_fallbacks=evidence.eager_fallbacks,
                cudagraph_captures=evidence.cudagraph_captures,
                cudagraph_replays=evidence.cudagraph_replays,
            )
            or not isinstance(evidence.device, TeacherDeviceEvidence)
            or evidence.device.uuid != receipt.device_uuid
            or not isinstance(evidence.providers, TeacherProviderEvidence)
            or not isinstance(evidence.initialization_deltas, TeacherCounterDeltas)
            or evidence.service_deltas != zero_service_deltas
        ):
            raise RuntimeError(
                "Ling teacher receipt was not issued from worker runtime evidence"
            )

    if receipt.mode == EAGER_BASELINE:
        if evidence.specializations != 0 or evidence.cudagraph_captures != 0:
            raise RuntimeError("Ling eager baseline contains compiled/CUDA Graph evidence")
        if evidence.real_validations < 9:
            raise RuntimeError("Ling eager baseline did not validate every execution")
        validate_issuer_binding()
        return
    if evidence.specializations != 1:
        raise RuntimeError("Ling compiled teacher requires one static specialization")
    if receipt.mode == COMPILE_ONLY:
        if evidence.cudagraph_captures != 0 or evidence.cudagraph_replays != 0:
            raise RuntimeError("Ling COMPILE_ONLY receipt contains CUDA Graph activity")
        if evidence.real_validations < 9:
            raise RuntimeError("Ling COMPILE_ONLY did not validate every execution")
        validate_issuer_binding()
        return
    if (
        evidence.cudagraph_captures < 1
        or evidence.cudagraph_replays < 9
        or evidence.capture_validations < 1
        or evidence.replay_validations < 9
    ):
        raise RuntimeError(
            "Ling PIECEWISE receipt lacks capture, replay, or runner validation evidence"
        )
    validate_issuer_binding()


def validate_teacher_candidate(
    eager: TeacherPrefillReceipt,
    candidate: TeacherPrefillReceipt,
) -> None:
    validate_teacher_receipt(eager)
    validate_teacher_receipt(candidate)
    if eager.mode != EAGER_BASELINE:
        raise RuntimeError("Ling parity reference must be the eager baseline")
    if candidate.mode not in {COMPILE_ONLY, PIECEWISE}:
        raise RuntimeError("Ling production candidate must be statically compiled")
    if candidate.device_uuid != eager.device_uuid:
        raise RuntimeError("Ling teacher candidate GPU UUID drift")
    if candidate.workload_digest != eager.workload_digest:
        raise RuntimeError("Ling teacher candidate workload digest drift")
    if candidate.provenance_digest != eager.provenance_digest:
        raise RuntimeError("Ling teacher candidate runtime provenance digest drift")
    if candidate.target_digests != eager.target_digests:
        raise RuntimeError("Ling teacher candidate target digest drift")


def select_teacher_production_mode(
    eager: TeacherPrefillReceipt,
    compile_only: TeacherPrefillReceipt | None,
    piecewise: TeacherPrefillReceipt | None,
) -> TeacherExecutionMode:
    if compile_only is None:
        raise RuntimeError(
            f"Ling teacher {eager.device_uuid} COMPILE_ONLY receipt is required"
        )
    try:
        validate_teacher_candidate(eager, compile_only)
    except Exception as error:
        raise RuntimeError(
            f"Ling teacher {eager.device_uuid} COMPILE_ONLY gate failed"
        ) from error
    if compile_only.mode != COMPILE_ONLY:
        raise RuntimeError(
            f"Ling teacher {eager.device_uuid} COMPILE_ONLY progression mismatch"
        )
    if piecewise is None:
        raise RuntimeError(f"Ling teacher {eager.device_uuid} PIECEWISE receipt is required")
    try:
        validate_teacher_candidate(eager, piecewise)
    except Exception as error:
        raise RuntimeError(
            f"Ling teacher {eager.device_uuid} PIECEWISE gate failed"
        ) from error
    if piecewise.mode != PIECEWISE:
        raise RuntimeError(f"Ling teacher {eager.device_uuid} PIECEWISE mode mismatch")
    throughput_ratio = (
        piecewise.median_target_tokens_per_second
        / compile_only.median_target_tokens_per_second
    )
    p95_ratio = piecewise.p95_seconds / compile_only.p95_seconds
    if throughput_ratio < 1.05 or p95_ratio > 1.02:
        raise RuntimeError(
            f"Ling teacher {eager.device_uuid} PIECEWISE performance gate failed: "
            f"median throughput ratio={throughput_ratio:.6f}, "
            f"p95 latency ratio={p95_ratio:.6f}"
        )
    return PIECEWISE


def _receipt_payload(receipt: TeacherPrefillReceipt) -> dict[str, object]:
    payload = asdict(receipt)
    # The issuer is an in-memory capability, not receipt data.  Keeping it out
    # of the envelope makes direct dataclass construction unforgeable while
    # retaining a canonical, portable payload.
    payload.pop("_issuer", None)
    payload["mode"] = _mode_payload(receipt.mode)
    payload["samples_seconds"] = list(receipt.samples_seconds)
    payload["target_digests"] = list(receipt.target_digests)
    evidence = dict(payload["evidence"])
    resolved = receipt.evidence.resolved
    evidence["resolved"] = {
        "compilation": resolved.compilation,
        "cudagraph": resolved.cudagraph,
    }
    evidence["cuda_synchronizations"] = list(
        receipt.evidence.cuda_synchronizations
    )
    payload["evidence"] = evidence
    payload["p50_seconds"] = receipt.p50_seconds
    payload["p95_seconds"] = receipt.p95_seconds
    payload["median_target_tokens_per_second"] = (
        receipt.median_target_tokens_per_second
    )
    # Normalize tuples and nested dataclasses to the exact JSON value model
    # used by the immutable on-disk envelope.  Post-write equality must not
    # depend on Python-only container types.
    return json.loads(_canonical_bytes(payload).decode("ascii"))


def teacher_prefill_receipt_payload(
    receipt: TeacherPrefillReceipt,
) -> dict[str, object]:
    validate_teacher_receipt(receipt)
    return _receipt_payload(receipt)


def publish_teacher_prefill_receipt(
    receipt: TeacherPrefillReceipt,
    root: Path,
) -> Path:
    validate_teacher_receipt(receipt)
    payload = _receipt_payload(receipt)
    digest = _canonical_digest(payload)
    envelope = {"schema_version": 1, "payload": payload, "digest": digest}
    directory = Path(root) / (
        f"{receipt.mode.compilation}-{receipt.mode.cudagraph.lower()}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest}.json"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
    try:
        descriptor = os.open(path, flags, 0o600)
    except FileExistsError as error:
        raise RuntimeError(f"Ling teacher receipt is immutable and exists: {path}") from error
    try:
        contents = _canonical_bytes(envelope) + b"\n"
        written = os.write(descriptor, contents)
        if written != len(contents):
            raise RuntimeError("Ling teacher receipt write was incomplete")
        os.fsync(descriptor)
    except BaseException:
        os.close(descriptor)
        try:
            path.unlink()
        except OSError as cleanup_error:
            raise RuntimeError(
                f"Ling teacher receipt publication and rollback failed: {path}"
            ) from cleanup_error
        raise
    os.close(descriptor)
    directory_descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_descriptor)
    finally:
        os.close(directory_descriptor)
    actual = json.loads(path.read_text(encoding="ascii"))
    if actual != envelope or _canonical_digest(actual["payload"]) != actual["digest"]:
        raise RuntimeError(f"Ling teacher receipt post-write validation failed: {path}")
    return path


def load_teacher_prefill_receipt(path: Path) -> TeacherPrefillReceipt:
    """Load an immutable receipt and re-run the trusted issuer contract."""
    receipt_path = Path(path)
    envelope = json.loads(receipt_path.read_text(encoding="ascii"))
    if (
        not isinstance(envelope, dict)
        or set(envelope) != {"schema_version", "payload", "digest"}
        or envelope["schema_version"] != 1
        or not isinstance(envelope["payload"], dict)
        or not isinstance(envelope["digest"], str)
        or _DIGEST_PATTERN.fullmatch(envelope["digest"]) is None
        or _canonical_digest(envelope["payload"]) != envelope["digest"]
        or receipt_path.stem != envelope["digest"]
    ):
        raise RuntimeError(f"Ling teacher receipt envelope drift: {receipt_path}")
    return teacher_prefill_receipt_from_payload(envelope["payload"])


def teacher_prefill_receipt_from_payload(
    payload: dict[str, object],
) -> TeacherPrefillReceipt:
    """Validate a self-contained embedded receipt payload."""
    if not isinstance(payload, dict):
        raise RuntimeError("Ling teacher receipt payload drift")
    mode_payload = payload.get("mode")
    mode_by_payload = {
        ("eager", "NONE"): EAGER_BASELINE,
        ("compile", "NONE"): COMPILE_ONLY,
        ("compile", "PIECEWISE"): PIECEWISE,
    }
    if not isinstance(mode_payload, dict):
        raise RuntimeError("Ling teacher receipt mode payload drift")
    mode = mode_by_payload.get(
        (mode_payload.get("compilation"), mode_payload.get("cudagraph"))
    )
    if mode is None:
        raise RuntimeError("Ling teacher receipt mode payload drift")
    raw_samples = payload.get("execution_samples")
    raw_evidence = payload.get("evidence")
    if not isinstance(raw_samples, list) or not isinstance(raw_evidence, dict):
        raise RuntimeError("Ling teacher receipt typed evidence drift")
    samples: list[TeacherPrefillSample] = []
    for raw in raw_samples:
        if not isinstance(raw, dict):
            raise RuntimeError("Ling teacher receipt sample payload drift")
        try:
            samples.append(
                TeacherPrefillSample(
                    phase=raw["phase"],
                    index=raw["index"],
                    host_wall_seconds=raw["host_wall_seconds"],
                    cuda_event_seconds=raw["cuda_event_seconds"],
                    model_execute_cuda_seconds=raw[
                        "model_execute_cuda_seconds"
                    ],
                    artifact_dtoh_wall_seconds=tuple(
                        raw["artifact_dtoh_wall_seconds"]
                    ),
                    artifact_content_digest_wall_seconds=tuple(
                        raw["artifact_content_digest_wall_seconds"]
                    ),
                    artifact_publish_wall_seconds_by_artifact=tuple(
                        raw["artifact_publish_wall_seconds_by_artifact"]
                    ),
                    artifact_publish_wall_seconds=raw[
                        "artifact_publish_wall_seconds"
                    ],
                    scheduler_sleep_wall_seconds=raw[
                        "scheduler_sleep_wall_seconds"
                    ],
                    enqueue_wall_seconds=raw["enqueue_wall_seconds"],
                    wake_wall_seconds=raw["wake_wall_seconds"],
                    engine_wait_wall_seconds=raw["engine_wait_wall_seconds"],
                    artifact_identity_wall_seconds=raw[
                        "artifact_identity_wall_seconds"
                    ],
                    artifact_load_wall_seconds=raw["artifact_load_wall_seconds"],
                    artifact_validate_wall_seconds=raw[
                        "artifact_validate_wall_seconds"
                    ],
                    artifact_contract_wall_seconds=raw[
                        "artifact_contract_wall_seconds"
                    ],
                    artifact_finite_scan_wall_seconds=raw[
                        "artifact_finite_scan_wall_seconds"
                    ],
                    artifact_cleanup_wall_seconds=raw[
                        "artifact_cleanup_wall_seconds"
                    ],
                    storage_validation_wall_seconds=raw[
                        "storage_validation_wall_seconds"
                    ],
                    target_contract_wall_seconds=raw[
                        "target_contract_wall_seconds"
                    ],
                    target_finite_scan_wall_seconds=raw[
                        "target_finite_scan_wall_seconds"
                    ],
                    target_digest_wall_seconds=raw[
                        "target_digest_wall_seconds"
                    ],
                    post_collect_evidence_wall_seconds=raw[
                        "post_collect_evidence_wall_seconds"
                    ],
                    post_collect_evidence_unattributed_wall_seconds=raw[
                        "post_collect_evidence_unattributed_wall_seconds"
                    ],
                    unattributed_wall_seconds=raw["unattributed_wall_seconds"],
                    device_uuid=raw["device_uuid"],
                    engine_pid=raw["engine_pid"],
                    sm_clock_mhz_before=raw["sm_clock_mhz_before"],
                    sm_clock_mhz_after=raw["sm_clock_mhz_after"],
                    power_watts_before=raw["power_watts_before"],
                    power_watts_after=raw["power_watts_after"],
                    temperature_c_before=raw["temperature_c_before"],
                    temperature_c_after=raw["temperature_c_after"],
                    validation_delta=tuple(raw["validation_delta"]),
                    compilation_counter_delta=tuple(
                        (entry[0], entry[1])
                        for entry in raw["compilation_counter_delta"]
                    ),
                    dynamo_graph_break_delta=raw["dynamo_graph_break_delta"],
                    dynamo_recompile_delta=raw["dynamo_recompile_delta"],
                    artifact_content_attestation_wall_seconds=raw[
                        "artifact_content_attestation_wall_seconds"
                    ],
                    target_finite_attestation_wall_seconds=raw[
                        "target_finite_attestation_wall_seconds"
                    ],
                )
            )
        except (KeyError, TypeError, IndexError) as error:
            raise RuntimeError("Ling teacher receipt sample payload drift") from error
    raw_runtime = raw_evidence.get("runtime_deltas")
    raw_initialization = raw_evidence.get("initialization_deltas")
    raw_service = raw_evidence.get("service_deltas")
    raw_device = raw_evidence.get("device")
    raw_providers = raw_evidence.get("providers")
    if not all(
        isinstance(value, dict)
        for value in (
            raw_runtime,
            raw_initialization,
            raw_service,
            raw_device,
            raw_providers,
        )
    ):
        raise RuntimeError("Ling teacher receipt worker evidence drift")
    try:
        initialization_counter = dict(raw_initialization["compilation_counter"])
        service_counter = dict(raw_service["compilation_counter"])
        compilation_counter = {
            name: initialization_counter[name] + service_counter[name]
            for name in LING_TEACHER_COMPILATION_COUNTER_FIELDS
        }
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("Ling teacher receipt counter-delta payload drift") from error
    device = TeacherDeviceEvidence(
        uuid=raw_device["uuid"],
        total_memory_bytes=raw_device["total_memory_bytes"],
        free_memory_bytes=raw_device["free_memory_bytes"],
        used_memory_bytes=raw_device["used_memory_bytes"],
        compute_process_pids=tuple(raw_device["compute_process_pids"]),
    )
    worker_runtime = {
        "compilation_counter": compilation_counter,
        "dynamo_counters": {
            "graph_breaks": (
                raw_initialization["graph_breaks"] + raw_service["graph_breaks"]
            ),
            "recompiles": (
                raw_initialization["recompiles"] + raw_service["recompiles"]
            ),
        },
        "initialization_deltas": {
            "compilation_counter": initialization_counter,
            "graph_breaks": raw_initialization["graph_breaks"],
            "recompiles": raw_initialization["recompiles"],
        },
        "service_deltas": {
            "compilation_counter": service_counter,
            "graph_breaks": raw_service["graph_breaks"],
            "recompiles": raw_service["recompiles"],
        },
        "providers": {
            "fp8_linear": raw_providers["fp8_linear"],
            "fp8_moe": raw_providers["fp8_moe"],
            "rms_norm": list(raw_providers["rms_norm"]),
            "fused_add_rms_norm": list(raw_providers["fused_add_rms_norm"]),
            "attention_ops": list(raw_providers["attention_ops"]),
            "splitting_ops": list(raw_providers["splitting_ops"]),
        },
        "validations": {
            name: raw_evidence[f"{name}_validations"]
            for name in ("real", "dummy", "capture", "replay")
        },
        "device": {
            "uuid": raw_device["uuid"],
            "total_memory_bytes": raw_device["total_memory_bytes"],
            "free_memory_bytes": raw_device["free_memory_bytes"],
            "used_memory_bytes": raw_device["used_memory_bytes"],
            "compute_process_pids": list(raw_device["compute_process_pids"]),
        },
    }
    try:
        receipt = issue_teacher_prefill_receipt(
            device_uuid=payload["device_uuid"],
            mode=mode,
            execution_samples=tuple(samples),
            target_digests=tuple(payload["target_digests"]),
            peak_memory_bytes=payload["peak_memory_bytes"],
            total_memory_bytes=payload["total_memory_bytes"],
            physical_tokens=payload["physical_tokens"],
            payload_bytes=payload["payload_bytes"],
            workload_digest=payload["workload_digest"],
            provenance_digest=payload["provenance_digest"],
            engine_kwargs_digest=payload["engine_kwargs_digest"],
            worker_runtime_evidence=worker_runtime,
        )
    except (KeyError, TypeError, IndexError) as error:
        raise RuntimeError("Ling teacher receipt payload drift") from error
    if _receipt_payload(receipt) != payload:
        raise RuntimeError("Ling teacher receipt canonical payload drift")
    return receipt


def _ling_teacher_device_telemetry(device_uuid: str) -> dict[str, object]:
    if not isinstance(device_uuid, str) or not device_uuid.startswith("GPU-"):
        raise RuntimeError("Ling teacher telemetry device UUID is invalid")
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(device_uuid)
        actual_uuid = str(pynvml.nvmlDeviceGetUUID(handle))
        if actual_uuid != device_uuid:
            raise RuntimeError(
                "Ling teacher NVML telemetry UUID drift: "
                f"expected {device_uuid}, got {actual_uuid}"
            )
        sm_clock_mhz = pynvml.nvmlDeviceGetClockInfo(
            handle, pynvml.NVML_CLOCK_SM
        )
        power_milliwatts = pynvml.nvmlDeviceGetPowerUsage(handle)
        temperature_c = pynvml.nvmlDeviceGetTemperature(
            handle, pynvml.NVML_TEMPERATURE_GPU
        )
    finally:
        pynvml.nvmlShutdown()
    if (
        type(sm_clock_mhz) is not int
        or sm_clock_mhz < 1
        or type(power_milliwatts) is not int
        or power_milliwatts < 1
        or type(temperature_c) is not int
        or temperature_c < 1
    ):
        raise RuntimeError("Ling teacher NVML telemetry value drift")
    return {
        "device_uuid": device_uuid,
        "sm_clock_mhz": sm_clock_mhz,
        "power_watts": power_milliwatts / 1_000.0,
        "temperature_c": temperature_c,
    }


def _ling_teacher_nvml_device_evidence(device_uuid: str) -> dict[str, object]:
    """Prove memory accounting and exclusive ownership from the CUDA worker."""
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(device_uuid)
        actual_uuid = str(pynvml.nvmlDeviceGetUUID(handle))
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        process_reader = getattr(
            pynvml,
            "nvmlDeviceGetComputeRunningProcesses_v3",
            getattr(pynvml, "nvmlDeviceGetComputeRunningProcesses_v2", None),
        )
        if process_reader is None:
            raise RuntimeError("Ling teacher NVML compute-process API is unavailable")
        processes = process_reader(handle)
    finally:
        pynvml.nvmlShutdown()
    process_pids = tuple(sorted(process.pid for process in processes))
    if (
        actual_uuid != device_uuid
        or type(memory.total) is not int
        or type(memory.free) is not int
        or type(memory.used) is not int
        or memory.total < 1
        or memory.free < 0
        or memory.used < 0
        or memory.free + memory.used != memory.total
        or any(type(pid) is not int or pid < 1 for pid in process_pids)
        or process_pids != (os.getpid(),)
    ):
        raise RuntimeError(
            "Ling teacher NVML exclusivity/memory evidence drift: "
            f"uuid={actual_uuid!r}, pids={process_pids!r}"
        )
    return {
        "uuid": actual_uuid,
        "total_memory_bytes": memory.total,
        "free_memory_bytes": memory.free,
        "used_memory_bytes": memory.used,
        "compute_process_pids": list(process_pids),
    }


def _ling_teacher_dynamo_counters() -> dict[str, int]:
    """Read Dynamo's process-local counters without inventing zero evidence."""
    from collections.abc import Mapping
    from torch._dynamo.utils import counters

    if not isinstance(counters, Mapping):
        raise RuntimeError("Ling teacher Dynamo counter registry drift")
    totals: dict[str, int] = {}
    for output_name, group_name in (
        ("graph_breaks", "graph_break"),
        ("recompiles", "recompiles"),
    ):
        group = counters.get(group_name, {})
        if not isinstance(group, Mapping):
            raise RuntimeError(
                f"Ling teacher Dynamo counter group drift: {group_name}"
            )
        total = 0
        for key, value in group.items():
            if not isinstance(key, str) or type(value) is not int or value < 0:
                raise RuntimeError(
                    f"Ling teacher Dynamo counter drift: {group_name}.{key!r}={value!r}"
                )
            total += value
        totals[output_name] = total
    return totals


def _ling_teacher_runtime_snapshot() -> dict[str, object]:
    """Return worker-owned counters used to derive every service delta."""
    from vllm.compilation.counter import compilation_counter

    compilation_values: dict[str, int] = {}
    for field_name in LING_TEACHER_COMPILATION_COUNTER_FIELDS:
        value = getattr(compilation_counter, field_name, None)
        if type(value) is not int or value < 0:
            raise RuntimeError(
                f"Ling teacher compilation counter drift for {field_name}: {value!r}"
            )
        compilation_values[field_name] = value
    dynamo = _ling_teacher_dynamo_counters()
    return {
        "compilation_counter": compilation_values,
        "dynamo_graph_breaks": dynamo["graph_breaks"],
        "dynamo_recompiles": dynamo["recompiles"],
    }


def _ling_teacher_runtime_snapshot_delta(
    start: dict[str, object], end: dict[str, object]
) -> dict[str, object]:
    start_counter = start.get("compilation_counter")
    end_counter = end.get("compilation_counter")
    if not isinstance(start_counter, dict) or not isinstance(end_counter, dict):
        raise RuntimeError("Ling teacher runtime baseline counter schema drift")
    counter_delta: dict[str, int] = {}
    for name in LING_TEACHER_COMPILATION_COUNTER_FIELDS:
        before, after = start_counter.get(name), end_counter.get(name)
        if type(before) is not int or type(after) is not int or after < before:
            raise RuntimeError(f"Ling teacher runtime baseline counter regression: {name}")
        counter_delta[name] = after - before
    graph_before, graph_after = start.get("dynamo_graph_breaks"), end.get(
        "dynamo_graph_breaks"
    )
    recompile_before, recompile_after = start.get("dynamo_recompiles"), end.get(
        "dynamo_recompiles"
    )
    if (
        type(graph_before) is not int
        or type(graph_after) is not int
        or graph_after < graph_before
        or type(recompile_before) is not int
        or type(recompile_after) is not int
        or recompile_after < recompile_before
    ):
        raise RuntimeError("Ling teacher runtime baseline Dynamo counter regression")
    return {
        "compilation_counter": counter_delta,
        "graph_breaks": graph_after - graph_before,
        "recompiles": recompile_after - recompile_before,
    }


_LING_TEACHER_PROCESS_START_RUNTIME_SNAPSHOT = _ling_teacher_runtime_snapshot()


def _ling_teacher_consume_artifact_attestations(
    expected_count: int,
) -> tuple[dict[str, object], ...]:
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    connector = get_kv_transfer_group()
    consume = getattr(connector, "consume_ling_artifact_attestations", None)
    if not callable(consume):
        raise RuntimeError("Ling teacher connector artifact attestation API is missing")
    attestations = consume(expected_count=expected_count)
    if (
        not isinstance(attestations, tuple)
        or len(attestations) != expected_count
        or any(
            not isinstance(item, dict)
            or set(item) != {
                "filename",
                "dtoh_wall_seconds",
                "content_digest_wall_seconds",
                "publish_wall_seconds",
                "tensors",
            }
            or not isinstance(item["filename"], str)
            or not item["filename"]
            or not isinstance(item["tensors"], dict)
            or set(item["tensors"]) != {"hidden_states", "token_ids"}
            or any(
                not isinstance(item[name], (int, float))
                or isinstance(item[name], bool)
                or not math.isfinite(float(item[name]))
                or item[name] <= 0
                for name in (
                    "dtoh_wall_seconds",
                    "content_digest_wall_seconds",
                    "publish_wall_seconds",
                )
            )
            for item in attestations
        )
    ):
        raise RuntimeError("Ling teacher connector artifact attestation payload drift")
    if len({item["filename"] for item in attestations}) != expected_count:
        raise RuntimeError("Ling teacher connector artifact filenames are not unique")
    return attestations


def _ling_teacher_pinned_connector():
    from ling_pinned_connector import LingPinnedTargetConnector
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    connector = get_kv_transfer_group()
    if type(connector) is not LingPinnedTargetConnector:
        raise RuntimeError(
            "Ling pinned teacher connector type drift: "
            f"expected LingPinnedTargetConnector, got {type(connector)!r}"
        )
    return connector


class LingTeacherWorkerExtension:
    """Worker RPC surface for exact Task 3 runtime evidence."""

    def ling_teacher_pinned_handshake(self) -> dict[str, object]:
        return _ling_teacher_pinned_connector().pinned_handshake()

    def ling_teacher_arm_pinned_batch(self, raw: object) -> None:
        _ling_teacher_pinned_connector().arm_pinned_batch(raw)

    def ling_teacher_arm_pinned_span(self, raw: object) -> None:
        _ling_teacher_pinned_connector().arm_pinned_span(raw)

    def ling_teacher_consume_pinned_receipt(self) -> dict[str, object]:
        return _ling_teacher_pinned_connector().consume_pinned_receipt()

    def ling_teacher_pinned_receipt_ready(self) -> bool:
        return _ling_teacher_pinned_connector().pinned_receipt_ready()

    def ling_teacher_arm_pinned_runtime_baseline(self) -> dict[str, object]:
        _ling_teacher_pinned_connector()
        if hasattr(self, "_ling_teacher_runtime_baseline"):
            raise RuntimeError("Ling teacher runtime baseline was already armed")
        baseline = _ling_teacher_runtime_snapshot()
        initialization = _ling_teacher_runtime_snapshot_delta(
            _LING_TEACHER_PROCESS_START_RUNTIME_SNAPSHOT, baseline
        )
        runner_counts = getattr(
            getattr(self, "model_runner", None),
            "_ling_aux_validation_counts",
            None,
        )
        if not isinstance(runner_counts, dict) or set(runner_counts) != {
            "real",
            "dummy",
            "capture",
            "replay",
        }:
            raise RuntimeError("Ling pinned runtime baseline validation drift")
        if any(type(value) is not int or value < 0 for value in runner_counts.values()):
            raise RuntimeError("Ling pinned runtime baseline validation count drift")
        self._ling_teacher_runtime_baseline = baseline
        self._ling_teacher_initialization_deltas = initialization
        self._ling_teacher_validation_baseline = dict(runner_counts)
        return initialization

    def ling_teacher_arm_runtime_baseline(self) -> dict[str, object]:
        if hasattr(self, "_ling_teacher_runtime_baseline"):
            raise RuntimeError("Ling teacher runtime baseline was already armed")
        baseline = _ling_teacher_runtime_snapshot()
        initialization = _ling_teacher_runtime_snapshot_delta(
            _LING_TEACHER_PROCESS_START_RUNTIME_SNAPSHOT, baseline
        )
        runner_counts = getattr(
            getattr(self, "model_runner", None),
            "_ling_aux_validation_counts",
            None,
        )
        if not isinstance(runner_counts, dict) or set(runner_counts) != {
            "real",
            "dummy",
            "capture",
            "replay",
        }:
            raise RuntimeError("Ling teacher runtime baseline validation drift")
        if any(type(value) is not int or value < 0 for value in runner_counts.values()):
            raise RuntimeError("Ling teacher runtime baseline validation count drift")
        model_runner = getattr(self, "model_runner", None)
        if model_runner is None:
            raise RuntimeError("Ling teacher runtime baseline model runner is unavailable")
        if hasattr(model_runner, "_ling_teacher_model_timing_armed") or hasattr(
            model_runner, "_ling_teacher_model_execute_events"
        ):
            raise RuntimeError("Ling teacher model-execute timing was already armed")
        initialization_artifacts = _ling_teacher_consume_artifact_attestations(4)
        initialization_dtoh_wall_seconds = sum(
            float(item["dtoh_wall_seconds"]) for item in initialization_artifacts
        )
        initialization_publish_wall_seconds = sum(
            float(item["publish_wall_seconds"]) for item in initialization_artifacts
        )
        if (
            not math.isfinite(initialization_publish_wall_seconds)
            or initialization_publish_wall_seconds <= 0
        ):
            raise RuntimeError(
                "Ling teacher initialization artifact publish duration is invalid"
            )
        model_runner._ling_teacher_model_timing_armed = True
        model_runner._ling_teacher_model_execute_events = []
        self._ling_teacher_initialization_publish_wall_seconds = (
            initialization_publish_wall_seconds
        )
        self._ling_teacher_initialization_dtoh_wall_seconds = (
            initialization_dtoh_wall_seconds
        )
        self._ling_teacher_runtime_baseline = baseline
        self._ling_teacher_initialization_deltas = initialization
        self._ling_teacher_validation_baseline = dict(runner_counts)
        return initialization

    def ling_teacher_collect_artifact_attestations(
        self,
        phase: str,
    ) -> dict[str, object]:
        pending = getattr(self, "_ling_teacher_pending_cuda_event", None)
        baseline = getattr(
            self, "_ling_teacher_pending_artifact_validation_baseline", None
        )
        if (
            not isinstance(phase, str)
            or not isinstance(pending, tuple)
            or len(pending) != 2
            or pending[0] != phase
            or not isinstance(baseline, tuple)
            or len(baseline) != 2
            or baseline[0] != phase
            or hasattr(self, "_ling_teacher_pending_artifact_attestations")
        ):
            raise RuntimeError("Ling teacher artifact attestation phase drift")
        counts = getattr(
            getattr(self, "model_runner", None),
            "_ling_aux_validation_counts",
            None,
        )
        if not isinstance(counts, dict) or set(counts) != {
            "real",
            "dummy",
            "capture",
            "replay",
        }:
            raise RuntimeError("Ling teacher artifact attestation validation state drift")
        names = ("real", "dummy", "capture", "replay")
        delta = tuple(counts[name] - baseline[1][name] for name in names)
        if delta not in {(1, 0, 0, 0), (0, 0, 0, 1)}:
            raise RuntimeError(
                f"Ling teacher artifact attestation GPU validation delta drift: {delta!r}"
            )
        artifacts = _ling_teacher_consume_artifact_attestations(4)
        self._ling_teacher_pending_artifact_attestations = (
            phase,
            artifacts,
            delta,
        )
        return {
            "phase": phase,
            "gpu_validation_delta": delta,
            "artifacts": artifacts,
        }

    def ling_teacher_synchronize(self, phase: str) -> dict[str, object]:
        if not isinstance(phase, str) or not phase:
            raise RuntimeError("Ling teacher synchronization phase is invalid")
        try:
            execution, index, boundary = phase.split("-")
        except ValueError as error:
            raise RuntimeError(
                "Ling teacher synchronization phase is invalid"
            ) from error
        if (
            execution not in {"warmup", "sample"}
            or not index.isdigit()
            or boundary not in {"before", "after"}
        ):
            raise RuntimeError("Ling teacher synchronization phase is invalid")
        phase_key = f"{execution}-{index}"
        torch.cuda.synchronize()
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        raw_uuid = str(properties.uuid)
        device_uuid = raw_uuid if raw_uuid.startswith("GPU-") else f"GPU-{raw_uuid}"
        pending_name = "_ling_teacher_pending_cuda_event"
        cuda_event_seconds: float | None
        model_runner = getattr(self, "model_runner", None)
        if (
            model_runner is None
            or getattr(model_runner, "_ling_teacher_model_timing_armed", False)
            is not True
        ):
            raise RuntimeError("Ling teacher model-execute timing is not armed")
        model_events = getattr(
            model_runner, "_ling_teacher_model_execute_events", None
        )
        if not isinstance(model_events, list):
            raise RuntimeError("Ling teacher model-execute timing ledger drift")
        model_execute_cuda_seconds: float | None
        artifact_dtoh_wall_seconds: tuple[float, ...] | None
        artifact_content_digest_wall_seconds: tuple[float, ...] | None
        artifact_publish_wall_seconds_by_artifact: tuple[float, ...] | None
        artifact_publish_wall_seconds: float | None
        if boundary == "before":
            if hasattr(self, pending_name):
                raise RuntimeError(
                    "Ling teacher synchronization before overlaps a pending CUDA event"
                )
            start_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            setattr(self, pending_name, (phase_key, start_event))
            cuda_event_seconds = None
            if model_events:
                raise RuntimeError(
                    "Ling teacher model-execute timing ledger was not empty before service"
                )
            model_execute_cuda_seconds = None
            artifact_dtoh_wall_seconds = None
            artifact_content_digest_wall_seconds = None
            artifact_publish_wall_seconds_by_artifact = None
            artifact_publish_wall_seconds = None
        else:
            pending = getattr(self, pending_name, None)
            if (
                not isinstance(pending, tuple)
                or len(pending) != 2
                or pending[0] != phase_key
            ):
                raise RuntimeError(
                    "Ling teacher synchronization after without matching before"
                )
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            end_event.synchronize()
            elapsed_milliseconds = pending[1].elapsed_time(end_event)
            delattr(self, pending_name)
            if (
                not isinstance(elapsed_milliseconds, (int, float))
                or isinstance(elapsed_milliseconds, bool)
                or not math.isfinite(float(elapsed_milliseconds))
                or elapsed_milliseconds <= 0
            ):
                raise RuntimeError("Ling teacher CUDA event duration is invalid")
            cuda_event_seconds = float(elapsed_milliseconds) / 1_000.0
            if len(model_events) != 1:
                raise RuntimeError(
                    "Ling teacher service must produce exactly one model-execute event pair"
                )
            model_pair = model_events.pop()
            if not isinstance(model_pair, tuple) or len(model_pair) != 2:
                raise RuntimeError("Ling teacher model-execute event pair drift")
            model_pair[1].synchronize()
            model_elapsed_milliseconds = model_pair[0].elapsed_time(model_pair[1])
            if (
                not isinstance(model_elapsed_milliseconds, (int, float))
                or isinstance(model_elapsed_milliseconds, bool)
                or not math.isfinite(float(model_elapsed_milliseconds))
                or model_elapsed_milliseconds <= 0
            ):
                raise RuntimeError("Ling teacher model-execute CUDA duration is invalid")
            model_execute_cuda_seconds = (
                float(model_elapsed_milliseconds) / 1_000.0
            )
            artifact_ledger = getattr(
                self, "_ling_teacher_pending_artifact_attestations", None
            )
            if (
                not isinstance(artifact_ledger, tuple)
                or len(artifact_ledger) != 3
                or artifact_ledger[0] != phase_key
            ):
                raise RuntimeError(
                    "Ling teacher synchronization is missing artifact attestations"
                )
            artifacts = artifact_ledger[1]
            artifact_dtoh_wall_seconds = tuple(
                float(item["dtoh_wall_seconds"]) for item in artifacts
            )
            artifact_content_digest_wall_seconds = tuple(
                float(item["content_digest_wall_seconds"]) for item in artifacts
            )
            artifact_publish_wall_seconds_by_artifact = tuple(
                float(item["publish_wall_seconds"]) for item in artifacts
            )
            artifact_publish_wall_seconds = sum(
                artifact_publish_wall_seconds_by_artifact
            )
            if (
                not math.isfinite(artifact_publish_wall_seconds)
                or artifact_publish_wall_seconds <= 0
            ):
                raise RuntimeError("Ling teacher artifact publish duration is invalid")
            delattr(self, "_ling_teacher_pending_artifact_attestations")

        counts = getattr(
            getattr(self, "model_runner", None),
            "_ling_aux_validation_counts",
            None,
        )
        if not isinstance(counts, dict) or set(counts) != {
            "real",
            "dummy",
            "capture",
            "replay",
        }:
            raise RuntimeError("Ling teacher synchronization validation counts drift")
        validation_counts = {}
        for name, value in counts.items():
            if type(value) is not int or value < 0:
                raise RuntimeError(
                    "Ling teacher synchronization validation count drift: "
                    f"{name}={value!r}"
                )
            validation_counts[name] = value
        if boundary == "before":
            if hasattr(self, "_ling_teacher_pending_artifact_validation_baseline"):
                raise RuntimeError(
                    "Ling teacher artifact validation baseline overlaps service"
                )
            self._ling_teacher_pending_artifact_validation_baseline = (
                phase_key,
                dict(validation_counts),
            )
        else:
            baseline = getattr(
                self, "_ling_teacher_pending_artifact_validation_baseline", None
            )
            if (
                not isinstance(baseline, tuple)
                or len(baseline) != 2
                or baseline[0] != phase_key
            ):
                raise RuntimeError(
                    "Ling teacher artifact validation baseline is missing"
                )
            delattr(self, "_ling_teacher_pending_artifact_validation_baseline")
        telemetry = _ling_teacher_device_telemetry(device_uuid)
        runtime_snapshot = _ling_teacher_runtime_snapshot()
        return {
            "phase": phase,
            "pid": os.getpid(),
            "device_uuid": device_uuid,
            "device_name": properties.name,
            "cuda_event_seconds": cuda_event_seconds,
            "model_execute_cuda_seconds": model_execute_cuda_seconds,
            "artifact_dtoh_wall_seconds": artifact_dtoh_wall_seconds,
            "artifact_content_digest_wall_seconds": (
                artifact_content_digest_wall_seconds
            ),
            "artifact_publish_wall_seconds_by_artifact": (
                artifact_publish_wall_seconds_by_artifact
            ),
            "artifact_publish_wall_seconds": artifact_publish_wall_seconds,
            "validation_counts": validation_counts,
            "runtime_snapshot": runtime_snapshot,
            **telemetry,
        }

    def ling_teacher_runtime_evidence(self) -> dict[str, object]:
        from vllm.compilation.counter import compilation_counter

        state = getattr(self, "_ling_triton_listener_state", None)
        if not isinstance(state, dict):
            raise RuntimeError("Ling teacher Triton listener evidence is missing")
        required_listener = {
            "phase",
            "hits",
            "misses",
            "preparation",
            "previous_listener",
            "listener",
            "restored",
        }
        if set(state) != required_listener:
            raise RuntimeError("Ling teacher Triton listener evidence keys drift")
        if (
            state["phase"] != "service"
            or type(state["hits"]) is not int
            or state["hits"] < 1
            or type(state["misses"]) is not int
            or type(state["preparation"]) is not bool
            or state["preparation"]
            or type(state["restored"]) is not bool
            or state["restored"]
            or not callable(state["listener"])
        ):
            raise RuntimeError("Ling teacher Triton listener runtime state drift")
        if state["misses"] != 0:
            raise RuntimeError(
                f"Ling teacher Triton listener miss reached service: {state['misses']}"
            )

        runner = getattr(self, "model_runner", None)
        counts = getattr(runner, "_ling_aux_validation_counts", None)
        if not isinstance(counts, dict) or set(counts) != {
            "real",
            "dummy",
            "capture",
            "replay",
        }:
            raise RuntimeError("Ling teacher runner validation evidence drift")
        validations: dict[str, int] = {}
        for name in sorted(counts):
            value = counts[name]
            if type(value) is not int or value < 0:
                raise RuntimeError(
                    f"Ling teacher runner validation count drift for {name}"
                )
            validations[name] = value
        validation_baseline = getattr(
            self, "_ling_teacher_validation_baseline", None
        )
        if not isinstance(validation_baseline, dict) or set(validation_baseline) != set(
            validations
        ):
            raise RuntimeError("Ling teacher runtime validation baseline is missing")
        # Dummy and capture validation are initialization evidence.  Only the
        # exact service-path real/replay counts are measured from this baseline.
        for name in ("real", "replay"):
            baseline_value = validation_baseline[name]
            if type(baseline_value) is not int or validations[name] < baseline_value:
                raise RuntimeError("Ling teacher runtime validation counter regression")
            validations[name] -= baseline_value
        prearm_state = getattr(runner, "_ling_exact_static_prearm_state", None)
        if prearm_state != "armed":
            raise RuntimeError(
                f"Ling teacher exact-static prearm state drift: {prearm_state!r}"
            )

        vllm_config = getattr(self, "vllm_config", None)
        compilation = getattr(vllm_config, "compilation_config", None)
        observability = getattr(vllm_config, "observability_config", None)
        compilation_mode = getattr(getattr(compilation, "mode", None), "name", None)
        cudagraph_mode = getattr(
            getattr(compilation, "cudagraph_mode", None), "name", None
        )
        compile_sizes = getattr(compilation, "compile_sizes", None)
        compile_ranges = getattr(compilation, "compile_ranges_endpoints", None)
        cudagraph_copy_inputs = getattr(
            compilation, "cudagraph_copy_inputs", None
        )
        splitting_ops = getattr(compilation, "splitting_ops", None)
        attention_ops = getattr(compilation, "_attention_ops", None)
        kernel_config = getattr(vllm_config, "kernel_config", None)
        ir_op_priority = getattr(kernel_config, "ir_op_priority", None)
        linear_backend = getattr(kernel_config, "linear_backend", None)
        moe_backend = getattr(kernel_config, "moe_backend", None)
        rms_norm = getattr(ir_op_priority, "rms_norm", None)
        fused_add_rms_norm = getattr(ir_op_priority, "fused_add_rms_norm", None)
        jit_monitor_mode = getattr(observability, "jit_monitor_mode", None)
        if (
            not isinstance(compilation_mode, str)
            or not isinstance(cudagraph_mode, str)
            or not isinstance(compile_sizes, list)
            or any(type(value) is not int for value in compile_sizes)
            or not isinstance(compile_ranges, list)
            or any(type(value) is not int for value in compile_ranges)
            or type(cudagraph_copy_inputs) is not bool
            or not isinstance(splitting_ops, list)
            or any(not isinstance(value, str) for value in splitting_ops)
            or not isinstance(attention_ops, list)
            or any(not isinstance(value, str) for value in attention_ops)
            or jit_monitor_mode != "error"
            or linear_backend != "triton"
            or moe_backend != "triton"
            or not isinstance(rms_norm, list)
            or not isinstance(fused_add_rms_norm, list)
            or not rms_norm
            or not fused_add_rms_norm
            or rms_norm[0] != "vllm_c"
            or fused_add_rms_norm[0] != "vllm_c"
            or any(not isinstance(value, str) or not value for value in rms_norm)
            or any(
                not isinstance(value, str) or not value
                for value in fused_add_rms_norm
            )
        ):
            raise RuntimeError("Ling teacher resolved runtime mode evidence drift")

        compilation_counter_evidence: dict[str, int] = {}
        for field in LING_TEACHER_COMPILATION_COUNTER_FIELDS:
            value = getattr(compilation_counter, field, None)
            if type(value) is not int or value < 0:
                raise RuntimeError(
                    f"Ling teacher compilation counter drift for {field}: {value!r}"
                )
            compilation_counter_evidence[field] = value
        capture_triggers = compilation_counter_evidence[
            "num_gpu_runner_capture_triggers"
        ]
        captures = compilation_counter_evidence["num_cudagraph_captured"]
        if cudagraph_mode == "NONE":
            if cudagraph_copy_inputs:
                raise RuntimeError(
                    "Ling teacher CUDA Graph NONE unexpectedly copies graph inputs"
                )
            if capture_triggers != 0 or captures != 0:
                raise RuntimeError(
                    "Ling teacher CUDA Graph NONE contains capture counter evidence"
                )
        elif cudagraph_mode == "PIECEWISE":
            if not cudagraph_copy_inputs:
                raise RuntimeError(
                    "Ling teacher PIECEWISE requires copied runtime graph inputs"
                )
            if capture_triggers < 1 or captures < 1:
                raise RuntimeError(
                    "Ling teacher PIECEWISE lacks CUDA Graph capture counter evidence"
                )
            if splitting_ops != ["vllm::unified_mla_attention_with_output"]:
                raise RuntimeError(
                    "Ling teacher PIECEWISE splitting-op provider drift: "
                    f"{splitting_ops!r}"
                )
            if attention_ops != ["vllm::unified_mla_attention_with_output"]:
                raise RuntimeError(
                    "Ling teacher PIECEWISE dispatcher attention-op drift: "
                    f"{attention_ops!r}"
                )
        else:
            raise RuntimeError(
                f"Ling teacher forbidden CUDA Graph runtime mode: {cudagraph_mode!r}"
            )

        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        raw_uuid = str(properties.uuid)
        device_uuid = raw_uuid if raw_uuid.startswith("GPU-") else f"GPU-{raw_uuid}"
        peak_memory_bytes = torch.cuda.max_memory_reserved()
        total_memory_bytes = properties.total_memory
        if (
            type(peak_memory_bytes) is not int
            or peak_memory_bytes < 1
            or type(total_memory_bytes) is not int
            or total_memory_bytes < peak_memory_bytes
        ):
            raise RuntimeError("Ling teacher CUDA memory evidence drift")

        dynamo_counters = _ling_teacher_dynamo_counters()
        baseline = getattr(self, "_ling_teacher_runtime_baseline", None)
        initialization_deltas = getattr(
            self, "_ling_teacher_initialization_deltas", None
        )
        if not isinstance(baseline, dict) or not isinstance(
            initialization_deltas, dict
        ):
            raise RuntimeError("Ling teacher runtime service baseline is missing")
        service_deltas = _ling_teacher_runtime_snapshot_delta(
            baseline, _ling_teacher_runtime_snapshot()
        )
        device_evidence = _ling_teacher_nvml_device_evidence(device_uuid)

        return {
            "compilation_counter": compilation_counter_evidence,
            "compilation_mode": compilation_mode,
            "attention_ops": list(attention_ops),
            "compile_ranges_endpoints": list(compile_ranges),
            "compile_sizes": list(compile_sizes),
            "cudagraph_copy_inputs": cudagraph_copy_inputs,
            "cudagraph_mode": cudagraph_mode,
            "device_uuid": device_uuid,
            "device": device_evidence,
            "dynamo_counters": dynamo_counters,
            "initialization_deltas": initialization_deltas,
            "service_deltas": service_deltas,
            "jit_monitor_mode": jit_monitor_mode,
            "splitting_ops": list(splitting_ops),
            "listener": {
                "hits": state["hits"],
                "misses": state["misses"],
                "phase": state["phase"],
                "preparation": state["preparation"],
                "restored": state["restored"],
            },
            "peak_memory_bytes": peak_memory_bytes,
            "prearm_state": prearm_state,
            "providers": {
                "fp8_linear": linear_backend,
                "fp8_moe": moe_backend,
                "rms_norm": list(rms_norm),
                "fused_add_rms_norm": list(fused_add_rms_norm),
                "attention_ops": list(attention_ops),
                "splitting_ops": list(splitting_ops),
            },
            "total_memory_bytes": total_memory_bytes,
            "validations": validations,
        }


def run_teacher_prefill_gate(
    config: LingConfig,
    mode: TeacherExecutionMode,
    device_index: int,
) -> TeacherPrefillReceipt:
    from ling_teacher_static_gate import run_single_teacher_gate

    return run_single_teacher_gate(config, mode, device_index)
