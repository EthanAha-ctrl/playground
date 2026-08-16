#!/usr/bin/env python3
"""Fail-closed, device-local FLOP accounting for Ling training."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
import stat
import time
from types import MappingProxyType
from typing import Callable, Literal, Mapping, TypeVar
import weakref

import torch

from ling_contract import (
    HardwarePeak,
    LingConfig,
    _require_config_bound_hardware_peak,
    build_provenance,
)
from ling_launch import LaunchInvocation, validate_live_launch_invocation


_GPU_UUID_RE = re.compile(
    r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)
_DENSE_PEAK_BASIS = "dense_non_sparsity"
_FLOP_S_UNIT = "FLOP/s"
_FORMULA_VERSION = "ling-component-flops-v1"
_FP8_PRECISION = "fp8_e4m3_fp32_accumulate"
_BF16_PRECISION = "bfloat16_fp32_accumulate"
_TEACHER_FP8_COMPONENT = "teacher_fp8_active_experts_and_linears"
_TEACHER_BF16_COMPONENT = "teacher_bf16_attention"
_STUDENT_BF16_COMPONENT = "student_bf16_training"
_TEACHER_DEVICE_UUIDS = frozenset(
    {
        "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a",
        "GPU-08efc851-3af7-db20-e287-24763d6d2e34",
    }
)
_STUDENT_DEVICE_UUIDS = frozenset(
    {"GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9"}
)
PROFILE_REQUIRED_ENVIRONMENT = MappingProxyType(
    {
        "FLA_FLASH_KDA": "0",
        "FLA_TILELANG": "0",
        "FLA_CONV_BACKEND": "triton",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    }
)
_PROFILE_ROLE_DEVICE_UUIDS = {
    "serial_baseline": MappingProxyType(
        {"student": "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9"}
    ),
    "three_gpu_production": MappingProxyType(
        {
            "teacher_0": "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a",
            "teacher_1": "GPU-08efc851-3af7-db20-e287-24763d6d2e34",
            "student": "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9",
        }
    ),
}
_PROFILE_SCHEMA_VERSION = 1
_SERIAL_CUDA_COMPONENTS = frozenset(
    {
        "student_target_h2d",
        "student_forward_loss",
        "loss_finite_check",
        "student_backward",
        "gradient_clip",
        "optimizer_step",
        "finite_checks",
    }
)
_SERIAL_REMOTE_CUDA_COMPONENTS = frozenset({"teacher_forward_hidden"})
_SERIAL_MFU_COMPONENTS = _SERIAL_CUDA_COMPONENTS | _SERIAL_REMOTE_CUDA_COMPONENTS
_SERIAL_WALL_COMPONENTS = frozenset(
    {
        *_SERIAL_CUDA_COMPONENTS,
        *_SERIAL_REMOTE_CUDA_COMPONENTS,
        "teacher_artifact_load",
        "target_assembly",
        "tokenize_pack",
        "metrics_fsync",
        "checkpoint",
        "evaluation",
    }
)
_SERIAL_ALWAYS_COMPONENTS = frozenset(
    {
        "teacher_forward_hidden",
        "teacher_artifact_load",
        "target_assembly",
        "student_target_h2d",
        "student_forward_loss",
        "loss_finite_check",
        "student_backward",
        "tokenize_pack",
        "metrics_fsync",
    }
)
_THREE_GPU_CUDA_COMPONENTS = frozenset(
    {
        "teacher_0_forward_hidden",
        "teacher_1_forward_hidden",
        "teacher_0_d2h",
        "teacher_1_d2h",
        "producer_0_target_h2d",
        "producer_1_target_h2d",
        "student_forward_loss",
        "loss_finite_check",
        "student_backward",
        "gradient_clip",
        "optimizer_step",
        "finite_checks",
    }
)
_THREE_GPU_WALL_COMPONENTS = frozenset(
    {
        *_THREE_GPU_CUDA_COMPONENTS,
        "tokenize_pack",
        "queue_wait",
        "metrics_fsync",
        "checkpoint",
        "evaluation",
    }
)
_THREE_GPU_ALWAYS_COMPONENTS = frozenset(
    {
        "teacher_0_forward_hidden",
        "teacher_1_forward_hidden",
        "teacher_0_d2h",
        "teacher_1_d2h",
        "producer_0_target_h2d",
        "producer_1_target_h2d",
        "student_forward_loss",
        "loss_finite_check",
        "student_backward",
        "tokenize_pack",
        "queue_wait",
        "metrics_fsync",
    }
)
_PROFILE_RECEIPT_DIRECTORY = "profiles"
_PROFILE_RECEIPT_FILENAMES = {
    "serial_baseline": "serial-baseline-20-microbatches.json",
    "three_gpu_production": "three-gpu-production-20-microbatches.json",
}
_T = TypeVar("_T")


def _require_nonempty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(f"{label} must be one nonempty string")
    return value


def _require_exact_integer(
    value: object,
    label: str,
    *,
    minimum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RuntimeError(
            f"{label} must be an integer >= {minimum}, got {value!r}"
        )
    return value


def _require_single_device_uuid(value: object, label: str = "device UUID") -> str:
    if not isinstance(value, str) or _GPU_UUID_RE.fullmatch(value) is None:
        raise RuntimeError(
            f"{label} must be one exact single device UUID, got {value!r}"
        )
    return value


@dataclass(frozen=True, init=False)
class OperationFlops:
    name: str
    flop_count: int
    precision: str
    formula_version: str
    _digest: str
    _seal: object


@dataclass(frozen=True, init=False)
class ComponentFlopReport:
    component: str
    device_uuid: str
    precision: str
    physical_tokens: int
    flops: int
    operations: tuple[OperationFlops, ...]
    eligible_tokens: int
    token_basis: str
    formula_version: str
    _digest: str
    _seal: object


def _profile_schema(
    profile_kind: object,
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    if profile_kind == "serial_baseline":
        return (
            _SERIAL_WALL_COMPONENTS,
            _SERIAL_CUDA_COMPONENTS,
            _SERIAL_ALWAYS_COMPONENTS,
        )
    if profile_kind == "three_gpu_production":
        return (
            _THREE_GPU_WALL_COMPONENTS,
            _THREE_GPU_CUDA_COMPONENTS,
            _THREE_GPU_ALWAYS_COMPONENTS,
        )
    raise RuntimeError(
        "profile kind must be serial_baseline or three_gpu_production, "
        f"got {profile_kind!r}"
    )


def _immutable_string_mapping(value: object, label: str) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"{label} must be a mapping")
    normalized: dict[str, str] = {}
    for raw_name, raw_value in value.items():
        name = _require_nonempty_string(raw_name, f"{label} key")
        normalized[name] = _require_nonempty_string(
            raw_value,
            f"{label} value for {name}",
        )
    return MappingProxyType(normalized)


def _immutable_capability_mapping(
    value: object,
) -> Mapping[str, tuple[int, int]]:
    if not isinstance(value, Mapping):
        raise RuntimeError("profile compute capabilities must be a mapping")
    normalized: dict[str, tuple[int, int]] = {}
    for raw_uuid, raw_capability in value.items():
        uuid = _require_single_device_uuid(
            raw_uuid,
            "profile compute capability device UUID",
        )
        if (
            not isinstance(raw_capability, (tuple, list))
            or len(raw_capability) != 2
            or any(type(part) is not int or part < 0 for part in raw_capability)
        ):
            raise RuntimeError(
                f"profile compute capability for {uuid} must be two nonnegative integers"
            )
        normalized[uuid] = (raw_capability[0], raw_capability[1])
    return MappingProxyType(normalized)


@dataclass(frozen=True, init=False)
class ProfileExecutionIdentity:
    schema_version: int
    profile_kind: Literal["serial_baseline", "three_gpu_production"]
    role_device_uuids: Mapping[str, str]
    visible_device_uuids: tuple[str, ...]
    device_names: Mapping[str, str]
    compute_capabilities: Mapping[str, tuple[int, int]]
    launch: LaunchInvocation
    required_environment: Mapping[str, str]
    context_digest: str
    _digest: str
    _seal: object


def _cuda_property_identity(logical_index: int) -> tuple[str, str, tuple[int, int]]:
    if type(logical_index) is not int or logical_index < 0:
        raise RuntimeError(f"profile CUDA logical index is invalid: {logical_index!r}")
    try:
        properties = torch.cuda.get_device_properties(logical_index)
    except Exception as error:
        raise RuntimeError(
            f"failed reading CUDA properties for logical device {logical_index}: {error}"
        ) from error
    raw_uuid = getattr(properties, "uuid", None)
    if raw_uuid is None:
        raise RuntimeError(
            f"CUDA logical device {logical_index} properties lack a UUID"
        )
    try:
        rendered_uuid = str(raw_uuid)
    except Exception as error:
        raise RuntimeError(
            f"CUDA logical device {logical_index} UUID cannot be rendered safely"
        ) from error
    if not rendered_uuid:
        raise RuntimeError(
            f"CUDA logical device {logical_index} properties contain an empty UUID"
        )
    uuid = (
        rendered_uuid
        if rendered_uuid.startswith("GPU-")
        else f"GPU-{rendered_uuid}"
    )
    uuid = _require_single_device_uuid(uuid, "CUDA physical device UUID")
    name = _require_nonempty_string(
        getattr(properties, "name", None),
        f"CUDA device name for {uuid}",
    )
    major = getattr(properties, "major", None)
    minor = getattr(properties, "minor", None)
    if type(major) is not int or major < 0 or type(minor) is not int or minor < 0:
        raise RuntimeError(
            f"CUDA device properties for {uuid} lack a valid compute capability"
        )
    return uuid, name, (major, minor)


def _immutable_duration_mapping(
    value: object,
    label: str,
    *,
    allow_zero: bool,
) -> Mapping[str, float]:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"{label} must be a mapping")
    normalized: dict[str, float] = {}
    for raw_name, raw_seconds in value.items():
        name = _require_nonempty_string(raw_name, f"{label} component name")
        if isinstance(raw_seconds, bool) or not isinstance(raw_seconds, (int, float)):
            raise RuntimeError(
                f"{label} duration for {name} must be a finite number"
            )
        seconds = float(raw_seconds)
        minimum_ok = seconds >= 0.0 if allow_zero else seconds > 0.0
        if not math.isfinite(seconds) or not minimum_ok:
            qualifier = "nonnegative" if allow_zero else "positive"
            raise RuntimeError(
                f"{label} duration for {name} must be {qualifier} and finite"
            )
        normalized[name] = seconds
    return MappingProxyType(normalized)


@dataclass(frozen=True)
class ProfileSample:
    index: int
    physical_tokens: int
    eligible_tokens: int
    host_wall_seconds: Mapping[str, float]
    cuda_seconds: Mapping[str, float]

    def __post_init__(self) -> None:
        index = _require_exact_integer(self.index, "profile sample index", minimum=0)
        physical = _require_exact_integer(
            self.physical_tokens,
            "profile physical tokens",
            minimum=1,
        )
        eligible = _require_exact_integer(
            self.eligible_tokens,
            "profile eligible tokens",
            minimum=0,
        )
        if eligible > physical:
            raise RuntimeError(
                "profile eligible tokens cannot exceed physical tokens: "
                f"eligible={eligible}, physical={physical}"
            )
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "physical_tokens", physical)
        object.__setattr__(self, "eligible_tokens", eligible)
        object.__setattr__(
            self,
            "host_wall_seconds",
            _immutable_duration_mapping(
                self.host_wall_seconds,
                "profile host wall",
                allow_zero=True,
            ),
        )
        object.__setattr__(
            self,
            "cuda_seconds",
            _immutable_duration_mapping(
                self.cuda_seconds,
                "profile CUDA-event",
                allow_zero=False,
            ),
        )


def _validate_profile_sample_schema(
    sample: ProfileSample,
    profile_kind: str,
) -> None:
    if not isinstance(sample, ProfileSample):
        raise RuntimeError("profile receipt samples must be ProfileSample records")
    wall_components, cuda_components, always_components = _profile_schema(profile_kind)
    actual_wall = set(sample.host_wall_seconds)
    missing = wall_components - actual_wall
    unexpected = actual_wall - wall_components
    if missing:
        raise RuntimeError(
            f"{profile_kind} profile sample {sample.index} is missing components: "
            f"{tuple(sorted(missing))!r}"
        )
    if unexpected:
        raise RuntimeError(
            f"{profile_kind} profile sample {sample.index} has unexpected components: "
            f"{tuple(sorted(unexpected))!r}"
        )

    actual_cuda = set(sample.cuda_seconds)
    cpu_with_cuda = actual_cuda - cuda_components
    if cpu_with_cuda:
        raise RuntimeError(
            f"{profile_kind} CPU/durability components cannot publish CUDA timers: "
            f"{tuple(sorted(cpu_with_cuda))!r}"
        )
    for name in cuda_components:
        wall_seconds = sample.host_wall_seconds[name]
        has_cuda = name in sample.cuda_seconds
        if wall_seconds > 0.0 and not has_cuda:
            raise RuntimeError(
                f"{profile_kind} CUDA component {name} lacks a CUDA-event timer"
            )
        if wall_seconds == 0.0 and has_cuda:
            raise RuntimeError(
                f"{profile_kind} absent component {name} fabricated a CUDA-event timer"
            )
    absent_always = tuple(
        sorted(
            name
            for name in always_components
            if sample.host_wall_seconds[name] == 0.0
        )
    )
    if absent_always:
        raise RuntimeError(
            f"{profile_kind} profile sample {sample.index} has absent required work: "
            f"{absent_always!r}"
        )
    boundary_occurrences = {
        sample.host_wall_seconds[name] > 0.0
        for name in ("finite_checks", "gradient_clip", "optimizer_step")
    }
    if len(boundary_occurrences) != 1:
        raise RuntimeError(
            f"{profile_kind} finite_checks/gradient_clip/optimizer_step occurrence drift"
        )


def _immutable_mfu_mapping(value: object) -> Mapping[str, float]:
    if not isinstance(value, Mapping):
        raise RuntimeError("profile component MFU must be a mapping")
    normalized: dict[str, float] = {}
    for raw_name, raw_value in value.items():
        name = _require_nonempty_string(raw_name, "profile MFU component name")
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise RuntimeError(f"profile MFU for {name} must be positive finite")
        measured = float(raw_value)
        if not math.isfinite(measured) or measured <= 0.0:
            raise RuntimeError(f"profile MFU for {name} must be positive finite")
        normalized[name] = measured
    return MappingProxyType(normalized)


def _immutable_reason_mapping(value: object) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise RuntimeError("unavailable component MFU must be a mapping")
    normalized: dict[str, str] = {}
    for raw_name, raw_reason in value.items():
        name = _require_nonempty_string(raw_name, "unavailable MFU component name")
        reason = _require_nonempty_string(raw_reason, f"unavailable MFU reason for {name}")
        normalized[name] = reason
    return MappingProxyType(normalized)


@dataclass(frozen=True)
class ProfileReceipt:
    schema_version: int
    profile_kind: Literal["serial_baseline", "three_gpu_production"]
    warmups: int
    samples: tuple[ProfileSample, ...]
    component_mfu: Mapping[str, float]
    unavailable_component_mfu: Mapping[str, str]

    def __post_init__(self) -> None:
        if self.schema_version != _PROFILE_SCHEMA_VERSION:
            raise RuntimeError(
                f"profile schema version must be {_PROFILE_SCHEMA_VERSION}, "
                f"got {self.schema_version!r}"
            )
        _profile_schema(self.profile_kind)
        if self.warmups != 2:
            raise RuntimeError(
                f"profile requires exactly 2 warmups, got {self.warmups!r}"
            )
        if not isinstance(self.samples, tuple) or len(self.samples) != 20:
            count = len(self.samples) if isinstance(self.samples, tuple) else None
            raise RuntimeError(
                f"profile receipt requires exactly 20 measured samples, got {count!r}"
            )
        expected_indices = tuple(range(20))
        actual_indices = tuple(sample.index for sample in self.samples)
        if actual_indices != expected_indices:
            raise RuntimeError(
                "profile measured sample indices must be exactly 0..19, "
                f"got {actual_indices!r}"
            )
        for sample in self.samples:
            _validate_profile_sample_schema(sample, self.profile_kind)
        optimizer_boundary_count = sum(
            sample.host_wall_seconds["finite_checks"] > 0.0
            for sample in self.samples
        )
        if optimizer_boundary_count != 1:
            raise RuntimeError(
                "twenty-microbatch profile requires exactly one optimizer boundary, "
                f"got {optimizer_boundary_count}"
            )

        published = _immutable_mfu_mapping(self.component_mfu)
        unavailable = _immutable_reason_mapping(self.unavailable_component_mfu)
        if published:
            raise RuntimeError(
                "profile MFU requires controlled MFU publication evidence bound to "
                "the exact component FLOPs, CUDA-event time, device, precision, and peak"
            )
        _, cuda_components, _ = _profile_schema(self.profile_kind)
        mfu_components = (
            _SERIAL_MFU_COMPONENTS
            if self.profile_kind == "serial_baseline"
            else cuda_components
        )
        if self.profile_kind == "serial_baseline" and (
            _SERIAL_REMOTE_CUDA_COMPONENTS & set(published)
        ):
            raise RuntimeError(
                "serial baseline teacher MFU cannot be published across the "
                "EngineCore child-process boundary"
            )
        overlap = set(published) & set(unavailable)
        if overlap:
            raise RuntimeError(
                f"profile MFU components are both published and unavailable: "
                f"{tuple(sorted(overlap))!r}"
            )
        coverage = set(published) | set(unavailable)
        if coverage != set(mfu_components):
            missing = set(mfu_components) - coverage
            unexpected = coverage - set(mfu_components)
            raise RuntimeError(
                "profile MFU availability must be explicit for every CUDA component; "
                f"missing={tuple(sorted(missing))!r}, "
                f"unexpected={tuple(sorted(unexpected))!r}"
            )
        if self.profile_kind == "serial_baseline":
            reason = unavailable.get("teacher_forward_hidden", "")
            if "EngineCore child-process boundary" not in reason:
                raise RuntimeError(
                    "serial baseline teacher MFU unavailability must name the "
                    "EngineCore child-process boundary"
                )
        object.__setattr__(self, "component_mfu", published)
        object.__setattr__(self, "unavailable_component_mfu", unavailable)

    @staticmethod
    def publish_component_mfu(
        *,
        report: ComponentFlopReport | None,
        cuda_event_seconds: float,
        peak: HardwarePeak | None,
    ) -> float:
        if type(report) is not ComponentFlopReport or not isinstance(
            peak,
            HardwarePeak,
        ):
            raise RuntimeError(
                "MFU publication requires validated FLOPs and a validated hardware peak"
            )
        return component_mfu(report, cuda_event_seconds, peak)


class TwentyMicrobatchProfiler:
    """Record one fixed-schema profile invocation with fatal timer validation."""

    def __init__(self, *, profile_kind: str, sample_index: int) -> None:
        wall_components, cuda_components, _ = _profile_schema(profile_kind)
        self.profile_kind = profile_kind
        self.sample_index = sample_index
        self._wall_components = wall_components
        self._cuda_components = cuda_components
        self._remote_cuda_components = (
            _SERIAL_REMOTE_CUDA_COMPONENTS
            if profile_kind == "serial_baseline"
            else frozenset()
        )
        self._host_wall_seconds: dict[str, float] = {}
        self._cuda_seconds: dict[str, float] = {}
        self._physical_tokens: int | None = None
        self._eligible_tokens: int | None = None

    def _require_new_component(self, name: object) -> str:
        name = _require_nonempty_string(name, "profile component name")
        if name not in self._wall_components:
            raise RuntimeError(
                f"{self.profile_kind} profile rejects component {name!r}"
            )
        if name in self._host_wall_seconds:
            raise RuntimeError(f"duplicate profile component {name}")
        return name

    def set_token_counts(self, *, physical_tokens: int, eligible_tokens: int) -> None:
        if self._physical_tokens is not None or self._eligible_tokens is not None:
            raise RuntimeError("profile token counts may be recorded exactly once")
        _validate_token_counts(physical_tokens, eligible_tokens)
        self._physical_tokens = physical_tokens
        self._eligible_tokens = eligible_tokens

    def record(
        self,
        name: str,
        stream: torch.cuda.Stream | None,
        operation: Callable[[], _T],
    ) -> _T:
        name = self._require_new_component(name)
        if not callable(operation):
            raise TypeError(f"profile operation {name} must be callable")
        is_cuda_component = name in self._cuda_components
        if name in self._remote_cuda_components and stream is not None:
            raise RuntimeError(
                f"profile remote component {name} crosses the EngineCore "
                "child-process boundary; a parent-process CUDA stream/event is invalid"
            )
        if is_cuda_component and stream is None:
            raise RuntimeError(f"profile CUDA component {name} requires a CUDA stream")
        if not is_cuda_component and stream is not None:
            raise RuntimeError(
                f"profile CPU/durability component {name} cannot use a CUDA stream"
            )

        started_ns = time.perf_counter_ns()
        if is_cuda_component:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record(stream)
            result = operation()
            end_event.record(stream)
            end_event.synchronize()
            cuda_seconds = float(start_event.elapsed_time(end_event)) / 1_000.0
            if not math.isfinite(cuda_seconds) or cuda_seconds <= 0.0:
                raise RuntimeError(
                    f"profile CUDA-event duration for {name} must be positive and finite"
                )
            self._cuda_seconds[name] = cuda_seconds
        else:
            result = operation()
        ended_ns = time.perf_counter_ns()
        wall_seconds = (ended_ns - started_ns) / 1_000_000_000.0
        if not math.isfinite(wall_seconds) or wall_seconds <= 0.0:
            raise RuntimeError(
                f"profile host wall duration for {name} must be positive and finite"
            )
        self._host_wall_seconds[name] = wall_seconds
        return result

    def record_absent(self, name: str) -> None:
        name = self._require_new_component(name)
        self._host_wall_seconds[name] = 0.0

    def _finish(self, *, receipt_index: int) -> ProfileSample:
        if self._physical_tokens is None or self._eligible_tokens is None:
            raise RuntimeError("profile sample is missing physical/eligible token counts")
        sample = ProfileSample(
            index=receipt_index,
            physical_tokens=self._physical_tokens,
            eligible_tokens=self._eligible_tokens,
            host_wall_seconds=self._host_wall_seconds,
            cuda_seconds=self._cuda_seconds,
        )
        _validate_profile_sample_schema(sample, self.profile_kind)
        return sample


def run_twenty_microbatch_profile(
    run_one: Callable[[int, TwentyMicrobatchProfiler], None],
    *,
    profile_kind: Literal["serial_baseline", "three_gpu_production"],
    warmups: int = 2,
    samples: int = 20,
) -> ProfileReceipt:
    _profile_schema(profile_kind)
    if warmups != 2:
        raise RuntimeError(f"profile requires exactly 2 warmups, got {warmups!r}")
    if samples != 20:
        raise RuntimeError(f"profile requires exactly 20 measured samples, got {samples!r}")
    if not callable(run_one):
        raise TypeError("profile run_one must be callable")

    measured: list[ProfileSample] = []
    for invocation_index in (-2, -1, *range(20)):
        profiler = TwentyMicrobatchProfiler(
            profile_kind=profile_kind,
            sample_index=invocation_index,
        )
        run_one(invocation_index, profiler)
        sample = profiler._finish(receipt_index=max(0, invocation_index))
        if invocation_index >= 0:
            measured.append(sample)
    _, cuda_components, _ = _profile_schema(profile_kind)
    mfu_components = (
        _SERIAL_MFU_COMPONENTS
        if profile_kind == "serial_baseline"
        else cuda_components
    )
    unavailable = {
        name: (
            (
                "EngineCore child-process boundary prevents a valid parent-process "
                "CUDA event; teacher MFU publication unavailable"
            )
            if name in _SERIAL_REMOTE_CUDA_COMPONENTS
            else (
                "validated component FLOPs and hardware peak were not supplied; "
                "MFU publication unavailable"
            )
        )
        for name in mfu_components
    }
    return ProfileReceipt(
        schema_version=_PROFILE_SCHEMA_VERSION,
        profile_kind=profile_kind,
        warmups=warmups,
        samples=tuple(measured),
        component_mfu={},
        unavailable_component_mfu=unavailable,
    )


def _profile_sample_payload(sample: ProfileSample) -> dict[str, object]:
    return {
        "index": sample.index,
        "physical_tokens": sample.physical_tokens,
        "eligible_tokens": sample.eligible_tokens,
        "host_wall_seconds": dict(sample.host_wall_seconds),
        "cuda_seconds": dict(sample.cuda_seconds),
    }


def _profile_receipt_payload(receipt: ProfileReceipt) -> dict[str, object]:
    return {
        "schema_version": receipt.schema_version,
        "profile_kind": receipt.profile_kind,
        "warmups": receipt.warmups,
        "samples": [_profile_sample_payload(sample) for sample in receipt.samples],
        "component_mfu": dict(receipt.component_mfu),
        "unavailable_component_mfu": dict(receipt.unavailable_component_mfu),
    }


def _profile_execution_identity_payload(
    identity: ProfileExecutionIdentity,
) -> dict[str, object]:
    if not isinstance(identity, ProfileExecutionIdentity):
        raise TypeError("profile publication requires a ProfileExecutionIdentity")
    launch = identity.launch
    return {
        "schema_version": identity.schema_version,
        "profile_kind": identity.profile_kind,
        "context_digest": identity.context_digest,
        "role_device_uuids": dict(identity.role_device_uuids),
        "visible_device_uuids": list(identity.visible_device_uuids),
        "device_names": dict(identity.device_names),
        "compute_capabilities": {
            uuid: list(capability)
            for uuid, capability in identity.compute_capabilities.items()
        },
        "launch": {
            "pid": launch.pid,
            "process_start_ticks": launch.process_start_ticks,
            "process_cmdline_sha256": launch.process_cmdline_sha256,
            "argv_process_offset": launch.argv_process_offset,
            "argv": list(launch.argv),
            "executable": str(launch.executable),
            "config_path": str(launch.config_path),
            "config_sha256": launch.config_sha256,
        },
        "required_environment": dict(identity.required_environment),
    }


def _require_sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise RuntimeError(f"{label} must be one lowercase SHA-256 digest")
    return value


def _require_safe_directory(path: object, label: str, *, create: bool) -> os.stat_result:
    directory = os.path.abspath(os.fspath(path))
    current = os.path.sep
    for part in directory.split(os.path.sep)[1:]:
        current = os.path.join(current, part)
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            if not create:
                raise FileNotFoundError(f"{label} directory is missing: {current}")
            os.mkdir(current, 0o700)
            metadata = os.lstat(current)
        if not stat.S_ISDIR(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
            raise RuntimeError(f"{label} directory path is unsafe: {current}")
    return os.lstat(directory)


def _fsync_profile_directory(path: object) -> None:
    descriptor = os.open(
        os.fspath(path),
        os.O_RDONLY | os.O_CLOEXEC | getattr(os, "O_DIRECTORY", 0),
    )
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class _ProfileReceiptFileIdentity:
    device: int
    inode: int


def _profile_receipt_regular_identity(
    metadata: os.stat_result,
    label: str,
) -> _ProfileReceiptFileIdentity:
    if not stat.S_ISREG(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
        raise RuntimeError(f"{label} identity is not a regular file")
    return _ProfileReceiptFileIdentity(metadata.st_dev, metadata.st_ino)


def _profile_receipt_unlink_exact(
    path: object,
    identity: _ProfileReceiptFileIdentity,
    label: str,
) -> str | None:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as error:
        return f"failed inspecting {label} during rollback: {error}"
    if not stat.S_ISREG(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
        return f"rollback refused unsafe {label}: {path}"
    if (metadata.st_dev, metadata.st_ino) != (identity.device, identity.inode):
        return f"rollback refused replaced {label} inode: {path}"
    try:
        os.unlink(path)
    except OSError as error:
        return f"failed unlinking exact {label} during rollback: {error}"
    return None


def _rollback_profile_receipt_files(
    profile_directory: object,
    created: list[tuple[object, _ProfileReceiptFileIdentity, str]],
) -> tuple[str, ...]:
    failures: list[str] = []
    for path, identity, label in reversed(created):
        failure = _profile_receipt_unlink_exact(path, identity, label)
        if failure is not None:
            failures.append(failure)
    try:
        _fsync_profile_directory(profile_directory)
    except Exception as error:
        failures.append(f"failed fsyncing profile directory after rollback: {error}")
    return tuple(failures)


def profile_receipt_path(
    run_root: object,
    profile_kind: Literal["serial_baseline", "three_gpu_production"],
):
    from pathlib import Path

    _profile_schema(profile_kind)
    return (
        Path(run_root).absolute()
        / _PROFILE_RECEIPT_DIRECTORY
        / _PROFILE_RECEIPT_FILENAMES[profile_kind]
    )


def publish_profile_receipt_atomic(
    run_root: object,
    receipt: ProfileReceipt,
    *,
    context_digest: str,
    execution_identity: ProfileExecutionIdentity,
):
    """Publish one exclusive, canonical, self-digesting profile receipt."""

    from pathlib import Path

    if not isinstance(receipt, ProfileReceipt):
        raise TypeError("profile receipt publication requires ProfileReceipt")
    if not isinstance(execution_identity, ProfileExecutionIdentity):
        raise TypeError("profile receipt publication requires execution identity")
    validate_profile_execution_identity(execution_identity)
    if execution_identity.profile_kind != receipt.profile_kind:
        raise RuntimeError(
            "profile receipt/execution identity kind drift: "
            f"receipt={receipt.profile_kind}, identity={execution_identity.profile_kind}"
        )
    context_digest = _require_sha256(context_digest, "profile context digest")
    if context_digest != execution_identity.context_digest:
        raise RuntimeError(
            "profile publication context digest differs from execution identity: "
            f"publication={context_digest}, identity={execution_identity.context_digest}"
        )
    root = Path(run_root).absolute()
    _require_safe_directory(root, "profile run root", create=True)
    profile_directory = root / _PROFILE_RECEIPT_DIRECTORY
    if not profile_directory.exists():
        os.mkdir(profile_directory, 0o700)
        _fsync_profile_directory(root)
    _require_safe_directory(profile_directory, "profile receipt", create=False)
    destination = profile_receipt_path(root, receipt.profile_kind)
    temporary = destination.with_name(destination.name + ".tmp")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"profile receipt already exists: {destination}")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale profile receipt temporary exists: {temporary}")

    body = {
        "publication_schema_version": 1,
        "context_digest": context_digest,
        "execution_identity": _profile_execution_identity_payload(
            execution_identity
        ),
        "receipt": _profile_receipt_payload(receipt),
    }
    digest = _canonical_digest(body)
    encoded = (
        json.dumps(
            {**body, "digest": digest},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        + b"\n"
    )
    descriptor: int | None = None
    temporary_identity: _ProfileReceiptFileIdentity | None = None
    destination_identity: _ProfileReceiptFileIdentity | None = None
    try:
        descriptor = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
        )
        temporary_identity = _profile_receipt_regular_identity(
            os.fstat(descriptor),
            "profile receipt temporary",
        )
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination, follow_symlinks=False)
        except FileExistsError as error:
            raise FileExistsError(
                f"profile receipt destination appeared during publication: {destination}"
            ) from error
        linked_identity = _profile_receipt_regular_identity(
            os.lstat(destination),
            "profile receipt destination",
        )
        if linked_identity != temporary_identity:
            raise RuntimeError(
                "profile receipt destination inode differs from created temporary"
            )
        destination_identity = linked_identity
        _fsync_profile_directory(profile_directory)
        if (
            _profile_receipt_regular_identity(
                os.lstat(destination),
                "profile receipt destination",
            )
            != destination_identity
        ):
            raise RuntimeError("profile receipt destination inode drift after link")
        temporary_cleanup_failure = _profile_receipt_unlink_exact(
            temporary,
            temporary_identity,
            "profile receipt temporary",
        )
        if temporary_cleanup_failure is not None:
            raise RuntimeError(temporary_cleanup_failure)
        _fsync_profile_directory(profile_directory)

        descriptor = os.open(
            destination,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = None
            read_identity = _profile_receipt_regular_identity(
                os.fstat(handle.fileno()),
                "profile receipt destination",
            )
            if read_identity != destination_identity:
                raise RuntimeError(
                    "profile receipt destination inode drift before validation"
                )
            actual = handle.read()
        if actual != encoded:
            raise RuntimeError(
                f"post-write profile receipt byte validation failed: {destination}"
            )
        parsed = json.loads(actual)
        parsed_digest = parsed.pop("digest", None)
        if parsed_digest != _canonical_digest(parsed):
            raise RuntimeError(
                f"post-write profile receipt digest validation failed: {destination}"
            )
        final_identity = _profile_receipt_regular_identity(
            os.lstat(destination),
            "profile receipt destination",
        )
        if final_identity != destination_identity:
            raise RuntimeError(
                "profile receipt destination inode drift after validation"
            )
        return destination
    except Exception as error:
        rollback_targets: list[
            tuple[object, _ProfileReceiptFileIdentity, str]
        ] = []
        if temporary_identity is not None:
            rollback_targets.append(
                (
                    temporary,
                    temporary_identity,
                    "profile receipt temporary",
                )
            )
        if destination_identity is not None:
            rollback_targets.append(
                (
                    destination,
                    destination_identity,
                    "profile receipt destination",
                )
            )
        rollback_failures = _rollback_profile_receipt_files(
            profile_directory,
            rollback_targets,
        )
        if rollback_failures:
            raise RuntimeError(
                "profile receipt rollback failed: "
                + "; ".join(rollback_failures)
            ) from error
        raise
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _canonical_digest(payload: object) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _build_profile_identity_api():
    """Create one module-private authority for measured execution identities."""

    seal = object()
    registry: dict[
        int,
        tuple[object, str, LingConfig, str, Mapping[str, str]],
    ] = {}

    def issue_identity(
        *,
        profile_kind: Literal["serial_baseline", "three_gpu_production"],
        role_device_uuids: Mapping[str, str],
        visible_device_uuids: tuple[str, ...],
        device_names: Mapping[str, str],
        compute_capabilities: Mapping[str, tuple[int, int]],
        launch: LaunchInvocation,
        required_environment: Mapping[str, str],
        expected_config: LingConfig,
        context_digest: str,
    ) -> ProfileExecutionIdentity:
        _profile_schema(profile_kind)
        if not isinstance(launch, LaunchInvocation):
            raise TypeError("profile execution identity requires a launch identity")
        if type(expected_config) is not LingConfig:
            raise TypeError("profile execution identity requires an exact LingConfig")
        context_digest = _require_sha256(
            context_digest,
            "profile execution context digest",
        )
        role_uuids = _immutable_string_mapping(
            role_device_uuids,
            "profile role device UUIDs",
        )
        for role, uuid in role_uuids.items():
            _require_single_device_uuid(uuid, f"profile {role} device UUID")
        expected_roles = _PROFILE_ROLE_DEVICE_UUIDS[profile_kind]
        if dict(role_uuids) != dict(expected_roles):
            raise RuntimeError(
                f"{profile_kind} profile role device UUID mapping drift: "
                f"expected={dict(expected_roles)!r}, actual={dict(role_uuids)!r}"
            )
        if not isinstance(visible_device_uuids, tuple):
            raise RuntimeError("profile visible device UUIDs must be a tuple")
        visible = tuple(
            _require_single_device_uuid(uuid, "profile visible device UUID")
            for uuid in visible_device_uuids
        )
        if len(set(visible)) != len(visible):
            raise RuntimeError("profile visible device UUIDs contain duplicates")
        expected_visible = set(expected_roles.values())
        if len(visible) != len(expected_visible) or set(visible) != expected_visible:
            raise RuntimeError(
                f"{profile_kind} profile visible CUDA UUID drift: "
                f"expected={tuple(sorted(expected_visible))!r}, actual={visible!r}"
            )
        names = _immutable_string_mapping(device_names, "profile device names")
        capabilities = _immutable_capability_mapping(compute_capabilities)
        if set(names) != expected_visible or set(capabilities) != expected_visible:
            raise RuntimeError(
                "profile device property UUID coverage must equal visible CUDA UUIDs"
            )
        environment = _immutable_string_mapping(
            required_environment,
            "profile required environment",
        )
        if dict(environment) != dict(PROFILE_REQUIRED_ENVIRONMENT):
            raise RuntimeError(
                "profile required environment drift: "
                f"expected={dict(PROFILE_REQUIRED_ENVIRONMENT)!r}, "
                f"actual={dict(environment)!r}"
            )

        identity = object.__new__(ProfileExecutionIdentity)
        object.__setattr__(identity, "schema_version", 1)
        object.__setattr__(identity, "profile_kind", profile_kind)
        object.__setattr__(identity, "role_device_uuids", role_uuids)
        object.__setattr__(identity, "visible_device_uuids", visible)
        object.__setattr__(identity, "device_names", names)
        object.__setattr__(identity, "compute_capabilities", capabilities)
        object.__setattr__(identity, "launch", launch)
        object.__setattr__(identity, "required_environment", environment)
        object.__setattr__(identity, "context_digest", context_digest)
        expected_digest = _canonical_digest(
            _profile_execution_identity_payload(identity)
        )
        object.__setattr__(identity, "_digest", expected_digest)
        object.__setattr__(identity, "_seal", seal)

        identifier = id(identity)

        def remove(reference: weakref.ReferenceType[ProfileExecutionIdentity]) -> None:
            current = registry.get(identifier)
            if current is not None and current[0] is reference:
                registry.pop(identifier, None)

        reference = weakref.ref(identity, remove)
        registry[identifier] = (
            reference,
            expected_digest,
            expected_config,
            context_digest,
            environment,
        )
        return identity

    def validate_identity(identity: ProfileExecutionIdentity) -> None:
        if type(identity) is not ProfileExecutionIdentity or getattr(
            identity,
            "_seal",
            None,
        ) is not seal:
            raise RuntimeError(
                "profile execution identity was not produced by controlled capture"
            )
        snapshot = registry.get(id(identity))
        if snapshot is None or snapshot[0]() is not identity:
            raise RuntimeError(
                "profile execution identity was not produced by controlled capture"
            )
        try:
            actual_digest = _canonical_digest(
                _profile_execution_identity_payload(identity)
            )
        except (AttributeError, TypeError, ValueError) as error:
            raise RuntimeError(
                "profile execution identity differs from its issuance snapshot"
            ) from error
        expected_digest = snapshot[1]
        if actual_digest != expected_digest or identity._digest != expected_digest:
            raise RuntimeError(
                "profile execution identity differs from its issuance snapshot"
            )
        expected_config = snapshot[2]
        context_digest = snapshot[3]
        issuance_environment = snapshot[4]
        live_environment = {
            name: os.environ.get(name) for name in PROFILE_REQUIRED_ENVIRONMENT
        }
        fixed_environment = dict(PROFILE_REQUIRED_ENVIRONMENT)
        if (
            dict(identity.required_environment) != dict(issuance_environment)
            or dict(issuance_environment) != fixed_environment
            or live_environment != fixed_environment
        ):
            raise RuntimeError(
                "profile execution environment drift after identity capture: "
                f"fixed={fixed_environment!r}, issuance="
                f"{dict(issuance_environment)!r}, identity="
                f"{dict(identity.required_environment)!r}, live={live_environment!r}"
            )
        validate_live_launch_invocation(identity.launch, expected_config)
        current_provenance = build_provenance(expected_config)
        if (
            current_provenance.digest != context_digest
            or identity.context_digest != context_digest
        ):
            raise RuntimeError(
                "profile execution provenance/context drift after identity capture"
            )

    def capture_identity(
        profile_kind: Literal["serial_baseline", "three_gpu_production"],
        *,
        launch: LaunchInvocation,
        expected_config: LingConfig,
        context_digest: str,
        role_devices: Mapping[str, torch.device] | None = None,
    ) -> ProfileExecutionIdentity:
        """Capture exact launch, environment, and physical CUDA properties."""

        _profile_schema(profile_kind)
        if not isinstance(launch, LaunchInvocation):
            raise TypeError("profile execution identity requires a launch identity")
        if type(expected_config) is not LingConfig:
            raise TypeError("profile execution identity requires an exact LingConfig")
        context_digest = _require_sha256(
            context_digest,
            "profile execution context digest",
        )
        current_provenance = build_provenance(expected_config)
        if current_provenance.digest != context_digest:
            raise RuntimeError(
                "profile execution context digest differs from current provenance: "
                f"expected={current_provenance.digest}, got={context_digest}"
            )
        validate_live_launch_invocation(launch, expected_config)
        if not torch.cuda.is_available():
            raise RuntimeError("profile execution identity requires CUDA")
        count = torch.cuda.device_count()
        expected_roles = _PROFILE_ROLE_DEVICE_UUIDS[profile_kind]
        expected_count = len(set(expected_roles.values()))
        if type(count) is not int or count != expected_count:
            raise RuntimeError(
                f"{profile_kind} profile requires exactly {expected_count} visible CUDA "
                f"device{'s' if expected_count != 1 else ''}, got {count!r}"
            )
        visible_records = tuple(
            _cuda_property_identity(index) for index in range(count)
        )
        visible_uuids = tuple(record[0] for record in visible_records)
        names = {uuid: name for uuid, name, _ in visible_records}
        capabilities = {
            uuid: capability for uuid, _, capability in visible_records
        }

        if profile_kind == "serial_baseline":
            if role_devices is not None:
                raise RuntimeError(
                    "serial baseline profile rejects caller-supplied role devices"
                )
            current = torch.cuda.current_device()
            if type(current) is not int or not 0 <= current < count:
                raise RuntimeError(
                    f"profile current CUDA device is invalid: {current!r}"
                )
            role_uuids = {"student": visible_uuids[current]}
        else:
            if not isinstance(role_devices, Mapping) or set(role_devices) != set(
                expected_roles
            ):
                raise RuntimeError(
                    "three_gpu_production profile requires explicit teacher_0, "
                    "teacher_1, and student CUDA role devices"
                )
            role_uuids: dict[str, str] = {}
            for role, device in role_devices.items():
                if not isinstance(device, torch.device) or device.type != "cuda":
                    raise RuntimeError(
                        f"profile role {role} must be an explicit CUDA device"
                    )
                logical_index = device.index
                if type(logical_index) is not int or not 0 <= logical_index < count:
                    raise RuntimeError(
                        f"profile role {role} has invalid CUDA logical device {device}"
                    )
                role_uuids[role] = visible_uuids[logical_index]

        environment = {
            name: os.environ.get(name)
            for name in PROFILE_REQUIRED_ENVIRONMENT
        }
        return issue_identity(
            profile_kind=profile_kind,
            role_device_uuids=role_uuids,
            visible_device_uuids=visible_uuids,
            device_names=names,
            compute_capabilities=capabilities,
            launch=launch,
            required_environment=environment,
            expected_config=expected_config,
            context_digest=context_digest,
        )

    return capture_identity, validate_identity


(
    capture_profile_execution_identity,
    validate_profile_execution_identity,
) = _build_profile_identity_api()
del _build_profile_identity_api


def _operation_payload(operation: OperationFlops) -> dict[str, object]:
    return {
        "name": operation.name,
        "flop_count": operation.flop_count,
        "precision": operation.precision,
        "formula_version": operation.formula_version,
    }


def _report_payload(report: ComponentFlopReport) -> dict[str, object]:
    return {
        "component": report.component,
        "device_uuid": report.device_uuid,
        "precision": report.precision,
        "physical_tokens": report.physical_tokens,
        "eligible_tokens": report.eligible_tokens,
        "flops": report.flops,
        "operations": [_operation_payload(item) for item in report.operations],
        "token_basis": report.token_basis,
        "formula_version": report.formula_version,
    }


def _validate_token_counts(physical_tokens: int, eligible_tokens: int) -> None:
    physical = _require_exact_integer(physical_tokens, "physical tokens", minimum=1)
    eligible = _require_exact_integer(eligible_tokens, "eligible tokens", minimum=0)
    if eligible > physical:
        raise RuntimeError(
            "eligible tokens cannot exceed physical tokens: "
            f"eligible={eligible}, physical={physical}"
        )


def active_teacher_fp8_flops(
    *,
    physical_tokens: int,
    routed_expert_flops_per_token: int,
    shared_expert_flops_per_token: int,
    dense_linear_flops_per_token: int,
    routed_expert_count: int = 8,
) -> int:
    """Count the teacher's active FP8 routed and shared expert work."""

    tokens = _require_exact_integer(physical_tokens, "physical tokens", minimum=1)
    routed_count = _require_exact_integer(
        routed_expert_count,
        "routed expert count",
        minimum=1,
    )
    if routed_count != 8:
        raise RuntimeError(
            "teacher FLOP accounting requires exactly eight routed experts, "
            f"got {routed_count!r}"
        )
    routed = _require_exact_integer(
        routed_expert_flops_per_token,
        "routed-expert FLOPs/token",
        minimum=1,
    )
    shared = _require_exact_integer(
        shared_expert_flops_per_token,
        "shared-expert FLOPs/token",
        minimum=1,
    )
    dense_linear = _require_exact_integer(
        dense_linear_flops_per_token,
        "other dense-linear FP8 FLOPs/token",
        minimum=1,
    )
    per_token = (8 * routed) + shared + dense_linear
    if per_token <= 0:
        raise RuntimeError("teacher FP8 FLOP accounting must contain positive work")
    return tokens * per_token


def teacher_bf16_flops(
    *,
    physical_tokens: int,
    kda_flops_per_token: int,
    mla_flops_per_token: int,
    attention_flops_per_token: int,
) -> int:
    """Count teacher attention work with BF16 inputs and FP32 accumulation."""

    tokens = _require_exact_integer(physical_tokens, "physical tokens", minimum=1)
    kda = _require_exact_integer(kda_flops_per_token, "KDA FLOPs/token", minimum=1)
    mla = _require_exact_integer(mla_flops_per_token, "MLA FLOPs/token", minimum=1)
    attention = _require_exact_integer(
        attention_flops_per_token,
        "attention FLOPs/token",
        minimum=1,
    )
    per_token = kda + mla + attention
    if per_token <= 0:
        raise RuntimeError("teacher BF16 FLOP accounting must contain positive work")
    return tokens * per_token


def student_training_flops(*, forward_flops: int, aot_backward_flops: int) -> int:
    forward = _require_exact_integer(forward_flops, "forward FLOPs", minimum=1)
    backward = _require_exact_integer(
        aot_backward_flops,
        "AOTAutograd backward FLOPs",
        minimum=1,
    )
    return forward + backward


def validate_hardware_peak(
    peak: HardwarePeak,
    expected_uuid: str,
    expected_precision: str,
) -> None:
    peak = _require_config_bound_hardware_peak(peak)
    uuid = _require_single_device_uuid(peak.device_uuid, "hardware peak device UUID")
    expected_uuid = _require_single_device_uuid(expected_uuid, "expected device UUID")
    if uuid != expected_uuid:
        raise RuntimeError(
            f"hardware peak device UUID mismatch: expected {expected_uuid}, got {uuid}"
        )

    precision = _require_nonempty_string(peak.precision, "hardware peak precision")
    expected_precision = _require_nonempty_string(
        expected_precision,
        "expected precision",
    )
    if precision != expected_precision:
        raise RuntimeError(
            "hardware peak precision mismatch: "
            f"expected {expected_precision!r}, got {precision!r}"
        )

    _require_nonempty_string(peak.gpu_name, "hardware peak GPU name")
    _require_exact_integer(
        peak.dense_peak_flop_s,
        "dense peak FLOP/s",
        minimum=1,
    )
    if peak.verified is not True:
        raise RuntimeError("MFU requires a verified dense non-sparsity peak")
    if peak.peak_basis != _DENSE_PEAK_BASIS:
        raise RuntimeError(
            "MFU requires a dense non-sparsity peak; "
            f"got {peak.peak_basis!r}"
        )
    if peak.unit != _FLOP_S_UNIT:
        raise RuntimeError(
            f"MFU peak unit must be {_FLOP_S_UNIT}, got {peak.unit!r}"
        )

    _require_nonempty_string(peak.source_url, "peak source URL")
    _require_nonempty_string(peak.source_sha256, "peak source SHA-256")


def _build_controlled_report_api():
    """Create one module-private issuance authority and its public API."""

    seal = object()
    operation_registry: dict[int, tuple[object, ...]] = {}
    report_registry: dict[int, tuple[object, ...]] = {}

    schemas = {
        _TEACHER_FP8_COMPONENT: (
            _FP8_PRECISION,
            (
                "teacher_routed_experts",
                "teacher_shared_expert",
                "teacher_dense_linears",
            ),
        ),
        _TEACHER_BF16_COMPONENT: (
            _BF16_PRECISION,
            ("teacher_kda", "teacher_mla", "teacher_attention"),
        ),
        _STUDENT_BF16_COMPONENT: (
            _BF16_PRECISION,
            ("student_forward", "student_aot_backward"),
        ),
    }
    device_roles = {
        _TEACHER_FP8_COMPONENT: ("teacher", _TEACHER_DEVICE_UUIDS),
        _TEACHER_BF16_COMPONENT: ("teacher", _TEACHER_DEVICE_UUIDS),
        _STUDENT_BF16_COMPONENT: ("student", _STUDENT_DEVICE_UUIDS),
    }

    def require_component_device_role(component: str, device_uuid: str) -> None:
        role = device_roles.get(component)
        if role is None:
            raise RuntimeError(
                f"component has no exact device role contract: {component!r}"
            )
        role_name, allowed_uuids = role
        if device_uuid not in allowed_uuids:
            raise RuntimeError(
                f"{role_name} device role rejects UUID {device_uuid!r}; "
                f"allowed={tuple(sorted(allowed_uuids))!r}"
            )

    def issue_operation(
        *,
        name: str,
        flop_count: int,
        precision: str,
    ) -> OperationFlops:
        name = _require_nonempty_string(name, "operation name")
        flop_count = _require_exact_integer(
            flop_count,
            f"operation {name} FLOPs",
            minimum=1,
        )
        precision = _require_nonempty_string(precision, "operation precision")
        operation = object.__new__(OperationFlops)
        object.__setattr__(operation, "name", name)
        object.__setattr__(operation, "flop_count", flop_count)
        object.__setattr__(operation, "precision", precision)
        object.__setattr__(operation, "formula_version", _FORMULA_VERSION)
        expected_digest = _canonical_digest(_operation_payload(operation))
        object.__setattr__(operation, "_digest", expected_digest)
        object.__setattr__(operation, "_seal", seal)

        identifier = id(operation)

        def remove(reference: weakref.ReferenceType[OperationFlops]) -> None:
            current = operation_registry.get(identifier)
            if current is not None and current[0] is reference:
                operation_registry.pop(identifier, None)

        reference = weakref.ref(operation, remove)
        operation_registry[identifier] = (
            reference,
            expected_digest,
            name,
            flop_count,
            precision,
            _FORMULA_VERSION,
        )
        return operation

    def issue_report(
        *,
        component: str,
        device_uuid: str,
        precision: str,
        physical_tokens: int,
        eligible_tokens: int,
        operations: tuple[OperationFlops, ...],
    ) -> ComponentFlopReport:
        device_uuid = _require_single_device_uuid(
            device_uuid,
            "component single device UUID",
        )
        require_component_device_role(component, device_uuid)
        _validate_token_counts(physical_tokens, eligible_tokens)
        report = object.__new__(ComponentFlopReport)
        object.__setattr__(report, "component", component)
        object.__setattr__(report, "device_uuid", device_uuid)
        object.__setattr__(report, "precision", precision)
        object.__setattr__(report, "physical_tokens", physical_tokens)
        object.__setattr__(report, "eligible_tokens", eligible_tokens)
        total = sum(operation.flop_count for operation in operations)
        object.__setattr__(report, "flops", total)
        object.__setattr__(report, "operations", operations)
        object.__setattr__(report, "token_basis", "physical")
        object.__setattr__(report, "formula_version", _FORMULA_VERSION)
        expected_digest = _canonical_digest(_report_payload(report))
        object.__setattr__(report, "_digest", expected_digest)
        object.__setattr__(report, "_seal", seal)

        identifier = id(report)

        def remove(reference: weakref.ReferenceType[ComponentFlopReport]) -> None:
            current = report_registry.get(identifier)
            if current is not None and current[0] is reference:
                report_registry.pop(identifier, None)

        reference = weakref.ref(report, remove)
        report_registry[identifier] = (
            reference,
            expected_digest,
            component,
            precision,
            tuple(operation.name for operation in operations),
            total,
            physical_tokens,
            eligible_tokens,
            _FORMULA_VERSION,
        )
        return report

    def validate_report(report: ComponentFlopReport) -> None:
        if type(report) is not ComponentFlopReport or getattr(
            report,
            "_seal",
            None,
        ) is not seal:
            raise RuntimeError(
                "component FLOP report was not produced by a controlled report factory"
            )
        snapshot = report_registry.get(id(report))
        if snapshot is None or snapshot[0]() is not report:
            raise RuntimeError(
                "component FLOP report was not produced by a controlled report factory"
            )
        try:
            actual_digest = _canonical_digest(_report_payload(report))
        except (AttributeError, TypeError, ValueError) as error:
            raise RuntimeError(
                "component FLOP report was not produced by a controlled report factory"
            ) from error
        expected_digest = snapshot[1]
        if actual_digest != expected_digest or report._digest != expected_digest:
            raise RuntimeError("component report differs from its issuance snapshot")

        _require_nonempty_string(report.component, "component name")
        _require_single_device_uuid(report.device_uuid, "component single device UUID")
        _require_nonempty_string(report.precision, "component precision")
        physical_tokens = _require_exact_integer(
            report.physical_tokens,
            "physical tokens",
            minimum=1,
        )
        eligible_tokens = _require_exact_integer(
            report.eligible_tokens,
            "eligible tokens",
            minimum=0,
        )
        if eligible_tokens > physical_tokens:
            raise RuntimeError(
                "eligible tokens cannot exceed physical tokens: "
                f"eligible={eligible_tokens}, physical={physical_tokens}"
            )
        if report.token_basis != "physical":
            raise RuntimeError(
                "MFU FLOPs and throughput must use physical tokens; "
                f"got {report.token_basis!r}"
            )
        flops = _require_exact_integer(report.flops, "component FLOPs", minimum=1)
        if not isinstance(report.operations, tuple) or not report.operations:
            raise RuntimeError("component report has no controlled operation records")

        schema = schemas.get(report.component)
        if schema is None:
            raise RuntimeError(
                f"component report has unknown controlled schema: {report.component!r}"
            )
        expected_precision, expected_operation_names = schema
        require_component_device_role(report.component, report.device_uuid)
        current_operation_names = tuple(item.name for item in report.operations)
        issued_operation_names = snapshot[4]
        if (
            report.component != snapshot[2]
            or report.precision != snapshot[3]
            or current_operation_names != issued_operation_names
            or flops != snapshot[5]
            or physical_tokens != snapshot[6]
            or eligible_tokens != snapshot[7]
            or report.formula_version != snapshot[8]
        ):
            raise RuntimeError("component report schema differs from issuance snapshot")
        if report.precision != expected_precision:
            raise RuntimeError(
                "component report precision schema mismatch: "
                f"expected={expected_precision!r}, got={report.precision!r}"
            )
        if report.formula_version != _FORMULA_VERSION:
            raise RuntimeError(
                "component report formula provenance mismatch: "
                f"expected={_FORMULA_VERSION!r}, got={report.formula_version!r}"
            )

        operation_sum = 0
        for operation in report.operations:
            if type(operation) is not OperationFlops or getattr(
                operation,
                "_seal",
                None,
            ) is not seal:
                raise RuntimeError(
                    "component contains an operation without controlled factory provenance"
                )
            operation_snapshot = operation_registry.get(id(operation))
            if operation_snapshot is None or operation_snapshot[0]() is not operation:
                raise RuntimeError(
                    "component contains an operation without controlled factory provenance"
                )
            try:
                actual_operation_digest = _canonical_digest(
                    _operation_payload(operation)
                )
            except (AttributeError, TypeError, ValueError) as error:
                raise RuntimeError(
                    "component contains an operation without controlled factory provenance"
                ) from error
            expected_operation_digest = operation_snapshot[1]
            if (
                actual_operation_digest != expected_operation_digest
                or operation._digest != expected_operation_digest
            ):
                raise RuntimeError("component operation differs from issuance snapshot")
            name = _require_nonempty_string(operation.name, "operation name")
            operation_flops = _require_exact_integer(
                operation.flop_count,
                f"operation {name} FLOPs",
                minimum=1,
            )
            operation_precision = _require_nonempty_string(
                operation.precision,
                f"operation {name} precision",
            )
            if (
                name != operation_snapshot[2]
                or operation_flops != operation_snapshot[3]
                or operation_precision != operation_snapshot[4]
                or operation.formula_version != operation_snapshot[5]
            ):
                raise RuntimeError(
                    "component operation schema differs from issuance snapshot"
                )
            operation_sum += operation_flops
            if operation_precision != expected_precision:
                raise RuntimeError(
                    "component operation precision schema mismatch: "
                    f"operation={name!r}, expected={expected_precision!r}, "
                    f"got={operation_precision!r}"
                )
            if operation.formula_version != _FORMULA_VERSION:
                raise RuntimeError(f"operation {name} formula provenance mismatch")
        if current_operation_names != expected_operation_names:
            raise RuntimeError(
                "component operation schema mismatch: "
                f"expected={expected_operation_names!r}, "
                f"got={current_operation_names!r}"
            )
        if operation_sum != flops:
            raise RuntimeError(
                "component operation FLOP sum mismatch: "
                f"expected {flops}, got {operation_sum}"
            )

    def teacher_fp8_report(
        *,
        device_uuid: str,
        physical_tokens: int,
        eligible_tokens: int,
        routed_expert_flops_per_token: int,
        shared_expert_flops_per_token: int,
        dense_linear_flops_per_token: int,
        routed_expert_count: int = 8,
    ) -> ComponentFlopReport:
        tokens = _require_exact_integer(
            physical_tokens,
            "physical tokens",
            minimum=1,
        )
        routed_count = _require_exact_integer(
            routed_expert_count,
            "routed expert count",
            minimum=1,
        )
        total = active_teacher_fp8_flops(
            physical_tokens=tokens,
            routed_expert_flops_per_token=routed_expert_flops_per_token,
            shared_expert_flops_per_token=shared_expert_flops_per_token,
            dense_linear_flops_per_token=dense_linear_flops_per_token,
            routed_expert_count=routed_count,
        )
        operations = (
            issue_operation(
                name="teacher_routed_experts",
                flop_count=(
                    tokens * routed_count * routed_expert_flops_per_token
                ),
                precision=_FP8_PRECISION,
            ),
            issue_operation(
                name="teacher_shared_expert",
                flop_count=tokens * shared_expert_flops_per_token,
                precision=_FP8_PRECISION,
            ),
            issue_operation(
                name="teacher_dense_linears",
                flop_count=tokens * dense_linear_flops_per_token,
                precision=_FP8_PRECISION,
            ),
        )
        if sum(operation.flop_count for operation in operations) != total:
            raise RuntimeError("internal teacher FP8 operation accounting drift")
        return issue_report(
            component=_TEACHER_FP8_COMPONENT,
            device_uuid=device_uuid,
            precision=_FP8_PRECISION,
            physical_tokens=tokens,
            eligible_tokens=eligible_tokens,
            operations=operations,
        )

    def teacher_bf16_report(
        *,
        device_uuid: str,
        physical_tokens: int,
        eligible_tokens: int,
        kda_flops_per_token: int,
        mla_flops_per_token: int,
        attention_flops_per_token: int,
    ) -> ComponentFlopReport:
        tokens = _require_exact_integer(
            physical_tokens,
            "physical tokens",
            minimum=1,
        )
        total = teacher_bf16_flops(
            physical_tokens=tokens,
            kda_flops_per_token=kda_flops_per_token,
            mla_flops_per_token=mla_flops_per_token,
            attention_flops_per_token=attention_flops_per_token,
        )
        operations = (
            issue_operation(
                name="teacher_kda",
                flop_count=tokens * kda_flops_per_token,
                precision=_BF16_PRECISION,
            ),
            issue_operation(
                name="teacher_mla",
                flop_count=tokens * mla_flops_per_token,
                precision=_BF16_PRECISION,
            ),
            issue_operation(
                name="teacher_attention",
                flop_count=tokens * attention_flops_per_token,
                precision=_BF16_PRECISION,
            ),
        )
        if sum(operation.flop_count for operation in operations) != total:
            raise RuntimeError("internal teacher BF16 operation accounting drift")
        return issue_report(
            component=_TEACHER_BF16_COMPONENT,
            device_uuid=device_uuid,
            precision=_BF16_PRECISION,
            physical_tokens=tokens,
            eligible_tokens=eligible_tokens,
            operations=operations,
        )

    def student_bf16_training_report(
        *,
        device_uuid: str,
        physical_tokens: int,
        eligible_tokens: int,
        forward_flops: int,
        aot_backward_flops: int,
    ) -> ComponentFlopReport:
        total = student_training_flops(
            forward_flops=forward_flops,
            aot_backward_flops=aot_backward_flops,
        )
        operations = (
            issue_operation(
                name="student_forward",
                flop_count=forward_flops,
                precision=_BF16_PRECISION,
            ),
            issue_operation(
                name="student_aot_backward",
                flop_count=aot_backward_flops,
                precision=_BF16_PRECISION,
            ),
        )
        if sum(operation.flop_count for operation in operations) != total:
            raise RuntimeError("internal student BF16 operation accounting drift")
        return issue_report(
            component=_STUDENT_BF16_COMPONENT,
            device_uuid=device_uuid,
            precision=_BF16_PRECISION,
            physical_tokens=physical_tokens,
            eligible_tokens=eligible_tokens,
            operations=operations,
        )

    def component_mfu(
        report: ComponentFlopReport,
        gpu_seconds: float,
        peak: HardwarePeak,
    ) -> float:
        validate_report(report)
        if isinstance(gpu_seconds, bool) or not isinstance(
            gpu_seconds,
            (int, float),
        ):
            raise RuntimeError(
                "CUDA-event seconds must be a positive finite number, "
                f"got {gpu_seconds!r}"
            )
        seconds = float(gpu_seconds)
        if not math.isfinite(seconds) or seconds <= 0.0:
            raise RuntimeError(
                "CUDA-event seconds must be positive and finite, "
                f"got {gpu_seconds!r}"
            )
        validate_hardware_peak(
            peak,
            expected_uuid=report.device_uuid,
            expected_precision=report.precision,
        )
        achieved_flop_s = report.flops / seconds
        return achieved_flop_s / peak.dense_peak_flop_s

    return (
        teacher_fp8_report,
        teacher_bf16_report,
        student_bf16_training_report,
        component_mfu,
    )


(
    teacher_fp8_report,
    teacher_bf16_report,
    student_bf16_training_report,
    component_mfu,
) = _build_controlled_report_api()
del _build_controlled_report_api
