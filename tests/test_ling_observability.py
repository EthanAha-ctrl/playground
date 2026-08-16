from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import pytest
import torch

import ling_observability as observability_module
from ling_contract import (
    HardwarePeak,
    Provenance,
    build_provenance,
    load_config,
    resolved_config_payload,
)
from ling_launch import LaunchInvocation, capture_launch_invocation
from ling_observability import (
    ComponentFlopReport,
    OperationFlops,
    PROFILE_REQUIRED_ENVIRONMENT,
    ProfileExecutionIdentity,
    ProfileReceipt,
    ProfileSample,
    TwentyMicrobatchProfiler,
    active_teacher_fp8_flops,
    capture_profile_execution_identity,
    component_mfu,
    profile_receipt_path,
    publish_profile_receipt_atomic,
    run_twenty_microbatch_profile,
    student_bf16_training_report,
    student_training_flops,
    teacher_bf16_flops,
    teacher_bf16_report,
    teacher_fp8_report,
    validate_profile_execution_identity,
    validate_hardware_peak,
)


CONFIG_PATH = Path("configs/ling_router_distillation.json")
ADA_UUID = "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9"
FIRST_5070_UUID = "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a"
BF16_PRECISION = "bfloat16_fp32_accumulate"
FP8_PRECISION = "fp8_e4m3_fp32_accumulate"
SECOND_5070_UUID = "GPU-08efc851-3af7-db20-e287-24763d6d2e34"
PROFILE_CONFIG = load_config(CONFIG_PATH)
PROFILE_PROVENANCE = build_provenance(PROFILE_CONFIG)

SERIAL_CUDA_COMPONENTS = (
    "student_target_h2d",
    "student_forward_loss",
    "loss_finite_check",
    "student_backward",
)
SERIAL_BOUNDARY_CUDA_COMPONENTS = (
    "finite_checks",
    "gradient_clip",
    "optimizer_step",
)
SERIAL_WALL_COMPONENTS = (
    "teacher_forward_hidden",
    "teacher_artifact_load",
    "target_assembly",
    "tokenize_pack",
    "metrics_fsync",
    "checkpoint",
    "evaluation",
)
THREE_GPU_ALWAYS_CUDA_COMPONENTS = (
    "teacher_0_forward_hidden",
    "teacher_1_forward_hidden",
    "teacher_0_d2h",
    "teacher_1_d2h",
    "producer_0_target_h2d",
    "producer_1_target_h2d",
    "student_forward_loss",
    "loss_finite_check",
    "student_backward",
)
THREE_GPU_BOUNDARY_CUDA_COMPONENTS = (
    "finite_checks",
    "gradient_clip",
    "optimizer_step",
)
THREE_GPU_WALL_COMPONENTS = (
    "tokenize_pack",
    "queue_wait",
    "metrics_fsync",
    "checkpoint",
    "evaluation",
)


def _profile_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> LaunchInvocation:
    config_path = (tmp_path / "profile-config.json").absolute()
    config = PROFILE_CONFIG
    monkeypatch.setattr(
        observability_module,
        "build_provenance",
        lambda actual: (
            PROFILE_PROVENANCE
            if actual == PROFILE_CONFIG
            else build_provenance(actual)
        ),
    )
    config_path.write_text(
        json.dumps(resolved_config_payload(config), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    argv = ("--config", str(config_path))
    cmdline = (str(Path(sys.executable).absolute()), *argv)
    raw = b"\0".join(os.fsencode(value) for value in cmdline) + b"\0"
    monkeypatch.setattr("ling_launch._process_cmdline", lambda pid: (raw, cmdline))
    return capture_launch_invocation(
        argv,
        executable=Path(sys.executable),
        config_path=config_path,
        expected_config=config,
    )


def _profile_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> ProfileExecutionIdentity:
    for name, expected in PROFILE_REQUIRED_ENVIRONMENT.items():
        monkeypatch.setenv(name, expected)
    monkeypatch.setattr(observability_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(observability_module.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(observability_module.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        observability_module.torch.cuda,
        "get_device_properties",
        lambda logical: __import__("types").SimpleNamespace(
            uuid=ADA_UUID.removeprefix("GPU-"),
            name="NVIDIA RTX 6000 Ada Generation",
            major=8,
            minor=9,
        ),
    )
    config = PROFILE_CONFIG
    provenance = PROFILE_PROVENANCE
    return capture_profile_execution_identity(
        "serial_baseline",
        launch=_profile_launch(tmp_path, monkeypatch),
        expected_config=config,
        context_digest=provenance.digest,
    )


def _profile_binding() -> dict[str, object]:
    return {
        "expected_config": PROFILE_CONFIG,
        "context_digest": PROFILE_PROVENANCE.digest,
    }


def _serial_profile_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> ProfileReceipt:
    clock = iter(range(0, 10_000_000_000, 1_000_000))
    monkeypatch.setattr(
        observability_module.time,
        "perf_counter_ns",
        lambda: next(clock),
    )
    monkeypatch.setattr(observability_module.torch.cuda, "Event", _FakeCudaEvent)
    return run_twenty_microbatch_profile(
        _serial_profile_callback,
        profile_kind="serial_baseline",
    )


def _peak(
    *,
    device_uuid: str = ADA_UUID,
    precision: str = BF16_PRECISION,
) -> HardwarePeak:
    return load_config(CONFIG_PATH).observability.hardware_peak(
        device_uuid,
        precision,
    )


def _student_report(
    *,
    device_uuid: object = ADA_UUID,
    physical_tokens: int = 8_192,
    eligible_tokens: int = 4_096,
) -> ComponentFlopReport:
    return student_bf16_training_report(
        device_uuid=device_uuid,  # type: ignore[arg-type]
        physical_tokens=physical_tokens,
        eligible_tokens=eligible_tokens,
        forward_flops=8_000,
        aot_backward_flops=12_000,
    )


def _tamper(record: object, field: str, value: object) -> object:
    changed = copy.copy(record)
    object.__setattr__(changed, field, value)
    return changed


def _digest(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def test_teacher_fp8_flops_counts_eight_routed_shared_and_dense_once() -> None:
    assert active_teacher_fp8_flops(
        physical_tokens=10,
        routed_expert_flops_per_token=100,
        shared_expert_flops_per_token=25,
        dense_linear_flops_per_token=17,
    ) == 8_420


def test_teacher_bf16_flops_counts_kda_mla_and_attention() -> None:
    assert teacher_bf16_flops(
        physical_tokens=10,
        kda_flops_per_token=7,
        mla_flops_per_token=11,
        attention_flops_per_token=13,
    ) == 310


def test_teacher_active_moe_flops_rejects_a_different_routed_count() -> None:
    with pytest.raises(RuntimeError, match="exactly eight routed experts"):
        active_teacher_fp8_flops(
            physical_tokens=10,
            routed_expert_flops_per_token=100,
            shared_expert_flops_per_token=25,
            dense_linear_flops_per_token=17,
            routed_expert_count=128,
        )


@pytest.mark.parametrize("invalid_count", (8.0, True))
def test_teacher_fp8_flops_rejects_non_integer_routed_count(
    invalid_count: object,
) -> None:
    with pytest.raises(RuntimeError, match="routed expert count must be an integer"):
        active_teacher_fp8_flops(
            physical_tokens=10,
            routed_expert_flops_per_token=100,
            shared_expert_flops_per_token=25,
            dense_linear_flops_per_token=17,
            routed_expert_count=invalid_count,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "zero_field",
    (
        "routed_expert_flops_per_token",
        "shared_expert_flops_per_token",
        "dense_linear_flops_per_token",
    ),
)
def test_teacher_fp8_flops_rejects_each_zero_or_unknown_required_term(
    zero_field: str,
) -> None:
    values = {
        "physical_tokens": 10,
        "routed_expert_flops_per_token": 100,
        "shared_expert_flops_per_token": 25,
        "dense_linear_flops_per_token": 17,
    }
    values[zero_field] = 0
    with pytest.raises(RuntimeError, match="must be an integer >= 1"):
        active_teacher_fp8_flops(**values)


@pytest.mark.parametrize(
    "zero_field",
    (
        "kda_flops_per_token",
        "mla_flops_per_token",
        "attention_flops_per_token",
    ),
)
def test_teacher_bf16_flops_rejects_each_zero_or_unknown_required_term(
    zero_field: str,
) -> None:
    values = {
        "physical_tokens": 10,
        "kda_flops_per_token": 7,
        "mla_flops_per_token": 11,
        "attention_flops_per_token": 13,
    }
    values[zero_field] = 0
    with pytest.raises(RuntimeError, match="must be an integer >= 1"):
        teacher_bf16_flops(**values)


def test_student_training_flops_adds_explicit_forward_and_aot_backward() -> None:
    assert student_training_flops(
        forward_flops=12_345,
        aot_backward_flops=23_456,
    ) == 35_801


def test_canonical_peak_and_controlled_report_publish_device_local_mfu() -> None:
    peak = _peak()
    report = _student_report()
    assert isinstance(peak, HardwarePeak)
    assert component_mfu(report, 0.5, peak) == pytest.approx(
        40_000 / 364_200_000_000_000
    )


def test_component_mfu_does_not_use_eligible_tokens() -> None:
    first = component_mfu(_student_report(eligible_tokens=1), 0.5, _peak())
    second = component_mfu(_student_report(eligible_tokens=8_192), 0.5, _peak())
    assert first == second == pytest.approx(40_000 / 364_200_000_000_000)


def test_hardware_peak_cannot_be_self_signed_by_a_caller() -> None:
    with pytest.raises(TypeError):
        HardwarePeak(
            device_uuid=ADA_UUID,
            gpu_name="NVIDIA RTX 6000 Ada Generation",
            precision=BF16_PRECISION,
            dense_peak_flop_s=999_999_999,
            source_url="https://nvidia.com/fabricated.pdf",
            source_sha256="0" * 64,
            verified=True,
            peak_basis="dense_non_sparsity",
            unit="FLOP/s",
            verification_note="caller self-signed",
        )


def test_copied_canonical_peak_loses_load_config_provenance() -> None:
    copied = copy.copy(_peak())
    with pytest.raises(RuntimeError, match="config provenance"):
        component_mfu(_student_report(), 0.5, copied)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("verified", False),
        ("source_sha256", ""),
        ("peak_basis", "sparse"),
        ("dense_peak_flop_s", 0),
        ("unit", "AI TOPS"),
        ("source_url", "https://example.com/spec.pdf"),
    ],
)
def test_component_mfu_rejects_tampered_config_peak(
    field: str,
    value: object,
) -> None:
    tampered = _tamper(_peak(), field, value)
    with pytest.raises(RuntimeError, match="config provenance"):
        component_mfu(
            _student_report(),
            0.5,
            tampered,  # type: ignore[arg-type]
        )


def test_hardware_peak_must_match_exact_uuid_and_precision() -> None:
    with pytest.raises(RuntimeError, match="device UUID"):
        validate_hardware_peak(
            _peak(),
            expected_uuid=FIRST_5070_UUID,
            expected_precision=BF16_PRECISION,
        )
    with pytest.raises(RuntimeError, match="precision"):
        validate_hardware_peak(
            _peak(device_uuid=FIRST_5070_UUID, precision=FP8_PRECISION),
            expected_uuid=FIRST_5070_UUID,
            expected_precision=BF16_PRECISION,
        )


@pytest.mark.parametrize("seconds", [0.0, -1.0, math.nan, math.inf])
def test_component_mfu_requires_positive_finite_cuda_event_seconds(
    seconds: float,
) -> None:
    with pytest.raises(RuntimeError, match="CUDA-event seconds"):
        component_mfu(_student_report(), seconds, _peak())


def test_operation_and_report_cannot_be_self_signed_by_a_caller() -> None:
    with pytest.raises(TypeError):
        OperationFlops(
            name="6N",
            flop_count=20_000,
            verified=True,
            precision=BF16_PRECISION,
            method="6N",
        )
    with pytest.raises(TypeError):
        ComponentFlopReport(
            component="fabricated",
            device_uuid=ADA_UUID,
            precision=BF16_PRECISION,
            physical_tokens=8_192,
            flops=20_000,
            operations=(),
            eligible_tokens=4_096,
            token_basis="physical",
        )


def test_component_mfu_rejects_a_fabricated_report_instance() -> None:
    fabricated = object.__new__(ComponentFlopReport)
    object.__setattr__(fabricated, "component", "fabricated")
    with pytest.raises(RuntimeError, match="controlled report factory"):
        component_mfu(fabricated, 0.5, _peak())


def test_caller_cannot_copy_and_self_sign_a_report_digest() -> None:
    original = _student_report()
    forged_forward = copy.copy(original.operations[0])
    object.__setattr__(forged_forward, "flop_count", 9_000)
    object.__setattr__(
        forged_forward,
        "_digest",
        _digest(
            {
                "name": forged_forward.name,
                "flop_count": forged_forward.flop_count,
                "precision": forged_forward.precision,
                "formula_version": forged_forward.formula_version,
            }
        ),
    )
    forged = copy.copy(original)
    object.__setattr__(
        forged,
        "operations",
        (forged_forward, original.operations[1]),
    )
    object.__setattr__(forged, "flops", 21_000)
    object.__setattr__(
        forged,
        "_digest",
        _digest(
            {
                "component": forged.component,
                "device_uuid": forged.device_uuid,
                "precision": forged.precision,
                "physical_tokens": forged.physical_tokens,
                "eligible_tokens": forged.eligible_tokens,
                "flops": forged.flops,
                "operations": [
                    {
                        "name": operation.name,
                        "flop_count": operation.flop_count,
                        "precision": operation.precision,
                        "formula_version": operation.formula_version,
                    }
                    for operation in forged.operations
                ],
                "token_basis": forged.token_basis,
                "formula_version": forged.formula_version,
            }
        ),
    )
    with pytest.raises(RuntimeError, match="controlled report factory"):
        component_mfu(forged, 0.5, _peak())


def test_caller_cannot_mutate_trusted_operation_and_self_sign_digests() -> None:
    report = _student_report()
    operation = report.operations[0]
    object.__setattr__(operation, "flop_count", 9_000)
    object.__setattr__(
        operation,
        "_digest",
        _digest(
            {
                "name": operation.name,
                "flop_count": operation.flop_count,
                "precision": operation.precision,
                "formula_version": operation.formula_version,
            }
        ),
    )
    object.__setattr__(report, "flops", 21_000)
    object.__setattr__(
        report,
        "_digest",
        _digest(
            {
                "component": report.component,
                "device_uuid": report.device_uuid,
                "precision": report.precision,
                "physical_tokens": report.physical_tokens,
                "eligible_tokens": report.eligible_tokens,
                "flops": report.flops,
                "operations": [
                    {
                        "name": item.name,
                        "flop_count": item.flop_count,
                        "precision": item.precision,
                        "formula_version": item.formula_version,
                    }
                    for item in report.operations
                ],
                "token_basis": report.token_basis,
                "formula_version": report.formula_version,
            }
        ),
    )
    with pytest.raises(RuntimeError, match="issuance snapshot"):
        component_mfu(report, 0.5, _peak())


def test_caller_cannot_mutate_trusted_report_and_self_sign_digest() -> None:
    report = _student_report()
    object.__setattr__(report, "eligible_tokens", 4_095)
    object.__setattr__(
        report,
        "_digest",
        _digest(
            {
                "component": report.component,
                "device_uuid": report.device_uuid,
                "precision": report.precision,
                "physical_tokens": report.physical_tokens,
                "eligible_tokens": report.eligible_tokens,
                "flops": report.flops,
                "operations": [
                    {
                        "name": item.name,
                        "flop_count": item.flop_count,
                        "precision": item.precision,
                        "formula_version": item.formula_version,
                    }
                    for item in report.operations
                ],
                "token_basis": report.token_basis,
                "formula_version": report.formula_version,
            }
        ),
    )
    with pytest.raises(RuntimeError, match="issuance snapshot"):
        component_mfu(report, 0.5, _peak())


def test_module_does_not_expose_report_signing_or_registration_entrypoints() -> None:
    exposed = set(dir(observability_module))
    assert {
        "_register_operation",
        "_register_report",
        "_make_operation",
        "_make_report",
    }.isdisjoint(exposed)


def test_controlled_factories_have_exact_component_precision_and_schema() -> None:
    fp8 = teacher_fp8_report(
        device_uuid=FIRST_5070_UUID,
        physical_tokens=10,
        eligible_tokens=8,
        routed_expert_flops_per_token=100,
        shared_expert_flops_per_token=25,
        dense_linear_flops_per_token=17,
    )
    assert fp8.component == "teacher_fp8_active_experts_and_linears"
    assert fp8.precision == FP8_PRECISION
    assert tuple(operation.name for operation in fp8.operations) == (
        "teacher_routed_experts",
        "teacher_shared_expert",
        "teacher_dense_linears",
    )
    assert fp8.flops == 8_420

    bf16 = teacher_bf16_report(
        device_uuid=FIRST_5070_UUID,
        physical_tokens=10,
        eligible_tokens=8,
        kda_flops_per_token=7,
        mla_flops_per_token=11,
        attention_flops_per_token=13,
    )
    assert bf16.component == "teacher_bf16_attention"
    assert bf16.precision == BF16_PRECISION
    assert tuple(operation.name for operation in bf16.operations) == (
        "teacher_kda",
        "teacher_mla",
        "teacher_attention",
    )
    assert bf16.flops == 310

    student = _student_report()
    assert student.component == "student_bf16_training"
    assert tuple(operation.name for operation in student.operations) == (
        "student_forward",
        "student_aot_backward",
    )


@pytest.mark.parametrize(
    "teacher_factory",
    (
        lambda: teacher_fp8_report(
            device_uuid=ADA_UUID,
            physical_tokens=10,
            eligible_tokens=8,
            routed_expert_flops_per_token=100,
            shared_expert_flops_per_token=25,
            dense_linear_flops_per_token=17,
        ),
        lambda: teacher_bf16_report(
            device_uuid=ADA_UUID,
            physical_tokens=10,
            eligible_tokens=8,
            kda_flops_per_token=7,
            mla_flops_per_token=11,
            attention_flops_per_token=13,
        ),
    ),
)
def test_teacher_reports_reject_ada_device_role(teacher_factory: object) -> None:
    with pytest.raises(RuntimeError, match="teacher device role"):
        teacher_factory()  # type: ignore[operator]


def test_student_report_rejects_5070_device_role() -> None:
    with pytest.raises(RuntimeError, match="student device role"):
        _student_report(device_uuid=FIRST_5070_UUID)


def test_component_mfu_rejects_tampered_report_schema() -> None:
    report = _student_report()
    tampered = _tamper(report, "component", "teacher_combined")
    with pytest.raises(RuntimeError, match="controlled report factory"):
        component_mfu(tampered, 0.5, _peak())  # type: ignore[arg-type]


def test_controlled_report_rejects_eligible_tokens_above_physical_tokens() -> None:
    with pytest.raises(RuntimeError, match="eligible tokens.*physical tokens"):
        _student_report(physical_tokens=8_192, eligible_tokens=8_193)


def test_controlled_report_rejects_cross_device_aggregation() -> None:
    with pytest.raises(RuntimeError, match="single device UUID"):
        _student_report(device_uuid=(ADA_UUID, FIRST_5070_UUID))


def test_observability_records_are_immutable() -> None:
    report = _student_report()
    with pytest.raises(FrozenInstanceError):
        report.flops = 1  # type: ignore[misc]


class _FakeCudaEvent:
    def __init__(self, *, enable_timing: bool) -> None:
        assert enable_timing is True
        self.stream = None
        self.synchronized = False

    def record(self, stream: object) -> None:
        self.stream = stream

    def synchronize(self) -> None:
        self.synchronized = True

    def elapsed_time(self, end: "_FakeCudaEvent") -> float:
        assert self.stream is not None
        assert end.stream is self.stream
        assert end.synchronized is True
        return 2.5


def _serial_profile_callback(
    invocation_index: int,
    profiler: TwentyMicrobatchProfiler,
) -> None:
    profiler.set_token_counts(
        physical_tokens=8_192,
        eligible_tokens=8_000 + (invocation_index % 2),
    )
    stream = object()
    for name in SERIAL_CUDA_COMPONENTS:
        profiler.record(name, stream, lambda: None)
    for name in SERIAL_BOUNDARY_CUDA_COMPONENTS:
        if invocation_index == 14:
            profiler.record(name, stream, lambda: None)
        else:
            profiler.record_absent(name)
    for name in SERIAL_WALL_COMPONENTS:
        if name in {"checkpoint", "evaluation"}:
            profiler.record_absent(name)
        else:
            profiler.record(name, None, lambda: None)


def _three_gpu_profile_callback(
    invocation_index: int,
    profiler: TwentyMicrobatchProfiler,
) -> None:
    profiler.set_token_counts(physical_tokens=8_192, eligible_tokens=8_000)
    stream = object()
    for name in THREE_GPU_ALWAYS_CUDA_COMPONENTS:
        profiler.record(name, stream, lambda: None)
    for name in THREE_GPU_BOUNDARY_CUDA_COMPONENTS:
        if invocation_index == 14:
            profiler.record(name, stream, lambda: None)
        else:
            profiler.record_absent(name)
    for name in THREE_GPU_WALL_COMPONENTS:
        if name in {"checkpoint", "evaluation"}:
            profiler.record_absent(name)
        else:
            profiler.record(name, None, lambda: None)


def test_profile_runs_exactly_two_warmups_then_twenty_measured_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(0, 10_000_000_000, 1_000_000))
    monkeypatch.setattr(observability_module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(observability_module.torch.cuda, "Event", _FakeCudaEvent)
    invocation_indices: list[int] = []

    def run_one(index: int, profiler: TwentyMicrobatchProfiler) -> None:
        invocation_indices.append(index)
        _serial_profile_callback(index, profiler)

    receipt = run_twenty_microbatch_profile(
        run_one,
        profile_kind="serial_baseline",
    )

    assert invocation_indices == [-2, -1, *range(20)]
    assert receipt.warmups == 2
    assert tuple(sample.index for sample in receipt.samples) == tuple(range(20))
    assert tuple(sample.physical_tokens for sample in receipt.samples) == (8_192,) * 20
    assert tuple(sample.eligible_tokens for sample in receipt.samples[:2]) == (8_000, 8_001)
    for sample in receipt.samples:
        assert set(sample.host_wall_seconds) == {
            *SERIAL_CUDA_COMPONENTS,
            *SERIAL_BOUNDARY_CUDA_COMPONENTS,
            *SERIAL_WALL_COMPONENTS,
        }
        expected_cuda = set(SERIAL_CUDA_COMPONENTS)
        if sample.index == 14:
            expected_cuda.update(SERIAL_BOUNDARY_CUDA_COMPONENTS)
        assert set(sample.cuda_seconds) == expected_cuda
        assert set(sample.cuda_seconds.values()) == {0.0025}
        assert sample.host_wall_seconds["checkpoint"] == 0.0
        assert sample.host_wall_seconds["evaluation"] == 0.0
        assert sample.host_wall_seconds["loss_finite_check"] > 0.0
        expected_boundary_occurrence = sample.index == 14
        assert (sample.host_wall_seconds["finite_checks"] > 0.0) is (
            expected_boundary_occurrence
        )
    assert dict(receipt.component_mfu) == {}
    assert set(receipt.unavailable_component_mfu) == {
        *SERIAL_CUDA_COMPONENTS,
        *SERIAL_BOUNDARY_CUDA_COMPONENTS,
        "teacher_forward_hidden",
    }
    assert all(receipt.unavailable_component_mfu.values())
    assert "EngineCore child-process boundary" in receipt.unavailable_component_mfu[
        "teacher_forward_hidden"
    ]


@pytest.mark.parametrize("sample_count", (19, 21))
def test_profile_receipt_rejects_any_count_except_twenty(
    monkeypatch: pytest.MonkeyPatch,
    sample_count: int,
) -> None:
    clock = iter(range(0, 10_000_000_000, 1_000_000))
    monkeypatch.setattr(observability_module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(observability_module.torch.cuda, "Event", _FakeCudaEvent)
    receipt = run_twenty_microbatch_profile(
        _serial_profile_callback,
        profile_kind="serial_baseline",
    )
    if sample_count == 19:
        samples = receipt.samples[:19]
    else:
        samples = (*receipt.samples, receipt.samples[-1])
    with pytest.raises(RuntimeError, match="exactly 20"):
        ProfileReceipt(
            schema_version=1,
            profile_kind="serial_baseline",
            warmups=2,
            samples=tuple(samples),
            component_mfu=receipt.component_mfu,
            unavailable_component_mfu=receipt.unavailable_component_mfu,
        )


def test_profile_rejects_duplicate_missing_and_wrong_timer_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(0, 10_000_000_000, 1_000_000))
    monkeypatch.setattr(observability_module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(observability_module.torch.cuda, "Event", _FakeCudaEvent)

    def duplicate(index: int, profiler: TwentyMicrobatchProfiler) -> None:
        _serial_profile_callback(index, profiler)
        profiler.record("tokenize_pack", None, lambda: None)

    with pytest.raises(RuntimeError, match="duplicate.*tokenize_pack"):
        run_twenty_microbatch_profile(duplicate, profile_kind="serial_baseline")

    def missing(index: int, profiler: TwentyMicrobatchProfiler) -> None:
        profiler.set_token_counts(physical_tokens=8_192, eligible_tokens=8_000)
        for name in SERIAL_CUDA_COMPONENTS:
            profiler.record(name, object(), lambda: None)
        for name in SERIAL_BOUNDARY_CUDA_COMPONENTS:
            profiler.record_absent(name)
        for name in SERIAL_WALL_COMPONENTS[:-1]:
            profiler.record_absent(name)

    with pytest.raises(RuntimeError, match="missing.*evaluation"):
        run_twenty_microbatch_profile(missing, profile_kind="serial_baseline")

    def wrong_timer(index: int, profiler: TwentyMicrobatchProfiler) -> None:
        del index
        profiler.set_token_counts(physical_tokens=8_192, eligible_tokens=8_000)
        profiler.record("student_forward_loss", None, lambda: None)

    with pytest.raises(RuntimeError, match="student_forward_loss.*CUDA stream"):
        run_twenty_microbatch_profile(wrong_timer, profile_kind="serial_baseline")

    def fabricated_parent_event(
        index: int,
        profiler: TwentyMicrobatchProfiler,
    ) -> None:
        del index
        profiler.set_token_counts(physical_tokens=8_192, eligible_tokens=8_000)
        profiler.record("teacher_forward_hidden", object(), lambda: None)

    with pytest.raises(
        RuntimeError,
        match="teacher_forward_hidden.*EngineCore child-process boundary",
    ):
        run_twenty_microbatch_profile(
            fabricated_parent_event,
            profile_kind="serial_baseline",
        )


def test_profile_kind_schemas_do_not_accept_each_others_teacher_timers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(0, 1_000_000_000, 1_000_000))
    monkeypatch.setattr(observability_module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(observability_module.torch.cuda, "Event", _FakeCudaEvent)

    def wrong_schema(index: int, profiler: TwentyMicrobatchProfiler) -> None:
        del index
        profiler.set_token_counts(physical_tokens=8_192, eligible_tokens=8_000)
        profiler.record("teacher_0_forward_hidden", object(), lambda: None)

    with pytest.raises(RuntimeError, match="serial_baseline.*teacher_0_forward_hidden"):
        run_twenty_microbatch_profile(wrong_schema, profile_kind="serial_baseline")


def test_three_gpu_schema_checks_loss_each_batch_and_full_gradients_at_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(0, 20_000_000_000, 1_000_000))
    monkeypatch.setattr(observability_module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(observability_module.torch.cuda, "Event", _FakeCudaEvent)

    receipt = run_twenty_microbatch_profile(
        _three_gpu_profile_callback,
        profile_kind="three_gpu_production",
    )

    assert len(receipt.samples) == 20
    for sample in receipt.samples:
        assert sample.host_wall_seconds["loss_finite_check"] > 0.0
        expected_boundary = sample.index == 14
        assert (sample.host_wall_seconds["finite_checks"] > 0.0) is expected_boundary
        assert (sample.host_wall_seconds["gradient_clip"] > 0.0) is expected_boundary
        assert (sample.host_wall_seconds["optimizer_step"] > 0.0) is expected_boundary


def test_serial_profile_rejects_multiple_optimizer_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(0, 20_000_000_000, 1_000_000))
    monkeypatch.setattr(observability_module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(observability_module.torch.cuda, "Event", _FakeCudaEvent)

    def multiple(index: int, profiler: TwentyMicrobatchProfiler) -> None:
        profiler.set_token_counts(physical_tokens=8_192, eligible_tokens=8_000)
        stream = object()
        for name in SERIAL_CUDA_COMPONENTS:
            profiler.record(name, stream, lambda: None)
        for name in SERIAL_BOUNDARY_CUDA_COMPONENTS:
            if index in {7, 14}:
                profiler.record(name, stream, lambda: None)
            else:
                profiler.record_absent(name)
        for name in SERIAL_WALL_COMPONENTS:
            if name in {"checkpoint", "evaluation"}:
                profiler.record_absent(name)
            else:
                profiler.record(name, None, lambda: None)

    with pytest.raises(RuntimeError, match="exactly one optimizer boundary"):
        run_twenty_microbatch_profile(multiple, profile_kind="serial_baseline")


def test_three_gpu_profile_rejects_multiple_optimizer_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(0, 20_000_000_000, 1_000_000))
    monkeypatch.setattr(observability_module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(observability_module.torch.cuda, "Event", _FakeCudaEvent)

    def multiple(index: int, profiler: TwentyMicrobatchProfiler) -> None:
        profiler.set_token_counts(physical_tokens=8_192, eligible_tokens=8_000)
        stream = object()
        for name in THREE_GPU_ALWAYS_CUDA_COMPONENTS:
            profiler.record(name, stream, lambda: None)
        for name in THREE_GPU_BOUNDARY_CUDA_COMPONENTS:
            if index in {7, 14}:
                profiler.record(name, stream, lambda: None)
            else:
                profiler.record_absent(name)
        for name in THREE_GPU_WALL_COMPONENTS:
            if name in {"checkpoint", "evaluation"}:
                profiler.record_absent(name)
            else:
                profiler.record(name, None, lambda: None)

    with pytest.raises(RuntimeError, match="exactly one optimizer boundary"):
        run_twenty_microbatch_profile(
            multiple,
            profile_kind="three_gpu_production",
        )


def test_serial_profile_rejects_zero_optimizer_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(0, 20_000_000_000, 1_000_000))
    monkeypatch.setattr(observability_module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(observability_module.torch.cuda, "Event", _FakeCudaEvent)

    def zero(index: int, profiler: TwentyMicrobatchProfiler) -> None:
        del index
        profiler.set_token_counts(physical_tokens=8_192, eligible_tokens=8_000)
        stream = object()
        for name in SERIAL_CUDA_COMPONENTS:
            profiler.record(name, stream, lambda: None)
        for name in SERIAL_BOUNDARY_CUDA_COMPONENTS:
            profiler.record_absent(name)
        for name in SERIAL_WALL_COMPONENTS:
            if name in {"checkpoint", "evaluation"}:
                profiler.record_absent(name)
            else:
                profiler.record(name, None, lambda: None)

    with pytest.raises(RuntimeError, match="exactly one optimizer boundary"):
        run_twenty_microbatch_profile(zero, profile_kind="serial_baseline")


def test_profile_mfu_unavailable_is_explicit_and_cannot_be_zero_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(0, 10_000_000_000, 1_000_000))
    monkeypatch.setattr(observability_module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(observability_module.torch.cuda, "Event", _FakeCudaEvent)
    receipt = run_twenty_microbatch_profile(
        _serial_profile_callback,
        profile_kind="serial_baseline",
    )

    with pytest.raises(RuntimeError, match="MFU.*positive finite"):
        ProfileReceipt(
            schema_version=1,
            profile_kind="serial_baseline",
            warmups=2,
            samples=receipt.samples,
            component_mfu={"student_forward_loss": 0.0},
            unavailable_component_mfu={
                name: reason
                for name, reason in receipt.unavailable_component_mfu.items()
                if name != "student_forward_loss"
            },
        )
    with pytest.raises(RuntimeError, match="controlled MFU publication evidence"):
        ProfileReceipt(
            schema_version=1,
            profile_kind="serial_baseline",
            warmups=2,
            samples=receipt.samples,
            component_mfu={"student_forward_loss": 0.25},
            unavailable_component_mfu={
                name: reason
                for name, reason in receipt.unavailable_component_mfu.items()
                if name != "student_forward_loss"
            },
        )
    with pytest.raises(RuntimeError, match="validated FLOPs.*hardware peak"):
        ProfileReceipt.publish_component_mfu(
            report=None,
            cuda_event_seconds=0.1,
            peak=None,
        )


def test_profile_receipt_publication_is_atomic_digest_bound_and_training_isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(0, 10_000_000_000, 1_000_000))
    monkeypatch.setattr(observability_module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(observability_module.torch.cuda, "Event", _FakeCudaEvent)
    receipt = run_twenty_microbatch_profile(
        _serial_profile_callback,
        profile_kind="serial_baseline",
    )
    identity = _profile_identity(tmp_path, monkeypatch)

    destination = publish_profile_receipt_atomic(
        tmp_path / "isolated-profile-run",
        receipt,
        context_digest=identity.context_digest,
        execution_identity=identity,
    )

    assert destination == profile_receipt_path(
        tmp_path / "isolated-profile-run",
        "serial_baseline",
    )
    payload = json.loads(destination.read_text(encoding="utf-8"))
    digest = payload.pop("digest")
    assert digest == _digest(payload)
    assert payload["context_digest"] == identity.context_digest
    assert payload["receipt"]["profile_kind"] == "serial_baseline"
    assert payload["execution_identity"] == {
        "schema_version": 1,
        "profile_kind": "serial_baseline",
        "context_digest": identity.context_digest,
        "role_device_uuids": {"student": ADA_UUID},
        "visible_device_uuids": [ADA_UUID],
        "device_names": {ADA_UUID: "NVIDIA RTX 6000 Ada Generation"},
        "compute_capabilities": {ADA_UUID: [8, 9]},
        "launch": {
            "pid": identity.launch.pid,
            "process_start_ticks": identity.launch.process_start_ticks,
            "process_cmdline_sha256": identity.launch.process_cmdline_sha256,
            "argv_process_offset": identity.launch.argv_process_offset,
            "argv": list(identity.launch.argv),
            "executable": str(identity.launch.executable),
            "config_path": str((tmp_path / "profile-config.json").absolute()),
            "config_sha256": identity.launch.config_sha256,
        },
        "required_environment": dict(PROFILE_REQUIRED_ENVIRONMENT),
    }
    assert not (tmp_path / "isolated-profile-run" / "metrics.jsonl").exists()
    assert not (tmp_path / "isolated-profile-run" / "tensorboard").exists()
    with pytest.raises(FileExistsError, match="profile receipt"):
        publish_profile_receipt_atomic(
            tmp_path / "isolated-profile-run",
            receipt,
            context_digest=identity.context_digest,
            execution_identity=_profile_identity(tmp_path, monkeypatch),
        )


def test_profile_receipt_publication_revalidates_live_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(0, 10_000_000_000, 1_000_000))
    monkeypatch.setattr(observability_module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(observability_module.torch.cuda, "Event", _FakeCudaEvent)
    receipt = run_twenty_microbatch_profile(
        _serial_profile_callback,
        profile_kind="serial_baseline",
    )
    identity = _profile_identity(tmp_path, monkeypatch)
    real_validator = observability_module.validate_live_launch_invocation
    validated: list[LaunchInvocation] = []

    def validate(invocation: LaunchInvocation, expected_config) -> None:
        validated.append(invocation)
        real_validator(invocation, expected_config)

    monkeypatch.setattr(
        observability_module,
        "validate_live_launch_invocation",
        validate,
    )

    publish_profile_receipt_atomic(
        tmp_path / "publish-live-validation",
        receipt,
        context_digest=identity.context_digest,
        execution_identity=identity,
    )

    assert validated == [identity.launch]


def test_profile_receipt_rollback_preserves_replaced_destination_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receipt = _serial_profile_receipt(monkeypatch)
    identity = _profile_identity(tmp_path, monkeypatch)
    root = tmp_path / "replaced-destination"
    destination = profile_receipt_path(root, "serial_baseline")
    profile_directory = destination.parent
    attacker = b"attacker destination\n"
    original_fsync = observability_module._fsync_profile_directory
    replaced = False

    def replace_after_link(path):
        nonlocal replaced
        if (
            not replaced
            and Path(path) == profile_directory
            and destination.exists()
            and destination.with_name(destination.name + ".tmp").exists()
        ):
            destination.unlink()
            destination.write_bytes(attacker)
            replaced = True
        original_fsync(path)

    monkeypatch.setattr(
        observability_module,
        "_fsync_profile_directory",
        replace_after_link,
    )
    with pytest.raises(RuntimeError, match="profile receipt rollback failed"):
        publish_profile_receipt_atomic(
            root,
            receipt,
            context_digest=identity.context_digest,
            execution_identity=identity,
        )

    assert destination.read_bytes() == attacker
    assert not destination.with_name(destination.name + ".tmp").exists()


def test_profile_receipt_rollback_preserves_replaced_temporary_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receipt = _serial_profile_receipt(monkeypatch)
    identity = _profile_identity(tmp_path, monkeypatch)
    root = tmp_path / "replaced-temporary"
    destination = profile_receipt_path(root, "serial_baseline")
    temporary = destination.with_name(destination.name + ".tmp")
    attacker = b"attacker temporary\n"
    original_link = observability_module.os.link

    def replace_temporary_then_link(source, target, *, follow_symlinks):
        Path(source).unlink()
        Path(source).write_bytes(attacker)
        return original_link(source, target, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(observability_module.os, "link", replace_temporary_then_link)
    with pytest.raises(RuntimeError, match="profile receipt rollback failed"):
        publish_profile_receipt_atomic(
            root,
            receipt,
            context_digest=identity.context_digest,
            execution_identity=identity,
        )

    assert temporary.read_bytes() == attacker
    assert destination.read_bytes() == attacker


def test_profile_receipt_owned_destination_is_removed_after_post_write_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receipt = _serial_profile_receipt(monkeypatch)
    identity = _profile_identity(tmp_path, monkeypatch)
    root = tmp_path / "owned-mismatch"
    destination = profile_receipt_path(root, "serial_baseline")
    temporary = destination.with_name(destination.name + ".tmp")
    original_open = observability_module.os.open
    corrupted = False
    fsynced: list[Path] = []
    original_fsync = observability_module._fsync_profile_directory

    def corrupt_before_read(path, flags, *args):
        nonlocal corrupted
        if not corrupted and Path(path) == destination and flags & os.O_RDONLY == os.O_RDONLY:
            destination.write_bytes(b"owned inode corrupted\n")
            corrupted = True
        return original_open(path, flags, *args)

    def observe_fsync(path):
        fsynced.append(Path(path))
        original_fsync(path)

    monkeypatch.setattr(observability_module.os, "open", corrupt_before_read)
    monkeypatch.setattr(
        observability_module,
        "_fsync_profile_directory",
        observe_fsync,
    )
    with pytest.raises(RuntimeError, match="post-write profile receipt byte"):
        publish_profile_receipt_atomic(
            root,
            receipt,
            context_digest=identity.context_digest,
            execution_identity=identity,
        )

    assert not destination.exists()
    assert not temporary.exists()
    assert fsynced[-1] == destination.parent


def test_profile_receipt_rejects_path_replacement_after_read_fd_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receipt = _serial_profile_receipt(monkeypatch)
    identity = _profile_identity(tmp_path, monkeypatch)
    root = tmp_path / "replacement-after-read"
    destination = profile_receipt_path(root, "serial_baseline")
    attacker = b"attacker after read\n"
    original_loads = observability_module.json.loads
    replaced = False

    def replace_during_receipt_parse(value, *args, **kwargs):
        nonlocal replaced
        if (
            not replaced
            and isinstance(value, bytes)
            and b'"publication_schema_version":1' in value
            and destination.exists()
        ):
            destination.unlink()
            destination.write_bytes(attacker)
            replaced = True
        return original_loads(value, *args, **kwargs)

    monkeypatch.setattr(observability_module.json, "loads", replace_during_receipt_parse)
    with pytest.raises(RuntimeError, match="profile receipt rollback failed"):
        publish_profile_receipt_atomic(
            root,
            receipt,
            context_digest=identity.context_digest,
            execution_identity=identity,
        )

    assert destination.read_bytes() == attacker
    assert not destination.with_name(destination.name + ".tmp").exists()


def test_profile_execution_identity_rejects_missing_launch(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError, match="launch"):
        capture_profile_execution_identity(
            profile_kind="serial_baseline",
            launch=None,  # type: ignore[arg-type]
            **_profile_binding(),
        )


def test_profile_capture_rejects_forged_launch_before_cuda_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launch = _profile_launch(tmp_path, monkeypatch)
    forged = __import__("dataclasses").replace(launch, pid=launch.pid + 1)
    monkeypatch.setattr(
        observability_module.torch.cuda,
        "is_available",
        lambda: pytest.fail("CUDA admission ran before live launch validation"),
    )

    with pytest.raises(RuntimeError, match="current process PID"):
        capture_profile_execution_identity(
            "serial_baseline",
            launch=forged,
            **_profile_binding(),
        )


def test_profile_capture_rejects_context_digest_mismatch_before_cuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launch = _profile_launch(tmp_path, monkeypatch)
    monkeypatch.setattr(
        observability_module.torch.cuda,
        "is_available",
        lambda: pytest.fail("CUDA admission ran before provenance binding"),
    )

    with pytest.raises(RuntimeError, match="context digest differs"):
        capture_profile_execution_identity(
            "serial_baseline",
            launch=launch,
            expected_config=PROFILE_CONFIG,
            context_digest="0" * 64,
        )


def test_profile_capture_rejects_valid_but_different_ling_config_before_cuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dataclasses

    launch = _profile_launch(tmp_path, monkeypatch)
    different = dataclasses.replace(
        PROFILE_CONFIG,
        paths=dataclasses.replace(
            PROFILE_CONFIG.paths,
            output_root=(tmp_path / "different-output").absolute(),
        ),
    )
    different_provenance = build_provenance(different)
    monkeypatch.setattr(
        observability_module.torch.cuda,
        "is_available",
        lambda: pytest.fail("CUDA admission ran before source semantics"),
    )

    with pytest.raises(RuntimeError, match="source config semantic identity mismatch"):
        capture_profile_execution_identity(
            "serial_baseline",
            launch=launch,
            expected_config=different,
            context_digest=different_provenance.digest,
        )


def test_profile_publication_rejects_context_identity_mix_match(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(0, 10_000_000_000, 1_000_000))
    monkeypatch.setattr(observability_module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(observability_module.torch.cuda, "Event", _FakeCudaEvent)
    receipt = run_twenty_microbatch_profile(
        _serial_profile_callback,
        profile_kind="serial_baseline",
    )
    identity = _profile_identity(tmp_path, monkeypatch)
    root = tmp_path / "mixed-publication"

    with pytest.raises(RuntimeError, match="differs from execution identity"):
        publish_profile_receipt_atomic(
            root,
            receipt,
            context_digest="f" * 64,
            execution_identity=identity,
        )

    assert not root.exists()


def test_profile_execution_identity_requires_controlled_capture_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(TypeError):
        ProfileExecutionIdentity(
            schema_version=1,
            profile_kind="serial_baseline",
            role_device_uuids={"student": ADA_UUID},
            visible_device_uuids=(ADA_UUID,),
            device_names={ADA_UUID: "fabricated marketing name"},
            compute_capabilities={ADA_UUID: (99, 99)},
            launch=_profile_launch(tmp_path, monkeypatch),
            required_environment=dict(PROFILE_REQUIRED_ENVIRONMENT),
            context_digest="0" * 64,
        )


def test_profile_execution_identity_copy_reseal_and_mutation_are_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = _profile_identity(tmp_path, monkeypatch)
    copied = copy.copy(identity)
    with pytest.raises(RuntimeError, match="controlled capture"):
        validate_profile_execution_identity(copied)

    forged = object.__new__(ProfileExecutionIdentity)
    for name in (
        "schema_version",
        "profile_kind",
        "role_device_uuids",
        "visible_device_uuids",
        "device_names",
        "compute_capabilities",
        "launch",
        "required_environment",
        "context_digest",
        "_digest",
        "_seal",
    ):
        object.__setattr__(forged, name, getattr(identity, name))
    with pytest.raises(RuntimeError, match="controlled capture"):
        validate_profile_execution_identity(forged)

    object.__setattr__(
        identity,
        "device_names",
        {ADA_UUID: "mutated fake GPU"},
    )
    with pytest.raises(RuntimeError, match="issuance snapshot"):
        validate_profile_execution_identity(identity)


def test_signed_profile_identity_revalidates_config_and_process_liveness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = _profile_identity(tmp_path, monkeypatch)
    identity.launch.config_path.write_text('{"drifted":true}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="config digest"):
        validate_profile_execution_identity(identity)

    restored = _profile_identity(tmp_path, monkeypatch)

    def reject_process(invocation, expected_config):
        del expected_config
        raise RuntimeError("injected process start ticks drift")

    monkeypatch.setattr(
        observability_module,
        "validate_live_launch_invocation",
        reject_process,
        raising=False,
    )
    with pytest.raises(RuntimeError, match="process start ticks drift"):
        validate_profile_execution_identity(restored)


def test_signed_profile_identity_rejects_dependency_provenance_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = _profile_identity(tmp_path, monkeypatch)
    payload = {"fixture": "dependency-drift"}
    digest = _digest(payload)
    monkeypatch.setattr(
        observability_module,
        "build_provenance",
        lambda config: Provenance(payload, digest),
    )

    with pytest.raises(RuntimeError, match="provenance/context drift"):
        validate_profile_execution_identity(identity)


def test_signed_profile_identity_and_publication_reject_live_environment_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = _profile_identity(tmp_path, monkeypatch)
    monkeypatch.setenv("FLA_CONV_BACKEND", "eager")

    with pytest.raises(RuntimeError, match="environment drift"):
        validate_profile_execution_identity(identity)

    receipt = ProfileReceipt(
        schema_version=1,
        profile_kind="serial_baseline",
        warmups=2,
        samples=tuple(
            ProfileSample(
                index=index,
                physical_tokens=8_192,
                eligible_tokens=4_096,
                host_wall_seconds={
                    name: 0.1
                    for name in (*SERIAL_CUDA_COMPONENTS, *SERIAL_WALL_COMPONENTS)
                }
                | {
                    name: 0.1 if index == 14 else 0.0
                    for name in SERIAL_BOUNDARY_CUDA_COMPONENTS
                },
                cuda_seconds={name: 0.05 for name in SERIAL_CUDA_COMPONENTS}
                | (
                    {
                        name: 0.05
                        for name in SERIAL_BOUNDARY_CUDA_COMPONENTS
                    }
                    if index == 14
                    else {}
                ),
            )
            for index in range(20)
        ),
        component_mfu={},
        unavailable_component_mfu={
            name: "unavailable fixture"
            for name in (
                *SERIAL_CUDA_COMPONENTS,
                *SERIAL_BOUNDARY_CUDA_COMPONENTS,
            )
        }
        | {"teacher_forward_hidden": "EngineCore child-process boundary"},
    )
    root = tmp_path / "environment-drift-publication"
    with pytest.raises(RuntimeError, match="environment drift"):
        publish_profile_receipt_atomic(
            root,
            receipt,
            context_digest=identity.context_digest,
            execution_identity=identity,
        )

    assert not root.exists()


def test_capture_profile_identity_uses_nvml_mapping_and_rejects_extra_visible_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, expected in PROFILE_REQUIRED_ENVIRONMENT.items():
        monkeypatch.setenv(name, expected)
    monkeypatch.setattr(observability_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(observability_module.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(observability_module.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        observability_module.torch.cuda,
        "get_device_properties",
        lambda logical: __import__("types").SimpleNamespace(
            uuid=ADA_UUID.removeprefix("GPU-"),
            name="NVIDIA RTX 6000 Ada Generation",
            major=8,
            minor=9,
        ),
    )

    identity = capture_profile_execution_identity(
        "serial_baseline",
        launch=_profile_launch(tmp_path, monkeypatch),
        **_profile_binding(),
    )
    assert dict(identity.role_device_uuids) == {"student": ADA_UUID}
    assert identity.visible_device_uuids == (ADA_UUID,)

    monkeypatch.setattr(observability_module.torch.cuda, "device_count", lambda: 2)
    with pytest.raises(RuntimeError, match="exactly 1 visible CUDA device"):
        capture_profile_execution_identity(
            "serial_baseline",
            launch=_profile_launch(tmp_path, monkeypatch),
            **_profile_binding(),
        )
    monkeypatch.setattr(observability_module.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setenv("FLA_CONV_BACKEND", "eager")
    with pytest.raises(RuntimeError, match="environment"):
        capture_profile_execution_identity(
            "serial_baseline",
            launch=_profile_launch(tmp_path, monkeypatch),
            **_profile_binding(),
        )
    monkeypatch.setenv(
        "FLA_CONV_BACKEND",
        PROFILE_REQUIRED_ENVIRONMENT["FLA_CONV_BACKEND"],
    )
    monkeypatch.setattr(
        observability_module.torch.cuda,
        "get_device_properties",
        lambda logical: __import__("types").SimpleNamespace(
            uuid=FIRST_5070_UUID.removeprefix("GPU-"),
            name="NVIDIA GeForce RTX 5070 Ti",
            major=12,
            minor=0,
        ),
    )
    with pytest.raises(RuntimeError, match="role device UUID mapping drift"):
        capture_profile_execution_identity(
            "serial_baseline",
            launch=_profile_launch(tmp_path, monkeypatch),
            **_profile_binding(),
        )


def test_profile_cuda_identity_accepts_real_torch_cuuid_string_form(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CUuid:
        def __str__(self) -> str:
            return ADA_UUID.removeprefix("GPU-")

    for name, expected in PROFILE_REQUIRED_ENVIRONMENT.items():
        monkeypatch.setenv(name, expected)
    monkeypatch.setattr(observability_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(observability_module.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(observability_module.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        observability_module.torch.cuda,
        "get_device_properties",
        lambda logical: __import__("types").SimpleNamespace(
            uuid=CUuid(),
            name="NVIDIA RTX 6000 Ada Generation",
            major=8,
            minor=9,
        ),
    )

    identity = capture_profile_execution_identity(
        "serial_baseline",
        launch=_profile_launch(tmp_path, monkeypatch),
        **_profile_binding(),
    )
    assert identity.visible_device_uuids == (ADA_UUID,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real CUDA gate requires GPU")
def test_real_cuda_device_properties_publish_canonical_physical_uuid() -> None:
    count = torch.cuda.device_count()
    assert count > 0
    for logical_index in range(count):
        uuid, name, capability = observability_module._cuda_property_identity(
            logical_index
        )
        assert observability_module._GPU_UUID_RE.fullmatch(uuid) is not None
        assert name
        assert capability == (
            torch.cuda.get_device_properties(logical_index).major,
            torch.cuda.get_device_properties(logical_index).minor,
        )


@pytest.mark.parametrize("missing_field", ("uuid", "name", "major", "minor"))
def test_profile_cuda_identity_missing_property_is_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_field: str,
) -> None:
    for name, expected in PROFILE_REQUIRED_ENVIRONMENT.items():
        monkeypatch.setenv(name, expected)
    values = {
        "uuid": ADA_UUID.removeprefix("GPU-"),
        "name": "NVIDIA RTX 6000 Ada Generation",
        "major": 8,
        "minor": 9,
    }
    del values[missing_field]
    properties = __import__("types").SimpleNamespace(**values)
    monkeypatch.setattr(observability_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(observability_module.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(observability_module.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        observability_module.torch.cuda,
        "get_device_properties",
        lambda logical: properties,
    )

    with pytest.raises(RuntimeError, match="UUID|name|compute capability"):
        capture_profile_execution_identity(
            "serial_baseline",
            launch=_profile_launch(tmp_path, monkeypatch),
            **_profile_binding(),
        )


def test_capture_three_gpu_identity_maps_explicit_roles_through_device_properties(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, expected in PROFILE_REQUIRED_ENVIRONMENT.items():
        monkeypatch.setenv(name, expected)
    records = (
        (ADA_UUID, "NVIDIA RTX 6000 Ada Generation", 8, 9),
        (SECOND_5070_UUID, "NVIDIA GeForce RTX 5070 Ti", 12, 0),
        (FIRST_5070_UUID, "NVIDIA GeForce RTX 5070 Ti", 12, 0),
    )
    monkeypatch.setattr(observability_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(observability_module.torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(
        observability_module.torch.cuda,
        "get_device_properties",
        lambda logical: __import__("types").SimpleNamespace(
            uuid=records[logical][0].removeprefix("GPU-"),
            name=records[logical][1],
            major=records[logical][2],
            minor=records[logical][3],
        ),
    )
    roles = {
        "teacher_0": torch.device("cuda", 2),
        "teacher_1": torch.device("cuda", 1),
        "student": torch.device("cuda", 0),
    }

    identity = capture_profile_execution_identity(
        "three_gpu_production",
        launch=_profile_launch(tmp_path, monkeypatch),
        role_devices=roles,
        **_profile_binding(),
    )
    assert dict(identity.role_device_uuids) == {
        "teacher_0": FIRST_5070_UUID,
        "teacher_1": SECOND_5070_UUID,
        "student": ADA_UUID,
    }

    swapped = dict(roles)
    swapped["teacher_0"], swapped["teacher_1"] = (
        swapped["teacher_1"],
        swapped["teacher_0"],
    )
    with pytest.raises(RuntimeError, match="role device UUID mapping drift"):
        capture_profile_execution_identity(
            "three_gpu_production",
            launch=_profile_launch(tmp_path, monkeypatch),
            role_devices=swapped,
            **_profile_binding(),
        )
