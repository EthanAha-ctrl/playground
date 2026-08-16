from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
import hashlib
import json
import math
from pathlib import Path

import pytest

import ling_observability as observability_module
from ling_contract import HardwarePeak, load_config
from ling_observability import (
    ComponentFlopReport,
    OperationFlops,
    active_teacher_fp8_flops,
    component_mfu,
    student_bf16_training_report,
    student_training_flops,
    teacher_bf16_flops,
    teacher_bf16_report,
    teacher_fp8_report,
    validate_hardware_peak,
)


CONFIG_PATH = Path("configs/ling_router_distillation.json")
ADA_UUID = "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9"
FIRST_5070_UUID = "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a"
BF16_PRECISION = "bfloat16_fp32_accumulate"
FP8_PRECISION = "fp8_e4m3_fp32_accumulate"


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
