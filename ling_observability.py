#!/usr/bin/env python3
"""Fail-closed, device-local FLOP accounting for Ling training."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
import weakref

from ling_contract import HardwarePeak, _require_config_bound_hardware_peak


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


def _canonical_digest(payload: object) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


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
