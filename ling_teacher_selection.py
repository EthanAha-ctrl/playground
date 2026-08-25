"""Fail-closed publication and consumption of the Ling teacher runtime choice."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from benchmark_ling_teacher_prefill import (
    TeacherPrefillReceipt,
    select_teacher_production_mode,
    teacher_prefill_receipt_from_payload,
    teacher_prefill_receipt_payload,
    validate_teacher_candidate,
)
from ling_teacher import COMPILE_ONLY, TeacherExecutionMode


_DIGEST = __import__("re").compile(r"[0-9a-f]{64}")
_LEGACY_STATUS = "piecewise-rejected-compile-only-selected"
_USER_RULING_STATUS = "compile-only-selected-by-user-ruling"
_STATUS = _LEGACY_STATUS
_DEFERRED = "absent-deferred-by-user-ruling"
_COMPILE_NODE_COUNTS = {
    "torch.ops.vllm.bailing_v3_kda_attention(": 18,
    "torch.ops.vllm.bailing_v3_beta_sigmoid_v1(": 18,
    "torch.ops.vllm.bailing_v3_gated_rms_norm_v1(": 18,
    "torch.ops.vllm.bailing_v3_router_gemm_v1(": 23,
    "torch.ops.vllm.moe_forward_shared(": 23,
    "torch.ops.vllm.unified_mla_attention_with_output(": 6,
}
DEFAULT_TEACHER_SELECTION_ROOT = (
    Path(__file__).resolve().parent / "artifacts/ling-teacher-prefill/task3-production"
)


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")


def _canonical_digest(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


@dataclass(frozen=True)
class TeacherProductionSelection:
    status: str
    selected_mode: TeacherExecutionMode
    provenance_digest: str
    device_uuid: str
    receipts: dict[str, dict[str, object]]
    rejection_code: str
    strict_selector_error: str
    thresholds: dict[str, float]
    observed: dict[str, float]
    rejection_evidence: dict[str, object]
    decision_evidence: dict[str, object] | None = None


def _selection_payload(selection: TeacherProductionSelection) -> dict[str, object]:
    if selection.selected_mode != COMPILE_ONLY:
        raise RuntimeError("Ling teacher production selection mode/status drift")
    if _DIGEST.fullmatch(selection.provenance_digest) is None:
        raise RuntimeError("Ling teacher production selection provenance drift")
    common = {
        "status": selection.status,
        "selected_mode": {
            "compilation": selection.selected_mode.compilation,
            "cudagraph": selection.selected_mode.cudagraph,
        },
        "provenance_digest": selection.provenance_digest,
        "device_uuid": selection.device_uuid,
        "receipts": selection.receipts,
    }
    if selection.status == _USER_RULING_STATUS:
        if (
            selection.rejection_code
            or selection.strict_selector_error
            or selection.thresholds
            or selection.rejection_evidence
            or not isinstance(selection.decision_evidence, dict)
        ):
            raise RuntimeError("Ling teacher user-ruling selection evidence drift")
        payload = {
            **common,
            "observed": selection.observed,
            "decision_evidence": selection.decision_evidence,
        }
        return json.loads(_canonical_bytes(payload).decode("ascii"))
    if selection.status != _LEGACY_STATUS or selection.decision_evidence is not None:
        raise RuntimeError("Ling teacher production selection mode/status drift")
    payload = {
        **common,
        "rejection_code": selection.rejection_code,
        "strict_selector_error": selection.strict_selector_error,
        "thresholds": selection.thresholds,
        "observed": selection.observed,
        "rejection_evidence": selection.rejection_evidence,
    }
    return json.loads(_canonical_bytes(payload).decode("ascii"))


def _validate_compile_artifact_evidence(evidence: Mapping[str, object]) -> None:
    required = {
        "candidate_label",
        "identity_sha256",
        "manifest_sha256",
        "manifest_entries",
        "aot_models",
        "graphs",
        "model_sha256",
        "graph_sha256",
        "node_counts",
    }
    if set(evidence) != required or evidence["candidate_label"] != "a":
        raise RuntimeError("Ling teacher COMPILE_ONLY artifact evidence schema drift")
    for name in (
        "identity_sha256",
        "manifest_sha256",
        "model_sha256",
        "graph_sha256",
    ):
        if not isinstance(evidence[name], str) or _DIGEST.fullmatch(evidence[name]) is None:
            raise RuntimeError("Ling teacher COMPILE_ONLY artifact digest drift")
    if (
        type(evidence["manifest_entries"]) is not int
        or evidence["manifest_entries"] < 1
        or evidence["aot_models"] != 1
        or evidence["graphs"] != 1
        or evidence["node_counts"] != _COMPILE_NODE_COUNTS
    ):
        raise RuntimeError("Ling teacher COMPILE_ONLY artifact cache/static drift")


def build_user_ruled_compile_only_selection(
    *,
    eager: TeacherPrefillReceipt,
    compile_candidate: TeacherPrefillReceipt,
    compile_artifact_evidence: dict[str, object],
) -> TeacherProductionSelection:
    validate_teacher_candidate(eager, compile_candidate)
    if compile_candidate.mode != COMPILE_ONLY:
        raise RuntimeError("Ling teacher user ruling requires COMPILE_ONLY")
    _validate_compile_artifact_evidence(compile_artifact_evidence)
    eager_payload = teacher_prefill_receipt_payload(eager)
    compile_payload = teacher_prefill_receipt_payload(compile_candidate)
    receipt_ids = {
        "eager": _canonical_digest(eager_payload),
        "compile_a": _canonical_digest(compile_payload),
    }
    return TeacherProductionSelection(
        status=_USER_RULING_STATUS,
        selected_mode=COMPILE_ONLY,
        provenance_digest=eager.provenance_digest,
        device_uuid=eager.device_uuid,
        receipts={"eager": eager_payload, "compile_a": compile_payload},
        rejection_code="",
        strict_selector_error="",
        thresholds={},
        observed={
            "eager_p50_seconds": eager.p50_seconds,
            "eager_p95_seconds": eager.p95_seconds,
            "eager_target_tokens_per_second": eager.median_target_tokens_per_second,
            "compile_a_p50_seconds": compile_candidate.p50_seconds,
            "compile_a_p95_seconds": compile_candidate.p95_seconds,
            "compile_a_target_tokens_per_second": (
                compile_candidate.median_target_tokens_per_second
            ),
        },
        rejection_evidence={},
        decision_evidence={
            "basis": "user-ruling",
            "compile_b": _DEFERRED,
            "piecewise": _DEFERRED,
            "autotune": _DEFERRED,
            "piecewise_performance_rejected": False,
            "receipt_ids": receipt_ids,
            "compile_artifact": dict(compile_artifact_evidence),
        },
    )


def _validate_rejection_evidence(evidence: Mapping[str, object]) -> None:
    if set(evidence) != {"candidate_label", "manifest_sha256"}:
        raise RuntimeError("Ling teacher PIECEWISE rejection evidence schema drift")
    if evidence["candidate_label"] not in {"a", "b"}:
        raise RuntimeError("Ling teacher PIECEWISE rejection candidate drift")
    digest = evidence["manifest_sha256"]
    if not isinstance(digest, str) or _DIGEST.fullmatch(digest) is None:
        raise RuntimeError("Ling teacher PIECEWISE rejection manifest drift")


def build_compile_only_selection(
    *,
    eager: TeacherPrefillReceipt,
    compile_candidates: tuple[TeacherPrefillReceipt, TeacherPrefillReceipt],
    rejected_piecewise: TeacherPrefillReceipt,
    rejection_evidence: dict[str, object],
) -> TeacherProductionSelection:
    if not isinstance(compile_candidates, tuple) or len(compile_candidates) != 2:
        raise RuntimeError("Ling teacher selection requires compile candidates A and B")
    compile_a, compile_b = compile_candidates
    validate_teacher_candidate(eager, compile_a)
    validate_teacher_candidate(eager, compile_b)
    if compile_a.mode != COMPILE_ONLY or compile_b.mode != COMPILE_ONLY:
        raise RuntimeError("Ling teacher selection requires COMPILE_ONLY candidates")
    if compile_a.engine_kwargs_digest != compile_b.engine_kwargs_digest:
        raise RuntimeError("Ling teacher COMPILE_ONLY engine contract drift")
    try:
        selected = select_teacher_production_mode(
            eager, compile_a, rejected_piecewise
        )
    except RuntimeError as error:
        selector_error = str(error)
        required = f"Ling teacher {eager.device_uuid} PIECEWISE performance gate failed:"
        if not selector_error.startswith(required):
            raise RuntimeError(
                "Ling teacher PIECEWISE rejection was not the performance gate"
            ) from error
    else:
        raise RuntimeError(
            f"Ling teacher PIECEWISE passed as {selected!r} and cannot be rejected"
        )
    _validate_rejection_evidence(rejection_evidence)
    throughput_ratio = (
        rejected_piecewise.median_target_tokens_per_second
        / compile_a.median_target_tokens_per_second
    )
    p95_ratio = rejected_piecewise.p95_seconds / compile_a.p95_seconds
    if throughput_ratio >= 1.05 and p95_ratio <= 1.02:
        raise RuntimeError("Ling teacher PIECEWISE passed and cannot be rejected")
    receipts = {
        "eager": teacher_prefill_receipt_payload(eager),
        "compile_a": teacher_prefill_receipt_payload(compile_a),
        "compile_b": teacher_prefill_receipt_payload(compile_b),
        "rejected_piecewise": teacher_prefill_receipt_payload(rejected_piecewise),
    }
    return TeacherProductionSelection(
        status=_STATUS,
        selected_mode=COMPILE_ONLY,
        provenance_digest=eager.provenance_digest,
        device_uuid=eager.device_uuid,
        receipts=receipts,
        rejection_code="piecewise-performance-gate",
        strict_selector_error=selector_error,
        thresholds={
            "minimum_median_throughput_ratio": 1.05,
            "maximum_p95_latency_ratio": 1.02,
        },
        observed={
            "median_throughput_ratio": throughput_ratio,
            "p95_latency_ratio": p95_ratio,
            "compile_a_p50_seconds": compile_a.p50_seconds,
            "compile_a_p95_seconds": compile_a.p95_seconds,
            "compile_a_target_tokens_per_second": (
                compile_a.median_target_tokens_per_second
            ),
            "compile_b_p50_seconds": compile_b.p50_seconds,
            "compile_b_p95_seconds": compile_b.p95_seconds,
            "compile_b_target_tokens_per_second": (
                compile_b.median_target_tokens_per_second
            ),
            "piecewise_p50_seconds": rejected_piecewise.p50_seconds,
            "piecewise_p95_seconds": rejected_piecewise.p95_seconds,
            "piecewise_target_tokens_per_second": (
                rejected_piecewise.median_target_tokens_per_second
            ),
        },
        rejection_evidence=dict(rejection_evidence),
    )


def _ensure_private_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    metadata = os.lstat(path)
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or stat.S_ISLNK(metadata.st_mode)
        or metadata.st_uid != os.getuid()
    ):
        raise RuntimeError(f"unsafe Ling teacher selection directory: {path}")
    if stat.S_IMODE(metadata.st_mode) != 0o700:
        os.chmod(path, 0o700)


def _write_exclusive_at(directory_fd: int, name: str, contents: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW
    descriptor = os.open(name, flags, 0o600, dir_fd=directory_fd)
    metadata = os.fstat(descriptor)
    try:
        if os.write(descriptor, contents) != len(contents):
            raise RuntimeError("Ling teacher selection receipt write was incomplete")
        os.fsync(descriptor)
    except BaseException:
        try:
            current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if (current.st_dev, current.st_ino) != (metadata.st_dev, metadata.st_ino):
                raise RuntimeError("Ling teacher selection rollback inode drift")
            os.unlink(name, dir_fd=directory_fd)
            os.fsync(directory_fd)
        finally:
            os.close(descriptor)
        raise
    os.close(descriptor)
    current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    if (current.st_dev, current.st_ino) != (metadata.st_dev, metadata.st_ino):
        raise RuntimeError("Ling teacher selection post-write inode drift")


def publish_teacher_production_selection(
    selection: TeacherProductionSelection,
    root: Path,
) -> Path:
    payload = _selection_payload(selection)
    digest = _canonical_digest(payload)
    envelope = {"schema_version": 1, "payload": payload, "digest": digest}
    directory = Path(root) / "production-selection"
    _ensure_private_directory(directory)
    directory_fd = os.open(
        directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
    )
    try:
        receipt_name = f"{digest}.json"
        _write_exclusive_at(
            directory_fd, receipt_name, _canonical_bytes(envelope) + b"\n"
        )
        pointer_payload = {"schema_version": 1, "receipt": receipt_name, "digest": digest}
        temporary = f".current-{os.getpid()}-{digest}.tmp"
        _write_exclusive_at(
            directory_fd, temporary, _canonical_bytes(pointer_payload) + b"\n"
        )
        os.replace(temporary, "current.json", src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
        os.fsync(directory_fd)
        final = os.stat("current.json", dir_fd=directory_fd, follow_symlinks=False)
        if not stat.S_ISREG(final.st_mode):
            raise RuntimeError("Ling teacher selection current pointer inode drift")
    finally:
        os.close(directory_fd)
    return directory / receipt_name


def _selection_from_payload(payload: dict[str, object]) -> TeacherProductionSelection:
    if not isinstance(payload, dict):
        raise RuntimeError("Ling teacher production selection payload drift")
    if payload.get("status") == _USER_RULING_STATUS:
        expected = {
            "status",
            "selected_mode",
            "provenance_digest",
            "device_uuid",
            "receipts",
            "observed",
            "decision_evidence",
        }
        if set(payload) != expected:
            raise RuntimeError("Ling teacher user-ruling selection payload drift")
        raw_receipts = payload.get("receipts")
        decision = payload.get("decision_evidence")
        if (
            not isinstance(raw_receipts, dict)
            or set(raw_receipts) != {"eager", "compile_a"}
            or not isinstance(decision, dict)
            or decision.get("basis") != "user-ruling"
            or decision.get("compile_b") != _DEFERRED
            or decision.get("piecewise") != _DEFERRED
            or decision.get("autotune") != _DEFERRED
            or decision.get("piecewise_performance_rejected") is not False
            or not isinstance(decision.get("receipt_ids"), dict)
            or not isinstance(decision.get("compile_artifact"), dict)
        ):
            raise RuntimeError("Ling teacher user-ruling decision evidence drift")
        receipts = {
            name: teacher_prefill_receipt_from_payload(raw)
            for name, raw in raw_receipts.items()
        }
        rebuilt = build_user_ruled_compile_only_selection(
            eager=receipts["eager"],
            compile_candidate=receipts["compile_a"],
            compile_artifact_evidence=decision["compile_artifact"],
        )
        if _selection_payload(rebuilt) != payload:
            raise RuntimeError("Ling teacher user-ruling selection canonical drift")
        return rebuilt
    if payload.get("status") != _LEGACY_STATUS:
        raise RuntimeError("Ling teacher production selection payload drift")
    raw_receipts = payload.get("receipts")
    if not isinstance(raw_receipts, dict) or set(raw_receipts) != {
        "eager", "compile_a", "compile_b", "rejected_piecewise"
    }:
        raise RuntimeError("Ling teacher production selection receipts drift")
    receipts = {
        name: teacher_prefill_receipt_from_payload(raw)
        for name, raw in raw_receipts.items()
    }
    rebuilt = build_compile_only_selection(
        eager=receipts["eager"],
        compile_candidates=(receipts["compile_a"], receipts["compile_b"]),
        rejected_piecewise=receipts["rejected_piecewise"],
        rejection_evidence=payload["rejection_evidence"],
    )
    if _selection_payload(rebuilt) != payload:
        raise RuntimeError("Ling teacher production selection canonical drift")
    return rebuilt


def _read_regular_at(directory_fd: int, name: str) -> bytes:
    try:
        descriptor = os.open(
            name,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=directory_fd,
        )
    except OSError as error:
        raise RuntimeError(f"unsafe Ling teacher selection inode: {name}") from error
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.getuid()
            or stat.S_IMODE(before.st_mode) != 0o600
        ):
            raise RuntimeError(f"unsafe Ling teacher selection inode: {name}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
        current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if (
            (before.st_dev, before.st_ino, before.st_size)
            != (after.st_dev, after.st_ino, after.st_size)
            or (before.st_dev, before.st_ino, before.st_size)
            != (current.st_dev, current.st_ino, current.st_size)
        ):
            raise RuntimeError(f"Ling teacher selection inode changed: {name}")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def load_teacher_production_selection(
    root: Path,
    *,
    expected_provenance_digest: str,
) -> TeacherProductionSelection:
    if _DIGEST.fullmatch(expected_provenance_digest) is None:
        raise RuntimeError("Ling teacher expected provenance digest drift")
    directory = Path(root) / "production-selection"
    try:
        directory_fd = os.open(
            directory,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
    except FileNotFoundError:
        raise
    except OSError as error:
        raise RuntimeError("unsafe Ling teacher selection directory") from error
    try:
        metadata = os.fstat(directory_fd)
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or stat.S_IMODE(metadata.st_mode) != 0o700
        ):
            raise RuntimeError("unsafe Ling teacher selection directory")
        pointer = json.loads(_read_regular_at(directory_fd, "current.json"))
        if (
            not isinstance(pointer, dict)
            or set(pointer) != {"schema_version", "receipt", "digest"}
            or pointer["schema_version"] != 1
            or not isinstance(pointer["digest"], str)
            or _DIGEST.fullmatch(pointer["digest"]) is None
            or pointer["receipt"] != f"{pointer['digest']}.json"
        ):
            raise RuntimeError("Ling teacher production selection current pointer drift")
        envelope = json.loads(_read_regular_at(directory_fd, pointer["receipt"]))
    finally:
        os.close(directory_fd)
    if (
        not isinstance(envelope, dict)
        or set(envelope) != {"schema_version", "payload", "digest"}
        or envelope["schema_version"] != 1
        or envelope["digest"] != pointer["digest"]
        or _canonical_digest(envelope["payload"]) != envelope["digest"]
    ):
        raise RuntimeError("Ling teacher production selection envelope drift")
    selection = _selection_from_payload(envelope["payload"])
    if selection.provenance_digest != expected_provenance_digest:
        raise RuntimeError("Ling teacher production selection provenance is stale")
    if selection.selected_mode != COMPILE_ONLY:
        raise RuntimeError("Ling teacher production selection is not COMPILE_ONLY")
    return selection


def load_current_teacher_production_selection(
    config,
    *,
    root: Path = DEFAULT_TEACHER_SELECTION_ROOT,
) -> TeacherProductionSelection:
    from ling_teacher_static_gate import teacher_gate_provenance_digest

    return load_teacher_production_selection(
        root,
        expected_provenance_digest=teacher_gate_provenance_digest(config),
    )


def require_selected_teacher_mode(config) -> TeacherExecutionMode:
    selection = load_current_teacher_production_selection(config)
    if selection.status != _USER_RULING_STATUS:
        raise RuntimeError("Ling teacher production selection status is not user-ruled")
    if selection.selected_mode != COMPILE_ONLY:
        raise RuntimeError("Ling teacher production selection must be COMPILE_ONLY")
    return COMPILE_ONLY
