#!/usr/bin/env python3
"""Versioned fresh-process lifecycle for the exact-static Ling teacher gate."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from benchmark_ling_teacher_prefill import (
    LING_TEACHER_COMPILATION_COUNTER_FIELDS,
    LING_TEACHER_PAYLOAD_BYTES,
    LING_TEACHER_PHYSICAL_TOKENS,
    TeacherPrefillReceipt,
    TeacherPrefillSample,
    TeacherTargetStageTimings,
    build_teacher_prefill_workload,
    issue_teacher_prefill_receipt,
    load_teacher_prefill_receipt,
    publish_teacher_prefill_receipt,
    teacher_prefill_receipt_payload,
    teacher_target_evidence,
)
from ling_contract import CONFIG_PATH, LingConfig, load_config, validate_runtime
from ling_teacher import (
    COMPILE_ONLY,
    EAGER_BASELINE,
    PIECEWISE,
    LING_STORAGE_PATH,
    LingTeacher,
    TeacherArtifactStageTimings,
    TeacherBatchStageTimings,
    TeacherExecutionMode,
    _build_vllm_engine,
    build_teacher_cache_preparation_attestation,
    build_teacher_engine_kwargs,
)
from ling_teacher_selection import (
    TeacherProductionSelection,
    build_compile_only_selection,
    build_user_ruled_compile_only_selection,
    publish_teacher_production_selection,
)


TASK3_TEACHER_DEVICE_UUID = "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a"


@dataclass(frozen=True)
class TeacherCollectionStageTimings:
    batch: TeacherBatchStageTimings
    artifact: TeacherArtifactStageTimings
    target: TeacherTargetStageTimings


@dataclass(frozen=True)
class TeacherProductionGateResult:
    selection: TeacherProductionSelection
    selection_path: Path


@dataclass(frozen=True)
class TeacherGateCandidate:
    label: str
    receipt: TeacherPrefillReceipt
    manifest_sha256: str
    identity_sha256: str
    artifact_evidence: dict[str, object] | None = None

    @property
    def mode(self) -> TeacherExecutionMode:
        return self.receipt.mode


class TeacherGateOrchestration(Protocol):
    def run_mode(
        self,
        config: LingConfig,
        mode: TeacherExecutionMode,
        device_index: int,
        labels: tuple[str, ...],
    ) -> tuple[TeacherGateCandidate, ...]: ...


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_core_cache_manifest(roots: tuple[Path, ...]) -> tuple[str, ...]:
    records: list[tuple[bytes, str]] = []
    for root in roots:
        metadata = os.lstat(root)
        if not stat.S_ISDIR(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
            raise RuntimeError(f"Ling teacher core cache root is unsafe: {root}")
        for path in root.rglob("*"):
            child = os.lstat(path)
            if stat.S_ISLNK(child.st_mode):
                raise RuntimeError(f"Ling teacher core cache contains symlink: {path}")
            if stat.S_ISREG(child.st_mode):
                relative = path.relative_to(root).as_posix()
                records.append((os.fsencode(relative), f"{_sha256(path)}  {relative}"))
            elif not stat.S_ISDIR(child.st_mode):
                raise RuntimeError(
                    f"Ling teacher core cache contains unsupported inode: {path}"
                )
    records.sort(key=lambda item: item[0])
    return tuple(record for _key, record in records)


class FreshProcessTeacherGate:
    """Default orchestration; implementation phases execute as fresh processes."""

    def __init__(self) -> None:
        self._target_oracle: tuple[str, ...] | None = None

    def run_mode(
        self,
        config: LingConfig,
        mode: TeacherExecutionMode,
        device_index: int,
        labels: tuple[str, ...],
    ) -> tuple[TeacherGateCandidate, ...]:
        candidates = _run_fresh_process_mode(
            config,
            mode,
            device_index,
            labels,
            expected_target_digests=self._target_oracle,
        )
        observed = candidates[0].receipt.target_digests
        if self._target_oracle is None:
            if mode != EAGER_BASELINE:
                raise RuntimeError(
                    "Ling teacher compiled gate requires a fresh eager oracle first"
                )
            self._target_oracle = observed
        elif observed != self._target_oracle:
            raise RuntimeError("Ling teacher gate target parity drift")
        return candidates


def _require_receipt_count(
    candidates: tuple[TeacherGateCandidate, ...],
    labels: tuple[str, ...],
    mode: TeacherExecutionMode,
) -> tuple[TeacherGateCandidate, ...]:
    if not isinstance(candidates, tuple) or len(candidates) != len(labels):
        raise RuntimeError(
            f"Ling teacher {mode} receipt count drift: {len(candidates)!r} != {len(labels)}"
        )
    for label, candidate in zip(labels, candidates):
        if (
            not isinstance(candidate, TeacherGateCandidate)
            or candidate.label != label
            or candidate.mode != mode
            or len(candidate.manifest_sha256) != 64
            or len(candidate.identity_sha256) != 64
        ):
            raise RuntimeError(f"Ling teacher {mode} receipt mode drift")
    return candidates


def run_single_teacher_gate(
    config: LingConfig,
    mode: TeacherExecutionMode,
    device_index: int,
) -> TeacherPrefillReceipt:
    label = "baseline" if mode == EAGER_BASELINE else "a"
    runner = FreshProcessTeacherGate()
    if mode != EAGER_BASELINE:
        runner.run_mode(config, EAGER_BASELINE, device_index, ("baseline",))
    candidates = runner.run_mode(config, mode, device_index, (label,))
    return _require_receipt_count(candidates, (label,), mode)[0].receipt


def run_teacher_production_gate(
    config: LingConfig,
    *,
    device_index: int,
    selection_root: Path,
    orchestration: TeacherGateOrchestration | None = None,
) -> TeacherProductionGateResult:
    runner = orchestration if orchestration is not None else FreshProcessTeacherGate()
    eager = _require_receipt_count(
        runner.run_mode(config, EAGER_BASELINE, device_index, ("baseline",)),
        ("baseline",),
        EAGER_BASELINE,
    )[0].receipt
    compiled = _require_receipt_count(
        runner.run_mode(config, COMPILE_ONLY, device_index, ("a", "b")),
        ("a", "b"),
        COMPILE_ONLY,
    )
    piecewise = _require_receipt_count(
        runner.run_mode(config, PIECEWISE, device_index, ("a",)),
        ("a",),
        PIECEWISE,
    )[0]
    selection = build_compile_only_selection(
        eager=eager,
        compile_candidates=(compiled[0].receipt, compiled[1].receipt),
        rejected_piecewise=piecewise.receipt,
        rejection_evidence={
            "candidate_label": "a",
            "manifest_sha256": piecewise.manifest_sha256,
        },
    )
    selection_path = publish_teacher_production_selection(selection, selection_root)
    return TeacherProductionGateResult(selection, selection_path)


def run_user_ruled_teacher_production_gate(
    config: LingConfig,
    *,
    device_index: int,
    selection_root: Path,
    orchestration: TeacherGateOrchestration | None = None,
) -> TeacherProductionGateResult:
    """Run only the fresh eager oracle and COMPILE_ONLY-A required by the ruling."""

    runner = orchestration if orchestration is not None else FreshProcessTeacherGate()
    eager = _require_receipt_count(
        runner.run_mode(config, EAGER_BASELINE, device_index, ("baseline",)),
        ("baseline",),
        EAGER_BASELINE,
    )[0]
    compiled = _require_receipt_count(
        runner.run_mode(config, COMPILE_ONLY, device_index, ("a",)),
        ("a",),
        COMPILE_ONLY,
    )[0]
    if not isinstance(compiled.artifact_evidence, dict):
        raise RuntimeError("Ling teacher COMPILE_ONLY artifact evidence is missing")
    selection = build_user_ruled_compile_only_selection(
        eager=eager.receipt,
        compile_candidate=compiled.receipt,
        compile_artifact_evidence=dict(compiled.artifact_evidence),
    )
    selection_path = publish_teacher_production_selection(selection, selection_root)
    return TeacherProductionGateResult(selection, selection_path)


def _run_fresh_process_mode(
    config: LingConfig,
    mode: TeacherExecutionMode,
    device_index: int,
    labels: tuple[str, ...],
    *,
    expected_target_digests: tuple[str, ...] | None,
) -> tuple[TeacherGateCandidate, ...]:
    canonical = load_config(CONFIG_PATH)
    if config != canonical:
        raise RuntimeError("Ling teacher formal gate requires the canonical config")
    mode_name = _mode_name(mode)
    expected_labels = ("baseline",) if mode == EAGER_BASELINE else labels
    if labels != expected_labels or any(label not in {"baseline", "a", "b"} for label in labels):
        raise RuntimeError("Ling teacher formal candidate labels drift")
    _prepare_teacher_storage()
    device_uuid = _resolve_exclusive_device(device_index, config=config)
    run_id = f"task3-{mode_name}-{uuid.uuid4().hex}"
    run_root = Path(__file__).resolve().parent / "cache/ling-teacher-prefill" / run_id
    run_root.mkdir(parents=True, mode=0o700)
    cache_root = run_root / "cache"
    receipt_root = run_root / "receipts"
    cache_root.mkdir(mode=0o700)
    receipt_root.mkdir(mode=0o700)
    for relative in (
        "vllm",
        "vllm/torch_compile_cache",
        "triton",
        "torchinductor",
        "cuda",
        "xdg",
        "flashinfer",
    ):
        (cache_root / relative).mkdir(parents=True, exist_ok=False, mode=0o700)
    identity_path = run_root / "identity.json"
    manifest_path = run_root / "manifest.txt"
    seal_path = run_root / "seal.json"
    oracle_path = run_root / "oracle.json"
    inventory = teacher_gate_source_inventory(config)
    identity = {
        "schema": "ling-teacher-static-gate-v2",
        "mode": mode_name,
        "device_uuid": device_uuid,
        "cache_root": str(cache_root),
        "receipt_root": str(receipt_root),
        "source_inventory": inventory,
        "provenance_digest": _canonical_digest(inventory),
        "engine_kwargs": build_teacher_engine_kwargs(config, mode=mode),
        "workload_digest": _canonical_digest(build_teacher_prefill_workload(config)),
        "expected_target_digests": (
            list(expected_target_digests)
            if expected_target_digests is not None
            else None
        ),
    }
    _write_exclusive(identity_path, _canonical_bytes(identity) + b"\n")
    environment = _phase_environment(cache_root, device_uuid)
    for phase in ("prep", "reload", "seal"):
        _run_phase(
            phase,
            identity_path,
            manifest_path,
            seal_path,
            oracle_path,
            environment,
        )
    candidates: list[TeacherGateCandidate] = []
    seal = json.loads(seal_path.read_text(encoding="ascii"))
    if (
        not isinstance(seal, dict)
        or type(seal.get("manifest_entries")) is not int
        or not isinstance(seal.get("artifact"), dict)
    ):
        raise RuntimeError("Ling teacher formal seal evidence drift")
    for label in labels:
        output = _run_phase(
            "candidate",
            identity_path,
            manifest_path,
            seal_path,
            oracle_path,
            environment,
            label=label,
        )
        record = _single_json_record(output, "LING_GATE_CANDIDATE=")
        receipt = load_teacher_prefill_receipt(Path(record["receipt"]))
        candidates.append(
            TeacherGateCandidate(
                label=label,
                receipt=receipt,
                manifest_sha256=record["manifest_sha256"],
                identity_sha256=_sha256(identity_path),
                artifact_evidence={
                    "candidate_label": label,
                    "identity_sha256": _sha256(identity_path),
                    "manifest_sha256": record["manifest_sha256"],
                    "manifest_entries": seal["manifest_entries"],
                    **seal["artifact"],
                },
            )
        )
    return tuple(candidates)


ROOT = Path(__file__).resolve().parent
_FORMAL_SOURCE_PATHS = (
    ROOT / ".venv/ling-runtime.json",
    ROOT / "patches/vllm_bailing_moe_v3_taps.patch",
    ROOT / "ling_teacher.py",
    ROOT / "benchmark_ling_teacher_prefill.py",
    ROOT / "ling_teacher_static_gate.py",
    ROOT / "ling_teacher_selection.py",
    ROOT / "cache/vllm-ling-v3/vllm/model_executor/models/bailing_moe_v3.py",
    ROOT / "cache/vllm-ling-v3/vllm/v1/worker/gpu_model_runner.py",
    ROOT / "cache/vllm-ling-v3/vllm/v1/worker/gpu_worker.py",
    ROOT / "cache/vllm-ling-v3/vllm/compilation/backends.py",
    ROOT / "cache/vllm-ling-v3/vllm/compilation/caching.py",
    ROOT / "cache/toolchains/cuda-13.3.73/usr/local/cuda-13.3/nvvm/libdevice/libdevice.10.bc",
)


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")


def _canonical_digest(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _runtime_receipt_path(config: LingConfig) -> Path:
    return (
        config.runtime.runtime_receipt
        if config.runtime.runtime_receipt.is_absolute()
        else Path(sys.prefix) / config.runtime.runtime_receipt
    )


def _runtime_receipt_inventory_key(config: LingConfig) -> str:
    resolved = _runtime_receipt_path(config).resolve()
    return str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)


def teacher_gate_source_inventory(config: LingConfig) -> dict[str, str]:
    configured_receipt = _runtime_receipt_path(config)
    configured_patch = (
        config.runtime.vllm_patch
        if config.runtime.vllm_patch.is_absolute()
        else ROOT / config.runtime.vllm_patch
    )
    paths = (*_FORMAL_SOURCE_PATHS, CONFIG_PATH, configured_receipt, configured_patch)
    inventory: dict[str, str] = {}
    for path in paths:
        resolved = Path(path).resolve()
        if not resolved.is_file():
            raise RuntimeError(f"Ling teacher formal source is missing: {resolved}")
        key = str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)
        inventory[key] = _sha256(resolved)
    return dict(sorted(inventory.items()))


def teacher_gate_provenance_digest(config: LingConfig) -> str:
    return _canonical_digest(teacher_gate_source_inventory(config))


def _mode_name(mode: TeacherExecutionMode) -> str:
    if mode == EAGER_BASELINE:
        return "eager"
    if mode == COMPILE_ONLY:
        return "compile"
    if mode == PIECEWISE:
        return "piecewise"
    raise RuntimeError(f"Ling teacher formal mode drift: {mode!r}")


def _mode_from_name(name: str) -> TeacherExecutionMode:
    modes = {
        "eager": EAGER_BASELINE,
        "compile": COMPILE_ONLY,
        "piecewise": PIECEWISE,
    }
    mode = modes.get(name)
    if mode is None:
        raise RuntimeError(f"Ling teacher formal mode drift: {name!r}")
    return mode


def _write_exclusive(path: Path, contents: bytes) -> None:
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
        0o600,
    )
    try:
        if os.write(descriptor, contents) != len(contents):
            raise RuntimeError(f"Ling teacher formal short write: {path}")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _prepare_teacher_storage() -> None:
    try:
        os.mkdir(LING_STORAGE_PATH, 0o700)
        created = True
    except FileExistsError:
        created = False
    metadata = os.lstat(LING_STORAGE_PATH)
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or stat.S_ISLNK(metadata.st_mode)
        or metadata.st_uid != os.geteuid()
        or stat.S_IMODE(metadata.st_mode) != 0o700
    ):
        raise RuntimeError(
            "Ling teacher formal storage must be one owner-private 0700 directory"
        )
    entries = tuple(sorted(child.name for child in LING_STORAGE_PATH.iterdir()))
    if entries:
        raise RuntimeError(f"Ling teacher formal storage contains stale files: {entries!r}")
    if created:
        parent = os.open(
            LING_STORAGE_PATH.parent,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
        )
        try:
            os.fsync(parent)
        finally:
            os.close(parent)


def _resolve_exclusive_device(device_index: int, *, config: LingConfig) -> str:
    if type(device_index) is not int or device_index < 0:
        raise RuntimeError("Ling teacher device index drift")
    precision_peaks = config.observability.hardware_peaks.get(
        TASK3_TEACHER_DEVICE_UUID
    )
    if precision_peaks is None:
        raise RuntimeError(
            "Ling teacher formal gate configured GPU UUID is absent from provenance"
        )
    expected_uuid = TASK3_TEACHER_DEVICE_UUID
    expected_names = {peak.gpu_name for peak in precision_peaks.values()}
    if len(expected_names) != 1:
        raise RuntimeError("Ling teacher configured GPU name drift")
    expected_name = next(iter(expected_names))
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        device_uuid = str(pynvml.nvmlDeviceGetUUID(handle))
        device_name = str(pynvml.nvmlDeviceGetName(handle))
        reader = getattr(
            pynvml,
            "nvmlDeviceGetComputeRunningProcesses_v3",
            getattr(pynvml, "nvmlDeviceGetComputeRunningProcesses_v2", None),
        )
        if reader is None:
            raise RuntimeError("Ling teacher NVML process API is unavailable")
        pids = tuple(sorted(process.pid for process in reader(handle)))
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
    finally:
        pynvml.nvmlShutdown()
    if device_uuid != expected_uuid:
        raise RuntimeError(
            "Ling teacher GPU UUID drift: expected "
            f"{expected_uuid}, got {device_uuid}"
        )
    if device_name != expected_name:
        raise RuntimeError(
            "Ling teacher GPU name drift: expected "
            f"{expected_name!r}, got {device_name!r}"
        )
    if pids:
        raise RuntimeError(f"Ling teacher GPU is not exclusive: {device_uuid}: {pids!r}")
    if memory.free + memory.used != memory.total:
        raise RuntimeError("Ling teacher NVML memory accounting drift")
    return device_uuid


def _phase_environment(cache_root: Path, device_uuid: str) -> dict[str, str]:
    environment = dict(os.environ)
    environment.pop("CUDA_LAUNCH_BLOCKING", None)
    environment.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": device_uuid,
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "VLLM_CACHE_ROOT": str(cache_root / "vllm"),
            "TRITON_CACHE_DIR": str(cache_root / "triton"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "torchinductor"),
            "CUDA_CACHE_PATH": str(cache_root / "cuda"),
            "XDG_CACHE_HOME": str(cache_root / "xdg"),
            "FLASHINFER_WORKSPACE_DIR": str(cache_root / "flashinfer"),
            "VLLM_USE_V2_MODEL_RUNNER": "0",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "FLA_TILELANG": "0",
            "FLA_FLASH_KDA": "0",
            "FLA_CONV_BACKEND": "triton",
            "PYTHONHASHSEED": "0",
            "TRITON_LIBDEVICE_PATH": str(_FORMAL_SOURCE_PATHS[-1]),
        }
    )
    return environment


def _run_phase(
    phase: str,
    identity: Path,
    manifest: Path,
    seal: Path,
    oracle: Path,
    environment: dict[str, str],
    *,
    label: str | None = None,
) -> str:
    command = [
        str(ROOT / ".venv/bin/python"),
        str(Path(__file__).resolve()),
        "--worker-phase",
        phase,
        "--identity",
        str(identity),
        "--manifest",
        str(manifest),
        "--seal",
        str(seal),
        "--oracle",
        str(oracle),
    ]
    if label is not None:
        command.extend(("--label", label))
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Ling teacher formal {phase} failed ({completed.returncode}):\n{completed.stdout}"
        )
    return completed.stdout


def _single_json_record(output: str, prefix: str) -> dict[str, object]:
    records = [
        json.loads(line.removeprefix(prefix))
        for line in output.splitlines()
        if line.startswith(prefix)
    ]
    if len(records) != 1 or not isinstance(records[0], dict):
        raise RuntimeError(f"Ling teacher formal output record drift: {prefix}")
    return records[0]


@dataclass(frozen=True)
class _Request:
    token_ids: tuple[int, ...]


def _load_phase_identity(identity_path: Path) -> dict[str, object]:
    identity = json.loads(identity_path.read_text(encoding="ascii"))
    if (
        not isinstance(identity, dict)
        or identity.get("schema") != "ling-teacher-static-gate-v2"
        or identity.get("source_inventory")
        != teacher_gate_source_inventory(load_config(CONFIG_PATH))
        or identity.get("provenance_digest")
        != teacher_gate_provenance_digest(load_config(CONFIG_PATH))
    ):
        raise RuntimeError("Ling teacher formal identity/provenance drift")
    cache_root = Path(str(identity.get("cache_root", "")))
    receipt_root = Path(str(identity.get("receipt_root", "")))
    if cache_root.parent.parent != ROOT / "cache/ling-teacher-prefill":
        raise RuntimeError("Ling teacher formal cache root drift")
    for directory in (cache_root, receipt_root):
        metadata = os.lstat(directory)
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or stat.S_ISLNK(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or stat.S_IMODE(metadata.st_mode) != 0o700
        ):
            raise RuntimeError(f"Ling teacher formal directory drift: {directory}")
    mode = _mode_from_name(str(identity.get("mode")))
    if identity.get("engine_kwargs") != build_teacher_engine_kwargs(
        load_config(CONFIG_PATH), mode=mode
    ):
        raise RuntimeError("Ling teacher formal engine kwargs drift")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != identity.get("device_uuid"):
        raise RuntimeError("Ling teacher formal CUDA UUID environment drift")
    if os.environ.get("CUDA_LAUNCH_BLOCKING") is not None:
        raise RuntimeError("Ling teacher formal forbids CUDA_LAUNCH_BLOCKING")
    return identity


def _core_roots(identity: dict[str, object]) -> tuple[Path, ...]:
    cache_root = Path(str(identity["cache_root"]))
    return (
        cache_root / "triton",
        cache_root / "torchinductor",
        cache_root / "cuda",
        cache_root / "vllm/torch_compile_cache",
    )


def _validate_compiled_artifact(identity: dict[str, object]) -> dict[str, object]:
    cache_root = Path(str(identity["cache_root"]))
    models = tuple(
        sorted(
            (cache_root / "vllm/torch_compile_cache/torch_aot_compile").glob(
                "*/rank_0_0/model"
            )
        )
    )
    graphs = tuple(
        sorted((cache_root / "vllm/torch_compile_cache").rglob("computation_graph.py"))
    )
    if identity["mode"] == "eager":
        if models or graphs:
            raise RuntimeError("Ling eager baseline produced compiled artifacts")
        return {"aot_models": 0, "graphs": 0, "node_counts": {}}
    if len(models) != 1 or len(graphs) != 1:
        raise RuntimeError(
            "Ling teacher requires exactly one 8192 artifact: "
            f"models={len(models)}, graphs={len(graphs)}"
        )
    source = "\n".join(
        line
        for line in graphs[0].read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )
    expected = {
        "torch.ops.vllm.bailing_v3_kda_attention(": 18,
        "torch.ops.vllm.bailing_v3_beta_sigmoid_v1(": 18,
        "torch.ops.vllm.bailing_v3_gated_rms_norm_v1(": 18,
        "torch.ops.vllm.bailing_v3_router_gemm_v1(": 23,
        "torch.ops.vllm.moe_forward_shared(": 23,
        "torch.ops.vllm.unified_mla_attention_with_output(": 6,
    }
    for token, count in expected.items():
        if source.count(token) != count:
            raise RuntimeError(
                f"Ling teacher compiled graph node drift: {token}: "
                f"{source.count(token)} != {count}"
            )
    return {
        "aot_models": 1,
        "graphs": 1,
        "model_sha256": _sha256(models[0]),
        "graph_sha256": _sha256(graphs[0]),
        "node_counts": expected,
    }


def _requests(config: LingConfig) -> tuple[_Request, ...]:
    return tuple(_Request(stream) for stream in build_teacher_prefill_workload(config))


def _collect_evidence(
    teacher: LingTeacher,
    requests: tuple[_Request, ...],
    expected: tuple[str, ...] | None,
    *,
    artifact_attestation_phase: str | None = None,
    collect_wall_observer: Callable[[float], None] | None = None,
    evidence_wall_observer: Callable[[float], None] | None = None,
) -> tuple[tuple[str, ...], int, TeacherCollectionStageTimings]:
    if collect_wall_observer is not None and not callable(collect_wall_observer):
        raise TypeError("Ling teacher collect wall observer must be callable")
    if evidence_wall_observer is not None and not callable(evidence_wall_observer):
        raise TypeError("Ling teacher evidence wall observer must be callable")
    if artifact_attestation_phase is not None:
        teacher.arm_artifact_attestations(artifact_attestation_phase)
    collect_started = time.perf_counter()
    targets = teacher.collect(requests)
    collect_wall_seconds = time.perf_counter() - collect_started
    if collect_wall_observer is not None:
        collect_wall_observer(collect_wall_seconds)
    batch_timings = teacher.consume_batch_stage_timings()
    artifact_timings = teacher.consume_artifact_stage_timings()
    evidence_started = time.perf_counter()
    target_timings: list[TeacherTargetStageTimings] = []
    evidence = teacher_target_evidence(
        targets,
        expected_request_lengths=(4_096, 2_048, 1_024, 1_024),
        expected_hidden_size=1_536,
        finite_attestations=(
            teacher.consume_target_finite_attestations()
            if artifact_attestation_phase is not None
            else None
        ),
        timing_observer=target_timings.append,
    )
    if len(target_timings) != 1:
        raise RuntimeError("Ling teacher target timing count drift")
    if evidence.payload_bytes != LING_TEACHER_PAYLOAD_BYTES:
        raise RuntimeError("Ling teacher exact payload drift")
    if expected is not None and evidence.target_digests != expected:
        raise RuntimeError("Ling teacher target oracle parity drift")
    evidence_wall_seconds = time.perf_counter() - evidence_started
    if evidence_wall_observer is not None:
        evidence_wall_observer(evidence_wall_seconds)
    return (
        evidence.target_digests,
        evidence.payload_bytes,
        TeacherCollectionStageTimings(
            batch=batch_timings,
            artifact=artifact_timings,
            target=target_timings[0],
        ),
    )


def _runtime_evidence(teacher: LingTeacher) -> dict[str, object]:
    replies = teacher._engine.collective_rpc(
        "ling_teacher_runtime_evidence", timeout=120
    )
    if not isinstance(replies, list) or len(replies) != 1 or not isinstance(replies[0], dict):
        raise RuntimeError("Ling teacher worker runtime evidence RPC drift")
    return replies[0]


def _arm_runtime_baseline(teacher: LingTeacher) -> dict[str, object]:
    replies = teacher._engine.collective_rpc(
        "ling_teacher_arm_runtime_baseline", timeout=120
    )
    if not isinstance(replies, list) or len(replies) != 1 or not isinstance(replies[0], dict):
        raise RuntimeError("Ling teacher worker runtime baseline RPC drift")
    return replies[0]


def _synchronize(
    teacher: LingTeacher,
    phase: str,
    expected_pid: int | None,
) -> dict[str, object]:
    replies = teacher._engine.collective_rpc(
        "ling_teacher_synchronize", timeout=120, args=(phase,)
    )
    if not isinstance(replies, list) or len(replies) != 1 or not isinstance(replies[0], dict):
        raise RuntimeError("Ling teacher synchronization RPC drift")
    reply = replies[0]
    required = {
        "phase",
        "pid",
        "device_uuid",
        "device_name",
        "cuda_event_seconds",
        "model_execute_cuda_seconds",
        "artifact_dtoh_wall_seconds",
        "artifact_content_digest_wall_seconds",
        "artifact_publish_wall_seconds_by_artifact",
        "artifact_publish_wall_seconds",
        "validation_counts",
        "runtime_snapshot",
        "sm_clock_mhz",
        "power_watts",
        "temperature_c",
    }
    if set(reply) != required or reply["phase"] != phase:
        raise RuntimeError("Ling teacher synchronization payload drift")
    if expected_pid is not None and reply["pid"] != expected_pid:
        raise RuntimeError("Ling teacher synchronization worker PID drift")
    return reply


def _counter_delta(before: dict[str, object], after: dict[str, object]) -> tuple[tuple[str, int], ...]:
    first = before.get("compilation_counter")
    second = after.get("compilation_counter")
    if not isinstance(first, dict) or not isinstance(second, dict):
        raise RuntimeError("Ling teacher sample compilation snapshot drift")
    result = []
    for name in LING_TEACHER_COMPILATION_COUNTER_FIELDS:
        left, right = first.get(name), second.get(name)
        if type(left) is not int or type(right) is not int or right < left:
            raise RuntimeError(f"Ling teacher sample counter regression: {name}")
        result.append((name, right - left))
    return tuple(result)


def _sample_from_worker(
    mode_name: str,
    phase: str,
    index: int,
    before: dict[str, object],
    after: dict[str, object],
    elapsed: float,
    collection_timings: TeacherCollectionStageTimings,
    evidence_wall_seconds: float,
) -> TeacherPrefillSample:
    if (
        not isinstance(elapsed, float)
        or elapsed <= 0
        or before["device_uuid"] != after["device_uuid"]
        or before["pid"] != after["pid"]
        or before["cuda_event_seconds"] is not None
        or before["model_execute_cuda_seconds"] is not None
        or before["artifact_dtoh_wall_seconds"] is not None
        or before["artifact_publish_wall_seconds_by_artifact"] is not None
        or before["artifact_publish_wall_seconds"] is not None
        or not isinstance(after["cuda_event_seconds"], (int, float))
        or after["cuda_event_seconds"] <= 0
        or not isinstance(after["model_execute_cuda_seconds"], (int, float))
        or after["model_execute_cuda_seconds"] <= 0
        or not isinstance(after["artifact_dtoh_wall_seconds"], (tuple, list))
        or len(after["artifact_dtoh_wall_seconds"]) != 4
        or not isinstance(
            after["artifact_content_digest_wall_seconds"], (tuple, list)
        )
        or len(after["artifact_content_digest_wall_seconds"]) != 4
        or not isinstance(
            after["artifact_publish_wall_seconds_by_artifact"], (tuple, list)
        )
        or len(after["artifact_publish_wall_seconds_by_artifact"]) != 4
        or not isinstance(after["artifact_publish_wall_seconds"], (int, float))
        or after["artifact_publish_wall_seconds"] <= 0
        or not isinstance(collection_timings, TeacherCollectionStageTimings)
        or not isinstance(evidence_wall_seconds, float)
        or evidence_wall_seconds <= 0
    ):
        raise RuntimeError("Ling teacher sample timing/process evidence drift")
    before_validations = before["validation_counts"]
    after_validations = after["validation_counts"]
    if not isinstance(before_validations, dict) or not isinstance(after_validations, dict):
        raise RuntimeError("Ling teacher sample validation evidence drift")
    names = ("real", "dummy", "capture", "replay")
    validation_delta = tuple(
        after_validations[name] - before_validations[name] for name in names
    )
    expected = (0, 0, 0, 1) if mode_name == "piecewise" else (1, 0, 0, 0)
    if validation_delta != expected:
        raise RuntimeError(
            f"Ling teacher sample validation delta drift: {validation_delta!r}"
        )
    before_runtime = before["runtime_snapshot"]
    after_runtime = after["runtime_snapshot"]
    if not isinstance(before_runtime, dict) or not isinstance(after_runtime, dict):
        raise RuntimeError("Ling teacher sample runtime snapshot drift")
    graph_delta = after_runtime["dynamo_graph_breaks"] - before_runtime["dynamo_graph_breaks"]
    recompile_delta = after_runtime["dynamo_recompiles"] - before_runtime["dynamo_recompiles"]
    if graph_delta < 0 or recompile_delta < 0:
        raise RuntimeError("Ling teacher Dynamo counter regression")
    for key in ("sm_clock_mhz", "power_watts", "temperature_c"):
        if not isinstance(before[key], (int, float)) or not isinstance(after[key], (int, float)):
            raise RuntimeError(f"Ling teacher sample telemetry drift: {key}")
    batch_timings = collection_timings.batch
    artifact_timings = collection_timings.artifact
    target_timings = collection_timings.target
    accounted = sum(
        (
            batch_timings.scheduler_sleep_wall_seconds,
            batch_timings.enqueue_wall_seconds,
            batch_timings.wake_wall_seconds,
            batch_timings.engine_wait_wall_seconds,
            artifact_timings.identity_wall_seconds,
            artifact_timings.load_wall_seconds,
            artifact_timings.validate_wall_seconds,
            artifact_timings.cleanup_wall_seconds,
            artifact_timings.storage_validation_wall_seconds,
        )
    )
    unattributed_wall_seconds = elapsed - accounted
    evidence_accounted = sum(
        (
            target_timings.contract_wall_seconds,
            target_timings.finite_scan_wall_seconds,
            target_timings.finite_attestation_wall_seconds,
            target_timings.digest_wall_seconds,
        )
    )
    evidence_unattributed_wall_seconds = evidence_wall_seconds - evidence_accounted
    return TeacherPrefillSample(
        phase=phase,
        index=index,
        host_wall_seconds=elapsed,
        cuda_event_seconds=float(after["cuda_event_seconds"]),
        model_execute_cuda_seconds=float(after["model_execute_cuda_seconds"]),
        artifact_dtoh_wall_seconds=tuple(after["artifact_dtoh_wall_seconds"]),
        artifact_content_digest_wall_seconds=tuple(
            after["artifact_content_digest_wall_seconds"]
        ),
        artifact_publish_wall_seconds_by_artifact=tuple(
            after["artifact_publish_wall_seconds_by_artifact"]
        ),
        artifact_publish_wall_seconds=float(
            after["artifact_publish_wall_seconds"]
        ),
        scheduler_sleep_wall_seconds=(
            batch_timings.scheduler_sleep_wall_seconds
        ),
        enqueue_wall_seconds=batch_timings.enqueue_wall_seconds,
        wake_wall_seconds=batch_timings.wake_wall_seconds,
        engine_wait_wall_seconds=batch_timings.engine_wait_wall_seconds,
        artifact_identity_wall_seconds=artifact_timings.identity_wall_seconds,
        artifact_load_wall_seconds=artifact_timings.load_wall_seconds,
        artifact_validate_wall_seconds=artifact_timings.validate_wall_seconds,
        artifact_contract_wall_seconds=artifact_timings.contract_wall_seconds,
        artifact_finite_scan_wall_seconds=(
            artifact_timings.finite_scan_wall_seconds
        ),
        artifact_cleanup_wall_seconds=artifact_timings.cleanup_wall_seconds,
        storage_validation_wall_seconds=(
            artifact_timings.storage_validation_wall_seconds
        ),
        target_contract_wall_seconds=target_timings.contract_wall_seconds,
        target_finite_scan_wall_seconds=target_timings.finite_scan_wall_seconds,
        target_digest_wall_seconds=target_timings.digest_wall_seconds,
        post_collect_evidence_wall_seconds=evidence_wall_seconds,
        post_collect_evidence_unattributed_wall_seconds=(
            evidence_unattributed_wall_seconds
        ),
        artifact_content_attestation_wall_seconds=(
            artifact_timings.content_attestation_wall_seconds
        ),
        target_finite_attestation_wall_seconds=(
            target_timings.finite_attestation_wall_seconds
        ),
        unattributed_wall_seconds=unattributed_wall_seconds,
        device_uuid=str(after["device_uuid"]),
        engine_pid=int(after["pid"]),
        sm_clock_mhz_before=int(before["sm_clock_mhz"]),
        sm_clock_mhz_after=int(after["sm_clock_mhz"]),
        power_watts_before=float(before["power_watts"]),
        power_watts_after=float(after["power_watts"]),
        temperature_c_before=int(before["temperature_c"]),
        temperature_c_after=int(after["temperature_c"]),
        validation_delta=validation_delta,
        compilation_counter_delta=_counter_delta(
            before_runtime, after_runtime
        ),
        dynamo_graph_break_delta=graph_delta,
        dynamo_recompile_delta=recompile_delta,
    )


def _phase_prep(identity_path: Path, oracle_path: Path) -> None:
    identity = _load_phase_identity(identity_path)
    config = load_config(CONFIG_PATH)
    mode = _mode_from_name(str(identity["mode"]))
    runtime_digest = identity["source_inventory"][
        _runtime_receipt_inventory_key(config)
    ]
    attestation = build_teacher_cache_preparation_attestation(
        runtime_receipt_sha256=runtime_digest,
        cache_identity_sha256=_sha256(identity_path),
    )

    def factory(**kwargs):
        return _build_vllm_engine(
            cache_preparation_attestation=attestation, **kwargs
        )

    expected = identity.get("expected_target_digests")
    expected_tuple = tuple(expected) if isinstance(expected, list) else None
    with LingTeacher(config, mode=mode, engine_factory=factory) as teacher:
        digests, payload_bytes, _ = _collect_evidence(
            teacher, _requests(config), expected_tuple
        )
    oracle = {
        "schema": "ling-teacher-static-oracle-v1",
        "target_digests": list(digests),
        "payload_bytes": payload_bytes,
    }
    _write_exclusive(oracle_path, _canonical_bytes(oracle) + b"\n")
    _validate_compiled_artifact(identity)


def _load_oracle(path: Path) -> tuple[str, ...]:
    payload = json.loads(path.read_text(encoding="ascii"))
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != "ling-teacher-static-oracle-v1"
        or payload.get("payload_bytes") != LING_TEACHER_PAYLOAD_BYTES
        or not isinstance(payload.get("target_digests"), list)
        or len(payload["target_digests"]) != 13
    ):
        raise RuntimeError("Ling teacher formal oracle drift")
    return tuple(payload["target_digests"])


def _phase_reload(identity_path: Path, oracle_path: Path) -> None:
    identity = _load_phase_identity(identity_path)
    config = load_config(CONFIG_PATH)
    validate_runtime(config, require_cuda=True)
    mode = _mode_from_name(str(identity["mode"]))
    with LingTeacher(config, mode=mode) as teacher:
        _collect_evidence(teacher, _requests(config), _load_oracle(oracle_path))
        _arm_runtime_baseline(teacher)
        runtime = _runtime_evidence(teacher)
    if runtime.get("device_uuid") != identity["device_uuid"]:
        raise RuntimeError("Ling teacher reload device UUID drift")
    _validate_compiled_artifact(identity)


def _phase_seal(identity_path: Path, manifest_path: Path, seal_path: Path) -> None:
    identity = _load_phase_identity(identity_path)
    records = build_core_cache_manifest(_core_roots(identity))
    _write_exclusive(manifest_path, ("\n".join(records) + "\n").encode("ascii"))
    seal = {
        "schema": "ling-teacher-static-seal-v1",
        "identity_sha256": _sha256(identity_path),
        "manifest_sha256": _sha256(manifest_path),
        "manifest_entries": len(records),
        "artifact": _validate_compiled_artifact(identity),
    }
    _write_exclusive(seal_path, _canonical_bytes(seal) + b"\n")


def _validate_seal(
    identity: dict[str, object], identity_path: Path, manifest_path: Path, seal_path: Path
) -> str:
    seal = json.loads(seal_path.read_text(encoding="ascii"))
    records = build_core_cache_manifest(_core_roots(identity))
    actual_manifest = tuple(manifest_path.read_text(encoding="ascii").splitlines())
    expected = {
        "schema": "ling-teacher-static-seal-v1",
        "identity_sha256": _sha256(identity_path),
        "manifest_sha256": _sha256(manifest_path),
        "manifest_entries": len(records),
        "artifact": _validate_compiled_artifact(identity),
    }
    if seal != expected or records != actual_manifest:
        raise RuntimeError("Ling teacher sealed cache manifest drift")
    return expected["manifest_sha256"]


def _phase_candidate(
    identity_path: Path,
    manifest_path: Path,
    seal_path: Path,
    oracle_path: Path,
    label: str,
) -> None:
    identity = _load_phase_identity(identity_path)
    manifest_digest = _validate_seal(identity, identity_path, manifest_path, seal_path)
    config = load_config(CONFIG_PATH)
    mode = _mode_from_name(str(identity["mode"]))
    expected_label = "baseline" if mode == EAGER_BASELINE else {"a", "b"}
    if (isinstance(expected_label, str) and label != expected_label) or (
        isinstance(expected_label, set) and label not in expected_label
    ):
        raise RuntimeError("Ling teacher candidate label drift")
    requests = _requests(config)
    oracle = _load_oracle(oracle_path)
    samples: list[TeacherPrefillSample] = []
    worker_pid: int | None = None
    with LingTeacher(config, mode=mode) as teacher:
        # The fresh candidate process has mode-specific lazy runtime setup that
        # must remain outside the formal 2+7 service window.  Its exact workload
        # and all process-start deltas are signed before the baseline is armed.
        _collect_evidence(teacher, requests, oracle)
        _arm_runtime_baseline(teacher)
        for invocation in range(9):
            phase = "warmup" if invocation < 2 else "sample"
            index = invocation if invocation < 2 else invocation - 2
            before = _synchronize(
                teacher, f"{phase}-{index}-before", worker_pid
            )
            worker_pid = int(before["pid"])
            collect_walls: list[float] = []
            evidence_walls: list[float] = []
            _, _, artifact_timings = _collect_evidence(
                teacher,
                requests,
                oracle,
                artifact_attestation_phase=f"{phase}-{index}",
                collect_wall_observer=collect_walls.append,
                evidence_wall_observer=evidence_walls.append,
            )
            if len(collect_walls) != 1 or len(evidence_walls) != 1:
                raise RuntimeError("Ling teacher collect/evidence timing count drift")
            elapsed = collect_walls[0]
            after = _synchronize(
                teacher, f"{phase}-{index}-after", worker_pid
            )
            samples.append(
                _sample_from_worker(
                    str(identity["mode"]),
                    phase,
                    index,
                    before,
                    after,
                    elapsed,
                    artifact_timings,
                    evidence_walls[0],
                )
            )
        runtime = _runtime_evidence(teacher)
    if runtime.get("device_uuid") != identity["device_uuid"]:
        raise RuntimeError("Ling teacher candidate runtime UUID drift")
    receipt = issue_teacher_prefill_receipt(
        device_uuid=str(identity["device_uuid"]),
        mode=mode,
        execution_samples=tuple(samples),
        target_digests=oracle,
        peak_memory_bytes=runtime["peak_memory_bytes"],
        total_memory_bytes=runtime["total_memory_bytes"],
        physical_tokens=LING_TEACHER_PHYSICAL_TOKENS,
        payload_bytes=LING_TEACHER_PAYLOAD_BYTES,
        workload_digest=str(identity["workload_digest"]),
        provenance_digest=str(identity["provenance_digest"]),
        engine_kwargs_digest=_canonical_digest(identity["engine_kwargs"]),
        worker_runtime_evidence=runtime,
    )
    receipt_path = publish_teacher_prefill_receipt(
        receipt, Path(str(identity["receipt_root"])) / label
    )
    if _validate_seal(identity, identity_path, manifest_path, seal_path) != manifest_digest:
        raise RuntimeError("Ling teacher candidate changed the sealed manifest")
    print(
        "LING_GATE_CANDIDATE="
        + json.dumps(
            {
                "receipt": str(receipt_path),
                "manifest_sha256": manifest_digest,
                "p50_seconds": receipt.p50_seconds,
                "p95_seconds": receipt.p95_seconds,
                "target_tokens_per_second": receipt.median_target_tokens_per_second,
            },
            sort_keys=True,
        ),
        flush=True,
    )


def _public_receipt_summary(receipt: TeacherPrefillReceipt) -> dict[str, object]:
    return {"receipt": teacher_prefill_receipt_payload(receipt)}


def _main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--worker-phase")
    actions.add_argument("--summary-receipt", type=Path)
    actions.add_argument(
        "--run-single-mode",
        choices=("eager", "compile"),
    )
    parser.add_argument("--device-index", type=int)
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--label")
    arguments = parser.parse_args(argv)
    if arguments.summary_receipt is not None:
        receipt = load_teacher_prefill_receipt(arguments.summary_receipt)
        print(
            "LING_GATE_PUBLIC_SUMMARY="
            + json.dumps(_public_receipt_summary(receipt), sort_keys=True),
            flush=True,
        )
        return 0
    if arguments.run_single_mode is not None:
        if arguments.device_index is None:
            raise RuntimeError("Ling teacher public driver requires --device-index")
        mode = (
            EAGER_BASELINE
            if arguments.run_single_mode == "eager"
            else COMPILE_ONLY
        )
        receipt = run_single_teacher_gate(
            load_config(CONFIG_PATH), mode, arguments.device_index
        )
        print(
            "LING_GATE_PUBLIC_SUMMARY="
            + json.dumps(_public_receipt_summary(receipt), sort_keys=True),
            flush=True,
        )
        return 0
    if any(
        value is None
        for value in (
            arguments.worker_phase,
            arguments.identity,
            arguments.manifest,
            arguments.seal,
            arguments.oracle,
        )
    ):
        raise RuntimeError("Ling teacher formal worker arguments are incomplete")
    if arguments.worker_phase == "prep":
        _phase_prep(arguments.identity, arguments.oracle)
    elif arguments.worker_phase == "reload":
        _phase_reload(arguments.identity, arguments.oracle)
    elif arguments.worker_phase == "seal":
        _phase_seal(arguments.identity, arguments.manifest, arguments.seal)
    elif arguments.worker_phase == "candidate" and arguments.label:
        _phase_candidate(
            arguments.identity,
            arguments.manifest,
            arguments.seal,
            arguments.oracle,
            arguments.label,
        )
    else:
        raise RuntimeError("Ling teacher formal worker phase drift")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
