#!/usr/bin/env python3
"""Minimal fail-closed three-GPU launch and recovery evidence."""

from __future__ import annotations

import re
import dataclasses
import hashlib
import json
import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path

from ling_contract import CONFIG_PATH, TrainingCursor, build_provenance


_DIGEST = re.compile(r"[0-9a-f]{64}")
_ROOT = Path(__file__).resolve().parent
DEFAULT_THREE_GPU_RECEIPT_ROOT = _ROOT / "artifacts/ling-three-gpu/task9-production"
_TEACHER_UUIDS = (
    "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a",
    "GPU-08efc851-3af7-db20-e287-24763d6d2e34",
)
_STUDENT_UUID = "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9"
_STUDENT_AOT_IDS = (
    "74e1c942c98a7e3ab2706e63cde1aa72fd1c3f8dc21ecbd5c953de4a845591e8",
    "86c823506aa3d7fbaf369f75ca78ef35d74a7dd0a9de65b2dcca97de4d944549",
)
_SOURCE_PATHS = (
    CONFIG_PATH,
    _ROOT / "ling_three_gpu.py",
    _ROOT / "ling_phase1.py",
    _ROOT / "train_ling_student.py",
    _ROOT / "ling_pinned_connector.py",
    _ROOT / "ling_pinned_pipeline.py",
    _ROOT / "ling_pinned_training.py",
    _ROOT / "ling_teacher_producer.py",
    _ROOT / "ling_target_fifo.py",
    _ROOT / "ling_static_student.py",
    _ROOT / "ling_static_kda.py",
    _ROOT / "ling_student.py",
    _ROOT / "tests/integration_ling_three_gpu_cuda.py",
)


def _batch_ids(value: object, label: str) -> tuple[int, ...]:
    if (
        not isinstance(value, tuple)
        or not value
        or any(type(item) is not int or item < 0 for item in value)
        or value != tuple(range(value[0], value[0] + len(value)))
    ):
        raise RuntimeError(
            "Ling three-GPU recovery batch order drift: "
            f"{label} must be contiguous increasing IDs"
        )
    return value


def _digests(value: object, label: str) -> tuple[str, ...]:
    if (
        not isinstance(value, tuple)
        or not value
        or any(not isinstance(item, str) or _DIGEST.fullmatch(item) is None for item in value)
    ):
        raise RuntimeError(f"Ling three-GPU {label} digest contract drift")
    return value


@dataclass(frozen=True)
class ThreeGpuRecoveryEvidence:
    """Proof that an abandoned FIFO generation is replayed from durable state."""

    durable_cursor: TrainingCursor
    failed_generation: int
    resumed_generation: int
    unconsumed_batch_ids: tuple[int, ...]
    regenerated_batch_ids: tuple[int, ...]
    unconsumed_target_digests: tuple[str, ...]
    regenerated_target_digests: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.durable_cursor, TrainingCursor):
            raise TypeError("Ling three-GPU recovery requires TrainingCursor")
        if (
            type(self.failed_generation) is not int
            or self.failed_generation < 0
            or type(self.resumed_generation) is not int
            or self.resumed_generation != self.failed_generation + 1
        ):
            raise RuntimeError("Ling three-GPU recovery generation drift")
        original_ids = _batch_ids(
            self.unconsumed_batch_ids, "unconsumed batch order"
        )
        replay_ids = _batch_ids(
            self.regenerated_batch_ids, "regenerated batch order"
        )
        if replay_ids != original_ids:
            raise RuntimeError("Ling three-GPU recovery batch order drift")
        original_digests = _digests(
            self.unconsumed_target_digests, "unconsumed target"
        )
        replay_digests = _digests(
            self.regenerated_target_digests, "regenerated target"
        )
        if len(original_digests) != len(original_ids) or len(replay_digests) != len(
            replay_ids
        ):
            raise RuntimeError("Ling three-GPU recovery evidence count drift")
        if replay_digests != original_digests:
            raise RuntimeError("Ling three-GPU recovery target digest drift")


@dataclass(frozen=True)
class ThreeGpuSmokeEvidence:
    teacher_device_uuids: tuple[str, str]
    student_device_uuid: str
    fifo_generation: int
    fifo_capacity: int
    transport: str
    teacher_manifest_digests: tuple[str, str]
    teacher_listener_hits: tuple[int, int]
    teacher_listener_misses: tuple[int, int]
    teacher_free_bytes: tuple[int, int]
    student_free_bytes: int
    student_aot_program_ids: tuple[str, str]
    student_unique_graphs: int
    graph_breaks: int
    recompiles: int
    smoke_batch_ids: tuple[int, ...]
    smoke_target_digests: tuple[str, ...]
    dummy_suffix_nonzero: int
    backward_completed: bool
    finite_gradient_tensors: int

    def __post_init__(self) -> None:
        if self.teacher_device_uuids != _TEACHER_UUIDS:
            raise RuntimeError("Ling three-GPU Teacher UUID topology drift")
        if self.student_device_uuid != _STUDENT_UUID:
            raise RuntimeError("Ling three-GPU Student UUID topology drift")
        if type(self.fifo_generation) is not int or self.fifo_generation < 0:
            raise RuntimeError("Ling three-GPU FIFO generation drift")
        if self.fifo_capacity != 16 or self.transport != "sealed-memfd-pinned-host":
            raise RuntimeError("Ling three-GPU FIFO transport contract drift")
        _digests(self.teacher_manifest_digests, "Teacher manifest")
        if (
            not isinstance(self.teacher_listener_hits, tuple)
            or len(self.teacher_listener_hits) != 2
            or any(type(value) is not int or value <= 0 for value in self.teacher_listener_hits)
            or self.teacher_listener_misses != (0, 0)
        ):
            raise RuntimeError("Ling three-GPU Teacher compiler listener drift")
        if (
            not isinstance(self.teacher_free_bytes, tuple)
            or len(self.teacher_free_bytes) != 2
            or any(type(value) is not int or value < (1 << 30) for value in self.teacher_free_bytes)
            or type(self.student_free_bytes) is not int
            or self.student_free_bytes < (4 << 30)
        ):
            raise RuntimeError("Ling three-GPU memory margin drift")
        if self.student_aot_program_ids != _STUDENT_AOT_IDS:
            raise RuntimeError("Ling three-GPU Student AOT program drift")
        if (
            self.student_unique_graphs != 1
            or self.graph_breaks != 0
            or self.recompiles != 0
        ):
            raise RuntimeError("Ling three-GPU Student static graph drift")
        ids = _batch_ids(self.smoke_batch_ids, "smoke batch order")
        digests = _digests(self.smoke_target_digests, "smoke target")
        if len(ids) != len(digests):
            raise RuntimeError("Ling three-GPU smoke evidence count drift")
        if len(set(digests)) != 1:
            raise RuntimeError("Ling three-GPU smoke target parity drift")
        if (
            self.dummy_suffix_nonzero != 0
            or self.backward_completed is not True
            or self.finite_gradient_tensors != 201
        ):
            raise RuntimeError("Ling three-GPU smoke compute evidence drift")


@dataclass(frozen=True)
class ThreeGpuLaunchReceipt:
    schema_version: int
    provenance_digest: str
    source_inventory_digest: str
    runtime_receipt_sha256: str
    teacher_selection_provenance_digest: str
    smoke: ThreeGpuSmokeEvidence
    recovery: ThreeGpuRecoveryEvidence

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise RuntimeError("Ling three-GPU launch receipt schema drift")
        for name in (
            "provenance_digest",
            "source_inventory_digest",
            "runtime_receipt_sha256",
            "teacher_selection_provenance_digest",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
                raise RuntimeError(f"Ling three-GPU launch receipt {name} drift")
        if not isinstance(self.smoke, ThreeGpuSmokeEvidence):
            raise TypeError("Ling three-GPU launch receipt smoke evidence drift")
        if not isinstance(self.recovery, ThreeGpuRecoveryEvidence):
            raise TypeError("Ling three-GPU launch receipt recovery evidence drift")
        if self.recovery.resumed_generation != self.smoke.fifo_generation:
            raise RuntimeError("Ling three-GPU smoke/recovery generation drift")


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _sha256(path: Path) -> str:
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or metadata.st_nlink != 1
        ):
            raise RuntimeError(f"unsafe Ling three-GPU source: {path}")
        digest = hashlib.sha256()
        while True:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)
    finally:
        os.close(descriptor)


def runtime_receipt_sha256(config: object) -> str:
    runtime = getattr(config, "runtime", None)
    configured = getattr(runtime, "runtime_receipt", None)
    if not isinstance(configured, Path):
        raise RuntimeError("Ling three-GPU runtime receipt path drift")
    path = configured if configured.is_absolute() else Path(sys.prefix) / configured
    return _sha256(path)


def three_gpu_source_inventory_digest(config: object) -> str:
    runtime = getattr(config, "runtime", None)
    configured = getattr(runtime, "runtime_receipt", None)
    if not isinstance(configured, Path):
        raise RuntimeError("Ling three-GPU runtime receipt path drift")
    receipt = configured if configured.is_absolute() else Path(sys.prefix) / configured
    inventory: dict[str, str] = {}
    for path in (*_SOURCE_PATHS, receipt):
        resolved = Path(path).resolve(strict=True)
        key = str(resolved.relative_to(_ROOT)) if resolved.is_relative_to(_ROOT) else str(resolved)
        inventory[key] = _sha256(resolved)
    return hashlib.sha256(_canonical_bytes(dict(sorted(inventory.items())))).hexdigest()


def current_teacher_selection_provenance_digest(config: object) -> str:
    from ling_teacher_selection import load_current_teacher_production_selection

    selection = load_current_teacher_production_selection(config)
    return selection.provenance_digest


def validate_production_launch(receipt: ThreeGpuLaunchReceipt, config: object) -> None:
    if not isinstance(receipt, ThreeGpuLaunchReceipt):
        raise TypeError("Ling production launch requires ThreeGpuLaunchReceipt")
    current = build_provenance(config)
    if receipt.provenance_digest != current.digest:
        raise RuntimeError("Ling three-GPU launch receipt provenance is stale")
    if receipt.source_inventory_digest != three_gpu_source_inventory_digest(config):
        raise RuntimeError("Ling three-GPU launch receipt source inventory is stale")
    if receipt.runtime_receipt_sha256 != runtime_receipt_sha256(config):
        raise RuntimeError("Ling three-GPU launch receipt runtime is stale")
    if (
        receipt.teacher_selection_provenance_digest
        != current_teacher_selection_provenance_digest(config)
    ):
        raise RuntimeError("Ling three-GPU launch receipt Teacher selection is stale")


def _receipt_payload(receipt: ThreeGpuLaunchReceipt) -> dict[str, object]:
    return dataclasses.asdict(receipt)


def _receipt_from_payload(payload: object) -> ThreeGpuLaunchReceipt:
    if not isinstance(payload, dict) or set(payload) != {
        "schema_version",
        "provenance_digest",
        "source_inventory_digest",
        "runtime_receipt_sha256",
        "teacher_selection_provenance_digest",
        "smoke",
        "recovery",
    }:
        raise RuntimeError("Ling three-GPU launch receipt payload drift")
    smoke = payload["smoke"]
    recovery = payload["recovery"]
    if not isinstance(smoke, dict) or not isinstance(recovery, dict):
        raise RuntimeError("Ling three-GPU launch evidence payload drift")
    cursor = recovery.get("durable_cursor")
    if not isinstance(cursor, dict):
        raise RuntimeError("Ling three-GPU recovery cursor payload drift")
    normalized_smoke = dict(smoke)
    for name in (
        "teacher_device_uuids",
        "teacher_manifest_digests",
        "teacher_listener_hits",
        "teacher_listener_misses",
        "teacher_free_bytes",
        "student_aot_program_ids",
        "smoke_batch_ids",
        "smoke_target_digests",
    ):
        normalized_smoke[name] = tuple(normalized_smoke[name])
    normalized_recovery = dict(recovery)
    normalized_recovery["durable_cursor"] = TrainingCursor(**cursor)
    for name in (
        "unconsumed_batch_ids",
        "regenerated_batch_ids",
        "unconsumed_target_digests",
        "regenerated_target_digests",
    ):
        normalized_recovery[name] = tuple(normalized_recovery[name])
    return ThreeGpuLaunchReceipt(
        schema_version=payload["schema_version"],
        provenance_digest=payload["provenance_digest"],
        source_inventory_digest=payload["source_inventory_digest"],
        runtime_receipt_sha256=payload["runtime_receipt_sha256"],
        teacher_selection_provenance_digest=payload[
            "teacher_selection_provenance_digest"
        ],
        smoke=ThreeGpuSmokeEvidence(**normalized_smoke),
        recovery=ThreeGpuRecoveryEvidence(**normalized_recovery),
    )


def _write_exclusive(path: Path, payload: bytes) -> None:
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
        0o600,
    )
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise RuntimeError("Ling three-GPU receipt write failed")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_three_gpu_launch_receipt(
    receipt: ThreeGpuLaunchReceipt, root: Path
) -> Path:
    if not isinstance(receipt, ThreeGpuLaunchReceipt):
        raise TypeError("Ling three-GPU publisher requires launch receipt")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    metadata = os.lstat(root)
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or stat.S_ISLNK(metadata.st_mode)
        or metadata.st_uid != os.getuid()
    ):
        raise RuntimeError("Ling three-GPU receipt root is unsafe")
    if stat.S_IMODE(metadata.st_mode) != 0o700:
        os.chmod(root, 0o700)
    payload = _receipt_payload(receipt)
    digest = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
    envelope = _canonical_bytes(
        {"schema_version": 1, "payload": payload, "digest": digest}
    ) + b"\n"
    destination = root / f"{digest}.json"
    _write_exclusive(destination, envelope)
    temporary = root / f".current-{os.getpid()}-{digest}.tmp"
    _write_exclusive(
        temporary,
        _canonical_bytes(
            {"schema_version": 1, "receipt": destination.name, "digest": digest}
        )
        + b"\n",
    )
    os.replace(temporary, root / "current.json")
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return destination


def _read_regular(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or stat.S_IMODE(metadata.st_mode) != 0o600
        ):
            raise RuntimeError(f"unsafe Ling three-GPU receipt inode: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)
    finally:
        os.close(descriptor)


def load_three_gpu_launch_receipt(root: Path) -> ThreeGpuLaunchReceipt:
    root = Path(root)
    pointer = json.loads(_read_regular(root / "current.json"))
    if (
        not isinstance(pointer, dict)
        or set(pointer) != {"schema_version", "receipt", "digest"}
        or pointer["schema_version"] != 1
        or not isinstance(pointer["digest"], str)
        or _DIGEST.fullmatch(pointer["digest"]) is None
        or pointer["receipt"] != f"{pointer['digest']}.json"
    ):
        raise RuntimeError("Ling three-GPU current pointer drift")
    envelope = json.loads(_read_regular(root / pointer["receipt"]))
    if (
        not isinstance(envelope, dict)
        or set(envelope) != {"schema_version", "payload", "digest"}
        or envelope["schema_version"] != 1
        or envelope["digest"] != pointer["digest"]
        or hashlib.sha256(_canonical_bytes(envelope["payload"])).hexdigest()
        != envelope["digest"]
    ):
        raise RuntimeError("Ling three-GPU receipt envelope drift")
    return _receipt_from_payload(envelope["payload"])


def require_three_gpu_production_admission(
    config: object,
    *,
    root: Path = DEFAULT_THREE_GPU_RECEIPT_ROOT,
) -> ThreeGpuLaunchReceipt:
    receipt = load_three_gpu_launch_receipt(root)
    validate_production_launch(receipt, config)
    return receipt


__all__ = [
    "DEFAULT_THREE_GPU_RECEIPT_ROOT",
    "ThreeGpuLaunchReceipt",
    "ThreeGpuRecoveryEvidence",
    "ThreeGpuSmokeEvidence",
    "load_three_gpu_launch_receipt",
    "publish_three_gpu_launch_receipt",
    "require_three_gpu_production_admission",
    "validate_production_launch",
]
