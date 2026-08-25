from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys
import stat

import pytest
import tomli

import benchmark_ling_teacher_prefill as benchmark
import ling_teacher_static_gate as gate
from ling_contract import load_config
from ling_teacher import COMPILE_ONLY, EAGER_BASELINE, PIECEWISE


CONFIG = Path("configs/ling_router_distillation.json")


def test_pytest_collection_is_confined_to_repository_tests() -> None:
    payload = tomli.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert payload["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]


class FakeOrchestration:
    def __init__(self) -> None:
        self.calls = []

    def run_mode(self, config, mode, device_index, labels):
        self.calls.append((config, mode, device_index, labels))
        return tuple(
            gate.TeacherGateCandidate(
                label=label,
                receipt=SimpleNamespace(mode=mode, label=label),
                manifest_sha256="a" * 64,
                identity_sha256="b" * 64,
                artifact_evidence={
                    "candidate_label": label,
                    "identity_sha256": "b" * 64,
                    "manifest_sha256": "a" * 64,
                    "manifest_entries": 1,
                    "aot_models": 1,
                    "graphs": 1,
                    "model_sha256": "c" * 64,
                    "graph_sha256": "d" * 64,
                    "node_counts": {},
                },
            )
            for label in labels
        )


def test_benchmark_gate_delegates_to_versioned_fresh_process_orchestration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config(CONFIG)
    expected = SimpleNamespace(mode=COMPILE_ONLY)
    calls = []
    monkeypatch.setattr(
        gate,
        "run_single_teacher_gate",
        lambda cfg, mode, device_index: calls.append((cfg, mode, device_index)) or expected,
    )

    assert benchmark.run_teacher_prefill_gate(config, COMPILE_ONLY, 0) is expected
    assert calls == [(config, COMPILE_ONLY, 0)]


def test_production_suite_runs_fresh_eager_compile_ab_then_piecewise_a(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = load_config(CONFIG)
    orchestration = FakeOrchestration()
    built = object()
    published = tmp_path / "selection.json"
    observed = {}

    def build_selection(**kwargs):
        observed.update(kwargs)
        return built

    monkeypatch.setattr(gate, "build_compile_only_selection", build_selection)
    monkeypatch.setattr(
        gate,
        "publish_teacher_production_selection",
        lambda selection, root: published
        if selection is built and root == tmp_path
        else (_ for _ in ()).throw(AssertionError("publication drift")),
    )

    result = gate.run_teacher_production_gate(
        config,
        device_index=0,
        selection_root=tmp_path,
        orchestration=orchestration,
    )

    assert [call[1:] for call in orchestration.calls] == [
        (EAGER_BASELINE, 0, ("baseline",)),
        (COMPILE_ONLY, 0, ("a", "b")),
        (PIECEWISE, 0, ("a",)),
    ]
    assert observed["eager"].label == "baseline"
    assert tuple(item.label for item in observed["compile_candidates"]) == ("a", "b")
    assert observed["rejected_piecewise"].label == "a"
    assert result.selection is built
    assert result.selection_path == published


def test_fresh_process_orchestration_rejects_wrong_receipt_count() -> None:
    config = load_config(CONFIG)

    class Broken(FakeOrchestration):
        def run_mode(self, config, mode, device_index, labels):
            return ()

    with pytest.raises(RuntimeError, match="receipt count"):
        gate.run_teacher_production_gate(
            config,
            device_index=0,
            selection_root=Path("artifacts/ignored"),
            orchestration=Broken(),
        )


def test_user_ruled_suite_runs_only_fresh_eager_and_compile_a(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = load_config(CONFIG)
    orchestration = FakeOrchestration()
    built = object()
    published = tmp_path / "selection.json"
    observed = {}

    def build_selection(**kwargs):
        observed.update(kwargs)
        return built

    monkeypatch.setattr(gate, "build_user_ruled_compile_only_selection", build_selection)
    monkeypatch.setattr(
        gate,
        "publish_teacher_production_selection",
        lambda selection, root: published
        if selection is built and root == tmp_path
        else (_ for _ in ()).throw(AssertionError("publication drift")),
    )

    result = gate.run_user_ruled_teacher_production_gate(
        config,
        device_index=0,
        selection_root=tmp_path,
        orchestration=orchestration,
    )

    assert [call[1:] for call in orchestration.calls] == [
        (EAGER_BASELINE, 0, ("baseline",)),
        (COMPILE_ONLY, 0, ("a",)),
    ]
    assert observed["eager"].label == "baseline"
    assert observed["compile_candidate"].label == "a"
    assert observed["compile_artifact_evidence"]["candidate_label"] == "a"
    assert result.selection is built
    assert result.selection_path == published


def test_formal_cache_manifest_rejects_symlink_and_is_byte_stable(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    root.mkdir(mode=0o700)
    (root / "kernel.bin").write_bytes(b"kernel")

    first = gate.build_core_cache_manifest((root,))
    second = gate.build_core_cache_manifest((root,))

    assert first == second
    assert first[0].endswith("  kernel.bin")
    (root / "bad-link").symlink_to(root / "kernel.bin")
    with pytest.raises(RuntimeError, match="symlink"):
        gate.build_core_cache_manifest((root,))


def test_exclusive_device_resolution_requires_configured_uuid_and_gpu_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config(CONFIG)
    expected_uuid = gate.TASK3_TEACHER_DEVICE_UUID
    handle = object()
    fake_nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda _: handle,
        nvmlDeviceGetUUID=lambda _: "GPU-00000000-0000-0000-0000-000000000000",
        nvmlDeviceGetName=lambda _: "NVIDIA GeForce RTX 5070 Ti",
        nvmlDeviceGetComputeRunningProcesses_v3=lambda _: (),
        nvmlDeviceGetMemoryInfo=lambda _: SimpleNamespace(
            free=15,
            used=1,
            total=16,
        ),
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)

    with pytest.raises(RuntimeError, match=f"UUID.*{expected_uuid}"):
        gate._resolve_exclusive_device(0, config=config)


def test_formal_gate_creates_only_a_private_empty_storage_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    storage = tmp_path / "teacher"
    monkeypatch.setattr(gate, "LING_STORAGE_PATH", storage)

    gate._prepare_teacher_storage()

    assert stat.S_IMODE(storage.lstat().st_mode) == 0o700
    (storage / "stale").write_text("artifact", encoding="utf-8")
    with pytest.raises(RuntimeError, match="stale"):
        gate._prepare_teacher_storage()


def test_runtime_receipt_inventory_key_is_shared_by_parent_and_worker() -> None:
    config = load_config(CONFIG)

    key = gate._runtime_receipt_inventory_key(config)

    assert key == ".venv/ling-runtime.json"
    assert key in gate.teacher_gate_source_inventory(config)


def test_formal_teacher_child_unsets_student_expandable_allocator(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    environment = gate._phase_environment(tmp_path, gate.TASK3_TEACHER_DEVICE_UUID)

    assert "PYTORCH_CUDA_ALLOC_CONF" not in environment


def test_parent_accepts_worker_content_digest_timing_in_sync_payload() -> None:
    payload = {
        "phase": "warmup-0-before",
        "pid": 31_415,
        "device_uuid": gate.TASK3_TEACHER_DEVICE_UUID,
        "device_name": "NVIDIA GeForce RTX 5070 Ti",
        "cuda_event_seconds": None,
        "model_execute_cuda_seconds": None,
        "artifact_dtoh_wall_seconds": None,
        "artifact_content_digest_wall_seconds": None,
        "artifact_publish_wall_seconds_by_artifact": None,
        "artifact_publish_wall_seconds": None,
        "validation_counts": {
            "real": 1,
            "dummy": 1,
            "capture": 0,
            "replay": 0,
        },
        "runtime_snapshot": {
            "compilation_counter": {
                name: 0
                for name in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
            },
            "dynamo_graph_breaks": 0,
            "dynamo_recompiles": 0,
        },
        "sm_clock_mhz": 2_400,
        "power_watts": 200.0,
        "temperature_c": 60,
    }
    teacher = SimpleNamespace(
        _engine=SimpleNamespace(collective_rpc=lambda *_args, **_kwargs: [payload])
    )

    assert gate._synchronize(teacher, "warmup-0-before", None) == payload


@pytest.mark.parametrize("dynamic_phase", ("warmup-0", "sample-3"))
def test_candidate_settler_is_unmeasured_and_dynamic_service_never_publishes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dynamic_phase: str,
) -> None:
    identity = {
        "mode": "eager",
        "device_uuid": gate.TASK3_TEACHER_DEVICE_UUID,
        "receipt_root": str(tmp_path / "receipts"),
        "workload_digest": "a" * 64,
        "provenance_digest": "b" * 64,
        "engine_kwargs": {},
    }
    oracle = tuple(f"{index + 1:064x}" for index in range(13))
    calls: list[str] = []
    published: list[object] = []
    validation_real = 1  # the explicit unmeasured settler
    graph_breaks = 0

    class FakeTeacher:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

    def collect(
        _teacher,
        _requests,
        expected,
        *,
        artifact_attestation_phase=None,
        collect_wall_observer=None,
        evidence_wall_observer=None,
    ):
        assert expected == oracle
        calls.append("settler" if "arm" not in calls else "service")
        if collect_wall_observer is not None:
            collect_wall_observer(0.75)
        if evidence_wall_observer is not None:
            evidence_wall_observer(0.25)
        return (
            oracle,
            benchmark.LING_TEACHER_PAYLOAD_BYTES,
            gate.TeacherCollectionStageTimings(
                batch=gate.TeacherBatchStageTimings(0.01, 0.01, 0.01, 0.50),
                    artifact=gate.TeacherArtifactStageTimings(
                    identity_wall_seconds=0.01,
                    load_wall_seconds=0.05,
                    validate_wall_seconds=0.10,
                    contract_wall_seconds=0.04,
                        finite_scan_wall_seconds=(
                            0.04 if artifact_attestation_phase is None else 0.0
                        ),
                    cleanup_wall_seconds=0.01,
                        storage_validation_wall_seconds=0.01,
                        content_attestation_wall_seconds=(
                            0.0 if artifact_attestation_phase is None else 0.04
                        ),
                    ),
                    target=gate.TeacherTargetStageTimings(
                        contract_wall_seconds=0.02,
                        finite_scan_wall_seconds=(
                            0.05 if artifact_attestation_phase is None else 0.0
                        ),
                        digest_wall_seconds=0.17,
                        finite_attestation_wall_seconds=(
                            0.0 if artifact_attestation_phase is None else 0.05
                        ),
                    ),
            ),
        )

    def arm(_teacher):
        calls.append("arm")
        return {
            "compilation_counter": {
                name: 0 for name in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
            },
            "graph_breaks": 0,
            "recompiles": 0,
        }

    def synchronize(_teacher, phase, _expected_pid):
        nonlocal graph_breaks, validation_real
        execution = phase.rsplit("-", 1)[0]
        boundary = phase.rsplit("-", 1)[1]
        if boundary == "after":
            validation_real += 1
            if execution == dynamic_phase:
                graph_breaks += 1
        return {
            "phase": phase,
            "pid": 31415,
            "device_uuid": gate.TASK3_TEACHER_DEVICE_UUID,
            "device_name": "NVIDIA GeForce RTX 5070 Ti",
                "cuda_event_seconds": None if boundary == "before" else 0.5,
                "model_execute_cuda_seconds": (
                    None if boundary == "before" else 0.35
                ),
                    "artifact_dtoh_wall_seconds": (
                        None if boundary == "before" else [0.01, 0.01, 0.01, 0.01]
                    ),
                    "artifact_content_digest_wall_seconds": (
                        None if boundary == "before" else [0.02, 0.02, 0.02, 0.02]
                    ),
                "artifact_publish_wall_seconds_by_artifact": (
                    None if boundary == "before" else [0.025, 0.025, 0.025, 0.025]
                ),
                "artifact_publish_wall_seconds": (
                    None if boundary == "before" else 0.10
                ),
            "validation_counts": {
                "real": validation_real,
                "dummy": 1,
                "capture": 0,
                "replay": 0,
            },
            "runtime_snapshot": {
                "compilation_counter": {
                    name: 0
                    for name in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
                },
                "dynamo_graph_breaks": graph_breaks,
                "dynamo_recompiles": 0,
            },
            "sm_clock_mhz": 2_400,
            "power_watts": 200.0,
            "temperature_c": 60,
        }

    zero_counters = {
        name: 0 for name in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
    }
    runtime = {
        "compilation_counter": zero_counters,
        "dynamo_counters": {"graph_breaks": 1, "recompiles": 0},
        "initialization_deltas": {
            "compilation_counter": zero_counters,
            "graph_breaks": 0,
            "recompiles": 0,
        },
        "service_deltas": {
            "compilation_counter": zero_counters,
            "graph_breaks": 1,
            "recompiles": 0,
        },
        "providers": {
            "fp8_linear": "triton",
            "fp8_moe": "triton",
            "rms_norm": ["vllm_c", "native"],
            "fused_add_rms_norm": ["vllm_c", "native"],
            "attention_ops": [],
            "splitting_ops": [],
        },
        "validations": {"real": 9, "dummy": 1, "capture": 0, "replay": 0},
        "device": {
            "uuid": gate.TASK3_TEACHER_DEVICE_UUID,
            "total_memory_bytes": 16 * (1 << 30),
            "free_memory_bytes": 2 * (1 << 30),
            "used_memory_bytes": 14 * (1 << 30),
            "compute_process_pids": [31415],
        },
        "peak_memory_bytes": 14 * (1 << 30),
        "total_memory_bytes": 16 * (1 << 30),
        "device_uuid": gate.TASK3_TEACHER_DEVICE_UUID,
    }
    monkeypatch.setattr(gate, "_load_phase_identity", lambda _path: identity)
    monkeypatch.setattr(gate, "_validate_seal", lambda *_args: "c" * 64)
    monkeypatch.setattr(gate, "LingTeacher", FakeTeacher)
    monkeypatch.setattr(gate, "_requests", lambda _config: (object(),))
    monkeypatch.setattr(gate, "_load_oracle", lambda _path: oracle)
    monkeypatch.setattr(gate, "_collect_evidence", collect)
    monkeypatch.setattr(gate, "_arm_runtime_baseline", arm)
    monkeypatch.setattr(gate, "_synchronize", synchronize)
    monkeypatch.setattr(gate, "_runtime_evidence", lambda _teacher: runtime)
    clock = iter(float(value) for value in range(100))
    monkeypatch.setattr(gate.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(
        gate,
        "publish_teacher_prefill_receipt",
        lambda *args: published.append(args),
    )

    with pytest.raises(
        RuntimeError,
        match=rf"{dynamic_phase}.*graph_breaks=1",
    ):
        gate._phase_candidate(
            tmp_path / "identity.json",
            tmp_path / "manifest.txt",
            tmp_path / "seal.json",
            tmp_path / "oracle.json",
            "baseline",
        )

    assert calls[:2] == ["settler", "arm"]
    assert calls.count("service") == 9
    assert published == []
