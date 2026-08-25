from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import benchmark_ling_teacher_prefill as benchmark

from benchmark_ling_teacher_prefill import (
    LING_TEACHER_PAYLOAD_BYTES,
    LING_TEACHER_PHYSICAL_TOKENS,
    LING_TEACHER_SAMPLE_COUNT,
    LING_TEACHER_WARMUPS,
    TeacherDeviceEvidence,
    TeacherPrefillEvidence,
    TeacherPrefillReceipt,
    TeacherPrefillSample,
    TeacherProviderEvidence,
    TeacherRuntimeDeltas,
    LingTeacherWorkerExtension,
    build_teacher_prefill_workload,
    issue_teacher_prefill_receipt,
    load_teacher_prefill_receipt,
    publish_teacher_prefill_receipt,
    select_teacher_production_mode,
    teacher_target_evidence,
    teacher_target_digests,
    validate_teacher_candidate,
    validate_teacher_receipt,
)
from ling_contract import load_config
from ling_loss import TeacherTargets
from ling_teacher import (
    COMPILE_ONLY,
    EAGER_BASELINE,
    FULL,
    PIECEWISE,
    ResolvedTeacherExecutionMode,
    validate_teacher_mode,
)


CONFIG_PATH = Path("configs/ling_router_distillation.json")
DEVICE_UUID = "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a"


def _worker_artifacts() -> tuple[dict[str, object], ...]:
    result = []
    for index in range(4):
        result.append(
            {
                "filename": (
                    f"/dev/shm/ling-router-teacher/request-{index}.safetensors"
                ),
                "dtoh_wall_seconds": 0.01 * (index + 1),
                "content_digest_wall_seconds": 0.02 * (index + 1),
                "publish_wall_seconds": 0.11 + 0.01 * index,
                "tensors": {"hidden_states": {}, "token_ids": {}},
            }
        )
    return tuple(result)
HEX_A = "a" * 64
HEX_B = "b" * 64
GPU_TOTAL_BYTES = 16 * (1 << 30)
GPU_PEAK_BYTES = 14 * (1 << 30)
PLATFORM_ATTENTION_OPS = (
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


def _worker_counter_deltas(
    *,
    compilation_counter: dict[str, int] | None = None,
    graph_breaks: int = 0,
    recompiles: int = 0,
) -> dict[str, object]:
    return {
        "compilation_counter": dict(compilation_counter)
        if compilation_counter is not None
        else {
            name: 0 for name in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
        },
        "graph_breaks": graph_breaks,
        "recompiles": recompiles,
    }


def test_worker_synchronization_records_cuda_event_gpu_telemetry_and_replay_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import benchmark_ling_teacher_prefill as benchmark

    events = []

    class FakeEvent:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing is True
            self.index = len(events)
            events.append(self)

        def record(self) -> None:
            pass

        def synchronize(self) -> None:
            pass

        def elapsed_time(self, other) -> float:
            assert self.index == 0 and other.index == 1
            return 123.5

    class FakeModelEvent:
        def synchronize(self) -> None:
            pass

        def elapsed_time(self, other) -> float:
            assert isinstance(other, FakeModelEvent)
            return 87.25

    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(uuid=DEVICE_UUID, name="RTX 5070 Ti"),
    )
    monkeypatch.setattr(
        benchmark,
        "_ling_teacher_device_telemetry",
        lambda uuid: {
            "device_uuid": uuid,
            "sm_clock_mhz": 2_400,
            "power_watts": 222.5,
            "temperature_c": 67,
        },
    )
    runtime_snapshots = iter(
        (
            {
                "compilation_counter": {
                    field: 0 for field in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
                },
                "dynamo_graph_breaks": 0,
                "dynamo_recompiles": 0,
            },
            {
                "compilation_counter": {
                    field: (1 if field == "num_gpu_runner_capture_triggers" else 0)
                    for field in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
                },
                "dynamo_graph_breaks": 0,
                "dynamo_recompiles": 0,
            },
        )
    )
    monkeypatch.setattr(
        benchmark,
        "_ling_teacher_runtime_snapshot",
        lambda: next(runtime_snapshots),
    )
    monkeypatch.setattr(
        benchmark,
        "_ling_teacher_consume_artifact_attestations",
        lambda expected_count: _worker_artifacts(),
        raising=False,
    )
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            _ling_teacher_model_timing_armed=True,
            _ling_teacher_model_execute_events=[],
            _ling_aux_validation_counts={
                "real": 0,
                "dummy": 5,
                "capture": 1,
                "replay": 4,
            }
        )
    )

    before = LingTeacherWorkerExtension.ling_teacher_synchronize(
        worker, "sample-3-before"
    )
    worker.model_runner._ling_aux_validation_counts["replay"] = 5
    worker.model_runner._ling_teacher_model_execute_events.append(
        (FakeModelEvent(), FakeModelEvent())
    )
    signed = LingTeacherWorkerExtension.ling_teacher_collect_artifact_attestations(
        worker, "sample-3"
    )
    after = LingTeacherWorkerExtension.ling_teacher_synchronize(
        worker, "sample-3-after"
    )

    assert before["cuda_event_seconds"] is None
    assert before["model_execute_cuda_seconds"] is None
    assert before["artifact_dtoh_wall_seconds"] is None
    assert before["artifact_content_digest_wall_seconds"] is None
    assert before["artifact_publish_wall_seconds_by_artifact"] is None
    assert before["artifact_publish_wall_seconds"] is None
    assert after["cuda_event_seconds"] == pytest.approx(0.1235)
    assert after["model_execute_cuda_seconds"] == pytest.approx(0.08725)
    assert after["artifact_dtoh_wall_seconds"] == pytest.approx(
        (0.01, 0.02, 0.03, 0.04)
    )
    assert after["artifact_content_digest_wall_seconds"] == pytest.approx(
        (0.02, 0.04, 0.06, 0.08)
    )
    assert after["artifact_publish_wall_seconds_by_artifact"] == pytest.approx(
        (0.11, 0.12, 0.13, 0.14)
    )
    assert after["artifact_publish_wall_seconds"] == pytest.approx(0.5)
    assert signed["gpu_validation_delta"] == (0, 0, 0, 1)
    assert signed["artifacts"] == _worker_artifacts()
    assert worker.model_runner._ling_teacher_model_execute_events == []
    assert before["validation_counts"]["replay"] == 4
    assert after["validation_counts"]["replay"] == 5
    assert after["sm_clock_mhz"] == 2_400
    assert after["power_watts"] == 222.5
    assert after["temperature_c"] == 67
    assert before["runtime_snapshot"]["compilation_counter"][
        "num_gpu_runner_capture_triggers"
    ] == 0
    assert after["runtime_snapshot"]["compilation_counter"][
        "num_gpu_runner_capture_triggers"
    ] == 1
    assert not hasattr(worker, "_ling_teacher_pending_cuda_event")

    with pytest.raises(RuntimeError, match="without matching before"):
        LingTeacherWorkerExtension.ling_teacher_synchronize(
            worker, "sample-3-after"
        )


def test_worker_runtime_evidence_requires_exact_listener_and_validation_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from vllm.compilation.counter import compilation_counter

    counter_values = {
        "num_models_seen": 1,
        "num_graphs_seen": 1,
        "num_piecewise_graphs_seen": 0,
        "num_piecewise_capturable_graphs_seen": 0,
        "num_backend_compilations": 0,
        "num_gpu_runner_capture_triggers": 0,
        "num_cudagraph_captured": 0,
        "num_inductor_compiles": 0,
        "num_eager_compiles": 0,
        "num_cache_entries_updated": 0,
        "num_compiled_artifacts_saved": 0,
        "num_compiled_artifacts_loaded": 0,
        "num_aot_compiles": 0,
        "num_aot_artifacts_saved": 0,
        "num_aot_artifacts_loaded": 1,
        "stock_torch_compile_count": 0,
    }
    for field, value in counter_values.items():
        monkeypatch.setattr(compilation_counter, field, value)

    listener = lambda **_kwargs: None
    worker = SimpleNamespace(
        _ling_triton_listener_state={
            "phase": "service",
            "hits": 25,
            "misses": 0,
            "preparation": False,
            "previous_listener": None,
            "listener": listener,
            "restored": False,
        },
        model_runner=SimpleNamespace(
            _ling_aux_validation_counts={
                "real": 1,
                "dummy": 1,
                "capture": 0,
                "replay": 0,
            },
            _ling_exact_static_prearm_state="armed",
        ),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(
                linear_backend="triton",
                moe_backend="triton",
                ir_op_priority=SimpleNamespace(
                    rms_norm=["vllm_c", "native"],
                    fused_add_rms_norm=["vllm_c", "native"],
                ),
            ),
            compilation_config=SimpleNamespace(
                mode=SimpleNamespace(name="VLLM_COMPILE"),
                cudagraph_mode=SimpleNamespace(name="NONE"),
                compile_sizes=[8192],
                compile_ranges_endpoints=[],
                cudagraph_copy_inputs=False,
                splitting_ops=list(PLATFORM_ATTENTION_OPS),
                _attention_ops=list(PLATFORM_ATTENTION_OPS),
            ),
            observability_config=SimpleNamespace(jit_monitor_mode="error"),
        ),
    )
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 12_345)
    monkeypatch.setattr(
        benchmark,
        "_ling_teacher_dynamo_counters",
        lambda: {"graph_breaks": 0, "recompiles": 0},
    )
    zero_snapshot = {
        "compilation_counter": {
            field: 0 for field in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
        },
        "dynamo_graph_breaks": 0,
        "dynamo_recompiles": 0,
    }
    monkeypatch.setattr(
        benchmark, "_LING_TEACHER_PROCESS_START_RUNTIME_SNAPSHOT", zero_snapshot
    )
    monkeypatch.setattr(
        benchmark,
        "_ling_teacher_nvml_device_evidence",
        lambda uuid: {
            "uuid": uuid,
            "total_memory_bytes": 16_384,
            "free_memory_bytes": 4_039,
            "used_memory_bytes": 12_345,
            "compute_process_pids": [benchmark.os.getpid()],
        },
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(
            uuid="GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a",
            total_memory=16_384,
        ),
    )
    initialization_publish_calls: list[int] = []
    monkeypatch.setattr(
        benchmark,
        "_ling_teacher_consume_artifact_attestations",
        lambda expected_count: (
            initialization_publish_calls.append(expected_count)
            or _worker_artifacts()
        ),
    )

    initialization = LingTeacherWorkerExtension.ling_teacher_arm_runtime_baseline(
        worker
    )
    assert worker.model_runner._ling_teacher_model_timing_armed is True
    assert worker.model_runner._ling_teacher_model_execute_events == []
    assert initialization_publish_calls == [4]
    assert worker._ling_teacher_initialization_publish_wall_seconds == pytest.approx(
        0.5
    )
    assert worker._ling_teacher_initialization_dtoh_wall_seconds == pytest.approx(
        0.1
    )
    assert initialization == {
        "compilation_counter": counter_values,
        "graph_breaks": 0,
        "recompiles": 0,
    }
    with pytest.raises(RuntimeError, match="already armed"):
        LingTeacherWorkerExtension.ling_teacher_arm_runtime_baseline(worker)
    worker.model_runner._ling_aux_validation_counts["real"] = 10
    evidence = LingTeacherWorkerExtension.ling_teacher_runtime_evidence(worker)

    assert evidence == {
        "compilation_counter": counter_values,
        "dynamo_counters": {"graph_breaks": 0, "recompiles": 0},
        "initialization_deltas": initialization,
        "service_deltas": _worker_counter_deltas(),
        "attention_ops": list(PLATFORM_ATTENTION_OPS),
        "compilation_mode": "VLLM_COMPILE",
        "compile_ranges_endpoints": [],
        "compile_sizes": [8192],
        "cudagraph_mode": "NONE",
        "cudagraph_copy_inputs": False,
        "device_uuid": "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a",
        "device": {
            "uuid": "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a",
            "total_memory_bytes": 16_384,
            "free_memory_bytes": 4_039,
            "used_memory_bytes": 12_345,
            "compute_process_pids": [benchmark.os.getpid()],
        },
        "jit_monitor_mode": "error",
        "splitting_ops": list(PLATFORM_ATTENTION_OPS),
        "listener": {
            "hits": 25,
            "misses": 0,
            "phase": "service",
            "preparation": False,
            "restored": False,
        },
        "providers": {
            "fp8_linear": "triton",
            "fp8_moe": "triton",
            "rms_norm": ["vllm_c", "native"],
            "fused_add_rms_norm": ["vllm_c", "native"],
            "attention_ops": list(PLATFORM_ATTENTION_OPS),
            "splitting_ops": list(PLATFORM_ATTENTION_OPS),
        },
        "peak_memory_bytes": 12_345,
        "prearm_state": "armed",
        "total_memory_bytes": 16_384,
        "validations": {"capture": 0, "dummy": 1, "real": 9, "replay": 0},
    }

    worker._ling_triton_listener_state["misses"] = 1
    with pytest.raises(RuntimeError, match="listener miss"):
        LingTeacherWorkerExtension.ling_teacher_runtime_evidence(worker)

    worker._ling_triton_listener_state["misses"] = 0
    monkeypatch.setattr(compilation_counter, "num_cudagraph_captured", True)
    with pytest.raises(RuntimeError, match="compilation counter"):
        LingTeacherWorkerExtension.ling_teacher_runtime_evidence(worker)

    monkeypatch.setattr(compilation_counter, "num_cudagraph_captured", 1)
    monkeypatch.setattr(compilation_counter, "num_gpu_runner_capture_triggers", 1)
    worker.vllm_config.compilation_config.cudagraph_mode.name = "PIECEWISE"
    worker.vllm_config.compilation_config.cudagraph_copy_inputs = True
    worker.vllm_config.compilation_config.splitting_ops = [
        "vllm::unified_mla_attention_with_output"
    ]
    worker.vllm_config.compilation_config._attention_ops = [
        "vllm::unified_mla_attention_with_output"
    ]
    worker.model_runner._ling_aux_validation_counts.update(capture=1, replay=9)
    worker._ling_teacher_runtime_baseline = benchmark._ling_teacher_runtime_snapshot()
    worker._ling_teacher_initialization_deltas = {
        "compilation_counter": {
            **counter_values,
            "num_cudagraph_captured": 1,
            "num_gpu_runner_capture_triggers": 1,
        },
        "graph_breaks": 0,
        "recompiles": 0,
    }
    worker._ling_teacher_validation_baseline = {
        "real": 1,
        "dummy": 1,
        "capture": 1,
        "replay": 0,
    }
    evidence = LingTeacherWorkerExtension.ling_teacher_runtime_evidence(worker)
    assert evidence["compilation_counter"]["num_cudagraph_captured"] == 1
    assert evidence["cudagraph_copy_inputs"] is True
    assert evidence["splitting_ops"] == [
        "vllm::unified_mla_attention_with_output"
    ]
    assert evidence["attention_ops"] == [
        "vllm::unified_mla_attention_with_output"
    ]
    assert evidence["validations"]["capture"] == 1
    assert evidence["validations"]["replay"] == 9

    monkeypatch.setattr(compilation_counter, "num_cudagraph_captured", 0)
    with pytest.raises(RuntimeError, match="PIECEWISE.*capture counter"):
        LingTeacherWorkerExtension.ling_teacher_runtime_evidence(worker)


def test_pinned_runtime_baseline_does_not_arm_legacy_artifact_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            _ling_aux_validation_counts={
                "real": 1,
                "dummy": 2,
                "capture": 0,
                "replay": 0,
            }
        )
    )
    start = {
        "compilation_counter": {
            field: 0 for field in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
        },
        "dynamo_graph_breaks": 0,
        "dynamo_recompiles": 0,
    }
    current = {
        "compilation_counter": {
            **start["compilation_counter"],
            "num_aot_artifacts_loaded": 1,
        },
        "dynamo_graph_breaks": 3,
        "dynamo_recompiles": 0,
    }
    monkeypatch.setattr(benchmark, "_ling_teacher_pinned_connector", lambda: object())
    monkeypatch.setattr(
        benchmark, "_LING_TEACHER_PROCESS_START_RUNTIME_SNAPSHOT", start
    )
    monkeypatch.setattr(benchmark, "_ling_teacher_runtime_snapshot", lambda: current)

    initialization = (
        LingTeacherWorkerExtension.ling_teacher_arm_pinned_runtime_baseline(worker)
    )
    assert initialization["graph_breaks"] == 3
    assert initialization["recompiles"] == 0
    assert initialization["compilation_counter"]["num_aot_artifacts_loaded"] == 1
    assert worker._ling_teacher_runtime_baseline == current
    assert worker._ling_teacher_validation_baseline == {
        "real": 1,
        "dummy": 2,
        "capture": 0,
        "replay": 0,
    }
    assert not hasattr(worker.model_runner, "_ling_teacher_model_timing_armed")
    assert not hasattr(worker.model_runner, "_ling_teacher_model_execute_events")
    assert not hasattr(worker, "_ling_teacher_initialization_publish_wall_seconds")
    with pytest.raises(RuntimeError, match="already armed"):
        LingTeacherWorkerExtension.ling_teacher_arm_pinned_runtime_baseline(worker)


def _synchronizations() -> tuple[str, ...]:
    phases: list[str] = []
    for index in range(LING_TEACHER_WARMUPS):
        phases.extend((f"warmup-{index}-before", f"warmup-{index}-after"))
    for index in range(LING_TEACHER_SAMPLE_COUNT):
        phases.extend((f"sample-{index}-before", f"sample-{index}-after"))
    return tuple(phases)


def _evidence(mode=COMPILE_ONLY) -> TeacherPrefillEvidence:
    if mode == EAGER_BASELINE:
        return TeacherPrefillEvidence(
            resolved=ResolvedTeacherExecutionMode("eager", "NONE"),
            specializations=0,
            graph_breaks=0,
            recompiles=0,
            cudagraph_captures=0,
            cudagraph_replays=0,
            eager_fallbacks=0,
            real_validations=9,
            dummy_validations=1,
            capture_validations=0,
            replay_validations=0,
            cuda_synchronizations=_synchronizations(),
            engine_pid=20_001,
        )
    return TeacherPrefillEvidence(
        resolved=ResolvedTeacherExecutionMode(
            "compile", "NONE" if mode == COMPILE_ONLY else "PIECEWISE"
        ),
        specializations=1,
        graph_breaks=0,
        recompiles=0,
        cudagraph_captures=0 if mode == COMPILE_ONLY else 1,
        cudagraph_replays=0 if mode == COMPILE_ONLY else 9,
        eager_fallbacks=0,
        real_validations=0 if mode == PIECEWISE else 9,
        dummy_validations=1,
        capture_validations=0 if mode == COMPILE_ONLY else 1,
        replay_validations=9 if mode == PIECEWISE else 0,
        cuda_synchronizations=_synchronizations(),
        engine_pid=20_002 if mode == COMPILE_ONLY else 20_003,
    )


def _receipt(
    mode=COMPILE_ONLY,
    *,
    samples: tuple[float, ...] = (2.0,) * 7,
    digests: tuple[str, ...] = (HEX_A,) * 13,
) -> TeacherPrefillReceipt:
    engine_pid = (
        20_001
        if mode == EAGER_BASELINE
        else 20_002 if mode == COMPILE_ONLY else 20_003
    )
    execution_samples = tuple(
        TeacherPrefillSample(
            phase="warmup" if index < 2 else "sample",
            index=index if index < 2 else index - 2,
            host_wall_seconds=(2.0 if index < 2 else samples[index - 2]),
            cuda_event_seconds=(1.99 if index < 2 else samples[index - 2] - 0.01),
            model_execute_cuda_seconds=1.25,
            artifact_dtoh_wall_seconds=(0.01, 0.01, 0.01, 0.01),
            artifact_content_digest_wall_seconds=(0.02, 0.02, 0.02, 0.02),
            artifact_publish_wall_seconds_by_artifact=(0.05, 0.05, 0.05, 0.05),
            artifact_publish_wall_seconds=0.20,
            scheduler_sleep_wall_seconds=0.01,
            enqueue_wall_seconds=0.01,
            wake_wall_seconds=0.01,
            engine_wait_wall_seconds=(
                (2.0 if index < 2 else samples[index - 2]) - 0.26
            ),
            artifact_identity_wall_seconds=0.01,
            artifact_load_wall_seconds=0.10,
            artifact_validate_wall_seconds=0.05,
            artifact_contract_wall_seconds=0.02,
            artifact_finite_scan_wall_seconds=0.02,
            artifact_cleanup_wall_seconds=0.01,
            storage_validation_wall_seconds=0.01,
            target_contract_wall_seconds=0.02,
            target_finite_scan_wall_seconds=0.10,
            target_digest_wall_seconds=0.20,
            post_collect_evidence_wall_seconds=0.33,
            post_collect_evidence_unattributed_wall_seconds=0.01,
            unattributed_wall_seconds=0.05,
            device_uuid=DEVICE_UUID,
            engine_pid=engine_pid,
            sm_clock_mhz_before=2_400,
            sm_clock_mhz_after=2_385,
            power_watts_before=120.0,
            power_watts_after=210.0,
            temperature_c_before=60,
            temperature_c_after=64,
            validation_delta=(
                (0, 0, 0, 1) if mode == PIECEWISE else (1, 0, 0, 0)
            ),
            compilation_counter_delta=tuple(
                (field, 0) for field in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
            ),
            dynamo_graph_break_delta=0,
            dynamo_recompile_delta=0,
        )
        for index in range(9)
    )
    compilation_counter = {
        field: 0 for field in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
    }
    compilation_counter["num_models_seen"] = 0 if mode == EAGER_BASELINE else 1
    compilation_counter["num_graphs_seen"] = 0 if mode == EAGER_BASELINE else 1
    compilation_counter["num_cudagraph_captured"] = 1 if mode == PIECEWISE else 0
    compilation_counter["num_gpu_runner_capture_triggers"] = (
        1 if mode == PIECEWISE else 0
    )
    return issue_teacher_prefill_receipt(
        device_uuid=DEVICE_UUID,
        mode=mode,
        execution_samples=execution_samples,
        target_digests=digests,
        peak_memory_bytes=GPU_PEAK_BYTES,
        total_memory_bytes=GPU_TOTAL_BYTES,
        physical_tokens=LING_TEACHER_PHYSICAL_TOKENS,
        payload_bytes=LING_TEACHER_PAYLOAD_BYTES,
        workload_digest=HEX_B,
        provenance_digest=HEX_A,
        engine_kwargs_digest=HEX_B,
        worker_runtime_evidence={
            "compilation_counter": compilation_counter,
            "dynamo_counters": {"graph_breaks": 0, "recompiles": 0},
            "initialization_deltas": _worker_counter_deltas(
                compilation_counter=compilation_counter
            ),
            "service_deltas": _worker_counter_deltas(),
            "providers": {
                "fp8_linear": "triton",
                "fp8_moe": "triton",
                "rms_norm": ["vllm_c", "native"],
                "fused_add_rms_norm": ["vllm_c", "native"],
                "attention_ops": ["vllm::unified_mla_attention_with_output"]
                if mode == PIECEWISE
                else list(PLATFORM_ATTENTION_OPS),
                "splitting_ops": []
                if mode == EAGER_BASELINE
                else ["vllm::unified_mla_attention_with_output"]
                if mode == PIECEWISE
                else list(PLATFORM_ATTENTION_OPS),
            },
            "validations": {
                "dummy": 1,
                "real": 0 if mode == PIECEWISE else 9,
                "capture": 1 if mode == PIECEWISE else 0,
                "replay": 9 if mode == PIECEWISE else 0,
            },
            "device": {
                "uuid": DEVICE_UUID,
                "total_memory_bytes": GPU_TOTAL_BYTES,
                "free_memory_bytes": 2 * (1 << 30),
                "used_memory_bytes": 14 * (1 << 30),
                "compute_process_pids": [engine_pid],
            },
        },
    )


def _targets(*, alias: bool = False, nonfinite: bool = False) -> tuple[TeacherTargets, ...]:
    lengths = (4, 2, 1, 1)
    result: list[TeacherTargets] = []
    for request_index, length in enumerate(lengths):
        slots = [
            torch.full(
                (length, 4),
                request_index * 20 + slot,
                dtype=torch.bfloat16,
            )
            for slot in range(13)
        ]
        if alias:
            slots[1] = slots[0]
        if nonfinite:
            slots[2][0, 0] = float("nan")
        result.append(
            TeacherTargets(
                router_inputs=tuple(slots[:12]),
                final_output=slots[12],
                token_ids=torch.arange(length, dtype=torch.int64),
            )
        )
    return tuple(result)


def test_versioned_prefill_workload_is_exactly_one_physical_8192_token_call() -> None:
    cfg = load_config(CONFIG_PATH)

    workload = build_teacher_prefill_workload(cfg)

    assert tuple(len(sequence) for sequence in workload) == (4096, 2048, 1024, 1024)
    assert sum(map(len, workload)) == LING_TEACHER_PHYSICAL_TOKENS == 8_192
    assert LING_TEACHER_PAYLOAD_BYTES == 327_155_712
    assert workload == build_teacher_prefill_workload(cfg)
    assert len(set(workload)) == 4
    assert all(
        type(token_id) is int and 0 <= token_id < cfg.teacher.vocab_size
        for sequence in workload
        for token_id in sequence
    )


def test_piecewise_teacher_rejects_full_or_eager_resolution() -> None:
    with pytest.raises(RuntimeError, match="PIECEWISE"):
        validate_teacher_mode(requested=PIECEWISE, resolved=FULL)
    with pytest.raises(RuntimeError, match="PIECEWISE"):
        validate_teacher_mode(
            requested=PIECEWISE,
            resolved=ResolvedTeacherExecutionMode("eager", "NONE"),
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda receipt: replace(receipt, device_uuid=""), "GPU UUID"),
        (
            lambda receipt: replace(
                receipt,
                evidence=replace(receipt.evidence, cuda_synchronizations=()),
            ),
            "synchronization",
        ),
        (
            lambda receipt: replace(
                receipt,
                evidence=replace(receipt.evidence, specializations=2),
            ),
            "one static specialization",
        ),
        (
            lambda receipt: replace(
                receipt,
                evidence=replace(receipt.evidence, graph_breaks=1),
            ),
            "graph break",
        ),
        (
            lambda receipt: replace(
                receipt,
                evidence=replace(receipt.evidence, recompiles=1),
            ),
            "recompile",
        ),
        (
            lambda receipt: replace(
                receipt,
                evidence=replace(receipt.evidence, eager_fallbacks=1),
            ),
            "eager fallback",
        ),
        (
            lambda receipt: replace(
                receipt,
                peak_memory_bytes=receipt.total_memory_bytes - (1 << 30) + 1,
            ),
            "1 GiB",
        ),
    ),
)
def test_compile_receipt_rejects_missing_or_dynamic_runtime_evidence(
    mutation, message: str
) -> None:
    with pytest.raises(RuntimeError, match=message):
        validate_teacher_receipt(mutation(_receipt()))


def test_piecewise_receipt_requires_capture_replay_and_runner_validation() -> None:
    receipt = _receipt(PIECEWISE)
    validate_teacher_receipt(receipt)

    for field in ("cudagraph_captures", "cudagraph_replays", "capture_validations"):
        with pytest.raises(RuntimeError, match="PIECEWISE"):
            validate_teacher_receipt(
                replace(receipt, evidence=replace(receipt.evidence, **{field: 0}))
            )


def test_target_digest_rejects_nonfinite_or_cross_slot_alias() -> None:
    with pytest.raises(FloatingPointError, match="non-finite"):
        teacher_target_digests(_targets(nonfinite=True))
    with pytest.raises(RuntimeError, match="aliases"):
        teacher_target_digests(_targets(alias=True))


def test_target_evidence_binds_request_geometry_and_tensor_derived_payload() -> None:
    targets = _targets()

    evidence = teacher_target_evidence(targets)

    assert evidence.request_lengths == (4, 2, 1, 1)
    assert evidence.hidden_size == 4
    assert evidence.tap_count == 13
    assert evidence.dtype == "torch.bfloat16"
    assert evidence.payload_bytes == 8 * 13 * 4 * 2
    assert evidence.target_digests == teacher_target_digests(targets)

    drifted = list(targets)
    drifted[2] = replace(
        drifted[2],
        router_inputs=tuple(torch.zeros(3, 4, dtype=torch.bfloat16) for _ in range(12)),
        final_output=torch.zeros(3, 4, dtype=torch.bfloat16),
        token_ids=torch.arange(3, dtype=torch.int64),
    )
    with pytest.raises(RuntimeError, match="request lengths"):
        teacher_target_evidence(
            tuple(drifted), expected_request_lengths=(4, 2, 1, 1)
        )


def test_target_evidence_signs_contract_finite_and_digest_subphases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import benchmark_ling_teacher_prefill as benchmark

    ticks = iter(value / 100 for value in range(10_000))
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: next(ticks))
    observed = []

    teacher_target_evidence(_targets(), timing_observer=observed.append)

    assert len(observed) == 1
    timing = observed[0]
    assert timing.contract_wall_seconds > 0
    assert timing.finite_scan_wall_seconds > 0
    assert timing.digest_wall_seconds > 0


def test_target_evidence_scans_each_target_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import benchmark_ling_teacher_prefill as benchmark

    finite_calls = 0
    digest_calls = 0
    original_isfinite = benchmark.torch.isfinite
    original_digest = benchmark._tensor_digest

    def counted_isfinite(tensor):
        nonlocal finite_calls
        finite_calls += 1
        return original_isfinite(tensor)

    def counted_digest(hasher, tensor):
        nonlocal digest_calls
        digest_calls += 1
        return original_digest(hasher, tensor)

    monkeypatch.setattr(benchmark.torch, "isfinite", counted_isfinite)
    monkeypatch.setattr(benchmark, "_tensor_digest", counted_digest)

    teacher_target_evidence(_targets())

    assert finite_calls == 4 * 13
    assert digest_calls == 4 * 13


def test_target_evidence_reuses_bound_finite_attestations_without_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_teacher as teacher_runtime
    import benchmark_ling_teacher_prefill as benchmark

    targets = []
    attestations = []
    for index, length in enumerate((4, 2, 1, 1)):
        hidden = torch.arange(length * 13 * 4, dtype=torch.float32).reshape(
            length, 13, 4
        ).to(torch.bfloat16)
        token_ids = torch.arange(length, dtype=torch.int64)
        payload = {"hidden_states": hidden, "token_ids": token_ids}
        path = teacher_runtime.LING_STORAGE_PATH / f"request-{index}.safetensors"
        raw_tensors = {}
        for name, tensor in payload.items():
            view = memoryview(tensor.view(torch.uint8).reshape(-1).numpy())
            raw_tensors[name] = {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "stride": list(tensor.stride()),
                "storage_offset": tensor.storage_offset(),
                "nbytes": len(view),
                "sha256": hashlib.sha256(view).hexdigest(),
            }
        content = teacher_runtime._issue_teacher_artifact_content_attestation(
            path=path,
            raw={
                "filename": str(path),
                "dtoh_wall_seconds": 0.01,
                "content_digest_wall_seconds": 0.015,
                "publish_wall_seconds": 0.02,
                "tensors": raw_tensors,
            },
            gpu_validation_delta=(1, 0, 0, 0),
        )
        observed = []
        targets.append(
            teacher_runtime.validate_teacher_artifact(
                payload,
                expected_token_ids=tuple(token_ids.tolist()),
                hidden_size=4,
                path=path,
                content_attestation=content,
                target_finite_attestation_observer=observed.append,
            )
        )
        attestations.append(observed[0])
    finite_calls = 0
    original_isfinite = benchmark.torch.isfinite

    def counted_isfinite(tensor):
        nonlocal finite_calls
        finite_calls += 1
        return original_isfinite(tensor)

    monkeypatch.setattr(benchmark.torch, "isfinite", counted_isfinite)
    timings = []

    teacher_target_evidence(
        tuple(targets),
        finite_attestations=tuple(attestations),
        timing_observer=timings.append,
    )

    assert finite_calls == 0
    assert timings[0].finite_scan_wall_seconds == 0
    assert timings[0].finite_attestation_wall_seconds > 0


def test_target_evidence_rejects_stale_or_reordered_finite_attestations() -> None:
    import ling_teacher as teacher_runtime

    payload = {
        "hidden_states": torch.ones((4, 13, 4), dtype=torch.bfloat16),
        "token_ids": torch.arange(4, dtype=torch.int64),
    }
    path = teacher_runtime.LING_STORAGE_PATH / "request-0.safetensors"
    raw_tensors = {}
    for name, tensor in payload.items():
        view = memoryview(tensor.view(torch.uint8).reshape(-1).numpy())
        raw_tensors[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "stride": list(tensor.stride()),
            "storage_offset": 0,
            "nbytes": len(view),
            "sha256": hashlib.sha256(view).hexdigest(),
        }
    content = teacher_runtime._issue_teacher_artifact_content_attestation(
        path=path,
        raw={
            "filename": str(path),
            "dtoh_wall_seconds": 0.01,
            "content_digest_wall_seconds": 0.015,
            "publish_wall_seconds": 0.02,
            "tensors": raw_tensors,
        },
        gpu_validation_delta=(1, 0, 0, 0),
    )
    observed = []
    target = teacher_runtime.validate_teacher_artifact(
        payload,
        expected_token_ids=(0, 1, 2, 3),
        hidden_size=4,
        path=path,
        content_attestation=content,
        target_finite_attestation_observer=observed.append,
    )
    targets = (target, target, target, target)
    with pytest.raises(RuntimeError, match="finite attestation count"):
        teacher_target_evidence(targets, finite_attestations=(observed[0],))
    target.router_inputs[0].add_(1)
    with pytest.raises(RuntimeError, match="finite attestation"):
        teacher_target_evidence(
            targets, finite_attestations=(observed[0],) * 4
        )


def test_tensor_digest_uses_zero_copy_buffer_view() -> None:
    import inspect
    import benchmark_ling_teacher_prefill as benchmark

    source = inspect.getsource(benchmark._tensor_digest)

    assert ".tobytes(" not in source
    assert "memoryview(" in source


def test_zero_copy_tensor_digest_preserves_established_bytes() -> None:
    import hashlib
    import benchmark_ling_teacher_prefill as benchmark

    tensor = torch.tensor(
        [[1.0, -2.0], [3.5, 0.0]], dtype=torch.bfloat16
    )
    expected = hashlib.sha256()
    contiguous = tensor.detach().cpu().contiguous()
    expected.update(str(tuple(contiguous.shape)).encode("ascii"))
    expected.update(str(contiguous.dtype).encode("ascii"))
    expected.update(contiguous.view(torch.uint8).numpy().tobytes())
    actual = hashlib.sha256()

    benchmark._tensor_digest(actual, tensor)

    assert actual.hexdigest() == expected.hexdigest()


def test_receipt_derives_runtime_deltas_and_providers_from_worker_evidence() -> None:
    samples = tuple(
        TeacherPrefillSample(
            phase="warmup" if index < 2 else "sample",
            index=index if index < 2 else index - 2,
            host_wall_seconds=0.5 + index / 100,
            cuda_event_seconds=0.49 + index / 100,
            model_execute_cuda_seconds=0.25,
            artifact_dtoh_wall_seconds=(0.01, 0.01, 0.01, 0.01),
            artifact_content_digest_wall_seconds=(0.02, 0.02, 0.02, 0.02),
            artifact_publish_wall_seconds_by_artifact=(0.025, 0.025, 0.025, 0.025),
            artifact_publish_wall_seconds=0.10,
            scheduler_sleep_wall_seconds=0.005,
            enqueue_wall_seconds=0.005,
            wake_wall_seconds=0.005,
            engine_wait_wall_seconds=0.37 + index / 100,
            artifact_identity_wall_seconds=0.005,
            artifact_load_wall_seconds=0.05,
            artifact_validate_wall_seconds=0.02,
            artifact_contract_wall_seconds=0.008,
            artifact_finite_scan_wall_seconds=0.008,
            artifact_cleanup_wall_seconds=0.01,
            storage_validation_wall_seconds=0.005,
            target_contract_wall_seconds=0.01,
            target_finite_scan_wall_seconds=0.02,
            target_digest_wall_seconds=0.09,
            post_collect_evidence_wall_seconds=0.125,
            post_collect_evidence_unattributed_wall_seconds=0.005,
            unattributed_wall_seconds=0.025,
            device_uuid=DEVICE_UUID,
            engine_pid=20_002,
            sm_clock_mhz_before=2_400,
            sm_clock_mhz_after=2_385,
            power_watts_before=120.0,
            power_watts_after=210.0,
            temperature_c_before=60,
            temperature_c_after=64,
            validation_delta=(1, 0, 0, 0),
            compilation_counter_delta=tuple(
                (field, 0) for field in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
            ),
            dynamo_graph_break_delta=0,
            dynamo_recompile_delta=0,
        )
        for index in range(9)
    )
    counter = {
        field: 0 for field in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
    }
    counter["num_models_seen"] = 1
    counter["num_graphs_seen"] = 1
    worker_runtime = {
        "compilation_counter": counter,
        "dynamo_counters": {"graph_breaks": 0, "recompiles": 0},
        "initialization_deltas": _worker_counter_deltas(
            compilation_counter=counter
        ),
        "service_deltas": _worker_counter_deltas(),
        "providers": {
            "fp8_linear": "triton",
            "fp8_moe": "triton",
            "rms_norm": ["vllm_c", "native"],
            "fused_add_rms_norm": ["vllm_c", "native"],
        "attention_ops": list(PLATFORM_ATTENTION_OPS),
        "splitting_ops": list(PLATFORM_ATTENTION_OPS),
        },
        "validations": {"dummy": 1, "real": 9, "capture": 0, "replay": 0},
        "device": {
            "uuid": DEVICE_UUID,
            "total_memory_bytes": GPU_TOTAL_BYTES,
            "free_memory_bytes": 2 * (1 << 30),
            "used_memory_bytes": 14 * (1 << 30),
            "compute_process_pids": [20_002],
        },
    }
    device = TeacherDeviceEvidence(
        uuid=DEVICE_UUID,
        total_memory_bytes=GPU_TOTAL_BYTES,
        free_memory_bytes=2 * (1 << 30),
        used_memory_bytes=14 * (1 << 30),
        compute_process_pids=(20_002,),
    )

    receipt = issue_teacher_prefill_receipt(
        device_uuid=DEVICE_UUID,
        mode=COMPILE_ONLY,
        execution_samples=samples,
        target_digests=(HEX_A,) * 13,
        peak_memory_bytes=GPU_PEAK_BYTES,
        total_memory_bytes=GPU_TOTAL_BYTES,
        physical_tokens=LING_TEACHER_PHYSICAL_TOKENS,
        payload_bytes=LING_TEACHER_PAYLOAD_BYTES,
        workload_digest=HEX_A,
        provenance_digest=HEX_A,
        engine_kwargs_digest=HEX_A,
        worker_runtime_evidence=worker_runtime,
    )

    assert receipt.samples_seconds == tuple(sample.host_wall_seconds for sample in samples[2:])
    assert receipt.evidence.runtime_deltas == TeacherRuntimeDeltas(
        specializations=1,
        graph_breaks=0,
        recompiles=0,
        eager_fallbacks=0,
        cudagraph_captures=0,
        cudagraph_replays=0,
    )
    assert receipt.evidence.device == device
    assert receipt.evidence.providers == TeacherProviderEvidence(
        fp8_linear="triton",
        fp8_moe="triton",
        rms_norm=("vllm_c", "native"),
        fused_add_rms_norm=("vllm_c", "native"),
        attention_ops=PLATFORM_ATTENTION_OPS,
        splitting_ops=PLATFORM_ATTENTION_OPS,
    )
    with pytest.raises(RuntimeError, match="graph break"):
        replace(receipt, evidence=replace(receipt.evidence, graph_breaks=1))

    drifted_delta = tuple(
        (name, 1 if name == "num_graphs_seen" else value)
        for name, value in samples[0].compilation_counter_delta
    )
    with pytest.raises(
        RuntimeError,
        match=r"warmup-0.*graph_breaks=0.*recompiles=0.*num_graphs_seen=1",
    ):
        issue_teacher_prefill_receipt(
            device_uuid=DEVICE_UUID,
            mode=COMPILE_ONLY,
            execution_samples=(
                replace(samples[0], compilation_counter_delta=drifted_delta),
                *samples[1:],
            ),
            target_digests=(HEX_A,) * 13,
            peak_memory_bytes=GPU_PEAK_BYTES,
            total_memory_bytes=GPU_TOTAL_BYTES,
            physical_tokens=LING_TEACHER_PHYSICAL_TOKENS,
            payload_bytes=LING_TEACHER_PAYLOAD_BYTES,
            workload_digest=HEX_A,
            provenance_digest=HEX_A,
            engine_kwargs_digest=HEX_A,
            worker_runtime_evidence=worker_runtime,
        )


def test_eager_receipt_distinguishes_dispatch_registry_from_empty_splitting_ops() -> None:
    receipt = _receipt(EAGER_BASELINE)
    samples = tuple(receipt.execution_samples)
    counter = {
        field: 0 for field in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
    }
    worker_runtime = {
        "compilation_counter": counter,
        "dynamo_counters": {"graph_breaks": 0, "recompiles": 0},
        "initialization_deltas": _worker_counter_deltas(),
        "service_deltas": _worker_counter_deltas(),
        "providers": {
            "fp8_linear": "triton",
            "fp8_moe": "triton",
            "rms_norm": ["vllm_c", "native"],
            "fused_add_rms_norm": ["vllm_c", "native"],
            "attention_ops": list(PLATFORM_ATTENTION_OPS),
            "splitting_ops": [],
        },
        "validations": {"dummy": 1, "real": 9, "capture": 0, "replay": 0},
        "device": {
            "uuid": DEVICE_UUID,
            "total_memory_bytes": GPU_TOTAL_BYTES,
            "free_memory_bytes": 2 * (1 << 30),
            "used_memory_bytes": 14 * (1 << 30),
            "compute_process_pids": [samples[0].engine_pid],
        },
    }

    issued = issue_teacher_prefill_receipt(
        device_uuid=DEVICE_UUID,
        mode=EAGER_BASELINE,
        execution_samples=samples,
        target_digests=receipt.target_digests,
        peak_memory_bytes=receipt.peak_memory_bytes,
        total_memory_bytes=receipt.total_memory_bytes,
        physical_tokens=receipt.physical_tokens,
        payload_bytes=receipt.payload_bytes,
        workload_digest=receipt.workload_digest,
        provenance_digest=receipt.provenance_digest,
        engine_kwargs_digest=receipt.engine_kwargs_digest,
        worker_runtime_evidence=worker_runtime,
    )

    assert issued.evidence.providers.attention_ops == PLATFORM_ATTENTION_OPS
    assert issued.evidence.providers.splitting_ops == ()


def test_eager_settler_signs_initialization_graph_breaks_but_service_is_static(
    tmp_path: Path,
) -> None:
    baseline = _receipt(EAGER_BASELINE)
    samples = tuple(baseline.execution_samples)
    counters = {
        field: 0 for field in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
    }
    initialization = _worker_counter_deltas(graph_breaks=3)
    worker_runtime = {
        "compilation_counter": counters,
        "dynamo_counters": {"graph_breaks": 3, "recompiles": 0},
        "initialization_deltas": initialization,
        "service_deltas": _worker_counter_deltas(),
        "providers": {
            "fp8_linear": "triton",
            "fp8_moe": "triton",
            "rms_norm": ["vllm_c", "native"],
            "fused_add_rms_norm": ["vllm_c", "native"],
            "attention_ops": list(PLATFORM_ATTENTION_OPS),
            "splitting_ops": [],
        },
        "validations": {"dummy": 1, "real": 9, "capture": 0, "replay": 0},
        "device": {
            "uuid": DEVICE_UUID,
            "total_memory_bytes": GPU_TOTAL_BYTES,
            "free_memory_bytes": 2 * (1 << 30),
            "used_memory_bytes": 14 * (1 << 30),
            "compute_process_pids": [samples[0].engine_pid],
        },
    }

    receipt = issue_teacher_prefill_receipt(
        device_uuid=DEVICE_UUID,
        mode=EAGER_BASELINE,
        execution_samples=samples,
        target_digests=baseline.target_digests,
        peak_memory_bytes=baseline.peak_memory_bytes,
        total_memory_bytes=baseline.total_memory_bytes,
        physical_tokens=baseline.physical_tokens,
        payload_bytes=baseline.payload_bytes,
        workload_digest=baseline.workload_digest,
        provenance_digest=baseline.provenance_digest,
        engine_kwargs_digest=baseline.engine_kwargs_digest,
        worker_runtime_evidence=worker_runtime,
    )

    assert receipt.evidence.initialization_deltas.graph_breaks == 3
    assert receipt.evidence.service_deltas.graph_breaks == 0
    assert receipt.evidence.graph_breaks == 0
    path = publish_teacher_prefill_receipt(receipt, tmp_path)
    assert load_teacher_prefill_receipt(path) == receipt

    worker_runtime["providers"]["splitting_ops"] = [
        "vllm::unified_mla_attention_with_output"
    ]
    with pytest.raises(RuntimeError, match="EAGER.*splitting-op identity"):
        issue_teacher_prefill_receipt(
            device_uuid=DEVICE_UUID,
            mode=EAGER_BASELINE,
            execution_samples=samples,
            target_digests=receipt.target_digests,
            peak_memory_bytes=receipt.peak_memory_bytes,
            total_memory_bytes=receipt.total_memory_bytes,
            physical_tokens=receipt.physical_tokens,
            payload_bytes=receipt.payload_bytes,
            workload_digest=receipt.workload_digest,
            provenance_digest=receipt.provenance_digest,
            engine_kwargs_digest=receipt.engine_kwargs_digest,
            worker_runtime_evidence=worker_runtime,
        )


def test_candidate_requires_bitwise_equal_per_tap_digests() -> None:
    eager = _receipt(EAGER_BASELINE)
    candidate = _receipt(COMPILE_ONLY)
    validate_teacher_candidate(eager, candidate)

    drifted = replace(candidate, target_digests=(HEX_B, *candidate.target_digests[1:]))
    with pytest.raises(RuntimeError, match="target digest drift"):
        validate_teacher_candidate(eager, drifted)


def test_production_selection_requires_compile_only_before_faster_piecewise() -> None:
    eager = _receipt(EAGER_BASELINE, samples=(3.0,) * 7)
    compile_only = _receipt(COMPILE_ONLY, samples=(2.0,) * 7)
    piecewise = _receipt(PIECEWISE, samples=(1.8,) * 7)

    assert (
        select_teacher_production_mode(eager, compile_only, piecewise) == PIECEWISE
    )
    with pytest.raises(RuntimeError, match="COMPILE_ONLY"):
        select_teacher_production_mode(eager, None, piecewise)


@pytest.mark.parametrize(
    "piecewise_samples",
    (
        (1.91,) * 7,
        (1.8, 1.8, 1.8, 1.8, 1.8, 2.2, 2.2),
    ),
)
def test_piecewise_performance_threshold_failure_is_fatal(
    piecewise_samples: tuple[float, ...],
) -> None:
    eager = _receipt(EAGER_BASELINE, samples=(3.0,) * 7)
    compile_only = _receipt(COMPILE_ONLY, samples=(2.0,) * 7)
    piecewise = _receipt(PIECEWISE, samples=piecewise_samples)

    with pytest.raises(RuntimeError, match=f"{DEVICE_UUID}.*PIECEWISE"):
        select_teacher_production_mode(eager, compile_only, piecewise)


def test_receipts_publish_as_mode_separated_immutable_digest_bound_files(
    tmp_path: Path,
) -> None:
    paths = [
        publish_teacher_prefill_receipt(_receipt(mode), tmp_path)
        for mode in (EAGER_BASELINE, COMPILE_ONLY, PIECEWISE)
    ]

    assert len(set(paths)) == 3
    assert {path.parent.name for path in paths} == {
        "eager-none",
        "compile-none",
        "compile-piecewise",
    }
    assert all(path.is_file() for path in paths)
    for mode, path in zip((EAGER_BASELINE, COMPILE_ONLY, PIECEWISE), paths):
        assert load_teacher_prefill_receipt(path) == _receipt(mode)
    with pytest.raises(RuntimeError, match="immutable"):
        publish_teacher_prefill_receipt(_receipt(COMPILE_ONLY), tmp_path)
