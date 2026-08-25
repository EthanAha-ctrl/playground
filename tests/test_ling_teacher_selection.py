from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

import benchmark_ling_teacher_prefill as benchmark
import ling_teacher_selection as selection_module
import ling_teacher_static_gate as gate
from benchmark_ling_teacher_prefill import (
    LING_TEACHER_PAYLOAD_BYTES,
    LING_TEACHER_PHYSICAL_TOKENS,
    TeacherDeviceEvidence,
    TeacherPrefillSample,
    issue_teacher_prefill_receipt,
    publish_teacher_prefill_receipt,
)
from ling_teacher import COMPILE_ONLY, EAGER_BASELINE, PIECEWISE
from ling_teacher_selection import (
    build_compile_only_selection,
    load_teacher_production_selection,
    publish_teacher_production_selection,
    require_selected_teacher_mode,
)


UUID = "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a"
PROVENANCE = "a" * 64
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


def _compile_artifact_evidence() -> dict[str, object]:
    return {
        "candidate_label": "a",
        "identity_sha256": "d" * 64,
        "manifest_sha256": "e" * 64,
        "manifest_entries": 1_749,
        "aot_models": 1,
        "graphs": 1,
        "model_sha256": "f" * 64,
        "graph_sha256": "0" * 64,
        "node_counts": {
            "torch.ops.vllm.bailing_v3_kda_attention(": 18,
            "torch.ops.vllm.bailing_v3_beta_sigmoid_v1(": 18,
            "torch.ops.vllm.bailing_v3_gated_rms_norm_v1(": 18,
            "torch.ops.vllm.bailing_v3_router_gemm_v1(": 23,
            "torch.ops.vllm.moe_forward_shared(": 23,
            "torch.ops.vllm.unified_mla_attention_with_output(": 6,
        },
    }


def _worker_counter_deltas(
    compilation_counter: dict[str, int] | None = None,
) -> dict[str, object]:
    return {
        "compilation_counter": dict(compilation_counter)
        if compilation_counter is not None
        else {
            name: 0 for name in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
        },
        "graph_breaks": 0,
        "recompiles": 0,
    }


def _receipt(mode, seconds: float):
    pid = 101 if mode == EAGER_BASELINE else 102 if mode == COMPILE_ONLY else 103
    samples = tuple(
        TeacherPrefillSample(
            phase="warmup" if index < 2 else "sample",
            index=index if index < 2 else index - 2,
            host_wall_seconds=seconds,
            cuda_event_seconds=seconds - 0.01,
            model_execute_cuda_seconds=seconds - 0.20,
            artifact_dtoh_wall_seconds=(0.01, 0.01, 0.01, 0.01),
            artifact_content_digest_wall_seconds=(0.02, 0.02, 0.02, 0.02),
            artifact_publish_wall_seconds_by_artifact=(0.025, 0.025, 0.025, 0.025),
            artifact_publish_wall_seconds=0.10,
            scheduler_sleep_wall_seconds=0.005,
            enqueue_wall_seconds=0.005,
            wake_wall_seconds=0.005,
            engine_wait_wall_seconds=seconds - 0.13,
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
            device_uuid=UUID,
            engine_pid=pid,
            sm_clock_mhz_before=2400,
            sm_clock_mhz_after=2385,
            power_watts_before=120.0,
            power_watts_after=210.0,
            temperature_c_before=60,
            temperature_c_after=64,
            validation_delta=(0, 0, 0, 1) if mode == PIECEWISE else (1, 0, 0, 0),
            compilation_counter_delta=tuple(
                (name, 0) for name in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
            ),
            dynamo_graph_break_delta=0,
            dynamo_recompile_delta=0,
        )
        for index in range(9)
    )
    counters = {
        name: 0 for name in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
    }
    counters["num_models_seen"] = 0 if mode == EAGER_BASELINE else 1
    counters["num_graphs_seen"] = 0 if mode == EAGER_BASELINE else 1
    counters["num_cudagraph_captured"] = 1 if mode == PIECEWISE else 0
    counters["num_gpu_runner_capture_triggers"] = 1 if mode == PIECEWISE else 0
    return issue_teacher_prefill_receipt(
        device_uuid=UUID,
        mode=mode,
        execution_samples=samples,
        target_digests=tuple(f"{index + 1:064x}" for index in range(13)),
        peak_memory_bytes=14 * (1 << 30),
        total_memory_bytes=16 * (1 << 30),
        physical_tokens=LING_TEACHER_PHYSICAL_TOKENS,
        payload_bytes=LING_TEACHER_PAYLOAD_BYTES,
        workload_digest="b" * 64,
        provenance_digest=PROVENANCE,
        engine_kwargs_digest="c" * 64,
        worker_runtime_evidence={
            "compilation_counter": counters,
            "dynamo_counters": {"graph_breaks": 0, "recompiles": 0},
            "initialization_deltas": _worker_counter_deltas(counters),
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
                "uuid": UUID,
                "total_memory_bytes": 16 * (1 << 30),
                "free_memory_bytes": 2 * (1 << 30),
                "used_memory_bytes": 14 * (1 << 30),
                "compute_process_pids": [pid],
            },
        },
    )


def test_selection_embeds_complete_rejection_and_both_compile_candidates() -> None:
    eager = _receipt(EAGER_BASELINE, 3.0)
    compile_a = _receipt(COMPILE_ONLY, 2.0)
    compile_b = _receipt(COMPILE_ONLY, 2.01)
    piecewise = _receipt(PIECEWISE, 1.95)

    selection = build_compile_only_selection(
        eager=eager,
        compile_candidates=(compile_a, compile_b),
        rejected_piecewise=piecewise,
        rejection_evidence={"candidate_label": "a", "manifest_sha256": "d" * 64},
    )

    assert selection.selected_mode == COMPILE_ONLY
    assert selection.status == "piecewise-rejected-compile-only-selected"
    assert selection.receipts["rejected_piecewise"]["execution_samples"]
    assert selection.receipts["compile_a"]["evidence"]["runtime_deltas"]
    assert selection.rejection_evidence["manifest_sha256"] == "d" * 64


def test_passing_piecewise_cannot_be_published_as_rejected() -> None:
    with pytest.raises(RuntimeError, match="passed.*cannot be rejected"):
        build_compile_only_selection(
            eager=_receipt(EAGER_BASELINE, 3.0),
            compile_candidates=(
                _receipt(COMPILE_ONLY, 2.0),
                _receipt(COMPILE_ONLY, 2.0),
            ),
            rejected_piecewise=_receipt(PIECEWISE, 1.0),
            rejection_evidence={"candidate_label": "a", "manifest_sha256": "d" * 64},
        )


def test_selection_current_pointer_is_digest_bound_and_stale_provenance_is_fatal(
    tmp_path: Path,
) -> None:
    selection = build_compile_only_selection(
        eager=_receipt(EAGER_BASELINE, 3.0),
        compile_candidates=(
            _receipt(COMPILE_ONLY, 2.0),
            _receipt(COMPILE_ONLY, 2.01),
        ),
        rejected_piecewise=_receipt(PIECEWISE, 1.95),
        rejection_evidence={"candidate_label": "a", "manifest_sha256": "d" * 64},
    )

    receipt_path = publish_teacher_production_selection(selection, tmp_path)
    loaded = load_teacher_production_selection(
        tmp_path, expected_provenance_digest=PROVENANCE
    )

    assert loaded == selection
    pointer = json.loads((tmp_path / "production-selection/current.json").read_text())
    assert pointer["receipt"] == receipt_path.name
    assert pointer["digest"] == receipt_path.stem
    with pytest.raises(RuntimeError, match="provenance"):
        load_teacher_production_selection(
            tmp_path, expected_provenance_digest="f" * 64
        )


def test_selection_requires_compile_only_and_current_receipt_parity() -> None:
    eager = _receipt(EAGER_BASELINE, 3.0)
    compile_a = _receipt(COMPILE_ONLY, 2.0)
    drifted = _receipt(COMPILE_ONLY, 2.0)
    object.__setattr__(drifted, "provenance_digest", "e" * 64)
    with pytest.raises(RuntimeError, match="provenance"):
        build_compile_only_selection(
            eager=eager,
            compile_candidates=(compile_a, drifted),
            rejected_piecewise=_receipt(PIECEWISE, 1.95),
            rejection_evidence={"candidate_label": "a", "manifest_sha256": "d" * 64},
        )


def test_training_mode_consumption_is_current_provenance_and_missing_is_fatal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import ling_teacher_selection as selection_module

    with pytest.raises(FileNotFoundError):
        selection_module.load_teacher_production_selection(
            tmp_path, expected_provenance_digest=PROVENANCE
        )
    selection = build_compile_only_selection(
        eager=_receipt(EAGER_BASELINE, 3.0),
        compile_candidates=(
            _receipt(COMPILE_ONLY, 2.0),
            _receipt(COMPILE_ONLY, 2.01),
        ),
        rejected_piecewise=_receipt(PIECEWISE, 1.95),
        rejection_evidence={"candidate_label": "a", "manifest_sha256": "d" * 64},
    )
    publish_teacher_production_selection(selection, tmp_path)
    monkeypatch.setattr(
        selection_module,
        "load_current_teacher_production_selection",
        lambda config: selection,
    )
    with pytest.raises(RuntimeError, match="status"):
        require_selected_teacher_mode(object())


def test_user_ruled_selection_is_self_contained_and_explicitly_deferred(
    tmp_path: Path,
) -> None:
    selection = selection_module.build_user_ruled_compile_only_selection(
        eager=_receipt(EAGER_BASELINE, 3.0),
        compile_candidate=_receipt(COMPILE_ONLY, 2.0),
        compile_artifact_evidence=_compile_artifact_evidence(),
    )

    receipt_path = publish_teacher_production_selection(selection, tmp_path)
    envelope = json.loads(receipt_path.read_text(encoding="ascii"))
    payload = envelope["payload"]
    serialized = json.dumps(payload, sort_keys=True)

    assert payload["status"] == "compile-only-selected-by-user-ruling"
    assert set(payload["receipts"]) == {"eager", "compile_a"}
    assert payload["decision_evidence"]["compile_b"] == (
        "absent-deferred-by-user-ruling"
    )
    assert payload["decision_evidence"]["piecewise"] == (
        "absent-deferred-by-user-ruling"
    )
    assert payload["decision_evidence"]["autotune"] == (
        "absent-deferred-by-user-ruling"
    )
    assert payload["decision_evidence"]["piecewise_performance_rejected"] is False
    assert "_issuer" not in serialized
    assert "/tmp" not in serialized
    loaded = load_teacher_production_selection(
        tmp_path, expected_provenance_digest=PROVENANCE
    )
    assert loaded == selection


def test_user_ruled_selection_rejects_cache_or_receipt_drift() -> None:
    evidence = _compile_artifact_evidence()
    evidence["aot_models"] = 2
    with pytest.raises(RuntimeError, match="artifact"):
        selection_module.build_user_ruled_compile_only_selection(
            eager=_receipt(EAGER_BASELINE, 3.0),
            compile_candidate=_receipt(COMPILE_ONLY, 2.0),
            compile_artifact_evidence=evidence,
        )

    eager = _receipt(EAGER_BASELINE, 3.0)
    compile_candidate = _receipt(COMPILE_ONLY, 2.0)
    object.__setattr__(compile_candidate, "provenance_digest", "9" * 64)
    with pytest.raises(RuntimeError, match="provenance"):
        selection_module.build_user_ruled_compile_only_selection(
            eager=eager,
            compile_candidate=compile_candidate,
            compile_artifact_evidence=_compile_artifact_evidence(),
        )


def test_current_pointer_load_rejects_symlink_even_with_valid_bytes(
    tmp_path: Path,
) -> None:
    selection = selection_module.build_user_ruled_compile_only_selection(
        eager=_receipt(EAGER_BASELINE, 3.0),
        compile_candidate=_receipt(COMPILE_ONLY, 2.0),
        compile_artifact_evidence=_compile_artifact_evidence(),
    )
    publish_teacher_production_selection(selection, tmp_path)
    directory = tmp_path / "production-selection"
    current = directory / "current.json"
    external = tmp_path / "external-current.json"
    external.write_bytes(current.read_bytes())
    current.unlink()
    current.symlink_to(external)

    with pytest.raises(RuntimeError, match="unsafe|inode"):
        load_teacher_production_selection(
            tmp_path, expected_provenance_digest=PROVENANCE
        )


def test_training_consumer_accepts_only_user_ruled_compile_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selection = selection_module.build_user_ruled_compile_only_selection(
        eager=_receipt(EAGER_BASELINE, 3.0),
        compile_candidate=_receipt(COMPILE_ONLY, 2.0),
        compile_artifact_evidence=_compile_artifact_evidence(),
    )
    monkeypatch.setattr(
        selection_module,
        "load_current_teacher_production_selection",
        lambda _config: selection,
    )
    assert require_selected_teacher_mode(object()) == COMPILE_ONLY

    monkeypatch.setattr(
        selection_module,
        "load_current_teacher_production_selection",
        lambda _config: replace(selection, status="unknown"),
    )
    with pytest.raises(RuntimeError, match="status"):
        require_selected_teacher_mode(object())


def test_public_summary_driver_avoids_private_receipt_capability(
    tmp_path: Path,
) -> None:
    receipt = _receipt(COMPILE_ONLY, 2.0)
    with pytest.raises(TypeError, match="serializable"):
        json.dumps(asdict(receipt), sort_keys=True)
    receipt_path = publish_teacher_prefill_receipt(receipt, tmp_path)
    completed = subprocess.run(
        [
            sys.executable,
            "ling_teacher_static_gate.py",
            "--summary-receipt",
            str(receipt_path),
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    line = completed.stdout.strip()
    assert line.startswith("LING_GATE_PUBLIC_SUMMARY=")
    payload = json.loads(line.removeprefix("LING_GATE_PUBLIC_SUMMARY="))
    serialized = json.dumps(payload, sort_keys=True)
    assert payload["receipt"]["mode"] == {
        "compilation": "compile",
        "cudagraph": "NONE",
    }
    assert "_issuer" not in serialized


def test_public_summary_driver_propagates_failure_without_pipeline_masking(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.json"
    completed = subprocess.run(
        [
            sys.executable,
            "ling_teacher_static_gate.py",
            "--summary-receipt",
            str(missing),
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert completed.returncode == 1
    assert str(missing) in completed.stderr


def test_official_single_gate_command_uses_public_canonical_summary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    receipt = _receipt(COMPILE_ONLY, 2.0)
    monkeypatch.setattr(
        gate,
        "run_single_teacher_gate",
        lambda _config, mode, device_index: receipt
        if mode == COMPILE_ONLY and device_index == 0
        else (_ for _ in ()).throw(AssertionError("driver arguments drift")),
    )

    assert gate._main(["--run-single-mode", "compile", "--device-index", "0"]) == 0

    line = capsys.readouterr().out.strip()
    payload = json.loads(line.removeprefix("LING_GATE_PUBLIC_SUMMARY="))
    assert payload["receipt"]["provenance_digest"] == PROVENANCE
    assert "_issuer" not in json.dumps(payload, sort_keys=True)
