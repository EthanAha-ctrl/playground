from __future__ import annotations

import os
import inspect
import hashlib
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save

import benchmark_ling_teacher_prefill as benchmark
import ling_teacher as teacher_runtime
from ling_contract import load_config
from ling_teacher import (
    COMPILE_ONLY,
    EAGER_BASELINE,
    LING_TEACHER_CACHE_PREPARATION_MARKER,
    LING_AUX_LAYERS,
    LING_STORAGE_PATH,
    PIECEWISE,
    LingTeacher,
    TeacherExecutionMode,
    _build_vllm_engine,
    _execute_teacher_batch,
    _pin_teacher_triton_libdevice,
    acquire_teacher_storage_lease,
    build_teacher_cache_preparation_attestation,
    build_teacher_engine_kwargs,
    teacher_min_free_bytes,
    validate_teacher_artifact,
)
from smoke_vllm_ling_teacher_taps import _repeat_to_exact_length


CONFIG_PATH = Path("configs/ling_router_distillation.json")


def _artifact(token_ids: tuple[int, ...], hidden_size: int = 4):
    hidden = torch.arange(
        len(token_ids) * 13 * hidden_size,
        dtype=torch.float32,
    ).reshape(len(token_ids), 13, hidden_size).to(torch.bfloat16)
    return {
        "hidden_states": hidden,
        "token_ids": torch.tensor(token_ids, dtype=torch.int64),
    }


def _raw_content_attestation(
    payload: dict[str, torch.Tensor], path: Path
) -> dict[str, object]:
    tensors = {}
    for name, tensor in payload.items():
        view = memoryview(tensor.view(torch.uint8).reshape(-1).numpy())
        tensors[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "stride": list(tensor.stride()),
            "storage_offset": tensor.storage_offset(),
            "nbytes": len(view),
            "sha256": hashlib.sha256(view).hexdigest(),
        }
    return {
        "filename": str(path),
        "dtoh_wall_seconds": 0.01,
        "content_digest_wall_seconds": 0.015,
        "publish_wall_seconds": 0.02,
        "tensors": tensors,
    }


def test_artifact_splits_exact_thirteen_distinct_native_bf16_targets() -> None:
    targets = validate_teacher_artifact(
        _artifact((7, 8, 9)),
        expected_token_ids=(7, 8, 9),
        hidden_size=4,
    )

    assert len(targets.router_inputs) == 12
    assert targets.final_output.shape == (3, 4)
    assert targets.token_ids is not None
    assert targets.token_ids.tolist() == [7, 8, 9]
    slots = (*targets.router_inputs, targets.final_output)
    assert all(tensor.dtype is torch.bfloat16 for tensor in slots)
    assert len({tensor.untyped_storage().data_ptr() for tensor in slots}) == 13
    torch.testing.assert_close(
        targets.router_inputs[-1],
        _artifact((7, 8, 9))["hidden_states"][:, 11, :],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        targets.final_output,
        _artifact((7, 8, 9))["hidden_states"][:, 12, :],
        rtol=0,
        atol=0,
    )


def test_artifact_validation_signs_contract_and_finite_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(value / 100 for value in range(100))
    monkeypatch.setattr(teacher_runtime.time, "perf_counter", lambda: next(clock))
    observed = []

    validate_teacher_artifact(
        _artifact((7, 8, 9)),
        expected_token_ids=(7, 8, 9),
        hidden_size=4,
        timing_observer=observed.append,
    )

    assert len(observed) == 1
    assert observed[0].contract_wall_seconds > 0
    assert observed[0].finite_scan_wall_seconds > 0


def test_artifact_content_attestation_replaces_cpu_finite_scan_and_binds_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _artifact((7, 8, 9))
    path = LING_STORAGE_PATH / "request-1-deadbeef.safetensors"
    attestation = teacher_runtime._issue_teacher_artifact_content_attestation(
        path=path,
        raw=_raw_content_attestation(payload, path),
        gpu_validation_delta=(1, 0, 0, 0),
    )
    finite_calls = 0
    original_isfinite = teacher_runtime.torch.isfinite

    def counted_isfinite(tensor):
        nonlocal finite_calls
        finite_calls += 1
        return original_isfinite(tensor)

    monkeypatch.setattr(teacher_runtime.torch, "isfinite", counted_isfinite)
    target_attestations = []
    timings = []

    targets = validate_teacher_artifact(
        payload,
        expected_token_ids=(7, 8, 9),
        hidden_size=4,
        path=path,
        content_attestation=attestation,
        target_finite_attestation_observer=target_attestations.append,
        timing_observer=timings.append,
    )

    assert finite_calls == 0
    assert len(target_attestations) == 1
    teacher_runtime.validate_teacher_target_finite_attestation(
        targets, target_attestations[0]
    )
    assert timings[0].finite_scan_wall_seconds == 0
    assert timings[0].content_attestation_wall_seconds > 0


def test_artifact_content_attestation_rejects_corruption_swap_and_stale_path() -> None:
    path = LING_STORAGE_PATH / "request-1-deadbeef.safetensors"
    payload = _artifact((7, 8, 9))
    raw = _raw_content_attestation(payload, path)
    attestation = teacher_runtime._issue_teacher_artifact_content_attestation(
        path=path,
        raw=raw,
        gpu_validation_delta=(1, 0, 0, 0),
    )
    payload["hidden_states"].view(torch.uint8).reshape(-1)[3] ^= 1
    with pytest.raises(RuntimeError, match="content digest"):
        validate_teacher_artifact(
            payload,
            expected_token_ids=(7, 8, 9),
            hidden_size=4,
            path=path,
            content_attestation=attestation,
        )

    nan_payload = _artifact((7, 8, 9))
    nan_attestation = teacher_runtime._issue_teacher_artifact_content_attestation(
        path=path,
        raw=_raw_content_attestation(nan_payload, path),
        gpu_validation_delta=(1, 0, 0, 0),
    )
    nan_payload["hidden_states"][0, 0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="content digest"):
        validate_teacher_artifact(
            nan_payload,
            expected_token_ids=(7, 8, 9),
            hidden_size=4,
            path=path,
            content_attestation=nan_attestation,
        )

    fresh = _artifact((7, 8, 9))
    swapped = _raw_content_attestation(fresh, path)
    swapped["tensors"] = {
        "hidden_states": swapped["tensors"]["token_ids"],
        "token_ids": swapped["tensors"]["hidden_states"],
    }
    with pytest.raises(RuntimeError, match="tensor contract"):
        teacher_runtime._issue_teacher_artifact_content_attestation(
            path=path,
            raw=swapped,
            gpu_validation_delta=(1, 0, 0, 0),
        )

    with pytest.raises(RuntimeError, match="filename"):
        teacher_runtime._issue_teacher_artifact_content_attestation(
            path=path,
            raw=_raw_content_attestation(fresh, path.with_name("other.safetensors")),
            gpu_validation_delta=(1, 0, 0, 0),
        )


def test_target_finite_attestation_rejects_mutation_or_equal_replacement() -> None:
    payload = _artifact((7, 8, 9))
    path = LING_STORAGE_PATH / "request-1-deadbeef.safetensors"
    attestation = teacher_runtime._issue_teacher_artifact_content_attestation(
        path=path,
        raw=_raw_content_attestation(payload, path),
        gpu_validation_delta=(1, 0, 0, 0),
    )
    observed = []
    targets = validate_teacher_artifact(
        payload,
        expected_token_ids=(7, 8, 9),
        hidden_size=4,
        path=path,
        content_attestation=attestation,
        target_finite_attestation_observer=observed.append,
    )
    targets.router_inputs[0].add_(1)
    with pytest.raises(RuntimeError, match="finite attestation"):
        teacher_runtime.validate_teacher_target_finite_attestation(
            targets, observed[0]
        )

    payload = _artifact((7, 8, 9))
    attestation = teacher_runtime._issue_teacher_artifact_content_attestation(
        path=path,
        raw=_raw_content_attestation(payload, path),
        gpu_validation_delta=(1, 0, 0, 0),
    )
    observed = []
    targets = validate_teacher_artifact(
        payload,
        expected_token_ids=(7, 8, 9),
        hidden_size=4,
        path=path,
        content_attestation=attestation,
        target_finite_attestation_observer=observed.append,
    )
    replaced = teacher_runtime.TeacherTargets(
        router_inputs=(targets.router_inputs[0].clone(), *targets.router_inputs[1:]),
        final_output=targets.final_output,
        token_ids=targets.token_ids,
    )
    with pytest.raises(RuntimeError, match="finite attestation"):
        teacher_runtime.validate_teacher_target_finite_attestation(
            replaced, observed[0]
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda payload: payload.pop("token_ids"), "artifact schema"),
        (
            lambda payload: payload.__setitem__(
                "token_ids", payload["token_ids"].to(torch.int32)
            ),
            "token_ids dtype",
        ),
        (
            lambda payload: payload.__setitem__(
                "hidden_states", payload["hidden_states"].float()
            ),
            "hidden_states dtype",
        ),
        (
            lambda payload: payload.__setitem__(
                "hidden_states", payload["hidden_states"][:, :12, :]
            ),
            "hidden_states shape",
        ),
        (
            lambda payload: payload["hidden_states"].view(-1).__setitem__(0, float("nan")),
            "non-finite",
        ),
    ),
)
def test_artifact_drift_is_fatal(mutation, message: str) -> None:
    payload = _artifact((7, 8))
    mutation(payload)

    with pytest.raises((RuntimeError, TypeError, FloatingPointError), match=message):
        validate_teacher_artifact(
            payload,
            expected_token_ids=(7, 8),
            hidden_size=4,
        )


def test_engine_kwargs_are_the_exact_eager_v1_extraction_contract() -> None:
    cfg = load_config(CONFIG_PATH)

    kwargs = build_teacher_engine_kwargs(cfg, mode=EAGER_BASELINE)

    assert kwargs["model"] == str(cfg.teacher.path)
    assert kwargs["tensor_parallel_size"] == 1
    assert kwargs["pipeline_parallel_size"] == 1
    assert kwargs["quantization"] == "fp8"
    assert kwargs["enforce_eager"] is True
    assert kwargs["enable_prefix_caching"] is False
    assert kwargs["enable_chunked_prefill"] is False
    assert kwargs["max_model_len"] == 8_193
    assert kwargs["max_num_batched_tokens"] == 8_192
    assert kwargs["gpu_memory_utilization"] == 0.35
    assert kwargs["kv_cache_memory_bytes"] == 1 << 30
    assert kwargs["compilation_config"] == {
        "mode": 0,
        "cudagraph_mode": "NONE",
    }
    assert kwargs["kernel_config"] == {
        "ir_op_priority": {
            "rms_norm": ["vllm_c"],
            "fused_add_rms_norm": ["vllm_c"],
        },
        "linear_backend": "triton",
        "moe_backend": "triton",
    }
    assert kwargs["speculative_config"]["draft_model_config"]["hf_config"][
        "eagle_aux_hidden_state_layer_ids"
    ] == list(LING_AUX_LAYERS)
    transfer = kwargs["kv_transfer_config"]
    assert transfer["kv_connector"] == "ExampleHiddenStatesConnector"
    assert transfer["kv_role"] == "kv_producer"
    assert transfer["kv_connector_extra_config"] == {
        "shared_storage_path": str(LING_STORAGE_PATH),
        "use_synchronization_lock": True,
        "num_writer_threads": 4,
        "enable_cross_layers_blocks": True,
    }


@pytest.mark.parametrize(
    ("mode", "cudagraph_mode"),
    ((COMPILE_ONLY, "NONE"), (PIECEWISE, "PIECEWISE")),
)
def test_compiled_teacher_kwargs_request_one_static_8192_specialization(
    mode: TeacherExecutionMode,
    cudagraph_mode: str,
) -> None:
    cfg = load_config(CONFIG_PATH)

    kwargs = build_teacher_engine_kwargs(cfg, mode=mode)

    assert kwargs["enforce_eager"] is False
    assert kwargs["max_model_len"] == 8_193
    assert kwargs["max_num_batched_tokens"] == 8_192
    assert kwargs["kv_cache_memory_bytes"] == 1 << 30
    expected_compilation_config = {
        "mode": 3,
        "cudagraph_mode": cudagraph_mode,
        "compile_sizes": [8_192],
        "cudagraph_capture_sizes": ([] if mode == COMPILE_ONLY else [8_192]),
        "use_inductor_graph_partition": True,
        "inductor_compile_config": {
            "max_autotune": True,
            "coordinate_descent_tuning": False,
            "dynamic_scale_rblock": False,
            "emulate_precision_casts": True,
        },
        "pass_config": {
            "fuse_norm_quant": False,
            "fuse_act_quant": False,
        },
    }
    if mode == PIECEWISE:
        expected_compilation_config["cudagraph_copy_inputs"] = True
        expected_compilation_config["splitting_ops"] = [
            "vllm::unified_mla_attention_with_output"
        ]
    assert kwargs["compilation_config"] == expected_compilation_config
    assert kwargs["jit_monitor_mode"] == "error"
    assert kwargs["jit_monitor_verbose"] is True
    assert "observability_config" not in kwargs
    assert kwargs["kernel_config"] == {
        "ir_op_priority": {
            "rms_norm": ["vllm_c"],
            "fused_add_rms_norm": ["vllm_c"],
        },
        "linear_backend": "triton",
        "moe_backend": "triton",
    }
    assert kwargs["worker_extension_cls"] == (
        "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
    )


def test_cache_preparation_launch_keeps_candidate_engine_cache_key_payload_identical(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = load_config(CONFIG_PATH)
    candidate_kwargs = build_teacher_engine_kwargs(cfg, mode=COMPILE_ONLY)
    preparation_kwargs = build_teacher_engine_kwargs(cfg, mode=COMPILE_ONLY)
    attestation = build_teacher_cache_preparation_attestation(
        runtime_receipt_sha256="a" * 64,
        cache_identity_sha256="b" * 64,
    )
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    marker = cache_root / LING_TEACHER_CACHE_PREPARATION_MARKER
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(cache_root))
    launch_environment = dict(os.environ)
    launches: list[tuple[dict[str, object], dict[str, str], str | None]] = []

    class FakeLLM:
        def __init__(self, **kwargs) -> None:
            marker_attestation = marker.read_text(encoding="ascii").rstrip("\n") if marker.exists() else None
            if marker_attestation is not None:
                metadata = marker.stat(follow_symlinks=False)
                assert stat.S_ISREG(metadata.st_mode)
                assert stat.S_IMODE(metadata.st_mode) == 0o600
                assert metadata.st_uid == os.getuid()
                assert metadata.st_nlink == 1
                marker.unlink()
            launches.append(
                (
                    kwargs,
                    dict(os.environ),
                    marker_attestation,
                )
            )

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM))
    assert preparation_kwargs == candidate_kwargs
    assert preparation_kwargs["jit_monitor_mode"] == "error"
    assert LING_TEACHER_CACHE_PREPARATION_MARKER == (
        ".ling-teacher-cache-preparation-attestation"
    )

    _build_vllm_engine(
        cache_preparation_attestation=attestation,
        **preparation_kwargs,
    )
    assert not marker.exists()
    _build_vllm_engine(**candidate_kwargs)

    assert launches == [
        (candidate_kwargs, launch_environment, attestation),
        (candidate_kwargs, launch_environment, None),
    ]


def test_teacher_pins_receipt_bound_triton_libdevice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(CONFIG_PATH)
    expected = (
        cfg.runtime.cuda_toolkit_home
        / "nvvm"
        / "libdevice"
        / "libdevice.10.bc"
    )
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH", raising=False)

    assert _pin_teacher_triton_libdevice(cfg) == expected
    assert os.environ["TRITON_LIBDEVICE_PATH"] == str(expected)


def test_teacher_rejects_conflicting_triton_libdevice_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(CONFIG_PATH)
    monkeypatch.setenv(
        "TRITON_LIBDEVICE_PATH",
        "/tmp/forbidden-triton-libdevice.10.bc",
    )

    with pytest.raises(RuntimeError, match="TRITON_LIBDEVICE_PATH drift"):
        _pin_teacher_triton_libdevice(cfg)


def test_eager_oracle_cache_preparation_keeps_eager_engine_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = load_config(CONFIG_PATH)
    eager_kwargs = build_teacher_engine_kwargs(cfg, mode=EAGER_BASELINE)
    attestation = build_teacher_cache_preparation_attestation(
        runtime_receipt_sha256="a" * 64,
        cache_identity_sha256="b" * 64,
    )
    cache_root = tmp_path / "eager-cache"
    cache_root.mkdir()
    marker = cache_root / LING_TEACHER_CACHE_PREPARATION_MARKER
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(cache_root))
    launches: list[tuple[dict[str, object], str | None]] = []

    class FakeLLM:
        def __init__(self, **kwargs) -> None:
            marker_attestation = (
                marker.read_text(encoding="ascii").rstrip("\n")
                if marker.exists()
                else None
            )
            if marker_attestation is not None:
                marker.unlink()
            launches.append((kwargs, marker_attestation))

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM))

    _build_vllm_engine(
        cache_preparation_attestation=attestation,
        **eager_kwargs,
    )
    _build_vllm_engine(**eager_kwargs)

    assert eager_kwargs["enforce_eager"] is True
    assert eager_kwargs["compilation_config"] == {
        "mode": 0,
        "cudagraph_mode": "NONE",
    }
    assert launches == [(eager_kwargs, attestation), (eager_kwargs, None)]


@pytest.mark.parametrize(
    "invalid_attestation",
    (
        "1",
        '{"candidate":true}',
        "ling-teacher-prep-v1:" + "a" * 64 + ":short",
    ),
)
def test_cache_preparation_launch_rejects_invalid_or_candidate_identity(
    monkeypatch: pytest.MonkeyPatch,
    invalid_attestation: str,
) -> None:
    cfg = load_config(CONFIG_PATH)
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(LLM=lambda **_: pytest.fail("invalid launch reached vLLM")),
    )

    with pytest.raises(RuntimeError, match="preparation attestation"):
        _build_vllm_engine(
            cache_preparation_attestation=invalid_attestation,
            **build_teacher_engine_kwargs(cfg, mode=COMPILE_ONLY),
        )


def test_candidate_launch_rejects_stale_preparation_marker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = load_config(CONFIG_PATH)
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    marker = cache_root / LING_TEACHER_CACHE_PREPARATION_MARKER
    marker.write_text(
        "ling-teacher-prep-v1:" + "a" * 64 + ":" + "b" * 64 + "\n",
        encoding="ascii",
    )
    marker.chmod(0o600)
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(cache_root))
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(LLM=lambda **_: pytest.fail("stale marker reached vLLM")),
    )

    with pytest.raises(RuntimeError, match="stale preparation marker"):
        _build_vllm_engine(
            **build_teacher_engine_kwargs(cfg, mode=COMPILE_ONLY),
        )


def test_cache_preparation_launch_requires_worker_to_consume_marker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = load_config(CONFIG_PATH)
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    marker = cache_root / LING_TEACHER_CACHE_PREPARATION_MARKER
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(cache_root))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=lambda **_: object()))

    with pytest.raises(RuntimeError, match="marker was not consumed"):
        _build_vllm_engine(
            cache_preparation_attestation=build_teacher_cache_preparation_attestation(
                runtime_receipt_sha256="a" * 64,
                cache_identity_sha256="b" * 64,
            ),
            **build_teacher_engine_kwargs(cfg, mode=COMPILE_ONLY),
        )
    assert not marker.exists()


def test_cache_preparation_launch_rejects_symlink_marker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = load_config(CONFIG_PATH)
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    target = tmp_path / "outside"
    target.write_text("do not overwrite", encoding="utf-8")
    (cache_root / LING_TEACHER_CACHE_PREPARATION_MARKER).symlink_to(target)
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(cache_root))
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(LLM=lambda **_: pytest.fail("symlink marker reached vLLM")),
    )

    with pytest.raises(RuntimeError, match="stale preparation marker"):
        _build_vllm_engine(
            **build_teacher_engine_kwargs(cfg, mode=COMPILE_ONLY),
        )
    assert target.read_text(encoding="utf-8") == "do not overwrite"


def test_teacher_execution_mode_rejects_full_or_unknown_compilation() -> None:
    with pytest.raises(ValueError, match="teacher compilation"):
        TeacherExecutionMode("dynamic", "NONE")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="CUDA Graph"):
        TeacherExecutionMode("compile", "FULL")  # type: ignore[arg-type]


def test_long_teacher_engine_covers_complete_deferred_trajectory() -> None:
    cfg = load_config(CONFIG_PATH)

    kwargs = build_teacher_engine_kwargs(
        cfg,
        max_request_tokens=cfg.schedule.deferred_max_tokens,
    )

    assert kwargs["max_model_len"] == 131_073
    assert kwargs["max_num_batched_tokens"] == 131_072
    assert kwargs["gpu_memory_utilization"] == 0.85
    assert teacher_min_free_bytes(131_072, cfg.teacher.hidden_size) == (
        2 * 131_072 * 13 * 1_536 * 2
    )


def test_boundary_smoke_token_construction_is_exact_and_deterministic() -> None:
    result = _repeat_to_exact_length((7, 8, 9), 8_192)
    assert len(result) == 8_192
    assert result[:6] == (7, 8, 9, 7, 8, 9)
    assert result[-2:] == (7, 8)


@dataclass(frozen=True)
class _Request:
    token_ids: tuple[int, ...]


class _FakeCore:
    def __init__(self) -> None:
        self.shutdown_calls: list[float | None] = []

    def shutdown(self, timeout: float | None = None) -> None:
        self.shutdown_calls.append(timeout)


class _FakeEngine:
    def __init__(self, outputs) -> None:
        self.outputs = outputs
        self.prompts = None
        self.sampling_params = None
        self.rpc_reply = None
        self.rpc_calls = []
        self.llm_engine = SimpleNamespace(engine_core=_FakeCore())

    def generate(self, *args, **kwargs):
        raise AssertionError("Ling teacher must use the explicit scheduler lifecycle")

    def sleep(self, *, level: int, mode: str) -> None:
        assert level == 0
        assert mode == "keep"

    def enqueue(self, prompts, sampling_params, *, use_tqdm):
        assert use_tqdm is False
        self.prompts = prompts
        self.sampling_params = sampling_params
        return [f"enqueued-{index}" for index in range(len(prompts))]

    def wake_up(self, *, tags) -> None:
        assert tags == ["scheduling"]

    def wait_for_completion(self, *, use_tqdm):
        assert use_tqdm is False
        return self.outputs

    def collective_rpc(self, method, *, args=(), timeout=None):
        self.rpc_calls.append((method, args, timeout))
        if self.rpc_reply is None:
            raise AssertionError("unexpected collective RPC")
        return [self.rpc_reply]


class _FakeCompiledEngine:
    def __init__(self, outputs) -> None:
        self.outputs = outputs
        self.events: list[tuple[object, ...]] = []

    def generate(self, *args, **kwargs):
        raise AssertionError("compiled teacher must not call generate")

    def sleep(self, *, level: int, mode: str) -> None:
        self.events.append(("sleep", level, mode))

    def enqueue(self, prompts, sampling_params, *, use_tqdm):
        self.events.append(("enqueue", tuple(prompts), sampling_params, use_tqdm))
        return [f"request-{index}" for index in range(len(prompts))]

    def wake_up(self, *, tags) -> None:
        self.events.append(("wake_up", tuple(tags)))

    def wait_for_completion(self, *, use_tqdm):
        self.events.append(("wait_for_completion", use_tqdm))
        return self.outputs


def test_compiled_teacher_pauses_until_the_complete_batch_is_enqueued() -> None:
    engine = _FakeCompiledEngine([object(), object()])
    prompts = [object(), object()]
    sampling_params = object()

    outputs = _execute_teacher_batch(
        engine,
        prompts=prompts,
        sampling_params=sampling_params,
        mode=COMPILE_ONLY,
    )

    assert outputs is engine.outputs
    assert engine.events == [
        ("sleep", 0, "keep"),
        ("enqueue", tuple(prompts), sampling_params, False),
        ("wake_up", ("scheduling",)),
        ("wait_for_completion", False),
    ]


def test_teacher_batch_timing_observer_signs_each_scheduler_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _FakeCompiledEngine([object(), object()])
    clock = iter(value / 10 for value in range(8))
    monkeypatch.setattr(teacher_runtime.time, "perf_counter", lambda: next(clock))
    observed = []

    _execute_teacher_batch(
        engine,
        prompts=[object(), object()],
        sampling_params=object(),
        mode=COMPILE_ONLY,
        timing_observer=observed.append,
    )

    assert len(observed) == 1
    assert observed[0].scheduler_sleep_wall_seconds == pytest.approx(0.1)
    assert observed[0].enqueue_wall_seconds == pytest.approx(0.1)
    assert observed[0].wake_wall_seconds == pytest.approx(0.1)
    assert observed[0].engine_wait_wall_seconds == pytest.approx(0.1)


def test_eager_oracle_uses_the_same_repeatable_scheduler_lifecycle() -> None:
    engine = _FakeCompiledEngine([object(), object()])
    prompts = [object(), object()]
    sampling_params = object()

    outputs = _execute_teacher_batch(
        engine,
        prompts=prompts,
        sampling_params=sampling_params,
        mode=EAGER_BASELINE,
    )

    assert outputs is engine.outputs
    assert engine.events == [
        ("sleep", 0, "keep"),
        ("enqueue", tuple(prompts), sampling_params, False),
        ("wake_up", ("scheduling",)),
        ("wait_for_completion", False),
    ]


def test_compiled_teacher_requires_the_exact_static_token_batch(monkeypatch) -> None:
    cfg = load_config(CONFIG_PATH)
    engine = _FakeCompiledEngine([])
    engine.llm_engine = SimpleNamespace(engine_core=_FakeCore())
    monkeypatch.setattr("ling_teacher.validate_teacher_storage", lambda **_: None)
    teacher = LingTeacher(
        cfg,
        engine_factory=lambda **_: engine,
        storage_lease_factory=_FakeLease,
        mode=COMPILE_ONLY,
    )

    with pytest.raises(ValueError, match="exactly 8192"):
        teacher.collect([_Request((1, 2))])
    teacher.close()

    assert engine.events == []


class _FakeLease:
    def __init__(self) -> None:
        self.release_calls = 0

    def release(self) -> None:
        self.release_calls += 1


class _FailOnceLease(_FakeLease):
    def release(self) -> None:
        super().release()
        if self.release_calls == 1:
            raise RuntimeError("injected lease release failure")


def _output(
    token_ids: tuple[int, ...],
    path: Path,
    *,
    request_id: str | None = None,
):
    resolved_request_id = (
        request_id if request_id is not None else path.stem.rsplit("-", 1)[0]
    )
    return SimpleNamespace(
        request_id=resolved_request_id,
        prompt_token_ids=list(token_ids),
        kv_transfer_params={"hidden_states_path": str(path)},
    )


def test_collect_validates_every_artifact_before_cleanup(monkeypatch) -> None:
    cfg = load_config(CONFIG_PATH)
    paths = [
        LING_STORAGE_PATH / "request-a-a1b2c3d4.safetensors",
        LING_STORAGE_PATH / "request-b-b2c3d4e5.safetensors",
    ]
    engine = _FakeEngine(
        [_output((1, 2), paths[0]), _output((3, 4, 5), paths[1])]
    )
    payloads = {
        paths[0]: _artifact((1, 2), hidden_size=cfg.teacher.hidden_size),
        paths[1]: _artifact((3, 4, 5), hidden_size=cfg.teacher.hidden_size),
    }
    events: list[tuple[str, Path]] = []
    lease = _FakeLease()

    def load(path: Path):
        events.append(("load", path))
        return payloads[path]

    def cleanup(path: Path) -> None:
        events.append(("cleanup", path))

    monkeypatch.setattr("ling_teacher.validate_teacher_storage", lambda **_: None)
    teacher = LingTeacher(
        cfg,
        engine_factory=lambda **_: engine,
        artifact_loader=load,
        artifact_cleanup=cleanup,
        storage_lease_factory=lambda: lease,
    )

    targets = teacher.collect([_Request((1, 2)), _Request((3, 4, 5))])
    teacher.close()

    assert [target.token_ids.tolist() for target in targets] == [[1, 2], [3, 4, 5]]
    assert events == [
        ("load", paths[0]),
        ("load", paths[1]),
        ("cleanup", paths[0]),
        ("cleanup", paths[1]),
    ]
    assert engine.llm_engine.engine_core.shutdown_calls == [120]
    assert lease.release_calls == 1


def test_collect_consumes_gpu_bound_content_attestations_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(CONFIG_PATH)
    paths = tuple(
        LING_STORAGE_PATH / f"request-{index}-{index:08x}.safetensors"
        for index in range(4)
    )
    streams = ((1, 2), (3, 4), (5,), (6,))
    engine = _FakeEngine(
        [_output(token_ids, path) for token_ids, path in zip(streams, paths)]
    )
    payloads = {
        path: _artifact(token_ids, hidden_size=cfg.teacher.hidden_size)
        for token_ids, path in zip(streams, paths)
    }
    engine.rpc_reply = {
        "phase": "sample-0",
        "gpu_validation_delta": [1, 0, 0, 0],
        "artifacts": [
            _raw_content_attestation(payloads[path], path) for path in reversed(paths)
        ],
    }
    finite_calls = 0
    original_isfinite = teacher_runtime.torch.isfinite

    def counted_isfinite(tensor):
        nonlocal finite_calls
        finite_calls += 1
        return original_isfinite(tensor)

    monkeypatch.setattr(teacher_runtime.torch, "isfinite", counted_isfinite)
    monkeypatch.setattr("ling_teacher.validate_teacher_storage", lambda **_: None)
    teacher = LingTeacher(
        cfg,
        engine_factory=lambda **_: engine,
        artifact_loader=lambda path: payloads[path],
        artifact_cleanup=lambda _path: None,
        storage_lease_factory=_FakeLease,
    )
    teacher.arm_artifact_attestations("sample-0")

    targets = teacher.collect(tuple(_Request(stream) for stream in streams))
    attestations = teacher.consume_target_finite_attestations()

    assert finite_calls == 0
    assert engine.rpc_calls == [
        ("ling_teacher_collect_artifact_attestations", ("sample-0",), 120)
    ]
    assert len(attestations) == 4
    for target, attestation in zip(targets, attestations, strict=True):
        teacher_runtime.validate_teacher_target_finite_attestation(
            target, attestation
        )
    timings = teacher.consume_artifact_stage_timings()
    assert timings.finite_scan_wall_seconds == 0
    assert timings.content_attestation_wall_seconds > 0
    with pytest.raises(RuntimeError, match="unavailable"):
        teacher.consume_target_finite_attestations()
    teacher.close()


def test_attested_collect_securely_loads_all_artifacts_before_worker_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(CONFIG_PATH)
    paths = tuple(
        LING_STORAGE_PATH / f"request-{index}-{index:08x}.safetensors"
        for index in range(4)
    )
    streams = ((1, 2), (3, 4), (5,), (6,))
    engine = _FakeEngine(
        [_output(token_ids, path) for token_ids, path in zip(streams, paths)]
    )
    payloads = {
        path: _artifact(token_ids, hidden_size=cfg.teacher.hidden_size)
        for token_ids, path in zip(streams, paths)
    }
    engine.rpc_reply = {
        "phase": "sample-0",
        "gpu_validation_delta": [1, 0, 0, 0],
        "artifacts": [
            _raw_content_attestation(payloads[path], path) for path in paths
        ],
    }
    events: list[tuple[str, Path | None]] = []
    original_rpc = engine.collective_rpc

    def load(path: Path):
        events.append(("load", path))
        return payloads[path]

    def rpc(method, *, args=(), timeout=None):
        events.append(("rpc", None))
        return original_rpc(method, args=args, timeout=timeout)

    engine.collective_rpc = rpc
    monkeypatch.setattr("ling_teacher.validate_teacher_storage", lambda **_: None)
    teacher = LingTeacher(
        cfg,
        engine_factory=lambda **_: engine,
        artifact_loader=load,
        artifact_cleanup=lambda _path: None,
        storage_lease_factory=_FakeLease,
    )
    teacher.arm_artifact_attestations("sample-0")

    teacher.collect(tuple(_Request(stream) for stream in streams))

    assert events == [*(('load', path) for path in paths), ("rpc", None)]
    teacher.close()


def test_attested_collect_accounts_worker_evidence_in_artifact_validation_wall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(CONFIG_PATH)
    paths = tuple(
        LING_STORAGE_PATH / f"request-{index}-{index:08x}.safetensors"
        for index in range(4)
    )
    streams = ((1, 2), (3, 4), (5,), (6,))
    engine = _FakeEngine(
        [_output(token_ids, path) for token_ids, path in zip(streams, paths)]
    )
    payloads = {
        path: _artifact(token_ids, hidden_size=cfg.teacher.hidden_size)
        for token_ids, path in zip(streams, paths)
    }
    engine.rpc_reply = {
        "phase": "sample-0",
        "gpu_validation_delta": [1, 0, 0, 0],
        "artifacts": [
            _raw_content_attestation(payloads[path], path) for path in paths
        ],
    }
    events: list[tuple[str, Path | None]] = []
    clock = [0.0]

    def monotonic() -> float:
        clock[0] += 0.00001
        return clock[0]

    def load(path: Path):
        events.append(("load", path))
        return payloads[path]

    original_rpc = engine.collective_rpc

    def rpc(method, *, args=(), timeout=None):
        events.append(("rpc", None))
        clock[0] += 0.100
        return original_rpc(method, args=args, timeout=timeout)

    original_validate = teacher_runtime.validate_teacher_artifact

    def validate(*args, **kwargs):
        events.append(("validate", kwargs["path"]))
        return original_validate(*args, **kwargs)

    def cleanup(path: Path) -> None:
        events.append(("cleanup", path))

    engine.collective_rpc = rpc
    monkeypatch.setattr(teacher_runtime, "validate_teacher_artifact", validate)
    monkeypatch.setattr(teacher_runtime, "validate_teacher_storage", lambda **_: None)
    teacher = LingTeacher(
        cfg,
        engine_factory=lambda **_: engine,
        artifact_loader=load,
        artifact_cleanup=cleanup,
        storage_lease_factory=_FakeLease,
    )
    teacher.arm_artifact_attestations("sample-0")
    monkeypatch.setattr(teacher_runtime.time, "perf_counter", monotonic)

    collect_started = monotonic()
    teacher.collect(tuple(_Request(stream) for stream in streams))
    host_wall_seconds = monotonic() - collect_started
    batch = teacher.consume_batch_stage_timings()
    artifact = teacher.consume_artifact_stage_timings()
    teacher.close()
    accounted = sum(
        (
            batch.scheduler_sleep_wall_seconds,
            batch.enqueue_wall_seconds,
            batch.wake_wall_seconds,
            batch.engine_wait_wall_seconds,
            artifact.identity_wall_seconds,
            artifact.load_wall_seconds,
            artifact.validate_wall_seconds,
            artifact.cleanup_wall_seconds,
            artifact.storage_validation_wall_seconds,
        )
    )
    sample = benchmark.TeacherPrefillSample(
        phase="sample",
        index=0,
        host_wall_seconds=host_wall_seconds,
        cuda_event_seconds=0.10,
        model_execute_cuda_seconds=0.08,
        artifact_dtoh_wall_seconds=(0.01,) * 4,
        artifact_content_digest_wall_seconds=(0.01,) * 4,
        artifact_publish_wall_seconds_by_artifact=(0.01,) * 4,
        artifact_publish_wall_seconds=0.04,
        scheduler_sleep_wall_seconds=batch.scheduler_sleep_wall_seconds,
        enqueue_wall_seconds=batch.enqueue_wall_seconds,
        wake_wall_seconds=batch.wake_wall_seconds,
        engine_wait_wall_seconds=batch.engine_wait_wall_seconds,
        artifact_identity_wall_seconds=artifact.identity_wall_seconds,
        artifact_load_wall_seconds=artifact.load_wall_seconds,
        artifact_validate_wall_seconds=artifact.validate_wall_seconds,
        artifact_contract_wall_seconds=artifact.contract_wall_seconds,
        artifact_finite_scan_wall_seconds=artifact.finite_scan_wall_seconds,
        artifact_cleanup_wall_seconds=artifact.cleanup_wall_seconds,
        storage_validation_wall_seconds=artifact.storage_validation_wall_seconds,
        target_contract_wall_seconds=0.01,
        target_finite_scan_wall_seconds=0.0,
        target_digest_wall_seconds=0.01,
        post_collect_evidence_wall_seconds=0.04,
        post_collect_evidence_unattributed_wall_seconds=0.01,
        unattributed_wall_seconds=host_wall_seconds - accounted,
        device_uuid="GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a",
        engine_pid=31_415,
        sm_clock_mhz_before=2_400,
        sm_clock_mhz_after=2_400,
        power_watts_before=200.0,
        power_watts_after=200.0,
        temperature_c_before=60,
        temperature_c_after=60,
        validation_delta=(1, 0, 0, 0),
        compilation_counter_delta=tuple(
            (name, 0) for name in benchmark.LING_TEACHER_COMPILATION_COUNTER_FIELDS
        ),
        dynamo_graph_break_delta=0,
        dynamo_recompile_delta=0,
        artifact_content_attestation_wall_seconds=(
            artifact.content_attestation_wall_seconds
        ),
        target_finite_attestation_wall_seconds=0.01,
    )

    assert events == [
        *(("load", path) for path in paths),
        ("rpc", None),
        *(("validate", path) for path in paths),
        *(("cleanup", path) for path in paths),
    ]
    assert artifact.validate_wall_seconds >= 0.100
    assert sample.unattributed_wall_seconds < 0.050


def test_collect_profile_observer_wraps_real_artifact_load_and_cleanup_boundary(
    monkeypatch,
) -> None:
    cfg = load_config(CONFIG_PATH)
    paths = [
        LING_STORAGE_PATH / "request-a-a1b2c3d4.safetensors",
        LING_STORAGE_PATH / "request-b-b2c3d4e5.safetensors",
    ]
    engine = _FakeEngine(
        [_output((1, 2), paths[0]), _output((3, 4), paths[1])]
    )
    payloads = {
        paths[0]: _artifact((1, 2), hidden_size=cfg.teacher.hidden_size),
        paths[1]: _artifact((3, 4), hidden_size=cfg.teacher.hidden_size),
    }
    events: list[tuple[str, Path | None]] = []

    def load(path: Path):
        events.append(("load", path))
        return payloads[path]

    def cleanup(path: Path) -> None:
        events.append(("cleanup", path))

    def observe(operation):
        events.append(("observer-start", None))
        result = operation()
        events.append(("observer-end", None))
        return result

    monkeypatch.setattr("ling_teacher.validate_teacher_storage", lambda **_: None)
    clock = iter(float(value) for value in range(1_000))
    monkeypatch.setattr("ling_teacher.time.perf_counter", lambda: next(clock))
    teacher = LingTeacher(
        cfg,
        engine_factory=lambda **_: engine,
        artifact_loader=load,
        artifact_cleanup=cleanup,
        artifact_wall_observer=observe,
        storage_lease_factory=_FakeLease,
    )

    targets = teacher.collect([_Request((1, 2)), _Request((3, 4))])
    batch_timings = teacher.consume_batch_stage_timings()
    timings = teacher.consume_artifact_stage_timings()
    teacher.close()

    assert [target.token_ids.tolist() for target in targets] == [[1, 2], [3, 4]]
    assert events == [
        ("observer-start", None),
        ("load", paths[0]),
        ("load", paths[1]),
        ("cleanup", paths[0]),
        ("cleanup", paths[1]),
        ("observer-end", None),
    ]
    assert batch_timings.scheduler_sleep_wall_seconds > 0
    assert batch_timings.enqueue_wall_seconds > 0
    assert batch_timings.wake_wall_seconds > 0
    assert batch_timings.engine_wait_wall_seconds > 0
    assert timings.identity_wall_seconds > 0
    assert timings.load_wall_seconds > 0
    assert timings.validate_wall_seconds > 0
    assert timings.contract_wall_seconds > 0
    assert timings.finite_scan_wall_seconds > 0
    assert timings.cleanup_wall_seconds > 0
    assert timings.storage_validation_wall_seconds > 0
    with pytest.raises(RuntimeError, match="not available"):
        teacher.consume_batch_stage_timings()
    with pytest.raises(RuntimeError, match="not available"):
        teacher.consume_artifact_stage_timings()


def test_invalid_artifact_observer_fails_before_lease_or_engine_acquisition() -> None:
    cfg = load_config(CONFIG_PATH)
    events: list[str] = []

    def acquire_lease():
        events.append("lease")
        return _FakeLease()

    def build_engine(**_):
        events.append("engine")
        return _FakeEngine([])

    with pytest.raises(TypeError, match="artifact wall observer"):
        LingTeacher(
            cfg,
            engine_factory=build_engine,
            artifact_wall_observer=object(),  # type: ignore[arg-type]
            storage_lease_factory=acquire_lease,
        )

    assert events == []


def test_close_does_not_shutdown_engine_twice_when_lease_release_retries(
    monkeypatch,
) -> None:
    cfg = load_config(CONFIG_PATH)
    engine = _FakeEngine([])
    lease = _FailOnceLease()
    monkeypatch.setattr("ling_teacher.validate_teacher_storage", lambda **_: None)
    teacher = LingTeacher(
        cfg,
        engine_factory=lambda **_: engine,
        storage_lease_factory=lambda: lease,
    )

    with pytest.raises(RuntimeError, match="injected lease release failure"):
        teacher.close()
    teacher.close()

    assert engine.llm_engine.engine_core.shutdown_calls == [120]
    assert lease.release_calls == 2


def test_collect_failure_retains_all_artifacts_for_diagnosis(monkeypatch) -> None:
    cfg = load_config(CONFIG_PATH)
    paths = [
        LING_STORAGE_PATH / "request-a-a1b2c3d4.safetensors",
        LING_STORAGE_PATH / "request-b-b2c3d4e5.safetensors",
    ]
    engine = _FakeEngine(
        [_output((1, 2), paths[0]), _output((3, 4), paths[1])]
    )
    payloads = {
        paths[0]: _artifact((1, 2), hidden_size=cfg.teacher.hidden_size),
        paths[1]: _artifact((99, 4), hidden_size=cfg.teacher.hidden_size),
    }
    cleanup_calls: list[Path] = []
    lease = _FakeLease()
    monkeypatch.setattr("ling_teacher.validate_teacher_storage", lambda **_: None)
    teacher = LingTeacher(
        cfg,
        engine_factory=lambda **_: engine,
        artifact_loader=lambda path: payloads[path],
        artifact_cleanup=cleanup_calls.append,
        storage_lease_factory=lambda: lease,
    )

    with pytest.raises(RuntimeError, match="token_ids value drift"):
        teacher.collect([_Request((1, 2)), _Request((3, 4))])
    teacher.close()

    assert cleanup_calls == []
    assert lease.release_calls == 1


def test_duplicate_artifact_identity_is_fatal_before_any_load(monkeypatch) -> None:
    cfg = load_config(CONFIG_PATH)
    path = LING_STORAGE_PATH / "request-a-a1b2c3d4.safetensors"
    engine = _FakeEngine(
        [
            _output((1, 2), path, request_id="request-a"),
            _output((1, 2), path, request_id="request-a"),
        ]
    )
    load_calls: list[Path] = []
    monkeypatch.setattr("ling_teacher.validate_teacher_storage", lambda **_: None)
    teacher = LingTeacher(
        cfg,
        engine_factory=lambda **_: engine,
        artifact_loader=lambda artifact_path: load_calls.append(artifact_path),
        storage_lease_factory=_FakeLease,
    )

    with pytest.raises(RuntimeError, match="duplicate request ID"):
        teacher.collect([_Request((1, 2)), _Request((1, 2))])
    teacher.close()

    assert load_calls == []


def test_artifact_path_must_match_output_request_id(monkeypatch) -> None:
    cfg = load_config(CONFIG_PATH)
    path = LING_STORAGE_PATH / "wrong.safetensors"
    engine = _FakeEngine([_output((1, 2), path, request_id="request-a")])
    monkeypatch.setattr("ling_teacher.validate_teacher_storage", lambda **_: None)
    teacher = LingTeacher(
        cfg,
        engine_factory=lambda **_: engine,
        artifact_loader=lambda _: pytest.fail("artifact identity was not checked"),
        storage_lease_factory=_FakeLease,
    )

    with pytest.raises(RuntimeError, match="request ID/path drift"):
        teacher.collect([_Request((1, 2))])
    teacher.close()


@pytest.mark.parametrize(
    "filename",
    [
        "request-a.safetensors",
        "request-a-1234567.safetensors",
        "request-a-123456789.safetensors",
        "request-a-ABCDEF12.safetensors",
        "request-b-abcdef12.safetensors",
    ],
)
def test_artifact_path_requires_exact_internal_request_nonce(
    monkeypatch, filename: str
) -> None:
    cfg = load_config(CONFIG_PATH)
    path = LING_STORAGE_PATH / filename
    engine = _FakeEngine([_output((1, 2), path, request_id="request-a")])
    monkeypatch.setattr("ling_teacher.validate_teacher_storage", lambda **_: None)
    teacher = LingTeacher(
        cfg,
        engine_factory=lambda **_: engine,
        artifact_loader=lambda _: pytest.fail("artifact identity was not checked"),
        storage_lease_factory=_FakeLease,
    )

    with pytest.raises(RuntimeError, match="request ID/path drift"):
        teacher.collect([_Request((1, 2))])
    teacher.close()


def test_collect_rejects_total_window_and_vocab_drift_before_generate(
    monkeypatch,
) -> None:
    cfg = load_config(CONFIG_PATH)
    engine = _FakeEngine([])
    monkeypatch.setattr("ling_teacher.validate_teacher_storage", lambda **_: None)
    teacher = LingTeacher(
        cfg,
        engine_factory=lambda **_: engine,
        storage_lease_factory=_FakeLease,
    )

    with pytest.raises(ValueError, match="total token count"):
        teacher.collect([_Request((1,) * 5_000), _Request((2,) * 4_000)])
    with pytest.raises(TypeError, match="invalid token IDs"):
        teacher.collect([_Request((cfg.teacher.vocab_size,))])
    teacher.close()

    assert engine.prompts is None


def test_engine_init_failure_releases_exclusive_storage_lease(monkeypatch) -> None:
    cfg = load_config(CONFIG_PATH)
    lease = _FakeLease()
    monkeypatch.setattr("ling_teacher.validate_teacher_storage", lambda **_: None)

    def fail_engine(**_):
        raise RuntimeError("engine init failed")

    with pytest.raises(RuntimeError, match="engine init failed"):
        LingTeacher(
            cfg,
            engine_factory=fail_engine,
            storage_lease_factory=lambda: lease,
        )

    assert lease.release_calls == 1


def test_storage_lease_rejects_concurrent_teacher(tmp_path, monkeypatch) -> None:
    lease_path = tmp_path / "teacher.lease"
    monkeypatch.setattr("ling_teacher.LING_STORAGE_LEASE_PATH", lease_path)
    first = acquire_teacher_storage_lease()

    with pytest.raises(RuntimeError, match="already owned"):
        acquire_teacher_storage_lease()

    first.release()
    second = acquire_teacher_storage_lease()
    second.release()


def test_teacher_storage_requires_owner_private_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = tmp_path / "teacher"
    storage.mkdir(mode=0o755)
    storage.chmod(0o755)
    monkeypatch.setattr(teacher_runtime, "LING_STORAGE_PATH", storage)

    with pytest.raises(RuntimeError, match="owner-private"):
        teacher_runtime.validate_teacher_storage(
            require_empty=True,
            min_free_bytes=1,
        )


def _write_secure_artifact(storage: Path, name: str) -> Path:
    path = storage / name
    path.write_bytes(save(_artifact((7, 8))))
    path.chmod(0o600)
    lock_path = path.with_name(path.name + ".lock")
    lock_path.write_bytes(b"")
    lock_path.chmod(0o600)
    return path


def test_artifact_load_cleanup_is_bound_to_opened_inodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = tmp_path / "teacher"
    storage.mkdir(mode=0o700)
    monkeypatch.setattr(teacher_runtime, "LING_STORAGE_PATH", storage)
    path = _write_secure_artifact(storage, "request-a-1234abcd.safetensors")

    payload = teacher_runtime._load_hidden_artifact(path)
    assert set(payload) == {"hidden_states", "token_ids"}

    path.unlink()
    path.write_bytes(save(_artifact((9, 10))))
    path.chmod(0o600)
    with pytest.raises(RuntimeError, match="inode changed"):
        teacher_runtime._cleanup_hidden_artifact(path)
    assert path.is_file()
    replacement = load_file(path, device="cpu")
    assert replacement["token_ids"].tolist() == [9, 10]


def test_artifact_loader_uses_inode_bound_proc_fd_mmap_without_aggregate_copy() -> None:
    source = inspect.getsource(teacher_runtime._load_hidden_artifact)

    assert "load_file" in source
    assert 'f"/proc/self/fd/{artifact_descriptor}"' in source
    assert "bytearray" not in source
    assert "bytes(payload)" not in source
    assert "os.read(" not in source


def test_artifact_load_rejects_symlink_without_following_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = tmp_path / "teacher"
    storage.mkdir(mode=0o700)
    monkeypatch.setattr(teacher_runtime, "LING_STORAGE_PATH", storage)
    target = tmp_path / "outside.safetensors"
    target.write_bytes(save(_artifact((7, 8))))
    path = storage / "request-a-1234abcd.safetensors"
    path.symlink_to(target)
    lock_path = path.with_name(path.name + ".lock")
    lock_path.write_bytes(b"")
    lock_path.chmod(0o600)

    with pytest.raises(RuntimeError, match="securely open"):
        teacher_runtime._load_hidden_artifact(path)
