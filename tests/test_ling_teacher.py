from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ling_contract import load_config
from ling_teacher import (
    LING_AUX_LAYERS,
    LING_STORAGE_PATH,
    LingTeacher,
    acquire_teacher_storage_lease,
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

    kwargs = build_teacher_engine_kwargs(cfg)

    assert kwargs["model"] == str(cfg.teacher.path)
    assert kwargs["tensor_parallel_size"] == 1
    assert kwargs["pipeline_parallel_size"] == 1
    assert kwargs["quantization"] == "fp8"
    assert kwargs["enforce_eager"] is True
    assert kwargs["enable_prefix_caching"] is False
    assert kwargs["enable_chunked_prefill"] is False
    assert kwargs["max_model_len"] == 8_193
    assert kwargs["max_num_batched_tokens"] == 8_193
    assert kwargs["gpu_memory_utilization"] == 0.35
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


def test_long_teacher_engine_covers_complete_deferred_trajectory() -> None:
    cfg = load_config(CONFIG_PATH)

    kwargs = build_teacher_engine_kwargs(
        cfg,
        max_request_tokens=cfg.schedule.deferred_max_tokens,
    )

    assert kwargs["max_model_len"] == 131_073
    assert kwargs["max_num_batched_tokens"] == 131_073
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
        self.llm_engine = SimpleNamespace(engine_core=_FakeCore())

    def generate(self, prompts, sampling_params, *, use_tqdm):
        assert use_tqdm is False
        self.prompts = prompts
        self.sampling_params = sampling_params
        return self.outputs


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
    teacher = LingTeacher(
        cfg,
        engine_factory=lambda **_: engine,
        artifact_loader=load,
        artifact_cleanup=cleanup,
        artifact_wall_observer=observe,
        storage_lease_factory=_FakeLease,
    )

    targets = teacher.collect([_Request((1, 2)), _Request((3, 4))])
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
