from __future__ import annotations

import dataclasses
import hashlib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import benchmark_ling_teacher_prefill as benchmark
from benchmark_ling_teacher_prefill import LingTeacherWorkerExtension
from ling_contract import load_config
from ling_pinned_connector import (
    PINNED_REQUEST_LENGTHS,
    LingPinnedConnectorMetadata,
    LingPinnedTargetConnector,
    PendingPinnedSave,
    PinnedConnectorConfig,
    PinnedSpanTransferArm,
    PinnedTransferArm,
    match_pinned_requests,
    token_ids_digest,
)
from ling_target_fifo import SharedPinnedStagingRegion
from ling_teacher import (
    COMPILE_ONLY,
    LingPinnedTeacher,
    build_fifo_teacher_engine_kwargs,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole


CONFIG_PATH = Path("configs/ling_router_distillation.json")


def _tokens(length: int, offset: int) -> torch.Tensor:
    return torch.arange(offset, offset + length, dtype=torch.int64)


def _config_payload() -> tuple[SharedPinnedStagingRegion, dict[str, object]]:
    region = SharedPinnedStagingRegion.create(producer_id=1)
    payload = {
        "schema_version": 1,
        "producer_id": 1,
        "staging_descriptor": dataclasses.asdict(region.descriptor),
        "h2d_done_ipc_handles": ["01" * 64, "02" * 64],
    }
    return region, payload


def test_pinned_connector_config_binds_exact_descriptor_and_two_ipc_events() -> None:
    region, payload = _config_payload()
    try:
        config = PinnedConnectorConfig.from_extra_config(payload)
        assert config.producer_id == 1
        assert config.staging_descriptor == region.descriptor
        assert config.h2d_done_ipc_handles == (bytes([1]) * 64, bytes([2]) * 64)
        assert config.to_extra_config() == payload
    finally:
        region.close()


@pytest.mark.parametrize(
    "mutation,pattern",
    [
        ({"shared_storage_path": "/dev/shm/ling-router-teacher"}, "schema"),
        ({"h2d_done_ipc_handles": ["01" * 64]}, "exactly two"),
        ({"h2d_done_ipc_handles": ["zz" * 64, "02" * 64]}, "IPC handle"),
        ({"producer_id": 2}, "producer"),
    ],
)
def test_pinned_connector_config_rejects_fallback_or_identity_drift(
    mutation: dict[str, object],
    pattern: str,
) -> None:
    region, payload = _config_payload()
    try:
        payload.update(mutation)
        with pytest.raises((TypeError, ValueError, RuntimeError), match=pattern):
            PinnedConnectorConfig.from_extra_config(payload)
    finally:
        region.close()


def test_pinned_transfer_arm_locks_double_buffer_epoch_and_exact_schedule() -> None:
    requests = tuple(
        _tokens(length, index * 10_000)
        for index, length in enumerate(PINNED_REQUEST_LENGTHS)
    )
    digests = tuple(token_ids_digest(value) for value in requests)
    combined = hashlib.sha256()
    for value in requests:
        combined.update(memoryview(value.numpy()))
    arm = PinnedTransferArm(
        batch_id=17,
        generation=4,
        producer_id=1,
        transfer_sequence=9,
        buffer_index=1,
        request_lengths=PINNED_REQUEST_LENGTHS,
        request_token_digests=digests,
        token_digest=combined.hexdigest(),
    )
    assert PinnedTransferArm.from_mapping(arm.to_mapping()) == arm

    with pytest.raises(ValueError, match="buffer"):
        dataclasses.replace(arm, buffer_index=0)
    with pytest.raises(ValueError, match="schedule"):
        dataclasses.replace(arm, request_lengths=(8192,))


def test_pinned_span_arm_binds_prefix_destination_and_physical_batch() -> None:
    real = _tokens(4498, 100)
    padded = torch.cat(
        (real, torch.full((8192 - real.numel(),), 1, dtype=torch.int64))
    )
    arm = PinnedSpanTransferArm.for_tokens(
        batch_id=12,
        generation=3,
        producer_id=0,
        transfer_sequence=17,
        batch_sequence=4,
        span_index=2,
        span_count=5,
        destination_offset=1234,
        real_token_ids=real,
        padded_token_ids=padded,
        batch_token_digest="f" * 64,
    )
    assert arm.buffer_index == 0
    assert arm.real_tokens == 4498
    assert arm.final_span is False
    assert PinnedSpanTransferArm.from_mapping(arm.to_mapping()) == arm
    with pytest.raises(ValueError, match="destination"):
        dataclasses.replace(arm, destination_offset=4000)


def test_request_matching_restores_arm_order_from_worker_arrival_order() -> None:
    ordered = tuple(
        _tokens(length, index * 10_000)
        for index, length in enumerate(PINNED_REQUEST_LENGTHS)
    )
    arm = PinnedTransferArm.for_token_ids(
        batch_id=8,
        generation=2,
        producer_id=0,
        transfer_sequence=4,
        request_token_ids=ordered,
    )
    pending = (
        ("req-c", ordered[2]),
        ("req-a", ordered[0]),
        ("req-d", ordered[3]),
        ("req-b", ordered[1]),
    )

    assert tuple(item[0] for item in match_pinned_requests(pending, arm)) == (
        "req-a",
        "req-b",
        "req-c",
        "req-d",
    )


def test_request_matching_rejects_missing_duplicate_or_mutated_tokens() -> None:
    ordered = tuple(
        _tokens(length, index * 10_000)
        for index, length in enumerate(PINNED_REQUEST_LENGTHS)
    )
    arm = PinnedTransferArm.for_token_ids(
        batch_id=8,
        generation=2,
        producer_id=0,
        transfer_sequence=4,
        request_token_ids=ordered,
    )
    with pytest.raises(RuntimeError, match="request count"):
        match_pinned_requests((("req-a", ordered[0]),), arm)
    with pytest.raises(RuntimeError, match="duplicate request"):
        match_pinned_requests(
            tuple(("same", value) for value in ordered),
            arm,
        )
    mutated = list(ordered)
    mutated[2] = mutated[2].clone()
    mutated[2][0] += 1
    with pytest.raises(RuntimeError, match="token identity"):
        match_pinned_requests(
            tuple((f"req-{index}", value) for index, value in enumerate(mutated)),
            arm,
        )


def test_vllm_external_factory_resolves_only_the_pinned_connector_class() -> None:
    transfer = SimpleNamespace(
        kv_connector="LingPinnedTargetConnector",
        kv_connector_module_path="ling_pinned_connector",
    )
    assert KVConnectorFactory.get_connector_class(transfer) is LingPinnedTargetConnector
    assert not LingPinnedTargetConnector.requires_piecewise_for_cudagraph({})


def test_fifo_teacher_engine_kwargs_replace_all_file_transport_fields() -> None:
    region, payload = _config_payload()
    try:
        connector_config = PinnedConnectorConfig.from_extra_config(payload)
        kwargs = build_fifo_teacher_engine_kwargs(
            load_config(CONFIG_PATH),
            connector_config=connector_config,
            mode=COMPILE_ONLY,
        )
        transfer = kwargs["kv_transfer_config"]
        assert transfer == {
            "kv_connector": "LingPinnedTargetConnector",
            "kv_connector_module_path": "ling_pinned_connector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {
                "ling_pinned_target": connector_config.to_extra_config(),
                "enable_cross_layers_blocks": True,
            },
        }
        serialized = repr(kwargs).lower()
        for forbidden in (
            "shared_storage_path",
            "safetensors",
            "synchronization_lock",
            "writer_threads",
            "/dev/shm",
        ):
            assert forbidden not in serialized
        assert kwargs["compilation_config"]["compile_sizes"] == [8192]
        assert kwargs["max_num_batched_tokens"] == 8192
    finally:
        region.close()


def test_fifo_teacher_engine_kwargs_reject_wrong_connector_type() -> None:
    with pytest.raises(TypeError, match="PinnedConnectorConfig"):
        build_fifo_teacher_engine_kwargs(
            load_config(CONFIG_PATH),
            connector_config=object(),  # type: ignore[arg-type]
            mode=COMPILE_ONLY,
        )


def test_worker_extension_pinned_rpc_delegates_to_exact_connector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = object.__new__(LingPinnedTargetConnector)
    handshake = Mock(return_value={"schema_version": 1})
    arm = Mock(return_value=None)
    receipt = Mock(return_value={"schema_version": 1, "arm": {}, "request_ids": []})
    ready = Mock(return_value=True)
    connector.pinned_handshake = handshake  # type: ignore[method-assign]
    connector.arm_pinned_batch = arm  # type: ignore[method-assign]
    connector.consume_pinned_receipt = receipt  # type: ignore[method-assign]
    connector.pinned_receipt_ready = ready  # type: ignore[method-assign]
    monkeypatch.setattr(benchmark, "_ling_teacher_pinned_connector", lambda: connector)
    worker = object()

    assert LingTeacherWorkerExtension.ling_teacher_pinned_handshake(worker) == {
        "schema_version": 1
    }
    raw_arm = {"batch_id": 7}
    assert LingTeacherWorkerExtension.ling_teacher_arm_pinned_batch(worker, raw_arm) is None
    assert LingTeacherWorkerExtension.ling_teacher_consume_pinned_receipt(worker) == {
        "schema_version": 1,
        "arm": {},
        "request_ids": [],
    }
    assert LingTeacherWorkerExtension.ling_teacher_pinned_receipt_ready(worker) is True
    handshake.assert_called_once_with()
    arm.assert_called_once_with(raw_arm)
    receipt.assert_called_once_with()
    ready.assert_called_once_with()


def test_worker_extension_pinned_rpc_rejects_any_other_connector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "vllm.distributed.kv_transfer.get_kv_transfer_group",
        lambda: object(),
    )
    with pytest.raises(RuntimeError, match="connector type drift"):
        benchmark._ling_teacher_pinned_connector()


class _PinnedCore:
    def __init__(self) -> None:
        self.shutdown_calls: list[float | None] = []

    def shutdown(self, timeout: float | None = None) -> None:
        self.shutdown_calls.append(timeout)


class _PinnedLLMEngine:
    def __init__(self) -> None:
        self.engine_core = _PinnedCore()
        self.step_calls = 0

    def step(self):
        self.step_calls += 1
        return []


class _PinnedEngine:
    def __init__(self, token_ids: tuple[torch.Tensor, ...], arm: PinnedTransferArm) -> None:
        self.token_ids = token_ids
        self.arm = arm
        self.calls: list[tuple[object, ...]] = []
        self.llm_engine = _PinnedLLMEngine()

    def collective_rpc(self, method: str, *, args=(), timeout=None):
        self.calls.append(("rpc", method, args, timeout))
        if method == "ling_teacher_pinned_handshake":
            return [
                {
                    "schema_version": 1,
                    "producer_id": 1,
                    "d2h_ready_ipc_handles": ["a0" * 64, "a1" * 64],
                }
            ]
        if method == "ling_teacher_arm_pinned_batch":
            assert args == (self.arm.to_mapping(),)
            return [None]
        if method == "ling_teacher_consume_pinned_receipt":
            assert self.llm_engine.step_calls == 2
            return [_receipt_for_engine(self.arm)]
        if method == "ling_teacher_pinned_receipt_ready":
            return [self.llm_engine.step_calls >= 2]
        if method == "ling_teacher_arm_pinned_runtime_baseline":
            return [{"graph_breaks": 3, "recompiles": 0}]
        if method == "ling_teacher_runtime_evidence":
            return [{"listener": {"hits": 25, "misses": 0}}]
        raise AssertionError(f"unexpected RPC {method}")

    def sleep(self, *, level: int, mode: str) -> None:
        self.calls.append(("sleep", level, mode))

    def enqueue(self, prompts, sampling_params, *, use_tqdm: bool):
        self.calls.append(("enqueue", len(prompts), use_tqdm))
        return [f"request-{index}" for index in range(4)]

    def wake_up(self, *, tags) -> None:
        self.calls.append(("wake", tuple(tags)))

    def wait_for_completion(self, *, use_tqdm: bool):
        self.calls.append(("wait", use_tqdm))
        return [
            SimpleNamespace(
                request_id=f"request-{index}",
                prompt_token_ids=value.tolist(),
                kv_transfer_params={"ling_pinned_target": {"schema_version": 1}},
            )
            for index, value in enumerate(self.token_ids)
        ]


def _receipt_for_engine(arm: PinnedTransferArm) -> dict[str, object]:
    return {
        "schema_version": 1,
        "arm": arm.to_mapping(),
        "request_ids": [f"request-{index}-internal" for index in range(4)],
    }


def test_pinned_teacher_arms_before_enqueue_and_returns_only_transfer_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    region, payload = _config_payload()
    config = PinnedConnectorConfig.from_extra_config(payload)
    token_ids = tuple(
        _tokens(length, index * 10_000)
        for index, length in enumerate(PINNED_REQUEST_LENGTHS)
    )
    arm = PinnedTransferArm.for_token_ids(
        batch_id=3,
        generation=0,
        producer_id=1,
        transfer_sequence=0,
        request_token_ids=token_ids,
    )
    engine = _PinnedEngine(token_ids, arm)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    try:
        teacher = LingPinnedTeacher(
            load_config(CONFIG_PATH),
            connector_config=config,
            engine_factory=lambda **kwargs: engine,
        )
        assert teacher.handshake == {
            "schema_version": 1,
            "producer_id": 1,
            "d2h_ready_ipc_handles": ["a0" * 64, "a1" * 64],
        }
        receipt = teacher.collect(
            arm,
            tuple(SimpleNamespace(token_ids=tuple(value.tolist())) for value in token_ids),
        )
        assert receipt == _receipt_for_engine(arm)
        arm_call = engine.calls.index(
            ("rpc", "ling_teacher_arm_pinned_batch", (arm.to_mapping(),), 120)
        )
        enqueue_call = next(
            index for index, call in enumerate(engine.calls) if call[0] == "enqueue"
        )
        assert arm_call < enqueue_call
        assert engine.llm_engine.step_calls == 2
        assert "safetensors" not in repr(receipt).lower()
        assert teacher.arm_runtime_baseline() == {
            "graph_breaks": 3,
            "recompiles": 0,
        }
        assert teacher.runtime_evidence() == {
            "listener": {"hits": 25, "misses": 0}
        }
        teacher.close()
        assert engine.llm_engine.engine_core.shutdown_calls == [120]
    finally:
        region.close()


def test_pinned_teacher_requires_uniprocess_vllm_before_engine_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    region, payload = _config_payload()
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)
    constructed = False

    def factory(**kwargs):
        nonlocal constructed
        constructed = True
        return object()

    try:
        with pytest.raises(RuntimeError, match="VLLM_ENABLE_V1_MULTIPROCESSING"):
            LingPinnedTeacher(
                load_config(CONFIG_PATH),
                connector_config=PinnedConnectorConfig.from_extra_config(payload),
                engine_factory=factory,
            )
        assert constructed is False
    finally:
        region.close()


def test_pinned_teacher_forwards_cache_preparation_attestation_to_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    region, payload = _config_payload()
    connector = PinnedConnectorConfig.from_extra_config(payload)
    token_ids = tuple(
        _tokens(length, index * 10_000)
        for index, length in enumerate(PINNED_REQUEST_LENGTHS)
    )
    arm = PinnedTransferArm.for_token_ids(
        batch_id=0,
        generation=0,
        producer_id=1,
        transfer_sequence=0,
        request_token_ids=token_ids,
    )
    engine = _PinnedEngine(token_ids, arm)
    observed: list[dict[str, object]] = []
    attestation = "ling-teacher-prep-v1:" + "a" * 64 + ":" + "b" * 64
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    def factory(**kwargs):
        observed.append(kwargs)
        return engine

    try:
        teacher = LingPinnedTeacher(
            load_config(CONFIG_PATH),
            connector_config=connector,
            cache_preparation_attestation=attestation,
            engine_factory=factory,
        )
        assert observed[0]["cache_preparation_attestation"] == attestation
        teacher.close()
    finally:
        region.close()


class _TransferConfig:
    is_kv_producer = True

    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def get_from_extra_config(self, name: str, default: object) -> object:
        if name == "ling_pinned_target":
            return self.payload
        if name == "enable_cross_layers_blocks":
            return True
        return default


def _scheduler_connector() -> tuple[
    SharedPinnedStagingRegion,
    LingPinnedTargetConnector,
]:
    region, payload = _config_payload()
    config = SimpleNamespace(
        kv_transfer_config=_TransferConfig(payload),
        cache_config=SimpleNamespace(block_size=16),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    eagle_aux_hidden_state_layer_ids=list(range(13))
                )
            )
        ),
    )
    connector = LingPinnedTargetConnector(
        config,
        KVConnectorRole.SCHEDULER,
        None,
    )
    return region, connector


def _worker_connector() -> tuple[
    SharedPinnedStagingRegion,
    LingPinnedTargetConnector,
]:
    region, payload = _config_payload()
    config = SimpleNamespace(
        kv_transfer_config=_TransferConfig(payload),
        cache_config=SimpleNamespace(block_size=16),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    eagle_aux_hidden_state_layer_ids=list(range(13))
                )
            )
        ),
    )
    connector = LingPinnedTargetConnector(config, KVConnectorRole.WORKER, None)
    return region, connector


def test_scheduler_emits_only_pinned_metadata_and_no_artifact_path() -> None:
    region, connector = _scheduler_connector()
    try:
        request = SimpleNamespace(
            request_id="request-0",
            kv_transfer_params={},
            prompt_token_ids=list(range(4096)),
            all_token_ids=list(range(4096)),
        )
        delay, params = connector.request_finished_all_groups(
            request,
            ([3, 4],),
        )
        assert delay is True
        assert params == {"ling_pinned_target": {"schema_version": 1}}
        assert "path" not in repr(params).lower()

        metadata = connector.build_connector_meta(SimpleNamespace())
        assert isinstance(metadata, LingPinnedConnectorMetadata)
        assert len(metadata.pending_saves) == 1
        pending = metadata.pending_saves[0]
        assert pending.req_id == "request-0"
        assert pending.block_ids == [3, 4]
        assert torch.equal(pending.token_ids, torch.arange(4096, dtype=torch.int64))
        assert connector.build_connector_meta(SimpleNamespace()).pending_saves == []
    finally:
        connector.shutdown()
        region.close()


def test_scheduler_rejects_custom_transfer_params_and_wrong_hma_groups() -> None:
    region, connector = _scheduler_connector()
    try:
        request = SimpleNamespace(
            request_id="request-0",
            kv_transfer_params={"hidden_states_path": "/tmp/fallback"},
            prompt_token_ids=list(range(4096)),
            all_token_ids=list(range(4096)),
        )
        with pytest.raises(RuntimeError, match="transfer params"):
            connector.request_finished_all_groups(request, ([3, 4],))
        request.kv_transfer_params = {}
        with pytest.raises(RuntimeError, match="cache groups"):
            connector.request_finished_all_groups(request, ([3], [4]))
    finally:
        connector.shutdown()
        region.close()


class _FakeSharedRegion:
    def __init__(self) -> None:
        self.buffers = (object(), object())
        self.registered: list[str] = []
        self.closed = False

    def register_cuda(self, device: str) -> None:
        self.registered.append(device)

    def close(self) -> None:
        self.closed = True


class _FakeEvent:
    created: list["_FakeEvent"] = []
    imported: list[tuple[object, bytes]] = []

    def __init__(self, *, interprocess: bool = False) -> None:
        if not interprocess:
            raise RuntimeError("event must be interprocess")
        self.index = len(self.created)
        self.created.append(self)

    @classmethod
    def from_ipc_handle(cls, device: object, handle: bytes) -> "_FakeEvent":
        cls.imported.append((device, handle))
        value = object.__new__(cls)
        value.index = -1
        return value

    def ipc_handle(self) -> bytes:
        return bytes([0xA0 + self.index]) * 64


class _QueryEvent:
    def __init__(self) -> None:
        self.complete = False
        self.synchronize_calls = 0

    def query(self) -> bool:
        return self.complete

    def synchronize(self) -> None:
        self.synchronize_calls += 1
        self.complete = True


class _RecordingStream:
    def __init__(self) -> None:
        self.waited: list[object] = []

    def wait_event(self, event: object) -> None:
        self.waited.append(event)


class _RecordingEvent:
    def __init__(self) -> None:
        self.recorded_on: list[object] = []

    def record(self, stream: object) -> None:
        self.recorded_on.append(stream)

    def query(self) -> bool:
        return False


def test_worker_opens_and_registers_shared_region_and_exchanges_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, connector = _worker_connector()
    fake_region = _FakeSharedRegion()
    _FakeEvent.created = []
    _FakeEvent.imported = []
    monkeypatch.setattr(
        "ling_pinned_connector.SharedPinnedStagingRegion.open_inherited",
        lambda ignored: fake_region,
    )
    monkeypatch.setattr("ling_pinned_connector.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        "ling_pinned_connector.get_layers_from_vllm_config",
        lambda *args, **kwargs: {"cache.only": object()},
    )
    monkeypatch.setattr("ling_pinned_connector.torch.cuda.Event", _FakeEvent)
    monkeypatch.setattr(
        "ling_pinned_connector.torch.cuda.Stream",
        lambda **kwargs: ("stream", kwargs),
    )
    kv_cache = Mock(spec=torch.Tensor)
    kv_cache.shape = (2, 16, 13, 1536)
    kv_cache.ndim = 4
    kv_cache.dtype = torch.bfloat16
    kv_cache.device = torch.device("cuda:0")
    try:
        connector.register_kv_caches({"cache.only": kv_cache})
        assert fake_region.registered == ["cuda:0"]
        assert _FakeEvent.imported == [
            (0, bytes([1]) * 64),
            (0, bytes([2]) * 64),
        ]
        assert connector.pinned_handshake() == {
            "schema_version": 1,
            "producer_id": 1,
            "d2h_ready_ipc_handles": ["a0" * 64, "a1" * 64],
        }
    finally:
        connector.shutdown()
        owner.close()
    assert fake_region.closed


def test_worker_arm_pending_transfer_completion_and_receipt_are_single_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, connector = _worker_connector()
    fake_region = _FakeSharedRegion()
    _FakeEvent.created = []
    _FakeEvent.imported = []
    monkeypatch.setattr(
        "ling_pinned_connector.SharedPinnedStagingRegion.open_inherited",
        lambda ignored: fake_region,
    )
    monkeypatch.setattr("ling_pinned_connector.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        "ling_pinned_connector.get_layers_from_vllm_config",
        lambda *args, **kwargs: {"cache.only": object()},
    )
    monkeypatch.setattr("ling_pinned_connector.torch.cuda.Event", _FakeEvent)
    monkeypatch.setattr("ling_pinned_connector.torch.cuda.Stream", lambda **kwargs: object())
    kv_cache = Mock(spec=torch.Tensor)
    kv_cache.shape = (2, 16, 13, 1536)
    kv_cache.ndim = 4
    kv_cache.dtype = torch.bfloat16
    kv_cache.device = torch.device("cuda:0")
    connector.register_kv_caches({"cache.only": kv_cache})

    token_ids = tuple(
        _tokens(length, index * 10_000)
        for index, length in enumerate(PINNED_REQUEST_LENGTHS)
    )
    arm = PinnedTransferArm.for_token_ids(
        batch_id=22,
        generation=5,
        producer_id=1,
        transfer_sequence=0,
        request_token_ids=token_ids,
    )
    event = _QueryEvent()
    observed: list[tuple[tuple[str, ...], PinnedTransferArm]] = []

    def start_transfer(
        ordered: tuple[object, ...],
        expected_arm: PinnedTransferArm,
    ) -> _QueryEvent:
        observed.append((tuple(item.req_id for item in ordered), expected_arm))
        return event

    monkeypatch.setattr(connector, "_start_pinned_transfer", start_transfer)
    connector.arm_pinned_batch(arm.to_mapping())
    with pytest.raises(RuntimeError, match="already armed"):
        connector.arm_pinned_batch(arm.to_mapping())

    pending = [
        PendingPinnedSave(req_id="req-c", token_ids=token_ids[2], block_ids=[2]),
        PendingPinnedSave(req_id="req-a", token_ids=token_ids[0], block_ids=[0]),
        PendingPinnedSave(req_id="req-d", token_ids=token_ids[3], block_ids=[3]),
        PendingPinnedSave(req_id="req-b", token_ids=token_ids[1], block_ids=[1]),
    ]
    connector.bind_connector_metadata(
        LingPinnedConnectorMetadata(pending_saves=pending)  # type: ignore[arg-type]
    )
    request_ids = {item.req_id for item in pending}
    try:
        assert connector.get_finished(request_ids) == (None, None)
        assert observed == [(('req-a', 'req-b', 'req-c', 'req-d'), arm)]
        assert connector.pinned_receipt_ready() is False
        with pytest.raises(RuntimeError, match="unavailable"):
            connector.consume_pinned_receipt()
        event.complete = True
        assert connector.get_finished(request_ids) == (request_ids, None)
        assert connector.pinned_receipt_ready() is True
        receipt = connector.consume_pinned_receipt()
        assert event.synchronize_calls == 0
        assert receipt == {
            "schema_version": 1,
            "arm": arm.to_mapping(),
            "request_ids": ["req-a", "req-b", "req-c", "req-d"],
        }
        with pytest.raises(RuntimeError, match="unavailable"):
            connector.consume_pinned_receipt()
    finally:
        connector.clear_connector_metadata()
        connector.shutdown()
        owner.close()


def test_worker_aggregates_padded_spans_with_strict_batch_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, connector = _worker_connector()
    connector._shared_region = SimpleNamespace(buffers=(object(), object()))  # type: ignore[assignment]
    real0 = _tokens(4498, 100)
    real1 = _tokens(2000, 20_000)
    padded0 = torch.cat((real0, torch.ones(8192 - real0.numel(), dtype=torch.int64)))
    padded1 = torch.cat((real1, torch.ones(8192 - real1.numel(), dtype=torch.int64)))
    arms = (
        PinnedSpanTransferArm.for_tokens(
            batch_id=5,
            generation=2,
            producer_id=1,
            transfer_sequence=0,
            batch_sequence=0,
            span_index=0,
            span_count=2,
            destination_offset=0,
            real_token_ids=real0,
            padded_token_ids=padded0,
            batch_token_digest="b" * 64,
        ),
        PinnedSpanTransferArm.for_tokens(
            batch_id=5,
            generation=2,
            producer_id=1,
            transfer_sequence=1,
            batch_sequence=0,
            span_index=1,
            span_count=2,
            destination_offset=4498,
            real_token_ids=real1,
            padded_token_ids=padded1,
            batch_token_digest="b" * 64,
        ),
    )
    events = [_QueryEvent(), _QueryEvent()]
    observed: list[tuple[str, int]] = []

    def start(pending, arm):
        observed.append((pending.req_id, arm.span_index))
        return events[arm.span_index]

    monkeypatch.setattr(connector, "_start_pinned_span_transfer", start)
    try:
        for index, (arm, padded) in enumerate(zip(arms, (padded0, padded1), strict=True)):
            connector.arm_pinned_span(arm.to_mapping())
            pending = PendingPinnedSave(f"span-{index}", padded, [index])
            connector.bind_connector_metadata(
                LingPinnedConnectorMetadata(pending_saves=[pending])
            )
            assert connector.get_finished({pending.req_id}) == (None, None)
            events[index].complete = True
            assert connector.get_finished({pending.req_id}) == ({pending.req_id}, None)
            assert connector.consume_pinned_receipt() == {
                "schema_version": 1,
                "arm": arm.to_mapping(),
                "request_ids": [pending.req_id],
            }
            connector.clear_connector_metadata()
        assert observed == [("span-0", 0), ("span-1", 1)]
    finally:
        connector._shared_region = None
        connector.shutdown()
        owner.close()


def test_cuda_packing_reuses_only_after_h2d_ack_and_records_d2h_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, connector = _worker_connector()
    stream = _RecordingStream()
    h2d_events = (object(), object())
    d2h_events = (_RecordingEvent(), _RecordingEvent())
    ready = object()
    connector._shared_region = SimpleNamespace(buffers=("buffer-0", "buffer-1"))  # type: ignore[assignment]
    connector._copy_stream = stream
    connector._h2d_done_events = h2d_events
    connector._d2h_ready_events = d2h_events
    connector._kv_cache = object()  # type: ignore[assignment]
    monkeypatch.setattr(connector, "_record_default_ready_event", lambda: ready)
    extracted: list[str] = []
    copied: list[tuple[object, object, int, int]] = []

    def extract(pending: PendingPinnedSave) -> str:
        extracted.append(pending.req_id)
        return f"hidden-{pending.req_id}"

    def copy(
        staging: object,
        hidden: object,
        *,
        offset: int,
        length: int,
    ) -> None:
        copied.append((staging, hidden, offset, length))

    monkeypatch.setattr(connector, "_extract_request_hidden", extract)
    monkeypatch.setattr(connector, "_copy_request_hidden", copy)
    monkeypatch.setattr("ling_pinned_connector.torch.cuda.stream", lambda ignored: nullcontext())
    tokens = tuple(
        _tokens(length, index * 10_000)
        for index, length in enumerate(PINNED_REQUEST_LENGTHS)
    )
    arm = PinnedTransferArm.for_token_ids(
        batch_id=4,
        generation=0,
        producer_id=1,
        transfer_sequence=2,
        request_token_ids=tokens,
    )
    pending = tuple(
        PendingPinnedSave(f"req-{index}", token_ids, [index])
        for index, token_ids in enumerate(tokens)
    )
    try:
        assert connector._start_pinned_transfer(pending, arm) is d2h_events[0]
        assert stream.waited == [h2d_events[0], ready]
        assert extracted == ["req-0", "req-1", "req-2", "req-3"]
        assert copied == [
            ("buffer-0", "hidden-req-0", 0, 4096),
            ("buffer-0", "hidden-req-1", 4096, 2048),
            ("buffer-0", "hidden-req-2", 6144, 1024),
            ("buffer-0", "hidden-req-3", 7168, 1024),
        ]
        assert d2h_events[0].recorded_on == [stream]
        assert d2h_events[1].recorded_on == []
    finally:
        connector._shared_region = None
        connector._copy_stream = None
        connector._h2d_done_events = None
        connector._d2h_ready_events = None
        connector._kv_cache = None
        connector.shutdown()
        owner.close()
