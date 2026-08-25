from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ling_contract import load_config
from ling_pinned_connector import PinnedSpanTransferArm, token_ids_digest
from ling_pinned_pipeline import PinnedCudaProducerTransport
from ling_pinned_training import LingPinnedTeacherFleet
from ling_target_fifo import TARGET_SHAPE
from ling_teacher import (
    LING_TEACHER_CACHE_PREPARATION_MARKER,
    build_teacher_cache_preparation_attestation,
)
from ling_teacher_producer import (
    PinnedTeacherProducerProcess,
    create_teacher_cache_layout,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/ling_router_distillation.json"
RUNTIME_RECEIPT = ROOT / ".venv/ling-runtime.json"
TEACHER_UUID = "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a"
ADA_UUID = "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9"
pytestmark = pytest.mark.cuda


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _tensor_digest(tensor: torch.Tensor) -> str:
    host_bytes = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(host_bytes)).hexdigest()


def _cache_manifest(cache_root: Path) -> tuple[tuple[str, int, str], ...]:
    result: list[tuple[str, int, str]] = []
    for path in sorted(cache_root.rglob("*")):
        metadata = os.lstat(path)
        if stat.S_ISLNK(metadata.st_mode):
            raise RuntimeError(f"Ling pinned cache contains a symlink: {path}")
        if stat.S_ISREG(metadata.st_mode):
            result.append((str(path.relative_to(cache_root)), metadata.st_size, _sha256(path)))
        elif not stat.S_ISDIR(metadata.st_mode):
            raise RuntimeError(f"Ling pinned cache contains an unsupported inode: {path}")
    if not result:
        raise RuntimeError("Ling pinned cache manifest is empty")
    return tuple(result)


def _arm(*, sequence: int, tokens: torch.Tensor) -> PinnedSpanTransferArm:
    digest = token_ids_digest(tokens)
    return PinnedSpanTransferArm.for_tokens(
        batch_id=sequence,
        generation=0,
        producer_id=0,
        transfer_sequence=sequence,
        batch_sequence=sequence,
        span_index=0,
        span_count=1,
        destination_offset=0,
        real_token_ids=tokens,
        padded_token_ids=tokens,
        batch_token_digest=digest,
    )


def _collect_to_ada(
    client: PinnedTeacherProducerProcess,
    transport: PinnedCudaProducerTransport,
    payload: torch.Tensor,
    *,
    sequence: int,
    tokens: torch.Tensor,
) -> dict[str, object]:
    arm = _arm(sequence=sequence, tokens=tokens)
    receipt = client.collect_span(arm, tuple(tokens.tolist()))
    completion = transport.copy_spans_to_slot(arm, payload, ((0, 8192),))
    completion.wait()
    torch.cuda.synchronize(payload.device)
    return receipt


def test_fresh_pinned_teacher_reload_is_static_and_bitwise_on_ada(
    tmp_path: Path,
) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != ADA_UUID:
        raise RuntimeError("Ling pinned CUDA gate requires exact Ada visibility")
    properties = torch.cuda.get_device_properties(0)
    actual_uuid = str(properties.uuid)
    if not actual_uuid.startswith("GPU-"):
        actual_uuid = f"GPU-{actual_uuid}"
    if actual_uuid != ADA_UUID:
        raise RuntimeError(f"Ling pinned CUDA gate Ada UUID drift: {actual_uuid}")
    if not RUNTIME_RECEIPT.is_file() or RUNTIME_RECEIPT.is_symlink():
        raise RuntimeError("Ling pinned CUDA gate runtime receipt is unavailable")

    config = load_config(CONFIG_PATH)
    cache_root = tmp_path / "cache"
    create_teacher_cache_layout(cache_root)
    identity = {
        "schema": "ling-pinned-teacher-cache-v1",
        "teacher_uuid": TEACHER_UUID,
        "ada_uuid": ADA_UUID,
        "runtime_receipt_sha256": _sha256(RUNTIME_RECEIPT),
        "cache_root": str(cache_root),
    }
    identity_digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    attestation = build_teacher_cache_preparation_attestation(
        runtime_receipt_sha256=identity["runtime_receipt_sha256"],
        cache_identity_sha256=identity_digest,
    )

    transport = PinnedCudaProducerTransport.create(
        0, student_device=torch.device("cuda:0")
    )
    prep: PinnedTeacherProducerProcess | None = None
    client: PinnedTeacherProducerProcess | None = None
    try:
        prep = PinnedTeacherProducerProcess.launch(
            config_path=CONFIG_PATH,
            gpu_uuid=TEACHER_UUID,
            connector_config=transport.connector_config,
            log_path=tmp_path / "prep.log",
            cache_root=cache_root,
            cache_preparation_attestation=attestation,
        )
        prep.close()
        prep = None
        marker = cache_root / "vllm" / LING_TEACHER_CACHE_PREPARATION_MARKER
        if marker.exists() or marker.is_symlink():
            raise RuntimeError("Ling pinned CUDA prep marker survived clean shutdown")

        client = PinnedTeacherProducerProcess.launch(
            config_path=CONFIG_PATH,
            gpu_uuid=TEACHER_UUID,
            connector_config=transport.connector_config,
            log_path=tmp_path / "reload.log",
            cache_root=cache_root,
        )
        transport.bind_handshake(client.handshake)
        payload = torch.empty(TARGET_SHAPE, dtype=torch.bfloat16, device="cuda:0")
        vocab_size = config.teacher.vocab_size
        tokens = torch.arange(8192, dtype=torch.int64).remainder_(vocab_size)

        _collect_to_ada(client, transport, payload, sequence=0, tokens=tokens)
        settled_digest = _tensor_digest(payload)
        initialization = client.arm_runtime_baseline()
        manifest_before = _cache_manifest(cache_root)

        _collect_to_ada(client, transport, payload, sequence=1, tokens=tokens)
        formal_digest = _tensor_digest(payload)
        evidence = client.runtime_evidence()
        manifest_after = _cache_manifest(cache_root)

        assert formal_digest == settled_digest
        assert bool(torch.isfinite(payload.float()).all().item())
        assert evidence["compilation_mode"] == "VLLM_COMPILE"
        assert evidence["cudagraph_mode"] == "NONE"
        assert evidence["compile_sizes"] == [8192]
        assert evidence["compile_ranges_endpoints"] == []
        assert evidence["listener"]["misses"] == 0
        assert evidence["service_deltas"] == {
            "compilation_counter": {
                key: 0 for key in evidence["service_deltas"]["compilation_counter"]
            },
            "graph_breaks": 0,
            "recompiles": 0,
        }
        assert evidence["validations"]["real"] == 1
        assert evidence["validations"]["replay"] == 0
        assert initialization == evidence["initialization_deltas"]
        assert manifest_after == manifest_before
    finally:
        if client is not None:
            client.close()
        if prep is not None:
            prep.close()
        transport.close()


def test_two_fresh_pinned_producers_feed_ordered_fifo_on_ada(tmp_path: Path) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != ADA_UUID:
        raise RuntimeError("Ling dual pinned CUDA gate requires exact Ada visibility")
    properties = torch.cuda.get_device_properties(0)
    actual_uuid = str(properties.uuid)
    if not actual_uuid.startswith("GPU-"):
        actual_uuid = f"GPU-{actual_uuid}"
    if actual_uuid != ADA_UUID:
        raise RuntimeError(f"Ling dual pinned CUDA gate Ada UUID drift: {actual_uuid}")

    cache_parent = tmp_path / "teacher-cache" / "generation-1"
    roots = (cache_parent / "producer-0", cache_parent / "producer-1")
    fleet = LingPinnedTeacherFleet.prepare_and_launch_production(
        config_path=CONFIG_PATH,
        log_directory=tmp_path,
        cache_roots=roots,
        student_device=torch.device("cuda:0"),
        generation=1,
        first_batch_id=0,
        provenance_digest="a" * 64,
        dummy_token_id=1,
    )
    try:
        lengths = (4096, 2048, 1024)
        requests = tuple(
            SimpleNamespace(
                token_ids=tuple(
                    range(index * 10_000 + 2, index * 10_000 + 2 + length)
                )
            )
            for index, length in enumerate(lengths)
        )
        physical = torch.ones(8192, dtype=torch.int64)
        offset = 0
        for request in requests:
            stop = offset + len(request.token_ids)
            physical[offset:stop].copy_(torch.tensor(request.token_ids))
            offset = stop
        batch0 = SimpleNamespace(eligible_count=offset, input_ids=physical.clone())
        batch1 = SimpleNamespace(eligible_count=offset, input_ids=physical.clone())
        first = fleet.submit_spans(batch0, requests, dummy_token_id=1)
        second = fleet.submit_spans(batch1, requests, dummy_token_id=1)
        assert (first.batch_id, second.batch_id) == (0, 1)

        consumed0 = fleet.consume_next(0, timeout_seconds=1800)
        torch.cuda.synchronize()
        digest0 = _tensor_digest(consumed0.payload)
        assert bool(torch.isfinite(consumed0.payload.float()).all().item())
        assert int(torch.count_nonzero(consumed0.payload[:, offset:]).item()) == 0
        fleet.release(consumed0)

        consumed1 = fleet.consume_next(1, timeout_seconds=1800)
        torch.cuda.synchronize()
        digest1 = _tensor_digest(consumed1.payload)
        assert bool(torch.isfinite(consumed1.payload.float()).all().item())
        assert int(torch.count_nonzero(consumed1.payload[:, offset:]).item()) == 0
        fleet.release(consumed1)
        assert digest1 == digest0
    except BaseException as error:
        fleet.fail_and_close(error)
        raise
    fleet.close()
