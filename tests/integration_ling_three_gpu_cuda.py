from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pynvml
import pytest
import torch

from ling_contract import CONFIG_PATH, TrainingCursor, build_provenance, load_config
from ling_pinned_training import (
    LingPinnedTeacherFleet,
    build_teacher_cache_manifest,
)
from ling_static_student import (
    compile_static_student,
    preflight_static_student_runtime,
    validate_static_compile_evidence,
)
from ling_student import LingStudent
from ling_teacher_selection import (
    DEFAULT_TEACHER_SELECTION_ROOT,
    load_current_teacher_production_selection,
)
from ling_teacher_static_gate import run_user_ruled_teacher_production_gate
from ling_three_gpu import (
    DEFAULT_THREE_GPU_RECEIPT_ROOT,
    ThreeGpuLaunchReceipt,
    ThreeGpuRecoveryEvidence,
    ThreeGpuSmokeEvidence,
    current_teacher_selection_provenance_digest,
    publish_three_gpu_launch_receipt,
    require_three_gpu_production_admission,
    runtime_receipt_sha256,
    three_gpu_source_inventory_digest,
    validate_production_launch,
)


TEACHER_UUIDS = (
    "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a",
    "GPU-08efc851-3af7-db20-e287-24763d6d2e34",
)
ADA_UUID = "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9"
VISIBLE = ",".join((*TEACHER_UUIDS, ADA_UUID))
AOT_FORWARD = Path(
    "/tmp/torchinductor_admin/3g/"
    "c3g7nasx4wvvv4iveylbndxt5zzwdrflxc42ukulxjuinuyzywmq.py"
)
AOT_BACKWARD = Path(
    "/tmp/torchinductor_admin/ub/"
    "cubykg5kia263fjz3xc3oyywpzxshjkpj3sbmpou7wvwxn7ruag5.py"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(memoryview(value.view(torch.uint8).numpy()))
    return digest.hexdigest()


def _manifest_digest(root: Path) -> str:
    manifest = build_teacher_cache_manifest(root)
    return hashlib.sha256(
        json.dumps(manifest, separators=(",", ":")).encode("ascii")
    ).hexdigest()


def _counter_snapshot() -> dict[str, dict[str, int]]:
    from torch._dynamo.utils import counters

    return {
        str(group): {str(key): int(value) for key, value in values.items()}
        for group, values in counters.items()
    }


def _physical_fixture(vocab_size: int):
    lengths = (4096, 2048, 1024)
    requests = tuple(
        SimpleNamespace(
            token_ids=tuple(
                (index * 10_000 + offset + 2) % vocab_size
                for offset in range(length)
            )
        )
        for index, length in enumerate(lengths)
    )
    physical = torch.ones(8192, dtype=torch.int64)
    positions = torch.zeros(8192, dtype=torch.int64)
    offset = 0
    boundaries = [0]
    for request in requests:
        stop = offset + len(request.token_ids)
        physical[offset:stop].copy_(torch.tensor(request.token_ids))
        positions[offset:stop].copy_(torch.arange(stop - offset, dtype=torch.int64))
        offset = stop
        boundaries.append(offset)
    positions[offset:].copy_(torch.arange(8192 - offset, dtype=torch.int64))
    boundaries.append(8192)
    boundaries.extend([8192] * (257 - len(boundaries)))
    cu_seqlens = torch.tensor(boundaries, dtype=torch.int32)
    valid = torch.zeros(8192, dtype=torch.bool)
    eligible = torch.zeros(8192, dtype=torch.bool)
    valid[:offset] = True
    eligible[:offset] = True
    batch = SimpleNamespace(eligible_count=offset, input_ids=physical)
    return requests, batch, positions, cu_seqlens, valid, eligible, offset


def _nvml_free_bytes() -> tuple[int, int, int]:
    pynvml.nvmlInit()
    try:
        values = []
        for index, expected in enumerate((*TEACHER_UUIDS, ADA_UUID)):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            if str(pynvml.nvmlDeviceGetUUID(handle)) != expected:
                raise RuntimeError("Ling three-GPU NVML topology drift")
            values.append(int(pynvml.nvmlDeviceGetMemoryInfo(handle).free))
        return tuple(values)  # type: ignore[return-value]
    finally:
        pynvml.nvmlShutdown()


@pytest.mark.cuda
def test_current_provenance_three_gpu_smoke_and_recovery_receipt(
    tmp_path: Path,
) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != VISIBLE:
        raise RuntimeError("Ling three-GPU gate requires exact topology visibility")
    if os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != "expandable_segments:True":
        raise RuntimeError("Ling three-GPU gate allocator policy drift")
    config = load_config(CONFIG_PATH)

    run_user_ruled_teacher_production_gate(
        config,
        device_index=0,
        selection_root=DEFAULT_TEACHER_SELECTION_ROOT,
    )
    selection = load_current_teacher_production_selection(config)

    torch.cuda.set_device(2)
    device = torch.device("cuda:2")
    preflight = preflight_static_student_runtime()
    torch.manual_seed(9917)
    student = LingStudent().to(device).train()
    compiled = compile_static_student(student, preflight=preflight)
    from torch._dynamo.utils import counters

    counters.clear()

    failed_generation = 1
    cache_parent = tmp_path / "teacher-cache" / f"generation-{failed_generation}"
    roots = (cache_parent / "producer-0", cache_parent / "producer-1")
    provenance = build_provenance(config)
    fleet = LingPinnedTeacherFleet.prepare_and_launch_production(
        config_path=CONFIG_PATH,
        log_directory=tmp_path,
        cache_roots=roots,
        student_device=device,
        generation=failed_generation,
        first_batch_id=0,
        provenance_digest=provenance.digest,
        dummy_token_id=1,
    )
    requests, batch, positions, cu, valid, eligible, real_tokens = _physical_fixture(
        config.student.vocab_size
    )
    failed_digests: list[str] = []
    gradient_count = 0
    try:
        pending = (
            fleet.submit_spans(batch, requests, dummy_token_id=1),
            fleet.submit_spans(
                SimpleNamespace(
                    eligible_count=batch.eligible_count,
                    input_ids=batch.input_ids.clone(),
                ),
                requests,
                dummy_token_id=1,
            ),
        )
        for index, item in enumerate(pending):
            consumed = fleet.consume_next(item.batch_id, timeout_seconds=1800)
            torch.cuda.synchronize(device)
            failed_digests.append(_tensor_digest(consumed.payload))
            if int(torch.count_nonzero(consumed.payload[:, real_tokens:]).item()) != 0:
                raise RuntimeError("Ling three-GPU failed generation dummy suffix drift")
            if index == 0:
                total, outputs, components = compiled(
                    batch.input_ids.to(device),
                    positions.to(device),
                    cu.to(device),
                    valid.to(device),
                    eligible.to(device),
                    consumed.payload,
                    torch.ones((), device=device, dtype=torch.float32),
                )
                if len(outputs) != 13 or components.shape != (13, 2):
                    raise RuntimeError("Ling three-GPU Student output contract drift")
                if not bool(torch.isfinite(total).item()) or not bool(
                    torch.isfinite(components).all().item()
                ):
                    raise FloatingPointError("Ling three-GPU Student loss is non-finite")
                total.backward()
                torch.cuda.synchronize(device)
                gradients = tuple(
                    parameter.grad
                    for parameter in student.parameters()
                    if parameter.requires_grad
                )
                if any(value is None for value in gradients) or any(
                    not bool(torch.isfinite(value).all().item())
                    for value in gradients
                    if value is not None
                ):
                    raise FloatingPointError("Ling three-GPU Student gradient drift")
                gradient_count = len(gradients)
            fleet.release(consumed)
    except BaseException as error:
        fleet.fail_and_close(error)
        raise
    fleet.fail_and_close(RuntimeError("injected pre-durable-cursor failure"))
    student.zero_grad(set_to_none=True)
    gradient_count = 0
    del pending, consumed, total, outputs, components, gradients
    del fleet
    gc.collect()

    resumed_generation = failed_generation + 1
    resumed_parent = tmp_path / "teacher-cache" / f"generation-{resumed_generation}"
    resumed_roots = (
        resumed_parent / "producer-0",
        resumed_parent / "producer-1",
    )
    resumed = LingPinnedTeacherFleet.prepare_and_launch_production(
        config_path=CONFIG_PATH,
        log_directory=tmp_path,
        cache_roots=resumed_roots,
        student_device=device,
        generation=resumed_generation,
        first_batch_id=0,
        provenance_digest=provenance.digest,
        dummy_token_id=1,
    )
    resumed_digests: list[str] = []
    dummy_nonzero = 0
    runtime: tuple[dict[str, object], dict[str, object]] | None = None
    manifests: tuple[str, str] | None = None
    try:
        replay = (
            resumed.submit_spans(batch, requests, dummy_token_id=1),
            resumed.submit_spans(
                SimpleNamespace(
                    eligible_count=batch.eligible_count,
                    input_ids=batch.input_ids.clone(),
                ),
                requests,
                dummy_token_id=1,
            ),
        )
        for index, item in enumerate(replay):
            consumed = resumed.consume_next(item.batch_id, timeout_seconds=1800)
            torch.cuda.synchronize(device)
            resumed_digests.append(_tensor_digest(consumed.payload))
            dummy_nonzero += int(
                torch.count_nonzero(consumed.payload[:, real_tokens:]).item()
            )
            if index == 0:
                total, outputs, components = compiled(
                    batch.input_ids.to(device),
                    positions.to(device),
                    cu.to(device),
                    valid.to(device),
                    eligible.to(device),
                    consumed.payload,
                    torch.ones((), device=device, dtype=torch.float32),
                )
                if len(outputs) != 13 or components.shape != (13, 2):
                    raise RuntimeError(
                        "Ling three-GPU resumed Student output contract drift"
                    )
                if not bool(torch.isfinite(total).item()) or not bool(
                    torch.isfinite(components).all().item()
                ):
                    raise FloatingPointError(
                        "Ling three-GPU resumed Student loss is non-finite"
                    )
                total.backward()
                torch.cuda.synchronize(device)
                gradients = tuple(
                    parameter.grad
                    for parameter in student.parameters()
                    if parameter.requires_grad
                )
                if any(value is None for value in gradients) or any(
                    not bool(torch.isfinite(value).all().item())
                    for value in gradients
                    if value is not None
                ):
                    raise FloatingPointError(
                        "Ling three-GPU resumed Student gradient drift"
                    )
                gradient_count = len(gradients)
            resumed.release(consumed)
        runtime = tuple(client.runtime_evidence() for client in resumed.clients)
        manifests = tuple(_manifest_digest(root) for root in resumed_roots)
    except BaseException as error:
        resumed.fail_and_close(error)
        raise
    resumed.close()
    del resumed
    gc.collect()

    if tuple(resumed_digests) != tuple(failed_digests):
        raise RuntimeError("Ling three-GPU crash recovery target digest drift")

    if runtime is None or manifests is None:
        raise RuntimeError("Ling three-GPU smoke evidence was not collected")
    if not AOT_FORWARD.is_file() or not AOT_BACKWARD.is_file():
        raise RuntimeError("Ling three-GPU fixed Student AOT source is missing")
    aot_ids = (_sha256_file(AOT_FORWARD), _sha256_file(AOT_BACKWARD))
    compile_evidence = {
        "backend": "inductor",
        "fullgraph": True,
        "dynamic": False,
        "counters": _counter_snapshot(),
        "aot_forward_program_id": aot_ids[0],
        "aot_backward_program_id": aot_ids[1],
    }
    validate_static_compile_evidence(compile_evidence)
    listener_hits = tuple(int(item["listener"]["hits"]) for item in runtime)
    listener_misses = tuple(int(item["listener"]["misses"]) for item in runtime)
    teacher_free_0, teacher_free_1, student_free = _nvml_free_bytes()
    smoke = ThreeGpuSmokeEvidence(
        teacher_device_uuids=TEACHER_UUIDS,
        student_device_uuid=ADA_UUID,
        fifo_generation=resumed_generation,
        fifo_capacity=16,
        transport="sealed-memfd-pinned-host",
        teacher_manifest_digests=manifests,
        teacher_listener_hits=listener_hits,
        teacher_listener_misses=listener_misses,
        teacher_free_bytes=(teacher_free_0, teacher_free_1),
        student_free_bytes=student_free,
        student_aot_program_ids=aot_ids,
        student_unique_graphs=1,
        graph_breaks=0,
        recompiles=0,
        smoke_batch_ids=(0, 1),
        smoke_target_digests=tuple(resumed_digests),
        dummy_suffix_nonzero=dummy_nonzero,
        backward_completed=True,
        finite_gradient_tensors=gradient_count,
    )
    cursor = TrainingCursor("phase1", 0, -1, -1, 0, 0, 0)
    recovery = ThreeGpuRecoveryEvidence(
        durable_cursor=cursor,
        failed_generation=failed_generation,
        resumed_generation=resumed_generation,
        unconsumed_batch_ids=(0, 1),
        regenerated_batch_ids=(0, 1),
        unconsumed_target_digests=tuple(failed_digests),
        regenerated_target_digests=tuple(resumed_digests),
    )
    receipt = ThreeGpuLaunchReceipt(
        schema_version=1,
        provenance_digest=provenance.digest,
        source_inventory_digest=three_gpu_source_inventory_digest(config),
        runtime_receipt_sha256=runtime_receipt_sha256(config),
        teacher_selection_provenance_digest=selection.provenance_digest,
        smoke=smoke,
        recovery=recovery,
    )
    validate_production_launch(receipt, config)
    publish_three_gpu_launch_receipt(receipt, DEFAULT_THREE_GPU_RECEIPT_ROOT)
    assert require_three_gpu_production_admission(config) == receipt
