from __future__ import annotations

from pathlib import Path

import pytest
from types import SimpleNamespace

from ling_contract import TrainingCursor
from ling_three_gpu import (
    ThreeGpuLaunchReceipt,
    ThreeGpuRecoveryEvidence,
    ThreeGpuSmokeEvidence,
    load_three_gpu_launch_receipt,
    publish_three_gpu_launch_receipt,
    validate_production_launch,
)


def _cursor() -> TrainingCursor:
    return TrainingCursor(
        phase="phase1",
        epoch_index=0,
        physical_row=7,
        target_shard_index=-1,
        global_eligible_tokens=65_536,
        phase_eligible_tokens=65_536,
        optimizer_steps=0,
    )


def test_three_gpu_recovery_replays_every_unconsumed_batch_exactly() -> None:
    digests = ("a" * 64, "b" * 64, "c" * 64)
    evidence = ThreeGpuRecoveryEvidence(
        durable_cursor=_cursor(),
        failed_generation=41,
        resumed_generation=42,
        unconsumed_batch_ids=(8, 9, 10),
        regenerated_batch_ids=(8, 9, 10),
        unconsumed_target_digests=digests,
        regenerated_target_digests=digests,
    )

    assert evidence.resumed_generation == evidence.failed_generation + 1


def test_three_gpu_recovery_rejects_target_or_order_drift() -> None:
    with pytest.raises(RuntimeError, match="recovery target digest drift"):
        ThreeGpuRecoveryEvidence(
            durable_cursor=_cursor(),
            failed_generation=41,
            resumed_generation=42,
            unconsumed_batch_ids=(8, 9),
            regenerated_batch_ids=(8, 9),
            unconsumed_target_digests=("a" * 64, "b" * 64),
            regenerated_target_digests=("a" * 64, "c" * 64),
        )

    with pytest.raises(RuntimeError, match="recovery batch order drift"):
        ThreeGpuRecoveryEvidence(
            durable_cursor=_cursor(),
            failed_generation=41,
            resumed_generation=42,
            unconsumed_batch_ids=(8, 9),
            regenerated_batch_ids=(9, 8),
            unconsumed_target_digests=("a" * 64, "b" * 64),
            regenerated_target_digests=("a" * 64, "b" * 64),
        )


def _smoke() -> ThreeGpuSmokeEvidence:
    return ThreeGpuSmokeEvidence(
        teacher_device_uuids=(
            "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a",
            "GPU-08efc851-3af7-db20-e287-24763d6d2e34",
        ),
        student_device_uuid="GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9",
        fifo_generation=42,
        fifo_capacity=16,
        transport="sealed-memfd-pinned-host",
        teacher_manifest_digests=("1" * 64, "2" * 64),
        teacher_listener_hits=(25, 25),
        teacher_listener_misses=(0, 0),
        teacher_free_bytes=(5 << 30, 5 << 30),
        student_free_bytes=8 << 30,
        student_aot_program_ids=(
            "74e1c942c98a7e3ab2706e63cde1aa72fd1c3f8dc21ecbd5c953de4a845591e8",
            "86c823506aa3d7fbaf369f75ca78ef35d74a7dd0a9de65b2dcca97de4d944549",
        ),
        student_unique_graphs=1,
        graph_breaks=0,
        recompiles=0,
        smoke_batch_ids=(8, 9),
        smoke_target_digests=("a" * 64, "a" * 64),
        dummy_suffix_nonzero=0,
        backward_completed=True,
        finite_gradient_tensors=201,
    )


def _receipt() -> ThreeGpuLaunchReceipt:
    return ThreeGpuLaunchReceipt(
        schema_version=1,
        provenance_digest="3" * 64,
        source_inventory_digest="4" * 64,
        runtime_receipt_sha256="5" * 64,
        teacher_selection_provenance_digest="6" * 64,
        smoke=_smoke(),
        recovery=ThreeGpuRecoveryEvidence(
            durable_cursor=_cursor(),
            failed_generation=41,
            resumed_generation=42,
            unconsumed_batch_ids=(8, 9),
            regenerated_batch_ids=(8, 9),
            unconsumed_target_digests=("a" * 64, "a" * 64),
            regenerated_target_digests=("a" * 64, "a" * 64),
        ),
    )


def test_three_gpu_launch_receipt_round_trip_is_canonical(tmp_path) -> None:
    path = publish_three_gpu_launch_receipt(_receipt(), tmp_path)
    loaded = load_three_gpu_launch_receipt(tmp_path)

    assert loaded == _receipt()
    assert path.name.endswith(".json")
    assert (tmp_path / "current.json").is_file()


def test_three_gpu_launch_validation_rejects_source_or_provenance_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_three_gpu

    receipt = _receipt()
    provenance = SimpleNamespace(digest="3" * 64)
    monkeypatch.setattr(
        ling_three_gpu, "build_provenance", lambda config: provenance
    )
    monkeypatch.setattr(
        ling_three_gpu,
        "three_gpu_source_inventory_digest",
        lambda config: "4" * 64,
    )
    monkeypatch.setattr(
        ling_three_gpu,
        "runtime_receipt_sha256",
        lambda config: "5" * 64,
    )
    monkeypatch.setattr(
        ling_three_gpu,
        "current_teacher_selection_provenance_digest",
        lambda config: "6" * 64,
    )
    validate_production_launch(receipt, object())

    monkeypatch.setattr(
        ling_three_gpu,
        "three_gpu_source_inventory_digest",
        lambda config: "7" * 64,
    )
    with pytest.raises(RuntimeError, match="source inventory is stale"):
        validate_production_launch(receipt, object())

    monkeypatch.setattr(
        ling_three_gpu,
        "three_gpu_source_inventory_digest",
        lambda config: "4" * 64,
    )
    monkeypatch.setattr(
        ling_three_gpu,
        "build_provenance",
        lambda config: SimpleNamespace(digest="8" * 64),
    )
    with pytest.raises(RuntimeError, match="provenance is stale"):
        validate_production_launch(receipt, object())


def test_three_gpu_integration_does_not_release_cuda_cache_between_generations() -> None:
    source = Path("tests/integration_ling_three_gpu_cuda.py").read_text(
        encoding="utf-8"
    )

    assert "torch.cuda.empty_cache()" not in source
