from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from ling_checkpoint import (
    Boundary,
    CheckpointState,
    PublicationCoordinator,
    load_checkpoint_strict,
)
from ling_contract import Provenance, TrainingCursor


def _provenance() -> Provenance:
    payload = {"run": "publication-fixture"}
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return Provenance(payload=payload, digest=hashlib.sha256(encoded).hexdigest())


class RecordingWriter:
    def __init__(self, events: list[str], *, fail_flush: bool = False) -> None:
        self.events = events
        self.fail_flush = fail_flush
        self.records: list[tuple[str, float, int]] = []

    def add_scalar(self, name: str, value: float, step: int) -> None:
        self.records.append((name, value, step))

    def flush(self) -> None:
        self.events.append("tensorboard")
        if self.fail_flush:
            raise OSError("injected tensorboard failure")


class RecordingWriterFactory:
    def __init__(self, events: list[str], *, fail_flush: bool = False) -> None:
        self.events = events
        self.fail_flush = fail_flush
        self.purge_steps: list[int] = []
        self.writers: list[RecordingWriter] = []

    def __call__(self, purge_step: int) -> RecordingWriter:
        self.purge_steps.append(purge_step)
        writer = RecordingWriter(self.events, fail_flush=self.fail_flush)
        self.writers.append(writer)
        return writer


def _state(provenance: Provenance, boundary: Boundary) -> CheckpointState:
    cursor = TrainingCursor(
        phase="phase1",
        epoch_index=0,
        physical_row=9,
        target_shard_index=-1,
        global_eligible_tokens=boundary.global_tokens,
        phase_eligible_tokens=boundary.global_tokens,
        optimizer_steps=boundary.optimizer_steps,
    )
    return CheckpointState(
        model={"weight": torch.tensor([1.0])},
        optimizer={},
        scheduler={
            "estimated_epoch_tokens": 600,
            "total_tokens": 1_400,
            "warmup_fraction": 0.02,
            "warmup_tokens": 28,
            "peak_lr": 3e-4,
            "final_fraction": 0.1,
            "final_lr": 2.9999999999999997e-05,
            "last_tokens": boundary.global_tokens,
        },
        cursor=cursor,
        provenance=provenance,
        rng_states={"torch_cpu": torch.arange(4, dtype=torch.uint8)},
        elapsed_seconds=1.0,
        corpus_estimate={
            "file_size": 1_000,
            "mtime_ns": 123_456,
            "offsets": [250, 750],
            "sampled_rows": 2,
            "accepted_short_rows": 1,
            "deferred_rows": 1,
            "semantic_rejections": {},
            "token_quantiles": {
                "p0": 10,
                "p25": 10,
                "p50": 10,
                "p75": 20,
                "p100": 20,
            },
            "estimated_epoch_eligible_tokens": 600,
            "tokenizer_hashes": {"tokenizer.json": "a" * 64},
        },
        projected_total_tokens=1_400,
        next_milestone_tokens=(
            (boundary.global_tokens // 10_000_000) + 1
        ) * 10_000_000,
        tensorboard_purge_step=boundary.global_tokens,
        publication_boundary=boundary,
    )


def _coordinator(
    run_dir: Path,
    events: list[str],
    writer_factory: RecordingWriterFactory,
    provenance: Provenance,
) -> PublicationCoordinator:
    def checkpoint_factory(boundary: Boundary) -> CheckpointState:
        events.append("checkpoint")
        return _state(provenance, boundary)

    return PublicationCoordinator(
        run_dir=run_dir,
        provenance=provenance,
        checkpoint_factory=checkpoint_factory,
        tensorboard_writer_factory=writer_factory,
        on_event=events.append,
    )


def test_publication_order_and_eval_recovery(tmp_path: Path) -> None:
    provenance = _provenance()
    boundary = Boundary("milestone", 10_004_321, 77)
    events: list[str] = []
    failing_factory = RecordingWriterFactory(events, fail_flush=True)
    failing = _coordinator(
        tmp_path,
        events,
        failing_factory,
        provenance,
    )

    def evaluate(_: Boundary) -> dict[str, float]:
        events.append("eval")
        return {"eval/hidden_layer_12_mse": 0.25}

    with pytest.raises(OSError, match="tensorboard"):
        failing.publish(boundary, evaluate, pending_gradients=0)
    assert events == ["checkpoint", "eval", "tensorboard"]
    assert failing_factory.purge_steps == [0]
    assert (tmp_path / "rolling.pt").is_file()
    assert not (tmp_path / "periodic_eval_metrics.jsonl").exists()

    repaired_events: list[str] = []
    healthy_factory = RecordingWriterFactory(repaired_events)
    repaired = _coordinator(
        tmp_path,
        repaired_events,
        healthy_factory,
        provenance,
    )

    def repair_eval(_: Boundary) -> dict[str, float]:
        repaired_events.append("eval")
        return {"eval/hidden_layer_12_mse": 0.25}

    repaired.reconcile_and_repair(repair_eval)
    assert repaired_events == ["eval", "tensorboard", "jsonl"]
    assert healthy_factory.purge_steps == [10_004_321]
    records = (tmp_path / "periodic_eval_metrics.jsonl").read_text().splitlines()
    assert len(records) == 1
    payload = json.loads(records[0])
    assert payload["kind"] == "milestone"
    assert payload["global_tokens"] == 10_004_321
    assert payload["metrics"] == {"eval/hidden_layer_12_mse": 0.25}
    assert healthy_factory.writers[0].records == [
        ("eval/hidden_layer_12_mse", 0.25, 10_004_321)
    ]


def test_immutable_hook_runs_after_durable_rolling_and_before_eval(tmp_path: Path) -> None:
    provenance = _provenance()
    boundary = Boundary("epoch", 123, 4)
    events: list[str] = []
    coordinator = _coordinator(
        tmp_path, events, RecordingWriterFactory(events), provenance
    )

    def immutable(state: CheckpointState) -> None:
        assert load_checkpoint_strict(tmp_path / "rolling.pt", provenance).cursor == state.cursor
        events.append("immutable")

    def evaluate(_: Boundary) -> dict[str, float]:
        events.append("eval")
        return {"eval/final_mse": 1.0}

    coordinator.publish(
        boundary,
        evaluate,
        pending_gradients=0,
        after_checkpoint=immutable,
    )

    assert events == ["checkpoint", "immutable", "eval", "tensorboard", "jsonl"]


def test_same_boundary_is_idempotent_forward_boundary_rolls_and_regression_is_fatal(
    tmp_path: Path,
) -> None:
    provenance = _provenance()
    boundary = Boundary("epoch", 123, 4)
    events: list[str] = []
    coordinator = _coordinator(
        tmp_path, events, RecordingWriterFactory(events), provenance
    )
    coordinator.publish(
        boundary, lambda _: {"eval/final_mse": 1.0}, pending_gradients=0
    )
    assert events == ["checkpoint", "tensorboard", "jsonl"]

    events.clear()
    coordinator.publish(
        boundary, lambda _: pytest.fail("must not reevaluate"), pending_gradients=0
    )
    assert events == []

    later = Boundary("milestone", 124, 5)
    coordinator.publish(
        later, lambda _: {"eval/final_mse": 0.5}, pending_gradients=0
    )
    assert events == ["checkpoint", "tensorboard", "jsonl"]
    assert len((tmp_path / "periodic_eval_metrics.jsonl").read_text().splitlines()) == 2

    with pytest.raises(RuntimeError, match="regresses"):
        coordinator.publish(
            Boundary("milestone", 123, 4), lambda _: {}, pending_gradients=0
        )


def test_reconcile_truncates_metrics_beyond_checkpoint(tmp_path: Path) -> None:
    provenance = _provenance()
    boundary = Boundary("milestone", 100, 2)
    coordinator = _coordinator(tmp_path, [], RecordingWriterFactory([]), provenance)
    coordinator.publish(
        boundary, lambda _: {"eval/mse": 0.5}, pending_gradients=0
    )
    metrics = tmp_path / "periodic_eval_metrics.jsonl"
    with metrics.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "kind": "milestone",
                    "global_tokens": 101,
                    "optimizer_steps": 3,
                    "metrics": {"eval/mse": 0.4},
                    "provenance_digest": provenance.digest,
                }
            )
            + "\n"
        )

    complete_factory = RecordingWriterFactory([])
    repaired = _coordinator(tmp_path, [], complete_factory, provenance)
    repaired.reconcile_and_repair(lambda _: pytest.fail("complete boundary needs no eval"))
    assert complete_factory.purge_steps == [101]
    records = metrics.read_text().splitlines()
    assert len(records) == 1
    assert json.loads(records[0])["global_tokens"] == 100
    loaded = load_checkpoint_strict(tmp_path / "rolling.pt", provenance)
    assert loaded.publication_boundary == boundary


def test_reconcile_truncates_only_torn_final_jsonl_and_repairs_checkpoint(
    tmp_path: Path,
) -> None:
    provenance = _provenance()
    first = Boundary("milestone", 100, 2)
    _coordinator(tmp_path, [], RecordingWriterFactory([]), provenance).publish(
        first, lambda _: {"eval/mse": 0.5}, pending_gradients=0
    )

    later = Boundary("milestone", 101, 3)
    failing_events: list[str] = []
    failing = _coordinator(
        tmp_path,
        failing_events,
        RecordingWriterFactory(failing_events, fail_flush=True),
        provenance,
    )
    with pytest.raises(OSError, match="tensorboard"):
        failing.publish(later, lambda _: {"eval/mse": 0.4}, pending_gradients=0)

    metrics_path = tmp_path / "periodic_eval_metrics.jsonl"
    with metrics_path.open("ab") as handle:
        handle.write(b'{"kind":"milestone","global_tokens":101')

    repaired_events: list[str] = []
    repaired_factory = RecordingWriterFactory(repaired_events)
    repaired = _coordinator(
        tmp_path,
        repaired_events,
        repaired_factory,
        provenance,
    )
    repaired.reconcile_and_repair(lambda _: {"eval/mse": 0.4})

    records = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    assert [record["global_tokens"] for record in records] == [100, 101]
    assert repaired_events == ["tensorboard", "jsonl"]
    assert repaired_factory.purge_steps == [101]


def test_reconcile_rejects_corruption_in_complete_jsonl_prefix(tmp_path: Path) -> None:
    provenance = _provenance()
    boundary = Boundary("milestone", 100, 2)
    _coordinator(tmp_path, [], RecordingWriterFactory([]), provenance).publish(
        boundary, lambda _: {"eval/mse": 0.5}, pending_gradients=0
    )
    metrics_path = tmp_path / "periodic_eval_metrics.jsonl"
    original = metrics_path.read_bytes()
    metrics_path.write_bytes(b'{"invalid":true}\n' + original)

    repaired = _coordinator(tmp_path, [], RecordingWriterFactory([]), provenance)
    with pytest.raises(RuntimeError, match="schema mismatch at line 1"):
        repaired.reconcile_and_repair(lambda _: pytest.fail("must remain fatal"))


def test_publish_requires_zero_pending_gradients_and_a_new_optimizer_step(
    tmp_path: Path,
) -> None:
    provenance = _provenance()
    coordinator = _coordinator(
        tmp_path, [], RecordingWriterFactory([]), provenance
    )
    first = Boundary("milestone", 100, 2)
    coordinator.publish(first, lambda _: {"eval/mse": 0.5}, pending_gradients=0)

    with pytest.raises(RuntimeError, match="pending_gradients must be zero"):
        coordinator.publish(
            Boundary("milestone", 101, 3),
            lambda _: pytest.fail("must fail before evaluation"),
            pending_gradients=1,
        )

    with pytest.raises(RuntimeError, match="optimizer step must strictly increase"):
        coordinator.publish(
            Boundary("milestone", 101, 2),
            lambda _: pytest.fail("must fail before evaluation"),
            pending_gradients=0,
        )

    loaded = load_checkpoint_strict(tmp_path / "rolling.pt", provenance)
    assert loaded.publication_boundary == first


@pytest.mark.parametrize("kind", ["", "unknown", " teacher_layer_2 "])
def test_boundary_rejects_invalid_kind(kind: str) -> None:
    with pytest.raises((TypeError, ValueError), match="kind"):
        Boundary(kind=kind, global_tokens=1, optimizer_steps=1)
