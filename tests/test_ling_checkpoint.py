from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
import torch

import ling_checkpoint

from ling_checkpoint import (
    Boundary,
    CheckpointState,
    TokenCosineScheduler,
    TokenWeightedAccumulator,
    coalesce_boundaries,
    create_fresh_run_dir_exclusive,
    load_checkpoint_strict,
    save_checkpoint_atomic,
)
from ling_contract import Provenance, TrainingCursor


def _provenance(label: str = "fixture") -> Provenance:
    payload = {"label": label, "version": 1}
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return Provenance(payload=payload, digest=hashlib.sha256(encoded).hexdigest())


def _cursor(tokens: int = 17, steps: int = 3) -> TrainingCursor:
    return TrainingCursor(
        phase="phase1",
        epoch_index=0,
        physical_row=4,
        target_shard_index=-1,
        global_eligible_tokens=tokens,
        phase_eligible_tokens=tokens,
        optimizer_steps=steps,
    )


def _scheduler(tokens: int = 17) -> dict[str, object]:
    return {
        "estimated_epoch_tokens": 600,
        "total_tokens": 1_400,
        "warmup_fraction": 0.02,
        "warmup_tokens": 28,
        "peak_lr": 3e-4,
        "final_fraction": 0.1,
        "final_lr": 2.9999999999999997e-05,
        "last_tokens": tokens,
    }


def _corpus_estimate() -> dict[str, object]:
    return {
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
    }


def _state(provenance: Provenance | None = None) -> CheckpointState:
    return CheckpointState(
        model={"weight": torch.tensor([1.0, 2.0])},
        optimizer={"state": {}, "param_groups": [{"lr": 3e-4}]},
        scheduler=_scheduler(),
        cursor=_cursor(),
        provenance=provenance or _provenance(),
        rng_states={"torch_cpu": torch.arange(8, dtype=torch.uint8)},
        elapsed_seconds=12.5,
        corpus_estimate=_corpus_estimate(),
        projected_total_tokens=1_400,
        next_milestone_tokens=10_000_000,
        tensorboard_purge_step=18,
    )


def test_projected_schedule_warmup_cosine_and_floor() -> None:
    scheduler = TokenCosineScheduler(
        estimated_epoch_tokens=600,
        warmup_fraction=0.02,
        peak_lr=3e-4,
        final_fraction=0.1,
    )
    assert scheduler.total_tokens == 1_400
    assert scheduler.warmup_tokens == 28
    assert scheduler.lr(0) == 0.0
    assert scheduler.lr(28) == pytest.approx(3e-4)
    assert scheduler.lr(1_401) == pytest.approx(3e-5)
    assert scheduler.lr(10_000_000) == pytest.approx(3e-5)


def test_same_token_boundaries_coalesce_deterministically() -> None:
    combined = coalesce_boundaries(
        (
            Boundary("phase_complete", 100, 4),
            Boundary("milestone", 100, 4),
            Boundary("epoch", 100, 4),
        )
    )
    assert combined == Boundary("milestone+epoch+phase_complete", 100, 4)
    with pytest.raises(ValueError, match="same token"):
        coalesce_boundaries((Boundary("epoch", 100, 4), Boundary("milestone", 101, 4)))


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"estimated_epoch_tokens": 0}, "estimated_epoch_tokens"),
        ({"warmup_fraction": 0.0}, "warmup_fraction"),
        ({"final_fraction": 1.1}, "final_fraction"),
    ],
)
def test_scheduler_rejects_invalid_contract(kwargs: dict[str, object], match: str) -> None:
    values: dict[str, object] = {
        "estimated_epoch_tokens": 600,
        "warmup_fraction": 0.02,
        "peak_lr": 3e-4,
        "final_fraction": 0.1,
    }
    values.update(kwargs)
    with pytest.raises((TypeError, ValueError), match=match):
        TokenCosineScheduler(**values)


def test_token_weighted_accumulator_produces_exact_weighted_mean_gradient() -> None:
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    accumulator = TokenWeightedAccumulator(valid_tokens_per_step=4, grad_clip=100.0)

    accumulator.backward((parameter - 1.0).square(), valid_positions=3, eligible_tokens=2)
    assert not accumulator.ready
    accumulator.backward((parameter - 3.0).square(), valid_positions=1, eligible_tokens=1)
    assert accumulator.ready
    result = accumulator.step(optimizer, (parameter,))

    assert parameter.item() == pytest.approx(1.0)
    assert result.valid_positions == 4
    assert result.eligible_tokens == 3
    assert result.forced is False
    assert accumulator.valid_positions == 0
    assert accumulator.eligible_tokens == 0


def test_forced_partial_step_is_renormalized_and_missing_gradient_is_fatal() -> None:
    used = torch.nn.Parameter(torch.tensor(2.0))
    unused = torch.nn.Parameter(torch.tensor(5.0))
    optimizer = torch.optim.SGD([used, unused], lr=1.0)
    accumulator = TokenWeightedAccumulator(valid_tokens_per_step=8, grad_clip=100.0)
    accumulator.backward((used - 1.0).square(), valid_positions=2, eligible_tokens=2)

    with pytest.raises(RuntimeError, match="missing gradient"):
        accumulator.step(optimizer, (used, unused), force=True)


def test_accumulator_rejects_nonfinite_loss_and_nonfinite_gradient() -> None:
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    accumulator = TokenWeightedAccumulator(valid_tokens_per_step=1, grad_clip=1.0)
    with pytest.raises(FloatingPointError, match="loss"):
        accumulator.backward(parameter * torch.tensor(float("nan")), 1, 1)

    parameter.grad = torch.tensor(float("inf"))
    accumulator._valid_positions = 1
    accumulator._eligible_tokens = 1
    with pytest.raises(FloatingPointError, match="gradient"):
        accumulator.step(optimizer, (parameter,))


def test_accumulator_observer_exposes_exact_production_operation_order() -> None:
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    accumulator = TokenWeightedAccumulator(valid_tokens_per_step=4, grad_clip=100.0)

    class Observer:
        def __init__(self) -> None:
            self.events: list[str] = []

        def record(self, name, operation):
            self.events.append(name)
            return operation()

    observer = Observer()
    accumulator.backward(
        (parameter - 1.0).square(),
        valid_positions=4,
        eligible_tokens=3,
        observer=observer,
    )
    result = accumulator.step(
        optimizer,
        (parameter,),
        observer=observer,
    )

    assert observer.events == [
        "loss_finite_check",
        "student_backward",
        "finite_checks",
        "gradient_clip",
        "optimizer_step",
    ]
    assert result.eligible_tokens == 3
    assert parameter.item() == pytest.approx(0.0)


def test_accumulator_observer_none_and_passthrough_are_state_identical() -> None:
    baseline_parameter = torch.nn.Parameter(torch.tensor(2.0))
    observed_parameter = torch.nn.Parameter(baseline_parameter.detach().clone())
    baseline_optimizer = torch.optim.AdamW([baseline_parameter], lr=0.125)
    observed_optimizer = torch.optim.AdamW([observed_parameter], lr=0.125)
    baseline = TokenWeightedAccumulator(valid_tokens_per_step=4, grad_clip=1.0)
    observed = TokenWeightedAccumulator(valid_tokens_per_step=4, grad_clip=1.0)

    class Passthrough:
        @staticmethod
        def record(name, operation):
            del name
            return operation()

    baseline.backward(
        (baseline_parameter - 1.0).square(),
        valid_positions=4,
        eligible_tokens=3,
    )
    observed.backward(
        (observed_parameter - 1.0).square(),
        valid_positions=4,
        eligible_tokens=3,
        observer=Passthrough(),
    )
    baseline_result = baseline.step(baseline_optimizer, (baseline_parameter,))
    observed_result = observed.step(
        observed_optimizer,
        (observed_parameter,),
        observer=Passthrough(),
    )

    assert baseline_result == observed_result
    torch.testing.assert_close(
        observed_parameter,
        baseline_parameter,
        rtol=0,
        atol=0,
    )
    baseline_state = baseline_optimizer.state[baseline_parameter]
    observed_state = observed_optimizer.state[observed_parameter]
    assert set(observed_state) == set(baseline_state)
    for name in baseline_state:
        torch.testing.assert_close(
            observed_state[name],
            baseline_state[name],
            rtol=0,
            atol=0,
        )


def test_checkpoint_roundtrip_is_atomic_and_exact(tmp_path: Path) -> None:
    destination = tmp_path / "rolling.pt"
    state = _state()
    save_checkpoint_atomic(state, destination)

    assert destination.is_file()
    assert not (tmp_path / "rolling.pt.tmp").exists()
    loaded = load_checkpoint_strict(destination, state.provenance)
    torch.testing.assert_close(loaded.model["weight"], state.model["weight"])
    assert loaded.cursor == state.cursor
    assert loaded.elapsed_seconds == 12.5
    assert loaded.corpus_estimate == state.corpus_estimate
    assert loaded.projected_total_tokens == 1_400


def test_immutable_checkpoint_publication_never_overwrites_existing_destination(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "phase1-complete.pt"
    destination.write_bytes(b"existing-final")

    with pytest.raises(FileExistsError, match="already exists"):
        ling_checkpoint.save_checkpoint_exclusive(_state(), destination)

    assert destination.read_bytes() == b"existing-final"
    assert not (tmp_path / "phase1-complete.pt.tmp").exists()


def test_immutable_checkpoint_recovery_reuses_only_exact_existing_state(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "phase1-complete.pt"
    state = _state()
    ling_checkpoint.save_checkpoint_exclusive(state, destination)

    ling_checkpoint.ensure_checkpoint_exclusive(state, destination)
    changed = dataclasses.replace(state, elapsed_seconds=state.elapsed_seconds + 1.0)
    with pytest.raises(RuntimeError, match="state identity drift"):
        ling_checkpoint.ensure_checkpoint_exclusive(changed, destination)


def test_checkpoint_state_digest_distinguishes_rng_sequence_container_types() -> None:
    state = _state()
    tuple_state = dataclasses.replace(state, rng_states={"nested": (1, 2)})
    list_state = dataclasses.replace(state, rng_states={"nested": [1, 2]})

    assert ling_checkpoint.checkpoint_state_digest(tuple_state) != (
        ling_checkpoint.checkpoint_state_digest(list_state)
    )


@pytest.mark.parametrize("linked_destination", (False, True))
def test_immutable_checkpoint_recovery_finishes_exact_temporary_commit(
    tmp_path: Path, linked_destination: bool
) -> None:
    destination = tmp_path / "phase1-complete.pt"
    temporary = tmp_path / "phase1-complete.pt.tmp"
    state = _state()
    save_checkpoint_atomic(state, temporary)
    if linked_destination:
        destination.hardlink_to(temporary)

    ling_checkpoint.ensure_checkpoint_exclusive(state, destination)

    assert destination.is_file()
    assert not temporary.exists()
    assert load_checkpoint_strict(destination, state.provenance).cursor == state.cursor


def test_checkpoint_state_and_sha256_loader_rejects_multiply_linked_source(
    tmp_path: Path,
) -> None:
    source = tmp_path / "phase1.pt"
    alias = tmp_path / "phase1-alias.pt"
    state = _state()
    save_checkpoint_atomic(state, source)
    alias.hardlink_to(source)

    with pytest.raises(RuntimeError, match="link count"):
        ling_checkpoint.load_checkpoint_strict_with_sha256(source, state.provenance)


def test_standard_checkpoint_loader_rejects_multiply_linked_source(
    tmp_path: Path,
) -> None:
    source = tmp_path / "rolling.pt"
    alias = tmp_path / "rolling-alias.pt"
    state = _state()
    save_checkpoint_atomic(state, source)
    alias.hardlink_to(source)

    with pytest.raises(RuntimeError, match="link count"):
        load_checkpoint_strict(source, state.provenance)


def test_fresh_run_directory_creation_is_exclusive(tmp_path: Path) -> None:
    destination = tmp_path / "fresh-run"

    assert create_fresh_run_dir_exclusive(destination) == destination
    assert destination.is_dir()

    with pytest.raises(FileExistsError, match="fresh run directory already exists"):
        create_fresh_run_dir_exclusive(destination)


def test_checkpoint_state_rejects_cursor_and_purge_drift() -> None:
    state = _state()
    values = {field.name: getattr(state, field.name) for field in dataclasses.fields(state)}
    values["cursor"] = dataclasses.replace(_cursor(), global_eligible_tokens=-1)
    with pytest.raises(ValueError, match="global_eligible_tokens"):
        CheckpointState(**values)

    values = {field.name: getattr(state, field.name) for field in dataclasses.fields(state)}
    values["tensorboard_purge_step"] = 99
    with pytest.raises(ValueError, match="purge"):
        CheckpointState(**values)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"scheduler": {}}, "scheduler state schema"),
        ({"corpus_estimate": {}}, "corpus estimate schema"),
        ({"projected_total_tokens": 1_399}, "projected_total_tokens"),
        ({"next_milestone_tokens": 20_000_000}, "next_milestone_tokens"),
    ],
)
def test_checkpoint_state_rejects_resume_contract_drift(
    change: dict[str, object], message: str
) -> None:
    state = _state()
    values = {field.name: getattr(state, field.name) for field in dataclasses.fields(state)}
    values.update(change)
    with pytest.raises((TypeError, ValueError), match=message):
        CheckpointState(**values)


def test_strict_load_revalidates_nested_scheduler_schema(tmp_path: Path) -> None:
    destination = tmp_path / "rolling.pt"
    state = _state()
    save_checkpoint_atomic(state, destination)
    payload = torch.load(destination, map_location="cpu", weights_only=False)
    payload["scheduler"] = {}
    torch.save(payload, destination)

    with pytest.raises(RuntimeError, match="scheduler state schema"):
        load_checkpoint_strict(destination, state.provenance)


def test_checkpoint_rejects_existing_temp_provenance_drift_and_unknown_schema(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "rolling.pt"
    temporary = tmp_path / "rolling.pt.tmp"
    temporary.write_bytes(b"stale")
    with pytest.raises(FileExistsError, match="temporary"):
        save_checkpoint_atomic(_state(), destination)
    temporary.unlink()

    state = _state()
    save_checkpoint_atomic(state, destination)
    with pytest.raises(RuntimeError, match="provenance mismatch"):
        load_checkpoint_strict(destination, _provenance("different"))

    payload = torch.load(destination, map_location="cpu", weights_only=False)
    payload["unknown"] = 1
    torch.save(payload, destination)
    with pytest.raises(RuntimeError, match="schema"):
        load_checkpoint_strict(destination, state.provenance)
