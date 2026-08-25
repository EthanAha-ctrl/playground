from __future__ import annotations

import hashlib
import json

import pytest
import torch

import ling_static_kda
import ling_student
from ling_contract import Provenance
from ling_static_student import (
    STATIC_HIDDEN_SIZE,
    STATIC_SPANS,
    STATIC_TARGETS,
    STATIC_TOKENS,
    StaticMicrobatch,
    compile_static_student,
    pack_static_microbatch,
    preflight_static_student_runtime,
    validate_static_callable_source,
    validate_static_compile_evidence,
    validate_static_microbatch,
)
from ling_targets import BF16TrajectoryRecord


def _provenance() -> Provenance:
    payload = {"fixture": "static-student", "schema": 1}
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return Provenance(payload=payload, digest=hashlib.sha256(encoded).hexdigest())


def _record(tokens: int) -> BF16TrajectoryRecord:
    base = torch.zeros((tokens, STATIC_HIDDEN_SIZE), dtype=torch.bfloat16)
    return BF16TrajectoryRecord(
        sequence_number=0,
        source_row=0,
        trajectory_id="static-fixture",
        token_ids=torch.arange(tokens, dtype=torch.int64).remainder(31).add_(2),
        positions=torch.arange(tokens, dtype=torch.int64),
        valid_mask=torch.ones(tokens, dtype=torch.bool),
        eligible_mask=torch.ones(tokens, dtype=torch.bool),
        hidden=tuple(base.clone() for _ in range(12)),
        final_output=base.clone(),
        provenance=_provenance(),
    )


def _meta_batch(cu_seqlens: torch.Tensor) -> StaticMicrobatch:
    return StaticMicrobatch(
        input_ids=torch.zeros(STATIC_TOKENS, dtype=torch.int64, device="meta"),
        positions=torch.zeros(STATIC_TOKENS, dtype=torch.int64, device="meta"),
        cu_seqlens=cu_seqlens,
        valid_mask=torch.zeros(STATIC_TOKENS, dtype=torch.bool, device="meta"),
        eligible_mask=torch.zeros(STATIC_TOKENS, dtype=torch.bool, device="meta"),
        teacher_targets=torch.zeros(
            (STATIC_TARGETS, STATIC_TOKENS, STATIC_HIDDEN_SIZE),
            dtype=torch.bfloat16,
            device="meta",
        ),
        microbatch_loss_scale=torch.ones((), dtype=torch.float32, device="meta"),
    )


def test_static_pack_pads_zero_length_spans_without_dropping_a_trajectory() -> None:
    record = _record(1)
    batch = pack_static_microbatch((record, record, record))

    assert batch.input_ids.shape == (STATIC_TOKENS,)
    assert batch.positions.shape == (STATIC_TOKENS,)
    assert batch.cu_seqlens.shape == (STATIC_SPANS + 1,)
    assert batch.valid_mask.shape == (STATIC_TOKENS,)
    assert batch.eligible_mask.shape == (STATIC_TOKENS,)
    assert batch.teacher_targets.shape == (
        STATIC_TARGETS,
        STATIC_TOKENS,
        STATIC_HIDDEN_SIZE,
    )
    assert batch.microbatch_loss_scale.shape == ()
    assert batch.input_ids.dtype is torch.int64
    assert batch.positions.dtype is torch.int64
    assert batch.cu_seqlens.dtype is torch.int32
    assert batch.valid_mask.dtype is torch.bool
    assert batch.eligible_mask.dtype is torch.bool
    assert batch.teacher_targets.dtype is torch.bfloat16
    assert batch.microbatch_loss_scale.dtype is torch.float32
    torch.testing.assert_close(
        batch.cu_seqlens[:4], torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    )
    assert torch.equal(
        batch.cu_seqlens[4:],
        torch.full((STATIC_SPANS - 3,), 3, dtype=torch.int32),
    )
    assert torch.equal(batch.positions[:3], torch.zeros(3, dtype=torch.int64))
    assert not bool(batch.valid_mask[3:].any())
    assert not bool(batch.eligible_mask[3:].any())


def test_static_pack_closes_exactly_at_256_real_spans_without_truncation() -> None:
    record = _record(STATIC_TOKENS // STATIC_SPANS)
    batch = pack_static_microbatch((record,) * STATIC_SPANS)

    assert batch.cu_seqlens.numel() == STATIC_SPANS + 1
    assert int(batch.cu_seqlens[-1]) == STATIC_TOKENS
    assert bool(batch.valid_mask.all())
    assert int(batch.input_ids.numel()) == STATIC_TOKENS


@pytest.mark.parametrize(
    "boundaries",
    [
        [0, 0, 4, 8],
        [0, 4, 4, 8],
        [0, 4, 8, 8],
    ],
)
def test_static_boundary_accepts_leading_middle_and_trailing_zero_spans(
    boundaries: list[int],
) -> None:
    padded = boundaries + [boundaries[-1]] * (STATIC_SPANS + 1 - len(boundaries))
    validate_static_microbatch(
        _meta_batch(torch.tensor(padded, dtype=torch.int32, device="meta")),
        require_cuda=False,
        require_eligible=False,
    )


def test_static_boundary_rejects_empty_eligible_mask_before_graph_entry() -> None:
    cu = torch.zeros(STATIC_SPANS + 1, dtype=torch.int32, device="meta")
    cu[1:] = 1
    batch = _meta_batch(cu)
    object.__setattr__(
        batch,
        "eligible_mask",
        torch.zeros(STATIC_TOKENS, dtype=torch.bool),
    )
    object.__setattr__(
        batch,
        "valid_mask",
        torch.zeros(STATIC_TOKENS, dtype=torch.bool),
    )
    with pytest.raises(ValueError, match="eligible mask selects no tokens"):
        validate_static_microbatch(
            batch,
            require_cuda=False,
            require_eligible=True,
        )


def test_static_compile_uses_only_exact_fullgraph_inductor_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_compile(module, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(dict(kwargs))
        return module

    class FakeStudent(torch.nn.Module):
        def static_forward(self, input_ids, positions, cu_seqlens):  # type: ignore[no-untyped-def]
            del positions, cu_seqlens
            value = input_ids.to(torch.bfloat16).unsqueeze(-1).expand(-1, 2)
            return (value,) * STATIC_TARGETS

    order: list[str] = []
    monkeypatch.setattr(
        ling_student,
        "validate_training_backends",
        lambda: order.append("training-backends"),
    )
    monkeypatch.setattr(
        ling_static_kda,
        "resolve_static_kda_backend",
        lambda: order.append("static-kda"),
    )
    monkeypatch.setattr(
        ling_student,
        "prepare_static_student_runtime",
        lambda: order.append("causal-conv"),
    )
    monkeypatch.setattr(torch, "compile", fake_compile)
    preflight = preflight_static_student_runtime()
    order.append("student-build")
    compiled = compile_static_student(FakeStudent(), preflight=preflight)

    assert callable(compiled)
    assert order == [
        "training-backends",
        "static-kda",
        "causal-conv",
        "student-build",
    ]
    assert calls == [
        {"fullgraph": True, "dynamic": False, "backend": "inductor"}
    ]


def test_static_compile_rejects_missing_or_forged_preflight() -> None:
    class FakeStudent(torch.nn.Module):
        def static_forward(self, input_ids, positions, cu_seqlens):  # type: ignore[no-untyped-def]
            del positions, cu_seqlens
            value = input_ids.to(torch.bfloat16).unsqueeze(-1).expand(-1, 2)
            return (value,) * STATIC_TARGETS

    with pytest.raises(TypeError, match="preflight"):
        compile_static_student(FakeStudent())  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="preflight"):
        compile_static_student(FakeStudent(), preflight=object())


def test_static_callable_source_gate_rejects_graph_forbidden_python() -> None:
    def forbidden(value: torch.Tensor) -> torch.Tensor:
        return value + value.sum().item()

    with pytest.raises(RuntimeError, match=r"\.item\(\)"):
        validate_static_callable_source(forbidden)


def test_static_compile_evidence_requires_one_fixed_aot_training_graph() -> None:
    valid = {
        "backend": "inductor",
        "fullgraph": True,
        "dynamic": False,
        "counters": {
            "stats": {"unique_graphs": 1},
            "aot_autograd": {"total": 1, "ok": 1},
        },
        "aot_forward_program_id": (
            "74e1c942c98a7e3ab2706e63cde1aa72fd1c3f8dc21ecbd5c953de4a845591e8"
        ),
        "aot_backward_program_id": (
            "86c823506aa3d7fbaf369f75ca78ef35d74a7dd0a9de65b2dcca97de4d944549"
        ),
    }
    validate_static_compile_evidence(valid)

    for group, key, replacement in (
        ("stats", "unique_graphs", 2),
        ("aot_autograd", "total", 2),
        ("aot_autograd", "ok", 0),
        ("frames", "total", 99),
    ):
        drift = dict(valid)
        drift["counters"] = {
            name: dict(values)
            for name, values in valid["counters"].items()
        }
        drift["counters"].setdefault(group, {})[key] = replacement
        if group == "frames":
            validate_static_compile_evidence(drift)
            continue
        with pytest.raises(RuntimeError, match=key.replace("_", " ")):
            validate_static_compile_evidence(drift)

    for group, key in (
        ("graph_break", "user"),
        ("stats", "recompile"),
        ("inductor", "fallback_kernel"),
    ):
        drift = dict(valid)
        drift["counters"] = {
            name: dict(values)
            for name, values in valid["counters"].items()
        }
        drift["counters"].setdefault(group, {})[key] = 1
        with pytest.raises(RuntimeError, match="break/recompile/fallback"):
            validate_static_compile_evidence(drift)


def test_static_wrapper_releases_startup_cache_once_after_first_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import contextmanager

    class FakeStudent(torch.nn.Module):
        def static_forward(self, input_ids, positions, cu_seqlens):  # type: ignore[no-untyped-def]
            del positions, cu_seqlens
            value = input_ids.to(torch.bfloat16).unsqueeze(-1).expand(-1, 2)
            return (value,) * STATIC_TARGETS

    order: list[str] = []
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    monkeypatch.setattr(
        "ling_static_student.validate_static_microbatch",
        lambda batch: None,
    )

    @contextmanager
    def cuda_device(device):  # type: ignore[no-untyped-def]
        order.append(f"enter:{device}")
        try:
            yield
        finally:
            order.append(f"exit:{device}")

    monkeypatch.setattr(torch.cuda, "device", cuda_device)
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda device: order.append(f"sync:{device}"),
    )
    monkeypatch.setattr("gc.collect", lambda: order.append("gc"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append("empty"))
    monkeypatch.setattr(ling_student, "validate_training_backends", lambda: None)
    monkeypatch.setattr(ling_student, "prepare_static_student_runtime", lambda: None)
    monkeypatch.setattr(ling_static_kda, "resolve_static_kda_backend", lambda: None)
    preflight = preflight_static_student_runtime()
    compiled = compile_static_student(FakeStudent(), preflight=preflight)
    inputs = (
        torch.zeros(STATIC_TOKENS, dtype=torch.int64),
        torch.zeros(STATIC_TOKENS, dtype=torch.int64),
        torch.zeros(STATIC_SPANS + 1, dtype=torch.int32),
        torch.ones(STATIC_TOKENS, dtype=torch.bool),
        torch.ones(STATIC_TOKENS, dtype=torch.bool),
        torch.zeros(
            (STATIC_TARGETS, STATIC_TOKENS, 2),
            dtype=torch.bfloat16,
        ),
        torch.ones((), dtype=torch.float32),
    )

    compiled(*inputs)
    compiled(*inputs)

    assert order == ["enter:cpu", "sync:cpu", "gc", "empty", "exit:cpu"]
