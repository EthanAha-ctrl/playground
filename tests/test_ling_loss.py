from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from torch import Tensor

import ling_loss
from ling_loss import (
    AlignmentReport,
    TeacherTargets,
    alignment_loss,
    alignment_report_from_static,
    static_alignment_loss,
)


def test_static_components_build_the_existing_alignment_report_contract() -> None:
    total = torch.tensor(3.0, dtype=torch.float32, requires_grad=True)
    components = torch.stack(
        tuple(torch.tensor((float(index), 0.25), dtype=torch.float32) for index in range(13))
    )

    report = alignment_report_from_static(total, components)

    assert report.total is total
    assert len(report.component_mse) == 13
    assert len(report.component_cosine_loss) == 13
    assert report.component_mse[4].item() == 4.0
    assert report.component_cosine_loss[4].item() == 0.25
    assert report.metrics["loss/total"].item() == 3.0


@dataclass(frozen=True)
class _StudentForward:
    router_inputs: tuple[Tensor, ...]
    final_output: Tensor
    logits: Tensor | None = None


def _tensor(
    rows: list[list[float]], *, requires_grad: bool = False
) -> Tensor:
    return torch.tensor(rows, dtype=torch.bfloat16).requires_grad_(requires_grad)


def _teacher(
    value: Tensor,
    *,
    router_count: int = 12,
    final_output: Tensor | None = None,
    token_ids: Tensor | None = None,
) -> TeacherTargets:
    return TeacherTargets(
        router_inputs=tuple(value.clone() for _ in range(router_count)),
        final_output=value.clone() if final_output is None else final_output,
        token_ids=token_ids,
    )


def _student(
    value: Tensor,
    *,
    router_count: int = 12,
    final_output: Tensor | None = None,
) -> _StudentForward:
    router_inputs = tuple(
        value.clone().detach().requires_grad_(value.requires_grad)
        for _ in range(router_count)
    )
    final = (
        value.clone().detach().requires_grad_(value.requires_grad)
        if final_output is None
        else final_output
    )
    return _StudentForward(router_inputs=router_inputs, final_output=final)


def test_thirteen_way_formula_is_fp32_and_backpropagates_every_component():
    teacher_value = _tensor([[0.0, 0.0], [7.0, 7.0], [0.0, 0.0]])
    student_value = _tensor(
        [[1.0, 1.0], [31.0, 31.0], [1.0, 1.0]], requires_grad=True
    )
    student = _student(student_value)

    report = alignment_loss(
        _teacher(teacher_value),
        student,
        torch.tensor([True, False, True]),
        chunk_size=1,
    )

    assert isinstance(report, AlignmentReport)
    assert report.total.dtype == torch.float32
    assert len(report.component_mse) == 13
    assert len(report.component_cosine_loss) == 13
    torch.testing.assert_close(report.total, torch.tensor(1.0), rtol=0, atol=0)
    torch.testing.assert_close(
        report.total,
        sum(
            0.5 * mse + 0.5 * cosine
            for mse, cosine in zip(
                report.component_mse, report.component_cosine_loss, strict=True
            )
        )
        / 13,
    )

    report.total.backward()
    gradients = [value.grad for value in student.router_inputs]
    gradients.append(student.final_output.grad)
    assert all(gradient is not None for gradient in gradients)
    assert all(bool(torch.isfinite(gradient.float()).all()) for gradient in gradients)
    assert all(bool((gradient != 0).any()) for gradient in gradients)
    assert all(bool((gradient[1] == 0).all()) for gradient in gradients)


def test_chunked_reduction_uses_exact_selected_element_and_token_counts():
    teacher_value = _tensor([[1.0], [1.0], [1.0], [1.0], [1.0]])
    student_value = _tensor(
        [[1.0], [99.0], [3.0], [99.0], [5.0]], requires_grad=True
    )

    report = alignment_loss(
        _teacher(teacher_value),
        _student(student_value),
        torch.tensor([True, False, True, False, True]),
        chunk_size=2,
    )

    expected_mse = torch.tensor(20.0 / 3.0, dtype=torch.float32)
    for actual in report.component_mse:
        torch.testing.assert_close(actual, expected_mse)
    for actual in report.component_cosine_loss:
        torch.testing.assert_close(actual, torch.tensor(0.0), rtol=0, atol=0)
    torch.testing.assert_close(report.total, expected_mse * 0.5)


def test_static_loss_keeps_four_fixed_chunks_and_matches_eager_masked_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokens = 8_192
    hidden = 2
    teacher_value = torch.ones((tokens, hidden), dtype=torch.bfloat16)
    student_value = teacher_value.clone()
    student_value[0] = 3
    student_value[2_048] = 5
    student_value[4_096] = 7
    student_value[6_144] = 9
    teacher = TeacherTargets(
        router_inputs=tuple(teacher_value.clone() for _ in range(12)),
        final_output=teacher_value.clone(),
    )
    student = _StudentForward(
        router_inputs=tuple(student_value.clone() for _ in range(12)),
        final_output=student_value.clone(),
    )
    valid_mask = torch.ones(tokens, dtype=torch.bool)
    eligible_mask = torch.zeros(tokens, dtype=torch.bool)
    eligible_mask[::2_048] = True
    old = alignment_loss(teacher, student, valid_mask & eligible_mask)
    checkpoint_chunks: list[int] = []
    real_checkpoint = ling_loss.checkpoint

    def recording_checkpoint(function, *args, **kwargs):  # type: ignore[no-untyped-def]
        checkpoint_chunks.append(args[0].shape[0])
        return real_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(ling_loss, "checkpoint", recording_checkpoint)
    total, components = static_alignment_loss(
        tuple(student.router_inputs) + (student.final_output,),
        torch.stack(tuple(teacher.router_inputs) + (teacher.final_output,)),
        valid_mask,
        eligible_mask,
        torch.ones((), dtype=torch.float32),
    )

    assert checkpoint_chunks == [2_048] * (13 * 4)
    assert components.shape == (13, 2)
    torch.testing.assert_close(total, old.total)
    torch.testing.assert_close(components[:, 0], torch.stack(old.component_mse))
    torch.testing.assert_close(
        components[:, 1], torch.stack(old.component_cosine_loss)
    )


def test_static_loss_applies_tensor_loss_scale_without_shape_dependent_indexing() -> None:
    outputs = tuple(
        torch.ones((8_192, 1), dtype=torch.bfloat16, requires_grad=True)
        for _ in range(13)
    )
    teacher = torch.zeros((13, 8_192, 1), dtype=torch.bfloat16)
    valid = torch.ones(8_192, dtype=torch.bool)
    eligible = torch.zeros(8_192, dtype=torch.bool)
    eligible[0] = True

    total, _ = static_alignment_loss(
        outputs,
        teacher,
        valid,
        eligible,
        torch.tensor(0.25, dtype=torch.float32),
    )

    torch.testing.assert_close(total, torch.tensor(0.25), rtol=0, atol=0)
    total.backward()
    assert all(value.grad is not None for value in outputs)


def test_default_chunk_size_uses_non_reentrant_checkpointing(monkeypatch):
    calls: list[tuple[int, bool | None]] = []
    real_checkpoint = ling_loss.checkpoint

    def recording_checkpoint(function, *args, **kwargs):
        calls.append((args[0].shape[0], kwargs.get("use_reentrant")))
        return real_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(ling_loss, "checkpoint", recording_checkpoint)
    value = torch.ones((2_049, 1), dtype=torch.bfloat16)
    alignment_loss(
        _teacher(value),
        _student(value.requires_grad_(True)),
        torch.ones(2_049, dtype=torch.bool),
    )

    assert calls == [(2_048, False), (1, False)] * 13


def test_report_exposes_only_generic_metric_names():
    report = alignment_loss(
        _teacher(_tensor([[1.0, 0.0], [0.0, 1.0]])),
        _student(_tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)),
        torch.tensor([True, True]),
    )

    expected_names = {"loss/total", "loss/hidden_mse", "loss/hidden_cosine_loss"}
    expected_names.update(
        f"loss/hidden_layer_{index}_mse" for index in range(1, 13)
    )
    expected_names.update(
        f"alignment/hidden_layer_{index}_cosine_similarity"
        for index in range(1, 13)
    )
    expected_names.update(
        {
            "loss/final_output_mse",
            "alignment/final_output_cosine_similarity",
        }
    )
    assert set(report.metrics) == expected_names
    assert all(value.dtype == torch.float32 for value in report.metrics.values())
    assert all(not value.requires_grad for value in report.metrics.values())
    assert not any(
        forbidden in name
        for name in report.metrics
        for forbidden in ("teacher_layer", "router", "routing", "top_k", "topk")
    )
    torch.testing.assert_close(report.metrics["loss/total"], report.total.detach())
    torch.testing.assert_close(
        report.metrics["loss/hidden_mse"], torch.tensor(0.0), rtol=0, atol=0
    )
    torch.testing.assert_close(
        report.metrics["loss/hidden_cosine_loss"],
        torch.tensor(0.0),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("side", ["teacher", "student"])
def test_exactly_twelve_hidden_inputs_are_required(side: str):
    value = _tensor([[1.0, 2.0]])
    teacher = _teacher(value, router_count=11 if side == "teacher" else 12)
    student = _student(value, router_count=11 if side == "student" else 12)

    with pytest.raises(ValueError, match=f"{side}.*exactly 12"):
        alignment_loss(teacher, student, torch.tensor([True]))


@pytest.mark.parametrize(
    ("teacher_value", "student_value", "message"),
    [
        (
            _tensor([[1.0, 2.0], [3.0, 4.0]]),
            _tensor([[1.0, 2.0]]),
            "shape mismatch",
        ),
        (
            _tensor([[1.0, 2.0]]),
            torch.tensor([[1.0, 2.0]], dtype=torch.float32),
            "student.*dtype",
        ),
        (
            torch.tensor([[1.0, 2.0]], dtype=torch.float32),
            torch.tensor([[1.0, 2.0]], dtype=torch.float32),
            "teacher.*dtype",
        ),
    ],
)
def test_hidden_shape_and_native_bf16_contract_is_fatal(
    teacher_value: Tensor, student_value: Tensor, message: str
):
    with pytest.raises((TypeError, ValueError), match=message):
        alignment_loss(
            _teacher(teacher_value),
            _student(student_value),
            torch.tensor([True] * teacher_value.shape[0]),
        )


def test_all_thirteen_slots_must_share_one_shape():
    value = _tensor([[1.0, 2.0], [3.0, 4.0]])
    final = _tensor([[1.0], [2.0]])

    with pytest.raises(ValueError, match="teacher final_output shape mismatch"):
        alignment_loss(
            _teacher(value, final_output=final),
            _student(value),
            torch.tensor([True, True]),
        )


def test_activation_device_mismatch_is_fatal():
    value = _tensor([[1.0, 2.0], [3.0, 4.0]])
    student_final = torch.empty((2, 2), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="student final_output device mismatch"):
        alignment_loss(
            _teacher(value),
            _student(value, final_output=student_final),
            torch.tensor([True, True]),
        )


def test_mask_device_mismatch_is_fatal():
    value = _tensor([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="mask device mismatch"):
        alignment_loss(
            _teacher(value),
            _student(value),
            torch.empty(2, dtype=torch.bool, device="meta"),
        )


@pytest.mark.parametrize(
    ("mask", "message"),
    [
        (torch.tensor([1, 0], dtype=torch.int64), "mask dtype"),
        (torch.tensor([[True, False]]), "mask must be 1-D"),
        (torch.tensor([True]), "mask length"),
        (torch.tensor([False, False]), "mask selects no tokens"),
    ],
)
def test_mask_contract_is_fatal(mask: Tensor, message: str):
    value = _tensor([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises((TypeError, ValueError), match=message):
        alignment_loss(_teacher(value), _student(value), mask)


@pytest.mark.parametrize("side", ["teacher", "student"])
def test_nonfinite_input_is_fatal_even_when_masked_out(side: str):
    clean = _tensor([[1.0, 2.0], [3.0, 4.0]])
    invalid = clean.clone()
    invalid[1, 0] = torch.nan
    teacher = _teacher(invalid if side == "teacher" else clean)
    student = _student(invalid if side == "student" else clean)

    with pytest.raises(FloatingPointError, match=f"{side}.*non-finite"):
        alignment_loss(teacher, student, torch.tensor([True, False]))


def test_nonfinite_reduction_result_is_fatal():
    largest = torch.finfo(torch.bfloat16).max
    teacher = _teacher(_tensor([[0.0, 0.0]]))
    student = _student(
        torch.full(
            (1, 2), largest, dtype=torch.bfloat16, requires_grad=True
        )
    )

    with pytest.raises(FloatingPointError, match="alignment result.*non-finite"):
        alignment_loss(teacher, student, torch.tensor([True]))


@pytest.mark.parametrize(
    ("token_ids", "message"),
    [
        (torch.tensor([1.0, 2.0]), "token_ids dtype"),
        (torch.tensor([[1, 2]]), "token_ids must be 1-D"),
        (torch.tensor([1]), "token_ids length"),
    ],
)
def test_optional_teacher_token_ids_are_strict(token_ids: Tensor, message: str):
    value = _tensor([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises((TypeError, ValueError), match=message):
        alignment_loss(
            _teacher(value, token_ids=token_ids),
            _student(value),
            torch.tensor([True, True]),
        )


def test_teacher_token_ids_device_mismatch_is_fatal():
    value = _tensor([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="token_ids device mismatch"):
        alignment_loss(
            _teacher(
                value,
                token_ids=torch.empty(2, dtype=torch.int64, device="meta"),
            ),
            _student(value),
            torch.tensor([True, True]),
        )


def test_logits_and_routing_like_side_data_do_not_participate_in_loss():
    value = _tensor([[1.0, 0.0], [0.0, 1.0]])
    student = _student(value.requires_grad_(True))
    logits = torch.ones((2, 3), requires_grad=True)
    routing_decisions = torch.ones((2, 4), requires_grad=True)

    @dataclass(frozen=True)
    class StudentWithSideData:
        router_inputs: tuple[Tensor, ...]
        final_output: Tensor
        logits: Tensor
        routing_decisions: Tensor

    student_with_side_data = StudentWithSideData(
        router_inputs=student.router_inputs,
        final_output=student.final_output,
        logits=logits,
        routing_decisions=routing_decisions,
    )
    report = alignment_loss(
        _teacher(value), student_with_side_data, torch.tensor([True, True])
    )
    report.total.backward()

    assert logits.grad is None
    assert routing_decisions.grad is None


@pytest.mark.parametrize("chunk_size", [0, -1, True, 1.5])
def test_chunk_size_must_be_a_positive_integer(chunk_size: object):
    value = _tensor([[1.0, 2.0]])
    with pytest.raises((TypeError, ValueError), match="chunk_size"):
        alignment_loss(
            _teacher(value),
            _student(value),
            torch.tensor([True]),
            chunk_size=chunk_size,  # type: ignore[arg-type]
        )
