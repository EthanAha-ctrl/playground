from __future__ import annotations

import os
from pathlib import Path

import torch

from ling_student import (
    IndexedSafetensorReader,
    LingStudent,
    PackedAttention,
    load_student_weights,
)


MODEL_DIR = Path("/mnt/s8t/lm_studio/models/Ling-3.0-tiny-fp8")


def _meta(lengths: tuple[int, ...]) -> PackedAttention:
    starts = [0]
    positions: list[int] = []
    for length in lengths:
        starts.append(starts[-1] + length)
        positions.extend(range(length))
    return PackedAttention(
        cu_seqlens=torch.tensor(starts, device="cuda", dtype=torch.int32),
        positions=torch.tensor(positions, device="cuda", dtype=torch.int64),
        max_seqlen=max(lengths),
    )


def _block_output_and_input_gradient(
    block: torch.nn.Module,
    hidden: torch.Tensor,
    attention: PackedAttention,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden = hidden.detach().clone().requires_grad_(True)
    output, router_input = block(hidden, attention)
    probe = torch.linspace(
        -0.5,
        0.5,
        output.shape[-1],
        device=output.device,
        dtype=torch.float32,
    ).unsqueeze(0).expand_as(output)
    loss = (output.float() * probe).sum() + (router_input.float() * probe).sum()
    (input_gradient,) = torch.autograd.grad(loss, hidden)
    return output.detach(), router_input.detach(), input_gradient.detach()


def test_real_packed_kda_mla_backward_and_isolation() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA integration gate requires an available CUDA device")
    assert os.environ.get("FLA_FLASH_KDA") == "0"
    assert os.environ.get("FLA_TILELANG") == "0"
    torch.manual_seed(11)
    student = LingStudent()
    load_student_weights(student, IndexedSafetensorReader(MODEL_DIR))
    student.cuda().train()

    first = torch.tensor([156903, 156904, 991, 992, 993, 994, 995], device="cuda")
    second = torch.tensor([156903, 156904, 881, 882, 883], device="cuda")
    packed_ids = torch.cat((first, second))

    with torch.no_grad():
        packed_hidden = student.embedding(packed_ids)
    for block_index in (0, 3):
        block = student.blocks[block_index]
        packed_block = _block_output_and_input_gradient(
            block, packed_hidden, _meta((len(first), len(second)))
        )
        first_block = _block_output_and_input_gradient(
            block, packed_hidden[: len(first)], _meta((len(first),))
        )
        second_block = _block_output_and_input_gradient(
            block, packed_hidden[len(first) :], _meta((len(second),))
        )
        for component, packed_tensor, first_tensor, second_tensor in zip(
            ("output", "router_input", "input_gradient"),
            packed_block,
            first_block,
            second_block,
            strict=True,
        ):
            torch.testing.assert_close(
                packed_tensor[: len(first)].float(),
                first_tensor.float(),
                rtol=0,
                atol=0,
            )
            second_packed = packed_tensor[len(first) :].float()
            second_reference = second_tensor.float()
            difference = second_packed - second_reference
            if component == "input_gradient":
                assert torch.isfinite(second_packed).all()
                reference_rms = second_reference.square().mean().sqrt()
                normalized_rmse = difference.square().mean().sqrt() / reference_rms
                assert normalized_rmse.item() <= 0.01, (
                    block_index + 1,
                    normalized_rmse.item(),
                )
            else:
                torch.testing.assert_close(
                    second_packed,
                    second_reference,
                    rtol=5e-2,
                    atol=0.05,
                    msg=lambda message: (
                        f"block {block_index + 1} {component} mismatch: {message}"
                    ),
                )

    packed = student(packed_ids, _meta((len(first), len(second))))
    separate_first = student(first, _meta((len(first),)))
    separate_second = student(second, _meta((len(second),)))

    for index, (packed_tap, first_tap, second_tap) in enumerate(
        zip(
            packed.router_inputs,
            separate_first.router_inputs,
            separate_second.router_inputs,
            strict=True,
        ),
        start=1,
    ):
        torch.testing.assert_close(
            packed_tap[: len(first)].float(), first_tap.float(), rtol=0, atol=0
        )
        second_max = (
            packed_tap[len(first) :] - second_tap
        ).float().abs().max().item()
        assert second_max <= 0.05, (index, second_max)

    perturbed_ids = packed_ids.clone()
    perturbed_ids[len(first) :] = torch.tensor([777, 778, 779, 780, 781], device="cuda")
    perturbed = student(perturbed_ids, _meta((len(first), len(second))))
    for index, (baseline_tap, perturbed_tap) in enumerate(
        zip(packed.router_inputs, perturbed.router_inputs, strict=True), start=1
    ):
        torch.testing.assert_close(
            baseline_tap[: len(first)].float(),
            perturbed_tap[: len(first)].float(),
            rtol=0,
            atol=0,
            msg=lambda message: f"packed boundary leak at layer {index}: {message}",
        )

    torch.testing.assert_close(
        packed.final_output[: len(first)].float(),
        separate_first.final_output.float(),
        rtol=4e-2,
        atol=4e-2,
    )
    torch.testing.assert_close(
        packed.final_output[len(first) :].float(),
        separate_second.final_output.float(),
        rtol=5e-2,
        atol=0.25,
    )

    torch.testing.assert_close(
        packed.final_output[: len(first)].float(),
        perturbed.final_output[: len(first)].float(),
        rtol=0,
        atol=0,
    )

    loss = sum(tensor.float().square().mean() for tensor in packed.router_inputs)
    loss = loss + packed.final_output.float().square().mean()
    loss.backward()
    categories = {
        "input_norm": False,
        "attention": False,
        "post_norm": False,
        "shared_expert": False,
    }
    for name, parameter in student.named_parameters():
        if not parameter.requires_grad:
            assert parameter.grad is None
            continue
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().max() > 0, name
        if "input_layernorm" in name:
            categories["input_norm"] = True
        elif ".attention." in name:
            categories["attention"] = True
        elif "post_attention_layernorm" in name:
            categories["post_norm"] = True
        elif "shared_expert" in name:
            categories["shared_expert"] = True
    assert all(categories.values()), categories
    assert student.backend_report == {"kda": "triton", "mla": "cutlass"}
