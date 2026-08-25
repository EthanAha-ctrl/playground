from __future__ import annotations

import os
import hashlib
import json
from pathlib import Path
from collections.abc import Callable

import pynvml
import torch
from functorch.compile import make_boxed_func
from torch import Tensor
from torch._dynamo.backends.common import aot_autograd

from ling_static_kda import static_kda
from ling_static_student import (
    compile_static_student,
    preflight_static_student_runtime,
    validate_static_compile_evidence,
)
from ling_student import LingStudent, _static_cutlass_attention


ADA_UUID = "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9"
TOKENS = 8192
SPANS = 256
AOT_FORWARD = Path(
    "/tmp/torchinductor_admin/3g/"
    "c3g7nasx4wvvv4iveylbndxt5zzwdrflxc42ukulxjuinuyzywmq.py"
)
AOT_BACKWARD = Path(
    "/tmp/torchinductor_admin/ub/"
    "cubykg5kia263fjz3xc3oyywpzxshjkpj3sbmpou7wvwxn7ruag5.py"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _counter_snapshot() -> dict[str, dict[str, int]]:
    from torch._dynamo.utils import counters

    return {
        str(group): {str(key): int(value) for key, value in values.items()}
        for group, values in counters.items()
    }


def _require_static_attention_environment() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA integration gate requires an available CUDA device")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != ADA_UUID:
        raise RuntimeError(
            "CUDA integration gate requires exact CUDA_VISIBLE_DEVICES="
            f"{ADA_UUID}"
        )
    for name, expected in {
        "FLA_DISABLE_BACKEND_DISPATCH": "1",
        "FLA_DISABLE_TENSOR_CACHE": "1",
        "FLA_FLASH_KDA": "0",
        "FLA_TILELANG": "0",
    }.items():
        actual = os.environ.get(name)
        if actual != expected:
            raise RuntimeError(f"{name} drift: expected {expected!r}, got {actual!r}")
    if os.environ.get("FLA_FLASH_KDA_TRAIN") not in {None, "0"}:
        raise RuntimeError("FLA_FLASH_KDA_TRAIN is forbidden")
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(ADA_UUID)
        actual_uuid = str(pynvml.nvmlDeviceGetUUID(handle))
    finally:
        pynvml.nvmlShutdown()
    if actual_uuid != ADA_UUID:
        raise RuntimeError(
            f"Student CUDA gate UUID drift: expected {ADA_UUID}, got {actual_uuid}"
        )
    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError(
            "Student CUDA gate requires Ada compute capability (8, 9), got "
            f"{torch.cuda.get_device_capability()!r}"
        )


def test_whole_student_fullgraph_aotautograd_preserves_checkpoint_policy() -> None:
    _require_static_attention_environment()
    from torch._dynamo import guard_failures
    from torch._dynamo.utils import counters

    counters.clear()
    guard_failures.clear()
    torch.cuda.reset_peak_memory_stats()
    source_before = {
        str(path): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in (AOT_FORWARD, AOT_BACKWARD)
        if path.exists()
    }
    preflight = preflight_static_student_runtime()
    torch.manual_seed(9917)
    student = LingStudent().cuda().train()
    compiled = compile_static_student(student, preflight=preflight)
    input_ids = torch.arange(TOKENS, device="cuda", dtype=torch.int64).remainder_(157_184)
    positions = torch.arange(TOKENS, device="cuda", dtype=torch.int64)
    cu_seqlens = torch.full(
        (SPANS + 1,), TOKENS, device="cuda", dtype=torch.int32
    )
    cu_seqlens[0] = 0
    valid_mask = torch.ones(TOKENS, device="cuda", dtype=torch.bool)
    eligible_mask = torch.zeros(TOKENS, device="cuda", dtype=torch.bool)
    eligible_mask[::257] = True
    teacher_targets = torch.zeros(
        (13, TOKENS, 1_536), device="cuda", dtype=torch.bfloat16
    )
    loss_scale = torch.ones((), device="cuda", dtype=torch.float32)

    total, outputs, components = compiled(
        input_ids,
        positions,
        cu_seqlens,
        valid_mask,
        eligible_mask,
        teacher_targets,
        loss_scale,
    )
    assert torch.isfinite(total)
    assert bool(torch.isfinite(components).all().item())
    total.backward()
    torch.cuda.synchronize()

    assert total.shape == ()
    assert total.dtype is torch.float32
    assert len(outputs) == 13
    assert all(value.shape == (TOKENS, 1_536) for value in outputs)
    assert components.shape == (13, 2)
    gradients = tuple(
        parameter.grad
        for parameter in student.parameters()
        if parameter.requires_grad
    )
    assert gradients
    assert all(gradient is not None for gradient in gradients)
    assert all(bool(torch.isfinite(gradient).all().item()) for gradient in gradients)
    assert not guard_failures
    if not AOT_FORWARD.is_file() or not AOT_BACKWARD.is_file():
        raise RuntimeError("fixed whole-Student AOT source is missing")
    evidence = {
        "backend": "inductor",
        "fullgraph": True,
        "dynamic": False,
        "counters": _counter_snapshot(),
        "aot_forward_program_id": _sha256(AOT_FORWARD),
        "aot_backward_program_id": _sha256(AOT_BACKWARD),
    }
    validate_static_compile_evidence(evidence)
    source_after = {
        str(path): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in (AOT_FORWARD, AOT_BACKWARD)
    }
    if os.environ.get("LING_REQUIRE_AOT_CACHE_RELOAD") == "1":
        if source_before != source_after:
            raise RuntimeError("AOT source inventory mutated during required cache reload")
        inductor = evidence["counters"].get("inductor", {})
        if inductor.get("fxgraph_cache_hit", 0) != 2:
            raise RuntimeError(
                f"required direct AOT cache reload had wrong hit count: {inductor!r}"
            )
        if inductor.get("fxgraph_cache_miss", 0) != 0:
            raise RuntimeError(
                f"required direct AOT cache reload reported a miss: {inductor!r}"
            )
    stats = torch.cuda.memory_stats()
    print(
        "TASK6_WHOLE_STUDENT_EVIDENCE "
        + json.dumps(
            {
                "label": os.environ.get("LING_TASK6_RUN_LABEL", "unspecified"),
                "allocated_bytes": torch.cuda.memory_allocated(),
                "reserved_bytes": torch.cuda.memory_reserved(),
                "max_allocated_bytes": torch.cuda.max_memory_allocated(),
                "max_reserved_bytes": torch.cuda.max_memory_reserved(),
                "active_bytes": int(stats["active_bytes.all.current"]),
                "inactive_split_bytes": int(
                    stats["inactive_split_bytes.all.current"]
                ),
                "trainable_gradient_count": len(gradients),
                "output_count": len(outputs),
                "evidence": evidence,
            },
            sort_keys=True,
        )
    )


def _cu_values(variant: int) -> Tensor:
    if variant == 1:
        prefix = [0, 0, 2048, 2048, 4096, 6144, TOKENS]
    elif variant == 2:
        prefix = [0, 1024, 1024, 3072, 3072, 5120, TOKENS]
    else:
        raise AssertionError(f"unknown cu_seqlens variant: {variant}")
    values = prefix + [TOKENS] * (SPANS + 1 - len(prefix))
    if len(values) != SPANS + 1:
        raise AssertionError("fixed cu_seqlens fixture shape drift")
    return torch.tensor(values, device="cuda", dtype=torch.int32)


def _kda_inputs(seed: int, multiplier: float) -> tuple[Tensor, ...]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (1, TOKENS, 2, 32)
    q = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
    k = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
    g = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        * multiplier
    )
    beta = torch.rand(
        (1, TOKENS, 2),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).mul_(0.6).add_(0.2)
    a_log = torch.tensor([-0.2, 0.1], device="cuda", dtype=torch.float32)
    dt_bias = torch.linspace(-0.3, 0.3, 64, device="cuda", dtype=torch.float32)
    return tuple(
        tensor.detach().requires_grad_(True)
        for tensor in (q, k, v, g, beta, a_log, dt_bias)
    )


def _mla_inputs(seed: int, multiplier: float) -> tuple[Tensor, ...]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    qk_shape = (1, TOKENS, 2, 64)
    value_shape = (1, TOKENS, 2, 32)
    query = torch.randn(
        qk_shape,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).mul_(multiplier)
    key = torch.randn(
        qk_shape,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).mul_(multiplier)
    value = torch.randn(
        value_shape,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    return tuple(
        tensor.detach().requires_grad_(True) for tensor in (query, key, value)
    )


def _probe(shape: tuple[int, ...], offset: float) -> Tensor:
    values = torch.linspace(
        -0.5 + offset,
        0.5 + offset,
        shape[-1],
        device="cuda",
        dtype=torch.float32,
    )
    return values.view(*(1 for _ in shape[:-1]), shape[-1]).expand(shape)


def _public_fla_kda(
    inputs: tuple[Tensor, ...],
    cu_seqlens: Tensor,
) -> Tensor:
    from fla.ops.kda import chunk_kda

    q, k, v, g, beta, a_log, dt_bias = inputs
    output, final_state = chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=a_log,
        dt_bias=dt_bias,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
        cu_seqlens=cu_seqlens,
    )
    if final_state is not None:
        raise RuntimeError("public FLA eager oracle returned an unexpected state")
    return output


def _xformers_cutlass(
    inputs: tuple[Tensor, ...],
    cu_seqlens: Tensor,
) -> Tensor:
    from xformers.ops import memory_efficient_attention
    from xformers.ops.fmha import MemoryEfficientAttentionCutlassOp
    from xformers.ops.fmha.attn_bias import BlockDiagonalCausalMask

    query, key, value = inputs
    boundaries = [int(value) for value in cu_seqlens.cpu().tolist()]
    lengths = [
        right - left
        for left, right in zip(boundaries, boundaries[1:])
        if right > left
    ]
    bias = BlockDiagonalCausalMask.from_seqlens(lengths, device="cuda")
    return memory_efficient_attention(
        query,
        key,
        value,
        attn_bias=bias,
        p=0.0,
        scale=64**-0.5,
        op=MemoryEfficientAttentionCutlassOp,
    )


def _loss_and_gradients(
    operation: Callable[[tuple[Tensor, ...], Tensor], Tensor],
    inputs: tuple[Tensor, ...],
    cu_seqlens: Tensor,
    probe: Tensor,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    output = operation(inputs, cu_seqlens)
    loss = (output.float() * probe).sum()
    gradients = torch.autograd.grad(loss, inputs)
    return output.detach(), tuple(gradient.detach() for gradient in gradients)


def _clone_inputs(inputs: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    return tuple(tensor.detach().clone().requires_grad_(True) for tensor in inputs)


def _compiled_outputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    mla_q: Tensor,
    mla_k: Tensor,
    mla_v: Tensor,
    cu_seqlens: Tensor,
) -> tuple[Tensor, Tensor]:
    kda_output = static_kda(q, k, v, g, beta, a_log, dt_bias, cu_seqlens)
    mla_output = _static_cutlass_attention(
        mla_q,
        mla_k,
        mla_v,
        cu_seqlens,
        64**-0.5,
    )
    return kda_output, mla_output


def _attention_outputs_and_gradients(
    operation: Callable[..., tuple[Tensor, Tensor]],
    inputs: tuple[Tensor, ...],
    cu_seqlens: Tensor,
    kda_probe: Tensor,
    mla_probe: Tensor,
) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, ...]]:
    outputs = operation(*inputs, cu_seqlens)
    if len(outputs) != 2:
        raise AssertionError(
            f"static attention output count drift: expected 2, got {len(outputs)}"
        )
    loss = (outputs[0].float() * kda_probe).sum() + (
        outputs[1].float() * mla_probe
    ).sum()
    gradients = torch.autograd.grad(loss, inputs, allow_unused=True)
    if len(gradients) != 10:
        raise AssertionError(
            "static attention input-gradient count drift: "
            f"expected 10, got {len(gradients)}"
        )
    concrete_gradients: list[Tensor] = []
    for index, (gradient, expected) in enumerate(
        zip(gradients, inputs, strict=True)
    ):
        if gradient is None:
            raise AssertionError(
                f"static attention input gradient {index} is missing"
            )
        if tuple(gradient.shape) != tuple(expected.shape):
            raise AssertionError(
                "static attention input gradient shape drift at "
                f"{index}: expected {tuple(expected.shape)}, "
                f"got {tuple(gradient.shape)}"
            )
        if gradient.dtype is not expected.dtype:
            raise AssertionError(
                "static attention input gradient dtype drift at "
                f"{index}: expected {expected.dtype}, got {gradient.dtype}"
            )
        if not bool(torch.isfinite(gradient).all().item()):
            raise AssertionError(
                f"static attention input gradient {index} is non-finite"
            )
        concrete_gradients.append(gradient.detach())
    detached_outputs: list[Tensor] = []
    for index, output in enumerate(outputs):
        if not bool(torch.isfinite(output).all().item()):
            raise AssertionError(f"static attention output {index} is non-finite")
        detached_outputs.append(output.detach())
    return (
        (detached_outputs[0], detached_outputs[1]),
        tuple(concrete_gradients),
    )


def _assert_compiled_matches_eager(
    actual: tuple[Tensor, ...],
    expected: tuple[Tensor, ...],
    *,
    label: str,
    tolerances: tuple[tuple[float, float], ...] | None = None,
) -> None:
    if len(actual) != len(expected):
        raise AssertionError(
            f"{label} tensor-count drift: expected {len(expected)}, got {len(actual)}"
        )
    if tolerances is None:
        tolerances = ((0.0, 0.0),) * len(expected)
    if len(tolerances) != len(expected):
        raise AssertionError(
            f"{label} tolerance-count drift: expected {len(expected)}, "
            f"got {len(tolerances)}"
        )
    for index, (actual_tensor, expected_tensor, tolerance) in enumerate(
        zip(actual, expected, tolerances, strict=True)
    ):
        if tuple(actual_tensor.shape) != tuple(expected_tensor.shape):
            raise AssertionError(
                f"{label} {index} shape drift: expected "
                f"{tuple(expected_tensor.shape)}, got {tuple(actual_tensor.shape)}"
            )
        if actual_tensor.dtype is not expected_tensor.dtype:
            raise AssertionError(
                f"{label} {index} dtype drift: expected "
                f"{expected_tensor.dtype}, got {actual_tensor.dtype}"
            )
        torch.testing.assert_close(
            actual_tensor,
            expected_tensor,
            rtol=tolerance[0],
            atol=tolerance[1],
            msg=lambda message: f"{label} {index} value drift: {message}",
        )


def _counter_total(name: str) -> int:
    return sum(torch._dynamo.utils.counters[name].values())


def test_real_packed_kda_mla_backward_and_isolation() -> None:
    _require_static_attention_environment()
    torch.manual_seed(11)
    cu_seqlens = _cu_values(1)

    for variant, (seed, multiplier) in enumerate(((19, 0.7), (29, 1.3)), start=1):
        if variant == 2:
            cu_seqlens.copy_(_cu_values(2))
        kda_inputs = _kda_inputs(seed, multiplier)
        kda_probe = _probe(tuple(kda_inputs[2].shape), variant / 20)
        static_output, static_gradients = _loss_and_gradients(
            lambda values, cu: static_kda(*values, cu),
            _clone_inputs(kda_inputs),
            cu_seqlens,
            kda_probe,
        )
        eager_output, eager_gradients = _loss_and_gradients(
            _public_fla_kda,
            _clone_inputs(kda_inputs),
            cu_seqlens,
            kda_probe,
        )
        torch.testing.assert_close(static_output, eager_output, rtol=0, atol=0)
        for index, (actual, expected) in enumerate(
            zip(static_gradients, eager_gradients, strict=True)
        ):
            torch.testing.assert_close(
                actual.float(),
                expected.float(),
                rtol=2e-2,
                atol=2e-2,
                msg=lambda message: f"KDA gradient {index} mismatch: {message}",
            )

        mla_inputs = _mla_inputs(seed + 100, multiplier)
        mla_probe = _probe(tuple(mla_inputs[2].shape), variant / 25)
        static_mla, static_mla_gradients = _loss_and_gradients(
            lambda values, cu: _static_cutlass_attention(
                *values,
                cu,
                64**-0.5,
            ),
            _clone_inputs(mla_inputs),
            cu_seqlens,
            mla_probe,
        )
        eager_mla, eager_mla_gradients = _loss_and_gradients(
            _xformers_cutlass,
            _clone_inputs(mla_inputs),
            cu_seqlens,
            mla_probe,
        )
        torch.testing.assert_close(
            static_mla.float(), eager_mla.float(), rtol=0, atol=0
        )
        for index, (actual, expected) in enumerate(
            zip(static_mla_gradients, eager_mla_gradients, strict=True)
        ):
            torch.testing.assert_close(
                actual.float(),
                expected.float(),
                rtol=1e-2,
                atol=1e-2,
                msg=lambda message: f"MLA gradient {index} mismatch: {message}",
            )

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    graphs: list[torch.fx.GraphModule] = []

    def compile_graph(
        graph: torch.fx.GraphModule,
        example_inputs: list[Tensor],
    ) -> Callable[..., object]:
        del example_inputs
        graphs.append(graph)
        return make_boxed_func(graph.forward)

    captured = torch.compile(
        _compiled_outputs,
        fullgraph=True,
        dynamic=False,
        backend=aot_autograd(
            fw_compiler=compile_graph,
            bw_compiler=compile_graph,
        ),
    )
    cu_seqlens.copy_(_cu_values(1))
    for variant, (seed, multiplier) in enumerate(((41, 0.8), (53, 1.2)), start=1):
        if variant == 2:
            cu_seqlens.copy_(_cu_values(2))
        kda_inputs = _kda_inputs(seed, multiplier)
        mla_inputs = _mla_inputs(seed + 100, multiplier)
        all_inputs = (*kda_inputs, *mla_inputs)
        kda_probe = _probe(tuple(kda_inputs[2].shape), variant / 30)
        mla_probe = _probe(tuple(mla_inputs[2].shape), variant / 35)
        outputs = captured(
            *all_inputs,
            cu_seqlens,
        )
        loss = (outputs[0].float() * kda_probe).sum() + (
            outputs[1].float() * mla_probe
        ).sum()
        gradients = torch.autograd.grad(loss, all_inputs, allow_unused=True)
        for index, gradient in enumerate(gradients):
            if gradient is None:
                raise AssertionError(f"compiled attention input {index} has no gradient")
            if not torch.isfinite(gradient).all():
                raise AssertionError(
                    f"compiled attention input {index} gradient is non-finite"
                )

    if len(graphs) != 2:
        raise AssertionError(
            f"expected one forward/backward specialization, got {len(graphs)} graphs"
        )
    forward_targets = tuple(node.target for node in graphs[0].graph.nodes)
    backward_targets = tuple(node.target for node in graphs[1].graph.nodes)
    assert torch.ops.ling.kda_fwd.default in forward_targets
    assert torch.ops.aten._efficient_attention_forward.default in forward_targets
    assert torch.ops.ling.kda_bwd.default in backward_targets
    assert torch.ops.aten._efficient_attention_backward.default in backward_targets
    assert not any(
        "fla" in str(target).lower() or "ChunkKDAFunction" in str(target)
        for target in (*forward_targets, *backward_targets)
    )
    assert _counter_total("graph_break") == 0
    assert _counter_total("recompiles") == 0

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled = torch.compile(
        _compiled_outputs,
        fullgraph=True,
        dynamic=False,
        backend="inductor",
    )
    cu_seqlens.copy_(_cu_values(1))
    for variant, (seed, multiplier) in enumerate(((61, 0.9), (71, 1.1)), start=1):
        if variant == 2:
            cu_seqlens.copy_(_cu_values(2))
        eager_inputs = (
            *_kda_inputs(seed, multiplier),
            *_mla_inputs(seed + 100, multiplier),
        )
        compiled_inputs = _clone_inputs(eager_inputs)
        kda_probe = _probe(tuple(eager_inputs[2].shape), variant / 40)
        mla_probe = _probe(tuple(eager_inputs[9].shape), variant / 45)
        eager_outputs, eager_gradients = _attention_outputs_and_gradients(
            _compiled_outputs,
            eager_inputs,
            cu_seqlens,
            kda_probe,
            mla_probe,
        )
        compiled_outputs, compiled_gradients = _attention_outputs_and_gradients(
            compiled,
            compiled_inputs,
            cu_seqlens,
            kda_probe,
            mla_probe,
        )
        _assert_compiled_matches_eager(
            compiled_outputs,
            eager_outputs,
            label=f"Inductor variant {variant} output",
        )
        _assert_compiled_matches_eager(
            compiled_gradients,
            eager_gradients,
            label=f"Inductor variant {variant} input gradient",
            tolerances=((0.0, 0.0),) * 7 + ((1e-2, 1e-2),) * 3,
        )
    if torch._dynamo.utils.counters["stats"]["unique_graphs"] != 1:
        raise AssertionError(
            "expected one Inductor static specialization, got "
            f"{torch._dynamo.utils.counters['stats']['unique_graphs']}"
        )
    assert _counter_total("graph_break") == 0
    assert _counter_total("recompiles") == 0
