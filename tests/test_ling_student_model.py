from __future__ import annotations

import builtins
import enum
import os
import json
import re
import subprocess
import sys
import types
from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.fx.experimental.proxy_tensor import make_fx
from torch._subclasses.fake_tensor import FakeTensorMode

import ling_student
from ling_contract import CONFIG_PATH, load_config
from ling_student import (
    ATTENTION_PATTERN,
    LingStudent,
    LingStudentConfig,
    MLAAttention,
    PackedAttention,
    StudentForward,
    validate_packed_attention,
    validate_training_backends,
)


def _tiny_config() -> LingStudentConfig:
    return LingStudentConfig(
        vocab_size=37,
        hidden_size=8,
        num_heads=2,
        head_dim=4,
        q_lora_rank=4,
        kv_lora_rank=4,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        shared_intermediate_size=6,
        max_position_embeddings=32,
        short_conv_kernel_size=3,
    )


def _cpu_meta(lengths: tuple[int, ...]) -> PackedAttention:
    starts = [0]
    positions: list[int] = []
    for length in lengths:
        starts.append(starts[-1] + length)
        positions.extend(range(length))
    return PackedAttention(
        cu_seqlens=torch.tensor(starts, dtype=torch.int32),
        positions=torch.tensor(positions, dtype=torch.int64),
        max_seqlen=max(lengths),
    )


def test_student_has_exact_attention_pattern_and_no_router() -> None:
    student = LingStudent(_tiny_config())

    assert tuple(block.kind for block in student.blocks) == ATTENTION_PATTERN
    assert len(student.blocks) == 12
    names = tuple(name.lower() for name, _ in student.named_parameters())
    assert not any(
        "router" in name or ".experts." in name or "expert_bias" in name
        for name in names
    )
    assert all(hasattr(block, "shared_expert") for block in student.blocks)


def test_static_forward_retains_non_reentrant_checkpoint_for_all_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    student = LingStudent(_tiny_config())

    class StaticBlock(nn.Module):
        kind = "KDA"

        def forward_static(
            self,
            hidden: torch.Tensor,
            positions: torch.Tensor,
            cu_seqlens: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del positions, cu_seqlens
            return hidden + 1, hidden

    student.blocks = nn.ModuleList(StaticBlock() for _ in range(12))
    calls: list[bool | None] = []
    real_checkpoint = ling_student.activation_checkpoint.checkpoint

    def recording_checkpoint(function, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(kwargs.get("use_reentrant"))
        return real_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(
        ling_student.activation_checkpoint,
        "checkpoint",
        recording_checkpoint,
    )
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    output = student.static_forward(
        torch.tensor([2, 3], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int64),
        torch.tensor([0, 2], dtype=torch.int32),
    )

    assert calls == [False] * 12
    assert len(output) == 13
    assert all(value.shape == (2, 8) for value in output)


def test_static_compiler_seals_raw_student_forward_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    student = LingStudent(_tiny_config())

    def fake_compile(module, **kwargs):  # type: ignore[no-untyped-def]
        del kwargs
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)
    import ling_static_kda
    from ling_static_student import (
        compile_static_student,
        preflight_static_student_runtime,
    )

    monkeypatch.setattr(ling_student, "validate_training_backends", lambda: None)
    monkeypatch.setattr(ling_student, "prepare_static_student_runtime", lambda: None)
    monkeypatch.setattr(ling_static_kda, "resolve_static_kda_backend", lambda: None)
    preflight = preflight_static_student_runtime()
    compile_static_student(student, preflight=preflight)

    with pytest.raises(RuntimeError, match="raw/eager Student forward is sealed"):
        student(
            torch.tensor([2], dtype=torch.int64),
            _cpu_meta((1,)),
            return_logits=False,
        )


def test_static_seal_allows_explicit_eval_inference_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    student = LingStudent(_tiny_config()).eval()

    class ZeroAttention(nn.Module):
        def forward(self, hidden: torch.Tensor, attention: PackedAttention) -> torch.Tensor:
            del attention
            return torch.zeros_like(hidden)

    for block in student.blocks:
        block.attention = ZeroAttention()
        for parameter in block.shared_expert.parameters():
            nn.init.zeros_(parameter)
    monkeypatch.setattr(
        ling_student,
        "validate_packed_attention",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(ling_student, "validate_training_backends", lambda: None)
    student.seal_for_static_execution()

    with torch.inference_mode():
        result = student(
            torch.tensor([2], dtype=torch.int64),
            _cpu_meta((1,)),
            return_logits=False,
        )

    assert isinstance(result, StudentForward)
    assert result.final_output.shape == (1, student.config.hidden_size)


def test_static_seal_rejects_eval_forward_without_inference_mode() -> None:
    student = LingStudent(_tiny_config()).eval()
    student.seal_for_static_execution()

    with torch.no_grad(), pytest.raises(RuntimeError, match="only eval mode inside"):
        student(
            torch.tensor([2], dtype=torch.int64),
            _cpu_meta((1,)),
            return_logits=False,
        )


def test_static_seal_rejects_training_forward_inside_inference_mode() -> None:
    student = LingStudent(_tiny_config()).train()
    student.seal_for_static_execution()

    with torch.inference_mode(), pytest.raises(
        RuntimeError, match="only eval mode inside"
    ):
        student(
            torch.tensor([2], dtype=torch.int64),
            _cpu_meta((1,)),
            return_logits=False,
        )


def test_default_config_is_the_approved_ling_student() -> None:
    config = LingStudentConfig()

    assert config.vocab_size == 157_184
    assert config.hidden_size == 1_536
    assert config.num_blocks == 12
    assert config.max_position_embeddings == 131_072
    assert config.safe_gate is True
    assert config.lower_bound == -5.0
    assert config.attention_pattern == ("KDA", "KDA", "KDA", "MLA") * 3


def test_mla_rope_matches_native_gptj_pair_interleaved_oracle() -> None:
    attention = MLAAttention(_tiny_config())
    query = torch.tensor(
        [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]],
        dtype=torch.bfloat16,
    )
    key = torch.tensor([[[9.0, 10.0, 11.0, 12.0]]], dtype=torch.bfloat16)
    positions = torch.tensor([7], dtype=torch.int64)

    actual_query, actual_key = attention._apply_interleaved_rope(
        query, key, positions
    )

    frequencies = torch.outer(
        positions.float(), attention.inv_frequency.float()
    )
    cosine = frequencies.cos().to(torch.bfloat16).unsqueeze(1)
    sine = frequencies.sin().to(torch.bfloat16).unsqueeze(1)

    def native_gptj(hidden: torch.Tensor) -> torch.Tensor:
        pairs = hidden.reshape(*hidden.shape[:-1], -1, 2)
        even = pairs[..., 0]
        odd = pairs[..., 1]
        return torch.stack(
            (even * cosine - odd * sine, odd * cosine + even * sine), dim=-1
        ).flatten(-2)

    torch.testing.assert_close(
        actual_query, native_gptj(query), rtol=0, atol=0
    )
    torch.testing.assert_close(actual_key, native_gptj(key), rtol=0, atol=0)


def test_backend_report_requires_every_real_attention_path_to_execute() -> None:
    student = LingStudent(_tiny_config())

    with pytest.raises(RuntimeError, match="student block 1 KDA backend has not executed"):
        _ = student.backend_report


def test_backend_report_detects_execution_backend_drift() -> None:
    student = LingStudent(_tiny_config())
    for block in student.blocks:
        block.attention._executed_backend = block.kind.lower()  # type: ignore[attr-defined]
    student.blocks[0].attention._executed_backend = "flash"  # type: ignore[attr-defined]

    with pytest.raises(RuntimeError, match="student block 1 KDA backend drift"):
        _ = student.backend_report


def test_backend_report_aggregates_successful_execution_records() -> None:
    student = LingStudent(_tiny_config())
    for block in student.blocks:
        expected = "triton" if block.kind == "KDA" else "cutlass"
        block.attention._executed_backend = expected  # type: ignore[attr-defined]

    assert student.backend_report == {"kda": "triton", "mla": "cutlass"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"num_blocks": 11}, "num_blocks"),
        ({"attention_pattern": ("MLA",) * 12}, "attention_pattern"),
        ({"safe_gate": False}, "safe_gate"),
        ({"lower_bound": -4.0}, "lower_bound"),
        ({"dtype": torch.float32}, "dtype"),
    ],
)
def test_config_rejects_architecture_drift(change: dict[str, object], message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        replace(_tiny_config(), **change)


def test_frozen_vocabulary_and_final_norm_are_independent() -> None:
    student = LingStudent(_tiny_config())

    assert not student.embedding.weight.requires_grad
    assert not student.lm_head.weight.requires_grad
    assert not student.final_norm.weight.requires_grad
    assert student.embedding.weight.data_ptr() != student.lm_head.weight.data_ptr()
    trainable = {name for name, parameter in student.named_parameters() if parameter.requires_grad}
    assert trainable
    assert all(
        name not in {"embedding.weight", "lm_head.weight", "final_norm.weight"}
        for name in trainable
    )


def test_block_tap_is_parameterized_post_attention_norm_output() -> None:
    student = LingStudent(_tiny_config())
    block = student.blocks[0]

    class ConstantAttention(nn.Module):
        def forward(self, hidden: torch.Tensor, attention: PackedAttention) -> torch.Tensor:
            del attention
            return torch.full_like(hidden, 0.25)

    block.attention = ConstantAttention()
    for parameter in block.shared_expert.parameters():
        nn.init.zeros_(parameter)
    hidden = torch.arange(24, dtype=torch.bfloat16).reshape(3, 8) / 8
    expected_residual = hidden + torch.full_like(hidden, 0.25)
    expected_router = block.post_attention_layernorm(expected_residual)

    output, router_input = block(hidden, _cpu_meta((3,)))

    torch.testing.assert_close(router_input, expected_router, rtol=0, atol=0)
    torch.testing.assert_close(output, expected_residual, rtol=0, atol=0)
    assert router_input.data_ptr() != output.data_ptr()


@pytest.mark.parametrize(
    ("cu", "positions", "max_seqlen", "message"),
    [
        ([1, 3], [0, 1, 2], 3, "start at zero"),
        ([0, 2, 2, 3], [0, 1, 0], 2, "strict"),
        ([0, 2], [0, 1, 2], 2, "complete partition"),
        ([0, 2, 3], [0, 1, 2], 2, "positions"),
        ([0, 2, 3], [0, 1, 0], 1, "max_seqlen"),
    ],
)
def test_packed_metadata_rejects_boundary_drift_before_backend_use(
    cu: list[int], positions: list[int], max_seqlen: int, message: str
) -> None:
    meta = PackedAttention(
        cu_seqlens=torch.tensor(cu, dtype=torch.int32),
        positions=torch.tensor(positions, dtype=torch.int64),
        max_seqlen=max_seqlen,
    )
    with pytest.raises((TypeError, ValueError), match=message):
        validate_packed_attention(meta, token_count=3)


def test_valid_cpu_metadata_is_rejected_because_training_requires_cuda() -> None:
    with pytest.raises(TypeError, match="CUDA int32"):
        validate_packed_attention(_cpu_meta((2, 1)), token_count=3)


def test_non_triton_kda_backends_are_fatal_configuration_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLA_DISABLE_BACKEND_DISPATCH", "1")
    monkeypatch.setenv("FLA_DISABLE_TENSOR_CACHE", "1")
    monkeypatch.delenv("FLA_FLASH_KDA", raising=False)
    with pytest.raises(RuntimeError, match="FLA_FLASH_KDA=0"):
        validate_training_backends()

    monkeypatch.setenv("FLA_FLASH_KDA", "1")
    with pytest.raises(RuntimeError, match="FlashKDA"):
        validate_training_backends()

    monkeypatch.setenv("FLA_FLASH_KDA", "0")
    monkeypatch.delenv("FLA_TILELANG", raising=False)
    with pytest.raises(RuntimeError, match="FLA_TILELANG=0"):
        validate_training_backends()

    monkeypatch.setenv("FLA_TILELANG", "1")
    with pytest.raises(RuntimeError, match="TileLang"):
        validate_training_backends()

    monkeypatch.setenv("FLA_TILELANG", "0")
    validate_training_backends()


@pytest.mark.parametrize(
    "name",
    ["FLA_DISABLE_BACKEND_DISPATCH", "FLA_DISABLE_TENSOR_CACHE"],
)
def test_training_backend_gate_requires_cache_and_dispatch_seal(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    for required_name, required_value in {
        "FLA_DISABLE_BACKEND_DISPATCH": "1",
        "FLA_DISABLE_TENSOR_CACHE": "1",
        "FLA_FLASH_KDA": "0",
        "FLA_TILELANG": "0",
    }.items():
        monkeypatch.setenv(required_name, required_value)
    monkeypatch.delenv(name)

    with pytest.raises(RuntimeError, match=f"{name}=1"):
        validate_training_backends()


def test_static_kda_registers_fixed_fake_and_autograd_abi() -> None:
    from ling_static_kda import static_kda

    q = torch.empty((1, 17, 2, 4), device="meta", dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    g = torch.empty_like(q)
    beta = torch.empty((1, 17, 2), device="meta", dtype=torch.bfloat16)
    a_log = torch.empty((2,), device="meta", dtype=torch.float32)
    dt_bias = torch.empty((8,), device="meta", dtype=torch.float32)
    cu_seqlens = torch.empty((7,), device="meta", dtype=torch.int32)
    inputs = (q, k, v, g, beta, a_log, dt_bias)
    differentiable = tuple(tensor.requires_grad_(True) for tensor in inputs)

    output = static_kda(*differentiable, cu_seqlens)
    gradients = torch.autograd.grad(output.float().sum(), differentiable)

    assert output.shape == v.shape
    assert output.dtype is torch.bfloat16
    assert tuple(gradient.shape for gradient in gradients) == tuple(
        tensor.shape for tensor in differentiable
    )
    assert str(torch.ops.ling.kda_fwd.default._schema) == (
        "ling::kda_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
        "Tensor A_log, Tensor dt_bias, Tensor cu_seqlens) -> Tensor"
    )
    assert str(torch.ops.ling.kda_bwd.default._schema) == (
        "ling::kda_bwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
        "Tensor A_log, Tensor dt_bias, Tensor cu_seqlens, Tensor grad_output) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    )


@pytest.mark.parametrize(
    "drift",
    ("device", "dtype", "shape", "contiguity"),
)
def test_static_kda_fake_forward_rejects_metadata_drift(drift: str) -> None:
    import ling_static_kda

    shape = (1, 17, 2, 4)
    values = [
        torch.empty(shape, device="meta", dtype=torch.bfloat16)
        for _ in range(4)
    ]
    values.extend(
        (
            torch.empty((1, 17, 2), device="meta", dtype=torch.bfloat16),
            torch.empty((2,), device="meta", dtype=torch.float32),
            torch.empty((8,), device="meta", dtype=torch.float32),
            torch.empty((7,), device="meta", dtype=torch.int32),
        )
    )
    if drift == "device":
        values[1] = torch.empty(shape, device="cpu", dtype=torch.bfloat16)
    elif drift == "dtype":
        values[4] = torch.empty((1, 17, 2), device="meta", dtype=torch.float32)
    elif drift == "shape":
        values[6] = torch.empty((7,), device="meta", dtype=torch.float32)
    elif drift == "contiguity":
        values[2] = torch.empty(
            (1, 2, 17, 4), device="meta", dtype=torch.bfloat16
        ).transpose(1, 2)
    else:
        raise AssertionError(f"unknown metadata drift: {drift}")

    with pytest.raises(RuntimeError, match="static KDA"):
        ling_static_kda._kda_fwd_fake(*values)


@pytest.mark.parametrize(
    "drift",
    ("device", "dtype", "shape", "contiguity"),
)
def test_static_kda_fake_backward_rejects_grad_output_metadata_drift(
    drift: str,
) -> None:
    import ling_static_kda

    shape = (1, 17, 2, 4)
    values = [
        torch.empty(shape, device="meta", dtype=torch.bfloat16)
        for _ in range(4)
    ]
    values.extend(
        (
            torch.empty((1, 17, 2), device="meta", dtype=torch.bfloat16),
            torch.empty((2,), device="meta", dtype=torch.float32),
            torch.empty((8,), device="meta", dtype=torch.float32),
            torch.empty((7,), device="meta", dtype=torch.int32),
        )
    )
    grad_output = torch.empty(shape, device="meta", dtype=torch.bfloat16)
    if drift == "device":
        grad_output = torch.empty(shape, device="cpu", dtype=torch.bfloat16)
    elif drift == "dtype":
        grad_output = torch.empty(shape, device="meta", dtype=torch.float32)
    elif drift == "shape":
        grad_output = torch.empty((1, 16, 2, 4), device="meta", dtype=torch.bfloat16)
    elif drift == "contiguity":
        grad_output = torch.empty(
            (1, 2, 17, 4), device="meta", dtype=torch.bfloat16
        ).transpose(1, 2)
    else:
        raise AssertionError(f"unknown grad-output drift: {drift}")

    with pytest.raises(RuntimeError, match="static KDA grad_output"):
        ling_static_kda._kda_bwd_fake(*values, grad_output)


def test_public_fla_kda_is_rejected_by_fullgraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in {
        "FLA_DISABLE_BACKEND_DISPATCH": "1",
        "FLA_DISABLE_TENSOR_CACHE": "1",
        "FLA_FLASH_KDA": "0",
        "FLA_TILELANG": "0",
    }.items():
        monkeypatch.setenv(name, value)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            r'''
import re
import torch
from fla.ops.kda import chunk_kda

shape = (1, 17, 2, 4)
values = (
    torch.empty(shape, device="meta", dtype=torch.bfloat16),
    torch.empty(shape, device="meta", dtype=torch.bfloat16),
    torch.empty(shape, device="meta", dtype=torch.bfloat16),
    torch.empty(shape, device="meta", dtype=torch.bfloat16),
    torch.empty((1, 17, 2), device="meta", dtype=torch.bfloat16),
    torch.empty((2,), device="meta", dtype=torch.float32),
    torch.empty((8,), device="meta", dtype=torch.float32),
    torch.empty((7,), device="meta", dtype=torch.int32),
)

def public_kda(*inputs):
    output, _ = chunk_kda(
        q=inputs[0], k=inputs[1], v=inputs[2], g=inputs[3], beta=inputs[4],
        A_log=inputs[5], dt_bias=inputs[6], cu_seqlens=inputs[7],
        output_final_state=False, use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True, safe_gate=True, lower_bound=-5.0,
    )
    return output

try:
    torch.compile(
        public_kda, fullgraph=True, dynamic=False, backend="eager"
    )(*values)
except torch._dynamo.exc.Unsupported as error:
    if re.search(r"skip function|graph break|disable", str(error), re.I) is None:
        raise
else:
    raise RuntimeError("public FLA KDA unexpectedly entered a full graph")
''',
        ],
        check=False,
        capture_output=True,
        text=True,
        env=dict(os.environ),
    )
    assert result.returncode == 0, result.stderr


def test_static_kda_cpu_synthetic_backend_is_not_production_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in {
        "FLA_DISABLE_BACKEND_DISPATCH": "1",
        "FLA_DISABLE_TENSOR_CACHE": "1",
        "FLA_FLASH_KDA": "0",
        "FLA_TILELANG": "0",
        "FLA_FLASH_KDA_TRAIN": "0",
    }.items():
        monkeypatch.setenv(name, value)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            r'''
import json
import torch
torch.cuda.is_available = lambda: True
torch.cuda.get_device_capability = lambda: (8, 9)
from ling_static_kda import resolve_static_kda_backend
print(json.dumps(resolve_static_kda_backend(), sort_keys=True))
''',
        ],
        check=False,
        capture_output=True,
        text=True,
        env=dict(os.environ),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert re.fullmatch(
        r"[0-9a-f]{64}", payload["configured_identity_sha256"]
    )
    configured = load_config(CONFIG_PATH).runtime.static_attention_backend
    assert payload["configured_identity_sha256"] != (
        configured["kda_provider_sha256"]
    )
    provider = payload["provider"]
    assert provider["distribution"]["name"] == "fla-core"
    assert provider["distribution"]["version"] == "0.5.1"
    assert provider["distribution"]["root_relative_path"] == (
        "lib/python3.10/site-packages"
    )
    assert provider["distribution"]["owner_uid"] == os.getuid()
    assert provider["distribution"]["device"] > 0
    assert provider["distribution"]["inode"] > 0
    assert provider["distribution"]["directory"] is True
    assert set(provider["callables"]) == {
        "chunk_kda_fwd",
        "chunk_kda_bwd",
        "prepare_chunk_indices",
        "l2norm_fwd",
        "l2norm_bwd",
    }
    for identity in provider["callables"].values():
        assert isinstance(identity["module"], str) and identity["module"]
        assert isinstance(identity["qualname"], str) and identity["qualname"]
        assert isinstance(identity["signature"], dict) and identity["signature"]
        assert isinstance(identity["implementation_signature"], dict)
        assert re.fullmatch(
            r"[0-9a-f]{64}", identity["canonical_identity_sha256"]
        )
        assert re.fullmatch(
            r"[0-9a-f]{64}", identity["dependency_graph_sha256"]
        )
        assert identity["dependency_node_count"] > 0
        assert "python-function" in identity["dependency_kinds"]
        assert identity["code_chain"]
        for code in identity["code_chain"]:
            assert re.fullmatch(r"[0-9a-f]{64}", code["code_identity_sha256"])
            assert re.fullmatch(
                r"[0-9a-f]{64}", code["callable_identity_sha256"]
            )
            assert re.fullmatch(r"[0-9a-f]{64}", code["defaults_sha256"])
            assert re.fullmatch(r"[0-9a-f]{64}", code["kwdefaults_sha256"])
            assert re.fullmatch(r"[0-9a-f]{64}", code["closure_sha256"])
            assert code["source_relative_path"] in provider["source_files"]
    distributions = set()
    for source in provider["source_files"].values():
        assert source["owner_uid"] == os.getuid()
        assert source["nlink"] == 1
        assert source["regular"] is True
        assert source["device"] > 0
        assert source["inode"] > 0
        assert re.fullmatch(r"[0-9a-f]{64}", source["sha256"])
        assert isinstance(source["distribution_version"], str)
        distributions.add(source["distribution_name"])
    assert distributions == {"fla-core", "torch", "triton"}


@pytest.mark.parametrize("mutation", ("constant", "default", "closure"))
def test_static_kda_callable_digest_binds_non_bytecode_identity(
    mutation: str,
) -> None:
    from ling_static_kda import _canonical_callable_digest

    if mutation == "constant":
        def target() -> int:
            return 1

        before = _canonical_callable_digest(target)
        original = target.__code__
        constants = tuple(2 if value == 1 else value for value in original.co_consts)
        target.__code__ = original.replace(co_consts=constants)
        assert target.__code__.co_code == original.co_code
    elif mutation == "default":
        def target(value: int = 1) -> int:
            return value

        before = _canonical_callable_digest(target)
        target.__defaults__ = (2,)
    elif mutation == "closure":
        def factory(value: int):
            def target() -> int:
                return value
            return target

        target = factory(1)
        before = _canonical_callable_digest(target)
        replacement = factory(2)
        assert target.__code__.co_code == replacement.__code__.co_code
        target = replacement
    else:
        raise AssertionError(f"unknown callable mutation: {mutation}")

    assert _canonical_callable_digest(target) != before


def test_static_kda_callable_digest_rejects_unsafe_closure_content() -> None:
    from ling_static_kda import _canonical_callable_digest

    def factory(value: object):
        def target() -> object:
            return value
        return target

    with pytest.raises(RuntimeError, match="safely canonicalize"):
        _canonical_callable_digest(factory(object()))


def _global_helper_identity_fixture() -> int:
    return 1


def _global_target_identity_fixture() -> int:
    return _global_helper_identity_fixture()


def _global_cycle_left_fixture() -> object:
    return _global_cycle_right_fixture


def _global_cycle_right_fixture() -> object:
    return _global_cycle_left_fixture


def _backend_receiver_target_fixture(arch: str) -> int:
    return _backend_class_fixture.get_shared_memory(arch)


def _instance_receiver_target_fixture() -> int:
    return _instance_receiver_fixture.read()


def test_static_kda_callable_digest_rejects_function_owned_builtins() -> None:
    from ling_static_kda import _canonical_callable_digest

    def template(values: list[int]) -> int:
        return len(values)

    standard = types.FunctionType(
        template.__code__,
        {
            "__name__": "static_kda_builtins_fixture",
            "__builtins__": builtins.__dict__,
        },
        "target",
    )
    forged = types.FunctionType(
        template.__code__,
        {
            "__name__": "static_kda_builtins_fixture",
            "__builtins__": {"len": lambda _values: 999},
        },
        "target",
    )
    standard.__qualname__ = forged.__qualname__ = "target"

    assert standard([1]) == 1
    assert forged([1]) == 999
    assert _canonical_callable_digest(standard)
    with pytest.raises(RuntimeError, match="builtins"):
        _canonical_callable_digest(forged)


def test_static_kda_callable_digest_binds_real_fla_backend_receiver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fla.utils._device import Backend, check_shared_mem
    from ling_static_kda import _canonical_callable_digest

    namespace = {
        "__name__": "static_kda_backend_fixture",
        "__builtins__": builtins.__dict__,
        "_backend_class_fixture": Backend,
    }
    target = types.FunctionType(
        _backend_receiver_target_fixture.__code__,
        namespace,
        "target",
    )
    target.__qualname__ = "target"
    before = _canonical_callable_digest(target)
    assert _canonical_callable_digest(target) == before
    assert target("unknown") == Backend.DEFAULT.value

    fake_backend = enum.Enum(
        "Backend",
        {
            "ADA": Backend.ADA.value,
            "AMPERE": Backend.AMPERE.value,
            "HOPPER": Backend.HOPPER.value,
            "DEFAULT": 999,
            "DEFAULT_ALIAS": 999,
        },
        module=Backend.__module__,
        qualname=Backend.__qualname__,
    )
    fake_backend.get_shared_memory = classmethod(
        Backend.get_shared_memory.__func__
    )
    namespace["_backend_class_fixture"] = fake_backend

    assert target("unknown") == 999
    assert _canonical_callable_digest(target) != before

    real_function = check_shared_mem.__wrapped__
    real_before = _canonical_callable_digest(real_function)
    assert _canonical_callable_digest(real_function) == real_before
    monkeypatch.setitem(real_function.__globals__, "Backend", fake_backend)
    assert _canonical_callable_digest(real_function) != real_before


def test_static_kda_callable_digest_rejects_mutable_instance_receiver() -> None:
    from ling_static_kda import _canonical_callable_digest

    class Receiver:
        def __init__(self, value: int) -> None:
            self.value = value

        def read(self) -> int:
            return self.value

    namespace = {
        "__name__": "static_kda_instance_receiver_fixture",
        "__builtins__": builtins.__dict__,
        "_instance_receiver_fixture": Receiver(1),
    }
    target = types.FunctionType(
        _instance_receiver_target_fixture.__code__,
        namespace,
        "target",
    )
    target.__qualname__ = "target"

    with pytest.raises(RuntimeError, match="instance receiver"):
        _canonical_callable_digest(target)


def test_static_kda_callable_digest_binds_actual_referenced_global_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ling_static_kda import _canonical_callable_digest

    target = _global_target_identity_fixture
    code_before = target.__code__.co_code
    before = _canonical_callable_digest(target)

    def replacement() -> int:
        return 2

    assert target() == 1
    monkeypatch.setitem(
        target.__globals__,
        "_global_helper_identity_fixture",
        replacement,
    )
    assert target.__code__.co_code == code_before
    assert target() == 2
    assert _canonical_callable_digest(target) != before


def test_static_kda_callable_digest_uses_stable_references_for_global_cycle() -> None:
    from ling_static_kda import _canonical_callable_digest

    first = _canonical_callable_digest(_global_cycle_left_fixture)
    second = _canonical_callable_digest(_global_cycle_left_fixture)

    assert re.fullmatch(r"[0-9a-f]{64}", first)
    assert second == first


def test_static_kda_callable_digest_binds_real_fla_helper_and_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in {
        "FLA_DISABLE_BACKEND_DISPATCH": "1",
        "FLA_DISABLE_TENSOR_CACHE": "1",
        "FLA_FLASH_KDA": "0",
        "FLA_TILELANG": "0",
        "FLA_FLASH_KDA_TRAIN": "0",
    }.items():
        monkeypatch.setenv(name, value)

    from fla.modules.l2norm import l2norm_fwd
    from fla.ops.kda.chunk_fwd import chunk_kda_fwd
    from ling_static_kda import _canonical_callable_digest

    before = _canonical_callable_digest(chunk_kda_fwd)
    helper = chunk_kda_fwd.__globals__["chunk_kda_fwd_intra"]
    assert isinstance(helper, types.FunctionType)

    def replacement_helper(*args: object, **kwargs: object) -> object:
        return helper(*args, **kwargs)

    monkeypatch.setitem(
        chunk_kda_fwd.__globals__,
        "chunk_kda_fwd_intra",
        replacement_helper,
    )
    assert _canonical_callable_digest(chunk_kda_fwd) != before

    assert _canonical_callable_digest(l2norm_fwd)
    monkeypatch.setitem(l2norm_fwd.__globals__, "l2norm_fwd_kernel", object())
    with pytest.raises(RuntimeError, match="global|kernel|canonicalize"):
        _canonical_callable_digest(l2norm_fwd)


def test_kda_attention_outer_fx_contains_only_opaque_ling_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ling_static_kda import static_kda

    del static_kda
    for name, value in {
        "FLA_DISABLE_BACKEND_DISPATCH": "1",
        "FLA_DISABLE_TENSOR_CACHE": "1",
        "FLA_FLASH_KDA": "0",
        "FLA_TILELANG": "0",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        ling_student,
        "_triton_causal_short_conv",
        lambda hidden, _convolution, _attention: hidden,
    )

    attention = ling_student.KDAAttention(_tiny_config())
    with FakeTensorMode(allow_non_fake_inputs=True):
        parameters = {
            name: torch.empty_like(parameter, device="cuda")
            for name, parameter in attention.named_parameters()
        }
        buffers = {
            name: torch.empty_like(buffer, device="cuda")
            for name, buffer in attention.named_buffers()
        }
        hidden = torch.empty((17, 8), device="cuda", dtype=torch.bfloat16)
        cu_seqlens = torch.empty((7,), device="cuda", dtype=torch.int32)
        positions = torch.empty((17,), device="cuda", dtype=torch.int64)

        graph = make_fx(
            lambda params, states, cu, pos: torch.func.functional_call(
                attention,
                (params, buffers),
                (
                    states,
                    PackedAttention(
                        cu_seqlens=cu,
                        positions=pos,
                        max_seqlen=32,
                    ),
                ),
            ),
            tracing_mode="fake",
        )(parameters, hidden, cu_seqlens, positions)

    targets = tuple(node.target for node in graph.graph.nodes)
    assert torch.ops.ling.kda_fwd.default in targets
    assert not any("ChunkKDAFunction" in str(target) for target in targets)


def test_mla_attention_outer_fx_uses_tensor_cu_seqlens_cutlass_op() -> None:
    attention = MLAAttention(_tiny_config())
    with FakeTensorMode(allow_non_fake_inputs=True):
        parameters = {
            name: torch.empty_like(parameter, device="cuda")
            for name, parameter in attention.named_parameters()
        }
        buffers = {
            name: torch.empty_like(buffer, device="cuda")
            for name, buffer in attention.named_buffers()
        }
        hidden = torch.empty((17, 8), device="cuda", dtype=torch.bfloat16)
        cu_seqlens = torch.empty((7,), device="cuda", dtype=torch.int32)
        positions = torch.empty((17,), device="cuda", dtype=torch.int64)

        graph = make_fx(
            lambda params, states, cu, pos: torch.func.functional_call(
                attention,
                (params, buffers),
                (
                    states,
                    PackedAttention(
                        cu_seqlens=cu,
                        positions=pos,
                        max_seqlen=8192,
                    ),
                ),
            ),
            tracing_mode="fake",
        )(parameters, hidden, cu_seqlens, positions)

    targets = tuple(node.target for node in graph.graph.nodes)
    assert torch.ops.aten._efficient_attention_forward.default in targets
    assert not any("BlockDiagonalCausalMask" in str(target) for target in targets)


def test_static_cutlass_backward_meta_accepts_live_operator_schema() -> None:
    query = torch.empty(
        (1, 17, 2, 8),
        device="meta",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    key = torch.empty_like(query, requires_grad=True)
    value = torch.empty(
        (1, 17, 2, 4),
        device="meta",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    cu_seqlens = torch.empty((7,), device="meta", dtype=torch.int32)

    graph = make_fx(
        lambda q, k, v, cu: torch.autograd.grad(
            ling_student._static_cutlass_attention(
                q,
                k,
                v,
                cu,
                8**-0.5,
            ).float().sum(),
            (q, k, v),
        ),
    )(query, key, value, cu_seqlens)

    targets = tuple(node.target for node in graph.graph.nodes)
    assert torch.ops.aten._efficient_attention_forward.default in targets
    assert torch.ops.aten._efficient_attention_backward.default in targets


def test_compiled_eager_parity_tolerance_is_explicit_and_fail_loud() -> None:
    from tests.integration_ling_student_cuda import (
        _assert_compiled_matches_eager,
    )

    expected = (torch.tensor([1.0], dtype=torch.bfloat16),)
    within_mla_contract = (
        torch.tensor([1.0078125], dtype=torch.bfloat16),
    )
    _assert_compiled_matches_eager(
        within_mla_contract,
        expected,
        label="MLA gradient",
        tolerances=((1e-2, 1e-2),),
    )
    with pytest.raises(AssertionError, match="value drift"):
        _assert_compiled_matches_eager(
            (torch.tensor([1.125], dtype=torch.bfloat16),),
            expected,
            label="MLA gradient",
            tolerances=((1e-2, 1e-2),),
        )


def test_static_cutlass_bias_gradient_placeholder_contract() -> None:
    import ling_student

    ling_student._validate_cutlass_grad_bias_placeholder(None)
    ling_student._validate_cutlass_grad_bias_placeholder(torch.empty(()))
    with pytest.raises(
        RuntimeError,
        match="bias-gradient placeholder shape drift",
    ):
        ling_student._validate_cutlass_grad_bias_placeholder(torch.empty(1))


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("FLA_DISABLE_BACKEND_DISPATCH", None, "FLA_DISABLE_BACKEND_DISPATCH=1"),
        ("FLA_DISABLE_TENSOR_CACHE", "0", "FLA_DISABLE_TENSOR_CACHE=1"),
        ("FLA_FLASH_KDA", "1", "FlashKDA"),
        ("FLA_TILELANG", None, "FLA_TILELANG=0"),
        ("FLA_FLASH_KDA_TRAIN", "1", "FLA_FLASH_KDA_TRAIN"),
    ],
)
def test_static_attention_preflight_rejects_backend_or_cache_drift(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: str | None,
    message: str,
) -> None:
    for required_name, required_value in {
        "FLA_DISABLE_BACKEND_DISPATCH": "1",
        "FLA_DISABLE_TENSOR_CACHE": "1",
        "FLA_FLASH_KDA": "0",
        "FLA_TILELANG": "0",
    }.items():
        monkeypatch.setenv(required_name, required_value)
    monkeypatch.delenv("FLA_FLASH_KDA_TRAIN", raising=False)
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)

    with pytest.raises(RuntimeError, match=message):
        ling_student.validate_static_attention_runtime()


def test_training_forward_checkpoints_every_block_non_reentrant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    student = LingStudent(_tiny_config()).train()

    class ZeroAttention(nn.Module):
        def forward(self, hidden: torch.Tensor, attention: PackedAttention) -> torch.Tensor:
            del attention
            return torch.zeros_like(hidden)

    for block in student.blocks:
        block.attention = ZeroAttention()

    monkeypatch.setattr(ling_student, "validate_packed_attention", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ling_student, "validate_training_backends", lambda: None)
    original = torch.utils.checkpoint.checkpoint
    calls: list[bool] = []

    def recording_checkpoint(function, *args, **kwargs):
        calls.append(kwargs.get("use_reentrant"))
        return original(function, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", recording_checkpoint)
    result = student(
        torch.tensor([1, 2, 3], dtype=torch.int64),
        _cpu_meta((2, 1)),
    )

    assert isinstance(result, StudentForward)
    assert len(result.router_inputs) == 12
    assert all(tensor.shape == (3, 8) for tensor in result.router_inputs)
    assert result.final_output.shape == (3, 8)
    assert result.logits is None
    assert calls == [False] * 12


def test_checkpoint_recomputation_remains_bound_to_its_own_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    student = LingStudent(_tiny_config()).train()

    class ScaleAttention(nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(value, dtype=torch.bfloat16))

        def forward(self, hidden: torch.Tensor, attention: PackedAttention) -> torch.Tensor:
            del attention
            return hidden * self.scale

    for index, block in enumerate(student.blocks, start=1):
        block.attention = ScaleAttention(index / 32)
        for parameter in block.shared_expert.parameters():
            nn.init.zeros_(parameter)
    monkeypatch.setattr(ling_student, "validate_packed_attention", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ling_student, "validate_training_backends", lambda: None)

    result = student(torch.tensor([1, 2, 3]), _cpu_meta((3,)))
    result.final_output.float().sum().backward()

    for index, block in enumerate(student.blocks, start=1):
        assert block.attention.scale.grad is not None, index
        assert torch.isfinite(block.attention.scale.grad), index


def test_eval_forward_skips_checkpoint_and_logits_use_frozen_final_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    student = LingStudent(_tiny_config()).eval()

    class ZeroAttention(nn.Module):
        def forward(self, hidden: torch.Tensor, attention: PackedAttention) -> torch.Tensor:
            del attention
            return torch.zeros_like(hidden)

    for block in student.blocks:
        block.attention = ZeroAttention()
        for parameter in block.shared_expert.parameters():
            nn.init.zeros_(parameter)
    monkeypatch.setattr(ling_student, "validate_packed_attention", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ling_student, "validate_training_backends", lambda: None)

    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    result = student(input_ids, _cpu_meta((3,)), return_logits=True)
    expected = student.lm_head(student.final_norm(result.final_output))

    assert result.logits is not None
    torch.testing.assert_close(result.logits, expected, rtol=0, atol=0)


def test_student_forward_rejects_wrong_tap_count() -> None:
    hidden = torch.zeros((2, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="12 router inputs"):
        StudentForward(router_inputs=(hidden,) * 11, final_output=hidden, logits=None)
