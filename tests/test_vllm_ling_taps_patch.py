from __future__ import annotations

import ast
import fcntl
import hashlib
import importlib.util
import inspect
import os
import stat
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file


VLLM_SOURCE = Path("/mnt/s8t/scratch-up-llm/playground/cache/vllm-ling-v3")
VLLM_COMMIT = "ba1cdcfcf05f581d1f58cc911644fed62317c8c6"
REPO_ROOT = Path(__file__).resolve().parents[1]
SHARED_PYTHON = Path("/mnt/s8t/scratch-up-llm/playground/.venv/bin/python")
PATCH = REPO_ROOT / "patches/vllm_bailing_moe_v3_taps.patch"
CONFIG_PATH = REPO_ROOT / "configs/ling_router_distillation.json"
MODEL_PATH = Path("vllm/model_executor/models/bailing_moe_v3.py")
CONNECTOR_PATH = Path(
    "vllm/distributed/kv_transfer/kv_connector/v1/"
    "example_hidden_states_connector.py"
)
KV_CACHE_UTILS_PATH = Path("vllm/v1/core/kv_cache_utils.py")
ATTN_UTILS_PATH = Path("vllm/v1/worker/gpu/attn_utils.py")
GPU_MODEL_RUNNER_PATH = Path("vllm/v1/worker/gpu_model_runner.py")
GPU_WORKER_PATH = Path("vllm/v1/worker/gpu_worker.py")
SCHEDULER_CONFIG_PATH = Path("vllm/config/scheduler.py")
VLLM_CONFIG_PATH = Path("vllm/config/vllm.py")
ENGINE_ARG_UTILS_PATH = Path("vllm/engine/arg_utils.py")
COMPILER_INTERFACE_PATH = Path("vllm/compilation/compiler_interface.py")
DECORATORS_PATH = Path("vllm/compilation/decorators.py")
PREIMAGES = {
    MODEL_PATH: "da00743087b350e5c9f734df7f957e5d19c3309362587e4868914612d55c4aa9",
    CONNECTOR_PATH: "f7addcd445c0e55581d475beba99351f67d1539608ff73d1d5b158db84f160a7",
    KV_CACHE_UTILS_PATH: "7789a6c9f1f0663f2d0a199909ee9699d045c08782cd7f9c978ad0d6ed0ac7da",
    ATTN_UTILS_PATH: "5f889b6694eb83cdfa1f2d099e646e2c985d5213a68168edc821038de58946a0",
    GPU_MODEL_RUNNER_PATH: "36dc040b14a00ee787243082f6596f33fb631f89ed85acf06e1822a531d55c9a",
    GPU_WORKER_PATH: "b07bf9e21c2ec380e9be874bd2df57ba672189bde404d61816ca92b003b799ab",
    SCHEDULER_CONFIG_PATH: "3cf5d41a5d662ab0eada6f3128e2538abc0a250d6aef82acab7df7dd84e498bc",
    VLLM_CONFIG_PATH: "e5998e73e1ca0b2de5e4eb1c8ec898b6e1fe65d658f13b3e8971b28b4f87d9bc",
    ENGINE_ARG_UTILS_PATH: "b469c8356b1df4ed9d9ef40767938f6b2bfe372c0279df4369732962bee7c721",
    COMPILER_INTERFACE_PATH: "8d84e2864bf83f754bae9e9f77119e0287cca9f97f5fa5ec2535e07b5ad88944",
    DECORATORS_PATH: "dd7167637a478aeaea3f2410a727ddefc702bda1d9bf632831c2a8b4811ebb1e",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pinned_commit_object_bytes(
    repository: Path,
    commit: str,
    relative: Path,
) -> bytes:
    return subprocess.run(
        ["git", "show", f"{commit}:{relative.as_posix()}"],
        cwd=repository,
        check=True,
        capture_output=True,
    ).stdout


def test_pinned_preimage_reader_ignores_mutable_worktree(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "source"
    repository.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    subprocess.run(
        ["git", "config", "user.name", "Ling Test"],
        cwd=repository,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "ling-test@example.invalid"],
        cwd=repository,
        check=True,
    )
    target = repository / "target.py"
    target.write_bytes(b"pinned commit bytes\n")
    subprocess.run(["git", "add", "target.py"], cwd=repository, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "fixture"],
        cwd=repository,
        check=True,
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    target.write_bytes(b"mutable working tree bytes\n")

    contents = _pinned_commit_object_bytes(repository, commit, Path("target.py"))

    assert contents == b"pinned commit bytes\n"


@pytest.fixture(scope="session")
def patched_vllm_tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tree = tmp_path_factory.mktemp("patched-vllm")
    for relative, expected_hash in PREIMAGES.items():
        contents = _pinned_commit_object_bytes(
            VLLM_SOURCE,
            VLLM_COMMIT,
            relative,
        )
        assert hashlib.sha256(contents).hexdigest() == expected_hash
        destination = tree / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(contents)

    assert PATCH.is_file(), f"required vLLM patch is missing: {PATCH}"
    subprocess.run(
        ["git", "apply", "--check", str(PATCH.resolve())],
        cwd=tree,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "apply", str(PATCH.resolve())],
        cwd=tree,
        check=True,
        capture_output=True,
        text=True,
    )
    return tree


@pytest.fixture(scope="session")
def bailing_module(patched_vllm_tree: Path):
    module_name = "vllm.model_executor.models._ling_tap_contract_test"
    spec = importlib.util.spec_from_file_location(
        module_name, patched_vllm_tree / MODEL_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def scheduler_config_module(patched_vllm_tree: Path):
    module_name = "vllm.config._ling_scheduler_contract_test"
    spec = importlib.util.spec_from_file_location(
        module_name, patched_vllm_tree / SCHEDULER_CONFIG_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def vllm_config_module(patched_vllm_tree: Path):
    module_name = "vllm.config._ling_vllm_config_contract_test"
    spec = importlib.util.spec_from_file_location(
        module_name, patched_vllm_tree / VLLM_CONFIG_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def gpu_worker_module(patched_vllm_tree: Path):
    module_name = "vllm.v1.worker._ling_gpu_worker_contract_test"
    spec = importlib.util.spec_from_file_location(
        module_name, patched_vllm_tree / GPU_WORKER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def compiler_interface_module(patched_vllm_tree: Path):
    module_name = "vllm.compilation._ling_compiler_contract_test"
    spec = importlib.util.spec_from_file_location(
        module_name, patched_vllm_tree / COMPILER_INTERFACE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def decorators_module(patched_vllm_tree: Path):
    module_name = "vllm.compilation._ling_decorators_contract_test"
    spec = importlib.util.spec_from_file_location(
        module_name, patched_vllm_tree / DECORATORS_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _call_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        function = child.func
        if isinstance(function, ast.Name):
            names.add(function.id)
        elif isinstance(function, ast.Attribute):
            parts = [function.attr]
            value = function.value
            while isinstance(value, ast.Attribute):
                parts.append(value.attr)
                value = value.value
            if isinstance(value, ast.Name):
                parts.append(value.id)
            names.add(".".join(reversed(parts)))
    return names


def test_ling_piecewise_aot_load_and_finalize_share_one_partition_context(
    patched_vllm_tree: Path,
) -> None:
    source = (patched_vllm_tree / DECORATORS_PATH).read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_try_load_aot_compiled_fn"
    )
    matching_contexts = []
    for node in ast.walk(function):
        if not isinstance(node, ast.With):
            continue
        context_calls = {
            name
            for item in node.items
            for name in _call_names(item.context_expr)
        }
        if "maybe_use_ling_aot_partition_wrapper_during_load" in context_calls:
            matching_contexts.append(node)

    assert len(matching_contexts) == 1
    assert {
        "torch.compiler.load_compiled_function",
        "loaded_fn._artifacts.compiled_fn.finalize_loading",
    } <= _call_names(matching_contexts[0])
    context_source = ast.get_source_segment(source, matching_contexts[0])
    assert context_source is not None
    assert "maybe_use_ling_aot_partition_wrapper_during_load" in context_source


def test_partition_wrapper_is_restored_when_load_or_finalize_raises(
    decorators_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object | None] = []
    monkeypatch.setattr(
        torch._inductor.utils,
        "set_customized_partition_wrappers",
        calls.append,
    )
    monkeypatch.setattr(
        decorators_module,
        "resolve_obj_by_qualname",
        lambda _qualname: object,
    )
    from vllm.config import CUDAGraphMode

    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            use_inductor_graph_partition=True,
        )
    )

    with pytest.raises(RuntimeError, match="synthetic AOT load failure"):
        with decorators_module.maybe_use_cudagraph_partition_wrapper(config):
            assert callable(calls[-1])
            raise RuntimeError("synthetic AOT load failure")

    assert calls[-1] is None


def test_aot_load_partition_wrapper_is_exact_ling_piecewise_only(
    decorators_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.config import CUDAGraphMode

    calls: list[object | None] = []
    monkeypatch.setattr(
        torch._inductor.utils,
        "set_customized_partition_wrappers",
        calls.append,
    )
    monkeypatch.setattr(
        decorators_module,
        "resolve_obj_by_qualname",
        lambda _qualname: object,
    )

    def config(*, worker: str, cudagraph_mode: object) -> SimpleNamespace:
        return SimpleNamespace(
            parallel_config=SimpleNamespace(worker_extension_cls=worker),
            speculative_config=SimpleNamespace(
                uses_extract_hidden_states=lambda: True
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
            model_config=SimpleNamespace(max_model_len=8_193),
            compilation_config=SimpleNamespace(
                mode=decorators_module.CompilationMode.VLLM_COMPILE,
                cudagraph_mode=cudagraph_mode,
                compile_sizes=[8_192],
                cudagraph_capture_sizes=[8_192],
                cudagraph_copy_inputs=True,
                use_inductor_graph_partition=True,
                splitting_ops=["vllm::unified_mla_attention_with_output"],
            ),
        )

    unrelated = config(
        worker="unrelated.Extension",
        cudagraph_mode=CUDAGraphMode.PIECEWISE,
    )
    with decorators_module.maybe_use_ling_aot_partition_wrapper_during_load(
        unrelated
    ) as active:
        assert active is False
    assert calls == []

    compile_only = config(
        worker="benchmark_ling_teacher_prefill.LingTeacherWorkerExtension",
        cudagraph_mode=CUDAGraphMode.NONE,
    )
    with decorators_module.maybe_use_ling_aot_partition_wrapper_during_load(
        compile_only
    ) as active:
        assert active is False
    assert calls == []

    exact_piecewise = config(
        worker="benchmark_ling_teacher_prefill.LingTeacherWorkerExtension",
        cudagraph_mode=CUDAGraphMode.PIECEWISE,
    )
    with decorators_module.maybe_use_ling_aot_partition_wrapper_during_load(
        exact_piecewise
    ) as active:
        assert active is True
        assert callable(calls[-1])
    assert calls[-1] is None

    exact_piecewise.compilation_config.cudagraph_copy_inputs = False
    with pytest.raises(RuntimeError, match="cudagraph_copy_inputs"):
        with decorators_module.maybe_use_ling_aot_partition_wrapper_during_load(
            exact_piecewise
        ):
            pytest.fail("drifted Ling contract must fail before entering context")


def test_exact_static_compile_preserves_pinned_inductor_overrides(
    compiler_interface_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compile_range = SimpleNamespace(is_single_size=lambda: True)
    monkeypatch.setattr(
        compiler_interface_module.envs,
        "VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE",
        True,
    )
    monkeypatch.setattr(
        compiler_interface_module.envs,
        "VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING",
        True,
    )
    pinned = {
        "max_autotune": True,
        "coordinate_descent_tuning": False,
        "dynamic_scale_rblock": False,
    }

    compiler_interface_module.set_inductor_config(pinned, compile_range)

    assert pinned == {
        "max_autotune": True,
        "coordinate_descent_tuning": False,
        "dynamic_scale_rblock": False,
    }
    defaults: dict[str, object] = {}
    compiler_interface_module.set_inductor_config(defaults, compile_range)
    assert defaults == {
        "max_autotune": True,
        "coordinate_descent_tuning": True,
    }


class _TinyLinear(torch.nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(1))


def test_kda_layer_keeps_opaque_custom_op_inside_compiled_segment(
    bailing_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compilation_config = SimpleNamespace(
        static_forward_context={},
        splitting_ops=["vllm::unrelated_split"],
    )
    monkeypatch.setattr(
        bailing_module,
        "get_current_vllm_config",
        lambda: SimpleNamespace(compilation_config=compilation_config),
    )
    monkeypatch.setattr(
        bailing_module,
        "get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(bailing_module, "_is_fp8_module_excluded", lambda *_: False)
    monkeypatch.setattr(bailing_module, "MergedColumnParallelLinear", _TinyLinear)
    monkeypatch.setattr(bailing_module, "ColumnParallelLinear", _TinyLinear)
    monkeypatch.setattr(bailing_module, "RowParallelLinear", _TinyLinear)
    monkeypatch.setattr(bailing_module, "FusedRMSNormGated", _TinyLinear)
    monkeypatch.setattr(bailing_module, "set_weight_attrs", lambda *_: None)
    monkeypatch.setattr(bailing_module, "sharded_weight_loader", lambda *_: object())
    config = SimpleNamespace(
        hidden_size=8,
        head_dim=4,
        num_attention_heads=2,
        short_conv_kernel_size=4,
        rms_norm_eps=1e-5,
        no_kda_lora=True,
    )

    layer = bailing_module.BailingMoeV3KimiDeltaAttention(
        config=config,
        prefix="model.layers.0.self_attn",
    )

    assert compilation_config.static_forward_context == {
        "model.layers.0.self_attn": layer
    }
    assert compilation_config.splitting_ops == ["vllm::unrelated_split"]


def test_kda_beta_sigmoid_uses_one_shared_opaque_provider(
    bailing_module,
) -> None:
    logits = torch.tensor(
        [[-2.0, -0.5, 0.0, 0.5, 2.0] + [0.25] * 11],
        dtype=torch.bfloat16,
    )

    actual = bailing_module.bailing_v3_beta_sigmoid_v1(logits)

    assert actual.dtype is torch.float32
    assert actual.shape == (1, 1, 16)
    assert torch.equal(actual, logits.float().sigmoid().unsqueeze(0))
    source = inspect.getsource(bailing_module.bailing_v3_beta_sigmoid_v1)
    assert "is_compiling" not in source
    assert "torch.compiler" not in source


def test_kda_beta_sigmoid_contract_is_fatal_for_shape_or_dtype(
    bailing_module,
) -> None:
    with pytest.raises(TypeError, match="BF16"):
        bailing_module.bailing_v3_beta_sigmoid_v1(
            torch.zeros((1, 16), dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="rank-2"):
        bailing_module.bailing_v3_beta_sigmoid_v1(
            torch.zeros((1, 1, 16), dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="16 columns"):
        bailing_module.bailing_v3_beta_sigmoid_v1(
            torch.zeros((1, 15), dtype=torch.bfloat16)
        )


def test_kda_forward_calls_versioned_beta_sigmoid_op(
    patched_vllm_tree: Path,
) -> None:
    source = (patched_vllm_tree / MODEL_PATH).read_text(encoding="utf-8")

    assert source.count('op_name="bailing_v3_beta_sigmoid_v1"') == 1
    assert source.count("torch.ops.vllm.bailing_v3_beta_sigmoid_v1(") == 1
    assert source.count("beta_logits.float().sigmoid().unsqueeze(0)") == 1


def test_kda_gated_rms_norm_uses_one_shared_opaque_cuda_provider(
    bailing_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = torch.arange(2 * 16 * 128, dtype=torch.bfloat16).reshape(
        1, 2, 16, 128
    )
    gate = torch.zeros((2, 16, 128), dtype=torch.bfloat16)
    weight = torch.ones((128,), dtype=torch.bfloat16)
    original = core.clone()
    calls: list[dict[str, object]] = []

    def fake_rms_norm_gated(
        work: torch.Tensor,
        actual_gate: torch.Tensor,
        actual_weight: torch.Tensor,
        bias: object,
        activation: str,
        *,
        residual: object,
        eps: float,
        prenorm: bool,
        residual_in_fp32: bool,
    ) -> torch.Tensor:
        calls.append(
            {
                "activation": activation,
                "bias": bias,
                "eps": eps,
                "prenorm": prenorm,
                "residual": residual,
                "residual_in_fp32": residual_in_fp32,
                "work_aliases_core": work.data_ptr() == core.data_ptr(),
            }
        )
        assert torch.equal(actual_gate, gate)
        assert torch.equal(actual_weight, weight)
        work.fill_(3)
        return work

    monkeypatch.setattr(bailing_module, "rms_norm_gated", fake_rms_norm_gated)

    actual = bailing_module.bailing_v3_gated_rms_norm_v1(core, gate, weight)

    assert torch.equal(core, original)
    assert torch.equal(actual, torch.full_like(core, 3))
    assert calls == [
        {
            "activation": "sigmoid",
            "bias": None,
            "eps": 1e-6,
            "prenorm": False,
            "residual": None,
            "residual_in_fp32": False,
            "work_aliases_core": False,
        }
    ]
    source = inspect.getsource(bailing_module.bailing_v3_gated_rms_norm_v1)
    assert "is_compiling" not in source
    assert "torch.compiler" not in source
    assert "forward_native" not in source


def test_kda_gated_rms_norm_contract_is_fatal_for_metadata_drift(
    bailing_module,
) -> None:
    core = torch.zeros((1, 2, 16, 128), dtype=torch.bfloat16)
    gate = torch.zeros((2, 16, 128), dtype=torch.bfloat16)
    weight = torch.zeros((128,), dtype=torch.bfloat16)

    with pytest.raises(TypeError, match="BF16"):
        bailing_module.bailing_v3_gated_rms_norm_v1(
            core.float(), gate, weight
        )
    with pytest.raises(ValueError, match="rank-4"):
        bailing_module.bailing_v3_gated_rms_norm_v1(
            core.squeeze(0), gate, weight
        )
    with pytest.raises(ValueError, match="16 heads"):
        bailing_module.bailing_v3_gated_rms_norm_v1(
            core[:, :, :15], gate[:, :15], weight
        )
    with pytest.raises(ValueError, match="head dimension 128"):
        bailing_module.bailing_v3_gated_rms_norm_v1(
            core[..., :127], gate[..., :127], weight[:127]
        )
    with pytest.raises(ValueError, match="gate shape"):
        bailing_module.bailing_v3_gated_rms_norm_v1(
            core, gate[:1], weight
        )
    with pytest.raises(ValueError, match="weight shape"):
        bailing_module.bailing_v3_gated_rms_norm_v1(
            core, gate, weight[:127]
        )


def test_kda_forward_calls_versioned_gated_rms_norm_op(
    patched_vllm_tree: Path,
) -> None:
    source = (patched_vllm_tree / MODEL_PATH).read_text(encoding="utf-8")

    assert source.count('op_name="bailing_v3_gated_rms_norm_v1"') == 1
    assert source.count("torch.ops.vllm.bailing_v3_gated_rms_norm_v1(") == 1
    assert "core_attn_out = self.o_norm(core_attn_out, g2)" not in source
    assert source.count('activation="sigmoid"') == 1
    assert source.count("eps=1e-6") == 1


def test_router_gemm_uses_one_fixed_opaque_cuda_provider(
    bailing_module,
) -> None:
    source = inspect.getsource(bailing_module.bailing_v3_router_gemm_v1)
    kernel_source = inspect.getsource(
        bailing_module._bailing_v3_router_gemm_kernel_v1.fn
    )

    assert "is_compiling" not in source
    assert "torch.compiler" not in source
    assert "F.linear" not in source
    assert "torch.mm" not in source
    assert "torch.matmul" not in source
    assert "except" not in source
    assert "BLOCK_M: tl.constexpr = 64" in kernel_source
    assert "BLOCK_N: tl.constexpr = 128" in kernel_source
    assert "BLOCK_K: tl.constexpr = 32" in kernel_source
    assert "GROUP_M: tl.constexpr = 8" in kernel_source
    assert "dtype=tl.float32" in kernel_source
    assert "allow_tf32=False" in kernel_source


def test_router_gemm_contract_is_fatal_for_metadata_or_backend_drift(
    bailing_module,
) -> None:
    hidden = torch.zeros((2, 1536), dtype=torch.float32)
    weight = torch.zeros((128, 1536), dtype=torch.float32)

    with pytest.raises(TypeError, match="FP32 hidden_states"):
        bailing_module.bailing_v3_router_gemm_v1(hidden.bfloat16(), weight)
    with pytest.raises(TypeError, match="FP32 weight"):
        bailing_module.bailing_v3_router_gemm_v1(hidden, weight.bfloat16())
    with pytest.raises(ValueError, match="hidden width 1536"):
        bailing_module.bailing_v3_router_gemm_v1(hidden[:, :1535], weight)
    with pytest.raises(ValueError, match="weight shape"):
        bailing_module.bailing_v3_router_gemm_v1(hidden, weight[:127])
    with pytest.raises(ValueError, match="hidden_states must be contiguous"):
        bailing_module.bailing_v3_router_gemm_v1(
            torch.zeros((1536, 2), dtype=torch.float32).t(), weight
        )
    with pytest.raises(ValueError, match="CUDA tensors"):
        bailing_module.bailing_v3_router_gemm_v1(hidden, weight)


def test_router_gate_calls_versioned_opaque_op_without_split_or_fallback(
    patched_vllm_tree: Path,
) -> None:
    source = (patched_vllm_tree / MODEL_PATH).read_text(encoding="utf-8")

    assert source.count('op_name="bailing_v3_router_gemm_v1"') == 1
    assert source.count("torch.ops.vllm.bailing_v3_router_gemm_v1(") == 1
    assert "F.linear(hidden_states.to(self.weight.dtype), self.weight)" not in source
    assert "vllm::bailing_v3_router_gemm_v1" not in source
    gate_source = source[
        source.index("class BailingMoeV3Gate") : source.index(
            "class BailingMoeV3MoE"
        )
    ]
    assert "is_compiling" not in gate_source
    assert "try:" not in gate_source
    assert "except" not in gate_source


def test_shared_expert_activation_uses_one_opaque_cuda_provider(
    patched_vllm_tree: Path,
) -> None:
    source = (patched_vllm_tree / MODEL_PATH).read_text(encoding="utf-8")

    assert source.count('op_name="bailing_v3_shared_silu_and_mul_v1"') == 1
    assert source.count("torch.ops.vllm.bailing_v3_shared_silu_and_mul_v1(") == 1
    assert 'self._use_shared_silu_provider = ".shared_experts" in prefix' in source
    provider = source[
        source.index("def bailing_v3_shared_silu_and_mul_v1(") :
        source.index("def _is_kda_layer(")
    ]
    assert "torch.ops._C.silu_and_mul(output, x)" in provider
    assert "is_compiling" not in provider
    assert "torch.compiler" not in provider
    assert "try:" not in provider
    assert "except" not in provider


def test_shared_expert_activation_contract_is_fatal_on_cpu_or_metadata_drift(
    bailing_module,
) -> None:
    good_metadata = torch.zeros((2, 1024), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA tensor"):
        bailing_module.bailing_v3_shared_silu_and_mul_v1(good_metadata)
    with pytest.raises(TypeError, match="BF16"):
        bailing_module.bailing_v3_shared_silu_and_mul_v1(good_metadata.float())
    with pytest.raises(ValueError, match="rank-2"):
        bailing_module.bailing_v3_shared_silu_and_mul_v1(
            torch.zeros((1, 2, 1024), dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="width 1024"):
        bailing_module.bailing_v3_shared_silu_and_mul_v1(
            torch.zeros((2, 1023), dtype=torch.bfloat16)
        )


def test_ling_scheduler_allows_only_one_generated_token_above_static_budget(
    scheduler_config_module,
) -> None:
    config = scheduler_config_module.SchedulerConfig(
        max_model_len=8_193,
        is_encoder_decoder=False,
        max_num_batched_tokens=8_192,
        enable_chunked_prefill=False,
        ling_allow_one_token_generation=True,
    )

    assert config.max_num_batched_tokens == 8_192
    with pytest.raises(ValueError, match="smaller than max_model_len"):
        scheduler_config_module.SchedulerConfig(
            max_model_len=8_194,
            is_encoder_decoder=False,
            max_num_batched_tokens=8_192,
            enable_chunked_prefill=False,
            ling_allow_one_token_generation=True,
        )


def test_ling_teacher_exact_static_size_removes_fully_covered_generic_range(
    vllm_config_module,
) -> None:
    compilation_config = SimpleNamespace(
        mode=vllm_config_module.CompilationMode.VLLM_COMPILE,
        compile_sizes=[8_192],
        compile_ranges_endpoints=None,
        pass_config=SimpleNamespace(
            fuse_allreduce_rms=False,
            enable_sp=False,
            fuse_rope_kvcache=False,
            fuse_qk_norm_rope_kvcache=False,
        ),
    )
    vllm_config = SimpleNamespace(
        compilation_config=compilation_config,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8_192,
            max_num_seqs=256,
        ),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(
            uses_extract_hidden_states=lambda: True,
        ),
        model_config=SimpleNamespace(max_model_len=8_193),
    )

    vllm_config_module.VllmConfig._set_compile_ranges(vllm_config)

    assert compilation_config.compile_ranges_endpoints == []


def test_ling_teacher_exact_static_size_rejects_any_additional_range(
    vllm_config_module,
) -> None:
    compilation_config = SimpleNamespace(
        mode=vllm_config_module.CompilationMode.VLLM_COMPILE,
        compile_sizes=[8_192],
        compile_ranges_endpoints=[4_096],
        pass_config=SimpleNamespace(
            fuse_allreduce_rms=False,
            enable_sp=False,
            fuse_rope_kvcache=False,
            fuse_qk_norm_rope_kvcache=False,
        ),
    )
    vllm_config = SimpleNamespace(
        compilation_config=compilation_config,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(
            uses_extract_hidden_states=lambda: True,
        ),
        model_config=SimpleNamespace(max_model_len=8_193),
    )

    with pytest.raises(RuntimeError, match="unexpected generic range endpoints"):
        vllm_config_module.VllmConfig._set_compile_ranges(vllm_config)


def test_ling_teacher_exact_static_size_rejects_size_drift(
    vllm_config_module,
) -> None:
    compilation_config = SimpleNamespace(
        mode=vllm_config_module.CompilationMode.VLLM_COMPILE,
        compile_sizes=[4_096, 8_192],
        compile_ranges_endpoints=None,
        pass_config=SimpleNamespace(
            fuse_allreduce_rms=False,
            enable_sp=False,
            fuse_rope_kvcache=False,
            fuse_qk_norm_rope_kvcache=False,
        ),
    )
    vllm_config = SimpleNamespace(
        compilation_config=compilation_config,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(
            uses_extract_hidden_states=lambda: True,
        ),
        model_config=SimpleNamespace(max_model_len=8_193),
    )

    with pytest.raises(RuntimeError, match="exactly one 8192-token static"):
        vllm_config_module.VllmConfig._set_compile_ranges(vllm_config)


def test_ling_teacher_eager_baseline_does_not_require_static_compile_size(
    vllm_config_module,
) -> None:
    compilation_config = SimpleNamespace(
        mode=vllm_config_module.CompilationMode.NONE,
        compile_sizes=[],
        compile_ranges_endpoints=None,
        pass_config=SimpleNamespace(
            fuse_allreduce_rms=False,
            enable_sp=False,
            fuse_rope_kvcache=False,
            fuse_qk_norm_rope_kvcache=False,
        ),
    )
    vllm_config = SimpleNamespace(
        compilation_config=compilation_config,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(
            uses_extract_hidden_states=lambda: True,
        ),
        model_config=SimpleNamespace(max_model_len=8_193),
    )

    vllm_config_module.VllmConfig._set_compile_ranges(vllm_config)

    assert compilation_config.compile_ranges_endpoints == [8_192]


def test_ling_teacher_post_compile_dummy_uses_the_only_static_shape(
    gpu_worker_module,
) -> None:
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
            compile_sizes=[8_192],
            compile_ranges_endpoints=[],
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8_192,
            max_num_seqs=256,
        ),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(
            uses_extract_hidden_states=lambda: True,
        ),
        model_config=SimpleNamespace(max_model_len=8_193),
    )

    assert gpu_worker_module._ling_post_compile_dummy_shape(
        vllm_config,
        default_tokens=256,
    ) == (8_192, 256)


def test_ling_teacher_post_compile_dummy_rejects_generic_range_drift(
    gpu_worker_module,
) -> None:
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
            compile_sizes=[8_192],
            compile_ranges_endpoints=[8_192],
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8_192,
            max_num_seqs=256,
        ),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(
            uses_extract_hidden_states=lambda: True,
        ),
        model_config=SimpleNamespace(max_model_len=8_193),
    )

    with pytest.raises(RuntimeError, match="exact-static compile contract"):
        gpu_worker_module._ling_post_compile_dummy_shape(
            vllm_config,
            default_tokens=256,
        )


def test_non_ling_post_compile_dummy_shape_is_unchanged(gpu_worker_module) -> None:
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
            compile_sizes=[8_192],
            compile_ranges_endpoints=[8_192],
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8_192,
            max_num_seqs=256,
        ),
        parallel_config=SimpleNamespace(worker_extension_cls="unrelated.Extension"),
        speculative_config=None,
        model_config=SimpleNamespace(max_model_len=8_193),
    )

    assert gpu_worker_module._ling_post_compile_dummy_shape(
        vllm_config,
        default_tokens=256,
    ) == (256, 256)


def test_ling_piecewise_teacher_prearms_reuse_frozen_gdn_metadata_before_monitor(
    gpu_worker_module,
) -> None:
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
            compile_sizes=[8_192],
            compile_ranges_endpoints=[],
            cudagraph_mode=gpu_worker_module.CUDAGraphMode.PIECEWISE,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(
            uses_extract_hidden_states=lambda: True,
        ),
        model_config=SimpleNamespace(max_model_len=8_193),
        observability_config=SimpleNamespace(jit_monitor_mode="error"),
    )
    calls = []
    forwarded_cache_events = []

    runner, _, _, _ = _fake_ling_prearm_cache_runner()

    def fake_dummy_run(**kwargs):
        from triton import knobs

        calls.append(kwargs)
        knobs.compilation.listener(cache_hit=True)
        return (
            SimpleNamespace(shape=(8_192, 1_536)),
            SimpleNamespace(shape=(4, 1_536)),
        )

    runner._dummy_run = fake_dummy_run

    from triton import knobs

    previous_listener = knobs.compilation.listener
    sentinel_listener = lambda **kwargs: forwarded_cache_events.append(kwargs)
    knobs.compilation.listener = sentinel_listener
    try:
        assert gpu_worker_module._run_ling_exact_static_prearm(
            vllm_config,
            runner,
        )
        assert knobs.compilation.listener is sentinel_listener
    finally:
        knobs.compilation.listener = previous_listener
    assert forwarded_cache_events == [{"cache_hit": True}]
    assert calls == [
        {
            "num_tokens": 8_192,
            "force_attention": True,
            "skip_eplb": True,
            "cudagraph_runtime_mode": gpu_worker_module.CUDAGraphMode.NONE,
            "ling_static_num_scheduled_tokens": (4_096, 2_048, 1_024, 1_024),
            "ling_static_gdn_phase": "prearm",
        }
    ]


def test_ling_piecewise_prearm_accepts_zero_new_compilation_events_only_with_strong_runtime_evidence(
    gpu_worker_module,
) -> None:
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
            compile_sizes=[8_192],
            compile_ranges_endpoints=[],
            cudagraph_mode=gpu_worker_module.CUDAGraphMode.PIECEWISE,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(
            uses_extract_hidden_states=lambda: True,
        ),
        model_config=SimpleNamespace(max_model_len=8_193),
        observability_config=SimpleNamespace(jit_monitor_mode="error"),
    )
    runner, _, _, _ = _fake_ling_prearm_cache_runner()
    keys = ((0, 0), (1, 0), (2, 0))
    runner._ling_static_gdn_lifecycle = {key: "captured" for key in keys}

    def fake_dummy_run(**kwargs):
        assert kwargs["ling_static_gdn_phase"] == "prearm"
        runner._ling_static_gdn_lifecycle = {key: "prearmed" for key in keys}
        return (
            SimpleNamespace(shape=(8_192, 1_536)),
            SimpleNamespace(shape=(4, 1_536)),
        )

    runner._dummy_run = fake_dummy_run
    attestation = "ling-teacher-prep-v1:" + "a" * 64 + ":" + "b" * 64
    from triton import knobs

    previous_listener = knobs.compilation.listener
    persistent_listener = lambda **kwargs: None
    persistent_state = {
        "phase": "prearm",
        "hits": 45,
        "misses": 209,
        "preparation": True,
        "previous_listener": previous_listener,
        "listener": persistent_listener,
        "restored": False,
    }
    knobs.compilation.listener = persistent_listener
    try:
        assert gpu_worker_module._run_ling_exact_static_prearm(
            vllm_config,
            runner,
            preparation_attestation=attestation,
            persistent_listener_state=persistent_state,
        )
    finally:
        knobs.compilation.listener = previous_listener

    runner._ling_exact_static_prearm_state = None
    runner._ling_static_gdn_lifecycle[keys[1]] = "captured"
    knobs.compilation.listener = persistent_listener
    try:
        with pytest.raises(RuntimeError, match="zero-event runtime evidence drift"):
            gpu_worker_module._run_ling_exact_static_prearm(
                vllm_config,
                runner,
                preparation_attestation=attestation,
                persistent_listener_state=persistent_state,
            )
    finally:
        knobs.compilation.listener = previous_listener


def test_ling_teacher_candidate_prearm_rejects_any_triton_cache_miss(
    gpu_worker_module,
) -> None:
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
            compile_sizes=[8_192],
            compile_ranges_endpoints=[],
            cudagraph_mode=gpu_worker_module.CUDAGraphMode.NONE,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(
            uses_extract_hidden_states=lambda: True,
        ),
        model_config=SimpleNamespace(max_model_len=8_193),
        observability_config=SimpleNamespace(jit_monitor_mode="error"),
    )

    class CacheMissRunner:
        def _dummy_run(self, **kwargs):
            from triton import knobs

            knobs.compilation.listener(cache_hit=False)
            request_count = len(kwargs["ling_static_num_scheduled_tokens"])
            return (
                SimpleNamespace(shape=(8_192, 1_536)),
                SimpleNamespace(shape=(request_count, 1_536)),
            )

    with pytest.raises(RuntimeError, match="cache miss before service"):
        gpu_worker_module._run_ling_exact_static_prearm(
            vllm_config,
            CacheMissRunner(),
        )


def test_ling_compile_only_teacher_prearms_formal_and_single_request_schedules(
    gpu_worker_module,
) -> None:
    config = _exact_static_teacher_vllm_config(gpu_worker_module)
    config.compilation_config.cudagraph_mode = gpu_worker_module.CUDAGraphMode.NONE
    runner, _, _, _ = _fake_ling_prearm_cache_runner()
    calls: list[dict[str, object]] = []

    def fake_dummy_run(**kwargs):
        from triton import knobs

        calls.append(kwargs)
        knobs.compilation.listener(cache_hit=True)
        request_count = len(kwargs["ling_static_num_scheduled_tokens"])
        return (
            SimpleNamespace(shape=(8_192, 1_536)),
            SimpleNamespace(shape=(request_count, 1_536)),
        )

    runner._dummy_run = fake_dummy_run

    assert gpu_worker_module._run_ling_exact_static_prearm(config, runner)
    assert [call["ling_static_num_scheduled_tokens"] for call in calls] == [
        (4_096, 2_048, 1_024, 1_024),
        (8_192,),
    ]
    assert all("ling_static_gdn_phase" not in call for call in calls)


def test_ling_teacher_receipt_bound_preparation_consumes_flag_and_allows_prearm_miss(
    gpu_worker_module,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    attestation = "ling-teacher-prep-v1:" + "a" * 64 + ":" + "b" * 64
    marker = tmp_path / ".ling-teacher-cache-preparation-attestation"
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
            compile_sizes=[8_192],
            compile_ranges_endpoints=[],
            cudagraph_mode=gpu_worker_module.CUDAGraphMode.NONE,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(
            uses_extract_hidden_states=lambda: True,
        ),
        model_config=SimpleNamespace(max_model_len=8_193),
        observability_config=SimpleNamespace(jit_monitor_mode="error"),
    )
    runner, _, _, _ = _fake_ling_prearm_cache_runner()

    def fake_dummy_run(**kwargs):
        from triton import knobs

        assert not marker.exists()
        knobs.compilation.listener(cache_hit=False)
        request_count = len(kwargs["ling_static_num_scheduled_tokens"])
        return (
            SimpleNamespace(shape=(8_192, 1_536)),
            SimpleNamespace(shape=(request_count, 1_536)),
        )

    runner._dummy_run = fake_dummy_run
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    marker.write_text(attestation + "\n", encoding="ascii")
    marker.chmod(0o600)
    consumed_attestation = (
        gpu_worker_module._consume_ling_cache_preparation_attestation()
    )

    assert consumed_attestation == attestation
    assert not marker.exists()
    assert gpu_worker_module._run_ling_exact_static_prearm(
        vllm_config,
        runner,
        preparation_attestation=consumed_attestation,
    )
    assert runner._ling_exact_static_prearm_state == "armed"


def test_ling_teacher_worker_consumes_preparation_flag_before_base_initialization(
    gpu_worker_module,
) -> None:
    source = inspect.getsource(gpu_worker_module.Worker.__init__)
    consumer_source = inspect.getsource(
        gpu_worker_module._consume_ling_cache_preparation_attestation
    )
    init_device_source = inspect.getsource(gpu_worker_module.Worker.init_device)
    warmup_source = inspect.getsource(
        gpu_worker_module.Worker.compile_or_warm_up_model
    )

    assert source.index("_consume_ling_cache_preparation_attestation") < source.index(
        "super().__init__("
    )
    assert "GPUModelRunnerV1(" in init_device_source
    assert "kernel_warmup(self)" in warmup_source
    assert "os.O_NOFOLLOW" in consumer_source
    assert "os.fstat(descriptor)" in consumer_source
    assert "st_nlink != 1" in consumer_source
    assert "observed_metadata.st_ino != marker_metadata.st_ino" in consumer_source
    assert consumer_source.index("os.unlink(marker)") < consumer_source.index(
        "raw_attestation = payload.decode"
    )


def test_ling_teacher_installs_persistent_triton_listener_before_base_initialization(
    gpu_worker_module,
) -> None:
    init_source = inspect.getsource(gpu_worker_module.Worker.__init__)
    warmup_source = inspect.getsource(
        gpu_worker_module.Worker.compile_or_warm_up_model
    )
    shutdown_source = inspect.getsource(gpu_worker_module.Worker.shutdown)

    consume_index = init_source.index(
        "_consume_ling_cache_preparation_attestation"
    )
    install_index = init_source.index(
        "_install_ling_teacher_triton_compilation_listener"
    )
    base_index = init_source.index("super().__init__(")
    assert consume_index < install_index < base_index
    assert warmup_source.index(
        '_set_ling_teacher_triton_listener_phase(self, "prearm")'
    ) < warmup_source.index("_run_ling_exact_static_prearm(")
    assert warmup_source.index("activate_jit_monitor(") < warmup_source.index(
        '_set_ling_teacher_triton_listener_phase(self, "service")'
    )
    assert "_restore_ling_teacher_triton_compilation_listener(self)" in shutdown_source


def _exact_static_teacher_vllm_config(gpu_worker_module, *, monitor: str = "error"):
    return SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
            compile_sizes=[8_192],
            compile_ranges_endpoints=[],
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(uses_extract_hidden_states=lambda: True),
        model_config=SimpleNamespace(max_model_len=8_193),
        observability_config=SimpleNamespace(jit_monitor_mode=monitor),
    )


def test_ling_teacher_candidate_persistent_listener_fails_any_miss_and_restores(
    gpu_worker_module,
) -> None:
    from triton import knobs

    forwarded: list[dict[str, object]] = []
    previous_listener = knobs.compilation.listener
    sentinel_listener = lambda **kwargs: forwarded.append(kwargs)
    knobs.compilation.listener = sentinel_listener
    owner = SimpleNamespace()
    try:
        gpu_worker_module._install_ling_teacher_triton_compilation_listener(
            owner,
            _exact_static_teacher_vllm_config(gpu_worker_module),
            preparation_attestation=None,
        )
        installed_listener = knobs.compilation.listener
        assert installed_listener is not sentinel_listener
        installed_listener(
            cache_hit=True,
            src=SimpleNamespace(name="cached_kernel", path="/cache/cached.ttir"),
        )
        assert owner._ling_triton_listener_state["hits"] == 1
        with pytest.raises(
            RuntimeError,
            match=(
                "candidate Triton compiler cache miss.*initializing.*"
                "uncached_kernel.*uncached.ttir"
            ),
        ):
            installed_listener(
                cache_hit=False,
                src=SimpleNamespace(
                    name="uncached_kernel", path="/cache/uncached.ttir"
                ),
            )
        assert owner._ling_triton_listener_state["misses"] == 1
        assert [event["cache_hit"] for event in forwarded] == [True, False]
        gpu_worker_module._set_ling_teacher_triton_listener_phase(
            owner, "service"
        )
        with pytest.raises(
            RuntimeError,
            match="candidate Triton compiler cache miss.*service",
        ):
            installed_listener(
                cache_hit=False,
                src=SimpleNamespace(name="service_kernel", path="service.ttir"),
            )
    finally:
        gpu_worker_module._restore_ling_teacher_triton_compilation_listener(owner)
        assert knobs.compilation.listener is sentinel_listener
        knobs.compilation.listener = previous_listener


def test_ling_teacher_prep_persistent_listener_records_misses_and_missing_evidence(
    gpu_worker_module,
) -> None:
    from triton import knobs

    previous_listener = knobs.compilation.listener
    knobs.compilation.listener = None
    owner = SimpleNamespace()
    try:
        gpu_worker_module._install_ling_teacher_triton_compilation_listener(
            owner,
            _exact_static_teacher_vllm_config(gpu_worker_module),
            preparation_attestation=(
                "ling-teacher-prep-v1:" + "a" * 64 + ":" + "b" * 64
            ),
        )
        installed_listener = knobs.compilation.listener
        installed_listener(
            cache_hit=False,
            src=SimpleNamespace(name="prep_kernel", path="prep.ttir"),
        )
        assert owner._ling_triton_listener_state["misses"] == 1
        with pytest.raises(
            RuntimeError, match="listener omitted cache_hit evidence"
        ):
            installed_listener(src=SimpleNamespace(name="invalid"))
    finally:
        gpu_worker_module._restore_ling_teacher_triton_compilation_listener(owner)
        assert knobs.compilation.listener is None
        knobs.compilation.listener = previous_listener


def test_non_ling_worker_does_not_replace_triton_compilation_listener(
    gpu_worker_module,
) -> None:
    from triton import knobs

    previous_listener = knobs.compilation.listener
    sentinel_listener = lambda **kwargs: None
    knobs.compilation.listener = sentinel_listener
    owner = SimpleNamespace()
    config = _exact_static_teacher_vllm_config(gpu_worker_module)
    config.parallel_config.worker_extension_cls = "unrelated.Extension"
    try:
        gpu_worker_module._install_ling_teacher_triton_compilation_listener(
            owner,
            config,
            preparation_attestation=None,
        )
        assert knobs.compilation.listener is sentinel_listener
        assert owner._ling_triton_listener_state is None
    finally:
        gpu_worker_module._restore_ling_teacher_triton_compilation_listener(owner)
        knobs.compilation.listener = previous_listener


def test_eager_ling_baseline_installs_persistent_listener_for_zero_miss_oracle(
    gpu_worker_module,
) -> None:
    from triton import knobs

    previous_listener = knobs.compilation.listener
    sentinel_listener = lambda **kwargs: None
    knobs.compilation.listener = sentinel_listener
    owner = SimpleNamespace()
    config = _exact_static_teacher_vllm_config(gpu_worker_module)
    config.compilation_config.mode = gpu_worker_module.CompilationMode.NONE
    config.compilation_config.compile_sizes = []
    config.compilation_config.compile_ranges_endpoints = [8_192]
    config.compilation_config.cudagraph_mode = gpu_worker_module.CUDAGraphMode.NONE
    try:
        gpu_worker_module._install_ling_teacher_triton_compilation_listener(
            owner,
            config,
            preparation_attestation=None,
        )
        assert knobs.compilation.listener is not sentinel_listener
        assert owner._ling_triton_listener_state["preparation"] is False
        knobs.compilation.listener(
            cache_hit=True,
            src=SimpleNamespace(name="eager_cached", path="eager_cached.ttir"),
        )
        with pytest.raises(
            RuntimeError,
            match="candidate Triton compiler cache miss.*initializing.*eager_miss",
        ):
            knobs.compilation.listener(
                cache_hit=False,
                src=SimpleNamespace(name="eager_miss", path="eager_miss.ttir"),
            )
    finally:
        gpu_worker_module._restore_ling_teacher_triton_compilation_listener(owner)
        knobs.compilation.listener = previous_listener


def test_eager_ling_oracle_prearms_exact_workload_before_monitor(
    gpu_worker_module,
) -> None:
    config = _exact_static_teacher_vllm_config(gpu_worker_module)
    config.compilation_config.mode = gpu_worker_module.CompilationMode.NONE
    config.compilation_config.compile_sizes = []
    config.compilation_config.compile_ranges_endpoints = [8_192]
    config.compilation_config.cudagraph_mode = gpu_worker_module.CUDAGraphMode.NONE
    runner, _, _, _ = _fake_ling_prearm_cache_runner()
    calls: list[dict[str, object]] = []

    def fake_dummy_run(**kwargs):
        from triton import knobs

        calls.append(kwargs)
        knobs.compilation.listener(cache_hit=True)
        request_count = len(kwargs["ling_static_num_scheduled_tokens"])
        return (
            SimpleNamespace(shape=(8_192, 1_536)),
            SimpleNamespace(shape=(request_count, 1_536)),
        )

    runner._dummy_run = fake_dummy_run

    assert gpu_worker_module._run_ling_exact_static_prearm(config, runner)
    assert calls == [
        {
            "num_tokens": 8_192,
            "force_attention": True,
            "skip_eplb": True,
            "cudagraph_runtime_mode": gpu_worker_module.CUDAGraphMode.NONE,
            "ling_static_num_scheduled_tokens": (4_096, 2_048, 1_024, 1_024),
        },
        {
            "num_tokens": 8_192,
            "force_attention": True,
            "skip_eplb": True,
            "cudagraph_runtime_mode": gpu_worker_module.CUDAGraphMode.NONE,
            "ling_static_num_scheduled_tokens": (8_192,),
        },
    ]


@pytest.mark.parametrize("unsafe_kind", ("symlink", "hardlink", "mode"))
def test_ling_teacher_preparation_marker_rejects_unsafe_filesystem_identity(
    gpu_worker_module,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    unsafe_kind: str,
) -> None:
    attestation = "ling-teacher-prep-v1:" + "a" * 64 + ":" + "b" * 64
    marker = tmp_path / ".ling-teacher-cache-preparation-attestation"
    target = tmp_path / "target"
    target.write_text(attestation + "\n", encoding="ascii")
    target.chmod(0o600)
    if unsafe_kind == "symlink":
        marker.symlink_to(target)
    elif unsafe_kind == "hardlink":
        os.link(target, marker)
    else:
        marker.write_text(attestation + "\n", encoding="ascii")
        marker.chmod(0o644)
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))

    with pytest.raises(RuntimeError, match="marker is unsafe"):
        gpu_worker_module._consume_ling_cache_preparation_attestation()


def test_ling_teacher_preparation_marker_is_consumed_once_with_exact_bytes(
    gpu_worker_module,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    attestation = "ling-teacher-prep-v1:" + "a" * 64 + ":" + "b" * 64
    marker = tmp_path / ".ling-teacher-cache-preparation-attestation"
    marker.write_bytes((attestation + "\n").encode("ascii"))
    marker.chmod(0o600)
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))

    assert gpu_worker_module._consume_ling_cache_preparation_attestation() == attestation
    assert not marker.exists()
    assert gpu_worker_module._consume_ling_cache_preparation_attestation() is None


@pytest.mark.parametrize(
    "invalid_attestation",
    ("1", '{"candidate":true}', "ling-teacher-prep-v1:" + "a" * 64 + ":short"),
)
def test_ling_teacher_prearm_rejects_invalid_preparation_attestation(
    gpu_worker_module,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    invalid_attestation: str,
) -> None:
    marker = tmp_path / ".ling-teacher-cache-preparation-attestation"
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
            compile_sizes=[8_192],
            compile_ranges_endpoints=[],
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(uses_extract_hidden_states=lambda: True),
        model_config=SimpleNamespace(max_model_len=8_193),
        observability_config=SimpleNamespace(jit_monitor_mode="error"),
    )
    runner, _, _, _ = _fake_ling_prearm_cache_runner()
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    marker.write_text(invalid_attestation + "\n", encoding="ascii")
    marker.chmod(0o600)

    with pytest.raises(RuntimeError, match="preparation attestation"):
        gpu_worker_module._consume_ling_cache_preparation_attestation()
    assert not marker.exists()


def test_ling_teacher_prearm_requires_error_monitor_for_prep_and_candidate(
    gpu_worker_module,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    marker = tmp_path / ".ling-teacher-cache-preparation-attestation"
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
            compile_sizes=[8_192],
            compile_ranges_endpoints=[],
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(uses_extract_hidden_states=lambda: True),
        model_config=SimpleNamespace(max_model_len=8_193),
        observability_config=SimpleNamespace(jit_monitor_mode="warn"),
    )
    runner, _, _, _ = _fake_ling_prearm_cache_runner()
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    marker.write_text(
        "ling-teacher-prep-v1:" + "a" * 64 + ":" + "b" * 64 + "\n",
        encoding="ascii",
    )
    marker.chmod(0o600)
    consumed_attestation = (
        gpu_worker_module._consume_ling_cache_preparation_attestation()
    )

    with pytest.raises(RuntimeError, match="jit_monitor_mode=error"):
        gpu_worker_module._run_ling_exact_static_prearm(
            vllm_config,
            runner,
            preparation_attestation=consumed_attestation,
        )
    assert not marker.exists()


def test_ling_teacher_prearm_rejects_flag_reintroduced_after_one_time_consumption(
    gpu_worker_module,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    attestation = "ling-teacher-prep-v1:" + "a" * 64 + ":" + "b" * 64
    marker = tmp_path / ".ling-teacher-cache-preparation-attestation"
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
            compile_sizes=[8_192],
            compile_ranges_endpoints=[],
            cudagraph_mode=gpu_worker_module.CUDAGraphMode.NONE,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
        parallel_config=SimpleNamespace(
            worker_extension_cls=(
                "benchmark_ling_teacher_prefill.LingTeacherWorkerExtension"
            ),
        ),
        speculative_config=SimpleNamespace(uses_extract_hidden_states=lambda: True),
        model_config=SimpleNamespace(max_model_len=8_193),
        observability_config=SimpleNamespace(jit_monitor_mode="error"),
    )
    runner, _, _, _ = _fake_ling_prearm_cache_runner()

    def fake_dummy_run(**kwargs):
        from triton import knobs

        assert not marker.exists()
        marker.write_text(attestation + "\n", encoding="ascii")
        marker.chmod(0o600)
        knobs.compilation.listener(cache_hit=True)
        return (
            SimpleNamespace(shape=(8_192, 1_536)),
            SimpleNamespace(shape=(4, 1_536)),
        )

    runner._dummy_run = fake_dummy_run
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    marker.write_text(attestation + "\n", encoding="ascii")
    marker.chmod(0o600)
    consumed_attestation = (
        gpu_worker_module._consume_ling_cache_preparation_attestation()
    )

    with pytest.raises(RuntimeError, match="leaked after consumption"):
        gpu_worker_module._run_ling_exact_static_prearm(
            vllm_config,
            runner,
            preparation_attestation=consumed_attestation,
        )
    assert not marker.exists()
    assert runner._ling_exact_static_prearm_state == "failed"


def _fake_ling_prearm_cache_runner(*, omit_layer: str | None = None):
    kda_backing = torch.full((32,), 7.0)
    attention_backing = torch.full((24,), 11.0)
    kda_layer = SimpleNamespace(
        kv_cache=(kda_backing[:8].view(2, 4), kda_backing[8:32].view(2, 3, 4)),
        get_state_shape=lambda: ((4,), (3, 4)),
    )
    attention_layer = SimpleNamespace(kv_cache=attention_backing.view(2, 3, 4))
    forward_context = {
        "model.layers.0.kda": kda_layer,
        "model.layers.1.attn": attention_layer,
    }
    if omit_layer is not None:
        del forward_context[omit_layer]

    class FakeBlockTable:
        def __init__(self) -> None:
            self.num_blocks_per_row = torch.zeros(4, dtype=torch.int32).numpy()
            self.block_table = SimpleNamespace(
                cpu=torch.full((4, 4), 5, dtype=torch.int32),
                gpu=torch.full((4, 4), 5, dtype=torch.int32),
            )
            self.slot_mapping = SimpleNamespace(
                cpu=torch.full((16,), 5, dtype=torch.int64),
                gpu=torch.full((16,), 5, dtype=torch.int64),
            )

        def clear(self) -> None:
            self.block_table.cpu.zero_()
            self.block_table.gpu.zero_()

    block_tables = [FakeBlockTable(), FakeBlockTable()]
    input_batch = SimpleNamespace(
        num_reqs=0,
        req_ids=[],
        req_id_to_index={},
        block_table=SimpleNamespace(
            block_tables=block_tables,
            clear=lambda: [table.clear() for table in block_tables],
        ),
    )
    runner = SimpleNamespace(
        kv_caches=[kda_backing, attention_backing],
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["model.layers.0.kda"]),
                SimpleNamespace(layer_names=["model.layers.1.attn"]),
            ]
        ),
        compilation_config=SimpleNamespace(
            static_forward_context=forward_context,
        ),
        input_batch=input_batch,
        mamba_state_idx={},
        _mamba_bufs=None,
    )
    return runner, kda_backing, attention_backing, block_tables


def test_ling_teacher_prearm_reset_covers_every_cache_group_and_alias(
    gpu_worker_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, kda_backing, attention_backing, block_tables = (
        _fake_ling_prearm_cache_runner()
    )
    reduction_sizes: list[int] = []
    original_count_nonzero = gpu_worker_module.torch.count_nonzero
    original_isfinite = gpu_worker_module.torch.isfinite

    def bounded_count_nonzero(tensor, *args, **kwargs):
        reduction_sizes.append(tensor.numel())
        return original_count_nonzero(tensor, *args, **kwargs)

    def bounded_isfinite(tensor, *args, **kwargs):
        reduction_sizes.append(tensor.numel())
        return original_isfinite(tensor, *args, **kwargs)

    monkeypatch.setattr(
        gpu_worker_module,
        "_LING_PREARM_RESET_VALIDATION_CHUNK_BYTES",
        16,
        raising=False,
    )
    monkeypatch.setattr(gpu_worker_module.torch, "count_nonzero", bounded_count_nonzero)
    monkeypatch.setattr(gpu_worker_module.torch, "isfinite", bounded_isfinite)

    evidence = gpu_worker_module._reset_ling_exact_static_prearm_state(runner)

    assert evidence == {
        "groups": 2,
        "layers": 2,
        "backings": 2,
        "bytes": 224,
        "mamba_state_shapes": 2,
        "finite_from_bitwise_zero": 2,
    }
    assert reduction_sizes
    assert max(reduction_sizes) <= 16
    assert torch.count_nonzero(kda_backing) == 0
    assert torch.count_nonzero(attention_backing) == 0
    for table in block_tables:
        assert torch.count_nonzero(table.block_table.cpu) == 0
        assert torch.count_nonzero(table.block_table.gpu) == 0
        assert torch.all(table.slot_mapping.cpu == -1)
        assert torch.all(table.slot_mapping.gpu == -1)


def test_ling_teacher_prearm_reset_fails_when_any_cache_group_is_uncovered(
    gpu_worker_module,
) -> None:
    runner, _, _, _ = _fake_ling_prearm_cache_runner(
        omit_layer="model.layers.1.attn"
    )

    with pytest.raises(RuntimeError, match="missing bound cache layer"):
        gpu_worker_module._reset_ling_exact_static_prearm_state(runner)


def test_non_ling_teacher_does_not_run_exact_static_prearm(
    gpu_worker_module,
) -> None:
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
            compile_sizes=[8_192],
            compile_ranges_endpoints=[],
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
        parallel_config=SimpleNamespace(worker_extension_cls="unrelated.Extension"),
        speculative_config=None,
        model_config=SimpleNamespace(max_model_len=8_193),
    )

    assert not gpu_worker_module._run_ling_exact_static_prearm(
        vllm_config,
        SimpleNamespace(_dummy_run=lambda **_: pytest.fail("unexpected dummy run")),
    )


def test_ling_model_execute_timing_records_one_unsynchronized_cuda_event_pair(
    gpu_model_runner_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []

    class FakeEvent:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing is True
            self.recorded = False
            self.synchronized = False
            events.append(self)

        def record(self) -> None:
            self.recorded = True

        def synchronize(self) -> None:
            self.synchronized = True

    monkeypatch.setattr(gpu_model_runner_module.torch.cuda, "Event", FakeEvent)
    runner = SimpleNamespace(
        _ling_teacher_model_timing_armed=True,
        _ling_teacher_model_execute_events=[],
    )

    start = gpu_model_runner_module._ling_teacher_model_execute_timing_start(runner)
    gpu_model_runner_module._ling_teacher_model_execute_timing_finish(runner, start)

    assert len(events) == 2
    assert all(event.recorded for event in events)
    assert not any(event.synchronized for event in events)
    assert runner._ling_teacher_model_execute_events == [(events[0], events[1])]
    source = inspect.getsource(gpu_model_runner_module.GPUModelRunner.execute_model)
    assert source.index("_ling_teacher_model_execute_timing_start") < source.index(
        "self._model_forward("
    )
    assert source.index("self._model_forward(") < source.index(
        "_ling_teacher_model_execute_timing_finish"
    )


def test_ling_exact_static_dummy_schedule_is_the_versioned_workload(
    gpu_model_runner_module,
) -> None:
    expected = (4_096, 2_048, 1_024, 1_024)

    assert gpu_model_runner_module._ling_static_dummy_schedule(
        num_tokens=8_192,
        max_num_reqs=256,
        requested=expected,
    ).tolist() == list(expected)
    assert gpu_model_runner_module._ling_static_dummy_schedule(
        num_tokens=8_192,
        max_num_reqs=256,
        requested=(8_192,),
    ).tolist() == [8_192]
    assert (
        gpu_model_runner_module._ling_static_dummy_schedule(
            num_tokens=256,
            max_num_reqs=256,
            requested=None,
        )
        is None
    )
    with pytest.raises(RuntimeError, match="supported static schedules"):
        gpu_model_runner_module._ling_static_dummy_schedule(
            num_tokens=8_192,
            max_num_reqs=256,
            requested=(2_048, 2_048, 2_048, 2_048),
        )


def test_ling_static_seq_lens_adapter_is_exact_int32_and_assignable(
    gpu_model_runner_module,
) -> None:
    schedule = gpu_model_runner_module._ling_static_dummy_schedule(
        num_tokens=8_192,
        max_num_reqs=4,
        requested=(4_096, 2_048, 1_024, 1_024),
    )
    seq_lens = gpu_model_runner_module._ling_static_seq_lens(schedule)
    destination = torch.empty(4, dtype=torch.int32)
    destination[:] = seq_lens
    assert destination.tolist() == [4_096, 2_048, 1_024, 1_024]

    single = gpu_model_runner_module._ling_static_dummy_schedule(
        num_tokens=8_192,
        max_num_reqs=4,
        requested=(8_192,),
    )
    single_destination = torch.empty(1, dtype=torch.int32)
    single_destination[:] = gpu_model_runner_module._ling_static_seq_lens(single)
    assert single_destination.tolist() == [8_192]

    for drift in (
        schedule.astype("int64"),
        schedule[:3],
        schedule.copy()[::-1],
    ):
        with pytest.raises(RuntimeError, match="seq_lens adapter contract drift"):
            gpu_model_runner_module._ling_static_seq_lens(drift)


def test_ling_piecewise_static_gdn_uses_normal_builders_for_split_mla(
    gpu_model_runner_module,
) -> None:
    mode = gpu_model_runner_module.CUDAGraphMode
    decide = gpu_model_runner_module._ling_for_cudagraph_capture_builder
    assert decide(
        runtime_mode=mode.PIECEWISE,
        is_graph_capturing=True,
        ling_static_gdn_phase="capture",
    ) is False
    assert decide(
        runtime_mode=mode.NONE,
        is_graph_capturing=False,
        ling_static_gdn_phase="prepare",
    ) is False
    assert decide(
        runtime_mode=mode.NONE,
        is_graph_capturing=False,
        ling_static_gdn_phase="prearm",
    ) is False
    assert decide(
        runtime_mode=mode.PIECEWISE,
        is_graph_capturing=True,
        ling_static_gdn_phase=None,
    ) is True
    assert decide(
        runtime_mode=mode.FULL,
        is_graph_capturing=True,
        ling_static_gdn_phase=None,
    ) is True
    with pytest.raises(RuntimeError, match="builder capture phase drift"):
        decide(
            runtime_mode=mode.NONE,
            is_graph_capturing=True,
            ling_static_gdn_phase="capture",
        )


def test_ling_piecewise_static_gdn_accepts_only_six_triton_mla_split_layers(
    gpu_model_runner_module,
) -> None:
    builder_type = type("TritonMLAMetadataBuilder", (), {})
    builder_type.__module__ = "vllm.v1.attention.backends.mla.triton_mla"
    builder = builder_type()
    expected_layers = tuple(
        f"model.layers.{index}.self_attn.attn"
        for index in (3, 7, 11, 15, 19, 23)
    )

    actual = gpu_model_runner_module._validate_ling_static_split_mla_builder(
        builder=builder,
        layer_names=list(expected_layers),
        splitting_ops=["vllm::unified_mla_attention_with_output"],
    )

    assert actual == expected_layers
    for drift in (
        expected_layers[:-1],
        (*expected_layers[:-1], "model.layers.22.self_attn.attn"),
    ):
        with pytest.raises(RuntimeError, match="six MLA split layers"):
            gpu_model_runner_module._validate_ling_static_split_mla_builder(
                builder=builder,
                layer_names=list(drift),
                splitting_ops=["vllm::unified_mla_attention_with_output"],
            )
    with pytest.raises(RuntimeError, match="splitting_ops drift"):
        gpu_model_runner_module._validate_ling_static_split_mla_builder(
            builder=builder,
            layer_names=list(expected_layers),
            splitting_ops=[
                "vllm::unified_mla_attention_with_output",
                "vllm::bailing_v3_kda_attention",
            ],
        )
    wrong_type = type("FlashMLAMetadataBuilder", (), {})
    wrong_type.__module__ = "vllm.v1.attention.backends.mla.flashmla"
    with pytest.raises(RuntimeError, match="Triton MLA provider drift"):
        gpu_model_runner_module._validate_ling_static_split_mla_builder(
            builder=wrong_type(),
            layer_names=list(expected_layers),
            splitting_ops=["vllm::unified_mla_attention_with_output"],
        )


def test_ling_piecewise_static_gdn_accepts_exactly_one_cache_only_storage_layer(
    gpu_model_runner_module,
) -> None:
    builder_type = type("CacheOnlyAttentionMetadataBuilder", (), {})
    builder_type.__module__ = "vllm.model_executor.models.extract_hidden_states"
    builder = builder_type()

    actual = gpu_model_runner_module._validate_ling_static_cache_only_builder(
        builder=builder,
        layer_names=["cache_only_layers.24"],
        splitting_ops=["vllm::unified_mla_attention_with_output"],
    )

    assert actual == ("cache_only_layers.24",)
    for drift in ([], ["cache_only_layers.23"], ["cache_only_layers.24", "extra"]):
        with pytest.raises(RuntimeError, match="exactly one CacheOnly storage layer"):
            gpu_model_runner_module._validate_ling_static_cache_only_builder(
                builder=builder,
                layer_names=drift,
                splitting_ops=["vllm::unified_mla_attention_with_output"],
            )
    wrong_type = type("CacheOnlyAttentionMetadataBuilder", (), {})
    wrong_type.__module__ = "vllm.v1.attention.backends.mla.triton_mla"
    with pytest.raises(RuntimeError, match="CacheOnly provider drift"):
        gpu_model_runner_module._validate_ling_static_cache_only_builder(
            builder=wrong_type(),
            layer_names=["cache_only_layers.24"],
            splitting_ops=["vllm::unified_mla_attention_with_output"],
        )
    with pytest.raises(RuntimeError, match="splitting_ops drift"):
        gpu_model_runner_module._validate_ling_static_cache_only_builder(
            builder=builder,
            layer_names=["cache_only_layers.24"],
            splitting_ops=[
                "vllm::unified_mla_attention_with_output",
                "vllm::cache_only_attention",
            ],
        )


def test_ling_piecewise_split_mla_reads_runtime_metadata_outside_captured_graph(
) -> None:
    source = (
        VLLM_SOURCE
        / "vllm/model_executor/layers/attention/mla_attention.py"
    ).read_text(encoding="utf-8")
    function = source[source.index("def unified_mla_attention_with_output(") :]
    function = function[: function.index("def unified_mla_attention_with_output_fake(")]
    assert "get_attention_context(layer_name)" in function
    assert "layer.forward_impl(" in function
    op_name = source.index('op_name="unified_mla_attention_with_output"')
    registration = source[
        source.rfind("direct_register_custom_op(", 0, op_name) : op_name + 500
    ]
    assert registration.startswith("direct_register_custom_op(")


def test_ling_piecewise_dispatcher_sees_only_the_receipt_bound_mla_attention_op(
    gpu_worker_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_ops = list(gpu_worker_module._LING_PLATFORM_ATTENTION_OPS_PREIMAGE)
    compilation = SimpleNamespace(
        mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
        cudagraph_mode=gpu_worker_module.CUDAGraphMode.PIECEWISE,
        splitting_ops=["vllm::unified_mla_attention_with_output"],
        _attention_ops=default_ops,
    )
    compilation.is_attention_compiled_piecewise = lambda: all(
        op in compilation.splitting_ops for op in compilation._attention_ops
    )
    config = SimpleNamespace(compilation_config=compilation)
    monkeypatch.setattr(gpu_worker_module, "_is_ling_teacher_workload", lambda _: True)

    assert gpu_worker_module._configure_ling_piecewise_mla_dispatch(config)
    assert compilation._attention_ops == [
        "vllm::unified_mla_attention_with_output"
    ]
    assert compilation.is_attention_compiled_piecewise()

    compilation._attention_ops = default_ops
    compilation.splitting_ops.append("vllm::bailing_v3_kda_attention")
    with pytest.raises(RuntimeError, match="splitting_ops drift"):
        gpu_worker_module._configure_ling_piecewise_mla_dispatch(config)


def test_ling_piecewise_mla_dispatch_does_not_touch_ordinary_modes(
    gpu_worker_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = list(gpu_worker_module._LING_PLATFORM_ATTENTION_OPS_PREIMAGE)
    compilation = SimpleNamespace(
        mode=gpu_worker_module.CompilationMode.VLLM_COMPILE,
        cudagraph_mode=gpu_worker_module.CUDAGraphMode.NONE,
        splitting_ops=list(original),
        _attention_ops=list(original),
    )
    config = SimpleNamespace(compilation_config=compilation)
    monkeypatch.setattr(gpu_worker_module, "_is_ling_teacher_workload", lambda _: True)

    assert not gpu_worker_module._configure_ling_piecewise_mla_dispatch(config)
    assert compilation._attention_ops == original


def _fake_ling_piecewise_capture_runner(gpu_model_runner_module):
    return SimpleNamespace(
        use_aux_hidden_state_outputs=True,
        compilation_config=SimpleNamespace(
            mode=gpu_model_runner_module.CompilationMode.VLLM_COMPILE,
            compile_sizes=[8_192],
            compile_ranges_endpoints=[],
            cudagraph_mode=gpu_model_runner_module.CUDAGraphMode.PIECEWISE,
            cudagraph_capture_sizes=[8_192],
            cudagraph_copy_inputs=True,
            splitting_ops=["vllm::unified_mla_attention_with_output"],
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8_192),
        model_config=SimpleNamespace(max_model_len=8_193),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    eagle_aux_hidden_state_layer_ids=list(
                        gpu_model_runner_module.LING_AUX_HIDDEN_STATE_LAYERS
                    )
                )
            )
        ),
    )


def test_ling_exact_static_piecewise_capture_forces_real_attention_metadata(
    gpu_model_runner_module,
) -> None:
    runner = _fake_ling_piecewise_capture_runner(gpu_model_runner_module)
    descriptor = SimpleNamespace(
        num_tokens=8_192,
        num_reqs=None,
        uniform=False,
        has_lora=False,
        num_active_loras=0,
    )

    assert gpu_model_runner_module._ling_exact_static_piecewise_capture_schedule(
        runner,
        descriptor,
        gpu_model_runner_module.CUDAGraphMode.PIECEWISE,
    ) == (4_096, 2_048, 1_024, 1_024)

    source = inspect.getsource(gpu_model_runner_module.GPUModelRunner._warmup_and_capture)
    assert "_ling_exact_static_piecewise_capture_schedule" in source
    assert "force_attention=force_attention" in source
    assert "ling_static_num_scheduled_tokens=ling_static_schedule" in source


def test_ling_exact_static_piecewise_warmup_and_capture_use_the_same_real_schedule(
    gpu_model_runner_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _fake_ling_piecewise_capture_runner(gpu_model_runner_module)
    modules = [
        SimpleNamespace(_ling_cudagraph_capture_calls=0) for _ in range(18)
    ]
    runner.model = SimpleNamespace(modules=lambda: iter(modules))
    calls: list[dict[str, object]] = []

    def fake_dummy_run(num_tokens: int, **kwargs):
        calls.append({"num_tokens": num_tokens, **kwargs})
        if kwargs.get("is_graph_capturing"):
            for module in modules:
                module._ling_cudagraph_capture_calls += 1

    runner._dummy_run = fake_dummy_run
    monkeypatch.setattr(
        gpu_model_runner_module.torch.accelerator,
        "synchronize",
        lambda: None,
    )
    descriptor = SimpleNamespace(
        num_tokens=8_192,
        num_reqs=None,
        uniform=False,
        has_lora=False,
        num_active_loras=0,
    )

    gpu_model_runner_module.GPUModelRunner._warmup_and_capture(
        runner,
        descriptor,
        gpu_model_runner_module.CUDAGraphMode.PIECEWISE,
        num_warmups=1,
        profiler=nullcontext(),
    )

    assert len(calls) == 2
    assert calls[0]["cudagraph_runtime_mode"] == gpu_model_runner_module.CUDAGraphMode.NONE
    assert calls[1]["cudagraph_runtime_mode"] == gpu_model_runner_module.CUDAGraphMode.PIECEWISE
    assert calls[0]["ling_static_gdn_phase"] == "prepare"
    assert calls[1]["ling_static_gdn_phase"] == "capture"
    for call in calls:
        assert call["num_tokens"] == 8_192
        assert call["force_attention"] is True
        assert call["ling_static_num_scheduled_tokens"] == (
            4_096,
            2_048,
            1_024,
            1_024,
        )
    assert calls[1]["is_graph_capturing"] is True
    assert all(module._ling_cudagraph_capture_calls == 0 for module in modules)

    with pytest.raises(RuntimeError, match="requires exactly one metadata warmup"):
        gpu_model_runner_module.GPUModelRunner._warmup_and_capture(
            runner,
            descriptor,
            gpu_model_runner_module.CUDAGraphMode.PIECEWISE,
            num_warmups=0,
            profiler=nullcontext(),
        )


def test_ling_piecewise_capture_contract_is_fatal_and_does_not_touch_other_modes(
    gpu_model_runner_module,
) -> None:
    runner = _fake_ling_piecewise_capture_runner(gpu_model_runner_module)
    descriptor = SimpleNamespace(
        num_tokens=8_192,
        num_reqs=None,
        uniform=False,
        has_lora=False,
        num_active_loras=0,
    )

    assert (
        gpu_model_runner_module._ling_exact_static_piecewise_capture_schedule(
            runner,
            descriptor,
            gpu_model_runner_module.CUDAGraphMode.NONE,
        )
        is None
    )
    runner.use_aux_hidden_state_outputs = False
    assert (
        gpu_model_runner_module._ling_exact_static_piecewise_capture_schedule(
            runner,
            descriptor,
            gpu_model_runner_module.CUDAGraphMode.PIECEWISE,
        )
        is None
    )
    runner.use_aux_hidden_state_outputs = True
    runner.compilation_config.cudagraph_copy_inputs = False
    with pytest.raises(RuntimeError, match="cudagraph_copy_inputs=True"):
        gpu_model_runner_module._ling_exact_static_piecewise_capture_schedule(
            runner,
            descriptor,
            gpu_model_runner_module.CUDAGraphMode.PIECEWISE,
        )


def test_ling_piecewise_capture_requires_all_18_kda_layers_to_enter_graph(
    gpu_model_runner_module,
) -> None:
    modules = [
        SimpleNamespace(_ling_cudagraph_capture_calls=1) for _ in range(18)
    ]
    runner = SimpleNamespace(model=SimpleNamespace(modules=lambda: iter(modules)))

    gpu_model_runner_module._finalize_ling_kda_capture_validation(runner)
    assert all(module._ling_cudagraph_capture_calls == 0 for module in modules)
    source = inspect.getsource(
        gpu_model_runner_module._finalize_ling_kda_capture_validation
    )
    assert (
        "Ling exact-static PIECEWISE captured all 18 KDA layers exactly once"
        in source
    )

    modules[-1]._ling_cudagraph_capture_calls = 0
    with pytest.raises(RuntimeError, match="18 KDA layers"):
        gpu_model_runner_module._finalize_ling_kda_capture_validation(runner)


def test_kda_capture_rejects_missing_metadata_before_early_return(
    bailing_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer = SimpleNamespace(_ling_cudagraph_capture_calls=0)
    monkeypatch.setattr(
        bailing_module.torch.cuda,
        "is_current_stream_capturing",
        lambda: True,
    )

    with pytest.raises(RuntimeError, match="attn_metadata=None"):
        bailing_module._record_ling_kda_cudagraph_capture(layer, None)
    assert layer._ling_cudagraph_capture_calls == 0

    metadata = {"model.layers.0.self_attn": object()}
    bailing_module._record_ling_kda_cudagraph_capture(layer, metadata)
    assert layer._ling_cudagraph_capture_calls == 1


def test_kda_exact_static_all_new_prefill_uses_state_indices_without_boolean_index(
    bailing_module,
) -> None:
    state_indices = torch.tensor([7, 11, 13, 17], dtype=torch.int32)
    has_initial_state = torch.zeros(4, dtype=torch.bool)
    exact_metadata = SimpleNamespace(
        _ling_exact_static_all_new_prefill=True,
    )

    actual = bailing_module._bailing_v3_prefill_zero_indices(
        exact_metadata,
        state_indices,
        has_initial_state,
    )

    assert actual is state_indices
    ordinary_metadata = SimpleNamespace()
    ordinary_has_initial = torch.tensor([False, True, False, True])
    assert torch.equal(
        bailing_module._bailing_v3_prefill_zero_indices(
            ordinary_metadata,
            state_indices,
            ordinary_has_initial,
        ),
        torch.tensor([7, 13], dtype=torch.int32),
    )
    source = inspect.getsource(bailing_module._bailing_v3_prefill_zero_indices)
    assert "is_current_stream_capturing" not in source
    assert "is_compiling" not in source


def test_kda_exact_static_prefill_zero_uses_capture_safe_index_fill_only(
    bailing_module,
) -> None:
    exact_metadata = SimpleNamespace(_ling_exact_static_all_new_prefill=True)
    exact_state = torch.ones((6, 2, 3), dtype=torch.float32)
    exact_indices = torch.tensor([0, 2, 4, 5], dtype=torch.int32)

    bailing_module._bailing_v3_zero_prefill_states(
        exact_metadata,
        exact_state,
        exact_indices,
    )

    assert not exact_state[exact_indices.to(torch.int64)].count_nonzero()
    assert exact_state[[1, 3]].count_nonzero() == 12

    ordinary_metadata = SimpleNamespace()
    ordinary_state = torch.ones((6, 2, 3), dtype=torch.float32)
    ordinary_indices = torch.tensor([1, 3], dtype=torch.int64)
    bailing_module._bailing_v3_zero_prefill_states(
        ordinary_metadata,
        ordinary_state,
        ordinary_indices,
    )
    assert not ordinary_state[ordinary_indices].count_nonzero()
    assert ordinary_state[[0, 2, 4, 5]].count_nonzero() == 24

    source = inspect.getsource(bailing_module._bailing_v3_zero_prefill_states)
    assert "index_fill_" in source
    assert "is_current_stream_capturing" not in source
    assert "is_compiling" not in source


def test_kda_exact_static_all_new_prefill_shape_dtype_drift_is_fatal(
    bailing_module,
) -> None:
    metadata = SimpleNamespace(_ling_exact_static_all_new_prefill=True)
    with pytest.raises(RuntimeError, match="state_indices contract drift"):
        bailing_module._bailing_v3_prefill_zero_indices(
            metadata,
            torch.tensor([1, 2, 3, 4], dtype=torch.int64),
            torch.zeros(4, dtype=torch.bool),
        )
    with pytest.raises(RuntimeError, match="has_initial_state contract drift"):
        bailing_module._bailing_v3_prefill_zero_indices(
            metadata,
            torch.tensor([1, 2, 3, 4], dtype=torch.int32),
            torch.zeros(3, dtype=torch.bool),
        )


def _fake_exact_ling_gdn_metadata(gpu_model_runner_module):
    query_start_loc = torch.tensor(
        [0, 4096, 6144, 7168, 8192], dtype=torch.int32
    )
    block_table = torch.tensor(
        [[7, -1], [11, -1], [13, -1], [17, -1]], dtype=torch.int32
    )
    state_indices = block_table[:, 0]
    has_initial_state = torch.zeros(4, dtype=torch.bool)
    chunks_per_request = (64, 32, 16, 16)
    chunk_rows = []
    for request, chunks in enumerate(chunks_per_request):
        chunk_rows.extend((request, offset) for offset in range(chunks))
    chunk_indices = torch.tensor(chunk_rows, dtype=torch.int32)
    chunk_offsets = torch.tensor([0, 64, 96, 112, 128], dtype=torch.int32)
    batch_ptr = torch.full((2048,), -1, dtype=torch.int32)
    token_chunk_offset_ptr = torch.full((2048,), -1, dtype=torch.int32)
    cursor = 0
    for request, count in enumerate((512, 256, 128, 128)):
        batch_ptr[cursor : cursor + count] = request
        token_chunk_offset_ptr[cursor : cursor + count] = torch.arange(
            count, dtype=torch.int32
        )
        cursor += count
    nums_dict = {
        8: {
            "nums": torch.tensor([512, 256, 128, 128], dtype=torch.int32),
            "tot": 1024,
            "mlist": batch_ptr[:1024].to(torch.int64).clone(),
            "mlist_len": 1024,
            "offsetlist": token_chunk_offset_ptr[:1024].clone(),
            "batch_ptr": batch_ptr,
            "token_chunk_offset_ptr": token_chunk_offset_ptr,
        }
    }
    metadata = gpu_model_runner_module.GDNAttentionMetadata(
        num_prefills=4,
        num_prefill_tokens=8192,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=8192,
        has_initial_state=has_initial_state,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        prefill_query_start_loc=query_start_loc,
        prefill_state_indices=state_indices,
        prefill_has_initial_state=has_initial_state,
        spec_query_start_loc=None,
        non_spec_query_start_loc=query_start_loc,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=state_indices,
        spec_sequence_masks=None,
        spec_token_indx=None,
        non_spec_token_indx=None,
        num_accepted_tokens=None,
        nums_dict=nums_dict,
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=token_chunk_offset_ptr,
    )
    common = SimpleNamespace(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.clone(),
        seq_lens_cpu_upper_bound=torch.tensor(
            [4096, 2048, 1024, 1024], dtype=torch.int32
        ),
        block_table_tensor=block_table,
        num_reqs=4,
        num_actual_tokens=8192,
        max_query_len=4096,
    )
    return metadata, common


def test_ling_piecewise_gdn_metadata_is_built_once_then_strongly_reused(
    gpu_model_runner_module,
) -> None:
    metadata, common = _fake_exact_ling_gdn_metadata(gpu_model_runner_module)
    calls = []

    class Builder:
        def build(self, **kwargs):
            calls.append(kwargs)
            return metadata

    runner = SimpleNamespace()
    key = (0, 0)
    prepared = gpu_model_runner_module._resolve_ling_static_gdn_metadata(
        runner=runner,
        key=key,
        builder=Builder(),
        common_attn_metadata=common,
        phase="prepare",
        extra_attn_metadata_args={},
        state_capacity=32,
    )
    assert prepared is metadata
    assert len(calls) == 1
    binding = runner._ling_static_gdn_metadata[key]
    assert binding.metadata is metadata

    class ForbiddenBuilder:
        def build(self, **kwargs):
            raise AssertionError("capture/replay must not call builder.build")

        def build_for_cudagraph_capture(self, *args, **kwargs):
            raise AssertionError("capture/replay must not call capture builder")

    for phase in ("capture", "prearm", "replay", "replay"):
        reused = gpu_model_runner_module._resolve_ling_static_gdn_metadata(
            runner=runner,
            key=key,
            builder=ForbiddenBuilder(),
            common_attn_metadata=common,
            phase=phase,
            extra_attn_metadata_args={},
            state_capacity=32,
        )
        assert reused is metadata
        assert len(calls) == 1

    assert runner._ling_static_gdn_lifecycle[key] == "replay"
    assert runner._ling_static_gdn_metadata[key] is binding


def test_ling_piecewise_gdn_lifecycle_rejects_wrong_order_or_duplicate_phase(
    gpu_model_runner_module,
) -> None:
    metadata, common = _fake_exact_ling_gdn_metadata(gpu_model_runner_module)

    class Builder:
        def build(self, **kwargs):
            return metadata

    key = (0, 0)
    runner = SimpleNamespace()
    with pytest.raises(RuntimeError, match="lifecycle phase drift"):
        gpu_model_runner_module._resolve_ling_static_gdn_metadata(
            runner=runner,
            key=key,
            builder=Builder(),
            common_attn_metadata=common,
            phase="prearm",
            extra_attn_metadata_args={},
            state_capacity=32,
        )
    gpu_model_runner_module._resolve_ling_static_gdn_metadata(
        runner=runner,
        key=key,
        builder=Builder(),
        common_attn_metadata=common,
        phase="prepare",
        extra_attn_metadata_args={},
        state_capacity=32,
    )
    with pytest.raises(RuntimeError, match="lifecycle phase drift"):
        gpu_model_runner_module._resolve_ling_static_gdn_metadata(
            runner=runner,
            key=key,
            builder=Builder(),
            common_attn_metadata=common,
            phase="prearm",
            extra_attn_metadata_args={},
            state_capacity=32,
        )
    gpu_model_runner_module._resolve_ling_static_gdn_metadata(
        runner=runner,
        key=key,
        builder=Builder(),
        common_attn_metadata=common,
        phase="capture",
        extra_attn_metadata_args={},
        state_capacity=32,
    )
    with pytest.raises(RuntimeError, match="lifecycle phase drift"):
        gpu_model_runner_module._resolve_ling_static_gdn_metadata(
            runner=runner,
            key=key,
            builder=Builder(),
            common_attn_metadata=common,
            phase="capture",
            extra_attn_metadata_args={},
            state_capacity=32,
        )
    gpu_model_runner_module._resolve_ling_static_gdn_metadata(
        runner=runner,
        key=key,
        builder=Builder(),
        common_attn_metadata=common,
        phase="prearm",
        extra_attn_metadata_args={},
        state_capacity=32,
    )
    with pytest.raises(RuntimeError, match="lifecycle phase drift"):
        gpu_model_runner_module._resolve_ling_static_gdn_metadata(
            runner=runner,
            key=key,
            builder=Builder(),
            common_attn_metadata=common,
            phase="prearm",
            extra_attn_metadata_args={},
            state_capacity=32,
        )


def test_ling_piecewise_build_attention_entry_accepts_only_bound_prearm(
    gpu_model_runner_module,
) -> None:
    class DownstreamReached:
        def numpy(self):
            raise RuntimeError("prearm reached downstream metadata build")

    keys = ((0, 0), (1, 0), (2, 0))
    runner = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=[object()]),
        use_aux_hidden_state_outputs=True,
        cache_config=SimpleNamespace(mamba_cache_mode="none"),
        _ling_static_gdn_metadata={key: object() for key in keys},
        _ling_static_gdn_lifecycle={key: "captured" for key in keys},
        optimistic_seq_lens_cpu=DownstreamReached(),
    )
    kwargs = {
        "num_tokens": 8_192,
        "num_reqs": 4,
        "max_query_len": 4_096,
        "for_cudagraph_capture": False,
        "ling_static_gdn_phase": "prearm",
    }

    with pytest.raises(RuntimeError, match="prearm reached downstream"):
        gpu_model_runner_module.GPUModelRunner._build_attention_metadata(
            runner,
            **kwargs,
        )

    runner._ling_static_gdn_metadata = {}
    with pytest.raises(RuntimeError, match="exactly three captured GDN bindings"):
        gpu_model_runner_module.GPUModelRunner._build_attention_metadata(
            runner,
            **kwargs,
        )
    runner._ling_static_gdn_metadata = {key: object() for key in keys}
    runner._ling_static_gdn_lifecycle[keys[1]] = "prepared"
    with pytest.raises(RuntimeError, match="exactly three captured GDN bindings"):
        gpu_model_runner_module.GPUModelRunner._build_attention_metadata(
            runner,
            **kwargs,
        )


def test_ling_piecewise_gdn_metadata_rejects_value_pointer_and_semantic_drift(
    gpu_model_runner_module,
) -> None:
    metadata, common = _fake_exact_ling_gdn_metadata(gpu_model_runner_module)
    binding = gpu_model_runner_module._bind_ling_static_gdn_metadata(
        metadata, common, state_capacity=32
    )
    gpu_model_runner_module._validate_ling_static_gdn_metadata(
        binding, common, phase="replay", state_capacity=32
    )

    metadata.has_initial_state[0] = True
    with pytest.raises(RuntimeError, match="all-false"):
        gpu_model_runner_module._validate_ling_static_gdn_metadata(
            binding, common, phase="replay", state_capacity=32
        )
    metadata.has_initial_state[0] = False

    metadata.chunk_indices = metadata.chunk_indices.clone()
    with pytest.raises(RuntimeError, match="frozen tensor address/shape drift"):
        gpu_model_runner_module._validate_ling_static_gdn_metadata(
            binding, common, phase="replay", state_capacity=32
        )
    metadata.chunk_indices = dict(binding.frozen_tensors)["chunk_indices"]

    metadata.nums_dict[8]["offsetlist"] = metadata.nums_dict[8][
        "offsetlist"
    ].clone()
    with pytest.raises(RuntimeError, match="frozen tensor address/shape drift"):
        gpu_model_runner_module._validate_ling_static_gdn_metadata(
            binding, common, phase="replay", state_capacity=32
        )
    metadata.nums_dict[8]["offsetlist"] = dict(binding.frozen_tensors)[
        "nums_dict.offsetlist"
    ]

    drifted_common = SimpleNamespace(**vars(common))
    drifted_common.query_start_loc = common.query_start_loc.clone()
    with pytest.raises(RuntimeError, match="persistent query_start_loc alias drift"):
        gpu_model_runner_module._validate_ling_static_gdn_metadata(
            binding, drifted_common, phase="replay", state_capacity=32
        )

    metadata.num_spec_decodes = 1
    with pytest.raises(RuntimeError, match="scalar/spec contract drift"):
        gpu_model_runner_module._validate_ling_static_gdn_metadata(
            binding, common, phase="replay", state_capacity=32
        )


def test_ling_piecewise_gdn_all_new_state_contract_is_unique_and_in_range(
    gpu_model_runner_module,
) -> None:
    metadata, common = _fake_exact_ling_gdn_metadata(gpu_model_runner_module)
    validate = gpu_model_runner_module._validate_ling_static_all_new_prefill_state
    validate(metadata, common, state_capacity=18)

    metadata.has_initial_state[0] = True
    with pytest.raises(RuntimeError, match="all-false"):
        validate(metadata, common, state_capacity=18)
    metadata.has_initial_state[0] = False

    common.block_table_tensor[1, 0] = 7
    with pytest.raises(RuntimeError, match="unique"):
        validate(metadata, common, state_capacity=18)
    common.block_table_tensor[1, 0] = 11

    common.block_table_tensor[3, 0] = 18
    with pytest.raises(RuntimeError, match="out of range"):
        validate(metadata, common, state_capacity=18)


def test_ling_piecewise_dummy_stages_four_unique_rows_in_all_three_gdn_groups_only(
    gpu_model_runner_module,
) -> None:
    def table(mode):
        return SimpleNamespace(
            slot_mapping_mode=mode,
            block_table=SimpleNamespace(
                np=torch.zeros((8, 2), dtype=torch.int32).numpy(),
            ),
            num_blocks_per_row=torch.zeros(8, dtype=torch.int32).numpy(),
            max_num_blocks_per_req=2,
        )

    gdn_tables = [
        table(gpu_model_runner_module.SlotMappingMode.NONE) for _ in range(3)
    ]
    token = table(gpu_model_runner_module.SlotMappingMode.TOKEN_TO_KV_SLOT)
    input_batch = SimpleNamespace(
        block_table=SimpleNamespace(block_tables=[*gdn_tables, token]),
    )

    evidence = gpu_model_runner_module._stage_ling_static_dummy_gdn_state_rows(
        input_batch,
        num_reqs=4,
    )

    assert evidence == {"groups": 3, "state_indices": (0, 1, 2, 3)}
    for gdn in gdn_tables:
        assert gdn.block_table.np[:4, 0].tolist() == [0, 1, 2, 3]
        assert gdn.num_blocks_per_row[:4].tolist() == [1, 1, 1, 1]
    assert not token.block_table.np.any()
    assert not token.num_blocks_per_row.any()
    single_evidence = (
        gpu_model_runner_module._stage_ling_static_dummy_gdn_state_rows(
            input_batch,
            num_reqs=1,
        )
    )
    assert single_evidence == {"groups": 3, "state_indices": (0,)}
    with pytest.raises(RuntimeError, match="one or four requests"):
        gpu_model_runner_module._stage_ling_static_dummy_gdn_state_rows(
            input_batch,
            num_reqs=3,
        )
    for wrong_count in (2, 4):
        wrong_batch = SimpleNamespace(
            block_table=SimpleNamespace(
                block_tables=[
                    *(table(gpu_model_runner_module.SlotMappingMode.NONE)
                      for _ in range(wrong_count)),
                    table(gpu_model_runner_module.SlotMappingMode.TOKEN_TO_KV_SLOT),
                ]
            )
        )
        with pytest.raises(RuntimeError, match="exactly three GDN state block tables"):
            gpu_model_runner_module._stage_ling_static_dummy_gdn_state_rows(
                wrong_batch,
                num_reqs=4,
            )


def test_ling_piecewise_gdn_metadata_requires_exact_fresh_prefill_contract(
    gpu_model_runner_module,
) -> None:
    metadata, common = _fake_exact_ling_gdn_metadata(gpu_model_runner_module)
    gpu_model_runner_module._validate_ling_static_gdn_common_contract(common)

    for field, value in (
        ("num_reqs", 3),
        ("num_actual_tokens", 8191),
        ("max_query_len", 4095),
    ):
        drifted = SimpleNamespace(**vars(common))
        setattr(drifted, field, value)
        with pytest.raises(RuntimeError, match="common metadata contract drift"):
            gpu_model_runner_module._validate_ling_static_gdn_common_contract(drifted)

    context = SimpleNamespace(**vars(common))
    context.seq_lens_cpu_upper_bound = torch.tensor(
        [4097, 2048, 1024, 1024], dtype=torch.int32
    )
    with pytest.raises(RuntimeError, match="fresh-context contract drift"):
        gpu_model_runner_module._validate_ling_static_gdn_common_contract(context)


def test_ling_piecewise_gdn_lifecycle_does_not_touch_ordinary_modes(
    gpu_model_runner_module,
) -> None:
    source = inspect.getsource(gpu_model_runner_module.GPUModelRunner._build_attention_metadata)
    assert "ling_static_gdn_phase" in source
    assert "_resolve_ling_static_gdn_metadata" in source
    assert "for_cudagraph_capture" in source
    assert "builder.build_for_cudagraph_capture" in source
    assert "ling_static_gdn_layer_names" in source
    assert "ling_static_mla_layer_names" in source
    assert "ling_static_cache_only_layer_names" in source
    assert "_validate_ling_static_split_mla_builder" in source
    assert "_validate_ling_static_cache_only_builder" in source
    dummy_source = inspect.getsource(gpu_model_runner_module.GPUModelRunner._dummy_run)
    assert "ling_static_gdn_phase=ling_static_gdn_phase" in dummy_source
    assert "seq_lens = _ling_static_seq_lens(ling_static_schedule)" in dummy_source
    assert "_stage_ling_static_dummy_gdn_state_rows(" in dummy_source
    assert "_ling_for_cudagraph_capture_builder" in dummy_source
    execute_source = inspect.getsource(gpu_model_runner_module.GPUModelRunner.execute_model)
    assert 'ling_static_gdn_phase = "replay"' in execute_source


@pytest.fixture(scope="session")
def connector_module(patched_vllm_tree: Path):
    module_name = (
        "vllm.distributed.kv_transfer.kv_connector.v1."
        "_ling_hidden_states_connector_contract_test"
    )
    spec = importlib.util.spec_from_file_location(
        module_name, patched_vllm_tree / CONNECTOR_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def kv_cache_utils_module(patched_vllm_tree: Path):
    module_name = "vllm.v1.core._ling_kv_cache_contract_test"
    spec = importlib.util.spec_from_file_location(
        module_name, patched_vllm_tree / KV_CACHE_UTILS_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def attn_utils_module(patched_vllm_tree: Path):
    module_name = "vllm.v1.worker.gpu._ling_attn_utils_contract_test"
    spec = importlib.util.spec_from_file_location(
        module_name, patched_vllm_tree / ATTN_UTILS_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def gpu_model_runner_module(patched_vllm_tree: Path, attn_utils_module):
    module_name = "vllm.v1.worker._ling_gpu_model_runner_contract_test"
    spec = importlib.util.spec_from_file_location(
        module_name, patched_vllm_tree / GPU_MODEL_RUNNER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    canonical_attn_utils = "vllm.v1.worker.gpu.attn_utils"
    previous_attn_utils = sys.modules.get(canonical_attn_utils)
    sys.modules[canonical_attn_utils] = attn_utils_module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous_attn_utils is None:
            del sys.modules[canonical_attn_utils]
        else:
            sys.modules[canonical_attn_utils] = previous_attn_utils
    return module


def _tiny_packed_mamba_geometry():
    from vllm.v1.kv_cache_interface import MambaSpec

    page_size_bytes = 8
    block_stride = 24
    num_blocks = 3
    layer_names = ("mamba.0", "mamba.1")
    spec = MambaSpec(
        block_size=1,
        shapes=((page_size_bytes,),),
        dtypes=(torch.int8,),
        mamba_cache_mode="none",
    )
    group = SimpleNamespace(
        kv_cache_group_id=0,
        kv_cache_spec=spec,
        backend=None,
        layer_names=list(layer_names),
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_tensors=[
            SimpleNamespace(
                block_stride=block_stride,
                offset=offset,
                shared_by=[layer_name],
            )
            for offset, layer_name in zip((0, 8), layer_names)
        ]
    )
    backing = torch.zeros(num_blocks * block_stride, dtype=torch.int8)
    raw_tensors = {layer_name: backing for layer_name in layer_names}
    return group, kv_cache_config, raw_tensors


def _assert_two_layer_packed_mamba_views(views) -> None:
    layer_a = views["mamba.0"]
    layer_b = views["mamba.1"]
    assert layer_a.shape == (3, 1, 1, 8)
    assert layer_b.shape == (3, 1, 1, 8)
    assert layer_a.stride(0) == 24
    assert layer_b.stride(0) == 24
    assert layer_a.storage_offset() == 0
    assert layer_b.storage_offset() == 8
    for block in range(3):
        layer_a[block].fill_(11 + block)
        layer_b[block].fill_(21 + block)
    physical = layer_a.untyped_storage()
    assert physical.nbytes() == 72
    backing = torch.empty(0, dtype=torch.int8).set_(physical, 0, (3, 24))
    for block in range(3):
        assert torch.equal(
            backing[block, :8],
            torch.full((8,), 11 + block, dtype=torch.int8),
        )
        assert torch.equal(
            backing[block, 8:16],
            torch.full((8,), 21 + block, dtype=torch.int8),
        )
        assert torch.count_nonzero(backing[block, 16:]) == 0


def test_packed_mamba_views_keep_layers_and_blocks_disjoint(
    attn_utils_module,
) -> None:
    num_blocks = 3
    page_size_bytes = 8
    block_stride = 24
    backing = torch.zeros(num_blocks * block_stride, dtype=torch.int8)

    layer_a = attn_utils_module._reshape_mamba_kv_cache(
        backing,
        page_size_bytes,
        num_blocks,
        packing=(0, block_stride),
    )
    layer_b = attn_utils_module._reshape_mamba_kv_cache(
        backing,
        page_size_bytes,
        num_blocks,
        packing=(8, block_stride),
    )

    assert layer_a.shape == (num_blocks, 1, 1, page_size_bytes)
    assert layer_b.shape == (num_blocks, 1, 1, page_size_bytes)
    assert layer_a.stride(0) == block_stride
    assert layer_b.stride(0) == block_stride
    assert layer_a.storage_offset() == 0
    assert layer_b.storage_offset() == 8

    for block in range(num_blocks):
        layer_a[block].fill_(11 + block)
        layer_b[block].fill_(21 + block)

    physical = backing.view(num_blocks, block_stride)
    for block in range(num_blocks):
        assert torch.equal(
            physical[block, :8],
            torch.full((8,), 11 + block, dtype=torch.int8),
        )
        assert torch.equal(
            physical[block, 8:16],
            torch.full((8,), 21 + block, dtype=torch.int8),
        )
        assert torch.count_nonzero(physical[block, 16:]) == 0


def test_both_worker_paths_apply_packed_mamba_geometry(
    attn_utils_module,
    gpu_model_runner_module,
) -> None:
    group, kv_cache_config, raw_tensors = _tiny_packed_mamba_geometry()
    standalone_views = attn_utils_module._reshape_kv_cache(
        [group],
        raw_tensors,
        cache_dtype="auto",
        kernel_block_sizes=[1],
        shared_kv_cache_layers={},
        kv_cache_config=kv_cache_config,
    )
    _assert_two_layer_packed_mamba_views(standalone_views)

    group, kv_cache_config, raw_tensors = _tiny_packed_mamba_geometry()
    runner = SimpleNamespace(
        kv_cache_config=kv_cache_config,
        runner_only_attn_layers=set(),
        _kv_cache_spec_attn_group_iterator=lambda: iter((group,)),
    )
    legacy_views = gpu_model_runner_module.GPUModelRunner._reshape_kv_cache_tensors(
        runner,
        raw_tensors,
        kernel_block_sizes=[1],
    )
    _assert_two_layer_packed_mamba_views(legacy_views)


def test_packed_mamba_view_rejects_page_crossing_block_stride(
    attn_utils_module,
) -> None:
    backing = torch.zeros(48, dtype=torch.int8)

    with pytest.raises(ValueError, match="exceeds packed block stride"):
        attn_utils_module._reshape_mamba_kv_cache(
            backing,
            page_size_bytes=9,
            num_blocks=2,
            packing=(16, 24),
        )


def test_packed_mamba_view_rejects_backing_size_drift(
    attn_utils_module,
) -> None:
    backing = torch.zeros(49, dtype=torch.int8)

    with pytest.raises(ValueError, match="backing size does not match"):
        attn_utils_module._reshape_mamba_kv_cache(
            backing,
            page_size_bytes=8,
            num_blocks=2,
            packing=(0, 24),
        )


def _ling_cache_config(max_model_len: int):
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        speculative_config=SimpleNamespace(),
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={"enable_cross_layers_blocks": True}
        ),
        cache_config=SimpleNamespace(
            mamba_cache_mode="none",
            num_gpu_blocks_override=None,
            block_size=1_024,
            enable_prefix_caching=False,
            prefix_match_unit=None,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(max_model_len=max_model_len),
    )


def _ling_cache_specs(max_model_len: int):
    from vllm.v1.kv_cache_interface import (
        HiddenStateCacheSpec,
        MLAAttentionSpec,
        MambaSpec,
    )

    common_page = 1_179_648
    specs = {}
    for layer in range(24):
        if (layer + 1) % 4:
            specs[f"kda.{layer}"] = MambaSpec(
                block_size=max_model_len,
                shapes=((1,),),
                dtypes=(torch.bfloat16,),
                page_size_padded=common_page,
                mamba_cache_mode="none",
            )
        else:
            specs[f"mla.{layer}"] = MLAAttentionSpec(
                block_size=1_024,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
            )
    specs["hidden"] = HiddenStateCacheSpec(
        block_size=1_024,
        num_kv_heads=13,
        head_size=1_536,
        dtype=torch.bfloat16,
    )
    return specs


@pytest.mark.parametrize(
    ("max_model_len", "expected_memory", "expected_scheduler_block"),
    (
        (8_193, 421_724_160, 8_389_632),
        (131_073, 6_249_185_280, 134_218_752),
    ),
)
def test_ling_hidden_cache_uses_memory_optimal_packed_pages(
    kv_cache_utils_module,
    max_model_len: int,
    expected_memory: int,
    expected_scheduler_block: int,
) -> None:
    config = _ling_cache_config(max_model_len)

    groups = kv_cache_utils_module.get_kv_cache_groups(
        config,
        _ling_cache_specs(max_model_len),
    )

    assert [len(group.layer_names) for group in groups] == [6, 6, 6, 6, 1]
    hidden_group = groups[-1]
    assert hidden_group.kv_cache_spec.block_size == 192
    assert hidden_group.kv_cache_spec.page_size_padded is None
    assert hidden_group.kv_cache_spec.page_size_bytes == 192 * 13 * 1_536 * 2
    assert kv_cache_utils_module._use_packed_kv_cache_config(config, groups)
    required = kv_cache_utils_module._max_memory_usage_bytes_from_groups(
        config,
        groups,
    )
    assert required == expected_memory
    cache_config = kv_cache_utils_module.get_kv_cache_config_from_groups(
        config,
        groups,
        80 * 1024**3,
    )
    assert cache_config.num_blocks == 11_202
    assert kv_cache_utils_module.resolve_kv_cache_block_sizes(
        cache_config,
        config,
    ) == (expected_scheduler_block, expected_scheduler_block)


class _IdentityInputNorm(torch.nn.Module):
    def forward(self, hidden_states, residual=None):
        if residual is None:
            return hidden_states
        return hidden_states, residual


class _ZeroAttention(torch.nn.Module):
    def forward(self, hidden_states, positions):
        return torch.zeros_like(hidden_states)


class _PostAttentionNorm(torch.nn.Module):
    def __init__(self, layer_number: int = 2) -> None:
        super().__init__()
        self.layer_number = layer_number
        self.returned_router_input: torch.Tensor | None = None

    def forward(self, attn_output, residual):
        self.returned_router_input = torch.full_like(
            attn_output, self.layer_number
        )
        return self.returned_router_input, residual + 3


class _RecordingMLP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen_input: torch.Tensor | None = None

    def forward(self, hidden_states):
        self.seen_input = hidden_states
        return hidden_states + 11


def _tiny_decoder_layer(module, layer_id: int = 1):
    layer = module.BailingMoeV3DecoderLayer.__new__(
        module.BailingMoeV3DecoderLayer
    )
    torch.nn.Module.__init__(layer)
    layer.layer_id = layer_id
    layer.hidden_size = 1536
    layer.is_kda_layer = False
    layer.input_layernorm = _IdentityInputNorm()
    layer.self_attn = _ZeroAttention()
    layer.post_attention_layernorm = _PostAttentionNorm(layer_id + 1)
    layer.mlp = _RecordingMLP()
    return layer


class _FinalNorm(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.returned_final_residual: torch.Tensor | None = None

    def forward(self, hidden_states, residual):
        final_normalized = torch.full_like(hidden_states, -9)
        self.returned_final_residual = torch.full_like(hidden_states, 25)
        return final_normalized, self.returned_final_residual


def _tiny_model(module, aux_layers: tuple[int, ...]):
    return SimpleNamespace(
        word_embeddings=lambda input_ids: torch.zeros(
            (input_ids.shape[0], 1536), dtype=torch.bfloat16
        ),
        layers=[_tiny_decoder_layer(module, layer_id) for layer_id in range(24)],
        start_layer=0,
        end_layer=24,
        norm=_FinalNorm(),
        aux_hidden_state_layers=aux_layers,
        embed_dim=1536,
    )


def _run_tiny_model(module, monkeypatch, aux_layers: tuple[int, ...]):
    monkeypatch.setattr(
        module,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    model = _tiny_model(module, aux_layers)
    inputs = torch.zeros((2, 1536), dtype=torch.bfloat16)
    positions = torch.tensor([0, 1])
    result = module.BailingMoeV3Model.forward(
        model,
        input_ids=None,
        positions=positions,
        inputs_embeds=inputs,
    )
    return model, result


def test_decoder_tap_clones_exact_post_norm_input_seen_by_mlp(bailing_module) -> None:
    layer = _tiny_decoder_layer(bailing_module)
    hidden_states = torch.zeros((2, 1536), dtype=torch.bfloat16)
    positions = torch.tensor([0, 1])
    taps: list[torch.Tensor] = []

    layer(hidden_states, positions, aux_hidden_states=taps)

    assert len(taps) == 1
    assert layer.mlp.seen_input is layer.post_attention_layernorm.returned_router_input
    torch.testing.assert_close(taps[0], layer.mlp.seen_input, rtol=0, atol=0)
    assert taps[0].untyped_storage().data_ptr() != (
        layer.mlp.seen_input.untyped_storage().data_ptr()
    )


def test_model_returns_exact_ordered_distinct_bf16_taps_without_python_validation(
    bailing_module, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_layers = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25)
    monkeypatch.setattr(
        bailing_module.torch,
        "isfinite",
        lambda _: pytest.fail("model forward performed runner-boundary validation"),
    )

    model, result = _run_tiny_model(bailing_module, monkeypatch, expected_layers)
    monkeypatch.undo()

    final_normalized, taps = result
    assert torch.equal(
        final_normalized,
        torch.full((2, 1536), -9, dtype=torch.bfloat16),
    )
    assert len(taps) == 13
    assert [int(tap[0, 0]) for tap in taps] == list(expected_layers)
    assert all(tap.shape == (2, 1536) for tap in taps)
    assert all(tap.dtype is torch.bfloat16 for tap in taps)
    assert all(torch.isfinite(tap).all() for tap in taps)
    pointers = [tap.untyped_storage().data_ptr() for tap in taps]
    assert len(set(pointers)) == 13
    torch.testing.assert_close(
        taps[-1], model.norm.returned_final_residual, rtol=0, atol=0
    )
    assert taps[-1].untyped_storage().data_ptr() != (
        model.norm.returned_final_residual.untyped_storage().data_ptr()
    )
    for tap_index, layer_number in enumerate(expected_layers[:-1]):
        mlp_input = model.layers[layer_number - 1].mlp.seen_input
        torch.testing.assert_close(taps[tap_index], mlp_input, rtol=0, atol=0)
        assert taps[tap_index].untyped_storage().data_ptr() != (
            mlp_input.untyped_storage().data_ptr()
        )


def test_model_empty_aux_tuple_preserves_ordinary_tensor_return(
    bailing_module, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, result = _run_tiny_model(bailing_module, monkeypatch, ())

    assert isinstance(result, torch.Tensor)
    assert result.shape == (2, 1536)
    assert all(layer.mlp.seen_input is not None for layer in model.layers)


@pytest.mark.parametrize(
    ("drift", "message"),
    [
        ("count", "count drift"),
        ("dtype", "dtype drift"),
        ("shape", "shape drift"),
        ("nonfinite", "non-finite"),
        ("alias", "aliases another slot"),
    ],
)
def test_aux_output_validation_is_fatal_for_every_tensor_drift(
    gpu_model_runner_module, drift: str, message: str
) -> None:
    states = [
        torch.full((2, 1536), slot, dtype=torch.bfloat16)
        for slot in range(13)
    ]
    if drift == "count":
        states.pop()
    elif drift == "dtype":
        states[3] = states[3].float()
    elif drift == "shape":
        states[3] = states[3][:, :-1]
    elif drift == "nonfinite":
        states[3][0, 0] = float("nan")
    elif drift == "alias":
        states[3] = states[2]

    runner = SimpleNamespace(_ling_aux_validation_counts={})
    with pytest.raises(RuntimeError, match=message):
        gpu_model_runner_module._validate_ling_aux_hidden_states_at_runner_boundary(
            runner,
            states,
            expected_layers=(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25),
            expected_tokens=2,
            hidden_size=1536,
            execution_kind="real",
        )


@pytest.mark.parametrize("execution_kind", ["real", "dummy", "replay"])
def test_runner_boundary_validates_every_materialized_execution_kind(
    gpu_model_runner_module,
    execution_kind: str,
) -> None:
    states = [
        torch.full((2, 1536), slot, dtype=torch.bfloat16)
        for slot in range(13)
    ]
    runner = SimpleNamespace(_ling_aux_validation_counts={})

    gpu_model_runner_module._validate_ling_aux_hidden_states_at_runner_boundary(
        runner,
        states,
        expected_layers=(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25),
        expected_tokens=2,
        hidden_size=1536,
        execution_kind=execution_kind,
    )

    assert runner._ling_aux_validation_counts == {execution_kind: 1}


def test_runner_boundary_defers_capture_finite_sync_until_capture_exits(
    gpu_model_runner_module,
) -> None:
    expected_layers = gpu_model_runner_module.LING_AUX_HIDDEN_STATE_LAYERS
    states = [
        torch.ones((2, 1536), dtype=torch.bfloat16) for _ in expected_layers
    ]
    runner = SimpleNamespace(
        _ling_aux_validation_counts={},
        _ling_aux_pending_capture_finite_checks=[],
    )

    gpu_model_runner_module._validate_ling_aux_hidden_states_at_runner_boundary(
        runner,
        states,
        expected_layers=expected_layers,
        expected_tokens=2,
        hidden_size=1536,
        execution_kind="capture",
    )

    assert runner._ling_aux_validation_counts == {}
    assert len(runner._ling_aux_pending_capture_finite_checks) == 1
    gpu_model_runner_module._finalize_ling_aux_capture_validation(runner)
    assert runner._ling_aux_validation_counts == {"capture": 1}
    assert runner._ling_aux_pending_capture_finite_checks == []


def test_runner_boundary_rejects_layer_order_or_execution_kind_drift(
    gpu_model_runner_module,
) -> None:
    states = [
        torch.full((2, 1536), slot, dtype=torch.bfloat16)
        for slot in range(13)
    ]
    runner = SimpleNamespace(_ling_aux_validation_counts={})

    with pytest.raises(RuntimeError, match="layer order"):
        gpu_model_runner_module._validate_ling_aux_hidden_states_at_runner_boundary(
            runner,
            states,
            expected_layers=(4, 2, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25),
            expected_tokens=2,
            hidden_size=1536,
            execution_kind="real",
        )
    with pytest.raises(RuntimeError, match="execution kind"):
        gpu_model_runner_module._validate_ling_aux_hidden_states_at_runner_boundary(
            runner,
            states,
            expected_layers=(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25),
            expected_tokens=2,
            hidden_size=1536,
            execution_kind="fallback",
        )


@pytest.mark.parametrize(
    "wrong_layers",
    [
        (2, 4),
        (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 24),
        (4, 2, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25),
        (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 24),
    ],
)
def test_model_rejects_any_noncanonical_aux_tuple(
    bailing_module,
    monkeypatch: pytest.MonkeyPatch,
    wrong_layers: tuple[int, ...],
) -> None:
    with pytest.raises(RuntimeError, match="auxiliary layer tuple"):
        _run_tiny_model(bailing_module, monkeypatch, wrong_layers)


def test_causal_lm_exposes_and_enforces_exact_eagle3_contract(bailing_module) -> None:
    expected = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25)
    owner = SimpleNamespace(
        model=SimpleNamespace(aux_hidden_state_layers=()),
        _ling_tensor_parallel_size=1,
        _ling_pipeline_parallel_size=1,
        _ling_use_v2_model_runner=False,
    )

    causal_lm = bailing_module.BailingMoeV3ForCausalLM
    assert bailing_module.SupportsEagle3 in causal_lm.__mro__
    assert (
        causal_lm.get_eagle3_default_aux_hidden_state_layers(owner)
        == expected
    )
    causal_lm.set_aux_hidden_state_layers(owner, expected)
    assert owner.model.aux_hidden_state_layers == expected
    causal_lm.set_aux_hidden_state_layers(owner, ())
    assert owner.model.aux_hidden_state_layers == ()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("_ling_tensor_parallel_size", 2, "tensor parallel"),
        ("_ling_pipeline_parallel_size", 2, "pipeline parallel"),
        ("_ling_use_v2_model_runner", True, "V2 model runner"),
    ],
)
def test_extraction_rejects_parallel_or_runner_drift(
    bailing_module, field: str, value: object, message: str
) -> None:
    expected = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25)
    owner = SimpleNamespace(
        model=SimpleNamespace(aux_hidden_state_layers=()),
        _ling_tensor_parallel_size=1,
        _ling_pipeline_parallel_size=1,
        _ling_use_v2_model_runner=False,
    )
    setattr(owner, field, value)

    with pytest.raises(RuntimeError, match=message):
        bailing_module.BailingMoeV3ForCausalLM.set_aux_hidden_state_layers(
            owner, expected
        )


class _CopyEvent:
    def __init__(self, complete: bool) -> None:
        self.complete = complete

    def query(self) -> bool:
        return self.complete


class _RecordingFuture(Future):
    def __init__(self) -> None:
        super().__init__()
        self.result_calls = 0

    def result(self, timeout=None):
        self.result_calls += 1
        return super().result(timeout=timeout)


def _content_evidence(
    digest: str,
    *,
    dtype: str = "torch.bfloat16",
) -> dict[str, object]:
    return {
        "shape": [1],
        "dtype": dtype,
        "stride": [1],
        "storage_offset": 0,
        "nbytes": 2 if dtype == "torch.bfloat16" else 8,
        "sha256": digest,
    }


def _connector_state(*, event, future: Future | None, filename: str | None):
    req_id = "request-17"
    return req_id, SimpleNamespace(
        has_connector_metadata=lambda: False,
        _is_tp_rank_zero=True,
        _accumulated_finished_req_ids=set(),
        _req_copy_events={} if event is None else {req_id: event},
        _req_futures={} if future is None else {req_id: future},
        _req_future_filenames={} if filename is None else {req_id: filename},
        _completed_artifact_attestations=[],
        _lock_fds={},
    )


def test_dtoh_event_alone_never_marks_request_done(connector_module) -> None:
    future: Future = Future()
    req_id, connector = _connector_state(
        event=_CopyEvent(True),
        future=future,
        filename="/dev/shm/ling-router-teacher/request-17.safetensors",
    )

    get_finished = connector_module.ExampleHiddenStatesConnector.get_finished
    done_sending, done_recving = get_finished(connector, {req_id})

    assert done_sending is None
    assert done_recving is None
    assert connector._req_futures[req_id] is future
    assert req_id in connector._accumulated_finished_req_ids


def test_request_completes_only_after_future_result_succeeds(connector_module) -> None:
    future = _RecordingFuture()
    future.set_result(
        {
            "filename": "/dev/shm/ling-router-teacher/request-17.safetensors",
            "dtoh_wall_seconds": 0.025,
            "content_digest_wall_seconds": 0.050,
            "publish_wall_seconds": 0.125,
            "tensors": {
                "hidden_states": _content_evidence("a" * 64),
                "token_ids": _content_evidence("b" * 64, dtype="torch.int64"),
            },
        }
    )
    req_id, connector = _connector_state(
        event=_CopyEvent(True),
        future=future,
        filename="/dev/shm/ling-router-teacher/request-17.safetensors",
    )

    get_finished = connector_module.ExampleHiddenStatesConnector.get_finished
    done_sending, done_recving = get_finished(connector, {req_id})

    assert done_sending == {req_id}
    assert done_recving is None
    assert req_id not in connector._req_futures
    assert req_id not in connector._req_copy_events
    assert req_id not in connector._req_future_filenames
    assert future.result_calls == 1
    assert len(connector._completed_artifact_attestations) == 1
    assert connector._completed_artifact_attestations[0]["dtoh_wall_seconds"] == 0.025


def test_artifact_timings_are_consumed_once_with_exact_request_count(
    connector_module,
) -> None:
    entries = tuple(
        {
            "filename": f"/dev/shm/ling-router-teacher/request-{index}.safetensors",
            "dtoh_wall_seconds": 0.01 * index,
            "content_digest_wall_seconds": 0.02 * index,
            "publish_wall_seconds": 0.10 + 0.01 * index,
            "tensors": {
                "hidden_states": _content_evidence(f"{index:064x}"),
                "token_ids": _content_evidence(
                    f"{index + 4:064x}", dtype="torch.int64"
                ),
            },
        }
        for index in range(1, 5)
    )
    connector = SimpleNamespace(
        _completed_artifact_attestations=list(entries)
    )

    attestations = connector_module.ExampleHiddenStatesConnector.consume_ling_artifact_attestations(
        connector, expected_count=4
    )

    assert attestations == entries
    assert connector._completed_artifact_attestations == []
    with pytest.raises(RuntimeError, match="exactly 4"):
        connector_module.ExampleHiddenStatesConnector.consume_ling_artifact_attestations(
            connector, expected_count=4
        )


def test_write_worker_signs_dtoh_completion_and_publish_separately(
    connector_module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ticks = iter((0.0, 0.025, 0.025, 0.075, 0.075, 0.200))
    monkeypatch.setattr(connector_module.time, "perf_counter", lambda: next(ticks))
    published = []
    monkeypatch.setattr(
        connector_module,
        "_publish_safetensors_exclusive",
        lambda tensors, filename: published.append((tensors, filename)),
    )
    synchronized = []
    lock_fd = os.open(tmp_path / "artifact.lock", os.O_CREAT | os.O_WRONLY, 0o600)
    tensors = {
        "hidden_states": torch.ones((1, 13, 4), dtype=torch.bfloat16),
        "token_ids": torch.tensor([1], dtype=torch.int64),
    }

    timings = connector_module.ExampleHiddenStatesConnector._write_tensors(
        tensors,
        SimpleNamespace(synchronize=lambda: synchronized.append(True)),
        str(tmp_path / "artifact.safetensors"),
        lock_fd,
    )

    assert timings["filename"] == str(tmp_path / "artifact.safetensors")
    assert timings["dtoh_wall_seconds"] == pytest.approx(0.025)
    assert timings["content_digest_wall_seconds"] == pytest.approx(0.050)
    assert timings["publish_wall_seconds"] == pytest.approx(0.125)
    assert set(timings["tensors"]) == {"hidden_states", "token_ids"}
    assert synchronized == [True]
    assert published == [(tensors, str(tmp_path / "artifact.safetensors"))]
    with pytest.raises(OSError):
        os.fstat(lock_fd)


def test_artifact_content_attestation_is_zero_copy_and_byte_exact(
    connector_module,
) -> None:
    hidden = torch.arange(2 * 13 * 4, dtype=torch.float32).reshape(2, 13, 4).to(
        torch.bfloat16
    )
    token_ids = torch.tensor([7, 8], dtype=torch.int64)

    attestation = connector_module._tensor_content_attestation(
        {"hidden_states": hidden, "token_ids": token_ids}
    )

    assert set(attestation) == {"hidden_states", "token_ids"}
    hidden_evidence = attestation["hidden_states"]
    assert hidden_evidence["shape"] == [2, 13, 4]
    assert hidden_evidence["dtype"] == "torch.bfloat16"
    assert hidden_evidence["stride"] == [52, 4, 1]
    assert hidden_evidence["storage_offset"] == 0
    assert hidden_evidence["nbytes"] == hidden.numel() * hidden.element_size()
    expected = hashlib.sha256(
        memoryview(hidden.view(torch.uint8).reshape(-1).numpy())
    ).hexdigest()
    assert hidden_evidence["sha256"] == expected
    source = inspect.getsource(connector_module._tensor_content_attestation)
    assert ".tobytes(" not in source
    assert "memoryview(" in source

    hidden.view(torch.uint8).reshape(-1)[5] ^= 1
    corrupted = connector_module._tensor_content_attestation(
        {"hidden_states": hidden, "token_ids": token_ids}
    )
    assert corrupted["hidden_states"]["sha256"] != hidden_evidence["sha256"]


def test_artifact_content_attestation_rejects_noncontiguous_or_schema_drift(
    connector_module,
) -> None:
    hidden = torch.ones((2, 13, 4), dtype=torch.bfloat16)
    token_ids = torch.tensor([7, 8], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="schema"):
        connector_module._tensor_content_attestation({"hidden_states": hidden})
    with pytest.raises(RuntimeError, match="contract"):
        connector_module._tensor_content_attestation(
            {"hidden_states": hidden.transpose(1, 2), "token_ids": token_ids}
        )


def test_write_future_exception_is_synchronous_and_has_request_context(
    connector_module,
) -> None:
    future = _RecordingFuture()
    future.set_exception(OSError("disk full"))
    filename = "/dev/shm/ling-router-teacher/request-17.safetensors"
    req_id, connector = _connector_state(
        event=_CopyEvent(True), future=future, filename=filename
    )

    with pytest.raises(
        RuntimeError,
        match=f"{req_id}.*{filename}",
    ) as error:
        connector_module.ExampleHiddenStatesConnector.get_finished(
            connector, {req_id}
        )

    assert isinstance(error.value.__cause__, OSError)
    assert req_id in connector._req_futures
    assert future.result_calls == 1


@pytest.mark.parametrize(
    ("event", "future", "filename", "missing"),
    [
        (None, Future(), "output.safetensors", "DtoH event"),
        (_CopyEvent(True), None, "output.safetensors", "write future"),
        (_CopyEvent(True), Future(), None, "filename"),
    ],
)
def test_missing_completion_state_is_fatal(
    connector_module,
    event,
    future: Future | None,
    filename: str | None,
    missing: str,
) -> None:
    req_id, connector = _connector_state(
        event=event, future=future, filename=filename
    )

    with pytest.raises(RuntimeError, match=f"{req_id}.*{missing}"):
        connector_module.ExampleHiddenStatesConnector.get_finished(
            connector, {req_id}
        )


def test_write_worker_releases_exclusive_lock_after_real_save_failure(
    connector_module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    storage = tmp_path / "teacher"
    storage.mkdir(mode=0o700)
    monkeypatch.setattr(connector_module, "LING_STORAGE_PATH", str(storage))
    lock_path = storage / "output.safetensors.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    existing_output = storage / "output.safetensors"
    existing_output.write_bytes(b"occupied")
    existing_output.chmod(0o600)
    tensors = {
        "hidden_states": torch.ones((2, 13, 1536), dtype=torch.bfloat16),
        "token_ids": torch.tensor([1, 2]),
    }

    with pytest.raises(FileExistsError):
        connector_module.ExampleHiddenStatesConnector._write_tensors(
            tensors,
            SimpleNamespace(synchronize=lambda: None),
            str(existing_output),
            lock_fd,
        )
    with pytest.raises(OSError):
        os.fstat(lock_fd)


def test_exclusive_publisher_never_follows_existing_symlink(
    connector_module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    storage = tmp_path / "teacher"
    storage.mkdir(mode=0o700)
    monkeypatch.setattr(connector_module, "LING_STORAGE_PATH", str(storage))
    outside = tmp_path / "attacker-owned"
    outside.write_bytes(b"untouched")
    output = storage / "output.safetensors"
    output.symlink_to(outside)

    with pytest.raises(FileExistsError):
        connector_module._publish_safetensors_exclusive(
            {
                "hidden_states": torch.ones((1, 13, 4), dtype=torch.bfloat16),
                "token_ids": torch.tensor([7]),
            },
            str(output),
        )

    assert output.is_symlink()
    assert outside.read_bytes() == b"untouched"


def test_failed_publisher_does_not_unlink_replacement_inode(
    connector_module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    storage = tmp_path / "teacher"
    storage.mkdir(mode=0o700)
    monkeypatch.setattr(connector_module, "LING_STORAGE_PATH", str(storage))
    output = storage / "output.safetensors"

    def replace_then_fail(_descriptor, _tensors) -> None:
        output.unlink()
        output.write_bytes(b"attacker replacement")
        output.chmod(0o600)
        raise RuntimeError("injected write failure")

    monkeypatch.setattr(
        connector_module, "_write_safetensors_to_fd", replace_then_fail
    )
    with pytest.raises(RuntimeError, match="injected write failure"):
        connector_module._publish_safetensors_exclusive(
            {
                "hidden_states": torch.ones((1, 13, 4), dtype=torch.bfloat16),
                "token_ids": torch.tensor([7]),
            },
            str(output),
        )

    assert output.read_bytes() == b"attacker replacement"


def test_load_hidden_states_uses_real_safetensors_and_corruption_is_fatal(
    connector_module, tmp_path: Path
) -> None:
    output = tmp_path / "output.safetensors"
    lock = Path(f"{output}.lock")
    lock.touch()
    expected = {
        "hidden_states": torch.ones((2, 13, 1536), dtype=torch.bfloat16),
        "token_ids": torch.tensor([5, 8]),
    }
    save_file(expected, output)

    loaded = connector_module.load_hidden_states(str(output))

    assert torch.equal(loaded["hidden_states"], expected["hidden_states"])
    assert torch.equal(loaded["token_ids"], expected["token_ids"])
    output.write_bytes(b"corrupt")
    with pytest.raises(SafetensorError):
        connector_module.load_hidden_states(str(output))


def test_load_hidden_states_blocks_on_real_shared_lock_until_writer_releases(
    connector_module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output = tmp_path / "output.safetensors"
    lock = Path(f"{output}.lock")
    lock.touch()
    save_file(
        {
            "hidden_states": torch.ones(
                (2, 13, 1536), dtype=torch.bfloat16
            ),
            "token_ids": torch.tensor([3, 5]),
        },
        output,
    )
    writer_lock_fd = os.open(lock, os.O_WRONLY)
    fcntl.flock(writer_lock_fd, fcntl.LOCK_EX)
    real_flock = fcntl.flock
    reader_entered_flock = Event()

    def observed_flock(fd, operation):
        reader_entered_flock.set()
        return real_flock(fd, operation)

    monkeypatch.setattr(connector_module.fcntl, "flock", observed_flock)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            load_future = executor.submit(
                connector_module.load_hidden_states, str(output)
            )
            assert reader_entered_flock.wait(timeout=2)
            assert not load_future.done()
            real_flock(writer_lock_fd, fcntl.LOCK_UN)
            loaded = load_future.result(timeout=2)
    finally:
        os.close(writer_lock_fd)

    assert torch.equal(loaded["token_ids"], torch.tensor([3, 5]))


@pytest.mark.parametrize("path", [None, "", "/tmp", "/dev/shm/other"])
def test_storage_path_has_no_default_or_custom_fallback(
    connector_module, path
) -> None:
    with pytest.raises(RuntimeError, match="/dev/shm/ling-router-teacher"):
        connector_module._validate_ling_storage_path(path)


def test_storage_path_requires_existing_non_symlink_directory_and_624mib_free(
    connector_module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    expected_path = "/dev/shm/ling-router-teacher"
    directory = tmp_path / "directory"
    directory.mkdir()
    link = tmp_path / "link"
    link.symlink_to(directory, target_is_directory=True)
    link_stat = link.lstat()
    directory_stat = directory.lstat()

    monkeypatch.setattr(connector_module.os, "lstat", lambda _: link_stat)
    with pytest.raises(RuntimeError, match="non-symlink directory"):
        connector_module._validate_ling_storage_path(expected_path)

    monkeypatch.setattr(connector_module.os, "lstat", lambda _: directory_stat)
    monkeypatch.setattr(
        connector_module.shutil,
        "disk_usage",
        lambda _: SimpleNamespace(free=2 * 312 * 1024 * 1024 - 1),
    )
    with pytest.raises(RuntimeError, match="free space"):
        connector_module._validate_ling_storage_path(expected_path)

    monkeypatch.setattr(
        connector_module.shutil,
        "disk_usage",
        lambda _: SimpleNamespace(free=2 * 312 * 1024 * 1024),
    )
    assert connector_module._validate_ling_storage_path(expected_path) == expected_path


def test_storage_path_requires_owner_private_0700_directory(
    connector_module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    expected_path = "/dev/shm/ling-router-teacher"
    directory = tmp_path / "directory"
    directory.mkdir()
    directory.chmod(0o755)
    monkeypatch.setattr(connector_module.os, "lstat", lambda _: directory.lstat())
    monkeypatch.setattr(
        connector_module.shutil,
        "disk_usage",
        lambda _: SimpleNamespace(free=connector_module.LING_MIN_FREE_BYTES),
    )

    with pytest.raises(RuntimeError, match="owner-private"):
        connector_module._validate_ling_storage_path(expected_path)


def test_connector_publishes_safetensors_with_exclusive_nofollow_inode(
    connector_module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    storage = tmp_path / "teacher"
    storage.mkdir(mode=0o700)
    monkeypatch.setattr(connector_module, "LING_STORAGE_PATH", str(storage))
    output = storage / "request-a-1234abcd.safetensors"
    tensors = {
        "hidden_states": torch.ones((2, 13, 8), dtype=torch.bfloat16),
        "token_ids": torch.tensor([3, 5]),
    }

    connector_module._publish_safetensors_exclusive(tensors, str(output))

    metadata = output.lstat()
    assert stat.S_ISREG(metadata.st_mode)
    assert stat.S_IMODE(metadata.st_mode) == 0o600
    assert metadata.st_nlink == 1
    loaded = load_file(output, device="cpu")
    assert torch.equal(loaded["hidden_states"], tensors["hidden_states"])
    assert torch.equal(loaded["token_ids"], tensors["token_ids"])
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        connector_module._publish_safetensors_exclusive(tensors, str(output))
    assert output.read_bytes() == original


def test_connector_publisher_streams_header_and_tensor_buffers_without_aggregate_copy(
    connector_module,
) -> None:
    source = inspect.getsource(connector_module._publish_safetensors_exclusive)

    assert "_write_safetensors_to_fd" in source
    assert "save(tensors)" not in source
    assert "bytearray" not in source
    assert "os.writev" in inspect.getsource(connector_module._writev_all)


def test_connector_lock_publication_contract_is_exclusive_private_and_nofollow(
    connector_module,
) -> None:
    source = inspect.getsource(
        connector_module.ExampleHiddenStatesConnector.wait_for_save
    )
    assert "os.O_EXCL" in source
    assert "os.O_NOFOLLOW" in source
    assert "0o600" in source
    assert "os.O_TRUNC" not in source


def test_storage_path_requires_the_exact_directory_to_already_exist(
    connector_module, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(_):
        raise FileNotFoundError("missing")

    monkeypatch.setattr(connector_module.os, "lstat", missing)
    with pytest.raises(RuntimeError, match="existing non-symlink directory"):
        connector_module._validate_ling_storage_path(
            "/dev/shm/ling-router-teacher"
        )


def test_custom_request_filename_is_rejected_instead_of_ignored(
    connector_module,
) -> None:
    connector = SimpleNamespace(
        _pending_saves={},
        _storage_path="/dev/shm/ling-router-teacher",
        _request_filenames={},
    )
    request = SimpleNamespace(
        req_id="request-17",
        sampling_params=SimpleNamespace(
            extra_args={
                "kv_transfer_params": {"hidden_states_path": "/tmp/output"}
            }
        ),
    )
    scheduler_output = SimpleNamespace(scheduled_new_reqs=[request])

    with pytest.raises(RuntimeError, match="custom hidden_states_path"):
        connector_module.ExampleHiddenStatesConnector.build_connector_meta(
            connector, scheduler_output
        )


def test_nonzero_tp_rank_is_fatal(connector_module) -> None:
    with pytest.raises(RuntimeError, match="TP rank zero"):
        connector_module._require_ling_tp_rank_zero(1)


@pytest.mark.parametrize("drift", [False, None, 1, "true"])
def test_packed_cross_layer_cache_requires_literal_true(
    connector_module,
    drift,
) -> None:
    with pytest.raises(RuntimeError, match="packed cross-layer blocks"):
        connector_module._require_ling_packed_cache(drift)
    connector_module._require_ling_packed_cache(True)


def test_request_id_cannot_escape_strict_storage_directory(connector_module) -> None:
    with pytest.raises(RuntimeError, match="request ID"):
        connector_module._validate_ling_output_filename(
            "../escape",
            "/dev/shm/ling-router-teacher/../escape.safetensors",
        )


@pytest.mark.cuda
def test_patch_targets_and_shared_checkout_have_one_strict_lifecycle_state(
    patched_vllm_tree: Path,
) -> None:
    target_lines = subprocess.run(
        ["git", "apply", "--numstat", str(PATCH.resolve())],
        cwd=VLLM_SOURCE,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    patch_targets = {Path(line.split("\t", 2)[2]) for line in target_lines}
    assert patch_targets == set(PREIMAGES)
    current_head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=VLLM_SOURCE,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert current_head == VLLM_COMMIT
    allowed_dirty_hash = (
        "b9e6be351509b7a05a0411338f25763a23315d3fef821c9476766b14e386f732"
    )
    assert _sha256(VLLM_SOURCE / "requirements/cuda.txt") == allowed_dirty_hash

    current_hashes = {
        relative: _sha256(VLLM_SOURCE / relative) for relative in PREIMAGES
    }
    postimages = {
        relative: _sha256(patched_vllm_tree / relative) for relative in PREIMAGES
    }
    predecessor_patch = REPO_ROOT / "patches/vllm_bailing_moe_v3_taps_v35.patch"
    predecessor_lines = subprocess.run(
        ["git", "apply", "--numstat", str(predecessor_patch)],
        cwd=VLLM_SOURCE,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    predecessor_targets = {
        Path(line.split("\t", 2)[2]) for line in predecessor_lines
    }
    from install_ling_runtime import _expected_patch_postimages

    predecessor_changed = _expected_patch_postimages(
        VLLM_SOURCE,
        predecessor_patch,
        expected_head=VLLM_COMMIT,
        preimage_hashes={
            relative.as_posix(): PREIMAGES[relative]
            for relative in predecessor_targets
        },
    )
    predecessor_postimages = dict(PREIMAGES)
    predecessor_postimages.update(
        {Path(relative): digest for relative, digest in predecessor_changed.items()}
    )
    if current_hashes == PREIMAGES:
        expected_dirty = {" M requirements/cuda.txt"}
    elif current_hashes == predecessor_postimages:
        expected_dirty = {
            " M requirements/cuda.txt",
            *(f" M {relative.as_posix()}" for relative in predecessor_targets),
        }
    elif current_hashes == postimages:
        expected_dirty = {
            " M requirements/cuda.txt",
            *(f" M {relative.as_posix()}" for relative in PREIMAGES),
        }
        validation = subprocess.run(
            [
                str(SHARED_PYTHON),
                "-c",
                (
                    "from ling_contract import load_config, validate_runtime; "
                    "from pathlib import Path; "
                    f"config = load_config(Path({str(CONFIG_PATH)!r})); "
                    "validate_runtime(config, "
                    "require_cuda=True)"
                ),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert validation.returncode == 0, (
            "postinstall vLLM state requires a valid runtime receipt:\n"
            f"stdout:\n{validation.stdout}\nstderr:\n{validation.stderr}"
        )
    else:
        pytest.fail(
            "shared vLLM patch target state drift: expected all exact "
            f"preimages or all exact postimages, got {current_hashes!r}"
        )

    actual_dirty = set(
        subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=VLLM_SOURCE,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
    )
    assert actual_dirty == expected_dirty
