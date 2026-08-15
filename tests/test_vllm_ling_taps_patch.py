from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import torch
from safetensors import SafetensorError
from safetensors.torch import save_file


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
PREIMAGES = {
    MODEL_PATH: "da00743087b350e5c9f734df7f957e5d19c3309362587e4868914612d55c4aa9",
    CONNECTOR_PATH: "f7addcd445c0e55581d475beba99351f67d1539608ff73d1d5b158db84f160a7",
    KV_CACHE_UTILS_PATH: "7789a6c9f1f0663f2d0a199909ee9699d045c08782cd7f9c978ad0d6ed0ac7da",
    ATTN_UTILS_PATH: "5f889b6694eb83cdfa1f2d099e646e2c985d5213a68168edc821038de58946a0",
    GPU_MODEL_RUNNER_PATH: "36dc040b14a00ee787243082f6596f33fb631f89ed85acf06e1822a531d55c9a",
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


def test_model_returns_exact_ordered_distinct_bf16_taps_and_fused_sentinel(
    bailing_module, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_layers = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25)

    model, result = _run_tiny_model(bailing_module, monkeypatch, expected_layers)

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
    bailing_module, drift: str, message: str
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

    with pytest.raises(RuntimeError, match=message):
        bailing_module._validate_ling_aux_hidden_states(
            states,
            torch.tensor([0, 1]),
            1536,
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


def _connector_state(*, event, future: Future | None, filename: str | None):
    req_id = "request-17"
    return req_id, SimpleNamespace(
        has_connector_metadata=lambda: False,
        _is_tp_rank_zero=True,
        _accumulated_finished_req_ids=set(),
        _req_copy_events={} if event is None else {req_id: event},
        _req_futures={} if future is None else {req_id: future},
        _req_future_filenames={} if filename is None else {req_id: filename},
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
    future.set_result(None)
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
    connector_module, tmp_path: Path
) -> None:
    lock_path = tmp_path / "output.safetensors.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    missing_parent_output = tmp_path / "missing" / "output.safetensors"
    tensors = {
        "hidden_states": torch.ones((2, 13, 1536), dtype=torch.bfloat16),
        "token_ids": torch.tensor([1, 2]),
    }

    with pytest.raises(SafetensorError):
        connector_module.ExampleHiddenStatesConnector._write_tensors(
            tensors,
            SimpleNamespace(synchronize=lambda: None),
            str(missing_parent_output),
            lock_fd,
        )
    with pytest.raises(OSError):
        os.fstat(lock_fd)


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
    if current_hashes == PREIMAGES:
        expected_dirty = {" M requirements/cuda.txt"}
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
