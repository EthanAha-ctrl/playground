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
PREIMAGES = {
    MODEL_PATH: "da00743087b350e5c9f734df7f957e5d19c3309362587e4868914612d55c4aa9",
    CONNECTOR_PATH: "f7addcd445c0e55581d475beba99351f67d1539608ff73d1d5b158db84f160a7",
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
