# vLLM FP8 Teacher Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an isolated vLLM v0.26.0 binary runtime and prove W8A8 FP8 inference plus selected-layer hidden-state extraction on the RTX 6000 Ada without changing the llama.cpp route.

**Architecture:** Pin upstream vLLM v0.26.0 as `reference/vllm`, install the official release wheel into `.venv-vllm`, and keep Project01's `.venv`, lockfile, and llama.cpp submodule untouched. A strict smoke-test program loads the pinned 0.5B W8A8 FP8 checkpoint, validates its quantization metadata and Ada device identity, runs CUDA inference, extracts selected hidden layers to safetensors, and terminates on every fallback or mismatch.

**Tech Stack:** Git submodules, Python 3.10, uv, vLLM 0.26.0 official CUDA wheel, PyTorch CUDA, Hugging Face safetensors, pytest.

## Global Constraints

- The existing llama.cpp CUDA teacher remains the default and unchanged.
- Use `reference/vllm` at official tag `v0.26.0`.
- Use isolated `.venv-vllm`; do not modify `.venv`, `pyproject.toml`, or `uv.lock`.
- Install only the official vLLM v0.26.0 binary wheel selected by `uv --torch-backend=auto` for driver 610.43.03.
- If wheel installation fails, stop; do not build from source or install a CPU backend.
- Smoke model is `RedHatAI/Qwen2.5-0.5B-FP8-dynamic` at revision `fb2c26b7b486f5ff9c810b225c810d826898c923`.
- Required device is `NVIDIA RTX 6000 Ada Generation`, compute capability `(8, 9)`.
- Disable chunked prefill during hidden-state extraction.
- Do not download or quantize Gemma 4 26B-A4B in this increment.
- Any ambiguous fallback is a fatal nonzero exit.

---

### Task 1: Pin vLLM and isolate its environment

**Files:**
- Modify: `.gitmodules`
- Modify: `.gitignore`
- Create: `reference/vllm/` as a Git submodule at tag `v0.26.0`
- Create: `tests/test_vllm_runtime_contract.py`

**Interfaces:**
- Consumes: official upstream URL `https://github.com/vllm-project/vllm.git`.
- Produces: `reference/vllm` pinned to the v0.26.0 commit and ignored local path `.venv-vllm/`.

- [ ] **Step 1: Write the failing repository-contract test**

```python
def test_vllm_submodule_and_environment_contract():
    modules = Path(".gitmodules").read_text()
    assert "path = reference/vllm" in modules
    assert "url = https://github.com/vllm-project/vllm.git" in modules
    assert ".venv-vllm/" in Path(".gitignore").read_text().splitlines()
```

- [ ] **Step 2: Run the test and verify it fails**

Run: `.venv/bin/pytest tests/test_vllm_runtime_contract.py -v`

Expected: FAIL because the vLLM submodule and ignore entry do not exist.

- [ ] **Step 3: Add the submodule and ignore entry**

Run:

```bash
git submodule add https://github.com/vllm-project/vllm.git reference/vllm
git -C reference/vllm checkout v0.26.0
```

Add the exact line `.venv-vllm/` to `.gitignore`. Verify `git -C reference/vllm describe --tags --exact-match` prints `v0.26.0`.

- [ ] **Step 4: Run the repository-contract test**

Run: `.venv/bin/pytest tests/test_vllm_runtime_contract.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the isolated source pin**

```bash
git add .gitmodules .gitignore reference/vllm tests/test_vllm_runtime_contract.py
git commit -m "Add isolated vLLM source pin"
```

### Task 2: Install and verify the official binary wheel

**Files:**
- Create: `install_vllm_binary.py`
- Modify: `tests/test_vllm_runtime_contract.py`

**Interfaces:**
- Consumes: repository root, `uv`, `nvidia-smi`, driver `610.43.03`, Python `3.10`, vLLM version `0.26.0`.
- Produces: `.venv-vllm/bin/python` containing vLLM 0.26.0 and a machine-readable `cache/vllm/runtime.json` receipt.

- [ ] **Step 1: Add failing unit tests for strict command construction and receipt validation**

```python
def test_install_command_targets_only_vllm_environment():
    command = build_install_command(Path(".venv-vllm/bin/python"))
    assert command == [
        "uv", "pip", "install", "--python", ".venv-vllm/bin/python",
        "vllm==0.26.0", "--torch-backend=auto",
    ]

def test_validate_runtime_rejects_cpu():
    with pytest.raises(RuntimeError, match="CUDA"):
        validate_runtime({"cuda_available": False})
```

- [ ] **Step 2: Run the focused tests and verify they fail**

Run: `.venv/bin/pytest tests/test_vllm_runtime_contract.py -v`

Expected: FAIL because `install_vllm_binary` does not exist.

- [ ] **Step 3: Implement the installer with fatal checks**

`install_vllm_binary.py` must:

- resolve the repository root from `__file__`;
- record SHA-256 for `pyproject.toml` and `uv.lock`, `.venv` package versions, and the llama.cpp submodule commit;
- require the exact Ada GPU name, compute capability 8.9, and driver 610.43.03;
- create `.venv-vllm` using `uv venv --python 3.10 --seed .venv-vllm`;
- install exactly `vllm==0.26.0` with the command asserted above;
- import vLLM and Torch using `.venv-vllm/bin/python` and require vLLM 0.26.0, CUDA availability, Ada identity, and capability 8.9;
- reject package paths under `.venv/`;
- recheck the Project01 hashes, versions, and llama.cpp commit;
- atomically write `cache/vllm/runtime.json` only after every check passes.

All subprocess calls use `check=True`; caught failures are printed with the failed command and re-raised. No alternate install command exists.

- [ ] **Step 4: Run the unit tests**

Run: `.venv/bin/pytest tests/test_vllm_runtime_contract.py -v`

Expected: PASS.

- [ ] **Step 5: Run the binary installation**

Run: `.venv/bin/python install_vllm_binary.py`

Expected: `.venv-vllm/bin/python` imports vLLM 0.26.0 and Torch sees the RTX 6000 Ada. Any wheel or driver error stops the task here.

- [ ] **Step 6: Commit the reproducible installer**

```bash
git add install_vllm_binary.py tests/test_vllm_runtime_contract.py
git commit -m "Add strict vLLM binary installer"
```

### Task 3: Prove W8A8 FP8 and hidden-state extraction

**Files:**
- Create: `smoke_vllm_fp8_hidden.py`
- Create: `tests/test_smoke_vllm_fp8_hidden.py`
- Create: `docs/vllm_fp8_teacher.md`

**Interfaces:**
- Consumes: `.venv-vllm`, pinned smoke-model ID/revision, vLLM `LLM`, `SamplingParams`, `KVTransferConfig`, and `ExampleHiddenStatesConnector`.
- Produces: `cache/vllm/smoke.json` plus temporary safetensors hidden-state output; exits zero only after genuine CUDA W8A8 execution and selected-layer extraction.

- [ ] **Step 1: Write failing pure-validation tests**

```python
def test_validate_fp8_config_requires_weights_and_dynamic_activations():
    validate_fp8_config(valid_compressed_tensors_config())
    with pytest.raises(RuntimeError, match="activation"):
        validate_fp8_config(weight_only_config())

def test_validate_hidden_artifact_checks_alignment_and_shape():
    validate_hidden_artifact(
        token_ids=torch.tensor([1, 2, 3]),
        hidden_states=torch.ones(3, 3, 896, dtype=torch.bfloat16),
        expected_layer_count=3,
        expected_token_ids=[1, 2, 3],
    )
```

- [ ] **Step 2: Run the focused tests and verify they fail**

Run: `.venv/bin/pytest tests/test_smoke_vllm_fp8_hidden.py -v`

Expected: FAIL because `smoke_vllm_fp8_hidden` does not exist.

- [ ] **Step 3: Implement strict metadata and artifact validators**

Create pure functions:

```python
def validate_fp8_config(config: dict[str, object]) -> None:
    quant = config.get("quantization_config")
    if not isinstance(quant, dict) or quant.get("quant_method") != "compressed-tensors":
        raise RuntimeError("checkpoint must use compressed-tensors quantization")
    groups = quant.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        raise RuntimeError("checkpoint has no compressed-tensors config groups")
    for name, group in groups.items():
        weights = group.get("weights")
        activations = group.get("input_activations")
        if weights.get("num_bits") != 8 or weights.get("type") != "float":
            raise RuntimeError(f"{name} weights are not FP8")
        if (
            activations.get("num_bits") != 8
            or activations.get("type") != "float"
            or activations.get("dynamic") is not True
        ):
            raise RuntimeError(f"{name} input activation is not dynamic FP8")

def validate_hidden_artifact(
    token_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    expected_layer_count: int,
    expected_token_ids: list[int],
) -> None:
    if token_ids.tolist() != expected_token_ids:
        raise RuntimeError("hidden-state token IDs do not match the prompt")
    expected_shape = (len(expected_token_ids), expected_layer_count, 896)
    if tuple(hidden_states.shape) != expected_shape:
        raise RuntimeError(
            f"hidden-state shape {tuple(hidden_states.shape)} != {expected_shape}"
        )
    if hidden_states.dtype != torch.bfloat16:
        raise RuntimeError(f"hidden-state dtype must be bfloat16, got {hidden_states.dtype}")
    if not torch.isfinite(hidden_states).all().item():
        raise RuntimeError("hidden states contain non-finite values")
```

They require compressed-tensors FP8 weights, dynamic FP8 input activations, BF16 hidden output,
finite values, exact token alignment, rank 3, three extracted layers, and hidden size 896.

- [ ] **Step 4: Implement the live smoke test**

The program must:

- require execution by `.venv-vllm/bin/python`;
- download only the pinned 0.5B model revision into the ignored Hugging Face cache;
- validate the checkpoint quantization config before engine creation;
- instantiate vLLM on CUDA with `enable_chunked_prefill=False`, no CPU offload, and extracted layer IDs `[1, 12, 24]`;
- request one output token so a real model execution occurs;
- load the generated safetensors through `ExampleHiddenStatesConnector`;
- validate token IDs, BF16 dtype, finite values, and shape `[num_prompt_tokens, 3, 896]`;
- call `LLM.collective_rpc(inspect_fp8_schemes)`, where the callback walks
  `worker.model_runner.model.modules()` and returns every attached `module.scheme` class name;
  require at least one scheme and require the set to contain
  `CompressedTensorsW8A8Fp8` while excluding `CompressedTensorsW8A16Fp8`;
- execute the same prompt twice and require equal shapes and finite values;
- atomically publish `cache/vllm/smoke.json` with versions, device, model revision, quantization scheme, selected layers, shapes, dtypes, and elapsed timings.

- [ ] **Step 5: Run pure unit tests**

Run: `.venv/bin/pytest tests/test_smoke_vllm_fp8_hidden.py -v`

Expected: PASS without downloading a model.

- [ ] **Step 6: Run the GPU smoke test**

Run: `.venv-vllm/bin/python smoke_vllm_fp8_hidden.py`

Expected: PASS with `cache/vllm/smoke.json`; any model, FP8, kernel, hidden-state, dtype, or CUDA mismatch exits nonzero.

- [ ] **Step 7: Verify llama.cpp isolation**

Run:

```bash
.venv/bin/pytest tests/test_llama_cpp_gemma4_teacher.py -q
git diff --exit-code -- pyproject.toml uv.lock
git -C reference/llama.cpp rev-parse HEAD
```

Expected: unit tests pass, dependency files have no diff, and llama.cpp remains at `6ee0f65793da4bca2301826f70383aef2da60345`.

- [ ] **Step 8: Document and commit the smoke path**

Document the exact install/smoke commands, artifact paths, known limitation that the full Gemma
teacher is not downloaded, and fatal failure policy.

```bash
git add smoke_vllm_fp8_hidden.py tests/test_smoke_vllm_fp8_hidden.py docs/vllm_fp8_teacher.md
git commit -m "Verify vLLM FP8 hidden extraction"
```
