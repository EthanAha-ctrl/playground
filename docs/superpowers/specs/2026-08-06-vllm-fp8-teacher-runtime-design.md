# vLLM FP8 Teacher Runtime Design

## Goal

Add vLLM as an isolated, optional teacher runtime for experiments on the RTX 6000 Ada.
The existing llama.cpp CUDA teacher remains the default and its source, build, environment,
entry points, tests, and artifacts remain unchanged.

This first increment installs vLLM and proves a small-model GPU FP8 and hidden-state extraction
path. It does not integrate vLLM into Project01 training, download the full Gemma 4 26B-A4B
checkpoint, quantize any model, or convert the existing Q4 GGUF.

## Considered approaches

### Install vLLM into the existing `.venv`

Rejected. vLLM has tight Torch, CUDA, Triton, and Transformers constraints. Resolving those
dependencies in the Project01 environment could change the behavior of the established
llama.cpp-to-PyTorch CUDA hidden-state path.

### Use an isolated `.venv-vllm` and an official binary wheel

Selected. The repository keeps its existing `.venv`; vLLM receives a separate environment.
The vLLM source checkout is pinned as `reference/vllm`, while compiled extension code comes
from the official wheel whenever a compatible wheel exists.

### Build vLLM from source

Excluded from this increment. If no compatible official wheel exists, installation stops with
the exact compatibility or package-resolution error. It must not start a source build, install
a CPU package, select another CUDA target, or mutate the existing environment.

## Repository layout

```text
reference/
  llama.cpp/       # existing submodule; unchanged
  minimind/        # existing submodule; unchanged
  modded-nanogpt/  # existing submodule; unchanged
  vllm/            # new upstream vLLM submodule

.venv/             # existing Project01 environment; unchanged
.venv-vllm/        # new local vLLM environment; ignored by Git
```

The new submodule uses the official `https://github.com/vllm-project/vllm.git` repository and
is pinned to the release corresponding exactly to the installed wheel. A moving `main` commit
and a wheel from another release are forbidden.

## Installation policy

1. Detect the host NVIDIA driver, GPU model, compute capability, operating system, Python ABI,
   and the CUDA/PyTorch combination required by the selected vLLM release.
2. Select an official vLLM release that provides all required features:
   - NVIDIA Ada W8A8 FP8 execution;
   - Gemma 4 architecture support;
   - selected-layer hidden-state extraction;
   - a binary wheel compatible with the host driver.
3. Create `.venv-vllm` with a supported Python version. Do not modify `.venv`.
4. Install the release wheel and its dependencies into `.venv-vllm` only.
5. Pin `reference/vllm` to the exact matching release tag and record the resolved versions.

The wheel may carry a CUDA runtime newer than the locally installed toolkit when the host
driver officially supports it. Compatibility is established by importing vLLM and executing
GPU kernels, not by comparing version strings alone.

## Smoke-test contract

Use a small, openly accessible causal language model that can be loaded on one RTX 6000 Ada.
The smoke-test model is test data only; it does not change the Project01 teacher model contract.

The test must prove all of the following:

1. `.venv-vllm` imports vLLM and Torch without loading packages from `.venv`.
2. Torch sees the RTX 6000 Ada with compute capability 8.9.
3. vLLM initializes a CUDA engine with CPU execution and CPU offload disabled.
4. The model executes a real W8A8 FP8 matrix-multiplication path. A configuration label alone
   is insufficient; runtime logs/configuration and an executed CUDA inference must identify the
   active quantization and kernel path.
5. Hidden-state extraction returns explicitly selected transformer layers for all prompt
   tokens, along with matching token IDs.
6. The hidden-state artifact preserves its tensor dtype and has the expected
   `[num_tokens, num_extracted_layers, hidden_size]` shape.
7. A second run produces token IDs and hidden states with identical shapes and finite values.

The test disables chunked prefill because vLLM hidden-state extraction currently declares it
incompatible. Artifacts use a temporary directory or a repository-ignored test directory and
must not be committed.

## Failure behavior

Every unsupported or ambiguous state is fatal and visible:

- no compatible official wheel;
- wheel download or dependency resolution failure;
- driver/runtime incompatibility;
- GPU unavailable or compute capability differs from 8.9;
- model download or authorization failure;
- requested model architecture unsupported;
- FP8 request falling back to BF16, FP16, weight-only FP8, CPU, or an unidentified kernel;
- hidden-state extraction unavailable, missing layers, wrong token alignment, wrong shape,
  non-finite values, or unexpected dtype.

There is no automatic source build, CPU path, alternate quantization, alternate model,
alternate CUDA wheel, or llama.cpp replacement. Failure leaves the existing llama.cpp route
usable and reports the failed command and reason.

## Verification of isolation

Before and after installation:

- capture the existing `.venv` Python, Torch, CUDA-runtime, Transformers, and lockfile state;
- verify `pyproject.toml` and `uv.lock` did not change;
- verify existing llama.cpp submodule commit did not change;
- run the existing fast llama.cpp teacher unit tests that do not require a GPU;
- confirm the new smoke test invokes `.venv-vllm/bin/python` explicitly.

The implementation must avoid touching the user's unrelated uncommitted work. Only the vLLM
submodule registration, repository ignore/configuration needed for the isolated environment,
the smoke test, and its documentation are in scope.

## Acceptance criteria

The increment passes when:

- `reference/vllm` is a pinned official submodule matching the installed wheel release;
- `.venv-vllm` contains the official binary installation;
- the existing `.venv`, Project01 dependency files, llama.cpp submodule, and llama.cpp runtime
  remain unchanged;
- a real RTX 6000 Ada inference proves W8A8 FP8 execution;
- selected-layer, prompt-token-aligned hidden states are extracted successfully;
- the smoke test exits nonzero on every prohibited fallback.

If any acceptance criterion cannot be demonstrated, the task reports a failed or blocked state
and does not claim installation or FP8 validation succeeded.
