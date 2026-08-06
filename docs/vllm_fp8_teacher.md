# vLLM FP8 teacher runtime

This repository pins vLLM `v0.26.0` at `reference/vllm` and installs its official
binary wheel into `.venv-vllm`. The existing `.venv`, dependency lock, llama.cpp
submodule, and llama.cpp teacher path remain independent.

## Install and verify the binary runtime

From the repository root:

```bash
.venv/bin/python install_vllm_binary.py
```

The installer has one package command:

```bash
uv pip install --python .venv-vllm/bin/python vllm==0.26.0 --torch-backend=auto
```

It exits nonzero on any wheel, import, CUDA, GPU, driver, package-path, or
isolation mismatch. It does not build from source and does not select a CPU
runtime. A successful run writes `cache/vllm/runtime.json`.

The validated host/runtime pair is:

- NVIDIA RTX 6000 Ada Generation, compute capability 8.9, driver 610.43.03
- Python 3.10 in `.venv-vllm`
- vLLM 0.26.0
- Torch 2.11.0+cu130

## Run the FP8 hidden-state smoke test

```bash
.venv-vllm/bin/python smoke_vllm_fp8_hidden.py
```

The smoke test downloads only
`RedHatAI/Qwen2.5-0.5B-FP8-dynamic` at immutable revision
`fb2c26b7b486f5ff9c810b225c810d826898c923`. It then verifies all of the
following before returning success:

- compressed-tensors static FP8 weights and dynamic per-token FP8 activations;
- CUDA execution on the RTX 6000 Ada with no CPU offload;
- 96 `CompressedTensorsW8A8Fp8` linear modules using
  `CutlassFP8ScaledMMLinearKernel` and `torch.float8_e4m3fn` weights;
- no `CompressedTensorsW8A16Fp8` fallback;
- hidden extraction from layers `[1, 12, 24]` with chunked prefill disabled;
- exact prompt-token alignment, shape `[12, 3, 896]`, BF16 dtype, and finite
  values on two real inference runs.

Success details are written atomically to `cache/vllm/smoke.json`. Both cache
receipts and the downloaded checkpoint live below the ignored `cache/vllm/`
tree.

The host currently uses GCC 16, while CUDA 13.1 `nvcc` accepts GCC versions up
to 15 for FlashInfer sampling JIT. The smoke test explicitly sets
`VLLM_USE_FLASHINFER_SAMPLER=0` and records that choice in its receipt. Sampling
uses vLLM's PyTorch-native path; FP8 linear execution remains the selected
Cutlass W8A8 kernel. The script does not pass `-allow-unsupported-compiler`.

## Scope

This increment proves the isolated runtime, W8A8 FP8 execution, and selected
hidden-layer extraction with a small checkpoint. It does not download or
quantize Gemma 4 26B-A4B, and it does not modify the current llama.cpp route.
Failures are terminal and printed directly; there are no source-build, CPU,
W8A16, or precision fallbacks.
