# Project01 Student GGUF Export Design

Date: 2026-08-11

## Goal

Export a Project01 full-width student checkpoint as an unquantized GGUF that the checked-in
`reference/llama.cpp` Gemma 4 runtime can execute, then validate the graph with full-vocabulary
raw-logit parity against the PyTorch student. Generated text quality is outside this test because the
available checkpoint is under-trained.

## Runtime representation

The exported model uses GGUF architecture `gemma4` and contains 16 physical transformer blocks.
Student blocks 0 through 13 map directly to the llama.cpp dense Gemma 4 graph. Student tail blocks
14 and 15 retain the teacher shared-FFN path, shared-path RMSNorm, post-merge RMSNorm, and layer
output scale. They select llama.cpp's existing Gemma 4 MoE graph with one zero-valued routed expert;
the dummy routed branch contributes exactly zero and exists only as an export/runtime compatibility
encoding. The PyTorch student continues to contain no router or routed expert.

The frozen teacher token embedding and frozen final RMSNorm are included in GGUF. The output tensor
is omitted so llama.cpp ties the LM head to the token embedding. Tokenizer arrays, special-token IDs,
chat template, and tokenizer behavior metadata are copied losslessly from the teacher GGUF.

The first parity artifact stores all learned and frozen tensors without lossy quantization. Later
Q8/Q6/Q4 conversion is separate work and must not be mixed into graph validation.

## Failure policy

The exporter validates every metadata value, source tensor name, shape, dtype, and finite-value
condition before publishing the output file. It writes through a temporary path and atomically
renames only after GGUF completion. Missing or unexpected checkpoint fields, tokenizer metadata,
llama.cpp tensor requirements, and numerical parity failures terminate loudly. There is no fallback
to another architecture, reduced context, partial tokenizer, or generated-text inspection.

## Numerical validation

A small C++ probe loads the exported GGUF through llama.cpp, evaluates caller-supplied token IDs, and
writes the complete final-position FP32 logits. The Python parity driver casts the same BF16
checkpoint tensors to FP32, uses a small eager causal-attention reference for the fixed short input,
and compares all 262,144 post-softcap logits. Matching FP32 execution isolates the exported graph
and tensor mapping from BF16 CUDA versus F32 CPU numerical drift. The report records the reference
dtype and attention implementation plus cosine similarity, RMSE, normalized RMSE, maximum absolute
error, top-1 IDs, and top-k overlap. Acceptance is based on the full logit vectors; generation
semantics are not used as evidence.

The first implementation targets cosine similarity at least 0.9999 and normalized RMSE at most
0.01. A top-1 mismatch is reported but does not independently fail when nearly tied logits exchange
order. If these thresholds fail, implementation stops with the measured errors and no silent
fallback.

The validated checkpoint produced cosine similarity `0.9999980845`, normalized RMSE `0.0019582`,
identical top-1, and `10/10` top-10 overlap for fixed token IDs
`[2, 818, 5279, 529, 7001, 563]`. A separate BF16-CUDA versus F32-CPU diagnostic produced cosine
`0.9987882451` and normalized RMSE `0.0496337`; it is retained as execution-precision evidence and
does not measure GGUF graph fidelity.

## Commands

Build the local logits probe with the checked-in llama.cpp:

```bash
cmake -S tools -B /tmp/project01-gguf-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DPROJECT01_GGML_CUDA=OFF \
  -DGGML_BACKEND_DL=OFF
cmake --build /tmp/project01-gguf-build --target project01-gguf-logits -j 12
```

Export and verify without environment variables:

```bash
source .venv/bin/activate
python export_project01_student_gguf.py
python verify_project01_student_gguf_parity.py \
  --probe /tmp/project01-gguf-build/project01-gguf-logits \
  --report artifacts/project01/student_full_random_pre_final_norm_mse_cosine_50m_78948d8/gguf/parity.json
```

The CUDA probe build is opt-in through `-DPROJECT01_GGML_CUDA=ON` and fails during configuration or
compilation when the host compiler/CUDA toolkit combination is unsupported. It has no CPU fallback.
