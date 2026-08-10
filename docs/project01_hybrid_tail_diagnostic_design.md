# Project01 Student-Prefix / Teacher-Tail Hybrid Diagnostic

Date: 2026-08-10
Status: implemented; failed on student hidden14; tail-only training halted

## 1. Purpose

Determine whether the completed student's first 14 semantic stages already produce a representation
that the original teacher tail can use for normal generation. The diagnostic runs before any
tail-only retraining.

The experiment connects:

```text
student blocks 1–14
→ student hidden14
→ teacher layer 29
→ teacher layer 30
→ teacher final RMSNorm
→ teacher vocabulary projection
```

Teacher layers 29 and 30 retain their original shared FFNs, routers, routed experts, attention,
normalization, and quantized GGUF weights.

## 2. Selected implementation

The diagnostic uses the complete llama.cpp teacher runtime. llama.cpp still computes teacher layers
1–28. At the synchronized `l_out-27` graph node, the wrapper overwrites teacher layer 28 output with
student hidden14 on CUDA. Teacher layers 29 and 30 then consume the injected student representation.

This design intentionally wastes the teacher layers 1–28 computation. It minimizes code changes,
keeps the original quantized teacher tail and KV-cache implementation, and avoids rebuilding the
Gemma 4 MoE tail in another runtime.

The following alternatives are rejected:

1. Build a llama.cpp graph containing only teacher layers 29 and 30. This requires invasive changes
   to the llama.cpp model graph builder.
2. Read the last two layers from GGUF and reimplement the quantized Gemma 4 MoE tail in PyTorch. This
   duplicates Q4 kernels, routing, attention, and KV-cache behavior and introduces avoidable numerical
   differences.

## 3. Student checkpoint contract

The input checkpoint is:

```text
artifacts/project01/student_full_width_100m/checkpoints/short-complete.pt
```

The diagnostic strictly loads completed student blocks 1–14 from the checkpoint. The old student
layer 15 and old final RMSNorm do not participate. The loader must enumerate the only permitted
ignored checkpoint keys and terminate on every missing prefix key, unexpected prefix key, dtype
mismatch, or shape mismatch. No checkpoint-loading fallback is allowed.

The student prefix uses the frozen teacher embedding table and preserves the existing token IDs,
positions, RoPE, document boundaries, and attention semantics. It exposes hidden14 before either of
the newly designed student tail blocks is evaluated.

## 4. CUDA injection contract

The llama.cpp callback identifies tensor `l_out-27`, which is teacher layer 28 output and teacher
layer 29 input. The callback requests a scheduler boundary at that node. After llama.cpp synchronizes
the CUDA backend, the callback copies the supplied student hidden14 over the node tensor.

Before the copy, the wrapper requires all of the following:

```text
student injection dtype:       FP32
student injection device:      same CUDA device as llama.cpp
student injection shape:       [token_count, 2816]
student injection layout:      contiguous
teacher destination dtype:     GGML_TYPE_F32
teacher destination shape:     [2816, token_count]
copied byte count:              exactly token_count * 2816 * sizeof(float)
```

Any failed requirement, CUDA pointer error, callback-count mismatch, or copy failure terminates the
diagnostic immediately.

## 5. Autoregressive generation

The diagnostic uses the repository's fixed ten English out-of-box prompts and the GGUF structured
non-thinking chat template.

For prompt prefill:

1. Run student blocks 1–14 over every prompt token.
2. Convert the complete hidden14 sequence from BF16 to contiguous CUDA FP32.
3. Run llama.cpp prompt prefill and replace `l_out-27` with that sequence.
4. Let teacher layers 29 and 30 populate their KV caches from the injected sequence.

For each generated token:

1. Append the selected token to the common token sequence.
2. Recompute student blocks 1–14 over the complete current sequence.
3. Supply only the final position's hidden14 as the next llama.cpp layer-28 replacement.
4. Run one llama.cpp decode step through teacher layers 29 and 30.
5. Select the greedy full-vocabulary argmax token.

Recomputing the student prefix avoids adding a student KV-cache implementation to this diagnostic.
Generation stops on the tokenizer's EOG condition or at the fixed 128K context limit. No shorter
generation-token cap is introduced.

## 6. Output

The command prints, for each of the ten prompts:

```text
prompt text
visible generated text with special tokens removed
stop reason
generated token count
elapsed time
```

The diagnostic does not run an A/B comparison, write training artifacts, update model weights, or
start an optimizer.

## 7. Decision rule

If the hybrid produces relevant and readable answers without repeated special-token collapse, the
completed student prefix is usable by the original teacher tail. Project01 then proceeds with the
approved 50M tail-only retraining that compresses the teacher layers 29–30 transformation into the
student's shared-only two-block tail.

If the hybrid produces repeated special tokens, empty output, unreadable text, or unrelated answers,
Project01 does not start tail-only retraining. Investigation returns to student hidden14 alignment,
the hidden-MSE objective, the exact injection boundary, and the generation path.

## 8. Result

The CUDA intervention positive control passed on the first fixed prompt. Normal teacher inference
selected token ID `818`; replacing teacher layer 28 output with the teacher's own captured layer-28
hidden state through the new intervention API also selected token ID `818`.

Replacing teacher layer 28 output with completed student hidden14 then produced token ID `101`
(`<channel|>`) for 291 consecutive autoregressive positions. The run was manually interrupted
because the repeated-special-token failure criterion was already satisfied; running to the 128K
context limit or repeating the same collapse over the remaining prompts would only consume GPU
time.

The intervention path is therefore not the source of the collapse. Tail-only retraining is halted.
The replacement training objective is `0.5 * raw MSE + 0.5 * (1 - cosine similarity)` over all
matched layers and valid positions. The complete current student is randomly initialized and
trained uniformly; the teacher-faithful dual-block tail remains in the architecture.
