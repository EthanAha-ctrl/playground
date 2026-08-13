# Project01 Half-Head Student Design

Date: 2026-08-13
Status: approved for implementation; no training has started with this architecture

## Goal

Reduce Project01 student parameters and attention compute without changing either external geometry
that the project depends on:

- The residual stream and every router-input target remain 2816-dimensional.
- The complete Gemma 4 tokenizer, frozen token embedding, frozen final RMSNorm, and tied vocabulary
  projection remain unchanged.

The reduction applies only to the number of attention heads inside each residual branch. The strict
2:1 depth pull-down and all hidden-supervision points remain unchanged.

## Verified teacher geometry

The local teacher GGUF records:

```text
layers:                  30
hidden size:             2816
teacher attention:       [local x 5, full] x 5
Q heads:                 16 in every layer
local KV heads:          8
local head dim:          256
full KV heads:           2
full head dim:           512
FFN intermediate:        2112
```

Selecting teacher layers `2,4,...,30` yields the student attention pattern
`[local, local, full] x 5`.

## Student architecture

The student retains exactly 15 standard blocks and changes only the attention head counts:

```text
layers:                  15
hidden size:             2816
attention pattern:       [local, local, full] x 5
Q heads:                 8 in every layer
local KV heads:          4
local head dim:          256
full KV heads:           1
full head dim:           512
sliding window:          1024
FFN:                     2816 -> 2112 -> 2816 gated GELU-tanh
router/routed experts:   absent
final RMSNorm:           copied from teacher and frozen
token embedding/head:    complete frozen teacher table
```

The GQA ratios remain identical to the teacher:

```text
local: 2 query heads per KV head
full:  8 query heads per KV head
```

Per-token attention tensors change as follows:

```text
local current: Q[16,256], K[8,256], V[8,256]
local new:     Q[ 8,256], K[4,256], V[4,256]

full current:  Q[16,512], K[2,512], V[2,512]
full new:      Q[ 8,512], K[1,512], V[1,512]
```

Each attention output projection still returns a 2816-dimensional residual update. The block then
adds that update to the untouched 2816-dimensional residual stream. The local attention branch has
a 2048-dimensional internal bottleneck; the full branch remains 4096-dimensional internally.

## Router and tokenizer compatibility

The supervised boundary remains:

```text
student router input: [sequence, 2816]
teacher router input: [sequence, 2816]
mapping:               student block i -> teacher layer 2i
```

The future copied teacher router therefore continues to consume the student residual directly.
No router projector, PCA basis, hidden-width adapter, or token remapping is introduced.

Input and output vocabulary geometry also remains direct:

```text
input:   E_teacher[input_ids] * sqrt(2816)
output:  frozen_final_RMSNorm(hidden) @ E_teacher.T
```

## Parameter and memory effect

Attention projection parameters are exactly halved:

```text
current attention projections:   605,552,640
half-head attention projections: 302,776,320
reduction:                       302,776,320
```

With the FFN and normalization structure unchanged:

```text
current student body:            873,367,311
half-head student body:          570,590,991
frozen final RMSNorm:                  2,816
trainable student parameters:    570,588,175
frozen vocabulary table:         738,197,504
complete scalar count:         1,308,788,495
```

Under the existing BF16 parameter, BF16 gradient, and two-BF16-moment AdamW contract, the removed
parameters reduce persistent training storage by approximately 2.26 GiB. Q/K/V activations,
attention outputs, attention score work, and student KV cache also shrink. The teacher runtime and
teacher cost do not change, so end-to-end throughput improvement must be measured by a CUDA gate
and cannot be inferred directly from the 34.7% student-body parameter reduction.

## Distillation objective

The active loss remains unchanged:

```text
15 router-input alignments:
  student blocks 1..15 -> teacher layers 2,4,...,30

1 auxiliary alignment:
  student block 15 completed pre-final-RMSNorm output
  -> teacher layer 30 completed pre-final-RMSNorm output
```

Every alignment remains `0.5 * raw MSE + 0.5 * cosine loss`, and the sixteen supervision points
retain equal individual weight. All valid positions, including special tokens, participate.

## Runtime and export

- Local attention continues to use FlashAttention 2 causal varlen with 8 Q heads and 4 KV heads.
- Full attention continues to use xFormers 0.0.35 CUTLASS varlen with 8 Q heads and 1 KV head.
- Q-head divisibility by KV heads remains exact for both attention kinds.
- RoPE bases, head dimensions, rotary proportions, sequence isolation, attention pattern, and
  sliding window remain unchanged.
- GGUF export records 8 Q heads and the per-layer KV pattern produced by
  `[4,4,1] x 5`; it contains the same 15 dense blocks and no routed tensors.
- Missing kernels, unsupported shapes, compilation failures, recompilation, OOM, and numerical
  failures terminate immediately. There is no attention or shape fallback.

## Compatibility and verification

The architecture changes checkpoint tensor shapes and the configuration hash. Every existing
student checkpoint is incompatible. Training starts from random initialization with empty AdamW
state and scheduler position zero.

Implementation verification must cover:

1. Exact Q/K/V/O tensor shapes for local and full blocks.
2. Exact body and trainable parameter counts above.
3. Unchanged 2816-dimensional router inputs, final output, frozen vocabulary, and frozen final
   RMSNorm.
4. Eager attention reference parity for the new local and full GQA ratios.
5. Strict config, checkpoint, metric, and GGUF-export metadata contracts.
6. Complete CPU test suite, syntax checks, and diff checks.
7. A real 8192-token CUDA forward/backward gate with finite 15-plus-1 loss, followed by measured
   peak VRAM and throughput reporting.

The CUDA gate does not start the Phase-1 training trajectory. Training begins only after the gate
passes and the user explicitly requests the run.
