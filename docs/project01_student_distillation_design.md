# Project01 Student Distillation Design

Date: 2026-08-09
Status: approved design; implementation has not started

## Goal

Train a small Gemma-4-compatible backbone by matching the fixed Gemma 4 26B A4B teacher's
layerwise manifold transformation. The first implementation is a 15-layer, hidden-size-768
sanity model. The same design must extend to an approximately 600M-trainable-parameter student.

The student uses the complete Gemma 4 tokenizer and the teacher's complete frozen vocabulary
table. The retired 8K tokenizer reduction, token-ID maps, frozen hidden PCA, and output-logit KD
are absent from the active training contract.

## Fixed teacher inputs

- Teacher runtime: Project01 llama.cpp CUDA wrapper.
- Teacher model:
  `/mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf`.
- Teacher layers: `2,4,...,30`, mapped 2:1 to student layers `1,2,...,15`.
- Tokenizer: the complete tokenizer embedded in the same GGUF.
- Vocabulary size: `262144`.
- Teacher hidden size: `2816`.
- Frozen tied teacher vocabulary tensor: GGUF `token_embd.weight`, shape `[262144,2816]`.

The full vocabulary tensor is extracted once into
`artifacts/project01/frozen_gemma_vocabulary/` as an immutable BF16 DVC artifact. Its exact
shape contains `738,197,504` frozen scalar values and occupies `1,476,395,008` bytes
(`1.375 GiB`). It has `requires_grad=False`, never enters AdamW, and has no gradient buffer.
The extraction records the source GGUF hash and fails on any tensor, shape, dtype, or provenance
mismatch.

## Tokenizer contract

Teacher and student consume the same Gemma token IDs. Input text is tokenized once with the GGUF
tokenizer. There is no student vocabulary reduction, alternate tokenizer, ID mapping,
decode-and-retokenize path, or unknown-token fallback.

The tokenizer contract includes all Gemma control, user-defined, channel, turn, reasoning, and
EOG pieces. Raw text and rendered chat use the exact BOS and special-token conventions produced
by the GGUF tokenizer and embedded chat template. A template or tokenizer provenance mismatch is
fatal.

The completed 8K tokenizer artifacts remain historical evidence. Active training and evaluation
must refuse them.

## Student body

The sanity student keeps the approved 2:1 layer pull-down and teacher-compatible block semantics:

```text
layers:                 15
hidden size:            768
attention Q heads:      12
attention KV heads:     6
attention head dim:     64
FFN intermediate size:  2048
activation:              GELU tanh gated FFN
attention pattern:       [sliding, sliding, full] x 5
sliding window:          1024
router:                  deferred and absent
```

RoPE, Q/K/V normalization, attention scaling, pre/post RMSNorm, residual order, layer-output
scale, final RMSNorm, and logit softcap follow the teacher. Attention uses FA2 varlen with
document-isolated causal sequences. There is no dropout, bias, Muon, FA3, or silent attention
fallback.

The Transformer body excluding vocabulary components contains approximately `97.4M` trainable
parameters.

## Explicit frozen vocabulary and adapters

The canonical model keeps the original frozen teacher vocabulary table visible in its computation
graph:

```text
E_teacher: [262144,2816], frozen BF16
D_in:      [2816,768],   trainable BF16
U_1..U_15: [768,2816],  trainable BF16 and mutually independent
```

Input lookup is:

```python
student_input = (E_teacher[input_ids] * sqrt(2816)) @ D_in
```

Layer `i` exposes `student_hidden_i[768]`. Its independent up-projector produces teacher-space
coordinates:

```python
student_hidden_teacher_space_i = student_hidden_i @ U_i
```

The final output remains explicit:

```python
student_final_teacher_space = student_final_hidden @ U_15
student_logits = student_final_teacher_space @ E_teacher.T
student_logits = tanh(student_logits / 30.0) * 30.0
```

`D_in` and `U_15` are independent parameters. They are not tied, transposed, folded, or replaced
by precomputed `[262144,768]` tables in the canonical runtime. Intermediate `U_1..U_14` remain
named training modules and may be omitted only from a separately specified future deployment
format. The initial implementation does not create such an export format.

The teacher embedding scale is applied in teacher coordinates before `D_in`. `D_in` and every
`U_i` use independent nonzero orthogonal initialization. The existing student block
initialization remains unchanged.

Trainable parameter count for the sanity architecture is approximately:

```text
Transformer body:  97,369,743
D_in:               2,162,688
U_1..U_15:         32,440,320
total trainable:  131,972,751
```

The frozen vocabulary tensor is excluded from that trainable count. The explicit model contains
`870,170,255` total scalar values when frozen and trainable tensors are counted together.

## Hidden objective

For `i=1..15`, teacher layer `2i` is the fixed target for student layer `i`:

```python
projected_student = student_hidden[i].float() @ U_i.float()
layer_loss_i = masked_mean(
    mean((projected_student - teacher_hidden[2 * i].float()) ** 2, dim=-1),
    valid_loss_mask,
)
hidden_mse = mean(layer_loss_i for i in range(1, 16))
total_loss = hidden_mse
```

The fixed teacher target prevents the learnable projector and student from obtaining a low loss
through a zero-valued target collapse. All 15 layers have equal weight. All real positions,
including BOS, channel, turn, reasoning, and EOG tokens, participate. Only dummy padding and the
exact post-budget suffix are masked.

There is no PCA, centering, whitening, hidden softmax, cosine term, output KD, next-token CE,
teacher hard-label CE, KL, or full-logit construction during training.

The final-layer objective directly trains:

```text
student_final_hidden @ U_15 ~= teacher_final_hidden
```

Both sides use the same frozen `E_teacher.T` output head. Good final hidden matching therefore
implies good logits without calculating vocabulary logits during training. Output quality is
checked through actual autoregressive generation rather than an output-loss term.

## Phase 1: randomly mixed short-context distillation

The `local_100m` sanity profile begins with exactly `50,000,000` eligible Gemma tokens:

```text
pure text:          25,000,000
non-thinking chat:  25,000,000
```

The two strata are randomly mixed at logical-sequence granularity throughout Phase 1. They do not
run as consecutive sub-phases. Selection and order are reproducible: each accepted logical sample
has a stable source identity and SHA-256 shuffle key, and the combined manifest is ordered by that
key. The manifest contains exact per-stratum token counts and hashes. Runtime RNG, environment
variables, and silent replacement of missing samples are forbidden.

Pure-text selection retains the deterministic
`smollm2-release-weights-striped-row-groups-v1` source quotas and traversal over the verified local
`EleutherAI/SmolLM2-135M-10B` shards. Each raw document is `[BOS] + text`, uses the full Gemma
tokenizer, is capped at 2,048 tokens, and discards its unconsumed tail. Documents remain
independent FA2 causal sequences.

Non-thinking sequences come from the fixed local `jingyaogong/minimind_dataset/sft_t2t.jsonl`.
Samples containing tools, tool calls, or tool roles are excluded. Accepted system/user/assistant
messages are rendered as complete conversations with the GGUF chat template and
`enable_thinking=false`. Stored reasoning fields are excluded. The serialized sequence must
contain the template's real role, channel, turn, and EOG structure. A malformed or incomplete
special-token structure is fatal. Sequences exceeding the 8,192-token short limit do not enter
Phase 1.

Raw and chat logical sequences may share one fixed 8,192-token student varlen microbatch. FA2
`cu_seqlens` prevents cross-sequence attention and positions restart at zero for each sequence.
Gradient accumulation reaches the fixed 131,072-real-position optimizer-step target.

## Phase 2: complete-thinking long-target materialization

After Phase 1 exits, a teacher-only process replays every selected complete reasoning trajectory,
from short trajectories through the 131,072-Gemma-token limit. Phase 1 contains no thinking
samples, so short thinking trajectories must also be materialized. The process stores all 15 raw
teacher hidden targets in scaled FP8 E4M3FN with BF16 per-row scales. It stores token IDs, masks,
exact row identity, and provenance. It stores no PCA projections and no vocabulary logits.

Per token, dense hidden payload is:

```text
15 layers x 2816 FP8 values = 42,240 bytes
15 BF16 row scales           =     30 bytes
```

Fifty million long-token targets therefore require about `2.112 TB` of raw hidden-value payload
before Parquet metadata. A preflight must prove sufficient local free space with a fixed safety
margin before materialization starts. It may not reduce the token budget, precision, layers, or
context length automatically.

The existing bounded pipeline remains the starting contract: one CUDA teacher, four input
workers, four ordered atomic writers, and at most four in-flight targets. Worker failure, disk
shortage, schema drift, checksum mismatch, stale temporary files, CUDA failure, or OOM terminates
the process.

## Phase 3: teacher-free complete-thinking training

After the teacher process exits and releases CUDA memory, the student loads the immutable frozen
BF16 vocabulary table and the Phase-1 checkpoint. Four readers prefetch verified Parquet records
in manifest order. Complete trajectories remain intact and use the smallest fixed compiled bucket
among `8192,16384,32768,65536,131072`.

The student uses non-reentrant per-block activation checkpointing and 2,048-position chunked
hidden loss. It resumes the same BF16 AdamW state, scheduler, optimizer step, and global eligible
token count. It does not reset warmup or learning-rate decay.

The local sanity target is exactly `50,000,000` complete-thinking eligible tokens. The complete
local profile is therefore:

```text
25M pure text + 25M non-thinking chat + 50M complete thinking = 100M
```

Larger profiles are intentionally blocked until this sanity profile shows decreasing loss and
usable raw, non-thinking, and thinking generation. Their data budgets require a separate approved
profile revision; no existing 350M or 10B configuration may launch under this objective.

## Optimizer, precision, and compilation

```text
optimizer:           vanilla torch.optim.AdamW
peak LR:             3e-4
betas:               (0.9,0.95)
epsilon:             1e-8
weight decay:        0.01
global grad clip:    1.0
optimizer target:    131072 real loss positions per step
parameters:          BF16
gradients:           BF16
Adam moments:        BF16
teacher targets:     scaled FP8 E4M3FN with BF16 scales
hidden loss math:    FP32
```

There are no FP32 master weights, GradScaler, dtype fallback, smaller emergency batch, eager
attention fallback, or automatic compile relaxation. Fixed-shape `torch.compile` buckets and FA2
remain mandatory. Any OOM stops the current process and controller.

## Checkpoints and compatibility

The objective identifier is `full_gemma_raw_hidden_up_mse_v1`. Checkpoints record the tokenizer,
GGUF, frozen vocabulary artifact, data manifests, architecture, adapter shapes, objective,
precision, compile buckets, and configuration hashes.

Every previous 8K-tokenizer, PCA, hidden-channel-CE, projected-hidden-MSE, or 8K-output-KD
checkpoint is incompatible for resume. Those artifacts remain immutable historical results.

## Metrics and acceptance

Every optimizer step writes JSONL and TensorBoard scalars for total hidden MSE, every layer's MSE,
LR, gradient norm, throughput, allocated/reserved VRAM, optimizer step, and cumulative eligible
tokens. Output-KD, entropy, and top-1-agreement training metrics are removed because training does
not construct logits.

After Phase 1, the fixed English prompts run in two modes:

```text
raw text
GGUF enable_thinking=false chat
```

After Phase 3, the same evaluation also runs complete thinking mode. Generation uses the full
Gemma tokenizer, explicit `U_15`, frozen `E_teacher.T`, natural EOG termination, and a 131,072-token
total context cap. It prints decoded text with special tokens trimmed for human review. Garbled
text, invalid special-token transitions, or failure to terminate remains a failed sanity result
even when hidden MSE decreases.

## Failure policy

All paths and fixed values live in checked-in configuration or explicit CLI arguments. Project01
environment variables are forbidden. Missing artifacts, unsupported tokenizers, provenance drift,
non-finite tensors, invalid special-token structure, corrupt target shards, CUDA/FA2 errors,
compile graph breaks, recompiles, OOM, and disk exhaustion are loud fatal errors. There is no
silent fallback.
