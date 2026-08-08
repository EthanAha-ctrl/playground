# Project01 Student Distillation Design

Date: 2026-08-06
Status: approved design

## Goal

Train the approximately 100M-parameter Project01 student to reproduce both the teacher's
layerwise manifold transformation and its output distribution. A checkpoint that matches hidden
states but emits unusable text is a failed result.

The teacher is the fixed Gemma 4 26B A4B QAT Q4 GGUF running through the Project01 llama.cpp CUDA
wrapper. The student uses the completed 8K tokenizer and completed 15-layer PCA artifact.

Training remains prefill distillation. It has two directly supervised outputs:

1. projected teacher hidden states at 15 mapped layers;
2. teacher vocabulary logits restricted and reordered into the student 8K vocabulary.

## Fixed inputs

- Raw corpus: local `EleutherAI/SmolLM2-135M-10B` release shards.
- Reasoning corpus: completed Project01 teacher reasoning trajectories.
- Teacher model:
  `/mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf`.
- Student tokenizer: `artifacts/project01/tokenizer/`.
- PCA artifact: `artifacts/project01/teacher_pca/teacher_pca.pt` through its DVC metadata.
- Teacher runtime: `llama_cpp_gemma4_teacher.py` plus the llama.cpp CUDA extension.

Every input is hash-checked. Missing files, mismatched provenance, unsupported CUDA/FA2, or a
mapping mismatch terminates the command with a nonzero exit status.

## Student architecture

The student is a 15-layer, hidden-size-768 decoder-only Transformer with an 8K vocabulary and one
ordinary gated FFN expert per layer.

```text
layers:                 15
hidden size:            768
attention Q heads:      12
attention KV heads:     6
attention head dim:     64
FFN intermediate size:  2048
activation:              GELU tanh gated FFN
vocabulary:              8000
```

The `12/6/64` attention dimensions are the deliberate width-scaled configuration that keeps the
student near 100M parameters. Attention behavior follows the teacher:

- `[sliding, sliding, full] x 5` after the 30-to-15 layer pull-down;
- sliding window 1024;
- full-attention student layers 3, 6, 9, 12, and 15;
- teacher-equivalent local/full RoPE bases and rotary proportions;
- teacher-equivalent Q/K/V normalization and attention scaling;
- teacher-equivalent pre/post RMSNorm, residual, embedding scaling, final RMSNorm, and logit
  softcap semantics;
- no dropout or bias where the teacher has none.

Each student block keeps the teacher's trainable scalar layer-output scale after its final residual
addition. This is the student counterpart of the GGUF `blk.N.layer_output_scale.weight`; it adds 15
scalar parameters and is initialized to one. The attention residual and the single-FFN residual
otherwise follow the teacher operation order.

Each student FFN is a learned `768 -> 2048 -> 768` gated GELU-tanh single expert. It learns the
combined transformation of the teacher's shared dense branch and routed MoE branch. No teacher
expert is copied.

The student router is deferred. It is absent from the current computation graph and checkpoint
parameters. Checkpoint metadata records `router_status: deferred`; attempting to enable a memory
router in this runtime is fatal. A later router project may fit a paired student-to-teacher
router-input projection and fuse it with the teacher router.

### Tied trainable embedding and LM head

The model has one trainable parameter:

```text
E: [8000, 768]
```

Input embedding uses `E`; the LM head uses `E.T`:

```python
input_hidden = E[input_ids] * sqrt(768)
student_logits = final_rmsnorm(hidden) @ E.T
student_logits = tanh(student_logits / 30.0) * 30.0
```

`lm_head.weight is embedding.weight` and the shared parameter occurs exactly once in the
optimizer. Output-logit distillation makes the `E.T` use participate directly in forward and
backward.

### Initialization

Initialization selectively follows the stable parts of the current modded-nanogpt reference:

- embedding: `Normal(0, 0.005)`;
- attention Q/K/V/O: nonzero uniform initialization with standard deviation
  `0.5 / sqrt(768)`;
- FFN gate/up: the same nonzero scale;
- FFN down: zero initialization;
- trainable RMSNorm scales: one.

Residual semantics remain teacher-compatible; no modded-nanogpt MUDD, Muon, FA3, value embedding,
bigram, smear, or experimental skip architecture is imported.

## Layer mapping and hidden targets

Teacher layer `2i` maps to student layer `i` for `i=1..15`.

- Student blocks 1--14 expose the block-output residual at the same semantic point captured for
  teacher layers 2--28.
- Student block 15 applies the final RMSNorm and aligns with the teacher layer-30 final
  post-output-norm hidden state.
- Loss taps must remain identical to those used to build the PCA artifact.

For every layer and every real token position:

```python
teacher_target = teacher_hidden_fp32 @ frozen_basis_fp32
teacher_prob = softmax(teacher_target, dim=-1)
student_log_prob = log_softmax(student_hidden.float(), dim=-1)
layer_hidden_ce = mean(-sum(teacher_prob * student_log_prob, dim=-1))
hidden_ce = mean(layer_hidden_ce for all 15 layers)
```

No mean subtraction, whitening, normalization, or temperature is applied to hidden targets.

Special tokens were excluded from PCA covariance fitting so that they did not influence the
learned basis. Distillation is a separate operation: BOS, CONTROL, USER_DEFINED, channel, turn,
and EOG positions all participate in hidden CE. Applying a frozen basis is a per-position linear
projection and does not refit PCA or mix token positions. Only padding/invalid positions are
excluded.

## Output-logit knowledge distillation

The tokenizer artifacts contain an exact retained-vocabulary bijection:

```text
new_to_gemma[8000]:  student ID -> teacher ID
gemma_to_new[262144]: teacher ID -> student ID, or -1 when excluded
```

The 8K comparable teacher logits are computed directly from the selected teacher output embedding
rows:

```python
teacher_embedding_8k = teacher_embedding[new_to_gemma]
teacher_logits_8k = teacher_final_hidden @ teacher_embedding_8k.T
teacher_logits_8k = tanh(teacher_logits_8k / 30.0) * 30.0
```

This must numerically match computing the full 262K teacher logits followed by
`full_teacher_logits[..., new_to_gemma]`. The direct 8K path avoids the full 262K output tensor;
it does not alter the retained logits. A numeric parity gate is mandatory.

The excluded 254,144 teacher pieces have `gemma_to_new == -1` and no single-token student
equivalent. The teacher distribution is therefore conditioned and renormalized over the retained
8K vocabulary.

```python
teacher_prob = softmax(teacher_logits_8k, dim=-1)
student_log_prob = log_softmax(student_logits.float(), dim=-1)
output_kd = mean(-sum(teacher_prob * student_log_prob, dim=-1))
```

Temperature is fixed at 1.0. Every real position participates, including special-token and final
positions. No ground-truth next-token CE, teacher argmax label, or full-vocabulary KL is added.

The fixed total objective is:

```python
total_loss = 0.9 * hidden_ce + 0.1 * output_kd
```

The weights are constant across profiles and across the raw-to-reasoning phase transition.

Training profile budgets and LR progress retain the corpus manifest's established eligible-token
counter: ordinary non-padding, non-special student positions. Special tokens inside the selected
span participate in both losses but do not advance that counter. The final physical batch may
contain complete logical sequences past the exact eligible-token budget; positions after the
budget cutoff stay in the attention context and are masked from both loss terms and progress.

## Deterministic data and packing

Raw data reuses the tokenizer's deterministic
`smollm2-release-weights-striped-row-groups-v1` source policy. Per-source student-token quotas use
Hamilton largest remainder. Traversal uses row group 0 across shards 0--84, then row group 1, and
so on, preserving physical row order. There is no shuffle or RNG.

Each raw logical sequence is:

```text
[BOS] + student_tokenize(text)[:2047]
```

The document tail is discarded. Up to 64 independent raw sequences are packed into a physical
batch of at most 131,072 tokens. FA2 varlen attention with `cu_seqlens` enforces document-isolated
causal attention. Position numbering restarts at zero for every logical sequence.

Reasoning uses complete materialized trajectories. Each trajectory is an independent causal
sequence, remains unsplit logically, and is limited to 131,072 tokens. Multiple complete
trajectories may share one 131,072-token physical varlen batch. Short trajectories keep their
actual lengths. Cross-conversation attention is forbidden.

The teacher receives `teacher_input_ids = new_to_gemma[student_input_ids]`. Teacher reasoning
replay remains one complete trajectory at a time with retained KV context. The student may pack
multiple completed teacher targets into one FA2 varlen batch.

## Fixed training profiles

One codebase exposes three explicit configuration files:

```text
local_100m:   50,000,000 raw + 50,000,000 reasoning
server_350m: 300,000,000 raw + 50,000,000 reasoning
full_10b:  8,571,428,571 raw + 1,428,571,429 reasoning
```

Raw always runs first. Reasoning starts only after the exact raw token budget is reached. The
transition saves an immutable checkpoint and retains model parameters, optimizer state, optimizer
step, global token count, and scheduler state. There is no optimizer reset, warmup restart, decay
restart, or phase interleaving.

The 10B reasoning stream continues deterministically beyond the existing 50M reservoir without
rewind or repetition. Quota shortage or cursor mismatch is fatal.

## Optimizer, precision, and schedule

```text
optimizer:           torch.optim.AdamW
peak LR:             3e-4
betas:               (0.9, 0.95)
epsilon:             1e-8
weight decay:        0.01
global grad clip:    1.0
physical tokens:     <= 131072
gradient accumulation: 1
```

The LR schedule uses global eligible-token progress: linear warmup for the first 2%, then cosine
decay to 10% of peak LR at completion. The phase transition is transparent to the scheduler.

Student parameters, gradients, Adam first moment, and Adam second moment are BF16. There are no
FP32 master weights or GradScaler. Teacher hidden targets, teacher projection, teacher/student
softmax/log-softmax, loss reduction, gradient-norm scalars, and diagnostics may use FP32. No dtype
fallback is allowed.

The student is compiled from the first formal step:

```python
torch.compile(
    student,
    backend="inductor",
    mode="default",
    fullgraph=True,
    dynamic=True,
)
```

Attention uses FA2 `flash_attn_varlen_func`. Missing FA2, graph breaks, recompile storms, and eager
fallback are fatal.

## One-batch runtime flow

1. Build one deterministic varlen physical batch.
2. Run the frozen llama.cpp CUDA teacher on mapped teacher IDs.
3. Keep the 15 FP32 projected hidden targets and direct 8K teacher logits on CUDA.
4. Run the compiled BF16 student on the identical logical sequences.
5. Compute 15-layer hidden CE and output KD in FP32.
6. Compute `0.9 * hidden_ce + 0.1 * output_kd`, backward once, clip once, and perform one AdamW
   update.

The first implementation keeps teacher targets on CUDA and uses the direct PyTorch loss. It does
not add CPU offload, disk target materialization, compressed targets, custom chunked autograd, or
automatic context/batch reduction. A full 128K forward/backward/optimizer VRAM gate runs before
training. OOM is a fatal result with peak allocation and failure location reported; subsequent
design changes require an explicit decision.

## Checkpoints, observability, and acceptance

Every optimizer step emits JSONL containing profile, phase, cumulative eligible tokens, total
loss, hidden CE, all 15 layer losses, output KD, teacher/student output entropy, 8K top-1
agreement, LR, gradient norm, representative BF16 parameter changed fractions, teacher/student/end
to-end throughput, and allocated/peak VRAM.

Atomic rolling checkpoints contain the model, BF16 Adam moments, scheduler, global counters,
phase, exact data cursor, and provenance hashes. Raw-end and reasoning-end checkpoints are
immutable. Resume validates every field before allocating the training runtime.

Representative slices from attention, FFN, embedding, and RMSNorm report BF16 update fractions.
If all representative slices have exactly zero changes for three consecutive optimizer steps,
training terminates. Non-finite targets, logits, loss, gradients, or parameters terminate
immediately.

Pre-training gates cover:

- corpus, trajectory, tokenizer, mapping, GGUF, PCA, and configuration hashes;
- all 8K mapping round trips;
- direct 8K teacher logits versus llama.cpp full-logit gather;
- short eager versus compiled outputs, both losses, and gradients;
- FA2 logical-sequence isolation;
- one complete 128K teacher/student/backward/AdamW step;
- BF16 parameter updates.

After the local 100M run, the fixed 100 prompts measure layerwise hidden CE, output KD, entropy,
top-k overlap, and termination. The student also performs autoregressive generation with its 8K
tokenizer. Generated reasoning/channel/turn/EOG structure and text are saved for manual review.
The server profile never starts automatically. Unusable or garbled generation fails the local
acceptance decision even when hidden loss is low.

## Configuration and failure policy

Default paths and all profile values live in explicit checked-in configuration files. CLI path
overrides are explicit. The runtime reads no Project01 environment variables.

There is no silent fallback for data sources, tokenizer backend, teacher runtime, CPU hidden
transport, attention backend, precision, context length, batch size, compilation, loss terms, or
resume state. Unsupported or inconsistent state is reported clearly and exits nonzero.
