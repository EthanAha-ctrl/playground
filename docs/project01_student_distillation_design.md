# Project01 Student Distillation Design

Date: 2026-08-06; two-pass revision approved 2026-08-07; raw-hidden-MSE and native-TensorBoard
revision approved 2026-08-08
Status: three-process runtime, raw projected-hidden MSE, and native TensorBoard implemented;
replacement `local_100m` Phase 1 running from 2026-08-08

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
layer_hidden_mse = mean(
    (student_hidden.float() - teacher_target.float()) ** 2
)
hidden_mse = mean(layer_hidden_mse for all 15 layers)
```

The mean covers valid token positions and all 768 projected channels. The 15 mapped layers have
equal weight. No hidden-channel softmax, mean subtraction, whitening, normalization, temperature,
cosine term, or auxiliary hidden loss is applied. This directly supervises the signed PCA
coordinates, their scale, and the geometry consumed by the student's tied `E.T` output projection.

Special tokens were excluded from PCA covariance fitting so that they did not influence the
learned basis. Distillation is a separate operation: BOS, CONTROL, USER_DEFINED, channel, turn,
and EOG positions all participate in hidden MSE. Applying a frozen basis is a per-position linear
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
total_loss = 0.9 * hidden_mse + 0.1 * output_kd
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

The document tail is discarded. During the first distillation pass, independent raw sequences are
packed into an FA2 varlen student microbatch containing at most 8,192 aligned positions. FA2
`cu_seqlens` enforces document-isolated causal attention. Position numbering restarts at zero for
every logical sequence.

Reasoning uses complete materialized trajectories. Each trajectory is an independent causal
sequence, remains unsplit logically, and is limited to 131,072 aligned positions. Complete short
trajectories may share one 8,192-position first-pass student microbatch. Cross-conversation
attention is forbidden.

The teacher receives `teacher_input_ids = new_to_gemma[student_input_ids]`. Teacher reasoning
replay remains one complete trajectory at a time with retained KV context.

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
first-pass student microbatch: <= 8192 aligned positions
second-pass trajectory:       >8192 and <=131072 aligned positions
optimizer target:             131072 real loss positions per step
```

The LR schedule uses global eligible-token progress: linear warmup for the first 2%, then cosine
decay to 10% of peak LR at completion. The phase transition is transparent to the scheduler.

Student parameters, gradients, Adam first moment, and Adam second moment are BF16. There are no
FP32 master weights or GradScaler. Teacher hidden projection and direct 8K logit matmul use FP32.
Detached teacher targets use per-row scaled FP8 E4M3FN for CUDA residency, host transport, and
Parquet storage; scales use BF16. Only the active loss chunk is decoded to FP32. Hidden
subtraction, squaring, and reduction use FP32. Teacher/student output softmax/log-softmax,
output-KD reduction, gradient-norm scalars, and diagnostics use FP32. No dtype fallback is allowed.

The student owns one separately compiled callable for each fixed physical token bucket
`8192,16384,32768,65536,131072`:

```python
torch.compile(
    bucket_runner,
    backend="inductor",
    mode="default",
    fullgraph=True,
    dynamic=False,
)
```

Every callable fixes its token shape, 65-entry `cu_seqlens` shape, and FA2 `max_seqlen` upper
bound. Each bucket runner owns a distinct root `forward` code object so TorchDynamo cannot share
shape guards between bucket sizes. `torch._dynamo.config.error_on_recompile=True` is mandatory.
The CUDA cache-isolation gate executes `8192 -> 16384 -> 8192` through one compiled student in one
process. Attention uses FA2
`flash_attn_varlen_func`. Missing FA2, graph breaks, recompiles, and eager fallback are fatal.

## Approved two-pass training / three-process runtime

The long-target runtime uses the fixed checked-in parallel pipeline:

```text
Phase 2 input workers:          4
Phase 2 writer workers:         4
Phase 2 max in-flight targets:  4
Phase 3 verification workers:   4
Phase 3 reader workers:         4
Phase 3 max prefetched records: 4
```

Phase 2 keeps one CUDA teacher. Each complete scaled-FP8 target is synchronously copied to an
independent CPU DRAM record, all per-target CUDA tensors are released, and four workers serialize
temporary Parquet shards. The four-target bound includes active writes and completed targets waiting
for ordered publication. When all four slots are occupied, the next teacher forward waits. A slot is
released only after ordered atomic rename and manifest publication.

Phase 3 verifies every shard digest once with four workers, then reads and decodes at most four
records ahead with four workers. GPU consumption remains in manifest order. The read path retains
all stat, schema, codec, scalar, byte-length, dtype, finite-value, mask, token-count, and row-identity
checks without repeating the already completed SHA-256 scan.

Worker failure, stale temporary files, ordering drift, queue-bound drift, CUDA failure, and OOM are
fatal. There is no retry, reduced-worker mode, synchronous fallback, or environment-variable
override.

### Process 1: 8K short distillation

Traverse the fixed raw-then-reasoning stream deterministically while the frozen teacher remains
resident with `n_ctx=8192`, `n_batch=4096`, `n_ubatch=512`, and `n_seq_max=1`.

1. For a sample with at most 8,192 aligned positions, produce scaled-FP8 projected hidden targets
   and 8K logits, run the BF16 student in a fixed-8K, 64-slot FA2 varlen microbatch, decode only active
   loss chunks to FP32, and train immediately.
2. For a trajectory with more than 8,192 aligned positions, write its row/hash contract to the
   deferred manifest. Do not run either model and do not advance trained-token LR progress.
3. At pass-1 completion, save the complete student, BF16 AdamW, scheduler, counters, source cursor,
   and long-target manifest state.

### Process 2: 128K teacher-only materialization

1. Process 1 exits completely.
2. Load only the 128K teacher, PCA bases, selected embedding, mapping, and deferred manifest.
3. Replay deferred trajectories in original row-index order and atomically write all 15 projected
   hidden targets, direct 8K logits, BF16 scales, token/mask data, and provenance to resumable
   Parquet shards.
4. Student parameters and optimizer never enter CUDA; trained-token progress remains unchanged.

### Process 3: teacher-free long-context distillation

1. Fully unload the teacher and verify that its CUDA allocations have been released.
2. Read the materialized trajectories in original row-index order.
3. Train the student on each complete context, above 8K and up to 128K, using per-block activation
   checkpointing and 2,048-position chunked hidden/output losses. Trajectories are never cut, and
   detached KV is forbidden.
4. Continue the same AdamW and scheduler state. Do not restart warmup or reset counters.

The long trajectories therefore train after all pass-1 short samples. This ordering is deliberate.
Both student stages accumulate 131,072 real loss positions per optimizer step; a complete long
trajectory may overshoot. Missing scales, non-finite data, schema drift, checksum mismatch, or
incomplete shards terminate immediately. The project explicitly accepts FP8 target quantization
without a real-teacher FP32 numerical parity experiment.

## Objective compatibility boundary

The `local_100m` run launched from commit `e307ce133198d7874547b06ef0659283441ccba4`
uses the previous hidden-channel-CE objective and writes the metric key `hidden_ce`. It continues
unchanged as the baseline and must finish under the code already loaded by its running process.

The active implementation uses the fixed objective identifier
`raw_projected_hidden_mse_v1`, writes `hidden_mse`, changes the configuration/provenance hash, and
requires new CPU/CUDA loss gates. It must refuse every channel-CE checkpoint for training resume.
Evaluation may read both schemas only when it labels them as different objectives and never joins
their loss curves as one run.

## Checkpoints, observability, and acceptance

Every optimizer step emits JSONL containing phase, cumulative eligible tokens, total loss, hidden
MSE, output KD, teacher/student output entropy, 8K top-1 agreement, LR, gradient norm, throughput,
and allocated/reserved VRAM. JSONL remains the exact machine-readable record.

Every formal training process also owns a native PyTorch `SummaryWriter`. No sidecar, JSONL tailer,
environment-variable toggle, or disabled fallback exists. Event files live at the fixed path
`<output-dir>/tensorboard/`; Stage 1 and Stage 3 may create separate event files in that directory
and use cumulative eligible tokens as TensorBoard `global_step`, preserving one continuous token
axis across process boundaries. Stage 2 has no optimizer metrics and writes no training events.

Required TensorBoard scalar tags are:

```text
loss/total
loss/hidden_mse
loss/output_kd
output/teacher_entropy
output/student_entropy
output/top1_agreement
optimization/learning_rate
optimization/gradient_norm
performance/tokens_per_second
memory/allocated_mib
memory/reserved_mib
progress/optimizer_step
```

The formal trainer imports TensorBoard support before allocating the model and opens the writer
before entering the training loop. Missing support, an unwritable event directory, a non-finite
scalar, or any event write/flush/close failure terminates the process. Each optimizer step flushes
its scalars. Gate-only commands do not create TensorBoard files.

Atomic stage checkpoints contain the model, BF16 Adam moments, scheduler, global counters, phase,
exact data cursor, and provenance hashes. `short-raw`, `short-complete`, and `long-complete`
checkpoints are immutable and contain no pending gradients. Resume validates every field before
allocating the training runtime. Non-finite targets, logits, loss, gradients, or parameters
terminate immediately.

Repository validation and the process-isolated pre-training gate cover:

- corpus, trajectory, tokenizer, mapping, GGUF, PCA, and configuration hashes;
- all 8K mapping round trips;
- direct 8K retained-logit mapping tests;
- FA2 logical-sequence isolation and zero-length static slots;
- one complete 8K teacher/student/chunked-loss/backward/AdamW child process;
- one complete near-128K teacher-only FP8 Parquet child process;
- child exit and GPU release followed by the matching near-128K student-only checkpointed
  backward/AdamW child process;
- BF16 parameter updates.

The channel-CE baseline's latest passing gate is
`reports/project01_student_three_stage_cuda_gate.json`, config SHA-256
`c0669e2cd51768e7a449ccb9cba5c225f9477feb88b5f5e5b62a0d192e66d5de`. It verified 8,192-token
short distillation and a 130,236-token complete long trajectory in both teacher-only and
teacher-free processes.

After the local 100M baseline run, the fixed 100 prompts measure layerwise hidden loss under its
declared objective, output KD, entropy, top-k overlap, and termination. The student also performs
autoregressive generation with its 8K
tokenizer. Generated reasoning/channel/turn/EOG structure and text are saved for manual review.
The server profile never starts automatically. Unusable or garbled generation fails the local
acceptance decision even when hidden loss is low.

## Configuration and failure policy

Default paths and all profile values live in explicit checked-in configuration files. CLI path
overrides are explicit. The runtime reads no Project01 environment variables.

There is no silent fallback for data sources, tokenizer backend, teacher runtime, CPU hidden
transport, attention backend, precision, context length, batch size, compilation, loss terms, or
resume state. Unsupported or inconsistent state is reported clearly and exits nonzero.
