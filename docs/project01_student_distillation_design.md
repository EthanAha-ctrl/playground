# Project01 Full-Width Half-Head Student Distillation Design

Date: 2026-08-12
Status: half-head router-boundary student implemented; no training run has started under this architecture

## Goal

Distill Gemma 4 26B A4B into a dense backbone with 15 uniform physical blocks while preserving the
teacher's complete tokenizer, hidden width, attention pattern, head dimensions, GQA ratios, and
vocabulary geometry. Student
block `i` is the strict 2:1 pull-down counterpart of teacher layer `2i`. The student removes every
routed MoE path and keeps trainable shared dense FFN paths. Future memory experts reuse every second
teacher router; the student currently instantiates no router.

The previous 8K-tokenizer, 768-hidden, PCA, learnable-projector, and output-KD experiments are
historical results. Their checkpoints cannot resume under this design.

## Fixed teacher and tokenizer

```text
teacher runtime: llama.cpp CUDA
teacher GGUF:    /mnt/s8t/lm_studio/models/lmstudio-community/
                 gemma-4-26B-A4B-it-QAT-GGUF/
                 gemma-4-26B-A4B-it-QAT-Q4_0.gguf
teacher layers:  30
hidden size:     2816
vocabulary:      262144
context limit:   262144
```

Teacher and student use the tokenizer embedded in the GGUF without token-ID remapping. BOS,
channel, turn, reasoning, and EOG tokens keep their original IDs and template semantics. The
student uses GGUF `token_embd.weight[262144,2816]` as a frozen BF16 vocabulary table:

```python
x = E_teacher[input_ids] * sqrt(2816)
logits = tanh((final_hidden @ E_teacher.T) / 30.0) * 30.0
```

The table is excluded from the optimizer and omitted from checkpoints. Checkpoints record the
GGUF hash and embedding-tensor identity; loading a checkpoint reloads the frozen table from the
same verified GGUF. Training never constructs vocabulary logits.

## Student architecture

Student blocks `1..15` inherit teacher layers `2,4,...,30` at a strict 2:1 ratio:

```text
physical blocks:        15
hidden size:            2816
attention Q heads:      8
local attention:        4 KV heads, head dim 256
full attention:         1 KV head, head dim 512
attention pattern:      [local, local, full] x 5
sliding window:         1024
FFN:                    gated GELU-tanh, 2816 -> 2112 -> 2816
routed experts/router:  absent
dropout/bias:           absent
local backend:          FlashAttention 2 varlen
full backend:           xFormers 0.0.35 CUTLASS varlen
```

Local and full attention have different Q/K/V projection widths. The implementation must not
require `q_heads * head_dim == hidden_size`. RoPE base, rotary proportion, Q/K/V normalization,
attention scale, pre/post RMSNorm order, residual order, layer-output scale, and logit softcap
follow the teacher runtime exactly. The model-wide final RMSNorm scale is copied from the teacher
GGUF and frozen.

Attention head counts are deliberately half the teacher's `16/8/2` Q/local-KV/full-KV values.
Keeping head dimensions at 256/512 preserves the teacher's local 2:1 and full 8:1 GQA ratios.
Residual width, router-input mapping, and the 15-plus-1 loss contract remain unchanged.

The ten local-attention blocks call FA2 explicitly with packed `cu_seqlens`, causal masking, and a
left window of 1023. The five full-attention layers call xFormers
`memory_efficient_attention` with an efficient block-diagonal causal bias and explicitly select
`(cutlass.FwOp, cutlass.BwOp)`. The full-attention path uses 8 Q heads, 1 KV head, and head dim
512. Because xFormers' 5-D GQA path has no training backward, K and V are explicitly expanded to
8 heads at the CUTLASS boundary; this does not change the attention result. The packed bias makes
the kernel compute `sum(sequence_length**2)` and never materializes a dense 8192-by-8192 mask.

Every block uses the same attention-residual plus gated shared-FFN-residual structure. Block 15 is
a standard full-attention block. Its completed residual output is kept before the separate frozen
final RMSNorm; the final RMSNorm is used only for vocabulary logits and inference metrics.

No Triton attention kernel, dense block mask, automatic xFormers dispatch, or attention fallback
is allowed. Import failure, a missing CUTLASS forward/backward operator, unsupported BF16/head-512
input, or a backend execution failure terminates immediately.

The expected scalar counts are:

```text
frozen tied vocabulary table:  738,197,504
student body parameters:        570,590,991
frozen final RMSNorm:                 2,816
trainable student parameters:   570,588,175
complete model:               1,308,788,495 parameters
```

All trainable parameters use BF16. Gradients and AdamW moments also use BF16. Loss arithmetic uses
FP32. Initialization keeps attention projections and FFN gate/up nonzero, FFN down zero, and layer
output scale one.

## Hidden objective

The reuse boundary for a future copied teacher router is the raw residual stream after attention's
post-RMSNorm and residual add, immediately before FFN pre-RMSNorm. The 15 student blocks align to
teacher router inputs as follows:

```text
student blocks 1..15 -> teacher layers 2,4,...,30 router inputs
```

One additional target preserves the transformation through the final shared FFN path:

```text
student block 15 completed output -> teacher layer 30 l_out-29
```

For each of these 16 alignments:

```python
alignment = 0.5 * masked_mean(raw_mse_per_position, valid_loss_mask) \
          + 0.5 * masked_mean(1 - cosine_similarity_per_position, valid_loss_mask)

router_alignments = [alignment(student_router[i], teacher_router[2 * i]) for i in 1..15]
final_loss = alignment(student_block_15_output, teacher_layer_30_output)
total_loss = (sum(router_alignments) + final_loss) / 16
```

Teacher hidden targets are stored as scaled FP8 E4M3FN with BF16 row scales whenever they must
leave the teacher process. Every real token position participates, including special tokens. Only
dummy padding and an exact final-budget suffix are masked.

There is no PCA, hidden projector, centering, whitening, hidden softmax, output KD,
next-token CE, hard-label CE, KL, or training-time vocabulary-logit construction. The separate
final-output alignment is recorded before final RMSNorm. The frozen teacher final RMSNorm and
shared `E_teacher.T` map that representation to the vocabulary during inference.

The objective identifier is:

```text
router_input_2to1_aux_output_mse_cosine_v1
```

### Retired replacement runs

The completed base run showed low training MSE through layer 14, yet the verified hybrid diagnostic
showed poor prefix geometry at the teacher-tail injection boundary. The replacement run did not
reuse that checkpoint. It randomly initialized the former tail-expanded student and trained its
16 physical blocks plus final RMSNorm together. It
was deliberately stopped at 29,430,203 eligible tokens on 2026-08-10. Because that trainer only
saved a completion checkpoint, the stopped run has no recoverable model state and will not be
resumed. The later resumable run began from random initialization with empty AdamW moments and the
100M global schedule at token zero.

The student-prefix / original-teacher-tail diagnostic subsequently injected student hidden14 into
the verified teacher layer-29 input boundary. A positive control using teacher layer28 hidden
preserved the teacher's first token exactly (`818 → 818`). Student hidden14 produced 291 consecutive
`<channel|>` tokens. This failure is the reason cosine alignment was added to every layer and every
valid token position.

The earlier resumable replacement run was stopped at 2,223,817 eligible tokens. Its obsolete
checkpoint and every other Project01 student checkpoint/TensorBoard directory were deleted when
the strict 2:1 router objective was adopted. No old run can resume.

## Phase 1: unified structured non-thinking trajectory

Phase 1 consumes the complete structured source exactly once. Its estimated schedule length is
`1,870,000,000` eligible Gemma tokens; the former 50M and 300M budgets are observation or
manual-stop points on this trajectory. It contains no unstructured documents and no thinking
trajectories.

```text
source: /mnt/s8t/dataset-corpus/jingyaogong/minimind_dataset/sft_t2t.jsonl
source bytes: 14096018369
source sha256: b5dab3d590b3b4ae3bfeec891ba0c76b0de5acbec4f4b078dcd3912eb1735c79
template: GGUF tokenizer.chat_template
enable_thinking: false
tools/tool calls/tool roles: excluded
stored reasoning fields: excluded
maximum logical sequence: 8192 tokens
```

Every accepted row preserves its complete valid system/user/assistant conversation. Template
rendering must produce the GGUF role, channel, turn, and EOG tokens. Rows with malformed roles,
non-string content, invalid alternation, missing terminators, or over-8192 serialization are
rejected with a counted reason. JSON or schema corruption is fatal. Traversal follows physical
JSONL row order with no shuffle, random augmentation, repeat, or replacement. Exhausting the file
completes Phase 1 at the actual accumulated token count.

Logical conversations remain separate causal sequences. Packed `cu_seqlens` drive both FA2 local
attention and the xFormers block-diagonal full-attention bias; positions restart at zero. Multiple
conversations fill one static 8192-token physical microbatch, and isolated dummy sequences fill
unused slots. Gradient accumulation targets 131072 real positions per optimizer step.
Special-token positions count toward the unified token count and hidden loss.

## Phase 2 and Phase 3

Phase 2 and Phase 3 remain part of the 100M sanity profile and are deferred until an H100 80GB is
available:

```text
Phase 2: materialize 50M complete-thinking teacher targets, up to 131072 tokens per trajectory
Phase 3: train the Phase-1 student on those 50M complete-thinking targets without teacher residency
```

Phase 2 stores 15 router-input targets plus one layer-30 final block-output target, all direct
2816-dimensional scaled FP8 tensors, together with token IDs, masks, row identity, hashes, and
provenance. Its Parquet schema is v4 and rejects every retired target schema. It stores no PCA
projection or logits. Phase 3 reloads the
frozen vocabulary table and continues the same optimizer, scheduler, and global token count. It
uses non-reentrant activation checkpointing and fixed packed-token buckets
`8192,16384,32768,65536,131072`.

The existing `project01_teacher_reasoning_trajectory_manifest_128k_50m.json` was sized with the
retired reduced tokenizer. Its 21,115 rows contain 29,806,851 full Gemma prompt-plus-generation
tokens, so it cannot satisfy the new 50M full-token Phase-2 budget. Before the H100 run, reasoning
materialization must continue or be regenerated until at least 50,000,000 full Gemma positions are
present. Phase 2 scans this capacity before loading the teacher and fails loudly if it is short.

Current RTX 6000 Ada work stops after Phase 1. Before H100 execution, a 131072-token memory gate
must run and terminate loudly on OOM. It may not reduce context, precision, token budget, or batch
shape automatically.

The controller defaults to Phase 1 and `configs/project01_student_phase1.json`. Later H100
continuation reuses the same output directory
and its `short-complete.pt` checkpoint through the explicit
`--continue-deferred-h100-stages` flag. Starting all three stages in a fresh H100 run requires the
separate `--include-deferred-h100-stages` flag. Neither mode is selected implicitly.
The CUDA gate command follows the same boundary: `--gate-only` runs the 8192-token Phase-1 gate;
the 131072-token Phase-2/3 gates require `--include-deferred-h100-gates`.

`short-distill` accepts only the `unified_phase1` profile. The old `local_100m`, `server_350m`, and
`full_10b` config files remain as named deferred-stage profiles. They cannot start or resume the
canonical Phase 1 trajectory, and the old checkpoints they once described have been deleted.

## Optimizer and runtime

```text
optimizer:                  torch.optim.AdamW
peak LR:                   3e-4
betas:                     (0.9, 0.95)
epsilon:                   1e-8
weight decay:              0.01
global grad clip:          1.0
schedule horizon:          1,870,000,000 estimated tokens
warmup:                    first 37,400,000 tokens
final LR:                  10% of peak
trainable parameters:      BF16
gradients:                 BF16
Adam moments:              BF16
teacher targets:           scaled FP8 E4M3FN + BF16 row scale
hidden loss arithmetic:    FP32
```

`torch.compile` remains mandatory for the student outside the five explicit full-attention
boundaries. PyTorch 2.10 cannot AOT-trace xFormers CUTLASS backward because its
`_efficient_attention_backward` Meta registration does not match the runtime operator schema.
Each full-attention CUTLASS call is therefore an explicit `torch.compiler.disable` boundary, and
the static bucket runners use `torch.compile(fullgraph=False, dynamic=False)` with compile error
suppression disabled and recompilation treated as fatal. This is a fixed runtime contract, not a
fallback path.

There is no environment-variable configuration, attention fallback, dtype fallback, emergency
batch reduction, compile suppression, or automatic resume.

## Metrics, checkpoints, and failure policy

Every optimizer step writes JSONL and TensorBoard scalars for total alignment loss, equal-point
MSE/cosine, router-group MSE/cosine, final-output MSE/cosine, all 15 router-input MSE/cosine values,
LR, gradient norm, throughput,
allocated/reserved VRAM, optimizer step, and eligible-token progress.
Per-optimizer-step output entropy, top-1 agreement, and output-KD metrics are absent because the
training objective constructs no logits. Fixed periodic evaluation constructs logits only for ten
short prefill prompts.

Phase-1 completion publishes `short-complete.pt` at source EOF. The checkpoint
contains only trainable student state, BF16 AdamW state, scheduler/cursor state, configuration and
source hashes, GGUF/tokenizer provenance, and `router_status: deferred`.

During Phase 1, `checkpoints/short-rolling.pt` is atomically replaced when progress crosses each
global-zero-anchored 10M boundary at an optimizer step for the full trajectory. An early
controlled-stop checkpoint does not shift them. `SIGINT` and
`SIGTERM` request a controlled stop after the current physical microbatch, including a partial
optimizer step when needed, followed by metrics flush, rolling checkpoint publication, an explicit
interrupted report, and GPU release. A second signal aborts immediately.

Resume requires an explicit `--resume-checkpoint` argument and the same output directory. It restores
the trainable model, BF16 AdamW moments, global scheduler position, optimizer step, cumulative elapsed
time, token counters, and last consumed structured physical row. Resume verifies all hashes and
schemas. Metrics newer than the selected checkpoint are atomically removed before append; the
TensorBoard resume writer purges those same later token steps. Any mismatch is fatal, and checkpoint
discovery is never automatic.

Every rolling checkpoint is followed by resident, prefill-only evaluation of fixed prompt IDs
`1..10`; a final evaluation at the exact completion count precedes `short-complete.pt`. Prompts use the GGUF structured
non-thinking template. Results append to `periodic_eval_metrics.jsonl` and the active training
TensorBoard stream under `eval/*` at the actual checkpoint token step. They include teacher/student
full-vocabulary entropy, top-1 agreement, equal-point MSE/cosine, router-group and final-output
metrics, and all 15 router-input MSE/cosine values. Resume trims evaluation rows newer than its selected checkpoint and runs a
missing checkpoint-boundary evaluation before the next training batch. Any evaluation error is
fatal; a non-final checkpoint has already been published at that point. When repairing a missing
evaluation, resume purges TensorBoard from the checkpoint step, replays that step's durable training
metrics, and writes the complete eval scalars, preventing partial same-step events from surviving.

Checkpoint evaluation uses exact FP32 teacher hidden states and the student's final hidden state at
the last prefill position. Both are projected through the same frozen 262,144-token table and the
teacher logit softcap. The report, summary PNG, and evaluation TensorBoard events include teacher
entropy, student entropy, teacher/student top-1 IDs and pieces, and top-1 agreement. Prompt IDs can be
selected explicitly; omitting them evaluates the fixed 100-prompt suite.

Missing inputs, hash drift, tokenizer/template drift, malformed structured data, non-finite
tensors, wrong hidden shapes, target corruption, FA2/xFormers/CUTLASS/CUDA/compile errors,
recompilation, OOM, and disk exhaustion are fatal. No error path silently changes the design.
