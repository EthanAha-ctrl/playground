# Project01 Foundation Model

Date: 2026-08-12
Status: half-head router-boundary student implemented; no training run has started under this architecture

The active detailed contract is `docs/project01_student_distillation_design.md`. The active code
plan is `docs/project01_half_head_student_implementation_plan.md`, with architecture rationale in
`docs/project01_half_head_student_design.md`. Older 8K-tokenizer, PCA, 768-hidden,
learnable-projector, and output-KD documents and artifacts record completed experiments and do not
define the next run.

## 1. Goal

Project01 separates a compact general backbone from future runtime-selected memory experts. The
current milestone trains the dense backbone. The teacher router and routed experts are omitted,
and the student memory router remains deferred.

## 2. Teacher

```text
model:       Gemma 4 26B A4B IT QAT Q4_0 GGUF
runtime:     llama.cpp CUDA
layers:      30
hidden:      2816
vocabulary:  262144
context:     262144
```

The fixed local GGUF is:

```text
/mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/
gemma-4-26B-A4B-it-QAT-Q4_0.gguf
```

Teacher router-input extraction points are layers `2,4,...,28,29,30`. Each point is the raw
`attn_out` residual stream immediately before the layer's FFN normalization and router/shared-FFN
split. Teacher layer 30's final transformer-block output `l_out-29` is captured as one additional
target. The post-output-norm feature is captured separately only when inference metrics require it.
Teacher target buffers stay on CUDA during the short same-process pass and are
quantized to scaled FP8 E4M3FN with BF16 row scales whenever they leave that process.

## 3. Tokenizer and vocabulary

Teacher and student use the complete tokenizer embedded in the GGUF. Token IDs, special tokens,
chat template, and EOG semantics are identical. The retired reduced tokenizer and its mappings are
not accepted by active training or evaluation.

The student reuses frozen GGUF `token_embd.weight[262144,2816]` for input lookup and output
projection. The table is not trainable and is not duplicated inside checkpoints.

## 4. Student

```text
physical blocks:        15
hidden size:            2816
Q heads:                8
local attention:        4 KV heads, head dim 256
full attention:         1 KV head, head dim 512
attention pattern:      [local, local, full] x 5
sliding window:         1024
FFN:                    2816 -> 2112 -> 2816 gated GELU-tanh
routed MoE/router:      absent
local backend:          FlashAttention 2 varlen
full backend:           xFormers 0.0.35 CUTLASS varlen
```

Student blocks `1..15` correspond to teacher layers `2,4,...,30` at a strict 2:1 ratio. Every block
uses the same standard shared-FFN structure and all FFNs remain trainable. RoPE, Q/K/V
normalization, attention scale, RMSNorm/residual order, layer-output scale, embedding scale, and
logit softcap follow the teacher.
The final RMSNorm scale is copied exactly from `output_norm.weight` in the GGUF and frozen.

The student deliberately uses half the teacher's Q and KV head counts. Head dimensions remain
256/512, so local and full GQA ratios remain 2:1 and 8:1. Residual width, tokenizer geometry,
router-input mapping, and the 15-plus-1 loss contract are unchanged.

Local layers use explicit FA2 causal varlen attention. Full layers retain the teacher's 512-wide
heads and use xFormers block-diagonal causal varlen attention with explicit CUTLASS forward and
backward operators. No Triton attention kernel, dense block mask, automatic backend selection, or
attention fallback is permitted. The five full-attention calls are deliberate
`torch.compiler.disable` boundaries because PyTorch 2.10 cannot AOT-trace the CUTLASS backward
operator; the remaining static student graph stays under `torch.compile` with recompilation fatal.

Exact size:

```text
frozen vocabulary:       738,197,504 parameters
student body:            570,590,991 parameters
frozen final RMSNorm:          2,816 parameters
trainable student:       570,588,175 parameters
complete scalar count: 1,308,788,495
```

## 5. Distillation loss

All 15 student blocks expose the residual stream after attention post-RMSNorm and residual add,
before FFN pre-RMSNorm. They map to teacher router inputs `2,4,...,30`. The completed output of
student block 15 separately maps to teacher layer 30's
completed block output:

```python
alignment = 0.5 * raw_MSE(student, teacher) \
          + 0.5 * (1 - cosine_similarity(student, teacher))
router_alignments = [alignment(student_router[i], teacher_router[2 * i]) for i in 1..15]
final_loss = alignment(student_block_15_output, teacher_layer_30_output)
total_loss = (sum(router_alignments) + final_loss) / 16
```

Every alignment uses FP32 arithmetic and is averaged over every valid position. Each of the 16
supervision points has equal weight, giving router inputs 15/16 and the final auxiliary 1/16 of
total loss. The raw MSE has no teacher-energy normalization. All real positions participate,
including BOS, channel, turn, reasoning, and EOG tokens. Dummy padding and the exact post-budget
suffix are excluded.

The active objective has no PCA, hidden projector, hidden softmax, output KD, next-token CE, KL, or
training-time logits. Final-output supervision is before model-wide final RMSNorm. Inference then
applies the frozen teacher final RMSNorm scale and frozen common vocabulary projection.

The verified hybrid diagnostic reused the original teacher layers 29–30 after injecting completed
student hidden14 at the teacher layer-29 input. The CUDA intervention positive control preserved the
teacher first token (`818 → 818`), while student hidden14 generated 291 consecutive `<channel|>`
tokens. That result retired the tail-only repair plan.

The retired replacement Phase-1 experiment randomly initialized the former tail-expanded student
body and trained all 16 of its physical blocks plus final RMSNorm together. It
was deliberately stopped on 2026-08-10 after 29,430,203 eligible tokens. The old trainer had no
rolling checkpoint, so that run has no recoverable model state. The subsequent resumable run was
stopped at 2,223,817 eligible tokens. All obsolete Project01 student checkpoint and TensorBoard
directories were deleted when the strict 2:1 router objective was adopted; no old run can resume.

The pre-final-RMSNorm replacement run started from random initialization at token zero using commit
`78948d8` and completed its legacy 50M budget. Its output directory is
`artifacts/project01/student_full_random_pre_final_norm_mse_cosine_50m_78948d8/`. Hidden loss uses
teacher layer 30 and student semantic layer 15 before their final RMSNorm. Inference applies the
copied, frozen teacher `output_norm.weight` afterward. That completed run used the retired
15-block-output objective and cannot initialize or resume the router-boundary objective.

## 6. Data and stages

### Phase 1: unified structured trajectory

```text
source passes:   1
schedule tokens: 1,870,000,000 estimated eligible Gemma tokens
composition:     100% structured non-thinking conversations
source:          /mnt/s8t/dataset-corpus/jingyaogong/minimind_dataset/sft_t2t.jsonl
template:        embedded GGUF chat template, enable_thinking=false
sequence limit:  8192
```

Phase 1 uses only rows that already contain explicit system/user/assistant roles.

Accepted rows preserve complete system/user/assistant conversations. Tool samples and stored
reasoning fields are excluded. Physical JSONL order is deterministic. Complete conversations stay
attention-isolated through packed `cu_seqlens`: FA2 consumes them directly for local layers, and
xFormers converts them to its block-diagonal causal bias for full layers. Special-token positions
count toward the unified token count and loss.

The source is consumed once. Its 5,109,432 rows are estimated from the completed 50M prefix to hold
roughly 1.87B eligible Gemma tokens. Reaching JSONL EOF completes Phase 1 normally, without
repeating rows. The final report records the actual count and `completion_reason: source_exhausted`.

### Phase 2 and Phase 3: deferred to H100 80GB

```text
Phase 2: materialize 50M complete-thinking direct hidden targets, up to 131072 tokens
Phase 3: continue training from Phase 1 without teacher residency
complete sanity profile: 50M non-thinking structured + 50M complete thinking = 100M
```

The long stages retain fixed buckets `8192,16384,32768,65536,131072` and non-reentrant activation
checkpointing. They require a 131072-token H100 memory gate. OOM terminates the run; no context or
batch fallback is allowed.

The current reasoning reservoir was counted with the retired reduced tokenizer. Direct inspection
finds 29,806,851 full Gemma prompt-plus-generation tokens across 21,115 rows, below the new 50M
Phase-2 requirement. It must be extended or regenerated before H100 execution; the Phase-2 process
performs this capacity scan before loading the teacher and terminates loudly when capacity is short.

The default controller invocation runs Phase 1 only. `--continue-deferred-h100-stages` later opens
the existing Phase-1 output directory and runs Phase 2/3; `--include-deferred-h100-stages` runs all
three stages in a fresh H100 output directory.
Likewise, `--gate-only` checks Phase 1 by default, while `--include-deferred-h100-gates` explicitly
adds the 131072-token Phase-2/3 gates.

Phase 1 always uses `configs/project01_student_phase1.json`. The former 50M and 300M boundaries are
observation or manual-stop points on this one trajectory. Passing `local_100m`, `server_350m`, or
`full_10b` to `short-distill` terminates before gate or CUDA work. The old configs remain usable
only as named deferred-stage profiles. Their legacy checkpoints have been deleted.

## 7. Optimization and precision

```text
optimizer:                 AdamW
peak LR:                  3e-4
betas:                    (0.9, 0.95)
epsilon:                  1e-8
weight decay:             0.01
gradient clip:            1.0
parameters/gradients:     BF16
Adam moments:             BF16
teacher targets:          scaled FP8 E4M3FN + BF16 scale
loss arithmetic:          FP32
optimizer-step target:    131072 real positions
```

The scheduler horizon is the estimated one-pass count of 1.87B tokens. Warmup covers its first 2%,
exactly 37.4M tokens. Cosine decay reaches 10% of peak at 1.87B, then holds that final rate if the
actual pass is longer. A controlled stop or resume does not reset it.

## 8. Runtime rules

- `.venv/bin/python` is the fixed Python entry point.
- `torch.compile`, FlashAttention 2, and xFormers 0.0.35 CUTLASS are mandatory under the fixed
  segmented-compile contract above.
- Paths and parameters come from checked-in configuration or explicit CLI arguments.
- Environment-variable configuration is forbidden.
- Missing files, hash or schema drift, malformed chat structure, tokenizer mismatch, non-finite
  values, compile changes, FA2/xFormers/CUTLASS/CUDA errors, OOM, and disk exhaustion terminate
  loudly.
- No backend, dtype, context, data, or batch-size fallback exists.

## 9. Phase-1 checkpoint and evaluation contract

Phase 1 atomically replaces `checkpoints/short-rolling.pt` at optimizer boundaries whenever global
eligible-token progress crosses a checked-in interval boundary. The canonical interval is 10M from
global token zero for the entire trajectory; an early signal checkpoint does not shift it. `SIGINT` or `SIGTERM`
requests a controlled stop: finish the current physical
microbatch, commit any partial accumulation, write metrics, save the rolling checkpoint, publish
`short_distill_interrupted_report.json`, and release the teacher and GPU. A second signal aborts
immediately.

Resume is always explicit. The controller accepts `--resume-checkpoint PATH`, verifies the complete
checkpoint provenance and profile, restores model/AdamW/scheduler/token/row/elapsed state, and
continues strictly after the saved physical JSONL row. If metrics contain optimizer rows newer than
the selected checkpoint, resume atomically trims them to the exact checkpoint boundary and tells
TensorBoard to purge the corresponding later events. Missing or inconsistent boundaries are fatal.
There is no automatic checkpoint discovery.

After each non-final rolling checkpoint is safely published, the resident teacher and student run
a prefill-only evaluation on fixed prompt IDs `1..10` using structured non-thinking formatting.
Evaluation runs at every 10M boundary. The final completion evaluation runs before immutable
`short-complete.pt` publication. Aggregate teacher/student entropy, top-1 agreement, equal-point
MSE/cosine, router-group and final-output metrics, and all 15 router-input MSE/cosine values append to
`periodic_eval_metrics.jsonl` and the existing training TensorBoard stream at the actual global-token
step. Resume reconciles this history to the selected checkpoint and completes a missing
checkpoint-boundary evaluation before reading another training batch. Evaluation failure terminates
the stage while leaving the already published checkpoint recoverable. A missing-eval repair purges
TensorBoard at the checkpoint step, replays the durable training row, and then publishes the full
evaluation so crash-partial events cannot survive.

Checkpoint evaluation computes teacher and student full-vocabulary logits in FP32 from the exact
final hidden position through the same frozen `token_embd.weight`, applies the teacher's logit
softcap, and reports entropy, top-1 token ID/piece, and top-1 agreement. These are evaluation-only
metrics; formal training still does not construct vocabulary logits.
