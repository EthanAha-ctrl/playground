# Project01 Short-Stage Checkpoint and Evaluation Design

Date: 2026-08-10
Status: periodic in-training evaluation implemented and verified

## Scope

This change makes the 50M structured short-distillation stage resumable and makes checkpoint
evaluation report full-vocabulary entropy and top-1 agreement. It does not change the student
architecture, training loss, teacher runtime, optimizer, learning-rate schedule, data order, or
token budgets. It does not restart training.

## Rolling and interrupted checkpoints

The short stage writes `checkpoints/short-rolling.pt` atomically whenever global eligible-token
progress crosses the profile's checked-in `rolling_checkpoint_tokens` interval. For the local 100M
profile the interval remains exactly 10M tokens. The rolling path is deliberately replaced; the
temporary file plus atomic rename prevents a partially written checkpoint from appearing valid.

`SIGINT` and `SIGTERM` set an in-process stop request. The trainer finishes the current physical
microbatch, forces any partial gradient accumulation into one optimizer step, writes its metrics,
updates `short-rolling.pt`, writes an explicit interrupted-stage report, and exits without entering
another microbatch. A second termination signal aborts immediately. `SIGKILL`, kernel failure,
power loss, and process corruption cannot request a final checkpoint; the latest periodic rolling
checkpoint remains the recovery boundary.

Every rolling checkpoint contains the complete trainable BF16 model state, BF16 AdamW moments,
optimizer-step count, global and phase eligible-token counters, last fully consumed structured
physical row, cumulative elapsed time, profile name, software versions, and existing provenance
hashes. Checkpoints are written only with zero pending gradient positions.

## Explicit resume

Short-stage resume requires an explicit `--resume-checkpoint` path. Automatic checkpoint discovery
is forbidden. Resume verifies checkpoint schema, profile, configuration hash, CUDA-gate hash,
teacher GGUF hash, tokenizer hash, structured corpus hash, reasoning-manifest hash, phase, output
directory state, and metrics presence before loading model or optimizer state.

The structured stream starts strictly after the checkpoint's last consumed physical row and is
given the exact remaining eligible-token budget. Model state, AdamW moments, optimizer-step count,
global scheduler position, phase progress, and cumulative elapsed time resume from the checkpoint.
Before append, JSONL metrics must contain the exact checkpoint token and optimizer-step boundary.
Rows after that boundary are atomically removed, and TensorBoard receives the matching purge step so
crash-era events after the checkpoint do not survive as valid history. New metrics append to the
existing file and TensorBoard writes into the existing log directory.
Any cursor regression, duplicate row, missing file, schema drift, hash drift, non-finite state, or
unsupported phase is fatal.

Successful completion still publishes immutable `checkpoints/short-complete.pt` at exactly 50M
structured eligible tokens. The rolling checkpoint remains a recovery artifact and cannot be
mistaken for completion.

## Evaluation logits and metrics

Evaluation supports either the complete fixed 100-prompt set or an explicit prompt ID subset. Prompt
ID 1 is the requested smoke test:

```text
What is the capital of France? Answer in one sentence.
```

For each prompt, evaluation takes the final prefill position. The teacher final hidden is retained
in FP32 directly from llama.cpp CUDA, without scaled-FP8 target quantization. The student final
hidden uses its inference result. Both hidden vectors are projected through the same frozen full
Gemma vocabulary table `E.T`, producing exactly 262,144 logits, followed by the same Gemma logit
softcap.

Each prompt record contains teacher entropy, student entropy, teacher top-1 token ID and piece,
student top-1 token ID and piece, and Boolean top-1 agreement. Entropy is computed from the complete
softmax distribution in FP32. The report contains mean teacher entropy, mean student entropy, and
top-1 agreement rate. The existing generated text and hidden-alignment results remain present.

The JSON report, summary PNG, and evaluation TensorBoard directory expose the aggregate metrics.
Evaluation never writes into training metrics. Wrong vocabulary width, hidden width, dtype, device,
softcap, prompt ID, non-finite logits, invalid probabilities, or out-of-range top-1 IDs is fatal.

## Automatic periodic evaluation

Phase 1 automatically evaluates at each global
`rolling_checkpoint_tokens` milestone. The local profile therefore evaluates when progress first
crosses 10M, 20M, 30M, 40M, and 50M eligible tokens. Milestones stay anchored to global token zero;
an early signal checkpoint does not shift the next milestone.

At a non-final milestone, the trainer commits the optimizer step, writes training metrics, atomically
publishes `short-rolling.pt`, and then evaluates fixed prompt IDs `1..10`. The 50M milestone runs the
same evaluation before publishing `short-complete.pt`. Evaluation reuses the teacher, student, and
frozen vocabulary table already resident in the training process. It does not launch another
process, reload either model, allocate a second vocabulary table, or generate autoregressive text.

Each prompt uses structured non-thinking formatting and one prefill pass. The trainer computes exact
FP32 teacher/student full-vocabulary entropy and top-1, plus direct hidden MSE and cosine similarity
over all prompt positions and all 15 semantic stages. Aggregate and per-layer scalars are appended to
`periodic_eval_metrics.jsonl` and written into the existing training TensorBoard event stream at the
actual checkpoint token count:

```text
eval/teacher_entropy
eval/student_entropy
eval/top1_agreement
eval/hidden_mse
eval/hidden_cosine_similarity
eval/hidden_layer_1_mse ... eval/hidden_layer_15_mse
eval/hidden_layer_1_cosine_similarity ... eval/hidden_layer_15_cosine_similarity
```

The periodic JSONL is strict and monotonic. Explicit resume reconciles it to the selected checkpoint.
If a checkpoint was published but its scheduled evaluation did not finish, resume reruns that
evaluation before consuming another training batch. In that repair path, TensorBoard purges the
checkpoint step itself, replays the durable training-metric row at that step, and then writes the
complete evaluation. This removes any partial eval events left by a crash between TensorBoard and
JSONL publication. An evaluation error terminates the stage after the checkpoint remains safely
published; no prompt, metric, dtype, device, or runtime fallback is allowed.

## Verification

Unit tests cover rolling-threshold decisions, atomic rolling replacement, signal-stop state,
resume cursor/budget behavior, provenance rejection, model/optimizer/scheduler restoration,
full-vocabulary entropy/top-1 calculations, report aggregation, prompt-ID selection, and failure on
invalid inputs. Verification on 2026-08-10 passed 248 unit tests with 4 hardware-conditioned skips,
the real 8,192-token teacher/student CUDA forward-backward gate, and a CUDA
save/release/explicit-resume/second-step continuity gate. The bounded CUDA gate reused its resident
teacher, student, and frozen vocabulary table for a one-prompt periodic prefill evaluation after the
8,192-token optimizer step. The evaluation produced finite entropy and hidden metrics, then the
process released the GPU. Formal training was not started.
