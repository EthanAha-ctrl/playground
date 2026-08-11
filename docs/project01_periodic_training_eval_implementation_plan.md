# Project01 Periodic Training Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Automatically run fixed prefill evaluation at every Phase-1 rolling-checkpoint milestone and publish its scalars into the active training TensorBoard stream.

**Architecture:** A focused `project01_periodic_eval.py` module owns global milestone decisions, strict periodic-eval JSONL history, prompt aggregation, and the resident teacher/student evaluation pass. The short trainer saves the rolling checkpoint before evaluation, reuses its resident models, writes evaluation JSONL and TensorBoard at the actual global-token step, and reruns a missing checkpoint-boundary evaluation on explicit resume.

**Tech Stack:** Python 3.10, PyTorch 2.10, llama.cpp CUDA hidden capture, SentencePiece, TensorBoard, unittest.

## Global Constraints

- The local profile evaluates at global 10M, 20M, 30M, 40M, and 50M milestones.
- Milestones remain anchored to global token zero after an early signal checkpoint and resume.
- Periodic evaluation uses fixed prompt IDs `1..10`, structured non-thinking formatting, and prefill only.
- The resident teacher, student, and frozen 262,144-token vocabulary table are reused.
- No second process, model reload, autoregressive generation, environment-variable configuration, or fallback is allowed.
- A non-final rolling checkpoint is atomically published before its evaluation begins.
- Evaluation failure is fatal; the published checkpoint remains recoverable.
- Formal training stays stopped throughout implementation and verification.

---

### Task 1: Global milestone and strict history primitives

**Files:**
- Create: `project01_periodic_eval.py`
- Modify: `train_project01_student.py`
- Test: `tests/test_project01_periodic_eval.py`
- Test: `tests/test_train_project01_student.py`

**Interfaces:**
- Produces: `periodic_milestone_due(global_tokens: int, last_tokens: int, interval_tokens: int) -> bool`.
- Produces: `PeriodicEvalJsonlWriter(path: Path, resume: bool)`.
- Produces: `reconcile_periodic_eval_metrics(path: Path, checkpoint_global_tokens: int) -> int`.
- Changes: `rolling_checkpoint_due(...)` to use global interval buckets instead of distance from an early checkpoint.

- [x] **Step 1: Write failing milestone tests**

Add cases proving that an early checkpoint at 2.2M still triggers at 10M, a 10.1M checkpoint next triggers at 20M, no milestone is duplicated inside one bucket, and invalid/non-monotonic counters fail loudly.

- [x] **Step 2: Verify RED**

Run `.venv/bin/python -m unittest tests.test_project01_periodic_eval tests.test_train_project01_student` and confirm the missing module/global-bucket behavior fails.

- [x] **Step 3: Implement global-bucket decisions**

Validate exact integer inputs and return `global_tokens // interval_tokens > last_tokens // interval_tokens`. Keep `global_tokens >= last_tokens` mandatory.

- [x] **Step 4: Write failing history tests**

Test fresh creation, strict increasing global-token rows, finite fixed fields, atomic trimming of rows newer than a selected checkpoint, missing-file behavior before the first milestone, malformed JSON, duplicate steps, and a history row beyond the selected checkpoint.

- [x] **Step 5: Implement strict history**

Store one aggregate JSON object per milestone in `periodic_eval_metrics.jsonl`, flush and fsync every append, and reconcile through a temporary file plus `os.replace`. Return zero for an absent history; never synthesize a metric row.

- [x] **Step 6: Verify GREEN**

Run `.venv/bin/python -m unittest tests.test_project01_periodic_eval tests.test_train_project01_student`.

### Task 2: Resident periodic evaluation and TensorBoard scalars

**Files:**
- Modify: `project01_periodic_eval.py`
- Modify: `project01_student_checkpoint.py`
- Test: `tests/test_project01_periodic_eval.py`
- Test: `tests/test_project01_student_checkpoint.py`

**Interfaces:**
- Produces: `build_periodic_eval_report(prompt_records, global_eligible_tokens) -> dict[str, Any]`.
- Produces: `run_periodic_training_evaluation(teacher, student, tokenizer, chat_template_source, frozen_embedding, global_eligible_tokens, prompt_ids=PERIODIC_PROMPT_IDS) -> dict[str, Any]`.
- Produces: `TensorBoardMetricWriter.write_periodic_eval(metrics: Mapping[str, Any]) -> None`.

- [x] **Step 1: Write failing aggregation tests**

Use two hand-built prompt records to verify mean teacher/student entropy, agreement rate, aggregate hidden MSE/cosine, all 15 per-layer metrics, prompt count, objective, and global-token step. Reject missing layers, duplicate prompt IDs, invalid agreement, non-finite values, and prompt sets other than IDs `1..10` for production aggregation.

- [x] **Step 2: Verify RED**

Run `.venv/bin/python -m unittest tests.test_project01_periodic_eval` and confirm report construction is absent.

- [x] **Step 3: Implement the resident evaluator**

Load fixed prompt IDs `1..10`, apply the GGUF chat template with `enable_thinking=false`, call exact teacher hidden extraction and student `return_logits=False`, compute direct FP32 hidden MSE/cosine over every prompt position, and call `full_vocab_distribution_metrics` on the final prefill position. Aggregate only scalar Python values and release prompt tensors before continuing.

- [x] **Step 4: Write failing TensorBoard tests**

Require the five aggregate tags plus 30 per-layer tags at `global_eligible_tokens`, and reject missing, unknown, non-finite, or incorrectly typed periodic fields.

- [x] **Step 5: Implement TensorBoard emission**

Add a strict `write_periodic_eval` method to the existing training writer so periodic eval shares the same event stream and global token axis.

- [x] **Step 6: Verify GREEN**

Run `.venv/bin/python -m unittest tests.test_project01_periodic_eval tests.test_project01_student_checkpoint`.

### Task 3: Short-trainer checkpoint/eval sequencing and resume repair

**Files:**
- Modify: `train_project01_student.py`
- Test: `tests/test_train_project01_student.py`
- Test: `tests/test_run_project01_student_100m.py`

**Interfaces:**
- Consumes: milestone, history, resident evaluator, and TensorBoard interfaces from Tasks 1–2.
- Produces: automatic evaluation after non-final rolling checkpoint publication and at the 50M completion milestone.

- [x] **Step 1: Write failing sequencing tests**

Test that a 10M milestone orders actions as training metric → checkpoint → eval JSONL/TensorBoard, that 50M skips rolling replacement and evaluates before final completion, that a 2.2M signal checkpoint causes no eval, and that eval failure propagates after checkpoint publication.

- [x] **Step 2: Write failing resume tests**

Test resume from 2.2M schedules the next eval at 10M, resume from a 10M checkpoint with no matching eval reruns eval before the next batch, and resume with an existing matching eval does not duplicate it. Reconcile eval history alongside training metrics.

- [x] **Step 3: Verify RED**

Run `.venv/bin/python -m unittest tests.test_train_project01_student tests.test_run_project01_student_100m` and confirm automatic eval calls are absent.

- [x] **Step 4: Integrate the trainer**

Open the periodic JSONL writer beside training JSONL/TensorBoard, reconcile history before model execution, evaluate missing resume milestones immediately after the resident teacher opens, and invoke periodic evaluation after each committed optimizer step that crosses a new global bucket. Preserve the signal-safe checkpoint path and final immutable checkpoint behavior.

- [x] **Step 5: Verify GREEN**

Run `.venv/bin/python -m unittest tests.test_train_project01_student tests.test_run_project01_student_100m`.

### Task 4: Documentation and bounded CUDA verification

**Files:**
- Modify: `docs/project01_foundation_model.md`
- Modify: `docs/project01_student_distillation_design.md`
- Modify: `docs/project01_short_checkpoint_and_eval_design.md`
- Modify: `tests/integration_project01_three_stage_cuda.py`

**Interfaces:**
- Produces: verified resident one-prompt CUDA periodic-eval coverage without restarting formal training.

- [x] **Step 1: Update active documentation**

Document fixed local 10M milestones, prompt IDs `1..10`, prefill-only behavior, JSONL/TensorBoard tags, checkpoint-before-eval ordering, global-zero anchoring, and resume repair.

- [x] **Step 2: Extend the real short CUDA gate**

After its existing optimizer step, reuse the gate's resident teacher/student and run periodic eval for prompt ID 1. Require finite entropy and hidden metrics plus in-range top-1 IDs; any CUDA/OOM/runtime failure terminates the gate.

- [x] **Step 3: Run complete verification**

Run `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'`, compile all changed Python modules, and run `git diff --check`.

- [x] **Step 4: Run the bounded CUDA gate**

Run the Phase-1 CUDA gate outside the sandbox with a temporary report. Confirm the existing 8,192-token training step and one-prompt resident periodic evaluation both pass. Do not start formal training.

- [x] **Step 5: Inspect final state**

Confirm no training process exists, the stopped 2,223,817-token checkpoint remains untouched, generated training artifacts remain ignored, and the three unrelated reduced-tokenizer files remain untracked.
