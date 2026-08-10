# Project01 Short Checkpoint and Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add recoverable short-stage training and checkpoint evaluation with full-vocabulary entropy and top-1 agreement.

**Architecture:** The short trainer saves one atomically replaced rolling checkpoint at optimizer boundaries and handles SIGINT/SIGTERM as a deferred stop request. Explicit resume restores every numerical state and resumes the deterministic structured stream after its last committed physical row. Evaluation reconstructs teacher and student full-vocabulary logits from exact final hidden vectors through the shared frozen vocabulary table.

**Tech Stack:** Python 3.10, PyTorch 2.10, llama.cpp CUDA hidden capture, SentencePiece, unittest, TensorBoard.

## Global Constraints

- Training loss remains `0.5 * raw MSE + 0.5 * (1 - cosine similarity)`.
- Local profile rolling interval remains exactly `10,000,000` eligible tokens.
- No environment-variable configuration, automatic resume, dtype fallback, CPU fallback, or attention fallback.
- Checkpoint writes occur only after an optimizer step with zero pending gradients.
- Eval uses full 262,144-token logits, FP32 teacher final hidden, shared frozen `E.T`, and softcap 30.
- Current training remains stopped throughout implementation and verification.

---

### Task 1: Deterministic structured-stream resume cursor

**Files:**
- Modify: `project01_student_data.py`
- Test: `tests/test_project01_student_data.py`

**Interfaces:**
- Produces: `StructuredChatTrainingStream(..., start_after_physical_row: int = -1)`.
- Produces: iteration that yields only rows whose zero-based physical index is greater than the cursor.

- [x] **Step 1: Write failing tests**

Add tests proving that cursor `1` yields rows `2...`, cursor `-1` preserves current behavior, a Boolean/non-integer cursor is rejected, and a cursor beyond EOF fails loudly.

- [x] **Step 2: Verify RED**

Run `.venv/bin/python -m unittest tests.test_project01_student_data` and confirm the constructor rejects the new argument.

- [x] **Step 3: Implement the cursor**

Validate `start_after_physical_row` as an integer at least `-1`. During physical JSONL enumeration, skip rows at or below the cursor. Track whether the cursor exists and raise at EOF if the requested cursor was never reached. Preserve original physical row numbers in yielded `LogicalSequence` objects.

- [x] **Step 4: Verify GREEN**

Run `.venv/bin/python -m unittest tests.test_project01_student_data` and confirm all data tests pass.

### Task 2: Rolling checkpoint and signal-stop controller

**Files:**
- Modify: `project01_student_checkpoint.py`
- Modify: `train_project01_student.py`
- Test: `tests/test_project01_student_checkpoint.py`
- Test: `tests/test_train_project01_student.py`

**Interfaces:**
- Produces: `ShortStageStopController.request(signum: int) -> None` and `stop_requested: bool`.
- Produces: `rolling_checkpoint_due(global_tokens: int, last_checkpoint_tokens: int, interval: int) -> bool`.
- Produces: `_save_short_rolling_checkpoint(...)` which atomically replaces `checkpoints/short-rolling.pt`.
- Extends checkpoint `scheduler_state` with `elapsed_seconds`.

- [x] **Step 1: Write failing unit tests**

Test exact threshold crossing, no duplicate write inside one interval, first signal setting a deferred request, second signal raising `KeyboardInterrupt`, atomic replacement of an existing rolling checkpoint, and rejection of a checkpoint containing pending gradients.

- [x] **Step 2: Verify RED**

Run the two checkpoint/trainer test modules and confirm failures identify the missing controller and rolling helpers.

- [x] **Step 3: Implement minimal checkpoint primitives**

Keep immutable stage checkpoints protected by `_save_stage_checkpoint`. Add a rolling writer that creates the same strict `CheckpointState`, stores cumulative elapsed seconds, and calls the existing atomic checkpoint writer on a fixed replaceable path. Validate interval inputs and global-token monotonicity explicitly.

- [x] **Step 4: Integrate signal handling at optimizer boundaries**

Install SIGINT/SIGTERM handlers only inside `run_short_distill_stage`, restore prior handlers in `finally`, and never save from the signal handler. After the current batch, force a partial optimizer step when necessary, emit its metric, save `short-rolling.pt`, write `short_distill_interrupted_report.json`, close teacher/writers through context-manager exit, and return status `interrupted`.

- [x] **Step 5: Verify GREEN**

Run `.venv/bin/python -m unittest tests.test_project01_student_checkpoint tests.test_train_project01_student`.

### Task 3: Explicit short-stage resume

**Files:**
- Modify: `train_project01_student.py`
- Modify: `run_project01_student_100m.py`
- Test: `tests/test_train_project01_student.py`
- Test: `tests/test_run_project01_student_100m.py`

**Interfaces:**
- Produces: CLI option `--resume-checkpoint PATH`, valid only with `--stage short-distill`.
- Extends: `run_short_distill_stage(..., resume_checkpoint_path: Path | None = None)`.

- [x] **Step 1: Write failing tests**

Test CLI rejection outside short-distill, explicit checkpoint loading, restoration of model/AdamW/global scheduler/optimizer step/elapsed time, metrics append mode, remaining-token calculation, and stream cursor `structured_physical_row` handoff. Verify mismatched phase/profile/provenance and missing metrics are fatal.

- [x] **Step 2: Verify RED**

Run trainer/controller tests and confirm the new CLI and resume path are absent.

- [x] **Step 3: Implement resume initialization**

For a new run, keep random model initialization, empty AdamW, token zero, fresh metrics, and cursor `-1`. For resume, load strict checkpoint provenance before model state, restore optimizer moments, verify BF16 state, restore token scheduler position and optimizer step, compute `remaining = structured_tokens - phase_eligible_tokens`, require positive remaining, require existing metrics, append JSONL, and instantiate the stream with `start_after_physical_row=cursor`.

- [x] **Step 4: Preserve controller semantics**

Pass the explicit checkpoint argument through the controller without discovery. Treat an interrupted child as interrupted rather than complete. Keep deferred H100 stages unavailable until short completion.

- [x] **Step 5: Verify GREEN**

Run `.venv/bin/python -m unittest tests.test_train_project01_student tests.test_run_project01_student_100m`.

### Task 4: Full-vocabulary evaluation metrics

**Files:**
- Create: `project01_eval_logits.py`
- Modify: `evaluate_project01_student.py`
- Test: `tests/test_project01_eval_logits.py`
- Test: `tests/test_evaluate_project01_student.py`

**Interfaces:**
- Produces: `DistributionMetrics(entropy: float, top1_id: int)`.
- Produces: `full_vocab_distribution_metrics(hidden: Tensor, embedding: Tensor, softcap: float = 30.0) -> DistributionMetrics`.
- Produces: `select_fixed_prompts(rows, prompt_ids: Sequence[int] | None)`.
- Extends eval records and report with entropy/top-1 fields and aggregate agreement.

- [x] **Step 1: Write failing math/report tests**

Use tiny hand-computable hidden/embedding tensors to verify softcap, entropy, and top-1. Test non-finite values, incorrect shapes/dtypes/devices, invalid softcap, invalid prompt IDs, per-record fields, aggregate means, and agreement rate.

- [x] **Step 2: Verify RED**

Run eval test modules and confirm failures identify the missing module and report fields.

- [x] **Step 3: Implement distribution metrics**

Require a single FP32 hidden row and a BF16 or FP32 `[vocab, hidden]` frozen embedding on the same device. Compute FP32 logits, apply `tanh(logits / 30) * 30`, validate exactly 262,144 logits in production integration, compute entropy using `log_softmax`, and return finite scalar entropy plus in-range argmax.

- [x] **Step 4: Integrate exact teacher/student eval**

Replace eval's scaled-FP8 teacher-target path with one exact llama.cpp `distillation_buffers_for_tokens(..., hidden_layer_numbers=TEACHER_LAYERS)` call per prompt. Use its FP32 tensors for hidden loss and teacher final logits. Run student with `return_logits=False`, use its final hidden last row for the same metric helper, decode top-1 pieces, record agreement, and release prompt tensors before continuing.

- [x] **Step 5: Add subset CLI and outputs**

Add repeatable `--prompt-id` restricted to IDs 1..100. With no IDs evaluate all 100. Extend JSON, summary PNG, and an evaluation TensorBoard writer with `eval/teacher_entropy`, `eval/student_entropy`, and `eval/top1_agreement` at the checkpoint token step.

- [x] **Step 6: Verify GREEN**

Run `.venv/bin/python -m unittest tests.test_project01_eval_logits tests.test_evaluate_project01_student`.

### Task 5: Documentation, complete verification, and CUDA resume gate

**Files:**
- Modify: `docs/project01_foundation_model.md`
- Modify: `docs/project01_student_distillation_design.md`
- Modify: `docs/project01_short_checkpoint_and_eval_design.md`
- Modify: `.gitignore`

**Interfaces:**
- Consumes all completed tasks.
- Produces a verified codebase without starting formal training.

- [x] **Step 1: Update active documentation**

Document rolling path, 10M interval, deferred signal behavior, explicit resume command, evaluation metrics, and the stopped 29,430,203-token experimental run. Mark generated training/evaluation artifacts ignored unless explicitly tracked through DVC.

- [x] **Step 2: Run complete CPU tests and static checks**

Run `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'`, compile changed Python modules, and run `git diff --check`.

- [x] **Step 3: Run a bounded CUDA checkpoint/resume integration gate**

Use a temporary workspace and tiny exact token budget. Complete one optimizer step, save a rolling checkpoint, release the GPU, explicitly resume from it, complete one further optimizer step, and verify model/optimizer/token/row continuity. Any OOM or CUDA failure stops verification.

- [x] **Step 4: Inspect final diff and status**

Confirm unrelated untracked reduced-tokenizer files remain untouched, generated artifacts are ignored, no formal training process exists, and TensorBoard may remain available for historical logs.
