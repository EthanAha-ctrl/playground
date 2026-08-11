# Project01 Raw Hidden MSE and Native TensorBoard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace hidden-channel CE with raw projected-hidden MSE, add mandatory native
TensorBoard metrics, re-gate the unchanged three-process runtime, and restart `local_100m` from
Phase 1.

**Architecture:** Teacher hidden targets remain `teacher_hidden_fp32 @ frozen_basis_fp32`, are
stored as per-row scaled FP8, and decode only for each active 2,048-position loss chunk. Hidden
loss becomes equal-layer FP32 MSE over valid positions and 768 coordinates. Each student-training
process writes JSONL and TensorBoard scalars from the same metric dictionary; Stage 2 writes no
training events.

**Tech Stack:** Python 3.10, PyTorch 2.10, TensorBoard, llama.cpp CUDA, FlashAttention 2,
unittest, uv.

## Global Constraints

- Preserve the 8K/128K three-process runtime, FP8 targets, output KD, optimizer, schedule,
  compile buckets, context limits, phase ordering, and all fail-loud behavior.
- Current channel-CE artifacts and checkpoints are immutable baseline data and cannot be resumed.
- Fixed objective identifier: `raw_projected_hidden_mse_v1`.
- Fixed loss: `0.9 * hidden_mse + 0.1 * output_kd`.
- Hidden MSE uses no softmax, centering, whitening, normalization, temperature, cosine term, or
  auxiliary term.
- Native TensorBoard is mandatory for formal student-training stages. No sidecar or disabled
  fallback exists.
- TensorBoard path: `<output-dir>/tensorboard/`; global step: cumulative eligible tokens.
- Any non-finite metric, TensorBoard import/open/write/flush/close failure, CUDA OOM, child
  nonzero exit, graph break, or recompile is fatal.
- Historical note: `artifacts/project01/student_local_100m_e307ce1/` was retired with the
  768-wide/PCA pipeline and later removed from local storage.

---

### Task 1: Objective identity and raw projected-hidden MSE

**Files:**
- Modify: `project01_student_config.py`
- Modify: `configs/project01_student_100m.json`
- Modify: `configs/project01_student_350m.json`
- Modify: `configs/project01_student_10b.json`
- Modify: `project01_student_loss.py`
- Modify: `tests/test_project01_student_config.py`
- Modify: `tests/test_project01_student_loss.py`

**Interfaces:**
- Consumes: existing projected teacher targets and `valid_mask`.
- Produces: `hidden_projected_mse(...) -> HiddenLossOutput` and config field
  `hidden_objective == "raw_projected_hidden_mse_v1"`.

- [x] Add config tests requiring the exact objective identifier and rejecting a missing or stale
  identifier.
- [x] Add a literal MSE test whose expected value is calculated from selected positions and all
  hidden coordinates.
- [x] Add a shift-sensitivity test proving that adding one constant to every student channel
  increases MSE.
- [x] Run the focused tests and confirm failure against the channel-CE implementation.
- [x] Replace direct and chunked hidden CE with per-position
  `square(student.float() - teacher.float()).mean(dim=-1)`, masked token summation, and equal-layer
  averaging.
- [x] Rename active symbols and metrics from `hidden_ce` to `hidden_mse`; retain output KD exactly.
- [x] Run the focused tests and require all to pass.

### Task 2: Strict native TensorBoard writer

**Files:**
- Modify: `pyproject.toml`
- Modify: `uv.lock`
- Modify: `project01_student_checkpoint.py`
- Modify: `train_project01_student.py`
- Modify: `tests/test_project01_student_checkpoint.py`
- Modify: `tests/test_train_project01_student.py`

**Interfaces:**
- Consumes: the same complete metric dictionary written to JSONL.
- Produces: `TensorBoardMetricWriter(log_dir: Path)` with `write(metrics)` and context-manager
  close semantics.

- [x] Add the pinned TensorBoard dependency and update the lock without recreating `.venv`.
- [x] Add tests with a mocked `SummaryWriter` proving every required tag, cumulative-token
  `global_step`, per-step flush, and close.
- [x] Add tests proving unknown fields, non-finite values, open/write/flush/close exceptions, and
  missing TensorBoard support propagate as fatal errors.
- [x] Run focused tests and confirm failure before the writer exists.
- [x] Build one metric dictionary per optimizer step, validate it once, write it to JSONL, then
  write the required TensorBoard scalars. Stage 1 opens a new event directory; Stage 3 opens the
  same directory and continues at restored cumulative eligible tokens.
- [x] Keep gate-only and Stage 2 free of TensorBoard event files.
- [x] Run focused tests and require all to pass.

### Task 3: Metrics, evaluation, and compatibility

**Files:**
- Modify: `project01_student_checkpoint.py`
- Modify: `evaluate_project01_student.py`
- Modify: `tests/test_project01_student_checkpoint.py`
- Modify: `tests/test_evaluate_project01_student.py`

**Interfaces:**
- Consumes: new rows containing `objective=raw_projected_hidden_mse_v1` and `hidden_mse`.
- Produces: MSE-aware summaries while explicitly labeling old `hidden_ce` rows as the baseline
  objective when evaluating the preserved stopped run.

- [x] Add schema tests for the new objective and metric key.
- [x] Add evaluation tests proving old and new objectives are labeled separately and mixed rows
  fail instead of joining one curve.
- [x] Update summary labels and report fields to use layerwise hidden MSE for the new objective.
- [x] Run focused tests and require all to pass.

### Task 4: Full verification, CUDA gates, and Phase-1 restart

**Files:**
- Modify: `docs/project01_foundation_model.md` only if implementation details differ from the
  approved contract.
- Create at runtime: `reports/project01_student_three_stage_cuda_gate_mse.json`
- Create at runtime: a new output directory whose name includes `mse`; never reuse the baseline
  directory.

**Interfaces:**
- Consumes: passing CPU tests, exact config hash, existing teacher/PCA/tokenizer/corpus artifacts.
- Produces: a passing three-stage CUDA gate and one live Phase-1 controller.

- [x] Run all Project01 CPU tests and the complete repository CPU suite.
- [x] Run Python compilation and `git diff --check`.
- [x] Run the real 8K short-distill CUDA child, near-128K materialize-long child, matching
  teacher-free long-distill child, and parent isolation checks under the new config hash.
- [x] Stop immediately on CUDA OOM or any nonzero child; do not change context, batch, FP8,
  compile buckets, trajectory length, or loss chunk size.
- [x] Start one named tmux controller from a new output directory at Phase 1.
- [x] Verify exactly one controller and short-distill child, `controller_status.json` status
  `running`, nonzero GPU work, a TensorBoard event file, and the first finite JSONL row containing
  `objective=raw_projected_hidden_mse_v1` and `hidden_mse`.
