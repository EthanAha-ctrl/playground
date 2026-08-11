# Project01 Unified Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the three selectable Phase 1 budgets with one complete structured-source pass using an estimated 1.87B learning-rate schedule and 10M checkpoints.

**Architecture:** Add one strict `unified_phase1` profile and require it at the `short-distill` stage boundary. Preserve the three legacy profiles only for deferred long-stage compatibility, while updating active documentation and entrypoints to point at the canonical Phase 1 config.

**Tech Stack:** Python 3.10, dataclasses, JSON configuration, unittest, PyTorch training controller.

## Global Constraints

- Canonical Phase 1 consumes the structured source exactly once.
- Scheduler horizon is exactly `1,870,000,000` estimated tokens with `warmup_fraction=0.02`.
- Rolling checkpoints and periodic evaluations occur every `10,000,000` eligible tokens.
- Source EOF below the ceiling completes Phase 1 without repeating the corpus.
- Legacy profiles must fail loudly when passed to `short-distill`.
- Phase 2/3 token budgets and manifests remain unchanged.
- No environment-variable configuration and no fallback behavior.

---

### Task 1: Canonical configuration contract

**Files:**
- Create: `configs/project01_student_phase1.json`
- Modify: `project01_student_config.py`
- Test: `tests/test_project01_student_config.py`

**Interfaces:**
- Produces: `UNIFIED_PHASE1_PROFILE_NAME: str`
- Produces: `require_unified_phase1_profile(config: Project01StudentConfig) -> None`

- [x] **Step 1: Write failing config tests**

Add tests that load `configs/project01_student_phase1.json`, assert profile
`("unified_phase1", 1_870_000_000, 0, 10_000_000)`, assert the scheduler warmup is
37.4M, and assert each legacy profile is rejected by
`require_unified_phase1_profile`.

- [x] **Step 2: Run the config tests and verify failure**

Run `.venv/bin/python -m unittest tests.test_project01_student_config` and confirm failure because
the canonical config/helper does not exist.

- [x] **Step 3: Implement the strict profile**

Add the fixed profile budget, checked-in JSON, exported profile name, and fail-loud helper. Do not
change any legacy long-stage budget or path.

- [x] **Step 4: Run the config tests and verify success**

Run `.venv/bin/python -m unittest tests.test_project01_student_config` and require a clean pass.

### Task 2: Enforce the canonical profile at Phase 1 runtime

**Files:**
- Modify: `train_project01_student.py`
- Test: `tests/test_train_project01_student.py`

**Interfaces:**
- Consumes: `require_unified_phase1_profile(config)`
- Produces: `run_short_distill_stage(...)` rejection before teacher/model allocation.

- [x] **Step 1: Write the failing stage-boundary test**

Add a test proving `short-distill` rejects `local_100m` before entering CUDA work while the
canonical profile reaches the existing runtime-input validation boundary.

- [x] **Step 2: Run the targeted test and verify failure**

Run `.venv/bin/python -m unittest tests.test_train_project01_student` and confirm legacy Phase 1 is
still accepted before the production edit.

- [x] **Step 3: Add the Phase 1 guard**

Call `require_unified_phase1_profile` immediately after loading configuration in the short-stage
entrypoint. Keep materialize-long and long-distill unchanged.

- [x] **Step 4: Run the targeted tests and verify success**

Run `.venv/bin/python -m unittest tests.test_train_project01_student` and require a clean pass.

### Task 3: Active entrypoints and documentation

**Files:**
- Modify: `run_project01_student_out_of_box.py`
- Modify: `project01_hybrid_tail_diagnostic.py`
- Modify: `docs/project01_foundation_model.md`
- Modify: `docs/project01_student_distillation_design.md`
- Test: `tests/test_run_project01_student_100m.py`

**Interfaces:**
- Consumes: `configs/project01_student_phase1.json`
- Produces: active Phase 1 commands and diagnostics that use the canonical config.

- [x] **Step 1: Write failing path assertions**

Add tests that require active Phase 1 commands and runtime constants to reference
`configs/project01_student_phase1.json` and require the 10M interval.

- [x] **Step 2: Run the controller tests and verify failure**

Run `.venv/bin/python -m unittest tests.test_run_project01_student_100m` and confirm stale 100M
references fail the new assertions.

- [x] **Step 3: Update active references and normative docs**

Replace active 100M Phase 1 paths and wording with the canonical trajectory, 1.87B scheduler
horizon, 37.4M warmup, and 10M stop/eval boundaries.

- [x] **Step 4: Run focused and full CPU verification**

Run `.venv/bin/python -m unittest tests.test_project01_student_config tests.test_train_project01_student tests.test_run_project01_student_100m`, then run the repository's complete unit-test command if the focused suite passes.

### Task 4: Final review

**Files:**
- Review all modified files.

**Interfaces:**
- Produces: a clean, internally consistent working tree ready for user review.

- [x] **Step 1: Search for active legacy Phase 1 references**

Search code, current normative docs, and configs for `local_100m`, `server_350m`, and active
`project01_student_100m.json` Phase 1 invocations. Classify historical plan references without
rewriting history.

- [x] **Step 2: Inspect the diff and repository status**

Confirm only intended files changed, no artifacts were added, and no training process was started.

- [x] **Step 3: Report verification evidence**

Report exact tests run and any remaining legacy files retained solely for deferred Phase 2/3.

### Task 5: Finite-source completion

**Files:**
- Modify: `project01_student_data.py`
- Modify: `train_project01_student.py`
- Test: `tests/test_project01_student_data.py`
- Test: `tests/test_train_project01_student.py`

**Interfaces:**
- Produces: `StructuredChatTrainingStream(..., stop_at_eof=True)` with explicit exhaustion state.
- Produces: `resolve_short_completion(...) -> str` accepting only verified `source_exhausted`.

- [x] **Step 1: Test clean finite-source exhaustion**

Require the opt-in Phase 1 stream policy to yield every valid row once, expose its accepted token
count, and mark source exhaustion without changing the default fail-loud capacity contract.

- [x] **Step 2: Test completion classification**

Require source EOF after one pass to be the valid completion reason and reject an unexplained early
iterator end.

- [x] **Step 3: Wire Phase 1 and final evaluation**

Enable the finite-source policy only in `short-distill`, commit partial accumulation at EOF, run a
final evaluation at the actual token count, and publish the completion reason in the final report.

- [x] **Step 4: Run focused and full verification**

Run the structured-stream, trainer, config, checkpoint, and controller suites followed by complete
unit-test discovery.
