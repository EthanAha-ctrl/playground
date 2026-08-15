# Ling TensorBoard TPS Sampling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Report four eligible-token throughput curves while limiting training TensorBoard writes to one sample per 2,000,000 tokens and web responses to 200 samples per tag.

**Architecture:** Keep durable per-trajectory JSONL unchanged. Pass the current eligible-token delta and cumulative wall time into a strict TensorBoard projection, and gate only the TensorBoard writer. Rebuild the safe historical event stream with 2M-token aggregation before restarting the dashboard.

**Tech Stack:** Python 3.10, PyTorch SummaryWriter, TensorBoard 2.20, pytest.

## Global Constraints

- JSONL, checkpoint, optimizer, loss, and periodic eval behavior remain unchanged.
- Training TensorBoard interval is exactly 2,000,000 eligible tokens.
- TensorBoard serves at most 200 scalar samples per tag.
- Invalid, non-finite, non-positive, or non-monotonic inputs fail loudly.
- Run only focused metric/dashboard tests.

---

### Task 1: TPS projection and 2M writer gate

**Files:**
- Modify: `ling_dashboard.py`
- Modify: `ling_phase1.py`
- Test: `tests/test_ling_phase1.py`

**Interfaces:**
- `project_training_metrics(values, *, eligible_tokens, elapsed_seconds)` returns four TPS tags and generic non-seconds metrics.
- `_TrainingMetricPublisher.publish(..., eligible_tokens, elapsed_seconds)` always appends JSONL and conditionally emits TensorBoard at the next 2M boundary.

- [ ] **Step 1: Write failing tests**

Add literal assertions that `8_000 / {2.0, 0.25, 0.5}` produces stage TPS and `8_000 / 4.0` produces end-to-end TPS. Publish records on both sides of 2M and assert every JSONL record exists while only the boundary-crossing record reaches the writer.

- [ ] **Step 2: Verify RED**

Run the two new tests and confirm failure due to the missing keyword arguments/TPS tags and absent 2M gate.

- [ ] **Step 3: Implement minimal production behavior**

Replace the seconds-to-FPS mapping with seconds-to-TPS tags, validate the two new inputs, and introduce `TRAINING_TENSORBOARD_INTERVAL_TOKENS = 2_000_000`. Derive the next boundary from the resume cursor; do not alter JSONL writes.

- [ ] **Step 4: Verify GREEN**

Run the two new tests plus the existing gradient-norm publication test.

- [ ] **Step 5: Commit**

Commit the TPS projection and writer gate as one implementation unit.

### Task 2: Aggregated history rebuild and live dashboard cap

**Files:**
- Modify: `ling_dashboard.py`
- Modify: `tests/test_ling_dashboard.py`
- Runtime: `runs/ling-router-distill/tensorboard/training`

**Interfaces:**
- `rebuild_training_history(..., checkpoint_elapsed_seconds, interval_tokens=2_000_000)` aggregates stage token deltas and seconds by interval and emits one exact checkpoint end-to-end TPS point.

- [ ] **Step 1: Write failing rebuild test**

Use hand-derived records spanning a 2M boundary. Assert one aggregated stage TPS point, no FPS/seconds tags, and an exact checkpoint end-to-end point.

- [ ] **Step 2: Verify RED**

Run only the new rebuild test and confirm the old per-record FPS rebuild fails its assertions.

- [ ] **Step 3: Implement minimal rebuild aggregation**

Validate token deltas and checkpoint elapsed time, accumulate eligible tokens and stage seconds until a 2M boundary crossing, and emit the aggregate. Preserve gradient norms only when a sampled bucket closes on a real optimizer step.

- [ ] **Step 4: Verify focused GREEN suite**

Run `tests/test_ling_dashboard.py` and the three Task 1 phase-one tests. Do not run the full repository suite.

- [ ] **Step 5: Rebuild and swap live history**

Rebuild through checkpoint token `120126264` with elapsed time `45429.091878169915`, validate the event file directly, stop the exact TensorBoard pane, swap directories recoverably, and restart with `--samples_per_plugin=scalars=200`.

- [ ] **Step 6: Verify live dashboard and commit**

Assert four TPS tags, no FPS/seconds tags, at most 200 HTTP points per tag, one TensorBoard process, and no Ling trainer/EngineCore. Commit the rebuild change.

### Task 3: Integrate

**Files:**
- Merge branch `codex/ling-router-rewrite` into `main`.

- [ ] **Step 1: Confirm worktrees are clean except known user-owned untracked directories**
- [ ] **Step 2: Fast-forward local `main` and run the same focused tests**
- [ ] **Step 3: Push `main` non-force to `origin`**
- [ ] **Step 4: Preserve the feature worktree because exact-provenance resume points to it**
