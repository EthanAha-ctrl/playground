# Ling Training Dashboard Metrics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Display Phase 1 pipeline performance as FPS, emit gradient norm only at optimizer steps, and rebuild the current TensorBoard training history without changing raw metrics or checkpoint provenance.

**Architecture:** Add one focused `ling_dashboard.py` projection/rebuild module. Phase 1 continues to durably append raw seconds to `metrics.jsonl`, passes the validated values through the projection only at the TensorBoard boundary, and omits gradient norm from non-step frames. A strict rebuild function consumes JSONL through the rolling checkpoint cursor and writes a new event stream into an exclusive temporary directory.

**Tech Stack:** Python 3.10, PyTorch 2.13, TensorBoard `SummaryWriter`, pytest, TensorBoard event accumulator.

## Global Constraints

- One frame is one physical packed Phase 1 training batch.
- TensorBoard tags are exactly `performance/teacher_target_fps`, `performance/student_forward_fps`, and `performance/loss_backward_fps`.
- Each FPS value is exactly `1.0 / corresponding_seconds`.
- `metrics.jsonl` retains the three raw `*_seconds` values and never receives derived FPS fields.
- Non-finite or non-positive elapsed values fail loudly.
- `optimization/gradient_norm` exists only on a real optimizer step.
- No config, model, optimizer, scheduler, cursor, RNG, or provenance field changes.
- The trainer and EngineCore remain stopped; TensorBoard is restarted only for the history swap.

---

### Task 1: TensorBoard projection and optimizer-step gradient semantics

**Files:**
- Create: `ling_dashboard.py`
- Modify: `ling_phase1.py:834-980,1590-1620`
- Test: `tests/test_ling_phase1.py`

**Interfaces:**
- Produces: `project_training_metrics(values: Mapping[str, object]) -> dict[str, float]`.
- Consumes: the already validated raw metric mapping returned by `_TrainingMetricPublisher._metrics`.
- Preserves: the JSONL payload written by `_TrainingMetricPublisher.publish`.

- [ ] **Step 1: Write the failing FPS projection test**

Add a test that publishes all three seconds fields through a real
`_TrainingMetricPublisher` with the existing fake writer. Assert the JSONL record
contains seconds and no FPS fields. Assert the writer contains the three reciprocal
FPS fields and no seconds fields.

- [ ] **Step 2: Run the FPS test and verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_ling_phase1.py::test_training_metric_publish_preserves_raw_seconds_and_projects_fps -q
```

Expected: FAIL because the writer still receives `*_seconds` tags.

- [ ] **Step 3: Implement the minimal projection**

Create `ling_dashboard.py` with the exact raw-to-dashboard mapping. Convert present
seconds fields to reciprocal FPS, reject collisions with pre-existing FPS names,
reject booleans/non-numeric/non-finite/non-positive elapsed values, and return a
sorted plain dictionary. In `_TrainingMetricPublisher.publish`, write `values` to
JSONL unchanged and call `project_training_metrics(values)` only for writer scalars.

- [ ] **Step 4: Run the FPS test and verify GREEN**

Run the command from Step 2. Expected: PASS.

- [ ] **Step 5: Write the failing step-only gradient test**

Add a two-frame-per-epoch Phase 1 fixture with `valid_tokens_per_step=24` and 12
valid tokens per frame. Assert each epoch's first JSONL record omits
`optimization/gradient_norm` and its second record contains a finite positive norm.
Assert the TensorBoard fake writer has exactly one gradient-norm scalar per optimizer
step.

- [ ] **Step 6: Run the gradient test and verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_ling_phase1.py::test_phase1_emits_gradient_norm_only_on_optimizer_steps -q
```

Expected: FAIL because non-step records currently contain `0.0`.

- [ ] **Step 7: Implement the minimal conditional metric**

Represent the frame norm as `None` before a step. Add
`optimization/gradient_norm` to the metric dictionary only after
`optimizer_step(...)` returns the real norm. Do not carry a previous value and do
not create a zero sentinel.

- [ ] **Step 8: Run focused and Phase 1 tests**

Run:

```bash
.venv/bin/python -m pytest tests/test_ling_phase1.py tests/test_ling_launch_observer.py -q
```

Expected: all tests pass.

- [ ] **Step 9: Commit Task 1**

```bash
git add ling_dashboard.py ling_phase1.py tests/test_ling_phase1.py
git commit -m "feat: report Ling training FPS and step norms"
```

### Task 2: Strict current-history rebuild and live dashboard replacement

**Files:**
- Modify: `ling_dashboard.py`
- Create: `tests/test_ling_dashboard.py`
- Modify: `docs/superpowers/specs/2026-08-15-ling-training-dashboard-metrics-design.md` only if test evidence reveals a contradiction

**Interfaces:**
- Produces: `rebuild_training_history(metrics_path: Path, destination: Path, *, checkpoint_tokens: int, provenance_digest: str, writer_factory: Callable | None = None) -> RebuildReport`.
- Consumes: durable Phase 1 `metrics.jsonl`, exact rolling checkpoint token cursor, and exact provenance digest.
- Requires: `destination` and `destination + '.tmp'` are absent and have no symlink ancestors.

- [ ] **Step 1: Write failing rebuild tests**

Cover a history containing non-step zero sentinels, positive step norms, three raw
seconds values, and a valid uncheckpointed tail. Assert that only records through
the checkpoint are written; seconds become FPS; zeros disappear; positive norms
remain only at step increments. Add fatal tests for provenance drift, token
regression, step jumps, non-step positive norms, step zero/missing norms,
non-positive elapsed values, a torn JSONL tail, and unsafe destination paths.

- [ ] **Step 2: Run rebuild tests and verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_ling_dashboard.py -q
```

Expected: collection/import failure because the rebuild interface is absent.

- [ ] **Step 3: Implement strict JSONL validation and rebuild**

Parse every complete line with exact schema validation. Require strictly increasing
global tokens, optimizer steps that stay equal or increase by exactly one, matching
provenance, and finite numeric metrics. Infer legacy optimizer-step records from
step increments. Strip a zero norm only from a non-step record; require a positive
norm on every step increment. Retain records only through `checkpoint_tokens`,
write projected scalars through an injected or real SummaryWriter, flush/close in
all successful paths, and return counts plus emitted tags.

- [ ] **Step 4: Run rebuild tests and verify GREEN**

Run the command from Step 2. Expected: all tests pass.

- [ ] **Step 5: Run the full repository test suite**

Run:

```bash
.venv/bin/python -m pytest tests -q \
  --deselect tests/test_vllm_ling_taps_patch.py::test_patch_targets_and_shared_checkout_have_one_strict_lifecycle_state
```

Then run:

```bash
.venv/bin/python -m pytest \
  tests/test_vllm_ling_taps_patch.py::test_patch_targets_and_shared_checkout_have_one_strict_lifecycle_state -q
```

Expected: all tests pass and no warning is silently ignored.

- [ ] **Step 6: Commit Task 2**

```bash
git add ling_dashboard.py tests/test_ling_dashboard.py
git commit -m "feat: rebuild Ling TensorBoard training history"
```

- [ ] **Step 7: Fast-forward main to the retained training worktree**

Run `git merge --ff-only codex/ling-router-rewrite` on `main`. Verify both
worktrees resolve to the same commit before any future resume.

- [ ] **Step 8: Build and validate replacement events**

Load `rolling.pt` strictly, call `rebuild_training_history` into a sibling temporary
directory, then use TensorBoard's event accumulator to require the three FPS tags,
forbid the three seconds tags, and require every gradient-norm value to be positive.

- [ ] **Step 9: Replace and restart TensorBoard**

Resolve the exact `ling-router-tensorboard` pane/PID, send one graceful interrupt,
wait for exit, move the legacy `tensorboard/training` directory to one exact backup
path, move the validated replacement into place, start the same TensorBoard command,
and verify HTTP `/data/runs`. Delete the backup only after the live dashboard exposes
the validated tags.

- [ ] **Step 10: Final process and state verification**

Require no trainer, no Ling EngineCore, one TensorBoard process, only the unrelated
34 MiB GPU process, exact rolling checkpoint cursor 120,126,264/885, clean tracked
worktree state, and no temporary or backup event directory.
