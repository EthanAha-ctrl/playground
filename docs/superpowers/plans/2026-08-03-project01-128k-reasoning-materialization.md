# Project01 128K Reasoning Materialization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Gate a 131,072-position llama.cpp teacher with two deterministic samples, then launch a resumable detached job that materializes at least 50,000,000 valid reasoning positions for a count-weighted 300M/50M PCA population.

**Architecture:** A pure Python trajectory-contract module owns special-token validation, eligible counts, provenance, atomic shards, and resume state. A fixed materializer streams the source JSONL in physical order and calls the existing llama.cpp CUDA teacher. A small gate/launcher produces independent 128K inspection artifacts and starts the materializer in a named tmux session only after all launch conditions pass.

**Tech Stack:** Python 3.10, unittest, SentencePiece, NumPy, llama.cpp C API, CUDA, tmux, atomic JSON/JSONL files.

## Global Constraints

- Hard context limit is exactly 131,072 positions.
- Default `n_batch=min(n_ctx,4096)` and `n_ubatch=min(n_batch,512)`.
- PCA populations are exactly 300,000,000 raw-prefill and 50,000,000 complete-reasoning eligible positions.
- Final covariance uses actual counts, giving raw/reasoning weights 6/7 and 1/7.
- Two-sample launch gate maximum GPU memory is 45,000 MiB.
- No environment variables, CPU teacher fallback, automatic retry, automatic resume, context reduction, or destination overwrite.
- Model-output context exhaustion and malformed channel structure are recorded rejections; schema, mapping, CUDA, runtime, and storage errors are fatal.
- The workflow materializes reasoning trajectories only. It does not start PCA hidden replay or training.

---

### Task 1: Pure trajectory validation and fixed configuration

**Files:**
- Create: `project01_reasoning_trajectories.py`
- Create: `tests/test_project01_reasoning_trajectories.py`
- Modify: `preflight_project01_teacher_reasoning_prompts.py`
- Modify: `tests/test_project01_reasoning_prompt_capacity.py`

**Interfaces:**
- Produces: `CONTEXT_LENGTH = 131_072`, `RAW_PCA_TARGET = 300_000_000`, `REASONING_PCA_TARGET = 50_000_000`, `MAX_GATE_GPU_MEMORY_MIB = 45_000`.
- Produces: `TrajectoryAudit` dataclass with `generated_text`, `student_ids`, `generated_marker_records`, `student_marker_records`, `eligible_count`, `rejection_reasons`, and `materializable`.
- Produces: `audit_trajectory(prompt_text, generated_ids, stopped_on_eog, original, student, new_to_gemma, special_student_ids) -> TrajectoryAudit`.
- Produces: `merge_population_weights(raw_count, reasoning_count) -> tuple[float, float]`.

- [ ] **Step 1: Write failing configuration and audit tests**

Add tests that require 131,072 context, 300M/50M targets, `(6/7, 1/7)` weights, exact marker order `<|channel>`, `<channel|>`, `<turn|>`, natural EOG, replay length at most 131,072, identical student/Gemma pieces, and exclusion of every special student ID from `eligible_count`.

- [ ] **Step 2: Run focused tests and observe missing-interface failures**

Run: `.venv/bin/python -m unittest tests.test_project01_reasoning_trajectories tests.test_project01_reasoning_prompt_capacity.DeterminismTests.test_formal_preflight_uses_the_fixed_reasoning_stratum_budget -v`

Expected: import or assertion failure because the new module/constants do not exist yet.

- [ ] **Step 3: Implement the minimal pure contract**

`audit_trajectory` must decode generated IDs, tokenize `prompt_text + generated_text` with the student tokenizer, verify every `new_to_gemma` piece, record audited marker positions/IDs, append explicit semantic rejection reasons, and raise on mapping or metadata errors. Integer masks and implicit token coercion are forbidden.

- [ ] **Step 4: Run focused tests**

Run: `.venv/bin/python -m unittest tests.test_project01_reasoning_trajectories tests.test_project01_reasoning_prompt_capacity -v`

Expected: all focused tests pass.

### Task 2: Atomic shard and explicit-resume state machine

**Files:**
- Modify: `project01_reasoning_trajectories.py`
- Modify: `tests/test_project01_reasoning_trajectories.py`

**Interfaces:**
- Produces: `MaterializationState` dataclass with provenance hash, next byte offset, next physical row, accepted/rejected counts, eligible count, next shard index, and published shard metadata.
- Produces: `AtomicTrajectoryShardWriter(output_dir, shard_size=128)` with `append(record)`, `publish_full_shard()`, and `publish_final_shard()`.
- Produces: `publish_state(path, state)` and `load_resume_state(path, expected_provenance)`.

- [ ] **Step 1: Write failing state-machine tests**

Use temporary directories to require exclusive destination creation, 128-record atomic shard publication, a smaller final shard, SHA-256/row-count metadata, refusal to overwrite destination or `.tmp`, and resume rejection for any provenance/hash/count/shard mismatch.

- [ ] **Step 2: Run focused tests and confirm failure**

Run: `.venv/bin/python -m unittest tests.test_project01_reasoning_trajectories.AtomicShardTests tests.test_project01_reasoning_trajectories.ResumeStateTests -v`

Expected: missing class/function failures.

- [ ] **Step 3: Implement atomic JSONL shards and state**

Write each shard to `shard-NNNNN.jsonl.tmp`, flush and fsync, rename to `.jsonl`, then atomically replace the status JSON. Resume accepts only an explicit caller path, verifies every published shard hash and record count, and deletes or repairs nothing automatically.

- [ ] **Step 4: Run focused tests**

Run: `.venv/bin/python -m unittest tests.test_project01_reasoning_trajectories.AtomicShardTests tests.test_project01_reasoning_trajectories.ResumeStateTests -v`

Expected: all focused tests pass.

### Task 3: Fixed 50M materializer

**Files:**
- Create: `materialize_project01_teacher_reasoning_trajectories.py`
- Modify: `tests/test_project01_reasoning_trajectories.py`

**Interfaces:**
- Consumes: fixed dataset/model/tokenizer paths and Task 1/2 contracts.
- Produces: `materialize(*, resume: bool = False) -> dict[str, object]`.
- Produces CLI: no arguments for a new run; exact `--resume` for explicit resume.

- [ ] **Step 1: Write failing streaming-policy tests**

With fake teacher/tokenizers and a temporary JSONL, require physical-order traversal, one seed per physical row, semantic rejection continuation, fatal schema/runtime errors, stop after the first complete trajectory that reaches or exceeds 50M, no trajectory truncation, and final manifest publication only after the final shard.

- [ ] **Step 2: Run focused tests and confirm failure**

Run: `.venv/bin/python -m unittest tests.test_project01_reasoning_trajectories.MaterializerPolicyTests -v`

Expected: missing materializer interface failure.

- [ ] **Step 3: Implement the materializer**

Validate dataset size/hash and tokenizer/model provenance before constructing the teacher. Stream binary JSONL from the stored byte offset, use `extract_initial_prompt`, `render_reasoning_prompt`, `derive_seed`, and fixed sampling. Store prompt Gemma IDs, generated Gemma IDs, student replay IDs, marker audit, eligible count, and timing. Publish a structured progress event after every processed candidate and a status update at every shard boundary. Catch top-level fatal exceptions only to atomically record `status="failed"`, then re-raise for a nonzero process exit.

- [ ] **Step 4: Run materializer tests**

Run: `.venv/bin/python -m unittest tests.test_project01_reasoning_trajectories.MaterializerPolicyTests -v`

Expected: all focused tests pass.

### Task 4: Two-sample 128K gate and detached launcher

**Files:**
- Create: `gate_and_launch_project01_teacher_reasoning_128k.py`
- Modify: `tests/test_project01_reasoning_trajectories.py`

**Interfaces:**
- Produces: `run_gate() -> dict[str, object]`.
- Produces: `launch_materializer(gate_report) -> dict[str, object]`.
- Produces fixed tmux session `project01-reasoning-128k-50m`.

- [ ] **Step 1: Write failing gate/launcher tests**

Require exactly the first two rows/seeds from the 32-row report, `n_ctx=131072`, resolved batch sizes `(4096,512)`, maximum memory at most 45,000 MiB, two valid audits, exclusive 128K report destinations, refusal when tmux session/output destinations exist, and exact detached command `.venv/bin/python materialize_project01_teacher_reasoning_trajectories.py`.

- [ ] **Step 2: Run focused tests and confirm failure**

Run: `.venv/bin/python -m unittest tests.test_project01_reasoning_trajectories.GateAndLauncherTests -v`

Expected: missing gate/launcher interfaces.

- [ ] **Step 3: Implement gate and launch**

Run both generations in one 128K teacher instance, sample `nvidia-smi` before/after each generation, publish JSON/Markdown only after independent audit, and compare decoded text with matching 64K rows because the historical artifact lacks generated token IDs. Invoke tmux only after the gate report is re-read and verified. After launch, require the named session plus an observable status/progress record; otherwise exit fatally.

- [ ] **Step 4: Run focused tests**

Run: `.venv/bin/python -m unittest tests.test_project01_reasoning_trajectories.GateAndLauncherTests -v`

Expected: all focused tests pass.

### Task 5: Documentation, full verification, and live launch

**Files:**
- Modify: `docs/project01_foundation_model.md`
- Modify: `docs/superpowers/plans/2026-08-03-project01-64k-streaming-hidden.md`

**Interfaces:**
- Records the superseding 128K limit, 300M/50M actual-count merge, artifact paths, gate threshold, and detached-job commands/status.

- [ ] **Step 1: Update documentation and mark the completed 64K plan historical**

Replace active 65,536 and 175M/175M contracts with 131,072 and 300M/50M. Preserve the 64K 32-row report as historical evidence. State that existing 64K/175M reports and checkpoints cannot satisfy current provenance.

- [ ] **Step 2: Run fresh complete verification**

Run: `.venv/bin/python -m unittest discover -s tests -v`

Run: `.venv/bin/python -c 'from llama_cpp_gemma4_teacher import build_wrapper; print(build_wrapper(force=True))'`

Run outside sandbox: `.venv/bin/python -m unittest tests.integration_llama_cpp_streaming.StreamingHiddenIntegrationTests -v`

Run: `git diff --check`

Expected: zero failures, successful C++ build, successful CUDA integration, and no whitespace errors.

- [ ] **Step 3: Run the live gate/launcher outside the sandbox**

Run: `.venv/bin/python gate_and_launch_project01_teacher_reasoning_128k.py`

Expected: two valid 128K samples, peak memory at most 45,000 MiB, a verified gate report, live tmux session, and observable materializer status/progress.

- [ ] **Step 4: Independently verify the detached job**

Require `tmux has-session -t project01-reasoning-128k-50m`, read the status JSON and first progress JSONL row, verify the materializer PID is alive, and query GPU utilization/memory. Any mismatch is reported as a launch failure.

- [ ] **Step 5: Commit and push only after verified launch**

Stage runtime, materializer, tests, docs, specs, and plans. Generated reports/data/status remain ignored. Commit with a concise message and push `main` only if the user has already authorized that Git action; otherwise leave the verified changes uncommitted and report exact status.
