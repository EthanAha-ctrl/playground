# Project01 Full-Width Student Implementation Plan

> **For agentic workers:** Execute task-by-task with explicit red-green-refactor checks. Independent
> file scopes may be delegated when the user explicitly authorizes subagents.

**Goal:** Replace the retired 768-hidden/PCA/output-KD runtime with the approved 2816-hidden,
full-tokenizer, direct-hidden-MSE student and a 50M all-structured Phase 1.

**Architecture:** The student uses a non-persistent frozen GGUF vocabulary buffer and a 15-layer
Gemma-compatible dense body. Phase 1 streams complete non-thinking conversations from the verified
MiniMind JSONL, collects direct teacher hidden targets, and trains without vocabulary logits.
Phase 2/3 schemas retain direct FP8 hidden tensors for later H100 execution.

**Tech stack:** Python 3.10, PyTorch BF16, FlashAttention 2 varlen for local layers, xFormers
0.0.35 CUTLASS varlen for full layers, llama.cpp CUDA teacher, SentencePiece, Jinja2, PyArrow,
unittest.

## Global constraints

- No training job or GPU-heavy integration gate is launched while implementing this plan.
- All configuration is checked in or passed by explicit CLI argument; no environment variables.
- Any missing artifact, shape drift, malformed sample, OOM, or backend failure terminates loudly.
- Existing unrelated dirty files are preserved and excluded from this change.
- Production behavior changes follow red-green-refactor tests.

### Task 1: Lock configuration and profile contracts

**Files:**
- Modify: `project01_student_config.py`
- Modify: `configs/project01_student_100m.json`
- Modify: `configs/project01_student_350m.json`
- Modify: `configs/project01_student_10b.json`
- Test: `tests/test_project01_student_config.py`

- [ ] Add failing assertions for hidden 2816, heterogeneous local/full head shapes, vocab 262144,
  Phase-1 structured tokens 50M, Phase-2/3 reasoning tokens 50M, direct-hidden objective, and removal
  of tokenizer/PCA/raw-corpus runtime paths.
- [ ] Run `.venv/bin/python -m unittest tests.test_project01_student_config -v`; confirm contract
  failures report the old values.
- [ ] Implement the strict dataclasses and JSON validation with exact fixed values.
- [ ] Re-run the test and keep unknown/missing-key validation fatal.

### Task 2: Build deterministic structured non-thinking data

**Files:**
- Modify: `project01_student_data.py`
- Test: `tests/test_project01_student_data.py`

- [ ] Add failing tests for complete multi-turn rendering, removal of reasoning fields, rejection of
  tool samples, preservation of Gemma special IDs, all-real-position eligibility, 8192 rejection,
  exact final-budget masking, and physical-row deterministic order.
- [ ] Run the focused data tests and verify the failures identify missing structured APIs.
- [ ] Implement `StructuredChatTrainingStream` and identity-ID `LogicalSequence` construction using
  the verified GGUF Jinja template with `enable_thinking=False`.
- [ ] Re-run focused tests, then all data tests.

### Task 3: Implement the full-width student and frozen vocabulary

**Files:**
- Modify: `project01_student_model.py`
- Create: `project01_frozen_vocabulary.py`
- Test: `tests/test_project01_student_model.py`
- Create: `tests/test_project01_frozen_vocabulary.py`

- [ ] Add failing tests for non-persistent frozen vocabulary state, local 16Q/8KV/256 shapes, full
  16Q/2KV/512 shapes, 2816 hidden taps, 2112 gated FFN, 15-layer attention pattern, and exact
  trainable/frozen parameter counts.
- [ ] Run the focused tests and confirm failures come from the old homogeneous attention and random
  8K embedding.
- [ ] Implement chunked GGUF embedding loading to a BF16 tensor and inject it into the student as a
  frozen non-persistent buffer.
- [ ] Implement heterogeneous attention projections while retaining teacher RoPE and norm rules.
- [ ] Re-run focused tests and confirm initialization and activation-checkpointing behavior.

### Task 4: Replace PCA/output KD with direct hidden MSE

**Files:**
- Modify: `project01_student_loss.py`
- Modify: `project01_teacher_target_parquet.py`
- Test: `tests/test_project01_student_loss.py`
- Test: `tests/test_project01_teacher_target_parquet.py`

- [ ] Add failing tests that accept only teacher layers 2..30 with width 2816, average all 15 direct
  MSE values, include special-token positions, decode FP8 chunks lazily, and reject logits/PCA
  fields in new long-target records.
- [ ] Run focused tests and verify expected old-objective failures.
- [ ] Implement direct chunked hidden MSE and the direct-hidden Parquet schema.
- [ ] Re-run focused tests and confirm masked dummy gradients remain zero.

### Task 5: Rewire Phase 1 training

**Files:**
- Modify: `train_project01_student.py`
- Modify: `project01_student_checkpoint.py`
- Test: `tests/test_train_project01_student.py`
- Test: `tests/test_project01_student_checkpoint.py`

- [ ] Add failing tests for one 50M structured phase, direct teacher FP8 targets, frozen vocabulary
  exclusion from optimizer/checkpoint, no logits/PCA loading, new metric schema, and exact 50M
  completion cursor.
- [ ] Run focused tests and verify failures identify the old raw/reasoning split.
- [ ] Implement Phase 1 target collection and training using only structured short batches.
- [ ] Update checkpoint provenance and metrics to the direct-hidden objective.
- [ ] Re-run focused trainer/checkpoint tests.

### Task 6: Preserve deferred H100 stages under the new schema

**Files:**
- Modify: `train_project01_student.py`
- Modify: `run_project01_student_100m.py`
- Modify: `tests/test_run_project01_student_100m.py`
- Modify: `tests/integration_project01_three_stage_cuda.py`

- [ ] Add failing controller tests for an explicit Phase-1-only command and retained opt-in Phase
  2/3 commands; the default current-machine path must stop after Phase 1.
- [ ] Run controller tests and verify the old unconditional three-stage behavior fails.
- [ ] Implement explicit stage selection, retain direct-hidden materialize/long-train paths, and
  require the H100 131072 gate before either deferred stage.
- [ ] Re-run controller tests. Do not execute CUDA integration stages.

### Task 7: Update generation and documentation contracts

**Files:**
- Modify: `project01_student_generation.py`
- Modify: `run_project01_student_out_of_box.py` only if required without overwriting unrelated edits
- Modify: `docs/project01_foundation_model.md`
- Test: `tests/test_project01_student_generation.py`

- [ ] Add failing generation tests for full tokenizer identity IDs, frozen `E_teacher.T`,
  non-thinking structured prompts, and no raw out-of-box mode in the active profile.
- [ ] Implement minimal generation changes and update the foundation summary to point at this
  design.
- [ ] Re-run generation tests and scan active docs/config/code for retired 768/PCA/output-KD
  contracts.

### Task 8: Verify without starting training

- [ ] Run all focused Project01 CPU tests with `.venv/bin/python -m unittest`.
- [ ] Run import and configuration preflight checks that do not initialize CUDA teacher/model.
- [ ] Run `git diff --check` and inspect `git status --short`.
- [ ] Report any unrun CUDA gates explicitly; do not claim GPU validation.
