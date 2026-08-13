# Project01 Strict 2:1 Router Distillation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the temporary 16-block tail-expanded student with a uniform 15-block 2:1
router-aligned student and retain one lightly weighted pre-final-RMSNorm output auxiliary.

**Architecture:** Student block `i` exposes a router input aligned to teacher layer `2i`. The
fifteenth completed block output aligns to teacher layer 30 before final RMSNorm. The sixteen
alignment points receive equal individual weight.

**Tech Stack:** Python 3.10, PyTorch 2.10, llama.cpp CUDA capture, scaled FP8 E4M3FN, BF16 scales,
PyArrow Parquet, unittest, CUDA.

## Global Constraints

- Student has exactly 15 `Project01Block` instances and no specialized tail block.
- Attention pattern is `[sliding, sliding, full] x 5`.
- Router mapping is student `1..15` to teacher `2,4,...,30`.
- Final auxiliary maps student block 15 output to teacher layer 30 `l_out-29`.
- Final auxiliary tensors are before model-wide final RMSNorm.
- Total loss is the arithmetic mean of 15 router alignments plus one final-output alignment.
- Each alignment is half raw MSE and half cosine loss over every valid position.
- Teacher final RMSNorm is copied, frozen, excluded from the optimizer, and used for inference.
- Errors are fatal and no fallback is allowed.

---

### Task 1: Uniform 15-block student

**Files:**
- Modify: `project01_student_model.py`
- Test: `tests/test_project01_student_model.py`

**Interfaces:**
- Produces: `Project01Student.blocks` with exactly 15 standard blocks.
- Produces: `StudentOutput.router_inputs` keyed `1..15`.
- Produces: `StudentOutput.final_output` before `final_norm`.

- [x] Change the architecture tests to require 15 standard blocks, the complete repeated attention
      pattern, no tail collection, and router keys `1..15`.
- [x] Run the focused tests and confirm they fail against the 16-block implementation.
- [x] Delete `TeacherFaithfulTailBlock`, build all 15 blocks through `Project01Block`, and collect
      one router tap per block.
- [x] Keep `final_hidden = frozen_final_norm(final_output)` and logits behavior unchanged.
- [x] Run all student-model tests.

### Task 2: Fifteen-router plus auxiliary loss

**Files:**
- Modify: `project01_distillation_contract.py`
- Modify: `project01_student_loss.py`
- Test: `tests/test_project01_student_loss.py`

**Interfaces:**
- Produces: `ROUTER_TEACHER_LAYERS = (2,4,...,30)`.
- Produces: `ROUTER_STUDENT_BLOCKS = (1,...,15)`.
- Produces: objective `router_input_2to1_aux_output_mse_cosine_v1`.
- Produces: total loss equal to `(sum(15 router alignments) + final alignment) / 16`.

- [x] Change literal loss tests to prove exact `15/16` router and `1/16` auxiliary weighting.
- [x] Run the focused tests and confirm the 16-router contract fails.
- [x] Simplify the direct and chunked loss combiners to the 16-point arithmetic mean.
- [x] Verify all 15 router tensors and final output receive gradients.
- [x] Run direct/chunked FP8 parity tests.

### Task 3: Target collection and Parquet v4

**Files:**
- Modify: `train_project01_student.py`
- Modify: `project01_teacher_target_parquet.py`
- Test: `tests/test_train_project01_student.py`
- Test: `tests/test_project01_teacher_target_parquet.py`
- Test: `tests/integration_project01_teacher_target_fp8_cuda.py`

**Interfaces:**
- Consumes: 15 router capture layers and layer-30 block output.
- Produces: `TeacherTargets.router_inputs` with 15 keys plus `final_output`.
- Produces: Parquet schema v4 with 15 router tensors plus one final-output tensor.

- [x] Update fixtures to require the exact 15 even teacher layers.
- [x] Run focused tests and confirm the v3/16-router assumptions fail.
- [x] Update collection validation, FP8 storage, offload, serialization, and strict reading.
- [x] Verify v3 and older shards fail schema validation.
- [x] Run CPU Parquet and CUDA FP8-retention gates.

### Task 4: Metrics, evaluation, config, and documentation

**Files:**
- Modify: `project01_student_checkpoint.py`
- Modify: `project01_periodic_eval.py`
- Modify: `evaluate_project01_student.py`
- Modify: `project01_student_config.py`
- Modify: `configs/project01_student_phase1.json`
- Modify: `configs/project01_student_100m.json`
- Modify: `configs/project01_student_350m.json`
- Modify: `configs/project01_student_10b.json`
- Modify: `docs/project01_foundation_model.md`
- Modify: `docs/project01_student_distillation_design.md`
- Test: `tests/test_project01_student_checkpoint.py`
- Test: `tests/test_project01_periodic_eval.py`
- Test: `tests/test_evaluate_project01_student.py`
- Test: `tests/test_project01_student_config.py`

**Interfaces:**
- Training and eval expose 15 router metrics and one pre-final-RMSNorm auxiliary metric.
- Config and checkpoints use `router_input_2to1_aux_output_mse_cosine_v1`.

- [x] Update strict metric fixtures and observe failures against 16-router fields.
- [x] Implement the 15-router schemas and TensorBoard tags.
- [x] Update periodic and standalone evaluation to the exact same loss contract.
- [x] Update all checked-in profiles and active documentation.
- [x] Run the complete CPU suite and syntax checks.

### Task 5: Cleanup and CUDA verification

**Files:**
- Delete runtime data only: `artifacts/project01/student_*/checkpoints/`
- Delete runtime data only: `artifacts/project01/student_*/tensorboard/`
- Update ignored gate report: `reports/project01_student_pretraining_gate.json`

**Interfaces:**
- Produces: no resumable old student state or TensorBoard event files.
- Produces: passing 8K CUDA gate under the new config hash and objective.

- [x] Resolve and print every exact cleanup target before deletion.
- [x] Remove only the approved checkpoint and TensorBoard directories.
- [x] Confirm no Project01 training process owns the GPU.
- [x] Run the formal Phase-1 CUDA gate and verify 15 router metrics, finite auxiliary loss,
      backward success, and frozen final RMSNorm provenance.
- [x] Review the other coding agent's OOB special-token changes and run its focused tests.
- [x] Run `git diff --check`, inspect the complete diff, commit all approved changes together, and
      push the current branch.
