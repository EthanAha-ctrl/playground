# Project01 Teacher-Faithful Tail Implementation Plan

Status: architecture work completed; the tail-only retraining procedure below was superseded after
the hybrid diagnostic failed. The active run randomly initializes and trains the complete student.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the compressed final student stage with two physical blocks matching teacher layers 29 and 30 while retaining only the teacher shared-FFN path.

**Architecture:** Student semantic layers 1–14 remain unchanged. Semantic layer 15 becomes a teacher-faithful sliding block followed by a teacher-faithful full block; each tail block preserves the teacher shared FFN's inner post-RMSNorm and the outer combined-output post-RMSNorm while omitting the router and routed experts. The model-wide final RMSNorm follows semantic layer 15 and is outside its loss tape.

**Tech Stack:** PyTorch BF16 modules, FA2 sliding attention, xFormers CUTLASS full attention, Python unittest.

## Global Constraints

- Teacher code and teacher extraction remain unchanged.
- External hidden taps remain exactly student layers `1..15`; only the final semantic stage contains two physical blocks.
- Tail attention order is exactly `sliding → full`, matching teacher layers `29 → 30`.
- Prefix layers `1..14` can be frozen explicitly while both tail blocks stay trainable. The final RMSNorm is copied from the teacher and frozen for the active pre-norm objective.
- Tail retraining uses a fresh AdamW and a fresh 50M-token schedule with a 1M-token warmup.
- No fallback behavior is permitted.

---

### Task 1: Lock the tail structure with failing tests

**Files:**
- Test: `tests/test_project01_student_model.py`

**Interfaces:**
- Produces expected `model.blocks` prefix length `14`.
- Produces expected `model.tail_blocks` kinds `("sliding", "full")`.
- Produces expected `freeze_prefix_for_tail_retraining()` behavior.

- [x] Add a test requiring 14 prefix blocks, two physical tail blocks, and semantic hidden taps `1..15`.
- [x] Add a test requiring both `shared_post_ffn_norm` and `combined_post_ffn_norm` to participate in tail forward order.
- [x] Add a test requiring prefix parameters frozen and tail/final-norm parameters trainable after the explicit freeze call.
- [x] Run the focused tests and confirm they fail because the tail API is absent.

### Task 2: Implement the teacher-faithful tail

**Files:**
- Modify: `project01_student_model.py`
- Test: `tests/test_project01_student_model.py`

**Interfaces:**
- Produces `TeacherFaithfulTailBlock(architecture, attention_kind, attention_impl)`.
- Produces `Project01Student.tail_blocks` containing sliding then full blocks.
- Produces `Project01Student.freeze_prefix_for_tail_retraining()`.

- [x] Implement the tail block's attention residual, shared FFN pre-norm, shared-path post-norm, combined-output post-norm, residual, and layer-output scale.
- [x] Build 14 unchanged prefix blocks and the two-block tail while retaining semantic layer-15 output before final RMSNorm.
- [x] Initialize both tail blocks with the existing selective initialization policy.
- [x] Implement the explicit prefix-freeze method with fail-loud trainable-set validation.
- [x] Run focused model tests until green.

### Task 3: Verify and publish the structural change

**Files:**
- Modify: `docs/project01_student_distillation_design.md`
- Modify: `docs/project01_foundation_model.md`

**Interfaces:**
- Documents physical depth `16`, semantic taps `15`, and the unresolved optimizer decision.

- [x] Update active docs with the approved local `hidden14 → sliding → full → final` contract.
- [x] Run the complete CPU test suite and `git diff --check`.
- [ ] Commit and push only the tail implementation, tests, and docs.
- [ ] Return to the user with only the optimizer/scheduler state question.

### Task 4: Implement the locked fresh optimizer policy

**Files:**
- Modify: `train_project01_student.py`
- Test: `tests/test_train_project01_student.py`

- [x] Exclude every frozen parameter from AdamW.
- [x] Create fresh AdamW state for the trainable tail parameters only.
- [x] Start an independent 50M-token cosine schedule from token zero.
- [x] Re-run the 2% warmup over the first 1M tokens.
- [x] Reject accidental empty trainable parameter sets and inherited optimizer state.

## Self-review

- Spec coverage: two tail blocks, exact attention kinds, two shared-path norms, frozen prefix, unchanged teacher, and unchanged semantic taps are covered.
- Placeholder scan: no incomplete implementation choices remain inside this structural subtask.
- Scope: checkpoint migration, metrics restoration, CUDA gate, and retraining launch remain outside
  this structural and optimizer-policy change.
