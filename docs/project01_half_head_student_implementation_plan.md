# Project01 Half-Head Student Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Halve Project01 attention head counts while preserving the 2816-wide residual, tokenizer,
router-input, loss, data, and runtime contracts.

**Architecture:** The 15-block student keeps `[sliding, sliding, full] x 5`, head dimensions
256/512, FFN width 2112, and every 2816-dimensional supervision point. Q heads change from 16 to 8,
local KV heads from 8 to 4, and full KV heads from 2 to 1. Existing generic attention and GGUF code
must execute these fixed shapes without fallback.

**Tech Stack:** Python 3.10, PyTorch 2.10, BF16, FlashAttention 2.8.3, xFormers 0.0.35 CUTLASS,
llama.cpp CUDA teacher, unittest, GGUF.

## Global Constraints

- Student residual width remains exactly 2816.
- Student has exactly 15 standard blocks with `[sliding, sliding, full] x 5`.
- Every block uses 8 Q heads.
- Local attention uses 4 KV heads with head dim 256 and GQA ratio 2:1.
- Full attention uses 1 KV head with head dim 512 and GQA ratio 8:1.
- FFN remains `2816 -> 2112 -> 2816` gated GELU-tanh.
- Frozen teacher embedding, frozen teacher final RMSNorm, strict 2:1 router targets, 15-plus-1 loss,
  structured data, optimizer precision, and scheduler remain unchanged.
- Existing checkpoints are incompatible; training starts from random initialization.
- Errors are fatal. There is no backend, attention-shape, dtype, context, or batch fallback.
- Formal verification may run the 8192-token CUDA gate but must not start Phase-1 training.

---

### Task 1: Fixed half-head architecture contract

**Files:**
- Modify: `tests/test_project01_student_config.py`
- Modify: `tests/test_project01_student_model.py`
- Modify: `project01_student_config.py`
- Modify: `configs/project01_student_phase1.json`
- Modify: `configs/project01_student_100m.json`
- Modify: `configs/project01_student_350m.json`
- Modify: `configs/project01_student_10b.json`

**Interfaces:**
- Produces: `StudentArchitecture()` with `q_heads=8`, `local_kv_heads=4`, and
  `full_kv_heads=1`.
- Produces: a model body containing exactly `570_590_991` scalars before freezing final RMSNorm.
- Preserves: router inputs and final output with width 2816.

- [ ] Change all fixed-config assertions to require `8/4/1` heads and leave every other field
      unchanged.
- [ ] Change the production model-count test to require `570_590_991` body scalars and add exact
      production projection checks:

```python
local = model.blocks[0].attention
full = model.blocks[2].attention
self.assertEqual(local.q_proj.out_features, 2_048)
self.assertEqual(local.k_proj.out_features, 1_024)
self.assertEqual(local.v_proj.out_features, 1_024)
self.assertEqual(local.o_proj.in_features, 2_048)
self.assertEqual(full.q_proj.out_features, 4_096)
self.assertEqual(full.k_proj.out_features, 512)
self.assertEqual(full.v_proj.out_features, 512)
self.assertEqual(full.o_proj.in_features, 4_096)
```

- [ ] Run `.venv/bin/python -m unittest tests.test_project01_student_config tests.test_project01_student_model`
      and require failures showing the old `16/8/2` values and `873_367_311` count.
- [ ] Change the three `StudentArchitecture` head defaults and all four checked-in JSON profiles to
      `8/4/1`; change no head dimensions, hidden width, layer count, FFN width, or training fields.
- [ ] Re-run the focused tests and require a clean pass.

### Task 2: Checkpoint and GGUF generation boundary

**Files:**
- Modify: `tests/test_project01_student_checkpoint.py`
- Modify: `tests/test_project01_student_gguf.py`
- Modify: `project01_student_checkpoint.py`

**Interfaces:**
- Produces: checkpoint schema version 6, rejecting all pre-half-head checkpoints.
- Proves: GGUF metadata records Q head count 8 and per-layer KV pattern `[4,4,1] x 5`.
- Preserves: 15 dense blocks, frozen tied vocabulary, frozen final RMSNorm, and no expert tensors.

- [ ] Change the checkpoint schema regression test from 5 to 6.
- [ ] Change the GGUF tiny architecture to `q_heads=8`, `local_kv_heads=4`, and
      `full_kv_heads=1`; add writer assertions:

```python
self.assertEqual(reader.fields["gemma4.attention.head_count"].contents(), 8)
self.assertEqual(
    reader.fields["gemma4.attention.head_count_kv"].contents(),
    [4, 4, 1] * 5,
)
```

- [ ] Run `.venv/bin/python -m unittest tests.test_project01_student_checkpoint tests.test_project01_student_gguf`
      and require failures against schema 5 and the old tiny GGUF metadata.
- [ ] Set `CHECKPOINT_SCHEMA_VERSION = 6`. Keep GGUF mapping logic generic; make no dummy-expert or
      tail compatibility changes.
- [ ] Re-run the focused tests and require a clean pass.

### Task 3: Active documentation consistency

**Files:**
- Modify: `docs/project01_foundation_model.md`
- Modify: `docs/project01_student_distillation_design.md`
- Modify: `docs/project01_student_gguf_export_design.md`

**Interfaces:**
- Produces: one consistent active description of the implemented `8/4/1` architecture and exact
  scalar counts.
- Preserves: historical experiment descriptions explicitly marked retired.

- [ ] Replace active `16/8/2` student head values with `8/4/1`; retain the verified teacher values
      only where the text explicitly describes the teacher.
- [ ] Replace active scalar counts with:

```text
student body:             570,590,991
frozen final RMSNorm:           2,816
trainable student:        570,588,175
frozen vocabulary:        738,197,504
complete scalar count:  1,308,788,495
```

- [ ] State that head dimensions, GQA ratios, residual width, router mapping, and loss are unchanged;
      state that attention head count is deliberately half the teacher.
- [ ] Run `rg` over active docs/config/code for stale active student declarations of Q=16, local
      KV=8, full KV=2, body=873M, or complete=1.611B and resolve every non-historical match.

### Task 4: Complete CPU and CUDA verification

**Files:**
- Update ignored report: `reports/project01_student_pretraining_gate.json`
- Verify: all modified source, tests, configs, and docs

**Interfaces:**
- Produces: fresh evidence that the half-head student builds, backpropagates, exports, and preserves
  the strict 15-plus-1 distillation contract.
- Does not produce: a training checkpoint or Phase-1 optimizer trajectory.

- [ ] Run `.venv/bin/python -m unittest discover -s tests` and require zero failures.
- [ ] Run Python syntax compilation for all changed runtime modules.
- [ ] Run `git diff --check` and inspect the complete diff.
- [ ] Confirm no Project01 training process owns the GPU.
- [ ] Run:

```bash
.venv/bin/python train_project01_student.py \
  --gate-only \
  --profile configs/project01_student_phase1.json \
  --gate-report reports/project01_student_pretraining_gate.json
```

- [ ] Require gate status `passed`, objective
      `router_input_2to1_aux_output_mse_cosine_v1`, exactly 15 router metrics, finite auxiliary loss,
      finite gradient norm, and report the measured peak allocated/reserved VRAM and elapsed time.
- [ ] Run `.venv/bin/python tests/integration_project01_teacher_target_fp8_cuda.py` and require a
      clean pass, proving the teacher-target contract remained unchanged.
- [ ] Re-run the focused architecture/GGUF tests after CUDA verification and require a clean pass.
- [ ] Commit the implementation, tests, configs, active docs, and plan together. Do not stage the
      ignored CUDA report or any `artifacts/project01/student_*/` output.
