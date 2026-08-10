# Project01 Hybrid Attention Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the 2,816-wide Project01 student executable with the teacher-derived 256-dim sliding heads and 512-dim full heads, then pass the 8,192-token CUDA gate and start the 50M-token Phase 1 run.

**Architecture:** Sliding layers keep FlashAttention 2 varlen attention. Full layers use xFormers CUTLASS memory-efficient attention behind an explicit `torch.compiler.disable` boundary because the installed PyTorch 2.10 AOT backward metadata cannot compile this operator correctly. The remaining student graph is compiled with static bucket shapes, recompilation errors enabled, and no fallback.

**Tech Stack:** PyTorch 2.10, FlashAttention 2.8.3, xFormers 0.0.35 CUTLASS forward/backward, BF16 CUDA, unittest/pytest.

## Global Constraints

- Full attention must use xFormers 0.0.35 CUTLASS explicitly; Triton and automatic operator dispatch are forbidden.
- Sliding attention must use FlashAttention 2.8.3.
- All dependency, device, dtype, shape, compile, CUDA, and OOM errors terminate loudly.
- `torch.compile` uses static shapes, `fullgraph=False`, `dynamic=False`, `suppress_errors=False`, and `error_on_recompile=True`.
- The old reduced-tokenizer experiment files remain untracked and must not enter the commit.

---

### Task 1: Kind-specific attention dispatch

**Files:**
- Modify: `project01_student_model.py`
- Test: `tests/test_project01_student_model.py`

**Interfaces:**
- Consumes: `AttentionImpl(q, k, v, metadata, window_size) -> Tensor`
- Produces: `Project01Student(..., sliding_attention_impl=..., full_attention_impl=...)`

- [x] Add a failing test whose two attention functions record calls and prove that sliding and full blocks receive different implementations.
- [x] Run the focused test and confirm it fails with the old single `attention_impl` constructor.
- [x] Split the constructor wiring into explicit sliding/full implementations.
- [x] Run the focused model tests and confirm they pass.

### Task 2: Explicit xFormers CUTLASS full attention

**Files:**
- Modify: `project01_student_model.py`
- Modify: `pyproject.toml`
- Modify mechanically: `uv.lock`
- Test: `tests/test_project01_student_model.py`

**Interfaces:**
- Produces: `xformers_cutlass_varlen(q, k, v, metadata, (-1, -1)) -> Tensor`
- Produces: strict use of `(xformers.ops.fmha.cutlass.FwOp, xformers.ops.fmha.cutlass.BwOp)`

- [x] Add CPU contract tests that reject non-full windows and non-CUDA/BF16 inputs before kernel launch.
- [x] Run the focused tests and confirm the function is absent.
- [x] Implement the disabled full-attention boundary, positive-length sequence extraction, GQA head expansion, causal `BlockDiagonalMask`, explicit CUTLASS forward/backward, and output-shape restoration.
- [x] Pin `xformers==0.0.35`, update the lockfile without rebuilding `.venv`, and rerun focused tests.

### Task 3: Compile and dependency gates

**Files:**
- Modify: `train_project01_student.py`
- Test: `tests/test_train_project01_student.py`

**Interfaces:**
- Produces: `_require_xformers_cutlass() -> str`
- Produces: `compile_student_buckets_strict(model)` with graph breaks allowed only at explicit disabled boundaries.

- [x] Add tests for exact xFormers version/CUTLASS availability and `torch.compile(fullgraph=False, dynamic=False)`.
- [x] Run focused tests and confirm failure.
- [x] Add the strict dependency gate, preflight report field, and segmented compile settings.
- [x] Run the focused tests and full CPU suite.

### Task 4: CUDA gate, commit, and Phase 1 launch

**Files:**
- Create at runtime: `reports/project01_student_full_width_phase1_cuda_gate_v3.json`
- Create at runtime under ignored/DVC-managed paths: `artifacts/project01/student_full_width_100m/`

**Interfaces:**
- Consumes: `configs/project01_student_100m.json`
- Produces: passing 8,192-token short-distillation gate and a live 50M structured Phase 1 process.

- [x] Run the complete CPU verification and inspect the exact Git diff.
- [ ] Commit and push only the hybrid-runtime implementation and its tests/documentation.
- [ ] Run the 8,192-token CUDA gate; stop immediately on any fatal error or OOM.
- [ ] After a passing gate, start the Phase 1 controller and confirm the process, first metrics row, and TensorBoard event output exist.

## Self-review

- Spec coverage: kernel selection, compile boundary, dependency pin, fail-loud behavior, gate, and launch all have explicit tasks.
- Placeholder scan: no TODO/TBD/fallback steps remain.
- Type consistency: both implementations share the existing `AttentionImpl` signature; the model constructor names match the dispatch test and implementation.
