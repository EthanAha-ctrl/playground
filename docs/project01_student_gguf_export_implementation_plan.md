# Project01 Student GGUF Export Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Export the full-width Project01 student to an unquantized Gemma 4 GGUF and prove its raw logits match the PyTorch model.

**Architecture:** A Python exporter translates the strict Project01 checkpoint and frozen teacher vocabulary into llama.cpp Gemma 4 metadata/tensors. The two teacher-faithful tail blocks use a one-expert, zero-output routed branch to reuse the existing llama.cpp MoE graph. A minimal C++ probe exposes complete logits for an end-to-end Python parity report.

**Tech Stack:** Python 3.10, PyTorch, NumPy, llama.cpp `gguf-py`, llama.cpp C API, CMake, unittest.

## Global Constraints

- Preserve the existing uncommitted generation changes.
- Use 16 physical GGUF blocks: 14 dense prefix blocks and 2 teacher-faithful tail blocks.
- Copy the complete Gemma 4 tokenizer metadata and frozen embedding/final norm.
- Perform graph validation before any lossy quantization.
- Fail loudly on every missing field, shape mismatch, unsupported runtime behavior, or parity threshold failure.
- Compare all 262,144 post-softcap logits for fixed token IDs; do not judge generated text.

---

### Task 1: Tensor and metadata contract

**Files:**
- Create: `project01_student_gguf.py`
- Test: `tests/test_project01_student_gguf.py`

**Interfaces:**
- Consumes: `StudentArchitecture`, a strict checkpoint `model_state`, frozen embedding, frozen final norm.
- Produces: `build_project01_gguf_tensor_map(...)` with complete strict validation.

- [x] Write failing tests for 14 dense mappings, 2 tail mappings, required shapes, full/sliding per-layer arrays, and exactly-zero dummy routed tensors.
- [x] Run `python -m unittest tests.test_project01_student_gguf -v` and confirm failures are caused by the absent implementation.
- [x] Implement the minimal strict mapping and validation functions.
- [x] Re-run the focused tests and require a clean pass.

### Task 2: Atomic GGUF writer

**Files:**
- Modify: `project01_student_gguf.py`
- Create: `export_project01_student_gguf.py`
- Modify: `tests/test_project01_student_gguf.py`

**Interfaces:**
- Consumes: checkpoint path, unified config path, teacher GGUF path, output path.
- Produces: `export_project01_student_gguf(...) -> Path` and a no-environment-variable CLI.

- [x] Write a failing tiny-fixture GGUF test that checks architecture metadata, tokenizer metadata preservation, tensor names, and atomic publication.
- [x] Run the focused test and verify the expected failure.
- [x] Implement teacher tokenizer-field copying, Project01 metadata emission, validated tensor conversion, and atomic rename.
- [x] Re-run the focused tests and inspect the GGUF with the checked-in reader.

### Task 3: llama.cpp logits probe

**Files:**
- Create: `tools/project01_gguf_logits.cpp`
- Create: `tools/CMakeLists.txt`
- Test: `tests/test_project01_gguf_parity.py`

**Interfaces:**
- Consumes: GGUF path, output binary path, GPU layer count, and individual token-ID arguments.
- Produces: a header containing vocabulary length followed by complete FP32 final-position logits.

- [x] Write failing binary-output/input-contract tests.
- [x] Run them and confirm the implementation is absent.
- [x] Implement strict model loading, one-sequence decode, complete logits write, and nonzero exit on all errors.
- [x] Build against the checked-in llama.cpp and exercise its fatal no-argument path.

### Task 4: End-to-end parity

**Files:**
- Create: `verify_project01_student_gguf_parity.py`
- Modify: `tests/test_project01_gguf_parity.py`

**Interfaces:**
- Consumes: unified config, completed student checkpoint, exported GGUF, compiled logits probe, fixed token IDs.
- Produces: JSON metrics and a fatal exit unless cosine is at least 0.9999 and normalized RMSE is at most 0.01.

- [x] Write failing metric and malformed-output tests.
- [x] Run them and confirm the failure comes from missing parity implementation.
- [x] Implement FP32 PyTorch graph evaluation, probe invocation, complete-vector comparison, and JSON report.
- [x] Export the real checkpoint, run parity, and preserve the exact metrics.
- [x] Run the focused tests and the repository CPU test suite.
