# Project01 Pre-Final-Norm Tape-Out Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move teacher layer 30 and student layer 15 hidden-loss tape-outs before final RMSNorm while preserving separate post-norm inference features.

**Architecture:** The wrapper maps teacher `l_out-29` to semantic layer 30 and captures `h_nextn` under a private ID only when post-norm final hidden is requested. Student forward records the tail output before calling `final_norm`, then returns the normalized tensor as `final_hidden`.

**Tech Stack:** C++17 llama.cpp callback wrapper, Python 3.10, PyTorch, unittest, CUDA.

## Global Constraints

- Hidden loss uses teacher layer `2,4,...,30` against student layers `1,2,...,15`.
- Teacher layer 30 and student layer 15 are both pre-final-RMSNorm.
- Vocabulary logits, entropy, and top-1 use post-final-RMSNorm `final_hidden`.
- Student final RMSNorm copies GGUF `output_norm.weight[2816]` and remains frozen.
- Public teacher layer numbers remain within `[1,30]`.
- Any missing capture, shape mismatch, dtype mismatch, or CUDA error is fatal.
- The replacement Phase 1 run starts from scratch at token zero.

---

### Task 1: Lock the tape-out contracts with failing tests

**Files:**
- Modify: `tests/test_project01_student_model.py`
- Modify: `tests/test_llama_cpp_gemma4_teacher.py`
- Modify: `tests/test_project01_periodic_eval.py`

**Interfaces:**
- Consumes: `Project01Student.forward`, `LlamaCppDistillationBuffers`, `LlamaCppGemma4Teacher.distillation_buffers_for_tokens`.
- Produces: executable contracts separating pre-norm semantic taps from post-norm final hidden.

- [x] Change the student forward test to require `layer_hidden[15]` and `final_hidden` to be distinct tensors and verify `final_hidden == final_norm(layer_hidden[15])`.
- [x] Add teacher buffer tests requiring pre-norm layer 30 and separately requested post-norm final hidden.
- [x] Add a real CUDA check requiring teacher post-norm final hidden to equal RMSNorm of the pre-norm layer-30 tape.
- [x] Run the focused tests and confirm they fail against the current post-norm implementation.

### Task 2: Implement the teacher and student tape-outs

**Files:**
- Modify: `project01_student_model.py`
- Modify: `llama_cpp_gemma4_teacher.cpp`
- Modify: `llama_cpp_gemma4_teacher.py`
- Modify: `project01_periodic_eval.py`
- Modify: `evaluate_project01_student.py`

**Interfaces:**
- Consumes: llama.cpp callback tensor names `l_out-29` and `h_nextn`.
- Produces: `StudentOutput.layer_hidden[15]` pre-norm, `StudentOutput.final_hidden` post-norm, `LlamaCppDistillationBuffers.hidden_states[30]` pre-norm, and `LlamaCppDistillationBuffers.final_hidden` post-norm.

- [x] Record student semantic layer 15 before `final_norm` and compute `final_hidden` afterward.
- [x] Map the final teacher `l_out` tensor to layer 30 and reserve an internal capture ID for `h_nextn`.
- [x] Keep the internal capture ID inaccessible to public hidden-layer requests.
- [x] Copy and freeze GGUF `output_norm.weight` in the production student builder.
- [x] Request teacher post-norm final hidden only in evaluation paths that compute vocabulary metrics.
- [x] Run the focused tests and confirm they pass.

### Task 3: Synchronize canonical documentation and verify

**Files:**
- Modify: `docs/project01_foundation_model.md`
- Modify: `docs/project01_student_distillation_design.md`
- Modify: `docs/project01_teacher_faithful_tail_implementation_plan.md`

**Interfaces:**
- Consumes: the implemented tape-out contract.
- Produces: one unambiguous documented boundary for hidden loss and inference.

- [x] Replace every claim that semantic layer 15/layer 30 is post-final-RMSNorm.
- [x] Run all Project01 unit tests.
- [x] Rebuild the wrapper and run the real CUDA teacher/student gate with fatal error behavior.
- [x] Start a new Phase 1 training run from token zero and verify initial metrics are written.
