# Project01 Hybrid Teacher-Tail Diagnostic Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the fixed ten English prompts through student blocks 1–14 followed by the original llama.cpp teacher layers 29–30 and vocabulary head.

**Architecture:** A strict prefix-only checkpoint loader restores old student blocks 1–14. A new student prefix-forward entry point produces hidden14. The llama.cpp eval callback overwrites `l_out-27` with supplied CUDA FP32 hidden rows before the original teacher tail computes logits.

**Tech Stack:** PyTorch BF16/CUDA, llama.cpp/ggml CUDA, ctypes, Python unittest, C++17.

## Global Constraints

- Do not start training or construct an optimizer.
- Keep teacher layers 29–30, routed experts, router, final RMSNorm, vocabulary head, and KV cache unchanged.
- Use the complete 262,144-token Gemma tokenizer and structured non-thinking prompt template.
- Recompute student blocks 1–14 over the complete current sequence for each generated token.
- Keep the 131,072-token context limit and introduce no smaller generation cap.
- Any checkpoint, dtype, shape, device, callback-count, or CUDA-copy error is fatal.
- Print only the ten prompt results; do not write model or training artifacts.

---

### Task 1: Student prefix boundary and checkpoint loader

**Files:**
- Modify: `project01_student_model.py`
- Create: `project01_hybrid_tail_diagnostic.py`
- Modify: `tests/test_project01_student_model.py`
- Create: `tests/test_project01_hybrid_tail_diagnostic.py`

**Interfaces:**
- Produces `Project01Student.forward_prefix14(input_ids, attention_metadata) -> torch.Tensor`.
- Produces `load_completed_prefix14_strict(student, checkpoint_state) -> None`.

- [x] Add a failing test that replaces both tail blocks with raising modules and verifies `forward_prefix14` returns block-14 output without evaluating the tail.
- [x] Add failing loader tests requiring every `blocks.0` through `blocks.13` tensor while allowing only old `blocks.14.*` and `final_norm.*` keys to remain unused.
- [x] Run the focused tests and confirm failure from the absent interfaces.
- [x] Implement prefix forward with the existing embedding scale, metadata validation, and 14 prefix blocks.
- [x] Implement strict prefix checkpoint loading with explicit dtype and shape checks and no fallback.
- [x] Run the focused tests until green.

### Task 2: llama.cpp layer-28 CUDA intervention

**Files:**
- Modify: `llama_cpp_gemma4_teacher.cpp`
- Modify: `llama_cpp_gemma4_teacher.py`
- Modify: `tests/test_llama_cpp_gemma4_teacher.py`

**Interfaces:**
- Produces `LlamaCppGemma4Teacher.hybrid_prefill_argmax(tokens, layer28_input) -> int`.
- Produces `LlamaCppGemma4Teacher.hybrid_decode_argmax(token_id, position, layer28_input) -> int`.
- Produces C ABI functions `project01_llama_teacher_hybrid_prefill_argmax` and `project01_llama_teacher_hybrid_decode_argmax`.

- [x] Add failing Python tests for exact CUDA FP32 contiguous `[tokens, 2816]` injection validation and ctypes dispatch.
- [x] Run the focused tests and confirm failure from the absent hybrid methods.
- [x] Add an injection state to the C++ teacher handle and extend the eval callback to request `l_out-27`, synchronize, validate, and copy student rows over the teacher tensor.
- [x] Add prefill/decode C functions with strict hybrid stream position tracking, greedy full-vocabulary argmax, and fatal callback-count validation.
- [x] Register exact ctypes signatures and expose the two Python methods without conversion or fallback.
- [x] Rebuild the wrapper and run focused wrapper tests until green.

### Task 3: Ten-prompt hybrid generation command

**Files:**
- Complete: `project01_hybrid_tail_diagnostic.py`
- Complete: `tests/test_project01_hybrid_tail_diagnostic.py`

**Interfaces:**
- Produces `run_hybrid_generation(student, teacher, prompt_ids, tokenizer) -> GenerationResult`.
- Produces a no-argument `main()` using the fixed config, checkpoint, GGUF, tokenizer, and prompts.

- [x] Add failing tests for prefill injection, per-token decode injection, EOG termination, and the 131,072-token limit.
- [x] Run the focused tests and confirm failure from the absent generation loop.
- [x] Implement complete-sequence student-prefix recomputation, prompt prefill, one-token hybrid decode, greedy generation, and special-token-trimmed printing.
- [x] Run the focused tests until green.
- [x] Run the complete CPU test suite and `git diff --check`.
- [x] Rebuild the C++ wrapper and run a one-prompt CUDA positive control.
- [x] Run the first fixed prompt until the repeated-special-token failure criterion is conclusive.

## Self-review

- Spec coverage: checkpoint isolation, exact layer-28 overwrite, teacher tail reuse, autoregressive KV behavior, 128K limit, ten prompts, and fail-loud validation are assigned to explicit tasks.
- Placeholder scan: no TBD, TODO, silent fallback, or unspecified interface remains.
- Type consistency: every injected tensor is CUDA FP32 contiguous `[tokens, 2816]`; the student prefix remains CUDA BF16 internally.
