# Project01 OOB Non-Thinking Prompt Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Project01 OOB prompts exact prefixes of Phase 1 non-thinking conversations.

**Architecture:** The shared prompt builder renders a completed empty assistant turn with the same GGUF template arguments as Phase 1, validates the result, and removes only the empty turn terminator. Every existing OOB and periodic-evaluation caller inherits the correction.

**Tech Stack:** Python 3.10, Jinja2, SentencePiece, unittest.

## Global Constraints

- No reasoning-channel token may occur in an OOB prompt.
- Unexpected GGUF template output is fatal; there is no fallback or hard-coded substitute template.
- Training-data rendering remains unchanged.
- Existing unrelated working-tree changes must remain untouched.

---

### Task 1: Lock and implement the non-thinking prefix contract

**Files:**
- Modify: `tests/test_project01_student_generation.py`
- Modify: `project01_student_generation.py`
- Verify: `run_project01_student_out_of_box.py`

**Interfaces:**
- Consumes: `build_out_of_box_prompt_ids(tokenizer, prompt, *, chat_template_source) -> list[int]`.
- Produces: The same public function returning the exact token prefix before a Phase 1 assistant answer.

- [ ] **Step 1: Write the failing regression test**

  Render a completed `user`/`assistant` example through the real GGUF template
  with `enable_thinking=False` and `add_generation_prompt=False`. Tokenize it,
  locate the known answer suffix, and assert that
  `build_out_of_box_prompt_ids(...)` equals the exact prefix preceding the
  answer. Assert that `<|channel>`, `<channel|>`, `thought`, and `final` are
  absent from its token pieces.

- [ ] **Step 2: Verify the regression test fails for the current builder**

  Run:

  ```bash
  .venv/bin/python -m unittest tests.test_project01_student_generation.StudentGenerationTests.test_non_thinking_prompt_matches_structured_training_format
  ```

  Expected result: assertion failure showing the current prompt contains the
  GGUF generation-time `thought` channel and differs from the training prefix.

- [ ] **Step 3: Implement the minimal shared fix**

  In `build_out_of_box_prompt_ids`, render messages containing the user prompt
  followed by an empty assistant message with
  `enable_thinking=False, add_generation_prompt=False`. Require the rendered
  text to end in the template's empty assistant turn terminator, strip that
  suffix exactly once, reject channel markers, verify exactly one BOS, and
  tokenize without implicit BOS/EOS insertion.

- [ ] **Step 4: Verify focused and related tests**

  Run:

  ```bash
  .venv/bin/python -m unittest tests.test_project01_student_generation tests.test_project01_periodic_eval tests.test_project01_student_data
  ```

  Expected result: all tests pass with zero failures and zero errors.

- [ ] **Step 5: Run one real OOB example**

  Use the current complete checkpoint and the regular OOB runner for only the
  first fixed English prompt, retaining the 16-token streaming cap. Report the
  exact serialized prompt token pieces, all raw generated token pieces
  including special tokens, stop reason, and visible decoded text.
