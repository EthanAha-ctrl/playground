# Project01 Final EOG Boundary Implementation Plan

**Goal:** Ensure every complete structured Phase-1 conversation ends exactly at its final
Gemma 4 `<turn|>` EOG token.

**Architecture:** Keep the GGUF chat template unchanged. After rendering and tokenization,
the structured-data encoder validates the exact final token suffix `<turn|>`, newline and
removes only that final newline token. Earlier `<turn|>` plus newline separators remain
unchanged because they connect turns inside the same conversation.

**Tech stack:** Python, SentencePiece, Jinja2, unittest.

## Constraints

- A complete structured conversation must end with `<turn|>`.
- No token may follow the final `<turn|>`.
- Earlier turn separators remain byte-for-byte unchanged.
- An unexpected rendered or tokenized suffix is a fatal error.
- The GGUF chat template remains the sole formatting source.

## Task: Enforce the terminal EOG boundary

**Files:**

- Modify: `project01_student_data.py`
- Test: `tests/test_project01_student_data.py`

**Steps:**

1. Add a regression test that renders a multi-turn conversation and asserts that its final
   token is `<turn|>`, with no trailing newline token.
2. Assert that the earlier completed turns still retain their newline separators.
3. Run the focused test and confirm it fails against the current encoder.
4. Add strict suffix validation and remove exactly the final newline token.
5. Run the focused test, the complete data tests, and the full CPU test suite.
6. Materialize the first real 8K Phase-1 batch and assert all 22 real conversations end at
   `<turn|>` while the physical batch remains exactly 8192 tokens.
