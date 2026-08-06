# Project01 64K Streaming Hidden Implementation Plan

> Historical implementation record. The active 128K/300M+50M contract in
> `2026-08-03-project01-128k-reasoning-materialization.md` supersedes its 64K/175M+175M
> launch and PCA budgets. The streaming hidden transport remains in use.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Support 65,536-token reasoning generation and bounded-memory, KV-preserving CUDA hidden collection for Project01 PCA.

**Architecture:** Keep llama.cpp's KV cache alive across explicit token chunks. Python allocates only one chunk of requested hidden layers, immediately merges eligible CUDA rows into float64 Chan statistics, and then reuses/releases the chunk. Existing 2048-token full-sequence APIs remain compatible.

**Tech Stack:** Python 3.10, ctypes, C++17, llama.cpp C API, CUDA, PyTorch, NumPy, unittest.

## Global Constraints

- Long-context hard limit is exactly 65,536 Gemma-token positions.
- Default `n_batch = min(n_ctx, 4096)` and `n_ubatch = min(n_batch, 512)`.
- No environment-variable configuration or fallback.
- Raw hidden values remain on CUDA and are never written to CPU or disk.
- The first hidden chunk clears KV; later chunks retain KV and use contiguous absolute positions.
- Any position discontinuity, invalid mask, CUDA error, or provenance mismatch is fatal.

---

### Task 1: Fixed bounded batch defaults

**Files:**
- Modify: `llama_cpp_gemma4_teacher.py`
- Modify: `tests/test_llama_cpp_gemma4_teacher.py`

**Interfaces:**
- Produces: `_resolve_batch_sizes(n_ctx: int, n_batch: int | None, n_ubatch: int | None) -> tuple[int, int]`

- [ ] **Step 1: Write failing batch-size contract tests**

Test `(2048, None, None) -> (2048, 512)`, `(65536, None, None) -> (4096, 512)`, explicit valid overrides, and fatal values where either size is nonpositive, `n_batch > n_ctx`, or `n_ubatch > n_batch`.

- [ ] **Step 2: Run the focused tests and confirm the missing interface failure**

Run: `.venv/bin/python -m unittest tests.test_llama_cpp_gemma4_teacher.BatchSizingTests -v`

- [ ] **Step 3: Implement and use `_resolve_batch_sizes`**

The constructor must call:

```python
resolved_batch, resolved_ubatch = _resolve_batch_sizes(n_ctx, n_batch, n_ubatch)
options.n_batch = resolved_batch
options.n_ubatch = resolved_ubatch
```

- [ ] **Step 4: Run the focused tests**

Run: `.venv/bin/python -m unittest tests.test_llama_cpp_gemma4_teacher.BatchSizingTests -v`

### Task 2: KV-preserving CUDA hidden chunk ABI

**Files:**
- Modify: `llama_cpp_gemma4_teacher.cpp`
- Modify: `llama_cpp_gemma4_teacher.py`
- Modify: `tests/test_llama_cpp_gemma4_teacher.py`

**Interfaces:**
- Produces C ABI: `project01_llama_teacher_hidden_cuda_chunk(...)`
- Produces Python internal method: `_hidden_chunk_cuda(token_ids, *, position_start, clear_kv, hidden_layer_numbers) -> LlamaCppDistillationBuffers`

- [ ] **Step 1: Write failing Python validation tests**

Test that position start is nonnegative, chunk length is at most configured `n_batch`, position end is at most configured `n_ctx`, and `clear_kv` is required at position zero.

- [ ] **Step 2: Run the focused tests and confirm failure**

Run: `.venv/bin/python -m unittest tests.test_llama_cpp_gemma4_teacher.HiddenChunkContractTests -v`

- [ ] **Step 3: Refactor the C hidden implementation around one internal chunk function**

The function must set each batch position to `position_start + index`, clear memory only when requested, capture exactly `n_tokens` rows per layer, and preserve the context KV cache across later calls. Existing `project01_llama_teacher_hidden_cuda` delegates with `position_start=0` and `clear_kv=true`.

- [ ] **Step 4: Bind the new ABI and store context capacities on the Python teacher**

Set ctypes arguments explicitly, including `ctypes.c_int32 position_start` and `ctypes.c_bool clear_kv`. Every nonzero C return raises `_last_error` with no recovery path.

- [ ] **Step 5: Force-build the wrapper**

Run: `.venv/bin/python -c 'from llama_cpp_gemma4_teacher import build_wrapper; print(build_wrapper(force=True))'`

### Task 3: Masked streaming covariance

**Files:**
- Modify: `llama_cpp_gemma4_teacher.py`
- Modify: `tests/test_llama_cpp_gemma4_teacher.py`

**Interfaces:**
- Extends: `CudaHiddenPCAAccumulator.update(hidden_states, selection_mask=None) -> None`
- Produces: `LlamaCppGemma4Teacher.accumulate_pca_for_tokens(tokens, eligible_mask, accumulator, *, chunk_size=512) -> int`

- [ ] **Step 1: Write failing mask and chunk-loop tests**

The selection mask must be one-dimensional, Boolean, CUDA-resident, and exactly the hidden token length. Empty selections leave statistics unchanged. The public streaming method requires accumulator layers to match, a Boolean mask with one value per token, and `1 <= chunk_size <= n_ubatch <= 512`.

- [ ] **Step 2: Run focused tests and confirm failure**

Run: `.venv/bin/python -m unittest tests.test_llama_cpp_gemma4_teacher.StreamingPCAContractTests -v`

- [ ] **Step 3: Implement masked accumulator updates**

For each layer:

```python
samples = hidden.reshape(-1, hidden_size)
if selection_mask is not None:
    samples = samples[selection_mask]
if samples.shape[0] == 0:
    continue
```

Then retain the existing float64 batch mean/M2 and Chan merge.

- [ ] **Step 4: Implement `accumulate_pca_for_tokens`**

Normalize all IDs once, validate the CPU Boolean eligibility vector once, loop contiguous chunks, call `_hidden_chunk_cuda` with `clear_kv=(start == 0)`, move only the mask slice to CUDA, update the accumulator immediately, and return the exact eligible count.

- [ ] **Step 5: Run CPU contracts and CUDA integration**

Run the full unit suite, then outside the sandbox compare one-shot and chunked hidden outputs across a 513-token sequence and compare masked streamed statistics with direct CUDA statistics.

### Task 4: 64K documentation and 32-candidate special-token inspection

**Files:**
- Modify: `docs/project01_foundation_model.md`
- Generate ignored artifact: `reports/project01_teacher_reasoning_trajectory_inspection_32.json`
- Generate ignored artifact: `reports/project01_teacher_reasoning_trajectory_inspection_32.md`

**Interfaces:**
- Consumes the first 32 deterministic rows/seeds from `reports/project01_teacher_reasoning_prompt_capacity.json`.
- Produces exact decoded trajectories and special-token audit records.

- [ ] **Step 1: Update the design document**

Record the 175M/175M PCA split, 65,536 long-context cap, no old checkpoint reuse, fixed batch defaults, and chunked KV-preserving covariance path.

- [ ] **Step 2: Run fresh verification before inspection**

Run: `.venv/bin/python -m unittest discover -s tests -v`, force-build the C++ wrapper, and require `git diff --check` to exit zero.

- [ ] **Step 3: Run 32 deterministic generations outside the sandbox**

Use `n_ctx=65536`, default bounded batch sizes, reasoning enabled, budget `-1`, top-k 64, top-p 0.95, temperature 1.0, and each report row's existing seed. Preserve all outputs, including context exhaustion or malformed special structure.

- [ ] **Step 4: Validate and publish inspection artifacts atomically**

For every replay, require student-piece to Gemma-piece equality. Record all `<bos>`, `<|think|>`, `<|channel>`, `<channel|>`, `<|turn>`, and `<turn|>` positions with student ID, Gemma ID, and piece. Publish only after all 32 generations and audits finish.

- [ ] **Step 5: Review results and report resource evidence**

Summarize natural EOG count, malformed structures, original/student length ranges, special-token sequences, elapsed generation time, and maximum GPU memory. Do not start either 175M PCA stratum.

- [ ] **Step 6: Commit and push verified tracked changes**

Stage only runtime, tests, docs, spec, and implementation plan. Generated reports remain ignored.
