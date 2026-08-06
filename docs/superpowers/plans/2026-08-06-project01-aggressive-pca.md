# Project01 Aggressive PCA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, verify, and launch the deterministic CUDA-only Project01 teacher PCA collector for exactly 15,000,000 raw-prefill plus 2,500,000 reasoning eligible positions.

**Architecture:** A pure Python policy module owns corpus provenance, raw document packing, reasoning selection, exact masks, and checkpoint schedules. The existing llama.cpp wrapper gains a bounded multi-sequence hidden API so a 4,096-token logical batch can be streamed as 512-token CUDA chunks without cross-document attention. The collector owns FP64 per-layer statistics, eigendecomposition, convergence audits, atomic explicit-resume state, and the fixed no-argument launch command.

**Tech Stack:** Python 3.10.16, unittest, NumPy, PyArrow, SentencePiece, PyTorch CUDA, C++17, llama.cpp C API, CUDA runtime, tmux.

## Global Constraints

- Run Python only through `.venv/bin/python`; never invoke `uv run` or rebuild the environment.
- No environment-variable configuration, CPU teacher fallback, automatic retry, automatic resume, target reduction, or output overwrite.
- Fixed populations: raw `15,000,000`, reasoning `2,500,000`, total `17,500,000` eligible positions.
- Fixed checkpoints: `(3M,0.5M)`, `(6M,1M)`, `(9M,1.5M)`, `(12M,2M)`, `(15M,2.5M)`.
- Teacher layers are exactly `2,4,...,30`; hidden input is CUDA FP32 and PCA mean/M2/covariance/eigendecomposition use CUDA FP64.
- Frozen projection semantics for later distillation are `projected = hidden @ basis`; the saved mean is provenance/statistical metadata and is not subtracted by the distillation projection.
- The canonical PCA artifact stores FP64 mean, eigenvalues, and basis. Later BF16 training casts the frozen projection explicitly; student forward/backward uses BF16 and optimizer state/gradient accumulation use FP32.
- Raw document sequences are `[BOS] + student_tokenize(text)`, maximum length `2,048`, no EOS, and document tails are discarded.
- Logical raw batch capacity is `4,096` with at most `64` documents; CUDA decode chunks are at most `512`; every document has a unique sequence ID and positions restart at zero. Raw uses `n_seq_max=64`; reasoning uses a separate `n_seq_max=1` context.
- Raw hidden chunks stay on CUDA and are never written to disk or copied to CPU. Aggregate statistics and final PCA artifacts may be serialized.
- Any schema, hash, mapping, count, sequence-boundary, CUDA, llama.cpp, checkpoint, or convergence mismatch is fatal and exits nonzero.

---

### Task 1: Synchronize the authoritative documentation

**Files:**
- Modify: `docs/project01_foundation_model.md`
- Modify: `docs/superpowers/specs/2026-08-06-project01-document-isolated-aggressive-pca-design.md`

**Interfaces:**
- Produces one active PCA budget and one explicit projection/training-precision contract.

- [x] **Step 1: Replace the stale 300M/50M PCA section**

Record the active `15M raw + 2.5M reasoning` population, five 6:1 checkpoints, two 65,536-position held-out sets, 2K document-isolated packing, and the immutable 50M trajectory reservoir. Preserve 300M/50M only as historical wording where clearly labelled superseded.

- [x] **Step 2: Record projection and student precision decisions**

Add this exact mathematical contract:

```text
PCA fitting covariance is centered with the saved per-layer mean.
The frozen distillation transform is teacher_projected = teacher_hidden @ teacher_pca.
The saved mean is not subtracted in the distillation forward path.
Student forward/backward dtype is BF16; optimizer state and gradient accumulation are FP32.
```

- [x] **Step 3: Check document consistency**

Run:

```bash
rg -n "300,000,000|50,000,000|350,000,000|15,000,000|2,500,000|hidden @|BF16|FP32" docs/project01_foundation_model.md docs/superpowers/specs/2026-08-06-project01-document-isolated-aggressive-pca-design.md
git diff --check -- docs/project01_foundation_model.md docs/superpowers/specs/2026-08-06-project01-document-isolated-aggressive-pca-design.md
```

Expected: every active PCA statement says 15M/2.5M; historical values are explicitly superseded; whitespace check exits zero.

### Task 2: Deterministic PCA data policy and packing

**Files:**
- Create: `project01_teacher_pca.py`
- Create: `tests/test_project01_teacher_pca.py`

**Interfaces:**
- Produces constants `RAW_STAGE_TARGET=3_000_000`, `REASONING_STAGE_TARGET=500_000`, `STAGE_COUNT=5`, `RAW_HELDOUT_TARGET=65_536`, `REASONING_HELDOUT_TARGET=65_536`, `MAX_DOCUMENT_TOKENS=2_048`, `LOGICAL_BATCH_TOKENS=4_096`, `CUDA_CHUNK_TOKENS=512`, and `PCA_LAYERS=tuple(range(2,31,2))`.
- Produces `PackedBatch(student_ids, teacher_ids, positions, sequence_ids, eligible_mask, documents)` with one-dimensional NumPy arrays of equal length.
- Produces `build_raw_sequence(text, student_tokenizer, new_to_gemma, special_student_ids) -> RawSequence | None`.
- Produces `pack_raw_sequences(sequences, capacity=4096) -> Iterator[PackedBatch]`.
- Produces `select_reasoning_records(manifest_path, trajectory_dir) -> ReasoningSelection`.
- Produces deterministic raw and reasoning fit/held-out manifests with exact masks and SHA-256 provenance.

- [x] **Step 1: Write failing quota, sequence, and physical-packing tests**

The production mutations these tests catch are wrong Hamilton quotas, injected EOS, positions that do not reset, cross-document sequence ID reuse, a resumed long-document tail, and a non-exact final eligibility mask. Use hand-written token fixtures and require:

```python
self.assertEqual(allocate_stage_quotas(3_000_000), {
    "cosmopedia_v2": 44888,
    "dclm_edu": 1594414,
    "finemath": 50873,
    "fineweb_edu": 1062943,
    "infimm_webmath": 59850,
    "stack_edu": 187032,
})
self.assertEqual(sequence.student_ids[0], 2)
self.assertNotIn(1, sequence.student_ids)
self.assertEqual(batch.positions.tolist(), [0, 1, 2, 0, 1])
self.assertEqual(batch.sequence_ids.tolist(), [0, 0, 0, 1, 1])
```

- [x] **Step 2: Run the focused tests and confirm RED**

Run:

```bash
.venv/bin/python -m unittest tests.test_project01_teacher_pca.RawPolicyTests tests.test_project01_teacher_pca.PackingTests -v
```

Expected: import failure because `project01_teacher_pca.py` does not exist.

- [x] **Step 3: Implement raw sequence and packing policy**

Use `allocate_token_quotas` and `striped_row_group_order` from `build_project01_tokenizer.py`. Encode without automatic BOS/EOS, prepend the reduced tokenizer BOS exactly once, map IDs with `new_to_gemma`, validate piece identity for every position, and build masks only from the reduced SentencePiece piece kinds. When a document or physical-batch boundary truncates a sequence, discard the unconsumed tail permanently.

- [x] **Step 4: Run the raw policy tests and confirm GREEN**

Run the Step 2 command. Expected: all focused tests pass.

- [x] **Step 5: Write failing reasoning selector and provenance tests**

Create tiny real JSONL shards and a literal manifest in a temporary directory. Require per-shard digest sorting, shard-round-robin ordering, no fit/held-out record overlap, exact final masks, shard hash verification, and fatal count drift. A fixture with two shards must select record origins in this literal order:

```python
self.assertEqual(
    [(r.shard, r.record_index) for r in selection.fit],
    [("shard-00000.jsonl", 1), ("shard-00001.jsonl", 0),
     ("shard-00000.jsonl", 0), ("shard-00001.jsonl", 1)],
)
```

- [x] **Step 6: Run selector tests and confirm RED**

Run:

```bash
.venv/bin/python -m unittest tests.test_project01_teacher_pca.ReasoningSelectionTests tests.test_project01_teacher_pca.ProvenanceTests -v
```

Expected: missing selector interfaces.

- [x] **Step 7: Implement deterministic selection and exact masks**

Read every immutable trajectory record once, calculate the specified unsigned SHA-256 ordering key, and continue shard-round-robin until fit and then held-out budgets are reached. The live reservoir must reproduce `1,100` fit trajectories, `2,501,619` pre-mask eligible positions, `165` covered shards, `29` held-out trajectories, and `71,415` held-out pre-mask positions. A different live result raises `RuntimeError`.

- [x] **Step 8: Run all policy tests**

Run:

```bash
.venv/bin/python -m unittest tests.test_project01_teacher_pca -v
```

Expected: all policy tests pass.

### Task 3: Multi-sequence CUDA hidden transport

**Files:**
- Modify: `llama_cpp_gemma4_teacher.cpp`
- Modify: `llama_cpp_gemma4_teacher.py`
- Modify: `tests/test_llama_cpp_gemma4_teacher.py`
- Modify: `tests/integration_llama_cpp_streaming.py`

**Interfaces:**
- Extends `_TeacherOptions` with fixed `n_seq_max`.
- Produces C ABI `project01_llama_teacher_hidden_cuda_batch_chunk(teacher,tokens,positions,sequence_ids,n_tokens,clear_kv,layer_numbers,cuda_outputs,n_layers)`.
- Produces `LlamaCppGemma4Teacher.accumulate_pca_for_packed_batch(teacher_ids, positions, sequence_ids, eligible_mask, accumulator, *, chunk_size=512) -> int`.

- [x] **Step 1: Write failing metadata validation tests**

The tests catch unequal arrays, negative or decreasing per-sequence positions, sequence IDs outside `n_seq_max`, reused sequence IDs after a completed sequence, token counts above 4,096, chunk sizes above 512, and `clear_kv` misuse. Valid input includes two interleaved CUDA chunks whose per-sequence positions remain contiguous.

- [x] **Step 2: Run focused tests and confirm RED**

Run:

```bash
.venv/bin/python -m unittest tests.test_llama_cpp_gemma4_teacher.MultiSequenceHiddenContractTests -v
```

Expected: missing batch validation/API failure.

- [x] **Step 3: Implement the C ABI with exact llama sequence metadata**

Allocate `llama_batch_init(n_tokens, 0, n_seq_max)`. For every token set exactly one `seq_id`, the supplied position, and a valid token ID. Clear KV only on the first chunk, retain per-sequence next-position state across later chunks, and fail on discontinuity. Each submitted chunk is at most `n_ubatch=512`, so callback row order equals submitted row order and the existing CUDA device-to-device F32 copy remains valid.

- [x] **Step 4: Bind and implement the Python packed-batch method**

Normalize every metadata vector to contiguous `int32`, validate the complete 4,096-token logical batch before the first C call, then submit contiguous slices of at most 512 tokens. Move only each Boolean mask slice to CUDA, update FP64 statistics immediately, synchronize, and release hidden buffers before the next slice.

- [x] **Step 5: Build the wrapper and run unit tests**

Run:

```bash
.venv/bin/python -c 'from llama_cpp_gemma4_teacher import build_wrapper; print(build_wrapper(force=True))'
.venv/bin/python -m unittest tests.test_llama_cpp_gemma4_teacher -v
```

Expected: successful C++ build and all unit tests pass.

- [x] **Step 6: Run CUDA isolation integration tests outside the sandbox**

Test three real behaviors: packed hidden equals separate document execution; changing document A leaves document B hidden unchanged; and packed FP64 statistics equal direct selected statistics. Run:

```bash
.venv/bin/python -m unittest tests.integration_llama_cpp_streaming -v
```

Expected: all CUDA integration tests pass with no skips.

### Task 4: FP64 PCA artifacts and convergence math

**Files:**
- Modify: `llama_cpp_gemma4_teacher.py`
- Create: `tests/test_project01_pca_statistics.py`

**Interfaces:**
- Extends `CudaHiddenPCAAccumulator` with strict `state_dict()`, `load_state_dict()`, and `merge(other)` methods.
- Produces `eigendecompose_accumulator(accumulator) -> dict[int, LayerPCA]` with FP64 `mean`, descending `eigenvalues`, and `basis[2816,768]`.
- Produces deterministic eigenvector sign canonicalization: the largest-absolute component in each column is nonnegative.
- Produces `convergence_metrics(previous, final, heldout_energy_previous, heldout_energy_final)` using the four formulas in the approved design.

- [x] **Step 1: Write failing state, merge, eigensystem, and metric tests**

Use small hand-computed 3D fixtures. Require Chan merge to equal one-shot covariance; eigenvalues to be descending; `basis.T @ basis` to equal identity; sign canonicalization; direct projection `hidden @ basis` without mean subtraction; and literal convergence metrics for identical and rotated subspaces.

- [x] **Step 2: Run focused tests and confirm RED**

Run:

```bash
.venv/bin/python -m unittest tests.test_project01_pca_statistics -v
```

Expected: missing state/eigendecomposition interfaces.

- [x] **Step 3: Implement minimal FP64 state and PCA math**

Reject wrong layers, hidden sizes, dtypes, devices, shapes, negative counts, non-finite tensors, asymmetric covariance beyond tolerance, or nonpositive total variance. Run `torch.linalg.eigh` on CUDA FP64, reverse ascending outputs, retain 768 columns, canonicalize signs, and save the full eigenvalue spectrum for explained-variance auditing.

- [x] **Step 4: Run focused and existing accumulator tests**

Run:

```bash
.venv/bin/python -m unittest tests.test_project01_pca_statistics tests.test_llama_cpp_gemma4_teacher.StreamingPCAContractTests -v
```

Expected: all tests pass.

### Task 5: Atomic collector, resume, held-out audits, and CLI

**Files:**
- Create: `collect_project01_teacher_pca.py`
- Modify: `tests/test_project01_teacher_pca.py`

**Interfaces:**
- Produces `PCACollectionState` with provenance hash, stage index, exact raw/reasoning counts, raw cursor, reasoning cursor, atomic statistics paths, provisional PCA paths, and status.
- Produces `collect(*, resume: bool=False, smoke: bool=False) -> dict[str, object]`.
- CLI accepts only no arguments for a new formal run, exact `--resume`, or exact `--smoke`; combinations and unknown arguments fail.
- Fixed outputs: `checkpoints/project01_teacher_pca/`, `artifacts/project01/teacher_pca/`, `reports/project01_teacher_pca_status.json`, `reports/project01_teacher_pca_progress.jsonl`, and `reports/project01_teacher_pca_report.json`.

- [x] **Step 1: Write failing atomic-state and CLI tests**

Use temporary paths and fake policy/runtime objects. Require exclusive new destinations, refusal of stale `.tmp`, explicit resume only, all provenance hashes checked before teacher construction, exact stage counts, no automatic recovery after an injected error, atomic status `failed` publication followed by re-raise, and no final artifact before all convergence gates pass.

- [x] **Step 2: Run focused tests and confirm RED**

Run:

```bash
.venv/bin/python -m unittest tests.test_project01_teacher_pca.CollectorStateTests tests.test_project01_teacher_pca.CollectorPolicyTests -v
```

Expected: missing collector interface.

- [x] **Step 3: Implement provenance and atomic persistence**

Hash the 85 parquet files against the download manifest, GGUF, both tokenizer models, `new_to_gemma`, reasoning manifest/shards, active foundation policy section, layer list, dtype contract, packing contract, and selector output. Serialize each accumulator to a temporary file, fsync, rename, then atomically replace JSON status. Resume loads nothing until every hash and counter is verified.

- [x] **Step 4: Implement the five-stage collection loop**

For each stage, collect exactly 3M new raw and 0.5M new reasoning eligible positions into separate cumulative accumulators. Discard any unused eligible tail at a quota boundary. Merge raw/reasoning accumulators with Chan, eigendecompose, replay both fixed held-out sets, publish stage artifacts, and checkpoint. Stage five compares 14M with 17.5M and enforces every threshold for all 15 layers.

- [x] **Step 5: Implement final publication and fatal convergence behavior**

Publish FP64 mean, full eigenvalues, and `2816x768` basis only after counts equal `15M`, `2.5M`, and `17.5M`. Record that the downstream projection is `hidden @ basis`. If any threshold fails, publish the complete failed audit, set status to `failed`, and exit nonzero without publishing `teacher_pca.pt`.

- [x] **Step 6: Run collector policy tests and full unit suite**

Run:

```bash
.venv/bin/python -m unittest tests.test_project01_teacher_pca -v
.venv/bin/python -m unittest discover -s tests -v
```

Expected: all unit tests pass; only the explicitly external CUDA suite may be skipped inside the sandbox.

### Task 6: External verification, smoke, commit, and formal launch

**Files:**
- Modify: `docs/superpowers/plans/2026-08-06-project01-aggressive-pca.md` only to check completed boxes after evidence exists.

**Interfaces:**
- Produces a live detached `project01-teacher-pca-17m5` tmux job only after all gates pass.

- [x] **Step 1: Run fresh source and build checks**

Run:

```bash
git diff --check
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -c 'from llama_cpp_gemma4_teacher import build_wrapper; print(build_wrapper(force=True))'
```

Expected: zero whitespace errors, zero unit failures, and a successful wrapper build.

- [x] **Step 2: Run all CUDA integration tests outside the sandbox**

Run:

```bash
.venv/bin/python -m unittest tests.integration_llama_cpp_streaming -v
```

Expected: all tests execute on CUDA with no skip and no failure.

- [x] **Step 3: Run the live smoke collector outside the sandbox**

Run:

```bash
.venv/bin/python collect_project01_teacher_pca.py --smoke
```

The smoke uses separate smoke destinations, at least two raw documents in one packed batch, at least two reasoning trajectories, every layer, FP64 accumulation, eigendecomposition, held-out projection, atomic persistence, and explicit cleanup refusal on rerun. Expected: exit zero and exact smoke counts recorded.

- [ ] **Step 4: Commit tracked implementation after fresh verification**

Stage only the reviewed runtime, PCA modules, tests, docs, specs, and plans. Verify `git diff --cached --check` and the exact staged file list before committing. Generated checkpoints, reports, and artifacts remain ignored.

- [ ] **Step 5: Launch the formal detached job**

Refuse launch if the session, formal status, checkpoint directory, temporary file, or final artifact already exists. Start exactly:

```bash
tmux new-session -d -s project01-teacher-pca-17m5 '.venv/bin/python collect_project01_teacher_pca.py'
```

- [ ] **Step 6: Independently verify the live job**

Require the tmux session, a live collector PID, a readable running status with the expected provenance hash, at least one progress event, and nonzero GPU memory/utilization. Any missing condition is a launch failure and must be reported explicitly.
