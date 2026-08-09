# Project01 Three-Stage Distillation Implementation Plan

Date: 2026-08-07
Status: historical implementation plan; superseded for the next run on 2026-08-09

> This file documents the implemented 8K-tokenizer/PCA/output-KD runtime and its completed CUDA
> gates. It is retained as implementation history. It must not be executed or treated as the
> active objective. The approved replacement design is
> `docs/project01_student_distillation_design.md`; its new implementation plan has not yet been
> written.

**Goal:** Replace the same-process 128K trainer with a fail-loud three-process runtime, verify all
three stages on CUDA, then launch the `local_100m` controller without waiting for the full run to
finish.

**Architecture:** Short samples train with an 8K llama.cpp teacher and 8K student microbatches.
Long reasoning rows are recorded deterministically, materialized later by a teacher-only 128K
process into scaled-FP8 Parquet shards, and finally trained by a teacher-free student process with
activation checkpointing and chunked losses. A parent controller runs the three processes in order
so CUDA allocations are released at every boundary.

**Tech stack:** Python 3.10, PyTorch 2.10, `torch.compile`, FlashAttention 2, llama.cpp CUDA,
PyArrow/Parquet, SentencePiece, unittest, tmux.

## Verification result

The formal gate report is `reports/project01_student_three_stage_cuda_gate.json` for config
SHA-256 `c0669e2cd51768e7a449ccb9cba5c225f9477feb88b5f5e5b62a0d192e66d5de`.

- `short-distill`: 8,192 physical tokens, complete chunked-loss backward and AdamW step.
- `materialize-long`: 130,236-token complete trajectory, scaled-FP8 Parquet size
  2,547,685,178 bytes, teacher-only process.
- `long-distill`: matching 130,236-token teacher-free activation-checkpointed backward and AdamW
  step; peak PyTorch reserved memory 16,522 MiB.
- The parent observed child exit and GPU release after every stage. No context, batch, trajectory,
  dtype, or chunk fallback was used.

## Post-launch objective revision

This file records the implementation and gates for commit
`e307ce133198d7874547b06ef0659283441ccba4`. Its stopped `local_100m` run uses hidden-channel CE
and JSONL-only observability and remains the immutable baseline artifact.

The approved 2026-08-08 revision replaces hidden-channel CE with equal-layer raw projected-hidden
MSE and adds a native in-process TensorBoard writer. Its implementation plan, tests, new
config/provenance hash, and CUDA gates are complete, and the replacement `local_100m` Phase 1
starts from a new output directory without resuming the baseline checkpoint. The three-process
architecture, FP8 target format, output KD, context limits, compile buckets, optimizer, and phase
ordering remain unchanged.

## Global constraints

- No real FP32-versus-FP8 soft-target parity experiment is required.
- Formal training starts only after the CPU suite and all three explicit CUDA gates pass.
- Any CUDA OOM terminates the current process and controller. Context, batch, trajectory, compile
  bucket, dtype, or loss chunk size never changes automatically.
- No fallback to eager attention, SDPA, CPU hidden transport, FP16 targets, BF16 targets, or
  uncompiled student forward is allowed.
- Student parameters, gradients, and AdamW moments remain BF16.
- Projection/logit matmuls and loss math remain FP32; detached target storage remains scaled FP8
  E4M3FN with BF16 per-row scales.
- Raw data precedes reasoning. Short reasoning precedes deferred long reasoning. Optimizer,
  scheduler, and global token progress continue across both student-training stages.
- Teacher router/expert internals remain out of scope.

## Fixed execution contract

### Stage 1: `short-distill`

- Teacher: `n_ctx=8192`, `n_batch=4096`, `n_ubatch=512`, `n_seq_max=1`.
- Student physical shape: exactly 8,192 tokens and exactly 64 FA2 sequence slots.
- Real raw/reasoning sequences stay isolated and complete. Padding tokens are distributed as
  evenly as possible across available dummy slots; every dummy position has
  `valid_loss_mask=False`. Trailing unused slots have zero length. FA2 2.8.3 forward/backward on
  the target GPU has explicitly passed a repeated-`cu_seqlens` zero-length-slot gate.
- Reasoning trajectories with more than 8,192 aligned positions are written to the deferred
  manifest and receive no teacher/student forward in this stage.
- The exact reasoning budget is applied before classification; an exact-budget suffix is masked
  while the complete logical trajectory remains recorded.

### Stage 2: `materialize-long`

- Runs in a new process after Stage 1 exits.
- Loads only the 128K teacher, PCA bases, selected teacher embedding, tokenizer mapping, and
  deferred manifest. Student parameters and optimizer never enter CUDA.
- Teacher: `n_ctx=131072`, `n_batch=4096`, `n_ubatch=512`, `n_seq_max=1`.
- Replays deferred rows in original physical-row order and writes one atomic Parquet file per
  complete trajectory.
- Scheduler/global trained-token counters do not advance.

### Stage 3: `long-distill`

- Runs in a new process after Stage 2 exits and its complete manifest is verified.
- Loads the Stage-1 student/AdamW/scheduler checkpoint and no teacher runtime.
- Trains deferred rows in original physical-row order with complete context.
- Student uses per-block non-reentrant activation checkpointing and chunked hidden/output losses.
- The long rows therefore receive later learning rates by design.

## Optimizer-step contract

- Target real loss positions per optimizer step: 131,072.
- Stage 1 multiplies each microbatch mean loss by its valid-position count, accumulates gradients,
  divides gradients by the accumulated valid-position count, clips once, and steps once.
- Stage 3 accumulates complete trajectories until the count reaches or exceeds 131,072. A single
  trajectory is never divided merely to hit the boundary.
- Raw end, Stage-1 end, and Stage-3 end force a partial optimizer step so checkpoints contain no
  pending gradients.
- LR is selected from global trained-token progress at the beginning of each optimizer step.
- Materialized-only rows never advance the scheduler.

## Fixed-shape student buckets

Buckets are exactly:

```text
8192, 16384, 32768, 65536, 131072
```

Each bucket contains exactly 64 logical sequence slots and therefore a fixed `cu_seqlens` shape
of 65. Real sequences occupy the first slots. The remaining tokens are split deterministically
and as evenly as possible over dummy sequences, positions restart at zero, and dummy loss masks
are false. Trailing unused slots are represented by repeated final `cu_seqlens` values. The
smallest fitting bucket is mandatory. An under-filled bucket with 64 real sequences is invalid
because it leaves no slot for isolated padding; normal packing therefore caps real sequences at
63 unless they exactly fill the bucket.

Each bucket owns a separately compiled callable:

```python
torch.compile(
    bucket_runner,
    backend="inductor",
    mode="default",
    fullgraph=True,
    dynamic=False,
)
```

`torch._dynamo.config.error_on_recompile=True` remains mandatory. A graph break, recompile, wrong
input shape, wrong `cu_seqlens` shape, or eager retry is fatal.

The five bucket runners must also own five distinct root `forward` code objects. Separate module
instances with a shared root `forward` are insufficient because TorchDynamo can reuse code-object
guards across instances. The CUDA cache-isolation gate invokes `8192 -> 16384 -> 8192` in one
process with one shared student and fails on any recompile.

Each callable fixes FA2 `max_seqlen` to its bucket token count. The eager dispatcher validates the
actual nondecreasing `cu_seqlens`, local positions, fixed 65-entry shape, and exact token shape
before entering the compiled graph. This removes the Python-int `max_seqlen` guard while retaining
document isolation.

## Parallel long-target pipeline

Both profiles explicitly configure four reasoning input workers, four Phase 2 writers, a total
four-target Phase 2 in-flight bound, four Phase 3 digest workers, four Phase 3 readers, and a total
four-record Phase 3 prefetch bound. These values are checked-in and exact.

Phase 2 acquires target capacity before teacher inference. It offloads the complete FP8 target to an
owned CPU record, releases CUDA target buffers, and submits the record to a temporary-file writer.
Temporary writes may finish out of order; rename and manifest publication remain ordered. Writer
overflow pauses teacher inference, and a worker exception wakes a blocked producer.

Phase 3 performs one parallel full-digest audit and then skips duplicate per-read digests. Ordered
reader prefetch overlaps Parquet decode with GPU training while preserving manifest, optimizer, and
scheduler order.

## Chunked loss contract

- Loss chunk size: exactly 2,048 physical positions.
- Hidden loss: all 15 mapped layers, all real positions including special tokens, equal layer
  weighting. Teacher FP8 rows decode only for the active chunk.
- Output KD: student logits are produced from `final_hidden[chunk] @ E.T`, softcapped at 30, and
  consumed immediately. The model never constructs full 128K-by-8K logits.
- Chunk loss computation uses non-reentrant checkpointing so softmax/log-softmax intermediates are
  recomputed during backward.
- Metrics are accumulated from detached token-weighted numerators and exact valid counts.

## Deferred manifest

The Stage-1 manifest is atomic JSON with schema version, status, config/profile/source hashes, and
rows in strictly increasing physical-row order. Each row stores:

```text
physical_row_index
token_count
eligible_count
student_ids_sha256
valid_loss_mask_sha256
```

Stage 2 rescans the verified source trajectory shards and requires exact equality for every row.
Missing, extra, duplicated, reordered, or mutated rows are fatal.

## Parquet target schema

One trajectory per file, one Parquet row group, no compression, no dictionary encoding. PyArrow
has no native FP8 type; dense payloads use binary columns containing contiguous raw bytes.

Required scalar/list columns:

```text
schema_version: int32
codec: string = "scaled_fp8_e4m3fn_bf16_per_row_v1"
physical_row_index: int64
token_count: int32
eligible_count: int32
student_ids: binary int32 little-endian
teacher_ids: binary int32 little-endian
valid_loss_mask: binary uint8
eligible_mask: binary uint8
```

For teacher layers `02,04,...,30`:

```text
hidden_lXX_values: binary [token_count,768] FP8 raw bytes
hidden_lXX_scales: binary [token_count,1] BF16 raw bytes
```

Output columns:

```text
logits_8k_values: binary [token_count,8000] FP8 raw bytes
logits_8k_scales: binary [token_count,1] BF16 raw bytes
```

Each file is written as `.tmp`, fsynced, renamed atomically, fsynced at the directory, then added
to an atomic manifest with SHA-256 and exact size. Resume verifies every published shard before
continuing and refuses stale temporary files.

## Checkpoint/process contract

Checkpoint schema advances to encode these phases:

```text
short_raw
short_reasoning
short_complete
long_reasoning
long_complete
```

`short_complete` contains model, BF16 AdamW state, scheduler/global counters, exact source cursors,
deferred-manifest SHA-256, and no pending gradients. Stage 3 requires this checkpoint plus the
complete target-manifest SHA-256. `long_complete` is the final immutable 100M checkpoint.

The parent controller launches each stage through `.venv/bin/python` as a child process, waits for
zero exit, verifies the stage artifact, samples GPU release to a fixed near-idle threshold, and
only then launches the next stage. Any nonzero child exit stops the controller.

## Implementation tasks

### Task 1: Deterministic routing and fixed bucket packing

Files:

- Modify `project01_student_data.py`.
- Modify `tests/test_project01_student_data.py`.

TDD steps:

1. Add failing literal tests for `<=8192` short classification, `>8192` deferral, exact-budget
   masking before classification, strictly ordered deferred rows, smallest fitting bucket, exactly
   64 sequence slots, fixed 65-entry `cu_seqlens`, position restarts, and false dummy masks.
2. Run the focused tests and confirm the new symbols are absent.
3. Implement the minimal routing/packing interfaces.
4. Run focused and full CPU tests.

### Task 2: Deferred manifest and checkpoint schema

Files:

- Create `project01_deferred_long.py`.
- Modify `project01_student_checkpoint.py`.
- Create `tests/test_project01_deferred_long.py`.
- Modify `tests/test_project01_student_checkpoint.py`.

TDD steps:

1. Add failing tests for atomic publication, stale temporary refusal, strict physical-row order,
   source/hash drift, phase validation, and absence of pending gradients at immutable boundaries.
2. Implement the manifest and schema-v2 checkpoint contract.
3. Run focused and full CPU tests.

### Task 3: Scaled-FP8 Parquet shards

Files:

- Create `project01_teacher_target_parquet.py`.
- Create `tests/test_project01_teacher_target_parquet.py`.

TDD steps:

1. Add failing round-trip tests with literal token/mask data and all 15 FP8 hidden targets plus
   logits; assert raw dtype/shape equality, schema, hashes, atomic resume, and fatal corruption.
2. Implement one-row uncompressed Parquet writer/reader and manifest.
3. Run focused and full CPU tests.

### Task 4: Activation checkpointing and chunked losses

Files:

- Modify `project01_student_model.py`.
- Modify `project01_student_loss.py`.
- Modify `tests/test_project01_student_model.py`.
- Modify `tests/test_project01_student_loss.py`.

TDD steps:

1. Add failing eager tests proving checkpointed and ordinary outputs/gradients agree, chunked and
   direct losses agree, full logits are absent, special positions participate, and dummy positions
   have zero gradient.
2. Implement per-block checkpointing and 2,048-position hidden/output KD.
3. Run focused and full CPU tests.

### Task 5: Fixed compile buckets

Files:

- Modify `project01_student_model.py`.
- Modify `train_project01_student.py`.
- Modify `tests/test_project01_student_model.py`.
- Modify `tests/test_train_project01_student.py`.

TDD steps:

1. Add failing tests for exact bucket selection, static compile arguments, wrong-shape fatal errors,
   one compiled callable per bucket, distinct root `forward` code objects, and sequential mixed-size
   calls under `error_on_recompile=True`.
2. Implement static bucket runners with `dynamic=False` and no retry path.
3. Run focused and full CPU tests.

### Task 6: Three stage entry points and gradient accumulation

Files:

- Replace the formal-training flow in `train_project01_student.py`.
- Create `run_project01_student_100m.py`.
- Modify `tests/test_train_project01_student.py`.
- Create `tests/test_run_project01_student_100m.py`.

TDD steps:

1. Add failing fake-runtime tests for 8K teacher configuration, long-row deferral, teacher-only
   materialization, teacher-free long training, token-weighted gradient accumulation, partial phase
   steps, scheduler continuity, child command ordering, nonzero/OOM stop, and artifact validation.
2. Implement the three explicit stage commands and parent controller.
3. Run focused and full CPU tests.

### Task 7: CUDA gates and launch

Files:

- Create `tests/integration_project01_three_stage_cuda.py`.
- Modify `docs/project01_foundation_model.md`.
- Modify `docs/project01_student_distillation_design.md`.

Execution steps:

1. Run an 8K real teacher/student/backward gate and record peak allocated/reserved memory.
2. Run one complete near-128K teacher-only FP8 Parquet materialization gate.
3. Exit the teacher process and run the matching 128K student-only checkpointed backward gate.
4. On any OOM, stop immediately and report the exact stage and CUDA memory report.
5. Run the complete CPU suite and `git diff --check`.
6. Launch `local_100m` through the parent controller in a named tmux session.
7. Verify the controller, child process, status artifact, first metrics row, and nonzero GPU work.
   Completion of the full 100M run is outside the launch goal.
