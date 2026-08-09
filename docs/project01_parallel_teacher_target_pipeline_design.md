# Project01 parallel teacher-target pipeline design

## Scope

This design accelerates the existing two-pass long-context distillation pipeline without changing
the corpus, trajectory order, teacher runtime, student model, FP8 target representation, losses,
optimizer, scheduler, token budgets, or checkpoint provenance. It applies to Phase 2 teacher-target
materialization and Phase 3 teacher-free long-context distillation.

The target deployment storage is SSD. All concurrency values are explicit checked-in configuration;
Project01 environment variables remain forbidden. Missing configuration, worker failure, artifact
drift, CUDA failure, OOM, and ordering drift terminate the process with no retry or reduced-worker
fallback.

## Fixed concurrency configuration

Both formal profiles carry the following pipeline values:

```text
phase2_input_workers:          4
phase2_writer_workers:         4
phase2_max_inflight_targets:   4
phase3_verification_workers:   4
phase3_reader_workers:         4
phase3_max_prefetched_records: 4
```

Worker counts and bounds must be positive integers. Phase 2 writer workers must not exceed the
maximum number of in-flight targets. Phase 3 reader workers must not exceed the maximum number of
prefetched records.

## Phase 2 input preparation

The reasoning trajectory manifest and every declared shard retain their existing size, SHA-256,
row-count, schema, token-mapping, special-token, eligible-count, and strictly increasing
physical-row validation.

Four CPU workers validate and parse trajectory shards concurrently. The consumer receives complete
logical sequences in manifest shard order and file row order. Parallel completion order never
changes the visible sequence order, deferred-row matching, eligible-token accounting, or teacher
input.

At most four parsed shard results may be prefetched. A worker exception is propagated with its
original type and context before another teacher inference is launched.

## Phase 2 GPU-to-DRAM boundary

There is exactly one llama.cpp CUDA teacher instance. Multiple input workers do not create multiple
teacher models or concurrent teacher forwards.

For each selected deferred trajectory:

1. Acquire one target slot before launching teacher inference.
2. Run the complete teacher forward and construct scaled-FP8 projected hidden targets and retained
   8K logits on CUDA.
3. Copy the complete target record to CPU DRAM, including token IDs, masks, all 15 hidden targets,
   all per-row scales, retained logits, and their scales.
4. Validate that the resulting record is entirely CPU-resident and owns no CUDA tensor.
5. Release the per-trajectory CUDA targets and batch tensors.
6. Submit the CPU record to the writer pool.

The teacher may begin another forward only after a target slot is available. Consequently writer
backlog cannot create a fifth target in CUDA or DRAM.

## Phase 2 writers, backpressure, and ordered publication

Four writer workers serialize CPU records and write independent temporary Parquet shards. The
maximum number of targets that are writing, waiting for an earlier target, or awaiting manifest
publication is four in total. This limit includes active writer tasks; it is not an additional
four-entry queue.

Each worker writes uncompressed, non-dictionary Parquet, flushes and fsyncs the temporary file, and
computes its exact byte size and SHA-256. Worker completion may be out of order. Publication remains
strictly ordered:

1. Wait for the oldest outstanding target.
2. Require the temporary file metadata to match that target.
3. Atomically rename the temporary file to its final shard name.
4. Fsync the target directory.
5. Atomically publish the manifest containing the new contiguous shard prefix.
6. Release the target slot only after manifest publication succeeds.

When all four slots are occupied, the producer waits before the next CUDA teacher inference. The
loaded teacher remains resident while paused.

An exception from any writer sets a shared fatal state. A producer waiting for capacity is awakened
and raises the original failure. If a teacher call is already executing, that call may return, but
its result is not submitted after the fatal state is observed. No later target is published. Failed
temporary files remain visible for diagnosis, and resume refuses stale temporary files.

## Phase 3 verification and reader pipeline

Phase 3 performs one complete pre-training artifact audit using four verification workers. Every
manifest shard receives the existing temporary-file, filename, byte-size, and SHA-256 checks. Phase
3 does not repeat the full SHA-256 scan immediately before reading the same shard.

Four reader workers then read Parquet shards concurrently. Each reader still checks the path and
byte size, Parquet schema, row-group count, uncompressed/non-dictionary codec contract, scalar
metadata, tensor byte lengths, FP8/BF16 dtypes, finite values, positive scales, masks, token counts,
eligible counts, and physical-row identity.

At most four decoded CPU records exist in the prefetch pipeline. Records are yielded to the GPU
consumer in manifest order regardless of worker completion order. The existing student forward,
2,048-position loss chunks, optimizer accumulation, scheduler progress, metrics, and final
checkpoint remain sequential and deterministic.

When the prefetch bound is full, readers stop accepting more work until the GPU consumer removes the
oldest record. A reader exception terminates training before the affected record is consumed. There
is no synchronous-reader fallback.

## Resume and artifact compatibility

The Parquet schema and manifest schema remain unchanged. Existing complete Phase 2 artifacts remain
readable. Existing checkpoints remain readable because model, optimizer, cursor, and provenance
schemas do not change.

Phase 2 resume accepts only the exact contiguous manifest prefix. A final shard outside that prefix,
a stale temporary shard, a missing shard, or any metadata mismatch is fatal. The writer pipeline
never silently deletes or adopts an unlisted file.

## Verification

CPU tests must cover:

- fixed configuration parsing and invalid concurrency relationships;
- deterministic ordered output from out-of-order input-loader completion;
- complete CUDA-to-CPU record ownership checks using representative tensors;
- no fifth teacher launch while four writer targets remain unpublished;
- out-of-order writer completion with strictly ordered rename and manifest publication;
- immediate writer-failure propagation to a blocked producer;
- parallel manifest verification with one SHA-256 pass per shard;
- out-of-order reader completion with ordered consumption and a four-record bound;
- reader failure without fallback;
- compatibility with existing Parquet and checkpoint artifacts.

CUDA integration must materialize multiple targets with delayed out-of-order writers, prove the
teacher pauses at the four-target bound, release all per-target CUDA buffers after DRAM offload, and
run Phase 3 from the resulting shards. The report records worker counts, maximum in-flight targets,
maximum prefetched records, teacher pause count and duration, bytes written/read, per-boundary
elapsed time, peak host memory, and peak CUDA memory.

A performance smoke compares the existing serial path with the fixed four-worker pipeline on the
same immutable shard subset. A slower result is reported explicitly and does not cause an automatic
configuration change.
