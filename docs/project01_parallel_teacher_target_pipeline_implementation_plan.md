# Project01 Parallel Teacher-Target Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Pipeline Phase 2 teacher inference with four CPU loaders and four bounded DRAM-backed Parquet writers, then feed Phase 3 with four verified ordered readers.

**Architecture:** One CUDA teacher remains the ordered producer. Complete FP8 targets cross an explicit CUDA-to-CPU boundary and enter a four-slot ordered writer pipeline; slot exhaustion blocks before the next teacher forward. Phase 3 performs one four-worker digest audit and then consumes a four-record ordered prefetch pipeline without repeating SHA-256.

**Tech Stack:** Python 3.10, PyTorch 2.10, llama.cpp CUDA wrapper, `concurrent.futures.ThreadPoolExecutor`, PyArrow Parquet, unittest.

## Global Constraints

- Fixed workers: Phase 2 input `4`, writer `4`, max in-flight targets `4`; Phase 3 verifier `4`, reader `4`, max prefetched records `4`.
- Configuration is checked-in JSON. Project01 environment variables are forbidden.
- One teacher instance and one teacher forward at a time.
- Visible sequence, target, manifest, optimizer, and checkpoint order remains deterministic.
- No retry, worker-count reduction, synchronous fallback, or artifact adoption.
- Any worker, CUDA, digest, schema, ordering, OOM, or stale-temporary error is fatal.

---

### Task 1: Fixed pipeline configuration

**Files:**
- Modify: `project01_student_config.py`
- Modify: `configs/project01_student_100m.json`
- Modify: `configs/project01_student_350m.json`
- Modify: `configs/project01_student_10b.json`
- Test: `tests/test_project01_student_config.py`

**Interfaces:**
- Produces: `PipelineConfig` and `Project01StudentConfig.pipeline`.

- [ ] Add tests requiring all six literal values and rejecting missing, unknown, non-integer, non-positive, and worker/bound relationship violations.
- [ ] Run `.venv/bin/python -m unittest tests.test_project01_student_config` and require the new tests to fail.
- [ ] Add:

```python
@dataclasses.dataclass(frozen=True)
class PipelineConfig:
    phase2_input_workers: int
    phase2_writer_workers: int
    phase2_max_inflight_targets: int
    phase3_verification_workers: int
    phase3_reader_workers: int
    phase3_max_prefetched_records: int
```

- [ ] Require the exact checked-in value `PipelineConfig(4, 4, 4, 4, 4, 4)` and attach it to `Project01StudentConfig`.
- [ ] Run the focused tests and commit `feat(project01): add fixed parallel pipeline config`.

### Task 2: Ordered parallel reasoning loader

**Files:**
- Modify: `project01_student_data.py`
- Test: `tests/test_project01_student_data.py`

**Interfaces:**
- Changes: `ReasoningTrainingStream(..., loader_workers: int)` requires an explicit positive count.
- Produces: ordered shard validation and parsing with at most `loader_workers` submitted shard tasks.

- [ ] Add fixtures with four shards whose injected worker delays complete out of order; require visible physical rows to remain strictly ordered.
- [ ] Add a worker-failure fixture and assert its original exception reaches the consumer before any later shard is yielded.
- [ ] Run the two new tests and require failure.
- [ ] Extract `_validate_reasoning_shard(path, metadata)` and `_read_reasoning_shard(path, mapping, special_ids)` pure worker functions.
- [ ] Use `ThreadPoolExecutor(max_workers=loader_workers)` for validation and bounded ordered parsing. Keep at most `loader_workers` shard futures submitted, yield only the oldest future, and cancel pending futures on error.
- [ ] Run `tests.test_project01_student_data` and commit `feat(project01): prefetch reasoning shards in order`.

### Task 3: Temporary writers, parallel digest audit, and ordered readers

**Files:**
- Modify: `project01_teacher_target_parquet.py`
- Test: `tests/test_project01_teacher_target_parquet.py`

**Interfaces:**
- Produces: `write_teacher_target_shard_temporary(path, record) -> TeacherTargetShardMetadata`.
- Produces: `publish_teacher_target_shard_temporary(path, metadata) -> None`.
- Changes: `load_teacher_target_manifest_strict(..., verification_workers: int)`.
- Changes: `read_teacher_target_shard_strict(..., verify_digest: bool = True)`.
- Produces: `iter_teacher_target_shards_prefetched(manifest, target_dir, reader_workers, max_prefetched_records)`.

- [ ] Add tests proving a temporary write never creates the final path, publication renames only the expected temporary file, and stale/mismatched temporary data fails loudly.
- [ ] Add a mocked SHA counter proving four-worker manifest validation hashes every shard exactly once.
- [ ] Add delayed reader tests proving completion order may differ while yield order matches the manifest and outstanding records never exceed four.
- [ ] Add reader and verifier failure tests requiring the original exception and no synchronous fallback.
- [ ] Run the new tests and require failure.
- [ ] Split the existing atomic writer into temporary write and ordered publication functions; keep `write_teacher_target_shard_atomic` as their strict composition for existing callers.
- [ ] Parallelize manifest verification with four bounded futures. Split stat checks from digest checks so a Phase 3 read can retain all schema/data validation while skipping only the already-completed digest pass.
- [ ] Implement the ordered reader iterator with `ThreadPoolExecutor`, a four-future bound, eager failure checks, ordered yield, and cancellation on error.
- [ ] Run `tests.test_project01_teacher_target_parquet` and commit `feat(project01): add ordered parallel target IO`.

### Task 4: CUDA-to-DRAM boundary and Phase 2 writer backpressure

**Files:**
- Modify: `project01_teacher_target_parquet.py`
- Modify: `train_project01_student.py`
- Test: `tests/test_project01_teacher_target_parquet.py`
- Test: `tests/test_train_project01_student.py`

**Interfaces:**
- Produces: `offload_teacher_target_record_to_cpu(record) -> LongTeacherTargetRecord`.
- Produces: `_OrderedTargetWriterPipeline` with `submit(path, cpu_record)`, `wait_for_capacity()`, `drain()`, and fail-loud context-manager shutdown.

- [ ] Add a representative record test proving every nested output tensor is CPU-resident and detached after offload.
- [ ] Add a fake writer test that holds four futures incomplete and asserts a fifth teacher callback is never invoked until the oldest target publishes.
- [ ] Add out-of-order completion and writer-failure tests requiring contiguous manifest prefixes and immediate producer wakeup.
- [ ] Run the new tests and require failure.
- [ ] Implement complete synchronous CUDA-to-CPU record ownership transfer before writer submission.
- [ ] Implement a four-slot pipeline where capacity is acquired before teacher inference and released only after oldest-target rename plus manifest publication. Check every completed future for exceptions before launching another teacher forward.
- [ ] Update `run_materialize_long_stage` to pass `config.pipeline.phase2_input_workers`, keep one teacher, offload, release CUDA tensors, submit, and drain in order.
- [ ] Record loader/writer counts, maximum in-flight targets, pause count, and pause seconds in `materialize_long_report.json`.
- [ ] Run focused tests and commit `feat(project01): pipeline teacher targets through dram`.

### Task 5: Phase 3 parallel readers

**Files:**
- Modify: `train_project01_student.py`
- Test: `tests/test_train_project01_student.py`

**Interfaces:**
- Consumes: Task 3 parallel manifest verifier and reader iterator.

- [ ] Add a stage test with delayed fake readers that asserts manifest-order optimizer consumption, four-record maximum prefetch, and one digest verification per shard.
- [ ] Run the new test and require failure.
- [ ] Pass `config.pipeline.phase3_verification_workers` to manifest loading and replace the direct shard loop with `iter_teacher_target_shards_prefetched(..., reader_workers=4, max_prefetched_records=4)`.
- [ ] Preserve the existing batch packing, loss, metric, optimizer, scheduler, deletion, and CUDA cache boundaries.
- [ ] Record verification/reader counts and maximum prefetched records in `final_report.json`.
- [ ] Run focused tests and commit `feat(project01): prefetch long targets in phase three`.

### Task 6: Full verification and runtime smoke

**Files:**
- Modify: `tests/integration_project01_three_stage_cuda.py`
- Modify: `docs/project01_student_distillation_design.md`
- Modify: `docs/project01_three_stage_distillation_implementation_plan.md`

- [ ] Extend the CUDA gate report with fixed worker counts, DRAM offload device audit, maximum in-flight targets, producer pause evidence, maximum prefetched records, and peak CUDA memory.
- [ ] Run `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'` and require zero failures.
- [ ] Run `git diff --check` and require zero output.
- [ ] Run the real CUDA integration gate outside the sandbox; OOM, graph break, recompile, worker failure, or artifact mismatch is fatal.
- [ ] Run a fixed immutable-subset performance smoke and report serial versus four-worker timing without automatically changing configuration.
- [ ] Commit and push all verified changes.

### Task 7: Ten-prompt Student generation smoke

**Files:**
- Use: `evaluate_project01_student.py`
- Output: `/tmp/project01_student_10_prompt_smoke.json`

- [ ] Load `long-complete.pt` through the strict checkpoint loader and build only the BF16 Student on CUDA.
- [ ] Use the exact Gemma reasoning prompt renderer for ten common factual, arithmetic, translation, and short-explanation prompts.
- [ ] Run greedy generation with a hard 128-new-token bound and EOG termination. Do not load the teacher.
- [ ] Atomically write prompt, prompt token count, generated token IDs, decoded text, termination, elapsed seconds, and peak CUDA memory for every record.
- [ ] Display all ten decoded answers and report garbling, EOG rate, and obvious factual correctness without changing model code.
