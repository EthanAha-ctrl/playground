# Project01 FP8 Teacher Targets Implementation Plan

**Goal:** Convert every detached FP32 projected-hidden and retained-logit teacher output to
per-row scaled FP8 immediately, then release the FP32 chunk before collecting the next chunk.

**Scope:** This increment changes the in-memory teacher-target representation and its direct
consumers. It does not change teacher inference, add Parquet materialization, implement the
two-pass trainer, start training, or choose gradient accumulation.

## Fixed contract

- Input target chunks are finite CUDA FP32 matrices.
- Stored values use `torch.float8_e4m3fn`.
- Each row has one positive finite BF16 scale on the same device.
- Zero rows use scale `1.0`.
- Quantization happens before a chunk is appended to the collector.
- The collector returns no FP32 target tensor.
- Consumers explicitly decode to FP32; dtype or metadata mismatch is fatal.
- No BF16/FP16 fallback is permitted.

## Task 1: Scaled FP8 codec

Files:

- Create `project01_teacher_target_fp8.py`.
- Create `tests/test_project01_teacher_target_fp8.py`.

Steps:

1. Add failing tests for dtype/shape, round-trip accuracy, zero rows, and fatal
   validation of wrong dtype or non-finite input.
2. Run the focused tests and confirm failure because the module is missing.
3. Implement `ScaledFP8Tensor` and `quantize_teacher_target_fp8` with the fixed contract above.
4. Run the focused tests and the complete CPU test suite.

## Task 2: Collector and consumers

Files:

- Modify `train_project01_student.py`.
- Modify `project01_student_loss.py`.
- Modify `evaluate_project01_student.py`.
- Modify `tests/test_project01_student_loss.py`.
- Modify `tests/test_train_project01_student.py`.

Steps:

1. Add failing tests proving the distillation losses accept scaled FP8 teacher targets and retain
   FP32 loss/gradient agreement on deterministic fixtures.
2. Change `TeacherTargets` to contain only scaled FP8 tensors.
3. Quantize each projected-hidden/logit chunk immediately; delete the FP32 local before advancing.
4. Decode targets explicitly at loss and evaluation consumption points.
5. Assert recursively that returned teacher targets contain no FP32 tensors.
6. Run the focused tests, complete CPU suite, and a tiny CUDA collector dtype/lifecycle gate only.

## Hold after completion

Do not implement Parquet, 128K student activation checkpointing, training-loop two-pass routing,
or formal training in this increment. Those changes wait for the measured teacher optimization.

## Verification record

- Complete CPU suite: 153 tests passed, 3 CUDA-only tests skipped in the sandbox.
- Explicit sandbox-external CUDA lifecycle gate: 1 test passed at 2,048 tokens.
- The CUDA gate verifies that collector return values contain only FP8 E4M3FN values and BF16
  scales, and that live allocation above the warmed baseline stays within encoded storage plus a
  4 MiB allocator margin.
