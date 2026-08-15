# Ling Training Dashboard Metrics Design

## Goal

Make the live TensorBoard training dashboard report the three per-frame pipeline
timings as FPS and report gradient norm only when an optimizer step actually
occurs. Preserve raw timing evidence and exact checkpoint/resume behavior.

## Accepted metric semantics

One frame is one physical packed Phase 1 training batch. TensorBoard derives:

```text
performance/teacher_target_fps  = 1 / performance/teacher_target_seconds
performance/student_forward_fps = 1 / performance/student_forward_seconds
performance/loss_backward_fps   = 1 / performance/loss_backward_seconds
```

Every elapsed value must be finite and strictly positive. Invalid values fail
loudly; no fallback value is permitted.

`metrics.jsonl` remains the durable raw record and keeps the three `*_seconds`
fields. The TensorBoard projection removes those three fields and emits only the
corresponding `*_fps` tags. This preserves forensic timing precision while making
the dashboard use the requested units.

## Gradient norm semantics

`optimization/gradient_norm` is the total norm returned by
`torch.nn.utils.clip_grad_norm_` at a real optimizer step. Phase 1 must omit the
tag from non-step frames. It must never use `0.0` as an absence sentinel.

The current run proves the distinction: its 908 positive norm records exactly
match its 908 optimizer-step increments, while all 14,541 zero records are
non-step placeholders.

## Current-history migration

The running TensorBoard training history contains legacy seconds tags and fake
zero norm points. Rebuild only the `tensorboard/training` event stream from the
durable `metrics.jsonl`, bounded by the exact rolling checkpoint cursor:

1. Load and validate the rolling checkpoint and every retained JSONL record.
2. Retain records with `global_tokens <= checkpoint.global_eligible_tokens`.
3. Project seconds to FPS.
4. For legacy records, emit gradient norm only when `optimizer_steps` increments;
   require that such records have a finite positive norm and non-step records have
   exactly the legacy zero sentinel.
5. Build and close a temporary TensorBoard event directory.
6. Stop only the TensorBoard process, atomically swap the rebuilt directory into
   `tensorboard/training`, then restart TensorBoard.
7. Verify that the dashboard exposes the three FPS tags, exposes no three seconds
   tags, contains no zero gradient-norm values, and that no trainer or EngineCore
   was started.

The legacy event file is deleted only after the rebuilt event stream passes local
event-accumulator validation. Its underlying raw measurements remain recoverable
from `metrics.jsonl`.

## Resume and provenance

No config field, model state, optimizer state, scheduler state, cursor, RNG state,
or base provenance changes. Source code hashes are not part of the checkpoint base
provenance. Resume continues from the exact rolling checkpoint at 120,126,264
eligible tokens and step 885 after the remaining design questions are resolved.

## Tests

- RED/GREEN unit test that TensorBoard receives FPS tags while JSONL preserves raw
  seconds fields.
- RED/GREEN Phase 1 test that a non-step frame omits gradient norm and a step frame
  emits the real positive norm.
- RED/GREEN rebuild test covering checkpoint truncation, optimizer-step inference,
  legacy zero removal, FPS conversion, and loud failure on inconsistent history.
- Full relevant unit suite, full repository test suite, real TensorBoard event
  inspection, process/GPU checks, and dashboard HTTP inspection.
