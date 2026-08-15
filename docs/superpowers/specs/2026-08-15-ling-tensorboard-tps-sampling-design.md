# Ling TensorBoard TPS and Sampling Design

## Scope

Change only Phase 1 training-dashboard instrumentation. Training data, loss,
optimizer, checkpoints, periodic evaluation, and `metrics.jsonl` publication
frequency remain unchanged.

## Metrics

Remove the three FPS TensorBoard tags. Emit four tags with an explicit
eligible-token throughput unit:

- `performance/end_to_end_tokens_per_second` = cumulative observed eligible
  tokens / cumulative real wall time. This includes prior checkpoint and eval
  overhead and therefore matches the measured end-to-end rate used for runtime
  estimates.
- `performance/teacher_target_tokens_per_second` = current eligible-token
  count / teacher-target seconds.
- `performance/student_forward_tokens_per_second` = current eligible-token
  count / student-forward seconds.
- `performance/loss_backward_tokens_per_second` = current eligible-token
  count / loss-and-backward seconds.

All numerators and denominators must be finite and strictly positive. Invalid
or non-monotonic inputs are fatal; there is no fallback.

## Sampling

Continue appending every trajectory to `metrics.jsonl`. Write training
TensorBoard scalars only when observed eligible tokens cross the next 2,000,000
token boundary. Resume derives the next boundary from the checkpoint cursor so
it cannot burst-publish old intervals. Periodic checkpoint/eval TensorBoard
publication keeps its current frequency.

Run TensorBoard with `--samples_per_plugin=scalars=200` so the web client
receives at most 200 sampled scalar points per tag.

## Existing History

Rebuild the active training event history from `metrics.jsonl` through the
safe rolling-checkpoint boundary. Aggregate per-stage eligible-token deltas and
seconds inside each 2,000,000-token bucket. Emit one exact end-to-end point at
the rolling-checkpoint boundary using its cumulative `elapsed_seconds`; future
training adds the continuing curve.

The swap remains recoverable until the rebuilt event file passes direct event
parsing and the live TensorBoard tag check. Then remove the old event backup.

## Verification

Use focused tests only:

- TPS projection formulas and invalid-input loud failures;
- 2,000,000-token TensorBoard gate while JSONL remains per trajectory;
- focused history-rebuild aggregation.

Do not run the full repository test suite for this instrumentation-only change.
