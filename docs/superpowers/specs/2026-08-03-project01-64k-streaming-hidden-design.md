# Project01 64K Reasoning Runtime and Streaming Hidden Design

## Scope

Project01 PCA uses two exactly weighted strata: 175,000,000 eligible positions from
new 2048-token raw-corpus prefill, plus 175,000,000 eligible positions from complete
teacher reasoning trajectories. Old PCA checkpoints are incompatible and must not be
resumed.

This change only supplies the long-context runtime primitives and a 32-candidate
inspection run. It does not start either 175M collection.

## Fixed long-context generation contract

- Maximum context: 65,536 Gemma-token positions.
- Reasoning: enabled through the embedded GGUF template.
- Reasoning budget: `-1`; the 65,536 context remains the hard generation limit.
- A trajectory is complete only when llama.cpp reports a natural EOG and the generated
  special-token structure contains thought-channel start/end and turn termination.
- Context exhaustion is an explicit rejection. A rejected physical row is never retried
  with another seed.
- `n_batch = min(n_ctx, 4096)` and `n_ubatch = min(n_batch, 512)` when callers do not
  provide explicit values. No environment-variable override or fallback is allowed.

## Streaming hidden contract

The C wrapper gains a stateful CUDA hidden-chunk call. The first chunk clears KV memory
and starts at position zero. Later chunks retain the same KV memory and use monotonically
increasing absolute positions. Each call captures only that chunk's requested layer
outputs into reusable CUDA buffers.

The Python PCA path loops over at most 512 tokens per chunk, transfers only the Boolean
eligibility mask to CUDA, immediately updates each layer's float64 count/mean/M2, and
then releases/reuses the raw hidden chunk. UNKNOWN, CONTROL, USER_DEFINED, and padding
positions are excluded; BYTE and ordinary pieces remain eligible. Raw hidden values
never enter CPU DRAM or disk.

For a 512-token chunk, 15 layers of float32 hidden buffers require about 82.5 MiB.
The persistent 15-layer float64 covariance state remains about 0.89 GiB. The code must
never allocate the approximately 41.25 GiB full 64K-by-15-layer hidden output.

## Correctness gates

- Unit tests fix default batch sizing and selection-mask validation.
- The C++ wrapper must build successfully against the pinned llama.cpp submodule.
- CUDA integration compares one-shot and multi-call chunked hidden outputs on a sequence
  crossing a chunk boundary.
- Masked streaming count/mean/M2 must match direct statistics for a small CUDA tensor.
- The 32-candidate inspection uses deterministic rows/seeds and records raw generated
  text, original/student lengths, natural-EOG state, rejection reason, and every
  special-token position/piece/ID mapping.
- Any mismatch, allocation error, malformed special-token sequence, or provenance drift
  terminates loudly. No partial success report is published.
