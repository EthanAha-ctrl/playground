# Project01 Document-Isolated 2K and Aggressive PCA Design

## Scope

This design supersedes the active Project01 raw-prefill packing rule and the previous
`300M raw + 50M reasoning` PCA statistics budget. The new fixed PCA population is:

```text
raw_prefill:         15,000,000 eligible student-token positions
complete_reasoning:   2,500,000 eligible student-token positions
total:               17,500,000 eligible student-token positions
```

The populations retain the actual-count ratio `6:1`, so their Chan-merged covariance
weights remain `6/7` and `1/7`. Distillation token budgets, optimizer schedules, and
training mixtures are outside this design and will be decided separately.

The frozen transform consumed by later distillation is direct projection:

```python
teacher_projected = teacher_hidden @ teacher_pca[layer]
```

Covariance fitting remains centered and the FP64 per-layer mean is saved, but the mean is
not subtracted in the distillation forward path. Student forward/backward uses BF16;
optimizer state and gradient accumulation use FP32.

The existing 50M reasoning materialization remains an immutable reservoir. This design
does not regenerate trajectories, start hidden replay, collect PCA, or start training.

## Authority and fixed inputs

Raw text comes only from the locally verified `EleutherAI/SmolLM2-135M-10B` release.
The reduced student tokenizer and `new_to_gemma` mapping remain the canonical input
representation. Teacher token IDs are always derived as:

```python
teacher_input_ids = new_to_gemma[student_input_ids]
```

Raw-document special-token behavior follows the pinned Gemma 4 GGUF metadata and
llama.cpp vocabulary API, not the GPT-2 convention used by modded-nanogpt. The fixed
local GGUF declares:

```text
BOS token ID: 2
EOS token ID: 1
PAD token ID: 0
UNKNOWN token ID: 3
add_bos: true
add_eos: false
```

The high-level variable-length packing architecture is adapted from the current
`reference/modded-nanogpt` 124M loader. No modded-nanogpt token ID or GPT-2 EOT
convention is copied.

## Raw document sequence contract

Each accepted raw document becomes one independent causal sequence:

```text
[BOS] + student_tokenize(raw_text)
```

The maximum sequence length is exactly `2,048`, including BOS. At most `2,047` text
tokens are retained. An overlength document contributes only the retained prefix; its
tail is discarded and never continued in another sequence. EOS is not appended.

Empty text after tokenization contributes no sequence and is counted in the manifest.
A non-string text field, unknown source, schema change, tokenizer error, or mapping
mismatch is fatal.

Raw traversal reuses `smollm2-release-weights-striped-row-groups-v1`: verified parquet
shards are traversed by row-group stripe and physical row order. Each 3M convergence
increment receives the same per-source eligible-position quota vector, assigned from the
release weights with Hamilton largest remainder and summing exactly to `3,000,000`.
Repeating that vector five times yields nested checkpoints and exactly `15,000,000` fit
positions without a largest-remainder boundary changing between checkpoints. A separate
`65,536`-position held-out quota vector is allocated from the same weights. After a
source fills its fifth fit increment, traversal continues that source into its held-out
quota; fit and audit positions never overlap. The manifest records all derived integer
quotas and hashes the governing source-policy section of
`docs/project01_foundation_model.md`.

## Physical batching and attention isolation

The teacher runtime uses:

```text
maximum document sequence: 2,048 positions
n_batch:                    4,096 total tokens
n_ubatch:                     512 tokens
maximum sequences per batch:   64
```

Documents are appended in deterministic traversal order to a flat physical batch. Each
document receives a unique llama.cpp sequence ID and position IDs `0..length-1`. No
token belongs to multiple sequence IDs. Causal attention may access tokens with the same
sequence ID only; cross-document attention is forbidden. The 65th document starts a new
physical batch. With a 131,072-token context, `n_seq_max=64` preserves 2,048 KV positions
per raw document. Reasoning replay uses a separate `n_seq_max=1` context so one trajectory
may use the full 128K budget.

If the remaining physical-batch capacity can hold BOS plus at least one text token, the
next document contributes the prefix that fits and its remaining tail is discarded. If
fewer than two slots remain, the current batch is dispatched and that document starts
the next batch. This follows the modded-nanogpt truncation principle while preserving
Gemma's GGUF token semantics.

Student training must later consume the same sequence builder and document boundaries,
using a flat token buffer plus `cu_seqlens`/equivalent sequence metadata. Its physical
microbatch token capacity will be benchmarked separately; this design does not copy
modded-nanogpt's 8-GPU batch sizes.

## Dynamic eligibility mask

Every sequence carries a boolean mask aligned with student token positions:

```python
special_mask = is_special_by_student_id[student_input_ids]
eligible_mask = valid_position_mask & ~special_mask
```

UNKNOWN, CONTROL, USER_DEFINED, BOS, and padding positions are excluded. BYTE and
ordinary pieces are eligible. Special tokens remain in the Transformer input and may
affect later eligible hidden states. Document ends are represented by sequence metadata,
so raw packing creates no variable-position EOS token.

The same student-position mask selects the mapped teacher hidden rows. Any discrepancy
between student and teacher piece identity is fatal.

## Deterministic reasoning selection

The completed reasoning reservoir is fixed by:

```text
reports/project01_teacher_reasoning_trajectory_manifest_128k_50m.json
data/project01/teacher_reasoning_trajectories_128k_50m/
```

All shard hashes and row counts are verified before selection. Within each shard,
records are ordered by the unsigned digest value:

```text
sha256(ASCII(provenance_sha256 + ":" + shard_filename + ":" + record_index))
```

The selector visits shards in manifest order and takes one not-yet-selected record from
each shard, then repeats another round. This deterministic shard-round-robin continues
until selected trajectories contain at least `2,500,000` eligible positions. It has no
runtime RNG and gives every shard one selected trajectory before any shard contributes
its second. Selected trajectories are replayed in selector order, which makes every
0.5M reasoning checkpoint a nested prefix with full-artifact coverage.

For the currently verified immutable reservoir, this algorithm must reproduce:

```text
fit trajectories:                  1,100
fit eligible positions pre-mask:   2,501,619
fit shards covered:                      165
held-out trajectories:                    29
held-out eligible positions pre-mask: 71,415
```

Any different result with the same provenance hash is fatal.

Each selected trajectory is replayed in full with its original student IDs, special
tokens, and causal context. The final trajectory is not truncated; its eligibility mask
retains only the prefix required to make the reasoning accumulator count exactly
`2,500,000`.

After the fit target is reached, the same shard-round-robin stream continues with
previously unselected records until it provides a disjoint `65,536` reasoning eligible
positions for held-out convergence measurement. The held-out selection and exact final
mask are recorded in the manifest.

## Streaming covariance and PCA

For teacher layers `2, 4, ..., 30`, the collector maintains separate raw and reasoning
statistics:

```text
count
mean[2816]
M2[2816, 2816]
```

Hidden chunks stay on CUDA. Raw hidden states are never copied to CPU and are never
written to disk. Masked float64 Welford/Chan updates run immediately for each chunk.
The two completed populations are merged once with the Chan identity, including the
between-population mean correction. The final count must equal exactly `17,500,000`.

Each merged `2816 x 2816` covariance is eigendecomposed and its top `768` directions are
stored in FP64 as the frozen `teacher_pca[layer]: 2816 -> 768` projection. The artifact
also stores the FP64 mean and eigenvalues. A later BF16 training runtime must cast the
frozen basis explicitly and applies `hidden @ basis` without mean subtraction.

## Aggressive-budget convergence audit

The collector produces provisional merged PCA reports at fixed `6:1` checkpoints:

```text
 3.5M total =  3M raw + 0.5M reasoning
 7.0M total =  6M raw + 1.0M reasoning
10.5M total =  9M raw + 1.5M reasoning
14.0M total = 12M raw + 2.0M reasoning
17.5M total = 15M raw + 2.5M reasoning
```

A fixed held-out audit set contains the separately allocated `65,536` raw and `65,536`
reasoning eligible positions described above. For every one of
the 15 layers, the final `17.5M` basis is compared with the `14M` basis and must satisfy:

```text
normalized top-768 projector overlap:              >= 0.99
relative top-768 explained-variance drift:          <= 1.0%
relative normalized top-768 eigenvalue L2 drift:    <= 1.0%
relative held-out projected-energy drift:           <= 1.0%
```

Projector overlap is `trace(P_14M @ P_17.5M) / 768`, where each `P` is the orthogonal
projector onto that checkpoint's top-768 subspace. Explained variance is the fraction of
total covariance trace captured by the top 768 eigenvalues. Eigenvalue drift compares
the two top-768 eigenvalue vectors after unit-L2 normalization. Held-out projected
energy is the mean squared norm after projection.

Held-out hidden states are not stored. After each provisional eigendecomposition, the
collector replays the small held-out raw and reasoning sets and streams only the scalar
per-layer energy statistics. This preserves the CUDA-only raw-hidden contract.

The report also records the full principal-angle distribution without imposing a
single worst-angle threshold, because nearly degenerate eigenvectors may rotate within
a stable subspace.

Failure of any threshold at any layer is fatal. The collector publishes the audit and
failed state, then exits nonzero. It never extends the budget automatically, changes the
ratio, retries with another selection, or falls back to an older PCA artifact.

## Atomic state and provenance

Statistics checkpoints are atomically replaced at every convergence checkpoint and at
least every one million eligible positions between them. Resume requires an explicit
`--resume` and verifies hashes for the corpus policy, all parquet inputs, GGUF, original
and student tokenizers, `new_to_gemma`, special-token IDs, reasoning manifest and shards,
selection indices, layer list, batching contract, eligibility policy, and all counts.

Default invocation refuses existing outputs. A stale temporary file, incomplete shard,
count mismatch, CUDA error, llama.cpp error, document-boundary violation, or provenance
drift is fatal and receives no automatic repair.

## Verification requirements

Implementation must prove all of the following before a formal collection run:

1. GGUF BOS/EOS/add-token metadata matches this design.
2. Every student piece maps to an identical Gemma piece.
3. Packed multi-document hidden states equal separate per-document execution within the
   existing numerical tolerance.
4. Changing document A cannot change any hidden state for document B in the same
   physical batch.
5. Position IDs restart at zero for every document and no raw EOS is injected.
6. Long-document and physical-batch truncation are deterministic and tails are never
   resumed.
7. Dynamic special-token masks work at arbitrary positions and accumulator counts are
   exact.
8. Raw source quotas, reasoning indices, held-out indices, and provenance hashes are
   reproducible from a clean process.
9. CUDA streaming covariance matches direct statistics on a small fixture.
10. The live collector passes a small external-GPU smoke run before any full PCA job is
    launched.
