# Project01 128K Reasoning Materialization and 300M/50M PCA Design

## Scope

Project01 increases the complete-reasoning hard context limit from 65,536 to 131,072
positions and changes the fixed 350M-position PCA population to:

- `raw_prefill`: exactly 300,000,000 eligible student-token positions.
- `complete_reasoning`: exactly 50,000,000 eligible student-token positions.

The two per-layer covariance populations are merged with the Chan identity using their
actual counts. The resulting global covariance weights raw prefill at 6/7 (85.714%) and
complete reasoning at 1/7 (14.286%). There is no equal-stratum normalization,
oversampling, or post-hoc reweighting. All previous 175M/175M PCA checkpoints and
manifests are incompatible.

This work first runs a two-sample 128K GPU gate. A passing gate automatically starts the
50M complete-reasoning trajectory materialization as a detached job. It does not start
raw-prefill PCA collection, hidden-state replay, eigendecomposition, or training.

## Fixed 128K runtime contract

- Hard context limit: 131,072 positions.
- Default `n_batch`: `min(n_ctx, 4096)`.
- Default `n_ubatch`: `min(n_batch, 512)`.
- Reasoning enabled through the embedded GGUF chat template.
- Reasoning budget: `-1`; 131,072 remains the only generation limit.
- Sampling: top-k 64, top-p 0.95, temperature 1.0, deterministic per-row seed.
- Tools disabled.
- No environment-variable configuration, CPU teacher fallback, automatic retry, or
  reduced-context fallback.

The larger context only changes the maximum retained KV positions. Hidden replay still
uses at most 512-token CUDA chunks, retains KV across chunks in one trajectory, and
updates covariance without allocating a full-sequence hidden buffer.

## Two-sample GPU launch gate

The gate regenerates the first two deterministic rows from the existing 32-row
inspection with their original physical-row indices, byte offsets, seeds, prompts, and
sampling parameters. It uses `n_ctx=131072`, `n_batch=4096`, and `n_ubatch=512`.

The gate passes only if both samples satisfy all of the following:

1. Teacher construction and both generations complete without a CUDA, llama.cpp,
   tokenizer, schema, or provenance error.
2. Maximum observed GPU memory is at most 45,000 MiB on GPU 0.
3. Each generation stops on natural EOG before context exhaustion.
4. Generated special-token order is exactly `<|channel>`, `<channel|>`, `<turn|>`.
5. Student replay length is at most 131,072 and every student piece maps to the identical
   Gemma piece through `new_to_gemma`.

Any failed condition terminates loudly and prevents materializer launch. The gate writes
new 128K artifacts and never overwrites the 64K inspection:

```text
reports/project01_teacher_reasoning_trajectory_inspection_2_128k.json
reports/project01_teacher_reasoning_trajectory_inspection_2_128k.md
```

The report records exact new token IDs, decoded output, special-token positions and
mapped IDs, prompt/decode timing, peak GPU memory, and decoded-text comparison with the
corresponding 64K rows. The historical 64K artifact did not retain generated token IDs,
so it cannot support an exact cross-run token-ID comparison. Text divergence is reported
rather than treated as a fallback condition.

## Deterministic 50M trajectory materialization

The materializer consumes the fixed `jingyaogong/minimind_dataset/sft_t2t.jsonl` file in
physical row order. It validates the fixed byte size and SHA-256 before teacher
generation. For each row it applies the documented schema and tool-sample filter, uses
the optional initial system message plus the first user message, and derives the seed
from the dataset hash and zero-based physical-row index. A physical row is used at most
once; there is no shuffle, wraparound, replacement seed, or duplicate suppression.

A trajectory is accepted only when all of these conditions hold:

- llama.cpp reports natural EOG before 131,072 positions.
- Generated marker order is exactly `<|channel>`, `<channel|>`, `<turn|>`.
- The student replay contains at most 131,072 positions.
- Every student piece maps to an identical Gemma piece.

Context exhaustion and malformed model output are recorded semantic rejections and the
stream advances to the next physical row. JSON/schema errors, provenance drift,
tokenizer mismatch, CUDA errors, llama.cpp errors, storage errors, and unknown rejection
categories are fatal.

Eligible positions exclude UNKNOWN, CONTROL, USER_DEFINED, and padding pieces. BYTE and
ordinary pieces remain eligible. The materializer stops after publishing the first
complete accepted trajectory that makes cumulative eligible positions greater than or
equal to 50,000,000. It never truncates a stored trajectory. The later PCA selection
mask uses only the required prefix of eligible positions from the final trajectory so
the reasoning covariance count is exactly 50,000,000.

## Artifacts, checkpoints, and detached execution

Fixed outputs are:

```text
materializer: materialize_project01_teacher_reasoning_trajectories.py
trajectory directory: data/project01/teacher_reasoning_trajectories_128k_50m/
final manifest: reports/project01_teacher_reasoning_trajectory_manifest_128k_50m.json
progress log: reports/project01_teacher_reasoning_trajectory_materialization_128k_50m.jsonl
status: reports/project01_teacher_reasoning_trajectory_materialization_128k_50m_status.json
tmux session: project01-reasoning-128k-50m
```

Completed trajectories are grouped into atomic 128-trajectory JSONL shards; the last
shard may be smaller. Each record stores source row/offset, seed, serialized prompt IDs,
generated Gemma IDs, student replay IDs, eligible count, marker audit, and timing. Text
is reconstructed losslessly from token IDs and fixed tokenizer provenance instead of
being duplicated in every shard.

Progress state is atomically replaced at every completed shard boundary. An interruption
can lose at most the unfinished shard; that shard is regenerated with the same rows and
seeds after an explicit `--resume`. Resume validates all hashes, configuration, last
published shard, next physical row, counts, and rejection totals. Default invocation
refuses any existing destination. No automatic resume occurs.

After the two-sample gate passes, the launcher starts the fixed no-argument materializer
inside the detached tmux session and verifies that the session and status file become
observable. The Python process owns its structured progress log and terminal failure
record; tmux is only the persistent process container. Launch failure is fatal and is
reported immediately.

## Timing expectation

The 64K 32-row inspection yielded 164,843 materializable student replay positions.
Measured compute implies about 1.7 days for 50M if only accepted-trajectory work is
counted. Including the observed malformed long-tail cost gives about 4.0 days, and the
observed wall-time rate gives about 4.4 days. The 128K limit can extend malformed tails,
so two days is an optimistic lower bound rather than a completion deadline.

## PCA merge contract

The later PCA collector computes separate per-layer `count`, `mean`, and `M2` for:

1. exactly 300,000,000 newly collected raw-prefill eligible positions; and
2. exactly 50,000,000 materialized complete-reasoning eligible positions.

It then merges the two populations once with the Chan parallel-variance identity. The
between-population mean correction is included. The merged count must equal exactly
350,000,000. Counts or provenance that differ from this contract are fatal.

## Verification requirements

- Unit tests fix 131,072 context, 300M/50M budgets, count-weighted merge semantics, gate
  threshold, deterministic row/seed selection, marker validation, exact eligible counts,
  atomic shard publication, refusal to overwrite, and explicit-resume provenance.
- The llama.cpp wrapper is force-built against the pinned submodule.
- Existing unit and CUDA streaming-equivalence suites remain green.
- The two-sample gate runs outside the sandbox and independently verifies its published
  report before launch.
- The detached materializer must expose its tmux session, status record, and first
  progress event before launch is reported as successful.
- Neither PCA hidden replay nor training is started by this workflow.
