# Project01 Unified Phase 1 Design

## Decision

Project01 has one canonical Phase 1 training trajectory. The former 50M, 300M, and 10B profiles no
longer define separate Phase 1 runs. The first two values are observation or manual-stop points on
the same trajectory.

The canonical Phase 1 contract is:

```text
profile name:                 unified_phase1
structured source passes:    1
estimated scheduler horizon: 1,870,000,000 tokens
warmup:                       first 37,400,000 tokens
rolling checkpoint interval:  10,000,000 tokens
```

The first 37.4M tokens use 2% warmup. The 1.87B horizon is estimated from the completed 50M prefix.
The source runs to EOF once, so the final actual count may differ. If it exceeds 1.87B, training
continues at the configured final learning rate through EOF.

The checked-in structured source is consumed once in physical JSONL row order. The completed 50M
run used 136,424 of 5,109,432 rows, which estimates roughly 1.87B Gemma eligible tokens for the
complete file. The actual final count is recorded from the full pass.

## Runtime contract

`short-distill` accepts only `configs/project01_student_phase1.json`. Passing any former
`local_100m`, `server_350m`, or `full_10b` profile to Phase 1 is a fatal configuration error.

Every 10M-token optimizer boundary publishes the existing atomic rolling checkpoint and periodic
evaluation. SIGINT or SIGTERM continues to request a controlled stop after the current physical
microbatch and publishes an exact recovery checkpoint. Resume requires the same canonical config,
matching provenance, and an explicit checkpoint path.

At source EOF, any partial gradient accumulation is committed, a final periodic evaluation runs at
the exact token count, and `short-complete.pt` is published. `short_distill_report.json` records
`completion_reason: source_exhausted`.

The 50M and 300M labels do not appear in Phase 1 configuration or scheduling. A human may inspect,
stop, or resume at either boundary without changing profile, optimizer state, scheduler state, or
data traversal.

## Deferred Phase 2 and Phase 3

The existing 100M, 350M, and 10B JSON files remain available only for the deferred Phase 2/3 code
paths during this change. Their long-trajectory token budgets and manifests are unchanged. They do
not authorize a new Phase 1 run.

The canonical Phase 1 config carries no reasoning budget. This change does not launch or redesign
Phase 2/3.

## Failure policy

There is no shortened warmup, inferred resume checkpoint, data repetition, or legacy Phase 1
fallback. A wrong profile, provenance mismatch, missing checkpoint, malformed config, corrupt row,
or empty usable corpus terminates with an explicit error.
