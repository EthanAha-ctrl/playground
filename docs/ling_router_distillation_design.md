# Ling Router Distillation Design

Date: 2026-08-13  
Status: approved design; non-source migration precedes source implementation

## Purpose

Build a reusable router-distillation system whose initial experts may contribute exactly zero while
the student approaches teacher behavior. The router and expert slots will later support plasticity
experiments.

Gemma 4, llama.cpp, GGUF teacher loading, the hybrid teacher-tail experiment, and the deferred
three-stage pipeline are retired. Git history is the only archive for those designs.

The current top-level Python implementation still targets the retired system. Until the source
migration is complete, it is not a valid implementation of this document.

## Teacher contract

The only teacher is:

```text
model:    inclusionAI/Ling-3.0-tiny-fp8
revision: 94219734724fb6be94c2d5574333b499cf8cb632
runtime:  inclusionAI/vllm-ling-v3
branch:   ling_3_0
commit:   92c1041123ddd8b40ae6faf7eafabac71a4c0b34
precision: official FP8 weights
```

The runtime must load `BailingMoeV3ForCausalLM` through the pinned InclusionAI vLLM fork. Loading
BF16, INT4, GGUF, upstream vLLM, Transformers eager, CPU offload, or another model is fatal. There
is no automatic fallback.

Relevant teacher architecture:

```text
vocabulary:             157,184
hidden width:           1,536
layers:                 24
attention group:        [KDA, KDA, KDA, MLA]
attention groups:       6
native context:         131,072
routed experts:         128
selected routed experts: 8 per token
shared experts:         1
tie_word_embeddings:    false
```

Input embedding and LM head are separate frozen tables. Both must be loaded exactly from the
teacher checkpoint and excluded from the optimizer.

## Student contract

The student keeps the teacher tokenizer, vocabulary, hidden width, and hybrid-attention period. It
halves depth by reducing six complete attention groups to three:

```text
student blocks:     12
student attention:  [KDA, KDA, KDA, MLA] x 3
hidden width:       1,536
vocabulary:         157,184
maximum context:    131,072
```

Each student block approximates two consecutive teacher blocks:

```text
student S1  approximates teacher (T1,  T2)
student S2  approximates teacher (T3,  T4)
...
student S12 approximates teacher (T23, T24)
```

The attention kind of a student block is determined solely by the student 3:1 KDA/MLA pattern.
It does not have to equal the attention kind of the even teacher layer providing that block's
target.

## Supervision contract

The twelve router-input targets are teacher layers:

```text
2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24
```

Student block `i` is compared with the router input at teacher layer `2i`. The router input is the
mathematical sum of the incoming residual and attention output, captured immediately before
`post_attention_layernorm`. It is the raw pre-normalization residual that feeds the teacher's
MoE/router path after that normalization.

Student block 12 output is also compared with teacher layer 24 output before the model-wide final
normalization. The final-output target trains the last student block's post-router transformation.

The loss keeps the existing FP32 raw-MSE plus cosine-alignment semantics. All twelve router targets
and the final-output target receive equal weight:

```text
alignment(x, y) = 0.5 * raw_mse(x, y) + 0.5 * cosine_loss(x, y)
total = (sum(router_alignments) + final_output_alignment) / 13
```

Teacher targets are encoded as FP8 E4M3FN values with one BF16 scale per row. Quantization,
serialization, and decoding must reject wrong dtype, wrong shape, non-finite values, stale temporary
files, schema drift, and digest mismatch.

## Training invariants retained across the migration

- The canonical Phase 1 schedule is 1,870,000,000 eligible tokens.
- Rolling checkpoints are anchored to global token zero and published every 10,000,000 eligible
  tokens.
- Checkpoints atomically replace the rolling path and contain model, optimizer, scheduler, cursor,
  elapsed-time, provenance, and software-version state.
- Resume restores exact token, optimizer-step, physical-row, metric-history, and TensorBoard purge
  boundaries.
- Packed documents restart positions and cannot attend across document boundaries.
- Exact-budget masking preserves complete context and masks only loss positions beyond the budget.
- Fixed out-of-box prompts use the same Ling chat-template contract as training.
- Generation stops on an end-of-generation token, context exhaustion, or the exact new-token cap.
- Periodic evaluation publishes checkpoint, evaluation, TensorBoard, and JSONL history in that
  order. Failures propagate.
- Frozen parameters and frozen vocabulary tables never enter the optimizer.
- Missing CUDA kernels, OOM, non-finite tensors, model/runtime mismatch, and unsupported execution
  paths are fatal.

## Non-source cleanup

### Documentation

Delete every previous Markdown file under `docs/`. This file is the only canonical document after
cleanup. No legacy archive is kept in the working tree.

### Artifacts

Delete `artifacts/project01/` in full, including old GGUF output, checkpoints, metrics, TensorBoard
events, OOB generations, gate workspaces, and cached wheels. These artifacts were produced by the
retired Gemma system and cannot initialize or validate the Ling system.

### Configuration

Delete the `100m`, `350m`, and `10b` legacy profiles. Rewrite the canonical Phase 1 configuration
for the pinned Ling teacher, the 12-block student, the twelve router targets, separate frozen input
and output vocabulary tables, the 1.87B-token schedule, and the 10M-token rolling interval.

Because the top-level source remains unchanged during this migration stage, the rewritten config
is allowed to be rejected by the old source. Silent compatibility fields are forbidden.

### Tests to delete

Delete only tests whose purpose is inseparable from a retired runtime, format, architecture, or
pipeline:

```text
tests/integration_llama_cpp_streaming.py
tests/integration_project01_three_stage_cuda.py
tests/test_llama_cpp_gemma4_teacher.py
tests/test_project01_deferred_long.py
tests/test_project01_gguf_parity.py
tests/test_project01_hybrid_tail_diagnostic.py
tests/test_project01_student_gguf.py
```

Delete every `tests/__pycache__` artifact.

### Tests to retain and migrate

Retain the other nineteen test files. Preserve their cross-model behavior while changing their
model-specific fixtures and constants to the Ling contract. In particular:

- checkpoint, resume, 10M milestones, TensorBoard purge, metric history, and signal behavior stay;
- OOB prompt construction, template parity, EOG stopping, context exhaustion, and exact token caps
  stay;
- structured-stream validation, packing, sequence isolation, exact-budget masking, and ordered
  parallel reads stay;
- FP8 target quantization and Parquet publication, hashing, prefetch ordering, and corruption
  detection stay;
- optimizer exclusion, token-weighted accumulation, scheduler, MSE/cosine metrics, and fatal error
  propagation stay;
- student-model assertions change to twelve `[KDA,KDA,KDA,MLA] x 3` blocks and twelve router taps;
- frozen-vocabulary assertions change from one GGUF embedding to two independent frozen checkpoint
  tables;
- vLLM assertions change from upstream v0.26 to the pinned InclusionAI fork and official Ling FP8
  model;
- teacher-target shapes change from width 2,816 and fifteen routers to width 1,536 and twelve
  routers.

The migrated tests are expected to fail against the unchanged top-level source. That red state is
intentional and becomes the executable contract for the source migration. Tests must fail for
specific missing Ling behavior; import errors, missing fixtures, and silent skips do not qualify.

## Verification for the cleanup stage

The cleanup stage is complete only when all of the following are true:

1. `docs/` contains only this file.
2. `artifacts/project01/` is absent.
3. Only the canonical Ling Phase 1 config remains.
4. The seven retired test files and all Python bytecode caches are absent.
5. The nineteen retained test files still encode their reusable behavior and contain no llama.cpp,
   GGUF teacher, Gemma tokenizer, 15-block, width-2,816, or teacher-layer-30 contract.
6. Git changes in this stage touch only `docs/`, `artifacts/`, `configs/`, and `tests/`.
7. Running the retained tests produces explicit Ling-contract failures attributable to unchanged
   source. Unexpected passes, collection errors, skips caused by missing fixtures, and fallback are
   fatal.
