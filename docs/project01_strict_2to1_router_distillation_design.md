# Project01 Strict 2:1 Router Distillation Design

Date: 2026-08-12
Status: implemented; fresh training has not started

## Goal

Build a uniform 15-block student whose block `i` prepares the input expected by teacher layer
`2i`'s router. The future runtime can therefore reuse every second teacher router. The temporary
two-block student tail is removed.

## Student structure

The student contains exactly 15 standard dense blocks with attention pattern
`[sliding, sliding, full] x 5`. Every block uses the same `Project01Block` structure. There is no
special `TeacherFaithfulTailBlock`, semantic-stage expansion, or sixteenth physical block.

The model-wide final RMSNorm remains outside the 15 blocks. Its scale is copied from the teacher
GGUF `output_norm.weight`, frozen, excluded from the optimizer, and preserved in checkpoints as
non-trainable model state.

## Supervision points

For each student block, `router_input` is the raw residual stream after attention post-RMSNorm and
residual addition, immediately before FFN pre-RMSNorm:

```text
student block: 1, 2, 3, ..., 15
teacher layer: 2, 4, 6, ..., 30
target:        teacher attn_out immediately before router/shared-FFN normalization
```

All 15 router-input matrices cover every valid sequence position and all 2816 channels. Special
tokens participate. Dummy padding and an exact final-budget suffix remain masked.

Student block 15's completed output is compared with teacher layer 30 `l_out-29`. Both tensors are
captured before the model-wide final RMSNorm. This auxiliary target exists solely to train block
15's FFN; it does not restore the removed two-block tail.

## Loss

Each alignment uses FP32 arithmetic:

```python
alignment = 0.5 * masked_raw_mse + 0.5 * masked_cosine_loss
router_alignments = [alignment(student_router[i], teacher_router[2 * i]) for i in 1..15]
final_alignment = alignment(student_block_15_output, teacher_layer_30_output)
total_loss = (sum(router_alignments) + final_alignment) / 16
```

The router objective therefore contributes `15/16` of total loss. The final-output auxiliary
contributes `1/16`, equal to one router supervision point.

The objective identifier is:

```text
router_input_2to1_aux_output_mse_cosine_v1
```

## Targets, metrics, and compatibility

Teacher targets are quantized immediately from FP32 CUDA capture into scaled FP8 E4M3FN values
with BF16 per-row scales. Long-target Parquet uses a new strict schema containing 15 router inputs
and one pre-final-RMSNorm output. Older 15-output, 16-router, and 16-router-plus-final shards are
rejected.

Training and evaluation report aggregate loss, router aggregate MSE/cosine, the 15 per-router
metrics, and final-output auxiliary MSE/cosine. Entropy and top-1 metrics continue to use the
copied frozen final RMSNorm and frozen teacher vocabulary table.

The architecture, objective identifier, target schema, and config hash change. Existing student
checkpoints cannot resume. Training restarts from random initialization with new AdamW state and
scheduler position zero.

## Cleanup

Before the fresh run, remove every existing directory matching:

```text
artifacts/project01/student_*/checkpoints/
artifacts/project01/student_*/tensorboard/
```

Other reports, metrics, source data, GGUF files, and unrelated artifacts remain untouched.

## Failure policy

Missing router taps, wrong layer maps, post-final-RMSNorm auxiliary targets, trainable final
RMSNorm, stale target schemas, non-finite tensors, CUDA capture errors, compile errors, and OOM are
fatal. No fallback changes the architecture, loss, precision, context, or backend.
