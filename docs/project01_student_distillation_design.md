# Project01 Full-Width Student Distillation Design

Date: 2026-08-09
Status: approved; implementation pending

## Goal

Distill Gemma 4 26B A4B into a 15-layer dense backbone while preserving the teacher's complete
tokenizer, hidden width, attention semantics, and vocabulary geometry. The student removes the
routed MoE path and keeps one shared dense FFN per layer. Future memory experts and their router
remain deferred.

The previous 8K-tokenizer, 768-hidden, PCA, learnable-projector, and output-KD experiments are
historical results. Their checkpoints cannot resume under this design.

## Fixed teacher and tokenizer

```text
teacher runtime: llama.cpp CUDA
teacher GGUF:    /mnt/s8t/lm_studio/models/lmstudio-community/
                 gemma-4-26B-A4B-it-QAT-GGUF/
                 gemma-4-26B-A4B-it-QAT-Q4_0.gguf
teacher layers:  30
hidden size:     2816
vocabulary:      262144
context limit:   262144
```

Teacher and student use the tokenizer embedded in the GGUF without token-ID remapping. BOS,
channel, turn, reasoning, and EOG tokens keep their original IDs and template semantics. The
student uses GGUF `token_embd.weight[262144,2816]` as a frozen BF16 vocabulary table:

```python
x = E_teacher[input_ids] * sqrt(2816)
logits = tanh((final_hidden @ E_teacher.T) / 30.0) * 30.0
```

The table is excluded from the optimizer and omitted from checkpoints. Checkpoints record the
GGUF hash and embedding-tensor identity; loading a checkpoint reloads the frozen table from the
same verified GGUF. Training never constructs vocabulary logits.

## Student architecture

Student layer `i` inherits the structural contract of teacher layer `2i`:

```text
layers:                 15
hidden size:            2816
attention Q heads:      16
local attention:        8 KV heads, head dim 256
full attention:         2 KV heads, head dim 512
attention pattern:      [local, local, full] x 5
sliding window:         1024
FFN:                    gated GELU-tanh, 2816 -> 2112 -> 2816
routed experts/router:  absent
dropout/bias:           absent
local backend:          FlashAttention 2 varlen
full backend:           xFormers 0.0.35 CUTLASS varlen
```

Local and full attention have different Q/K/V projection widths. The implementation must not
require `q_heads * head_dim == hidden_size`. RoPE base, rotary proportion, Q/K/V normalization,
attention scale, pre/post RMSNorm order, residual order, layer-output scale, final RMSNorm, and
logit softcap follow the teacher runtime exactly.

The ten local-attention layers call FA2 explicitly with packed `cu_seqlens`, causal masking, and a
left window of 1023. The five full-attention layers call xFormers
`memory_efficient_attention` with an efficient block-diagonal causal bias and explicitly select
`(cutlass.FwOp, cutlass.BwOp)`. The full-attention path keeps 16 Q heads, 2 KV heads, and head dim
512. Because xFormers' 5-D GQA path has no training backward, K and V are explicitly expanded to
16 heads at the CUTLASS boundary; this does not change the attention result. The packed bias makes
the kernel compute `sum(sequence_length**2)` and never materializes a dense 8192-by-8192 mask.

No Triton attention kernel, dense block mask, automatic xFormers dispatch, or attention fallback
is allowed. Import failure, a missing CUTLASS forward/backward operator, unsupported BF16/head-512
input, or a backend execution failure terminates immediately.

The expected scalar counts are:

```text
frozen tied vocabulary table:  738,197,504
trainable student body:         873,367,311 parameters
complete model:                 about 1.597B
```

All trainable parameters use BF16. Gradients and AdamW moments also use BF16. Loss arithmetic uses
FP32. Initialization keeps attention projections and FFN gate/up nonzero, FFN down zero, and layer
output scale one.

## Hidden objective

For `i = 1..15`, compare student layer `i` directly with teacher layer `2i`:

```python
layer_loss_i = masked_mean(
    mean((student_hidden[i].float() - teacher_hidden[2 * i].float()) ** 2, dim=-1),
    valid_loss_mask,
)
total_loss = mean(layer_loss_i for i in range(1, 16))
```

Teacher hidden targets are stored as scaled FP8 E4M3FN with BF16 row scales whenever they must
leave the teacher process. Every real token position participates, including special tokens. Only
dummy padding and an exact final-budget suffix are masked.

There is no PCA, hidden projector, centering, whitening, hidden softmax, cosine loss, output KD,
next-token CE, hard-label CE, KL, or training-time vocabulary-logit construction. Student layer 15
is recorded after final RMSNorm and matches teacher layer 30 after teacher output normalization.
The frozen shared `E_teacher.T` then maps both representations to the same vocabulary.

The objective identifier is:

```text
full_gemma_direct_hidden_mse_v1
```

## Phase 1: 50M structured non-thinking tokens

Phase 1 consumes exactly `50,000,000` eligible Gemma tokens. It contains no raw documents and no
thinking trajectories.

```text
source: /mnt/s8t/dataset-corpus/jingyaogong/minimind_dataset/sft_t2t.jsonl
source bytes: 14096018369
source sha256: b5dab3d590b3b4ae3bfeec891ba0c76b0de5acbec4f4b078dcd3912eb1735c79
template: GGUF tokenizer.chat_template
enable_thinking: false
tools/tool calls/tool roles: excluded
stored reasoning fields: excluded
maximum logical sequence: 8192 tokens
```

Every accepted row preserves its complete valid system/user/assistant conversation. Template
rendering must produce the GGUF role, channel, turn, and EOG tokens. Rows with malformed roles,
non-string content, invalid alternation, missing terminators, or over-8192 serialization are
rejected with a counted reason. JSON or schema corruption is fatal. Traversal follows physical
JSONL row order with no shuffle, random augmentation, repeat, or replacement. Exhausting the file
before 50M tokens is fatal.

Logical conversations remain separate causal sequences. Packed `cu_seqlens` drive both FA2 local
attention and the xFormers block-diagonal full-attention bias; positions restart at zero. Multiple
conversations fill one static 8192-token physical microbatch, and isolated dummy sequences fill
unused slots. Gradient accumulation targets 131072 real positions per optimizer step.
Special-token positions count toward the exact 50M budget and hidden loss.

## Phase 2 and Phase 3

Phase 2 and Phase 3 remain part of the 100M sanity profile and are deferred until an H100 80GB is
available:

```text
Phase 2: materialize 50M complete-thinking teacher targets, up to 131072 tokens per trajectory
Phase 3: train the Phase-1 student on those 50M complete-thinking targets without teacher residency
```

Phase 2 stores all 15 direct 2816-dimensional hidden targets in scaled FP8 plus token IDs, masks,
row identity, hashes, and provenance. It stores no PCA projection or logits. Phase 3 reloads the
frozen vocabulary table and continues the same optimizer, scheduler, and global token count. It
uses non-reentrant activation checkpointing and fixed packed-token buckets
`8192,16384,32768,65536,131072`.

The existing `project01_teacher_reasoning_trajectory_manifest_128k_50m.json` was sized with the
retired reduced tokenizer. Its 21,115 rows contain 29,806,851 full Gemma prompt-plus-generation
tokens, so it cannot satisfy the new 50M full-token Phase-2 budget. Before the H100 run, reasoning
materialization must continue or be regenerated until at least 50,000,000 full Gemma positions are
present. Phase 2 scans this capacity before loading the teacher and fails loudly if it is short.

Current RTX 6000 Ada work stops after Phase 1. Before H100 execution, a 131072-token memory gate
must run and terminate loudly on OOM. It may not reduce context, precision, token budget, or batch
shape automatically.

The controller defaults to Phase 1 only. Later H100 continuation reuses the same output directory
and its `short-complete.pt` checkpoint through the explicit
`--continue-deferred-h100-stages` flag. Starting all three stages in a fresh H100 run requires the
separate `--include-deferred-h100-stages` flag. Neither mode is selected implicitly.
The CUDA gate command follows the same boundary: `--gate-only` runs the 8192-token Phase-1 gate;
the 131072-token Phase-2/3 gates require `--include-deferred-h100-gates`.

## Optimizer and runtime

```text
optimizer:                  torch.optim.AdamW
peak LR:                   3e-4
betas:                     (0.9, 0.95)
epsilon:                   1e-8
weight decay:              0.01
global grad clip:          1.0
warmup:                    first 2% of complete 100M profile
final LR:                  10% of peak
trainable parameters:      BF16
gradients:                 BF16
Adam moments:              BF16
teacher targets:           scaled FP8 E4M3FN + BF16 row scale
hidden loss arithmetic:    FP32
```

`torch.compile` remains mandatory for the student outside the five explicit full-attention
boundaries. PyTorch 2.10 cannot AOT-trace xFormers CUTLASS backward because its
`_efficient_attention_backward` Meta registration does not match the runtime operator schema.
Each full-attention CUTLASS call is therefore an explicit `torch.compiler.disable` boundary, and
the static bucket runners use `torch.compile(fullgraph=False, dynamic=False)` with compile error
suppression disabled and recompilation treated as fatal. This is a fixed runtime contract, not a
fallback path.

There is no environment-variable configuration, attention fallback, dtype fallback, emergency
batch reduction, compile suppression, or automatic resume.

## Metrics, checkpoints, and failure policy

Every optimizer step writes JSONL and TensorBoard scalars for total MSE, 15 layer MSE values, LR,
gradient norm, throughput, allocated/reserved VRAM, optimizer step, and eligible-token progress.
Output entropy, top-1 agreement, and output-KD metrics are absent because Phase 1 constructs no
logits.

Phase-1 completion publishes `short-complete.pt` at exactly 50M eligible tokens. The checkpoint
contains only trainable student state, BF16 AdamW state, scheduler/cursor state, configuration and
source hashes, GGUF/tokenizer provenance, and `router_status: deferred`.

Missing inputs, hash drift, tokenizer/template drift, malformed structured data, non-finite
tensors, wrong hidden shapes, target corruption, FA2/xFormers/CUTLASS/CUDA/compile errors,
recompilation, OOM, and disk exhaustion are fatal. No error path silently changes the design.
