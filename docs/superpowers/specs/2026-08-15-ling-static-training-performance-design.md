# Ling Static Training Performance Design

## 1. Objective

Measure the heterogeneous three-GPU pipeline correctly, compile the complete student model/loss/backward
compute path into one static specialization, and remove confirmed student hot-path overhead. The student
continues to run on the 48 GiB RTX 6000 Ada with the existing 12-block architecture and training
semantics.

## 2. Hard Invariants

1. Production teacher and student compute graphs are statically compiled. Eager exists only for explicit
   parity baselines.
2. Student compilation uses `torch.compile(fullgraph=True, dynamic=False, backend="inductor")` with
   Dynamo error suppression disabled and recompile errors enabled.
3. Runtime evidence must show one Dynamo training specialization, zero graph breaks, zero recompiles,
   and the fixed AOTAutograd forward/backward programs created by that specialization.
4. Compilation failure, unsupported kernel, dynamic specialization, graph break, or eager fallback is
   fatal.
5. The student architecture, parameters, 13 alignment targets, loss formula, global valid-token batch,
   optimizer hyperparameters, corpus order, checkpoint cadence, and evaluation content remain unchanged.
6. Runtime package patches are versioned, hashed, installed reproducibly, and recorded in the existing
   `ling-runtime.json` receipt. Direct edits to the live environment are forbidden.

## 3. Correct Measurement Before Optimization

A dedicated 20-microbatch profile runs after two warmups and before any optimized production launch. It
records CUDA-event GPU time and host wall time for:

- each teacher forward and hidden extraction;
- each D2H and H2D transfer;
- student forward/loss, AOTAutograd backward, gradient clipping, and optimizer step;
- tokenization/packing, queue wait, finite checks, metrics durability, checkpoint, and evaluation.

The profile reports physical tokens and eligible tokens separately. Hardware throughput uses physical
tokens; training progress uses eligible tokens.

MFU is never aggregated across heterogeneous GPUs or mixed precision. Versioned FLOP accounting reports:

- per-5070-Ti teacher active FP8 linear/MoE FLOPs, including only the eight routed experts plus the
  shared expert that execute for each token;
- per-5070-Ti teacher BF16 KDA/MLA/attention FLOPs as a separate component that is never added to the
  FP8 numerator or divided by an FP8 peak;
- RTX-6000-Ada student BF16 forward FLOPs and training FLOPs, including AOT backward and excluding
  transport, I/O, queue wait, optimizer, and checkpoint time;
- device-specific dense, non-sparsity FP8 or BF16 peak FLOP/s values stored in the hardware receipt with
  their source and exact GPU identity;
- achieved TFLOP/s and MFU for each compute component, plus end-to-end pipeline tokens/s as a separate
  utilization measure.

Unknown custom-kernel FLOPs or an unverified peak denominator invalidate MFU publication. The profiler
must fail instead of substituting `6N`, AI TOPS, sparsity peaks, or eligible-token throughput silently.

## 4. Fixed Student Graph ABI

The compiled student callable receives only fixed-shape CUDA tensors:

```text
input_ids                 int64   [8192]
positions                 int64   [8192]
cu_seqlens                int32   [257]
valid_mask                bool    [8192]
eligible_mask             bool    [8192]
teacher_targets           bf16    [13, 8192, 1536]
microbatch_loss_scale     fp32    []
```

Packing admits at most 256 real spans per 8K microbatch. When 256 spans are reached, the pack closes and
the remaining positions are padding; no trajectory is truncated or skipped. Unused `cu_seqlens` entries
repeat the final boundary and therefore represent zero-length spans. CUDA probes established that the
installed FLA KDA and xFormers CUTLASS forward/backward kernels handle leading, middle, and trailing
zero-length spans with bitwise-equal results and gradients.

Queue identifiers, slot state, digests, producer identity, generation, CUDA events, valid-token scalar
counts, metrics, and control flow remain outside the compiled signature. Rotating through all 16 FIFO
slot addresses must not create another specialization.

## 5. Compile-Compatible Attention Runtime

The installed runtime currently cannot satisfy the static training contract:

- Torch 2.13.0's Python meta registration for `aten._efficient_attention_backward` omits the operator's
  `out` positional argument and `window_size` keyword, causing xFormers CUTLASS AOT backward compilation
  to fail.
- FLA 0.5.1 decorates KDA and internal dispatch functions with `torch.compiler.disable`; fullgraph
  compilation fails when it reaches those wrappers.

The runtime installation gains one versioned source patch, one repository-owned custom-op module, and
exact installed-file/source hashes:

1. Align the efficient-attention backward meta signature with the live ATen operator schema and add a
   focused AOTAutograd forward/backward regression using fixed tensor `cu_seqlens`.
2. Register fixed-ABI `torch.library.custom_op` forward and backward nodes around the selected FLA
   Triton KDA implementation. Resolve the backend and device tiling before compilation. Keep runtime
   dispatch, logging mutation, environment reads, device enumeration, value-dependent temporary
   metadata, and `torch.compiler.disable` boundaries inside the opaque operator implementation.
   Register exact fake tensors and autograd. The outer graph must contain the named custom-op nodes and
   pass fixed-metadata, two-value parity, and single-specialization tests.

`FLA_DISABLE_BACKEND_DISPATCH=1` and `FLA_DISABLE_TENSOR_CACHE=1` are required before the first FLA
import. The first setting removes nested compiler-disabled dispatch wrappers. The second prevents the
identity-based tensor cache from returning stale chunk indices after fixed-shape `cu_seqlens` is
updated in place. `FLA_FLASH_KDA=0` remains mandatory. Import-order drift or a mismatched raw
implementation digest is fatal.

xFormers attention consumes fixed-shape CUDA `cu_seqlens` directly at the efficient-attention operator
boundary with constant `max_seqlen=8192`; it does not rebuild a Python `BlockDiagonalCausalMask` inside
the graph. FLA receives the same padded metadata. All input validation and backend provenance checks run
once before compilation and again on tensor outputs outside the graph.

## 6. Static Loss and Backward

The 13 alignment losses retain four fixed 2,048-token chunks. Boolean indexing that creates
data-dependent tensor shapes is replaced by fixed-shape elementwise masks and reductions. Empty eligible
input is rejected before graph entry. Inside the graph, denominators use the exact tensor counts and
cannot branch through Python or call `.item()`.

The compiled boundary covers the 12 student blocks, 13 alignment outputs, loss weighting/scaling, and
AOTAutograd backward. Optimizer step, scheduler, queue control, logging, and checkpointing remain outside
the graph. Eager and compiled gates compare all 13 outputs, total/component losses, every gradient,
gradient norm, and one optimizer-step result under the declared parity tolerances.

## 7. Remove Activation Checkpointing

All 12 block activation checkpoints are disabled for production. The RTX 6000 Ada smoke includes the
16-slot FIFO allocation and measures peak student forward/backward/optimizer memory. The gate requires at
least 4 GiB unallocated device memory after steady-state warmup. OOM or a smaller margin is fatal; the
runtime does not re-enable checkpointing automatically.

## 8. Student Hot-Path Cleanup

1. AdamW uses the CUDA fused implementation with the existing parameter groups and hyperparameters.
   Unsupported fused execution is fatal.
2. Per-step gradient clipping uses the fused/foreach path with `error_if_nonfinite=True`, combining the
   required gradient finite check with clipping.
3. Full parameter and optimizer-moment finite scans run at the existing 2M-token training-metrics
   boundary and immediately before every durable checkpoint. A failure blocks the optimizer/checkpoint
   transaction and exits nonzero.
4. CPU counts and attention metadata are computed before H2D. The compiled model/loss path contains no
   `.cpu()`, `.tolist()`, `.item()`, environment lookup, dynamic import, reflection, or Python state
   mutation.
5. Metrics JSONL records are buffered and file/directory `fsync` occurs at the 2M-token metrics boundary.
   Checkpoint, immutable milestone, evaluation, TensorBoard, and publication durability rules remain
   unchanged.

The fused optimizer and no-checkpoint candidate must pass an eager-reference parity gate over at least
one complete optimizer window. The optimized numerical path creates a new run identity and cannot resume
the previous eager checkpoint.

## 9. Verification

Required gates include:

1. CPU tests for MFU formulas, active-expert FLOP accounting, fixed pack capacity, zero-length metadata,
   loss masking, fatal compile policy, metrics batching, and resume cursor ownership.
2. Runtime tests reproducing both current compile failures before applying their patches.
3. Small CUDA tests proving fixed-metadata FLA KDA and xFormers CUTLASS forward/backward parity and one
   specialization.
4. Full student CUDA parity across different span layouts, masks, loss scales, and all 16 FIFO slot
   addresses.
5. A 20-microbatch profile proving stable graph counts, memory margin, component MFUs, transfer overlap,
   fused optimizer execution, and zero activation recomputation.
6. Crash-injection tests at FIFO fill, transfer completion, optimizer step, metrics flush, and checkpoint
   publication boundaries.

## 10. Non-Goals

- No change to student depth, width, initialization, router targets, training tokens, or Phase 2/3
  semantics.
- No multi-graph buckets, dynamic compilation, eager production path, compilation suppression, or
  reduced-context fallback.
- No claim of direct GPU RDMA on the current non-P2P topology.
