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

A dedicated 20-microbatch profile runs after two warmups and before any optimized production launch.
Every same-process CUDA component records CUDA-event GPU time and enclosing host wall time. CPU and
durability components record host wall time only. The serial baseline's vLLM EngineCore executes the
teacher in a child process, so `teacher_forward_hidden` records host wall time while its CUDA-event time
and MFU remain explicitly unavailable with the child-process boundary named in the receipt. A parent
process empty-stream event is invalid. Task 3 runner-side instrumentation supplies the first valid
teacher CUDA-event evidence. The serial profile wraps the real production boundaries. The teacher host
timer includes the blocking RPC; a nested optional observer on `LingTeacher.collect` measures actual
artifact load, validation, and cleanup separately, while physical target assembly has its own
`target_assembly` wall component. The metric durability timer invokes the real Phase 1 metric publisher
in an ephemeral work directory, including validation, token/s projection, JSON encoding, safe append,
and file/directory `fsync`; that directory is removed before the independent profile receipt is
published. The profile covers:

- each teacher forward and hidden extraction;
- each D2H and H2D transfer;
- student forward/loss, AOTAutograd backward, gradient clipping, and optimizer step;
- tokenization/packing, queue wait, per-microbatch scalar-loss finite checks, optimizer-boundary full
  parameter-gradient finite checks, metrics durability, checkpoint, and evaluation.

The profile reuses `TokenWeightedAccumulator` directly: scalar loss finiteness and backward execute for
every microbatch; full gradient scan, clipping, and optimizer step execute only when the production token
accumulator reaches a boundary. The formal token scheduler is applied to accumulated eligible tokens
immediately before that optimizer step. The 20 measured samples must contain exactly one complete
optimizer boundary; zero or multiple boundaries invalidate either profile schema.

The profile reports physical tokens and eligible tokens separately. Hardware throughput uses physical
tokens; training progress uses eligible tokens.

The profile CLI keeps the source configuration canonical. Its isolated `RunContext.run_dir` may differ
from canonical `paths.output_root`, while every production Phase 1 context must still match that output
contract exactly. Runtime-receipt and provenance validation always use the unchanged canonical config.
The CLI captures a complete `LaunchInvocation` but publishes no training launch bundle.

The independent profile identity and envelope bind the canonical provenance digest, launch
argv/executable/source-config digest, required environment snapshot, and exact physical CUDA identity.
The private issuance snapshot retains the exact `LingConfig` and context digest; every identity
validation and publication re-runs source-config semantics plus `build_provenance`, and publication
rejects a context digest that differs from the signed identity. Serial baseline
admission requires exactly one visible GPU, whose active logical device resolves through the public
`torch.cuda.get_device_properties(logical).uuid` property to the RTX 6000 Ada UUID. The UUID is
rendered safely with `str()` to support Torch's `_CUuuid`, then normalized only by adding the missing
`GPU-` prefix and checked against the strict canonical UUID regex; device name and compute capability
are also bound.
Profile receipt publication records the temporary inode from its creation file descriptor and requires
the linked destination to retain that exact device/inode through post-write validation. Failure cleanup
only unlinks regular, non-symlink paths that still match the recorded identity, then fsyncs the profile
directory. Replaced temporary or destination paths are preserved and produce an explicit rollback error
chained from the publication failure. After byte and digest validation through the read descriptor, a
final pathname `lstat` must still match the same regular device/inode before success can be returned.
The future three-GPU envelope requires exactly two fixed 5070 Ti UUIDs in the explicit `teacher_0` and
`teacher_1` roles plus the fixed RTX 6000 Ada UUID in the `student` role. Missing properties, an extra
visible device, role swapping, environment drift, or a missing launch identity is fatal.
Execution identities can only be issued by the public capture factory backed by a module-private
authority and immutable issuance registry. Receipt publication revalidates that exact snapshot; caller
construction, copying/resealing, or mutation of UUID/name/compute-capability/launch/environment fields
is fatal. Identity validation and publication also re-read every fixed environment-contract key and
require the live values to equal both the signed identity and private issuance snapshot; missing or
drifted values fail before publication creates its output directory. After all 20 measured
microbatches, Phase 1 re-captures the live launch and provenance, checks
both against their initial values, and supplies that fresh final launch to the second hardware/environment
capture before publication.

`validate_live_launch_invocation` is the single live-process authority used by profile capture,
identity validation, receipt publication, and the standard training launch publisher. It requires the
recorded PID to equal `os.getpid()`, exact process start ticks, full `/proc` cmdline digest and an exact
nonnegative argv tail offset. The argv tail must contain one `--config` whose absolute path equals the
captured source path. The captured executable must resolve to `/proc/self/exe`; mutable
`sys.executable` is not an authority. The source config must be a safe regular single-link file whose
current SHA-256 and parsed Ling semantics equal the expected config. Standard launch publication reads
the source a second time before writing either artifact and repeats both digest and semantic checks.
A launch-bundle publication tracks the exact `(st_dev, st_ino)` of each artifact it creates. Any later
write or final-verification failure removes those artifacts in reverse order and fsyncs the run
directory. Rollback only unlinks a current regular path with the same recorded inode; a replacement,
symlink, or other unsafe path is preserved and raises an explicit rollback failure chained from the
original error.
A syntactically valid caller-created `LaunchInvocation` therefore cannot receive a profile identity
signature.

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
The Task 2 serial receipt therefore publishes explicit unavailable reasons and rejects caller-supplied
MFU floats. A later controlled path may publish MFU only after binding exact component FLOPs,
runner-side CUDA-event evidence, device UUID, precision, and verified peak in one validation step.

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
