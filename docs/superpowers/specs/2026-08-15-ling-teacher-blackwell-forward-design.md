# Ling Teacher Blackwell Forward Optimization Design

## 1. Objective

Reduce Ling teacher target-extraction latency on one NVIDIA GeForce RTX 5070 Ti per teacher
instance while preserving the exact 13 hidden-state targets consumed by Phase 1. The production
topology uses two independent 16 GiB RTX 5070 Ti teacher GPUs and one RTX 6000 Ada student GPU.

This work changes only the teacher forward path and its runtime provenance. It does not change the
student model, loss, optimizer, dataset order, checkpoint cadence, or evaluation semantics.

## 2. Hard Invariants

1. The teacher model remains `/mnt/s8t/lm_studio/models/Ling-3.0-tiny-fp8` in native FP8 weights with
   BF16 hidden-state targets.
2. Every request returns exactly the existing tap sequence `(2, 4, 6, ..., 24, 25)`; layer 25 is the
   existing final-output sentinel.
3. Target token IDs, per-request lengths, layer order, tensor shapes, BF16 dtype, finite values, and
   non-aliasing all remain fail-closed contracts.
4. Candidate targets must be bitwise equal to the eager baseline for every request and tap. No
   tolerance relaxation or baseline regeneration occurs automatically.
5. Production teacher execution must use a statically compiled compute graph. Eager execution is
   permitted only as the immutable parity and performance reference; it is never a production mode.
6. Full CUDA Graph mode is forbidden. The only admissible progression is eager baseline, compile-only
   with CUDA Graph disabled, then explicit PIECEWISE CUDA Graph.
7. The resolved compilation and CUDA Graph modes must equal the requested modes. Any graph break,
   dynamic recompilation, fallback to eager,
   graph disablement, missing kernel configuration, validation bypass, or unsupported device is fatal.
8. No device-specific RTX 6000 Ada autotune configuration is produced. FP8 tuning targets the exact
   RTX 5070 Ti device identity reported by the installed runtime.

## 3. Fixed Teacher-Only Gate

The gate exercises the training workload rather than text generation:

- four deterministic, versioned token-ID sequences with lengths `(4096, 2048, 1024, 1024)`;
- exactly 8,192 physical input tokens in one target-extraction call;
- `max_tokens=1`, used only to drive vLLM target extraction;
- all 13 BF16 taps, for a total target payload of 327,155,712 bytes;
- two unmeasured warmups and seven measured samples;
- explicit CUDA synchronization immediately before and after every timed sample;
- p50/p95 latency, target tokens per second, and process-tree GPU peak memory;
- immutable workload, model, tokenizer, runtime, engine-argument, and per-tap SHA-256 digests.

The eager baseline and each candidate run in fresh engine processes on the same physical GPU and
software receipt. Missing exclusivity, NVML visibility, CUDA synchronization, receipt fields, artifacts,
or digests aborts the gate. Synthetic gate metrics live outside training `metrics.jsonl` and its
TensorBoard run.

## 4. Validation Boundary

The current patched model forward performs hidden-state validation with CUDA-to-Python `bool()`,
`data_ptr()`, and Python set operations. Those operations are incompatible with fullgraph compilation
and cannot be trusted to execute on every CUDA Graph replay.

The patch will retain the existing 13 clones and their exact tap points. Count, dtype, shape, finite,
and non-alias validation moves to the vLLM runner boundary after compiled/captured output is materialized
and before it is handed to the hidden-state connector. Real execution, dummy/capture execution, and
replay output all pass through explicit validation. Tests inject every invalid condition and require a
fatal error on the optimized path.

## 5. Compilation Progression

### 5.1 Compile-only

The first candidate sets `enforce_eager=False`, selects vLLM compilation explicitly, and sets CUDA Graph
mode to `NONE`. The gate proves that compilation occurred, that no graph was captured, and that all 13
targets are bitwise equal to eager.

### 5.2 PIECEWISE CUDA Graph

Only a passing compile-only candidate may enable explicit `PIECEWISE` mode. The gate proves that capture
and replay occurred and that neither FULL graph nor eager fallback was selected. Capture shapes are kept
to the fixed teacher extraction workload; unnecessary decode capture shapes are excluded when the vLLM
API permits an exact restriction.

A compiled candidate is eligible for production only when every parity check passes, runtime evidence
proves one static graph with zero graph breaks or recompilations, and measured peak GPU memory leaves at
least 1 GiB free on the 16 GiB RTX 5070 Ti. PIECEWISE replaces compile-only only when its median target
throughput is at least 5% higher and p95 latency regresses by no more than 2%. Eager can never be selected
for production, regardless of benchmark result.

## 6. Sixteen-GiB Memory Contract

The existing eager profile measured 8.81 GiB for weights plus non-Torch memory and 1.15 GiB peak
activation for the same extraction contract. The previous 6.63 GiB KV cache supported 131,088 tokens and
is unnecessary for an 8,193-token teacher workload.

The 5070 Ti runtime uses an explicit 1 GiB KV-cache allocation rather than inheriting
`gpu_memory_utilization=0.35`. Model load, the 8K gate, compilation, graph capture, and replay must all fit
while preserving the 1 GiB free-memory margin. Allocation failure is fatal; the runtime never lowers
context length, tap count, batch tokens, or graph requirements to recover.

## 7. Blackwell FP8 Autotuning

After the PIECEWISE candidate passes correctness, tuning covers the eight Ling block-FP8 linear shapes
and the `E=128, N=512` block-FP8 MoE shape already identified by the runtime. Each candidate configuration
must pass kernel correctness before timing. Only entries that do not regress against the fallback kernel
are retained.

Validated JSON configurations enter a fixed commit in the Ling vLLM fork. The installer, patch hashes,
fork commit, installed-file inventory, and `ling-runtime.json` receipt are then regenerated atomically.
Uncommitted runtime overlays and untracked configuration files are forbidden.

## 8. Deliverables and Verification

1. A deterministic teacher-prefill benchmark and immutable eager receipt format.
2. Unit tests that fail before the validation-boundary change and cover count, order, shape, dtype,
   finite-value, alias, digest, resolved-mode, and fallback violations.
3. Compile-only and PIECEWISE candidates with real CUDA integration gates on RTX 5070 Ti.
4. Blackwell-specific FP8 configuration generation, correctness checks, and runtime provenance.
5. A final report containing eager, compile-only, PIECEWISE, and tuned measurements. Production selects
   the fastest passing statically compiled candidate. If no compiled candidate passes, launch is blocked
   with a fatal diagnostic; eager execution remains unavailable.

## 9. Non-Goals

- No RTX 6000 Ada teacher benchmark or FP8 autotuning.
- No FULL CUDA Graph experiment.
- No student-side optimization or multi-GPU queue implementation.
- No text-generation quality evaluation as a substitute for hidden-target parity.
- No silent fallback, automatic baseline rewrite, reduced workload, or skipped CUDA test.
