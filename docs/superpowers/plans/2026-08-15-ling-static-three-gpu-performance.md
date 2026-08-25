# Ling Static Three-GPU Performance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在两张 RTX 5070 Ti 教师卡和一张 RTX 6000 Ada 学生卡上，以单一静态训练图、16 槽固定 FIFO 和可审计的分设备测量完成可恢复的 Ling Phase 1 训练。

**Architecture:** `ling_observability.py` 提供版本化 FLOP 模型、硬件分母收据与 20-microbatch 计时收据；它从不跨设备或精度聚合 MFU。教师端先通过独立 RTX 5070 Ti prefill gate 固化 vLLM compile/PIECEWISE CUDA Graph 与 Blackwell FP8 配置，学生端再由 `ling_static_student.py` 封装固定 8K ABI 的 fullgraph 前向、损失与 AOTAutograd 反向。`ling_target_fifo.py` 管理两生产者的 pinned-host 双缓冲、16 个 Ada 目标槽、顺序消费和 generation；Phase 1 仅从 READY 槽取目标并将已消费边界写入现有 checkpoint/publication 事务。

**Tech Stack:** Python 3.10、PyTorch 2.13.0+cu130、TorchInductor/AOTAutograd、CUDA events、vLLM、FLA 0.5.1、xFormers 0.0.35、Triton 3.7.1、NVML、pytest、JSONL、POSIX `fsync`。

## Reduced near-term scope ruling (2026-08-23)

The user explicitly approved a smaller path to resume training with fewer changes. This ruling supersedes later task text where it conflicts:

- Task 3 finishes with one fresh v39 eager-oracle plus COMPILE_ONLY validation and freezes COMPILE_ONLY as the teacher production mode. PIECEWISE remains explicitly rejected/deferred.
- Task 4 Blackwell FP8 autotuning is deferred.
- Tasks 5–6 are reduced to the minimum fixed-ABI Student `torch.compile(fullgraph=True, dynamic=False, backend="inductor")` forward/backward path and its fail-closed CUDA gate. Student CUDA Graph and extra kernel tuning are deferred.
- Task 7 is deferred in full: keep activation checkpointing and the existing optimizer/finite/durability path for now.
- Task 8 remains, but only the simple pinned-host staging plus 16-slot ordered FIFO contract (ordering, backpressure, fatal validation, no file transport) is in scope.
- Tasks 9–10 are reduced to minimum three-GPU admission, receipt, short smoke test, crash-safe handoff, independent review, commit/push, and training restart. Additional performance thresholds and optimizations require post-restart profiling evidence.

All global fail-loud, static-graph, device, provenance, parity, ordering, and no-silent-fallback constraints remain binding.

## Global Constraints

- 生产教师保持 `/mnt/s8t/lm_studio/models/Ling-3.0-tiny-fp8` 的原生 FP8 权重，并逐请求返回 `(2, 4, …, 24, 25)` 的 13 个 BF16、互不别名、有限目标。
- 生产学生保持 12 block、1536 hidden、13 对齐目标、既有损失公式、131072 valid-token optimizer window、语料顺序、checkpoint cadence 和评估内容；优化路径使用新的 run identity，拒绝恢复旧 eager run。
- 教师与学生生产计算图都必须静态编译。学生只允许 `torch.compile(fullgraph=True, dynamic=False, backend="inductor")`；Dynamo suppress-errors 关闭，recompile 视为错误。
- 所有编译、内核、设备、分母、数据契约、队列、顺序、超时、CUDA、校验、持久化和恢复故障必须抛出带上下文的异常并非零退出；生产路径不得选择 eager、动态 shape、弱验证、串行输运、文件输运、pageable host、直接 RDMA 或自动降级。
- 固定学生 ABI 为 `input_ids:int64[8192]`、`positions:int64[8192]`、`cu_seqlens:int32[257]`、`valid_mask:bool[8192]`、`eligible_mask:bool[8192]`、`teacher_targets:bf16[13,8192,1536]`、`microbatch_loss_scale:fp32[]`；最多 256 个 span，空项以最终边界重复编码。
- 物理 token 只用于硬件吞吐与 MFU；eligible token 只用于训练进度、调度器、checkpoint、metrics 与 TensorBoard。二者必须分别记录，禁止互相替代。
- MFU 只计算单一 GPU、单一精度、单一计算组件：`achieved_flop_s = component_flops / cuda_event_seconds`，`mfu = achieved_flop_s / verified_dense_non_sparsity_peak_flop_s`。未知 custom-kernel FLOPs、缺少来源/精确 GPU identity 的 peak、AI TOPS、稀疏 peak、`6N` 代替和使用 eligible-token 吞吐都使收据失效。
- 每张 5070 Ti 的教师 FP8 component 只计算八个被路由专家加 shared expert 的 active linear/MoE FLOPs。KDA、MLA 与 attention 单独形成 BF16 component，绝不与 FP8 numerator/peak 混合；缺少语义匹配分母时只保留 FLOP/TPS 并阻止 MFU publication。Ada 学生 BF16 forward/training FLOPs 包含 AOTAutograd backward，排除 transfer、I/O、queue wait、optimizer 与 checkpoint 时间。
- 20-microbatch profile 在两次不计量 warmup 后、任一优化生产启动前执行；同进程 CUDA component 同时记录 CUDA-event GPU 时间和 host wall 时间，CPU/durability component 只记录 wall。serial baseline 的 vLLM EngineCore 位于子进程，`teacher_forward_hidden` 只记录 host wall，并将 CUDA event/MFU 以 `EngineCore child-process boundary` 原因显式标为 unavailable；禁止使用父进程空 stream event。Task 3 runner-side instrumentation 后才允许发布 teacher CUDA event/MFU。覆盖教师 forward/hidden extraction、D2H、H2D、学生 forward/loss/backward/clip/step、tokenize/pack、queue wait、finite checks、metrics durability、checkpoint、evaluation。
- 运行时源码只能通过 versioned patch、预映像/后映像 hash、安装文件 inventory 和 `ling-runtime.json` receipt 安装；禁止直接改动 live environment。`reference/vllm/AGENTS.md` 的 uv、测试、贡献与人工审查要求适用于 vLLM fork 改动。
- FLA #1110 证明 `@dispatch` 与 `@torch.compiler.disable` 的包装顺序会让顶层 backend dispatch 丢失；#1111 修复 dispatch 但仍将调用排除在 compile graph 外；#1112 的 FlashKDA training backend 仍为 open、默认关闭、只接受受限 BF16 形状，并在不匹配时回落 Triton；其引用的 MoonshotAI/FlashKDA #28 不能替代本机正确性证据。生产训练图必须拒绝 FlashKDA 环境开关与任何回落，使用带 fake/autograd 注册的固定 ABI `torch.library.custom_op` 封装现有 Triton KDA forward/backward，并以实际 backend provenance、两组数值及 leading/middle/trailing zero-span CUDA gate 证明行为。`FLA_DISABLE_BACKEND_DISPATCH=1` 与 `FLA_DISABLE_TENSOR_CACHE=1` 必须在首次 FLA import 前设置并断言。
- vLLM 教师只允许 eager baseline、compile-only（CUDA Graph `NONE`）和显式 `PIECEWISE` progression；禁止 FULL CUDA Graph。所有单卡/双卡 GPU gate 使用指定物理 GPU、独占性与 NVML 可见性检查。

---

## File Structure

- `ling_observability.py` — 版本化 FLOP accounting、hardware peak receipt、CUDA/host profile 记录与不可发布诊断。
- `ling_static_student.py` — 固定 8K ABI 验证、fullgraph 可调用对象、Dynamo/AOT evidence 和 eager parity gate。
- `ling_target_fifo.py` — slot 状态机、pinned host buffers、事件、顺序重排、generation、统计与 crash-injection hooks。
- `benchmark_ling_teacher_prefill.py` — 8192-token 教师 eager/compile-only/PIECEWISE 独立进程 gate 与不可变 receipt。
- `tune_ling_blackwell_fp8.py` — RTX 5070 Ti 上八个线性 shape 与 `E=128,N=512` MoE shape 的 correctness-first 调优收据。
- `patches/torch-2.13-efficient-attention-backward-meta.patch` — xFormers CUTLASS AOT backward 所需 ATen meta signature 修补。
- `ling_static_kda.py` — 固定 ABI KDA forward/backward custom ops、fake/autograd 注册、启动期 backend/device resolution 与 source-digest gate。
- `ling_contract.py` 与 `configs/ling_router_distillation.json` — 静态模式、GPU identity/peak source、patch inventories、三卡 topology 与新 run identity 的 fail-closed 配置/receipt schema。
- `install_ling_runtime.py` — Torch patch 与 repository custom-op 的预飞、安装、hash/inventory 收集、receipt publication 与 runtime probe。
- `ling_teacher.py` — 教师 engine 模式、输出边界验证、direct target hand-off 与 eager baseline 接口。
- `ling_student.py`、`ling_loss.py`、`ling_targets.py`、`ling_phase1.py` — 固定 pack、无形状依赖 loss、无 checkpoint 热路径、fused optimizer、FIFO consumption 与现有 durability/checkpoint 协作。
- `tests/test_ling_observability.py`、`tests/test_ling_static_student.py`、`tests/test_ling_target_fifo.py`、`tests/test_ling_teacher_prefill.py` — 新 CPU contract suites。
- `tests/test_install_ling_runtime.py`、`tests/test_ling_student_model.py`、`tests/test_ling_loss.py`、`tests/test_ling_phase1.py`、`tests/test_ling_teacher.py`、`tests/test_ling_checkpoint.py`、`tests/test_ling_publication.py` — 扩展既有单元/事务覆盖。
- `tests/integration_ling_student_cuda.py`、`tests/integration_ling_teacher_cuda.py`、`tests/integration_ling_phase1_cuda.py`、`tests/integration_ling_three_gpu_cuda.py` — 指定 GPU gate；最后一个是新增的三卡恢复训练 gate。

### Task 1: 分设备 FLOP、peak receipt 与 profile 契约

**Files:**
- Create: `ling_observability.py`
- Create: `tests/test_ling_observability.py`
- Modify: `ling_contract.py`
- Modify: `configs/ling_router_distillation.json`

**Interfaces:**
- Produces: `HardwarePeak(device_uuid: str, gpu_name: str, precision: str, dense_peak_flop_s: int, source_url: str, source_sha256: str)`, `OperationFlops(name: str, flop_count: int, verified: bool)`, and `ComponentFlopReport(component: str, device_uuid: str, precision: str, physical_tokens: int, flops: int)`.
- Produces: `active_teacher_fp8_flops(*, physical_tokens: int, routed_expert_flops_per_token: int, shared_expert_flops_per_token: int, dense_linear_flops_per_token: int, routed_expert_count: int = 8) -> int` and `teacher_bf16_flops(*, physical_tokens: int, kda_flops_per_token: int, mla_flops_per_token: int, attention_flops_per_token: int) -> int`.
- Produces: `student_training_flops(*, forward_flops: int, aot_backward_flops: int) -> int`, `component_mfu(report: ComponentFlopReport, gpu_seconds: float, peak: HardwarePeak) -> float`, and `validate_hardware_peak(peak: HardwarePeak, expected_uuid: str, expected_precision: str) -> None`.

- [x] **Step 1: Write failing CPU MFU and denominator tests**

Create unit tests for the exact active-MoE formula, precision isolation, device-local MFU, and all forbidden publication inputs. Use a 10-token fixture where routed experts cost 100 FP8 FLOPs/token, shared expert 25, other FP8 linears 17, KDA 7 BF16 FLOPs/token, MLA 11, and attention 13. Expected FP8 FLOPs are `10 * ((8 * 100) + 25 + 17) == 8420`; expected BF16 FLOPs are `10 * (7 + 11 + 13) == 310`. Combining those reports must fail. Assert a 20,000-FLOP Ada component timed at 0.5 GPU seconds with a verified 100,000 FLOP/s BF16 peak yields `0.4`, while UUID mismatch, missing source hash, input/accumulate precision mismatch, missing dense value from a dense/sparse pair, AI-TOPS unit, unverified operation, eligible-token substitution, zero/NaN seconds, and cross-device aggregation all raise `RuntimeError`.

```python
def test_teacher_active_moe_flops_counts_only_eight_routed_and_shared() -> None:
    assert active_teacher_fp8_flops(
        physical_tokens=10, routed_expert_flops_per_token=100,
        shared_expert_flops_per_token=25, dense_linear_flops_per_token=17,
    ) == 8420

def test_mfu_rejects_unverified_peak_or_custom_kernel() -> None:
    with pytest.raises(RuntimeError, match="verified dense.*peak"):
        component_mfu(unverified_report, 0.5, incomplete_peak)
```

- [x] **Step 2: Run the focused tests and verify RED**

Run: `.venv/bin/python -m pytest tests/test_ling_observability.py -q`

Expected: FAIL during collection with `ModuleNotFoundError: No module named 'ling_observability'`.

- [x] **Step 3: Implement the fail-closed accounting contract**

Add immutable dataclasses and exact integer/nonempty checks. Make `active_teacher_fp8_flops` multiply routed-expert cost by exactly eight, add the shared expert and other FP8 linears once, and reject any routed count other than eight. Keep `teacher_bf16_flops` separate. Make `component_mfu` require one component UUID equal to the peak UUID, one matching input/accumulate precision, positive finite CUDA-event seconds, verified operations, and a dense non-sparsity FLOP/s peak. Persist separate RTX 5070 Ti FP8/BF16 entries and one RTX 6000 Ada BF16 entry from the exact NVIDIA architecture-whitepaper dense values, source URLs, and SHA-256 hashes; no function accepts a collection of devices.

```python
achieved_flop_s = report.flops / gpu_seconds
return achieved_flop_s / peak.dense_peak_flop_s
```

- [x] **Step 4: Run the focused tests and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_ling_observability.py tests/test_ling_contract.py -q`

Expected: PASS; every valid report has separate physical/eligible fields and all denominator violations are fatal.

- [x] **Step 5: Commit Task 1**

```bash
git add ling_observability.py ling_contract.py configs/ling_router_distillation.json tests/test_ling_observability.py tests/test_ling_contract.py
git commit -m "feat: add fail-closed Ling MFU accounting"
```

---

### Task 2: 两 warmup 后的 20-microbatch CUDA-event 与 wall profile

**Files:**
- Modify: `ling_observability.py`
- Modify: `tests/test_ling_observability.py`
- Modify: `ling_phase1.py`
- Modify: `tests/test_ling_phase1.py`
- Modify: `train_ling_student.py`
- Modify: `tests/test_train_ling_student.py`
- Modify: `ling_checkpoint.py`
- Modify: `tests/test_ling_checkpoint.py`
- Modify: `ling_teacher.py`
- Modify: `tests/test_ling_teacher.py`

**Interfaces:**
- Consumes: `ComponentFlopReport`, `HardwarePeak`, `component_mfu`.
- Produces: `ProfileSample(index: int, physical_tokens: int, eligible_tokens: int, host_wall_seconds: Mapping[str, float], cuda_seconds: Mapping[str, float])`, `ProfileReceipt(schema_version: int, profile_kind: str, warmups: int, samples: tuple[ProfileSample, ...], component_mfu: Mapping[str, float], unavailable_component_mfu: Mapping[str, str])`, and `TwentyMicrobatchProfiler.record(name: str, stream: torch.cuda.Stream | None, operation: Callable[[], T]) -> T`.
- Produces: `run_twenty_microbatch_profile(run_one: Callable[[int, TwentyMicrobatchProfiler], None], *, profile_kind: Literal["serial_baseline", "three_gpu_production"], warmups: int = 2, samples: int = 20) -> ProfileReceipt`.

- [x] **Step 1: Write failing profile-shape and receipt-isolation tests**

Test that exactly two warmups execute without receipt samples, exactly 20 measured microbatches have indices 0–19, every same-process CUDA component records both host wall and CUDA-event durations, physical/eligible counts remain distinct, and metrics/checkpoint/evaluation timings are retained even when their FLOPs are absent. The serial baseline uses only components that exist before Tasks 3–8; its remote `teacher_forward_hidden` records wall only and must carry the exact EngineCore child-process unavailable reason. `three_gpu_production` adds per-producer forward, D2H/H2D, queue and compiled AOT evidence in Task 9; both schemas require `loss_finite_check` every microbatch and allow the full `finite_checks`/clip/step trio only at one optimizer boundary. Assert that 19 or 21 samples, duplicate/missing component names, a CPU-only timer for a CUDA component, a fabricated parent-stream teacher event, or an attempted MFU publication lacking validated FLOPs/peak fails. Task 2 baseline MFU stays unavailable until a later task binds exact component FLOPs, runner-side CUDA-event evidence, device, precision and peak in one controlled publication path; a caller-supplied positive float is also rejected. An unavailable MFU remains explicit and may not be coerced to zero or estimated. Assert the profile JSONL/receipt is outside `training_metrics.jsonl` and the TensorBoard training run.

```python
def test_profile_requires_twenty_samples_after_two_warmups() -> None:
    with pytest.raises(RuntimeError, match="exactly 20"):
        ProfileReceipt(schema_version=1, profile_kind="serial_baseline", warmups=2, samples=tuple(samples[:19]), component_mfu={}, unavailable_component_mfu=reasons)
```

- [x] **Step 2: Run the focused tests and verify RED**

Run: `.venv/bin/python -m pytest tests/test_ling_observability.py -k 'profile or receipt' -q`

Expected: FAIL because `ProfileReceipt` and `run_twenty_microbatch_profile` do not exist.

- [x] **Step 3: Implement event-pair timing and immutable receipt publication**

For every same-process CUDA component create start/end `torch.cuda.Event(enable_timing=True)` on its owning stream, record both events around the operation, synchronize only the end event for elapsed-time extraction, and measure the enclosing host operation with `time.perf_counter_ns()`. For CPU/durability components record wall duration and emit no CUDA duration. In the current serial baseline, vLLM EngineCore runs in a child process; record `teacher_forward_hidden` host wall time, omit its CUDA duration, and require `unavailable_component_mfu["teacher_forward_hidden"]` to name the `EngineCore child-process boundary`. A parent-process CUDA event around the blocking RPC is rejected because it measures an empty parent stream. Task 3 adds runner-side teacher CUDA events. Add an optional `LingTeacher.collect` wall observer around the actual parent-process artifact load, validation, and cleanup boundary; default `None` retains production behavior. Record that nested boundary as `teacher_artifact_load`, and record `assemble_physical_targets` separately as `target_assembly` so the receipt never mislabels target assembly as artifact I/O.

Reuse the production `TokenWeightedAccumulator` through a default-`None` observer seam. `loss_finite_check` and `student_backward` occur on every microbatch. The full trainable-parameter `finite_checks`, `gradient_clip`, and `optimizer_step` trio occurs together only at a real token-accumulation boundary; no profile-only per-microbatch parameter scan is permitted. Apply the formal `TokenCosineScheduler` to cumulative eligible tokens immediately before the boundary step, and require exactly one complete optimizer boundary across the 20 measured samples for both schemas. Time `metrics_fsync` by invoking the real `_TrainingMetricPublisher.publish` path inside an ephemeral work directory, exercising metric validation, token/s projection, JSON encoding, safe append, file `fsync`, and directory `fsync`; close and remove its JSONL/TensorBoard outputs before publishing the independent profile receipt. `checkpoint` and `evaluation` remain explicit absent components when no such boundary occurs. Task 9 defines the additional three-GPU component set. Write one canonical, digest-bound profile receipt with the profile kind in its filename, exclusive temporary, file `fsync`, atomic replace, directory `fsync`, and post-write digest validation. Track the temporary file's creation-fd device/inode and require the linked destination to match; after validating bytes and digest through the read fd, require one final pathname `lstat` to match before returning success. Rollback removes only still-matching regular inodes, preserves replaced paths with a chained fatal error, and fsyncs the profile directory. Failure leaves no success receipt owned by this transaction.

- [x] **Step 4: Thread the profile gate before production optimization**

Add an explicit Phase 1 `--profile-20-microbatches` serial-baseline mode that runs after exactly two warmups and exits successfully only after its timing receipt validates. It uses a fresh isolated output and cannot advance or resume the production cursor. Keep the source config unchanged so runtime receipt and provenance remain bound to the canonical `paths.output_root`; only profile-mode `RunContext.run_dir` may point at the arbitrary fresh output, while production context validation stays strict. Capture the complete `LaunchInvocation` without publishing a training launch bundle. Validate it through the shared `validate_live_launch_invocation` authority before identity issuance and again during validation/publication: require current PID, process start ticks, full `/proc` cmdline digest, exact nonnegative argv tail offset, one `--config` value whose absolute path equals the captured source path, an executable resolving exactly to `/proc/self/exe`, and a safe regular single-link source config with unchanged digest and exact parsed Ling semantics. The standard publisher performs a second source digest and semantic read before either artifact write. It tracks the exact device/inode identity of each artifact it creates; any later write or final verification failure rolls those artifacts back in reverse order and fsyncs the directory, while refusing to delete a replaced or unsafe path. Bind the profile identity and envelope to that launch, the fresh canonical provenance/context digest, required environment snapshot, and physical CUDA identity obtained from public `torch.cuda.get_device_properties(logical).uuid`, safely rendered with `str()` for Torch `_CUuuid`, normalized only by adding a missing `GPU-` prefix, and checked by the strict canonical regex; bind device name and compute capability from the same property object. Serial admission requires exactly the active RTX 6000 Ada and exactly one visible GPU. The future three-GPU identity requires exact `teacher_0`, `teacher_1`, and `student` UUID roles and exactly three visible GPUs. A module-private authority and immutable issuance registry make the public capture factory the only valid identity issuer; its private issuance snapshot retains exact expected config, context digest, and required environment. Validation/publication re-run live source semantics and `build_provenance`, then re-read every fixed environment key and require exact equality with both the signed identity and issuance snapshot before creating any profile output directory. Publication rejects context mix-match, caller construction, forged `LaunchInvocation` records, copies/reseals, and mutation relative to the issuance snapshot. Re-capture and compare live launch plus provenance after measured execution, then pass the fresh final launch and provenance digest into the second device/environment capture. Missing launch, source/process/provenance drift, missing device properties, wrong/swapped UUID, additional visibility, environment drift, or forged name/compute capability is fatal. This baseline diagnoses the current pipeline before optimization. Task 9 later requires a separate `three_gpu_production` receipt matching current config/runtime/model/device identities before the optimized production run; a missing, stale, malformed, denominator-invalid, graph-evidence-invalid, or incomplete production receipt raises before an optimizer step.

- [x] **Step 5: Run CPU verification and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_ling_observability.py tests/test_ling_phase1.py -k 'profile or metric or receipt' -q`

Expected: PASS; profile timing remains separate from training metrics and publication is atomic.

- [x] **Step 6: Commit Task 2**

```bash
git add ling_observability.py ling_phase1.py tests/test_ling_observability.py tests/test_ling_phase1.py
git commit -m "feat: record Ling twenty-microbatch profile receipts"
```

---

### Task 3: RTX 5070 Ti 教师静态 compile 与 PIECEWISE CUDA Graph gate

**Files:**
- Create: `benchmark_ling_teacher_prefill.py`
- Create: `tests/test_ling_teacher_prefill.py`
- Modify: `ling_teacher.py`
- Modify: `tests/test_ling_teacher.py`
- Modify: `tests/integration_ling_teacher_cuda.py`

**Interfaces:**
- Produces: `TeacherExecutionMode(compilation: Literal["eager", "compile"], cudagraph: Literal["NONE", "PIECEWISE"])`, constants `EAGER_BASELINE = TeacherExecutionMode("eager", "NONE")`, `COMPILE_ONLY = TeacherExecutionMode("compile", "NONE")`, `PIECEWISE = TeacherExecutionMode("compile", "PIECEWISE")`, and `TeacherPrefillReceipt(device_uuid: str, mode: TeacherExecutionMode, samples_seconds: tuple[float, ...], target_digests: tuple[str, ...], peak_memory_bytes: int)`.
- Produces: `build_teacher_engine_kwargs(config: LingConfig, *, max_request_tokens: int | None = None, mode: TeacherExecutionMode = EAGER_BASELINE) -> dict[str, Any]` and `run_teacher_prefill_gate(config: LingConfig, mode: TeacherExecutionMode, device_index: int) -> TeacherPrefillReceipt`.

- [ ] **Step 1: Write failing teacher mode and immutable-workload tests**

Extend existing `tests/test_ling_teacher.py` to assert the current eager kwargs are accepted only for the explicit baseline. Add tests for four versioned sequences `(4096, 2048, 1024, 1024)`, one 8192 physical-token call, `max_tokens=1`, exactly 13 BF16 taps and 327155712 payload bytes. Assert compile-only resolves `enforce_eager=False` with CUDA graph `NONE`; PIECEWISE resolves `PIECEWISE`; FULL, requested/resolved mismatch, missing GPU UUID, missing CUDA synchronization evidence, target digest drift, nonfinite value, alias, or fewer than 1 GiB free all raise.

```python
def test_piecewise_teacher_rejects_full_or_eager_resolution() -> None:
    with pytest.raises(RuntimeError, match="PIECEWISE"):
        validate_teacher_mode(requested=PIECEWISE, resolved=FULL)
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `.venv/bin/python -m pytest tests/test_ling_teacher.py tests/test_ling_teacher_prefill.py -q`

Expected: FAIL because production-mode types, workload receipt, and resolved-mode validation are absent.

- [ ] **Step 3: Implement compile-only gate before PIECEWISE**

Keep the existing eager engine as an immutable parity/performance baseline. Move tap validation to the vLLM runner output boundary so real execution, dummy/capture execution, and replay output all run count/order/shape/BF16/finite/non-alias checks after materialization. `run_teacher_prefill_gate` must launch a fresh engine process on one specified 5070 Ti, validate exclusivity/NVML identity and receipt, execute two synchronized warmups then seven synchronized samples, calculate p50/p95 and physical target tokens/s, and write a digest-bound receipt. The compile-only candidate must prove exactly one static specialization, zero graph breaks/recompiles, CUDA Graph disabled, and bitwise equality for every token/tap before Task 3 permits PIECEWISE.

- [ ] **Step 4: Implement PIECEWISE eligibility and production selection**

Enable PIECEWISE only from a passing compile-only receipt. Require capture and replay evidence, no FULL/eager graph, exact mode resolution, at least 1 GiB free on the 16 GiB 5070 Ti, median target throughput at least 1.05 times compile-only, and p95 latency no more than 1.02 times compile-only. Persist eager, compile-only and PIECEWISE receipts as separate immutable files. If either compiled candidate fails, raise `RuntimeError` naming the device and mode; do not set production to eager.

- [ ] **Step 5: Run CPU verification and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_ling_teacher.py tests/test_ling_teacher_prefill.py -q`

Expected: PASS; all mode and output-contract violations fail before handing a target to Phase 1.

- [ ] **Step 6: Run GPU gate on one exact RTX 5070 Ti**

Run: `CUDA_VISIBLE_DEVICES=GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a .venv/bin/python -m pytest tests/integration_ling_teacher_cuda.py -q`

Expected: PASS only if eager, compile-only, and PIECEWISE use fresh engines; all 13 target digests are bitwise equal; compile evidence is one specialization/zero breaks/zero recompiles; PIECEWISE capture/replay evidence exists; and the memory/performance thresholds pass.

- [ ] **Step 7: Commit Task 3**

```bash
git add benchmark_ling_teacher_prefill.py ling_teacher.py tests/test_ling_teacher.py tests/test_ling_teacher_prefill.py tests/integration_ling_teacher_cuda.py
git commit -m "feat: gate static Ling teacher prefill on 5070 Ti"
```

---

### Task 4: Blackwell FP8 调优与可复现 runtime receipt

**Files:**
- Create: `tune_ling_blackwell_fp8.py`
- Create: `tests/test_ling_blackwell_fp8.py`
- Modify: `configs/ling_router_distillation.json`
- Modify: `ling_contract.py`
- Modify: `install_ling_runtime.py`
- Modify: `tests/test_install_ling_runtime.py`

**Interfaces:**
- Produces: `Fp8KernelCandidate(shape: tuple[int, ...], config: Mapping[str, int], correctness_digest: str, median_seconds: float)`, `BlackwellTuneReceipt(device_uuid: str, gpu_name: str, candidates: tuple[Fp8KernelCandidate, ...])`, and `select_nonregressing_fp8_configs(receipts: Sequence[BlackwellTuneReceipt]) -> Mapping[tuple[int, ...], Mapping[str, int]]`.
- Consumes: a passing Task 3 PIECEWISE receipt; the exact RTX 5070 Ti runtime identity; runtime patch/inventory receipt APIs in `ling_contract.py` and `install_ling_runtime.py`.

- [ ] **Step 1: Write failing shape, device and receipt tests**

Add unit tests that require the eight Ling block-FP8 linear shapes and the `E=128,N=512` block-FP8 MoE shape exactly once, reject an RTX 6000 Ada identity, reject a candidate whose correctness digest differs from the fallback/reference, and reject a faster configuration that regresses correctness. Extend installer tests so a Blackwell config file, vLLM fork commit, patch hashes and installed-file inventory are mandatory receipt fields.

```python
def test_blackwell_tuner_rejects_adA_config_and_incorrect_fast_candidate() -> None:
    with pytest.raises(RuntimeError, match="RTX 5070 Ti"):
        validate_blackwell_device("NVIDIA RTX 6000 Ada")
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `.venv/bin/python -m pytest tests/test_ling_blackwell_fp8.py tests/test_install_ling_runtime.py -k 'blackwell or receipt' -q`

Expected: FAIL because no tuner/receipt contract exists.

- [ ] **Step 3: Implement correctness-first tune publication**

For every required shape, execute each candidate against the fallback/reference before timing; retain only bitwise-equal candidates whose median does not exceed the fallback median. Serialize canonical selected configurations in the Ling vLLM fork, commit them there with the vLLM contribution rules, and update configuration with the exact fork commit plus SHA-256 pre/postimages. The installer must validate source commit, patch state, config digest and installed-file inventory before atomic `ling-runtime.json` replacement. Missing shape, missing config, unknown device, modified source or installation drift raises before production engine construction.

- [ ] **Step 4: Run CPU verification and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_ling_blackwell_fp8.py tests/test_install_ling_runtime.py -k 'blackwell or receipt or patch' -q`

Expected: PASS; receipt accepts exactly the pinned Blackwell tuning assets.

- [ ] **Step 5: Run 5070 Ti tuning gate**

Run: `CUDA_VISIBLE_DEVICES=GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a .venv/bin/python tune_ling_blackwell_fp8.py --config configs/ling_router_distillation.json --output runs/ling-router-distill/teacher-fp8-tune.json`

Expected: PASS only with correctness evidence for every candidate and one non-regressing chosen config per required shape; otherwise nonzero exit and no production receipt publication.

- [ ] **Step 6: Commit Task 4**

```bash
git add tune_ling_blackwell_fp8.py ling_contract.py install_ling_runtime.py configs/ling_router_distillation.json tests/test_ling_blackwell_fp8.py tests/test_install_ling_runtime.py
git commit -m "feat: receipt Blackwell FP8 teacher kernels"
```

---

### Task 5: xFormers/FLA 静态 attention runtime 修补与 CUDA probe

**Files:**
- Create: `patches/torch-2.13-efficient-attention-backward-meta.patch`
- Create: `ling_static_kda.py`
- Modify: `configs/ling_router_distillation.json`
- Modify: `install_ling_runtime.py`
- Modify: `ling_contract.py`
- Modify: `ling_student.py`
- Modify: `tests/test_install_ling_runtime.py`
- Modify: `tests/test_ling_student_model.py`
- Modify: `tests/integration_ling_student_cuda.py`

**Interfaces:**
- Produces: fixed-shape `torch.ops.ling.kda_fwd` and `torch.ops.ling.kda_bwd` nodes with fake/autograd registration in `ling_static_kda.py`, plus `validate_static_attention_runtime() -> None` in `ling_student.py`.
- Produces: runtime receipt fields `torch_attention_meta_patch`, `static_kda_source_digest`, `patched_file_hashes`, and `static_attention_backend` with exact pre/postimage hashes.

- [ ] **Step 1: Write runtime regressions that reproduce both current failures**

Add installer/runtime tests that execute the unpatched `aten._efficient_attention_backward` meta registration with the live operator's `out` positional argument and `window_size` keyword, asserting current AOTAutograd compilation fails. Add a second fixture calling FLA 0.5.1 KDA under `fullgraph=True`, asserting the `torch.compiler.disable`/dispatch path fails or produces no fixed backend provenance. Add an explicit `FLA_FLASH_KDA_TRAIN=1` fixture that fails production preflight because #1112 admits only a subset and routes all other cases to Triton. Require both dispatch and tensor-cache disable flags before import. Add CUDA tests for KDA and xFormers CUTLASS forward/backward on fixed-shape `cu_seqlens` that include leading, middle and trailing repeated boundaries; compare two nontrivial values and all gradients to eager, including an in-place metadata update that would expose stale identity-cache results.

```python
def test_unpatched_fla_kda_is_rejected_by_fullgraph() -> None:
    with pytest.raises(RuntimeError, match="compiler.disable|graph break"):
        torch.compile(unpatched_kda, fullgraph=True, dynamic=False)(*inputs)
```

- [ ] **Step 2: Run the reproduction suites and verify RED**

Run: `.venv/bin/python -m pytest tests/test_install_ling_runtime.py tests/test_ling_student_model.py -k 'efficient_attention or kda or static_attention' -q`

Expected: FAIL by reproducing the missing meta arguments and FLA disabled/dispatcher boundary; tests must never xfail or skip these failures.

- [ ] **Step 3: Implement the pinned runtime patch, custom-op, and receipt binding**

Patch Torch's Python meta registration to accept the live ATen schema including `out` and `window_size`. Implement `ling_static_kda.py` with opaque fixed-shape `ling::kda_fwd` and `ling::kda_bwd` custom ops, exact fake implementations, and registered autograd. Resolve and hash the raw Triton implementation and Ada tiling before compilation. The custom-op implementation may allocate value-dependent FLA temporary metadata internally; every tensor visible to the outer FX/AOT graph has a fixed shape. Keep FlashKDA outside this training callable. Configure xFormers to pass CUDA `cu_seqlens` directly to efficient attention with constant `max_seqlen=8192`, never creating a Python `BlockDiagonalCausalMask` in the graph.

- [ ] **Step 4: Make installer validation fail closed**

Extend `apply_verified_patch`, current-state validation and receipt generation to require the Torch patch preimage/postimage, exact installed-file hashes, the project custom-op source digest, and a static attention import/provenance probe. A partially applied patch, an extra touched runtime file, an unrecognized backend, a disabled wrapper, stale tensor-cache behavior, or receipt mismatch must abort before pip mutation/receipt publish.

- [ ] **Step 5: Run CPU verification and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_install_ling_runtime.py tests/test_ling_student_model.py -k 'efficient_attention or kda or static_attention or patch' -q`

Expected: PASS; patched source is pinned and every failure fixture remains fatal.

- [ ] **Step 6: Run fixed-metadata CUDA probe**

Run: `CUDA_VISIBLE_DEVICES=GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9 .venv/bin/python -m pytest tests/integration_ling_student_cuda.py -k 'packed_kda_mla_backward_and_isolation' -q`

Expected: PASS only if both FLA KDA and xFormers CUTLASS execute the verified fixed callable, output and input gradients match eager for both values, zero-span layouts are bitwise equal, and Dynamo reports one specialization with zero graph breaks/recompiles.

- [ ] **Step 7: Commit Task 5**

```bash
git add patches/torch-2.13-efficient-attention-backward-meta.patch ling_static_kda.py configs/ling_router_distillation.json install_ling_runtime.py ling_contract.py ling_student.py tests/test_install_ling_runtime.py tests/test_ling_student_model.py tests/integration_ling_student_cuda.py
git commit -m "fix: make Ling attention runtime statically compilable"
```

---

### Task 6: 固定学生 ABI、无形状依赖损失与 fullgraph AOTAutograd

**Files:**
- Create: `ling_static_student.py`
- Create: `tests/test_ling_static_student.py`
- Modify: `ling_targets.py`
- Modify: `ling_loss.py`
- Modify: `ling_student.py`
- Modify: `ling_phase1.py`
- Modify: `tests/test_ling_loss.py`
- Modify: `tests/test_ling_student_model.py`
- Modify: `tests/test_ling_phase1.py`
- Modify: `tests/integration_ling_student_cuda.py`

**Interfaces:**
- Produces: `StaticMicrobatch(input_ids: Tensor, positions: Tensor, cu_seqlens: Tensor, valid_mask: Tensor, eligible_mask: Tensor, teacher_targets: Tensor, microbatch_loss_scale: Tensor)`, `pack_static_microbatch(records: Sequence[BF16TrajectoryRecord]) -> StaticMicrobatch`, and `compile_static_student(student: LingStudent) -> Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], tuple[Tensor, tuple[Tensor, ...], Tensor]]`.
- Produces: `validate_static_compile_evidence(evidence: Mapping[str, object]) -> None` and `run_static_student_parity_gate(...) -> None`.

- [ ] **Step 1: Write failing fixed-pack and fixed-mask tests**

Extend packing tests to prove 256 real spans close an 8K pack, later positions become padding, no trajectory is truncated/skipped, and remaining `cu_seqlens[real_spans+1:]` repeat the final boundary. Test leading/middle/trailing zero spans and all fixed tensor dtypes/shapes. Extend loss tests to assert an empty eligible mask is rejected before graph entry, four 2048-token chunks are retained, masked elementwise reductions match the old eager result, and source scanning of the compiled callable rejects `.cpu()`, `.tolist()`, `.item()`, environment reads, dynamic imports, reflection and Python state mutation.

```python
def test_static_pack_pads_zero_length_spans_without_dropping_a_trajectory() -> None:
    batch = pack_static_microbatch(records_for_3_spans)
    assert batch.cu_seqlens.shape == (257,)
    assert torch.equal(batch.cu_seqlens[4:], torch.full((253,), batch.cu_seqlens[3]))
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `.venv/bin/python -m pytest tests/test_ling_loss.py tests/test_ling_student_model.py tests/test_ling_static_student.py -k 'static or chunk or checkpoint' -q`

Expected: FAIL because fixed ABI packer/compiler, elementwise static reduction and compile evidence checks do not exist; current loss uses shape-dependent boolean indexing and blocks are checkpointed.

- [ ] **Step 3: Implement pack and graph ABI outside/inside boundaries**

Build CPU lengths/counts and padded metadata before H2D, then validate `StaticMicrobatch` once at the boundary. Refactor `alignment_loss` to use fixed-shape multiplication by `valid_mask & eligible_mask`, FP32 sums, exact tensor denominators and no Python branch inside the compiled callable. Keep queue identifiers, slot state, digest, producer identity, generation, CUDA events, scalar counts, metrics and control flow out of the seven-argument compiled signature. Convert the contiguous 13 target tensors into `[13,8192,1536]` BF16 only after target contract verification.

- [ ] **Step 4: Implement fullgraph callable and parity gate**

Compile model/loss/AOT backward with the required flags. Have `validate_static_compile_evidence` require exactly one Dynamo training specialization, zero graph breaks, zero recompiles, fixed AOT forward/backward program identifiers, and no eager execution. Gate eager versus compiled for all 13 outputs, total/components losses, every gradient, gradient norm and one optimizer step under declared tolerances; compilation/unsupported-kernel/evidence failure raises before production.

- [ ] **Step 5: Run CPU verification and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_ling_loss.py tests/test_ling_student_model.py tests/test_ling_static_student.py tests/test_ling_phase1.py -k 'static or loss or packed' -q`

Expected: PASS; fixed 8K ABI checks and fatal empty/invalid metadata behavior are covered.

- [ ] **Step 6: Run Ada CUDA parity gate**

Run: `CUDA_VISIBLE_DEVICES=GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9 .venv/bin/python -m pytest tests/integration_ling_student_cuda.py -q`

Expected: PASS only if varied span layouts, masks, loss scales and all 16 target-slot addresses preserve parity and still show one specialization, zero breaks/recompiles and fixed AOT programs.

- [ ] **Step 7: Commit Task 6**

```bash
git add ling_static_student.py ling_targets.py ling_loss.py ling_student.py ling_phase1.py tests/test_ling_static_student.py tests/test_ling_loss.py tests/test_ling_student_model.py tests/test_ling_phase1.py tests/integration_ling_student_cuda.py
git commit -m "feat: compile Ling student fixed training graph"
```

---

### Task 7: 学生热路径、fused optimizer 与无 activation checkpoint 内存 gate

**Files:**
- Modify: `ling_student.py`
- Modify: `ling_phase1.py`
- Modify: `tests/test_ling_student_model.py`
- Modify: `tests/test_ling_phase1.py`
- Modify: `tests/integration_ling_student_cuda.py`

**Interfaces:**
- Produces: `FusedPhase1Optimizer` with `step() -> None`, `zero_grad(set_to_none: bool = True) -> None`, `state_dict() -> dict[str, object]`, and `load_state_dict(state_dict: Mapping[str, object]) -> None`.
- Produces: `validate_full_finite_state(optimizer: FusedPhase1Optimizer, parameters: Sequence[Tensor]) -> None` and `validate_ada_memory_margin(device: torch.device, required_unallocated_bytes: int = 4 * 1024**3) -> None`.

- [ ] **Step 1: Write failing hot-path and memory contract tests**

Replace the existing test that expects every block to call non-reentrant activation checkpoint with tests requiring no block call to `torch.utils.checkpoint.checkpoint` in production. Add tests that `_build_optimizer` requests CUDA fused AdamW while preserving exact groups/hyperparameters and BF16 moment contract; unsupported fused state must raise. Test gradient clipping uses foreach/fused with `error_if_nonfinite=True`, complete parameter/moment scans execute only at each 2M-token metric boundary and directly before durable checkpoint, and a nonfinite scan blocks optimizer/checkpoint transaction.

```python
def test_production_student_never_recomputes_activation_checkpoint(monkeypatch) -> None:
    monkeypatch.setattr(activation_checkpoint, "checkpoint", pytest.fail)
    student(input_ids, packed_attention, training=True)
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `.venv/bin/python -m pytest tests/test_ling_student_model.py tests/test_ling_phase1.py -k 'checkpoint or fused or finite or optimizer' -q`

Expected: FAIL because the current twelve blocks checkpoint and `_CompositeAdamW` explicitly requests `fused=False`.

- [ ] **Step 3: Implement the audited hot path**

Delete production activation checkpoint invocation from all twelve blocks. Replace the composite eager optimizer path with a CUDA fused AdamW implementation that preserves existing parameter partition/hyperparameters and validates fused state creation; no CPU/foreach/eager optimizer fallback is permitted. Use `torch.nn.utils.clip_grad_norm_` in fused/foreach mode with `error_if_nonfinite=True` once per optimizer step. Keep complete finite scans at 2M eligible-token metric boundaries and immediately before each durable checkpoint; scan failure must prevent both state mutation and publication then raise. Buffer JSONL metrics between those boundaries, and only then flush file plus directory; retain checkpoint/eval/TensorBoard ordering.

- [ ] **Step 4: Add numerical run identity and resume fence**

Version the optimized run identity in config/provenance. `load_checkpoint_strict` must reject a checkpoint whose identity is the former eager path before model/optimizer allocation. Add eager-reference parity for a complete optimizer window before allowing the optimized identity to write its first durable checkpoint.

- [ ] **Step 5: Run CPU verification and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_ling_student_model.py tests/test_ling_phase1.py tests/test_ling_checkpoint.py tests/test_ling_publication.py -k 'checkpoint or fused or finite or optimizer or identity' -q`

Expected: PASS; unsupported fused execution, nonfinite values and eager resume each stop the transaction.

- [ ] **Step 6: Run Ada memory/performance gate**

Run: `CUDA_VISIBLE_DEVICES=GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9 .venv/bin/python -m pytest tests/integration_ling_student_cuda.py -k 'static or memory or optimizer' -q`

Expected: PASS only after steady-state warmup with 16 target slots allocated, zero activation recomputation, fused optimizer evidence, eager-window parity, and at least 4294967296 unallocated Ada bytes; OOM or a smaller margin exits nonzero.

- [ ] **Step 7: Commit Task 7**

```bash
git add ling_student.py ling_phase1.py tests/test_ling_student_model.py tests/test_ling_phase1.py tests/integration_ling_student_cuda.py
git commit -m "perf: remove Ling student checkpoint hot path"
```

---

### Task 8: pinned-host 双缓冲、16-slot FIFO 与严格顺序

**Files:**
- Create: `ling_target_fifo.py`
- Create: `tests/test_ling_target_fifo.py`
- Modify: `ling_teacher.py`
- Modify: `ling_phase1.py`
- Modify: `ling_targets.py`
- Modify: `tests/test_ling_teacher.py`
- Modify: `tests/test_ling_phase1.py`
- Modify: `tests/test_ling_targets.py`

**Interfaces:**
- Produces: `SlotState = Literal["FREE", "FILLING", "READY", "CONSUMING"]`, `TargetSlot(index: int, state: SlotState, generation: int, batch_id: int | None, producer_id: int | None, digest: str | None)`, and `PinnedStagingPair(producer_id: int)`.
- Produces: `TargetFifo(capacity: int = 16)`, `reserve(batch_id: int, producer_id: int, generation: int) -> TargetSlot`, `publish(slot: TargetSlot, metadata: TargetMetadata) -> None`, `consume_next(expected_batch_id: int, generation: int) -> TargetSlot`, `release(slot: TargetSlot) -> None`, and `abort(error: BaseException) -> NoReturn`.
- Produces: `TargetMetadata(batch_id: int, generation: int, token_digest: str, tap_shapes: tuple[tuple[int, int], ...], physical_tokens: int, eligible_tokens: int, h2d_event: torch.cuda.Event)`.

- [ ] **Step 1: Write failing state-machine, backpressure and transfer tests**

Test every permitted transition `FREE -> FILLING -> READY -> CONSUMING -> FREE`; reject every other transition, duplicate/missing ID, stale generation/ownership, digest/tap mismatch, unreadied H2D event, overwrite and release out of order. Require 16 preallocated `[13,8192,1536]` BF16 Ada slots and exactly two page-locked host buffers plus independent D2H/H2D streams per producer. Test producer block at capacity without advancing dataset cursor or allocating overflow, ready-map reorder into monotonic consumer IDs, and consumption that waits only for the slot H2D event. Assert `/dev/shm`, safetensors artifact writes, pageable `.to()` and peer/RDMA paths cause failure.

```python
def test_fifo_rejects_stale_generation_before_slot_publication() -> None:
    slot = fifo.reserve(batch_id=3, producer_id=0, generation=4)
    with pytest.raises(RuntimeError, match="stale.*generation"):
        fifo.publish(slot, metadata_for(batch_id=3, generation=3))
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `.venv/bin/python -m pytest tests/test_ling_target_fifo.py tests/test_ling_teacher.py tests/test_ling_phase1.py -k 'fifo or transfer or storage' -q`

Expected: FAIL during collection because FIFO types do not exist; existing teacher tests expose the `/dev/shm` hidden-state artifact path.

- [ ] **Step 3: Implement bounded device/host storage and hand-off**

Preallocate all 16 target slots on GPU 2 at startup and bind addresses for the static student test. Each producer owns two `pin_memory=True` host staging payloads and independent transfer streams. Producer forward writes targets into its local GPU output, records D2H event into its staging buffer, then records H2D into its reserved target slot. Student-side validation checks complete 13-tap metadata/digest and only then transitions READY. Delete the `/dev/shm` connector protocol and any safetensors/file-backed per-batch transport from Phase 1; no per-batch allocation is allowed. Record producer forward/transfer rate, aggregate two-producer transfer rate, queue depth, reorder depth, producer backpressure and student empty-queue wait through the Task 2 profiler/metric projection.

- [ ] **Step 4: Implement cancellation and checkpoint boundary semantics**

Supervise both producers and all transfer workers. The first producer/CUDA/validation/order/timeout/IPC exception must record producer, batch ID, slot and generation, cancel outstanding work, prevent subsequent optimizer steps, retain the last durable checkpoint and raise. Mark queued targets ephemeral: only `consume_next` advances corpus cursor, eligible count, optimizer, checkpoint and publication state. On restart discard all unconsumed slots, increment generation, deterministically regenerate from the durable cursor and require matching batch ID/digest/lengths/targets; no queue serialization or serial fallback.

- [ ] **Step 5: Run CPU verification and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_ling_target_fifo.py tests/test_ling_teacher.py tests/test_ling_targets.py tests/test_ling_phase1.py -k 'fifo or transfer or resume or storage' -q`

Expected: PASS; capacity remains exactly sixteen, ordering is strict, and all artifact/direct-transfer violations are fatal.

- [ ] **Step 6: Commit Task 8**

```bash
git add ling_target_fifo.py ling_teacher.py ling_phase1.py ling_targets.py tests/test_ling_target_fifo.py tests/test_ling_teacher.py tests/test_ling_targets.py tests/test_ling_phase1.py
git commit -m "feat: pipeline Ling targets through fixed GPU FIFO"
```

---

### Task 9: 三卡端到端 profile、crash-resume 与 production launch gate

**Files:**
- Create: `tests/integration_ling_three_gpu_cuda.py`
- Modify: `ling_phase1.py`
- Modify: `ling_checkpoint.py`
- Modify: `train_ling_student.py`
- Modify: `tests/test_ling_phase1.py`
- Modify: `tests/test_ling_checkpoint.py`
- Modify: `tests/test_ling_publication.py`

**Interfaces:**
- Consumes: Task 1–8 receipts and `TargetFifo`.
- Produces: `ThreeGpuLaunchReceipt(profile: ProfileReceipt, teacher_receipts: tuple[TeacherPrefillReceipt, TeacherPrefillReceipt], fifo_generation: int, resumed_cursor: TrainingCursor)` and `validate_production_launch(receipt: ThreeGpuLaunchReceipt, config: LingConfig) -> None`.

- [ ] **Step 1: Write failing crash-injection and launch-admission tests**

Inject fatal exceptions at FIFO fill, D2H/H2D completion, optimizer step, metrics `fsync`, checkpoint publication and evaluation. Assert each failure leaves only the previous durable cursor, no successful post-failure optimizer step, and a resume regenerates every unconsumed item in increasing IDs with identical digests/targets. Test `validate_production_launch` rejects absent 20-sample receipt, wrong runtime/config/device identity, teacher eager mode, no transfer overlap, less than 1.2× measured student consumption when capacity permits, any graph break/recompile, missing fused/no-checkpoint evidence, MFU denominator failure, missing queue metrics, or an invalid memory margin.

```python
def test_resume_discards_prefetch_and_replays_from_durable_cursor(tmp_path) -> None:
    first = run_until_injected_failure("h2d_complete", tmp_path)
    resumed = resume_phase1(first.checkpoint)
    assert resumed.consumed_batch_ids == first.durable_batch_ids + first.regenerated_ids
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `.venv/bin/python -m pytest tests/test_ling_phase1.py tests/test_ling_checkpoint.py tests/test_ling_publication.py -k 'fifo or crash or production_launch or resume' -q`

Expected: FAIL because three-GPU receipt admission and FIFO crash-injection hooks do not exist.

- [ ] **Step 3: Implement strict production admission and recovery**

Have `train_ling_student.py` validate exact current runtime receipt, both 5070 Ti teacher receipts, Ada static student receipt, Task 2 profile receipt and fixed FIFO allocation before dispatch. The admission path must reject stale/different GPU UUIDs, altered model/tokenizer/config digests, incomplete component timings, invalid FLOP accounting, non-overlapped transfer evidence, unauthorized backend/mode, and weaker replacement receipts. Wire FIFO generation/cursor hand-off to `CheckpointState` without serializing slots; reuse existing atomic save and publication ordering for consumed work only.

- [ ] **Step 4: Run CPU recovery verification and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_ling_phase1.py tests/test_ling_checkpoint.py tests/test_ling_publication.py -k 'fifo or crash or production_launch or resume' -q`

Expected: PASS; each injected boundary produces a diagnosable fatal error and deterministic recovery.

- [ ] **Step 5: Run the full three-GPU gate in topology order**

Run: `CUDA_VISIBLE_DEVICES=GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a,GPU-08efc851-3af7-db20-e287-24763d6d2e34,GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9 .venv/bin/python -m pytest tests/integration_ling_teacher_cuda.py tests/integration_ling_student_cuda.py tests/integration_ling_three_gpu_cuda.py -q`

Expected: PASS only when two independent 5070 Ti teachers and the Ada student each provide one static specialization with zero graph breaks/recompiles; the 20-microbatch receipt contains all timing components and separate physical/eligible tokens; per-device component MFUs use verified dense peaks; the two-producer 312 MiB payload has sustained supply at least 1.2× student consumption when teachers permit it; FIFO stays at 16 slots; optimizer is fused; activation recomputation is zero; Ada free margin is at least 4 GiB; and injected crash/resume preserves the exact serial order/loss inputs.

- [ ] **Step 6: Run repository and runtime transport audits**

Run: `rg -n '/dev/shm|safetensors|shared_storage_path|enable_cross_layers_blocks|enforce_eager=True|fused=False|activation_checkpoint\.checkpoint' ling_teacher.py ling_phase1.py ling_target_fifo.py ling_student.py ling_static_student.py configs tests`

Expected: PASS only if results are explicit eager-baseline/test fixtures or fatal-rejection assertions; any Phase 1 production transport, dynamic graph, eager production, nonfused optimizer, or activation-checkpoint call fails the gate.

- [ ] **Step 7: Commit Task 9**

```bash
git add ling_phase1.py ling_checkpoint.py train_ling_student.py tests/integration_ling_three_gpu_cuda.py tests/test_ling_phase1.py tests/test_ling_checkpoint.py tests/test_ling_publication.py
git commit -m "feat: gate recoverable Ling three-GPU training"
```

---

### Task 10: 完整回归、receipt 复核与部署判定

**Files:**
- Modify: `docs/superpowers/specs/2026-08-15-ling-static-training-performance-design.md` only if a completed gate proves a factual correction.
- Modify: `docs/superpowers/specs/2026-08-15-ling-multigpu-target-fifo-design.md` only if a completed gate proves a factual correction.
- Modify: `docs/superpowers/specs/2026-08-15-ling-teacher-blackwell-forward-design.md` only if a completed gate proves a factual correction.

**Interfaces:**
- Consumes: all committed APIs and receipts from Tasks 1–9.
- Produces: one validated production-launch decision; no code path changes in this task.

- [ ] **Step 1: Run complete CPU suite**

Run: `.venv/bin/python -m pytest -q`

Expected: PASS with zero failures, xfails, or skipped tests covering the new fail-closed contracts.

- [ ] **Step 2: Validate reproducible runtime installation**

Run: `.venv/bin/python install_ling_runtime.py --venv .venv --source cache/vllm-ling-v3 --rebuild-xformers`

Expected: PASS only when both static-attention patches, exact vLLM/FLA/xFormers sources, Blackwell config, installed-file inventories and hardware peak data produce a digest-valid `ling-runtime.json`; any drift exits nonzero without a new receipt.

- [ ] **Step 3: Re-run all hardware gates from fresh processes**

Run: `CUDA_VISIBLE_DEVICES=GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a,GPU-08efc851-3af7-db20-e287-24763d6d2e34,GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9 .venv/bin/python -m pytest tests/integration_ling_teacher_cuda.py tests/integration_ling_student_cuda.py tests/integration_ling_phase1_cuda.py tests/integration_ling_three_gpu_cuda.py -q`

Expected: PASS with fresh process receipts and every Task 9 acceptance assertion; no command may promote eager/serial/dynamic execution after a failure.

- [ ] **Step 4: Review receipt and launch output before deployment**

Require exact current config/model/tokenizer/runtime/GPU UUID digests; one static graph per compute role; zero graph breaks/recompiles; fixed AOT programs; independent FP8/BF16 MFUs; separate token counts; all 20 samples; exact 16 slots; 1 GiB teacher and 4 GiB student margins; and a successful crash/resume receipt. A missing field or failed threshold blocks launch.

- [ ] **Step 5: Commit only factual specification corrections**

If every gate confirms the existing three specifications, make no empty commit. If a gate demonstrates a factual discrepancy, update only the affected specification with the measured fact and commit it separately.

```bash
git add docs/superpowers/specs
git commit -m "docs: record verified Ling performance constraints"
```

## Plan Self-Review

- Spec coverage: Tasks 1–2 cover heterogeneous MFU, active MoE FLOPs, verified denominators, physical/eligible tokens, separate receipt, and the two-warmup 20-microbatch CUDA-event/wall profile. Tasks 3–4 cover the 5070 Ti static teacher progression, 8K workload, PIECEWISE constraints, Blackwell FP8 correctness-first tuning and runtime provenance. Task 5 covers xFormers meta repair, fixed FLA KDA callable, issue-derived dispatch restriction and `cu_seqlens` CUDA probes. Tasks 6–7 cover the fixed student ABI, static loss/AOT backward, fullgraph evidence, fused hot path and activation-checkpoint memory gate. Task 8 covers pinned host buffering, 16-slot FIFO, no file/RDMA transport, ownership/order/backpressure. Tasks 9–10 cover three-card profile, crash/resume, admission, complete regression and deployment decision.
- Placeholder scan: every implementation task names its files, interfaces, RED command, GREEN command and atomic commit; no step defers a decision or omits a validation path.
- Type consistency: `ComponentFlopReport`/`HardwarePeak` feed `ProfileReceipt`; `TeacherPrefillReceipt`, `StaticMicrobatch` and `TargetFifo` are consumed by `ThreeGpuLaunchReceipt`; `TrainingCursor` remains the existing checkpoint cursor type. Slot API names are introduced once in Task 8 and reused unchanged in Task 9.
