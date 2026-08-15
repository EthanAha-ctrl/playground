# Ling Router Distillation Rewrite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and launch a strict Ling-3.0-tiny FP8 teacher → 12-block trainable student distillation pipeline whose supervised attachment points can later accept the teacher’s frozen router/MoE.

**Architecture:** The student retains Ling KDA/MLA attention, parameterized norms, and shared FFNs while omitting all routers and routed experts. Phase 1 performs two online short-corpus epochs, Phase 2 materializes complete long trajectories plus immutable eval oracles in native BF16 Parquet, and Phase 3 trains teacher-free from those artifacts. Every runtime, tensor, cursor, and publication boundary is validated and errors terminate the run.

**Tech Stack:** Python 3.10.16, PyTorch 2.13.0+cu130, pinned rootless CUDA toolkit 13.3.73, rootless GCC/G++ 15.3.1, Triton 3.7.1, fla-core 0.5.1, source-built xFormers 0.0.35, vLLM ba1cdcfcf05f581d1f58cc911644fed62317c8c6, FlashInfer 0.6.16.post4, safetensors 0.8.0, PyArrow 24.0.0, TensorBoard 2.20.0, pytest.

## Global Constraints

- Canonical design: docs/superpowers/specs/2026-08-13-ling-router-distillation-rewrite-design.md.
- Teacher path is exactly /mnt/s8t/lm_studio/models/Ling-3.0-tiny-fp8 and revision is exactly 94219734724fb6be94c2d5574333b499cf8cb632.
- Teacher weights are FP8 E4M3 with E8M0 inverse scales on 128×128 blocks; compute and target activations are BF16.
- Student has hidden width 1536, vocabulary 157184, 12 blocks, and attention pattern [KDA,KDA,KDA,MLA]×3.
- Router targets are the parameterized post-attention RMSNorm outputs of T2,T4,…,T24. The final target is the fused T24 complete-block residual before model-wide final RMSNorm.
- Student has trainable attention, input/post-attention norms, and shared FFNs. It contains no router, routed expert, expert bias, top-k decision, or routing loss.
- Frozen embedding and frozen LM head use independent storage. Frozen final RMSNorm is copied from the teacher.
- KDA training sets FLA_FLASH_KDA=0 and must use a kernel with a verified backward. MLA must use a source-built xFormers CUTLASS kernel with backward; eager and mismatched-binary fallbacks are fatal.
- Phase 1 is two full JSONL epochs using 8,192-token static packing. Phase 2 threshold is ceil(actual_phase1_tokens/6) and the final trajectory completes. Phase 3 consumes every published complete trajectory.
- Phase 1 online targets and Phase 2 Parquet targets are native BF16. Target FP8 values/scales and target quantize/dequantize code are forbidden.
- Global eligible-token milestones are anchored at zero every 10,000,000 tokens and publish checkpoint → eval → TensorBoard → fsynced JSONL.
- Phase 3 constructs no teacher. Its eval uses the immutable fixed-prompt oracle published by Phase 2.
- Unsupported hardware, runtime drift, missing kernels, stale temporaries, digest drift, non-finite values, collection errors, skips, xfails, retries, or fallback paths terminate loudly.

## File Map

- configs/ling_router_distillation.json: one resolved production contract and tunable resource limits.
- ling_contract.py: typed configuration, exact constants, provenance hashing, and runtime preflight.
- install_ling_runtime.py: destructive in-place dependency/runtime installation requested by the user, source-build checks, and vLLM patch application.
- install_ling_cuda_toolkit.py: exact NVIDIA Fedora 44 key/RPM verification, safe rootless extraction, real nvcc smoke, and atomic CUDA 13.3.73 publication.
- patches/vllm_bailing_moe_v3_taps.patch: reproducible 13-slot Ling extraction patch against the pinned vLLM source.
- ling_student.py: FP8 checkpoint reader, dequantizer, KDA/MLA/shared-FFN student, initialization, and frozen vocabulary/final norm.
- ling_loss.py: masked 13-way FP32 MSE/cosine alignment and metrics.
- ling_data.py: official rendering, deterministic corpus estimate, 8K packing, two-epoch cursor, and the atomic deferred-long manifest.
- ling_teacher.py: patched vLLM engine, fail-closed hidden-state connector client, and logical-request target collection.
- ling_targets.py: target dataclasses, physical-pack assembly, BF16 Parquet, manifests, ordered writer, verification, and prefetch.
- ling_checkpoint.py: token scheduler, optimizer accumulator, atomic checkpoint, metrics reconciliation, and publication coordinator.
- evaluate_ling_student.py: fixed-prompt prefill evaluation against live or materialized teacher oracle.
- run_ling_student_oob.py: strict autoregressive OOB generation from a selected checkpoint.
- ling_phase1.py, ling_phase2.py, ling_phase3.py: one stage per file.
- train_ling_student.py: strict preflight/controller/stage dispatch.
- smoke_vllm_ling_teacher_taps.py: real FP8 teacher extraction gate.
- tests/test_ling_*.py and tests/integration_ling_*.py: unit, artifact, recovery, CUDA, and end-to-end gates.

---

### Task 1: Exact Contract, Runtime Installer, and Production Config

**Files:**
- Create: ling_contract.py
- Create: install_ling_host_compiler.py
- Create: install_ling_runtime.py
- Create: configs/ling_router_distillation.json
- Modify: pyproject.toml
- Test: tests/test_ling_contract.py
- Test: tests/test_install_ling_host_compiler.py
- Test: tests/test_install_ling_runtime.py

**Interfaces:**
- Produces: load_config(path: Path) -> LingConfig
- Produces: Provenance(payload: Mapping[str, object], digest: str)
- Produces: TrainingCursor(phase: str, epoch_index: int, physical_row: int, target_shard_index: int, global_eligible_tokens: int, phase_eligible_tokens: int, optimizer_steps: int)
- Produces: RunContext(config: LingConfig, run_dir: Path, provenance: Provenance)
- Produces: build_provenance(config: LingConfig) -> Provenance
- Produces: build_host_toolchain_inventory(root: Path) -> HostToolchainInventory
- Produces: bootstrap_host_compiler(config: LingConfig) -> HostCompilerSnapshot
- Produces: validate_host_compiler(config: LingConfig) -> HostCompilerSnapshot
- Produces: bootstrap_cuda_toolkit(config: LingConfig) -> CudaToolkitSnapshot
- Produces: validate_cuda_toolkit(config: LingConfig) -> CudaToolkitSnapshot
- Produces: validate_runtime(config: LingConfig, *, require_cuda: bool) -> RuntimeReport
- Produces: install_runtime(venv: Path, source: Path, *, rebuild_xformers: bool) -> None

- [ ] **Step 1: Write contract tests that reject every drift**

    from pathlib import Path
    import pytest
    from ling_contract import load_config, validate_runtime

    def test_loader_rejects_wrong_depth_mapping(tmp_path):
        payload = json.loads(Path("configs/ling_router_distillation.json").read_text())
        payload["student"]["attention_sources"][0] = 1
        changed = tmp_path / "changed.json"
        changed.write_text(json.dumps(payload))
        with pytest.raises(RuntimeError, match="attention source mapping"):
            load_config(changed)

    def test_runtime_drift_is_fatal(monkeypatch):
        cfg = load_config(Path("configs/ling_router_distillation.json"))
        monkeypatch.setattr("torch.__version__", "wrong")
        with pytest.raises(RuntimeError, match="torch version"):
            validate_runtime(cfg, require_cuda=False)

- [ ] **Step 2: Run tests and confirm the new module is absent**

    Run: .venv/bin/python -m pytest tests/test_ling_contract.py -q
    Expected: FAIL during collection with ModuleNotFoundError: ling_contract

- [ ] **Step 3: Implement immutable dataclasses and exact JSON validation**

    @dataclass(frozen=True)
    class TeacherContract:
        path: Path
        revision: str
        tap_layers: Sequence[int]
        final_sentinel: int
        hidden_size: int
        vocab_size: int

    @dataclass(frozen=True)
    class LingConfig:
        teacher: TeacherContract
        student: StudentContract
        tokenizer: TokenizerContract
        optimizer: OptimizerContract
        schedule: ScheduleContract
        paths: PathContract

    def _require_exact(actual: object, expected: object, label: str) -> None:
        if actual != expected:
            raise RuntimeError(f"{label} drift: expected {expected!r}, got {actual!r}")

    def load_config(path: Path) -> LingConfig:
        payload = json.loads(path.read_text())
        reject_unknown_keys(payload, ROOT_KEYS, "root")
        cfg = parse_all_sections(payload)
        validate_canonical_values(cfg)
        return cfg

The config carries: two epochs; 8,192 short tokens; 131,072 max context; 131,072 valid positions per optimizer step; AdamW peak LR 3e-4, betas 0.9/0.95, eps 1e-8, weight decay 0.01, BF16 moments, grad clip 1.0; warmup 0.02; final LR fraction 0.1; 10M checkpoint interval; 4,096 deterministic byte-stratified sample points; Phase 2 ratio 6; and fixed fresh output /mnt/s8t/scratch-up-llm/playground/runs/ling-router-distill.

- [ ] **Step 4: Implement a destructive in-place installer with hash checks**

    FLA_WHEEL = "fla_core-0.5.1-py3-none-any.whl"
    FLA_SHA256 = "02150d34aa1e37f6b8ed9b2feec5d29af93680573e5077ed981238179c11fb06"
    REQUIRED = {
        "torch": "2.13.0+cu130",
        "transformers": "5.15.0",
        "triton": "3.7.1",
        "fla-core": "0.5.1",
        "xformers": "0.0.35",
        "safetensors": "0.8.0",
    }

The host compiler bootstrap downloads the two exact Fedora `gcc15-15.3.1-1.fc44` RPMs from pinned Koji HTTPS URLs, checks their SHA256 hashes and full Fedora signing fingerprint with `rpmkeys -Kv`, extracts them with `rpm2cpio` and `cpio` into a temporary root without dnf/sudo, retains the source RPMs, runs an ordinary C++ compile/execute smoke, then atomically publishes `/mnt/s8t/scratch-up-llm/playground/cache/toolchains/gcc15-15.3.1`. Existing installation reuse recomputes the deterministic full-tree inventory and fails on any drift. The inventory digest binds every regular file's relative path, size and SHA256 plus every safe relative symlink's path and target; config and receipts retain its digest/count/total-size/symlink-count summary and both source RPM hashes.

CUDA 13.1 is rejected because its headers conflict with Fedora 44/glibc 2.43 `rsqrt`/`rsqrtf` declarations during a real nvcc compile. The CUDA bootstrap downloads the exact NVIDIA Fedora 44 `73CD9B30.pub` plus 19 minimal CUDA 13.3.73 RPMs, verifies every SHA256, imports the exact key into an isolated temporary rpmdb, checks the full fingerprint, each RPM signature/digest, and embedded key ID, validates cpio paths, extracts into a staged root, retains every source, requires the canonical full-tree inventory, then compiles/links a C++17 `sm_89` CUDA kernel with the pinned `g++-15` before atomic publication at `/mnt/s8t/scratch-up-llm/playground/cache/toolchains/cuda-13.3.73`. Existing CUDA roots are read-only exact-reuse candidates; drift is fatal and never triggers repair or fallback.

The runtime installer rejects `NVCC_PREPEND_FLAGS`/`NVCC_APPEND_FLAGS`, validates the full GCC and CUDA snapshots, and runs the same real CUDA header/kernel compile+link before every download, pip install, uninstall, or temporary vLLM mutation. xFormers receives exact `CUDA_HOME`, CUDA-bin-prefixed `PATH`, `CC`, and `CXX`; header hacks, `-U_GNU_SOURCE`, and unsupported-compiler flags are forbidden. Torch keeps runtime snapshot `cu130`/`13.0`, the build toolkit is 13.3, and the same-major xFormers ABI receipt is exactly `build_cuda=1303`. Both toolchain snapshots and all source hashes are bound into config provenance, the atomic runtime receipt, and reuse validation. The runtime installer downloads the exact FLA wheel, verifies SHA256 before installation, rebuilds xFormers 0.0.35 from signed release commit 03b91d7 against the active Torch/CUDA, validates the resolved full commit before building, applies the pinned vLLM patch only when the source SHA/anchor matches, and records wheel/source hashes. Any subprocess nonzero exit, toolchain drift, hash mismatch, current-wheel ABI mismatch, or dirty unexpected vLLM file raises.

- [ ] **Step 5: Run contract/installer tests**

    Run: .venv/bin/python -m pytest tests/test_ling_contract.py tests/test_install_ling_host_compiler.py tests/test_install_ling_cuda_toolkit.py tests/test_install_ling_runtime.py -q
    Expected: PASS

- [ ] **Step 6: Commit**

    git add ling_contract.py install_ling_host_compiler.py install_ling_cuda_toolkit.py install_ling_runtime.py configs/ling_router_distillation.json pyproject.toml tests/test_ling_contract.py tests/test_install_ling_host_compiler.py tests/test_install_ling_cuda_toolkit.py tests/test_install_ling_runtime.py
    git commit -m "feat: define strict Ling runtime contract"

---

### Task 2: Remove the Gemma/GGUF/Project01 Production Boundary

**Files:**
- Delete: every tracked root project01_*.py, Gemma/GGUF/llama.cpp script listed in the canonical audit
- Delete: tests/*project01*, tests/test_smoke_vllm_fp8_hidden.py, tests/test_vllm_runtime_contract.py
- Delete: tools/CMakeLists.txt, tools/project01_gguf_logits.cpp
- Delete: reference/llama.cpp
- Modify: .gitmodules
- Modify: .gitignore
- Replace: prompts/gemma4_26b_a4b_100.jsonl → prompts/ling_router_eval_100.jsonl
- Test: tests/test_ling_repository_boundary.py

**Interfaces:**
- Produces: a Ling-only production import surface with no compatibility modules.

- [ ] **Step 1: Write a repository-boundary test**

    @pytest.mark.parametrize("module", [
        "project01_student_model", "project01_teacher_target_fp8",
        "llama_cpp_gemma4_teacher", "gguf_reader",
    ])
    def test_retired_production_modules_cannot_be_imported(module):
        result = subprocess.run(
            [sys.executable, "-c", f"import {module}"], text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert result.returncode != 0
        assert "ModuleNotFoundError" in result.stderr

    def test_llama_submodule_command_rejects_retired_path():
        result = subprocess.run(
            ["git", "submodule", "status", "reference/llama.cpp"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert result.returncode != 0

- [ ] **Step 2: Run and observe the exact legacy file list**

    Run: .venv/bin/python -m pytest tests/test_ling_repository_boundary.py -q
    Expected: FAIL because the retired modules still import and the llama submodule still resolves

- [ ] **Step 3: Delete the audited files and submodule stanza**

Remove all old root production scripts, all old tests, the llama.cpp tools/submodule, the Project01 config, and the Gemma prompt filename. Preserve reference/minimind and reference/modded-nanogpt. Repin reference/vllm to ba1cdcfcf05f581d1f58cc911644fed62317c8c6 or remove it if the pinned cache clone remains the sole runtime source; two vLLM revisions may not coexist as valid runtime inputs.

- [ ] **Step 4: Preserve prompt content under a model-neutral schema**

Each prompt row becomes:

    {"id":"eval-001","messages":[{"role":"user","content":"Explain why the sky appears blue."}]}

No rendered role markers are stored. Runtime rendering always uses the Ling tokenizer.

- [ ] **Step 5: Run boundary tests**

    Run: .venv/bin/python -m pytest tests/test_ling_repository_boundary.py -q
    Expected: PASS

- [ ] **Step 6: Commit**

    git add -A
    git commit -m "chore: remove retired Gemma production surface"

---

### Task 3: FP8 Checkpoint Reader and Exact Student Initialization

**Files:**
- Create: ling_student.py
- Test: tests/test_ling_student_weights.py

**Interfaces:**
- Produces: dequantize_block_fp8(weight: Tensor, scale_inv: Tensor, block: tuple[int,int]=(128,128)) -> Tensor
- Produces: IndexedSafetensorReader(model_dir: Path)
- Produces: load_student_weights(student: LingStudent, reader: IndexedSafetensorReader) -> LoadReport

- [ ] **Step 1: Write tests using actual shard tensors and a tiny fixture**

    def test_block_fp8_matches_vllm_oracle(real_q_proj):
        weight, scale = real_q_proj
        actual = dequantize_block_fp8(weight, scale)
        expected = scaled_dequantize(weight, scale, (128, 128))
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)

    def test_loader_rejects_routed_expert_key(fake_student, fake_index):
        fake_index.add_requested("model.layers.1.mlp.experts.0.gate_proj.weight")
        with pytest.raises(RuntimeError, match="routed expert"):
            load_student_weights(fake_student, fake_index)

- [ ] **Step 2: Confirm the tests fail on missing symbols**

    Run: .venv/bin/python -m pytest tests/test_ling_student_weights.py -q
    Expected: FAIL with ImportError for dequantize_block_fp8

- [ ] **Step 3: Implement shard-indexed, whitelist-only loading**

    def dequantize_block_fp8(weight, scale_inv, block=(128, 128)):
        if weight.dtype is not torch.float8_e4m3fn:
            raise TypeError(f"expected E4M3 weight, got {weight.dtype}")
        if scale_inv.dtype is not torch.float8_e8m0fnu:
            raise TypeError(f"expected E8M0 scale, got {scale_inv.dtype}")
        expected = (math.ceil(weight.shape[0]/128), math.ceil(weight.shape[1]/128))
        if tuple(scale_inv.shape) != expected:
            raise ValueError(f"scale grid mismatch: expected {expected}, got {tuple(scale_inv.shape)}")
        scales = scale_inv.float()
        if not torch.isfinite(scales).all() or not (scales > 0).all():
            raise FloatingPointError("invalid FP8 inverse scale")
        expanded = scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
        return (weight.float() * expanded[:weight.shape[0], :weight.shape[1]]).to(torch.bfloat16)

The loader streams one shard at a time on CPU, consumes only the exact attention/input-norm/post-norm/shared-FFN/frozen-vocabulary/final-norm keys, preserves A_log and dt_bias as FP32, and requires every expected key exactly once. It checks independent embedding/LM-head data pointers after copying.

- [ ] **Step 4: Run weight tests**

    Run: .venv/bin/python -m pytest tests/test_ling_student_weights.py -q
    Expected: PASS

- [ ] **Step 5: Commit**

    git add ling_student.py tests/test_ling_student_weights.py
    git commit -m "feat: load Ling student from block FP8 teacher"

---

### Task 4: Trainable KDA/MLA Student with Router-Compatible Taps

**Files:**
- Modify: ling_student.py
- Test: tests/test_ling_student_model.py
- Test: tests/integration_ling_student_cuda.py

**Interfaces:**
- Produces: PackedAttention(cu_seqlens: Tensor, positions: Tensor, max_seqlen: int)
- Produces: StudentForward(router_inputs: Sequence[Tensor], final_output: Tensor, logits: Tensor | None)
- Produces: LingStudent.forward(input_ids, attention, *, return_logits=False) -> StudentForward

- [ ] **Step 1: Write structural and packed-boundary tests**

    def test_student_has_exact_attention_pattern_and_no_router(student):
        assert tuple(block.kind for block in student.blocks) == ("KDA","KDA","KDA","MLA") * 3
        names = tuple(name for name, _ in student.named_parameters())
        assert not any("router" in n or ".experts." in n or "expert_bias" in n for n in names)
        assert len(student(torch.tensor([[1,2]]), tiny_meta()).router_inputs) == 12

    def test_frozen_vocabulary_is_independent(student):
        assert not student.embedding.weight.requires_grad
        assert not student.lm_head.weight.requires_grad
        assert student.embedding.weight.data_ptr() != student.lm_head.weight.data_ptr()

- [ ] **Step 2: Run CPU structural tests and see missing model classes**

    Run: .venv/bin/python -m pytest tests/test_ling_student_model.py -q
    Expected: FAIL with missing LingStudent

- [ ] **Step 3: Implement exact block data flow**

    def forward(self, x, attention):
        residual = x
        attn_out = self.attention(self.input_layernorm(x), attention)
        attention_residual = residual + attn_out
        router_input = self.post_attention_layernorm(attention_residual)
        block_output = attention_residual + self.shared_expert(router_input)
        return block_output, router_input

KDA copies the vendor q/k/v/f/g/o projections, three depthwise short convolutions, A_log, dt_bias, b_proj, o_norm, safe gate, and lower_bound=-5. It calls fla.ops.kda.chunk_kda with CUDA int32 cu_seqlens and rejects FlashKDA. MLA copies q/kv LoRA, norms, RoPE, head gate, and dense; q/k/v are sent to xformers.ops.memory_efficient_attention with a causal BlockDiagonalMask derived from the same positive sequence lengths.

- [ ] **Step 4: Add non-reentrant block checkpointing and strict metadata validation**

    def validate_packed_attention(meta, token_count):
        if meta.cu_seqlens.device.type != "cuda" or meta.cu_seqlens.dtype != torch.int32:
            raise TypeError("cu_seqlens must be CUDA int32")
        values = meta.cu_seqlens.cpu().tolist()
        if values[0] != 0 or values[-1] != token_count or any(b <= a for a,b in zip(values, values[1:])):
            raise ValueError("cu_seqlens must be a strict complete partition")

Every student block runs through torch.utils.checkpoint.checkpoint(block_call, hidden_states, use_reentrant=False) during training.

- [ ] **Step 5: Run structural tests**

    Run: .venv/bin/python -m pytest tests/test_ling_student_model.py -q
    Expected: PASS

- [ ] **Step 6: Run the real KDA+MLA packed CUDA backward gate**

    Run: FLA_FLASH_KDA=0 .venv/bin/python -m pytest tests/integration_ling_student_cuda.py -q
    Expected: PASS; every trainable parameter category has a finite nonzero gradient, packed/separate outputs and input gradients agree, second-sequence perturbation cannot change first-sequence output, backend report names Triton KDA and CUTLASS MLA.

- [ ] **Step 7: Commit**

    git add ling_student.py tests/test_ling_student_model.py tests/integration_ling_student_cuda.py
    git commit -m "feat: implement trainable Ling hybrid student"

---

### Task 5: Masked 13-Way FP32 Alignment Loss

**Files:**
- Create: ling_loss.py
- Test: tests/test_ling_loss.py

**Interfaces:**
- Consumes: StudentForward and TeacherTargets
- Produces: TeacherTargets(router_inputs: Sequence[Tensor], final_output: Tensor, token_ids: Tensor | None)
- Produces: alignment_loss(teacher: TeacherTargets, student: StudentForward, mask: Tensor) -> AlignmentReport

- [ ] **Step 1: Write exact formula, mask, and gradient tests**

    def test_thirteen_way_formula():
        teacher = make_targets(13, offset=0.0)
        student = make_outputs(13, offset=1.0, requires_grad=True)
        report = alignment_loss(teacher, student, torch.tensor([True, False, True]))
        expected = sum(0.5*m + 0.5*c for m,c in zip(report.component_mse, report.component_cosine_loss)) / 13
        torch.testing.assert_close(report.total, expected)
        assert report.total.dtype == torch.float32

    def test_nonfinite_target_fails():
        with pytest.raises(FloatingPointError, match="teacher target"):
            alignment_loss(target_with_nan(), valid_student(), torch.ones(2, dtype=torch.bool))

- [ ] **Step 2: Run and observe missing module**

    Run: .venv/bin/python -m pytest tests/test_ling_loss.py -q
    Expected: FAIL during collection

- [ ] **Step 3: Implement chunked FP32 reductions**

    def _component(x, y, mask):
        xf = x[mask].float()
        yf = y[mask].float()
        mse = (xf - yf).square().mean()
        cosine = 1.0 - F.cosine_similarity(xf, yf, dim=-1, eps=1e-8).mean()
        return mse, cosine

Compute in configurable 2,048-token chunks under non-reentrant checkpointing, aggregate by exact selected element counts, and expose generic fields hidden_layer_1_mse through hidden_layer_12_mse plus final_output_mse. Reject empty masks, shape/dtype drift, and non-finite inputs/results.

- [ ] **Step 4: Run loss tests**

    Run: .venv/bin/python -m pytest tests/test_ling_loss.py -q
    Expected: PASS

- [ ] **Step 5: Commit**

    git add ling_loss.py tests/test_ling_loss.py
    git commit -m "feat: add router-compatible alignment loss"

---

### Task 6: Official Rendering, Corpus Estimate, and Two-Epoch 8K Packing

**Files:**
- Create: ling_data.py
- Test: tests/test_ling_data.py
- Test: tests/test_ling_data_resume.py

**Interfaces:**
- Produces: LogicalConversation
- Produces: PhysicalBatch(input_ids, positions, cu_seqlens, valid_mask, eligible_mask, spans, epoch_index, last_row)
- Produces: render_training_row(tokenizer, row) -> LogicalConversation | SemanticRejection
- Produces: DeferredLongRow(physical_row: int, token_count: int, eligible_count: int, token_digest: str, mask_digest: str)
- Produces: write_deferred_manifest_atomic(path: Path, rows: Sequence[DeferredLongRow], provenance: Provenance) -> None
- Produces: verify_deferred_manifest(path: Path, provenance: Provenance) -> DeferredManifest
- Produces: estimate_epoch_tokens(path, tokenizer, sample_count=4096) -> CorpusEstimate
- Produces: iter_phase1_batches(path, tokenizer, cursor: TrainingCursor) -> Iterator[PhysicalBatch]

- [ ] **Step 1: Write official-template and packing tests**

    def test_training_and_generation_prefixes_match(tokenizer):
        train = render_training_row(tokenizer, one_turn_row())
        generation = tokenizer.apply_chat_template(
            one_turn_row()["messages"][:-1], tokenize=True,
            add_generation_prompt=True, enable_thinking=False)
        assert tuple(train.assistant_prefix_ids) == tuple(generation[-len(train.assistant_prefix_ids):])

    def test_pack_resets_positions_and_isolates_dummy(tokenizer):
        batch = pack_short([logical(3), logical(2)], dummy_id=tokenizer.bos_token_id)
        assert batch.positions[:5].tolist() == [0,1,2,0,1]
        assert batch.cu_seqlens.tolist() == [0,3,5,8192]
        assert not batch.eligible_mask[5:].any()

- [ ] **Step 2: Run and observe missing functions**

    Run: .venv/bin/python -m pytest tests/test_ling_data.py tests/test_ling_data_resume.py -q
    Expected: FAIL during collection

- [ ] **Step 3: Implement renderer and semantic rejection taxonomy**

Use tokenizer.apply_chat_template with enable_thinking=False and add_generation_prompt=False. Assert EOG is <|role_end|> id 156895 and that the visible assistant answer is preceded by the official non-thinking prefix. Valid roles/order and JSON schema errors raise. Tool rows and rows above 131,072 return explicit counted SemanticRejection values. Rows from 8,193 through 131,072 produce DeferredLongRow entries and never enter a Phase 1 teacher/student batch. Any unknown category raises.

- [ ] **Step 4: Implement byte-stratified rough estimation**

    def sample_offsets(file_size, count):
        return tuple((file_size * (2*i + 1)) // (2*count) for i in range(count))

Seek to each deterministic offset, discard the partial line, parse the next complete row, tokenize it, and estimate accepted eligible tokens per source byte. Record file size/mtime, offsets, accept/reject counts, token quantiles, estimated epoch total, and tokenizer hashes. Never perform a complete pre-count.

- [ ] **Step 5: Implement greedy static packing and two-epoch next-row cursor**

Fresh cursor is (phase1, epoch_index=0, physical_row=-1). Resume starts at physical_row+1. During epoch 0, append deferred rows through atomic continuous-prefix manifest publication; during epoch 1, recompute and compare every deferred row without appending duplicates. At epoch 0 EOF, force an optimizer boundary and publish cursor (1,-1). At epoch 1 EOF, require the same deferred count/digests and publish complete cursor (2,-1). A logical conversation is never split. Dummy tail is one isolated positive-length sequence.

- [ ] **Step 6: Run data tests**

    Run: .venv/bin/python -m pytest tests/test_ling_data.py tests/test_ling_data_resume.py -q
    Expected: PASS

- [ ] **Step 7: Commit**

    git add ling_data.py tests/test_ling_data.py tests/test_ling_data_resume.py
    git commit -m "feat: add two-epoch Ling short data pipeline"

---

### Task 7: Patched vLLM Teacher and 13-Slot Target Extraction

**Files:**
- Create: patches/vllm_bailing_moe_v3_taps.patch
- Create: ling_teacher.py
- Create: smoke_vllm_ling_teacher_taps.py
- Modify: install_ling_runtime.py
- Modify: cache/vllm-ling-v3/vllm/model_executor/models/bailing_moe_v3.py
- Modify: cache/vllm-ling-v3/vllm/distributed/kv_transfer/kv_connector/v1/example_hidden_states_connector.py
- Test: tests/test_ling_teacher.py
- Test: tests/integration_ling_teacher_cuda.py

**Interfaces:**
- Consumes: TeacherTargets from ling_loss.py
- Produces: LingTeacher(config: LingConfig)
- Produces: LingTeacher.collect(logical_requests: Sequence[LogicalConversation]) -> Sequence[TeacherTargets]

- [ ] **Step 1: Write semantic tap tests against tiny fake layers**

    def test_router_tap_is_post_norm_input_to_moe(fake_layer):
        output, tap = run_patched_layer(fake_layer)
        torch.testing.assert_close(tap, fake_layer.mlp.seen_input, rtol=0, atol=0)

    def test_final_tap_is_fused_residual(fake_model):
        result = run_patched_model(fake_model)
        torch.testing.assert_close(result.aux[-1], fake_model.norm.seen_residual, rtol=0, atol=0)
        assert len(result.aux) == 13

- [ ] **Step 2: Run and observe missing extraction contract**

    Run: .venv/bin/python -m pytest tests/test_ling_teacher.py -q
    Expected: FAIL because Ling does not implement the 13-slot aux interface

- [ ] **Step 3: Patch the pinned vLLM model**

Make BailingMoeV3ForCausalLM implement SupportsEagle3. Accept only layer IDs (2,4,6,8,10,12,14,16,18,20,22,24,25); 25 is the final-pre-norm sentinel. After each selected post_attention_layernorm, clone output[0] before MLP. At final RMSNorm retain output[1], clone it, and append as slot 12. Extraction mode returns (final_normalized_hidden, aux_tuple); ordinary generation remains byte-for-byte on the existing return path. Reject PP/TP other than 1, V2 runner, duplicate/missing IDs, wrong shape/dtype, or alias reuse.

- [ ] **Step 4: Make connector write failures synchronous and fatal**

Retain each write Future until request completion. Future.exception() is re-raised by get_finished and by load_hidden_states. Use a configured /dev/shm/ling-router-teacher directory and require it to exist with at least two full 312 MiB windows of free space. No /tmp or disk fallback. Safetensor files and lock files are deleted only after successful load/validation.

- [ ] **Step 5: Implement the strict repo client**

Configure V1 extract_hidden_states, eager mode, prefix cache off, chunked prefill off, max_model_len/max_num_batched_tokens 8192, TP=PP=1, BF16 compute, FP8 checkpoint, controlled gpu_memory_utilization, and max_tokens=1. Submit each logical conversation independently, match results by request index and exact token IDs, load [L,13,1536] BF16 finite tensors, split into twelve router targets plus final, and clean artifacts.

- [ ] **Step 6: Run unit tests**

    Run: .venv/bin/python -m pytest tests/test_ling_teacher.py -q
    Expected: PASS

- [ ] **Step 7: Run real 8.4 GB FP8 extraction smoke**

    Run: VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0 .venv/bin/python smoke_vllm_ling_teacher_taps.py
    Expected: PASS for two different logical prompts and a repeated prompt; each artifact has exact IDs, 13 BF16 finite slots, deterministic ordering, distinct T24 router/final storage, and no leftover files.

- [ ] **Step 8: Commit tracked patch/client/tests**

    git add patches/vllm_bailing_moe_v3_taps.patch ling_teacher.py smoke_vllm_ling_teacher_taps.py install_ling_runtime.py tests/test_ling_teacher.py tests/integration_ling_teacher_cuda.py
    git commit -m "feat: extract Ling router input targets"

---

### Task 8: Native-BF16 Parquet, Ordered Publication, and Prefetch

**Files:**
- Create: ling_targets.py
- Test: tests/test_ling_targets.py
- Test: tests/test_ling_targets_parquet.py

**Interfaces:**
- Produces: assemble_physical_targets(batch: PhysicalBatch, logical: Sequence[TeacherTargets]) -> TeacherTargets
- Produces: BF16TrajectoryRecord
- Produces: OrderedTargetWriter.publish(record: BF16TrajectoryRecord) -> PublishedShard
- Produces: verify_target_manifest(path: Path, expected: Provenance) -> VerifiedManifest
- Produces: iter_prefetched_targets(manifest: VerifiedManifest, bound: int) -> Iterator[BF16TrajectoryRecord]

- [ ] **Step 1: Write BF16 bitwise and complete-prefix tests**

    def test_bf16_parquet_round_trip_is_bitwise(tmp_path):
        record = fixture_record(dtype=torch.bfloat16)
        shard = write_record(tmp_path, record)
        loaded = read_record(shard)
        assert loaded.hidden[0].view(torch.uint8).equal(record.hidden[0].view(torch.uint8))

    def test_threshold_crossing_keeps_complete_trajectory():
        selected = choose_complete_prefix([6,6,6], threshold=13)
        assert selected == [6,6,6]

- [ ] **Step 2: Run and observe missing target module**

    Run: .venv/bin/python -m pytest tests/test_ling_targets.py tests/test_ling_targets_parquet.py -q
    Expected: FAIL during collection

- [ ] **Step 3: Implement physical target assembly**

Require one teacher output per real span; token IDs, span lengths, and order must match. Fill dummy target slots with BF16 zero and rely on false masks. Return twelve [8192,1536] tensors and one final [8192,1536] tensor. Duplicate prompt contents remain distinguishable by span/request index.

- [ ] **Step 4: Implement literal native-BF16 Parquet schema**

Each one-row, one-row-group, uncompressed, no-dictionary shard stores token IDs, positions, valid/eligible masks, hidden_layer_01..12 raw bytes, final_output raw bytes, dtype="bfloat16", shapes, block keys, token ranges, source row, trajectory ID, provenance JSON, and content digest. Bytes length must equal tokens×1536×2. Decode through torch.frombuffer(raw_bytes, dtype=torch.bfloat16).clone().

- [ ] **Step 5: Implement crash-safe ordered writer and manifest**

Workers may finish out of order. Publish only the next sequence number: exclusive temp create → write → file flush/fsync → SHA/size → atomic rename → directory fsync → atomic manifest replace. Stale temp, destination collision, worker exception, missing/unlisted/reordered shard, or digest drift raises.

- [ ] **Step 6: Implement full preflight verification and bounded prefetch**

Verification reads every Parquet payload, checks literal schema/codec/bytes/dtype/shape/finite/order/provenance before GPU model load. Prefetch keeps at most bound futures, yields manifest order, propagates any completed exception immediately, and cancels/shuts down on generator exit.

- [ ] **Step 7: Run target tests**

    Run: .venv/bin/python -m pytest tests/test_ling_targets.py tests/test_ling_targets_parquet.py -q
    Expected: PASS

- [ ] **Step 8: Commit**

    git add ling_targets.py tests/test_ling_targets.py tests/test_ling_targets_parquet.py
    git commit -m "feat: store Ling targets as native BF16"

---

### Task 9: Token Scheduler, Atomic Checkpoint, and Publication Recovery

**Files:**
- Create: ling_checkpoint.py
- Test: tests/test_ling_checkpoint.py
- Test: tests/test_ling_publication.py

**Interfaces:**
- Produces: TokenCosineScheduler
- Produces: TokenWeightedAccumulator
- Consumes: TrainingCursor from ling_contract.py
- Produces: CheckpointState(model: Mapping[str, Tensor], optimizer: Mapping[str, object], scheduler: Mapping[str, object], cursor: TrainingCursor, provenance: Provenance)
- Produces: Boundary(kind: str, global_tokens: int, optimizer_steps: int)
- Produces: save_checkpoint_atomic(state: CheckpointState, destination: Path) -> None
- Produces: load_checkpoint_strict(source: Path, expected: Provenance) -> CheckpointState
- Produces: PublicationCoordinator.publish(boundary: Boundary, evaluate: Callable) -> None

- [ ] **Step 1: Write scheduler/cursor/publication ordering tests**

    def test_projected_schedule_and_floor():
        sched = TokenCosineScheduler(estimated_epoch=600, warmup_fraction=.02, peak_lr=3e-4, final_fraction=.1)
        assert sched.total_tokens == 1400
        assert sched.lr(1401) == pytest.approx(3e-5)

    def test_publication_order_and_eval_recovery(faulty_fs):
        coordinator = fixture_coordinator(faulty_fs.fail_on("tensorboard"))
        with pytest.raises(OSError):
            coordinator.publish(boundary_10m(), fake_eval)
        assert coordinator.checkpoint_exists()
        resumed = fixture_coordinator(faulty_fs.healthy())
        resumed.reconcile_and_repair(fake_eval)
        assert resumed.events == ["checkpoint", "eval", "tensorboard", "jsonl"]

- [ ] **Step 2: Run and observe missing module**

    Run: .venv/bin/python -m pytest tests/test_ling_checkpoint.py tests/test_ling_publication.py -q
    Expected: FAIL during collection

- [ ] **Step 3: Implement token-based scheduler and accumulator**

Projected total is 2*E_hat + ceil((2*E_hat)/6). LR warms linearly for 2%, decays cosine to 10% of peak, then stays at the floor. Accumulation weights mean loss by valid positions, steps after 131,072 valid positions, tracks actual eligible tokens separately, clips at 1.0, and rejects missing/non-finite gradients. Epoch/phase EOF forces a partial optimizer step.

- [ ] **Step 4: Implement checkpoint schema and atomic save**

Checkpoint includes model, optimizer, scheduler, Phase1/Phase3 cursor, global/phase tokens, optimizer step, RNG states, elapsed seconds, corpus estimate and sample offsets, projected total, runtime/model/data provenance, next 10M milestone, and TensorBoard purge boundary. Save with exclusive temp, flush/fsync, atomic rename, directory fsync. Fresh mode rejects an existing output directory; resume rejects any drift.

- [ ] **Step 5: Implement publication and reconciliation**

At a complete optimizer boundary: atomic checkpoint → eval → TensorBoard flush → periodic_eval_metrics.jsonl append/flush/fsync. Same-token milestone/epoch/phase events coalesce. Resume truncates metrics beyond checkpoint, uses purge_step=checkpoint_tokens when eval is missing and checkpoint_tokens+1 when complete, republishes the boundary metric, repairs missing eval, then resumes training.

- [ ] **Step 6: Run tests**

    Run: .venv/bin/python -m pytest tests/test_ling_checkpoint.py tests/test_ling_publication.py -q
    Expected: PASS

- [ ] **Step 7: Commit**

    git add ling_checkpoint.py tests/test_ling_checkpoint.py tests/test_ling_publication.py
    git commit -m "feat: add recoverable token checkpoint publication"

---

### Task 10: Fixed-Prompt Eval, Phase-2 Oracle, and OOB Generation

**Files:**
- Create: evaluate_ling_student.py
- Create: run_ling_student_oob.py
- Test: tests/test_ling_evaluation.py
- Test: tests/test_ling_generation.py

**Interfaces:**
- Consumes: LingTeacher as the Phase 1 live-teacher implementation
- Produces: EvalOracle(manifest: EvalOracleManifest, prompts: Sequence[TeacherTargets])
- Produces: EvalOracleManifest(path: Path, prompt_ids: Sequence[str], provenance: Provenance, digest: str)
- Produces: evaluate_prefill(student, prompts, teacher_source: LingTeacher | EvalOracle) -> EvalReport
- Produces: materialize_eval_oracle(teacher, prompts, destination, provenance) -> EvalOracleManifest
- Produces: generate_one(student, tokenizer, messages, max_new_tokens) -> GenerationResult

- [ ] **Step 1: Write generic-name, oracle, and stop-reason tests**

    def test_eval_names_never_expose_teacher_layer():
        report = evaluate_prefill(fake_student(), fixture_oracle())
        assert all("teacher_layer" not in key for key in report.metrics)
        assert "eval/hidden_layer_12_mse" in report.metrics

    def test_generation_stops_only_on_approved_reason():
        result = generate_one(fake_student([7,156895]), tokenizer(), messages(), 8)
        assert result.stop_reason == "eog"

- [ ] **Step 2: Run and observe missing commands**

    Run: .venv/bin/python -m pytest tests/test_ling_evaluation.py tests/test_ling_generation.py -q
    Expected: FAIL during collection

- [ ] **Step 3: Implement live/oracle prefill evaluation**

Render the fixed prompt subset with the official tokenizer. Phase 1 gets thirteen live teacher targets. Phase 2 materializes the same targets plus teacher final-norm logits/top-1/entropy inputs as an immutable BF16 oracle with prompt token IDs and hashes. Phase 3 loads only the verified oracle. Record twelve alignment groups, final alignment, teacher/student entropy, top-1 agreement, and non-finite count.

- [ ] **Step 4: Implement strict autoregressive generation**

Use add_generation_prompt=True and enable_thinking=False. At every step call the independent frozen LM head after final norm, choose greedy argmax, and stop only on EOG id 156895, context exhaustion, or explicit max_new_tokens. Any other implicit EOS or tokenizer fallback raises. Restore train/eval state in finally.

- [ ] **Step 5: Run eval/generation tests**

    Run: .venv/bin/python -m pytest tests/test_ling_evaluation.py tests/test_ling_generation.py -q
    Expected: PASS

- [ ] **Step 6: Commit**

    git add evaluate_ling_student.py run_ling_student_oob.py tests/test_ling_evaluation.py tests/test_ling_generation.py
    git commit -m "feat: add Ling eval oracle and OOB generation"

---

### Task 11: Phase 1 Two-Epoch Online Distillation

**Files:**
- Create: ling_phase1.py
- Test: tests/test_ling_phase1.py
- Test: tests/integration_ling_phase1_cuda.py

**Interfaces:**
- Produces: run_phase1(context: RunContext, *, resume: Path | None) -> Phase1Result

- [ ] **Step 1: Write two-epoch, online-target, and milestone tests**

    def test_phase1_visits_every_row_twice_and_writes_no_parquet(tmp_path):
        result = run_phase1(tiny_context(tmp_path))
        assert result.rows_by_epoch == {0:[0,1,2], 1:[0,1,2]}
        assert not list(tmp_path.rglob("*.parquet"))
        assert result.cursor == TrainingCursor(
            phase="phase1", epoch_index=2, physical_row=-1, target_shard_index=-1,
            global_eligible_tokens=result.actual_tokens,
            phase_eligible_tokens=result.actual_tokens,
            optimizer_steps=result.optimizer_steps)

    def test_10m_boundary_waits_for_optimizer_step():
        result = run_phase1(context_crossing_10m_mid_accumulation())
        assert result.publications[0].global_tokens > 10_000_000
        assert result.publications[0].pending_gradients == 0

- [ ] **Step 2: Run and observe missing stage**

    Run: .venv/bin/python -m pytest tests/test_ling_phase1.py -q
    Expected: FAIL during collection

- [ ] **Step 3: Implement fresh/resume preflight and training loop**

Fresh mode creates the output atomically only after all runtime/model/data checks. Estimate E_hat once and persist it. Build frozen tables/student/optimizer/scheduler, start the vLLM teacher, pack 8K batches, collect logical targets online, assemble physical targets, compute loss/backward, immediately release targets, and publish generic metrics. Long rows update/verify the deferred manifest without invoking the teacher. Resume restores every state and reopens the JSONL at the next row.

- [ ] **Step 4: Implement epoch/milestone/complete publications**

At epoch 0 EOF force step and publish the (1,-1) immutable epoch checkpoint/eval. At 10M publish the rolling checkpoint/eval. At epoch 1 EOF force step and publish Phase1 complete plus full OOB report. Coalesce coincident boundaries.

- [ ] **Step 5: Run unit fixture**

    Run: .venv/bin/python -m pytest tests/test_ling_phase1.py -q
    Expected: PASS

- [ ] **Step 6: Run real combined teacher/student one-step 8K gate**

    Run: FLA_FLASH_KDA=0 .venv/bin/python -m pytest tests/integration_ling_phase1_cuda.py -q
    Expected: PASS with live 13-slot FP8 teacher targets, finite loss/gradients, optimizer step, checkpoint/resume equality, TensorBoard event, GPU model/backend names, and recorded max allocated/reserved memory.

- [ ] **Step 7: Commit**

    git add ling_phase1.py tests/test_ling_phase1.py tests/integration_ling_phase1_cuda.py
    git commit -m "feat: train Ling student with online short targets"

---

### Task 12: Phase 2 Complete-Trajectory Materialization

**Files:**
- Create: ling_phase2.py
- Test: tests/test_ling_phase2.py

**Interfaces:**
- Produces: run_phase2(context: RunContext, phase1_checkpoint: Path, *, resume_manifest: Path | None) -> Phase2Result

- [ ] **Step 1: Write threshold, resume, and oracle tests**

    def test_phase2_runs_final_trajectory_to_completion(tmp_path):
        result = run_phase2(tiny_context(tmp_path, phase1_tokens=72), trajectory_lengths=[10,10,10])
        assert result.threshold == 12
        assert result.materialized_tokens == 20
        assert result.trajectory_ids == [0,1]

    def test_phase2_publishes_eval_oracle(tmp_path):
        result = run_phase2(tiny_context(tmp_path), trajectory_lengths=[10])
        assert verify_eval_oracle(result.eval_oracle).prompt_count == 100

- [ ] **Step 2: Run and observe missing stage**

    Run: .venv/bin/python -m pytest tests/test_ling_phase2.py -q
    Expected: FAIL during collection

- [ ] **Step 3: Implement manifest-ordered replay**

Read actual A from the Phase1 complete checkpoint and compute ceil(A/6). Verify and replay Phase1 deferred conversations in manifest order, never split one, collect native-BF16 teacher targets, submit one trajectory per Parquet shard, and stop only after the current complete trajectory takes the cumulative count to or beyond threshold. If the complete deferred manifest cannot reach the threshold, raise; never repeat trajectories.

- [ ] **Step 4: Implement resumable ordered publication and eval oracle**

Resume accepts only the fully verified continuous prefix. It rejects stale temp files, partial/unlisted shards, provenance drift, and destination collision. Once trajectories reach threshold, materialize and atomically publish the fixed-prompt eval oracle before marking Phase2 complete.

- [ ] **Step 5: Run tests**

    Run: .venv/bin/python -m pytest tests/test_ling_phase2.py -q
    Expected: PASS

- [ ] **Step 6: Commit**

    git add ling_phase2.py tests/test_ling_phase2.py
    git commit -m "feat: materialize complete Ling trajectories"

---

### Task 13: Phase 3 Teacher-Free Training and Controller

**Files:**
- Create: ling_phase3.py
- Create: train_ling_student.py
- Test: tests/test_ling_phase3.py
- Test: tests/test_train_ling_student.py

**Interfaces:**
- Produces: run_phase3(context: RunContext, phase1_checkpoint: Path, target_manifest: Path, eval_oracle: Path, *, resume: Path | None) -> Phase3Result
- Produces: main(argv: Sequence[str] | None = None) -> int

- [ ] **Step 1: Write teacher-free, consume-all, and dispatch tests**

    def test_phase3_never_constructs_teacher(monkeypatch, tmp_path):
        monkeypatch.setattr("ling_phase3.LingTeacher", lambda *a, **k: pytest.fail("teacher constructed"))
        result = run_phase3(
            tiny_context(tmp_path), Path("phase1-complete.pt"),
            Path("targets/manifest.json"), Path("eval-oracle/manifest.json"),
            resume=None)
        assert result.consumed_trajectory_ids == [0,1,2]

    def test_controller_rejects_unknown_stage():
        with pytest.raises(SystemExit):
            main(["--stage", "guess"])

- [ ] **Step 2: Run and observe missing stage/controller**

    Run: .venv/bin/python -m pytest tests/test_ling_phase3.py tests/test_train_ling_student.py -q
    Expected: FAIL during collection

- [ ] **Step 3: Implement Phase 3 strict preflight before GPU allocation**

Verify every target shard and every eval-oracle tensor completely, validate Phase1 checkpoint provenance, then build the student/optimizer/scheduler. Do not import or construct LingTeacher. Prefetch all complete trajectories in order, compute the same loss, continue global token/scheduler/TensorBoard state, publish 10M checkpoints/evals with the stored oracle, and retain the full final trajectory.

- [ ] **Step 4: Implement controller dispatch**

Arguments are explicit stage choices phase1/phase2/phase3/all, config, fresh output or resume paths. Environment variables cannot change the contract except the explicitly required FLA_FLASH_KDA=0 and VLLM_USE_V2_MODEL_RUNNER=0 checks. Fresh outputs must not exist. Stage prerequisites and provenance are validated before dispatch. The all mode stops immediately on the first failure.

- [ ] **Step 5: Publish Phase3 complete and OOB**

Force the final optimizer boundary, save an immutable Phase3 complete checkpoint, run fixed-oracle eval and the full 100-prompt OOB report, flush TensorBoard/JSONL, and return a report only after every fsync succeeds.

- [ ] **Step 6: Run tests**

    Run: .venv/bin/python -m pytest tests/test_ling_phase3.py tests/test_train_ling_student.py -q
    Expected: PASS

- [ ] **Step 7: Commit**

    git add ling_phase3.py train_ling_student.py tests/test_ling_phase3.py tests/test_train_ling_student.py
    git commit -m "feat: add teacher-free Ling long training"

---

### Task 14: Full End-to-End Gates and Formal Training Launch

**Files:**
- Create: tests/integration_ling_three_stage.py
- Modify: docs/ling_router_distillation_design.md
- Modify: docs/superpowers/specs/2026-08-13-ling-router-distillation-rewrite-design.md

**Interfaces:**
- Consumes every prior public interface.
- Produces a verified formal Phase1 process in tmux session ling-router-phase1.

- [ ] **Step 1: Write a tiny three-stage fixture**

    def test_three_stage_resume_and_artifacts(tmp_path):
        result = run_tiny_three_stage(tmp_path, inject_resume_after_each_boundary=True)
        assert result.phase1.epochs == 2
        assert result.phase2.materialized_tokens >= math.ceil(result.phase1.actual_tokens/6)
        assert result.phase3.trajectory_ids == result.phase2.trajectory_ids
        assert result.phase3.teacher_construct_count == 0
        assert result.all_digests_verified

- [ ] **Step 2: Run focused unit and end-to-end suites**

    Run: .venv/bin/python -m pytest tests/test_ling_*.py tests/integration_ling_three_stage.py -q
    Expected: PASS with zero skipped, xfailed, xpassed, or collection errors.

- [ ] **Step 3: Run source and artifact audits**

    Run: rg -n "project01|gemma4|llama_cpp|ScaledFP8Tensor|teacher_layer_" ling_*.py train_ling_student.py observe_ling_phase1_launch.py configs
    Expected: no production/config matches. Negative repository-boundary tests and historical canonical spec references are intentionally outside this command.

    Run: .venv/bin/python -m pytest -q
    Expected: PASS, zero skips/xfails.

- [ ] **Step 4: Run all real runtime/CUDA gates**

    Run: VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0 FLA_FLASH_KDA=0 FLA_TILELANG=0 FLA_CONV_BACKEND=triton CUDA_HOME=/mnt/s8t/scratch-up-llm/playground/cache/toolchains/cuda-13.3.73/usr/local/cuda-13.3 /mnt/s8t/scratch-up-llm/playground/.venv/bin/python smoke_vllm_ling_teacher_taps.py
    Expected: PASS.

    Run: VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0 FLA_FLASH_KDA=0 FLA_TILELANG=0 FLA_CONV_BACKEND=triton CUDA_HOME=/mnt/s8t/scratch-up-llm/playground/cache/toolchains/cuda-13.3.73/usr/local/cuda-13.3 /mnt/s8t/scratch-up-llm/playground/.venv/bin/python -m pytest tests/integration_ling_student_cuda.py tests/integration_ling_teacher_cuda.py tests/integration_ling_phase1_cuda.py -q
    Expected: PASS, no fallback backend, finite gradients, successful checkpoint/resume, and combined peak memory below the configured hard ceiling.

- [ ] **Step 5: Run independent final specification and quality review**

Dispatch one reviewer against the canonical design and this plan, then a second reviewer for code quality/runtime safety. Fix every finding and rerun the affected tests plus the full suite. The final review must explicitly verify target semantics, no routed parameters, two epochs, Phase2 6:1 complete crossing, native BF16, teacher-free Phase3, 10M ordering/recovery, generic TensorBoard names, and loud failure.

- [ ] **Step 6: Create the fresh formal run directory through the controller**

Create `/mnt/s8t/scratch-up-llm/playground/runs` if the parent is absent, then verify it is a real
non-symlink directory. Require /mnt/s8t/scratch-up-llm/playground/runs/ling-router-distill and the formal
log path to be absent. Run a controller preflight that atomically publishes resolved_config.json and
run_manifest.json only after model/runtime/tokenizer/data/output checks pass.

- [ ] **Step 7: Launch Phase 1 in the fixed persistent session**

    tmux new-session -d -s ling-router-phase1 \
      "cd /mnt/s8t/scratch-up-llm/playground/.worktrees/codex-ling-router-rewrite && exec env \
       VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0 \
       FLA_FLASH_KDA=0 FLA_TILELANG=0 FLA_CONV_BACKEND=triton \
       CUDA_HOME=/mnt/s8t/scratch-up-llm/playground/cache/toolchains/cuda-13.3.73/usr/local/cuda-13.3 \
       CC=/mnt/s8t/scratch-up-llm/playground/cache/toolchains/gcc15-15.3.1/usr/bin/gcc-15 \
       CXX=/mnt/s8t/scratch-up-llm/playground/cache/toolchains/gcc15-15.3.1/usr/bin/g++-15 \
       /mnt/s8t/scratch-up-llm/playground/.venv/bin/python -u train_ling_student.py \
       --stage phase1 \
       --config configs/ling_router_distillation.json \
       --output /mnt/s8t/scratch-up-llm/playground/runs/ling-router-distill \
       > /mnt/s8t/scratch-up-llm/playground/runs/ling-router-phase1.log 2>&1"

If the work executes in an isolated worktree, replace the cd path with that worktree’s absolute path and keep the formal output path fixed.

- [ ] **Step 8: Observe launch success conditions**

Within a bounded observation loop, require all six:

1. tmux has-session -t ling-router-phase1 succeeds.
2. The trainer PID recorded in run_manifest.json is alive.
3. resolved_config.json and run_manifest.json exist and verify.
4. metrics.jsonl contains the first finite training metric.
5. tensorboard/ contains at least one event file with nonzero size.
6. nvidia-smi shows the trainer/teacher GPU allocation and the metric contains teacher_target_seconds plus allocated/reserved memory.

Any missing condition or dead process is a fatal launch failure. Preserve logs and artifacts for diagnosis and do not report “started.”

- [ ] **Step 9: Commit final tests and docs**

    git add tests/integration_ling_three_stage.py docs/ling_router_distillation_design.md docs/superpowers/specs/2026-08-13-ling-router-distillation-rewrite-design.md
    git commit -m "test: gate Ling three-stage training launch"
