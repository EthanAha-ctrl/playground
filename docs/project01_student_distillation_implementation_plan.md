# Project01 Student Distillation Implementation Plan

> **Hold notice (2026-08-07):** The trainer produced by this historical plan remains a same-batch
> runtime. A later focused increment changed its detached in-memory teacher targets from FP32 to
> chunk-immediate scaled FP8. Formal training is forbidden. The approved active design in
> `docs/project01_student_distillation_design.md` still requires an 8K first pass, scaled-FP8
> Parquet materialization for trajectories longer than 8K, complete teacher unload, and a
> teacher-free 128K second pass. Do not implement or execute that training flow until teacher
> memory is remeasured, the real-target FP32 parity gate passes, and a replacement implementation
> plan has been approved.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and gate a deterministic approximately 100M-parameter Project01 student trainer with 15-layer hidden-state distillation and direct 8K teacher-logit knowledge distillation.

**Architecture:** A BF16 15-layer PyTorch student uses FA2 varlen attention and a tied trainable 8K embedding/LM head. The existing llama.cpp CUDA teacher supplies final and intermediate hidden states; frozen PCA bases produce hidden targets, while selected rows of the teacher tied embedding produce exact retained-vocabulary logits without materializing 262K outputs. Fixed configuration profiles drive deterministic raw-then-reasoning training, atomic checkpoints, and fail-loud gates.

**Tech Stack:** Python 3.10.16, PyTorch 2.10 CUDA 12.8, FlashAttention 2, llama.cpp CUDA ctypes wrapper, SentencePiece, NumPy, pytest/unittest, DVC artifacts.

## Global Constraints

- Run repository Python through `.venv/bin/python`; do not use `uv run`.
- Do not read Project01 environment variables.
- Teacher GGUF path is `/mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf`.
- Student architecture is 15 layers, hidden 768, 12 Q heads, 6 KV heads, head dim 64, FFN 2048, vocab 8000.
- Student attention is FA2 varlen; no FA3, SDPA, dense-attention, or eager fallback.
- Physical batches contain at most 131,072 tokens; raw logical sequences contain at most 2,048 tokens.
- Student parameters, gradients, and both AdamW moments are BF16; no FP32 master parameters or GradScaler.
- Total loss is fixed at `0.9 * hidden_ce + 0.1 * output_kd`, with output temperature 1.0.
- Special-token positions participate in both distillation losses; only padding/invalid or exact-budget overflow positions are masked.
- All errors named by the design are fatal and exit nonzero; no silent fallback or automatic batch/context reduction.
- Do not execute formal training while implementing this plan. Only unit tests and the explicit short/128K gates may run after their task is reached.

---

## File structure

- `project01_student_config.py`: immutable architecture, paths, profile, optimizer, and validation contracts.
- `project01_student_model.py`: RMSNorm, RoPE, FA2 attention, gated FFN, student blocks, tied embedding/head, initialization, and layer taps.
- `project01_student_loss.py`: 15-layer hidden CE, direct 8K output KD, masks, and metrics.
- `project01_student_data.py`: deterministic raw/reasoning streams, exact budgets, and FA2 varlen packing.
- `project01_teacher_logits.py`: selected Q6_K teacher embedding extraction, CUDA target head, and parity checks.
- `project01_student_checkpoint.py`: atomic checkpoint/resume and JSONL metrics.
- `train_project01_student.py`: gates, teacher/student orchestration, optimizer/scheduler, and training entry point.
- `evaluate_project01_student.py`: fixed 100-prompt hidden/logit/generation evaluation and report rendering.
- `tests/test_project01_student_*.py`: focused unit and CUDA integration contracts.
- `configs/project01_student_{100m,350m,10b}.json`: the only three checked-in training profiles.

---

### Task 1: Fixed configuration and profile contracts

**Files:**
- Create: `project01_student_config.py`
- Create: `configs/project01_student_100m.json`
- Create: `configs/project01_student_350m.json`
- Create: `configs/project01_student_10b.json`
- Create: `tests/test_project01_student_config.py`

**Interfaces:**
- Produces: `StudentArchitecture`, `TrainingProfile`, `Project01StudentConfig`, `load_student_config(path: Path) -> Project01StudentConfig`, and `validate_runtime_inputs(config) -> dict[str, str]`.
- Consumes: tokenizer/PCA/GGUF paths and fixed numeric values from the design spec.

- [ ] **Step 1: Write failing configuration tests**

```python
def test_three_profiles_have_exact_phase_budgets():
    expected = {
        "project01_student_100m.json": (50_000_000, 50_000_000),
        "project01_student_350m.json": (300_000_000, 50_000_000),
        "project01_student_10b.json": (8_571_428_571, 1_428_571_429),
    }
    for filename, budgets in expected.items():
        config = load_student_config(Path("configs") / filename)
        assert (config.profile.raw_tokens, config.profile.reasoning_tokens) == budgets
        assert config.hidden_loss_weight == 0.9
        assert config.output_kd_weight == 0.1
        assert config.output_temperature == 1.0


def test_unknown_or_mutable_values_fail_loudly(tmp_path):
    payload = json.loads(Path("configs/project01_student_100m.json").read_text())
    payload["optimizer"]["name"] = "Muon"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="optimizer.name must be AdamW"):
        load_student_config(path)
```

- [ ] **Step 2: Run the tests and verify the missing-module failure**

Run: `.venv/bin/python -m pytest tests/test_project01_student_config.py -q`

Expected: collection fails because `project01_student_config` does not exist.

- [ ] **Step 3: Implement frozen dataclasses and strict JSON parsing**

```python
@dataclasses.dataclass(frozen=True)
class StudentArchitecture:
    layers: int = 15
    hidden_size: int = 768
    q_heads: int = 12
    kv_heads: int = 6
    head_dim: int = 64
    intermediate_size: int = 2048
    vocab_size: int = 8000
    max_physical_tokens: int = 131_072
    raw_max_sequence_tokens: int = 2_048
    sliding_window: int = 1_024


@dataclasses.dataclass(frozen=True)
class TrainingProfile:
    name: str
    raw_tokens: int
    reasoning_tokens: int
    rolling_checkpoint_tokens: int


def _reject_unknown_keys(payload: Mapping[str, object], allowed: frozenset[str], label: str) -> None:
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"{label} contains unknown keys: {sorted(unknown)}")
```

Validate every fixed architecture, loss, optimizer, schedule, precision, and path field. Reject
environment-derived substitution and reject profile totals that do not equal 100M, 350M, or 10B.
Use rolling checkpoint intervals 10M, 25M, and 100M respectively.

- [ ] **Step 4: Run the configuration tests**

Run: `.venv/bin/python -m pytest tests/test_project01_student_config.py -q`

Expected: all tests pass.

- [ ] **Step 5: Commit the configuration boundary**

```bash
git add project01_student_config.py configs/project01_student_*.json tests/test_project01_student_config.py
git commit -m "feat: define fixed Project01 student profiles"
```

---

### Task 2: Student model with tied trainable head and FA2 varlen attention

**Files:**
- Create: `project01_student_model.py`
- Create: `tests/test_project01_student_model.py`
- Modify: `pyproject.toml`
- Modify: `uv.lock`

**Interfaces:**
- Consumes: `StudentArchitecture`.
- Produces: `Project01Student`, `StudentOutput`, `VarlenAttentionMetadata`, and `build_student(config, *, device) -> Project01Student`.
- `Project01Student.forward(input_ids, attention_metadata, *, return_layer_hidden=True, return_logits=True) -> StudentOutput`.

- [ ] **Step 1: Pin a CUDA/PyTorch-compatible FlashAttention 2 release**

Use the latest FA2 release that builds against the repository's exact PyTorch/CUDA pair, excluding
FA3 packages. Update `pyproject.toml` and mechanically regenerate `uv.lock`. Installation or build
failure terminates this task; do not substitute SDPA.

- [ ] **Step 2: Write failing structural tests**

```python
def test_tied_embedding_and_parameter_count():
    model = Project01Student(StudentArchitecture(), attention_impl=fake_varlen_attention)
    assert model.lm_head.weight is model.embedding.weight
    assert model.embedding.weight.requires_grad
    assert sum(p.numel() for p in model.parameters()) == 103_513_743


def test_layer_pattern_and_output_scale():
    model = Project01Student(StudentArchitecture(), attention_impl=fake_varlen_attention)
    assert [block.attention_kind for block in model.blocks] == [
        "sliding", "sliding", "full",
    ] * 5
    assert all(block.layer_output_scale.shape == torch.Size([]) for block in model.blocks)
    assert all(block.layer_output_scale.item() == 1.0 for block in model.blocks)
```

Recompute and correct the single exact parameter-count assertion if the implemented
teacher-compatible norm count changes it; record the resulting count in the foundation document
in Task 8. Do not add padding parameters to force a round number.

- [ ] **Step 3: Run the structural tests and verify failure**

Run: `.venv/bin/python -m pytest tests/test_project01_student_model.py -q`

Expected: import or missing-class failure.

- [ ] **Step 4: Implement RMSNorm, teacher-compatible RoPE, gated FFN, and blocks**

```python
class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().square().mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(variance + self.eps) * self.weight.float()).to(x.dtype)


class GatedFFN(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.gate(x), approximate="tanh") * self.up(x))
```

Implement local RoPE base 10,000 with full-head rotary dimensions and full-attention RoPE base
1,000,000 with 25% rotary dimensions. Implement Q/K learned RMSNorm, V scale-free RMSNorm,
attention scale 1.0, teacher-order pre/post RMSNorms, residual additions, and the trainable scalar
layer-output scale.

- [ ] **Step 5: Implement FA2 varlen attention with injected test seam**

```python
@dataclasses.dataclass(frozen=True)
class VarlenAttentionMetadata:
    cu_seqlens: torch.Tensor
    max_seqlen: int


def _flash_attn_varlen(q, k, v, meta, window_size):
    return flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=meta.cu_seqlens,
        cu_seqlens_k=meta.cu_seqlens,
        max_seqlen_q=meta.max_seqlen,
        max_seqlen_k=meta.max_seqlen,
        causal=True,
        softmax_scale=1.0,
        window_size=window_size,
    )
```

Sliding layers pass `(1023, 0)` and full layers pass `(-1, -1)`. Validate CUDA placement, BF16
dtype, monotonic `cu_seqlens`, final cumulative length, and max sequence length before calling FA2.

- [ ] **Step 6: Implement tied head, layer taps, initialization, and dtype assertions**

Return all 15 mapped hidden tensors and final logits only when requested. Apply final RMSNorm before
the layer-15 target and LM head. Initialize the exact matrices from the design, set FFN down to
zero, and expose `assert_bf16_training_state(model)`.

- [ ] **Step 7: Run model tests and a CUDA FA2 smoke test**

Run: `.venv/bin/python -m pytest tests/test_project01_student_model.py -q`

Expected: CPU structural tests and CUDA FA2 smoke pass; a missing or incompatible FA2 install is a
hard failure.

- [ ] **Step 8: Commit the student model**

```bash
git add pyproject.toml uv.lock project01_student_model.py tests/test_project01_student_model.py
git commit -m "feat: add Project01 BF16 student model"
```

---

### Task 3: Hidden and output knowledge-distillation losses

**Files:**
- Create: `project01_student_loss.py`
- Create: `tests/test_project01_student_loss.py`

**Interfaces:**
- Produces: `DistillationLossOutput`, `hidden_channel_ce(...)`, `output_logit_kd(...)`, and `project01_distillation_loss(...)`.
- Consumes: 15 teacher projected tensors, 15 student hidden tensors, teacher/student logits, and a single real-position mask.

- [ ] **Step 1: Write failing mathematical tests**

```python
def test_hidden_loss_is_layer_mean_and_keeps_special_positions():
    mask = torch.tensor([True, True, False])
    teacher = {2 * i: torch.randn(3, 768) for i in range(1, 16)}
    student = {i: torch.randn(3, 768, requires_grad=True) for i in range(1, 16)}
    result = hidden_channel_ce(teacher, student, mask)
    expected = torch.stack(result.per_layer).mean()
    torch.testing.assert_close(result.mean, expected)


def test_total_loss_has_fixed_convex_weights():
    out = combine_losses(torch.tensor(4.0), torch.tensor(2.0))
    torch.testing.assert_close(out, torch.tensor(3.8))
```

Add tests proving output KD equals manual soft-target CE at temperature 1, final positions remain
included, all-masked inputs fail, non-finite targets fail, and gradients reach the tied embedding.

- [ ] **Step 2: Run tests and verify failure**

Run: `.venv/bin/python -m pytest tests/test_project01_student_loss.py -q`

Expected: missing-module failure.

- [ ] **Step 3: Implement FP32 loss computation and metrics**

```python
def output_logit_kd(teacher_logits, student_logits, valid_mask):
    _validate_finite("teacher_logits", teacher_logits)
    _validate_finite("student_logits", student_logits)
    teacher_prob = torch.softmax(teacher_logits.float(), dim=-1)
    student_log_prob = torch.log_softmax(student_logits.float(), dim=-1)
    per_position = -(teacher_prob * student_log_prob).sum(dim=-1)
    return per_position[valid_mask].mean()


def combine_losses(hidden_ce, output_kd):
    return hidden_ce.mul(0.9).add(output_kd, alpha=0.1)
```

Return detached teacher/student entropy and top-1 agreement for logging. Validate the exact layer
key sets `{2,4,...,30}` and `{1,2,...,15}`.

- [ ] **Step 4: Run loss tests**

Run: `.venv/bin/python -m pytest tests/test_project01_student_loss.py -q`

Expected: all tests pass.

- [ ] **Step 5: Commit losses**

```bash
git add project01_student_loss.py tests/test_project01_student_loss.py
git commit -m "feat: add Project01 hidden and output KD losses"
```

---

### Task 4: Exact 8K teacher output head and numeric parity gate

**Files:**
- Modify: `gguf_reader.py`
- Create: `project01_teacher_logits.py`
- Modify: `llama_cpp_gemma4_teacher.py`
- Modify: `tests/test_llama_cpp_gemma4_teacher.py`
- Create: `tests/test_project01_teacher_logits.py`

**Interfaces:**
- Produces: `load_selected_teacher_embedding(gguf_path, new_to_gemma, device) -> torch.Tensor`, `teacher_logits_8k(final_hidden, selected_embedding) -> torch.Tensor`, and `gate_teacher_logits_8k(...) -> TeacherLogitParityReport`.
- Consumes: GGUF `token_embd.weight`, final layer-30 FP32 hidden capture, and tokenizer mappings.

- [ ] **Step 1: Write failing selected-row and mapping tests**

```python
def test_mapping_artifacts_are_exact_partial_inverses():
    new_to_gemma = np.load(TOKENIZER_DIR / "new_to_gemma.npy")
    gemma_to_new = np.asarray(json.loads((TOKENIZER_DIR / "gemma_to_new.json").read_text()))
    assert new_to_gemma.shape == (8000,)
    assert gemma_to_new.shape == (262144,)
    np.testing.assert_array_equal(gemma_to_new[new_to_gemma], np.arange(8000))
    assert np.count_nonzero(gemma_to_new == -1) == 254144


def test_direct_logits_equal_full_gather_for_dense_fixture():
    hidden = torch.randn(7, 11)
    embedding = torch.randn(19, 11)
    mapping = torch.tensor([0, 3, 7, 18])
    direct = hidden @ embedding[mapping].T
    gathered = (hidden @ embedding.T)[:, mapping]
    torch.testing.assert_close(direct, gathered)
```

- [ ] **Step 2: Run tests and verify missing interfaces**

Run: `.venv/bin/python -m pytest tests/test_project01_teacher_logits.py -q`

Expected: missing-module failure.

- [ ] **Step 3: Add row-selective Q6_K reading**

Add `GGUFReader.read_tensor_rows(name, row_indices, *, dtype)` for two-dimensional tensors whose
row element count is divisible by the quantization block size. Seek and decode only the requested
contiguous row payloads. Reject duplicate/out-of-range rows, unsupported quantization, misaligned
row sizes, and non-2D tensors. Test selected Q6_K rows against `read_tensor(...)[indices]` on a
small fixture generated from known blocks.

- [ ] **Step 4: Implement the frozen selected teacher embedding and softcap**

```python
def teacher_logits_8k(final_hidden, selected_embedding):
    if final_hidden.dtype != torch.float32 or selected_embedding.dtype != torch.float32:
        raise TypeError("teacher final hidden and selected embedding must be FP32")
    logits = final_hidden @ selected_embedding.T
    return torch.tanh(logits / 30.0) * 30.0
```

Load exactly `token_embd.weight[new_to_gemma]`, transfer it once to CUDA, mark it immutable, and
hash its bytes plus the GGUF and mapping hashes.

- [ ] **Step 5: Extend teacher result contracts**

Change `LlamaCppDistillationBuffers` to expose the final layer-30 hidden tensor explicitly while
preserving the layer dictionary. Remove the stale error text claiming all logits are forbidden;
continue forbidding CPU/NumPy hidden transport and arbitrary full-vocabulary distillation output.

- [ ] **Step 6: Add a real CUDA parity gate**

For fixed short prompts, obtain llama.cpp full logits at the final row, gather `new_to_gemma`, and
compare against `teacher_logits_8k` computed from the captured final hidden. Record max absolute
error, RMSE, top-20 overlap, and argmax agreement. Fix the tolerance from the observed Q6_K CUDA
numeric path in the checked-in gate baseline; exceeding it exits nonzero.

- [ ] **Step 7: Run unit and CUDA parity tests**

Run: `.venv/bin/python -m pytest tests/test_project01_teacher_logits.py tests/test_llama_cpp_gemma4_teacher.py -q`

Expected: all tests pass and no hidden tensor reaches host memory.

- [ ] **Step 8: Commit teacher output KD support**

```bash
git add gguf_reader.py project01_teacher_logits.py llama_cpp_gemma4_teacher.py tests/test_project01_teacher_logits.py tests/test_llama_cpp_gemma4_teacher.py
git commit -m "feat: expose exact 8K teacher logits"
```

---

### Task 5: Deterministic raw and reasoning training data

**Files:**
- Create: `project01_student_data.py`
- Create: `tests/test_project01_student_data.py`
- Modify: `project01_reasoning_trajectories.py`
- Modify: `materialize_project01_teacher_reasoning_trajectories.py`
- Modify: `tests/test_project01_reasoning_trajectories.py`

**Interfaces:**
- Produces: `LogicalSequence`, `StudentPhysicalBatch`, `RawTrainingStream`, `ReasoningTrainingStream`, and `pack_student_batch(...) -> StudentPhysicalBatch`.
- Consumes: tokenizer mappings, local parquet shards, materialized reasoning shards, and `TrainingProfile`.

- [ ] **Step 1: Write failing deterministic packing tests**

```python
def test_raw_sequence_uses_bos_and_discards_tail():
    seq = build_raw_training_sequence("x" * 5000, fake_tokenizer, mapping)
    assert seq.student_ids[0] == fake_tokenizer.bos_id()
    assert len(seq.student_ids) == 2048
    assert seq.positions.tolist() == list(range(2048))


def test_packed_sequences_restart_positions_and_never_cross():
    batch = pack_student_batch([sequence([2, 4, 5]), sequence([2, 7])], max_tokens=8)
    assert batch.positions.tolist() == [0, 1, 2, 0, 1]
    assert batch.cu_seqlens.tolist() == [0, 3, 5]
    assert batch.valid_loss_mask.tolist() == [True] * 5
```

Add exact-budget tests proving the last complete logical sequence remains in attention context and
positions past the remaining profile budget are false in `valid_loss_mask`.

- [ ] **Step 2: Run tests and verify failure**

Run: `.venv/bin/python -m pytest tests/test_project01_student_data.py -q`

Expected: missing-module failure.

- [ ] **Step 3: Implement raw source quotas and traversal**

Reuse `SOURCE_WEIGHTS` and `allocate_token_quotas` from `build_project01_tokenizer.py`. Implement
row-group-striped traversal exactly as the tokenizer builder. Advance the profile budget with the
established ordinary non-padding, non-special eligible-position count; retain special positions in
the loss mask when they occur before the exact budget cutoff. Reject missing shards, source labels
outside the six known sources, exhausted quotas, and physical-order regressions.

- [ ] **Step 4: Implement reasoning shard traversal**

Validate the published manifest and every shard hash. Preserve complete stored `student_ids`,
rebuild teacher IDs with `new_to_gemma`, and continue deterministically from the manifest cursor
for the 10B profile. Reject malformed special boundaries, trajectories over 131,072 tokens,
duplicate physical rows, and any attempted rewind.

- [ ] **Step 5: Make long reasoning materialization profile-driven and resumable**

Replace the obsolete 50M-only module constants with an explicit checked-in profile input. The
100M and 350M profiles validate that the existing reservoir has at least their requested 50M eligible
positions. The 10B profile resumes at the published next physical row and byte offset and extends
the reservoir to exactly 1,428,571,429 eligible student positions without rewinding or repeating a
prompt. Materialization remains a separate explicit command; the trainer refuses to start when
the published capacity is short and never launches generation automatically.

Add tests that resume from a small two-shard fixture, preserve all prior shard hashes, publish only
new shard indices, and stop at the exact requested eligible-position budget while keeping the last
accepted trajectory complete.

- [ ] **Step 6: Implement physical varlen packing**

Pack at most 64 raw documents or as many complete reasoning trajectories as fit under 131,072
tokens. Produce CUDA-ready flat IDs, positions, sequence IDs, `cu_seqlens`, maximum logical length,
and valid-loss mask. Never split a logical sequence and never add padding between sequences.

- [ ] **Step 7: Run data tests**

Run: `.venv/bin/python -m pytest tests/test_project01_student_data.py tests/test_project01_reasoning_trajectories.py -q`

Expected: all tests pass with byte-identical repeated traversals.

- [ ] **Step 8: Commit deterministic data code**

```bash
git add project01_student_data.py project01_reasoning_trajectories.py materialize_project01_teacher_reasoning_trajectories.py tests/test_project01_student_data.py tests/test_project01_reasoning_trajectories.py
git commit -m "feat: add deterministic student training streams"
```

---

### Task 6: Atomic checkpoints and structured metrics

**Files:**
- Create: `project01_student_checkpoint.py`
- Create: `tests/test_project01_student_checkpoint.py`

**Interfaces:**
- Produces: `TrainingCursor`, `CheckpointState`, `save_checkpoint_atomic(...)`, `load_checkpoint_strict(...)`, and `JsonlMetricWriter`.
- Consumes: model/optimizer/scheduler states, data cursor, profile, and provenance hashes.

- [ ] **Step 1: Write failing round-trip and corruption tests**

```python
def test_checkpoint_round_trip_preserves_bf16_adam_state(tmp_path):
    save_checkpoint_atomic(tmp_path / "step.pt", state)
    loaded = load_checkpoint_strict(tmp_path / "step.pt", expected_provenance)
    assert loaded.global_tokens == state.global_tokens
    assert all(t.dtype == torch.bfloat16 for t in loaded.optimizer_tensors())


def test_stale_temporary_checkpoint_is_fatal(tmp_path):
    (tmp_path / "step.pt.tmp").write_bytes(b"partial")
    with pytest.raises(FileExistsError, match="stale checkpoint temporary"):
        save_checkpoint_atomic(tmp_path / "step.pt", state)
```

- [ ] **Step 2: Run tests and verify failure**

Run: `.venv/bin/python -m pytest tests/test_project01_student_checkpoint.py -q`

Expected: missing-module failure.

- [ ] **Step 3: Implement atomic checkpoint publication and strict resume**

Write a same-directory temporary file with exclusive creation, flush and `fsync`, then
`os.replace`. Store model, AdamW state, scheduler counters, exact raw/reasoning cursor, phase,
profile, hashes, and software versions. Validate all keys, dtypes, shapes, and hashes before
returning a loaded state.

- [ ] **Step 4: Implement JSONL metrics and BF16 update probes**

```python
def changed_fraction(before: torch.Tensor, after: torch.Tensor) -> float:
    if before.dtype != torch.bfloat16 or after.dtype != torch.bfloat16:
        raise TypeError("BF16 update probe received a non-BF16 tensor")
    return float((before != after).float().mean().item())
```

Write one sorted JSON object per step, flush immediately, and fail on unknown/non-finite numeric
fields. Track fixed representative slices from embedding, attention, FFN, and RMSNorm. Three
consecutive all-zero updates raise `RuntimeError`.

- [ ] **Step 5: Run checkpoint tests**

Run: `.venv/bin/python -m pytest tests/test_project01_student_checkpoint.py -q`

Expected: all tests pass.

- [ ] **Step 6: Commit checkpoint and logging support**

```bash
git add project01_student_checkpoint.py tests/test_project01_student_checkpoint.py
git commit -m "feat: add strict student checkpoints and metrics"
```

---

### Task 7: Trainer, compile gates, VRAM gate, and phase transition

**Files:**
- Create: `train_project01_student.py`
- Create: `tests/test_train_project01_student.py`
- Create: `tests/integration_project01_student_cuda.py`

**Interfaces:**
- Produces: `build_optimizer`, `TokenCosineScheduler`, `collect_teacher_targets`, `train_one_batch`, `run_pretraining_gates`, and CLI `main()`.
- Consumes: all interfaces from Tasks 1--6.

- [ ] **Step 1: Write failing optimizer and scheduler tests**

```python
def test_scheduler_is_global_and_phase_transparent():
    scheduler = TokenCosineScheduler(total_tokens=100_000_000, warmup_fraction=0.02,
                                     peak_lr=3e-4, final_lr_fraction=0.1)
    before = scheduler.lr_at(49_999_999)
    after = scheduler.lr_at(50_000_000)
    assert abs(after - before) < 1e-10


def test_adam_state_is_bf16_after_first_step():
    model = tiny_bf16_student()
    optimizer = build_optimizer(model)
    run_tiny_step(model, optimizer)
    for state in optimizer.state.values():
        assert state["exp_avg"].dtype == torch.bfloat16
        assert state["exp_avg_sq"].dtype == torch.bfloat16
```

- [ ] **Step 2: Run tests and verify failure**

Run: `.venv/bin/python -m pytest tests/test_train_project01_student.py -q`

Expected: missing-module failure.

- [ ] **Step 3: Implement optimizer, schedule, and compile contract**

Use vanilla `torch.optim.AdamW` with LR `3e-4`, betas `(0.9, 0.95)`, epsilon `1e-8`, weight decay
`0.01`, and global grad norm `1.0`. Compile exactly with backend `inductor`, mode `default`,
`fullgraph=True`, and `dynamic=True`. Turn graph breaks and recompile-limit exhaustion into fatal
errors; never catch them to retry eager.

- [ ] **Step 4: Implement teacher target collection and one batch**

```python
def train_one_batch(runtime, batch):
    teacher_targets = collect_teacher_targets(runtime.teacher, batch)
    student_output = runtime.compiled_student(batch.student_ids, batch.attention_metadata)
    losses = project01_distillation_loss(
        teacher_targets.projected_hidden,
        student_output.layer_hidden,
        teacher_targets.logits_8k,
        student_output.logits,
        batch.valid_loss_mask,
    )
    losses.total.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(runtime.student.parameters(), 1.0)
    runtime.optimizer.step()
    runtime.optimizer.zero_grad(set_to_none=True)
    return losses, grad_norm
```

Teacher targets remain detached FP32 CUDA tensors. Verify exact token/position/sequence identity
between teacher and student calls. Free batch-local tensors explicitly after metrics are recorded.

- [ ] **Step 5: Implement hard gates**

Run, in order: provenance, mapping, teacher-logit parity, short eager/compiled output-and-gradient
parity, FA2 isolation, BF16 optimizer update, and one complete 128K teacher/student/backward/AdamW
VRAM gate. Save a JSON gate report. Any failure exits before opening a training metrics file.

- [ ] **Step 6: Implement raw-then-reasoning loop and atomic phase checkpoint**

Use actual valid-loss-mask counts to advance the scheduler. At the exact raw budget, save the
immutable raw-end checkpoint, switch the deterministic data stream, and continue with unchanged
optimizer/scheduler/global counters. Save rolling checkpoints at the profile interval and an
immutable reasoning-end checkpoint at completion.

- [ ] **Step 7: Run trainer unit tests**

Run: `.venv/bin/python -m pytest tests/test_train_project01_student.py -q`

Expected: all CPU/fake-runtime tests pass.

- [ ] **Step 8: Run the explicit CUDA integration gate without starting training**

Run: `.venv/bin/python tests/integration_project01_student_cuda.py --profile configs/project01_student_100m.json --gate-only`

Expected: short parity and one 128K step pass; the process exits after writing the gate report and
does not create a formal training checkpoint.

- [ ] **Step 9: Commit trainer and gates**

```bash
git add train_project01_student.py tests/test_train_project01_student.py tests/integration_project01_student_cuda.py
git commit -m "feat: add gated Project01 student trainer"
```

---

### Task 8: Fixed 100-prompt evaluation, report PNG, and foundation documentation

**Files:**
- Create: `evaluate_project01_student.py`
- Create: `tests/test_evaluate_project01_student.py`
- Modify: `docs/project01_foundation_model.md`
- Modify: `.gitignore`

**Interfaces:**
- Produces: fixed evaluation JSON, generated-text JSONL, and a training/evaluation PNG.
- Consumes: final local checkpoint, `prompts/gemma4_26b_a4b_100.jsonl`, metrics JSONL, teacher runtime, tokenizer, and PCA artifact.

- [ ] **Step 1: Write failing evaluation report tests**

```python
def test_report_requires_hidden_output_and_generation_sections(tmp_path):
    report = build_evaluation_report(fake_records())
    assert set(report) >= {
        "layer_hidden_ce", "output_kd", "teacher_entropy", "student_entropy",
        "top_k_overlap", "termination_rate", "generation_records",
    }
    write_report_atomic(tmp_path / "report.json", report)
    assert json.loads((tmp_path / "report.json").read_text()) == report
```

- [ ] **Step 2: Run tests and verify failure**

Run: `.venv/bin/python -m pytest tests/test_evaluate_project01_student.py -q`

Expected: missing-module failure.

- [ ] **Step 3: Implement fixed evaluation and generation**

Replay the same serialized teacher trajectories through teacher and student to measure all 15
hidden losses and 8K output KD. Generate autoregressively from the student with the 8K tokenizer;
record token IDs, decoded text, reasoning/channel/turn/EOG markers, natural termination, length,
and non-finite counts. Do not auto-launch another profile based on the result.

- [ ] **Step 4: Implement the summary PNG**

Render raw/reasoning boundary, total/hidden/output losses, all layer losses, LR, gradient norm,
BF16 update fraction, top-1 agreement, throughput, VRAM, and evaluation termination/top-k metrics.
Use fixed labels and fail if required JSONL columns are missing.

- [ ] **Step 5: Replace stale foundation-document statements**

Update `docs/project01_foundation_model.md` to match the approved spec: three profiles, 128K varlen
packing, BF16 Adam state, FA2, tied trainable head, special tokens in distillation, direct 8K
teacher-logit KD, `0.9/0.1` loss, raw-then-reasoning phases, router deferred, strict config files,
and current PCA artifacts. Remove conflicting 350M-only, hidden-only, FP32 optimizer, environment
variable, and `uv run` language.

- [ ] **Step 6: Update ignore rules for generated runtime outputs**

Ignore student rolling checkpoints, metrics JSONL, generated evaluation text, reports, and compile
scratch outputs while preserving checked-in config, tests, source, fixed prompt input, and DVC
metadata. Verify with `git status --short --ignored` on representative paths.

- [ ] **Step 7: Run the complete non-training verification suite**

Run:

```bash
.venv/bin/python -m pytest tests/test_project01_student_config.py tests/test_project01_student_model.py tests/test_project01_student_loss.py tests/test_project01_teacher_logits.py tests/test_project01_student_data.py tests/test_project01_student_checkpoint.py tests/test_train_project01_student.py tests/test_evaluate_project01_student.py tests/test_llama_cpp_gemma4_teacher.py -q
```

Expected: all tests pass.

- [ ] **Step 8: Review the final diff and commit documentation/evaluation**

```bash
git diff --check
git status --short
git add evaluate_project01_student.py tests/test_evaluate_project01_student.py docs/project01_foundation_model.md .gitignore
git commit -m "docs: finalize Project01 student distillation workflow"
```

Do not push or start the 100M training job without an explicit user request after this plan has
been implemented and the gate report has been reviewed.
