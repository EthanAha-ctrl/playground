# Ling 非源码清理实施计划

> **供 agentic worker 使用：** 必须逐任务使用 `superpowers:subagent-driven-development`
>（推荐）或 `superpowers:executing-plans`。所有步骤使用 checkbox 跟踪。

**目标：** 把 `docs/`、`artifacts/`、`configs/`、`tests/` 从退役的 Gemma 4 系统迁移到已批准的 Ling teacher / Ling student 合同，同时保持顶层源码完全不变。

**架构：** 先用唯一 canonical JSON 固化 Ling 合同，再按公共机制、student 合同、target 存储、训练控制和 vLLM runtime 五组迁移测试。最后删除 7 个退役测试、9.5 GiB 旧 artifacts 和 legacy docs；保留测试可以因源码尚未迁移而明确失败，但 collection error、资源缺失、skip 和 fallback 一律无效。

**技术栈：** Python 3.10、`unittest`、PyTorch、PyArrow、JSON、Git、InclusionAI vLLM fork。

## 全局约束

- 本阶段只允许修改或删除 `docs/`、`artifacts/`、`configs/`、`tests/`。
- 禁止修改顶层 `*.py`、`.gitmodules`、`.gitignore`、环境、cache 和 `reference/`。
- teacher 固定为 `inclusionAI/Ling-3.0-tiny-fp8` revision `94219734724fb6be94c2d5574333b499cf8cb632`。
- runtime 固定为 `inclusionAI/vllm-ling-v3` branch `ling_3_0` commit `92c1041123ddd8b40ae6faf7eafabac71a4c0b34`。
- 仅接受官方 FP8 权重与 `BailingMoeV3ForCausalLM`；BF16、INT4、GGUF、upstream vLLM、CPU offload 和 fallback 必须显式失败。
- teacher 固定 24 layers、hidden width 1,536、vocabulary 157,184、context 131,072、6 组 `[KDA,KDA,KDA,MLA]`、128 routed experts、每 token top-8 与 1 shared expert。
- student 固定 12 blocks、hidden width 1,536、vocabulary 157,184、context 131,072、`[KDA,KDA,KDA,MLA] × 3`。
- router teacher layers 固定为 `2,4,6,8,10,12,14,16,18,20,22,24`；final target 固定为 teacher layer 24 的 pre-final-normalization output。
- input embedding 与 LM head 是两张独立、冻结、从 teacher checkpoint 精确加载的表。
- Phase 1 固定 1,870,000,000 eligible tokens；rolling checkpoint 固定每 10,000,000 eligible tokens。
- 本计划文件仅是执行工作台。最后一个文档清理任务会删除它，Git 历史保留执行依据；最终 `docs/` 只留下 `docs/ling_router_distillation_design.md`。
- 所有错误必须 loud fail。禁止 silent compatibility field、silent skip、自动降级和吞掉子进程失败。

## 文件责任映射

- `configs/project01_student_phase1.json`：唯一 machine-readable Ling Phase 1 合同。
- `tests/test_project01_student_config.py`：canonical config 的完整 key、值和拒错合同。
- `tests/test_project01_student_data.py`：structured corpus、resume cursor、packing、sequence isolation、exact budget 与有序读取。
- `tests/test_project01_student_generation.py`：Ling chat template、EOG、context exhaustion、new-token cap 和可见 decode。
- `tests/test_project01_eval_logits.py`、`tests/test_evaluate_project01_student.py`、`tests/test_project01_periodic_eval.py`：固定 prompt 评估、metric schema 与原子发布。
- `tests/test_project01_student_model.py`、`tests/test_project01_student_loss.py`、`tests/test_project01_frozen_vocabulary.py`：12-block student、13 点等权 loss 与两张冻结 vocabulary 表。
- `tests/test_project01_teacher_target_fp8.py`、`tests/test_project01_teacher_target_parquet.py`：FP8 E4M3FN + BF16 row scale 与 12+1 target 存储。
- `tests/test_project01_student_checkpoint.py`、`tests/test_train_project01_student.py`、`tests/integration_project01_short_resume_cuda.py`：10M checkpoint、resume、optimizer、scheduler、signal 与 CUDA continuity。
- `tests/test_smoke_vllm_fp8_hidden.py`、`tests/test_vllm_runtime_contract.py`、`tests/integration_project01_teacher_target_fp8_cuda.py`：Ling FP8 teacher runtime 与 target collection。
- `tests/test_run_project01_student_100m.py`、`tests/integration_project01_student_cuda.py`：单一 Phase 1 controller 与 CUDA gate entry point。

---

### Task 1：建立唯一 Ling Phase 1 配置

**文件：**

- 修改：`configs/project01_student_phase1.json`
- 删除：`configs/project01_student_100m.json`
- 删除：`configs/project01_student_350m.json`
- 删除：`configs/project01_student_10b.json`
- 修改：`tests/test_project01_student_config.py`

**接口：**

- 输入：已批准的 teacher、student、supervision 和 schedule 常量。
- 输出：唯一 JSON config；下一阶段源码必须实现 strict parser 来消费这组 exact keys。

- [ ] **Step 1：把 canonical config 改成精确 Ling schema**

`configs/project01_student_phase1.json` 写成：

```json
{
  "teacher": {
    "model": "inclusionAI/Ling-3.0-tiny-fp8",
    "revision": "94219734724fb6be94c2d5574333b499cf8cb632",
    "model_class": "BailingMoeV3ForCausalLM",
    "runtime_repository": "https://github.com/inclusionAI/vllm-ling-v3.git",
    "runtime_branch": "ling_3_0",
    "runtime_commit": "92c1041123ddd8b40ae6faf7eafabac71a4c0b34",
    "weight_precision": "fp8"
  },
  "architecture": {
    "layers": 12,
    "hidden_size": 1536,
    "vocab_size": 157184,
    "max_context_tokens": 131072,
    "attention_pattern": ["KDA", "KDA", "KDA", "MLA"],
    "attention_groups": 3,
    "tie_word_embeddings": false
  },
  "supervision": {
    "router_teacher_layers": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24],
    "router_student_blocks": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    "final_output_teacher_layer": 24,
    "router_capture": "pre_post_attention_layernorm_residual",
    "final_output_capture": "pre_final_normalization"
  },
  "vocabulary": {
    "input_embedding": "teacher_checkpoint",
    "lm_head": "teacher_checkpoint",
    "tables_independent": true,
    "frozen": true
  },
  "loss": {
    "hidden_objective": "router_input_2to1_aux_output_mse_cosine_v1",
    "mse_weight": 0.5,
    "cosine_weight": 0.5,
    "alignment_count": 13,
    "dtype": "float32"
  },
  "optimizer": {
    "name": "AdamW",
    "peak_lr": 0.0003,
    "betas": [0.9, 0.95],
    "eps": 1e-8,
    "weight_decay": 0.01,
    "grad_clip_norm": 1.0,
    "moment_dtype": "bfloat16"
  },
  "schedule": {
    "eligible_tokens": 1870000000,
    "rolling_checkpoint_tokens": 10000000,
    "warmup_fraction": 0.02,
    "final_lr_fraction": 0.1
  },
  "paths": {
    "structured_corpus": "/mnt/s8t/dataset-corpus/jingyaogong/minimind_dataset/sft_t2t.jsonl"
  }
}
```

- [ ] **Step 2：删除三个 legacy profile**

删除 `100m`、`350m`、`10b` JSON；随后运行：

```bash
find configs -maxdepth 1 -type f -name '*.json' -print
```

预期只输出 `configs/project01_student_phase1.json`。

- [ ] **Step 3：把 config tests 改成 Ling executable contract**

在 `tests/test_project01_student_config.py` 中：

- 保留 unknown key、missing key、wrong optimizer、noninteger 和 worker-bound 等 loud-fail 思路；删掉 phase2/phase3 worker 合同，因为 canonical config 已无 deferred pipeline。
- 把 legacy profile loop 改为断言三个文件都不存在。
- 用 `json.loads()` 直接验证上述 exact root keys，确保旧 parser 不兼容时测试仍可 collection。
- 新增 `test_canonical_ling_teacher_is_fully_pinned_fp8_only`，逐项断言 model、revision、class、repository、branch、commit、precision。
- 新增 `test_canonical_student_is_twelve_block_three_to_one_hybrid`，断言 12、1536、157184、131072、pattern、groups 与 untied tables。
- 新增 `test_canonical_supervision_is_twelve_router_targets_plus_t24_final`，断言两组 1..12 / 2..24 映射、capture strings 与 alignment count 13。
- 保留 1.87B schedule 与 10M checkpoint 断言。
- 删除 `teacher_gguf`、`tokenizer_model`、`reasoning_corpus`、`reasoning_tokens` 和四路径 runtime contract 的所有断言。
- 调用旧 `load_student_config()` 的测试必须期待明确 schema rejection；禁止通过添加旧字段使其 pass。

- [ ] **Step 4：验证 JSON 与 red-test 质量**

运行：

```bash
python -m json.tool configs/project01_student_phase1.json
python -m unittest tests.test_project01_student_config -v
```

预期 JSON command exit 0。测试允许 assertion failure 或旧 parser 的明确 `ValueError`；不允许 import error、JSON error、missing fixture 或 skip。

- [ ] **Step 5：提交配置迁移**

```bash
git add configs tests/test_project01_student_config.py
git commit -m "config: replace Gemma profiles with Ling phase1"
```

---

### Task 2：迁移 structured data、OOB generation 与离线评估测试

**文件：**

- 修改：`tests/test_project01_student_data.py`
- 修改：`tests/test_project01_student_generation.py`
- 保留不改：`tests/test_project01_eval_logits.py`
- 修改：`tests/test_evaluate_project01_student.py`

**接口：**

- 输入：Ling tokenizer/chat-template 行为，固定 OOB prompt IDs，Phase 1 structured stream。
- 输出：不依赖本地 GGUF、SentencePiece 模型或 reasoning manifest 的纯测试 fixtures。

- [ ] **Step 1：清除 data tests 的 Gemma/deferred 语义**

在 `tests/test_project01_student_data.py` 中：

- 将 `FakeGemmaTokenizer` 重命名为 `FakeLingTokenizer`，保留 deterministic identity-like encode 与 chat-template 可观测性。
- 将 fixture 字段 `prompt_gemma_ids`、`generated_gemma_ids` 改成 model-neutral `prompt_ids`、`generated_ids`。
- 保留 physical-row resume、EOF、malformed role order、tool sample skip、overlength count、position restart、sequence isolation、exact-budget masking、smallest bucket、64-slot static pack、parallel failure propagation、out-of-order completion/in-order yield。
- 删除 `route_reasoning_sequences` import 及其 long deferral、deferred row ordering、reasoning shard/manifest 专属测试。
- 删除 `phase="reasoning"` 和 `long_reasoning` fixtures；统一使用 `phase="phase1"`。
- 保留“输入中的私有 reasoning 字段不会泄漏进训练文本”测试，把名字改成 `test_private_reasoning_fields_are_not_rendered`。

- [ ] **Step 2：用 hermetic Ling tokenizer fixture 重写 generation tests**

在 `tests/test_project01_student_generation.py` 中：

- 删除 `sentencepiece`、`GGUFReader`、`TOKENIZER_PATH`、`TEACHER_GGUF` 和 `setUpClass` 的磁盘模型读取。
- 定义 `FakeLingTokenizer`，固定 `eos_token_id=3`、`eog_token_id=4`，提供 `apply_chat_template(messages, tokenize, add_generation_prompt)`、`decode(ids, skip_special_tokens)` 和可预测 token IDs。
- 固定 chat template 输出包含 system/user/assistant role boundary；训练 fixture 与 OOB fixture 必须调用同一方法并逐 token 相等。
- 保留 EOG stop、131072 context exhaustion、精确 16 new tokens、special-token stripping、空模板 fatal。
- 将 checkpoint 名称断言从 `pre_final_norm` 迁移为 model-neutral rolling Phase 1 checkpoint。

- [ ] **Step 3：保持 logits 数学测试 model-neutral**

重新运行 `tests/test_project01_eval_logits.py`，确认 softcap entropy、top-1、prompt order、duplicate/unknown prompt rejection 继续通过。该文件已审计为 model-neutral，本任务不改内容。

- [ ] **Step 4：移除 evaluate tests 的三阶段 phase 名称**

在 `tests/test_evaluate_project01_student.py` 中，把 `short_structured` / `long_reasoning` 组合改为统一 `phase1`；保留 TensorBoard entropy/top1、report schema、原子拒绝覆盖、固定 PNG columns 与 mixed hidden-objective rejection。

- [ ] **Step 5：运行该组测试并审计输出**

```bash
python -m unittest \
  tests.test_project01_student_data \
  tests.test_project01_student_generation \
  tests.test_project01_eval_logits \
  tests.test_evaluate_project01_student -v
```

预期公共算法测试 pass；Ling template/phase/schema 断言可明确 fail。任何真实 tokenizer/teacher 文件缺失、import error 或 skip 都必须先修测试 fixture。

- [ ] **Step 6：提交公共数据与 OOB 合同**

```bash
git add tests/test_project01_student_data.py tests/test_project01_student_generation.py tests/test_project01_eval_logits.py tests/test_evaluate_project01_student.py
git commit -m "test: migrate reusable data and OOB contracts to Ling"
```

---

### Task 3：迁移 student model、loss 与冻结 vocabulary 测试

**文件：**

- 修改：`tests/test_project01_student_model.py`
- 修改：`tests/test_project01_student_loss.py`
- 修改：`tests/test_project01_frozen_vocabulary.py`
- 保留不改：`tests/integration_project01_student_cuda.py`

**接口：**

- 输入：12-block `[KDA,KDA,KDA,MLA] × 3`、12 router taps、T24 final、两张 untied frozen tables。
- 输出：下一阶段 student implementation 的明确 red contract。
- future loader 固定签名：
  `load_frozen_teacher_vocabulary(checkpoint_path: Path, architecture: StudentArchitecture, *, device: torch.device | str) -> FrozenVocabularyWeights`。
- `FrozenVocabularyWeights` 固定字段：`input_embedding: torch.Tensor`、`lm_head: torch.Tensor`、`final_norm: torch.Tensor`。

- [ ] **Step 1：把 model tests 从 15-block 改成 12-block hybrid**

在 `tests/test_project01_student_model.py` 中：

- `tiny_architecture()` 默认 layers 改为 12，并显式带 pattern `("KDA","KDA","KDA","MLA")` 与 groups 3 的期望。
- 删除 `forward_prefix14` / forbidden block 15 测试。
- 将 uniform 15-block test 改为 `test_student_has_twelve_blocks_with_three_to_one_kda_mla_pattern`，期望物理 attention kinds 为 `K,K,K,M,K,K,K,M,K,K,K,M`。
- 删除 block 15 与 block 1 FFN 同构测试；保留每个 block FFN down projection 初始全零、其他矩阵非零。
- 保留 router input 位于 attention residual 之后、FFN norm 之前的数学位置测试。
- forward output keys 改为 `1..12`，final output shape 不变；禁止 block 13 tap。
- 生产参数计数测试只断言两张 vocabulary 表不计入 trainable parameters，不再写死 Gemma 参数总数。
- 保留 CUDA/BF16、kind-specific attention dispatch、metadata validation、checkpoint gradients 与 fatal shape checks。

- [ ] **Step 2：把 loss tests 改为 12+1 等权**

在 `tests/test_project01_student_loss.py` 中：

- 测试名改为 `test_direct_alignment_weights_all_thirteen_supervision_points_equally`。
- teacher keys 使用 `(2,4,...,24)`，student keys 使用 `(1,...,12)`。
- `per_router_mse` 与 `per_router_cosine_loss` 长度断言改为 12。
- 构造 12 个 router alignment 加 1 个 final alignment，手算 `total = sum(each_alignment) / 13`。
- 保留每一有效 position（含 special token）有 gradient、FP8 chunked/direct 一致、wrong key/shape/mask/nonfinite loud fail。

- [ ] **Step 3：用 checkpoint fixture 重写冻结 vocabulary tests**

在 `tests/test_project01_frozen_vocabulary.py` 中：

- 删除 `struct`、NumPy GGUF writer、`GGUF` magic 与单表 `token_embd.weight` fixture。
- 用 `torch.save()` 生成只含 `model.embed_tokens.weight`、`lm_head.weight`、`model.norm.weight` 的 tiny checkpoint。
- 通过 module import + `getattr(module, "load_frozen_teacher_vocabulary", None)` 获取上述固定 loader；如果 loader 尚不存在，用 `self.fail("Ling checkpoint frozen-vocabulary loader is missing")` 明确进入 red state，禁止顶层 `from ... import` 造成 collection error。
- 断言 embedding 与 LM head 都是 BF16、`requires_grad=False`、shape 相同但 storage/data pointer 独立。
- 断言不同数值能够同时保留，证明没有 tie。
- 分别覆盖 embedding wrong shape、LM-head wrong shape、missing table、NaN/Inf 与意外 dtype loud fail。
- 保留 final norm 冻结加载测试，但来源改为同一 checkpoint。

- [ ] **Step 4：确认 student CUDA entry point 不含旧模型合同**

重新运行 `tests/integration_project01_student_cuda.py --help`，确认仍只暴露 `--profile`、mandatory `--gate-only` 和 report path。该文件已审计为 model-neutral，本任务不改内容。

- [ ] **Step 5：运行 student 合同测试**

```bash
python -m unittest \
  tests.test_project01_student_model \
  tests.test_project01_student_loss \
  tests.test_project01_frozen_vocabulary -v
python tests/integration_project01_student_cuda.py --help
```

预期 12-block、13-alignment、双表 loader 测试明确 fail，公共数学与 CLI parse 测试 pass；不允许 collection error。

- [ ] **Step 6：提交 student red contract**

```bash
git add tests/test_project01_student_model.py tests/test_project01_student_loss.py tests/test_project01_frozen_vocabulary.py tests/integration_project01_student_cuda.py
git commit -m "test: define twelve-block Ling student contract"
```

---

### Task 4：迁移 FP8 target、Parquet 与 periodic-eval schema

**文件：**

- 保留不改：`tests/test_project01_teacher_target_fp8.py`
- 修改：`tests/test_project01_teacher_target_parquet.py`
- 修改：`tests/test_project01_periodic_eval.py`

**接口：**

- 输入：12 个 width-1536 router target 加 1 个 width-1536 final target。
- 输出：`scaled_fp8_e4m3fn_bf16_per_row_router12_final1_1536_v5` target schema 与 model-neutral eval metrics。

- [ ] **Step 1：保持 FP8 primitive 测试独立**

重新运行 `tests/test_project01_teacher_target_fp8.py`，确认 chunked finite validation、E4M3FN values、每行一个 BF16 scale、zero-row unit scale、round-trip tolerance、dtype/shape/nonfinite rejection 继续通过。该文件已审计为 model-neutral，本任务不改内容。

- [ ] **Step 2：把 Parquet fixture 改为 12+1 × 1536**

在 `tests/test_project01_teacher_target_parquet.py` 中：

- 所有 `(token_count, 2816)` 改为 `(token_count, 1536)`。
- codec string 精确改为 `scaled_fp8_e4m3fn_bf16_per_row_router12_final1_1536_v5`。
- router map 只含偶数 layers 2..24；final target 独立存储。
- 删除 `deferred_manifest_sha256` 及 expected counterpart；provenance 改为 `teacher_model_revision` 和 `runtime_commit` 两个固定 hash。
- 保留 detached CPU ownership、manifest hash 一次、prefetch in-order yield、临时文件不可见、raw FP8/BF16 round-trip、单个 uncompressed nondictionary row group、stale temp/corruption/reordered/unlisted shard fatal。

- [ ] **Step 3：把 periodic metrics 的最后 router 改为 layer 24**

在 `tests/test_project01_periodic_eval.py` 中：

- metrics keys 从 layer 2..30 改成 layer 2..24。
- 把 `router_teacher_layer_30_*` 的聚合断言改成 `router_teacher_layer_24_*`，并从 fixture 重算期望均值。
- 保留 10M milestones anchored at global zero、严格递增 JSONL、atomic trim、固定 prompt aggregate、checkpoint→eval→TensorBoard→history 发布顺序、evaluation failure propagation、stop deferral。

- [ ] **Step 4：运行 target/storage/eval tests**

```bash
python -m unittest \
  tests.test_project01_teacher_target_fp8 \
  tests.test_project01_teacher_target_parquet \
  tests.test_project01_periodic_eval -v
```

预期 FP8 primitive 与公共 publication 测试 pass；旧 15-router schema 相关源码产生明确 failure。禁止 schema mismatch 被 fallback 接受。

- [ ] **Step 5：提交 target schema 迁移**

```bash
git add tests/test_project01_teacher_target_fp8.py tests/test_project01_teacher_target_parquet.py tests/test_project01_periodic_eval.py
git commit -m "test: migrate teacher targets to Ling twelve-router schema"
```

---

### Task 5：迁移 checkpoint、training 与 controller 公共测试

**文件：**

- 修改：`tests/test_project01_student_checkpoint.py`
- 修改：`tests/test_train_project01_student.py`
- 修改：`tests/test_run_project01_student_100m.py`
- 修改：`tests/integration_project01_short_resume_cuda.py`

**接口：**

- 输入：单阶段 1.87B Phase 1、10M rolling checkpoint、12+1 targets。
- 输出：无 reasoning/deferred/H100 stage orchestration 的训练控制合同。

- [ ] **Step 1：清理 checkpoint tests 的 phase2/phase3 状态**

在 `tests/test_project01_student_checkpoint.py` 中：

- profile 固定 `ling_phase1`；cursor 只含 Phase 1 global tokens、eligible tokens、structured physical row。
- provenance 把 `teacher_gguf_sha256` 改为固定 `teacher_model_revision` 与 `runtime_commit`。
- 删除 long phase、reasoning cursor、manifest hash、three-zero deferred update 专属测试。
- 保留 strict schema、atomic rolling replacement、10M boundary、complete-budget rejection、scheduler fields、BF16 Adam round-trip、stale temp fatal、provenance mismatch、pending gradients fatal、metric finite/schema checks、TensorBoard token step、purge boundary 与 partial-eval replay。

- [ ] **Step 2：把 training tests 改为单 Phase 1 与 12+1 target**

在 `tests/test_train_project01_student.py` 中：

- 删除 `reasoning_physical_row`、long phase、deferred manifest、phase2/phase3 source inspection。
- 删除 `_require_xformers_cutlass` import 和 `test_xformers_cutlass_dependency_is_exact_and_available`；它只验证退役 Gemma student 的 xFormers 0.0.35 runtime，不为 Ling 创建替代测试。
- 保留 exact resume、metrics trim、10M monotonic threshold、stop deferral、second signal abort、global scheduler、EOF completion、token-weighted accumulation、frozen optimizer exclusion、static buckets 与 CLI default。
- 将 layer30 router/final distinct test 改为 teacher layer 24 router-input 与 layer 24 pre-final-normalization output distinct。
- target fixture 改成 12 router + final、width 1536、scaled FP8。
- `StudentArchitecture(layers=15, ...)` 改成 12-block Ling test fixture。
- source inspection 只允许检查“没有 PCA/output KD/deferred pipeline”；旧源码未迁移时用明确 assertion failure 报告残留 symbol。

- [ ] **Step 3：把 controller tests 收敛到一个 Phase 1 子进程**

在 `tests/test_run_project01_student_100m.py` 中：

- 保留文件名以避免本阶段改顶层入口；测试语义改为 canonical Phase 1 controller。
- 删除 `--include-deferred-h100-stages`、all-stages、continuation reuse 与 stage-order tests。
- 保留 canonical config default、resume forwarding、已有目录/中断子进程、非零 child 立即停止、fixed venv Python。
- 新增断言 controller 只启动一个 Phase 1 training command，child failure 后没有第二命令和 fallback。

- [ ] **Step 4：把 CUDA resume gate metadata 改为 Ling Phase 1**

在 `tests/integration_project01_short_resume_cuda.py` 中：

- phase 改为 `phase1`，profile 改为 `ling_phase1`。
- 删除 reasoning cursor field；provenance 加 model revision/runtime commit。
- 保留 CUDA mandatory、BF16 Adam moments、显存释放为零、model exact restore、第二 optimizer step 改参、metric trim 与 atomic checkpoint。

- [ ] **Step 5：运行 checkpoint/training/controller tests**

```bash
python -m unittest \
  tests.test_project01_student_checkpoint \
  tests.test_train_project01_student \
  tests.test_run_project01_student_100m -v
python tests/integration_project01_short_resume_cuda.py --help
```

预期公共 checkpoint/optimizer/signal tests pass；新 cursor 与 12+1 source contract 明确 fail。CUDA gate这里只验证 CLI collection；正式 CUDA 执行留到源码迁移阶段。

- [ ] **Step 6：提交训练控制迁移**

```bash
git add tests/test_project01_student_checkpoint.py tests/test_train_project01_student.py tests/test_run_project01_student_100m.py tests/integration_project01_short_resume_cuda.py
git commit -m "test: retain Ling phase1 checkpoint and training contracts"
```

---

### Task 6：迁移 InclusionAI vLLM FP8 runtime 测试

**文件：**

- 修改：`tests/test_smoke_vllm_fp8_hidden.py`
- 修改：`tests/test_vllm_runtime_contract.py`
- 修改：`tests/integration_project01_teacher_target_fp8_cuda.py`

**接口：**

- 输入：pinned InclusionAI fork、官方 Ling FP8 model、12 router captures 与 T24 final capture。
- 输出：未来 runtime adapter/installer 的严格 red contract；测试自身不下载模型、不安装环境。
- installer 固定签名：`build_install_command(python: Path) -> list[str]`。
- runtime validator 固定签名：`validate_runtime(payload: Mapping[str, object]) -> None`。
- engine builder 固定签名：`build_engine_kwargs(model: str, revision: str) -> dict[str, object]`。

- [ ] **Step 1：把 smoke metadata 改成 Ling config**

在 `tests/test_smoke_vllm_fp8_hidden.py` 中：

- `valid_fp8_config()` 改为 hidden 1536、24 layers、model type `bailing_hybrid`、config class `BailingMoeV3Config`、architectures `["BailingMoeV3ForCausalLM"]`、vocab 157184、untied embeddings、6 组 KDA/KDA/KDA/MLA、128 routed experts、top-8、1 shared expert，以及官方 FP8 quantization（`quant_method="fp8"`、`fmt="e4m3"`、`scale_fmt="ue8m0"`、`activation_scheme="dynamic"`、`weight_block_size=[128, 128]`）。
- engine kwargs 必须包含 pinned model/revision、`dtype="bfloat16"`、`quantization="fp8"`、`trust_remote_code=True`，且 `cpu_offload_gb=0`。
- 删除 upstream v0.26 API 与旧 896-width compressed-tensors W8A8 kernel 名断言。
- 新增 BF16/INT4/GGUF/错误 model class/错误 revision 均 fatal 的 cases。
- hidden artifact shape 改为 selected 13 targets × token count × 1536；router layer IDs 必须 2..24 且 final capture 独立。

- [ ] **Step 2：把 installer/runtime contract 改为 pinned fork 覆盖安装**

在 `tests/test_vllm_runtime_contract.py` 中：

- 删除 `.gitmodules`、upstream URL、tag `v0.26.0`、`.venv-vllm` 与 RTX 6000 Ada 专属断言。
- installer 期望命令精确使用 `.venv/bin/python` 与 `git+https://github.com/inclusionAI/vllm-ling-v3.git@92c1041123ddd8b40ae6faf7eafabac71a4c0b34`。
- runtime validation 断言 import 的 vLLM 源路径/metadata 对应 pinned commit，CUDA available，model class registered，官方 FP8 path enabled。
- invalid cases覆盖 upstream package、错误 commit、CPU、INT4、GGUF 和 silent fallback flag。
- 继续用 module import + `getattr` 让缺少未来接口变成明确 test failure，禁止 collection error。

- [ ] **Step 3：把 CUDA target collector fake teacher 改成 runtime-neutral Ling adapter**

在 `tests/integration_project01_teacher_target_fp8_cuda.py` 中：

- 删除 `llama_cpp_gemma4_teacher.LlamaCppDistillationBuffers` import。
- 在测试内定义 frozen dataclass `TeacherDistillationTargets(router_inputs, final_output)`，避免依赖已退役 runtime。
- hidden width 改为 1536，token IDs modulo 157184，phase 改为 `phase1`。
- fake teacher 必须收到 router layers 2..24 与 final layer 24 的独立 capture 请求。
- encoded target 数量断言为 13，继续验证 FP8 values、BF16 scales、non-inference storage 与 FP32 临时 tensor 释放。

- [ ] **Step 4：运行 runtime contract tests**

```bash
python -m unittest \
  tests.test_smoke_vllm_fp8_hidden \
  tests.test_vllm_runtime_contract -v
python -m unittest tests.integration_project01_teacher_target_fp8_cuda -v
```

预期前两组对未迁移 runtime helper 产生明确 failures。CUDA 不可用必须 fatal；若当前机器无 CUDA，记录这一条 fatal，禁止改成 skip。

- [ ] **Step 5：提交 runtime 测试迁移**

```bash
git add tests/test_smoke_vllm_fp8_hidden.py tests/test_vllm_runtime_contract.py tests/integration_project01_teacher_target_fp8_cuda.py
git commit -m "test: pin Ling FP8 runtime contract"
```

---

### Task 7：删除已批准的退役测试与全部旧 artifacts

**文件：**

- 删除：`tests/integration_llama_cpp_streaming.py`
- 删除：`tests/integration_project01_three_stage_cuda.py`
- 删除：`tests/test_llama_cpp_gemma4_teacher.py`
- 删除：`tests/test_project01_deferred_long.py`
- 删除：`tests/test_project01_gguf_parity.py`
- 删除：`tests/test_project01_hybrid_tail_diagnostic.py`
- 删除：`tests/test_project01_student_gguf.py`
- 删除：`tests/__pycache__/`
- 删除：`artifacts/project01/`

**接口：**

- 输入：用户批准的精确 7-file 删除清单与已审计的 9.5 GiB artifact target。
- 输出：19 个保留测试文件；无 Gemma 训练产物。

- [ ] **Step 1：删除前再次解析精确 targets**

```bash
du -sh artifacts/project01
find artifacts/project01 -maxdepth 3 -type f -printf '%p\t%s bytes\n' | sort
```

预期 target 精确为 `artifacts/project01`，总量约 9.5 GiB；其中包括约 6.67 GB GGUF、3.42 GB rolling checkpoint 与 59.6 MB cached wheel。若路径或内容与此审计显著不同，立即停止并报告。

- [ ] **Step 2：删除 7 个退役测试和 bytecode cache**

使用 `apply_patch` 删除 7 个 tracked test 文件；显式删除 `tests/__pycache__`。随后运行：

```bash
find tests -maxdepth 1 -type f -name '*.py' -print | sort
```

预期精确输出 19 个保留文件。

- [ ] **Step 3：删除旧 artifacts**

删除精确路径 `artifacts/project01/`，不使用 glob、变量或上级目录。该目录中的 ignored 大文件不会由 Git 恢复；执行前一项审计就是最后 gate。

- [ ] **Step 4：验证已删除内容完全消失**

```bash
test ! -e artifacts/project01
test ! -e tests/__pycache__
for f in \
  tests/integration_llama_cpp_streaming.py \
  tests/integration_project01_three_stage_cuda.py \
  tests/test_llama_cpp_gemma4_teacher.py \
  tests/test_project01_deferred_long.py \
  tests/test_project01_gguf_parity.py \
  tests/test_project01_hybrid_tail_diagnostic.py \
  tests/test_project01_student_gguf.py; do test ! -e "$f"; done
```

预期所有命令 exit 0。

- [ ] **Step 5：提交可追踪删除**

```bash
git add -u artifacts tests
git commit -m "chore: remove retired Gemma tests and artifacts"
```

---

### Task 8：删除 legacy docs，执行最终边界验证

**文件：**

- 保留：`docs/ling_router_distillation_design.md`
- 删除：`docs/` 下其他全部文件，包括本实施计划。

**接口：**

- 输入：已完成的 config/test/artifact cleanup。
- 输出：最终非源码清理 commit 与可审计验证报告。

- [ ] **Step 1：验证 19 个测试文件的静态禁词与计数**

```bash
test "$(find tests -maxdepth 1 -type f -name '*.py' | wc -l)" -eq 19
if rg -n 'llama_cpp|Gemma|gemma|GGUF teacher|tokenizer_gemma4|2_816|2816|262_144|262144|layer_30|layer30|router15|fifteen|15-block|v0\.26\.0|three_stage|deferred_manifest' tests; then exit 1; fi
```

预期 count 为 19，`rg` 无输出。signal number 15 等无关字面量若被 broad pattern 误伤，只能收窄 pattern，禁止删除有效 signal 测试。

- [ ] **Step 2：验证 config、artifact 与源码边界**

```bash
test "$(find configs -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 1
test -f configs/project01_student_phase1.json
test ! -e artifacts/project01
git diff --name-only 5c1e264..HEAD | awk '!/^(docs|artifacts|configs|tests)\// { print; bad=1 } END { exit bad }'
```

预期无越界 path 输出。`5c1e264` 是 canonical Ling design 首次提交，清理阶段从该边界开始审计。

- [ ] **Step 3：运行 19 个保留测试并分类结果**

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/integration_project01_student_cuda.py --help
python tests/integration_project01_short_resume_cuda.py --help
python -m unittest tests.integration_project01_teacher_target_fp8_cuda -v
```

逐条分类：

- PASS：公共机制仍被当前源码满足。
- FAIL：断言消息明确指出缺少 Ling config、12-block、12+1 target、双冻结表或 pinned runtime。
- ERROR：只接受被测函数主动抛出的预期 loud-fail exception；import/collection、fixture、文件缺失和依赖下载 error 必须修测试。
- SKIP：数量必须为 0。

两个 CLI integration 文件必须成功显示 help。teacher-target CUDA integration 必须真实运行；CUDA 不可用会产生 fatal error，必须如实报告，禁止改成 skip。

把实际 PASS/FAIL/ERROR/SKIP 数量写进 commit message body 或最终交付说明，禁止声称全绿。

- [ ] **Step 4：删除 legacy docs 和本计划**

使用 `apply_patch` 删除 `docs/ling_router_distillation_design.md` 以外的 tracked 文档。删除后运行：

```bash
find docs -type f -print
```

预期只输出 `docs/ling_router_distillation_design.md`。

- [ ] **Step 5：执行最终 Git 与格式验证**

```bash
git diff --check
git status --short
git diff --name-only 5c1e264..HEAD
```

检查所有变更都位于四个允许目录，且没有未预期 untracked/modified 文件。

- [ ] **Step 6：提交最终文档清理**

```bash
git add -u docs
git commit -m "docs: retire legacy Gemma design history"
```

- [ ] **Step 7：提交后重新验证最终 tree**

```bash
git status --short
find docs -type f -print
find configs -maxdepth 1 -type f -print
find tests -maxdepth 1 -type f -name '*.py' -print | sort
test ! -e artifacts/project01
```

预期工作区干净、1 个 doc、1 个 config、19 个 tests、0 个 `artifacts/project01`。测试仍处于有意且可解释的 Ling red state，等待下一阶段源码迁移。
