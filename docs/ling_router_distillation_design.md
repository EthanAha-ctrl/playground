# Ling Router 蒸馏设计

日期：2026-08-13
状态：设计已批准；先迁移非源码部分，再实现源码

## 目标

构建一套可复用的 router 蒸馏系统。初始 expert 可以严格输出零，同时 student 仍能逼近
teacher。后续研究将利用 router 和 expert 槽位探索 plasticity。

Gemma 4、llama.cpp、GGUF teacher loader、hybrid teacher-tail 实验以及 deferred 三阶段
pipeline 全部退役。Git 历史是这些设计的唯一存档。

当前顶层 Python 源码仍实现已经退役的系统。在源码迁移完成前，它不符合本文档定义，
禁止把它当作当前设计运行。

## Teacher 合同

唯一 teacher：

```text
model:     inclusionAI/Ling-3.0-tiny-fp8
revision:  94219734724fb6be94c2d5574333b499cf8cb632
runtime:   inclusionAI/vllm-ling-v3
branch:    ling_3_0
commit:    92c1041123ddd8b40ae6faf7eafabac71a4c0b34
precision: 官方 FP8 权重
```

runtime 必须通过固定 commit 的 InclusionAI vLLM fork 加载
`BailingMoeV3ForCausalLM`。加载 BF16、INT4、GGUF、upstream vLLM、Transformers eager、
CPU offload 或其他模型时立即报错。禁止自动 fallback。

官方 raw config 的身份字段固定为 `model_type=bailing_hybrid`、
`config_class=BailingMoeV3Config`、`architecture=BailingMoeV3ForCausalLM`。
权重精度固定为 FP8；BF16 权重必须拒绝。计算和 activation path 固定为
`torch_dtype=bfloat16`，因此 BF16 compute 是强制要求。FP8 权重与 BF16 compute 是两个独立
维度，任何一项漂移都必须立即报错。

相关 teacher 结构：

```text
vocabulary:               157,184
hidden width:             1,536
layers:                   24
attention group:          [KDA, KDA, KDA, MLA]
attention groups:         6
native context:           131,072
routed experts:           128
selected routed experts:  每个 token 选择 8 个
shared experts:           1
tie_word_embeddings:      false
```

量化字段精确固定为：

```text
quant_method:       fp8
fmt:                e4m3
scale_fmt:          ue8m0
activation_scheme:  dynamic
weight_block_size:  [128, 128]
```

每四层为一个 attention group，`layer_group_size=4`，物理顺序固定为
`[KDA, KDA, KDA, MLA]`。KDA 是 linear/delta-attention path，其 raw-config 字段为
`short_conv_kernel_size=4`、`head_dim=128`、`num_attention_heads=16`、
`no_kda_lora=true`、`kda_safe_gate=true`、`kda_lower_bound=-5`；其状态必须精确包含
`q_proj`、`k_proj`、`v_proj`、`q_conv1d`、`k_conv1d`、`v_conv1d`、`A_log`、
`f_proj`、`dt_bias`、`b_proj`、`g_proj`、`o_norm`、`o_proj`。

MLA 是 latent-attention path，其 raw-config 字段为 `q_lora_rank=256`、
`kv_lora_rank=512`、`qk_nope_head_dim=128`、`qk_rope_head_dim=64`、
`qk_head_dim=192`、`v_head_dim=128`、
`gated_attention_proj_granularity_type=head_wise`；其状态必须精确包含 `q_a_proj`、
`q_a_layernorm`、`q_b_proj`、`kv_a_proj_with_mqa`、`kv_a_layernorm`、`kv_b_proj`、
`g_proj`、`dense`。KDA 和 MLA 不允许通过旧 GQA attention 接口或字符串标签伪装。

input embedding 和 LM head 是两张独立冻结表。两者都必须从 teacher checkpoint 精确加载，
并且不得进入 optimizer。

teacher vocabulary/final norm 只允许从 indexed safetensors checkpoint directory 加载。生产
checkpoint 由 `model.safetensors.index.json` 与 32 个 safetensors shards 组成；index 的官方
映射键为 `model.word_embeddings.weight`、`lm_head.weight`、`model.norm.weight`。index 不含
自定义 digest 字段。loader 必须逐项验证 index schema、分片存在性、key、shape、dtype、有限值
和独立 frozen storage；任何缺失或损坏必须立即报错。

## Tokenizer 与 renderer 合同

EOG/EOS token 固定为 `<|role_end|>`，token id 固定为 `156895`。三个角色标记精确为
`<role>SYSTEM</role>`、`<role>HUMAN</role>`、`<role>ASSISTANT</role>`。训练和 OOB generation
必须共享 tokenizer 的同一个 `apply_chat_template` renderer，并显式传递
`tokenize=true`、`enable_thinking=false`；训练传 `add_generation_prompt=false`，OOB 传
`add_generation_prompt=true`。

OOB generation suffix 精确为 `<role>ASSISTANT</role>\n<think></think>`。assistant training
message 在可见内容之前精确插入 `\n<think></think>`。完整训练 turn 以 EOG 结束；visible
decode 必须去除 role/EOG special tokens。空 template、独立 Jinja renderer 或独立 encode path
均为 fatal error。

## Student 合同

Student 保留 teacher tokenizer、vocabulary、hidden width 和 hybrid-attention 周期。深度压缩
通过完整 attention group 数量从六组减到三组实现：

```text
student blocks:     12
student attention:  [KDA, KDA, KDA, MLA] × 3
hidden width:       1,536
vocabulary:         157,184
maximum context:    131,072
```

每个 student block 逼近连续两个 teacher block：

```text
student S1  逼近 teacher (T1,  T2)
student S2  逼近 teacher (T3,  T4)
...
student S12 逼近 teacher (T23, T24)
```

Student block 的 attention 类型只由 student 的 3:1 KDA/MLA pattern 决定。它与提供 target
的偶数 teacher layer 无需使用相同 attention 类型。

## Supervision 合同

十二个 router-input target 对应以下 teacher layer：

```text
2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24
```

Student block `i` 与 teacher layer `2i` 的 router input 对齐。router input 的精确定义是：
incoming residual 与 attention output 的数学和，在 `post_attention_layernorm` 之前捕获。
它是原始、尚未归一化的 residual；经过该 norm 后进入 teacher 的 MoE/router 路径。

Student block 12 的 output 还要与 teacher layer 24 在 model-wide final normalization 之前的
output 对齐。这个 final-output target 负责训练最后一个 student block 的 post-router 变换。

loss 延续现有 FP32 raw-MSE 加 cosine-alignment 语义。十二个 router target 和一个
final-output target 权重完全相同：

```text
alignment(x, y) = 0.5 * raw_mse(x, y) + 0.5 * cosine_loss(x, y)
total = (sum(router_alignments) + final_output_alignment) / 13
```

Teacher target 使用 FP8 E4M3FN value 编码，每行配一个 BF16 scale。量化、序列化和解码
必须拒绝错误 dtype、错误 shape、非有限值、残留临时文件、schema drift 和 digest mismatch。

## 迁移后继续保留的训练不变量

- 唯一 production profile 是 `ling_phase1`。
- Ling checkpoint、cursor、provenance 和 publication schema generation 固定为 `7`。
- canonical Phase 1 schedule 是 1,870,000,000 eligible tokens。
- rolling checkpoint 以 global token zero 为锚点，每 10,000,000 eligible tokens 发布一次。
- rolling checkpoint 唯一 filename 是 `phase1-rolling.pt`。
- checkpoint 原子替换 rolling path，并完整包含 model、optimizer、scheduler、cursor、
  elapsed time、provenance 和 software version state。
- resume 精确恢复 token、optimizer step、physical row、metric history 和 TensorBoard purge
  boundary。
- packed document 各自从 position zero 开始，document 之间禁止跨界 attention。
- exact-budget masking 保留完整 context，只屏蔽超过预算的 loss position。
- 固定 OOB prompts 与训练使用同一套 Ling chat-template contract。
- generation 只允许因 EOG token、context exhaustion 或精确 new-token cap 停止。
- periodic evaluation 按 checkpoint、evaluation、TensorBoard、JSONL history 的顺序发布；
  任一步失败都必须传播。
- 冻结参数与两张冻结 vocabulary 表永远不得进入 optimizer。
- CUDA kernel 缺失、OOM、非有限 tensor、model/runtime mismatch 和不支持的执行路径均为
  fatal error。

## 非源码清理

### 文档

删除 `docs/` 下此前存在的全部 Markdown。清理后本文档是唯一 canonical document。
working tree 中不保留 legacy archive。

### Artifacts

完整删除 `artifacts/project01/`，包括旧 GGUF output、checkpoint、metrics、TensorBoard event、
OOB generation、gate workspace 和 cached wheel。这些 artifact 全部由退役的 Gemma 系统产生，
无法初始化或验证 Ling 系统。

### 配置

删除 `100m`、`350m` 和 `10b` 三个 legacy profile。重写唯一的 canonical Phase 1 config，
固定 Ling teacher、12-block student、十二个 router target、两张独立冻结 vocabulary 表、
1.87B-token schedule 和 10M-token rolling interval。

本阶段保持顶层源码不变，因此旧源码可以拒绝重写后的 config。禁止为了兼容旧源码加入
silent compatibility field。

### 删除的测试

仅删除用途与退役 runtime、format、architecture 或 pipeline 无法分离的测试：

```text
tests/integration_llama_cpp_streaming.py
tests/integration_project01_three_stage_cuda.py
tests/test_llama_cpp_gemma4_teacher.py
tests/test_project01_deferred_long.py
tests/test_project01_gguf_parity.py
tests/test_project01_hybrid_tail_diagnostic.py
tests/test_project01_student_gguf.py
```

删除全部 `tests/__pycache__` artifact。

### 保留并迁移的测试

保留其余十九个测试文件。跨模型行为继续存在，模型相关 fixture 和常量改为 Ling contract：

- checkpoint、resume、10M milestone、TensorBoard purge、metric history 和 signal behavior 保留；
- OOB prompt construction、template parity、EOG stopping、context exhaustion 和精确 token cap
  保留；
- structured-stream validation、packing、sequence isolation、exact-budget masking 和有序并行读取
  保留；
- FP8 target quantization，以及 Parquet publication、hashing、prefetch ordering 和 corruption
  detection 保留；
- optimizer exclusion、token-weighted accumulation、scheduler、MSE/cosine metrics 和 fatal
  error propagation 保留；
- student-model assertion 改为十二个 `[KDA,KDA,KDA,MLA] × 3` block 和十二个 router tap；
- frozen-vocabulary assertion 从一张 GGUF embedding 改为两张独立冻结 checkpoint table；
- vLLM assertion 从 upstream v0.26 改为固定 commit 的 InclusionAI fork 和官方 Ling FP8 model；
- teacher-target shape 从 width 2,816、十五个 router 改为 width 1,536、十二个 router。

迁移后的测试预期会在未修改的顶层源码上失败。这个 red state 是下一阶段源码迁移的
executable contract。测试必须因为缺少明确的 Ling behavior 而失败；import error、fixture
缺失和 silent skip 都不算有效的 red test。

## 清理阶段验收标准

满足以下全部条件后，清理阶段才算完成：

1. `docs/` 只包含本文档。
2. `artifacts/project01/` 已不存在。
3. config 只剩 canonical Ling Phase 1 config。
4. 七个退役测试文件和全部 Python bytecode cache 已不存在。
5. 十九个保留测试文件仍覆盖公共行为，并且不含 llama.cpp、GGUF teacher、Gemma tokenizer、
   15-block、width-2,816 或 teacher-layer-30 contract。
6. 本阶段 Git 变更只涉及 `docs/`、`artifacts/`、`configs/` 和 `tests/`。
7. 运行保留测试后，只允许出现由未迁移源码导致的明确 Ling-contract failure。
   unexpected pass、collection error、fixture 缺失导致的 skip 和 fallback 均为 fatal。
