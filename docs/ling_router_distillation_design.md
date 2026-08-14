# Ling Router 蒸馏设计

日期：2026-08-13
状态：当前 canonical 设计已批准

## 目标

构建一套可复用的 router 蒸馏系统。初始 expert 可以严格输出零，同时 student 仍能逼近
teacher。后续研究将利用 router 和 expert 槽位探索 plasticity。

当前阶段以本文档、canonical config 和保留测试定义 Ling 合同。顶层 Python 源码尚未完成
全部合同实现；任何不符合项都必须显式失败，禁止通过兼容字段、fallback 或 skip 隐藏。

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
`BailingMoeV3ForCausalLM`。模型、revision、runtime commit、权重精度、计算 dtype、设备或执行
路径不符合精确合同时必须立即报错。禁止自动 fallback。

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
`g_proj`、`dense`。KDA 和 MLA 必须由真实 module/state path 实现，字符串标签不能替代物理结构。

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

## 公共训练不变量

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

## 当前阶段源码边界

当前阶段的 canonical design、config 和 retained tests 已固定；顶层 Python 源码不属于本阶段的
编辑范围。测试以 assertion failure 精确表达尚未实现的 Ling 行为。collection error、import
error、fixture error、silent skip 和兼容性 fallback 都不构成有效验收结果。

后续源码实现必须直接满足本文档中的 teacher、tokenizer、student、supervision、checkpoint 和
训练不变量。实现不得放宽模型身份、runtime pin、FP8 权重、BF16 compute、indexed
safetensors、冻结参数、target layout、profile、schema generation 或发布顺序。

## 抽象验收标准

1. Teacher model、revision、runtime branch/commit、结构、raw config、权重精度和计算 dtype 与本文
   精确一致；任一漂移都立即失败。
2. Tokenizer、role marker、EOG、thinking 开关和 generation prompt 由同一个官方 renderer 实现，
   training 与 OOB token prefix 可直接验证一致。
3. Student 物理结构为十二个 block 和三组 `[KDA,KDA,KDA,MLA]`，KDA/MLA state、forward path、
   frozen vocabulary、final norm 与 router tap 均可执行验证。
4. 十二个 router-input target 与一个 pre-final output target 的 layer、shape、dtype、量化和等权
   loss 合同全部满足。
5. Phase 1 profile、token schedule、rolling checkpoint、cursor、provenance、publication schema、
   resume 和 periodic evaluation 保持公共训练不变量。
6. 所有 loader、validator、训练入口、checkpoint writer、evaluation publisher 和 generation path
   对缺失依赖、非法 schema、非有限值、设备不满足及不支持路径执行 loud fatal failure。
7. retained suite 必须可以完整收集并按顶层测试方法分类；任何 error、skip 或隐式兼容路径都使
   验收失败。
