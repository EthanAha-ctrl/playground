## 1. Corpus

model: 100M-class backbone
sanity train tokens: 350M
full first train tokens: 10B
dataset recipe: SmolLM2-135M style, single-stage high-quality mix

直接使用已经下载的官方 `EleutherAI/SmolLM2-135M-10B`，不重建或重新混合 corpus：

```text
dataset: EleutherAI/SmolLM2-135M-10B
split: train
local data: /mnt/s8t/dataset-corpus/EleutherAI/SmolLM2-135M-10B/data/train-*.parquet
shards: 85 / 85
documents: 10,058,156
parquet bytes: 25,564,441,952
columns: text, source
```

本地 85 个 shard 已逐文件通过 SHA-256 清单验证，全部 parquet footer 可读，首、中、末
shard 的实际记录可读。本项目以该官方 10B release 作为唯一 raw corpus，不再维护另一份
source-mix 配方。

官方数据集名称中的 `10B` 使用发布方的 token 计数。Project01 的 `350M` 和 `10B` 训练
预算统一使用最终 student tokenizer 计数。完成 8k tokenizer reduction 后，packer 必须按
student token count 精确停止；不得假设完整遍历一次 parquet 恰好等于 10B student tokens。

## 2. Tokenizer

使用 Gemma 4 tokenizer 的英文高频子集，不重新训练 tokenizer。
保留一个密集 student vocab：

```text
student_id: 0..N-1
new_to_gemma[student_id] = original_gemma_token_id
```

8k vocab

Tokenizer reduction 的频率统计预算固定为：

```text
350,000,000 Gemma teacher tokens
source: local EleutherAI/SmolLM2-135M-10B train split
implementation: build_project01_tokenizer.py
tokenizer runtime: official SentencePiece, CPU batched encode
sampling policy: smollm2-release-weights-striped-row-groups-v1
```

这里的 `350M` 按原始 Gemma tokenizer 计数。它与 sanity training 的 `350M student tokens`
是两个独立预算。

Source policy 没有随机数。权重直接使用该 release README 列出的 2.005T-token mixture，使用
Hamilton largest-remainder method 分配精确整数 quota：

```text
cosmopedia_v2:   weight=   30.0B ->   5,236,908 Gemma tokens
dclm_edu:        weight=1,065.6B -> 186,014,962 Gemma tokens
finemath:        weight=   34.0B ->   5,935,162 Gemma tokens
fineweb_edu:     weight=  710.4B -> 124,009,975 Gemma tokens
infimm_webmath:  weight=   40.0B ->   6,982,544 Gemma tokens
stack_edu:       weight=  125.0B ->  21,820,449 Gemma tokens
total:                            -> 350,000,000 Gemma tokens
```

Corpus traversal 固定为：验证 `train-00000-of-00085.parquet` 至
`train-00084-of-00085.parquet` 全部存在；先访问每个 shard 的 row group `0`，再访问每个
shard 的 row group `1`，依此类推；同一 row group 内保持 parquet 物理行顺序。每个 source
达到自己的 quota 后跳过该 source 的后续文档。最后一个文档只统计填满该 source quota 所需
的 token prefix。频率统计不添加 BOS/EOS。未知 source、缺 shard、schema 变化、quota 未填满
或最终总数不等于 `350,000,000` 都直接报错退出。

构建流程：

1. 从本地 parquet 按上述固定顺序和 source quota 读取文本。
2. 用 Gemma 4 tokenizer tokenize，并在累计达到 `350,000,000` Gemma tokens 时精确停止。
3. 统计原始 Gemma token 频率。
4. 强制保留 CONTROL、UNKNOWN、BYTE、除 `<unusedN>` 外的 USER_DEFINED pieces、单字符
   ASCII punctuation/digits，以及 newline/tab/`▁` whitespace pieces。
5. 永久排除 `<unusedN>`；其余 token 按频率降序补齐到 `8000`，同频时原 Gemma ID 小者优先。
6. Dense student ID 按原 Gemma ID 升序排列并生成裁剪后的 SentencePiece model。
7. 在固定 100-prompt 英文样本上报告 chars/token、bytes/token、byte-fallback rate，并验证
   每个 student piece 经 `new_to_gemma` 映射后与原 Gemma piece 完全一致。

固定产物目录：

```text
artifacts/project01/tokenizer/
  tokenizer.model
  tokenizer_config.json
  new_to_gemma.npy
  gemma_to_new.json
  report.json
```

整个目录通过同一文件系统内 rename 原子发布；目录已经存在时直接报错，不覆盖。正式命令：

```text
.venv/bin/python build_project01_tokenizer.py
```

路径或 CPU thread count 需要改变时只允许显式 CLI 参数；不读取环境变量。GPU tokenizer、
替代 tokenizer backend 和自动 fallback 均不实现。

Latest completed reduction：`350,000,000` tokens，`367,694` documents，`507` row groups，
`398.975` seconds，`877,247 token/s`。100-prompt evaluation 得到 `2.539528 chars/token`、
`2.539528 bytes/token`、`0` byte-fallback tokens。完整结果见
`artifacts/project01/tokenizer/report.json`。

蒸馏时不让 teacher 重新切文本。student 先用这个子集 tokenizer 得到 `student_input_ids`，再映射成 Gemma 原始 id 喂给 teacher：

```python
teacher_input_ids = new_to_gemma[student_input_ids]
```



## 3. Backbone Config

```text
num_hidden_layers: 15
hidden_size: 768
num_attention_heads: 12
num_key_value_heads: 6
head_dim: 64
intermediate_size: 2048
vocab_size: 8000
tie_word_embeddings: true
attention_bias: false
rms_norm_eps: 1e-6
hidden_act: gelu_pytorch_tanh
```

Attention Pattern

Gemma 4 uses a repeating hybrid attention pattern where full attention appears every 6 teacher layers. With a `30 -> 15` layer map, the student can use:

```text
[sliding, sliding, full] x 5
```

This maps teacher full-attention layers `6, 12, 18, 24, 30` to student layers `3, 6, 9, 12, 15`.


```text
sliding_window: 1024
pretrain_seq_len: 2048
```

## 4. Training Stages

- `num_attention_heads=12` and `num_key_value_heads=6` preserve the Gemma-style `2:1` GQA ratio.

```text
local sanity run:  100,000,000 student tokens
server run:        350,000,000 student tokens
full first run: 10,000,000,000 student tokens
objective:       prefill raw projected-hidden MSE + retained-vocabulary output KD
```

三个训练规模使用相同的 prefill distillation objective。训练 token budget 在 fixed-block packing
之后按有效 student token positions 计数。

## 5. Distillation Plan

蒸馏是本项目主线。

teacher 生产运行时使用本项目 wrapper 管理的 llama.cpp CUDA path。teacher 权重来源是官方 Gemma 4 26B A4B QAT Q4_0 GGUF：

```text
GGUF QAT Q4_0 weights
-> llama.cpp CUDA teacher runtime on RTX 6000 Ada
-> Project01 wrapper exposes teacher hidden buffers on CUDA
-> frozen teacher PCA projects 2816 -> 768 on CUDA
-> per-token raw MSE compares projected teacher and student hidden sequences
-> PyTorch W4A32 / WFP16A32 / W4ABF16 references guard numeric drift
-> student loss consumes CUDA tensors directly
```

Q4 model local paths:

```text
GGUF dir: /mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF
Q4 GGUF:  /mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf
mmproj:   /mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/mmproj-gemma-4-26B-A4B-it-QAT-BF16.gguf
LM Studio metadata: /home/admin/.lmstudio/hub/models/google/gemma-4-26b-a4b-qat
```

```python
for chunk in packed_token_blocks:
    teacher_buffers = []

    with no_grad():
        for microbatch in chunk:  # K microbatches, K starts at 4
            teacher_out = teacher_forward(microbatch)
            teacher_buffers.append(project_and_slice(teacher_out))

    for microbatch, teacher_buf in zip(chunk, teacher_buffers):
        student_out = student_forward(microbatch)
        pca_loss_mask = microbatch.loss_mask & ~microbatch.special_token_mask
        loss = distill_loss(student_out, teacher_buf, pca_loss_mask)
        loss.backward()

    optimizer.step()
    optimizer.zero_grad()
```

训练数据使用 fixed-size packed token blocks：

```text
sequence length: 2048
multiple samples concatenated into fixed blocks
loss_mask records valid training positions
shape stays fixed for compile / CUDA graph / allocator stability
```

允许样本通过 EOS / Gemma4 turn boundary 串接在同一个 packed block 中。若后续评估发现 cross-sample attention 污染明显，再引入 block-diagonal attention mask。

### Teacher reasoning trajectory corpus for the reasoning PCA stratum

`complete_reasoning` PCA stratum 使用独立的 instruction/reasoning prompt corpus，不从 raw
SmolLM2 pretraining documents 构造 prompt。唯一 prompt source 固定为：

```text
dataset: jingyaogong/minimind_dataset
file: sft_t2t.jsonl
remote file bytes: 14,096,018,369
remote file sha256: b5dab3d590b3b4ae3bfeec891ba0c76b0de5acbec4f4b078dcd3912eb1735c79
local file: /mnt/s8t/dataset-corpus/jingyaogong/minimind_dataset/sft_t2t.jsonl
reference implementation: reference/minimind
```

该文件包含 instruction conversations、Qwen3 reasoning data 和 tool-call data。Project01 第一版
只读取 conversation 开头的可选 system message 和第一条 user message；原 assistant answer、
`reasoning_content` 及其后的 turns 全部忽略。任何包含 `tools`、`tool_calls` 或 `tool` role 的
sample 都跳过。遍历保持 JSONL 物理行顺序，不 shuffle、不随机抽样、不按任务类型加权。

正式 teacher generation 先验证本地文件、byte size 和 SHA-256。materializer 按 JSONL 物理行
顺序流式处理，每个接受的 physical row 最多使用一次；禁止回绕文件、重复消费 row 或通过更换
seed 扩充 prompt 数量。源文件自然存在的重复内容保持原样，不额外 deduplicate。JSON parse error、
未知 schema 或非法 role 直接退出。若消费完整个文件后仍未达到 `50,000,000` 个 eligible positions，
也直接失败，不降低目标、不重复 prompt。

历史 `reports/project01_teacher_reasoning_prompt_capacity.json` 是 2048-context/175M 设计的记录，
不能作为当前 materializer 的输入或容量证明。当前 launch gate 固定重新生成历史 32-row inspection
中的前两条 deterministic rows；两条都通过 128K runtime、显存、自然 EOG、special-token 结构和
tokenizer mapping 检查后，才启动正式 materializer。

每个接受的 prompt 使用当前 GGUF 内嵌 Gemma 4 chat template，由 llama.cpp CUDA teacher 生成
一次完整 assistant trajectory：

```text
reasoning: on
reasoning budget: -1 (unrestricted within the 131,072-token context)
sampling: top_k=64, top_p=0.95, temperature=1.0
seed: first 32 big-endian bits of sha256(ASCII(dataset_sha256 + ":" + zero-based physical row index))
tools: disabled
```

Latest 64K trajectory inspection：固定取历史 deterministic pilot selection 的前 32 条并使用相同
seed 重新生成；该 inspection 只验证 runtime、长度分布和 special-token 结构，不计入正式 corpus。

```text
JSON: reports/project01_teacher_reasoning_trajectory_inspection_32.json
readable output: reports/project01_teacher_reasoning_trajectory_inspection_32.md
context: 65,536
n_batch / n_ubatch: 4,096 / 512
natural EOG: 32 / 32
complete special-token structure: 31 / 32
context exhaustion: 0 / 32
peak observed GPU memory: 29,089 MiB
elapsed: 1,243.405 seconds
```

唯一结构 rejection 生成了 50,180 Gemma tokens，并以 `<|channel>thought` 开始、以 `<turn|>`
自然结束，但中间没有 `<channel|>`。它保留在 inspection artifact 中，不进入正式 trajectory corpus。
本地已有的 `project01_teacher_reasoning_prompt_capacity.json` 仍记录旧 2048-context gate；正式
materializer 不读取该历史 report。

Current 128K launch gate：固定重新生成上述 inspection 的前两条 physical rows，使用相同 seeds；
两条都通过且 peak GPU memory 不超过 `45,000 MiB` 后，自动启动 detached materializer。

```text
gate/launcher: gate_and_launch_project01_teacher_reasoning_128k.py
JSON: reports/project01_teacher_reasoning_trajectory_inspection_2_128k.json
readable output: reports/project01_teacher_reasoning_trajectory_inspection_2_128k.md
context: 131,072
n_batch / n_ubatch: 4,096 / 512
tmux session after pass: project01-reasoning-128k-50m
```

`reasoning=on` 必须使 template 的 `enable_thinking=true`，并在最终 serialized prompt 中产生
模型定义的 thinking start marker。`reasoning budget=-1` 表示 llama.cpp 不施加独立的
thinking-token 上限；131,072-token 总 context 仍是硬上限。collector 禁止提前强制结束 thought
section。teacher 必须自然生成完整 thought channel、channel transition、final answer 和
template-defined assistant/turn terminator。prompt 超出 context、generation 用尽 context 仍未
结束、输出无法按 GGUF template 解析或缺少规定 channel/turn terminator 时，丢弃该 sample 并在
manifest 中记录明确原因；不得把截断 trajectory 送入 PCA。

teacher generation 使用原始 Gemma tokenizer。生成结束后，canonical replay text 固定为
“经过 GGUF template 验证的原始 serialized generation prompt”直接拼接“teacher 解码后的完整
generated token stream”。禁止把 assistant output 重新构造成 message 再交给 template，因为当前
template 会在普通、无 tool-call 的 assistant message 上丢弃 `reasoning_content`。canonical replay
text 使用 student 8k tokenizer tokenize；BOS CONTROL piece 通过显式 BOS ID prepend，不能把
`<bos>` 当普通字符串交给 SentencePiece。所得 `student_input_ids` 通过 `new_to_gemma` 映射为
`teacher_input_ids`。PCA replay 只使用这组一一对应的 IDs：

```python
teacher_input_ids = new_to_gemma[student_input_ids]
```

禁止直接把 teacher generation 的原始 262k-vocab token IDs 当作 student IDs。重新序列化后的
每个 student piece 必须经 `new_to_gemma` 映射为内容完全相同的原 Gemma piece；special-token
boundaries 必须保持为对应的单个 USER_DEFINED/CONTROL piece。piece alignment 或 special-token
boundary 任一不一致都直接报错退出。

每条完整 trajectory 单独作为一个 causal sequence replay；不同 conversations 不共享 attention
context。student replay 超过 131,072 tokens 时记录明确 rejection。短 sequence 不为 PCA 人工补到
131,072；runtime 按最多 512 tokens 的连续 chunks replay，同时保留同一 trajectory 的 KV context。
完成的 trajectory shards 和 manifest 在 PCA 开始前原子发布，使昂贵的 autoregressive generation
只做一次；PCA statistics 和后续验证均从这些固定 token IDs 做 CUDA prefill replay。

该 trajectory corpus 在本阶段只用于 PCA basis estimation 和 reasoning-mode evaluation。sanity/full
distillation 的训练 corpus 继续使用第 1 节固定的 SmolLM2 release；将 reasoning trajectories 混入
训练需要单独定义 token budget 和 mixture policy，不在本次设计变更中自动发生。

固定入口与产物：

```text
trajectory materializer: materialize_project01_teacher_reasoning_trajectories.py
trajectory shards: data/project01/teacher_reasoning_trajectories_128k_50m/
trajectory manifest: reports/project01_teacher_reasoning_trajectory_manifest_128k_50m.json
progress log: reports/project01_teacher_reasoning_trajectory_materialization_128k_50m.jsonl
status: reports/project01_teacher_reasoning_trajectory_materialization_128k_50m_status.json
materialize command: .venv/bin/python materialize_project01_teacher_reasoning_trajectories.py
explicit resume: .venv/bin/python materialize_project01_teacher_reasoning_trajectories.py --resume
```

默认路径全部是 source constants；需要改变路径时只接受显式 CLI 参数，不读取环境变量。目标目录
已经存在时直接报错，不覆盖；resume 只能通过显式 `--resume` 进入，并验证全部 provenance hashes。

Student tokenizer 是 Gemma tokenizer 的 `8k` 英文子集，并保留 `student_id -> gemma_id` 映射：

```python
teacher_input_ids = new_to_gemma[student_input_ids]
```

Gemma raw hidden size 是 `2816`，student hidden size 是 `768`，两者不能在原始空间直接做 MSE。
Frozen PCA 将 teacher hidden 投影到 `768` 维后，两边处于同一坐标宽度，可以直接计算 raw MSE。
`teacher_pca` 是离线预计算并冻结的。当前 aggressive PCA population 固定分为两个按实际
eligible count 合并的 strata：

1. `raw_prefill`：重新从第 1 节 SmolLM2 corpus 构造 document-isolated 2048-token sequences，
   累计恰好 `15,000,000` 个 PCA-eligible positions。
2. `complete_reasoning`：从已经完成的 50M reasoning trajectory reservoir 做 deterministic
   shard-round-robin selection，累计恰好 `2,500,000` 个 PCA-eligible student-token positions。
   两个 strata 都不抽样被 mask 接受的 hidden positions。
3. 两个 strata 的每条 sequence 都按 student 8k token IDs 构造固定 `special_token_mask`。
   UNKNOWN、CONTROL、USER_DEFINED 和 padding positions 不参与 PCA；BYTE pieces 仍是普通文本
   token，正常参与。
4. 特殊 token 继续进入 Transformer。其后的普通 token positions 正常进入 PCA，因此 thinking
   marker、channel transition 和 turn boundary 对后续 hidden states 的影响得到保留。
5. 对 teacher layers `2, 4, ..., 30` 的全部 PCA-eligible hidden states 在线累计统计量。
6. 每个 stratum、每层分别保留 `count`、`running_mean[2816]` 和 `running_M2[2816, 2816]`。
7. 使用 Welford/Chan batch update，先得到 15M 和 2.5M 两个 populations，再按实际 count 用 Chan
   identity 合并；raw/reasoning 权重分别为 `6/7` 和 `1/7`，不做等权归一化或事后重加权；
   global covariance 包含两个 strata mean 之间的差异，并在浮点误差范围内等效于一次性对全部
   17.5M hidden vectors 计算 covariance。
8. 完成 streaming statistics 后，对每层 covariance 做 eigendecomposition，取 top `768`
   个主方向。
9. 固定该层投影矩阵 `teacher_pca[layer]: 2816 -> 768`。

达到各 stratum 预算的最后一个 sequence 仍完整 replay。若它使 eligible count 超过该 stratum
的精确预算，只在 PCA accumulator 的 selection mask 中保留该 sequence 最前面的剩余 eligible
positions；输入 sequence、attention context 和 special tokens 都不截断。任一 stratum 的最终
count 不等于精确预算时直接失败。

raw sequence 固定为 `[BOS] + student_tokenize(raw_text)`，包括 BOS 在内最多 2048 positions，不追加
EOS。单篇 document 或 4096-token logical batch 放不下的 tail 直接丢弃，不在后续 sequence 恢复。
同一个 logical batch 最多容纳 64 篇 document；每篇使用唯一 llama.cpp sequence ID，position 从零开始；不同
documents 之间禁止 attention。logical batch 由最多 512-token CUDA chunks 顺序送入 teacher。

PCA statistics 必须在 GPU 上就地累计。raw teacher hidden batches 不落盘、不进入 CPU DRAM，
处理后立即释放。15 层 float64 covariance 的常驻 VRAM 预算约为 `1 GiB`；最终只保存每层
mean、eigenvalues 和 `2816 x 768` PCA matrix。

当前 wrapper 通过 llama.cpp graph evaluation callback，在目标 layer tensor 完成计算后直接
copy 到 PyTorch 预分配的 CUDA tensor。`n_batch` 固定为 4096，`n_ubatch` 固定为 512，
raw runtime 的 `n_seq_max` 固定为 64，使 `131072 / 64 = 2048` 个 KV positions 可供每篇
document 使用；reasoning runtime 的 `n_seq_max` 固定为 1，保留完整 128K trajectory capacity。
long replay 的第一个 chunk 清空 KV，后续 chunk 使用连续 absolute positions 并保留同一个 KV
context。每个最多 512-token chunk 的 raw hidden 在 GPU 立即更新 masked float64 Welford/Chan
mean/M2，完成后释放；raw hidden 不经过 host buffer、NumPy 或磁盘，也不分配完整 128K × 15-layer
output。

正式 PCA collector 分别读取新构造的 raw-prefill stream 和已经原子发布的 reasoning trajectory
shards。每个 stratum 的累计 count 只包含 eligible positions；五个 cumulative checkpoints 固定为
`3M+0.5M`、`6M+1M`、`9M+1.5M`、`12M+2M`、`15M+2.5M`。另从两个 strata 各保留
`65,536` 个不重叠 eligible positions 做 convergence audit。statistics 至少每 1M eligible
positions 原子替换一次；resume 必须显式传 `--resume`，corpus、prompt dataset、GGUF、chat
template、student tokenizer、`new_to_gemma`、trajectory manifest、stratum name 或 special-token
ID list 的 hash 任一不一致都直接退出。

```text
collector: collect_project01_teacher_pca.py
statistics checkpoint: checkpoints/project01_teacher_pca/statistics.pt
provisional PCA: checkpoints/project01_teacher_pca/stage-01-pca.pt ... stage-05-pca.pt
final artifact: artifacts/project01/teacher_pca/teacher_pca.pt
final report: reports/project01_teacher_pca_report.json
DVC metadata: artifacts/project01/teacher_pca.dvc
DVC default remote: storage = ssh://dvc@llm-server/srv/dvc/projects/default
DVC directory hash: d3453c2d24875c8d64d91990bcb8e0fc.dir
DVC restore: dvc pull artifacts/project01/teacher_pca.dvc
formal command: .venv/bin/python collect_project01_teacher_pca.py
explicit resume: .venv/bin/python collect_project01_teacher_pca.py --resume
```

最终 17.5M basis 与 14M basis 在全部 15 层必须同时通过：normalized top-768 projector overlap
`>=0.99`、top-768 explained-variance drift `<=1%`、normalized eigenvalue L2 drift `<=1%`、
held-out projected-energy drift `<=1%`。任一失败即发布 failed audit 并退出；不自动扩充预算、
更换 selection 或回退旧 artifact。

### Completed 17.5M PCA result and matrix health

2026-08-06 formal collection 已完成。collector 从 provenance publication 到 final artifact publication
耗时 `2:21:35`；包括启动前的 corpus/GGUF hash 和 deterministic selection，端到端约 `2:27`。

```text
status: complete
provenance_sha256: 1a3d86b44c5fa683ea3d759451f58f27a60673b4cf9a8cf0882e88c1829018b6
raw eligible positions: 15,000,000
reasoning eligible positions: 2,500,000
layers: 2,4,...,30 (15 total)
basis shape per layer: [2816, 768]
basis dtype: float64
all finite: yes
final artifact: artifacts/project01/teacher_pca/teacher_pca.pt
formal audit: reports/project01_teacher_pca_report.json
```

所有 15 个 `teacher_pca[layer]` basis 都具有 numerical rank `768/768`。每个 basis 的 singular
values 在 float64 误差内等于 1，basis 2-norm condition number 范围为
`1.0000000000000073` 至 `1.0000000000000093`；最大
`||B.T @ B - I||_F = 8.77e-14`，最大逐元素正交误差为 `3.69e-15`。projection matrix 本身没有
rank collapse、NaN/Inf 或 conditioning 问题。

每层完整 covariance spectrum 的 2816 个 eigenvalues 都为正，float64 numerical rank 为
`2816/2816`，全谱 condition number 范围为 `3.26e3` 至 `1.18e8`。top-768 retained spectrum
的 `lambda_1 / lambda_768` 范围为 `179` 至 `14,420`。这些 covariance condition numbers 描述
hidden variance 的动态范围；它们不会改变正交 basis 的 condition number。当前 frozen transform
保持 `hidden @ basis`，不做 whitening，因此 768 个 projected channels 的 variance 仍然不均匀。
后续 per-token raw hidden MSE 必须显式监控高方差方向是否支配 loss；不得静默加入 whitening、
temperature 或 channel normalization。

top-768 explained variance 随 layer 明显下降：

```text
layer:                 2      4      6      8     10     12     14     16
explained variance: 99.87  99.85  99.11  98.59  97.47  94.82  91.43  90.84 %

layer:                18     20     22     24     26     28     30
explained variance: 91.50  87.27  82.21  76.15  69.15  71.33  74.31 %
```

full-spectrum effective rank 范围为 `131.7` 至 `1026.6`；retained top-768 effective rank 范围为
`130.1` 至 `338.8`。全部 basis 保持 full rank，但固定 768 维对 layers 24--30 是明显激进的
compression，尤其 layer 26 只保留 `69.15%` covariance variance。该结果属于 student hidden
width `768` 的真实 information bottleneck，必须在 distillation loss、held-out hidden matching 和
downstream evaluation 中单独验证，不能仅凭 basis 数值健康判定模型设计已经成功。

14M 到 17.5M convergence audit 在全部 15 层通过：minimum projector overlap
`0.9967699`；maximum explained-variance drift `8.63e-05`；maximum normalized eigenvalue L2
drift `1.173e-03`；maximum held-out projected-energy drift `1.693e-04`。因此当前样本预算足以稳定
估计这组 768-dimensional subspaces；这些 convergence 结果不消除后段层 compression risk。

PCA artifacts 完成之前，training path 必须直接报错退出。此前任何 raw SmolLM2 prefill、
reasoning-only 或 300M/50M PCA checkpoint 都不兼容，禁止 resume 或合并；两个 strata 全部重新采集。

蒸馏使用相同 input sequence 的 teacher/student manifold transformation。对应层固定为
`teacher layer 2i -> student layer i`。teacher hidden 经过 frozen PCA basis 投影到 768 维，
每层直接计算 projected coordinate MSE，15 层等权平均：

```python
teacher_h_768 = teacher_h_2816 @ teacher_pca[layer]
difference = student_h_768.float() - teacher_h_768.float()
loss_layer = masked_mean(difference.square().mean(dim=-1), valid_loss_mask)
hidden_mse = mean(loss_layer for each of the 15 mapped layers)
```

PCA covariance fitting 使用保存的 per-layer mean 做中心化统计。蒸馏 forward 固定直接计算
`teacher_hidden @ teacher_pca`，不减去该 mean。PCA artifact 保存 FP64 mean、eigenvalues 和
basis；训练时 frozen basis 显式转换为 CUDA FP32。PCA 拟合时排除 special tokens；蒸馏时 BOS、
channel、turn、EOG 等所有真实 special-token positions 都参与 hidden MSE 和 output KD。

```text
MSE axis: 768 projected hidden coordinates
hidden softmax: none
hidden normalization/whitening/centering: none
teacher gradient: detached
valid positions: every real position before the exact budget cutoff
```

tokenizer mapping 提供精确的 `new_to_gemma[8000]`。teacher output head 只读取 GGUF
`token_embd.weight` 中对应的 8,000 行，然后直接计算 retained-vocabulary logits：

```python
teacher_logits_8k = teacher_final_hidden @ teacher_embedding[new_to_gemma].T
teacher_logits_8k = tanh(teacher_logits_8k / 30.0) * 30.0
output_kd = soft_target_cross_entropy(teacher_logits_8k, student_logits_8k)
total_loss = 0.9 * hidden_mse + 0.1 * output_kd
```

该 direct 8K 结果必须通过 full 262K logits 后 gather 的数值等价 gate。训练不添加 next-token
ground-truth CE、teacher argmax hard labels或 full-vocabulary KL。

Student 固定为 15 layers、hidden 768、12 Q heads、6 KV heads、head dim 64、FFN 2048、
vocab 8,000。attention pattern 为 `[sliding, sliding, full] x 5`，sliding window 1,024；RoPE、
Q/K/V norm、residual、layer output scale、final RMSNorm 与 logit softcap 沿用 teacher 语义。
单块 trainable `E[8000,768]` 同时用于 input embedding 和 `E.T` LM head。router 当前不实例化，
checkpoint metadata 固定记录 `router_status: deferred`。每层一个 gated GELU-tanh shared FFN
承接 teacher dense/shared + routed-MoE transformation。

Raw logical sequence 固定为 `[BOS] + student_tokenize(text)[:2047]`。第一遍蒸馏的 student
physical microbatch 上限为 8,192 个对齐位置；多篇 raw document 使用 FA2 varlen
packing，`cu_seqlens` 阻止跨文档 attention，每条 logical sequence 的 position 从 0
重启。Static compiled batch 固定 64 个 sequence slots；padding 使用隔离的 dummy sequences，
未使用的 trailing slots 为零长度。Reasoning trajectory 始终保持完整，最高 131,072 个对齐位置。

蒸馏采用已批准的 two-pass training / three-process runtime：

1. `short-distill` 进程使用 `n_ctx=8192` teacher。不超过 8,192 个对齐位置的
   样本立即进行 teacher/student 蒸馏；多条完整短 trajectory 可 packing 到同一 8K
   varlen microbatch。超过 8,192 个对齐位置的 trajectory 只写入 deterministic deferred
   manifest，本进程不运行它的 teacher/student forward，不推进 trained-token scheduler。
2. `materialize-long` 进程在第一个进程完全退出后启动，只加载 `n_ctx=131072`
   teacher。它按原始 row index 生成全部 15 层 projected hidden targets、direct 8K logits、
   FP8 scales、token/mask 和 provenance，写入可恢复的 Parquet shards。Student 和 optimizer
   不进入 CUDA。
3. `long-distill` 进程在 teacher 进程完全退出后启动，按原始 row index 读取长
   trajectory，使用完整上下文训练 student，上限 131,072 positions。它使用 per-block
   activation checkpointing 和 2,048-position chunked hidden/output loss；不切断 trajectory，
   不使用 detached KV，不重置 optimizer，不重新 warmup。

Teacher projection 和 direct 8K logit matmul 保持 FP32。它们产生的常驻、host 和磁盘
teacher targets 统一使用 per-row scaled FP8 E4M3FN，scale 使用 BF16。计算 hidden MSE
和 output KD 时只将当前 loss chunk 解码为 FP32；hidden subtraction/square/reduction 以及
output softmax/log-softmax/reduction 保持 FP32。项目明确接受 scaled-FP8 target quantization，
不执行真实 teacher-target FP32 numerical parity experiment；non-finite data、scale、schema 或
checksum 不匹配立即终止。

固定 profiles：

```text
local_100m:   50,000,000 raw + 50,000,000 reasoning
server_350m: 300,000,000 raw + 50,000,000 reasoning
full_10b:  8,571,428,571 raw + 1,428,571,429 reasoning
```

Raw 完成后保存 immutable checkpoint，再连续进入 reasoning。AdamW state、global token counter、
warmup/cosine schedule 全部延续；不 reset optimizer，不重新 warmup，不交错两个 phase。student
parameters、gradients、Adam `exp_avg` 和 `exp_avg_sq` 固定 BF16。optimizer 为 vanilla AdamW：
peak LR `3e-4`、betas `(0.9,0.95)`、epsilon `1e-8`、weight decay `0.01`、global grad clip
`1.0`。两个 student-training stages 固定每累计 131,072 个真实 loss positions 执行一次
optimizer step；完整长 trajectory 可使该 step overshoot。Raw end、short-distill end 和 long-distill
end 强制完成 partial step，checkpoint 不保存 pending gradients。

实现入口与完整合约：

```text
design: docs/project01_student_distillation_design.md
implementation plan: docs/project01_three_stage_distillation_implementation_plan.md
profiles: configs/project01_student_100m.json, project01_student_350m.json, project01_student_10b.json
trainer: train_project01_student.py
evaluation: evaluate_project01_student.py
CUDA gate: .venv/bin/python train_project01_student.py --profile <config> --gate-only --gate-report <json>
formal controller: .venv/bin/python run_project01_student_100m.py --profile <config> --gate-report <json> --output-dir <new-dir>
```

当前 runtime 已实现并验证 three-process 合约。Commit
`e307ce133198d7874547b06ef0659283441ccba4` 启动的旧 `local_100m` 使用
hidden-channel-CE objective 和 `hidden_ce` metrics key；该进程已停止，artifact 原样保留为
baseline。当前 raw projected-hidden MSE objective 固定标识为
`raw_projected_hidden_mse_v1`，使用 `hidden_mse` metrics key，拥有独立的
config/provenance hash，并拒绝从任何 channel-CE checkpoint 续训。

现有 channel-CE baseline 的 passing gate 位于
`reports/project01_student_three_stage_cuda_gate.json`：8K short child 通过；130,236-token
teacher-only scaled-FP8 Parquet child 通过；teacher 进程退出并释放 GPU 后，matching
130,236-token student-only activation-checkpointed backward/AdamW child 通过。Parent controller
对任何 nonzero child、OOM、artifact mismatch 或 GPU 未释放状态立即终止。

当前 formal trainer 在训练进程内部原生创建 PyTorch `SummaryWriter`；禁止 sidecar、JSONL
tailer、环境变量开关和 disabled fallback。Event files 固定写入
`<output-dir>/tensorboard/`，以 cumulative eligible tokens 作为 TensorBoard `global_step`。
Stage 1 与 Stage 3 在同一目录中分别写 event file，Stage 2 不产生 optimizer metrics。
JSONL 继续作为精确 machine-readable record。每个 optimizer step 同时记录并 flush：

```text
loss/total, loss/hidden_mse, loss/output_kd
output/teacher_entropy, output/student_entropy, output/top1_agreement
optimization/learning_rate, optimization/gradient_norm
performance/tokens_per_second
memory/allocated_mib, memory/reserved_mib
progress/optimizer_step
```

TensorBoard dependency 缺失、event directory 不可写、scalar 非有限，或 event
write/flush/close 失败时立即终止。Gate-only 不创建 events。已停止的 `e307ce1`
baseline 没有 TensorBoard，只保留 `metrics.jsonl`。

不蒸馏 teacher router 或 expert activation；backbone 只有 `1` 个普通 FFN expert。

Teacher implementation breakdown:

```text
0. PyTorch Gemma4 architecture + tensor mapping parity.
1. Q4-derived PyTorch WFP16A32 reference path.
2. Q4 PyTorch CPU W4A32 reference vs same-source WFP16A32 baseline.
3. llama.cpp CUDA teacher gate vs PyTorch CPU W4A32 oracle.
```


## 6. References

- https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus
- https://huggingface.co/collections/HuggingFaceTB/smollm3-pretraining-datasets
- https://ai.google.dev/gemma/docs/core/model_card_4

## 7. Teacher Reproduction Gate

Golden standard 采用本地 LM Studio 跑 Hugging Face Gemma 4 26B A4B GGUF 的输出。
LM Studio OpenAI-compatible API 中的模型 id 为： google/gemma-4-26b-a4b

用 `lms` 启动：

```bash
lms daemon up
lms load gemma-4-26b-a4b-it-qat --gpu max --context-length 2048 --yes
lms server start --port 1234 --bind 127.0.0.1
curl http://127.0.0.1:1234/v1/models
```

OpenAI-compatible base URL 是 `http://127.0.0.1:1234/v1`。

卸载模型、释放显存：

```bash
lms unload gemma-4-26b-a4b-it-qat
lms unload --all  # 卸载全部模型
```

历史 Q8 golden 权重：

```text
/mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q8_0.gguf
```

当前 QAT Q4 teacher 权重：

```text
/mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf
```

Project01 保留的 reference / gate 路径：

```text
QAT Q4_0 GGUF
-> custom PyTorch Gemma4 tensor mapping
-> Q4 PyTorch CPU W4A32 reference
-> Q4-derived PyTorch WFP16A32 reference
-> fixed PyTorch W4ABF16 reference class for numeric investigation
-> llama.cpp CUDA teacher gate for production teacher runtime
```

当前 Q4 parity gate 使用同一份 QAT Q4_0 GGUF 离线 dequant 出来的 fp16 npy-tree 作为 baseline：

```text
/home/admin/Workspace/project01_checkpoints/gemma4_26b_a4b_it_qat_q4_0_fp16_npy_tree
```

同源 baseline 的意义：fp16 baseline 与 online Q4 candidate 来自同一个 QAT Q4_0 GGUF payload，只比较 online dequant / Q4 runtime / tensor route 的差异。

修正点：Gemma4 26B A4B 的 dense shared MLP branch 与 MoE branch 在 GGUF/HF 命名中分别对应：

```text
dense branch:
  ffn_norm.weight            -> pre_ffw2_norm
  post_ffw_norm_1.weight     -> post_ffw2_norm

MoE branch:
  pre_ffw_norm_2.weight      -> pre_ffw_norm
  post_ffw_norm_2.weight     -> post_ffw1_norm
```

PyTorch fp16 CPU path：

```text
implementation: torch_gemma4_fp16.py
candidate runner: collect_torch_candidate.py
fixed config: gate_common.py
```

Q4 CPU implementation artifacts：

```text
GGUF reader: gguf_reader.py
Q4 CPU model: torch_gemma4_q4.py
Q4 -> fp16 baseline converter: convert_q4_gguf_to_fp16_npy_tree.py
Q4 CPU compare gate: compare_torch_q4_cpu.py
Q4 CPU compare report: reports/gemma4_26b_a4b_torch_q4_cpu_compare.json
fixed PyTorch W4ABF16 reference class: torch_gemma4_q4.py::TorchGemma4Q4W4ABF16Reference
llama.cpp CUDA teacher gate: gate_llama_cpp_cuda_teacher.py
llama.cpp CUDA speed baseline: gate_baselines/llama_cpp_cuda_teacher_speed_baseline.json
llama.cpp CUDA gate report: reports/gemma4_26b_a4b_llama_cpp_cuda_teacher_gate.json
```

`gguf_reader.py` 现在支持以下 dtype / quant type 的 payload size 和 dequant：

```text
F32
F16
BF16
Q8_0
Q4_0
Q6_K
```

Q4-derived fp16 baseline conversion result:

```text
output: /home/admin/Workspace/project01_checkpoints/gemma4_26b_a4b_it_qat_q4_0_fp16_npy_tree
602 / 602 tensors
48G on disk
missing tensors: 0
extra tensors: 0
shape mismatch: 0
dtype mismatch: 0
transform mismatch: 0
```

已完成的 Q4 CPU gate：

```text
baseline: PyTorch fp16 CPU inference path from QAT Q4-derived fp16 npy-tree
candidate: PyTorch Q4 CPU online dequant inference path
weight source: /mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf
CPU Q4 mode: W4A32
compare target: logits / top-k / generated tokens against PyTorch fp16 CPU baseline
```

Q4 CPU parity 结果：

```text
prompt: Explain why the sky appears blue during the day.
prompt token count: 23
logits argmax match: true
top-20 overlap: 20 / 20
logits RMSE: 0.041311
100-token greedy match: 100 / 100 identical
first mismatch index: none
decoded fp16 text == decoded Q4 text
```

结论：

```text
CPU online Q4 W4A32 inference 已实现。
它与同源 Q4-derived fp16 npy-tree baseline 对齐。
这条 CPU online Q4 route 是 llama.cpp CUDA teacher gate 的数值 oracle。
```

PyTorch reference cleanup：

```text
removed: compare_torch_q4_gpu.py
kept: torch_gemma4_q4.py::TorchGemma4Q4ForCausalLM for CPU W4A32 oracle
kept: torch_gemma4_fp16.py for Q4-derived WFP16A32 reference
kept: torch_gemma4_q4.py::TorchGemma4Q4W4ABF16Reference for fixed BF16 numeric investigation
removed policy: no PyTorch CUDA candidate gate, no W4A32/W4ABF16 command switch
```

QAT Q4_0 GGUF tensor payload summary:

```text
F32 tensors: 392
Q4_0 tensors: 265
Q6_K tensors: 1
total tensor payload: 13.43 GiB
```

Distillation-facing API:

```python
teacher_buf = teacher.distillation_buffers_for_tokens(
    teacher_input_ids,
    hidden_layer_numbers=(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),
)

teacher_hidden = teacher_buf.hidden_states[2]
assert teacher_hidden.is_cuda
```

llama.cpp teacher extraction backend:

```text
purpose: Project01 distillation hidden extraction from Gemma4 QAT Q4 GGUF
training scope: chunked varlen prefill hidden states, CUDA-to-CUDA output only
gate-only scope: raw logits and deterministic CUDA generation
Python facade: llama_cpp_gemma4_teacher.py::LlamaCppGemma4Teacher
C ABI wrapper: llama_cpp_gemma4_teacher.cpp
default GGUF: /mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf
default llama.cpp source: reference/llama.cpp
fixed llama.cpp CUDA build: /mnt/s8t/scratch-up-llm/probes/llama_cpp_build_cuda
fixed wrapper build directory: .project01_build
fixed C++ compiler: g++
fixed CUDA toolkit: /usr/local/cuda-13.1
configuration: source constants and explicit Python constructor arguments only
environment-variable overrides: forbidden
CPU fallback: forbidden
GPU policy: all layers offloaded; missing CUDA library or GPU access is fatal
```

Layer mapping policy:

```text
requested teacher layer k in [1, 29] -> llama.cpp layer_inp[k]
requested teacher layer 30          -> llama.cpp final post-output-norm nextn hidden
raw logits subset for numeric gate  -> llama_get_logits_ith(ctx, row)[logit_token_ids]
```


Fixed gate config:

```text
runtime: llama.cpp CUDA Q4 teacher
model: /mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf
llama.cpp CUDA build: /mnt/s8t/scratch-up-llm/probes/llama_cpp_build_cuda
CPU W4A32 oracle: reports/gemma4_26b_a4b_torch_q4_cpu_compare.json
n_gpu_layers: -1
n_threads: 32
n_batch: 4096
n_ubatch: 512
long reasoning context limit: 131072
top_k: 20
generation prompt/token ids: read from the CPU W4A32 oracle JSON
generation max_new_tokens: 100
prefill speed benchmark tokens: 2048
prefill speed benchmark kind: chunked prefill
```

llama.cpp CUDA teacher gate command:

```text
.venv/bin/python gate_llama_cpp_cuda_teacher.py
```

Gate checks:

```text
last prompt-token top20 overlap against CPU W4A32 oracle must be 18 / 20
100 generated token ids must match CPU W4A32 oracle
2048-token prompt-processing speed must stay >= 85% of speed baseline
100-step KV-cache decode speed must stay >= 85% of speed baseline
speed baseline config must match n_batch / n_ubatch / prefill token count
```

Latest verified llama.cpp CUDA gate:

```text
prompt: Explain why the sky appears blue during the day.
prompt token count: 23
top20 overlap against CPU W4A32: 18 / 20
CPU-only top20 ids: [1018, 24627]
llama.cpp-only top20 ids: [2282, 237293]
generated token comparison:
  lengths_match: true
  matching_prefix_length: 100
  first_mismatch_index: null
  last_mismatch_index: null
  position_match_count: 100
  mismatch_count: 0
  compared_length: 100
2048-token prompt-processing speed: 7366.366 tok/s
100-step KV-cache decode speed: 161.868 tok/s
report: reports/gemma4_26b_a4b_llama_cpp_cuda_teacher_gate.json
```

Teacher reference scripts do not expose command-line arguments. Run the script only:

```text
.venv/bin/python run_torch_compiled_prompt2048.py
.venv/bin/python collect_torch_candidate.py
.venv/bin/python convert_q4_gguf_to_fp16_npy_tree.py
.venv/bin/python compare_torch_q4_cpu.py
.venv/bin/python gate_llama_cpp_cuda_teacher.py
```

2048 上限 Torch generation：

```text
script: run_torch_compiled_prompt2048.py
result: reports/gemma4_26b_a4b_torch_fp16_compiled_prompt7_max2048.json
progress: reports/gemma4_26b_a4b_torch_fp16_compiled_prompt7_max2048_progress.json
```

The PyTorch fp16/Q4 paths and LM Studio artifacts in this section are teacher-reproduction references.
They are not the 100M student and are not production distillation runtimes.

Pre-training hard gates：

```text
local corpus: 85 / 85 SHA-256 checks pass
reasoning prompt corpus: fixed sft_t2t.jsonl SHA-256 passes
reasoning launch gate: first two fixed deterministic rows pass 128K structure and <=45,000 MiB
trajectory materialization: reasoning=on, reasoning-budget=-1, all accepted outputs terminate naturally
trajectory token alignment: student IDs map one-to-one to Gemma IDs; any round-trip mismatch is fatal
teacher runtime: llama.cpp CUDA numeric and speed gate passes
hidden transport: CUDA-to-CUDA; any host/NumPy hidden path is fatal
PCA statistics: raw_prefill count=15,000,000 and complete_reasoning count=2,500,000 exactly
runtime configuration: fixed source constants; environment overrides and CPU fallback are forbidden
```

## 8. Student 100-Prompt Evaluation

每个完成的 profile 使用 `prompts/gemma4_26b_a4b_100.jsonl` 的固定 100 条 prompt。teacher 采用
与 reasoning materialization 相同的 GGUF chat template、unlimited reasoning budget 和 sampler，
生成自然结束的完整 trajectory。trajectory 通过 student tokenizer 重放，再经 `new_to_gemma`
构造位置完全对齐的 teacher IDs。

对每条 teacher trajectory 记录 15 层 raw projected-hidden MSE、8K output KD、teacher/student entropy、
top-5 overlap 和 non-finite count。所有真实 positions 均参与，包括 special tokens。Student 另做
greedy generation，记录 token IDs、decoded text、reasoning/channel/turn markers、自然终止状态和
长度；乱码或无法结束不能由良好的 hidden loss 掩盖。Student generation 的总 context 固定为
`131,072` tokens，prompt 和新生成 tokens 共同占用这个上限。自然 EOG 立即结束；用满 context
仍未产生 EOG 时记录 `context_exhausted`，不使用更小的 generation token hard cap。

Evaluation 输出目录包含：

```text
report.json                  aggregated hidden/output/generation metrics
generation_records.jsonl    per-prompt student token IDs and decoded text
summary.png                  raw/reasoning loss、LR、gradient、BF16 update、throughput、VRAM 与 evaluation
```

命令固定使用 `.venv` 中的 Python，缺 checkpoint、metrics、FA2、CUDA、teacher/PCA/tokenizer artifact
或任何数值异常都会直接退出：

```text
.venv/bin/python evaluate_project01_student.py \
  --profile configs/project01_student_100m.json \
  --checkpoint <reasoning-end.pt> \
  --metrics <metrics.jsonl> \
  --output-dir <new-evaluation-dir>
```

### 8.1 Out-of-box generation

便宜、直观的英文 generation check 使用独立的 no-arg runner：

```text
.venv/bin/python run_project01_student_out_of_box.py
```

runner 固定读取完成的 local-100M checkpoint，依次使用两种实际训练格式：

```text
raw:        <bos> + ordinary text
reasoning:  exact reasoning-on Gemma GGUF prompt serialization
```

`enable_thinking=false` chat serialization 不属于训练数据，禁止作为 Project01 out-of-box test。
每种格式使用固定 10 条英文常识 prompt。输出直接打印问题、过滤 embedding table special-token IDs
后的文本、自然 EOG/context-exhausted 状态、生成长度和速度；不写临时 JSONL。缺 checkpoint、
tokenizer、CUDA、BF16 weights、128K architecture contract 或 tokenizer marker contract 时立即退出。
