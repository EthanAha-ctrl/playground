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
sanity run:     350,000,000 student tokens
full first run: 10,000,000,000 student tokens
objective:      prefill hidden-sequence channel CE
```

两个训练规模使用相同的 prefill distillation objective。训练 token budget 在 fixed-block packing
之后按有效 student token positions 计数。

## 5. Distillation Plan

蒸馏是本项目主线。

teacher 生产运行时使用本项目 wrapper 管理的 llama.cpp CUDA path。teacher 权重来源是官方 Gemma 4 26B A4B QAT Q4_0 GGUF：

```text
GGUF QAT Q4_0 weights
-> llama.cpp CUDA teacher runtime on RTX 6000 Ada
-> Project01 wrapper exposes teacher hidden buffers on CUDA
-> frozen teacher PCA projects 2816 -> 768 on CUDA
-> per-token channel CE compares teacher and student hidden sequences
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
        loss = distill_loss(student_out, teacher_buf, microbatch.loss_mask)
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

Student tokenizer 是 Gemma tokenizer 的 `8k` 英文子集，并保留 `student_id -> gemma_id` 映射：

```python
teacher_input_ids = new_to_gemma[student_input_ids]
```

Gemma hidden size 是 `2816`，student hidden size 是 `768`，不能直接做 MSE。
`teacher_pca` 是离线预计算并冻结的：

1. 使用 `350,000,000` 个有效 packed prefill student-token positions，不抽样 hidden positions。
2. 对 teacher layers `2, 4, ..., 30` 的全部 token hidden states 在线累计统计量。
3. 每层只保留 `count`、`running_mean[2816]` 和 `running_M2[2816, 2816]`。
4. 使用 Welford/Chan batch update，按累计 token count 合并 mean/covariance；其结果在浮点
   误差范围内等效于一次性对全部 350M hidden vectors 计算 covariance。
5. 完成 streaming statistics 后，对每层 covariance 做 eigendecomposition，取 top `768`
   个主方向。
6. 固定该层投影矩阵 `teacher_pca[layer]: 2816 -> 768`。

PCA statistics 必须在 GPU 上就地累计。raw teacher hidden batches 不落盘、不进入 CPU DRAM，
处理后立即释放。15 层 float64 covariance 的常驻 VRAM 预算约为 `1 GiB`；最终只保存每层
mean、eigenvalues 和 `2816 x 768` PCA matrix。

当前 wrapper 通过 llama.cpp graph evaluation callback，在目标 layer tensor 完成计算后直接
copy 到 PyTorch 预分配的 CUDA tensor。跨 `n_ubatch` 的 hidden rows 按 token 顺序写入，raw
hidden 不经过 host buffer 或 NumPy。`CudaHiddenPCAAccumulator` 在同一 CUDA device 上以
float64 执行 Welford/Chan mean/M2 update。已验证 64-token 的全部 15 层 mapping，以及
513-token / `n_ubatch=128` 的跨 ubatch 拼接。repo 目前没有正式 350M PCA collection command、
PCA artifacts 和 training path；调用这些缺失入口必须直接报错退出。

蒸馏只执行 prefill。相同的 input token sequence 分别经过 teacher 和 student transformer；
对应层为 `teacher layer 2i -> student layer i`。teacher hidden 投影到 768 维后，直接使用
raw hidden channels 做 soft-target cross entropy：

```python
teacher_h_768 = teacher_h_2816 @ teacher_pca[layer]
teacher_prob = softmax(teacher_h_768.float(), dim=-1)
student_log_prob = log_softmax(student_h_768.float(), dim=-1)
loss_per_token = -(teacher_prob * student_log_prob).sum(dim=-1)
loss_layer = masked_mean(loss_per_token, loss_mask)
loss = mean(loss_layer for each of the 15 mapped layers)
```

```text
CE axis: 768 hidden channels
normalization before softmax: none
temperature: 1.0
teacher gradient: detached
valid positions: loss_mask == true
```

训练 objective 不包含 next-token prediction、teacher argmax hard labels、teacher/student logits
KL、full-vocab KL 或 subset-vocab KL。这里的 CE 专指对应 teacher/student hidden sequence 在
每个 token position 上的 768-channel soft-target cross entropy。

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
training scope: batch size 1, prefill hidden states, CUDA-to-CUDA output only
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
teacher runtime: llama.cpp CUDA numeric and speed gate passes
hidden transport: CUDA-to-CUDA; any host/NumPy hidden path is fatal
PCA statistics: all valid positions included; running count must finish at exactly 350,000,000
runtime configuration: fixed source constants; environment overrides and CPU fallback are forbidden
```

## 8. Student Prefill Evaluation

Student evaluation happens after the corresponding 350M or 10B distillation run. The fixed 100-prompt
set is used for prefill hidden evaluation：

1. 固定一份 `prompts/gemma4_26b_a4b_100.jsonl`，包含 100 条英文 prompt。
   覆盖事实问答、续写、摘要、数学、代码、指令跟随、长上下文、格式化输出、边界 token 等场景。
2. 使用 student 8k tokenizer 产生 input ids，再通过 `new_to_gemma` 生成完全对齐的 teacher
   input ids。
3. teacher 固定为 llama.cpp CUDA Gemma 4 26B A4B QAT Q4 runtime；candidate 固定为当前
   100M student checkpoint。
4. 两边只执行 prefill，不执行 generation。对 15 组 mapped layers 记录：

```text
valid token count
per-layer raw-hidden channel CE
mean raw-hidden channel CE across 15 mapped layers
non-finite value count
```

5. 输出固定为：

```text
reports/project01_student_prefill_hidden_ce_100.json
```

该 evaluation 衡量当前训练 objective 本身。Project01 没有 next-token objective，因此
generated-text exact match、sampling quality、perplexity 和 2048-token generation 不作为 student
acceptance criteria。

报告至少记录：

```json
{
  "teacher_runtime": "llama.cpp-cuda-q4",
  "student_checkpoint": "...",
  "prompt_count": 100,
  "valid_token_count": 0,
  "layer_channel_ce": {},
  "mean_channel_ce": 0.0,
  "non_finite_value_count": 0
}
```
