## 1. Corpus

model: 100M-class backbone
sanity train tokens: 350M
full first train tokens: 10B
dataset recipe: SmolLM2-135M style, single-stage high-quality mix

直接使用 `EleutherAI/SmolLM2-135M-10B`。
需要自己重建 10B token mix，按 `EleutherAI/SmolLM2-135M-10B` dataset card 中的 2T 近似比例缩放：

```text
DCLM-Edu:        5.31B tokens
FineWeb-Edu:     3.54B tokens
Stack-Edu:       0.62B tokens
InfiMM-WebMath:  0.20B tokens
FineMath:        0.17B tokens
Cosmopedia v2:   0.15B tokens
```

## 2. Tokenizer

使用 Gemma 4 tokenizer 的英文高频子集，不重新训练 tokenizer。
保留一个密集 student vocab：

```text
student_id: 0..N-1
new_to_gemma[student_id] = original_gemma_token_id
```

8k vocab

构建流程：

1. 用 Gemma 4 tokenizer 对 `EleutherAI/SmolLM2-135M-10B` 抽样 tokenize。
2. 统计原始 Gemma token 频率。
3. 强制保留 special/control tokens、ASCII punctuation、digits、常用 whitespace pieces、byte fallback tokens。
4. 其余 token 按频率补齐到目标 vocab size。
5. 输出 `new_to_gemma.npy`、`gemma_to_new.json`、以及 student tokenizer wrapper/config。
6. 在 held-out 英文样本上报告 chars/token、bytes/token、byte-fallback rate，用来理解 8k tokenizer 的训练成本。

蒸馏时不让 teacher 重新切文本。student 先用这个子集 tokenizer 得到 `student_input_ids`，再映射成 Gemma 原始 id 喂给 teacher：

```python
teacher_input_ids = new_to_gemma[student_input_ids]
teacher_logits_sub = teacher_logits[..., new_to_gemma]
```

KL loss 计算前，teacher logits 需要在 subset vocab 上重新归一化。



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

## 5. Distillation Plan

蒸馏是本项目主线。

teacher 生产运行时使用本项目 wrapper 管理的 llama.cpp CUDA path。teacher 权重来源是官方 Gemma 4 26B A4B QAT Q4_0 GGUF：

```text
GGUF QAT Q4_0 weights
-> llama.cpp CUDA teacher runtime on RTX 6000 Ada
-> Project01 wrapper returns logits / hidden buffers as tensors
-> PyTorch W4A32 / WFP16A32 / W4ABF16 references guard numeric drift
-> student loss consumes tensors directly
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
teacher_logits_sub = teacher_logits[..., new_to_gemma]
```

Teacher logits 在 subset vocab 上重新归一化后，与 student logits 做 KL。

Gemma hidden size 是 `2816`，student hidden size 是 `768`，不能直接做 MSE。
`teacher_pca` 是离线预计算并冻结的：

1. 对每个被蒸馏的 teacher layer `2, 4, ..., 30`，在训练语料样本上收集一小批 teacher hidden states。
2. 对该层 hidden states 做 PCA/SVD，取 top `768` 个主方向。
3. 固定该层投影矩阵 `teacher_pca[layer]: 2816 -> 768`。

蒸馏时将 teacher hidden 投影到 768 维，再和 student hidden 对齐。

```python
teacher_h_768 = teacher_h_2816 @ teacher_pca[layer]
loss_hidden = mse(norm(student_h_768), norm(teacher_h_768))
```

Loss Schedule:

```text
0B - 1B tokens:    CE only
1B - 10B tokens:   hidden PCA loss
```

不蒸馏 teacher router 或 expert activation；backbone 只有 `1` 个普通 FFN expert。
不做 full-vocab KL；只在 student 8k subset vocab 上蒸馏。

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
implementation: scripts/project01/torch_gemma4_fp16.py
candidate runner: scripts/project01/collect_torch_candidate.py
fixed config: scripts/project01/gate_common.py
```

Q4 CPU implementation artifacts：

```text
GGUF reader: scripts/project01/gguf_reader.py
Q4 CPU model: scripts/project01/torch_gemma4_q4.py
Q4 -> fp16 baseline converter: scripts/project01/convert_q4_gguf_to_fp16_npy_tree.py
Q4 CPU compare gate: scripts/project01/compare_torch_q4_cpu.py
Q4 CPU compare report: reports/gemma4_26b_a4b_torch_q4_cpu_compare.json
fixed PyTorch W4ABF16 reference class: scripts/project01/torch_gemma4_q4.py::TorchGemma4Q4W4ABF16Reference
llama.cpp CUDA teacher gate: scripts/project01/gate_llama_cpp_cuda_teacher.py
llama.cpp CUDA speed baseline: scripts/project01/gate_baselines/llama_cpp_cuda_teacher_speed_baseline.json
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
removed: scripts/project01/compare_torch_q4_gpu.py
kept: scripts/project01/torch_gemma4_q4.py::TorchGemma4Q4ForCausalLM for CPU W4A32 oracle
kept: scripts/project01/torch_gemma4_fp16.py for Q4-derived WFP16A32 reference
kept: scripts/project01/torch_gemma4_q4.py::TorchGemma4Q4W4ABF16Reference for fixed BF16 numeric investigation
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
    logit_token_ids=new_to_gemma,
    return_last_only=False,
)

teacher_logits_sub = teacher_buf.logits
teacher_hidden = teacher_buf.hidden_states[2]
```

llama.cpp teacher extraction backend:

```text
purpose: Project01 distillation buffer extraction from Gemma4 QAT Q4 GGUF
scope: batch size 1, prefill hidden states + subset raw logits, CUDA generation gate
Python facade: scripts/project01/llama_cpp_gemma4_teacher.py::LlamaCppGemma4Teacher
C ABI wrapper: scripts/project01/llama_cpp_gemma4_teacher.cpp
default GGUF: /mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf
default llama.cpp source: reference/llama.cpp
default llama.cpp CUDA build, when present: /mnt/s8t/scratch-up-llm/probes/llama_cpp_build_cuda
default llama.cpp CPU fallback build: /mnt/s8t/scratch-up-llm/probes/llama_cpp_build_cpu
override env: PROJECT01_LLAMA_CPP_DIR, PROJECT01_LLAMA_CPP_BUILD, PROJECT01_LLAMA_CPP_WRAPPER_BUILD_DIR, PROJECT01_LLAMA_CPP_N_GPU_LAYERS
GPU default: all layers offloaded when libggml-cuda.so is present; pass n_gpu_layers=0 for CPU
```

Layer mapping policy:

```text
requested teacher layer k in [1, 29] -> llama.cpp layer_inp[k]
requested teacher layer 30          -> llama.cpp final post-output-norm nextn hidden
raw logits subset                   -> llama_get_logits_ith(ctx, row)[logit_token_ids]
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
uv run python scripts/project01/gate_llama_cpp_cuda_teacher.py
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

当前固定配置：

```text
prompt: Explain why the sky appears blue during the day.
temperature: 0
top_p: 1
max_new_tokens: 2048
cache_length: 4096
torch threads: 8
torch.compile: embed, all transformer blocks, and final logits
```

Project01 scripts do not expose command-line arguments. Run the script only:

```text
.venv/bin/python scripts/project01/run_torch_compiled_prompt2048.py
.venv/bin/python scripts/project01/collect_torch_candidate.py
.venv/bin/python scripts/project01/convert_q4_gguf_to_fp16_npy_tree.py
.venv/bin/python scripts/project01/compare_torch_q4_cpu.py
uv run python scripts/project01/gate_llama_cpp_cuda_teacher.py
```

2048 上限 Torch generation：

```text
script: scripts/project01/run_torch_compiled_prompt2048.py
result: reports/gemma4_26b_a4b_torch_fp16_compiled_prompt7_max2048.json
progress: reports/gemma4_26b_a4b_torch_fp16_compiled_prompt7_max2048_progress.json
```

验收流程：

1. 固定一份 `prompts/gemma4_26b_a4b_100.jsonl`，包含 100 条英文 prompt。
   覆盖事实问答、续写、摘要、数学、代码、指令跟随、长上下文、格式化输出、边界 token 等场景。
2. 固定 generation settings：

```text
temperature: 0
top_p: 1
max_new_tokens: 2048
stop_tokens: Gemma 4 / LM Studio 实际使用的 stop tokens
system_prompt: empty unless explicitly tested
chat_template: Gemma 4 format, must be recorded
```

3. 通过 LM Studio OpenAI-compatible endpoint 跑 GGUF golden，输出：

```text
reports/gemma4_26b_a4b_golden_outputs.jsonl
```

每行至少记录：

```json
{
  "id": 1,
  "prompt": "...",
  "model": "lmstudio-gemma4-26b-a4b-gguf",
  "settings": {},
  "response": "...",
  "finish_reason": "...",
  "latency_ms": 0
}
```

5. 本项目实现优先使用 PyTorch candidate，跑同一份 prompt 和同一套 generation settings，输出：

```text
reports/gemma4_26b_a4b_candidate_outputs.jsonl
```

命令固定为 no-arg：

```bash
cd /mnt/s8t/scratch-up-llm/playground
.venv/bin/python scripts/project01/collect_torch_candidate.py
.venv/bin/python scripts/project01/generate_teacher_gate_report.py
```

6. 生成人工验收用 Markdown：

```text
reports/gemma4_26b_a4b_lmstudio_comparison.md
```

表格格式：

| # | Prompt | LM Studio GGUF Golden | Our Implementation | Notes | Pass? |
|---|--------|------------------------|--------------------|-------|-------|
| 1 | ... | ... | ... | ... | ... |

7. 附带机器辅助 summary，但最终以人工 sign-off 为准：

```text
exact_match_count
near_match_count
clear_divergence_count
empty_output_count
garbled_output_count
template_leak_count
avg_length_delta
```

8. 若 candidate 明显偏离 golden，按以下顺序回溯：

```text
tokenizer
prompt template
special tokens / stop tokens
sampling and decoding settings
position ids
RoPE
attention mask
sliding-window mask
KV cache
RMSNorm
Q/K/V projections
global attention KV sharing
MoE router logits
top-k expert ids
routing weights
expert output combine
shared dense MLP branch
final norm
final logit softcap
```

只有 `reports/gemma4_26b_a4b_lmstudio_comparison.md` 通过人工 sign-off 后，才进入 student 100M backbone、8k tokenizer subset、350M sanity train、10B train 和 distillation pipeline。
