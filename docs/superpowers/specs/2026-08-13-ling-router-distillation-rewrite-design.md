# Ling Router Distillation Rewrite Design

日期：2026-08-13  
状态：已批准，等待实现

## 1. 目标

本项目构建一个可以复用的 router research backbone。当前 student 不安装 router、routed
experts、expert bias 或 top-k routing。Student 依靠 trainable attention、norm 和 shared FFN
逼近 Ling-3.0-tiny teacher；未来可以在每个兼容的 `router_input_hidden` 后接入对应 teacher
layer 的 frozen router/MoE，继续研究 expert plasticity。

本次工作直接重写 repo root 的 production source。旧 Gemma、GGUF、llama.cpp 路径以及兼容
adapter 全部退出 production boundary。任何 unsupported path、contract drift 或数据损坏均直接
失败，禁止 silent fallback。

## 2. 已选择的实现路径

评估过三条路径：

1. 在旧 Gemma source 上增量修改。旧 teacher、tokenizer、PCA/FP8 target 和 checkpoint 假设
   互相缠绕，修改面难以审计，因此放弃。
2. 在 repo root 做 flat rewrite，仅保留已经验证过的算法和运行语义。这是选定方案。
3. 新建 package 并保留旧 module compatibility layer。额外边界不服务当前目标，因此放弃。

新实现可以复用旧代码的行为合同和经过验证的小型算法；production modules、schema 和测试均
以 Ling 为唯一模型重新命名和实现。

## 3. Teacher 与 runtime 合同

唯一 teacher checkpoint：

```text
path:     /mnt/s8t/lm_studio/models/Ling-3.0-tiny-fp8
revision: 94219734724fb6be94c2d5574333b499cf8cb632
```

固定 runtime：

```text
Torch:       2.13.0+cu130
CUDA toolkit root: /mnt/s8t/scratch-up-llm/playground/cache/toolchains/cuda-13.3.73
CUDA home:   <CUDA toolkit root>/usr/local/cuda-13.3
nvcc:        exact release 13.3, V13.3.73
host root:   /mnt/s8t/scratch-up-llm/playground/cache/toolchains/gcc15-15.3.1
host C:      <host root>/usr/bin/gcc-15, exact 15.3.1
host C++:    <host root>/usr/bin/g++-15, exact 15.3.1
vLLM commit: ba1cdcfcf05f581d1f58cc911644fed62317c8c6
FlashInfer:  0.6.16.post4
weights:     FP8 E4M3 block-quantized
compute:     BF16
activations: BF16
```

Host compiler 由 Fedora 官方签名的 `gcc15-15.3.1-1.fc44` 和
`gcc15-c++-15.3.1-1.fc44` RPM 以 rootless 方式安装。bootstrap 固定两个 Koji HTTPS URL、文件名、
SHA256 和签名 fingerprint；先在同一父目录的 temporary root 下载、验 hash、执行 `rpmkeys -Kv`、
用 `rpm2cpio | cpio` 等价流程解包、保留 `sources/*.rpm`、验证 compiler version 和最小 C++
compile/run，再原子发布。已有 root 只允许 exact validation 后幂等返回，任何 drift 都 fatal，不调用
dnf、sudo 或 system compiler fallback。

完整 tree inventory 对所有 regular files 绑定 POSIX relative path、size、SHA256，对所有 symlink 绑定
relative path 和 relative target；拒绝 absolute、broken、escaping symlink 及其他 file types。Canonical
summary 固定为 digest `f3af3fa4194d942e7d95ac05517297ff50c0c44015832bc8b7bf9a0f8315cd76`、
1118 regular files、352652585 bytes、30 symlinks。Host compiler preflight 必须在任何 runtime
download、pip install 或 uninstall 前重算并 exact compare inventory summary 与 source RPM hashes，
且验证两个绝对、非 symlink executable 和一致的 `15.3.1` version；xFormers build 固定使用上述
rootless `CC`/`CXX`。

系统 `/usr/local/cuda-13.1` 的 `nvcc V13.1.115` 在 Fedora 44/glibc 2.43 上会稳定触发
`rsqrt`/`rsqrtf` exception specification 冲突：CUDA `crt/math_functions.h` 与 glibc
`bits/mathcalls.h` 对同名函数的声明不兼容。该失败发生在真实 CUDA header compile 阶段，host
compiler version check 无法发现。设计不采用 header patch、`-U_GNU_SOURCE`、
`-allow-unsupported-compiler` 或其他注入 flag。

CUDA 编译工具链改为 NVIDIA 官方 Fedora 44 repository 的 rootless、pinned CUDA 13.3.73 最小
source set。Bootstrap 固定 `73CD9B30.pub` 和 19 个 RPM 的 HTTPS URL、SHA256、完整 signing
fingerprint `129994480ec63d2789bc98e490dfed2f73cd9b30` 与 embedded RPM key ID
`90dfed2f73cd9b30`。它使用隔离 temporary rpmdb import key，逐个验证 signature/digests/key ID，
安全检查 cpio members 后解包，保留 `sources/`，验证完整 staged tree inventory，再用 pinned
`g++-15` 执行包含 CUDA kernel/header 的 C++17 `sm_89` compile+link 和 CPU main，最后原子发布。
已有 root 仅允许 read-only exact validation 后复用。Canonical CUDA tree summary 为 digest
`0d19581c67cc4f299db155f9304e46cad40690a362a17e0581a0cc7dbeb6c36d`、2195 regular files、
653163382 bytes、6 symlinks。

Torch `2.13.0+cu130` 继续提供 CUDA 13.0 runtime ABI；xFormers 使用 CUDA 13.3 build toolkit。
二者保持 CUDA major 13，xFormers receipt 的 `build_cuda` 必须精确为 `1303`，runtime Torch CUDA
snapshot 仍精确为 `13.0`。Host compiler、CUDA toolchain、真实 nvcc compile/link smoke 必须依次在
任何 runtime download、pip install、uninstall 或 temporary vLLM mutation 之前通过。

nvcc 官方支持的 `NVCC_PREPEND_FLAGS` 或
`NVCC_APPEND_FLAGS` 只要存在就必须在 mutation 前 fatal，包括空值或看似无害的值；禁止 unset、
sanitize 以及任何 `-allow-unsupported-compiler` 注入路径。Host compiler 与 CUDA toolchain
snapshots 同时进入 provenance 和 atomic runtime receipt；两者都包含完整 inventory summary 与
source hashes，reuse 也必须在 mutation 前复验。

Teacher identity、model revision、raw config、tokenizer files、safetensors index、shard set、
runtime commit 和 dependency versions 都进入 provenance。FP8 weights 与 BF16 activations 是
两个独立合同。INT4、CPU teacher、reduced-context retry、different model revision 和 automatic
runtime fallback 均不受支持。

Ling 结构固定为：

```text
vocabulary:        157,184
hidden width:      1,536
teacher blocks:    24
attention pattern: [KDA, KDA, KDA, MLA] x 6
context:           131,072
routed experts:    128, top-8
router groups:     8, select top-4 groups
routed scaling:    2.5
shared experts:    1
```

Teacher target extraction 必须从真实 vLLM Ling block data flow 采集。Hook 缺失、重复触发、顺序
错误、dtype/shape drift 或非有限值全部 fatal。

## 4. Tokenizer 与 rendering

Training、periodic eval 和 OOB generation 共用 checkpoint 官方 tokenizer 与
`apply_chat_template`：

```text
enable_thinking=false
training add_generation_prompt=false
OOB add_generation_prompt=true
EOG=<|role_end|>, id=156895
```

Training assistant turn 在可见回答之前包含官方 non-thinking prefix。OOB prompt suffix 必须与
training assistant prefix token-by-token 相同。独立 Jinja renderer、手写 role markers、silent
token replacement 和 tokenizer fallback 均禁止。

## 5. Student 架构

Student 固定为：

```text
blocks:            12
hidden width:      1,536
vocabulary:        157,184
context:           131,072
attention pattern: [KDA, KDA, KDA, MLA] x 3
```

Depth mapping：

```text
S1  -> (T1,  T2)
S2  -> (T3,  T4)
...
S12 -> (T23, T24)
```

每个 student block 包含 trainable attention、parameterized norms 和 shared FFN。当前 student
不包含 router、routed experts、expert bias 或 routing decision loss。

Input embedding 与 LM head 从 teacher 精确复制，保持 independent storage 并冻结。Model-wide
final RMSNorm 也从 teacher 复制并冻结。这些参数不得进入 optimizer。

### 5.1 初始化

Attention 与其 input norm 从 pair 内 attention 类型匹配的 teacher block 初始化；pair 中存在
两个匹配候选时优先使用第二层：

```text
S1<-T2   S2<-T3   S3<-T6   S4<-T8
S5<-T10  S6<-T11  S7<-T14  S8<-T16
S9<-T18  S10<-T19 S11<-T22 S12<-T24
```

Student `Si` 的 trainable post-attention norm 和 shared FFN 从 teacher `T2i` 初始化。

## 6. Supervision

每个 teacher block 的真实 MoE data flow 为：

```text
attention residual sum
-> parameterized post_attention_layernorm
-> router/MoE input
```

`teacher_router_input_hidden[T2i]` 精确定义为 teacher `T2i` parameterized
`post_attention_layernorm` 的输出，也就是实际送入该层 router/MoE 的 hidden state。

`student_router_input_hidden[Si]` 是 student `Si` trainable post-attention norm 的输出。十二个
alignment 为：

```text
S1<->T2, S2<->T4, ..., S12<->T24
```

Student `S12` 的 complete block output 另外对齐 teacher `T24` complete block output；两者都在
model-wide final RMSNorm 之前采集。

Loss 在 FP32 中计算：

```text
alignment(x, y) = 0.5 * raw_mse(x, y) + 0.5 * cosine_loss(x, y)
total = (sum(12 router_input_hidden alignments) + final_output alignment) / 13
```

当前阶段不训练新 router，也不蒸馏 router logits、top-k decisions 或 expert activations。
Future attachment point 为每个 `student_router_input_hidden[Si]`，对应 teacher `T2i` frozen
router/MoE。

## 7. Short 8K packing

Phase 1 largely preserves the verified Gemma short packer semantics：

- 每个合法 logical conversation 必须整体小于等于 8,192 tokens；conversation 不拆分。
- 多个 logical conversations concatenated 到一个 static 8,192-token physical batch。
- 每个 conversation 拥有独立 `cu_seqlens`，position 从零重新开始，attention 禁止跨 conversation。
- Physical batch 不足 8K 时添加 dummy slots；dummy eligible/loss masks 全 false。
- MiniMind corpus 中形如 `[user(system instruction), user, assistant, ...]` 的 published legacy
  encoding，仅在第二条开始严格交替且最终为 assistant 时，将第一条 role 恢复为 `system`；所有 content
  保持原样。其他非法 role order 立即失败。
- Schema error、非法 role order、错误 EOG/template contract 立即失败。
- Tool samples 与超过 131,072 tokens 的 samples 属于显式统计的 semantic rejections；长度为
  8,193..131,072 的完整 conversations 记入 deferred-long manifest，不进入 Phase 1 teacher/student
  batch。unknown rejection/deferred category 立即失败。

Teacher 对每个 logical conversation 独立执行，再按照 student packed order 拼接十二个 target 和
final target。拼接后的 shape、sequence boundaries 和 token identity 必须逐项一致。

## 8. 三阶段训练

### 8.1 Phase 1：two-epoch online short distillation

Structured JSONL 按 physical row 顺序完整扫描两个 epoch。Epoch 0 将 Ling-tokenized 长度为
8,193..131,072 的完整 conversations 以 row identity、token/mask digest 和 provenance 写入 atomic
deferred-long manifest；epoch 1 对相同 rows 逐项重算并验证，不重复发布。训练前只运行 deterministic stratified
sample，使用 Ling tokenizer 粗略估算单 epoch eligible-token 数；禁止为了精确计数预扫描完整
corpus。

Phase 1 teacher 在线生成 native-BF16 targets。Targets 只保留当前 pipeline window，loss 完成后
释放；Phase 1 不写 Parquet。

Global tokens、optimizer、scheduler 和 TensorBoard step 跨 epoch 连续。Checkpoint cursor 包含
`epoch_index`、`physical_row`、optimizer step 和 token counters，可以从一个完整 optimizer
boundary 精确恢复。两个 epoch 完成后的实际 Phase 1 eligible-token 数记为 `A`。

### 8.2 Phase 2：deferred-long materialization

Phase 2 long threshold：

```text
ceil(A / 6)
```

Deferred conversations 按 Phase 1 manifest 顺序重放。Teacher 为每条完整 trajectory 生成十二个
`router_input_hidden` targets 与 T24 final target，保持 native BF16。累计 eligible tokens 达到
threshold 时，当前 trajectory 继续运行到完整结束并完整发布，因此最终 materialized token 数
允许略高于 `A/6`。Manifest 的全部完整 conversations 仍不足 threshold 时立即失败；禁止循环或
复制 trajectories。

每个 Parquet shard 保存：

- input token IDs、positions、valid/eligible masks；
- 十二个 BF16 hidden tensors 和一个 BF16 final tensor 的 raw bytes；
- 每个 tensor 的 dtype、shape、student block key 和 token range；
- source row identity、trajectory identity、provenance 和 digest。

不保存 FP8 values/scales，不执行 target quantize/dequantize。BF16 round-trip 必须 bitwise identical。

Manifest 只发布连续完整前缀。Writer 使用 bounded queue、ordered publication、temporary file、
flush/fsync 和 atomic rename。Resume 只接受经过完整验证的连续 prefix。

### 8.3 Phase 3：teacher-free long distillation

Phase 3 从 Phase 1 complete checkpoint 继续。启动前完整验证 deferred manifest、target manifest、
所有 shard sizes/digests、tensor schema 和 provenance。Phase 2 同时为 fixed periodic-eval prompt set
物化 native-BF16 teacher oracle；Phase 3 启动时一并验证 oracle manifest、prompt token identity、tensor
schema 和 digest。验证完成后使用 bounded ordered prefetch 读取 BF16 targets，teacher 不构造且不驻留
GPU。Phase 3 periodic eval 使用该 immutable oracle，缺失或 provenance drift 立即失败。

Phase 3 消费 Phase 2 发布的所有完整 trajectories。最后一条 trajectory 不截断，不使用 global
exact-budget mask。Global token、optimizer、scheduler 和 TensorBoard state 从 Phase 1 继续。

## 9. Scheduler、checkpoint 与 publication

Optimizer 与 token-based cosine schedule 延续旧 Gemma 参数合同。启动前的 stratified sample
估算单 epoch token 数 `E_hat`，projected global training total 固定为
`2 * E_hat + ceil((2 * E_hat) / 6)`；sample definition、sample result 和 tokenizer hash 进入
provenance。Scheduler state 完整写入 checkpoint。Projected schedule 已走完后，learning rate
按明确合同保持 `peak_lr * final_lr_fraction`，不会重新上升或发生隐式重启。

Checkpoint/eval milestone 以 actual global eligible tokens 从零锚定，每跨过 10,000,000 tokens，
在下一个完整 optimizer boundary 执行：

```text
atomic checkpoint
-> periodic evaluation
-> TensorBoard publication
-> periodic_eval_metrics.jsonl append
```

Epoch 1 EOF、Phase 1 EOF 和 Phase 3 EOF 也发布 checkpoint 与 evaluation。Rolling checkpoint
原子替换固定 path；phase-complete checkpoints 独立保留。Checkpoint 包含 model、optimizer、
scheduler、cursor、RNG state、elapsed time、runtime/model/data provenance 和 metric purge boundary。

如果 checkpoint 已成功而后续 eval 失败，checkpoint 保留。Resume 检测缺失的 eval record，在继续
训练前补跑相同 checkpoint boundary 的 eval。任何 publication failure 都必须传播。

Phase 2 不发布 optimizer checkpoint；其 progress 由 deferred/target manifests 和 ordered shard
prefix 表达。

## 10. Eval、OOB 与 TensorBoard

每个 10M milestone 使用固定 prompt subset 做 prefill eval。Phase 1 使用 training-resident teacher；
Phase 3 使用 Phase 2 物化并验证的 immutable teacher oracle。两阶段都记录：十二个 hidden
alignments、final-output alignment、teacher/student entropy、top-1 agreement和 non-finite count。

Standalone OOB command 从指定 checkpoint 做 autoregressive generation。Phase 1/3 complete
checkpoint 运行完整 fixed-prompt generation report。Generation 使用 independent frozen LM head，
并且只允许 official EOG、context exhaustion 或 explicit new-token cap 作为 stop reason。

TensorBoard 使用 student/generic naming。禁止在 tag、metric field 或 plot label 中写
`teacher_layer_2...24`。固定命名 family：

```text
loss/total
loss/hidden_mse
loss/hidden_cosine_loss
loss/hidden_layer_1_mse ... loss/hidden_layer_12_mse
alignment/hidden_layer_1_cosine_similarity ... hidden_layer_12_cosine_similarity
loss/final_output_mse
alignment/final_output_cosine_similarity
eval/hidden_layer_1_mse ... eval/hidden_layer_12_mse
eval/teacher_entropy
eval/student_entropy
eval/top1_agreement
optimization/*
performance/*
memory/*
progress/*
```

`T2i` mapping 只存在于 contract、teacher target provenance 和 manifests。

## 11. Source layout

Production source 保持 flat repo-root layout：

```text
ling_contract.py
ling_teacher.py
ling_student.py
ling_data.py
ling_targets.py
ling_loss.py
ling_checkpoint.py
ling_launch.py
ling_phase1.py
ling_phase2.py
ling_phase3.py
train_ling_student.py
evaluate_ling_student.py
run_ling_student_oob.py
observe_ling_phase1_launch.py
install_ling_runtime.py
```

Stage modules 各自只负责一个阶段；controller 只做严格参数解析、preflight、stage dispatch 和最终
report publication。共享 module 不读取环境变量来改变 contract。

## 12. Loud failure 与 artifact safety

以下情况必须立即终止：

- model/runtime/tokenizer/config/provenance drift；
- target hook 缺失、重复、顺序错误、shape/dtype 错误或非有限 tensor；
- CUDA kernel 缺失、OOM、unsupported KDA/MLA execution；
- checkpoint/manifest/digest/cursor mismatch；
- stale temporary file、destination collision、partial shard；
- eval、TensorBoard、JSONL 或 filesystem publication failure；
- test collection error、skip、compatibility path 或 silent retry。

可变 rolling checkpoint 采用 temporary file、flush/fsync 和 atomic rename；immutable final artifacts
采用 fsynced temporary + exclusive hard-link publication，任何 racing destination 都 fatal。Fresh run 默认拒绝已有 output
directory；resume 必须显式提供并完成全部 provenance checks。

Fresh Phase 1 launch bundle 使用 manifest-last 逻辑事务。CPU student weight mapping、runtime、
official tokenizer、100 prompts、sampled corpus 和 output freshness 全部验证后，trainer exclusive
创建 run directory，先原子发布 `resolved_config.json`，最后原子发布 `run_manifest.json` 作为
commit marker。Manifest self digest 绑定 trainer PID、`/proc/<pid>/stat` start ticks、argv、Python
executable、source config path/hash、resolved-config raw hash、run directory，以及包含 sample definition、
sample result 和 tokenizer hashes 的 run provenance digest。
两文件、任一 temporary、symlink、digest 或 process identity 不一致都必须 fatal；不自动清理 partial
launch directory。Bundle commit 与复验发生在 CUDA student allocation 和 teacher construction 前。

## 13. Verification

Required tests：

1. Student 物理结构、KDA/MLA pattern、初始化 mapping、frozen/trainable 参数集合。
2. Parameterized post-attention norm output 的 teacher/student target semantics。
3. 十二个 taps、T24 pre-final target、13-way FP32 loss 与 gradient flow。
4. 8K concatenation、position restart、block-diagonal attention、dummy masks、two-epoch resume。
5. Native-BF16 Parquet bitwise round-trip、ordered publication、digest audit 和 complete-trajectory
   threshold crossing。
6. 10M checkpoint/eval order、checkpoint-success/eval-failure recovery、TensorBoard purge boundary。
7. Fixed prompt prefill eval、independent LM head、non-thinking renderer 和 OOB EOG termination。
8. 真实 Ling FP8 teacher target smoke。
9. CUDA forward/backward/checkpoint/resume smoke。
10. 小型 Phase 1 -> Phase 2 -> Phase 3 end-to-end fixture。

Test suite 必须完整收集且无 error、skip 或 xfail。真实 CUDA/runtime gates 与 unit tests 分开运行，
两者都通过才允许启动正式训练。

## 14. 正式训练启动

全部实现和 required gates 通过后，controller 在 fresh output directory：

```text
/mnt/s8t/scratch-up-llm/playground/runs/ling-router-distill
```

启动 tmux 前显式建立并验证 non-symlink `runs` 父目录；formal output child 与 formal log 必须仍然
不存在。Output child 继续由 controller exclusive 创建，禁止 launcher 预建该 child。

启动正式 Phase 1 two-epoch job。Job 使用持久化 terminal session，session name 固定为
`ling-router-phase1`。Launch 只有在以下条件全部可观察后才算成功：

1. persistent session 存活；
2. trainer process 存活；
3. run manifest 与 resolved config 已原子发布，并验证 PID/start ticks、config 和 provenance binding；
4. 第一条 training metric 已写入 JSONL；
5. TensorBoard event file 已出现；
6. GPU 显存与 target pipeline 已开始工作。

任一条件失败均报告 fatal launch failure，不留下“已启动”的成功结论。

`observe_ling_phase1_launch.py` 在 bounded loop 中执行这六项联合验证，成功后 exclusive 发布
`launch-observation.json`；tmux death、PID/start ticks/executable/cmdline drift、artifact/metric/TensorBoard
损坏、`nvidia-smi` error 或 timeout 全部直接失败。
