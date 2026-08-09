# Project01 Foundation Model

Date: 2026-08-09
Status: full-tokenizer learnable-projection design approved; runtime implementation pending

The active detailed contract is
`docs/project01_student_distillation_design.md`. This document records the foundation goal,
fixed data, teacher, student shape, and training stages. Earlier 8K-tokenizer and PCA reports are
historical artifacts and do not define the next run.

## 1. Goal

Project01 separates a compact general backbone from future runtime-selected memory experts. The
current milestone trains the backbone only. The teacher's router and experts are not copied into
the student, and the future student memory router remains deferred.

The first student is a 15-layer, hidden-size-768 sanity model with about 132M trainable
parameters. Its purpose is to validate loss behavior, generation, memory use, and the complete
three-process runtime. The architecture must scale to an approximately 600M-trainable-parameter
student without changing tokenizer identity or the distillation objective.

## 2. Corpus

Raw text uses the downloaded official release directly:

```text
dataset: EleutherAI/SmolLM2-135M-10B
split: train
local data: /mnt/s8t/dataset-corpus/EleutherAI/SmolLM2-135M-10B/data/train-*.parquet
shards: 85 / 85
documents: 10,058,156
parquet bytes: 25,564,441,952
columns: text, source
```

All 85 local shards have passed the stored SHA-256 manifest, readable-footer check, and sampled
row check. Project01 uses this release as the only raw corpus. It does not rebuild a separate 10B
mixture.

Instruction and reasoning data uses:

```text
dataset: jingyaogong/minimind_dataset
file: sft_t2t.jsonl
local file: /mnt/s8t/dataset-corpus/jingyaogong/minimind_dataset/sft_t2t.jsonl
bytes: 14,096,018,369
sha256: b5dab3d590b3b4ae3bfeec891ba0c76b0de5acbec4f4b078dcd3912eb1735c79
reference: reference/minimind
```

Non-thinking Phase-1 chat uses complete accepted system/user/assistant messages rendered by the
GGUF template with `enable_thinking=false`; stored reasoning fields and tool samples are excluded.
Complete-thinking trajectories continue to use the verified teacher generation reservoir and its
original prompt-row identity.

Unknown sources, missing shards, schema drift, hash mismatch, malformed JSON, quota shortage, or
invalid message structure terminates the command.

## 3. Tokenizer

Teacher and student use the exact complete tokenizer embedded in the Gemma 4 GGUF:

```text
vocabulary size: 262144
token IDs:        identical for teacher and student
special tokens:   identical for teacher and student
chat template:    embedded GGUF template
```

There is no tokenizer training or reduction. There is no `new_to_gemma`, `gemma_to_new`, token-ID
remapping, decode-and-retokenize replay, or unknown-token fallback. Raw, non-thinking, and thinking
inputs all preserve the GGUF tokenizer's BOS, channel, turn, reasoning, and EOG conventions.

The existing `artifacts/project01/tokenizer/` reduction is retired from the active runtime. It
remains an immutable historical artifact documenting the failed 8K experiment.

## 4. Teacher

The production teacher remains the llama.cpp CUDA runtime over the QAT Q4_0 GGUF:

```text
GGUF: /mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf
llama.cpp source: reference/llama.cpp
hidden size: 2816
layers: 30
vocabulary: 262144
student target layers: 2,4,6,...,30
n_batch: 4096
n_ubatch: 512
long context limit: 131072
```

The wrapper exposes selected raw hidden states directly on CUDA. Short training uses an 8K
teacher context. Long-target materialization uses a 128K teacher context and preserves each
trajectory's complete causal KV state. CPU teacher fallback, host hidden fallback, and alternate
teacher runtimes are forbidden.

The latest verified numeric/speed gate remains:

```text
report: reports/gemma4_26b_a4b_llama_cpp_cuda_teacher_gate.json
2048-token prefill: 7366.366 tok/s
100-step decode: 161.868 tok/s
generated-token match against CPU W4A32 oracle: 100 / 100
```

Changing the student objective does not change this teacher runtime gate.

## 5. Frozen vocabulary geometry

The GGUF tied vocabulary tensor is extracted once into
`artifacts/project01/frozen_gemma_vocabulary/` as an immutable BF16 DVC artifact:

```text
E_teacher: [262144,2816]
values: 738,197,504
size: 1,476,395,008 bytes = 1.375 GiB
requires_grad: false
optimizer state: none
```

The original 2816-dimensional tensor stays explicit. Project01 does not precompress it to a
`[262144,768]` table and does not fold input/output adapters into vocabulary weights.

Student input and output are:

```python
student_input = (E_teacher[input_ids] * sqrt(2816)) @ D_in
student_logits = (student_final_hidden @ U_15) @ E_teacher.T
```

The teacher embedding scale is applied before `D_in`. `D_in[2816,768]` and
`U_15[768,2816]` are independent trainable parameters. The effective input
embedding and LM head are therefore not tied transposes, although they share the same frozen
teacher vocabulary geometry.

## 6. Student architecture

```text
num_hidden_layers:       15
hidden_size:             768
num_attention_heads:     12
num_key_value_heads:      6
head_dim:                 64
intermediate_size:      2048
hidden_act:              gelu_pytorch_tanh
attention pattern:       [sliding, sliding, full] x 5
sliding_window:          1024
attention backend:       FlashAttention 2 varlen
router:                  deferred
```

RoPE, attention normalization/scaling, residual order, RMSNorm, layer-output scales, final norm,
and logit softcap follow the teacher. Each student FFN is one ordinary gated single expert that
learns the combined teacher shared-dense and routed-MoE transformation.

The explicit adapters are:

```text
D_in:      [2816,768]
U_1..U_15: [768,2816], independent per layer
```

Approximate trainable count:

```text
Transformer body:  97,369,743
D_in:               2,162,688
U_1..U_15:         32,440,320
total:            131,972,751
```

Student parameters, gradients, and AdamW moments use BF16. The frozen BF16 vocabulary tensor is
excluded from the optimizer.

## 7. Distillation objective

Teacher layer `2i` maps to student layer `i`:

```python
student_teacher_space = student_hidden[i] @ U_i
loss_i = MSE(student_teacher_space, teacher_hidden[2 * i])
total_loss = mean(loss_i for i in range(1, 16))
```

All 15 layers have equal weight. All real positions participate, including special tokens. Dummy
padding and positions after the exact budget cutoff are excluded. Target tensors are detached;
subtraction, squaring, and reduction use FP32.

The target remains fixed in the teacher's 2816-dimensional space. This avoids the movable-target
collapse risk of a learnable `teacher_hidden @ down_projector` objective.

Training performs no PCA and constructs no vocabulary logits. There is no output KD,
next-token CE, hard-teacher CE, KL, hidden softmax, whitening, centering, or cosine loss. Final
output quality follows from matching:

```text
student_final_hidden @ U_15 ~= teacher_final_hidden
```

Both sides then use the same frozen `E_teacher.T` head.

The active objective identifier is:

```text
full_gemma_raw_hidden_up_mse_v1
```

Every earlier student checkpoint is incompatible for resume.

## 8. Local 100M profile

### Phase 1: 50M randomly mixed short contexts

```text
pure text:          25,000,000 eligible Gemma tokens
non-thinking chat:  25,000,000 eligible Gemma tokens
```

The two strata are mixed at logical-sequence granularity from the beginning to the end of Phase 1.
They do not run sequentially. Each selected sample receives a stable SHA-256 shuffle key derived
from its immutable source identity; sorting the combined manifest by this key gives one exact,
reproducible random-looking order without runtime RNG or an environment-variable seed.

Raw selection retains the deterministic `smollm2-release-weights-striped-row-groups-v1` source
quotas and traversal. Raw documents are `[BOS] + text`, capped at 2,048 tokens, with unconsumed
tails discarded.
Non-thinking samples are complete GGUF-template conversations with `enable_thinking=false`, real
special-token structure, and at most 8,192 tokens. FA2 `cu_seqlens` isolates every logical
sequence even when raw and chat samples share one physical batch.

### Phase 2: teacher-only long-target materialization

Every selected complete-thinking trajectory, from short sequences through the 128K limit, is
replayed by a teacher-only process. Phase 1 contains no thinking samples. The process writes
token/mask metadata and all 15 raw `[tokens,2816]` hidden targets as scaled FP8 E4M3FN with BF16
row scales. It writes no PCA targets or logits.

Fifty million dense long-token targets require approximately `2.112 TB` of raw hidden-value
payload. A fixed free-space safety gate must pass before the first teacher forward. Disk shortage
is fatal.

### Phase 3: 50M complete-thinking tokens

After the teacher exits, the student resumes the exact Phase-1 optimizer and schedule state and
trains from verified Parquet targets. Every sequence remains complete, including the short
thinking trajectories, and uses the smallest fixed compiled bucket plus activation checkpointing
and 2,048-position chunked loss.

The total sanity budget is:

```text
25M pure text + 25M non-thinking chat + 50M complete thinking = 100M
```

The 350M and 10B profiles are blocked until this run passes. Their old configuration files cannot
be interpreted under the new objective.

## 9. Runtime and precision

```text
optimizer:                 vanilla AdamW
peak LR:                   3e-4
betas:                     (0.9,0.95)
epsilon:                   1e-8
weight decay:              0.01
global grad clip:          1.0
optimizer-step target:     131072 real loss positions
student/gradient/moments:  BF16
teacher target storage:    scaled FP8 E4M3FN
target scales:             BF16
hidden loss math:          FP32
```

The three processes remain:

```text
1. mixed short-context teacher+student training
2. teacher-only complete long-target materialization
3. teacher-free complete long-context student training
```

Static student buckets remain `8192,16384,32768,65536,131072`. FA2 and fullgraph static
`torch.compile` are mandatory. Compile graph breaks, recompiles, eager fallback, dtype fallback,
automatic batch/context reduction, CUDA errors, and OOM are fatal.

## 10. Evaluation

After Phase 1, fixed English prompts run in:

```text
raw text mode
GGUF enable_thinking=false chat mode
```

After Phase 3, complete thinking mode is added. Generation uses the full tokenizer, explicit
`U_15`, frozen `E_teacher.T`, natural EOG termination, and a 131,072-token total context cap.
Human-facing output trims special tokens and prints text directly.

Acceptance requires decreasing layerwise hidden MSE and usable generation. Garbled output,
invalid special-token transitions, or failure to terminate fails the sanity result regardless of
the training loss.

## 11. Historical artifacts

The following completed work remains available for analysis but is retired from active training:

```text
8K tokenizer: artifacts/project01/tokenizer/
17.5M PCA:    artifacts/project01/teacher_pca/teacher_pca.pt
PCA report:   reports/project01_teacher_pca_report.json
old 100M checkpoints and long targets: artifacts/project01/student_local_100m_*/
```

No runtime may silently load these assets under `full_gemma_raw_hidden_up_mse_v1`.

## 12. Failure policy

Defaults live in checked-in configuration and explicit CLI arguments. Project01 environment
variables are forbidden. Missing files, provenance mismatch, unsupported tokenizer/template,
invalid special-token structure, non-finite values, disk exhaustion, corrupt shards, CUDA/FA2
failure, compile drift, and OOM terminate immediately with a nonzero exit. There is no silent
fallback.
