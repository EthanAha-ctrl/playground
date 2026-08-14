# Final review fix wave report

Date: 2026-08-13  
Fix base: `115eebc1a74f85f61d195ef1278b04d0cdc1da70`  
Implementation commit: `c414920` (`test: close final Ling contract review`)

## Status

`DONE_WITH_CONCERNS`。findings 中的 10 项非源码合同均已落盘；顶层源码按任务边界保持不变，
因此 retained suite 保持预期 assertion-red。最终一方法一状态分类为：

```text
TOTAL=174 PASS=83 FAIL=91 ERROR=0 SKIP=0
```

91 个 FAIL 均为 `AssertionError`/unittest assertion failure，明确指向尚未迁移的 Ling 源码合同。
没有 collection error、import error、fixture error 或 skip。

## 变更详情

### 1. 官方 tokenizer/template/EOG

- `tests/test_project01_student_generation.py` 和 `tests/test_project01_student_data.py`
  使用 `<|role_end|>`（id `156895`）、三个官方 role marker、
  `enable_thinking=False`、官方 assistant training prefix 与 generation suffix。
- hermetic tokenizer 记录并精确比较
  `apply_chat_template(..., tokenize=True, add_generation_prompt=...,
  enable_thinking=False)`。
- generation parity test 真实执行 `StructuredChatTrainingStream` 和 OOB builder，并比较 production
  token prefix 与调用合同；独立 Jinja/encode training path 会失败。
- 保留 terminal EOG、visible decode、16-new-token cap、131072 context、空 template fatal 覆盖。
- evaluation marker fixture 同步为官方 EOG。

### 2. Indexed safetensors frozen vocabulary

- `checkpoint_path` fixture 改为 checkpoint directory，内含
  `model.safetensors.index.json` 与两个 distinct shards。
- 官方 keys 固定为 `model.word_embeddings.weight`、`lm_head.weight`、
  `model.norm.weight`；正向 index 没有自定义 digest 字段。
- 覆盖 missing index、missing shard、malformed JSON、wrong index schema、missing official key、
  wrong shape/dtype、nonfinite data、BF16、frozen、untied、independent storage、exact values 和 final
  norm。
- future loader/type 通过 `getattr` 在 test method 内解析，缺失实现是 assertion FAIL，不会造成
  collection error。

### 3. 真实 KDA/MLA student 合同

- 删除测试中的旧 GQA/xFormers constructor 与 callable-dispatch 合同。
- tiny architecture 只使用真实 KDA/MLA 字段；物理 pattern 通过 attention `state_dict` roots 和
  module structure 验证为 `[KDA,KDA,KDA,MLA] * 3`。
- KDA state 精确覆盖 13 个官方成员；MLA state 精确覆盖 8 个官方成员。
- forward hooks 分别挂到 KDA convolution 与 MLA latent projection，证明 9/3 个物理 path 真正执行。
- 保留 12 router taps、router capture 位置、pre-final norm output、独立 frozen vocabulary、
  zero-initialized FFN output、loud shape/dtype/gradient errors 和 nonreentrant checkpoint gradients。

### 4. 官方 raw config 与 engine kwargs

- smoke fixture 使用 `layer_group_size`、`torch_dtype`、`max_position_embeddings` 及全部官方
  KDA/MLA/FP8 fields。
- 对 model/revision/config/architecture、hidden/layers/vocab/context/untied/group、
  experts/top-k/shared、compute dtype、每一个 KDA/MLA 字段和每一个 FP8 字段逐项负向 mutation。
- engine kwargs exact key set 只允许 `model`、`revision`、`dtype`、`quantization`、
  `trust_remote_code`、`cpu_offload_gb`，固定 BF16 compute + FP8 weights 且不允许额外执行路径。

### 5. Collector 唯一 payload schema

- CPU collector fake 和 CUDA integration 均只暴露 `router_inputs` + `final_output`。
- CPU fake 不再提供兼容 `hidden_states` payload；未迁移 collector 对该唯一 schema 的访问失败会转成
  清晰 assertion FAIL。

### 6. Shared production renderer

- generation parity method 使用同一个 tokenizer instance、真实 training stream 和真实 OOB builder。
- training call 必须是 full conversation、`add_generation_prompt=False`；OOB call 必须是 user prompt、
  `add_generation_prompt=True`；两者都必须 tokenize 且关闭 thinking。

### 7. Profile 与 rolling path

- 所有正向 profile fixture 固定为 `ling_phase1`；退役 profile literal 已从 retained tree 删除。
- Parquet、checkpoint、trainer、controller、resume CUDA 与 OOB tests 统一
  `phase1-rolling.pt`。
- controller test 静态读取 trainer/controller/OOB production entrypoints，要求三者包含同一 filename，
  并拒绝旧 rolling filename。

### 8. Canonical doc/config

- canonical JSON 持久化 schema/profile、teacher identity、FP8 weight precision、BF16 compute、完整 raw
  config、tokenizer、indexed safetensors、KDA/MLA、checkpoint 与 rolling filename。
- config tests exact-check 全部 root/nested keys 和 values；future parser contract 对每个 dictionary 做
  missing/extra mutation，并对每个 leaf 做 wrong-value mutation。
- canonical design 明确 BF16 weights rejected、BF16 compute required、官方 tokenizer/index/state/profile/
  path/schema 合同。

### 9. Bytecode cleanup

- 最后一个 Python 命令是最终 retained classifier。
- 该命令结束后只删除 exact `tests/__pycache__`，并立即确认路径不存在。
- 删除后没有再运行 Python。

### 10. Schema generation 7

- checkpoint constant expectation、cursor/provenance contract、periodic publication、Parquet manifest、
  resume CUDA report、canonical config 和 design 全部固定 generation `7`。

## 测试与验证命令

### 调查/迭代 focused commands

1. 基线：

   ```text
   python -m unittest -v tests.test_project01_student_generation \
     tests.test_project01_student_data tests.test_project01_frozen_vocabulary \
     tests.test_project01_student_model tests.test_smoke_vllm_fp8_hidden \
     tests.test_train_project01_student
   ```

   Exit 1；`Ran 84 tests`；native `failures=58`（含 subtest entries）；
   `ERROR=0 SKIP=0`。

2. Indexed safetensors focused：

   ```text
   python -m unittest -v tests.test_project01_frozen_vocabulary
   ```

   Exit 1；top-level `PASS=0 FAIL=7 ERROR=0 SKIP=0`；native failure list 为 15（含 subtests）。

3. Renderer/data focused：

   ```text
   python -m unittest -v tests.test_project01_student_generation \
     tests.test_project01_student_data
   ```

   Exit 1；top-level `PASS=10 FAIL=20 ERROR=0 SKIP=0`；native failure list 为 25（含 subtests）。

4. Cross-contract focused：

   ```text
   python -m unittest -v tests.test_project01_student_config \
     tests.test_project01_student_model tests.test_smoke_vllm_fp8_hidden \
     tests.test_train_project01_student tests.test_project01_teacher_target_parquet \
     tests.test_project01_student_checkpoint tests.test_run_project01_student_100m
   ```

   Exit 1；`Ran 96 tests`；native `failures=68`（含 subtest entries）；
   `ERROR=0 SKIP=0`。

5. 迭代完整 discovery 与 classifier：

   ```text
   python -m unittest discover -s tests -p 'test_*.py' -v
   # custom one-status-per-top-level-method ClassifyingResult runner
   ```

   Discovery exit 1；`Ran 174 tests`；native `failures=126`；classifier：
   `TOTAL=174 PASS=83 FAIL=91 ERROR=0 SKIP=0`。

### Final fresh verification

1. `python -m json.tool configs/project01_student_phase1.json`
   - Exit 0；完整 JSON 解析成功。

2. `python -m unittest discover -s tests -p 'test_*.py' -v`
   - Exit 1；`Ran 174 tests in 3.063s`；native `FAILED (failures=126)`；无 errors/skips。

3. `python tests/integration_project01_student_cuda.py --help`
   - Exit 0；argparse help 正常。

4. `python tests/integration_project01_short_resume_cuda.py --help`
   - Exit 0；argparse help 正常。

5. `python -m unittest tests.integration_project01_teacher_target_fp8_cuda -v`
   - Exit 1；CUDA gate 确实执行；`PASS=0 FAIL=0 ERROR=1 SKIP=0`。
   - 唯一 error 为预期 loud fatal：
     `RuntimeError: CUDA is required for the FP8 teacher-target integration gate`。

6. 最后一个 Python 命令：custom one-status-per-top-level-method retained classifier。
   - Exit 0；`TOTAL=174 PASS=83 FAIL=91 ERROR=0 SKIP=0`。

7. `test -d tests/__pycache__ && rm -rf tests/__pycache__ && test ! -e tests/__pycache__`
   - Exit 0；只删除 exact test bytecode directory；之后未运行 Python。

### Static/boundary checks

- 19 个 `tests/*.py`：exit 0。
- 旧 static forbidden scan：exit 0，无命中。
- expanded retired template/attention/key/profile scan：exit 0，无命中。
- configs 仅一个 JSON，canonical config 存在：exit 0。
- `artifacts/project01` 不存在：exit 0。
- `git diff --check`：exit 0。
- `115eebc..c414920` implementation boundary 仅包含 canonical doc/config 与现有 tests；没有顶层源码、
  environment、reference 或新增第 20 个 test。

## Findings self-review

逐项回读 `final-findings.md` 后，1–10 均有对应 machine-readable assertion 或 canonical
doc/config 条目。expanded scan 对所有新增 forbidden tokens 为零命中。retained suite 的 91 个红态均
来自未迁移顶层源码，没有通过 fallback、compatibility payload 或 skip 隐藏缺口。

## Commit list

- `c414920` — `test: close final Ling contract review`：全部 canonical doc/config/test fixes。
- 本报告由紧随其后的 documentation-only commit 保存；该 commit 不改变实现与测试结果。

## Concerns

- 顶层源码仍是退役实现，这是任务刻意保留的边界；91 个 assertion FAIL 必须由后续源码迁移关闭。
- 当前机器无 CUDA，teacher-target CUDA gate 无法进入 kernel path；它按要求以一个 loud
  `RuntimeError` 结束，未 skip、未 fallback。
