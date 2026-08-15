# Ling Router 蒸馏设计

当前 canonical design 已迁移至：

[`docs/superpowers/specs/2026-08-13-ling-router-distillation-rewrite-design.md`](superpowers/specs/2026-08-13-ling-router-distillation-rewrite-design.md)

该 spec 固定 Ling FP8 runtime、12-block student、post-norm `router_input_hidden`、two-epoch
8K short training、native-BF16 deferred-long Phase 2/3、10M checkpoint/eval、TensorBoard naming、
OOB generation、loud failure 和正式训练启动合同。

Short renderer 显式兼容 MiniMind corpus 的 legacy 首条 system-in-user encoding：仅对
`[user, user, assistant, ...]` 且后缀严格交替的记录恢复首条 `system` role，content 不变；其他异常
role order 继续 fatal。

正式 Phase 1 由 controller 显式传入 launch identity。CPU student mapping、runtime、tokenizer、
prompt 与 sampled corpus preflight 全部完成后，trainer 才 exclusive 创建 output，并按
`resolved_config.json` → `run_manifest.json` 的顺序持久化 launch bundle；manifest 作为 commit
record，绑定 PID/start ticks、argv、source/resolved config digests，以及包含 sampled-corpus result、
tokenizer hashes 的完整 run provenance。Bundle
验证成功后才允许 CUDA model allocation 和 teacher construction。

正式启动由 `observe_ling_phase1_launch.py` 在有限时间内联合验证 tmux、live process identity、
launch bundle、首条 finite metric、非空 TensorBoard event 和 trainer GPU allocation；六项全部成立后
才写入 `launch-observation.json` 成功凭据。

旧版本中的 InclusionAI fork pin、pre-norm target、scaled-FP8 target 与单 epoch `1.87B` 固定预算
已废弃，不得作为实现依据。
