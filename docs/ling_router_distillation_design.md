# Ling Router 蒸馏设计

当前 canonical design 已迁移至：

[`docs/superpowers/specs/2026-08-13-ling-router-distillation-rewrite-design.md`](superpowers/specs/2026-08-13-ling-router-distillation-rewrite-design.md)

该 spec 固定 Ling FP8 runtime、12-block student、post-norm `router_input_hidden`、two-epoch
8K short training、native-BF16 deferred-long Phase 2/3、10M checkpoint/eval、TensorBoard naming、
OOB generation、loud failure 和正式训练启动合同。

旧版本中的 InclusionAI fork pin、pre-norm target、scaled-FP8 target 与单 epoch `1.87B` 固定预算
已废弃，不得作为实现依据。
