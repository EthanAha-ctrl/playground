# Ling teacher Task 3 release inventory

This file defines the source-controlled boundary for the Task 3 teacher runtime.
Any file omitted from the release set is not a production input.

## Required release set

- `benchmark_ling_teacher_prefill.py`: receipt schema, worker-signed runtime
  evidence, target digest, and benchmark publication.
- `ling_teacher_static_gate.py`: fresh-process eager, COMPILE_ONLY, and rejected
  PIECEWISE orchestration.
- `ling_teacher_selection.py`: self-contained selection receipt publisher,
  validator, loader, and current-provenance gate.
- `ling_teacher.py`: production teacher construction and secure artifact reader.
- `ling_phase1.py` and `ling_phase2.py`: production consumers that require the
  current COMPILE_ONLY selection.
- `install_ling_runtime.py`, `ling_contract.py`, and
  `configs/ling_router_distillation.json`: transactional runtime installer and
  provenance contract.
- `patches/vllm_bailing_moe_v3_taps.patch`: current vLLM runtime patch.
- `patches/vllm_bailing_moe_v3_taps_v39.patch`: the only active migration
  predecessor accepted by the installer.
- `tests/test_ling_teacher_prefill.py`, `tests/test_ling_teacher_static_gate.py`,
  `tests/test_ling_teacher_selection.py`,
  `tests/test_ling_teacher_production_consumption.py`,
  `tests/test_ling_teacher.py`, `tests/test_vllm_ling_taps_patch.py`, and
  `tests/test_install_ling_runtime.py`: required CPU contracts.
- `tests/integration_ling_teacher_cuda.py`: the single CUDA-marked clean-runtime
  integration gate.

## Generated evidence, never a source input

`artifacts/`, `cache/ling-teacher-prefill/`, `runs/`, `/tmp/ling-*`, and
`.superpowers/sdd/**/task-3-*.log` contain generated receipts, caches, probe
artifacts, and logs. The gate may consume a receipt only after validating its
embedded source inventory and current runtime provenance. No generated cache or
historical probe is copied into a fresh identity.

## Patch archive policy

Versions `v1` through `v38` are diagnostic history only. They are excluded from
the release set, installer predecessor allow-list, runtime receipt, and source
inventory. They remain local until the final runtime migration and clean CUDA
integration complete, then must be removed before the Task 3 commit.

`v39` is retained because it is the immediate predecessor named by the
transactional installer. Its SHA256 is pinned in installer code and tested.
No other archived patch may be accepted by migration code.
