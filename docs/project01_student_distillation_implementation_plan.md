# Project01 Student Distillation Implementation Plan (Superseded)

Date: 2026-08-07
Status: superseded

This historical same-process implementation plan has been replaced by
`docs/project01_three_stage_distillation_implementation_plan.md`.

The active runtime uses three isolated processes: 8K short distillation, 128K teacher-only
scaled-FP8 Parquet materialization, and teacher-free long-context distillation with activation
checkpointing and chunked loss. Do not restore the former dynamic-shape or same-process 128K
trainer.
