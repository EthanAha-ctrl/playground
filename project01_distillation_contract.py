#!/usr/bin/env python3
"""Single source of truth for Project01 hidden-state supervision points."""

from __future__ import annotations


ROUTER_TEACHER_LAYERS = tuple(range(2, 31, 2))
ROUTER_STUDENT_BLOCKS = tuple(range(1, 16))
FINAL_OUTPUT_TEACHER_LAYER = 30
HIDDEN_OBJECTIVE = "router_input_2to1_aux_output_mse_cosine_v1"


if ROUTER_TEACHER_LAYERS != tuple(2 * block for block in ROUTER_STUDENT_BLOCKS):
    raise RuntimeError("Project01 router supervision must be a strict teacher 2:1 layer pull-down")
if len(ROUTER_STUDENT_BLOCKS) != 15:
    raise RuntimeError("Project01 router student-block contract must contain 15 blocks")
