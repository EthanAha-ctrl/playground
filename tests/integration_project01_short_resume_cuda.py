#!/usr/bin/env python3
"""Bounded CUDA checkpoint/resume continuity gate for Project01 Phase 1."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Sequence

import torch

from project01_student_checkpoint import (
    CheckpointState,
    TrainingCursor,
    load_checkpoint_strict,
    save_short_rolling_checkpoint_atomic,
)
from train_project01_student import reconcile_short_resume_metrics


LING_PROFILE_NAME = "ling_phase1"
LING_SCHEMA_VERSION = 7
ROLLING_CHECKPOINT_NAME = "phase1-rolling.pt"
LING_TEACHER_MODEL_REVISION = "94219734724fb6be94c2d5574333b499cf8cb632"
LING_RUNTIME_COMMIT = "92c1041123ddd8b40ae6faf7eafabac71a4c0b34"


def _optimizer_step(
    model: torch.nn.Module,
    optimizer: torch.optim.AdamW,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.mse_loss(model(inputs).float(), targets.float())
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("CUDA resume gate loss is non-finite")
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    return float(loss.detach().item())


def _state(
    model: torch.nn.Module,
    optimizer: torch.optim.AdamW,
    *,
    global_tokens: int,
    optimizer_steps: int,
    physical_row: int,
    provenance: dict[str, str],
) -> CheckpointState:
    return CheckpointState(
        model_state=dict(model.state_dict()),
        optimizer_state=optimizer.state_dict(),
        scheduler_state={
            "global_eligible_tokens": global_tokens,
            "optimizer_steps": optimizer_steps,
            "elapsed_seconds": float(optimizer_steps),
        },
        cursor=TrainingCursor(
            phase="phase1",
            global_eligible_tokens=global_tokens,
            phase_eligible_tokens=global_tokens,
            structured_physical_row=physical_row,
        ),
        profile_name=LING_PROFILE_NAME,
        provenance=provenance,
        software_versions={"torch": torch.__version__, "cuda": str(torch.version.cuda)},
    )


def run_gate(workspace: Path) -> dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA resume gate requires CUDA")
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=False)
    checkpoint_path = workspace / ROLLING_CHECKPOINT_NAME
    metrics_path = workspace / "metrics.jsonl"
    provenance = {
        "gate": "project01-phase1-resume-cuda-v1",
        "teacher_model_revision": LING_TEACHER_MODEL_REVISION,
        "runtime_commit": LING_RUNTIME_COMMIT,
    }

    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)
    model = torch.nn.Linear(64, 64, bias=False, device="cuda:0", dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95))
    first_inputs = torch.randn(32, 64, device="cuda:0", dtype=torch.bfloat16)
    first_targets = torch.randn(32, 64, device="cuda:0", dtype=torch.bfloat16)
    first_loss = _optimizer_step(model, optimizer, first_inputs, first_targets)
    first_state = _state(
        model,
        optimizer,
        global_tokens=32,
        optimizer_steps=1,
        physical_row=4,
        provenance=provenance,
    )
    save_short_rolling_checkpoint_atomic(checkpoint_path, first_state)
    expected_parameters = {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }
    metrics_path.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in (
                {"step": 1, "global_eligible_tokens": 32},
                {"step": 2, "global_eligible_tokens": 48},
            )
        ),
        encoding="utf-8",
    )

    del first_inputs, first_targets, first_state, optimizer, model
    gc.collect()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    released_allocated = torch.cuda.memory_allocated()
    if released_allocated != 0:
        raise RuntimeError(
            f"CUDA resume gate retained {released_allocated} allocated bytes after release"
        )

    loaded = load_checkpoint_strict(checkpoint_path, provenance)
    reconcile_short_resume_metrics(
        metrics_path,
        checkpoint_global_tokens=loaded.cursor.global_eligible_tokens,
        checkpoint_optimizer_steps=int(loaded.scheduler_state["optimizer_steps"]),
    )
    resumed_model = torch.nn.Linear(
        64, 64, bias=False, device="cuda:0", dtype=torch.bfloat16
    )
    resumed_optimizer = torch.optim.AdamW(
        resumed_model.parameters(), lr=1e-3, betas=(0.9, 0.95)
    )
    resumed_model.load_state_dict(loaded.model_state, strict=True)
    resumed_optimizer.load_state_dict(loaded.optimizer_state)
    for name, value in resumed_model.state_dict().items():
        if not torch.equal(value.detach().cpu(), expected_parameters[name]):
            raise RuntimeError(f"CUDA resume gate model state drifted at {name}")
    moments = [
        value
        for state in resumed_optimizer.state.values()
        for key, value in state.items()
        if key in {"exp_avg", "exp_avg_sq"}
    ]
    if not moments or any(
        value.device.type != "cuda" or value.dtype != torch.bfloat16 for value in moments
    ):
        raise RuntimeError("CUDA resume gate did not restore BF16 AdamW moments to CUDA")

    second_inputs = torch.randn(32, 64, device="cuda:0", dtype=torch.bfloat16)
    second_targets = torch.randn(32, 64, device="cuda:0", dtype=torch.bfloat16)
    second_loss = _optimizer_step(
        resumed_model,
        resumed_optimizer,
        second_inputs,
        second_targets,
    )
    if all(
        torch.equal(value.detach().cpu(), expected_parameters[name])
        for name, value in resumed_model.state_dict().items()
    ):
        raise RuntimeError("CUDA resume gate second optimizer step changed no parameter")
    second_state = _state(
        resumed_model,
        resumed_optimizer,
        global_tokens=64,
        optimizer_steps=2,
        physical_row=9,
        provenance=provenance,
    )
    save_short_rolling_checkpoint_atomic(checkpoint_path, second_state)
    final = load_checkpoint_strict(checkpoint_path, provenance)
    if final.cursor.global_eligible_tokens != 64:
        raise RuntimeError("CUDA resume gate final token cursor is wrong")
    if final.cursor.structured_physical_row != 9:
        raise RuntimeError("CUDA resume gate final physical-row cursor is wrong")
    if final.scheduler_state["optimizer_steps"] != 2:
        raise RuntimeError("CUDA resume gate final optimizer step is wrong")
    metric_rows = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    if metric_rows != [{"step": 1, "global_eligible_tokens": 32}]:
        raise RuntimeError("CUDA resume gate did not trim speculative metrics")
    return {
        "schema_version": LING_SCHEMA_VERSION,
        "status": "passed",
        "first_loss": first_loss,
        "second_loss": second_loss,
        "first_global_tokens": 32,
        "final_global_tokens": 64,
        "final_optimizer_steps": 2,
        "final_physical_row": 9,
        "released_allocated_bytes": released_allocated,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    report = run_gate(args.workspace)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
