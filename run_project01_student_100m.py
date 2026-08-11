#!/usr/bin/env python3
"""Fail-loud parent controller for the three Project01 distillation processes."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from project01_student_config import UNIFIED_PHASE1_CONFIG_PATH


STAGES = ("short-distill", "materialize-long", "long-distill")
PHASE1_STAGES = ("short-distill",)
H100_STAGES = ("materialize-long", "long-distill")
PROJECT_ROOT = Path(__file__).resolve().parent
VENV_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"stale controller temporary file exists: {temporary}")
    encoded = (json.dumps(dict(payload), sort_keys=True, indent=2) + "\n").encode("utf-8")
    with temporary.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def build_stage_commands(
    *,
    profile: Path,
    gate_report: Path,
    output_dir: Path,
    resume_checkpoint: Path | None = None,
) -> dict[str, list[str]]:
    if not VENV_PYTHON.is_file():
        raise FileNotFoundError(f"fixed Project01 Python is missing: {VENV_PYTHON}")
    commands = {
        stage: [
            str(VENV_PYTHON),
            "train_project01_student.py",
            "--profile",
            str(Path(profile)),
            "--gate-report",
            str(Path(gate_report)),
            "--output-dir",
            str(Path(output_dir)),
            "--stage",
            stage,
        ]
        for stage in STAGES
    }
    if resume_checkpoint is not None:
        commands["short-distill"].extend(
            ["--resume-checkpoint", str(Path(resume_checkpoint))]
        )
    return commands


def _run_child(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def _validate_stage_artifact(stage: str, output_dir: Path) -> None:
    required = {
        "short-distill": (
            output_dir / "checkpoints" / "short-complete.pt",
        ),
        "materialize-long": (output_dir / "long_targets" / "manifest.json",),
        "long-distill": (
            output_dir / "checkpoints" / "long-complete.pt",
            output_dir / "final_report.json",
        ),
    }[stage]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"stage {stage} did not publish required artifacts: {missing}")


def _verify_gpu_released(max_used_mib: int = 1024) -> None:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"nvidia-smi GPU release check failed: {result.stderr.strip()}")
    try:
        used = [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    except ValueError as error:
        raise RuntimeError(f"nvidia-smi returned malformed memory data: {result.stdout!r}") from error
    if not used:
        raise RuntimeError("nvidia-smi returned no GPU memory rows")
    if any(value > max_used_mib for value in used):
        raise RuntimeError(f"previous stage did not release GPU memory: used_mib={used}")


def run_controller(
    *,
    profile: Path,
    gate_report: Path,
    output_dir: Path,
    command_runner: Callable[[list[str]], subprocess.CompletedProcess[str]] = _run_child,
    stage_validator: Callable[[str, Path], None] = _validate_stage_artifact,
    gpu_release_checker: Callable[[], None] = _verify_gpu_released,
    stages: Sequence[str] = PHASE1_STAGES,
    resume_checkpoint: Path | None = None,
) -> dict[str, Any]:
    selected_stages = tuple(stages)
    if not selected_stages or any(stage not in STAGES for stage in selected_stages):
        raise ValueError(f"invalid Project01 stage selection: {selected_stages!r}")
    if selected_stages not in {PHASE1_STAGES, H100_STAGES, STAGES}:
        raise ValueError(
            "Project01 stages must be Phase 1, deferred H100 continuation, or all stages"
        )
    output_dir = Path(output_dir)
    resume_checkpoint = None if resume_checkpoint is None else Path(resume_checkpoint)
    if resume_checkpoint is not None:
        if selected_stages != PHASE1_STAGES:
            raise ValueError("short resume cannot be combined with deferred H100 stages")
        if not output_dir.is_dir():
            raise FileNotFoundError(f"short resume output directory is missing: {output_dir}")
        if not resume_checkpoint.is_file():
            raise FileNotFoundError(f"short resume checkpoint is missing: {resume_checkpoint}")
        if not (output_dir / "metrics.jsonl").is_file():
            raise FileNotFoundError("short resume output directory lacks metrics.jsonl")
        completed_stages = []
    elif selected_stages == H100_STAGES:
        if not output_dir.is_dir():
            raise FileNotFoundError(
                f"deferred H100 continuation output directory is missing: {output_dir}"
            )
        short_checkpoint = output_dir / "checkpoints" / "short-complete.pt"
        if not short_checkpoint.is_file():
            raise FileNotFoundError(
                f"deferred H100 continuation checkpoint is missing: {short_checkpoint}"
            )
        completed_stages = list(PHASE1_STAGES)
    else:
        if output_dir.exists():
            raise FileExistsError(
                f"refusing to overwrite controller output directory: {output_dir}"
            )
        output_dir.mkdir(parents=True, exist_ok=False)
        completed_stages = []
    commands = build_stage_commands(
        profile=profile,
        gate_report=gate_report,
        output_dir=output_dir,
        resume_checkpoint=resume_checkpoint,
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "profile": str(profile),
        "completed_stages": completed_stages,
    }
    status_path = output_dir / "controller_status.json"
    _atomic_json(status_path, report)
    try:
        for stage in selected_stages:
            result = command_runner(commands[stage])
            if result.returncode == 130 and stage == "short-distill":
                interrupted_path = output_dir / "short_distill_interrupted_report.json"
                if not interrupted_path.is_file():
                    raise FileNotFoundError(
                        "interrupted short stage did not publish its interrupted report"
                    )
                interrupted = json.loads(interrupted_path.read_text(encoding="utf-8"))
                if interrupted.get("status") != "interrupted":
                    raise RuntimeError("short interrupted report has an invalid status")
                gpu_release_checker()
                report["status"] = "interrupted"
                report["interrupted_stage"] = stage
                _atomic_json(status_path, report)
                return report
            if result.returncode != 0:
                details = result.stderr.strip() or result.stdout.strip() or "no child output"
                raise RuntimeError(
                    f"Project01 stage {stage} exited {result.returncode}: {details}"
                )
            stage_validator(stage, output_dir)
            gpu_release_checker()
            report["completed_stages"].append(stage)
            _atomic_json(status_path, report)
        report["status"] = "complete"
        _atomic_json(status_path, report)
        return report
    except BaseException as error:
        report["status"] = "failed"
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        _atomic_json(status_path, report)
        raise


def parse_cli(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=UNIFIED_PHASE1_CONFIG_PATH)
    parser.add_argument("--gate-report", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    deferred = parser.add_mutually_exclusive_group()
    deferred.add_argument(
        "--include-deferred-h100-stages",
        action="store_true",
        help="explicitly run Phase 2 and Phase 3 after Phase 1",
    )
    deferred.add_argument(
        "--continue-deferred-h100-stages",
        action="store_true",
        help="continue Phase 2 and Phase 3 in an existing Phase-1 output directory",
    )
    parser.add_argument("--resume-checkpoint", type=Path)
    args = parser.parse_args(argv)
    if args.resume_checkpoint is not None and (
        args.include_deferred_h100_stages or args.continue_deferred_h100_stages
    ):
        raise ValueError("short resume cannot be combined with deferred H100 stages")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_cli(sys.argv[1:] if argv is None else argv)
    report = run_controller(
        profile=args.profile,
        gate_report=args.gate_report,
        output_dir=args.output_dir,
        stages=(
            STAGES
            if args.include_deferred_h100_stages
            else H100_STAGES
            if args.continue_deferred_h100_stages
            else PHASE1_STAGES
        ),
        resume_checkpoint=args.resume_checkpoint,
    )
    print(json.dumps(report, sort_keys=True, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
