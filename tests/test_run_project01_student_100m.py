#!/usr/bin/env python3

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from run_project01_student_100m import (
    build_stage_commands,
    parse_cli,
    run_controller,
)


PHASE1_TRAINING_STAGE = "short-distill"
ROLLING_CHECKPOINT_NAME = "phase1-rolling.pt"


class ControllerTests(unittest.TestCase):
    def test_production_entrypoints_share_one_rolling_checkpoint_filename(self) -> None:
        production_sources = (
            Path("train_project01_student.py"),
            Path("run_project01_student_100m.py"),
            Path("run_project01_student_out_of_box.py"),
        )
        problems: list[str] = []
        retired_name = "short-" + "rolling.pt"
        for path in production_sources:
            source = path.read_text(encoding="utf-8")
            if ROLLING_CHECKPOINT_NAME not in source:
                problems.append(f"{path} does not name {ROLLING_CHECKPOINT_NAME}")
            if retired_name in source:
                problems.append(f"{path} still names the retired rolling checkpoint")
        if problems:
            self.fail("production rolling path mismatch: " + "; ".join(problems))

    def test_controller_defaults_to_canonical_phase1_profile(self) -> None:
        parsed = parse_cli(
            [
                "--gate-report",
                "reports/gate.json",
                "--output-dir",
                "artifacts/project01/run",
            ]
        )

        self.assertEqual(parsed.profile, Path("configs/project01_student_phase1.json"))

    def test_resume_checkpoint_is_forwarded_to_the_only_phase1_command(self) -> None:
        checkpoint = Path("artifacts/project01/run/checkpoints") / ROLLING_CHECKPOINT_NAME
        commands = build_stage_commands(
            profile=Path("configs/project01_student_phase1.json"),
            gate_report=Path("reports/gate.json"),
            output_dir=Path("artifacts/project01/run"),
            resume_checkpoint=checkpoint,
        )
        self.assertEqual(
            tuple(commands),
            (PHASE1_TRAINING_STAGE,),
            "canonical controller must build exactly one Phase 1 training command",
        )
        command = commands[PHASE1_TRAINING_STAGE]
        self.assertEqual(
            command[command.index("--resume-checkpoint") + 1],
            str(checkpoint),
        )

    def test_controller_resume_accepts_existing_directory_and_interrupted_child(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "run"
            checkpoint = output_dir / "checkpoints" / ROLLING_CHECKPOINT_NAME
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            (output_dir / "metrics.jsonl").write_text("{}\n", encoding="utf-8")

            def command_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
                self.assertIn("--resume-checkpoint", command)
                (output_dir / "short_distill_interrupted_report.json").write_text(
                    '{"status":"interrupted"}\n',
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 130, stdout="", stderr="")

            report = run_controller(
                profile=Path("configs/project01_student_phase1.json"),
                gate_report=Path("reports/gate.json"),
                output_dir=output_dir,
                resume_checkpoint=checkpoint,
                command_runner=command_runner,
                stage_validator=lambda *_: None,
                gpu_release_checker=lambda: None,
            )

        self.assertEqual(report["status"], "interrupted")
        self.assertEqual(report["completed_stages"], [])

    def test_only_phase1_command_uses_fixed_venv_python(self) -> None:
        commands = build_stage_commands(
            profile=Path("configs/project01_student_phase1.json"),
            gate_report=Path("reports/gate.json"),
            output_dir=Path("artifacts/project01/run"),
        )
        self.assertEqual(
            tuple(commands),
            (PHASE1_TRAINING_STAGE,),
            "canonical controller must not build deferred training commands",
        )
        for stage, command in commands.items():
            self.assertTrue(command[0].endswith("/.venv/bin/python"))
            self.assertEqual(command[1], "train_project01_student.py")
            self.assertEqual(command[command.index("--stage") + 1], stage)

    def test_controller_defaults_to_phase1_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            started: list[str] = []

            def command_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
                started.append(command[command.index("--stage") + 1])
                return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

            report = run_controller(
                profile=Path("configs/project01_student_phase1.json"),
                gate_report=Path("reports/gate.json"),
                output_dir=Path(temporary) / "run",
                command_runner=command_runner,
                stage_validator=lambda *_: None,
                gpu_release_checker=lambda: None,
            )
            self.assertEqual(started, [PHASE1_TRAINING_STAGE])
            self.assertEqual(report["completed_stages"], [PHASE1_TRAINING_STAGE])

    def test_nonzero_child_stops_without_fallback_or_later_stage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            started: list[str] = []

            def command_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
                stage = command[command.index("--stage") + 1]
                started.append(stage)
                return subprocess.CompletedProcess(
                    command,
                    1,
                    stdout="",
                    stderr="CUDA out of memory",
                )

            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                run_controller(
                    profile=Path("configs/project01_student_phase1.json"),
                    gate_report=Path("reports/gate.json"),
                    output_dir=Path(temporary) / "run",
                    command_runner=command_runner,
                    stage_validator=lambda *_: None,
                    gpu_release_checker=lambda: None,
                )
            self.assertEqual(
                started,
                [PHASE1_TRAINING_STAGE],
                "a fatal child failure must not launch a second command or fallback",
            )


if __name__ == "__main__":
    unittest.main()
