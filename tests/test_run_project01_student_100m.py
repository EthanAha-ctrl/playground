#!/usr/bin/env python3

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from run_project01_student_100m import (
    H100_STAGES,
    PHASE1_STAGES,
    STAGES,
    build_stage_commands,
    parse_cli,
    run_controller,
)


class ControllerTests(unittest.TestCase):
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

    def test_resume_checkpoint_is_forwarded_only_to_short_stage(self) -> None:
        checkpoint = Path("artifacts/project01/run/checkpoints/short-rolling.pt")
        commands = build_stage_commands(
            profile=Path("configs/project01_student_100m.json"),
            gate_report=Path("reports/gate.json"),
            output_dir=Path("artifacts/project01/run"),
            resume_checkpoint=checkpoint,
        )
        self.assertEqual(
            commands["short-distill"][commands["short-distill"].index("--resume-checkpoint") + 1],
            str(checkpoint),
        )
        for stage in H100_STAGES:
            self.assertNotIn("--resume-checkpoint", commands[stage])

    def test_controller_resume_accepts_existing_directory_and_interrupted_child(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "run"
            checkpoint = output_dir / "checkpoints" / "short-rolling.pt"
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
                profile=Path("configs/project01_student_100m.json"),
                gate_report=Path("reports/gate.json"),
                output_dir=output_dir,
                resume_checkpoint=checkpoint,
                command_runner=command_runner,
                stage_validator=lambda *_: None,
                gpu_release_checker=lambda: None,
            )

        self.assertEqual(report["status"], "interrupted")
        self.assertEqual(report["completed_stages"], [])

    def test_controller_cli_resume_conflicts_with_h100_modes(self) -> None:
        common = [
            "--profile", "configs/project01_student_100m.json",
            "--gate-report", "reports/gate.json",
            "--output-dir", "artifacts/project01/run",
            "--resume-checkpoint", "artifacts/project01/run/checkpoints/short-rolling.pt",
        ]
        parsed = parse_cli(common)
        self.assertEqual(parsed.resume_checkpoint.name, "short-rolling.pt")
        with self.assertRaisesRegex(ValueError, "resume"):
            parse_cli(common + ["--include-deferred-h100-stages"])

    def test_commands_use_fixed_venv_python_and_stage_order(self) -> None:
        commands = build_stage_commands(
            profile=Path("configs/project01_student_100m.json"),
            gate_report=Path("reports/gate.json"),
            output_dir=Path("artifacts/project01/run"),
        )
        self.assertEqual(tuple(commands), STAGES)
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
                profile=Path("configs/project01_student_100m.json"),
                gate_report=Path("reports/gate.json"),
                output_dir=Path(temporary) / "run",
                command_runner=command_runner,
                stage_validator=lambda *_: None,
                gpu_release_checker=lambda: None,
            )
            self.assertEqual(started, list(PHASE1_STAGES))
            self.assertEqual(report["completed_stages"], list(PHASE1_STAGES))

    def test_explicit_h100_run_executes_all_stages_and_validates_between_processes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            calls: list[tuple[str, str]] = []

            def command_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
                stage = command[command.index("--stage") + 1]
                calls.append(("run", stage))
                return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

            def validator(stage: str, _output_dir: Path) -> None:
                calls.append(("validate", stage))

            def gpu_checker() -> None:
                calls.append(("gpu", "idle"))

            report = run_controller(
                profile=Path("configs/project01_student_100m.json"),
                gate_report=Path("reports/gate.json"),
                output_dir=Path(temporary) / "run",
                command_runner=command_runner,
                stage_validator=validator,
                gpu_release_checker=gpu_checker,
                stages=STAGES,
            )
            self.assertEqual(report["status"], "complete")
            self.assertEqual(
                calls,
                [
                    ("run", "short-distill"),
                    ("validate", "short-distill"),
                    ("gpu", "idle"),
                    ("run", "materialize-long"),
                    ("validate", "materialize-long"),
                    ("gpu", "idle"),
                    ("run", "long-distill"),
                    ("validate", "long-distill"),
                    ("gpu", "idle"),
                ],
            )

    def test_deferred_h100_continuation_reuses_completed_phase1_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "run"
            checkpoint = output_dir / "checkpoints" / "short-complete.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            started: list[str] = []

            def command_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
                started.append(command[command.index("--stage") + 1])
                return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

            report = run_controller(
                profile=Path("configs/project01_student_100m.json"),
                gate_report=Path("reports/gate.json"),
                output_dir=output_dir,
                command_runner=command_runner,
                stage_validator=lambda *_: None,
                gpu_release_checker=lambda: None,
                stages=H100_STAGES,
            )
            self.assertEqual(started, list(H100_STAGES))
            self.assertEqual(report["completed_stages"], list(STAGES))
            self.assertEqual(report["status"], "complete")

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
                    profile=Path("configs/project01_student_100m.json"),
                    gate_report=Path("reports/gate.json"),
                    output_dir=Path(temporary) / "run",
                    command_runner=command_runner,
                    stage_validator=lambda *_: None,
                    gpu_release_checker=lambda: None,
                )
            self.assertEqual(started, ["short-distill"])


if __name__ == "__main__":
    unittest.main()
