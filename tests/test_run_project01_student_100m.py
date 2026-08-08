#!/usr/bin/env python3

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from run_project01_student_100m import (
    STAGES,
    build_stage_commands,
    run_controller,
)


class ControllerTests(unittest.TestCase):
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

    def test_controller_runs_all_stages_and_validates_between_processes(self) -> None:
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
