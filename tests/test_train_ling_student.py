from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ling_contract import (
    CONFIG_PATH,
    Provenance,
    RunContext,
    load_config,
    resolved_config_payload,
)
from ling_launch import LaunchInvocation, capture_launch_invocation
from train_ling_student import ControllerRuntime, ProductionControllerRuntime, main


def _provenance() -> Provenance:
    payload = {"run": "controller-test"}
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return Provenance(payload, hashlib.sha256(encoded).hexdigest())


class _Runtime(ControllerRuntime):
    def __init__(self, output: Path, *, fail: str | None = None) -> None:
        self.output = output
        self.fail = fail
        self.events: list[str] = []
        self.launches: list[LaunchInvocation | None] = []

    def build_context(self, config_path: Path, output: Path) -> RunContext:
        assert config_path == CONFIG_PATH
        assert output == self.output.absolute()
        config = load_config(CONFIG_PATH)
        config = __import__("dataclasses").replace(
            config,
            paths=__import__("dataclasses").replace(
                config.paths, output_root=output
            ),
        )
        self.events.append("preflight")
        return RunContext(config, output, _provenance())

    def run_phase1(
        self,
        context: RunContext,
        *,
        resume: Path | None,
        launch: LaunchInvocation | None,
    ):
        self.events.append("phase1")
        self.launches.append(launch)
        if self.fail == "phase1":
            raise RuntimeError("phase1 failed")
        if resume is None:
            context.run_dir.mkdir()
            (context.run_dir / "phase1-complete.pt").write_text("phase1")
            (context.run_dir / "deferred-long.json").write_text("deferred")
        else:
            assert resume == context.run_dir / "rolling.pt"
        return SimpleNamespace()

    def run_phase2(
        self,
        context: RunContext,
        phase1_checkpoint: Path,
        *,
        resume_manifest: Path | None,
    ):
        assert phase1_checkpoint == context.run_dir / "phase1-complete.pt"
        self.events.append("phase2")
        if self.fail == "phase2":
            raise RuntimeError("phase2 failed")
        targets = context.run_dir / "targets"
        targets.mkdir(exist_ok=True)
        (targets / "targets.json").write_text("targets")
        (context.run_dir / "eval-oracle.safetensors").write_text("oracle")
        (context.run_dir / "eval-oracle.safetensors.manifest.json").write_text("sidecar")
        (context.run_dir / "phase2-completion.json").write_text("receipt")
        return SimpleNamespace()

    def run_phase3(
        self,
        context: RunContext,
        phase1_checkpoint: Path,
        target_manifest: Path,
        eval_oracle: Path,
        *,
        resume: Path | None,
    ):
        assert phase1_checkpoint == context.run_dir / "phase1-complete.pt"
        assert target_manifest == context.run_dir / "targets" / "targets.json"
        assert eval_oracle == context.run_dir / "eval-oracle.safetensors"
        self.events.append("phase3")
        if self.fail == "phase3":
            raise RuntimeError("phase3 failed")
        return SimpleNamespace()


def _phase3_artifacts(output: Path) -> None:
    output.mkdir()
    (output / "phase1-complete.pt").write_text("phase1")
    targets = output / "targets"
    targets.mkdir()
    (targets / "targets.json").write_text("targets")
    (output / "eval-oracle.safetensors").write_text("oracle")
    (output / "eval-oracle.safetensors.manifest.json").write_text("sidecar")
    (output / "phase2-completion.json").write_text("receipt")


def test_controller_rejects_unknown_stage() -> None:
    with pytest.raises(SystemExit):
        main(["--stage", "guess", "--config", str(CONFIG_PATH), "--output", "/tmp/x"])


def test_controller_phase3_path_stays_teacher_free_and_dispatches_explicit_artifacts(
    tmp_path: Path,
) -> None:
    output = tmp_path / "run"
    _phase3_artifacts(output)
    runtime = _Runtime(output)
    sys.modules.pop("ling_teacher", None)

    assert (
        main(
            [
                "--stage",
                "phase3",
                "--config",
                str(CONFIG_PATH),
                "--output",
                str(output),
            ],
            runtime=runtime,
        )
        == 0
    )

    assert runtime.events == ["preflight", "phase3"]
    assert "ling_teacher" not in sys.modules


def test_controller_fresh_phase1_output_collision_is_fatal(tmp_path: Path) -> None:
    output = tmp_path / "run"
    output.mkdir()
    runtime = _Runtime(output)

    with pytest.raises(FileExistsError, match="fresh Phase 1"):
        main(
            ["--stage", "phase1", "--config", str(CONFIG_PATH), "--output", str(output)],
            runtime=runtime,
        )

    assert runtime.events == ["preflight"]


def test_controller_all_stops_immediately_on_first_failure(tmp_path: Path) -> None:
    output = tmp_path / "run"
    runtime = _Runtime(output, fail="phase2")

    with pytest.raises(RuntimeError, match="phase2 failed"):
        main(
            ["--stage", "all", "--config", str(CONFIG_PATH), "--output", str(output)],
            runtime=runtime,
        )

    assert runtime.events == ["preflight", "phase1", "phase2"]
    assert len(runtime.launches) == 1
    assert isinstance(runtime.launches[0], LaunchInvocation)
    assert "--stage" in runtime.launches[0].argv
    assert "all" in runtime.launches[0].argv


def test_controller_rejects_resume_for_all(tmp_path: Path) -> None:
    output = tmp_path / "run"
    runtime = _Runtime(output)

    with pytest.raises(RuntimeError, match="all.*resume"):
        main(
            [
                "--stage",
                "all",
                "--config",
                str(CONFIG_PATH),
                "--output",
                str(output),
                "--resume",
                str(output / "rolling.pt"),
            ],
            runtime=runtime,
        )

    assert runtime.events == ["preflight"]


def test_controller_phase1_resume_requires_exact_rolling_path(tmp_path: Path) -> None:
    output = tmp_path / "run"
    output.mkdir()
    rolling = output / "rolling.pt"
    rolling.write_text("rolling")
    (output / "phase1-complete.pt").write_text("phase1")
    (output / "deferred-long.json").write_text("deferred")
    runtime = _Runtime(output)

    assert main(
        [
            "--stage",
            "phase1",
            "--config",
            str(CONFIG_PATH),
            "--output",
            str(output),
            "--resume",
            str(rolling),
        ],
        runtime=runtime,
    ) == 0

    assert runtime.events == ["preflight", "phase1"]
    assert runtime.launches == [None]


def test_production_controller_forwards_explicit_launch_to_phase1_seam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ling_phase1

    output = (tmp_path / "run").absolute()
    config = load_config(CONFIG_PATH)
    config = __import__("dataclasses").replace(
        config,
        paths=__import__("dataclasses").replace(config.paths, output_root=output),
    )
    context = RunContext(config, output, _provenance())
    source_config = tmp_path / "resolved-source.json"
    source_config.write_text(
        json.dumps(resolved_config_payload(config), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    cmdline = tuple(
        __import__("os").fsdecode(value)
        for value in Path("/proc/self/cmdline").read_bytes().split(b"\0")
        if value
    )
    launch = capture_launch_invocation(
        cmdline[1:],
        executable=Path(sys.executable),
        config_path=source_config,
        expected_config=config,
    )
    received = []

    def fake_run(actual_context, *, resume, launch):
        received.append((actual_context, resume, launch))
        return SimpleNamespace()

    monkeypatch.setattr(ling_phase1, "run_phase1", fake_run)

    ProductionControllerRuntime().run_phase1(
        context, resume=None, launch=launch
    )

    assert received == [(context, None, launch)]


@pytest.mark.parametrize(
    "name",
    (
        "FLA_FLASH_KDA",
        "FLA_TILELANG",
        "FLA_CONV_BACKEND",
        "VLLM_USE_V2_MODEL_RUNNER",
        "VLLM_USE_FLASHINFER_SAMPLER",
    ),
)
def test_production_controller_requires_all_fixed_backend_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    required = {
        "FLA_FLASH_KDA": "0",
        "FLA_TILELANG": "0",
        "FLA_CONV_BACKEND": "triton",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    }
    for key, value in required.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv(name, "wrong")

    with pytest.raises(RuntimeError, match=name):
        ProductionControllerRuntime().build_context(CONFIG_PATH, tmp_path / "run")


def test_production_controller_rejects_output_different_from_fixed_config_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    required = {
        "FLA_FLASH_KDA": "0",
        "FLA_TILELANG": "0",
        "FLA_CONV_BACKEND": "triton",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    }
    for key, value in required.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        "train_ling_student.validate_runtime", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        "train_ling_student.build_provenance", lambda config: _provenance()
    )

    with pytest.raises(RuntimeError, match="output.*config.*output_root"):
        ProductionControllerRuntime().build_context(CONFIG_PATH, tmp_path / "run")


@pytest.mark.parametrize(
    "relative",
    ("phase1-complete.pt", "targets/targets.json"),
)
def test_controller_rejects_hardlinked_checkpoint_and_manifest(
    tmp_path: Path,
    relative: str,
) -> None:
    output = tmp_path / "run"
    _phase3_artifacts(output)
    os.link(output / relative, tmp_path / f"{Path(relative).name}.alias")
    runtime = _Runtime(output)

    with pytest.raises(RuntimeError, match="single-link regular file"):
        main(
            [
                "--stage",
                "phase3",
                "--config",
                str(CONFIG_PATH),
                "--output",
                str(output),
            ],
            runtime=runtime,
        )

    assert runtime.events == ["preflight"]
