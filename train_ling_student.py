#!/usr/bin/env python3
"""Strict three-stage controller for Ling router distillation."""

from __future__ import annotations

import argparse
import os
import stat
import sys
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from ling_contract import (
    CONFIG_PATH,
    RunContext,
    build_provenance,
    load_config,
    validate_runtime,
)
from ling_launch import LaunchInvocation, capture_launch_invocation
from ling_observability import PROFILE_REQUIRED_ENVIRONMENT


PHASE1_COMPLETE_CHECKPOINT_NAME = "phase1-complete.pt"
DEFERRED_MANIFEST_NAME = "deferred-long.json"
PHASE2_TARGET_DIRECTORY = "targets"
TARGET_MANIFEST_NAME = "targets.json"
EVAL_ORACLE_NAME = "eval-oracle.safetensors"
PHASE2_COMPLETION_RECEIPT_NAME = "phase2-completion.json"
PHASE3_COMPLETE_CHECKPOINT_NAME = "phase3-complete.pt"
PHASE3_OOB_NAME = "phase3-oob.json"
PHASE1_PROFILE_RECEIPT = Path("profiles/serial-baseline-20-microbatches.json")
_REQUIRED_ENVIRONMENT = PROFILE_REQUIRED_ENVIRONMENT


@runtime_checkable
class ControllerRuntime(Protocol):
    def build_context(self, config_path: Path, output: Path) -> RunContext: ...

    def build_profile_context(self, config_path: Path, output: Path) -> RunContext: ...

    def run_phase1(
        self,
        context: RunContext,
        *,
        resume: Path | None,
        launch: LaunchInvocation | None,
    ) -> object: ...

    def run_phase1_profile(
        self,
        context: RunContext,
        *,
        resume: Path | None,
        launch: LaunchInvocation | None,
    ) -> Path: ...

    def run_phase2(
        self,
        context: RunContext,
        phase1_checkpoint: Path,
        *,
        resume_manifest: Path | None,
    ) -> object: ...

    def run_phase3(
        self,
        context: RunContext,
        phase1_checkpoint: Path,
        target_manifest: Path,
        eval_oracle: Path,
        *,
        resume: Path | None,
    ) -> object: ...


class ProductionControllerRuntime:
    """Lazy stage imports keep controller/Phase-3 startup teacher-free."""

    def build_context(self, config_path: Path, output: Path) -> RunContext:
        for name, expected in _REQUIRED_ENVIRONMENT.items():
            actual = os.environ.get(name)
            if actual != expected:
                raise RuntimeError(
                    f"production environment requires {name}={expected}, got {actual!r}"
                )
        config = load_config(config_path)
        configured_output = Path(config.paths.output_root)
        if output != configured_output:
            raise RuntimeError(
                f"controller output {output} does not match config paths.output_root "
                f"{configured_output}"
            )
        validate_runtime(config, require_cuda=True)
        provenance = build_provenance(config)
        return RunContext(config=config, run_dir=output, provenance=provenance)

    def build_profile_context(self, config_path: Path, output: Path) -> RunContext:
        for name, expected in _REQUIRED_ENVIRONMENT.items():
            actual = os.environ.get(name)
            if actual != expected:
                raise RuntimeError(
                    f"profile environment requires {name}={expected}, got {actual!r}"
                )
        config = load_config(config_path)
        validate_runtime(config, require_cuda=True)
        provenance = build_provenance(config)
        return RunContext(config=config, run_dir=output, provenance=provenance)

    def run_phase1(
        self,
        context: RunContext,
        *,
        resume: Path | None,
        launch: LaunchInvocation | None,
    ) -> object:
        from ling_phase1 import run_phase1

        return run_phase1(context, resume=resume, launch=launch)

    def run_phase1_profile(
        self,
        context: RunContext,
        *,
        resume: Path | None,
        launch: LaunchInvocation | None,
    ) -> Path:
        from ling_phase1 import run_phase1_profile

        return run_phase1_profile(context, resume=resume, launch=launch)

    def run_phase2(
        self,
        context: RunContext,
        phase1_checkpoint: Path,
        *,
        resume_manifest: Path | None,
    ) -> object:
        from ling_phase2 import run_phase2

        return run_phase2(
            context, phase1_checkpoint, resume_manifest=resume_manifest
        )

    def run_phase3(
        self,
        context: RunContext,
        phase1_checkpoint: Path,
        target_manifest: Path,
        eval_oracle: Path,
        *,
        resume: Path | None,
    ) -> object:
        from ling_phase3 import run_phase3

        return run_phase3(
            context,
            phase1_checkpoint,
            target_manifest,
            eval_oracle,
            resume=resume,
        )


def _absolute_without_symlinks(path: Path, label: str) -> Path:
    absolute = Path(path).absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current /= part
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            break
        except OSError as error:
            raise RuntimeError(f"failed inspecting {label} path {current}: {error}") from error
        if stat.S_ISLNK(metadata.st_mode):
            raise RuntimeError(f"{label} has a symlink ancestor: {current}")
    return absolute


def _require_file(path: Path, label: str) -> Path:
    absolute = _absolute_without_symlinks(path, label)
    try:
        metadata = os.lstat(absolute)
    except OSError as error:
        raise FileNotFoundError(
            f"{label} is missing or unsafe: {absolute}"
        ) from error
    if not stat.S_ISREG(metadata.st_mode):
        raise FileNotFoundError(f"{label} is missing or unsafe: {absolute}")
    if metadata.st_nlink != 1:
        raise RuntimeError(
            f"{label} must be a single-link regular file: {absolute}"
        )
    temporary = absolute.with_name(absolute.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale {label} temporary exists: {temporary}")
    return absolute


def _reject_artifact(path: Path, label: str) -> None:
    absolute = _absolute_without_symlinks(path, label)
    temporary = absolute.with_name(absolute.name + ".tmp")
    if absolute.exists() or absolute.is_symlink():
        raise FileExistsError(f"fresh {label} already exists: {absolute}")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale fresh {label} temporary exists: {temporary}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=("phase1", "phase2", "phase3", "all"),
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--profile-20-microbatches",
        action="store_true",
        help="run one fresh isolated serial Phase-1 profile and exit",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    runtime: ControllerRuntime | None = None,
) -> int:
    effective_argv = tuple(
        sys.argv
        if argv is None
        else (str(Path(__file__).absolute()), *(str(value) for value in argv))
    )
    arguments = _parser().parse_args(effective_argv[1:])
    output = _absolute_without_symlinks(arguments.output, "controller output")
    config_path = _absolute_without_symlinks(arguments.config, "controller config")
    selected: ControllerRuntime = (
        ProductionControllerRuntime() if runtime is None else runtime
    )
    context = (
        selected.build_profile_context(config_path, output)
        if arguments.profile_20_microbatches
        else selected.build_context(config_path, output)
    )
    if not isinstance(context, RunContext):
        raise TypeError("controller runtime returned an invalid RunContext")
    if context.run_dir != output:
        raise RuntimeError("controller RunContext output identity drift")
    if (
        not arguments.profile_20_microbatches
        and Path(context.config.paths.output_root) != output
    ):
        raise RuntimeError("controller RunContext output identity drift")

    phase1_checkpoint = output / PHASE1_COMPLETE_CHECKPOINT_NAME
    deferred_manifest = output / DEFERRED_MANIFEST_NAME
    target_manifest = output / PHASE2_TARGET_DIRECTORY / TARGET_MANIFEST_NAME
    eval_oracle = output / EVAL_ORACLE_NAME
    eval_sidecar = eval_oracle.with_name(eval_oracle.name + ".manifest.json")
    receipt = output / PHASE2_COMPLETION_RECEIPT_NAME
    rolling = output / context.config.checkpoint.rolling_filename
    phase3_complete = output / PHASE3_COMPLETE_CHECKPOINT_NAME
    phase3_oob = output / PHASE3_OOB_NAME
    resume = None if arguments.resume is None else _absolute_without_symlinks(
        arguments.resume, "controller resume"
    )
    launch = (
        capture_launch_invocation(
            effective_argv,
            executable=Path(sys.executable),
            config_path=config_path,
            expected_config=context.config,
        )
        if (
            arguments.stage in {"phase1", "all"}
            and resume is None
        )
        else None
    )

    if arguments.profile_20_microbatches and arguments.stage != "phase1":
        raise RuntimeError("profile-20-microbatches is only valid for phase1")
    if arguments.profile_20_microbatches and resume is not None:
        raise RuntimeError("profile-20-microbatches does not accept resume")

    if arguments.stage == "all" and resume is not None:
        raise RuntimeError("controller all stage does not accept resume")

    if arguments.profile_20_microbatches:
        if output.exists() or output.is_symlink():
            raise FileExistsError(
                f"fresh Phase 1 profile output already exists: {output}"
            )
        result = selected.run_phase1_profile(
            context,
            resume=None,
            launch=launch,
        )
        expected_receipt = output / PHASE1_PROFILE_RECEIPT
        if Path(result).absolute() != expected_receipt:
            raise RuntimeError(
                "Phase 1 profile runtime returned the wrong receipt path: "
                f"expected {expected_receipt}, got {result}"
            )
        _require_file(expected_receipt, "Phase 1 profile receipt")
        return 0

    if arguments.stage == "phase1":
        if resume is None:
            if output.exists() or output.is_symlink():
                raise FileExistsError(f"fresh Phase 1 output already exists: {output}")
        else:
            if output.is_symlink() or not output.is_dir():
                raise FileNotFoundError(
                    f"Phase 1 resume output directory is missing: {output}"
                )
            if resume != rolling:
                raise RuntimeError(
                    f"Phase 1 resume requires exact rolling checkpoint {rolling}, got {resume}"
                )
            _require_file(rolling, "Phase 1 rolling checkpoint")
        selected.run_phase1(context, resume=resume, launch=launch)
        _require_file(phase1_checkpoint, "Phase 1 complete checkpoint")
        _require_file(deferred_manifest, "Phase 1 deferred manifest")
        return 0

    if arguments.stage == "all":
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"fresh Phase 1 output already exists: {output}")
        selected.run_phase1(context, resume=None, launch=launch)
        _require_file(phase1_checkpoint, "Phase 1 complete checkpoint")
        _require_file(deferred_manifest, "Phase 1 deferred manifest")

    if arguments.stage == "phase2":
        if output.is_symlink() or not output.is_dir():
            raise FileNotFoundError(f"Phase 2 output directory is missing: {output}")
        _require_file(phase1_checkpoint, "Phase 1 complete checkpoint")
        _require_file(deferred_manifest, "Phase 1 deferred manifest")
        if resume is None:
            _reject_artifact(target_manifest, "Phase 2 target manifest")
            _reject_artifact(eval_oracle, "Phase 2 eval oracle")
            _reject_artifact(eval_sidecar, "Phase 2 eval oracle sidecar")
            _reject_artifact(receipt, "Phase 2 completion receipt")
        elif resume != target_manifest:
            raise RuntimeError(
                f"Phase 2 resume requires exact manifest {target_manifest}, got {resume}"
            )
        selected.run_phase2(
            context,
            phase1_checkpoint,
            resume_manifest=resume,
        )
        return 0

    if arguments.stage == "all":
        selected.run_phase2(
            context,
            phase1_checkpoint,
            resume_manifest=None,
        )

    if arguments.stage in {"phase3", "all"}:
        if output.is_symlink() or not output.is_dir():
            raise FileNotFoundError(f"Phase 3 output directory is missing: {output}")
        for path, label in (
            (phase1_checkpoint, "Phase 1 complete checkpoint"),
            (target_manifest, "Phase 2 target manifest"),
            (eval_oracle, "Phase 2 eval oracle"),
            (eval_sidecar, "Phase 2 eval oracle sidecar"),
            (receipt, "Phase 2 completion receipt"),
        ):
            _require_file(path, label)
        if resume is None:
            _reject_artifact(phase3_complete, "Phase 3 complete checkpoint")
            _reject_artifact(phase3_oob, "Phase 3 OOB report")
        elif resume != rolling:
            raise RuntimeError(
                f"Phase 3 resume requires exact rolling checkpoint {rolling}, got {resume}"
            )
        selected.run_phase3(
            context,
            phase1_checkpoint,
            target_manifest,
            eval_oracle,
            resume=resume,
        )
        return 0

    raise RuntimeError(f"unsupported controller stage: {arguments.stage!r}")


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["ControllerRuntime", "ProductionControllerRuntime", "main"]
