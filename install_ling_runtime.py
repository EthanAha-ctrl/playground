#!/usr/bin/env python3
"""Destructively install and verify the one supported Ling CUDA runtime."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from ling_contract import LingConfig, build_provenance, load_config


REPO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = REPO_ROOT / "configs/ling_router_distillation.json"
FLA_WHEEL = "fla_core-0.5.2-py3-none-any.whl"
FLA_SHA256 = "5e830c85bad3d0d34677f98ac7074d08687a3756f0f0499d95ceb96eb6920761"
REQUIRED = {
    "torch": "2.13.0+cu130",
    "transformers": "5.15.0",
    "triton": "3.7.1",
    "fla-core": "0.5.2",
    "xformers": "0.0.35",
    "safetensors": "0.8.0",
}
XFORMERS_VERSION = "0.0.35"
XFORMERS_COMMIT = "03b91d7"
VLLM_COMMIT = "ba1cdcfcf05f581d1f58cc911644fed62317c8c6"
RUNTIME_RECEIPT = "ling-runtime.json"


def run(
    command: Sequence[str],
    *,
    cwd: Path,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    rendered = shlex.join([str(part) for part in command])
    print(f"+ {rendered}", flush=True)
    try:
        return subprocess.run(
            [str(part) for part in command],
            cwd=cwd,
            check=True,
            capture_output=capture,
            text=True,
        )
    except subprocess.CalledProcessError as error:
        if error.stdout:
            print(error.stdout, file=sys.stderr, end="")
        if error.stderr:
            print(error.stderr, file=sys.stderr, end="")
        print(
            f"FATAL: command failed with exit status {error.returncode}: {rendered}",
            file=sys.stderr,
        )
        raise


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise RuntimeError(f"failed to hash required file {path}: {error}") from error
    return digest.hexdigest()


def _require_hash(path: Path, expected: str, label: str) -> str:
    actual = _sha256(path)
    if actual != expected:
        raise RuntimeError(
            f"{label} SHA256 mismatch for {path}: expected {expected}, got {actual}"
        )
    return actual


def download_verified(url: str, destination: Path, expected_sha256: str) -> dict[str, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            with urllib.request.urlopen(url) as response:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
            output.flush()
            os.fsync(output.fileno())
        actual = _require_hash(temporary, expected_sha256, "wheel")
        os.replace(temporary, destination)
        return {"path": str(destination), "sha256": actual}
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def _git(repository: Path, *arguments: str) -> str:
    return run(["git", *arguments], cwd=repository, capture=True).stdout.rstrip("\r\n")


def _safe_repository_path(repository: Path, relative: str) -> Path:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise RuntimeError(f"unsafe repository-relative path: {relative!r}")
    path = repository.joinpath(*pure.parts)
    if path.is_symlink():
        raise RuntimeError(f"required repository file may not be a symlink: {relative}")
    return path


def _dirty_paths(repository: Path) -> dict[str, str]:
    output = _git(repository, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    if not output:
        return {}
    tokens = output.split("\0")
    dirty: dict[str, str] = {}
    index = 0
    while index < len(tokens):
        entry = tokens[index]
        index += 1
        if not entry:
            continue
        if len(entry) < 4 or entry[2] != " ":
            raise RuntimeError(f"unexpected git status record: {entry!r}")
        status = entry[:2]
        relative = entry[3:]
        if "R" in status or "C" in status:
            if index >= len(tokens) or not tokens[index]:
                raise RuntimeError(f"incomplete git rename status record: {entry!r}")
            index += 1
            raise RuntimeError(f"renamed/copied dirty vLLM path is unsupported: {relative}")
        dirty[relative] = status
    return dirty


def _patch_targets(repository: Path, patch: Path) -> set[str]:
    output = _git(repository, "apply", "--numstat", str(patch))
    targets: set[str] = set()
    for line in output.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3 or not parts[2]:
            raise RuntimeError(f"unexpected git apply --numstat output: {line!r}")
        targets.add(parts[2])
    if not targets:
        raise RuntimeError(f"patch contains no file changes: {patch}")
    return targets


def _patch_preflight(
    repository: Path,
    patch: Path,
    *,
    expected_head: str,
    preimage_hashes: Mapping[str, str],
    allowed_dirty_files: Mapping[str, str],
) -> dict[str, object]:
    if not patch.is_file():
        raise RuntimeError(f"required vLLM patch file is missing: {patch}")
    if not repository.is_dir():
        raise RuntimeError(f"required vLLM source directory is missing: {repository}")
    actual_head = _git(repository, "rev-parse", "HEAD")
    if actual_head != expected_head:
        raise RuntimeError(
            f"vLLM HEAD drift: expected {expected_head}, got {actual_head}"
        )

    dirty = _dirty_paths(repository)
    unexpected = sorted(set(dirty) - set(allowed_dirty_files))
    if unexpected:
        raise RuntimeError(f"unexpected dirty vLLM paths: {unexpected!r}")
    actual_allowed: dict[str, str] = {}
    for relative in sorted(dirty):
        expected = allowed_dirty_files[relative]
        path = _safe_repository_path(repository, relative)
        actual_allowed[relative] = _require_hash(
            path,
            expected,
            "allowed dirty vLLM file",
        )

    actual_preimages: dict[str, str] = {}
    for relative, expected in sorted(preimage_hashes.items()):
        path = _safe_repository_path(repository, relative)
        actual_preimages[relative] = _require_hash(
            path,
            expected,
            "vLLM patch preimage",
        )
    patch_targets = _patch_targets(repository, patch)
    expected_targets = set(preimage_hashes)
    if patch_targets != expected_targets:
        raise RuntimeError(
            "vLLM patch target drift: "
            f"expected {sorted(expected_targets)!r}, got {sorted(patch_targets)!r}"
        )
    _git(repository, "apply", "--check", str(patch))
    return {
        "repository_head": actual_head,
        "patch_sha256": _sha256(patch),
        "preimage_sha256": actual_preimages,
        "allowed_dirty_sha256": actual_allowed,
    }


def apply_verified_patch(
    repository: Path,
    patch: Path,
    *,
    expected_head: str,
    preimage_hashes: Mapping[str, str],
    allowed_dirty_files: Mapping[str, str],
) -> dict[str, object]:
    receipt = _patch_preflight(
        repository,
        patch,
        expected_head=expected_head,
        preimage_hashes=preimage_hashes,
        allowed_dirty_files=allowed_dirty_files,
    )
    _git(repository, "apply", str(patch))
    postimages = {
        relative: _sha256(_safe_repository_path(repository, relative))
        for relative in sorted(preimage_hashes)
    }
    return {**receipt, "postimage_sha256": postimages}


def resolve_commit(repository: Path, revision: str) -> str:
    try:
        resolved = _git(repository, "rev-parse", "--verify", f"{revision}^{{commit}}")
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"xFormers commit could not be resolved: {revision}") from error
    if re.fullmatch(r"[0-9a-f]{40}", resolved) is None:
        raise RuntimeError(f"resolved xFormers commit is not a full SHA: {resolved!r}")
    hexadecimal_revision = re.fullmatch(r"[0-9a-f]{4,40}", revision.lower())
    if hexadecimal_revision is not None and not resolved.startswith(revision.lower()):
        raise RuntimeError(
            f"resolved xFormers commit does not match {revision}: {resolved}"
        )
    return resolved


def verify_signed_commit(repository: Path, commit: str) -> None:
    _git(repository, "verify-commit", commit)


def _expected_cuda_build_number(cuda_version: str) -> int:
    match = re.fullmatch(r"([0-9]+)\.([0-9]+)", cuda_version)
    if match is None:
        raise RuntimeError(f"invalid configured CUDA version: {cuda_version!r}")
    return int(match.group(1)) * 100 + int(match.group(2))


def validate_xformers_snapshot(
    snapshot: Mapping[str, object],
    config: LingConfig,
) -> None:
    expected = {
        "xformers_version": config.runtime.xformers,
        "runtime_torch": config.runtime.torch,
        "runtime_cuda": config.runtime.torch_cuda,
        "runtime_python": config.runtime.python,
        "build_torch": config.runtime.torch,
        "build_cuda": _expected_cuda_build_number(config.runtime.torch_cuda),
        "build_python": config.runtime.python,
        "extension_loaded": True,
    }
    unknown = sorted(set(snapshot) - set(expected))
    missing = sorted(set(expected) - set(snapshot))
    if unknown or missing:
        raise RuntimeError(
            f"xFormers ABI snapshot schema drift: missing={missing!r}, unknown={unknown!r}"
        )
    for key, expected_value in expected.items():
        actual = snapshot[key]
        if type(actual) is not type(expected_value) or actual != expected_value:
            raise RuntimeError(
                f"xFormers ABI mismatch for {key}: "
                f"expected {expected_value!r}, got {actual!r}"
            )


def _json_from_python(python: Path, source: str) -> dict[str, object]:
    result = run([str(python), "-c", source], cwd=REPO_ROOT, capture=True)
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"runtime probe returned malformed JSON: {result.stdout!r}"
        ) from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"runtime probe did not return an object: {payload!r}")
    return payload


def _xformers_snapshot(python: Path) -> dict[str, object]:
    source = r'''
import importlib.metadata as metadata
import json
import platform
import torch
import xformers
from xformers import _cpp_lib

build = _cpp_lib._build_metadata
payload = {
    "xformers_version": metadata.version("xformers"),
    "runtime_torch": str(torch.__version__),
    "runtime_cuda": str(torch.version.cuda),
    "runtime_python": platform.python_version(),
    "build_torch": build.torch_version if build is not None else None,
    "build_cuda": build.cuda_version if build is not None else None,
    "build_python": build.python_version if build is not None else None,
    "extension_loaded": build is not None,
}
print(json.dumps(payload, sort_keys=True))
'''
    return _json_from_python(python, source)


def _runtime_snapshot(python: Path) -> dict[str, object]:
    source = r'''
import importlib.metadata as metadata
import json
import platform
import torch

names = (
    "transformers", "triton", "fla-core", "xformers", "safetensors",
    "pyarrow", "tensorboard", "pytest", "flashinfer-python",
)
payload = {
    "python": platform.python_version(),
    "torch": str(torch.__version__),
    "torch_cuda": str(torch.version.cuda),
    "cuda_available": bool(torch.cuda.is_available()),
    "packages": {name: metadata.version(name) for name in names},
}
print(json.dumps(payload, sort_keys=True))
'''
    return _json_from_python(python, source)


def active_torch_snapshot(python: Path) -> dict[str, object]:
    source = r'''
import json
import platform
import torch

print(json.dumps({
    "python": platform.python_version(),
    "torch": str(torch.__version__),
    "torch_cuda": str(torch.version.cuda),
}, sort_keys=True))
'''
    return _json_from_python(python, source)


def _validate_runtime_snapshot(snapshot: Mapping[str, object], config: LingConfig) -> None:
    expected_top = {
        "python": config.runtime.python,
        "torch": config.runtime.torch,
        "torch_cuda": config.runtime.torch_cuda,
        "cuda_available": True,
    }
    for key, expected in expected_top.items():
        actual = snapshot.get(key)
        if type(actual) is not type(expected) or actual != expected:
            raise RuntimeError(
                f"installed runtime drift for {key}: expected {expected!r}, got {actual!r}"
            )
    packages = snapshot.get("packages")
    if not isinstance(packages, dict):
        raise RuntimeError("installed runtime package snapshot is not an object")
    expected_packages = {
        "transformers": config.runtime.transformers,
        "triton": config.runtime.triton,
        "fla-core": config.runtime.fla_core,
        "xformers": config.runtime.xformers,
        "safetensors": config.runtime.safetensors,
        "pyarrow": config.runtime.pyarrow,
        "tensorboard": config.runtime.tensorboard,
        "pytest": config.runtime.pytest,
        "flashinfer-python": config.runtime.flashinfer,
    }
    if packages != expected_packages:
        raise RuntimeError(
            "installed runtime package versions drift: "
            f"expected {expected_packages!r}, got {packages!r}"
        )


def _source_sha256(repository: Path, commit: str) -> str:
    try:
        result = subprocess.run(
            ["git", "archive", "--format=tar", commit],
            cwd=repository,
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError:
        print(f"FATAL: failed to archive source commit {commit}", file=sys.stderr)
        raise
    return hashlib.sha256(result.stdout).hexdigest()


def _build_xformers(
    python: Path,
    temporary_root: Path,
    config: LingConfig,
) -> dict[str, str]:
    source = temporary_root / "xformers"
    run(
        [
            "git",
            "clone",
            "--recursive",
            "--branch",
            f"v{config.runtime.xformers}",
            config.runtime.xformers_repository,
            str(source),
        ],
        cwd=temporary_root,
    )
    tag_commit = resolve_commit(source, f"v{config.runtime.xformers}")
    short_commit = resolve_commit(source, config.runtime.xformers_commit)
    if tag_commit != short_commit:
        raise RuntimeError(
            f"xFormers release tag drift: tag={tag_commit}, pin={short_commit}"
        )
    verify_signed_commit(source, short_commit)
    _git(source, "checkout", "--detach", short_commit)
    _git(source, "submodule", "update", "--init", "--recursive")
    source_sha256 = _source_sha256(source, short_commit)
    run(["uv", "pip", "uninstall", "--python", str(python), "xformers"], cwd=REPO_ROOT)
    run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--no-build-isolation",
            "--no-deps",
            str(source),
        ],
        cwd=REPO_ROOT,
    )
    return {"commit": short_commit, "source_sha256": source_sha256}


def _load_existing_xformers_receipt(venv: Path, config: LingConfig) -> dict[str, str]:
    receipt_path = venv / RUNTIME_RECEIPT
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            "rebuild_xformers=False requires a valid prior Ling runtime receipt"
        ) from error
    xformers = payload.get("xformers") if isinstance(payload, dict) else None
    if not isinstance(xformers, dict):
        raise RuntimeError("prior Ling runtime receipt has no xFormers provenance")
    commit = xformers.get("commit")
    source_sha256 = xformers.get("source_sha256")
    if not isinstance(commit, str) or not commit.startswith(config.runtime.xformers_commit):
        raise RuntimeError(f"prior xFormers commit drift: {commit!r}")
    if not isinstance(source_sha256, str) or re.fullmatch(
        r"[0-9a-f]{64}", source_sha256
    ) is None:
        raise RuntimeError(f"prior xFormers source hash is invalid: {source_sha256!r}")
    return {"commit": commit, "source_sha256": source_sha256}


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def install_runtime(venv: Path, source: Path, *, rebuild_xformers: bool) -> None:
    config = load_config(CONFIG_PATH)
    patch = REPO_ROOT / config.runtime.vllm_patch
    if not patch.is_file():
        raise RuntimeError(f"required vLLM patch file is missing: {patch}")
    python = venv / "bin" / "python"
    if not python.is_file():
        raise RuntimeError(f"required target environment is missing Python: {python}")

    _patch_preflight(
        source,
        patch,
        expected_head=config.runtime.vllm_commit,
        preimage_hashes=config.runtime.vllm_patch_preimages,
        allowed_dirty_files=config.runtime.allowed_dirty_files,
    )
    initial_runtime = active_torch_snapshot(python)
    for key, expected in (
        ("python", config.runtime.python),
        ("torch", config.runtime.torch),
        ("torch_cuda", config.runtime.torch_cuda),
    ):
        actual = initial_runtime.get(key)
        if actual != expected:
            raise RuntimeError(
                f"active Torch/CUDA prerequisite drift for {key}: "
                f"expected {expected!r}, got {actual!r}"
            )

    with tempfile.TemporaryDirectory(prefix="ling-runtime-") as temporary_name:
        temporary_root = Path(temporary_name)
        fla_receipt = download_verified(
            config.runtime.fla_core_url,
            temporary_root / config.runtime.fla_core_wheel,
            config.runtime.fla_core_sha256,
        )
        requirements = [
            f"transformers=={config.runtime.transformers}",
            f"triton=={config.runtime.triton}",
            f"safetensors=={config.runtime.safetensors}",
            f"pyarrow=={config.runtime.pyarrow}",
            f"tensorboard=={config.runtime.tensorboard}",
            f"pytest=={config.runtime.pytest}",
            f"flashinfer-python=={config.runtime.flashinfer}",
        ]
        run(
            ["uv", "pip", "install", "--python", str(python), "--reinstall", *requirements],
            cwd=REPO_ROOT,
        )
        run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                "--reinstall",
                "--no-deps",
                fla_receipt["path"],
            ],
            cwd=REPO_ROOT,
        )
        if rebuild_xformers:
            xformers_receipt = _build_xformers(python, temporary_root, config)
        else:
            xformers_receipt = _load_existing_xformers_receipt(venv, config)

    xformers_snapshot = _xformers_snapshot(python)
    validate_xformers_snapshot(xformers_snapshot, config)
    patch_receipt = apply_verified_patch(
        source,
        patch,
        expected_head=config.runtime.vllm_commit,
        preimage_hashes=config.runtime.vllm_patch_preimages,
        allowed_dirty_files=config.runtime.allowed_dirty_files,
    )
    final_runtime = _runtime_snapshot(python)
    _validate_runtime_snapshot(final_runtime, config)
    provenance = build_provenance(config)
    receipt: dict[str, object] = {
        "config_provenance_digest": provenance.digest,
        "fla_core": fla_receipt,
        "xformers": xformers_receipt,
        "xformers_abi": xformers_snapshot,
        "vllm_patch": patch_receipt,
        "runtime": final_runtime,
    }
    _write_json_atomic(venv / RUNTIME_RECEIPT, receipt)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("venv", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--reuse-built-xformers", action="store_true")
    arguments = parser.parse_args()
    install_runtime(
        arguments.venv,
        arguments.source,
        rebuild_xformers=not arguments.reuse_built_xformers,
    )


if __name__ == "__main__":
    main()
