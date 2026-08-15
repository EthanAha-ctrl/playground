#!/usr/bin/env python3
"""Destructively install and verify the one supported Ling CUDA runtime."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

from ling_contract import (
    CudaToolkitSnapshot,
    HostCompilerSnapshot,
    LingConfig,
    RUNTIME_RECEIPT_SCHEMA_VERSION,
    SETUPTOOLS_VERSION,
    build_installed_distribution_inventory,
    build_provenance,
    build_runtime_receipt,
    load_config,
    runtime_receipt_transaction_lock,
    validate_cuda_toolkit,
    validate_host_compiler,
    validate_runtime_receipt,
    validate_xformers_snapshot,
)


REPO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = REPO_ROOT / "configs/ling_router_distillation.json"
FLA_WHEEL = "fla_core-0.5.1-py3-none-any.whl"
FLA_SHA256 = "02150d34aa1e37f6b8ed9b2feec5d29af93680573e5077ed981238179c11fb06"
REQUIRED = {
    "torch": "2.13.0+cu130",
    "transformers": "5.15.0",
    "triton": "3.7.1",
    "fla-core": "0.5.1",
    "xformers": "0.0.35",
    "safetensors": "0.8.0",
    "setuptools": SETUPTOOLS_VERSION,
    "apache-tvm-ffi": "0.1.11",
    "tilelang": "0.1.12",
    "nvidia-cutlass-dsl": "4.6.0",
    "nvidia-cutlass-dsl-libs-base": "4.6.0",
    "nvidia-cutlass-dsl-libs-core": "4.6.0",
    "nvidia-cutlass-dsl-libs-cu12": "4.6.0",
    "nvidia-cutlass-dsl-libs-cu13": "4.6.0",
    "protobuf": "6.33.6",
    "packaging": "25.0",
    "pillow": "11.3.0",
    "fsspec": "2025.3.0",
}
XFORMERS_VERSION = "0.0.35"
XFORMERS_COMMIT = "03b91d7d9ff295ae68a320e2e733dd6c2ef8f342"
VLLM_COMMIT = "ba1cdcfcf05f581d1f58cc911644fed62317c8c6"
RUNTIME_RECEIPT = "ling-runtime.json"
NVCC_FLAG_ENVIRONMENT_VARIABLES = (
    "NVCC_PREPEND_FLAGS",
    "NVCC_APPEND_FLAGS",
)


def run(
    command: Sequence[str],
    *,
    cwd: Path,
    capture: bool = False,
    env: Mapping[str, str] | None = None,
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
            env=None if env is None else dict(env),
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


def validate_nvcc_build_environment(
    environment: Mapping[str, str] | None = None,
) -> None:
    inherited = os.environ if environment is None else environment
    injected = [
        variable
        for variable in NVCC_FLAG_ENVIRONMENT_VARIABLES
        if variable in inherited
    ]
    if injected:
        raise RuntimeError(
            "inherited nvcc flag injection is forbidden: "
            + ", ".join(injected)
        )


def _nvcc_compile_link_smoke(
    toolchain: CudaToolkitSnapshot,
    host_compiler: HostCompilerSnapshot,
) -> None:
    with tempfile.TemporaryDirectory(prefix="ling-runtime-cuda133-smoke-") as name:
        work = Path(name)
        source = work / "runtime-cuda-13.3-smoke.cu"
        executable = work / "runtime-cuda-13.3-smoke"
        source.write_text(
            "#include <cstdio>\n"
            "#include <cuda_runtime.h>\n"
            "__global__ void ling_runtime_cuda133_kernel() {}\n"
            "int main() { std::puts(\"ling-runtime-cuda133-ok\"); return 0; }\n",
            encoding="utf-8",
        )
        run(
            [
                str(toolchain.nvcc_path),
                "-std=c++17",
                "-ccbin",
                str(host_compiler.cxx_compiler),
                "-arch=sm_89",
                str(source),
                "-o",
                str(executable),
            ],
            cwd=work,
        )
        if executable.is_symlink() or not executable.is_file() or not os.access(
            executable, os.X_OK
        ):
            raise RuntimeError("runtime CUDA 13.3 smoke did not produce an executable")
        result = run([str(executable)], cwd=work, capture=True)
        if result.stdout != "ling-runtime-cuda133-ok\n":
            raise RuntimeError(
                f"runtime CUDA 13.3 smoke output drift: {result.stdout!r}"
            )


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


def _commit_object_bytes(repository: Path, commit: str, relative: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", "show", f"{commit}:{relative}"],
            cwd=repository,
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"failed to read pinned vLLM commit object {commit}:{relative}"
        ) from error
    return result.stdout


def _expected_patch_postimages(
    repository: Path,
    patch: Path,
    *,
    expected_head: str,
    preimage_hashes: Mapping[str, str],
) -> dict[str, str]:
    with tempfile.TemporaryDirectory(
        prefix="ling-vllm-patch-preimages-"
    ) as temporary_name:
        tree = Path(temporary_name)
        for relative, expected_sha256 in sorted(preimage_hashes.items()):
            contents = _commit_object_bytes(repository, expected_head, relative)
            actual_sha256 = hashlib.sha256(contents).hexdigest()
            if actual_sha256 != expected_sha256:
                raise RuntimeError(
                    "pinned vLLM commit-object preimage SHA256 mismatch for "
                    f"{relative}: expected {expected_sha256}, got {actual_sha256}"
                )
            destination = _safe_repository_path(tree, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                destination.write_bytes(contents)
            except OSError as error:
                raise RuntimeError(
                    f"failed to materialize pinned vLLM preimage {relative}"
                ) from error
        _git(tree, "apply", "--check", str(patch))
        _git(tree, "apply", str(patch))
        return {
            relative: _sha256(_safe_repository_path(tree, relative))
            for relative in sorted(preimage_hashes)
        }


def _verified_patch_state(
    repository: Path,
    patch: Path,
    *,
    expected_head: str,
    preimage_hashes: Mapping[str, str],
    allowed_dirty_files: Mapping[str, str],
) -> tuple[str, dict[str, object]]:
    if not patch.is_file():
        raise RuntimeError(f"required vLLM patch file is missing: {patch}")
    if not repository.is_dir():
        raise RuntimeError(
            f"required vLLM source directory is missing: {repository}"
        )
    actual_head = _git(repository, "rev-parse", "HEAD")
    if actual_head != expected_head:
        raise RuntimeError(
            f"vLLM HEAD drift: expected {expected_head}, got {actual_head}"
        )

    patch_targets = _patch_targets(repository, patch)
    expected_targets = set(preimage_hashes)
    if patch_targets != expected_targets:
        raise RuntimeError(
            "vLLM patch target drift: "
            f"expected {sorted(expected_targets)!r}, got {sorted(patch_targets)!r}"
        )
    postimage_hashes = _expected_patch_postimages(
        repository,
        patch,
        expected_head=expected_head,
        preimage_hashes=preimage_hashes,
    )
    current_hashes = {
        relative: _sha256(_safe_repository_path(repository, relative))
        for relative in sorted(preimage_hashes)
    }
    exact_preimages = dict(preimage_hashes)
    if current_hashes == exact_preimages:
        state = "preimage"
        expected_dirty = set(allowed_dirty_files)
        apply_check = ("apply", "--check", str(patch))
    elif current_hashes == postimage_hashes:
        state = "postimage"
        expected_dirty = set(allowed_dirty_files) | expected_targets
        apply_check = ("apply", "--reverse", "--check", str(patch))
    else:
        classifications = {
            relative: (
                "preimage"
                if current_hashes[relative] == exact_preimages[relative]
                else "postimage"
                if current_hashes[relative] == postimage_hashes[relative]
                else f"drift:{current_hashes[relative]}"
            )
            for relative in sorted(current_hashes)
        }
        raise RuntimeError(
            "vLLM patch target state drift: expected all exact preimages or "
            f"all exact postimages, got {classifications!r}"
        )

    dirty = _dirty_paths(repository)
    if set(dirty) != expected_dirty:
        raise RuntimeError(
            f"vLLM dirty path drift in {state} state: "
            f"expected {sorted(expected_dirty)!r}, got {sorted(dirty)!r}"
        )
    actual_allowed: dict[str, str] = {}
    for relative, expected_sha256 in sorted(allowed_dirty_files.items()):
        path = _safe_repository_path(repository, relative)
        actual_allowed[relative] = _require_hash(
            path,
            expected_sha256,
            "allowed dirty vLLM file",
        )
    _git(repository, *apply_check)
    receipt = {
        "repository_head": actual_head,
        "patch_sha256": _sha256(patch),
        "preimage_sha256": exact_preimages,
        "postimage_sha256": postimage_hashes,
        "allowed_dirty_sha256": actual_allowed,
    }
    return state, receipt


def _patch_preflight(
    repository: Path,
    patch: Path,
    *,
    expected_head: str,
    preimage_hashes: Mapping[str, str],
    allowed_dirty_files: Mapping[str, str],
) -> dict[str, object]:
    _, receipt = _verified_patch_state(
        repository,
        patch,
        expected_head=expected_head,
        preimage_hashes=preimage_hashes,
        allowed_dirty_files=allowed_dirty_files,
    )
    return receipt


def apply_verified_patch(
    repository: Path,
    patch: Path,
    *,
    expected_head: str,
    preimage_hashes: Mapping[str, str],
    allowed_dirty_files: Mapping[str, str],
) -> dict[str, object]:
    state, receipt = _verified_patch_state(
        repository,
        patch,
        expected_head=expected_head,
        preimage_hashes=preimage_hashes,
        allowed_dirty_files=allowed_dirty_files,
    )
    if state == "preimage":
        _git(repository, "apply", str(patch))
    actual_postimages = {
        relative: _sha256(_safe_repository_path(repository, relative))
        for relative in sorted(preimage_hashes)
    }
    expected_postimages = receipt["postimage_sha256"]
    if actual_postimages != expected_postimages:
        raise RuntimeError(
            "vLLM patch postimage SHA256 drift after lifecycle transition: "
            f"expected {expected_postimages!r}, got {actual_postimages!r}"
        )
    return receipt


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


def _xformers_gitlinks(repository: Path, commit: str) -> dict[str, str]:
    output = _git(repository, "ls-tree", "-r", commit)
    gitlinks: dict[str, str] = {}
    for line in output.splitlines():
        try:
            metadata_part, relative = line.split("\t", 1)
            mode, object_type, object_sha = metadata_part.split(" ", 2)
        except ValueError as error:
            raise RuntimeError(
                f"unexpected xFormers git tree record: {line!r}"
            ) from error
        if mode == "160000":
            if object_type != "commit" or re.fullmatch(
                r"[0-9a-f]{40}", object_sha
            ) is None:
                raise RuntimeError(f"malformed xFormers gitlink: {line!r}")
            gitlinks[relative] = object_sha
    return gitlinks


def validate_xformers_source(
    repository: Path,
    config: LingConfig,
) -> dict[str, object]:
    if not repository.is_dir() or repository.is_symlink():
        raise RuntimeError(f"xFormers source directory is missing or unsafe: {repository}")
    expected_commit = config.runtime.xformers_commit
    if re.fullmatch(r"[0-9a-f]{40}", expected_commit) is None:
        raise RuntimeError(
            f"xFormers commit pin is not a full SHA: {expected_commit!r}"
        )
    tag_commit = resolve_commit(repository, f"v{config.runtime.xformers}")
    pinned_commit = resolve_commit(repository, expected_commit)
    if tag_commit != expected_commit or pinned_commit != expected_commit:
        raise RuntimeError(
            "xFormers release tag drift: "
            f"tag={tag_commit}, pin={pinned_commit}, expected={expected_commit}"
        )
    head = _git(repository, "rev-parse", "HEAD")
    if head != expected_commit:
        raise RuntimeError(
            f"xFormers HEAD drift: expected {expected_commit}, got {head}"
        )
    source_sha256 = _source_sha256(repository, expected_commit)
    if source_sha256 != config.runtime.xformers_source_sha256:
        raise RuntimeError(
            "xFormers source archive SHA256 mismatch: "
            f"expected {config.runtime.xformers_source_sha256}, got {source_sha256}"
        )
    expected_submodules = dict(config.runtime.xformers_submodules)
    actual_gitlinks = _xformers_gitlinks(repository, expected_commit)
    if actual_gitlinks != expected_submodules:
        raise RuntimeError(
            "xFormers submodule gitlink drift: "
            f"expected {expected_submodules!r}, got {actual_gitlinks!r}"
        )
    resolved_submodules: dict[str, str] = {}
    for relative, expected_submodule_commit in sorted(expected_submodules.items()):
        submodule = _safe_repository_path(repository, relative)
        if not submodule.is_dir():
            raise RuntimeError(f"xFormers submodule is missing: {relative}")
        try:
            resolved = _git(submodule, "rev-parse", "HEAD")
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"xFormers submodule is not initialized: {relative}"
            ) from error
        if resolved != expected_submodule_commit:
            raise RuntimeError(
                f"xFormers submodule HEAD drift for {relative}: "
                f"expected {expected_submodule_commit}, got {resolved}"
            )
        resolved_submodules[relative] = resolved
    return {
        "commit": expected_commit,
        "source_sha256": source_sha256,
        "submodules": resolved_submodules,
    }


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
import tvm_ffi
import tilelang
from fla.ops.kda import chunk_kda
import cutlass
import cuda.tile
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
    "setuptools",
    "apache-tvm-ffi",
    "tilelang",
    "nvidia-cutlass-dsl",
    "nvidia-cutlass-dsl-libs-base",
    "nvidia-cutlass-dsl-libs-core",
    "nvidia-cutlass-dsl-libs-cu12",
    "nvidia-cutlass-dsl-libs-cu13",
    "protobuf",
    "packaging",
    "pillow",
    "fsspec",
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


def _installed_inventory(python: Path, distribution: str):
    source = f'''
import importlib.metadata as metadata
import json
from pathlib import PurePosixPath

name = {json.dumps(distribution)}
installed = metadata.distribution(name)
if installed.files is None:
    raise RuntimeError(f"{{name}} installed distribution has no file manifest")
top_levels = set()
for entry in installed.files:
    parts = PurePosixPath(str(entry)).parts
    if not parts or parts[0] in {{"..", "."}}:
        continue
    top_level = parts[0]
    if top_level.endswith((".dist-info", ".data", ".egg-info")):
        continue
    top_levels.add(top_level)
print(json.dumps({{
    top_level: str(installed.locate_file(top_level))
    for top_level in sorted(top_levels)
}}, sort_keys=True))
'''
    payload = _json_from_python(python, source)
    roots: dict[str, Path] = {}
    for logical_root, path in payload.items():
        if not isinstance(logical_root, str) or not isinstance(path, str):
            raise RuntimeError(
                f"{distribution} installed root probe returned malformed data"
            )
        roots[logical_root] = Path(path)
    return build_installed_distribution_inventory(distribution, roots=roots)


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
        "setuptools": SETUPTOOLS_VERSION,
        "pytest": config.runtime.pytest,
        "flashinfer-python": config.runtime.flashinfer,
        "apache-tvm-ffi": config.runtime.apache_tvm_ffi,
        "tilelang": config.runtime.tilelang,
        "nvidia-cutlass-dsl": config.runtime.nvidia_cutlass_dsl,
        "nvidia-cutlass-dsl-libs-base": config.runtime.nvidia_cutlass_dsl_libs_base,
        "nvidia-cutlass-dsl-libs-core": config.runtime.nvidia_cutlass_dsl_libs_core,
        "nvidia-cutlass-dsl-libs-cu12": config.runtime.nvidia_cutlass_dsl_libs_cu12,
        "nvidia-cutlass-dsl-libs-cu13": config.runtime.nvidia_cutlass_dsl_libs_cu13,
        "protobuf": config.runtime.protobuf,
        "packaging": config.runtime.packaging,
        "pillow": config.runtime.pillow,
        "fsspec": config.runtime.fsspec,
    }
    if packages != expected_packages:
        raise RuntimeError(
            "installed runtime package versions drift: "
            f"expected {expected_packages!r}, got {packages!r}"
        )


def tensorboard_cli_smoke(
    python: Path,
    expected_version: str,
    *,
    environment: Mapping[str, str] | None = None,
) -> None:
    if not expected_version:
        raise ValueError("TensorBoard CLI expected version is empty")
    entrypoint = python.parent / "tensorboard"
    try:
        metadata = os.lstat(entrypoint)
    except OSError as error:
        raise RuntimeError(
            f"target venv TensorBoard entry point is unavailable: {entrypoint}"
        ) from error
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or not metadata.st_mode & stat.S_IXUSR
    ):
        raise RuntimeError(f"target venv TensorBoard entry point is unsafe: {entrypoint}")
    descriptor: int | None = None
    try:
        descriptor = os.open(
            entrypoint,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        opened = os.fstat(descriptor)
        raw = os.read(descriptor, 4096)
        after = os.fstat(descriptor)
        current = os.lstat(entrypoint)
    except OSError as error:
        raise RuntimeError(
            f"target venv TensorBoard entry point is unreadable: {entrypoint}"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    identity = lambda value: (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        value.st_nlink,
    )
    if (
        identity(metadata) != identity(opened)
        or identity(opened) != identity(after)
        or identity(after) != identity(current)
    ):
        raise RuntimeError(
            f"target venv TensorBoard entry point changed while validating: {entrypoint}"
        )
    shebang = raw.splitlines(keepends=True)[0] if raw else b""
    expected_shebang = f"#!{python}\n".encode("utf-8")
    if shebang != expected_shebang:
        raise RuntimeError(
            "target venv TensorBoard entry point shebang drift: "
            f"expected {expected_shebang!r}, got {shebang!r}"
        )
    result = run(
        [entrypoint, "--version"],
        cwd=REPO_ROOT,
        capture=True,
        env=environment,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    actual = lines[-1] if lines else None
    if actual != expected_version:
        raise RuntimeError(
            "TensorBoard CLI version drift: "
            f"expected {expected_version!r}, got {actual!r}"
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
    toolchain: CudaToolkitSnapshot,
    host_compiler: HostCompilerSnapshot,
) -> dict[str, object]:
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
    _git(source, "checkout", "--detach", config.runtime.xformers_commit)
    _git(source, "submodule", "update", "--init", "--recursive")
    source_receipt = validate_xformers_source(source, config)
    run(["uv", "pip", "uninstall", "--python", str(python), "xformers"], cwd=REPO_ROOT)
    build_env = os.environ.copy()
    build_env.update(
        {
            "CUDA_HOME": str(toolchain.cuda_toolkit_home),
            "PATH": str(toolchain.cuda_toolkit_home / "bin")
            + (
                os.pathsep + build_env["PATH"]
                if build_env.get("PATH")
                else ""
            ),
            "CC": str(host_compiler.c_compiler),
            "CXX": str(host_compiler.cxx_compiler),
            "TORCH_CUDA_ARCH_LIST": config.runtime.xformers_cuda_arch_list,
            "XFORMERS_BUILD_TYPE": "Release",
            "BUILD_VERSION": config.runtime.xformers,
        }
    )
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
        env=build_env,
    )
    return source_receipt


def _inventory_payload(inventory: object) -> object:
    from dataclasses import fields, is_dataclass

    if not is_dataclass(inventory) or isinstance(inventory, type):
        raise RuntimeError("installed distribution inventory is malformed")

    def serialize(value: object) -> object:
        if isinstance(value, Path):
            return str(value)
        if is_dataclass(value) and not isinstance(value, type):
            return {
                field.name: serialize(getattr(value, field.name))
                for field in fields(value)
            }
        if isinstance(value, Mapping):
            return {str(key): serialize(child) for key, child in value.items()}
        if isinstance(value, (list, tuple)):
            return [serialize(child) for child in value]
        return value

    return serialize(inventory)


def _load_existing_xformers_receipt(
    venv: Path,
    python: Path,
    config: LingConfig,
    host_compiler: HostCompilerSnapshot,
    cuda_toolkit: CudaToolkitSnapshot,
) -> dict[str, object]:
    receipt_path = venv / config.runtime.runtime_receipt
    try:
        envelope = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            "rebuild_xformers=False requires a valid prior Ling runtime receipt"
        ) from error
    if not isinstance(envelope, dict) or set(envelope) != {
        "schema_version",
        "payload",
        "digest",
    }:
        raise RuntimeError("prior Ling runtime receipt envelope schema drift")
    if (
        type(envelope["schema_version"]) is not int
        or envelope["schema_version"] != RUNTIME_RECEIPT_SCHEMA_VERSION
        or not isinstance(envelope["payload"], dict)
    ):
        raise RuntimeError("prior Ling runtime receipt schema version drift")
    encoded = json.dumps(
        {
            "schema_version": envelope["schema_version"],
            "payload": envelope["payload"],
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    expected_digest = hashlib.sha256(encoded).hexdigest()
    if envelope["digest"] != expected_digest:
        raise RuntimeError("prior Ling runtime receipt digest mismatch")
    payload = envelope["payload"]
    provenance = build_provenance(config)
    if payload.get("provenance_digest") != provenance.digest:
        raise RuntimeError("prior Ling runtime receipt provenance drift")
    expected_host_compiler = _inventory_payload(host_compiler)
    if payload.get("host_compiler") != expected_host_compiler:
        raise RuntimeError("prior Ling runtime receipt host compiler drift")
    expected_cuda_toolkit = _inventory_payload(cuda_toolkit)
    if payload.get("cuda_toolkit") != expected_cuda_toolkit:
        raise RuntimeError("prior Ling runtime receipt CUDA toolchain drift")
    xformers = payload.get("xformers")
    if not isinstance(xformers, dict):
        raise RuntimeError("prior Ling runtime receipt has no xFormers provenance")
    current_inventory = _installed_inventory(python, "xformers")
    expected_xformers = {
        "commit": config.runtime.xformers_commit,
        "source_sha256": config.runtime.xformers_source_sha256,
        "submodules": dict(config.runtime.xformers_submodules),
        "installed_files": _inventory_payload(current_inventory),
    }
    if xformers != expected_xformers:
        raise RuntimeError(
            "prior xFormers source or installed file inventory drift"
        )
    current_abi = _xformers_snapshot(python)
    validate_xformers_snapshot(current_abi, config)
    if payload.get("xformers_abi") != current_abi:
        raise RuntimeError("prior xFormers ABI receipt drift")
    return {
        "commit": config.runtime.xformers_commit,
        "source_sha256": config.runtime.xformers_source_sha256,
        "submodules": dict(config.runtime.xformers_submodules),
    }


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
        parent_descriptor = os.open(
            path.parent,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
        )
        try:
            os.fsync(parent_descriptor)
        finally:
            os.close(parent_descriptor)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def install_runtime(venv: Path, source: Path, *, rebuild_xformers: bool) -> None:
    venv = Path(venv).absolute()
    source = Path(source).absolute()
    config = load_config(CONFIG_PATH)
    patch = REPO_ROOT / config.runtime.vllm_patch
    if not patch.is_file():
        raise RuntimeError(f"required vLLM patch file is missing: {patch}")
    python = venv / "bin" / "python"
    if not python.is_file():
        raise RuntimeError(f"required target environment is missing Python: {python}")
    if source.resolve() != config.runtime.vllm_source.resolve():
        raise RuntimeError(
            "vLLM source path drift: "
            f"expected {config.runtime.vllm_source}, got {source}"
        )

    validate_nvcc_build_environment()
    host_compiler = validate_host_compiler(config)
    toolchain = validate_cuda_toolkit(config)
    _nvcc_compile_link_smoke(toolchain, host_compiler)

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

    receipt_path = venv / config.runtime.runtime_receipt
    with runtime_receipt_transaction_lock(receipt_path):
        _install_runtime_locked(
            venv,
            source,
            rebuild_xformers=rebuild_xformers,
            config=config,
            patch=patch,
            python=python,
            host_compiler=host_compiler,
            toolchain=toolchain,
        )


def _install_runtime_locked(
    venv: Path,
    source: Path,
    *,
    rebuild_xformers: bool,
    config: LingConfig,
    patch: Path,
    python: Path,
    host_compiler: HostCompilerSnapshot,
    toolchain: CudaToolkitSnapshot,
) -> None:

    xformers_receipt: dict[str, object] | None = None
    if not rebuild_xformers:
        xformers_receipt = _load_existing_xformers_receipt(
            venv,
            python,
            config,
            host_compiler,
            toolchain,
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
            f"setuptools=={SETUPTOOLS_VERSION}",
            f"pytest=={config.runtime.pytest}",
            f"flashinfer-python=={config.runtime.flashinfer}",
            f"apache-tvm-ffi=={config.runtime.apache_tvm_ffi}",
            f"nvidia-cutlass-dsl[cu13]=={config.runtime.nvidia_cutlass_dsl}",
            f"nvidia-cutlass-dsl-libs-base=={config.runtime.nvidia_cutlass_dsl_libs_base}",
            f"nvidia-cutlass-dsl-libs-core=={config.runtime.nvidia_cutlass_dsl_libs_core}",
            f"nvidia-cutlass-dsl-libs-cu12=={config.runtime.nvidia_cutlass_dsl_libs_cu12}",
            f"nvidia-cutlass-dsl-libs-cu13=={config.runtime.nvidia_cutlass_dsl_libs_cu13}",
            f"protobuf=={config.runtime.protobuf}",
            f"packaging=={config.runtime.packaging}",
            f"pillow=={config.runtime.pillow}",
            f"fsspec=={config.runtime.fsspec}",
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
                f"tilelang=={config.runtime.tilelang}",
            ],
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
            xformers_receipt = _build_xformers(
                python,
                temporary_root,
                config,
                toolchain,
                host_compiler,
            )

    if xformers_receipt is None:
        raise RuntimeError("xFormers provenance is missing after runtime installation")

    run(
        ["uv", "pip", "check", "--python", str(python)],
        cwd=REPO_ROOT,
    )
    xformers_snapshot = _xformers_snapshot(python)
    validate_xformers_snapshot(xformers_snapshot, config)
    installed_inventories = {
        "fla-core": _installed_inventory(python, "fla-core"),
        "xformers": _installed_inventory(python, "xformers"),
    }
    patch_receipt = apply_verified_patch(
        source,
        patch,
        expected_head=config.runtime.vllm_commit,
        preimage_hashes=config.runtime.vllm_patch_preimages,
        allowed_dirty_files=config.runtime.allowed_dirty_files,
    )
    final_runtime = _runtime_snapshot(python)
    _validate_runtime_snapshot(final_runtime, config)
    tensorboard_cli_smoke(python, config.runtime.tensorboard)
    provenance = build_provenance(config)
    receipt = build_runtime_receipt(
        config,
        provenance,
        fla_core={
            "wheel": config.runtime.fla_core_wheel,
            "sha256": fla_receipt["sha256"],
            "installed_files": installed_inventories["fla-core"],
        },
        xformers={
            **xformers_receipt,
            "installed_files": installed_inventories["xformers"],
        },
        xformers_abi=xformers_snapshot,
        host_compiler=host_compiler,
        cuda_toolkit=toolchain,
        vllm_patch=patch_receipt,
        runtime=final_runtime,
    )
    receipt_path = venv / config.runtime.runtime_receipt
    _write_json_atomic(receipt_path, receipt)
    validate_runtime_receipt(
        config,
        receipt_path,
        provenance=provenance,
        xformers_snapshot=xformers_snapshot,
        installed_inventories=installed_inventories,
        cuda_toolkit=toolchain,
    )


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
