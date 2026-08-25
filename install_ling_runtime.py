#!/usr/bin/env python3
"""Destructively install and verify the one supported Ling CUDA runtime."""

from __future__ import annotations

import hashlib
import base64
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
    validate_static_attention_probe,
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
VLLM_PATCH_FILENAME = "vllm_bailing_moe_v3_taps.patch"
VLLM_PATCH_PREDECESSOR_FILENAME = "vllm_bailing_moe_v3_taps_v39.patch"
VLLM_PATCH_PREDECESSOR_SHA256 = (
    "b63ddf87daabc2c73a6011ce781c697f2f1c645bf214571cea2885b409f8c517"
)
VLLM_PATCH_PREDECESSOR_RUNTIME_RECEIPT_SHA256 = (
    "fee2359fc652a7db346e390056f78df12927d017fd374bf83ec2fb7e38966b5a"
)
VLLM_PATCH_PREDECESSOR_PROVENANCE_DIGEST = (
    "4ff13080a214abf5292af342e4eed1e3876230932eda0764dc89eabe71981b51"
)
STATIC_ATTENTION_ROUND4_PREDECESSOR_TARGET_PLAN_SHA256 = (
    "0dba0ec4bb3c0e757ed77e4a0bec80b51abcd124ffc486dfef16837946fa3763"
)
STATIC_ATTENTION_ROUND4_PREDECESSOR_RECEIPT_SHA256 = (
    "cbbe81ce331465404a4c4b9fe0c20a4c10779dd09601e290ef7b0fa3b4606e21"
)
STATIC_ATTENTION_ROUND4_PREDECESSOR_INVENTORY_SHA256 = (
    "f9056dda6acdde7ab21a1053558dbf22755d521b3fb9e7d185009887aa95b6fe"
)
STATIC_ATTENTION_ROUND4_PREDECESSOR_XFORMERS_WHEEL_SHA256 = (
    "28ea05898b63254250cfe4e230bb4ef4956106821e2ad27617b70fe4a08508f9"
)
STATIC_ATTENTION_ROUND4_PREDECESSOR_XFORMERS_INVENTORY_SHA256 = (
    "7b7701d2385ec9d4e987bfa44a897e5b703db25a2bd5f2823d4e54df3bd76446"
)
STATIC_ATTENTION_ROUND4_PREDECESSOR_XFORMERS_WHEEL = (
    "xformers-0.0.35-py39-none-linux_x86_64.whl"
)
RUNTIME_RECEIPT = "ling-runtime.json"
NVCC_FLAG_ENVIRONMENT_VARIABLES = (
    "NVCC_PREPEND_FLAGS",
    "NVCC_APPEND_FLAGS",
)


def _configured_patch_predecessor(
    patch: Path,
) -> tuple[Path | None, str | None]:
    if patch.name != VLLM_PATCH_FILENAME:
        return None, None
    return (
        patch.with_name(VLLM_PATCH_PREDECESSOR_FILENAME),
        VLLM_PATCH_PREDECESSOR_SHA256,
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
    predecessor_patch: Path | None = None,
    predecessor_patch_sha256: str | None = None,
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
    predecessor_postimages: dict[str, str] | None = None
    predecessor_targets: set[str] | None = None
    if (predecessor_patch is None) != (predecessor_patch_sha256 is None):
        raise RuntimeError(
            "predecessor patch path and SHA256 must be provided together"
        )
    if predecessor_patch is not None:
        if not predecessor_patch.is_file():
            raise RuntimeError(
                f"required predecessor patch file is missing: {predecessor_patch}"
            )
        actual_predecessor_sha256 = _sha256(predecessor_patch)
        if actual_predecessor_sha256 != predecessor_patch_sha256:
            raise RuntimeError(
                "predecessor patch SHA256 drift: expected "
                f"{predecessor_patch_sha256}, got {actual_predecessor_sha256}"
            )
        predecessor_targets = _patch_targets(repository, predecessor_patch)
        unexpected_predecessor_targets = predecessor_targets - expected_targets
        if unexpected_predecessor_targets:
            raise RuntimeError(
                "predecessor vLLM patch has targets outside the current exact "
                f"inventory: {sorted(unexpected_predecessor_targets)!r}"
            )
        predecessor_target_preimages = {
            relative: preimage_hashes[relative]
            for relative in sorted(predecessor_targets)
        }
        predecessor_changed_postimages = _expected_patch_postimages(
            repository,
            predecessor_patch,
            expected_head=expected_head,
            preimage_hashes=predecessor_target_preimages,
        )
        predecessor_postimages = dict(preimage_hashes)
        predecessor_postimages.update(predecessor_changed_postimages)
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
    elif (
        predecessor_postimages is not None
        and predecessor_targets is not None
        and current_hashes == predecessor_postimages
    ):
        state = "predecessor"
        expected_dirty = set(allowed_dirty_files) | predecessor_targets
        apply_check = (
            "apply",
            "--reverse",
            "--check",
            str(predecessor_patch),
        )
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
    predecessor_patch: Path | None = None,
    predecessor_patch_sha256: str | None = None,
) -> tuple[str, dict[str, object]]:
    return _verified_patch_state(
        repository,
        patch,
        expected_head=expected_head,
        preimage_hashes=preimage_hashes,
        allowed_dirty_files=allowed_dirty_files,
        predecessor_patch=predecessor_patch,
        predecessor_patch_sha256=predecessor_patch_sha256,
    )


def apply_verified_patch(
    repository: Path,
    patch: Path,
    *,
    expected_head: str,
    preimage_hashes: Mapping[str, str],
    allowed_dirty_files: Mapping[str, str],
    predecessor_patch: Path | None = None,
    predecessor_patch_sha256: str | None = None,
) -> dict[str, object]:
    state, receipt = _verified_patch_state(
        repository,
        patch,
        expected_head=expected_head,
        preimage_hashes=preimage_hashes,
        allowed_dirty_files=allowed_dirty_files,
        predecessor_patch=predecessor_patch,
        predecessor_patch_sha256=predecessor_patch_sha256,
    )
    if state == "preimage":
        _git(repository, "apply", str(patch))
    elif state == "predecessor":
        if predecessor_patch is None:
            raise RuntimeError("verified predecessor patch path is unavailable")
        _git(repository, "apply", "--reverse", str(predecessor_patch))
        reverted_hashes = {
            relative: _sha256(_safe_repository_path(repository, relative))
            for relative in sorted(preimage_hashes)
        }
        if reverted_hashes != dict(preimage_hashes):
            raise RuntimeError(
                "vLLM predecessor reverse transition did not restore exact "
                f"preimages: got {reverted_hashes!r}"
            )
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


def apply_verified_runtime_file_patch(
    runtime_root: Path,
    patch: Path,
    *,
    relative_path: str,
    preimage_sha256: str,
    postimage_sha256: str,
) -> dict[str, str]:
    pure = PurePosixPath(relative_path)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise RuntimeError(f"unsafe runtime patch path: {relative_path!r}")
    if not runtime_root.is_dir() or runtime_root.is_symlink():
        raise RuntimeError(f"runtime patch root is missing or unsafe: {runtime_root}")
    if not patch.is_file() or patch.is_symlink():
        raise RuntimeError(f"required runtime patch is missing or unsafe: {patch}")
    patch = patch.resolve()
    target = runtime_root.joinpath(*pure.parts)
    if not target.is_file() or target.is_symlink():
        raise RuntimeError(f"runtime patch target is missing or unsafe: {target}")
    headers = [
        line
        for line in patch.read_text(encoding="utf-8").splitlines()
        if line.startswith(("--- ", "+++ "))
    ]
    expected_headers = [f"--- a/{relative_path}", f"+++ b/{relative_path}"]
    if headers != expected_headers:
        raise RuntimeError(
            "runtime patch target drift: "
            f"expected {expected_headers!r}, got {headers!r}"
        )
    for label, digest in {
        "preimage": preimage_sha256,
        "postimage": postimage_sha256,
    }.items():
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise RuntimeError(f"runtime patch {label} SHA256 is malformed")
    current_sha256 = _sha256(target)
    if current_sha256 == preimage_sha256:
        reverse = False
        expected_candidate_sha256 = postimage_sha256
    elif current_sha256 == postimage_sha256:
        reverse = True
        expected_candidate_sha256 = preimage_sha256
    else:
        raise RuntimeError(
            "runtime patch target state drift: expected exact preimage "
            f"{preimage_sha256} or postimage {postimage_sha256}, "
            f"got {current_sha256}"
        )

    with tempfile.TemporaryDirectory(prefix="ling-runtime-patch-") as temporary_name:
        temporary_root = Path(temporary_name)
        candidate = temporary_root.joinpath(*pure.parts)
        candidate.parent.mkdir(parents=True)
        candidate.write_bytes(target.read_bytes())
        command = ["patch", "--batch", "-p1", "-i", str(patch)]
        if reverse:
            command.insert(2, "--reverse")
        else:
            command.insert(2, "--forward")
        run(command, cwd=temporary_root, capture=True)
        candidate_sha256 = _sha256(candidate)
        if candidate_sha256 != expected_candidate_sha256:
            raise RuntimeError(
                "runtime patch candidate SHA256 drift: expected "
                f"{expected_candidate_sha256}, got {candidate_sha256}"
            )
        candidate_bytes = candidate.read_bytes()

    if not reverse:
        descriptor, temporary_name = tempfile.mkstemp(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".ling-patch",
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(candidate_bytes)
                stream.flush()
                os.fsync(stream.fileno())
            if _sha256(target) != preimage_sha256:
                raise RuntimeError(
                    "runtime patch target changed after candidate validation"
                )
            os.replace(temporary, target)
            directory_descriptor = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
            _require_hash(target, postimage_sha256, "runtime patch postimage")
        except BaseException:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            raise

    return {
        "relative_path": relative_path,
        "patch_sha256": _sha256(patch),
        "preimage_sha256": preimage_sha256,
        "postimage_sha256": postimage_sha256,
    }


def _target_runtime_root(python: Path) -> Path:
    payload = _json_from_python(
        python,
        r'''
import importlib.metadata as metadata
import json

print(json.dumps({"runtime_root": str(metadata.distribution("torch").locate_file(""))}))
''',
    )
    runtime_root = payload.get("runtime_root")
    if not isinstance(runtime_root, str):
        raise RuntimeError("Torch runtime-root probe returned malformed data")
    path = Path(runtime_root)
    if not path.is_dir() or path.is_symlink():
        raise RuntimeError(f"Torch runtime root is missing or unsafe: {path}")
    return path


def _run_isolated_python(
    python: Path,
    source: str,
    *,
    environment: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    inherited = os.environ if environment is None else environment
    sanitized_environment = {
        name: value
        for name, value in inherited.items()
        if not name.upper().startswith("PYTHON")
        and name not in {"__PYVENV_LAUNCHER__", "_PYTHON_SYSCONFIGDATA_NAME"}
    }
    venv_root = python.absolute().parent.parent
    site_packages = (
        venv_root
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    bootstrap = f'''
import os
import sys
from pathlib import Path

if not sys.flags.isolated or not sys.flags.no_site or not sys.flags.ignore_environment:
    raise RuntimeError("static attention probe Python isolation flags are missing")
if any(name.upper().startswith("PYTHON") for name in os.environ):
    raise RuntimeError("static attention probe inherited Python injection variables")
if any(
    name in os.environ
    for name in ("__PYVENV_LAUNCHER__", "_PYTHON_SYSCONFIGDATA_NAME")
):
    raise RuntimeError("static attention probe inherited Python runtime injection")

base_prefix = Path(sys.base_prefix).resolve(strict=True)
stdlib_paths = []
for entry in sys.path:
    if not entry:
        raise RuntimeError("static attention probe inherited the working directory")
    candidate = Path(entry).resolve(strict=False)
    try:
        candidate.relative_to(base_prefix)
    except ValueError as error:
        raise RuntimeError(
            f"static attention probe inherited untrusted sys.path: {{candidate}}"
        ) from error
    stdlib_paths.append(str(candidate))

venv_root = Path({str(venv_root)!r})
site_packages = Path({str(site_packages)!r})
repository = Path({str(REPO_ROOT)!r})
for label, path in (
    ("venv", venv_root),
    ("site-packages", site_packages),
    ("repository", repository),
):
    metadata = os.lstat(path)
    if not path.is_dir() or path.is_symlink() or metadata.st_uid != os.getuid():
        raise RuntimeError(f"static attention probe {{label}} path is unsafe: {{path}}")

sys.prefix = str(venv_root)
sys.exec_prefix = str(venv_root)
sys.path[:] = [str(site_packages), str(repository), *stdlib_paths]
exec(compile({source!r}, "<ling-static-attention-probe>", "exec"), {{
    "__name__": "__main__",
    "__file__": "<ling-static-attention-probe>",
}})
'''
    return run(
        [str(python), "-I", "-S", "-c", bootstrap],
        cwd=REPO_ROOT,
        capture=True,
        env=sanitized_environment,
    )


def _ordered_tolerance_tensor_digest(
    values: object,
    *,
    dtype: str,
    shape: Sequence[int],
    quantum: str,
) -> str:
    if quantum != "0.00001":
        raise RuntimeError(
            f"static attention ordered digest quantum drift: {quantum!r}"
        )
    if not isinstance(dtype, str) or not dtype:
        raise RuntimeError("static attention ordered digest dtype is malformed")
    if not isinstance(shape, (tuple, list)) or not all(
        type(dimension) is int and dimension >= 0 for dimension in shape
    ):
        raise RuntimeError("static attention ordered digest shape is malformed")
    import numpy

    array = numpy.asarray(values, dtype=numpy.float64)
    expected_shape = tuple(shape)
    if array.shape != expected_shape:
        raise RuntimeError(
            "static attention ordered digest shape drift: "
            f"expected {expected_shape}, got {array.shape}"
        )
    if not bool(numpy.isfinite(array).all()):
        raise RuntimeError("static attention ordered digest contains non-finite values")
    scaled = array / numpy.float64(quantum)
    int64 = numpy.iinfo(numpy.int64)
    if bool((scaled < int64.min).any()) or bool((scaled > int64.max).any()):
        raise RuntimeError("static attention ordered digest exceeds int64 range")
    quantized = numpy.rint(scaled).astype("<i8", copy=False)
    storage = numpy.ascontiguousarray(quantized).tobytes(order="C")
    payload = {
        "dtype": dtype,
        "shape": list(shape),
        "mode": "ordered-quantized-elements-v1",
        "quantum": quantum,
        "element_count": int(quantized.size),
        "ordered_storage_sha256": hashlib.sha256(storage).hexdigest(),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _static_attention_patch_preflight(
    python: Path,
    config: LingConfig,
) -> tuple[str, dict[str, str]]:
    patch = REPO_ROOT / config.runtime.torch_attention_meta_patch
    source = REPO_ROOT / config.runtime.static_kda_source
    _require_hash(
        patch,
        config.runtime.torch_attention_meta_patch_sha256,
        "Torch efficient-attention meta patch",
    )
    _require_hash(
        source,
        config.runtime.static_kda_source_digest,
        "static KDA source",
    )
    runtime_root = _target_runtime_root(python)
    relative = config.runtime.torch_attention_meta_relative_path
    target = runtime_root.joinpath(*PurePosixPath(relative).parts)
    current_sha256 = _sha256(target)
    if current_sha256 == config.runtime.torch_attention_meta_preimage_sha256:
        state = "preimage"
    elif current_sha256 == config.runtime.torch_attention_meta_postimage_sha256:
        state = "postimage"
    else:
        raise RuntimeError(
            "runtime patch target state drift: expected exact configured "
            f"pre/postimage, got {current_sha256}"
        )
    with tempfile.TemporaryDirectory(
        prefix="ling-static-attention-preflight-"
    ) as temporary_name:
        temporary_root = Path(temporary_name)
        candidate = temporary_root.joinpath(*PurePosixPath(relative).parts)
        candidate.parent.mkdir(parents=True)
        candidate.write_bytes(target.read_bytes())
        receipt = apply_verified_runtime_file_patch(
            temporary_root,
            patch,
            relative_path=relative,
            preimage_sha256=(
                config.runtime.torch_attention_meta_preimage_sha256
            ),
            postimage_sha256=(
                config.runtime.torch_attention_meta_postimage_sha256
            ),
        )
    return state, receipt


def _apply_static_attention_patch(
    python: Path,
    config: LingConfig,
) -> tuple[dict[str, str], dict[str, str]]:
    runtime_root = _target_runtime_root(python)
    receipt = apply_verified_runtime_file_patch(
        runtime_root,
        REPO_ROOT / config.runtime.torch_attention_meta_patch,
        relative_path=config.runtime.torch_attention_meta_relative_path,
        preimage_sha256=config.runtime.torch_attention_meta_preimage_sha256,
        postimage_sha256=config.runtime.torch_attention_meta_postimage_sha256,
    )
    target = runtime_root.joinpath(
        *PurePosixPath(config.runtime.torch_attention_meta_relative_path).parts
    )
    patched_file_hashes = {
        config.runtime.torch_attention_meta_relative_path: _require_hash(
            target,
            config.runtime.torch_attention_meta_postimage_sha256,
            "patched Torch efficient-attention meta registration",
        )
    }
    return receipt, patched_file_hashes


def _static_attention_runtime_probe(
    python: Path,
    config: LingConfig,
) -> dict[str, object]:
    source = r'''
import hashlib
import json
import os
from pathlib import Path

required = {
    "FLA_DISABLE_BACKEND_DISPATCH": "1",
    "FLA_DISABLE_TENSOR_CACHE": "1",
    "FLA_FLASH_KDA": "0",
    "FLA_TILELANG": "0",
}
for name, expected in required.items():
    if os.environ.get(name) != expected:
        raise RuntimeError(f"{name} must be {expected} before FLA import")
if os.environ.get("FLA_FLASH_KDA_TRAIN") not in {None, "0"}:
    raise RuntimeError("FLA_FLASH_KDA_TRAIN is forbidden")

expected_uuid = "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9"
if os.environ.get("CUDA_VISIBLE_DEVICES") != expected_uuid:
    raise RuntimeError(
        "static attention probe requires exact CUDA_VISIBLE_DEVICES="
        f"{expected_uuid}"
    )

import pynvml
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("static attention probe requires one visible CUDA device")
capability = list(torch.cuda.get_device_capability())
if capability != [8, 9]:
    raise RuntimeError(
        f"static attention probe compute-capability drift: {capability!r}"
    )
pynvml.nvmlInit()
try:
    handle = pynvml.nvmlDeviceGetHandleByUUID(expected_uuid)
    actual_uuid = str(pynvml.nvmlDeviceGetUUID(handle))
finally:
    pynvml.nvmlShutdown()
if actual_uuid != expected_uuid:
    raise RuntimeError(
        f"static attention probe UUID drift: expected {expected_uuid}, "
        f"got {actual_uuid}"
    )

from ling_contract import current_static_cutlass_backend, load_config
from install_ling_runtime import _ordered_tolerance_tensor_digest
from ling_static_kda import resolve_static_kda_backend, static_kda
from ling_student import _static_cutlass_attention, validate_static_attention_runtime

config = load_config(Path("configs/ling_router_distillation.json"))
validate_static_attention_runtime()
tokens = 8192
generator = torch.Generator(device="cuda").manual_seed(20260823)
cu_seqlens = torch.tensor(
    [0, 0, 2048, 6144, tokens, tokens],
    device="cuda",
    dtype=torch.int32,
)

def differentiable(tensor):
    return tensor.detach().contiguous().requires_grad_(True)

def tensor_digest(tensor, mode):
    canonical = tensor.detach().contiguous()
    payload = {
        "dtype": str(canonical.dtype),
        "shape": list(canonical.shape),
        "mode": mode,
    }
    if mode == "raw-bytes-v1":
        storage = canonical.view(torch.uint8).cpu().numpy().tobytes(order="C")
        payload["storage_sha256"] = hashlib.sha256(storage).hexdigest()
    elif mode == "ordered-quantized-elements-v1":
        return _ordered_tolerance_tensor_digest(
            canonical.to(device="cpu", dtype=torch.float64).numpy(),
            dtype=str(canonical.dtype),
            shape=tuple(canonical.shape),
            quantum="0.00001",
        )
    else:
        raise RuntimeError(
            f"unsupported static attention tensor digest mode: {mode}"
        )
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

def canonical_digest(payload):
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

shape = (1, tokens, 2, 32)
kda_inputs = (
    differentiable(torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                               generator=generator).mul_(0.1)),
    differentiable(torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                               generator=generator).mul_(0.1)),
    differentiable(torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                               generator=generator).mul_(0.1)),
    differentiable(torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                               generator=generator).mul_(0.1)),
    differentiable(torch.full((1, tokens, 2), 0.5, device="cuda",
                              dtype=torch.bfloat16)),
    differentiable(torch.tensor([-0.2, 0.1], device="cuda",
                                dtype=torch.float32)),
    differentiable(torch.linspace(-0.1, 0.1, 64, device="cuda",
                                  dtype=torch.float32)),
)
kda_input_digests = [
    tensor_digest(tensor, "raw-bytes-v1") for tensor in kda_inputs
]
kda_output = static_kda(*kda_inputs, cu_seqlens)
kda_gradients = torch.autograd.grad(kda_output.float().square().sum(), kda_inputs)

mla_inputs = (
    differentiable(torch.randn((1, tokens, 2, 64), device="cuda",
                               dtype=torch.bfloat16, generator=generator).mul_(0.1)),
    differentiable(torch.randn((1, tokens, 2, 64), device="cuda",
                               dtype=torch.bfloat16, generator=generator).mul_(0.1)),
    differentiable(torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                               generator=generator).mul_(0.1)),
)
mla_input_digests = [
    tensor_digest(tensor, "raw-bytes-v1") for tensor in mla_inputs
]
mla_output = _static_cutlass_attention(
    *mla_inputs,
    cu_seqlens,
    64**-0.5,
)
mla_gradients = torch.autograd.grad(mla_output.float().square().sum(), mla_inputs)

def execution_evidence(output, inputs, gradients, gradient_digest_mode):
    if tuple(output.shape) != tuple(inputs[2].shape):
        raise RuntimeError(
            f"static attention probe output shape drift: {tuple(output.shape)}"
        )
    if output.dtype is not torch.bfloat16:
        raise RuntimeError(
            f"static attention probe output dtype drift: {output.dtype}"
        )
    if len(gradients) != len(inputs):
        raise RuntimeError("static attention probe gradient count drift")
    all_finite = bool(torch.isfinite(output).all().item())
    for index, (gradient, expected) in enumerate(zip(gradients, inputs, strict=True)):
        if gradient is None:
            raise RuntimeError(
                f"static attention probe gradient {index} is missing"
            )
        if tuple(gradient.shape) != tuple(expected.shape):
            raise RuntimeError(
                f"static attention probe gradient {index} shape drift"
            )
        if gradient.dtype is not expected.dtype:
            raise RuntimeError(
                f"static attention probe gradient {index} dtype drift"
            )
        all_finite = all_finite and bool(torch.isfinite(gradient).all().item())
    if not all_finite:
        raise RuntimeError("static attention probe produced non-finite values")
    return {
        "output_shape": list(output.shape),
        "output_dtype": str(output.dtype),
        "gradient_shapes": [list(gradient.shape) for gradient in gradients],
        "gradient_dtypes": [str(gradient.dtype) for gradient in gradients],
        "all_finite": all_finite,
        "output_digest_mode": "raw-bytes-v1",
        "output_sha256": tensor_digest(output, "raw-bytes-v1"),
        "gradient_digest_modes": [gradient_digest_mode] * len(gradients),
        "gradient_sha256": [
            tensor_digest(gradient, gradient_digest_mode)
            for gradient in gradients
        ],
    }

torch.cuda.synchronize()
kda_execution = execution_evidence(
    kda_output, kda_inputs, kda_gradients, "raw-bytes-v1"
)
mla_execution = execution_evidence(
    mla_output,
    mla_inputs,
    mla_gradients,
    "ordered-quantized-elements-v1",
)
oracle_body = {
    "schema_version": 2,
    "tensor_digest_algorithm": "sha256-canonical-tensor-v3",
    "seed": 20260823,
    "cu_seqlens": [0, 0, 2048, 6144, tokens, tokens],
    "inputs": {
        "kda": kda_input_digests,
        "mla": mla_input_digests,
    },
    "executions": {
        "kda": {
            "output_digest_mode": kda_execution["output_digest_mode"],
            "output_sha256": kda_execution["output_sha256"],
            "gradient_digest_modes": kda_execution[
                "gradient_digest_modes"
            ],
            "gradient_sha256": kda_execution["gradient_sha256"],
        },
        "mla": {
            "output_digest_mode": mla_execution["output_digest_mode"],
            "output_sha256": mla_execution["output_sha256"],
            "gradient_digest_modes": mla_execution[
                "gradient_digest_modes"
            ],
            "gradient_sha256": mla_execution["gradient_sha256"],
        },
    },
}
payload = {
    "schema_version": 1,
    "device": {
        "type": "cuda",
        "uuid": actual_uuid,
        "compute_capability": capability,
    },
    "provider": {
        "kda": resolve_static_kda_backend(),
        "mla": current_static_cutlass_backend(config),
    },
    "executions": {
        "kda": kda_execution,
        "mla": mla_execution,
    },
    "oracle": {
        **oracle_body,
        "canonical_sha256": canonical_digest(oracle_body),
    },
}
print(json.dumps(payload, sort_keys=True))
'''
    environment = dict(os.environ)
    environment.update(
        {
            "FLA_DISABLE_BACKEND_DISPATCH": "1",
            "FLA_DISABLE_TENSOR_CACHE": "1",
            "FLA_FLASH_KDA": "0",
            "FLA_TILELANG": "0",
            "FLA_FLASH_KDA_TRAIN": "0",
        }
    )
    result = _run_isolated_python(
        python,
        source,
        environment=environment,
    )
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"static attention runtime probe returned malformed JSON: {result.stdout!r}"
        ) from error
    validate_static_attention_probe(payload, config)
    return payload


def _restore_verified_patch_state(
    repository: Path,
    patch: Path,
    *,
    initial_state: str,
    expected_head: str,
    preimage_hashes: Mapping[str, str],
    allowed_dirty_files: Mapping[str, str],
    predecessor_patch: Path | None,
    predecessor_patch_sha256: str | None,
) -> None:
    if initial_state == "postimage":
        return
    state, _ = _verified_patch_state(
        repository,
        patch,
        expected_head=expected_head,
        preimage_hashes=preimage_hashes,
        allowed_dirty_files=allowed_dirty_files,
        predecessor_patch=predecessor_patch,
        predecessor_patch_sha256=predecessor_patch_sha256,
    )
    if state == initial_state:
        return
    if state != "postimage":
        raise RuntimeError(
            "runtime patch rollback requires exact current postimages, "
            f"got {state}"
        )
    _git(repository, "apply", "--reverse", str(patch))
    if initial_state == "predecessor":
        if predecessor_patch is None:
            raise RuntimeError("runtime patch rollback predecessor is unavailable")
        _git(repository, "apply", str(predecessor_patch))
    elif initial_state != "preimage":
        raise RuntimeError(
            f"unsupported runtime patch rollback state: {initial_state}"
        )
    restored_state, _ = _verified_patch_state(
        repository,
        patch,
        expected_head=expected_head,
        preimage_hashes=preimage_hashes,
        allowed_dirty_files=allowed_dirty_files,
        predecessor_patch=predecessor_patch,
        predecessor_patch_sha256=predecessor_patch_sha256,
    )
    if restored_state != initial_state:
        raise RuntimeError(
            "runtime patch rollback state drift: expected "
            f"{initial_state}, got {restored_state}"
        )


def _read_private_transition_file(path: Path, label: str) -> bytes:
    """Read a transaction-owned file without following or racing a symlink."""

    try:
        before = os.lstat(path)
    except FileNotFoundError:
        raise RuntimeError(f"required {label} is missing: {path}") from None
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_uid != os.getuid()
        or before.st_nlink != 1
        or stat.S_IMODE(before.st_mode) != 0o600
    ):
        raise RuntimeError(f"unsafe {label} metadata: {path}")
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        after = os.fstat(descriptor)
        identity = lambda value: (
            value.st_dev,
            value.st_ino,
            value.st_mode,
            value.st_uid,
            value.st_nlink,
            value.st_size,
        )
        if identity(after) != identity(before):
            raise RuntimeError(f"{label} inode changed while opening: {path}")
        if after.st_size > 1024 * 1024:
            raise RuntimeError(f"{label} is unexpectedly large: {path}")
        payload = bytearray()
        while len(payload) < after.st_size:
            block = os.read(descriptor, after.st_size - len(payload))
            if not block:
                break
            payload.extend(block)
        if len(payload) != after.st_size or os.read(descriptor, 1):
            raise RuntimeError(f"{label} size changed while reading: {path}")
        return bytes(payload)
    finally:
        os.close(descriptor)


def _unlink_private_transition_file(path: Path, label: str) -> None:
    _read_private_transition_file(path, label)
    path.unlink()
    parent_descriptor = os.open(
        path.parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
    )
    try:
        os.fsync(parent_descriptor)
    finally:
        os.close(parent_descriptor)


def _runtime_transition_target_digest(
    config: LingConfig,
    patch: Path,
    predecessor_patch_sha256: str | None,
    *,
    rebuild_xformers: bool,
) -> str:
    payload = {
        "provenance_digest": build_provenance(config).digest,
        "current_patch_sha256": _sha256(patch),
        "predecessor_patch_sha256": predecessor_patch_sha256,
        "rebuild_xformers": rebuild_xformers,
    }
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _validate_runtime_transition(
    transition: object,
    *,
    patch: Path,
    predecessor_patch_sha256: str | None,
    target_plan_sha256: str,
) -> bytes | None:
    expected_keys = {
        "schema_version",
        "phase",
        "initial_patch_state",
        "current_patch_sha256",
        "predecessor_patch_sha256",
        "prior_receipt_sha256",
        "prior_receipt_base64",
        "prior_package_inventory_sha256",
        "prior_package_inventory",
        "target_plan_sha256",
    }
    if not isinstance(transition, dict) or set(transition) != expected_keys:
        raise RuntimeError("runtime transition journal schema drift")
    if transition["schema_version"] != 2:
        raise RuntimeError("runtime transition journal schema drift")
    if transition["phase"] not in {
        "prepared",
        "package-mutation",
        "packages-validated",
        "patch-applied",
        "receipt-published",
        "recovery-required",
        "recovered-commit-forward",
    }:
        raise RuntimeError("runtime transition journal phase drift")
    if transition["initial_patch_state"] not in {
        "preimage",
        "predecessor",
        "postimage",
    }:
        raise RuntimeError("runtime transition journal patch state drift")
    if (
        transition["current_patch_sha256"] != _sha256(patch)
        or transition["predecessor_patch_sha256"]
        != predecessor_patch_sha256
        or transition["target_plan_sha256"] != target_plan_sha256
    ):
        raise RuntimeError("runtime transition journal identity drift")
    inventory = transition["prior_package_inventory"]
    inventory_sha256 = transition["prior_package_inventory_sha256"]
    if not isinstance(inventory, str) or not isinstance(inventory_sha256, str):
        raise RuntimeError("runtime transition package inventory is malformed")
    if hashlib.sha256(inventory.encode("utf-8")).hexdigest() != inventory_sha256:
        raise RuntimeError("runtime transition package inventory SHA256 drift")
    encoded_receipt = transition["prior_receipt_base64"]
    receipt_sha256 = transition["prior_receipt_sha256"]
    if encoded_receipt is None:
        if receipt_sha256 is not None:
            raise RuntimeError("runtime transition prior receipt identity drift")
        return None
    if not isinstance(encoded_receipt, str) or not isinstance(receipt_sha256, str):
        raise RuntimeError("runtime transition prior receipt is malformed")
    try:
        prior_receipt = base64.b64decode(encoded_receipt, validate=True)
    except (ValueError, TypeError) as error:
        raise RuntimeError("runtime transition prior receipt is malformed") from error
    if hashlib.sha256(prior_receipt).hexdigest() != receipt_sha256:
        raise RuntimeError("runtime transition prior receipt SHA256 drift")
    return prior_receipt


def _set_runtime_transition_phase(
    journal_path: Path,
    transition: Mapping[str, object],
    phase: str,
) -> dict[str, object]:
    updated = dict(transition)
    updated["phase"] = phase
    _write_json_atomic(journal_path, updated)
    return updated


def _restore_prior_runtime_receipt(
    receipt_path: Path,
    prior_receipt: bytes | None,
) -> None:
    if prior_receipt is None:
        if receipt_path.exists() or receipt_path.is_symlink():
            _unlink_private_transition_file(receipt_path, "runtime receipt")
        return
    descriptor, temporary_name = tempfile.mkstemp(
        dir=receipt_path.parent,
        prefix=f".{receipt_path.name}.",
        suffix=".rollback",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(prior_receipt)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, receipt_path)
        parent_descriptor = os.open(
            receipt_path.parent,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
        )
        try:
            os.fsync(parent_descriptor)
        finally:
            os.close(parent_descriptor)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _canonical_recovery_package_inventory(
    inventory: str,
    package_versions: Mapping[str, object],
) -> str:
    normalized: list[str] = []
    direct_packages = ("fla-core", "xformers")
    for line in inventory.splitlines():
        replacement = None
        for name in direct_packages:
            if line.startswith(f"{name} @ file://"):
                version = package_versions.get(name)
                if not isinstance(version, str) or not version:
                    raise RuntimeError(
                        "recovered runtime receipt package version is missing: "
                        f"{name}"
                    )
                replacement = f"{name}=={version}"
                break
        normalized.append(line if replacement is None else replacement)
    return "\n".join(normalized) + ("\n" if inventory.endswith("\n") else "")


def _secure_runtime_file_sha256(path: Path, label: str) -> str:
    try:
        before = os.lstat(path)
    except OSError as error:
        raise RuntimeError(f"recovered {label} is unavailable: {path}") from error
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_uid != os.getuid()
        or before.st_nlink != 1
    ):
        raise RuntimeError(f"recovered {label} metadata is unsafe: {path}")
    descriptor: int | None = None
    digest = hashlib.sha256()
    identity = lambda value: (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_uid,
        value.st_nlink,
        stat.S_IFMT(value.st_mode),
    )
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        opened = os.fstat(descriptor)
        if identity(opened) != identity(before):
            raise RuntimeError(f"recovered {label} changed while opening: {path}")
        while True:
            block = os.read(descriptor, 1024 * 1024)
            if not block:
                break
            digest.update(block)
        after = os.fstat(descriptor)
        current = os.lstat(path)
        if identity(after) != identity(before) or identity(current) != identity(
            before
        ):
            raise RuntimeError(f"recovered {label} changed while reading: {path}")
    except OSError as error:
        raise RuntimeError(
            f"failed securely reading recovered {label}: {path}"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return digest.hexdigest()


def _find_unique_verified_cached_artifact(
    cache_root: Path,
    filename: str,
    expected_sha256: str,
) -> Path:
    try:
        root_metadata = os.lstat(cache_root)
    except OSError as error:
        raise RuntimeError(
            f"versioned recovery artifact cache is unavailable: {cache_root}"
        ) from error
    if (
        not stat.S_ISDIR(root_metadata.st_mode)
        or stat.S_ISLNK(root_metadata.st_mode)
        or root_metadata.st_uid != os.getuid()
    ):
        raise RuntimeError(
            f"versioned recovery artifact cache is unsafe: {cache_root}"
        )
    matches: list[Path] = []
    for candidate in cache_root.rglob(filename):
        digest = _secure_runtime_file_sha256(
            candidate,
            "versioned recovery artifact candidate",
        )
        if digest == expected_sha256:
            matches.append(candidate)
    if len(matches) != 1:
        raise RuntimeError(
            "versioned recovery requires exactly one verified cached artifact, "
            f"got {len(matches)}"
        )
    return matches[0]


def _copy_verified_recovery_artifact(
    source: Path,
    destination: Path,
    expected_sha256: str,
) -> None:
    before = os.lstat(source)
    identity = lambda value: (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_uid,
        value.st_nlink,
        stat.S_IFMT(value.st_mode),
    )
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_uid != os.getuid()
        or before.st_nlink != 1
    ):
        raise RuntimeError("versioned recovery source artifact metadata drift")
    source_descriptor: int | None = None
    target_descriptor: int | None = None
    digest = hashlib.sha256()
    try:
        source_descriptor = os.open(
            source,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        opened = os.fstat(source_descriptor)
        if identity(opened) != identity(before):
            raise RuntimeError(
                "versioned recovery source artifact changed while opening"
            )
        target_descriptor = os.open(
            destination,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC,
            0o600,
        )
        while True:
            block = os.read(source_descriptor, 1024 * 1024)
            if not block:
                break
            digest.update(block)
            view = memoryview(block)
            while view:
                written = os.write(target_descriptor, view)
                if written <= 0:
                    raise RuntimeError(
                        "versioned recovery artifact staging write failed"
                    )
                view = view[written:]
        os.fsync(target_descriptor)
        after = os.fstat(source_descriptor)
        current = os.lstat(source)
        if identity(after) != identity(before) or identity(current) != identity(
            before
        ):
            raise RuntimeError(
                "versioned recovery source artifact changed while staging"
            )
    except OSError as error:
        raise RuntimeError("versioned recovery artifact staging failed") from error
    finally:
        if source_descriptor is not None:
            os.close(source_descriptor)
        if target_descriptor is not None:
            os.close(target_descriptor)
    if digest.hexdigest() != expected_sha256:
        raise RuntimeError("versioned recovery staged artifact SHA256 drift")


def _restore_recovered_runtime_packages(
    python: Path,
    prior_package_inventory: str,
    restored_receipt: bytes,
) -> None:
    if hashlib.sha256(prior_package_inventory.encode("utf-8")).hexdigest() != (
        STATIC_ATTENTION_ROUND4_PREDECESSOR_INVENTORY_SHA256
    ):
        raise RuntimeError("versioned recovery package inventory identity drift")
    try:
        envelope = json.loads(restored_receipt)
        xformers_inventory = envelope["payload"]["xformers"]["installed_files"]
    except (KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            "versioned recovery predecessor xFormers receipt is malformed"
        ) from error
    if (
        not isinstance(xformers_inventory, dict)
        or xformers_inventory.get("digest")
        != STATIC_ATTENTION_ROUND4_PREDECESSOR_XFORMERS_INVENTORY_SHA256
    ):
        raise RuntimeError(
            "versioned recovery predecessor xFormers inventory drift"
        )
    cache_root = Path.home() / ".cache" / "uv" / "sdists-v9" / "path"
    artifact = _find_unique_verified_cached_artifact(
        cache_root,
        STATIC_ATTENTION_ROUND4_PREDECESSOR_XFORMERS_WHEEL,
        STATIC_ATTENTION_ROUND4_PREDECESSOR_XFORMERS_WHEEL_SHA256,
    )
    with tempfile.TemporaryDirectory(
        prefix=".ling-runtime-recovery-",
        dir=python.parent.parent,
    ) as temporary_name:
        staged = (
            Path(temporary_name)
            / STATIC_ATTENTION_ROUND4_PREDECESSOR_XFORMERS_WHEEL
        )
        _copy_verified_recovery_artifact(
            artifact,
            staged,
            STATIC_ATTENTION_ROUND4_PREDECESSOR_XFORMERS_WHEEL_SHA256,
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
                str(staged),
            ],
            cwd=REPO_ROOT,
        )


def _validate_recovered_runtime_packages(
    python: Path,
    prior_package_inventory: str,
    restored_receipt: bytes,
) -> None:
    try:
        envelope = json.loads(restored_receipt)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("recovered runtime receipt is malformed") from error
    if not isinstance(envelope, dict) or set(envelope) != {
        "schema_version",
        "payload",
        "digest",
    }:
        raise RuntimeError("recovered runtime receipt schema drift")
    payload = envelope.get("payload")
    body = {
        "schema_version": envelope.get("schema_version"),
        "payload": payload,
    }
    if (
        envelope.get("schema_version") != RUNTIME_RECEIPT_SCHEMA_VERSION
        or not isinstance(payload, dict)
        or envelope.get("digest")
        != hashlib.sha256(
            json.dumps(
                body,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
    ):
        raise RuntimeError("recovered runtime receipt digest drift")
    runtime = payload.get("runtime")
    if not isinstance(runtime, dict) or _runtime_snapshot(python) != runtime:
        raise RuntimeError("recovered runtime package snapshot drift")
    package_versions = runtime.get("packages")
    if not isinstance(package_versions, dict):
        raise RuntimeError("recovered runtime package versions are malformed")
    current_freeze = run(
        ["uv", "pip", "freeze", "--python", str(python)],
        cwd=REPO_ROOT,
        capture=True,
    ).stdout
    if _canonical_recovery_package_inventory(
        current_freeze,
        package_versions,
    ) != _canonical_recovery_package_inventory(
        prior_package_inventory,
        package_versions,
    ):
        raise RuntimeError("recovered runtime full package inventory drift")
    for receipt_name, distribution in (
        ("fla_core", "fla-core"),
        ("xformers", "xformers"),
    ):
        receipt = payload.get(receipt_name)
        if not isinstance(receipt, dict):
            raise RuntimeError(
                f"recovered runtime {distribution} receipt is malformed"
            )
        current = _inventory_payload(_installed_inventory(python, distribution))
        if receipt.get("installed_files") != current:
            raise RuntimeError(
                f"recovered runtime {distribution} file inventory drift"
            )
    if payload.get("xformers_abi") != _xformers_snapshot(python):
        raise RuntimeError("recovered runtime xFormers ABI drift")
    patched_files = payload.get("patched_file_hashes")
    if not isinstance(patched_files, dict) or not patched_files:
        raise RuntimeError("recovered runtime patched-file receipt is malformed")
    runtime_root = _target_runtime_root(python)
    for relative, expected in sorted(patched_files.items()):
        pure = PurePosixPath(relative) if isinstance(relative, str) else None
        if (
            pure is None
            or pure.is_absolute()
            or not pure.parts
            or ".." in pure.parts
            or not isinstance(expected, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected) is None
        ):
            raise RuntimeError("recovered runtime patched-file identity is malformed")
        target = runtime_root.joinpath(*pure.parts)
        actual = _secure_runtime_file_sha256(target, "patched runtime file")
        if actual != expected:
            raise RuntimeError(
                "recovered runtime patched-file digest drift: "
                f"expected {expected}, got {actual}: {relative}"
            )


def _fsync_verified_patch_state(
    repository: Path,
    relative_paths: Mapping[str, str],
) -> None:
    directories: set[Path] = set()
    for relative in sorted(relative_paths):
        pure = PurePosixPath(relative)
        if pure.is_absolute() or not pure.parts or ".." in pure.parts:
            raise RuntimeError(f"unsafe recovered patch path: {relative!r}")
        target = repository.joinpath(*pure.parts)
        _secure_runtime_file_sha256(target, "vLLM patch file")
        descriptor = os.open(
            target,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        directories.add(target.parent)
    for directory in sorted(directories):
        descriptor = os.open(
            directory,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
        )
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _recover_runtime_transition(
    venv: Path,
    repository: Path,
    patch: Path,
    *,
    expected_head: str,
    preimage_hashes: Mapping[str, str],
    allowed_dirty_files: Mapping[str, str],
    predecessor_patch: Path | None,
    predecessor_patch_sha256: str | None,
    receipt_path: Path,
    target_plan_sha256: str,
    rollover_predecessor_target_plan_sha256: str | None = None,
    rollover_predecessor_receipt_sha256: str | None = None,
    rollover_predecessor_inventory_sha256: str | None = None,
) -> bool:
    journal_path = venv / ".ling-runtime-transition.json"
    if not journal_path.exists() and not journal_path.is_symlink():
        return False
    raw_journal = _read_private_transition_file(
        journal_path,
        "runtime transition journal",
    )
    try:
        transition = json.loads(raw_journal)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("runtime transition journal is malformed") from error
    journal_target = (
        transition.get("target_plan_sha256")
        if isinstance(transition, dict)
        else None
    )
    rollover = journal_target != target_plan_sha256
    if rollover:
        if (
            not isinstance(transition, dict)
            or transition.get("phase") != "recovery-required"
            or journal_target != rollover_predecessor_target_plan_sha256
            or transition.get("prior_receipt_sha256")
            != rollover_predecessor_receipt_sha256
            or transition.get("prior_package_inventory_sha256")
            != rollover_predecessor_inventory_sha256
        ):
            raise RuntimeError("runtime transition journal identity drift")
    validation_target = journal_target if rollover else target_plan_sha256
    if not isinstance(validation_target, str):
        raise RuntimeError("runtime transition journal identity drift")
    prior_receipt = _validate_runtime_transition(
        transition,
        patch=patch,
        predecessor_patch_sha256=predecessor_patch_sha256,
        target_plan_sha256=validation_target,
    )
    initial_state = transition["initial_patch_state"]

    current_state, _ = _verified_patch_state(
        repository,
        patch,
        expected_head=expected_head,
        preimage_hashes=preimage_hashes,
        allowed_dirty_files=allowed_dirty_files,
        predecessor_patch=predecessor_patch,
        predecessor_patch_sha256=predecessor_patch_sha256,
    )
    if current_state == "postimage" and initial_state != "postimage":
        _restore_verified_patch_state(
            repository,
            patch,
            initial_state=initial_state,
            expected_head=expected_head,
            preimage_hashes=preimage_hashes,
            allowed_dirty_files=allowed_dirty_files,
            predecessor_patch=predecessor_patch,
            predecessor_patch_sha256=predecessor_patch_sha256,
        )
    elif current_state != initial_state:
        raise RuntimeError(
            "runtime transition recovery state drift: expected exact current "
            f"postimages or initial {initial_state}, got {current_state}"
        )

    candidate_path = receipt_path.with_name(f".{receipt_path.name}.candidate")
    if candidate_path.exists() or candidate_path.is_symlink():
        if rollover:
            raise RuntimeError(
                "versioned runtime transition recovery candidate drift"
            )
        _unlink_private_transition_file(
            candidate_path,
            "runtime receipt candidate",
        )
    restored_state, _ = _verified_patch_state(
        repository,
        patch,
        expected_head=expected_head,
        preimage_hashes=preimage_hashes,
        allowed_dirty_files=allowed_dirty_files,
        predecessor_patch=predecessor_patch,
        predecessor_patch_sha256=predecessor_patch_sha256,
    )
    if restored_state != initial_state:
        raise RuntimeError(
            "runtime transition recovery failed to restore exact patch state"
        )
    _restore_prior_runtime_receipt(receipt_path, prior_receipt)
    _fsync_verified_patch_state(repository, preimage_hashes)
    if rollover:
        if prior_receipt is None:
            raise RuntimeError(
                "versioned runtime transition predecessor receipt is missing"
            )
        observed_receipt = _read_private_transition_file(
            receipt_path,
            "recovered runtime receipt",
        )
        if observed_receipt != prior_receipt:
            raise RuntimeError("recovered runtime receipt byte identity drift")
        _restore_recovered_runtime_packages(
            venv / "bin" / "python",
            transition["prior_package_inventory"],
            observed_receipt,
        )
        _validate_recovered_runtime_packages(
            venv / "bin" / "python",
            transition["prior_package_inventory"],
            observed_receipt,
        )
        _unlink_private_transition_file(
            journal_path,
            "runtime transition journal",
        )
        return True
    _set_runtime_transition_phase(
        journal_path,
        transition,
        "recovered-commit-forward",
    )
    return True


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
import os
import platform

for name, expected in {
    "FLA_DISABLE_BACKEND_DISPATCH": "1",
    "FLA_DISABLE_TENSOR_CACHE": "1",
    "FLA_FLASH_KDA": "0",
    "FLA_TILELANG": "0",
}.items():
    os.environ[name] = expected
    if os.environ.get(name) != expected:
        raise RuntimeError(f"failed sealing {name} before FLA import")
os.environ["FLA_FLASH_KDA_TRAIN"] = "0"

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


def _validate_predecessor_transition_receipt(
    receipt_path: Path,
    *,
    expected_receipt_sha256: str,
    expected_patch_sha256: str,
    expected_provenance_digest: str,
) -> None:
    raw_receipt = _read_private_transition_file(
        receipt_path,
        "predecessor runtime receipt",
    )
    if hashlib.sha256(raw_receipt).hexdigest() != expected_receipt_sha256:
        raise RuntimeError("exact predecessor runtime receipt SHA256 drift")
    try:
        envelope = json.loads(raw_receipt)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("predecessor runtime receipt is malformed") from error
    if not isinstance(envelope, dict) or set(envelope) != {
        "schema_version",
        "payload",
        "digest",
    }:
        raise RuntimeError("predecessor runtime receipt envelope schema drift")
    payload = envelope["payload"]
    if (
        type(envelope["schema_version"]) is not int
        or envelope["schema_version"] != RUNTIME_RECEIPT_SCHEMA_VERSION
        or not isinstance(payload, dict)
    ):
        raise RuntimeError("predecessor runtime receipt schema version drift")
    expected_digest = hashlib.sha256(
        json.dumps(
            {
                "schema_version": envelope["schema_version"],
                "payload": payload,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    if envelope["digest"] != expected_digest:
        raise RuntimeError("predecessor runtime receipt digest mismatch")
    vllm_patch = payload.get("vllm_patch")
    if (
        not isinstance(vllm_patch, dict)
        or vllm_patch.get("patch_sha256") != expected_patch_sha256
    ):
        raise RuntimeError("predecessor runtime receipt patch SHA256 drift")
    if payload.get("provenance_digest") != expected_provenance_digest:
        raise RuntimeError("predecessor provenance digest drift")


def install_runtime(venv: Path, source: Path, *, rebuild_xformers: bool) -> None:
    venv = Path(venv).absolute()
    source = Path(source).absolute()
    config = load_config(CONFIG_PATH)
    patch = REPO_ROOT / config.runtime.vllm_patch
    if not patch.is_file():
        raise RuntimeError(f"required vLLM patch file is missing: {patch}")
    predecessor_patch, predecessor_patch_sha256 = (
        _configured_patch_predecessor(patch)
    )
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

    initial_patch_state, patch_receipt = _patch_preflight(
        source,
        patch,
        expected_head=config.runtime.vllm_commit,
        preimage_hashes=config.runtime.vllm_patch_preimages,
        allowed_dirty_files=config.runtime.allowed_dirty_files,
        predecessor_patch=predecessor_patch,
        predecessor_patch_sha256=predecessor_patch_sha256,
    )
    receipt_path = venv / config.runtime.runtime_receipt
    if initial_patch_state == "predecessor":
        if not rebuild_xformers:
            raise RuntimeError(
                "versioned predecessor migration requires a full xFormers rebuild"
            )
        _validate_predecessor_transition_receipt(
            receipt_path,
            expected_receipt_sha256=(
                VLLM_PATCH_PREDECESSOR_RUNTIME_RECEIPT_SHA256
            ),
            expected_patch_sha256=VLLM_PATCH_PREDECESSOR_SHA256,
            expected_provenance_digest=(
                VLLM_PATCH_PREDECESSOR_PROVENANCE_DIGEST
            ),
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
    static_attention_patch_state, static_attention_patch_receipt = (
        _static_attention_patch_preflight(python, config)
    )
    target_plan_sha256 = _runtime_transition_target_digest(
        config,
        patch,
        predecessor_patch_sha256,
        rebuild_xformers=rebuild_xformers,
    )

    with runtime_receipt_transaction_lock(receipt_path):
        recovered = _recover_runtime_transition(
            venv,
            source,
            patch,
            expected_head=config.runtime.vllm_commit,
            preimage_hashes=config.runtime.vllm_patch_preimages,
            allowed_dirty_files=config.runtime.allowed_dirty_files,
            predecessor_patch=predecessor_patch,
            predecessor_patch_sha256=predecessor_patch_sha256,
            receipt_path=receipt_path,
            target_plan_sha256=target_plan_sha256,
            rollover_predecessor_target_plan_sha256=(
                STATIC_ATTENTION_ROUND4_PREDECESSOR_TARGET_PLAN_SHA256
            ),
            rollover_predecessor_receipt_sha256=(
                STATIC_ATTENTION_ROUND4_PREDECESSOR_RECEIPT_SHA256
            ),
            rollover_predecessor_inventory_sha256=(
                STATIC_ATTENTION_ROUND4_PREDECESSOR_INVENTORY_SHA256
            ),
        )
        if recovered:
            initial_patch_state, patch_receipt = _patch_preflight(
                source,
                patch,
                expected_head=config.runtime.vllm_commit,
                preimage_hashes=config.runtime.vllm_patch_preimages,
                allowed_dirty_files=config.runtime.allowed_dirty_files,
                predecessor_patch=predecessor_patch,
                predecessor_patch_sha256=predecessor_patch_sha256,
            )
        _install_runtime_locked(
            venv,
            source,
            rebuild_xformers=rebuild_xformers,
            config=config,
            patch=patch,
            predecessor_patch=predecessor_patch,
            predecessor_patch_sha256=predecessor_patch_sha256,
            python=python,
            host_compiler=host_compiler,
            toolchain=toolchain,
            initial_patch_state=initial_patch_state,
            patch_receipt=patch_receipt,
            static_attention_patch_state=static_attention_patch_state,
            static_attention_patch_receipt=static_attention_patch_receipt,
            target_plan_sha256=target_plan_sha256,
        )


def _install_runtime_locked(
    venv: Path,
    source: Path,
    *,
    rebuild_xformers: bool,
    config: LingConfig,
    patch: Path,
    predecessor_patch: Path | None,
    predecessor_patch_sha256: str | None,
    python: Path,
    host_compiler: HostCompilerSnapshot,
    toolchain: CudaToolkitSnapshot,
    initial_patch_state: str,
    patch_receipt: dict[str, object],
    static_attention_patch_state: str,
    static_attention_patch_receipt: dict[str, str],
    target_plan_sha256: str,
) -> None:

    if static_attention_patch_state not in {"preimage", "postimage"}:
        raise RuntimeError(
            "static attention patch preflight state drift: "
            f"{static_attention_patch_state!r}"
        )

    xformers_receipt: dict[str, object] | None = None
    if not rebuild_xformers:
        xformers_receipt = _load_existing_xformers_receipt(
            venv,
            python,
            config,
            host_compiler,
            toolchain,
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
    receipt_path = venv / config.runtime.runtime_receipt
    candidate_path = receipt_path.with_name(f".{receipt_path.name}.candidate")
    journal_path = venv / ".ling-runtime-transition.json"
    if candidate_path.exists() or candidate_path.is_symlink():
        raise RuntimeError(
            f"stale runtime receipt candidate requires recovery: {candidate_path}"
        )
    if journal_path.exists() or journal_path.is_symlink():
        raw_transition = _read_private_transition_file(
            journal_path,
            "runtime transition journal",
        )
        try:
            transition = json.loads(raw_transition)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError("runtime transition journal is malformed") from error
        prior_receipt = _validate_runtime_transition(
            transition,
            patch=patch,
            predecessor_patch_sha256=predecessor_patch_sha256,
            target_plan_sha256=target_plan_sha256,
        )
        if transition["phase"] != "recovered-commit-forward":
            raise RuntimeError(
                "runtime transition must be recovered before commit-forward"
            )
    else:
        prior_receipt = (
            _read_private_transition_file(receipt_path, "prior runtime receipt")
            if receipt_path.exists() or receipt_path.is_symlink()
            else None
        )
        frozen = run(
            ["uv", "pip", "freeze", "--python", str(python)],
            cwd=REPO_ROOT,
            capture=True,
        ).stdout
        transition = {
            "schema_version": 2,
            "phase": "prepared",
            "initial_patch_state": initial_patch_state,
            "current_patch_sha256": _sha256(patch),
            "predecessor_patch_sha256": predecessor_patch_sha256,
            "prior_receipt_sha256": (
                hashlib.sha256(prior_receipt).hexdigest()
                if prior_receipt is not None
                else None
            ),
            "prior_receipt_base64": (
                base64.b64encode(prior_receipt).decode("ascii")
                if prior_receipt is not None
                else None
            ),
            "prior_package_inventory_sha256": hashlib.sha256(
                frozen.encode("utf-8")
            ).hexdigest(),
            "prior_package_inventory": frozen,
            "target_plan_sha256": target_plan_sha256,
        }
        _write_json_atomic(journal_path, transition)

    transition = _set_runtime_transition_phase(
        journal_path,
        transition,
        "package-mutation",
    )
    try:
        with tempfile.TemporaryDirectory(prefix="ling-runtime-") as temporary_name:
            temporary_root = Path(temporary_name)
            fla_receipt = download_verified(
                config.runtime.fla_core_url,
                temporary_root / config.runtime.fla_core_wheel,
                config.runtime.fla_core_sha256,
            )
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
        final_runtime = _runtime_snapshot(python)
        _validate_runtime_snapshot(final_runtime, config)
        tensorboard_cli_smoke(python, config.runtime.tensorboard)
        provenance = build_provenance(config)
        transition = _set_runtime_transition_phase(
            journal_path,
            transition,
            "packages-validated",
        )
        (
            applied_static_attention_receipt,
            patched_file_hashes,
        ) = _apply_static_attention_patch(python, config)
        if applied_static_attention_receipt != static_attention_patch_receipt:
            raise RuntimeError(
                "static attention patch receipt changed after preflight"
            )
        static_attention_probe = _static_attention_runtime_probe(
            python,
            config,
        )
        applied_receipt = apply_verified_patch(
            source,
            patch,
            expected_head=config.runtime.vllm_commit,
            preimage_hashes=config.runtime.vllm_patch_preimages,
            allowed_dirty_files=config.runtime.allowed_dirty_files,
            predecessor_patch=predecessor_patch,
            predecessor_patch_sha256=predecessor_patch_sha256,
        )
        if applied_receipt != patch_receipt:
            raise RuntimeError("runtime patch receipt changed after preflight")
        transition = _set_runtime_transition_phase(
            journal_path,
            transition,
            "patch-applied",
        )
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
            torch_attention_meta_patch=static_attention_patch_receipt,
            static_kda_source_digest=config.runtime.static_kda_source_digest,
            patched_file_hashes=patched_file_hashes,
            static_attention_backend=config.runtime.static_attention_backend,
            static_attention_probe=static_attention_probe,
            runtime=final_runtime,
        )
        _write_json_atomic(candidate_path, receipt)
        validate_runtime_receipt(
            config,
            candidate_path,
            provenance=provenance,
            xformers_snapshot=xformers_snapshot,
            installed_inventories=installed_inventories,
            cuda_toolkit=toolchain,
            patched_file_hashes=patched_file_hashes,
        )
        os.replace(candidate_path, receipt_path)
        parent_descriptor = os.open(
            receipt_path.parent,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
        )
        try:
            os.fsync(parent_descriptor)
        finally:
            os.close(parent_descriptor)
        transition = _set_runtime_transition_phase(
            journal_path,
            transition,
            "receipt-published",
        )
        _unlink_private_transition_file(
            journal_path,
            "runtime transition journal",
        )
    except BaseException as error:
        try:
            if candidate_path.exists() or candidate_path.is_symlink():
                _unlink_private_transition_file(
                    candidate_path,
                    "runtime receipt candidate",
                )
            _restore_verified_patch_state(
                source,
                patch,
                initial_state=initial_patch_state,
                expected_head=config.runtime.vllm_commit,
                preimage_hashes=config.runtime.vllm_patch_preimages,
                allowed_dirty_files=config.runtime.allowed_dirty_files,
                predecessor_patch=predecessor_patch,
                predecessor_patch_sha256=predecessor_patch_sha256,
            )
            _restore_prior_runtime_receipt(receipt_path, prior_receipt)
            observed_receipt = (
                _read_private_transition_file(
                    receipt_path,
                    "prior runtime receipt",
                )
                if receipt_path.exists() or receipt_path.is_symlink()
                else None
            )
            if observed_receipt != prior_receipt:
                raise RuntimeError(
                    "runtime patch rollback did not preserve the prior receipt"
                )
            _set_runtime_transition_phase(
                journal_path,
                transition,
                "recovery-required",
            )
        except BaseException as rollback_error:
            raise RuntimeError(
                "runtime transition rollback failed; durable journal retained at "
                f"{journal_path}"
            ) from rollback_error
        raise error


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
