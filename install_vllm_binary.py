#!/usr/bin/env python3
"""Install the pinned official vLLM wheel into its isolated environment.

There is intentionally one installation path.  Any incompatibility is fatal: this
program never selects a CPU package and never falls back to a source build.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent
VENV = REPO_ROOT / ".venv-vllm"
VENV_PYTHON = VENV / "bin" / "python"
VLLM_VERSION = "0.26.0"
REQUIRED_GPU = "NVIDIA RTX 6000 Ada Generation"
REQUIRED_DRIVER = "610.43.03"
REQUIRED_CAPABILITY = [8, 9]
LLAMA_CPP_COMMIT = "6ee0f65793da4bca2301826f70383aef2da60345"
RECEIPT = REPO_ROOT / "cache" / "vllm" / "runtime.json"


def build_install_command(python_path: Path) -> list[str]:
    return [
        "uv",
        "pip",
        "install",
        "--python",
        str(python_path),
        f"vllm=={VLLM_VERSION}",
        "--torch-backend=auto",
    ]


def _run(
    command: list[str], *, cwd: Path = REPO_ROOT, capture: bool = False
) -> subprocess.CompletedProcess[str]:
    print(f"+ {shlex.join(command)}", flush=True)
    try:
        return subprocess.run(
            command,
            cwd=cwd,
            check=True,
            text=True,
            capture_output=capture,
        )
    except subprocess.CalledProcessError as error:
        if error.stdout:
            print(error.stdout, file=sys.stderr, end="")
        if error.stderr:
            print(error.stderr, file=sys.stderr, end="")
        print(
            f"FATAL: command failed with exit status {error.returncode}: "
            f"{shlex.join(command)}",
            file=sys.stderr,
        )
        raise


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_from_python(python: Path, source: str) -> dict[str, Any]:
    result = _run([str(python), "-c", source], capture=True)
    return json.loads(result.stdout)


def _environment_packages(python: Path) -> list[dict[str, str]]:
    source = """
import importlib.metadata as metadata
import json
packages = sorted(
    ({"name": d.metadata["Name"], "version": d.version} for d in metadata.distributions()),
    key=lambda item: (item["name"].lower(), item["version"]),
)
print(json.dumps(packages, sort_keys=True))
"""
    value = _json_from_python(python, source)
    if not isinstance(value, list):
        raise RuntimeError("existing .venv package snapshot is not a list")
    return value


def _llama_cpp_commit() -> str:
    return _run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT / "reference" / "llama.cpp",
        capture=True,
    ).stdout.strip()


def _baseline() -> dict[str, Any]:
    project_python = REPO_ROOT / ".venv" / "bin" / "python"
    if not project_python.is_file():
        raise RuntimeError(f"required existing environment is missing: {project_python}")
    return {
        "pyproject_sha256": _sha256(REPO_ROOT / "pyproject.toml"),
        "uv_lock_sha256": _sha256(REPO_ROOT / "uv.lock"),
        "llama_cpp_commit": _llama_cpp_commit(),
        "project_packages": _environment_packages(project_python),
    }


def _host_gpu() -> dict[str, str]:
    result = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version",
            "--format=csv,noheader,nounits",
        ],
        capture=True,
    )
    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        raise RuntimeError(f"exactly one GPU is required, found {len(rows)}")
    parts = [part.strip() for part in rows[0].rsplit(",", 1)]
    if len(parts) != 2:
        raise RuntimeError(f"unexpected nvidia-smi output: {rows[0]!r}")
    device_name, driver_version = parts
    if device_name != REQUIRED_GPU:
        raise RuntimeError(f"required GPU is {REQUIRED_GPU}, got {device_name}")
    if driver_version != REQUIRED_DRIVER:
        raise RuntimeError(
            f"required NVIDIA driver is {REQUIRED_DRIVER}, got {driver_version}"
        )
    return {"device_name": device_name, "driver_version": driver_version}


def _inside_vllm_environment(path_value: object) -> bool:
    if not isinstance(path_value, str):
        return False
    parts = Path(path_value).parts
    return ".venv-vllm" in parts and ".venv" not in parts


def validate_runtime(info: dict[str, Any]) -> None:
    if info.get("vllm_version") != VLLM_VERSION:
        raise RuntimeError(
            f"vLLM version must be {VLLM_VERSION}, got {info.get('vllm_version')!r}"
        )
    if info.get("cuda_available") is not True:
        raise RuntimeError("CUDA must be available in .venv-vllm")
    if info.get("device_name") != REQUIRED_GPU:
        raise RuntimeError(
            f"required GPU is RTX 6000 Ada Generation, got {info.get('device_name')!r}"
        )
    if info.get("compute_capability") != REQUIRED_CAPABILITY:
        raise RuntimeError(
            "compute capability must be [8, 9], got "
            f"{info.get('compute_capability')!r}"
        )
    for module_name in ("vllm", "torch"):
        key = f"{module_name}_file"
        if not _inside_vllm_environment(info.get(key)):
            raise RuntimeError(
                f"{module_name} must be imported from .venv-vllm, got {info.get(key)!r}"
            )


def _runtime_info() -> dict[str, Any]:
    source = """
import json
import platform
import torch
import vllm
cuda_available = torch.cuda.is_available()
payload = {
    "python_version": platform.python_version(),
    "vllm_version": vllm.__version__,
    "vllm_file": vllm.__file__,
    "torch_version": torch.__version__,
    "torch_cuda_version": torch.version.cuda,
    "torch_file": torch.__file__,
    "cuda_available": cuda_available,
    "device_name": torch.cuda.get_device_name(0) if cuda_available else None,
    "compute_capability": list(torch.cuda.get_device_capability(0)) if cuda_available else None,
}
print(json.dumps(payload, sort_keys=True))
"""
    return _json_from_python(VENV_PYTHON, source)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    before = _baseline()
    if before["llama_cpp_commit"] != LLAMA_CPP_COMMIT:
        raise RuntimeError(
            f"llama.cpp commit changed: expected {LLAMA_CPP_COMMIT}, "
            f"got {before['llama_cpp_commit']}"
        )
    host_gpu = _host_gpu()

    _run(["uv", "venv", "--python", "3.10", "--seed", str(VENV)])
    _run(build_install_command(VENV_PYTHON))

    runtime = _runtime_info()
    validate_runtime(runtime)
    if not str(runtime.get("python_version", "")).startswith("3.10."):
        raise RuntimeError(
            f".venv-vllm must use Python 3.10, got {runtime.get('python_version')!r}"
        )

    after = _baseline()
    if after != before:
        raise RuntimeError(
            "Project01 environment or llama.cpp changed during vLLM installation"
        )

    receipt = {
        "installer": {
            "vllm_requirement": f"vllm=={VLLM_VERSION}",
            "torch_backend": "auto",
            "source_build_fallback": False,
        },
        "host": host_gpu,
        "runtime": runtime,
        "isolation_baseline": before,
    }
    _write_json_atomic(RECEIPT, receipt)
    print(f"PASS: isolated vLLM runtime verified; receipt: {RECEIPT}")


if __name__ == "__main__":
    main()
