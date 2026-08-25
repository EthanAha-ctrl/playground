from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest
import tomli
from packaging.requirements import Requirement

import install_ling_runtime as installer
import ling_contract
from install_ling_runtime import (
    FLA_SHA256,
    FLA_WHEEL,
    REQUIRED,
    VLLM_COMMIT,
    XFORMERS_COMMIT,
    XFORMERS_VERSION,
    active_torch_snapshot,
    apply_verified_patch,
    download_verified,
    install_runtime,
    resolve_commit,
    run,
    validate_xformers_source,
    validate_xformers_snapshot,
)
from ling_contract import (
    Provenance,
    build_host_toolchain_inventory,
    build_installed_distribution_inventory,
    build_runtime_receipt,
    expected_cuda_toolkit_snapshot,
    load_config,
    migrate_runtime_receipt_v1_to_v2,
    validate_runtime_receipt,
)


CONFIG_PATH = Path("configs/ling_router_distillation.json")
SHARED_PYTHON = Path("/mnt/s8t/scratch-up-llm/playground/.venv/bin/python")
_HOST_TOOLCHAIN_CONTRACTS: dict[Path, tuple[object, dict[str, dict[str, str]]]] = {}
_CUDA_TOOLCHAIN_CONTRACTS: dict[
    Path,
    tuple[object, dict[str, str], dict[str, dict[str, str]]],
] = {}


def _git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _patch_fixture(
    tmp_path: Path,
) -> tuple[Path, Path, str, dict[str, str], dict[str, str]]:
    repository = tmp_path / "source"
    repository.mkdir()
    _git(repository, "init", "-q")
    _git(repository, "config", "user.name", "Ling Test")
    _git(repository, "config", "user.email", "ling-test@example.invalid")
    target = repository / "target.txt"
    allowed = repository / "allowed.txt"
    target.write_text("before\n", encoding="utf-8")
    allowed.write_text("clean\n", encoding="utf-8")
    _git(repository, "add", "target.txt", "allowed.txt")
    _git(repository, "commit", "-q", "-m", "fixture")
    head = _git(repository, "rev-parse", "HEAD")
    preimages = {"target.txt": _sha256(target)}

    target.write_text("after\n", encoding="utf-8")
    patch = tmp_path / "change.patch"
    patch.write_text(_git(repository, "diff", "--", "target.txt") + "\n")
    _git(repository, "restore", "target.txt")

    allowed.write_text("approved local change\n", encoding="utf-8")
    allowed_dirty = {"allowed.txt": _sha256(allowed)}
    return repository, patch, head, preimages, allowed_dirty


def _two_target_patch_fixture(
    tmp_path: Path,
) -> tuple[Path, Path, str, dict[str, str], dict[str, str]]:
    repository = tmp_path / "source"
    repository.mkdir()
    _git(repository, "init", "-q")
    _git(repository, "config", "user.name", "Ling Test")
    _git(repository, "config", "user.email", "ling-test@example.invalid")
    targets = {
        "first.txt": ("first before\n", "first after\n"),
        "second.txt": ("second before\n", "second after\n"),
    }
    allowed = repository / "allowed.txt"
    for relative, (before, _) in targets.items():
        (repository / relative).write_text(before, encoding="utf-8")
    allowed.write_text("clean\n", encoding="utf-8")
    _git(repository, "add", *targets, "allowed.txt")
    _git(repository, "commit", "-q", "-m", "fixture")
    head = _git(repository, "rev-parse", "HEAD")
    preimages = {
        relative: _sha256(repository / relative) for relative in targets
    }

    for relative, (_, after) in targets.items():
        (repository / relative).write_text(after, encoding="utf-8")
    patch = tmp_path / "change.patch"
    patch.write_text(
        _git(repository, "diff", "--", *targets) + "\n",
        encoding="utf-8",
    )
    _git(repository, "restore", *targets)

    allowed.write_text("approved local change\n", encoding="utf-8")
    allowed_dirty = {"allowed.txt": _sha256(allowed)}
    return repository, patch, head, preimages, allowed_dirty


def _patch_upgrade_fixture(
    tmp_path: Path,
) -> tuple[Path, Path, Path, str, dict[str, str], dict[str, str]]:
    repository, predecessor, head, preimages, allowed_dirty = _patch_fixture(
        tmp_path
    )
    target = repository / "target.txt"
    _git(repository, "apply", str(predecessor))
    target.write_text("replacement\n", encoding="utf-8")
    replacement = tmp_path / "replacement.patch"
    replacement.write_text(
        _git(repository, "diff", head, "--", "target.txt") + "\n",
        encoding="utf-8",
    )
    target.write_text("after\n", encoding="utf-8")
    return (
        repository,
        predecessor,
        replacement,
        head,
        preimages,
        allowed_dirty,
    )


def _patch_target_expansion_fixture(
    tmp_path: Path,
) -> tuple[Path, Path, Path, str, dict[str, str], dict[str, str]]:
    repository = tmp_path / "expanded-source"
    repository.mkdir()
    _git(repository, "init", "-q")
    _git(repository, "config", "user.name", "Ling Test")
    _git(repository, "config", "user.email", "ling-test@example.invalid")
    first = repository / "first.txt"
    second = repository / "second.txt"
    allowed = repository / "allowed.txt"
    first.write_text("first base\n", encoding="utf-8")
    second.write_text("second base\n", encoding="utf-8")
    allowed.write_text("clean\n", encoding="utf-8")
    _git(repository, "add", "first.txt", "second.txt", "allowed.txt")
    _git(repository, "commit", "-q", "-m", "fixture")
    head = _git(repository, "rev-parse", "HEAD")
    preimages = {
        "first.txt": _sha256(first),
        "second.txt": _sha256(second),
    }

    first.write_text("first predecessor\n", encoding="utf-8")
    predecessor = tmp_path / "expanded-predecessor.patch"
    predecessor.write_text(
        _git(repository, "diff", "--", "first.txt") + "\n",
        encoding="utf-8",
    )
    first.write_text("first current\n", encoding="utf-8")
    second.write_text("second current\n", encoding="utf-8")
    replacement = tmp_path / "expanded-current.patch"
    replacement.write_text(
        _git(repository, "diff", head, "--", "first.txt", "second.txt") + "\n",
        encoding="utf-8",
    )
    first.write_text("first predecessor\n", encoding="utf-8")
    second.write_text("second base\n", encoding="utf-8")
    allowed.write_text("approved local change\n", encoding="utf-8")
    return (
        repository,
        predecessor,
        replacement,
        head,
        preimages,
        {"allowed.txt": _sha256(allowed)},
    )


def _xformers_source_fixture(tmp_path: Path):
    child_repositories: dict[str, Path] = {}
    for name in ("composable_kernel_tiled", "cutlass"):
        child = tmp_path / f"{name}-source"
        child.mkdir()
        _git(child, "init", "-q")
        _git(child, "config", "user.name", "Ling Test")
        _git(child, "config", "user.email", "ling-test@example.invalid")
        (child / "source.txt").write_text(f"{name}\n", encoding="utf-8")
        _git(child, "add", "source.txt")
        _git(child, "commit", "-q", "-m", "fixture")
        child_repositories[name] = child

    repository = tmp_path / "xformers"
    repository.mkdir()
    _git(repository, "init", "-q")
    _git(repository, "config", "user.name", "Ling Test")
    _git(repository, "config", "user.email", "ling-test@example.invalid")
    (repository / "README.md").write_text("fixture\n", encoding="utf-8")
    _git(repository, "add", "README.md")
    _git(repository, "commit", "-q", "-m", "initial")
    for name, child in child_repositories.items():
        path = f"third_party/{name}"
        subprocess.run(
            [
                "git",
                "-c",
                "protocol.file.allow=always",
                "submodule",
                "add",
                "-q",
                str(child),
                path,
            ],
            cwd=repository,
            check=True,
        )
    _git(repository, "commit", "-q", "-am", "add pinned submodules")
    head = _git(repository, "rev-parse", "HEAD")
    _git(repository, "tag", "v0.0.35", head)
    source_bytes = subprocess.run(
        ["git", "archive", "--format=tar", head],
        cwd=repository,
        check=True,
        capture_output=True,
    ).stdout
    submodules = {
        f"third_party/{name}": _git(child, "rev-parse", "HEAD")
        for name, child in child_repositories.items()
    }
    cfg = load_config(CONFIG_PATH)
    cfg = replace(
        cfg,
        runtime=replace(
            cfg.runtime,
            xformers_commit=head,
            xformers_source_sha256=hashlib.sha256(source_bytes).hexdigest(),
            xformers_submodules=submodules,
        ),
    )
    return repository, cfg


def _compatible_xformers_snapshot() -> dict[str, object]:
    return {
        "xformers_version": "0.0.35",
        "runtime_torch": "2.13.0+cu130",
        "runtime_cuda": "13.0",
        "runtime_python": "3.10.16",
        "build_torch": "2.13.0+cu130",
        "build_cuda": 1303,
        "build_python": "3.10.16",
        "extension_loaded": True,
    }


def _runtime_snapshot() -> dict[str, object]:
    return {
        "python": "3.10.16",
        "torch": "2.13.0+cu130",
        "torch_cuda": "13.0",
        "cuda_available": True,
        "packages": {
            "transformers": "5.15.0",
            "triton": "3.7.1",
            "fla-core": "0.5.1",
            "xformers": "0.0.35",
            "safetensors": "0.8.0",
            "pyarrow": "24.0.0",
            "tensorboard": "2.20.0",
            "setuptools": "80.9.0",
            "pytest": "8.4.2",
            "flashinfer-python": "0.6.16.post4",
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
        },
    }


def _static_attention_provider_fixture(cfg: object) -> dict[str, object]:
    runtime = cfg.runtime  # type: ignore[attr-defined]
    provider = {
        "kda": {
            "backend": "fixture-fla-triton-opaque",
            "compute_capability": [8, 9],
            "chunk_size": 64,
            "provider": {
                "distribution": {
                    "name": "fla-core",
                    "version": "0.5.1",
                    "root_relative_path": "lib/python3.10/site-packages",
                    "device": 2049,
                    "inode": 1001,
                    "owner_uid": os.getuid(),
                    "directory": True,
                },
                "callables": {"fixture": {"signature": "(q, k, v)"}},
                "source_files": {
                    "fla/fixture.py": {
                        "sha256": "1" * 64,
                        "device": 2049,
                        "inode": 1002,
                        "owner_uid": os.getuid(),
                        "nlink": 1,
                        "regular": True,
                    }
                },
            },
        },
        "mla": {
            "backend": "fixture-torch-aten-efficient-attention",
            "distribution": {
                "name": "torch",
                "version": "2.13.0+cu130",
                "root_relative_path": "lib/python3.10/site-packages",
                "device": 2049,
                "inode": 2001,
                "owner_uid": os.getuid(),
                "directory": True,
            },
            "cuda_dispatch": {
                "aten::_efficient_attention_forward": True,
                "aten::_efficient_attention_backward": True,
            },
            "patched_meta_source": {
                "relative_path": runtime.torch_attention_meta_relative_path,
                "sha256": runtime.torch_attention_meta_postimage_sha256,
                "device": 2049,
                "inode": 2002,
                "owner_uid": os.getuid(),
                "nlink": 1,
                "regular": True,
            },
        },
    }
    for evidence in provider.values():
        evidence["configured_identity_sha256"] = (
            ling_contract._configured_static_attention_provider_digest(evidence)
        )
    return provider


def _static_attention_probe_fixture(cfg: object) -> dict[str, object]:
    tokens = 8192
    oracle_body = {
        "schema_version": 2,
        "tensor_digest_algorithm": "sha256-canonical-tensor-v3",
        "seed": 20260823,
        "cu_seqlens": [0, 0, 2048, 6144, tokens, tokens],
        "inputs": {
            "kda": [f"{index + 1:x}" * 64 for index in range(7)],
            "mla": [f"{index + 8:x}" * 64 for index in range(3)],
        },
        "executions": {
            "kda": {
                "output_digest_mode": "raw-bytes-v1",
                "output_sha256": "b" * 64,
                "gradient_digest_modes": ["raw-bytes-v1"] * 7,
                "gradient_sha256": [
                    f"{index + 1:x}" * 64 for index in range(7)
                ],
            },
            "mla": {
                "output_digest_mode": "raw-bytes-v1",
                "output_sha256": "c" * 64,
                "gradient_digest_modes": ["ordered-quantized-elements-v1"] * 3,
                "gradient_sha256": [
                    f"{index + 8:x}" * 64 for index in range(3)
                ],
            },
        },
    }
    oracle = {
        **oracle_body,
        "canonical_sha256": _canonical_digest(oracle_body),
    }
    return {
        "schema_version": 1,
        "device": {
            "type": "cuda",
            "uuid": "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9",
            "compute_capability": [8, 9],
        },
        "provider": _static_attention_provider_fixture(cfg),
        "executions": {
            "kda": {
                "output_shape": [1, tokens, 2, 32],
                "output_dtype": "torch.bfloat16",
                "gradient_shapes": [
                    [1, tokens, 2, 32],
                    [1, tokens, 2, 32],
                    [1, tokens, 2, 32],
                    [1, tokens, 2, 32],
                    [1, tokens, 2],
                    [2],
                    [64],
                ],
                "gradient_dtypes": [
                    "torch.bfloat16",
                    "torch.bfloat16",
                    "torch.bfloat16",
                    "torch.bfloat16",
                    "torch.bfloat16",
                    "torch.float32",
                    "torch.float32",
                ],
                "all_finite": True,
                **oracle["executions"]["kda"],
            },
            "mla": {
                "output_shape": [1, tokens, 2, 32],
                "output_dtype": "torch.bfloat16",
                "gradient_shapes": [
                    [1, tokens, 2, 64],
                    [1, tokens, 2, 64],
                    [1, tokens, 2, 32],
                ],
                "gradient_dtypes": [
                    "torch.bfloat16",
                    "torch.bfloat16",
                    "torch.bfloat16",
                ],
                "all_finite": True,
                **oracle["executions"]["mla"],
            },
        },
        "oracle": oracle,
    }


def _config_with_static_attention_provider_fixture(cfg: object):
    provider = _static_attention_provider_fixture(cfg)
    oracle = _static_attention_probe_fixture(cfg)["oracle"]
    return replace(
        cfg,
        runtime=replace(
            cfg.runtime,  # type: ignore[attr-defined]
            static_attention_backend={
                "kda_provider_sha256": provider["kda"][
                    "configured_identity_sha256"
                ],
                "mla_provider_sha256": provider["mla"][
                    "configured_identity_sha256"
                ],
                "compute_capability": [8, 9],
                "kda_chunk_size": 64,
                "max_seqlen": 8192,
                "numeric_oracle_sha256": oracle["canonical_sha256"],
            },
        ),
    )


def _runtime_receipt_fixture(tmp_path: Path):
    repository, patch, head, preimages, allowed_dirty = _patch_fixture(tmp_path)
    cfg = load_config(CONFIG_PATH)
    receipt_path = tmp_path / "ling-runtime.json"
    cfg = replace(
        cfg,
        runtime=replace(
            cfg.runtime,
            vllm_source=repository,
            vllm_commit=head,
            runtime_receipt=receipt_path,
            vllm_patch=patch,
            vllm_patch_preimages=preimages,
            allowed_dirty_files=allowed_dirty,
        ),
    )
    cfg = _config_with_static_attention_provider_fixture(cfg)
    provenance_payload = {"fixture": "teacher-and-config"}
    provenance = Provenance(
        payload=provenance_payload,
        digest=_canonical_digest(provenance_payload),
    )
    installed_roots: dict[str, dict[str, Path]] = {}
    distributions = (("xformers", "xformers"), ("fla-core", "fla"))
    for distribution, root_name in distributions:
        root = tmp_path / "installed" / root_name
        root.mkdir(parents=True)
        (root / "__init__.py").write_text(
            f"# {distribution} fixture\n", encoding="utf-8"
        )
        (root / "extension.so").write_bytes(f"{distribution}:so".encode("ascii"))
        installed_roots[distribution] = {root_name: root}
    installed_inventories = {
        distribution: build_installed_distribution_inventory(
            distribution,
            roots=roots,
        )
        for distribution, roots in installed_roots.items()
    }
    patch_receipt = apply_verified_patch(
        repository,
        patch,
        expected_head=head,
        preimage_hashes=preimages,
        allowed_dirty_files=allowed_dirty,
    )
    xformers_snapshot = _compatible_xformers_snapshot()
    host_compiler_snapshot = _compatible_host_compiler_snapshot(cfg)
    cuda_toolkit_snapshot = expected_cuda_toolkit_snapshot(cfg)
    receipt = build_runtime_receipt(
        cfg,
        provenance,
        fla_core={
            "wheel": cfg.runtime.fla_core_wheel,
            "sha256": cfg.runtime.fla_core_sha256,
            "installed_files": installed_inventories["fla-core"],
        },
        xformers={
            "commit": cfg.runtime.xformers_commit,
            "source_sha256": cfg.runtime.xformers_source_sha256,
            "submodules": dict(cfg.runtime.xformers_submodules),
            "installed_files": installed_inventories["xformers"],
        },
        xformers_abi=xformers_snapshot,
        host_compiler=host_compiler_snapshot,
        cuda_toolkit=cuda_toolkit_snapshot,
        vllm_patch=patch_receipt,
        torch_attention_meta_patch={
            "relative_path": cfg.runtime.torch_attention_meta_relative_path,
            "patch_sha256": cfg.runtime.torch_attention_meta_patch_sha256,
            "preimage_sha256": (
                cfg.runtime.torch_attention_meta_preimage_sha256
            ),
            "postimage_sha256": (
                cfg.runtime.torch_attention_meta_postimage_sha256
            ),
        },
        static_kda_source_digest=cfg.runtime.static_kda_source_digest,
        patched_file_hashes={
            cfg.runtime.torch_attention_meta_relative_path: (
                cfg.runtime.torch_attention_meta_postimage_sha256
            )
        },
        static_attention_backend=cfg.runtime.static_attention_backend,
        static_attention_probe=_static_attention_probe_fixture(cfg),
        runtime=_runtime_snapshot(),
    )
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    return (
        cfg,
        provenance,
        xformers_snapshot,
        receipt_path,
        repository,
        patch,
        installed_roots,
    )


def _current_installed_inventories(
    roots: dict[str, dict[str, Path]],
):
    return {
        distribution: build_installed_distribution_inventory(
            distribution,
            roots=distribution_roots,
        )
        for distribution, distribution_roots in roots.items()
    }


def test_runtime_pins_are_exact() -> None:
    cfg = load_config(CONFIG_PATH)

    assert FLA_WHEEL == "fla_core-0.5.1-py3-none-any.whl"
    assert (
        FLA_SHA256
        == "02150d34aa1e37f6b8ed9b2feec5d29af93680573e5077ed981238179c11fb06"
    )
    assert cfg.runtime.fla_core_wheel == FLA_WHEEL
    assert cfg.runtime.fla_core_sha256 == FLA_SHA256
    assert cfg.runtime.fla_core_url == (
        "https://files.pythonhosted.org/packages/ce/78/"
        "a55ee7a62515dcb9220770dd99dfe59ac6599da8af84ad1d20f9f407df4d/"
        "fla_core-0.5.1-py3-none-any.whl"
    )


def test_static_attention_runtime_contract_pins_patch_source_and_backend() -> None:
    cfg = load_config(CONFIG_PATH)
    patch = Path(cfg.runtime.torch_attention_meta_patch)
    source = Path(cfg.runtime.static_kda_source)

    assert cfg.runtime.torch_attention_meta_relative_path == (
        "torch/_meta_registrations.py"
    )
    assert cfg.runtime.torch_attention_meta_preimage_sha256 == (
        "382cfd231f3d8ca0de04aae57e9a523e23eb7d8055c9485f4effb046eb7807d0"
    )
    assert cfg.runtime.torch_attention_meta_postimage_sha256 == (
        "1eeb2396f3ef545711c5518ec251ad7c9be267d642872e11fcbc01abef598afd"
    )
    assert _sha256(patch) == cfg.runtime.torch_attention_meta_patch_sha256
    assert _sha256(source) == cfg.runtime.static_kda_source_digest
    assert dict(cfg.runtime.static_attention_backend) == {
        "kda_provider_sha256": (
            "5b6aef8b3d3c50b37e86aa8337e4e0329ca33328847b0e68ff2fb7a00c71f6e4"
        ),
        "mla_provider_sha256": (
            "1dc2ebd5b71fdc5150ab5ce4343d6f7e1b703826f753a12c6919dbef8de7243f"
        ),
        "compute_capability": [8, 9],
        "kda_chunk_size": 64,
        "max_seqlen": 8192,
        "numeric_oracle_sha256": (
            "957c558533ec45397d74c4c88549decaac94fb176815bc42856d1e305d1c1c97"
        ),
    }


def test_runtime_receipt_binds_static_attention_patch_and_backend(
    tmp_path: Path,
) -> None:
    cfg, _, _, receipt_path, _, _, _ = _runtime_receipt_fixture(tmp_path)
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))["payload"]

    assert payload["torch_attention_meta_patch"]["postimage_sha256"] == (
        "1eeb2396f3ef545711c5518ec251ad7c9be267d642872e11fcbc01abef598afd"
    )
    assert payload["patched_file_hashes"] == {
        "torch/_meta_registrations.py": (
            "1eeb2396f3ef545711c5518ec251ad7c9be267d642872e11fcbc01abef598afd"
        )
    }
    assert payload["static_kda_source_digest"] == (
        "6fda53edd4b30da50ec3d5406b7eb9f37274f58432f188a56bc2dc908594621f"
    )
    assert payload["static_attention_backend"] == dict(
        cfg.runtime.static_attention_backend
    )
    assert payload["static_attention_probe"]["provider"] == (
        _static_attention_provider_fixture(cfg)
    )
    assert REQUIRED == {
        "torch": "2.13.0+cu130",
        "transformers": "5.15.0",
        "triton": "3.7.1",
        "fla-core": "0.5.1",
        "xformers": "0.0.35",
        "safetensors": "0.8.0",
        "setuptools": "80.9.0",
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
    assert XFORMERS_VERSION == "0.0.35"
    assert XFORMERS_COMMIT == "03b91d7d9ff295ae68a320e2e733dd6c2ef8f342"
    assert VLLM_COMMIT == "ba1cdcfcf05f581d1f58cc911644fed62317c8c6"


def test_static_attention_runtime_probe_requires_fresh_real_forward_backward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _config_with_static_attention_provider_fixture(load_config(CONFIG_PATH))
    expected = _static_attention_probe_fixture(cfg)
    observed: dict[str, object] = {}

    def fake_run(
        command: object,
        *,
        cwd: Path,
        capture: bool = False,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        rendered = tuple(str(part) for part in command)  # type: ignore[union-attr]
        observed["command"] = rendered
        observed["source"] = rendered[-1]
        observed["cwd"] = cwd
        observed["capture"] = capture
        observed["env"] = env
        return subprocess.CompletedProcess(
            rendered,
            0,
            stdout=json.dumps(expected),
            stderr="",
        )

    monkeypatch.setattr(installer, "run", fake_run)
    monkeypatch.setenv("PYTHONPATH", "/untrusted/python-path")
    monkeypatch.setenv("PYTHONHOME", "/untrusted/python-home")
    monkeypatch.setenv("PYTHONSTARTUP", "/untrusted/python-startup.py")

    assert installer._static_attention_runtime_probe(
        Path("/fixture/python"), cfg
    ) == expected
    assert observed["command"][:4] == (
        "/fixture/python",
        "-I",
        "-S",
        "-c",
    )
    source = str(observed["source"])
    for required_source in (
        "from pathlib import Path",
        'load_config(Path("configs/ling_router_distillation.json"))',
        "tokens = 8192",
        "torch.autograd.grad",
        "static_kda",
        "_static_cutlass_attention",
        "resolve_static_kda_backend",
        "current_static_cutlass_backend",
        "nvmlDeviceGetUUID",
        "def tensor_digest",
        '"sha256-canonical-tensor-v3"',
        '"ordered-quantized-elements-v1"',
        'quantum="0.00001"',
        '"canonical_sha256"',
    ):
        assert required_source in source
    assert observed["cwd"] == installer.REPO_ROOT
    assert observed["capture"] is True
    environment = observed["env"]
    assert isinstance(environment, dict)
    assert not any(name.startswith("PYTHON") for name in environment)
    assert environment["FLA_DISABLE_BACKEND_DISPATCH"] == "1"
    assert environment["FLA_DISABLE_TENSOR_CACHE"] == "1"
    assert environment["FLA_FLASH_KDA"] == "0"
    assert environment["FLA_TILELANG"] == "0"
    assert environment["FLA_FLASH_KDA_TRAIN"] == "0"


def test_isolated_python_probe_ignores_pythonpath_sitecustomize(
    tmp_path: Path,
) -> None:
    injection = tmp_path / "python-injection"
    injection.mkdir()
    marker = tmp_path / "sitecustomize-ran"
    (injection / "sitecustomize.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('ran', encoding='utf-8')\n"
        "os.environ['LING_SITECUSTOMIZE_INJECTED'] = '1'\n",
        encoding="utf-8",
    )
    source = f"""
import json
import os
import sys
from pathlib import Path
print(json.dumps({{
    "marker": Path({str(marker)!r}).exists(),
    "sitecustomize": "sitecustomize" in sys.modules,
    "injected": os.environ.get("LING_SITECUSTOMIZE_INJECTED"),
    "pythonpath": os.environ.get("PYTHONPATH"),
    "pythonhome": os.environ.get("PYTHONHOME"),
    "pythonstartup": os.environ.get("PYTHONSTARTUP"),
}}))
"""
    result = installer._run_isolated_python(
        SHARED_PYTHON,
        source,
        environment={
            **os.environ,
            "PYTHONPATH": str(injection),
            "PYTHONHOME": str(tmp_path / "python-home"),
            "PYTHONSTARTUP": str(tmp_path / "startup.py"),
        },
    )

    assert json.loads(result.stdout) == {
        "marker": False,
        "sitecustomize": False,
        "injected": None,
        "pythonpath": None,
        "pythonhome": None,
        "pythonstartup": None,
    }
    assert not marker.exists()


def test_static_attention_runtime_probe_rejects_provider_evidence_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _config_with_static_attention_provider_fixture(load_config(CONFIG_PATH))
    drifted = _static_attention_probe_fixture(cfg)
    drifted["provider"]["kda"]["provider"]["source_files"][  # type: ignore[index]
        "fla/fixture.py"
    ]["sha256"] = "0" * 64
    monkeypatch.setattr(
        installer,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args,
            0,
            stdout=json.dumps(drifted),
            stderr="",
        ),
    )

    with pytest.raises(RuntimeError, match="provider identity digest"):
        installer._static_attention_runtime_probe(Path("/fixture/python"), cfg)


def test_static_attention_probe_rejects_finite_wrong_numeric_provider() -> None:
    cfg = _config_with_static_attention_provider_fixture(load_config(CONFIG_PATH))
    probe = _static_attention_probe_fixture(cfg)
    wrong_digest = "f" * 64
    probe["executions"]["kda"]["output_sha256"] = wrong_digest
    oracle = probe["oracle"]
    oracle["executions"]["kda"]["output_sha256"] = wrong_digest
    oracle_body = {
        name: value
        for name, value in oracle.items()
        if name != "canonical_sha256"
    }
    oracle["canonical_sha256"] = _canonical_digest(oracle_body)

    with pytest.raises(RuntimeError, match="numeric oracle digest"):
        ling_contract.validate_static_attention_probe(probe, cfg)


def test_static_attention_probe_accepts_hardware_compatible_digest_modes() -> None:
    cfg = _config_with_static_attention_provider_fixture(load_config(CONFIG_PATH))

    ling_contract.validate_static_attention_probe(
        _static_attention_probe_fixture(cfg),
        cfg,
    )


def test_ordered_tolerance_digest_separates_legacy_moment_collision() -> None:
    first = [9.5, 11.0, 9.5, 0.0, 100.0]
    second = [10.5, 9.0, 10.5, 0.0, 100.0]

    def legacy_moments(values: list[float]) -> list[float]:
        moments = [
            sum(values),
            sum(abs(value) for value in values),
            sum(value * value for value in values),
            min(values),
            max(values),
        ]
        for modulus in (3, 5, 7, 11, 13, 17, 19, 23):
            moments.append(
                sum(
                    value * ((index % modulus) - modulus // 2)
                    for index, value in enumerate(values)
                )
            )
        return moments

    assert legacy_moments(first) == legacy_moments(second)
    assert installer._ordered_tolerance_tensor_digest(
        first,
        dtype="torch.float64",
        shape=(5,),
        quantum="0.00001",
    ) != installer._ordered_tolerance_tensor_digest(
        second,
        dtype="torch.float64",
        shape=(5,),
        quantum="0.00001",
    )


@pytest.mark.parametrize(
    ("first", "second"),
    (
        ([0.125], [0.12502]),
        ([0.125, -0.25, 0.5], [0.5, -0.25, 0.125]),
    ),
    ids=("single-element-beyond-quantum", "ordered-permutation"),
)
def test_ordered_tolerance_digest_rejects_elementwise_drift(
    first: list[float],
    second: list[float],
) -> None:
    assert installer._ordered_tolerance_tensor_digest(
        first,
        dtype="torch.float64",
        shape=(len(first),),
        quantum="0.00001",
    ) != installer._ordered_tolerance_tensor_digest(
        second,
        dtype="torch.float64",
        shape=(len(second),),
        quantum="0.00001",
    )


def _fake_tensorboard_entrypoint(
    tmp_path: Path,
    version: str,
    *,
    exit_code: int = 0,
) -> Path:
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to("/bin/sh")
    entrypoint = python.parent / "tensorboard"
    entrypoint.write_text(
        f"#!{python}\n"
        "if [ \"$1\" != \"--version\" ]; then\n"
        "  exit 64\n"
        "fi\n"
        f"printf '%s\\n' '{version}'\n"
        f"exit {exit_code}\n",
        encoding="utf-8",
    )
    entrypoint.chmod(0o755)
    return python


def test_tensorboard_cli_smoke_accepts_the_exact_pinned_version(
    tmp_path: Path,
) -> None:
    python = _fake_tensorboard_entrypoint(tmp_path, "2.20.0")

    installer.tensorboard_cli_smoke(python, "2.20.0")


def test_tensorboard_cli_smoke_rejects_version_drift(tmp_path: Path) -> None:
    python = _fake_tensorboard_entrypoint(tmp_path, "2.21.0")

    with pytest.raises(RuntimeError, match="TensorBoard CLI version drift"):
        installer.tensorboard_cli_smoke(python, "2.20.0")


def test_tensorboard_cli_smoke_propagates_console_entrypoint_failure(
    tmp_path: Path,
) -> None:
    python = _fake_tensorboard_entrypoint(
        tmp_path,
        "ModuleNotFoundError: No module named 'pkg_resources'",
        exit_code=1,
    )

    with pytest.raises(subprocess.CalledProcessError):
        installer.tensorboard_cli_smoke(python, "2.20.0")


def test_tensorboard_cli_smoke_requires_target_venv_entrypoint(
    tmp_path: Path,
) -> None:
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to("/bin/sh")

    with pytest.raises(RuntimeError, match="entry point"):
        installer.tensorboard_cli_smoke(python, "2.20.0")


def _real_tensorboard_entrypoint_fixture(tmp_path: Path) -> Path:
    python = tmp_path / "real-tensorboard-venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(
        "#!/bin/sh\n"
        f"exec {SHARED_PYTHON} \"$@\"\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    entrypoint = python.parent / "tensorboard"
    entrypoint.write_text(
        f"#!{python}\n"
        "import sys\n"
        "from tensorboard.main import run_main\n"
        "sys.exit(run_main())\n",
        encoding="utf-8",
    )
    entrypoint.chmod(0o755)
    return python


def test_real_tensorboard_220_entrypoint_passes_with_setuptools_809(
    tmp_path: Path,
) -> None:
    python = _real_tensorboard_entrypoint_fixture(tmp_path)

    installer.tensorboard_cli_smoke(python, "2.20.0")


def test_real_tensorboard_220_entrypoint_fails_when_pkg_resources_is_absent(
    tmp_path: Path,
) -> None:
    python = _real_tensorboard_entrypoint_fixture(tmp_path)
    injection = tmp_path / "block-pkg-resources"
    injection.mkdir()
    (injection / "sitecustomize.py").write_text(
        "import builtins\n"
        "original_import = builtins.__import__\n"
        "def blocked_import(name, *args, **kwargs):\n"
        "    if name == 'pkg_resources':\n"
        "        raise ModuleNotFoundError(\"No module named 'pkg_resources'\")\n"
        "    return original_import(name, *args, **kwargs)\n"
        "builtins.__import__ = blocked_import\n",
        encoding="utf-8",
    )
    environment = {**os.environ, "PYTHONPATH": str(injection)}

    with pytest.raises(subprocess.CalledProcessError) as error:
        installer.tensorboard_cli_smoke(
            python,
            "2.20.0",
            environment=environment,
        )

    assert "pkg_resources" in error.value.stderr


def test_project_metadata_uses_pins_without_bypassing_custom_installers() -> None:
    payload = tomli.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    dependencies = set(payload["project"]["dependencies"])

    assert {
        "transformers==5.15.0",
        "triton==3.7.1",
        "safetensors==0.8.0",
        "pyarrow==24.0.0",
        "tensorboard==2.20.0",
        "setuptools==80.9.0",
        "pytest==8.4.2",
        "apache-tvm-ffi==0.1.11",
        "protobuf==6.33.6",
        "packaging==25.0",
        "pillow==11.3.0",
        "fsspec==2025.3.0",
    } <= dependencies
    assert not any(
        dependency.split("=", 1)[0].lower()
        in {
            "torch",
            "vllm",
            "xformers",
            "fla-core",
            "tilelang",
            "nvidia-cutlass-dsl",
            "nvidia-cutlass-dsl-libs-base",
            "nvidia-cutlass-dsl-libs-core",
            "nvidia-cutlass-dsl-libs-cu12",
            "nvidia-cutlass-dsl-libs-cu13",
        }
        for dependency in dependencies
    )


def test_uv_lock_semantically_matches_metadata_and_has_no_custom_runtime_path() -> None:
    project = tomli.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    lock = tomli.loads(Path("uv.lock").read_text(encoding="utf-8"))
    declared = {
        Requirement(requirement).name.lower(): str(Requirement(requirement).specifier)
        for requirement in project["project"]["dependencies"]
    }
    root = next(
        package
        for package in lock["package"]
        if package["name"] == project["project"]["name"]
    )
    locked_direct = {dependency["name"] for dependency in root["dependencies"]}
    locked_metadata = {
        dependency["name"]: dependency.get("specifier", "")
        for dependency in root["metadata"]["requires-dist"]
    }

    assert locked_direct == set(declared)
    assert locked_metadata == declared
    assert not locked_direct & {
        "torch",
        "vllm",
        "xformers",
        "fla-core",
        "tilelang",
        "nvidia-cutlass-dsl",
        "nvidia-cutlass-dsl-libs-base",
        "nvidia-cutlass-dsl-libs-core",
        "nvidia-cutlass-dsl-libs-cu12",
        "nvidia-cutlass-dsl-libs-cu13",
    }

    package_versions: dict[str, set[str]] = {}
    for package in lock["package"]:
        if "version" in package:
            package_versions.setdefault(package["name"], set()).add(package["version"])
    assert package_versions["transformers"] == {"5.15.0"}
    assert package_versions["triton"] == {"3.7.1"}
    assert package_versions["safetensors"] == {"0.8.0"}
    assert package_versions["pyarrow"] == {"24.0.0"}
    assert package_versions["tensorboard"] == {"2.20.0"}
    assert package_versions["setuptools"] == {"80.9.0"}
    assert package_versions["pytest"] == {"8.4.2"}
    assert package_versions["apache-tvm-ffi"] == {"0.1.11"}
    assert package_versions["protobuf"] == {"6.33.6"}
    assert package_versions["packaging"] == {"25.0"}
    assert package_versions["pillow"] == {"11.3.0"}
    assert package_versions["fsspec"] == {"2025.3.0"}
    assert not (
        {
            "torch",
            "vllm",
            "xformers",
            "fla-core",
            "tilelang",
            "nvidia-cutlass-dsl",
            "nvidia-cutlass-dsl-libs-base",
            "nvidia-cutlass-dsl-libs-core",
            "nvidia-cutlass-dsl-libs-cu12",
            "nvidia-cutlass-dsl-libs-cu13",
        }
        & package_versions.keys()
    )


def test_download_verifies_hash_before_publication(tmp_path: Path) -> None:
    source = tmp_path / "source.whl"
    source.write_bytes(b"verified wheel bytes")
    destination = tmp_path / "downloads" / FLA_WHEEL
    digest = hashlib.sha256(b"verified wheel bytes").hexdigest()

    receipt = download_verified(source.as_uri(), destination, digest)

    assert destination.read_bytes() == b"verified wheel bytes"
    assert receipt == {"path": str(destination), "sha256": digest}


def test_download_hash_mismatch_is_fatal_and_publishes_nothing(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.whl"
    source.write_bytes(b"corrupt wheel bytes")
    destination = tmp_path / FLA_WHEEL

    with pytest.raises(RuntimeError, match="wheel SHA256"):
        download_verified(source.as_uri(), destination, "0" * 64)

    assert not destination.exists()
    assert list(tmp_path.glob(f".{FLA_WHEEL}.*.tmp")) == []


def test_patch_installer_checks_then_applies_and_records_hashes(
    tmp_path: Path,
) -> None:
    repository, patch, head, preimages, allowed_dirty = _patch_fixture(tmp_path)

    receipt = apply_verified_patch(
        repository,
        patch,
        expected_head=head,
        preimage_hashes=preimages,
        allowed_dirty_files=allowed_dirty,
    )

    assert (repository / "target.txt").read_text(encoding="utf-8") == "after\n"
    assert receipt["repository_head"] == head
    assert receipt["patch_sha256"] == _sha256(patch)
    assert receipt["preimage_sha256"] == preimages
    assert receipt["postimage_sha256"] == {
        "target.txt": _sha256(repository / "target.txt")
    }
    assert receipt["allowed_dirty_sha256"] == allowed_dirty


def test_runtime_file_patch_is_atomic_and_accepts_only_exact_images(
    tmp_path: Path,
) -> None:
    runtime_root = tmp_path / "site-packages"
    target = runtime_root / "torch" / "_meta_registrations.py"
    target.parent.mkdir(parents=True)
    target.write_text("first\nold\nlast\n", encoding="utf-8")
    preimage_sha256 = _sha256(target)
    patch = tmp_path / "torch-meta.patch"
    patch.write_text(
        "--- a/torch/_meta_registrations.py\n"
        "+++ b/torch/_meta_registrations.py\n"
        "@@ -1,3 +1,3 @@\n"
        " first\n"
        "-old\n"
        "+new\n"
        " last\n",
        encoding="utf-8",
    )
    postimage_sha256 = hashlib.sha256(b"first\nnew\nlast\n").hexdigest()

    receipt = installer.apply_verified_runtime_file_patch(
        runtime_root,
        patch,
        relative_path="torch/_meta_registrations.py",
        preimage_sha256=preimage_sha256,
        postimage_sha256=postimage_sha256,
    )

    assert target.read_text(encoding="utf-8") == "first\nnew\nlast\n"
    assert receipt == {
        "relative_path": "torch/_meta_registrations.py",
        "patch_sha256": _sha256(patch),
        "preimage_sha256": preimage_sha256,
        "postimage_sha256": postimage_sha256,
    }
    assert installer.apply_verified_runtime_file_patch(
        runtime_root,
        patch,
        relative_path="torch/_meta_registrations.py",
        preimage_sha256=preimage_sha256,
        postimage_sha256=postimage_sha256,
    ) == receipt

    target.write_text("first\ndrift\nlast\n", encoding="utf-8")
    drift = target.read_bytes()
    with pytest.raises(RuntimeError, match="runtime patch target state drift"):
        installer.apply_verified_runtime_file_patch(
            runtime_root,
            patch,
            relative_path="torch/_meta_registrations.py",
            preimage_sha256=preimage_sha256,
            postimage_sha256=postimage_sha256,
        )
    assert target.read_bytes() == drift


def test_runtime_file_patch_resolves_relative_patch_before_candidate_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_root = tmp_path / "site-packages"
    target = runtime_root / "torch" / "_meta_registrations.py"
    target.parent.mkdir(parents=True)
    target.write_text("old\n", encoding="utf-8")
    patch = tmp_path / "torch-meta.patch"
    patch.write_text(
        "--- a/torch/_meta_registrations.py\n"
        "+++ b/torch/_meta_registrations.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    installer.apply_verified_runtime_file_patch(
        runtime_root,
        Path("torch-meta.patch"),
        relative_path="torch/_meta_registrations.py",
        preimage_sha256=hashlib.sha256(b"old\n").hexdigest(),
        postimage_sha256=hashlib.sha256(b"new\n").hexdigest(),
    )

    assert target.read_bytes() == b"new\n"


def test_current_static_attention_patched_file_rejects_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_root = tmp_path / "site-packages"
    target = runtime_root / "torch" / "_meta_registrations.py"
    target.parent.mkdir(parents=True)
    replacement = tmp_path / "replacement.py"
    replacement.write_text("replacement\n", encoding="utf-8")
    target.symlink_to(replacement)

    class Distribution:
        @staticmethod
        def locate_file(_relative: str) -> Path:
            return runtime_root

    monkeypatch.setattr(
        ling_contract.metadata,
        "distribution",
        lambda name: Distribution() if name == "torch" else None,
    )

    with pytest.raises(RuntimeError, match="patched Torch runtime file.*symlink"):
        ling_contract.current_static_attention_patched_file_hashes(
            load_config(CONFIG_PATH)
        )


def test_static_cutlass_backend_provenance_binds_live_aten_provider() -> None:
    provider = ling_contract.current_static_cutlass_backend(
        load_config(CONFIG_PATH)
    )

    assert provider["distribution"]["name"] == "torch"
    assert provider["distribution"]["version"] == "2.13.0"
    assert provider["distribution"]["root_relative_path"] == (
        "lib/python3.10/site-packages"
    )
    assert provider["distribution"]["owner_uid"] == os.getuid()
    assert provider["distribution"]["device"] > 0
    assert provider["distribution"]["inode"] > 0
    assert provider["distribution"]["directory"] is True
    assert provider["configured_identity_sha256"] == (
        "1dc2ebd5b71fdc5150ab5ce4343d6f7e1b703826f753a12c6919dbef8de7243f"
    )
    assert provider["cuda_dispatch"] == {
        "aten::_efficient_attention_forward": True,
        "aten::_efficient_attention_backward": True,
    }
    assert provider["forward_schema"].startswith(
        "aten::_efficient_attention_forward(Tensor query"
    )
    assert provider["backward_schema"].startswith(
        "aten::_efficient_attention_backward(Tensor grad_out_"
    )
    patched_source = provider["patched_meta_source"]
    assert patched_source["relative_path"] == "torch/_meta_registrations.py"
    assert patched_source["sha256"] == (
        "1eeb2396f3ef545711c5518ec251ad7c9be267d642872e11fcbc01abef598afd"
    )
    assert patched_source["size"] == 300500
    assert patched_source["owner_uid"] == os.getuid()
    assert patched_source["nlink"] == 1
    assert patched_source["regular"] is True
    assert patched_source["device"] > 0
    assert patched_source["inode"] > 0


def test_patch_installer_accepts_exact_postimage_without_reapplying(
    tmp_path: Path,
) -> None:
    repository, patch, head, preimages, allowed_dirty = _patch_fixture(tmp_path)

    first_receipt = apply_verified_patch(
        repository,
        patch,
        expected_head=head,
        preimage_hashes=preimages,
        allowed_dirty_files=allowed_dirty,
    )
    second_receipt = apply_verified_patch(
        repository,
        patch,
        expected_head=head,
        preimage_hashes=preimages,
        allowed_dirty_files=allowed_dirty,
    )

    assert (repository / "target.txt").read_text(encoding="utf-8") == "after\n"
    assert second_receipt == first_receipt


def test_patch_installer_upgrades_exact_versioned_predecessor(
    tmp_path: Path,
) -> None:
    (
        repository,
        predecessor,
        replacement,
        head,
        preimages,
        allowed_dirty,
    ) = _patch_upgrade_fixture(tmp_path)

    receipt = apply_verified_patch(
        repository,
        replacement,
        expected_head=head,
        preimage_hashes=preimages,
        allowed_dirty_files=allowed_dirty,
        predecessor_patch=predecessor,
        predecessor_patch_sha256=_sha256(predecessor),
    )

    assert (repository / "target.txt").read_text(encoding="utf-8") == (
        "replacement\n"
    )
    assert receipt["patch_sha256"] == _sha256(replacement)


def test_patch_installer_upgrades_predecessor_with_strict_target_expansion(
    tmp_path: Path,
) -> None:
    (
        repository,
        predecessor,
        replacement,
        head,
        preimages,
        allowed_dirty,
    ) = _patch_target_expansion_fixture(tmp_path)

    receipt = apply_verified_patch(
        repository,
        replacement,
        expected_head=head,
        preimage_hashes=preimages,
        allowed_dirty_files=allowed_dirty,
        predecessor_patch=predecessor,
        predecessor_patch_sha256=_sha256(predecessor),
    )

    assert (repository / "first.txt").read_text(encoding="utf-8") == (
        "first current\n"
    )
    assert (repository / "second.txt").read_text(encoding="utf-8") == (
        "second current\n"
    )
    assert receipt["postimage_sha256"] == {
        "first.txt": _sha256(repository / "first.txt"),
        "second.txt": _sha256(repository / "second.txt"),
    }


def test_production_patch_upgrade_uses_immediate_versioned_predecessor() -> None:
    current = Path("patches/vllm_bailing_moe_v3_taps.patch")
    expected_predecessor = Path("patches/vllm_bailing_moe_v3_taps_v39.patch")

    predecessor, expected_sha256 = installer._configured_patch_predecessor(current)

    assert predecessor == expected_predecessor
    assert expected_sha256 == (
        "b63ddf87daabc2c73a6011ce781c697f2f1c645bf214571cea2885b409f8c517"
    )
    assert _sha256(predecessor) == expected_sha256
    assert installer.VLLM_PATCH_PREDECESSOR_RUNTIME_RECEIPT_SHA256 == (
        "fee2359fc652a7db346e390056f78df12927d017fd374bf83ec2fb7e38966b5a"
    )
    assert installer.VLLM_PATCH_PREDECESSOR_PROVENANCE_DIGEST == (
        "4ff13080a214abf5292af342e4eed1e3876230932eda0764dc89eabe71981b51"
    )
def test_production_patch_receipts_scheduler_and_engine_arg_preimages() -> None:
    config = load_config(CONFIG_PATH)

    assert config.runtime.vllm_patch_preimages[
        "vllm/config/scheduler.py"
    ] == "3cf5d41a5d662ab0eada6f3128e2538abc0a250d6aef82acab7df7dd84e498bc"
    assert config.runtime.vllm_patch_preimages[
        "vllm/config/vllm.py"
    ] == "e5998e73e1ca0b2de5e4eb1c8ec898b6e1fe65d658f13b3e8971b28b4f87d9bc"
    assert config.runtime.vllm_patch_preimages[
        "vllm/engine/arg_utils.py"
    ] == "b469c8356b1df4ed9d9ef40767938f6b2bfe372c0279df4369732962bee7c721"
    assert config.runtime.vllm_patch_preimages[
        "vllm/v1/worker/gpu_worker.py"
    ] == "b07bf9e21c2ec380e9be874bd2df57ba672189bde404d61816ca92b003b799ab"
    assert config.runtime.vllm_patch_preimages[
        "vllm/compilation/compiler_interface.py"
    ] == "8d84e2864bf83f754bae9e9f77119e0287cca9f97f5fa5ec2535e07b5ad88944"
    assert config.runtime.vllm_patch_preimages[
        "vllm/compilation/decorators.py"
    ] == "dd7167637a478aeaea3f2410a727ddefc702bda1d9bf632831c2a8b4811ebb1e"


def test_patch_installer_rejects_untrusted_predecessor_before_mutation(
    tmp_path: Path,
) -> None:
    (
        repository,
        predecessor,
        replacement,
        head,
        preimages,
        allowed_dirty,
    ) = _patch_upgrade_fixture(tmp_path)

    with pytest.raises(RuntimeError, match="predecessor patch SHA256"):
        apply_verified_patch(
            repository,
            replacement,
            expected_head=head,
            preimage_hashes=preimages,
            allowed_dirty_files=allowed_dirty,
            predecessor_patch=predecessor,
            predecessor_patch_sha256="0" * 64,
        )

    assert (repository / "target.txt").read_text(encoding="utf-8") == "after\n"


@pytest.mark.parametrize("state", ("mixed", "drift"))
def test_patch_installer_rejects_mixed_or_drifted_target_state(
    tmp_path: Path,
    state: str,
) -> None:
    repository, patch, head, preimages, allowed_dirty = (
        _two_target_patch_fixture(tmp_path)
    )
    apply_verified_patch(
        repository,
        patch,
        expected_head=head,
        preimage_hashes=preimages,
        allowed_dirty_files=allowed_dirty,
    )
    if state == "mixed":
        (repository / "first.txt").write_text(
            "first before\n",
            encoding="utf-8",
        )
    elif state == "drift":
        (repository / "first.txt").write_text(
            "unrecognized drift\n",
            encoding="utf-8",
        )
    else:
        raise AssertionError(f"unknown patch lifecycle fixture state: {state}")

    with pytest.raises(RuntimeError, match="patch target state drift"):
        apply_verified_patch(
            repository,
            patch,
            expected_head=head,
            preimage_hashes=preimages,
            allowed_dirty_files=allowed_dirty,
        )


@pytest.mark.parametrize(
    "failure",
    ("head", "preimage", "unexpected_dirty", "allowed_dirty_hash", "dry_run"),
)
def test_patch_preflight_failure_is_fatal_and_never_mutates_target(
    tmp_path: Path,
    failure: str,
) -> None:
    repository, patch, head, preimages, allowed_dirty = _patch_fixture(tmp_path)
    expected_head = head
    if failure == "head":
        expected_head = "0" * 40
    elif failure == "preimage":
        preimages = {"target.txt": "0" * 64}
    elif failure == "unexpected_dirty":
        (repository / "surprise.txt").write_text("unexpected\n", encoding="utf-8")
    elif failure == "allowed_dirty_hash":
        allowed_dirty = {"allowed.txt": "0" * 64}
    elif failure == "dry_run":
        patch.write_text("this is not a patch\n", encoding="utf-8")
    else:
        raise AssertionError(f"unknown fixture failure: {failure}")

    with pytest.raises((RuntimeError, subprocess.CalledProcessError)):
        apply_verified_patch(
            repository,
            patch,
            expected_head=expected_head,
            preimage_hashes=preimages,
            allowed_dirty_files=allowed_dirty,
        )

    assert (repository / "target.txt").read_text(encoding="utf-8") == "before\n"


def test_missing_patch_is_fatal_before_installation_mutates_anything(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    isolated_root = tmp_path / "isolated-root"
    isolated_root.mkdir()
    monkeypatch.setattr(installer, "REPO_ROOT", isolated_root)
    venv = tmp_path / "venv"
    source = tmp_path / "source"
    venv.mkdir()
    source.mkdir()

    with pytest.raises(RuntimeError, match="patch file is missing"):
        install_runtime(venv, source, rebuild_xformers=True)

    assert list(venv.iterdir()) == []
    assert list(source.iterdir()) == []


def test_nonzero_subprocess_is_never_silenced(tmp_path: Path) -> None:
    with pytest.raises(subprocess.CalledProcessError):
        run(
            [sys.executable, "-c", "raise SystemExit(23)"],
            cwd=tmp_path,
        )


def test_runtime_import_preflight_covers_tvm_fla_and_cutlass_and_is_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_probe(
        command: object,
        *,
        cwd: Path,
        capture: bool = False,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del cwd, capture, env
        rendered = tuple(str(part) for part in command)  # type: ignore[union-attr]
        source = rendered[-1]
        assert "import tvm_ffi" in source
        assert "import tilelang" in source
        assert "from fla.ops.kda import chunk_kda" in source
        assert "import cutlass" in source
        assert "import cuda.tile" in source
        raise subprocess.CalledProcessError(134, rendered)

    monkeypatch.setattr(installer, "run", fail_probe)

    with pytest.raises(subprocess.CalledProcessError) as error:
        installer._xformers_snapshot(tmp_path / "python")

    assert error.value.returncode == 134


def test_run_propagates_an_explicit_private_environment_without_global_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LING_RUN_ENV_FIXTURE", raising=False)
    explicit_env = {"LING_RUN_ENV_FIXTURE": "visible-to-child"}

    result = run(
        [
            sys.executable,
            "-c",
            "import os; print(os.environ['LING_RUN_ENV_FIXTURE'])",
        ],
        cwd=tmp_path,
        capture=True,
        env=explicit_env,
    )

    assert result.stdout.strip() == "visible-to-child"
    assert explicit_env == {"LING_RUN_ENV_FIXTURE": "visible-to-child"}
    assert "LING_RUN_ENV_FIXTURE" not in os.environ


def test_runtime_nvcc_preflight_compiles_and_links_a_real_kernel_with_gxx15(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(CONFIG_PATH)
    toolkit = expected_cuda_toolkit_snapshot(cfg)
    host_compiler = _host_compiler_snapshot_value(cfg)
    commands: list[tuple[str, ...]] = []

    def fake_run(
        command: object,
        *,
        cwd: Path,
        capture: bool = False,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        rendered = tuple(str(part) for part in command)  # type: ignore[union-attr]
        commands.append(rendered)
        if rendered[0] == str(toolkit.nvcc_path):
            assert rendered[1:5] == (
                "-std=c++17",
                "-ccbin",
                str(host_compiler.cxx_compiler),
                "-arch=sm_89",
            )
            source = Path(rendered[5])
            assert source.parent == cwd
            source_text = source.read_text(encoding="utf-8")
            assert "#include <cuda_runtime.h>" in source_text
            assert "__global__" in source_text
            assert rendered[6] == "-o"
            executable = Path(rendered[7])
            if "ling-runtime-cuda133-ok" in source_text:
                executable.write_text(
                    "#!/bin/sh\nprintf '%s\\n' 'ling-runtime-cuda133-ok'\n",
                    encoding="utf-8",
                )
            else:
                executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            executable.chmod(0o755)
            return subprocess.CompletedProcess(rendered, 0, stdout="", stderr="")
        return subprocess.run(
            rendered,
            cwd=cwd,
            text=True,
            capture_output=capture,
            env=env,
            check=True,
        )

    monkeypatch.setattr(installer, "run", fake_run)

    installer._nvcc_compile_link_smoke(toolkit, host_compiler)

    assert len(commands) == 2
    assert all("allow-unsupported-compiler" not in part for part in commands[0])
    assert all("-U_GNU_SOURCE" not in part for part in commands[0])


def _cuda_toolkit_fixture(
    tmp_path: Path,
    *,
    output: str = "Cuda compilation tools, release 13.3, V13.3.73\n",
) -> tuple[Path, Path]:
    root = tmp_path / "cuda-root"
    toolkit = root / "usr/local/cuda-13.3"
    binary_directory = toolkit / "bin"
    binary_directory.mkdir(parents=True)
    nvcc = binary_directory / "nvcc"
    nvcc.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' " + json.dumps(output.rstrip("\n")) + "\n",
        encoding="utf-8",
    )
    nvcc.chmod(0o755)
    sources = root / "sources"
    sources.mkdir()
    key_payload = b"fixture NVIDIA signing key\n"
    key = {
        "filename": "73CD9B30.pub",
        "url": (
            "https://developer.download.nvidia.com/compute/cuda/repos/"
            "fedora44/x86_64/73CD9B30.pub"
        ),
        "sha256": hashlib.sha256(key_payload).hexdigest(),
        "fingerprint": "129994480ec63d2789bc98e490dfed2f73cd9b30",
        "rpm_key_id": "90dfed2f73cd9b30",
    }
    (sources / key["filename"]).write_bytes(key_payload)
    rpms: dict[str, dict[str, str]] = {}
    for index in range(19):
        name = f"fixture-cuda-{index:02d}"
        filename = f"fixture-cuda-{index:02d}-13.3.73-1.x86_64.rpm"
        payload = f"fixture cuda rpm {index:02d}\n".encode("ascii")
        (sources / filename).write_bytes(payload)
        rpms[name] = {
            "filename": filename,
            "url": (
                "https://developer.download.nvidia.com/compute/cuda/repos/"
                f"fedora44/x86_64/{filename}"
            ),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    inventory = build_host_toolchain_inventory(root)
    _CUDA_TOOLCHAIN_CONTRACTS[root] = (inventory, key, rpms)
    return toolkit, nvcc


def _host_compiler_fixture(
    tmp_path: Path,
    *,
    c_version: str = "15.3.1",
    cxx_version: str = "15.3.1",
) -> tuple[Path, Path]:
    binary_directory = tmp_path / "usr/bin"
    binary_directory.mkdir(parents=True)
    sources = tmp_path / "sources"
    sources.mkdir()
    c_compiler = binary_directory / "gcc-15"
    cxx_compiler = binary_directory / "g++-15"
    for compiler, version in (
        (c_compiler, c_version),
        (cxx_compiler, cxx_version),
    ):
        compiler.write_text(
            "#!/bin/sh\n"
            "test \"$1\" = '-dumpfullversion'\n"
            "test \"$2\" = '-dumpversion'\n"
            "printf '%s\\n' " + json.dumps(version) + "\n",
            encoding="utf-8",
        )
        compiler.chmod(0o755)
    rpm_payloads = {
        "gcc15-15.3.1-1.fc44.x86_64.rpm": b"fixture gcc RPM\n",
        "gcc15-c++-15.3.1-1.fc44.x86_64.rpm": b"fixture g++ RPM\n",
    }
    for filename, payload in rpm_payloads.items():
        (sources / filename).write_bytes(payload)
    inventory = build_host_toolchain_inventory(tmp_path)
    rpms = {
        "gcc15": {
            "filename": "gcc15-15.3.1-1.fc44.x86_64.rpm",
            "url": (
                "https://kojipkgs.fedoraproject.org/packages/gcc15/15.3.1/"
                "1.fc44/x86_64/gcc15-15.3.1-1.fc44.x86_64.rpm"
            ),
            "sha256": hashlib.sha256(rpm_payloads["gcc15-15.3.1-1.fc44.x86_64.rpm"]).hexdigest(),
        },
        "gcc15-c++": {
            "filename": "gcc15-c++-15.3.1-1.fc44.x86_64.rpm",
            "url": (
                "https://kojipkgs.fedoraproject.org/packages/gcc15/15.3.1/"
                "1.fc44/x86_64/gcc15-c++-15.3.1-1.fc44.x86_64.rpm"
            ),
            "sha256": hashlib.sha256(rpm_payloads["gcc15-c++-15.3.1-1.fc44.x86_64.rpm"]).hexdigest(),
        },
    }
    _HOST_TOOLCHAIN_CONTRACTS[tmp_path] = (inventory, rpms)
    return c_compiler, cxx_compiler


def _config_with_cuda_toolkit(
    toolkit: Path,
    *,
    version: str = "13.3",
    nvcc_version: str = "13.3.73",
):
    cfg = load_config(CONFIG_PATH)
    root = toolkit.parents[2]
    inventory, key, rpms = _CUDA_TOOLCHAIN_CONTRACTS[root]
    return replace(
        cfg,
        runtime=replace(
            cfg.runtime,
            cuda_toolkit_version=version,
            cuda_nvcc_version=nvcc_version,
            cuda_toolchain_root=root,
            cuda_toolkit_home=toolkit,
            cuda_toolchain_inventory_digest=inventory.digest,
            cuda_toolchain_file_count=inventory.file_count,
            cuda_toolchain_total_size=inventory.total_size,
            cuda_toolchain_symlink_count=inventory.symlink_count,
            cuda_toolchain_signing_key=key,
            cuda_toolchain_rpms=rpms,
            xformers_cuda_arch_list="8.9",
        ),
    )


def _config_with_host_compiler(
    c_compiler: Path,
    cxx_compiler: Path,
    *,
    version: str = "15.3.1",
    maximum_major: int = 15,
):
    cfg = load_config(CONFIG_PATH)
    absolute_compiler = next(
        path for path in (c_compiler, cxx_compiler) if path.is_absolute()
    )
    toolchain_root = absolute_compiler.parents[2]
    inventory, rpms = _HOST_TOOLCHAIN_CONTRACTS[toolchain_root]
    return replace(
        cfg,
        runtime=replace(
            cfg.runtime,
            host_c_compiler=c_compiler,
            host_cxx_compiler=cxx_compiler,
            host_toolchain_root=toolchain_root,
            host_compiler_version=version,
            cuda_max_host_compiler_major=maximum_major,
            host_toolchain_inventory_digest=inventory.digest,
            host_toolchain_file_count=inventory.file_count,
            host_toolchain_total_size=inventory.total_size,
            host_toolchain_symlink_count=inventory.symlink_count,
            host_toolchain_rpms=rpms,
        ),
    )


def _compatible_host_compiler_snapshot(cfg: object) -> dict[str, object]:
    runtime = cfg.runtime  # type: ignore[attr-defined]
    return {
        "c_compiler": str(runtime.host_c_compiler),
        "c_version": runtime.host_compiler_version,
        "cuda_max_supported_major": runtime.cuda_max_host_compiler_major,
        "cxx_compiler": str(runtime.host_cxx_compiler),
        "cxx_version": runtime.host_compiler_version,
        "toolchain_root": str(runtime.host_toolchain_root),
        "inventory_digest": runtime.host_toolchain_inventory_digest,
        "inventory_file_count": runtime.host_toolchain_file_count,
        "inventory_total_size": runtime.host_toolchain_total_size,
        "inventory_symlink_count": runtime.host_toolchain_symlink_count,
        "source_rpm_sha256": {
            rpm["filename"]: rpm["sha256"]
            for rpm in runtime.host_toolchain_rpms.values()
        },
    }


def _host_compiler_snapshot_value(cfg: object) -> installer.HostCompilerSnapshot:
    runtime = cfg.runtime  # type: ignore[attr-defined]
    return installer.HostCompilerSnapshot(
        c_compiler=runtime.host_c_compiler,
        c_version=runtime.host_compiler_version,
        cuda_max_supported_major=runtime.cuda_max_host_compiler_major,
        cxx_compiler=runtime.host_cxx_compiler,
        cxx_version=runtime.host_compiler_version,
        toolchain_root=runtime.host_toolchain_root,
        inventory_digest=runtime.host_toolchain_inventory_digest,
        inventory_file_count=runtime.host_toolchain_file_count,
        inventory_total_size=runtime.host_toolchain_total_size,
        inventory_symlink_count=runtime.host_toolchain_symlink_count,
        source_rpm_sha256={
            rpm["filename"]: rpm["sha256"]
            for rpm in runtime.host_toolchain_rpms.values()
        },
    )


def _reuse_install_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    (
        cfg,
        provenance,
        xformers_snapshot,
        receipt_path,
        repository,
        _,
        installed_roots,
    ) = _runtime_receipt_fixture(tmp_path)
    venv = tmp_path / "venv"
    python = venv / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("fixture python\n", encoding="utf-8")
    installed_inventories = _current_installed_inventories(installed_roots)
    events: list[str] = []

    def environment_preflight(environment: object = None) -> None:
        assert environment is None
        events.append("nvcc_env")

    def toolkit_preflight(config: object) -> object:
        assert config is cfg
        events.append("toolkit")
        return expected_cuda_toolkit_snapshot(cfg)

    def host_compiler_preflight(config: object) -> object:
        assert config is cfg
        events.append("host_compiler")
        return _host_compiler_snapshot_value(cfg)

    def nvcc_smoke(toolkit: object, host_compiler: object) -> None:
        assert toolkit == expected_cuda_toolkit_snapshot(cfg)
        assert host_compiler == _host_compiler_snapshot_value(cfg)
        events.append("nvcc_smoke")

    def patch_preflight(
        *args: object, **kwargs: object
    ) -> tuple[str, dict[str, object]]:
        del args, kwargs
        events.append("patch")
        envelope = json.loads(receipt_path.read_text(encoding="utf-8"))
        return "postimage", envelope["payload"]["vllm_patch"]

    def torch_preflight(probed_python: Path) -> dict[str, object]:
        assert probed_python == python
        events.append("active_torch")
        return {
            "python": "3.10.16",
            "torch": "2.13.0+cu130",
            "torch_cuda": "13.0",
        }

    def tensorboard_smoke(probed_python: Path, expected_version: str) -> None:
        assert probed_python == python
        assert expected_version == cfg.runtime.tensorboard
        events.append("tensorboard")

    monkeypatch.setattr(installer, "load_config", lambda _: cfg)
    monkeypatch.setattr(
        installer,
        "validate_nvcc_build_environment",
        environment_preflight,
    )
    monkeypatch.setattr(installer, "validate_cuda_toolkit", toolkit_preflight)
    monkeypatch.setattr(installer, "validate_host_compiler", host_compiler_preflight)
    monkeypatch.setattr(installer, "_nvcc_compile_link_smoke", nvcc_smoke)
    monkeypatch.setattr(installer, "_patch_preflight", patch_preflight)
    monkeypatch.setattr(installer, "active_torch_snapshot", torch_preflight)
    monkeypatch.setattr(installer, "tensorboard_cli_smoke", tensorboard_smoke)
    static_patch_receipt = {
        "relative_path": cfg.runtime.torch_attention_meta_relative_path,
        "patch_sha256": cfg.runtime.torch_attention_meta_patch_sha256,
        "preimage_sha256": cfg.runtime.torch_attention_meta_preimage_sha256,
        "postimage_sha256": cfg.runtime.torch_attention_meta_postimage_sha256,
    }
    patched_file_hashes = {
        cfg.runtime.torch_attention_meta_relative_path: (
            cfg.runtime.torch_attention_meta_postimage_sha256
        )
    }
    monkeypatch.setattr(
        installer,
        "_static_attention_patch_preflight",
        lambda *_: ("postimage", static_patch_receipt),
    )
    monkeypatch.setattr(
        installer,
        "_apply_static_attention_patch",
        lambda *_: (static_patch_receipt, patched_file_hashes),
    )
    monkeypatch.setattr(
        installer,
        "_static_attention_runtime_probe",
        lambda *_: _static_attention_probe_fixture(cfg),
    )
    monkeypatch.setattr(installer, "build_provenance", lambda _: provenance)
    monkeypatch.setattr(
        installer,
        "_installed_inventory",
        lambda probed_python, distribution: installed_inventories[distribution],
    )
    monkeypatch.setattr(
        installer,
        "_xformers_snapshot",
        lambda probed_python: xformers_snapshot,
    )
    return (
        cfg,
        provenance,
        xformers_snapshot,
        receipt_path,
        repository,
        venv,
        installed_inventories,
        events,
    )


def _idempotent_install_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repository, patch, head, preimages, allowed_dirty = _patch_fixture(tmp_path)
    cfg = load_config(CONFIG_PATH)
    cfg = replace(
        cfg,
        runtime=replace(
            cfg.runtime,
            vllm_source=repository,
            vllm_commit=head,
            runtime_receipt=Path("ling-runtime.json"),
            vllm_patch=patch,
            vllm_patch_preimages=preimages,
            allowed_dirty_files=allowed_dirty,
        ),
    )
    cfg = _config_with_static_attention_provider_fixture(cfg)
    provenance_payload = {"fixture": "idempotent-runtime-install"}
    provenance = Provenance(
        payload=provenance_payload,
        digest=_canonical_digest(provenance_payload),
    )
    venv = tmp_path / "venv"
    python = venv / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("fixture python\n", encoding="utf-8")
    installed_inventories = {}
    for distribution, root_name in (("xformers", "xformers"), ("fla-core", "fla")):
        root = tmp_path / "installed" / root_name
        root.mkdir(parents=True)
        (root / "__init__.py").write_text(
            f"# {distribution} fixture\n",
            encoding="utf-8",
        )
        installed_inventories[distribution] = (
            build_installed_distribution_inventory(
                distribution,
                roots={root_name: root},
            )
        )
    xformers_snapshot = _compatible_xformers_snapshot()
    source_apply_calls: list[tuple[str, ...]] = []
    original_git = installer._git
    original_run = installer.run

    def observed_git(git_repository: Path, *arguments: str) -> str:
        if git_repository == repository and arguments == (
            "apply",
            str(patch),
        ):
            source_apply_calls.append(arguments)
        return original_git(git_repository, *arguments)

    def fake_run(
        command: object,
        *,
        cwd: Path,
        capture: bool = False,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        rendered = tuple(str(part) for part in command)  # type: ignore[union-attr]
        if rendered[0] == "git":
            return original_run(rendered, cwd=cwd, capture=capture, env=env)
        return subprocess.CompletedProcess(rendered, 0, stdout="", stderr="")

    monkeypatch.setattr(installer, "load_config", lambda _: cfg)
    monkeypatch.setattr(
        installer,
        "validate_cuda_toolkit",
        lambda _: expected_cuda_toolkit_snapshot(cfg),
    )
    monkeypatch.setattr(installer, "_nvcc_compile_link_smoke", lambda *a: None)
    monkeypatch.setattr(
        installer,
        "active_torch_snapshot",
        lambda _: {
            "python": cfg.runtime.python,
            "torch": cfg.runtime.torch,
            "torch_cuda": cfg.runtime.torch_cuda,
        },
    )
    monkeypatch.setattr(
        installer,
        "download_verified",
        lambda *a, **k: {
            "path": str(tmp_path / cfg.runtime.fla_core_wheel),
            "sha256": cfg.runtime.fla_core_sha256,
        },
    )
    monkeypatch.setattr(
        installer,
        "_build_xformers",
        lambda *a, **k: {
            "commit": cfg.runtime.xformers_commit,
            "source_sha256": cfg.runtime.xformers_source_sha256,
            "submodules": dict(cfg.runtime.xformers_submodules),
        },
    )
    monkeypatch.setattr(
        installer,
        "_xformers_snapshot",
        lambda _: xformers_snapshot,
    )
    monkeypatch.setattr(
        installer,
        "_installed_inventory",
        lambda _, distribution: installed_inventories[distribution],
    )
    monkeypatch.setattr(
        installer,
        "_runtime_snapshot",
        lambda _: _runtime_snapshot(),
    )
    monkeypatch.setattr(installer, "tensorboard_cli_smoke", lambda *_: None)
    static_patch_receipt = {
        "relative_path": cfg.runtime.torch_attention_meta_relative_path,
        "patch_sha256": cfg.runtime.torch_attention_meta_patch_sha256,
        "preimage_sha256": cfg.runtime.torch_attention_meta_preimage_sha256,
        "postimage_sha256": cfg.runtime.torch_attention_meta_postimage_sha256,
    }
    patched_file_hashes = {
        cfg.runtime.torch_attention_meta_relative_path: (
            cfg.runtime.torch_attention_meta_postimage_sha256
        )
    }
    monkeypatch.setattr(
        installer,
        "_static_attention_patch_preflight",
        lambda *_: ("postimage", static_patch_receipt),
    )
    monkeypatch.setattr(
        installer,
        "_apply_static_attention_patch",
        lambda *_: (static_patch_receipt, patched_file_hashes),
    )
    monkeypatch.setattr(
        installer,
        "_static_attention_runtime_probe",
        lambda *_: _static_attention_probe_fixture(cfg),
    )
    monkeypatch.setattr(
        installer,
        "validate_host_compiler",
        lambda _: _host_compiler_snapshot_value(cfg),
    )
    monkeypatch.setattr(installer, "build_provenance", lambda _: provenance)
    monkeypatch.setattr(installer, "_git", observed_git)
    monkeypatch.setattr(installer, "run", fake_run)
    return cfg, repository, patch, venv, source_apply_calls


def test_cuda_toolkit_preflight_executes_the_pinned_nvcc_and_records_snapshot(
    tmp_path: Path,
) -> None:
    toolkit, nvcc = _cuda_toolkit_fixture(tmp_path)
    cfg = _config_with_cuda_toolkit(toolkit)

    snapshot = installer.validate_cuda_toolkit(cfg)

    assert snapshot == installer.CudaToolkitSnapshot(
        toolchain_root=toolkit.parents[2],
        cuda_toolkit_home=toolkit,
        nvcc_path=nvcc,
        release="13.3",
        version="13.3.73",
        inventory_digest=cfg.runtime.cuda_toolchain_inventory_digest,
        inventory_file_count=cfg.runtime.cuda_toolchain_file_count,
        inventory_total_size=cfg.runtime.cuda_toolchain_total_size,
        inventory_symlink_count=cfg.runtime.cuda_toolchain_symlink_count,
        signing_key_sha256=cfg.runtime.cuda_toolchain_signing_key["sha256"],
        signing_fingerprint="129994480ec63d2789bc98e490dfed2f73cd9b30",
        source_rpm_sha256={
            record["filename"]: record["sha256"]
            for record in cfg.runtime.cuda_toolchain_rpms.values()
        },
    )
    with pytest.raises(FrozenInstanceError):
        snapshot.release = "13.0"  # type: ignore[misc]


def test_host_compiler_preflight_executes_both_pins_and_records_snapshot(
    tmp_path: Path,
) -> None:
    c_compiler, cxx_compiler = _host_compiler_fixture(tmp_path)
    cfg = _config_with_host_compiler(c_compiler, cxx_compiler)

    snapshot = installer.validate_host_compiler(cfg)

    assert snapshot == _host_compiler_snapshot_value(cfg)
    with pytest.raises(FrozenInstanceError):
        snapshot.c_version = "16.1.1"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("c_version", "cxx_version", "configured_version", "maximum_major", "message"),
    (
        ("16.1.1", "16.1.1", "15.3.1", 15, "version drift"),
        ("15.3.1", "15.2.1", "15.3.1", 15, "version drift"),
        ("15.3", "15.3", "15.3.1", 15, "malformed"),
        ("15.3.1", "15.3.1", "15.3.1", 14, "CUDA-supported maximum"),
    ),
)
def test_host_compiler_preflight_rejects_version_drift_or_unsupported_major(
    tmp_path: Path,
    c_version: str,
    cxx_version: str,
    configured_version: str,
    maximum_major: int,
    message: str,
) -> None:
    c_compiler, cxx_compiler = _host_compiler_fixture(
        tmp_path,
        c_version=c_version,
        cxx_version=cxx_version,
    )
    cfg = _config_with_host_compiler(
        c_compiler,
        cxx_compiler,
        version=configured_version,
        maximum_major=maximum_major,
    )

    with pytest.raises(RuntimeError, match=message):
        installer.validate_host_compiler(cfg)


@pytest.mark.parametrize(
    "unsafe_kind",
    ("relative_c", "missing_cxx", "c_symlink", "cxx_non_executable"),
)
def test_host_compiler_preflight_rejects_unsafe_pinned_paths(
    tmp_path: Path,
    unsafe_kind: str,
) -> None:
    c_compiler, cxx_compiler = _host_compiler_fixture(tmp_path)
    if unsafe_kind == "relative_c":
        c_compiler = Path("relative/gcc-15")
    elif unsafe_kind == "missing_cxx":
        cxx_compiler.unlink()
    elif unsafe_kind == "c_symlink":
        real_compiler = tmp_path / "real-gcc-15"
        c_compiler.replace(real_compiler)
        c_compiler.symlink_to(real_compiler)
    elif unsafe_kind == "cxx_non_executable":
        cxx_compiler.chmod(0o644)
    else:
        raise AssertionError(f"unknown unsafe kind: {unsafe_kind}")
    cfg = _config_with_host_compiler(c_compiler, cxx_compiler)

    with pytest.raises(RuntimeError, match="host (?:compiler|toolchain)"):
        installer.validate_host_compiler(cfg)


@pytest.mark.parametrize(
    ("output", "message"),
    (
        ("Cuda compilation tools, release 13.1, V13.1.115\n", "version drift"),
        ("Cuda compilation tools, release 13.3, V13.3.72\n", "version drift"),
        ("nvcc fixture without version metadata\n", "malformed"),
    ),
)
def test_cuda_toolkit_preflight_rejects_version_drift_and_malformed_output(
    tmp_path: Path,
    output: str,
    message: str,
) -> None:
    toolkit, _ = _cuda_toolkit_fixture(tmp_path, output=output)
    cfg = _config_with_cuda_toolkit(toolkit)

    with pytest.raises(RuntimeError, match=message):
        installer.validate_cuda_toolkit(cfg)


@pytest.mark.parametrize(
    "unsafe_kind",
    ("relative_home", "home_symlink", "missing_home", "nvcc_symlink", "non_executable"),
)
def test_cuda_toolkit_preflight_rejects_unsafe_pinned_paths(
    tmp_path: Path,
    unsafe_kind: str,
) -> None:
    toolkit, nvcc = _cuda_toolkit_fixture(tmp_path)
    configured_home = toolkit
    if unsafe_kind == "relative_home":
        configured_home = Path("relative/cuda-13.3")
    elif unsafe_kind == "home_symlink":
        configured_home = tmp_path / "cuda-link"
        configured_home.symlink_to(toolkit, target_is_directory=True)
    elif unsafe_kind == "missing_home":
        configured_home = tmp_path / "missing-cuda"
    elif unsafe_kind == "nvcc_symlink":
        real_nvcc = tmp_path / "real-nvcc"
        nvcc.replace(real_nvcc)
        nvcc.symlink_to(real_nvcc)
    elif unsafe_kind == "non_executable":
        nvcc.chmod(0o644)
    else:
        raise AssertionError(f"unknown unsafe kind: {unsafe_kind}")
    cfg = _config_with_cuda_toolkit(toolkit)
    cfg = replace(
        cfg,
        runtime=replace(cfg.runtime, cuda_toolkit_home=configured_home),
    )

    with pytest.raises(RuntimeError, match="CUDA tool(?:kit|chain)|nvcc"):
        installer.validate_cuda_toolkit(cfg)


def test_install_preflights_cuda_toolkit_before_download_or_pip_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(CONFIG_PATH)
    source = tmp_path / "vllm-source"
    source.mkdir()
    patch = tmp_path / "vllm.patch"
    patch.write_text("fixture patch\n", encoding="utf-8")
    venv = tmp_path / "venv"
    python = venv / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("fixture python\n", encoding="utf-8")
    cfg = replace(
        cfg,
        runtime=replace(
            cfg.runtime,
            cuda_toolkit_home=tmp_path / "missing-cuda",
            vllm_source=source,
            vllm_patch=patch,
        ),
    )
    monkeypatch.setattr(installer, "load_config", lambda _: cfg)
    monkeypatch.setattr(
        installer, "_patch_preflight", lambda *a, **k: ("preimage", {})
    )
    monkeypatch.setattr(
        installer,
        "active_torch_snapshot",
        lambda _: {
            "python": "3.10.16",
            "torch": "2.13.0+cu130",
            "torch_cuda": "13.0",
        },
    )
    mutations: list[str] = []

    def unexpected_download(*args: object, **kwargs: object) -> object:
        mutations.append("download")
        pytest.fail("download occurred before CUDA toolkit preflight")

    def unexpected_run(*args: object, **kwargs: object) -> object:
        mutations.append("pip")
        pytest.fail("pip mutation occurred before CUDA toolkit preflight")

    monkeypatch.setattr(installer, "download_verified", unexpected_download)
    monkeypatch.setattr(installer, "run", unexpected_run)

    with pytest.raises(RuntimeError, match="CUDA tool(?:kit|chain)"):
        install_runtime(venv, source, rebuild_xformers=True)

    assert mutations == []


def test_install_preflights_host_compiler_before_download_or_pip_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(CONFIG_PATH)
    source = tmp_path / "vllm-source"
    source.mkdir()
    patch = tmp_path / "vllm.patch"
    patch.write_text("fixture patch\n", encoding="utf-8")
    venv = tmp_path / "venv"
    python = venv / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("fixture python\n", encoding="utf-8")
    cfg = replace(
        cfg,
        runtime=replace(
            cfg.runtime,
            host_c_compiler=tmp_path / "missing-gcc-15",
            host_cxx_compiler=tmp_path / "missing-g++-15",
            vllm_source=source,
            vllm_patch=patch,
        ),
    )
    monkeypatch.setattr(installer, "load_config", lambda _: cfg)
    monkeypatch.setattr(installer, "validate_cuda_toolkit", lambda _: object())
    monkeypatch.setattr(
        installer, "_patch_preflight", lambda *a, **k: ("preimage", {})
    )
    monkeypatch.setattr(
        installer,
        "active_torch_snapshot",
        lambda _: {
            "python": "3.10.16",
            "torch": "2.13.0+cu130",
            "torch_cuda": "13.0",
        },
    )
    mutations: list[str] = []

    def unexpected_download(*args: object, **kwargs: object) -> object:
        mutations.append("download")
        pytest.fail("download occurred before host compiler preflight")

    def unexpected_run(*args: object, **kwargs: object) -> object:
        mutations.append("pip")
        pytest.fail("pip mutation occurred before host compiler preflight")

    monkeypatch.setattr(installer, "download_verified", unexpected_download)
    monkeypatch.setattr(installer, "run", unexpected_run)

    with pytest.raises(RuntimeError, match="host compiler"):
        install_runtime(venv, source, rebuild_xformers=True)

    assert mutations == []


@pytest.mark.parametrize(
    ("variable", "value"),
    (
        ("NVCC_PREPEND_FLAGS", "-allow-unsupported-compiler"),
        ("NVCC_APPEND_FLAGS", "--allow-unsupported-compiler"),
        ("NVCC_PREPEND_FLAGS", "-lineinfo"),
        ("NVCC_APPEND_FLAGS", ""),
    ),
)
def test_install_rejects_any_inherited_nvcc_flag_injection_before_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    value: str,
) -> None:
    cfg = load_config(CONFIG_PATH)
    source = tmp_path / "vllm-source"
    source.mkdir()
    patch = tmp_path / "vllm.patch"
    patch.write_text("fixture patch\n", encoding="utf-8")
    venv = tmp_path / "venv"
    python = venv / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("fixture python\n", encoding="utf-8")
    cfg = replace(
        cfg,
        runtime=replace(
            cfg.runtime,
            vllm_source=source,
            vllm_patch=patch,
        ),
    )
    compiler_snapshot = _host_compiler_snapshot_value(cfg)
    monkeypatch.setattr(installer, "load_config", lambda _: cfg)
    monkeypatch.setattr(installer, "validate_cuda_toolkit", lambda _: object())
    monkeypatch.setattr(
        installer,
        "validate_host_compiler",
        lambda _: compiler_snapshot,
    )
    monkeypatch.setattr(
        installer, "_patch_preflight", lambda *a, **k: ("preimage", {})
    )
    monkeypatch.setattr(
        installer,
        "active_torch_snapshot",
        lambda _: {
            "python": "3.10.16",
            "torch": "2.13.0+cu130",
            "torch_cuda": "13.0",
        },
    )
    monkeypatch.setenv(variable, value)
    mutations: list[str] = []

    def unexpected_download(*args: object, **kwargs: object) -> object:
        del args, kwargs
        mutations.append("download")
        pytest.fail("download received inherited nvcc flag injection")

    def unexpected_run(*args: object, **kwargs: object) -> object:
        del args, kwargs
        mutations.append("subprocess")
        pytest.fail("subprocess received inherited nvcc flag injection")

    monkeypatch.setattr(installer, "download_verified", unexpected_download)
    monkeypatch.setattr(installer, "run", unexpected_run)

    with pytest.raises(RuntimeError, match=variable):
        install_runtime(venv, source, rebuild_xformers=True)

    assert mutations == []


@pytest.mark.parametrize(
    ("drift", "message"),
    (
        ("receipt", "prior Ling runtime receipt digest"),
        ("abi", "xFormers ABI"),
        ("provenance", "prior Ling runtime receipt provenance"),
        ("host_compiler", "host compiler"),
    ),
)
def test_invalid_reused_xformers_fails_before_download_or_pip_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
    message: str,
) -> None:
    (
        _,
        _,
        xformers_snapshot,
        receipt_path,
        repository,
        venv,
        _,
        events,
    ) = _reuse_install_fixture(tmp_path, monkeypatch)
    if drift == "receipt":
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        receipt["digest"] = "0" * 64
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    elif drift == "abi":
        monkeypatch.setattr(
            installer,
            "_xformers_snapshot",
            lambda _: {**xformers_snapshot, "build_cuda": 1208},
        )
    elif drift == "provenance":
        changed_payload = {"fixture": "different-provenance"}
        monkeypatch.setattr(
            installer,
            "build_provenance",
            lambda _: Provenance(
                payload=changed_payload,
                digest=_canonical_digest(changed_payload),
            ),
        )
    elif drift == "host_compiler":
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        receipt["payload"]["host_compiler"]["c_version"] = "15.2.1"
        receipt["digest"] = _canonical_digest(
            {
                "schema_version": receipt["schema_version"],
                "payload": receipt["payload"],
            }
        )
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    else:
        raise AssertionError(f"unknown reuse drift: {drift}")

    load_existing = installer._load_existing_xformers_receipt

    def observed_load_existing(*args: object, **kwargs: object) -> object:
        events.append("reuse_receipt")
        return load_existing(*args, **kwargs)  # type: ignore[arg-type]

    mutations: list[str] = []

    def unexpected_download(*args: object, **kwargs: object) -> object:
        del args, kwargs
        mutations.append("download")
        pytest.fail("download occurred before reused xFormers validation")

    def unexpected_run(*args: object, **kwargs: object) -> object:
        del args, kwargs
        mutations.append("pip")
        pytest.fail("pip mutation occurred before reused xFormers validation")

    monkeypatch.setattr(
        installer,
        "_load_existing_xformers_receipt",
        observed_load_existing,
    )
    monkeypatch.setattr(installer, "download_verified", unexpected_download)
    monkeypatch.setattr(installer, "run", unexpected_run)

    with pytest.raises(RuntimeError, match=message):
        install_runtime(venv, repository, rebuild_xformers=False)

    assert events == [
        "nvcc_env",
        "host_compiler",
        "toolkit",
        "nvcc_smoke",
        "patch",
        "active_torch",
        "reuse_receipt",
    ]
    assert mutations == []


def test_valid_reused_xformers_is_preflighted_once_and_never_rebuilt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        cfg,
        _,
        xformers_snapshot,
        receipt_path,
        repository,
        venv,
        _,
        events,
    ) = _reuse_install_fixture(tmp_path, monkeypatch)
    assert xformers_snapshot["build_cuda"] == 1303
    original_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    patch_receipt = original_receipt["payload"]["vllm_patch"]
    load_existing = installer._load_existing_xformers_receipt

    def observed_load_existing(*args: object, **kwargs: object) -> object:
        events.append("reuse_receipt")
        return load_existing(*args, **kwargs)  # type: ignore[arg-type]

    commands: list[tuple[str, ...]] = []

    def fake_download(*args: object, **kwargs: object) -> dict[str, str]:
        del args, kwargs
        events.append("download")
        return {
            "path": str(tmp_path / cfg.runtime.fla_core_wheel),
            "sha256": cfg.runtime.fla_core_sha256,
        }

    def fake_run(
        command: object,
        *,
        cwd: Path,
        capture: bool = False,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del cwd, capture, env
        rendered = tuple(str(part) for part in command)  # type: ignore[union-attr]
        events.append("pip")
        commands.append(rendered)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(
        installer,
        "_load_existing_xformers_receipt",
        observed_load_existing,
    )
    monkeypatch.setattr(installer, "download_verified", fake_download)
    monkeypatch.setattr(installer, "run", fake_run)
    monkeypatch.setattr(
        installer,
        "_build_xformers",
        lambda *a, **k: pytest.fail("reused xFormers was rebuilt"),
    )
    monkeypatch.setattr(
        installer,
        "apply_verified_patch",
        lambda *a, **k: patch_receipt,
    )
    monkeypatch.setattr(installer, "_runtime_snapshot", lambda _: _runtime_snapshot())

    install_runtime(venv, repository, rebuild_xformers=False)

    assert events[:7] == [
        "nvcc_env",
        "host_compiler",
        "toolkit",
        "nvcc_smoke",
        "patch",
        "active_torch",
        "reuse_receipt",
    ]
    assert events.count("reuse_receipt") == 1
    assert all("uninstall" not in command for command in commands)
    assert all("xformers" not in command for command in commands)
    runtime_install = next(
        command
        for command in commands
        if command[:3] == ("uv", "pip", "install") and "--no-deps" not in command
    )
    assert f"apache-tvm-ffi=={cfg.runtime.apache_tvm_ffi}" in runtime_install
    tilelang_install = next(
        command
        for command in commands
        if command[:3] == ("uv", "pip", "install")
        and f"tilelang=={cfg.runtime.tilelang}" in command
    )
    assert "--no-deps" in tilelang_install
    assert (
        f"nvidia-cutlass-dsl[cu13]=={cfg.runtime.nvidia_cutlass_dsl}"
        in runtime_install
    )
    assert f"protobuf=={cfg.runtime.protobuf}" in runtime_install
    assert f"packaging=={cfg.runtime.packaging}" in runtime_install
    assert f"pillow=={cfg.runtime.pillow}" in runtime_install
    assert f"fsspec=={cfg.runtime.fsspec}" in runtime_install
    assert "setuptools==80.9.0" in runtime_install
    assert ("uv", "pip", "check", "--python", str(venv / "bin" / "python")) in commands
    assert events.count("tensorboard") == 1
    updated_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert updated_receipt["payload"]["xformers_abi"]["build_cuda"] == 1303


def test_runtime_import_preflight_failure_publishes_no_receipt_or_patch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, repository, _, venv, source_apply_calls = _idempotent_install_fixture(
        tmp_path,
        monkeypatch,
    )

    def fail_imports(_: Path) -> dict[str, object]:
        raise subprocess.CalledProcessError(134, ("python", "-c", "import tilelang"))

    monkeypatch.setattr(installer, "_xformers_snapshot", fail_imports)

    with pytest.raises(subprocess.CalledProcessError) as error:
        install_runtime(venv, repository, rebuild_xformers=True)

    assert error.value.returncode == 134
    assert (repository / "target.txt").read_text(encoding="utf-8") == "before\n"
    assert not (venv / cfg.runtime.runtime_receipt).exists()
    assert source_apply_calls == []


def test_install_runtime_real_second_invocation_does_not_reapply_patch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, repository, _, venv, source_apply_calls = _idempotent_install_fixture(
        tmp_path,
        monkeypatch,
    )

    install_runtime(venv, repository, rebuild_xformers=True)
    first_receipt = (venv / cfg.runtime.runtime_receipt).read_bytes()
    install_runtime(venv, repository, rebuild_xformers=True)

    assert (repository / "target.txt").read_text(encoding="utf-8") == "after\n"
    assert (venv / cfg.runtime.runtime_receipt).read_bytes() == first_receipt
    assert len(source_apply_calls) == 1


def test_install_runtime_accepts_relative_venv_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, repository, _, venv, _ = _idempotent_install_fixture(tmp_path, monkeypatch)
    observed_python: list[Path] = []

    def tensorboard_smoke(python: Path, expected_version: str) -> None:
        assert expected_version == "2.20.0"
        observed_python.append(python)

    monkeypatch.setattr(installer, "tensorboard_cli_smoke", tensorboard_smoke)
    monkeypatch.chdir(tmp_path)

    install_runtime(Path("venv"), repository, rebuild_xformers=True)

    assert (venv / "ling-runtime.json").is_file()
    assert observed_python == [venv / "bin" / "python"]


def test_installer_holds_runtime_receipt_lock_before_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, repository, _, venv, _ = _idempotent_install_fixture(tmp_path, monkeypatch)
    held = False
    events: list[str] = []
    download = installer.download_verified

    @contextmanager
    def observed_lock(path: Path):
        nonlocal held
        assert path == venv / "ling-runtime.json"
        held = True
        events.append("lock-enter")
        try:
            yield
        finally:
            events.append("lock-exit")
            held = False

    def observed_download(*args: object, **kwargs: object):
        assert held
        events.append("download")
        return download(*args, **kwargs)

    monkeypatch.setattr(installer, "runtime_receipt_transaction_lock", observed_lock)
    monkeypatch.setattr(installer, "download_verified", observed_download)

    install_runtime(venv, repository, rebuild_xformers=True)

    assert events[0] == "lock-enter"
    assert "download" in events
    assert events[-1] == "lock-exit"


def test_installer_publishes_durable_commit_forward_journal_before_first_package_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, repository, _, venv, _ = _idempotent_install_fixture(
        tmp_path,
        monkeypatch,
    )
    receipt_path = venv / cfg.runtime.runtime_receipt
    prior_receipt = b'{"prior":"receipt"}\n'
    receipt_path.write_bytes(prior_receipt)
    receipt_path.chmod(0o600)
    original_run = installer.run
    observed_journals: list[dict[str, object]] = []

    def observed_run(
        command: object,
        *,
        cwd: Path,
        capture: bool = False,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        rendered = tuple(str(part) for part in command)  # type: ignore[union-attr]
        if rendered[:3] == ("uv", "pip", "install") or rendered[:3] == (
            "uv",
            "pip",
            "uninstall",
        ):
            journal_path = venv / ".ling-runtime-transition.json"
            assert journal_path.is_file()
            journal = json.loads(journal_path.read_text(encoding="utf-8"))
            assert journal["phase"] == "package-mutation"
            observed_journals.append(journal)
        return original_run(command, cwd=cwd, capture=capture, env=env)

    monkeypatch.setattr(installer, "run", observed_run)

    install_runtime(venv, repository, rebuild_xformers=True)

    assert observed_journals
    first = observed_journals[0]
    assert first["prior_receipt_sha256"] == hashlib.sha256(prior_receipt).hexdigest()
    assert base64.b64decode(first["prior_receipt_base64"]) == prior_receipt
    assert re.fullmatch(r"[0-9a-f]{64}", first["prior_package_inventory_sha256"])
    assert re.fullmatch(r"[0-9a-f]{64}", first["target_plan_sha256"])


def test_failed_package_mutation_retains_journal_and_retry_commits_forward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, repository, _, venv, _ = _idempotent_install_fixture(
        tmp_path,
        monkeypatch,
    )
    receipt_path = venv / cfg.runtime.runtime_receipt
    prior_receipt = b'{"prior":"receipt"}\n'
    receipt_path.write_bytes(prior_receipt)
    receipt_path.chmod(0o600)
    original_run = installer.run
    failed = False

    def fail_first_package_mutation(
        command: object,
        *,
        cwd: Path,
        capture: bool = False,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        nonlocal failed
        rendered = tuple(str(part) for part in command)  # type: ignore[union-attr]
        if rendered[:3] == ("uv", "pip", "install") and not failed:
            failed = True
            raise RuntimeError("injected package mutation crash")
        return original_run(command, cwd=cwd, capture=capture, env=env)

    monkeypatch.setattr(installer, "run", fail_first_package_mutation)
    with pytest.raises(RuntimeError, match="injected package mutation crash"):
        install_runtime(venv, repository, rebuild_xformers=True)

    journal_path = venv / ".ling-runtime-transition.json"
    assert journal_path.is_file()
    assert receipt_path.read_bytes() == prior_receipt

    install_runtime(venv, repository, rebuild_xformers=True)

    assert not journal_path.exists()
    assert receipt_path.read_bytes() != prior_receipt


@pytest.mark.parametrize(
    "failure_stage",
    ("final_runtime", "receipt_validation"),
)
def test_install_late_failure_restores_exact_patch_state_before_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    cfg, repository, _, venv, source_apply_calls = _idempotent_install_fixture(
        tmp_path,
        monkeypatch,
    )
    receipt_path = venv / cfg.runtime.runtime_receipt
    if failure_stage == "final_runtime":
        runtime_calls = 0

        def fail_first_runtime(_: Path) -> dict[str, object]:
            nonlocal runtime_calls
            runtime_calls += 1
            if runtime_calls == 1:
                raise RuntimeError("fixture final runtime failure")
            return _runtime_snapshot()

        monkeypatch.setattr(installer, "_runtime_snapshot", fail_first_runtime)
        message = "final runtime failure"
    elif failure_stage == "receipt_validation":
        validation_calls = 0
        validate_receipt = installer.validate_runtime_receipt

        def fail_first_validation(*args: object, **kwargs: object) -> object:
            nonlocal validation_calls
            validation_calls += 1
            if validation_calls == 1:
                raise RuntimeError("fixture receipt validation failure")
            return validate_receipt(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(
            installer,
            "validate_runtime_receipt",
            fail_first_validation,
        )
        message = "receipt validation failure"
    else:
        raise AssertionError(f"unknown failure stage: {failure_stage}")

    with pytest.raises(RuntimeError, match=message):
        install_runtime(venv, repository, rebuild_xformers=True)

    assert (repository / "target.txt").read_text(encoding="utf-8") == "before\n"
    assert not receipt_path.exists()
    journal_path = venv / ".ling-runtime-transition.json"
    assert json.loads(journal_path.read_text(encoding="utf-8"))["phase"] == (
        "recovery-required"
    )
    expected_failed_apply_count = 0 if failure_stage == "final_runtime" else 1
    assert len(source_apply_calls) == expected_failed_apply_count

    install_runtime(venv, repository, rebuild_xformers=True)

    assert receipt_path.is_file()
    assert len(source_apply_calls) == expected_failed_apply_count + 1


def test_installer_recovers_durable_transition_only_from_exact_postimages(
    tmp_path: Path,
) -> None:
    repository, patch, head, preimages, allowed_dirty = _patch_fixture(tmp_path)
    apply_verified_patch(
        repository,
        patch,
        expected_head=head,
        preimage_hashes=preimages,
        allowed_dirty_files=allowed_dirty,
    )
    venv = tmp_path / "venv"
    venv.mkdir()
    journal = venv / ".ling-runtime-transition.json"
    installer._write_json_atomic(
        journal,
        {
            "schema_version": 2,
            "phase": "patch-applied",
            "initial_patch_state": "preimage",
            "current_patch_sha256": _sha256(patch),
            "predecessor_patch_sha256": None,
            "prior_receipt_sha256": None,
            "prior_receipt_base64": None,
            "prior_package_inventory_sha256": hashlib.sha256(b"").hexdigest(),
            "prior_package_inventory": "",
            "target_plan_sha256": "1" * 64,
        },
    )

    assert installer._recover_runtime_transition(
        venv,
        repository,
        patch,
        expected_head=head,
        preimage_hashes=preimages,
        allowed_dirty_files=allowed_dirty,
        predecessor_patch=None,
        predecessor_patch_sha256=None,
        receipt_path=venv / "ling-runtime.json",
        target_plan_sha256="1" * 64,
    )

    assert (repository / "target.txt").read_text(encoding="utf-8") == "before\n"
    assert json.loads(journal.read_text(encoding="utf-8"))["phase"] == (
        "recovered-commit-forward"
    )


@pytest.mark.parametrize(
    "drift",
    (None, "target", "receipt", "inventory", "phase", "candidate"),
)
def test_installer_versioned_recovery_rolls_exact_predecessor_into_new_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    drift: str | None,
) -> None:
    repository, patch, head, preimages, allowed_dirty = _patch_fixture(tmp_path)
    apply_verified_patch(
        repository,
        patch,
        expected_head=head,
        preimage_hashes=preimages,
        allowed_dirty_files=allowed_dirty,
    )
    venv = tmp_path / "venv"
    venv.mkdir()
    receipt_path = venv / "ling-runtime.json"
    prior_receipt = b'{"prior":"receipt"}\n'
    receipt_path.write_bytes(b'{"failed":"attempt"}\n')
    receipt_path.chmod(0o600)
    inventory = "package==1\n"
    predecessor_target = "1" * 64
    predecessor_receipt = hashlib.sha256(prior_receipt).hexdigest()
    predecessor_inventory = hashlib.sha256(inventory.encode("utf-8")).hexdigest()
    journal = venv / ".ling-runtime-transition.json"
    installer._write_json_atomic(
        journal,
        {
            "schema_version": 2,
            "phase": "patch-applied" if drift == "phase" else "recovery-required",
            "initial_patch_state": "preimage",
            "current_patch_sha256": _sha256(patch),
            "predecessor_patch_sha256": None,
            "prior_receipt_sha256": predecessor_receipt,
            "prior_receipt_base64": base64.b64encode(prior_receipt).decode(
                "ascii"
            ),
            "prior_package_inventory_sha256": predecessor_inventory,
            "prior_package_inventory": inventory,
            "target_plan_sha256": predecessor_target,
        },
    )
    candidate = venv / ".ling-runtime.json.candidate"
    if drift == "candidate":
        installer._write_json_atomic(candidate, {"failed": "candidate"})
    restored: list[tuple[Path, str, bytes]] = []
    verified: list[tuple[Path, str, bytes]] = []

    def restore_recovered_packages(
        python: Path,
        prior_package_inventory: str,
        restored_receipt: bytes,
    ) -> None:
        assert journal.is_file()
        restored.append((python, prior_package_inventory, restored_receipt))

    monkeypatch.setattr(
        installer,
        "_restore_recovered_runtime_packages",
        restore_recovered_packages,
    )

    def verify_recovered_packages(
        python: Path,
        prior_package_inventory: str,
        restored_receipt: bytes,
    ) -> None:
        assert journal.is_file()
        assert receipt_path.read_bytes() == prior_receipt
        verified.append((python, prior_package_inventory, restored_receipt))

    monkeypatch.setattr(
        installer,
        "_validate_recovered_runtime_packages",
        verify_recovered_packages,
    )
    expected_target = "0" * 64 if drift == "target" else predecessor_target
    expected_receipt = (
        "0" * 64 if drift == "receipt" else predecessor_receipt
    )
    expected_inventory = (
        "0" * 64 if drift == "inventory" else predecessor_inventory
    )
    call = lambda: installer._recover_runtime_transition(
        venv,
        repository,
        patch,
        expected_head=head,
        preimage_hashes=preimages,
        allowed_dirty_files=allowed_dirty,
        predecessor_patch=None,
        predecessor_patch_sha256=None,
        receipt_path=receipt_path,
        target_plan_sha256="2" * 64,
        rollover_predecessor_target_plan_sha256=expected_target,
        rollover_predecessor_receipt_sha256=expected_receipt,
        rollover_predecessor_inventory_sha256=expected_inventory,
    )

    if drift is not None:
        message = "candidate" if drift == "candidate" else "journal identity drift"
        with pytest.raises(RuntimeError, match=message):
            call()
        assert journal.is_file()
        assert not restored
        assert not verified
        return

    assert call()
    assert (repository / "target.txt").read_text(encoding="utf-8") == "before\n"
    assert receipt_path.read_bytes() == prior_receipt
    assert not journal.exists()
    assert restored == [(venv / "bin" / "python", inventory, prior_receipt)]
    assert verified == [(venv / "bin" / "python", inventory, prior_receipt)]


@pytest.mark.parametrize(
    "drift",
    (None, "second-valid", "second-invalid", "symlink", "hardlink"),
)
def test_versioned_recovery_requires_one_secure_cached_wheel(
    tmp_path: Path,
    drift: str | None,
) -> None:
    cache = tmp_path / "cache"
    first = cache / "first" / "runtime.whl"
    first.parent.mkdir(parents=True)
    first.write_bytes(b"exact predecessor wheel")
    expected = _sha256(first)

    if drift in {"second-valid", "second-invalid"}:
        second = cache / "second" / "runtime.whl"
        second.parent.mkdir()
        second.write_bytes(
            first.read_bytes() if drift == "second-valid" else b"wrong wheel"
        )
    elif drift == "symlink":
        linked = cache / "second" / "runtime.whl"
        linked.parent.mkdir()
        linked.symlink_to(first)
    elif drift == "hardlink":
        linked = cache / "second" / "runtime.whl"
        linked.parent.mkdir()
        os.link(first, linked)

    call = lambda: installer._find_unique_verified_cached_artifact(
        cache,
        "runtime.whl",
        expected,
    )
    if drift in {None, "second-invalid"}:
        assert call() == first
    else:
        with pytest.raises(RuntimeError):
            call()


def test_versioned_recovery_stages_private_verified_wheel(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.whl"
    destination = tmp_path / "private" / "runtime.whl"
    destination.parent.mkdir(mode=0o700)
    source.write_bytes(b"exact predecessor wheel")
    expected = _sha256(source)

    installer._copy_verified_recovery_artifact(
        source,
        destination,
        expected,
    )

    metadata = os.lstat(destination)
    assert metadata.st_uid == os.getuid()
    assert metadata.st_nlink == 1
    assert metadata.st_mode & 0o777 == 0o600
    assert _sha256(destination) == expected


def test_versioned_recovery_reinstalls_exact_wheel_through_package_manager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    venv = tmp_path / "venv"
    python = venv / "bin" / "python"
    python.parent.mkdir(parents=True)
    source = tmp_path / "cached" / "runtime.whl"
    source.parent.mkdir()
    source.write_bytes(b"exact predecessor wheel")
    wheel_sha256 = _sha256(source)
    prior_inventory = "xformers==0.0.35\n"
    inventory_sha256 = hashlib.sha256(prior_inventory.encode("utf-8")).hexdigest()
    receipt = json.dumps(
        {
            "payload": {
                "xformers": {
                    "installed_files": {"digest": "f" * 64},
                }
            }
        }
    ).encode("utf-8")
    commands: list[tuple[list[str], Path]] = []

    monkeypatch.setattr(
        installer,
        "STATIC_ATTENTION_ROUND4_PREDECESSOR_INVENTORY_SHA256",
        inventory_sha256,
    )
    monkeypatch.setattr(
        installer,
        "STATIC_ATTENTION_ROUND4_PREDECESSOR_XFORMERS_INVENTORY_SHA256",
        "f" * 64,
    )
    monkeypatch.setattr(
        installer,
        "STATIC_ATTENTION_ROUND4_PREDECESSOR_XFORMERS_WHEEL_SHA256",
        wheel_sha256,
    )
    monkeypatch.setattr(
        installer,
        "STATIC_ATTENTION_ROUND4_PREDECESSOR_XFORMERS_WHEEL",
        "runtime.whl",
    )
    monkeypatch.setattr(
        installer,
        "_find_unique_verified_cached_artifact",
        lambda *_: source,
    )

    def package_install(
        command: list[str],
        *,
        cwd: Path,
        capture: bool = False,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del capture, env
        staged = Path(command[-1])
        assert staged.is_file()
        assert os.lstat(staged).st_mode & 0o777 == 0o600
        assert _sha256(staged) == wheel_sha256
        commands.append((command, cwd))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(installer, "run", package_install)

    installer._restore_recovered_runtime_packages(
        python,
        prior_inventory,
        receipt,
    )

    assert len(commands) == 1
    command, cwd = commands[0]
    assert command[:7] == [
        "uv",
        "pip",
        "install",
        "--python",
        str(python),
        "--reinstall",
        "--no-deps",
    ]
    assert Path(command[-1]).parent.parent == venv
    assert not Path(command[-1]).exists()
    assert cwd == installer.REPO_ROOT


@pytest.mark.parametrize(
    "drift",
    (None, "freeze", "runtime", "fla", "xformers", "abi", "patch"),
)
def test_versioned_recovery_validates_complete_prior_runtime_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    drift: str | None,
) -> None:
    (
        _,
        _,
        xformers_snapshot,
        receipt_path,
        _,
        _,
        installed_roots,
    ) = _runtime_receipt_fixture(tmp_path)
    restored_receipt = receipt_path.read_bytes()
    payload = json.loads(restored_receipt)["payload"]
    prior_inventory = (
        "fla-core @ file:///old/fla_core.whl\n"
        "xformers @ file:///old/xformers\n"
    )
    current_inventory = (
        "fla-core @ file:///new/fla_core.whl\n"
        "xformers @ file:///new/xformers\n"
    )
    if drift == "freeze":
        current_inventory += "unexpected==1\n"
    runtime_snapshot = dict(payload["runtime"])
    if drift == "runtime":
        runtime_snapshot["cuda_available"] = False
    current_xformers_snapshot = dict(xformers_snapshot)
    if drift == "abi":
        current_xformers_snapshot["build_cuda"] = 9999
    if drift == "fla":
        (installed_roots["fla-core"]["fla"] / "extension.so").write_bytes(
            b"drift"
        )
    if drift == "xformers":
        (installed_roots["xformers"]["xformers"] / "extension.so").write_bytes(
            b"drift"
        )
    inventories = _current_installed_inventories(installed_roots)

    monkeypatch.setattr(installer, "_runtime_snapshot", lambda _: runtime_snapshot)
    monkeypatch.setattr(
        installer,
        "_xformers_snapshot",
        lambda _: current_xformers_snapshot,
    )
    monkeypatch.setattr(
        installer,
        "_installed_inventory",
        lambda _python, distribution: inventories[distribution],
    )
    monkeypatch.setattr(
        installer,
        "_target_runtime_root",
        lambda _: tmp_path / "runtime",
    )
    expected_patch = next(iter(payload["patched_file_hashes"].values()))
    monkeypatch.setattr(
        installer,
        "_secure_runtime_file_sha256",
        lambda *_: "0" * 64 if drift == "patch" else expected_patch,
    )

    def frozen(
        command: object,
        *,
        cwd: Path,
        capture: bool = False,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del cwd, capture, env
        return subprocess.CompletedProcess(command, 0, current_inventory, "")

    monkeypatch.setattr(installer, "run", frozen)
    call = lambda: installer._validate_recovered_runtime_packages(
        tmp_path / "venv" / "bin" / "python",
        prior_inventory,
        restored_receipt,
    )
    if drift is None:
        call()
    else:
        with pytest.raises(RuntimeError, match="drift"):
            call()


def test_predecessor_transition_receipt_requires_exact_file_patch_and_provenance(
    tmp_path: Path,
) -> None:
    receipt_path = tmp_path / "ling-runtime.json"
    payload = {
        "provenance_digest": "1" * 64,
        "vllm_patch": {"patch_sha256": "2" * 64},
    }
    body = {
        "schema_version": installer.RUNTIME_RECEIPT_SCHEMA_VERSION,
        "payload": payload,
    }
    envelope = {**body, "digest": _canonical_digest(body)}
    installer._write_json_atomic(receipt_path, envelope)
    expected_receipt_sha256 = _sha256(receipt_path)

    installer._validate_predecessor_transition_receipt(
        receipt_path,
        expected_receipt_sha256=expected_receipt_sha256,
        expected_patch_sha256="2" * 64,
        expected_provenance_digest="1" * 64,
    )

    payload["provenance_digest"] = "3" * 64
    body = {
        "schema_version": installer.RUNTIME_RECEIPT_SCHEMA_VERSION,
        "payload": payload,
    }
    envelope = {**body, "digest": _canonical_digest(body)}
    installer._write_json_atomic(receipt_path, envelope)
    with pytest.raises(RuntimeError, match="predecessor provenance"):
        installer._validate_predecessor_transition_receipt(
            receipt_path,
            expected_receipt_sha256=_sha256(receipt_path),
            expected_patch_sha256="2" * 64,
            expected_provenance_digest="1" * 64,
        )


def test_xformers_source_build_receives_only_the_pinned_toolchain_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toolkit, _ = _cuda_toolkit_fixture(tmp_path)
    c_compiler, cxx_compiler = _host_compiler_fixture(tmp_path / "host")
    cfg = _config_with_host_compiler(c_compiler, cxx_compiler)
    cuda_runtime = _config_with_cuda_toolkit(toolkit).runtime
    cfg = replace(
        cfg,
        runtime=replace(
            cfg.runtime,
            cuda_toolkit_version=cuda_runtime.cuda_toolkit_version,
            cuda_nvcc_version=cuda_runtime.cuda_nvcc_version,
            cuda_toolchain_root=cuda_runtime.cuda_toolchain_root,
            cuda_toolkit_home=cuda_runtime.cuda_toolkit_home,
            cuda_toolchain_inventory_digest=(
                cuda_runtime.cuda_toolchain_inventory_digest
            ),
            cuda_toolchain_file_count=cuda_runtime.cuda_toolchain_file_count,
            cuda_toolchain_total_size=cuda_runtime.cuda_toolchain_total_size,
            cuda_toolchain_symlink_count=cuda_runtime.cuda_toolchain_symlink_count,
            cuda_toolchain_signing_key=cuda_runtime.cuda_toolchain_signing_key,
            cuda_toolchain_rpms=cuda_runtime.cuda_toolchain_rpms,
        ),
    )
    toolkit_snapshot = installer.validate_cuda_toolkit(cfg)
    compiler_snapshot = installer.validate_host_compiler(cfg)
    calls: list[tuple[tuple[str, ...], dict[str, str] | None]] = []

    def fake_run(
        command: object,
        *,
        cwd: Path,
        capture: bool = False,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del cwd, capture
        calls.append((tuple(str(part) for part in command), env))  # type: ignore[union-attr]
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(installer, "run", fake_run)
    monkeypatch.setattr(installer, "_git", lambda *a, **k: "")
    monkeypatch.setattr(
        installer,
        "validate_xformers_source",
        lambda *a, **k: {
            "commit": cfg.runtime.xformers_commit,
            "source_sha256": cfg.runtime.xformers_source_sha256,
            "submodules": dict(cfg.runtime.xformers_submodules),
        },
    )
    monkeypatch.setenv("CC", "/usr/bin/gcc")
    monkeypatch.setenv("CXX", "/usr/bin/g++")
    inherited = os.environ.copy()

    installer._build_xformers(
        Path("/venv/bin/python"),
        tmp_path,
        cfg,
        toolkit_snapshot,
        compiler_snapshot,
    )

    build_command, build_env = calls[-1]
    assert build_command[:3] == ("uv", "pip", "install")
    assert build_env == {
        **inherited,
        "CUDA_HOME": str(toolkit),
        "PATH": str(toolkit / "bin") + os.pathsep + inherited["PATH"],
        "CC": str(c_compiler),
        "CXX": str(cxx_compiler),
        "TORCH_CUDA_ARCH_LIST": "8.9",
        "XFORMERS_BUILD_TYPE": "Release",
        "BUILD_VERSION": "0.0.35",
    }
    assert all(
        "allow-unsupported-compiler" not in argument
        for argument in build_command
    )
    assert "NVCC_PREPEND_FLAGS" not in build_env
    assert "NVCC_APPEND_FLAGS" not in build_env
    assert os.environ == inherited
    assert all(env is None for _, env in calls[:-1])


def test_install_preflight_only_requires_the_active_torch_cuda_stack() -> None:
    snapshot = active_torch_snapshot(SHARED_PYTHON)

    assert snapshot == {
        "python": "3.10.16",
        "torch": "2.13.0+cu130",
        "torch_cuda": "13.0",
    }


def test_release_commit_resolution_is_exact(tmp_path: Path) -> None:
    repository, _, head, _, _ = _patch_fixture(tmp_path)
    _git(repository, "tag", "v0.0.35", head)

    short_revision = "03b91d7" if head.startswith("03b91d7") else head[:7]
    assert resolve_commit(repository, short_revision) == head
    assert resolve_commit(repository, "v0.0.35") == head
    with pytest.raises(RuntimeError, match="commit"):
        resolve_commit(repository, "0" * 7)


def test_xformers_source_authenticity_binds_tag_archive_and_submodules(
    tmp_path: Path,
) -> None:
    repository, cfg = _xformers_source_fixture(tmp_path)

    receipt = validate_xformers_source(repository, cfg)

    assert receipt == {
        "commit": cfg.runtime.xformers_commit,
        "source_sha256": cfg.runtime.xformers_source_sha256,
        "submodules": dict(cfg.runtime.xformers_submodules),
    }


@pytest.mark.parametrize(
    "drift",
    ("tag", "archive", "gitlink", "resolved_submodule"),
)
def test_xformers_source_authenticity_drift_is_fatal(
    tmp_path: Path,
    drift: str,
) -> None:
    repository, cfg = _xformers_source_fixture(tmp_path)
    if drift == "tag":
        _git(repository, "tag", "-f", "v0.0.35", "HEAD~1")
    elif drift == "archive":
        cfg = replace(
            cfg,
            runtime=replace(cfg.runtime, xformers_source_sha256="0" * 64),
        )
    elif drift == "gitlink":
        submodules = dict(cfg.runtime.xformers_submodules)
        submodules["third_party/cutlass"] = "0" * 40
        cfg = replace(
            cfg,
            runtime=replace(cfg.runtime, xformers_submodules=submodules),
        )
    elif drift == "resolved_submodule":
        submodule = repository / "third_party/cutlass"
        _git(submodule, "config", "user.name", "Ling Test")
        _git(submodule, "config", "user.email", "ling-test@example.invalid")
        (submodule / "source.txt").write_text("drift\n", encoding="utf-8")
        _git(submodule, "commit", "-q", "-am", "drift")
    else:
        raise AssertionError(f"unknown source drift: {drift}")

    with pytest.raises(RuntimeError, match="xFormers"):
        validate_xformers_source(repository, cfg)


def test_xformers_abi_snapshot_rejects_the_current_incompatible_wheel() -> None:
    cfg = load_config(CONFIG_PATH)
    incompatible = {
        "xformers_version": "0.0.35",
        "runtime_torch": "2.13.0+cu130",
        "runtime_cuda": "13.0",
        "runtime_python": "3.10.16",
        "build_torch": "2.10.0+cu128",
        "build_cuda": 1208,
        "build_python": "3.10.19",
        "extension_loaded": False,
    }

    with pytest.raises(RuntimeError, match="xFormers ABI"):
        validate_xformers_snapshot(incompatible, cfg)


def test_xformers_abi_snapshot_accepts_an_active_runtime_build() -> None:
    cfg = load_config(CONFIG_PATH)
    compatible = {
        "xformers_version": "0.0.35",
        "runtime_torch": "2.13.0+cu130",
        "runtime_cuda": "13.0",
        "runtime_python": "3.10.16",
        "build_torch": "2.13.0+cu130",
        "build_cuda": 1303,
        "build_python": "3.10.16",
        "extension_loaded": True,
    }

    validate_xformers_snapshot(compatible, cfg)


def test_installer_receipt_payload_is_json_serializable(tmp_path: Path) -> None:
    repository, patch, head, preimages, allowed_dirty = _patch_fixture(tmp_path)
    receipt = apply_verified_patch(
        repository,
        patch,
        expected_head=head,
        preimage_hashes=preimages,
        allowed_dirty_files=allowed_dirty,
    )

    assert json.loads(json.dumps(receipt))["repository_head"] == head


def test_runtime_receipt_validates_its_digest_and_current_build_state(
    tmp_path: Path,
) -> None:
    (
        cfg,
        provenance,
        xformers_snapshot,
        receipt_path,
        _,
        _,
        installed_roots,
    ) = _runtime_receipt_fixture(tmp_path)

    validate_runtime_receipt(
        cfg,
        receipt_path,
        provenance=provenance,
        xformers_snapshot=xformers_snapshot,
        installed_inventories=_current_installed_inventories(installed_roots),
        cuda_toolkit=expected_cuda_toolkit_snapshot(cfg),
        patched_file_hashes={
            cfg.runtime.torch_attention_meta_relative_path: (
                cfg.runtime.torch_attention_meta_postimage_sha256
            )
        },
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["schema_version"] == 3
    assert receipt["payload"]["static_attention_probe"]["executions"]["kda"][
        "all_finite"
    ] is True
    assert receipt["payload"]["runtime"]["packages"]["setuptools"] == "80.9.0"
    assert receipt["payload"]["host_compiler"] == _compatible_host_compiler_snapshot(
        cfg
    )
    assert receipt["payload"]["cuda_toolkit"]["version"] == "13.3.73"
    assert receipt["payload"]["cuda_toolkit"]["inventory_digest"] == (
        cfg.runtime.cuda_toolchain_inventory_digest
    )
    assert receipt["digest"] == _canonical_digest(
        {
            "schema_version": receipt["schema_version"],
            "payload": receipt["payload"],
        }
    )


@pytest.mark.parametrize("artifact", ("journal", "candidate"))
def test_validate_runtime_rejects_pending_runtime_artifacts_before_receipt_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact: str,
) -> None:
    receipt_path = tmp_path / "ling-runtime.json"
    receipt_path.write_text("{}\n", encoding="utf-8")
    cfg = load_config(CONFIG_PATH)
    cfg = replace(
        cfg,
        runtime=replace(cfg.runtime, runtime_receipt=receipt_path),
    )
    pending = (
        tmp_path / ".ling-runtime-transition.json"
        if artifact == "journal"
        else tmp_path / ".ling-runtime.json.candidate"
    )
    pending.write_text("pending\n", encoding="utf-8")
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)

    with pytest.raises(RuntimeError, match="pending runtime .* artifact"):
        ling_contract.validate_runtime(cfg, require_cuda=True)


def test_legacy_runtime_receipt_migration_adds_static_attention_binding(
    tmp_path: Path,
) -> None:
    (
        cfg,
        provenance,
        xformers_snapshot,
        receipt_path,
        _,
        _,
        installed_roots,
    ) = _runtime_receipt_fixture(tmp_path)
    legacy = json.loads(receipt_path.read_text(encoding="utf-8"))
    legacy["schema_version"] = 1
    for key in (
        "torch_attention_meta_patch",
        "static_kda_source_digest",
        "patched_file_hashes",
        "static_attention_backend",
        "static_attention_probe",
    ):
        del legacy["payload"][key]
    del legacy["payload"]["runtime"]["packages"]["setuptools"]
    legacy["digest"] = _canonical_digest(
        {
            "schema_version": legacy["schema_version"],
            "payload": legacy["payload"],
        }
    )
    receipt_path.write_text(json.dumps(legacy), encoding="utf-8")

    migrated = migrate_runtime_receipt_v1_to_v2(
        cfg,
        receipt_path,
        provenance=provenance,
        xformers_snapshot=xformers_snapshot,
        installed_inventories=_current_installed_inventories(installed_roots),
        cuda_toolkit=expected_cuda_toolkit_snapshot(cfg),
        runtime_snapshot=_runtime_snapshot(),
    )

    assert migrated["schema_version"] == 2
    assert migrated["payload"]["static_kda_source_digest"] == (
        cfg.runtime.static_kda_source_digest
    )
    assert migrated["payload"]["patched_file_hashes"] == {
        cfg.runtime.torch_attention_meta_relative_path: (
            cfg.runtime.torch_attention_meta_postimage_sha256
        )
    }


def test_schema_v2_runtime_receipt_requires_fresh_v3_reinstall(
    tmp_path: Path,
) -> None:
    (
        cfg,
        provenance,
        xformers_snapshot,
        receipt_path,
        _,
        _,
        installed_roots,
    ) = _runtime_receipt_fixture(tmp_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["schema_version"] = 2
    del receipt["payload"]["static_attention_probe"]
    receipt["digest"] = _canonical_digest(
        {
            "schema_version": receipt["schema_version"],
            "payload": receipt["payload"],
        }
    )
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(
        RuntimeError,
        match=r"schema v2.*fresh.*reinstall",
    ):
        validate_runtime_receipt(
            cfg,
            receipt_path,
            provenance=provenance,
            xformers_snapshot=xformers_snapshot,
            installed_inventories=_current_installed_inventories(installed_roots),
            cuda_toolkit=expected_cuda_toolkit_snapshot(cfg),
            patched_file_hashes={
                cfg.runtime.torch_attention_meta_relative_path: (
                    cfg.runtime.torch_attention_meta_postimage_sha256
                )
            },
        )


@pytest.mark.parametrize(
    "drift",
    (
        "envelope_digest",
        "schema",
        "schema_version_type",
        "legacy_schema_version",
        "provenance",
        "fla_hash",
        "xformers_commit",
        "xformers_archive",
        "xformers_submodule",
        "receipt_abi",
        "current_abi",
        "runtime_bool_type",
        "setuptools_version",
        "setuptools_missing",
        "setuptools_extra",
        "host_compiler",
        "cuda_toolkit_receipt",
        "cuda_toolkit_current",
        "vllm_postimage",
        "current_vllm_file",
        "vllm_head",
        "patch_sha",
        "torch_attention_meta_patch",
        "static_kda_source_digest",
        "patched_file_hashes",
        "static_attention_backend",
        "static_attention_provider",
        "current_static_source",
        "unexpected_dirty",
        "xformers_installed_file",
        "fla_installed_extra",
    ),
)
def test_runtime_receipt_or_current_state_drift_is_fatal(
    tmp_path: Path,
    drift: str,
) -> None:
    (
        cfg,
        provenance,
        xformers_snapshot,
        receipt_path,
        repository,
        patch,
        installed_roots,
    ) = _runtime_receipt_fixture(tmp_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    rehash = True
    if drift == "envelope_digest":
        receipt["digest"] = "0" * 64
        rehash = False
    elif drift == "schema":
        receipt["unexpected"] = True
        rehash = False
    elif drift == "schema_version_type":
        receipt["schema_version"] = True
    elif drift == "legacy_schema_version":
        receipt["schema_version"] = 1
    elif drift == "provenance":
        receipt["payload"]["provenance_digest"] = "0" * 64
    elif drift == "fla_hash":
        receipt["payload"]["fla_core"]["sha256"] = "0" * 64
    elif drift == "xformers_commit":
        receipt["payload"]["xformers"]["commit"] = "0" * 40
    elif drift == "xformers_archive":
        receipt["payload"]["xformers"]["source_sha256"] = "0" * 64
    elif drift == "xformers_submodule":
        receipt["payload"]["xformers"]["submodules"][
            "third_party/cutlass"
        ] = "0" * 40
    elif drift == "receipt_abi":
        receipt["payload"]["xformers_abi"]["build_torch"] = "wrong"
    elif drift == "current_abi":
        xformers_snapshot = {**xformers_snapshot, "build_cuda": 1208}
    elif drift == "runtime_bool_type":
        receipt["payload"]["runtime"]["cuda_available"] = 1
    elif drift == "setuptools_version":
        receipt["payload"]["runtime"]["packages"]["setuptools"] = "84.0.0"
    elif drift == "setuptools_missing":
        del receipt["payload"]["runtime"]["packages"]["setuptools"]
    elif drift == "setuptools_extra":
        receipt["payload"]["runtime"]["packages"]["setuptools-extra"] = "80.9.0"
    elif drift == "host_compiler":
        receipt["payload"]["host_compiler"]["cxx_version"] = "16.1.1"
    elif drift == "cuda_toolkit_receipt":
        receipt["payload"]["cuda_toolkit"]["version"] = "13.1.115"
    elif drift == "cuda_toolkit_current":
        pass
    elif drift == "vllm_postimage":
        receipt["payload"]["vllm_patch"]["postimage_sha256"][
            "target.txt"
        ] = "0" * 64
    elif drift == "current_vllm_file":
        (repository / "target.txt").write_text("changed again\n", encoding="utf-8")
    elif drift == "vllm_head":
        _git(repository, "add", "target.txt", "allowed.txt")
        _git(repository, "commit", "-q", "-m", "drift")
    elif drift == "patch_sha":
        patch.write_text(patch.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    elif drift == "torch_attention_meta_patch":
        receipt["payload"]["torch_attention_meta_patch"][
            "postimage_sha256"
        ] = "0" * 64
    elif drift == "static_kda_source_digest":
        receipt["payload"]["static_kda_source_digest"] = "0" * 64
    elif drift == "patched_file_hashes":
        receipt["payload"]["patched_file_hashes"][
            cfg.runtime.torch_attention_meta_relative_path
        ] = "0" * 64
    elif drift == "static_attention_backend":
        receipt["payload"]["static_attention_backend"][
            "kda_provider_sha256"
        ] = "0" * 64
    elif drift == "static_attention_provider":
        receipt["payload"]["static_attention_probe"]["provider"]["kda"][
            "provider"
        ]["source_files"]["fla/fixture.py"]["sha256"] = "0" * 64
    elif drift == "current_static_source":
        source = tmp_path / "current-static-kda.py"
        source.write_bytes(Path(cfg.runtime.static_kda_source).read_bytes())
        cfg = replace(
            cfg,
            runtime=replace(cfg.runtime, static_kda_source=source),
        )
        source.write_bytes(source.read_bytes() + b"\n# drift\n")
    elif drift == "unexpected_dirty":
        (repository / "surprise.txt").write_text("unexpected\n", encoding="utf-8")
    elif drift == "xformers_installed_file":
        (installed_roots["xformers"]["xformers"] / "extension.so").write_bytes(
            b"replaced-so"
        )
    elif drift == "fla_installed_extra":
        (installed_roots["fla-core"]["fla"] / "unexpected.py").write_text(
            "# unexpected\n", encoding="utf-8"
        )
    else:
        raise AssertionError(f"unknown receipt drift: {drift}")
    if rehash:
        receipt["digest"] = _canonical_digest(
            {
                "schema_version": receipt["schema_version"],
                "payload": receipt["payload"],
            }
        )
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(
        RuntimeError,
        match=(
            "runtime receipt|xFormers|vLLM|FLA|host compiler|CUDA|"
            "Torch|static|patched"
        ),
    ):
        current_cuda = expected_cuda_toolkit_snapshot(cfg)
        if drift == "cuda_toolkit_current":
            current_cuda = replace(current_cuda, version="13.1.115")
        validate_runtime_receipt(
            cfg,
            receipt_path,
            provenance=provenance,
            xformers_snapshot=xformers_snapshot,
            installed_inventories=_current_installed_inventories(installed_roots),
            cuda_toolkit=current_cuda,
            patched_file_hashes={
                cfg.runtime.torch_attention_meta_relative_path: (
                    cfg.runtime.torch_attention_meta_postimage_sha256
                )
            },
        )


def test_installed_distribution_inventory_is_exact_and_ignores_only_bytecode(
    tmp_path: Path,
) -> None:
    package = tmp_path / "xformers"
    package.mkdir()
    (package / "ops.py").write_text("OP = 1\n", encoding="utf-8")
    (package / "extension.so").write_bytes(b"extension")
    pycache = package / "__pycache__"
    pycache.mkdir()
    (pycache / "ops.cpython-310.pyc").write_bytes(b"cache")

    inventory = build_installed_distribution_inventory(
        "xformers",
        roots={"xformers": package},
    )

    assert tuple(record.path for record in inventory.files) == (
        "xformers/extension.so",
        "xformers/ops.py",
    )
    assert inventory.roots == ("xformers",)
