from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest
import tomli
from packaging.requirements import Requirement

import install_ling_runtime as installer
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

    def patch_preflight(*args: object, **kwargs: object) -> dict[str, object]:
        del args, kwargs
        events.append("patch")
        return {}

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
    monkeypatch.setattr(installer, "_patch_preflight", lambda *a, **k: {})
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
    monkeypatch.setattr(installer, "_patch_preflight", lambda *a, **k: {})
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
    monkeypatch.setattr(installer, "_patch_preflight", lambda *a, **k: {})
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


@pytest.mark.parametrize(
    "failure_stage",
    ("final_runtime", "receipt_publication"),
)
def test_install_retry_recovers_after_patch_before_receipt_exists(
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
    elif failure_stage == "receipt_publication":
        publication_calls = 0
        write_json_atomic = installer._write_json_atomic

        def fail_first_publication(
            path: Path,
            payload: dict[str, object],
        ) -> None:
            nonlocal publication_calls
            publication_calls += 1
            if publication_calls == 1:
                raise RuntimeError("fixture receipt publication failure")
            write_json_atomic(path, payload)

        monkeypatch.setattr(
            installer,
            "_write_json_atomic",
            fail_first_publication,
        )
        message = "receipt publication failure"
    else:
        raise AssertionError(f"unknown failure stage: {failure_stage}")

    with pytest.raises(RuntimeError, match=message):
        install_runtime(venv, repository, rebuild_xformers=True)

    assert (repository / "target.txt").read_text(encoding="utf-8") == "after\n"
    assert not receipt_path.exists()
    assert len(source_apply_calls) == 1

    install_runtime(venv, repository, rebuild_xformers=True)

    assert receipt_path.is_file()
    assert len(source_apply_calls) == 1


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
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["schema_version"] == 2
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
        match="runtime receipt|xFormers|vLLM|FLA|host compiler|CUDA",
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
