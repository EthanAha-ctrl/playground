from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import tomli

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
    validate_xformers_snapshot,
    verify_signed_commit,
)
from ling_contract import load_config


CONFIG_PATH = Path("configs/ling_router_distillation.json")
SHARED_PYTHON = Path("/mnt/s8t/scratch-up-llm/playground/.venv/bin/python")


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


def test_runtime_pins_are_exact() -> None:
    assert FLA_WHEEL == "fla_core-0.5.2-py3-none-any.whl"
    assert (
        FLA_SHA256
        == "5e830c85bad3d0d34677f98ac7074d08687a3756f0f0499d95ceb96eb6920761"
    )
    assert REQUIRED == {
        "torch": "2.13.0+cu130",
        "transformers": "5.15.0",
        "triton": "3.7.1",
        "fla-core": "0.5.2",
        "xformers": "0.0.35",
        "safetensors": "0.8.0",
    }
    assert XFORMERS_VERSION == "0.0.35"
    assert XFORMERS_COMMIT == "03b91d7"
    assert VLLM_COMMIT == "ba1cdcfcf05f581d1f58cc911644fed62317c8c6"


def test_project_metadata_uses_pins_without_bypassing_custom_installers() -> None:
    payload = tomli.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    dependencies = set(payload["project"]["dependencies"])

    assert {
        "transformers==5.15.0",
        "triton==3.7.1",
        "safetensors==0.8.0",
        "pyarrow==24.0.0",
        "tensorboard==2.20.0",
        "pytest==8.4.2",
    } <= dependencies
    assert not any(
        dependency.split("=", 1)[0].lower()
        in {"torch", "vllm", "xformers", "fla-core"}
        for dependency in dependencies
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


def test_unsigned_release_commit_is_fatal(tmp_path: Path) -> None:
    repository, _, head, _, _ = _patch_fixture(tmp_path)

    with pytest.raises(subprocess.CalledProcessError):
        verify_signed_commit(repository, head)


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
        "build_cuda": 1300,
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
