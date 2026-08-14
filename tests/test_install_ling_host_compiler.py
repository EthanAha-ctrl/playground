from __future__ import annotations

import os
import hashlib
import importlib
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

import ling_contract


CONFIG_PATH = Path("configs/ling_router_distillation.json")


def test_host_toolchain_inventory_binds_regular_files_and_relative_symlinks(
    tmp_path: Path,
) -> None:
    root = tmp_path / "gcc15"
    (root / "usr/bin").mkdir(parents=True)
    (root / "usr/bin/gcc-15").write_bytes(b"gcc fixture\n")
    (root / "usr/bin/g++-15").write_bytes(b"g++ fixture\n")
    (root / "usr/bin/c++-15").symlink_to("g++-15")

    inventory = ling_contract.build_host_toolchain_inventory(root)

    assert tuple(
        (record.path, record.size, record.sha256) for record in inventory.files
    ) == (
        (
            "usr/bin/g++-15",
            12,
            "8f850becfbf9793131c3bd948ec161d48e7a326793754c7d7240e64a64550911",
        ),
        (
            "usr/bin/gcc-15",
            12,
            "afe6f1ed30cc5ec6c587028e346d90d2c66b48cbfd01d6e4e70d9c6dff938188",
        ),
    )
    assert tuple(
        (record.path, record.target) for record in inventory.symlinks
    ) == (("usr/bin/c++-15", "g++-15"),)
    assert inventory.file_count == 2
    assert inventory.total_size == 24
    assert inventory.symlink_count == 1
    assert len(inventory.digest) == 64


@pytest.mark.parametrize(
    "unsafe_kind",
    ("root_symlink", "absolute", "broken", "escaping", "fifo"),
)
def test_host_toolchain_inventory_rejects_unsafe_tree_entries(
    tmp_path: Path,
    unsafe_kind: str,
) -> None:
    real_root = tmp_path / "real"
    (real_root / "usr/bin").mkdir(parents=True)
    (real_root / "usr/bin/gcc-15").write_bytes(b"compiler\n")
    root = real_root
    if unsafe_kind == "root_symlink":
        root = tmp_path / "root-link"
        root.symlink_to(real_root, target_is_directory=True)
    elif unsafe_kind == "absolute":
        (root / "usr/bin/link").symlink_to(root / "usr/bin/gcc-15")
    elif unsafe_kind == "broken":
        (root / "usr/bin/link").symlink_to("missing")
    elif unsafe_kind == "escaping":
        outside = tmp_path / "outside"
        outside.write_bytes(b"outside\n")
        (root / "usr/bin/link").symlink_to("../../../outside")
    elif unsafe_kind == "fifo":
        os.mkfifo(root / "usr/bin/fifo")
    else:
        raise AssertionError(f"unknown unsafe kind: {unsafe_kind}")

    with pytest.raises(RuntimeError, match="toolchain|symlink|file type"):
        ling_contract.build_host_toolchain_inventory(root)


def _fake_compiler(path: Path, *, cxx: bool) -> None:
    compile_branch = ""
    if cxx:
        compile_branch = (
            "output=''\n"
            "while test \"$#\" -gt 0; do\n"
            "  if test \"$1\" = '-o'; then shift; output=\"$1\"; fi\n"
            "  shift\n"
            "done\n"
            "test -n \"$output\"\n"
            "printf '#!/bin/sh\\nprintf \\\"ling-gcc15-ok\\\\n\\\"\\n' > \"$output\"\n"
            "chmod 755 \"$output\"\n"
        )
    path.write_text(
        "#!/bin/sh\n"
        "if test \"$1\" = '-dumpfullversion'; then\n"
        "  test \"$2\" = '-dumpversion'\n"
        "  printf '15.3.1\\n'\n"
        "  exit 0\n"
        "fi\n"
        + compile_branch,
        encoding="utf-8",
    )
    path.chmod(0o755)


def _fake_bootstrap_contract(tmp_path: Path):
    target = tmp_path / "published" / "gcc15-15.3.1"
    target.parent.mkdir()
    reference = tmp_path / "reference"
    (reference / "usr/bin").mkdir(parents=True)
    (reference / "sources").mkdir()
    _fake_compiler(reference / "usr/bin/gcc-15", cxx=False)
    _fake_compiler(reference / "usr/bin/g++-15", cxx=True)
    rpm_bytes = {
        "gcc15-15.3.1-1.fc44.x86_64.rpm": b"signed gcc rpm fixture\n",
        "gcc15-c++-15.3.1-1.fc44.x86_64.rpm": b"signed g++ rpm fixture\n",
    }
    for filename, payload in rpm_bytes.items():
        (reference / "sources" / filename).write_bytes(payload)
    inventory = ling_contract.build_host_toolchain_inventory(reference)
    rpms = {
        "gcc15": {
            "filename": "gcc15-15.3.1-1.fc44.x86_64.rpm",
            "url": (
                "https://kojipkgs.fedoraproject.org/packages/gcc15/15.3.1/"
                "1.fc44/x86_64/gcc15-15.3.1-1.fc44.x86_64.rpm"
            ),
            "sha256": hashlib.sha256(
                rpm_bytes["gcc15-15.3.1-1.fc44.x86_64.rpm"]
            ).hexdigest(),
        },
        "gcc15-c++": {
            "filename": "gcc15-c++-15.3.1-1.fc44.x86_64.rpm",
            "url": (
                "https://kojipkgs.fedoraproject.org/packages/gcc15/15.3.1/"
                "1.fc44/x86_64/gcc15-c++-15.3.1-1.fc44.x86_64.rpm"
            ),
            "sha256": hashlib.sha256(
                rpm_bytes["gcc15-c++-15.3.1-1.fc44.x86_64.rpm"]
            ).hexdigest(),
        },
    }
    cfg = ling_contract.load_config(CONFIG_PATH)
    cfg = replace(
        cfg,
        runtime=replace(
            cfg.runtime,
            host_toolchain_root=target,
            host_c_compiler=target / "usr/bin/gcc-15",
            host_cxx_compiler=target / "usr/bin/g++-15",
            host_toolchain_inventory_digest=inventory.digest,
            host_toolchain_file_count=inventory.file_count,
            host_toolchain_total_size=inventory.total_size,
            host_toolchain_symlink_count=inventory.symlink_count,
            host_toolchain_signing_fingerprint=(
                "36f612dcf27f7d1a48a835e4dbfcf71c6d9f90a6"
            ),
            host_toolchain_rpms=rpms,
        ),
    )
    return cfg, reference, rpm_bytes


def test_rootless_bootstrap_verifies_extracts_smokes_and_publishes_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compiler_installer = importlib.import_module("install_ling_host_compiler")
    cfg, reference, rpm_bytes = _fake_bootstrap_contract(tmp_path)
    events: list[str] = []

    monkeypatch.setattr(
        compiler_installer,
        "_resolve_required_tools",
        lambda: {
            "rpmkeys": Path("/fixture/rpmkeys"),
            "rpm2cpio": Path("/fixture/rpm2cpio"),
            "cpio": Path("/fixture/cpio"),
        },
    )

    def download(url: str, destination: Path) -> None:
        events.append(f"download:{destination.name}")
        filename = url.rsplit("/", 1)[-1]
        destination.write_bytes(rpm_bytes[filename])

    def verify(rpm: Path, fingerprint: str, rpmkeys: Path) -> None:
        assert fingerprint == "36f612dcf27f7d1a48a835e4dbfcf71c6d9f90a6"
        assert rpmkeys == Path("/fixture/rpmkeys")
        events.append(f"verify:{rpm.name}")

    def extract(rpm: Path, root: Path, tools: object) -> None:
        del tools
        events.append(f"extract:{rpm.name}")
        (root / "usr/bin").mkdir(parents=True, exist_ok=True)
        if rpm.name.startswith("gcc15-c++"):
            shutil.copy2(
                reference / "usr/bin/g++-15",
                root / "usr/bin/g++-15",
            )
        else:
            shutil.copy2(
                reference / "usr/bin/gcc-15",
                root / "usr/bin/gcc-15",
            )

    monkeypatch.setattr(compiler_installer, "_download_to", download)
    monkeypatch.setattr(compiler_installer, "_verify_rpm_signature", verify)
    monkeypatch.setattr(compiler_installer, "_extract_rpm", extract)

    snapshot = compiler_installer.bootstrap_host_compiler(cfg)

    assert snapshot == ling_contract.expected_host_compiler_snapshot(cfg)
    assert cfg.runtime.host_toolchain_root.is_dir()
    assert not cfg.runtime.host_toolchain_root.is_symlink()
    assert events == [
        "download:gcc15-15.3.1-1.fc44.x86_64.rpm",
        "verify:gcc15-15.3.1-1.fc44.x86_64.rpm",
        "download:gcc15-c++-15.3.1-1.fc44.x86_64.rpm",
        "verify:gcc15-c++-15.3.1-1.fc44.x86_64.rpm",
        "extract:gcc15-15.3.1-1.fc44.x86_64.rpm",
        "extract:gcc15-c++-15.3.1-1.fc44.x86_64.rpm",
    ]

    monkeypatch.setattr(
        compiler_installer,
        "_download_to",
        lambda *_: (_ for _ in ()).throw(AssertionError("unexpected network")),
    )
    assert compiler_installer.bootstrap_host_compiler(cfg) == snapshot


def test_rootless_bootstrap_fails_before_network_when_tools_are_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compiler_installer = importlib.import_module("install_ling_host_compiler")
    cfg, _, _ = _fake_bootstrap_contract(tmp_path)
    downloaded = False

    def missing_tools() -> object:
        raise RuntimeError("required bootstrap tool is missing: rpmkeys")

    def download(*_: object) -> None:
        nonlocal downloaded
        downloaded = True

    monkeypatch.setattr(compiler_installer, "_resolve_required_tools", missing_tools)
    monkeypatch.setattr(compiler_installer, "_download_to", download)

    with pytest.raises(RuntimeError, match="bootstrap tool"):
        compiler_installer.bootstrap_host_compiler(cfg)
    assert downloaded is False
    assert not cfg.runtime.host_toolchain_root.exists()


def test_required_tools_validate_a_safe_symlink_but_preserve_its_argv0_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compiler_installer = importlib.import_module("install_ling_host_compiler")
    binary_directory = tmp_path / "bin"
    binary_directory.mkdir()
    resolved_paths: dict[str, Path] = {}
    advertised_paths: dict[str, Path] = {}
    for name in ("rpmkeys", "rpm2cpio", "cpio"):
        executable = binary_directory / f"{name}-real"
        executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        executable.chmod(0o755)
        resolved_paths[name] = executable
        advertised_paths[name] = executable
    symlink = binary_directory / "rpm2cpio"
    symlink.symlink_to(resolved_paths["rpm2cpio"].name)
    advertised_paths["rpm2cpio"] = symlink
    monkeypatch.setattr(
        compiler_installer.shutil,
        "which",
        lambda name: str(advertised_paths[name]),
    )

    tools = compiler_installer._resolve_required_tools()

    assert tools == advertised_paths
    assert tools["rpm2cpio"].is_symlink()
    assert tools["rpm2cpio"].resolve(strict=True) == resolved_paths["rpm2cpio"]


def test_rootless_bootstrap_never_publishes_failed_signature_or_existing_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compiler_installer = importlib.import_module("install_ling_host_compiler")
    cfg, _, rpm_bytes = _fake_bootstrap_contract(tmp_path)
    monkeypatch.setattr(
        compiler_installer,
        "_resolve_required_tools",
        lambda: {
            "rpmkeys": Path("/fixture/rpmkeys"),
            "rpm2cpio": Path("/fixture/rpm2cpio"),
            "cpio": Path("/fixture/cpio"),
        },
    )
    monkeypatch.setattr(
        compiler_installer,
        "_download_to",
        lambda url, destination: destination.write_bytes(
            rpm_bytes[url.rsplit("/", 1)[-1]]
        ),
    )
    monkeypatch.setattr(
        compiler_installer,
        "_verify_rpm_signature",
        lambda *_: (_ for _ in ()).throw(RuntimeError("signature fingerprint drift")),
    )

    with pytest.raises(RuntimeError, match="signature fingerprint"):
        compiler_installer.bootstrap_host_compiler(cfg)
    assert not cfg.runtime.host_toolchain_root.exists()

    shutil.copytree(tmp_path / "reference", cfg.runtime.host_toolchain_root)
    (cfg.runtime.host_toolchain_root / "usr/bin/gcc-15").write_bytes(b"drift\n")
    with pytest.raises(RuntimeError, match="inventory drift"):
        compiler_installer.bootstrap_host_compiler(cfg)
