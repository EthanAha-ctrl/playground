from __future__ import annotations

import hashlib
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

import install_ling_cuda_toolkit as cuda_installer
from ling_contract import build_cuda_toolchain_inventory, load_config


CONFIG_PATH = Path("configs/ling_router_distillation.json")


def _fake_bootstrap_contract(tmp_path: Path):
    cfg = load_config(CONFIG_PATH)
    target = tmp_path / "cache" / "cuda-13.3.73"
    target.parent.mkdir(parents=True)
    reference = tmp_path / "reference"
    toolkit = reference / "usr/local/cuda-13.3"
    binary_directory = toolkit / "bin"
    binary_directory.mkdir(parents=True)
    host_cxx = tmp_path / "host/usr/bin/g++-15"
    host_cxx.parent.mkdir(parents=True)
    host_cxx.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    host_cxx.chmod(0o755)
    nvcc = binary_directory / "nvcc"
    nvcc.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        "if test \"${1:-}\" = '--version'; then\n"
        "  printf '%s\\n' 'Cuda compilation tools, release 13.3, V13.3.73'\n"
        "  exit 0\n"
        "fi\n"
        f"test \"$3\" = {str(host_cxx)!r}\n"
        "test \"$4\" = '-arch=sm_89'\n"
        "source_path=$5\n"
        "test \"$6\" = '-o'\n"
        "output_path=$7\n"
        "grep -q '__global__' \"$source_path\"\n"
        "grep -q 'cuda_runtime.h' \"$source_path\"\n"
        "if grep -q 'ling-cuda133-ok' \"$source_path\"; then\n"
        "  printf '%s\\n' '#!/bin/sh' \"printf '%s\\\\n' 'ling-cuda133-ok'\" > \"$output_path\"\n"
        "else\n"
        "  printf '%s\\n' '#!/bin/sh' 'exit 0' > \"$output_path\"\n"
        "fi\n"
        "chmod 755 \"$output_path\"\n",
        encoding="utf-8",
    )
    nvcc.chmod(0o755)

    source_payloads: dict[str, bytes] = {
        "73CD9B30.pub": b"fixture NVIDIA key\n",
    }
    rpms: dict[str, dict[str, str]] = {}
    for index in range(19):
        key = f"cuda-component-{index:02d}"
        filename = f"cuda-component-{index:02d}-13.3.73-1.x86_64.rpm"
        payload = f"fixture RPM {index:02d}\n".encode("ascii")
        source_payloads[filename] = payload
        rpms[key] = {
            "filename": filename,
            "url": (
                "https://developer.download.nvidia.com/compute/cuda/repos/"
                f"fedora44/x86_64/{filename}"
            ),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    key = {
        "filename": "73CD9B30.pub",
        "url": (
            "https://developer.download.nvidia.com/compute/cuda/repos/"
            "fedora44/x86_64/73CD9B30.pub"
        ),
        "sha256": hashlib.sha256(source_payloads["73CD9B30.pub"]).hexdigest(),
        "fingerprint": "129994480ec63d2789bc98e490dfed2f73cd9b30",
        "rpm_key_id": "90dfed2f73cd9b30",
    }
    sources = reference / "sources"
    sources.mkdir()
    for filename, payload in source_payloads.items():
        (sources / filename).write_bytes(payload)
    inventory = build_cuda_toolchain_inventory(reference)
    cfg = replace(
        cfg,
        runtime=replace(
            cfg.runtime,
            cuda_toolchain_root=target,
            cuda_toolkit_home=target / "usr/local/cuda-13.3",
            cuda_toolchain_inventory_digest=inventory.digest,
            cuda_toolchain_file_count=inventory.file_count,
            cuda_toolchain_total_size=inventory.total_size,
            cuda_toolchain_symlink_count=inventory.symlink_count,
            cuda_toolchain_signing_key=key,
            cuda_toolchain_rpms=rpms,
            host_cxx_compiler=host_cxx,
        ),
    )
    return cfg, reference, source_payloads


def test_cpio_member_validation_rejects_absolute_parent_and_empty_paths() -> None:
    cuda_installer._validate_cpio_members(
        ("./usr/local/cuda-13.3/bin/nvcc", "usr/local/cuda-13.3/include/a.h")
    )
    for member in ("/etc/passwd", "../escape", "usr/../../escape", ""):
        with pytest.raises(RuntimeError, match="cpio|archive"):
            cuda_installer._validate_cpio_members((member,))


def test_signature_verification_uses_isolated_rpmdb_and_exact_imported_key(
    tmp_path: Path,
) -> None:
    log = tmp_path / "rpm.log"
    real_tool = tmp_path / "rpm-tool-real"
    rpm_alias = tmp_path / "rpm"
    rpmkeys_alias = tmp_path / "rpmkeys"
    real_tool.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        f"printf '%s\\n' \"$0 $*\" >> {str(log)!r}\n"
        "case \"$*\" in\n"
        "  *' --initdb') exit 0 ;;\n"
        "  *' --import '*) exit 0 ;;\n"
        "  *' --list') printf '%s\\n' '129994480EC63D2789BC98E490DFED2F73CD9B30 NVIDIA public key'; exit 0 ;;\n"
        "  *' -Kv '*) printf '%s\\n' 'Header OpenPGP V4 RSA/SHA512 signature, key fingerprint: 129994480ec63d2789bc98e490dfed2f73cd9b30: OK' 'Header SHA256 digest: OK' 'Payload SHA256 digest: OK'; exit 0 ;;\n"
        "  *' -qp --qf '*) printf '%s\\n' 'RSA/SHA512, fixture, Key ID 90dfed2f73cd9b30'; exit 0 ;;\n"
        "esac\n"
        "exit 71\n",
        encoding="utf-8",
    )
    real_tool.chmod(0o755)
    rpm_alias.symlink_to(real_tool.name)
    rpmkeys_alias.symlink_to(real_tool.name)
    key = tmp_path / "73CD9B30.pub"
    key.write_bytes(b"fixture key\n")
    rpm = tmp_path / "component.rpm"
    rpm.write_bytes(b"fixture rpm\n")
    rpmdb = tmp_path / "rpmdb"
    rpmdb.mkdir()

    cuda_installer._verify_rpm_signatures(
        key,
        (rpm,),
        rpm_tool=rpm_alias,
        rpmkeys_tool=rpmkeys_alias,
        rpmdb=rpmdb,
        expected_fingerprint="129994480ec63d2789bc98e490dfed2f73cd9b30",
        expected_key_id="90dfed2f73cd9b30",
    )

    records = log.read_text(encoding="utf-8").splitlines()
    assert len(records) == 5
    assert all(str(rpmdb) in record for record in records)
    assert all(
        record.startswith((str(rpm_alias), str(rpmkeys_alias)))
        for record in records
    )


def test_bootstrap_downloads_verifies_smokes_and_atomically_reuses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, reference, source_payloads = _fake_bootstrap_contract(tmp_path)
    events: list[str] = []
    monkeypatch.setattr(
        cuda_installer,
        "_resolve_required_tools",
        lambda: {
            "rpm": Path("/fixture/rpm"),
            "rpmkeys": Path("/fixture/rpmkeys"),
            "rpm2cpio": Path("/fixture/rpm2cpio"),
            "cpio": Path("/fixture/cpio"),
        },
    )

    def download(url: str, destination: Path) -> None:
        del url
        events.append(f"download:{destination.name}")
        destination.write_bytes(source_payloads[destination.name])

    def signatures(
        key: Path,
        rpms: tuple[Path, ...],
        **_: object,
    ) -> None:
        assert key.name == "73CD9B30.pub"
        assert len(rpms) == 19
        events.append("signatures")

    extracted = False

    def extract(rpm: Path, root: Path, tools: object) -> None:
        nonlocal extracted
        del rpm, tools
        if not extracted:
            shutil.copytree(reference / "usr", root / "usr")
            extracted = True
        events.append("extract")

    monkeypatch.setattr(cuda_installer, "_download_to", download)
    monkeypatch.setattr(cuda_installer, "_verify_rpm_signatures", signatures)
    monkeypatch.setattr(cuda_installer, "_extract_rpm", extract)

    snapshot = cuda_installer.bootstrap_cuda_toolkit(cfg)

    assert snapshot.toolchain_root == cfg.runtime.cuda_toolchain_root
    assert snapshot.version == "13.3.73"
    assert events[:21] == [
        *[f"download:{name}" for name in source_payloads],
        "signatures",
    ]
    assert events[21:] == ["extract"] * 19
    assert cfg.runtime.cuda_toolchain_root.is_dir()
    assert not cfg.runtime.cuda_toolchain_root.is_symlink()

    monkeypatch.setattr(
        cuda_installer,
        "_download_to",
        lambda *_: pytest.fail("exact existing CUDA toolchain was downloaded again"),
    )
    assert cuda_installer.bootstrap_cuda_toolkit(cfg) == snapshot


@pytest.mark.parametrize("failure", ("hash", "signature", "inventory"))
def test_bootstrap_failure_never_publishes_a_partial_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    cfg, reference, source_payloads = _fake_bootstrap_contract(tmp_path)
    monkeypatch.setattr(
        cuda_installer,
        "_resolve_required_tools",
        lambda: {
            "rpm": Path("/fixture/rpm"),
            "rpmkeys": Path("/fixture/rpmkeys"),
            "rpm2cpio": Path("/fixture/rpm2cpio"),
            "cpio": Path("/fixture/cpio"),
        },
    )

    def download(url: str, destination: Path) -> None:
        del url
        payload = source_payloads[destination.name]
        if failure == "hash" and destination.suffix == ".rpm":
            payload += b"drift"
        destination.write_bytes(payload)

    def signatures(*_: object, **__: object) -> None:
        if failure == "signature":
            raise RuntimeError("CUDA RPM signature drift")

    extracted = False

    def extract(rpm: Path, root: Path, tools: object) -> None:
        nonlocal extracted
        del rpm, tools
        if not extracted:
            shutil.copytree(reference / "usr", root / "usr")
            extracted = True
        if failure == "inventory":
            (root / "unexpected").write_bytes(b"drift")

    monkeypatch.setattr(cuda_installer, "_download_to", download)
    monkeypatch.setattr(cuda_installer, "_verify_rpm_signatures", signatures)
    monkeypatch.setattr(cuda_installer, "_extract_rpm", extract)

    with pytest.raises(RuntimeError, match="SHA256|signature|inventory"):
        cuda_installer.bootstrap_cuda_toolkit(cfg)

    assert not cfg.runtime.cuda_toolchain_root.exists()


def test_existing_cuda_toolchain_drift_is_fatal_without_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, reference, _ = _fake_bootstrap_contract(tmp_path)
    shutil.copytree(reference, cfg.runtime.cuda_toolchain_root)
    (cfg.runtime.cuda_toolkit_home / "bin/nvcc").write_bytes(b"drift\n")
    downloaded = False

    def download(*_: object) -> None:
        nonlocal downloaded
        downloaded = True

    monkeypatch.setattr(cuda_installer, "_download_to", download)

    with pytest.raises(RuntimeError, match="inventory drift"):
        cuda_installer.bootstrap_cuda_toolkit(cfg)
    assert downloaded is False
