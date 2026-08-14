from __future__ import annotations

import hashlib
import shlex
import shutil
import stat
import subprocess
import tempfile
import traceback
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import install_ling_cuda_toolkit as cuda_installer
from ling_contract import build_cuda_toolchain_inventory, load_config


CONFIG_PATH = Path("configs/ling_router_distillation.json")
FEDORA_44_TEST_KEY = Path(__file__).resolve().parent / "fixtures/fedora-44-primary.pub"
FEDORA_44_TEST_KEY_FINGERPRINT = "36f612dcf27f7d1a48a835e4dbfcf71c6d9f90a6"


def _newc_archive(
    members: tuple[tuple[str, int, bytes, int, int], ...],
    *,
    include_trailer: bool = True,
) -> bytes:
    archive = bytearray()

    def append_member(
        name: str,
        mode: int,
        data: bytes,
        inode: int,
        links: int,
    ) -> None:
        name_bytes = name.encode("utf-8") + b"\x00"
        fields = (
            inode,
            mode,
            0,
            0,
            links,
            0,
            len(data),
            0,
            0,
            0,
            0,
            len(name_bytes),
            0,
        )
        archive.extend(b"070701")
        archive.extend(b"".join(f"{field:08x}".encode("ascii") for field in fields))
        archive.extend(name_bytes)
        archive.extend(b"\x00" * (-len(archive) % 4))
        archive.extend(data)
        archive.extend(b"\x00" * (-len(archive) % 4))

    for member in members:
        append_member(*member)
    if include_trailer:
        append_member("TRAILER!!!", 0, b"", 0, 1)
        archive.extend(b"\x00" * (-len(archive) % 512))
    return bytes(archive)


def _extract_fixture_archive(
    tmp_path: Path,
    stage: Path,
    archive_bytes: bytes,
    *,
    label: str,
    directory_modes: dict[tuple[str, ...], int] | None = None,
) -> None:
    cat_name = shutil.which("cat")
    cpio_name = shutil.which("cpio")
    if cat_name is None or cpio_name is None:
        pytest.fail("real cat and cpio are required for the rpm2cpio fixture")
    archive = tmp_path / f"{label}.newc"
    archive.write_bytes(archive_bytes)
    rpm = tmp_path / f"{label}.rpm"
    rpm.write_bytes(b"fixture rpm\n")
    rpm2cpio = tmp_path / f"rpm2cpio-{label}"
    rpm2cpio.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        f"exec {shlex.quote(cat_name)} {shlex.quote(str(archive))}\n",
        encoding="utf-8",
    )
    rpm2cpio.chmod(0o755)
    kwargs = {} if directory_modes is None else {"directory_modes": directory_modes}
    cuda_installer._extract_rpm(
        rpm,
        stage,
        {"rpm2cpio": rpm2cpio, "cpio": Path(cpio_name)},
        **kwargs,
    )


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


def _accept_fixture_host_compiler(
    monkeypatch: pytest.MonkeyPatch,
    cfg: object,
    host_cxx: Path,
) -> None:
    monkeypatch.setattr(
        cuda_installer,
        "validate_host_compiler",
        lambda observed: (
            SimpleNamespace(cxx_compiler=host_cxx)
            if observed is cfg
            else pytest.fail("bootstrap validated the wrong host compiler config")
        ),
    )


def test_run_capture_reports_real_nonzero_stdout_stderr_and_exit_code(
    tmp_path: Path,
) -> None:
    command = tmp_path / "fail-with-diagnostics"
    command.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' 'visible stdout diagnostic'\n"
        "printf '%s\\n' 'visible stderr diagnostic' >&2\n"
        "exit 37\n",
        encoding="utf-8",
    )
    command.chmod(0o755)

    with pytest.raises(RuntimeError) as captured:
        cuda_installer._run_capture((command,), cwd=tmp_path)

    message = str(captured.value)
    assert "exit status 37" in message
    assert "visible stdout diagnostic" in message
    assert "visible stderr diagnostic" in message


def test_run_capture_replaces_invalid_diagnostic_bytes_without_echoing_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_input = b"unrelated-input-secret"

    def fail(*_: object, **__: object) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.CalledProcessError(
            255,
            ["rpm", "--initdb"],
            output=b"rpm stdout \xff\n",
            stderr=b"rpm stderr \xfe\n",
        )

    monkeypatch.setattr(subprocess, "run", fail)

    with pytest.raises(RuntimeError) as captured:
        cuda_installer._run_capture(
            ("rpm", "--initdb"),
            cwd=tmp_path,
            input_bytes=secret_input,
        )

    message = str(captured.value)
    assert "exit status 255" in message
    assert "rpm stdout �" in message
    assert "rpm stderr �" in message
    assert secret_input.decode("ascii") not in message


def test_run_capture_oserror_reports_errno_without_missing_executable_path(
    tmp_path: Path,
) -> None:
    missing_executable = tmp_path / "private-missing-rpm-executable"

    with pytest.raises(RuntimeError) as captured:
        cuda_installer._run_capture((missing_executable, "--initdb"), cwd=tmp_path)

    message = str(captured.value)
    formatted = "".join(
        traceback.format_exception(captured.type, captured.value, captured.tb)
    )
    assert "errno 2" in message.lower()
    assert "No such file or directory" in message
    assert str(missing_executable) not in message
    assert str(missing_executable) not in formatted


def test_run_capture_oserror_never_leaks_nonexistent_secret_cwd(
    tmp_path: Path,
) -> None:
    true_name = shutil.which("true")
    if true_name is None:
        pytest.fail("real true executable is required for the cwd leak regression")
    secret_cwd = tmp_path / "private-secret-cwd-must-not-leak"

    with pytest.raises(RuntimeError) as captured:
        cuda_installer._run_capture((true_name,), cwd=secret_cwd)

    message = str(captured.value)
    formatted = "".join(
        traceback.format_exception(captured.type, captured.value, captured.tb)
    )
    assert "errno 2" in message.lower()
    assert "No such file or directory" in message
    assert str(secret_cwd) not in message
    assert str(secret_cwd) not in formatted


@pytest.mark.parametrize(
    "member_name",
    (
        "/absolute",
        "../escape",
        "usr/../../escape",
        "usr//noncanonical",
        "././noncanonical",
    ),
)
def test_extract_rpm_rejects_unsafe_newc_member_paths(
    tmp_path: Path,
    member_name: str,
) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    archive = _newc_archive(
        ((member_name, stat.S_IFREG | 0o644, b"payload", 1, 1),)
    )

    with pytest.raises(RuntimeError, match="path|unsafe|canonical"):
        _extract_fixture_archive(
            tmp_path,
            stage,
            archive,
            label="unsafe-member",
        )

    assert tuple(stage.iterdir()) == ()


def test_extract_rpm_rejects_real_cpio_symlink_ancestor_escape(
    tmp_path: Path,
) -> None:
    cpio_name = shutil.which("cpio")
    cat_name = shutil.which("cat")
    if cpio_name is None or cat_name is None:
        pytest.fail("real cpio and cat are required for the extraction regression")

    payload_root = tmp_path / "payload"
    payload = payload_root / "usr/link/pwn"
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b"escaped\n")
    archive = tmp_path / "payload.newc"
    with archive.open("wb") as output:
        subprocess.run(
            [cpio_name, "-o", "-H", "newc", "--quiet"],
            cwd=payload_root,
            input=b"usr/link/pwn\n",
            stdout=output,
            check=True,
        )

    rpm = tmp_path / "component.rpm"
    rpm.write_bytes(b"fixture rpm\n")
    rpm2cpio = tmp_path / "rpm2cpio"
    rpm2cpio.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        f"exec {shlex.quote(cat_name)} {shlex.quote(str(archive))}\n",
        encoding="utf-8",
    )
    rpm2cpio.chmod(0o755)

    stage = tmp_path / "stage"
    outside = tmp_path / "outside"
    (stage / "usr").mkdir(parents=True)
    outside.mkdir()
    (stage / "usr/link").symlink_to("../../outside")

    with pytest.raises(RuntimeError, match="symlink|unsafe|escape"):
        cuda_installer._extract_rpm(
            rpm,
            stage,
            {"rpm2cpio": rpm2cpio, "cpio": Path(cpio_name)},
        )

    assert not (outside / "pwn").exists()


@pytest.mark.parametrize("target", ("../../outside", "/absolute/outside"))
def test_extract_rpm_rejects_escaping_symlink_member(
    tmp_path: Path,
    target: str,
) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    archive = _newc_archive(
        (
            ("usr", stat.S_IFDIR | 0o755, b"", 1, 2),
            ("usr/link", stat.S_IFLNK | 0o777, target.encode("ascii"), 2, 1),
        )
    )

    with pytest.raises(RuntimeError, match="symlink|escape|unsafe"):
        _extract_fixture_archive(tmp_path, stage, archive, label="escaping-link")

    assert not (stage / "usr/link").is_symlink()


@pytest.mark.parametrize(
    "unsupported_mode",
    (
        stat.S_IFIFO | 0o600,
        stat.S_IFCHR | 0o600,
        stat.S_IFBLK | 0o600,
        stat.S_IFSOCK | 0o600,
    ),
)
def test_extract_rpm_rejects_unsupported_newc_types(
    tmp_path: Path,
    unsupported_mode: int,
) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    archive = _newc_archive((("unsupported", unsupported_mode, b"", 1, 1),))

    with pytest.raises(RuntimeError, match="unsupported|type"):
        _extract_fixture_archive(
            tmp_path,
            stage,
            archive,
            label=f"unsupported-{unsupported_mode:o}",
        )

    assert not (stage / "unsupported").exists()


def test_extract_rpm_rejects_newc_hardlink_semantics(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    archive = _newc_archive(
        (
            ("first", stat.S_IFREG | 0o644, b"payload", 7, 2),
            ("second", stat.S_IFREG | 0o644, b"", 7, 2),
        )
    )

    with pytest.raises(RuntimeError, match="hardlink|link count|unsupported"):
        _extract_fixture_archive(tmp_path, stage, archive, label="hardlinks")

    assert not (stage / "first").exists()
    assert not (stage / "second").exists()


def test_extract_rpm_safely_applies_deterministic_cross_rpm_overrides(
    tmp_path: Path,
) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    first = _newc_archive(
        (
            ("usr", stat.S_IFDIR | 0o755, b"", 1, 2),
            ("usr/tool", stat.S_IFREG | 0o644, b"first\n", 2, 1),
        )
    )
    second = _newc_archive(
        (
            ("usr", stat.S_IFDIR | 0o700, b"", 3, 2),
            ("usr/tool", stat.S_IFREG | 0o755, b"second\n", 4, 1),
            ("usr/current", stat.S_IFLNK | 0o777, b"tool", 5, 1),
        )
    )

    _extract_fixture_archive(tmp_path, stage, first, label="first")
    _extract_fixture_archive(tmp_path, stage, second, label="second")

    assert (stage / "usr/tool").read_bytes() == b"second\n"
    assert stat.S_IMODE((stage / "usr/tool").stat().st_mode) == 0o755
    assert (stage / "usr/current").readlink() == Path("tool")


def test_extract_rpm_rejects_newc_without_trailer(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    archive = _newc_archive(
        (("file", stat.S_IFREG | 0o644, b"payload", 1, 1),),
        include_trailer=False,
    )

    with pytest.raises(RuntimeError, match="newc|trailer|archive|command"):
        _extract_fixture_archive(tmp_path, stage, archive, label="no-trailer")


@pytest.mark.parametrize("corruption", ("magic", "checksum", "trailing"))
def test_extract_rpm_rejects_malformed_newc_structure(
    tmp_path: Path,
    corruption: str,
) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    archive = bytearray(
        _newc_archive((("file", stat.S_IFREG | 0o644, b"payload", 1, 1),))
    )
    if corruption == "magic":
        archive[:6] = b"070702"
    elif corruption == "checksum":
        archive[102:110] = b"00000001"
    elif corruption == "trailing":
        archive[-1] = 1
    else:
        raise AssertionError(f"unknown corruption: {corruption}")

    with pytest.raises(RuntimeError, match="newc|checksum|trailer"):
        _extract_fixture_archive(
            tmp_path,
            stage,
            bytes(archive),
            label=f"malformed-{corruption}",
        )

    assert tuple(stage.iterdir()) == ()


def test_extract_rpm_accepts_valid_trailer_only_meta_rpm(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()

    _extract_fixture_archive(
        tmp_path,
        stage,
        _newc_archive(()),
        label="empty-meta-rpm",
    )

    assert tuple(stage.iterdir()) == ()


def test_signature_verification_uses_isolated_rpmdb_and_exact_imported_key(
    tmp_path: Path,
) -> None:
    log = tmp_path / "rpm.log"
    real_tool = tmp_path / "rpm-tool-real"
    rpmkeys_alias = tmp_path / "rpmkeys"
    real_tool.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        f"printf '%s\\n' \"$0 $*\" >> {str(log)!r}\n"
        "case \"$*\" in\n"
        "  *' --import '*) exit 0 ;;\n"
        "  *' --list') printf '%s\\n' '129994480EC63D2789BC98E490DFED2F73CD9B30 NVIDIA public key'; exit 0 ;;\n"
        "  *' -Kv '*) printf '%s\\n' 'Header OpenPGP V4 RSA/SHA512 signature, key fingerprint: 129994480ec63d2789bc98e490dfed2f73cd9b30: OK' 'Header SHA256 digest: OK' 'Payload SHA256 digest: OK'; exit 0 ;;\n"
        "esac\n"
        "exit 71\n",
        encoding="utf-8",
    )
    real_tool.chmod(0o755)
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
        rpmkeys_tool=rpmkeys_alias,
        rpmdb=rpmdb,
        expected_fingerprint="129994480ec63d2789bc98e490dfed2f73cd9b30",
        expected_key_id="90dfed2f73cd9b30",
    )

    records = log.read_text(encoding="utf-8").splitlines()
    assert len(records) == 3
    assert all(str(rpmdb) in record for record in records)
    assert all(record.startswith(str(rpmkeys_alias)) for record in records)


def test_signature_verification_rejects_key_id_fingerprint_drift_before_tool_use(
    tmp_path: Path,
) -> None:
    log = tmp_path / "rpmkeys-was-called"
    rpmkeys = tmp_path / "rpmkeys"
    rpmkeys.write_text(
        "#!/bin/sh\n"
        f"touch {str(log)!r}\n"
        "exit 0\n",
        encoding="utf-8",
    )
    rpmkeys.chmod(0o755)

    with pytest.raises(RuntimeError, match="key ID.*full fingerprint"):
        cuda_installer._verify_rpm_signatures(
            tmp_path / "key.pub",
            (tmp_path / "component.rpm",),
            rpmkeys_tool=rpmkeys,
            rpmdb=tmp_path / "rpmdb",
            expected_fingerprint="129994480ec63d2789bc98e490dfed2f73cd9b30",
            expected_key_id="0000000000000000",
        )

    assert not log.exists()


def test_system_temp_rpmdb_supports_real_rpmkeys_auto_initialization() -> None:
    rpmkeys_name = shutil.which("rpmkeys")
    if rpmkeys_name is None:
        pytest.fail("real rpmkeys is required for the isolated rpmdb regression")
    if not FEDORA_44_TEST_KEY.is_file():
        pytest.fail("repository-owned Fedora 44 public key fixture is missing")

    with tempfile.TemporaryDirectory(prefix="ling-cuda-rpmdb-") as name:
        rpmdb = Path(name)
        cuda_installer._run_capture(
            (Path(rpmkeys_name), "--dbpath", rpmdb, "--import", FEDORA_44_TEST_KEY),
            cwd=rpmdb,
        )
        result = cuda_installer._run_capture(
            (Path(rpmkeys_name), "--dbpath", rpmdb, "--list"),
            cwd=rpmdb,
        )
        fingerprints = tuple(
            line.split(maxsplit=1)[0].lower()
            for line in result.stdout.decode("utf-8", errors="strict").splitlines()
        )
        assert fingerprints == (FEDORA_44_TEST_KEY_FINGERPRINT,)

    assert not rpmdb.exists()


def test_bootstrap_rejects_host_compiler_drift_before_any_tool_or_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, _, _ = _fake_bootstrap_contract(tmp_path)
    events: list[str] = []

    def unexpected_tools() -> dict[str, Path]:
        events.append("tools")
        raise RuntimeError("tool resolution reached before host validation")

    def unexpected_download(*_: object) -> None:
        events.append("download")
        raise RuntimeError("download reached before host validation")

    monkeypatch.setattr(cuda_installer, "_resolve_required_tools", unexpected_tools)
    monkeypatch.setattr(cuda_installer, "_download_to", unexpected_download)

    with pytest.raises(RuntimeError, match="host|compiler"):
        cuda_installer.bootstrap_cuda_toolkit(cfg)

    assert events == []
    assert not cfg.runtime.cuda_toolchain_root.exists()


@pytest.mark.parametrize(
    ("variable", "value"),
    (
        ("NVCC_PREPEND_FLAGS", "-lineinfo"),
        ("NVCC_APPEND_FLAGS", ""),
    ),
)
def test_bootstrap_rejects_nvcc_flag_injection_before_any_tool_or_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    value: str,
) -> None:
    cfg, _, _ = _fake_bootstrap_contract(tmp_path)
    events: list[str] = []

    def unexpected_tools() -> dict[str, Path]:
        events.append("tools")
        raise RuntimeError("tool resolution reached with injected nvcc flags")

    monkeypatch.setattr(cuda_installer, "_resolve_required_tools", unexpected_tools)
    monkeypatch.setattr(
        cuda_installer,
        "_download_to",
        lambda *_: events.append("download"),
    )
    monkeypatch.setenv(variable, value)

    with pytest.raises(RuntimeError, match=variable):
        cuda_installer.bootstrap_cuda_toolkit(cfg)

    assert events == []
    assert not cfg.runtime.cuda_toolchain_root.exists()


def test_bootstrap_reuse_rejects_empty_nvcc_flag_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, reference, _ = _fake_bootstrap_contract(tmp_path)
    shutil.copytree(reference, cfg.runtime.cuda_toolchain_root)
    monkeypatch.setenv("NVCC_APPEND_FLAGS", "")

    with pytest.raises(RuntimeError, match="NVCC_APPEND_FLAGS"):
        cuda_installer.bootstrap_cuda_toolkit(cfg)


def test_bootstrap_downloads_verifies_smokes_and_atomically_reuses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, reference, source_payloads = _fake_bootstrap_contract(tmp_path)
    observed_rpmdb: list[Path] = []
    validated_host_cxx = tmp_path / "validated-host/usr/bin/g++-15"
    validated_host_cxx.parent.mkdir(parents=True)
    validated_host_cxx.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    validated_host_cxx.chmod(0o755)
    nvcc = reference / "usr/local/cuda-13.3/bin/nvcc"
    nvcc.write_text(
        nvcc.read_text(encoding="utf-8").replace(
            str(cfg.runtime.host_cxx_compiler),
            str(validated_host_cxx),
        ),
        encoding="utf-8",
    )
    inventory = build_cuda_toolchain_inventory(reference)
    cfg = replace(
        cfg,
        runtime=replace(
            cfg.runtime,
            cuda_toolchain_inventory_digest=inventory.digest,
            cuda_toolchain_file_count=inventory.file_count,
            cuda_toolchain_total_size=inventory.total_size,
            cuda_toolchain_symlink_count=inventory.symlink_count,
        ),
    )
    _accept_fixture_host_compiler(
        monkeypatch,
        cfg,
        validated_host_cxx,
    )
    events: list[str] = []
    monkeypatch.setattr(
        cuda_installer,
        "_resolve_required_tools",
        lambda: {
            "rpmkeys": Path("/fixture/rpmkeys"),
            "rpm2cpio": Path("/fixture/rpm2cpio"),
        },
    )

    def download(url: str, destination: Path) -> None:
        del url
        events.append(f"download:{destination.name}")
        destination.write_bytes(source_payloads[destination.name])

    def signatures(
        key: Path,
        rpms: tuple[Path, ...],
        rpmdb: Path,
        **_: object,
    ) -> None:
        assert key.name == "73CD9B30.pub"
        assert len(rpms) == 19
        try:
            rpmdb.resolve().relative_to(cfg.runtime.cuda_toolchain_root.parent.resolve())
        except ValueError:
            pass
        else:
            raise PermissionError(
                "simulated target-filesystem .rpm.lock permission denial"
            )
        assert rpmdb.parent == Path(tempfile.gettempdir()).resolve()
        assert rpmdb.name.startswith("ling-cuda-rpmdb-")
        observed_rpmdb.append(rpmdb)
        events.append("signatures")

    extracted = False

    def extract(
        rpm: Path,
        root: Path,
        tools: object,
        **_: object,
    ) -> None:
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
    assert len(observed_rpmdb) == 1
    assert not observed_rpmdb[0].exists()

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
    _accept_fixture_host_compiler(
        monkeypatch,
        cfg,
        cfg.runtime.host_cxx_compiler,
    )
    monkeypatch.setattr(
        cuda_installer,
        "_resolve_required_tools",
        lambda: {
            "rpmkeys": Path("/fixture/rpmkeys"),
            "rpm2cpio": Path("/fixture/rpm2cpio"),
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

    def extract(
        rpm: Path,
        root: Path,
        tools: object,
        **_: object,
    ) -> None:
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
    _accept_fixture_host_compiler(
        monkeypatch,
        cfg,
        cfg.runtime.host_cxx_compiler,
    )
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
