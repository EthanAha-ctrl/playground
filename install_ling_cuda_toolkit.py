#!/usr/bin/env python3
"""Bootstrap and validate the one pinned rootless CUDA 13.3 toolchain."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

from ling_contract import (
    CudaToolkitSnapshot,
    LingConfig,
    build_cuda_toolchain_inventory,
    load_config,
    validate_cuda_toolkit,
)


REPO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = REPO_ROOT / "configs/ling_router_distillation.json"
_REQUIRED_TOOLS = ("rpm", "rpmkeys", "rpm2cpio", "cpio")
_NVIDIA_HOST = "developer.download.nvidia.com"
_NVIDIA_REPOSITORY_PATH = "/compute/cuda/repos/fedora44/x86_64/"
_NVCC_FLAG_ENVIRONMENT_VARIABLES = (
    "NVCC_PREPEND_FLAGS",
    "NVCC_APPEND_FLAGS",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise RuntimeError(f"failed to hash CUDA bootstrap file {path}") from error
    return digest.hexdigest()


def _resolve_required_tools() -> Mapping[str, Path]:
    tools: dict[str, Path] = {}
    for name in _REQUIRED_TOOLS:
        resolved = shutil.which(name)
        if resolved is None:
            raise RuntimeError(f"required CUDA bootstrap tool is missing: {name}")
        advertised = Path(resolved)
        if not advertised.is_absolute():
            raise RuntimeError(
                f"required CUDA bootstrap tool alias is not absolute: {name} -> {advertised}"
            )
        try:
            target = advertised.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise RuntimeError(
                f"required CUDA bootstrap tool is missing or unsafe: {name} -> {advertised}"
            ) from error
        if (
            not target.is_absolute()
            or target.is_symlink()
            or not target.is_file()
            or not os.access(target, os.X_OK)
        ):
            raise RuntimeError(
                f"required CUDA bootstrap tool target is unsafe: {name} -> {target}"
            )
        # rpm2cpio may dispatch on argv[0]. Validate the target while executing
        # through the advertised alias.
        tools[name] = advertised
    return tools


def _validate_source_record(record: Mapping[str, str], *, label: str) -> None:
    if set(record) != {"filename", "url", "sha256"} or any(
        type(value) is not str for value in record.values()
    ):
        raise RuntimeError(f"{label} source contract schema drift")
    filename = record["filename"]
    pure = PurePosixPath(filename)
    if pure.is_absolute() or len(pure.parts) != 1 or pure.name != filename:
        raise RuntimeError(f"{label} source filename is unsafe: {filename!r}")
    parsed = urllib.parse.urlsplit(record["url"])
    if (
        parsed.scheme != "https"
        or parsed.hostname != _NVIDIA_HOST
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or not parsed.path.startswith(_NVIDIA_REPOSITORY_PATH)
        or PurePosixPath(parsed.path).name != filename
    ):
        raise RuntimeError(f"{label} source URL is unsafe: {record['url']!r}")
    if re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None:
        raise RuntimeError(f"{label} source SHA256 is malformed: {filename}")


def _validate_bootstrap_contract(
    config: LingConfig,
) -> tuple[Mapping[str, str], tuple[Mapping[str, str], ...]]:
    runtime = config.runtime
    root = runtime.cuda_toolchain_root
    if not root.is_absolute():
        raise RuntimeError(f"CUDA toolchain root must be absolute: {root}")
    if runtime.cuda_toolkit_version != "13.3" or runtime.cuda_nvcc_version != "13.3.73":
        raise RuntimeError(
            "CUDA bootstrap version contract drift: expected release 13.3, V13.3.73"
        )
    if runtime.cuda_toolkit_home != root / "usr/local/cuda-13.3":
        raise RuntimeError("CUDA toolkit home escapes the pinned toolchain root")
    parent = root.parent
    if parent.is_symlink() or not parent.is_dir():
        raise RuntimeError(f"CUDA toolchain parent is missing or unsafe: {parent}")
    if (
        re.fullmatch(r"[0-9a-f]{64}", runtime.cuda_toolchain_inventory_digest) is None
        or type(runtime.cuda_toolchain_file_count) is not int
        or runtime.cuda_toolchain_file_count < 1
        or type(runtime.cuda_toolchain_total_size) is not int
        or runtime.cuda_toolchain_total_size < 1
        or type(runtime.cuda_toolchain_symlink_count) is not int
        or runtime.cuda_toolchain_symlink_count < 0
    ):
        raise RuntimeError("CUDA toolchain inventory summary contract is malformed")

    key = runtime.cuda_toolchain_signing_key
    if set(key) != {"filename", "url", "sha256", "fingerprint", "rpm_key_id"}:
        raise RuntimeError("CUDA signing key contract schema drift")
    source_key = {name: key[name] for name in ("filename", "url", "sha256")}
    _validate_source_record(source_key, label="CUDA signing key")
    if re.fullmatch(r"[0-9a-f]{40}", key["fingerprint"]) is None:
        raise RuntimeError("CUDA signing key fingerprint is malformed")
    if re.fullmatch(r"[0-9a-f]{16}", key["rpm_key_id"]) is None:
        raise RuntimeError("CUDA RPM signing key ID is malformed")
    if len(runtime.cuda_toolchain_rpms) != 19:
        raise RuntimeError(
            "CUDA toolchain RPM contract count drift: "
            f"expected 19, got {len(runtime.cuda_toolchain_rpms)}"
        )
    records = tuple(runtime.cuda_toolchain_rpms.values())
    filenames: set[str] = {key["filename"]}
    for record in records:
        _validate_source_record(record, label="CUDA RPM")
        filename = record["filename"]
        if filename in filenames:
            raise RuntimeError(f"duplicate CUDA source filename: {filename}")
        filenames.add(filename)
    return key, records


def _download_to(url: str, destination: Path) -> None:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            if response.geturl() != url:
                raise RuntimeError(
                    f"CUDA source download redirected: {url} -> {response.geturl()}"
                )
            with destination.open("xb") as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                output.flush()
                os.fsync(output.fileno())
    except (OSError, urllib.error.URLError) as error:
        raise RuntimeError(f"failed to download pinned CUDA source: {url}") from error


def _run_capture(
    command: Sequence[Path | str],
    *,
    cwd: Path,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    rendered = [str(part) for part in command]
    try:
        return subprocess.run(
            rendered,
            cwd=cwd,
            check=True,
            input=input_bytes,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"CUDA bootstrap command failed: {rendered!r}") from error


def _verify_rpm_signatures(
    key: Path,
    rpms: Sequence[Path],
    *,
    rpm_tool: Path,
    rpmkeys_tool: Path,
    rpmdb: Path,
    expected_fingerprint: str,
    expected_key_id: str,
) -> None:
    _run_capture((rpm_tool, "--dbpath", rpmdb, "--initdb"), cwd=rpmdb)
    _run_capture((rpmkeys_tool, "--dbpath", rpmdb, "--import", key), cwd=rpmdb)
    fingerprint_result = _run_capture(
        (rpmkeys_tool, "--dbpath", rpmdb, "--list"),
        cwd=rpmdb,
    )
    fingerprints = tuple(
        match.group(1).lower()
        for line in fingerprint_result.stdout.decode(
            "utf-8", errors="strict"
        ).splitlines()
        if (match := re.match(r"^([0-9a-fA-F]{40})\s+", line)) is not None
    )
    if fingerprints != (expected_fingerprint,):
        raise RuntimeError(
            "CUDA imported signing key fingerprint drift: "
            f"expected {expected_fingerprint}, got {fingerprints!r}"
        )
    for rpm in rpms:
        result = _run_capture(
            (rpmkeys_tool, "--dbpath", rpmdb, "-Kv", rpm),
            cwd=rpmdb,
        )
        output = (result.stdout + result.stderr).decode("utf-8", errors="strict")
        expected_signature = f"key fingerprint: {expected_fingerprint}: ok"
        if output.lower().count(expected_signature) != 1:
            raise RuntimeError(
                f"CUDA RPM signature fingerprint drift for {rpm.name}: {output!r}"
            )
        header = _run_capture(
            (
                rpm_tool,
                "--dbpath",
                rpmdb,
                "-qp",
                "--qf",
                "%{RSAHEADER:pgpsig}\\n",
                rpm,
            ),
            cwd=rpmdb,
        ).stdout.decode("utf-8", errors="strict")
        key_ids = tuple(
            match.lower()
            for match in re.findall(
                r"key\s+id\s+(?:0x)?([0-9a-f]{16})\b",
                header,
                re.I,
            )
        )
        if key_ids != (expected_key_id,):
            raise RuntimeError(
                f"CUDA RPM signature key ID drift for {rpm.name}: {header!r}"
            )
        if output.count("Header SHA256 digest: OK") != 1 or output.count(
            "Payload SHA256 digest: OK"
        ) != 1:
            raise RuntimeError(f"CUDA RPM digest verification failed for {rpm.name}")


def _validate_cpio_members(members: Sequence[str]) -> None:
    if not members:
        raise RuntimeError("CUDA RPM cpio archive contains no members")
    for raw_member in members:
        if not raw_member or "\x00" in raw_member:
            raise RuntimeError(f"CUDA RPM cpio archive member is unsafe: {raw_member!r}")
        member = raw_member[2:] if raw_member.startswith("./") else raw_member
        pure = PurePosixPath(member)
        if pure.is_absolute() or not pure.parts or ".." in pure.parts:
            raise RuntimeError(f"CUDA RPM cpio archive member is unsafe: {raw_member!r}")


def _extract_rpm(rpm: Path, root: Path, tools: Mapping[str, Path]) -> None:
    archive = rpm.parent / f".{rpm.name}.cpio"
    try:
        with archive.open("xb") as output:
            try:
                subprocess.run(
                    [str(tools["rpm2cpio"]), str(rpm)],
                    cwd=rpm.parent,
                    check=True,
                    stdout=output,
                    stderr=subprocess.PIPE,
                )
            except (OSError, subprocess.CalledProcessError) as error:
                raise RuntimeError(f"rpm2cpio failed for pinned CUDA RPM {rpm}") from error
            output.flush()
            os.fsync(output.fileno())
        archive_bytes = archive.read_bytes()
        listing = _run_capture(
            (tools["cpio"], "-it", "--quiet"),
            cwd=root,
            input_bytes=archive_bytes,
        )
        members = tuple(
            line.rstrip("\r")
            for line in listing.stdout.decode("utf-8", errors="strict").splitlines()
        )
        _validate_cpio_members(members)
        _run_capture(
            (
                tools["cpio"],
                "-idm",
                "--quiet",
                "--no-absolute-filenames",
            ),
            cwd=root,
            input_bytes=archive_bytes,
        )
    except OSError as error:
        raise RuntimeError(f"failed to extract pinned CUDA RPM {rpm}") from error
    finally:
        try:
            archive.unlink()
        except FileNotFoundError:
            pass


def _stage_config(config: LingConfig, stage_root: Path) -> LingConfig:
    return replace(
        config,
        runtime=replace(
            config.runtime,
            cuda_toolchain_root=stage_root,
            cuda_toolkit_home=stage_root / "usr/local/cuda-13.3",
        ),
    )


def _compile_and_run_smoke(
    snapshot: CudaToolkitSnapshot,
    host_cxx: Path,
    work: Path,
) -> None:
    injected = [
        name for name in _NVCC_FLAG_ENVIRONMENT_VARIABLES if name in os.environ
    ]
    if injected:
        raise RuntimeError(
            "inherited nvcc flag injection is forbidden during CUDA bootstrap: "
            + ", ".join(injected)
        )
    if (
        not host_cxx.is_absolute()
        or host_cxx.is_symlink()
        or not host_cxx.is_file()
        or not os.access(host_cxx, os.X_OK)
    ):
        raise RuntimeError(f"pinned CUDA smoke host C++ compiler is unsafe: {host_cxx}")
    source = work / "cuda-13.3-smoke.cu"
    executable = work / "cuda-13.3-smoke"
    source.write_text(
        "#include <cstdio>\n"
        "#include <cuda_runtime.h>\n"
        "__global__ void ling_cuda133_kernel() {}\n"
        "int main() { std::puts(\"ling-cuda133-ok\"); return 0; }\n",
        encoding="utf-8",
    )
    _run_capture(
        (
            snapshot.nvcc_path,
            "-std=c++17",
            "-ccbin",
            host_cxx,
            "-arch=sm_89",
            source,
            "-o",
            executable,
        ),
        cwd=work,
    )
    if executable.is_symlink() or not executable.is_file() or not os.access(
        executable, os.X_OK
    ):
        raise RuntimeError("CUDA 13.3 smoke did not produce a safe executable")
    result = _run_capture((executable,), cwd=work)
    output = result.stdout.decode("utf-8", errors="strict")
    if output != "ling-cuda133-ok\n":
        raise RuntimeError(f"CUDA 13.3 smoke output drift: {output!r}")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def bootstrap_cuda_toolkit(config: LingConfig) -> CudaToolkitSnapshot:
    key_record, rpm_records = _validate_bootstrap_contract(config)
    target = config.runtime.cuda_toolchain_root
    if target.is_symlink():
        raise RuntimeError(f"CUDA toolchain root is an unsafe symlink: {target}")
    if target.exists():
        return validate_cuda_toolkit(config)

    tools = _resolve_required_tools()
    with tempfile.TemporaryDirectory(
        dir=target.parent,
        prefix=f".{target.name}.bootstrap-",
    ) as temporary_name:
        temporary = Path(temporary_name)
        downloads = temporary / "downloads"
        stage = temporary / "root"
        rpmdb = temporary / "rpmdb"
        downloads.mkdir()
        stage.mkdir()
        rpmdb.mkdir()

        all_records = (key_record, *rpm_records)
        downloaded: dict[str, Path] = {}
        for record in all_records:
            destination = downloads / record["filename"]
            _download_to(record["url"], destination)
            actual_sha256 = _sha256(destination)
            if actual_sha256 != record["sha256"]:
                raise RuntimeError(
                    "CUDA source SHA256 mismatch: "
                    f"expected {record['sha256']}, got {actual_sha256} "
                    f"for {record['filename']}"
                )
            downloaded[record["filename"]] = destination

        rpm_paths = tuple(downloaded[record["filename"]] for record in rpm_records)
        _verify_rpm_signatures(
            downloaded[key_record["filename"]],
            rpm_paths,
            rpm_tool=tools["rpm"],
            rpmkeys_tool=tools["rpmkeys"],
            rpmdb=rpmdb,
            expected_fingerprint=key_record["fingerprint"],
            expected_key_id=key_record["rpm_key_id"],
        )
        for rpm in rpm_paths:
            _extract_rpm(rpm, stage, tools)

        sources = stage / "sources"
        sources.mkdir()
        for record in all_records:
            shutil.copyfile(
                downloaded[record["filename"]],
                sources / record["filename"],
            )

        staged_config = _stage_config(config, stage)
        snapshot = validate_cuda_toolkit(staged_config)
        inventory = build_cuda_toolchain_inventory(stage)
        if (
            inventory.digest != config.runtime.cuda_toolchain_inventory_digest
            or inventory.file_count != config.runtime.cuda_toolchain_file_count
            or inventory.total_size != config.runtime.cuda_toolchain_total_size
            or inventory.symlink_count != config.runtime.cuda_toolchain_symlink_count
        ):
            raise RuntimeError("staged CUDA toolchain inventory drift")
        _compile_and_run_smoke(snapshot, config.runtime.host_cxx_compiler, temporary)

        if target.is_symlink() or target.exists():
            raise RuntimeError(f"CUDA toolchain publication target appeared: {target}")
        try:
            stage.rename(target)
            _fsync_directory(target.parent)
        except OSError as error:
            raise RuntimeError(
                f"failed to atomically publish CUDA toolchain at {target}"
            ) from error
    return validate_cuda_toolkit(config)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    snapshot = bootstrap_cuda_toolkit(load_config(CONFIG_PATH))
    print(
        "validated pinned rootless CUDA toolchain: "
        f"{snapshot.nvcc_path} V{snapshot.version}; "
        f"inventory={snapshot.inventory_digest}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"FATAL: {error}", file=sys.stderr)
        raise
