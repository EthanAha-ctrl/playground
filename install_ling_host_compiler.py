#!/usr/bin/env python3
"""Bootstrap and validate the one pinned rootless Ling host compiler."""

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
    HostCompilerSnapshot,
    LingConfig,
    build_host_toolchain_inventory,
    load_config,
    validate_host_compiler,
)


REPO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = REPO_ROOT / "configs/ling_router_distillation.json"
_RPM_KEYS = ("gcc15", "gcc15-c++")
_REQUIRED_TOOLS = ("rpmkeys", "rpm2cpio", "cpio")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise RuntimeError(f"failed to hash host compiler bootstrap file {path}") from error
    return digest.hexdigest()


def _resolve_required_tools() -> Mapping[str, Path]:
    tools: dict[str, Path] = {}
    for name in _REQUIRED_TOOLS:
        resolved = shutil.which(name)
        if resolved is None:
            raise RuntimeError(f"required bootstrap tool is missing: {name}")
        advertised = Path(resolved)
        if not advertised.is_absolute():
            raise RuntimeError(
                f"required bootstrap tool alias is not absolute: {name} -> {advertised}"
            )
        try:
            target = advertised.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise RuntimeError(
                f"required bootstrap tool is missing or unsafe: {name} -> {advertised}"
            ) from error
        if (
            not target.is_absolute()
            or target.is_symlink()
            or not target.is_file()
            or not os.access(target, os.X_OK)
        ):
            raise RuntimeError(
                f"required bootstrap tool target is unsafe: {name} -> {target}"
            )
        # Fedora's rpm2cpio alias points at rpm2archive, which dispatches on
        # argv[0]. Validate the final target, then execute through the alias.
        tools[name] = advertised
    return tools


def _validate_bootstrap_contract(config: LingConfig) -> tuple[Mapping[str, str], ...]:
    runtime = config.runtime
    root = runtime.host_toolchain_root
    if not root.is_absolute():
        raise RuntimeError(f"host toolchain root must be absolute: {root}")
    if runtime.host_c_compiler != root / "usr/bin/gcc-15" or (
        runtime.host_cxx_compiler != root / "usr/bin/g++-15"
    ):
        raise RuntimeError("host compiler paths escape the pinned toolchain root")
    parent = root.parent
    if parent.is_symlink() or not parent.is_dir():
        raise RuntimeError(f"host toolchain parent is missing or unsafe: {parent}")
    if tuple(runtime.host_toolchain_rpms) != _RPM_KEYS:
        raise RuntimeError(
            "host toolchain RPM contract schema drift: "
            f"expected {_RPM_KEYS!r}, got {tuple(runtime.host_toolchain_rpms)!r}"
        )
    fingerprint = runtime.host_toolchain_signing_fingerprint
    if re.fullmatch(r"[0-9a-f]{40}", fingerprint) is None:
        raise RuntimeError(f"host toolchain signing fingerprint is malformed: {fingerprint!r}")
    if (
        re.fullmatch(r"[0-9a-f]{64}", runtime.host_toolchain_inventory_digest)
        is None
        or type(runtime.host_toolchain_file_count) is not int
        or runtime.host_toolchain_file_count < 1
        or type(runtime.host_toolchain_total_size) is not int
        or runtime.host_toolchain_total_size < 1
        or type(runtime.host_toolchain_symlink_count) is not int
        or runtime.host_toolchain_symlink_count < 0
    ):
        raise RuntimeError("host toolchain inventory summary contract is malformed")

    records: list[Mapping[str, str]] = []
    for key in _RPM_KEYS:
        record = runtime.host_toolchain_rpms[key]
        if set(record) != {"filename", "url", "sha256"} or any(
            type(value) is not str for value in record.values()
        ):
            raise RuntimeError(f"host toolchain RPM contract is malformed: {key}")
        filename = record["filename"]
        pure = PurePosixPath(filename)
        if pure.is_absolute() or len(pure.parts) != 1 or pure.name != filename:
            raise RuntimeError(f"host toolchain RPM filename is unsafe: {filename!r}")
        parsed = urllib.parse.urlsplit(record["url"])
        if (
            parsed.scheme != "https"
            or parsed.hostname != "kojipkgs.fedoraproject.org"
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or PurePosixPath(parsed.path).name != filename
        ):
            raise RuntimeError(f"host toolchain RPM URL is unsafe: {record['url']!r}")
        if re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None:
            raise RuntimeError(f"host toolchain RPM SHA256 is malformed: {key}")
        records.append(record)
    return tuple(records)


def _download_to(url: str, destination: Path) -> None:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            if response.geturl() != url:
                raise RuntimeError(
                    f"host toolchain RPM download redirected: {url} -> {response.geturl()}"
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
        raise RuntimeError(f"failed to download pinned host toolchain RPM: {url}") from error


def _run_capture(command: Sequence[Path | str], *, cwd: Path) -> str:
    rendered = [str(part) for part in command]
    try:
        result = subprocess.run(
            rendered,
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"host compiler bootstrap command failed: {rendered!r}") from error
    return result.stdout + result.stderr


def _verify_rpm_signature(rpm: Path, fingerprint: str, rpmkeys: Path) -> None:
    output = _run_capture((rpmkeys, "-Kv", rpm), cwd=rpm.parent)
    expected_signature = f"key fingerprint: {fingerprint}: OK"
    if output.count(expected_signature) != 1:
        raise RuntimeError(
            f"host toolchain RPM signature fingerprint drift for {rpm}: {output!r}"
        )
    if output.count("Header SHA256 digest: OK") != 1 or output.count(
        "Payload SHA256 digest: OK"
    ) != 1:
        raise RuntimeError(f"host toolchain RPM digest verification failed for {rpm}")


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
                raise RuntimeError(f"rpm2cpio failed for pinned RPM {rpm}") from error
            output.flush()
            os.fsync(output.fileno())
        with archive.open("rb") as input_stream:
            try:
                subprocess.run(
                    [
                        str(tools["cpio"]),
                        "-idm",
                        "--quiet",
                        "--no-absolute-filenames",
                    ],
                    cwd=root,
                    check=True,
                    stdin=input_stream,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            except (OSError, subprocess.CalledProcessError) as error:
                raise RuntimeError(f"cpio extraction failed for pinned RPM {rpm}") from error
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
            host_toolchain_root=stage_root,
            host_c_compiler=stage_root / "usr/bin/gcc-15",
            host_cxx_compiler=stage_root / "usr/bin/g++-15",
        ),
    )


def _compile_and_run_smoke(cxx: Path, work: Path) -> None:
    source = work / "host-compiler-smoke.cpp"
    executable = work / "host-compiler-smoke"
    source.write_text(
        "#include <iostream>\n"
        "int main() { std::cout << \"ling-gcc15-ok\\n\"; return 0; }\n",
        encoding="utf-8",
    )
    _run_capture((cxx, "-std=c++17", source, "-o", executable), cwd=work)
    if executable.is_symlink() or not executable.is_file() or not os.access(
        executable, os.X_OK
    ):
        raise RuntimeError("host compiler smoke did not produce a safe executable")
    output = _run_capture((executable,), cwd=work)
    if output != "ling-gcc15-ok\n":
        raise RuntimeError(f"host compiler smoke output drift: {output!r}")


def bootstrap_host_compiler(config: LingConfig) -> HostCompilerSnapshot:
    records = _validate_bootstrap_contract(config)
    target = config.runtime.host_toolchain_root
    if target.is_symlink():
        raise RuntimeError(f"host toolchain root is an unsafe symlink: {target}")
    if target.exists():
        return validate_host_compiler(config)

    tools = _resolve_required_tools()
    with tempfile.TemporaryDirectory(
        dir=target.parent,
        prefix=f".{target.name}.bootstrap-",
    ) as temporary_name:
        temporary = Path(temporary_name)
        downloads = temporary / "downloads"
        stage = temporary / "root"
        downloads.mkdir()
        stage.mkdir()
        downloaded: list[Path] = []
        for record in records:
            rpm = downloads / record["filename"]
            _download_to(record["url"], rpm)
            actual_sha256 = _sha256(rpm)
            if actual_sha256 != record["sha256"]:
                raise RuntimeError(
                    "host toolchain RPM SHA256 mismatch: "
                    f"expected {record['sha256']}, got {actual_sha256} for {rpm.name}"
                )
            _verify_rpm_signature(
                rpm,
                config.runtime.host_toolchain_signing_fingerprint,
                tools["rpmkeys"],
            )
            downloaded.append(rpm)

        for rpm in downloaded:
            _extract_rpm(rpm, stage, tools)
        sources = stage / "sources"
        sources.mkdir()
        for rpm in downloaded:
            shutil.copyfile(rpm, sources / rpm.name)

        staged_config = _stage_config(config, stage)
        validate_host_compiler(staged_config)
        inventory = build_host_toolchain_inventory(stage)
        if (
            inventory.digest != config.runtime.host_toolchain_inventory_digest
            or inventory.file_count != config.runtime.host_toolchain_file_count
            or inventory.total_size != config.runtime.host_toolchain_total_size
            or inventory.symlink_count != config.runtime.host_toolchain_symlink_count
        ):
            raise RuntimeError("staged host toolchain inventory drift")
        _compile_and_run_smoke(staged_config.runtime.host_cxx_compiler, temporary)

        if target.is_symlink() or target.exists():
            raise RuntimeError(f"host toolchain publication target appeared: {target}")
        try:
            stage.rename(target)
        except OSError as error:
            raise RuntimeError(
                f"failed to atomically publish host toolchain at {target}"
            ) from error
    return validate_host_compiler(config)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    snapshot = bootstrap_host_compiler(load_config(CONFIG_PATH))
    print(
        "validated pinned rootless host compiler: "
        f"{snapshot.cxx_compiler} {snapshot.cxx_version}; "
        f"inventory={snapshot.inventory_digest}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"FATAL: {error}", file=sys.stderr)
        raise
