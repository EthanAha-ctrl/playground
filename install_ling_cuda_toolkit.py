#!/usr/bin/env python3
"""Bootstrap and validate the one pinned rootless CUDA 13.3 toolchain."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Iterator, Mapping, Sequence

from ling_contract import (
    CudaToolkitSnapshot,
    LingConfig,
    build_cuda_toolchain_inventory,
    load_config,
    validate_cuda_toolkit,
    validate_host_compiler,
)


REPO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = REPO_ROOT / "configs/ling_router_distillation.json"
_REQUIRED_TOOLS = ("rpm", "rpmkeys", "rpm2cpio")
_NVIDIA_HOST = "developer.download.nvidia.com"
_NVIDIA_REPOSITORY_PATH = "/compute/cuda/repos/fedora44/x86_64/"
_NVCC_FLAG_ENVIRONMENT_VARIABLES = (
    "NVCC_PREPEND_FLAGS",
    "NVCC_APPEND_FLAGS",
)
_NEWC_HEADER_SIZE = 110
_NEWC_MAGIC = b"070701"
_NEWC_TRAILER = "TRAILER!!!"


@dataclass(frozen=True)
class _NewcMember:
    parts: tuple[str, ...]
    mode: int
    mtime: int
    data: memoryview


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
    except subprocess.CalledProcessError as error:
        stdout = (
            error.stdout
            if isinstance(error.stdout, str)
            else (error.stdout or b"").decode("utf-8", errors="replace")
        )
        stderr = (
            error.stderr
            if isinstance(error.stderr, str)
            else (error.stderr or b"").decode("utf-8", errors="replace")
        )
        raise RuntimeError(
            "CUDA bootstrap command failed with exit status "
            f"{error.returncode}: {rendered!r}\n"
            f"captured stdout:\n{stdout or '<empty>'}\n"
            f"captured stderr:\n{stderr or '<empty>'}"
        ) from error
    except OSError as error:
        error_number = error.errno
        error_text = (
            os.strerror(error_number)
            if isinstance(error_number, int)
            else "unknown operating system error"
        )
        raise RuntimeError(
            "CUDA bootstrap command could not start: "
            f"errno {error_number if isinstance(error_number, int) else 'unknown'}: "
            f"{error_text}"
        ) from None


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


def _newc_member_parts(name: str) -> tuple[str, ...]:
    member = name[2:] if name.startswith("./") else name
    if not member or member.startswith("/"):
        raise RuntimeError(f"CUDA RPM newc member path is unsafe: {name!r}")
    parts = tuple(member.split("/"))
    if any(part in {"", ".", ".."} for part in parts):
        raise RuntimeError(f"CUDA RPM newc member path is unsafe: {name!r}")
    if PurePosixPath(*parts).as_posix() != member:
        raise RuntimeError(f"CUDA RPM newc member path is non-canonical: {name!r}")
    return parts


def _parse_newc_archive(archive: bytes) -> Iterator[_NewcMember]:
    if not archive:
        raise RuntimeError("CUDA RPM newc archive is empty")
    view = memoryview(archive)
    offset = 0
    seen_paths: set[tuple[str, ...]] = set()
    while True:
        if len(view) - offset < _NEWC_HEADER_SIZE:
            raise RuntimeError("CUDA RPM newc archive is truncated before trailer")
        header = bytes(view[offset : offset + _NEWC_HEADER_SIZE])
        offset += _NEWC_HEADER_SIZE
        if header[:6] != _NEWC_MAGIC:
            raise RuntimeError(
                f"CUDA RPM newc archive magic drift at offset {offset - _NEWC_HEADER_SIZE}"
            )
        encoded_fields = tuple(
            header[6 + index * 8 : 14 + index * 8] for index in range(13)
        )
        if any(re.fullmatch(rb"[0-9a-fA-F]{8}", field) is None for field in encoded_fields):
            raise RuntimeError("CUDA RPM newc archive contains a malformed header field")
        (
            _inode,
            mode,
            _uid,
            _gid,
            link_count,
            mtime,
            file_size,
            _dev_major,
            _dev_minor,
            _rdev_major,
            _rdev_minor,
            name_size,
            check,
        ) = (int(field, 16) for field in encoded_fields)
        if check != 0:
            raise RuntimeError("CUDA RPM 070701 newc checksum field must be zero")
        if name_size < 2 or name_size > len(view) - offset:
            raise RuntimeError("CUDA RPM newc archive filename size is invalid")
        name_end = offset + name_size
        encoded_name = bytes(view[offset:name_end])
        if encoded_name[-1:] != b"\x00" or b"\x00" in encoded_name[:-1]:
            raise RuntimeError("CUDA RPM newc archive filename termination is invalid")
        try:
            name = encoded_name[:-1].decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise RuntimeError("CUDA RPM newc archive filename is not UTF-8") from error
        offset = (name_end + 3) & ~3
        if offset > len(view) or any(view[name_end:offset]):
            raise RuntimeError("CUDA RPM newc archive filename padding is invalid")
        data_end = offset + file_size
        if data_end > len(view):
            raise RuntimeError("CUDA RPM newc archive member data is truncated")
        data = view[offset:data_end]
        offset = (data_end + 3) & ~3
        if offset > len(view) or any(view[data_end:offset]):
            raise RuntimeError("CUDA RPM newc archive data padding is invalid")

        if name == _NEWC_TRAILER:
            if mode != 0 or file_size != 0:
                raise RuntimeError("CUDA RPM newc trailer is malformed")
            if any(view[offset:]):
                raise RuntimeError("CUDA RPM newc archive has nonzero data after trailer")
            return

        parts = _newc_member_parts(name)
        if parts in seen_paths:
            raise RuntimeError(f"CUDA RPM newc archive repeats member path: {name!r}")
        seen_paths.add(parts)
        if stat.S_ISREG(mode):
            if link_count != 1:
                raise RuntimeError(
                    f"CUDA RPM newc hardlink semantics are unsupported: {name!r} "
                    f"has link count {link_count}"
                )
        elif stat.S_ISDIR(mode):
            if file_size != 0 or link_count < 1:
                raise RuntimeError(f"CUDA RPM newc directory metadata is invalid: {name!r}")
        elif stat.S_ISLNK(mode):
            if link_count != 1:
                raise RuntimeError(
                    f"CUDA RPM newc symlink link count is invalid: {name!r}"
                )
        else:
            raise RuntimeError(
                f"CUDA RPM newc member type is unsupported: {name!r}, mode={mode:o}"
            )
        yield _NewcMember(parts=parts, mode=mode, mtime=mtime, data=data)


def _open_safe_directory(
    root: Path,
    parts: Sequence[str],
    directory_modes: dict[tuple[str, ...], int],
) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        descriptor = os.open(root, flags)
    except OSError as error:
        raise RuntimeError(f"CUDA extraction root is missing or unsafe: {root}") from error
    prefix: list[str] = []
    try:
        for part in parts:
            prefix.append(part)
            key = tuple(prefix)
            try:
                child = os.open(part, flags, dir_fd=descriptor)
            except FileNotFoundError:
                try:
                    os.mkdir(part, 0o700, dir_fd=descriptor)
                    child = os.open(part, flags, dir_fd=descriptor)
                except OSError as error:
                    raise RuntimeError(
                        "CUDA RPM newc archive could not create a safe directory: "
                        + "/".join(prefix)
                    ) from error
                directory_modes.setdefault(key, 0o755)
            except OSError as error:
                raise RuntimeError(
                    "CUDA RPM newc archive has an unsafe or symlink ancestor: "
                    + "/".join(prefix)
                ) from error
            info = os.fstat(child)
            if not stat.S_ISDIR(info.st_mode):
                os.close(child)
                raise RuntimeError(
                    "CUDA RPM newc archive ancestor is not a directory: "
                    + "/".join(prefix)
                )
            directory_modes.setdefault(key, stat.S_IMODE(info.st_mode))
            os.fchmod(child, stat.S_IMODE(info.st_mode) | 0o700)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def _lstat_at(directory_fd: int, name: str) -> os.stat_result | None:
    try:
        return os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise RuntimeError(f"failed to inspect CUDA extraction target: {name!r}") from error


def _assert_member_parent_contained(root: Path, parts: Sequence[str]) -> None:
    try:
        resolved_root = root.resolve(strict=True)
        resolved_parent = root.joinpath(*parts[:-1]).resolve(strict=True)
        resolved_parent.relative_to(resolved_root)
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            "CUDA RPM newc member parent escapes extraction root: " + "/".join(parts)
        ) from error


def _validated_symlink_target(
    root: Path,
    parts: Sequence[str],
    data: memoryview,
) -> str:
    encoded_target = bytes(data)
    if not encoded_target or b"\x00" in encoded_target:
        raise RuntimeError(
            "CUDA RPM newc symlink target is empty or malformed: " + "/".join(parts)
        )
    try:
        target = encoded_target.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise RuntimeError(
            "CUDA RPM newc symlink target is not UTF-8: " + "/".join(parts)
        ) from error
    if PurePosixPath(target).is_absolute():
        raise RuntimeError(
            "CUDA RPM newc symlink target is absolute: "
            + "/".join(parts)
            + f" -> {target!r}"
        )
    try:
        resolved_root = root.resolve(strict=True)
        resolved_parent = root.joinpath(*parts[:-1]).resolve(strict=True)
        resolved_target = (resolved_parent / target).resolve(strict=False)
        resolved_target.relative_to(resolved_root)
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            "CUDA RPM newc symlink target escapes extraction root: "
            + "/".join(parts)
            + f" -> {target!r}"
        ) from error
    return target


def _write_regular_member(
    directory_fd: int,
    name: str,
    member: _NewcMember,
) -> None:
    existing = _lstat_at(directory_fd, name)
    if existing is not None and (
        not stat.S_ISREG(existing.st_mode) or existing.st_nlink != 1
    ):
        raise RuntimeError(f"CUDA extraction refuses unsafe regular override: {name!r}")
    flags = os.O_WRONLY | os.O_NOFOLLOW
    if existing is None:
        flags |= os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(
            name,
            flags,
            stat.S_IMODE(member.mode) or 0o600,
            dir_fd=directory_fd,
        )
    except OSError as error:
        raise RuntimeError(f"failed to safely open CUDA regular member: {name!r}") from error
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise RuntimeError(f"CUDA regular member became unsafe: {name!r}")
        if existing is not None:
            os.ftruncate(descriptor, 0)
        remaining = member.data
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise RuntimeError(f"short write for CUDA regular member: {name!r}")
            remaining = remaining[written:]
        os.fchmod(descriptor, stat.S_IMODE(member.mode))
        os.utime(descriptor, (member.mtime, member.mtime))
    except OSError as error:
        raise RuntimeError(f"failed to write CUDA regular member: {name!r}") from error
    finally:
        os.close(descriptor)
    final = _lstat_at(directory_fd, name)
    if final is None or not stat.S_ISREG(final.st_mode) or final.st_nlink != 1:
        raise RuntimeError(f"CUDA regular member post-write validation failed: {name!r}")


def _extract_newc_member(
    root: Path,
    member: _NewcMember,
    directory_modes: dict[tuple[str, ...], int],
) -> None:
    parent_fd = _open_safe_directory(root, member.parts[:-1], directory_modes)
    name = member.parts[-1]
    try:
        _assert_member_parent_contained(root, member.parts)
        existing = _lstat_at(parent_fd, name)
        if stat.S_ISDIR(member.mode):
            if existing is None:
                try:
                    os.mkdir(name, 0o700, dir_fd=parent_fd)
                except OSError as error:
                    raise RuntimeError(
                        f"failed to create CUDA directory member: {name!r}"
                    ) from error
            elif not stat.S_ISDIR(existing.st_mode):
                raise RuntimeError(
                    f"CUDA extraction refuses unsafe directory override: {name!r}"
                )
            directory_modes[member.parts] = stat.S_IMODE(member.mode)
            child_fd = _open_safe_directory(root, member.parts, directory_modes)
            os.close(child_fd)
        elif stat.S_ISREG(member.mode):
            _write_regular_member(parent_fd, name, member)
        else:
            target = _validated_symlink_target(root, member.parts, member.data)
            if existing is not None:
                if not stat.S_ISLNK(existing.st_mode):
                    raise RuntimeError(
                        f"CUDA extraction refuses unsafe symlink override: {name!r}"
                    )
                try:
                    os.unlink(name, dir_fd=parent_fd)
                except OSError as error:
                    raise RuntimeError(
                        f"failed to replace CUDA symlink member: {name!r}"
                    ) from error
            try:
                os.symlink(target, name, dir_fd=parent_fd)
            except OSError as error:
                raise RuntimeError(
                    f"failed to create CUDA symlink member: {name!r}"
                ) from error
            final = _lstat_at(parent_fd, name)
            if final is None or not stat.S_ISLNK(final.st_mode):
                raise RuntimeError(
                    f"CUDA symlink member post-write validation failed: {name!r}"
                )
            _validated_symlink_target(root, member.parts, member.data)
    finally:
        os.close(parent_fd)


def _extract_newc_archive(
    archive: bytes,
    root: Path,
    directory_modes: dict[tuple[str, ...], int],
) -> None:
    if not root.is_absolute() or root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"CUDA extraction root is missing or unsafe: {root}")
    members = tuple(_parse_newc_archive(archive))
    for member in members:
        _extract_newc_member(root, member, directory_modes)


def _apply_directory_modes(
    root: Path,
    directory_modes: dict[tuple[str, ...], int],
) -> None:
    for parts, mode in sorted(
        tuple(directory_modes.items()),
        key=lambda item: (len(item[0]), item[0]),
        reverse=True,
    ):
        parent_fd = _open_safe_directory(root, parts[:-1], directory_modes)
        try:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            try:
                descriptor = os.open(parts[-1], flags, dir_fd=parent_fd)
            except OSError as error:
                raise RuntimeError(
                    "CUDA directory mode target is missing or unsafe: "
                    + "/".join(parts)
                ) from error
            try:
                os.fchmod(descriptor, mode)
            finally:
                os.close(descriptor)
        finally:
            os.close(parent_fd)


def _extract_rpm(
    rpm: Path,
    root: Path,
    tools: Mapping[str, Path],
    *,
    directory_modes: dict[tuple[str, ...], int] | None = None,
) -> None:
    archive = rpm.parent / f".{rpm.name}.cpio"
    own_directory_modes = directory_modes is None
    observed_directory_modes = {} if directory_modes is None else directory_modes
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
        _extract_newc_archive(archive_bytes, root, observed_directory_modes)
        if own_directory_modes:
            _apply_directory_modes(root, observed_directory_modes)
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


def _validate_nvcc_build_environment() -> None:
    injected = [
        name for name in _NVCC_FLAG_ENVIRONMENT_VARIABLES if name in os.environ
    ]
    if injected:
        raise RuntimeError(
            "inherited nvcc flag injection is forbidden during CUDA bootstrap: "
            + ", ".join(injected)
        )


def _compile_and_run_smoke(
    snapshot: CudaToolkitSnapshot,
    host_cxx: Path,
    work: Path,
) -> None:
    _validate_nvcc_build_environment()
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
    _validate_nvcc_build_environment()
    host_compiler = validate_host_compiler(config)
    target = config.runtime.cuda_toolchain_root
    if target.is_symlink():
        raise RuntimeError(f"CUDA toolchain root is an unsafe symlink: {target}")
    if target.exists():
        return validate_cuda_toolkit(config)

    tools = _resolve_required_tools()
    with (
        tempfile.TemporaryDirectory(
            dir=target.parent,
            prefix=f".{target.name}.bootstrap-",
        ) as temporary_name,
        tempfile.TemporaryDirectory(
            prefix="ling-cuda-rpmdb-",
        ) as rpmdb_name,
    ):
        temporary = Path(temporary_name)
        downloads = temporary / "downloads"
        stage = temporary / "root"
        rpmdb = Path(rpmdb_name)
        downloads.mkdir()
        stage.mkdir()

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
        directory_modes: dict[tuple[str, ...], int] = {}
        for rpm in rpm_paths:
            _extract_rpm(
                rpm,
                stage,
                tools,
                directory_modes=directory_modes,
            )
        _apply_directory_modes(stage, directory_modes)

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
        _compile_and_run_smoke(snapshot, host_compiler.cxx_compiler, temporary)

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
