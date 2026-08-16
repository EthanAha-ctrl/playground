#!/usr/bin/env python3
"""Crash-explicit launch bundle for a preflighted Ling training process."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from ling_contract import (
    LingConfig,
    Provenance,
    provenance_payload,
    resolved_config_payload,
)


RESOLVED_CONFIG_NAME = "resolved_config.json"
RUN_MANIFEST_NAME = "run_manifest.json"
LAUNCH_SCHEMA_VERSION = 2
_DIGEST_CHARS = frozenset("0123456789abcdef")
_CORPUS_ESTIMATE_KEYS = {
    "file_size",
    "mtime_ns",
    "offsets",
    "sampled_rows",
    "accepted_short_rows",
    "deferred_rows",
    "semantic_rejections",
    "token_quantiles",
    "estimated_epoch_eligible_tokens",
    "tokenizer_hashes",
}
_TOKEN_QUANTILE_KEYS = ("p0", "p25", "p50", "p75", "p100")
_SEMANTIC_REJECTION_KEYS = frozenset({"tool_sample", "over_max_context"})


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in _DIGEST_CHARS for character in value)
    ):
        raise RuntimeError(f"{label} is not a lowercase SHA-256 digest")
    return value


def _integer(value: object, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{label} must be at least {minimum}, got {value}")
    return value


def _strict_json_object(encoded: bytes, label: str) -> dict[str, object]:
    def object_pairs(pairs):
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key {key!r}")
            result[key] = value
        return result

    try:
        value = json.loads(encoded, object_pairs_hook=object_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise RuntimeError(f"failed parsing {label}: {error}") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"{label} must be a JSON object")
    return value


def _single_argv_option(argv: tuple[str, ...], name: str) -> str | None:
    values: list[str] = []
    index = 0
    while index < len(argv):
        value = argv[index]
        if value == name:
            if index + 1 >= len(argv):
                raise RuntimeError(f"launch argv option {name} has no value")
            values.append(argv[index + 1])
            index += 2
            continue
        prefix = name + "="
        if value.startswith(prefix):
            values.append(value[len(prefix) :])
        index += 1
    if len(values) > 1:
        raise RuntimeError(f"launch argv option {name} is duplicated")
    return None if not values else values[0]


def _validate_source_config_semantics(
    encoded: bytes, expected_config: LingConfig, argv: tuple[str, ...]
) -> None:
    source = _strict_json_object(encoded, "launch source config")
    expected = resolved_config_payload(expected_config)
    if source == expected:
        return
    paths = source.get("paths")
    if not isinstance(paths, dict) or "output_root" not in paths:
        raise RuntimeError("launch source config semantic identity mismatch")
    normalized = json.loads(_canonical_bytes(source))
    normalized_paths = normalized.get("paths")
    if not isinstance(normalized_paths, dict):
        raise RuntimeError("launch source config semantic identity mismatch")
    normalized_paths["output_root"] = str(expected_config.paths.output_root)
    output_argument = _single_argv_option(argv, "--output")
    if (
        normalized != expected
        or output_argument is None
        or Path(output_argument).absolute()
        != Path(expected_config.paths.output_root).absolute()
    ):
        raise RuntimeError("launch source config semantic identity mismatch")


def _validate_config_argv_binding(argv: tuple[str, ...], config_path: Path) -> None:
    configured = _single_argv_option(argv, "--config")
    if configured is None:
        raise RuntimeError("launch argv requires exactly one --config value")
    if Path(configured).absolute() != config_path:
        raise RuntimeError(
            "launch argv --config path differs from launch source config: "
            f"expected {config_path}, got {Path(configured).absolute()}"
        )


def _absolute_without_symlinks(path: Path, label: str) -> Path:
    absolute = Path(path).absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current /= part
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            break
        except OSError as error:
            raise RuntimeError(f"failed inspecting {label} path {current}: {error}") from error
        if stat.S_ISLNK(metadata.st_mode):
            raise RuntimeError(f"{label} has a symlink ancestor: {current}")
    return absolute


def _require_directory(path: Path, label: str) -> Path:
    absolute = _absolute_without_symlinks(path, label)
    try:
        metadata = os.lstat(absolute)
    except OSError as error:
        raise RuntimeError(f"failed inspecting {label} {absolute}: {error}") from error
    if not stat.S_ISDIR(metadata.st_mode):
        raise RuntimeError(f"{label} is missing or unsafe: {absolute}")
    return absolute


def _read_regular(path: Path, label: str) -> bytes:
    absolute = _absolute_without_symlinks(path, label)
    descriptor: int | None = None
    try:
        descriptor = os.open(
            absolute, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
        )
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise RuntimeError(f"{label} is unsafe: {absolute}")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = None
            return handle.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"{label} is missing: {absolute}") from None
    except OSError as error:
        raise RuntimeError(f"failed reading {label} {absolute}: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _fsync_directory(path: Path) -> None:
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        os.fsync(descriptor)
    except OSError as error:
        raise RuntimeError(f"failed fsyncing launch directory {path}: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


@dataclass(frozen=True)
class _PublishedFileIdentity:
    device: int
    inode: int


def _regular_file_identity(
    metadata: os.stat_result,
    label: str,
) -> _PublishedFileIdentity:
    if not stat.S_ISREG(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
        raise RuntimeError(f"{label} identity is not a regular file")
    return _PublishedFileIdentity(metadata.st_dev, metadata.st_ino)


def _unlink_if_exact_published_file(
    path: Path,
    identity: _PublishedFileIdentity,
    label: str,
) -> str | None:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as error:
        return f"failed inspecting {label} during rollback: {error}"
    if not stat.S_ISREG(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
        return f"rollback refused unsafe {label}: {path}"
    if (metadata.st_dev, metadata.st_ino) != (identity.device, identity.inode):
        return f"rollback refused replaced {label} inode: {path}"
    try:
        os.unlink(path)
    except OSError as error:
        return f"failed unlinking exact {label} during rollback: {error}"
    return None


def _rollback_published_files(
    directory: Path,
    created: list[tuple[Path, _PublishedFileIdentity, str]],
) -> tuple[str, ...]:
    failures: list[str] = []
    for path, identity, label in reversed(created):
        failure = _unlink_if_exact_published_file(path, identity, label)
        if failure is not None:
            failures.append(failure)
    try:
        _fsync_directory(directory)
    except Exception as error:
        failures.append(f"failed fsyncing launch directory after rollback: {error}")
    return tuple(failures)


def _write_new_atomic(
    path: Path,
    encoded: bytes,
    label: str,
) -> _PublishedFileIdentity:
    destination = _absolute_without_symlinks(path, label)
    temporary = destination.with_name(destination.name + ".tmp")
    if os.path.lexists(destination):
        raise FileExistsError(f"{label} already exists: {destination}")
    if os.path.lexists(temporary):
        raise FileExistsError(f"stale {label} temporary exists: {temporary}")
    descriptor: int | None = None
    temporary_identity: _PublishedFileIdentity | None = None
    destination_identity: _PublishedFileIdentity | None = None
    try:
        descriptor = os.open(
            temporary,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_CLOEXEC
            | os.O_NOFOLLOW,
            0o600,
        )
        temporary_identity = _regular_file_identity(
            os.fstat(descriptor),
            f"temporary {label}",
        )
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination, follow_symlinks=False)
        except FileExistsError:
            raise FileExistsError(
                f"{label} destination appeared during exclusive publish: {destination}"
            ) from None
        published_identity = _regular_file_identity(
            os.lstat(destination),
            label,
        )
        if published_identity != temporary_identity:
            raise RuntimeError(
                f"{label} destination inode changed during exclusive publish"
            )
        destination_identity = published_identity
        _fsync_directory(destination.parent)
        os.unlink(temporary)
        _fsync_directory(destination.parent)
        final_identity = _regular_file_identity(os.lstat(destination), label)
        if final_identity != destination_identity:
            raise RuntimeError(f"{label} destination inode drift after publication")
        return destination_identity
    except Exception as error:
        rollback_targets: list[tuple[Path, _PublishedFileIdentity, str]] = []
        if destination_identity is not None:
            rollback_targets.append((destination, destination_identity, label))
        if temporary_identity is not None:
            rollback_targets.append(
                (temporary, temporary_identity, f"temporary {label}")
            )
        rollback_failures = _rollback_published_files(
            destination.parent,
            rollback_targets,
        )
        if rollback_failures:
            raise RuntimeError(
                "launch artifact rollback failed: " + "; ".join(rollback_failures)
            ) from error
        if isinstance(error, FileExistsError):
            raise
        if isinstance(error, OSError):
            raise RuntimeError(
                f"failed publishing {label} {destination}: {error}"
            ) from error
        raise
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _process_start_ticks(pid: int) -> int:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise ValueError(f"launch PID is invalid: {pid!r}")
    raw = _read_regular(Path("/proc") / str(pid) / "stat", "process stat")
    try:
        text = raw.decode("utf-8")
        closing = text.rindex(") ")
        fields = text[closing + 2 :].split()
        ticks = int(fields[19])
    except (UnicodeDecodeError, ValueError, IndexError) as error:
        raise RuntimeError(f"failed parsing process identity for PID {pid}") from error
    if ticks <= 0:
        raise RuntimeError(f"process start ticks are invalid for PID {pid}")
    return ticks


def _process_cmdline(pid: int) -> tuple[bytes, tuple[str, ...]]:
    raw = _read_regular(Path("/proc") / str(pid) / "cmdline", "process cmdline")
    if not raw.endswith(b"\0"):
        raise RuntimeError(f"process cmdline is torn for PID {pid}")
    encoded = raw.split(b"\0")[:-1]
    if not encoded or any(not value for value in encoded):
        raise RuntimeError(f"process cmdline is invalid for PID {pid}")
    try:
        values = tuple(os.fsdecode(value) for value in encoded)
    except Exception as error:
        raise RuntimeError(f"failed decoding process cmdline for PID {pid}") from error
    return raw, values


def _argv_tail_offset(cmdline: tuple[str, ...], argv: tuple[str, ...]) -> int:
    if len(argv) > len(cmdline):
        return -1
    offset = len(cmdline) - len(argv)
    return offset if cmdline[offset:] == argv else -1


def _resolved_executable(path: Path) -> Path:
    try:
        resolved = Path(path).resolve(strict=True)
        metadata = os.stat(resolved, follow_symlinks=False)
    except OSError as error:
        raise RuntimeError(f"launch executable identity is invalid: {path}: {error}") from error
    if not stat.S_ISREG(metadata.st_mode) or not os.access(resolved, os.X_OK):
        raise RuntimeError(f"launch executable identity is unsafe: {resolved}")
    return resolved


@dataclass(frozen=True)
class LaunchInvocation:
    pid: int
    process_start_ticks: int
    process_cmdline_sha256: str
    argv_process_offset: int
    argv: tuple[str, ...]
    executable: Path
    config_path: Path
    config_sha256: str

    def __post_init__(self) -> None:
        if isinstance(self.pid, bool) or not isinstance(self.pid, int) or self.pid <= 0:
            raise ValueError("launch invocation PID must be positive")
        if (
            isinstance(self.process_start_ticks, bool)
            or not isinstance(self.process_start_ticks, int)
            or self.process_start_ticks <= 0
        ):
            raise ValueError("launch invocation start ticks must be positive")
        if not self.argv or any(not isinstance(value, str) or not value for value in self.argv):
            raise ValueError("launch invocation argv must contain nonempty strings")
        _digest(self.process_cmdline_sha256, "launch process cmdline digest")
        if (
            isinstance(self.argv_process_offset, bool)
            or not isinstance(self.argv_process_offset, int)
            or self.argv_process_offset < -1
        ):
            raise ValueError("launch invocation argv process offset is invalid")
        if not self.executable.is_absolute() or not self.config_path.is_absolute():
            raise ValueError("launch executable and config path must be absolute")
        _digest(self.config_sha256, "launch source config digest")


@dataclass(frozen=True)
class VerifiedLaunchBundle:
    state: str
    pid: int
    process_start_ticks: int
    process_cmdline_sha256: str
    argv_process_offset: int
    argv: tuple[str, ...]
    executable: Path
    config_path: Path
    config_sha256: str
    run_dir: Path
    resolved_config_path: Path
    resolved_config_sha256: str
    manifest_path: Path
    provenance_digest: str
    run_provenance_digest: str
    corpus_estimate: Mapping[str, object]
    corpus_estimate_digest: str
    manifest_digest: str


def capture_launch_invocation(
    argv: Sequence[str],
    *,
    executable: Path,
    config_path: Path,
    expected_config: LingConfig,
) -> LaunchInvocation:
    values = tuple(argv)
    if type(expected_config) is not LingConfig:
        raise TypeError("expected launch config must be LingConfig")
    pid = os.getpid()
    absolute_executable = Path(executable).absolute()
    live_executable = Path("/proc/self/exe").resolve(strict=True)
    captured_executable = _resolved_executable(absolute_executable)
    if captured_executable != live_executable:
        raise RuntimeError(
            "launch executable differs from live /proc/self/exe: "
            f"expected {live_executable}, got {captured_executable}"
        )
    absolute_config = _absolute_without_symlinks(config_path, "launch source config")
    _validate_config_argv_binding(values, absolute_config)
    config_bytes = _read_regular(absolute_config, "launch source config")
    _validate_source_config_semantics(config_bytes, expected_config, values)
    cmdline_raw, cmdline = _process_cmdline(pid)
    return LaunchInvocation(
        pid=pid,
        process_start_ticks=_process_start_ticks(pid),
        process_cmdline_sha256=_sha256_bytes(cmdline_raw),
        argv_process_offset=_argv_tail_offset(cmdline, values),
        argv=values,
        executable=absolute_executable,
        config_path=absolute_config,
        config_sha256=_sha256_bytes(config_bytes),
    )


def validate_live_launch_invocation(
    invocation: LaunchInvocation,
    expected_config: LingConfig,
) -> None:
    """Validate that an invocation exactly describes this live process and config."""

    if type(invocation) is not LaunchInvocation:
        raise TypeError("live launch validation requires a LaunchInvocation")
    if type(expected_config) is not LingConfig:
        raise TypeError("live launch validation requires an exact LingConfig")
    current_pid = os.getpid()
    if invocation.pid != current_pid:
        raise RuntimeError(
            "launch invocation current process PID mismatch: "
            f"expected {current_pid}, got {invocation.pid}"
        )
    current_ticks = _process_start_ticks(current_pid)
    if current_ticks != invocation.process_start_ticks:
        raise RuntimeError("launch invocation process start ticks drift")
    if invocation.argv_process_offset < 0:
        raise RuntimeError("launch invocation argv tail offset must be nonnegative")
    cmdline_raw, cmdline = _process_cmdline(current_pid)
    if _sha256_bytes(cmdline_raw) != invocation.process_cmdline_sha256:
        raise RuntimeError("launch invocation process cmdline digest drift")
    actual_offset = _argv_tail_offset(cmdline, invocation.argv)
    if (
        actual_offset < 0
        or actual_offset != invocation.argv_process_offset
        or cmdline[actual_offset:] != invocation.argv
    ):
        raise RuntimeError("launch invocation argv tail/offset drift")
    live_executable = Path("/proc/self/exe").resolve(strict=True)
    invocation_executable = _resolved_executable(invocation.executable)
    if invocation_executable != live_executable:
        raise RuntimeError(
            "launch invocation executable differs from live /proc/self/exe: "
            f"expected {live_executable}, got {invocation_executable}"
        )
    _validate_config_argv_binding(invocation.argv, invocation.config_path)
    source_bytes = _read_regular(invocation.config_path, "launch source config")
    if _sha256_bytes(source_bytes) != invocation.config_sha256:
        raise RuntimeError("launch source config digest drift")
    _validate_source_config_semantics(
        source_bytes,
        expected_config,
        invocation.argv,
    )


def _manifest_payload(
    run_dir: Path,
    provenance: Provenance,
    invocation: LaunchInvocation,
    resolved_digest: str,
    corpus_estimate: Mapping[str, object],
    corpus_estimate_digest: str,
) -> dict[str, object]:
    run_provenance = {
        "base": provenance_payload(provenance),
        "corpus_sample": dict(corpus_estimate),
        "corpus_sample_digest": corpus_estimate_digest,
    }
    return {
        "state": "preflight_complete",
        "pid": invocation.pid,
        "process_start_ticks": invocation.process_start_ticks,
        "process_cmdline_sha256": invocation.process_cmdline_sha256,
        "argv_process_offset": invocation.argv_process_offset,
        "argv": list(invocation.argv),
        "executable": str(invocation.executable),
        "config_path": str(invocation.config_path),
        "config_sha256": invocation.config_sha256,
        "run_dir": str(run_dir),
        "resolved_config_sha256": resolved_digest,
        "provenance": run_provenance,
        "run_provenance_digest": _sha256_bytes(_canonical_bytes(run_provenance)),
    }


def _validated_corpus_estimate(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping) or not value:
        raise TypeError("launch corpus estimate must be a nonempty mapping")
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
        plain = json.loads(encoded)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"launch corpus estimate is not canonical JSON: {error}") from error
    if not isinstance(plain, dict) or not plain:
        raise RuntimeError("launch corpus estimate canonical form is invalid")
    if set(plain) != _CORPUS_ESTIMATE_KEYS:
        raise ValueError("launch corpus estimate schema mismatch")
    file_size = _integer(plain["file_size"], "launch corpus estimate file_size", minimum=1)
    _integer(plain["mtime_ns"], "launch corpus estimate mtime_ns")
    offsets_value = plain["offsets"]
    if isinstance(offsets_value, (str, bytes)) or not isinstance(offsets_value, Sequence):
        raise TypeError("launch corpus estimate offsets must be a sequence")
    offsets = tuple(
        _integer(offset, "launch corpus estimate offset") for offset in offsets_value
    )
    sampled_rows = _integer(
        plain["sampled_rows"], "launch corpus estimate sampled_rows", minimum=1
    )
    if len(offsets) != sampled_rows:
        raise ValueError("launch corpus estimate offsets do not match sampled_rows")
    expected_offsets = tuple(
        (file_size * (2 * index + 1)) // (2 * sampled_rows)
        for index in range(sampled_rows)
    )
    if offsets != expected_offsets:
        raise ValueError("launch corpus estimate sample offsets drift")
    accepted = _integer(
        plain["accepted_short_rows"], "launch corpus estimate accepted_short_rows"
    )
    deferred = _integer(plain["deferred_rows"], "launch corpus estimate deferred_rows")
    semantic = plain["semantic_rejections"]
    if not isinstance(semantic, Mapping) or not set(semantic).issubset(
        _SEMANTIC_REJECTION_KEYS
    ):
        raise ValueError("launch corpus estimate semantic_rejections schema mismatch")
    rejected = sum(
        _integer(count, f"launch corpus estimate rejection {name}")
        for name, count in semantic.items()
    )
    if accepted + deferred + rejected != sampled_rows:
        raise ValueError("launch corpus estimate sampled category counts drift")
    quantiles = plain["token_quantiles"]
    if not isinstance(quantiles, Mapping) or set(quantiles) != set(_TOKEN_QUANTILE_KEYS):
        raise ValueError("launch corpus estimate token_quantiles schema mismatch")
    quantile_values = tuple(
        _integer(quantiles[name], f"launch corpus estimate token quantile {name}")
        for name in _TOKEN_QUANTILE_KEYS
    )
    if any(right < left for left, right in zip(quantile_values, quantile_values[1:])):
        raise ValueError("launch corpus estimate token quantiles are not ordered")
    _integer(
        plain["estimated_epoch_eligible_tokens"],
        "launch corpus estimate estimated_epoch_eligible_tokens",
        minimum=1,
    )
    tokenizer_hashes = plain["tokenizer_hashes"]
    if not isinstance(tokenizer_hashes, Mapping) or not tokenizer_hashes:
        raise ValueError("launch corpus estimate tokenizer_hashes must be nonempty")
    for name, digest in tokenizer_hashes.items():
        if (
            not isinstance(name, str)
            or not name
            or Path(name).name != name
            or name in {".", ".."}
        ):
            raise ValueError(
                f"launch corpus estimate tokenizer hash filename is unsafe: {name!r}"
            )
        _digest(digest, f"launch corpus estimate tokenizer hash {name!r}")
    return plain


def publish_launch_bundle_atomic(
    run_dir: Path,
    config: LingConfig,
    provenance: Provenance,
    invocation: LaunchInvocation,
    *,
    corpus_estimate: Mapping[str, object],
) -> VerifiedLaunchBundle:
    if not isinstance(config, LingConfig):
        raise TypeError("launch config must be LingConfig")
    if not isinstance(provenance, Provenance):
        raise TypeError("launch provenance must be Provenance")
    if not isinstance(invocation, LaunchInvocation):
        raise TypeError("launch invocation must be LaunchInvocation")
    validate_live_launch_invocation(invocation, config)
    estimate_payload = _validated_corpus_estimate(corpus_estimate)
    estimate_digest = _sha256_bytes(_canonical_bytes(estimate_payload))
    directory = _require_directory(run_dir, "launch run directory")
    if Path(config.paths.output_root).absolute() != directory:
        raise RuntimeError("resolved launch output differs from run directory")
    source_bytes = _read_regular(invocation.config_path, "launch source config")
    if _sha256_bytes(source_bytes) != invocation.config_sha256:
        raise RuntimeError("launch source config digest drift before publication")
    _validate_source_config_semantics(source_bytes, config, invocation.argv)

    resolved_path = directory / RESOLVED_CONFIG_NAME
    manifest_path = directory / RUN_MANIFEST_NAME
    for destination, label in (
        (resolved_path, "resolved config"),
        (manifest_path, "run manifest"),
    ):
        if os.path.lexists(destination):
            raise FileExistsError(f"{label} already exists: {destination}")
        temporary = destination.with_name(destination.name + ".tmp")
        if os.path.lexists(temporary):
            raise FileExistsError(f"stale {label} temporary exists: {temporary}")

    resolved_bytes = _canonical_bytes(resolved_config_payload(config)) + b"\n"
    resolved_digest = _sha256_bytes(resolved_bytes)
    payload = _manifest_payload(
        directory,
        provenance,
        invocation,
        resolved_digest,
        estimate_payload,
        estimate_digest,
    )
    manifest_digest = _sha256_bytes(_canonical_bytes(payload))
    manifest_bytes = _canonical_bytes(
        {
            "schema_version": LAUNCH_SCHEMA_VERSION,
            "payload": payload,
            "digest": manifest_digest,
        }
    ) + b"\n"
    created: list[tuple[Path, _PublishedFileIdentity, str]] = []
    try:
        resolved_identity = _write_new_atomic(
            resolved_path,
            resolved_bytes,
            "resolved config",
        )
        created.append((resolved_path, resolved_identity, "resolved config"))
        manifest_identity = _write_new_atomic(
            manifest_path,
            manifest_bytes,
            "run manifest",
        )
        created.append((manifest_path, manifest_identity, "run manifest"))
        return verify_launch_bundle(
            directory,
            expected_config=config,
            expected_provenance=provenance,
            expected_corpus_estimate=estimate_payload,
            require_live_process=True,
        )
    except Exception as error:
        rollback_failures = _rollback_published_files(directory, created)
        if rollback_failures:
            raise RuntimeError(
                "launch bundle rollback failed: " + "; ".join(rollback_failures)
            ) from error
        raise


def verify_launch_bundle(
    run_dir: Path,
    *,
    expected_config: LingConfig,
    expected_provenance: Provenance,
    require_live_process: bool,
    expected_corpus_estimate: Mapping[str, object] | None = None,
) -> VerifiedLaunchBundle:
    if not isinstance(expected_config, LingConfig):
        raise TypeError("expected launch config must be LingConfig")
    if not isinstance(expected_provenance, Provenance):
        raise TypeError("expected launch provenance must be Provenance")
    if not isinstance(require_live_process, bool):
        raise TypeError("require_live_process must be bool")
    directory = _require_directory(run_dir, "launch run directory")
    resolved_path = directory / RESOLVED_CONFIG_NAME
    manifest_path = directory / RUN_MANIFEST_NAME
    for destination, label in (
        (resolved_path, "resolved config"),
        (manifest_path, "run manifest"),
    ):
        temporary = destination.with_name(destination.name + ".tmp")
        if os.path.lexists(temporary):
            raise FileExistsError(f"stale {label} temporary exists: {temporary}")

    resolved_bytes = _read_regular(resolved_path, "resolved config")
    manifest_bytes = _read_regular(manifest_path, "run manifest")
    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"failed parsing run manifest: {error}") from error
    if not isinstance(manifest, dict) or set(manifest) != {
        "schema_version",
        "payload",
        "digest",
    }:
        raise RuntimeError("run manifest top-level schema is invalid")
    if manifest["schema_version"] != LAUNCH_SCHEMA_VERSION:
        raise RuntimeError("run manifest schema version is unsupported")
    payload = manifest["payload"]
    expected_keys = {
        "state",
        "pid",
        "process_start_ticks",
        "process_cmdline_sha256",
        "argv_process_offset",
        "argv",
        "executable",
        "config_path",
        "config_sha256",
        "run_dir",
        "resolved_config_sha256",
        "provenance",
        "run_provenance_digest",
    }
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise RuntimeError("run manifest payload schema is invalid")
    manifest_digest = _digest(manifest["digest"], "run manifest digest")
    if manifest_digest != _sha256_bytes(_canonical_bytes(payload)):
        raise RuntimeError("run manifest self digest mismatch")
    if payload["state"] != "preflight_complete":
        raise RuntimeError("run manifest state is invalid")
    if payload["run_dir"] != str(directory):
        raise RuntimeError("run manifest directory identity mismatch")
    run_provenance = payload["provenance"]
    if not isinstance(run_provenance, dict) or set(run_provenance) != {
        "base",
        "corpus_sample",
        "corpus_sample_digest",
    }:
        raise RuntimeError("run manifest provenance schema is invalid")
    if run_provenance["base"] != provenance_payload(expected_provenance):
        raise RuntimeError("run manifest provenance mismatch")
    run_provenance_digest = _digest(
        payload["run_provenance_digest"], "run provenance digest"
    )
    if run_provenance_digest != _sha256_bytes(_canonical_bytes(run_provenance)):
        raise RuntimeError("run manifest provenance digest mismatch")
    corpus_estimate = _validated_corpus_estimate(run_provenance["corpus_sample"])
    corpus_estimate_digest = _digest(
        run_provenance["corpus_sample_digest"], "corpus estimate digest"
    )
    if corpus_estimate_digest != _sha256_bytes(_canonical_bytes(corpus_estimate)):
        raise RuntimeError("run manifest corpus estimate digest mismatch")
    if expected_corpus_estimate is not None and corpus_estimate != _validated_corpus_estimate(
        expected_corpus_estimate
    ):
        raise RuntimeError("run manifest corpus estimate mismatch")
    resolved_digest = _digest(
        payload["resolved_config_sha256"], "resolved config digest"
    )
    if _sha256_bytes(resolved_bytes) != resolved_digest:
        raise RuntimeError("resolved config digest mismatch")
    try:
        resolved_payload = json.loads(resolved_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"resolved config validation failed: {error}") from error
    if resolved_payload != resolved_config_payload(expected_config):
        raise RuntimeError("resolved config identity mismatch")

    pid = payload["pid"]
    ticks = payload["process_start_ticks"]
    cmdline_digest = payload["process_cmdline_sha256"]
    argv_offset = payload["argv_process_offset"]
    argv = payload["argv"]
    executable = payload["executable"]
    config_path = payload["config_path"]
    if (
        isinstance(pid, bool)
        or not isinstance(pid, int)
        or pid <= 0
        or isinstance(ticks, bool)
        or not isinstance(ticks, int)
        or ticks <= 0
        or isinstance(argv_offset, bool)
        or not isinstance(argv_offset, int)
        or argv_offset < 0
        or not isinstance(argv, list)
        or not argv
        or any(not isinstance(value, str) or not value for value in argv)
        or not isinstance(executable, str)
        or not Path(executable).is_absolute()
        or not isinstance(config_path, str)
        or not Path(config_path).is_absolute()
    ):
        raise RuntimeError("run manifest process/config identity schema is invalid")
    source_digest = _digest(payload["config_sha256"], "source config digest")
    cmdline_digest = _digest(cmdline_digest, "process cmdline digest")
    resolved_executable = _resolved_executable(Path(executable))
    source_bytes = _read_regular(Path(config_path), "launch source config")
    if _sha256_bytes(source_bytes) != source_digest:
        raise RuntimeError("launch source config digest mismatch")
    _validate_source_config_semantics(source_bytes, expected_config, tuple(argv))
    if require_live_process:
        try:
            actual_ticks = _process_start_ticks(pid)
        except (FileNotFoundError, RuntimeError) as error:
            raise RuntimeError(f"launch process identity is not live: {error}") from error
        if actual_ticks != ticks:
            raise RuntimeError("launch process identity start ticks mismatch")
        cmdline_raw, cmdline = _process_cmdline(pid)
        if (
            _sha256_bytes(cmdline_raw) != cmdline_digest
            or argv_offset > len(cmdline)
            or cmdline[argv_offset:] != tuple(argv)
        ):
            raise RuntimeError("launch process argv/cmdline identity mismatch")
        try:
            process_executable = Path(os.readlink(Path("/proc") / str(pid) / "exe"))
        except OSError as error:
            raise RuntimeError(
                f"launch process executable identity is unavailable: {error}"
            ) from error
        if _resolved_executable(process_executable) != resolved_executable:
            raise RuntimeError("launch process executable identity mismatch")
    return VerifiedLaunchBundle(
        state=payload["state"],
        pid=pid,
        process_start_ticks=ticks,
        process_cmdline_sha256=cmdline_digest,
        argv_process_offset=argv_offset,
        argv=tuple(argv),
        executable=Path(executable),
        config_path=Path(config_path),
        config_sha256=source_digest,
        run_dir=directory,
        resolved_config_path=resolved_path,
        resolved_config_sha256=resolved_digest,
        manifest_path=manifest_path,
        provenance_digest=expected_provenance.digest,
        run_provenance_digest=run_provenance_digest,
        corpus_estimate=corpus_estimate,
        corpus_estimate_digest=corpus_estimate_digest,
        manifest_digest=manifest_digest,
    )


__all__ = [
    "LAUNCH_SCHEMA_VERSION",
    "RESOLVED_CONFIG_NAME",
    "RUN_MANIFEST_NAME",
    "LaunchInvocation",
    "VerifiedLaunchBundle",
    "capture_launch_invocation",
    "publish_launch_bundle_atomic",
    "validate_live_launch_invocation",
    "verify_launch_bundle",
]
