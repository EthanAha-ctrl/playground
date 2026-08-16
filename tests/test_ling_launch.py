from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path

import pytest

from ling_contract import CONFIG_PATH, Provenance, load_config, resolved_config_payload
from ling_launch import (
    LaunchInvocation,
    capture_launch_invocation,
    publish_launch_bundle_atomic,
    validate_live_launch_invocation,
    verify_launch_bundle,
)


def _canonical_digest(payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _provenance() -> Provenance:
    payload = {"fixture": "launch"}
    return Provenance(payload=payload, digest=_canonical_digest(payload))


def _corpus_estimate() -> dict[str, object]:
    return {
        "file_size": 1_000,
        "mtime_ns": 123_456,
        "offsets": [250, 750],
        "sampled_rows": 2,
        "accepted_short_rows": 1,
        "deferred_rows": 1,
        "semantic_rejections": {},
        "token_quantiles": {"p0": 1, "p25": 2, "p50": 3, "p75": 4, "p100": 5},
        "estimated_epoch_eligible_tokens": 123_456,
        "tokenizer_hashes": {"tokenizer.json": "a" * 64},
    }


def _config(output: Path):
    config = load_config(CONFIG_PATH)
    return dataclasses.replace(
        config,
        paths=dataclasses.replace(config.paths, output_root=output.absolute()),
    )


def _invocation(
    config_path: Path,
    config=None,
    monkeypatch: pytest.MonkeyPatch | None = None,
) -> LaunchInvocation:
    if config is None:
        raise TypeError("test launch invocation requires the resolved config")
    if monkeypatch is None:
        raise TypeError("test launch invocation requires a process fact patch")
    config_path.write_text(
        json.dumps(resolved_config_payload(config), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    argv = ("--config", str(config_path.absolute()))
    cmdline = (str(Path(os.sys.executable).absolute()), *argv)
    raw = b"\0".join(os.fsencode(value) for value in cmdline) + b"\0"
    monkeypatch.setattr("ling_launch._process_cmdline", lambda pid: (raw, cmdline))
    return capture_launch_invocation(
        argv,
        executable=Path(os.sys.executable),
        config_path=config_path,
        expected_config=config,
    )


def _publish(run_dir, config, provenance, invocation):
    return publish_launch_bundle_atomic(
        run_dir,
        config,
        provenance,
        invocation,
        corpus_estimate=_corpus_estimate(),
    )


def test_capture_launch_rejects_source_semantics_different_from_resolved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path / "run")
    config_path = tmp_path / "source.json"
    config_path.write_text('{"tampered":true}\n', encoding="utf-8")
    argv = ("--config", str(config_path.absolute()))
    cmdline = (str(Path(os.sys.executable).absolute()), *argv)
    raw = b"\0".join(os.fsencode(value) for value in cmdline) + b"\0"
    monkeypatch.setattr("ling_launch._process_cmdline", lambda pid: (raw, cmdline))

    with pytest.raises(RuntimeError, match="source config semantic identity mismatch"):
        capture_launch_invocation(
            argv,
            executable=Path(os.sys.executable),
            config_path=config_path,
            expected_config=config,
        )


def test_live_launch_validation_accepts_exact_current_process_and_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path / "run")
    invocation = _invocation(tmp_path / "source.json", config, monkeypatch)

    validate_live_launch_invocation(invocation, config)


@pytest.mark.parametrize(
    ("field", "replacement", "match"),
    (
        ("pid", lambda value: value + 1, "current process PID"),
        ("process_start_ticks", lambda value: value + 1, "start ticks"),
        ("process_cmdline_sha256", lambda value: "0" * 64, "cmdline"),
        ("argv_process_offset", lambda value: -1, "offset"),
        ("argv", lambda value: (*value, "--forged"), "argv"),
        (
            "executable",
            lambda value: Path("/bin/sh").absolute(),
            "live /proc/self/exe",
        ),
        ("config_sha256", lambda value: "0" * 64, "config digest"),
    ),
)
def test_live_launch_validation_rejects_caller_forged_fields(
    tmp_path: Path,
    field: str,
    replacement,
    match: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path / "run")
    invocation = _invocation(tmp_path / "source.json", config, monkeypatch)
    forged = dataclasses.replace(
        invocation,
        **{field: replacement(getattr(invocation, field))},
    )

    with pytest.raises(RuntimeError, match=match):
        validate_live_launch_invocation(forged, config)


def test_live_launch_validation_rejects_unsafe_config_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path / "run")
    invocation = _invocation(tmp_path / "source.json", config, monkeypatch)
    symlink = tmp_path / "source-link.json"
    symlink.symlink_to(invocation.config_path)
    argv = ("--config", str(symlink.absolute()))
    cmdline = (str(Path(os.sys.executable).absolute()), *argv)
    raw = b"\0".join(os.fsencode(value) for value in cmdline) + b"\0"
    monkeypatch.setattr("ling_launch._process_cmdline", lambda pid: (raw, cmdline))
    forged = dataclasses.replace(
        invocation,
        process_cmdline_sha256=hashlib.sha256(raw).hexdigest(),
        argv=argv,
        config_path=symlink.absolute(),
    )

    with pytest.raises(RuntimeError, match="symlink|unsafe"):
        validate_live_launch_invocation(forged, config)


def test_live_launch_validation_rejects_process_drift_after_capture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_launch

    config = _config(tmp_path / "run")
    invocation = _invocation(tmp_path / "source.json", config, monkeypatch)
    monkeypatch.setattr(
        ling_launch,
        "_process_start_ticks",
        lambda pid: invocation.process_start_ticks + 1,
    )

    with pytest.raises(RuntimeError, match="start ticks"):
        validate_live_launch_invocation(invocation, config)


def test_live_launch_validation_binds_source_semantics_to_expected_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path / "run-a")
    invocation = _invocation(tmp_path / "source.json", config, monkeypatch)
    different = _config(tmp_path / "run-b")

    with pytest.raises(RuntimeError, match="source config semantic identity mismatch"):
        validate_live_launch_invocation(invocation, different)
    with pytest.raises(TypeError, match="exact LingConfig"):
        validate_live_launch_invocation(invocation, None)  # type: ignore[arg-type]


def test_live_launch_validation_rejects_attacker_file_with_real_process_facts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path / "run")
    invocation = _invocation(tmp_path / "source.json", config, monkeypatch)
    attacker = Path("/etc/hosts")
    argv = ("--config", str(attacker))
    cmdline = (str(Path(os.sys.executable).absolute()), *argv)
    raw = b"\0".join(os.fsencode(value) for value in cmdline) + b"\0"
    monkeypatch.setattr("ling_launch._process_cmdline", lambda pid: (raw, cmdline))
    forged = dataclasses.replace(
        invocation,
        process_cmdline_sha256=hashlib.sha256(raw).hexdigest(),
        argv_process_offset=1,
        argv=argv,
        config_path=attacker,
        config_sha256=hashlib.sha256(attacker.read_bytes()).hexdigest(),
    )

    with pytest.raises(RuntimeError, match="parsing launch source config"):
        validate_live_launch_invocation(forged, config)


@pytest.mark.parametrize(
    "argv_builder",
    (
        lambda path: ("--stage", "phase1"),
        lambda path: ("--config", str(path), "--config", str(path)),
        lambda path: ("--config", str(path.with_name("different.json"))),
    ),
)
def test_capture_launch_requires_one_exact_config_argv_binding(
    tmp_path: Path,
    argv_builder,
) -> None:
    config_path = (tmp_path / "source.json").absolute()
    config = _config(tmp_path / "run")
    config_path.write_text(
        json.dumps(resolved_config_payload(config), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="--config"):
        capture_launch_invocation(
            argv_builder(config_path),
            executable=Path(os.sys.executable),
            config_path=config_path,
            expected_config=config,
        )


def test_capture_launch_uses_proc_executable_not_mutable_sys_executable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = (tmp_path / "source.json").absolute()
    config = _config(tmp_path / "run")
    config_path.write_text(
        json.dumps(resolved_config_payload(config), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(os.sys, "executable", "/bin/sh")

    with pytest.raises(RuntimeError, match="live /proc/self/exe"):
        capture_launch_invocation(
            ("--config", str(config_path)),
            executable=Path(os.sys.executable),
            config_path=config_path,
            expected_config=config,
        )


def test_publish_rechecks_source_digest_before_any_artifact_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_launch

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = _config(run_dir)
    source = tmp_path / "source.json"
    invocation = _invocation(source, config, monkeypatch)
    original_read = ling_launch._read_regular
    reads = 0

    def drift_on_second_source_read(path, label):
        nonlocal reads
        value = original_read(path, label)
        if Path(path) == invocation.config_path:
            reads += 1
            if reads == 2:
                return value + b"\n"
        return value

    monkeypatch.setattr(ling_launch, "_read_regular", drift_on_second_source_read)
    with pytest.raises(RuntimeError, match="digest drift before publication"):
        _publish(run_dir, config, _provenance(), invocation)

    assert not (run_dir / "resolved_config.json").exists()
    assert not (run_dir / "run_manifest.json").exists()


def test_late_source_drift_rolls_back_both_launch_artifacts_and_fsyncs_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_launch

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = _config(run_dir)
    source = tmp_path / "source.json"
    invocation = _invocation(source, config, monkeypatch)
    original_read = ling_launch._read_regular
    original_fsync = ling_launch._fsync_directory
    source_reads = 0
    fsynced: list[Path] = []

    def drift_after_second_source_read(path, label):
        nonlocal source_reads
        value = original_read(path, label)
        if Path(path) == invocation.config_path:
            source_reads += 1
            if source_reads == 2:
                invocation.config_path.write_bytes(value + b"\n")
        return value

    def observe_fsync(path):
        fsynced.append(Path(path))
        original_fsync(path)

    monkeypatch.setattr(ling_launch, "_read_regular", drift_after_second_source_read)
    monkeypatch.setattr(ling_launch, "_fsync_directory", observe_fsync)

    with pytest.raises(RuntimeError, match="source config digest mismatch"):
        _publish(run_dir, config, _provenance(), invocation)

    assert not (run_dir / "resolved_config.json").exists()
    assert not (run_dir / "run_manifest.json").exists()
    assert not (run_dir / "resolved_config.json.tmp").exists()
    assert not (run_dir / "run_manifest.json.tmp").exists()
    assert fsynced[-1] == run_dir


def test_manifest_second_write_failure_rolls_back_resolved_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_launch

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = _config(run_dir)
    source = tmp_path / "source.json"
    invocation = _invocation(source, config, monkeypatch)
    original_link = ling_launch.os.link

    def fail_manifest_link(source_path, destination, *, follow_symlinks):
        if Path(destination).name == "run_manifest.json":
            raise OSError("injected manifest link failure")
        return original_link(
            source_path,
            destination,
            follow_symlinks=follow_symlinks,
        )

    monkeypatch.setattr(ling_launch.os, "link", fail_manifest_link)
    with pytest.raises(RuntimeError, match="injected manifest link failure"):
        _publish(run_dir, config, _provenance(), invocation)

    assert not (run_dir / "resolved_config.json").exists()
    assert not (run_dir / "run_manifest.json").exists()
    assert not (run_dir / "resolved_config.json.tmp").exists()
    assert not (run_dir / "run_manifest.json.tmp").exists()


def test_rollback_never_unlinks_attacker_replacement_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_launch

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = _config(run_dir)
    source = tmp_path / "source.json"
    invocation = _invocation(source, config, monkeypatch)
    attacker = b"attacker replacement\n"

    def replace_manifest_then_fail(*args, **kwargs):
        del args, kwargs
        manifest = run_dir / "run_manifest.json"
        manifest.unlink()
        manifest.write_bytes(attacker)
        raise RuntimeError("injected final verification failure")

    monkeypatch.setattr(
        ling_launch,
        "verify_launch_bundle",
        replace_manifest_then_fail,
    )
    with pytest.raises(RuntimeError, match="rollback.*replaced|rollback.*unsafe"):
        _publish(run_dir, config, _provenance(), invocation)

    assert (run_dir / "run_manifest.json").read_bytes() == attacker
    assert not (run_dir / "resolved_config.json").exists()
    assert not (run_dir / "resolved_config.json.tmp").exists()
    assert not (run_dir / "run_manifest.json.tmp").exists()


def test_launch_bundle_rejects_incomplete_corpus_sample_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())

    with pytest.raises((TypeError, ValueError, RuntimeError), match="corpus estimate"):
        publish_launch_bundle_atomic(
            run_dir,
            _config(run_dir),
            _provenance(),
            _invocation(config_path, _config(run_dir), monkeypatch),
            corpus_estimate={"sampled_rows": 1},
        )


def test_launch_bundle_roundtrip_binds_process_config_and_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir(mode=0o700)
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    invocation = _invocation(config_path, config, monkeypatch)

    published = publish_launch_bundle_atomic(
        run_dir,
        config,
        provenance,
        invocation,
        corpus_estimate=_corpus_estimate(),
    )
    verified = verify_launch_bundle(
        run_dir,
        expected_config=config,
        expected_provenance=provenance,
        expected_corpus_estimate=_corpus_estimate(),
        require_live_process=True,
    )

    assert published == verified
    assert verified.pid == os.getpid()
    assert verified.argv == invocation.argv
    assert verified.argv_process_offset >= 0
    assert verified.state == "preflight_complete"
    assert verified.corpus_estimate == _corpus_estimate()
    assert verified.resolved_config_path == run_dir / "resolved_config.json"
    assert verified.manifest_path == run_dir / "run_manifest.json"
    assert verified.resolved_config_sha256 == hashlib.sha256(
        verified.resolved_config_path.read_bytes()
    ).hexdigest()
    assert not (run_dir / "resolved_config.json.tmp").exists()
    assert not (run_dir / "run_manifest.json.tmp").exists()


@pytest.mark.parametrize("name", ("resolved_config.json", "run_manifest.json"))
def test_launch_bundle_rejects_any_stale_temporary(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    _publish(run_dir, config, provenance, _invocation(config_path, config, monkeypatch))
    (run_dir / f"{name}.tmp").write_bytes(b"stale")

    with pytest.raises(FileExistsError, match="temporary"):
        verify_launch_bundle(
            run_dir,
            expected_config=config,
            expected_provenance=provenance,
            require_live_process=False,
        )


def test_launch_bundle_rejects_resolved_config_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    _publish(run_dir, config, provenance, _invocation(config_path, config, monkeypatch))
    with (run_dir / "resolved_config.json").open("ab") as handle:
        handle.write(b"\n")

    with pytest.raises(RuntimeError, match="resolved config digest"):
        verify_launch_bundle(
            run_dir,
            expected_config=config,
            expected_provenance=provenance,
            require_live_process=False,
        )


def test_launch_bundle_rejects_manifest_self_digest_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    _publish(run_dir, config, provenance, _invocation(config_path, config, monkeypatch))
    manifest = run_dir / "run_manifest.json"
    payload = json.loads(manifest.read_bytes())
    payload["payload"]["argv"].append("--tampered")
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RuntimeError, match="manifest self digest"):
        verify_launch_bundle(
            run_dir,
            expected_config=config,
            expected_provenance=provenance,
            require_live_process=False,
        )


def test_launch_bundle_rejects_argv_cmdline_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    _publish(run_dir, config, provenance, _invocation(config_path, config, monkeypatch))
    manifest = run_dir / "run_manifest.json"
    envelope = json.loads(manifest.read_bytes())
    envelope["payload"]["argv"][-1] += "-tampered"
    envelope["digest"] = _canonical_digest(envelope["payload"])
    manifest.write_bytes(
        json.dumps(
            envelope, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        + b"\n"
    )

    with pytest.raises(RuntimeError, match="argv/cmdline"):
        verify_launch_bundle(
            run_dir,
            expected_config=config,
            expected_provenance=provenance,
            require_live_process=True,
        )


def test_launch_bundle_rejects_symlink_artifact(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = _config(run_dir)
    external = tmp_path / "external.json"
    external.write_text("{}", encoding="utf-8")
    (run_dir / "resolved_config.json").symlink_to(external)

    with pytest.raises(RuntimeError, match="symlink"):
        verify_launch_bundle(
            run_dir,
            expected_config=config,
            expected_provenance=_provenance(),
            require_live_process=False,
        )


def test_launch_bundle_rejects_pid_start_tick_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    _publish(run_dir, config, provenance, _invocation(config_path, config, monkeypatch))
    manifest = run_dir / "run_manifest.json"
    envelope = json.loads(manifest.read_bytes())
    envelope["payload"]["process_start_ticks"] = 1
    envelope["digest"] = _canonical_digest(envelope["payload"])
    manifest.write_bytes(
        json.dumps(
            envelope, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        + b"\n"
    )

    with pytest.raises(RuntimeError, match="process identity"):
        verify_launch_bundle(
            run_dir,
            expected_config=config,
            expected_provenance=provenance,
            require_live_process=True,
        )


def test_launch_bundle_rejects_missing_executable_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    _publish(run_dir, config, provenance, _invocation(config_path, config, monkeypatch))
    manifest = run_dir / "run_manifest.json"
    envelope = json.loads(manifest.read_bytes())
    envelope["payload"]["executable"] = str(tmp_path / "missing-python")
    envelope["digest"] = _canonical_digest(envelope["payload"])
    manifest.write_bytes(
        json.dumps(
            envelope, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        + b"\n"
    )

    with pytest.raises(RuntimeError, match="executable identity"):
        verify_launch_bundle(
            run_dir,
            expected_config=config,
            expected_provenance=provenance,
            require_live_process=False,
        )


def test_publish_rejects_existing_artifact_without_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "resolved_config.json").write_text("existing", encoding="utf-8")
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())

    with pytest.raises(FileExistsError, match="already exists"):
        publish_launch_bundle_atomic(
            run_dir,
            _config(run_dir),
            _provenance(),
            _invocation(config_path, _config(run_dir), monkeypatch),
            corpus_estimate=_corpus_estimate(),
        )


def test_exclusive_publish_race_never_overwrites_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ling_launch

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    destination = run_dir / "resolved_config.json"
    original_link = ling_launch.os.link

    def race(source, target, *, follow_symlinks):
        Path(target).write_bytes(b"racer-wins")
        return original_link(source, target, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(ling_launch.os, "link", race)
    with pytest.raises(FileExistsError, match="appeared during exclusive publish"):
        publish_launch_bundle_atomic(
            run_dir,
            _config(run_dir),
            _provenance(),
            _invocation(config_path, _config(run_dir), monkeypatch),
            corpus_estimate=_corpus_estimate(),
        )
    assert destination.read_bytes() == b"racer-wins"
