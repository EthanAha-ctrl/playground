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


def _invocation(config_path: Path, config=None) -> LaunchInvocation:
    if config is None:
        raise TypeError("test launch invocation requires the resolved config")
    config_path.write_text(
        json.dumps(resolved_config_payload(config), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    cmdline = tuple(
        os.fsdecode(value)
        for value in Path("/proc/self/cmdline").read_bytes().split(b"\0")
        if value
    )
    return capture_launch_invocation(
        cmdline[1:],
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
) -> None:
    config = _config(tmp_path / "run")
    config_path = tmp_path / "source.json"
    config_path.write_text('{"tampered":true}\n', encoding="utf-8")
    cmdline = tuple(
        os.fsdecode(value)
        for value in Path("/proc/self/cmdline").read_bytes().split(b"\0")
        if value
    )

    with pytest.raises(RuntimeError, match="source config semantic identity mismatch"):
        capture_launch_invocation(
            cmdline[1:],
            executable=Path(os.sys.executable),
            config_path=config_path,
            expected_config=config,
        )


def test_launch_bundle_rejects_incomplete_corpus_sample_schema(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())

    with pytest.raises((TypeError, ValueError, RuntimeError), match="corpus estimate"):
        publish_launch_bundle_atomic(
            run_dir,
            _config(run_dir),
            _provenance(),
            _invocation(config_path, _config(run_dir)),
            corpus_estimate={"sampled_rows": 1},
        )


def test_launch_bundle_roundtrip_binds_process_config_and_provenance(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir(mode=0o700)
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    invocation = _invocation(config_path, config)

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
    tmp_path: Path, name: str
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    _publish(run_dir, config, provenance, _invocation(config_path, config))
    (run_dir / f"{name}.tmp").write_bytes(b"stale")

    with pytest.raises(FileExistsError, match="temporary"):
        verify_launch_bundle(
            run_dir,
            expected_config=config,
            expected_provenance=provenance,
            require_live_process=False,
        )


def test_launch_bundle_rejects_resolved_config_tampering(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    _publish(run_dir, config, provenance, _invocation(config_path, config))
    with (run_dir / "resolved_config.json").open("ab") as handle:
        handle.write(b"\n")

    with pytest.raises(RuntimeError, match="resolved config digest"):
        verify_launch_bundle(
            run_dir,
            expected_config=config,
            expected_provenance=provenance,
            require_live_process=False,
        )


def test_launch_bundle_rejects_manifest_self_digest_tampering(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    _publish(run_dir, config, provenance, _invocation(config_path, config))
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


def test_launch_bundle_rejects_argv_cmdline_tampering(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    _publish(run_dir, config, provenance, _invocation(config_path, config))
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


def test_launch_bundle_rejects_pid_start_tick_drift(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    _publish(run_dir, config, provenance, _invocation(config_path, config))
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


def test_launch_bundle_rejects_missing_executable_identity(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = tmp_path / "source.json"
    config_path.write_bytes(CONFIG_PATH.read_bytes())
    config = _config(run_dir)
    provenance = _provenance()
    _publish(run_dir, config, provenance, _invocation(config_path, config))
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


def test_publish_rejects_existing_artifact_without_overwrite(tmp_path: Path) -> None:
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
            _invocation(config_path, _config(run_dir)),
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
            _invocation(config_path, _config(run_dir)),
            corpus_estimate=_corpus_estimate(),
        )
    assert destination.read_bytes() == b"racer-wins"
