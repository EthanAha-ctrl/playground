from __future__ import annotations

import copy
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

import ling_contract
from ling_contract import (
    LEGACY_RUNTIME_RECEIPT_SCHEMA_VERSION,
    migrate_runtime_receipt_v1_to_v2,
    runtime_receipt_transaction_lock,
)
from migrate_ling_runtime_receipt import (
    ProcessIdentity,
    TrainingHealthSnapshot,
    _exact_tmux_target,
    _is_tensorboard_process,
    _process_identity,
    assert_health_continuity,
)
from test_install_ling_runtime import (
    _canonical_digest,
    _current_installed_inventories,
    _runtime_receipt_fixture,
    _runtime_snapshot,
)


def _legacy_runtime_receipt(tmp_path: Path):
    (
        config,
        provenance,
        xformers_snapshot,
        receipt_path,
        _,
        _,
        installed_roots,
    ) = _runtime_receipt_fixture(tmp_path)
    envelope = json.loads(receipt_path.read_text(encoding="utf-8"))
    del envelope["payload"]["runtime"]["packages"]["setuptools"]
    for key in (
        "torch_attention_meta_patch",
        "static_kda_source_digest",
        "patched_file_hashes",
        "static_attention_backend",
        "static_attention_probe",
    ):
        del envelope["payload"][key]
    envelope["schema_version"] = LEGACY_RUNTIME_RECEIPT_SCHEMA_VERSION
    envelope["digest"] = _canonical_digest(
        {
            "schema_version": envelope["schema_version"],
            "payload": envelope["payload"],
        }
    )
    receipt_path.write_text(json.dumps(envelope), encoding="utf-8")
    return (
        config,
        provenance,
        xformers_snapshot,
        receipt_path,
        _current_installed_inventories(installed_roots),
        envelope,
    )


def _migrate(fixture: tuple[object, ...]):
    config, provenance, xformers_snapshot, receipt_path, inventories, _ = fixture
    return migrate_runtime_receipt_v1_to_v2(
        config,
        receipt_path,
        provenance=provenance,
        xformers_snapshot=xformers_snapshot,
        installed_inventories=inventories,
        cuda_toolkit=ling_contract.expected_cuda_toolkit_snapshot(config),
        runtime_snapshot=_runtime_snapshot(),
    )


def _file_state(path: Path) -> tuple[bytes, tuple[int, int]]:
    metadata = os.lstat(path)
    return path.read_bytes(), (metadata.st_dev, metadata.st_ino)


def test_valid_legacy_receipt_migrates_in_place_to_static_attention_schema(
    tmp_path: Path,
) -> None:
    fixture = _legacy_runtime_receipt(tmp_path)
    receipt_path = fixture[3]
    legacy = copy.deepcopy(fixture[5])

    migrated = _migrate(fixture)

    on_disk = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert migrated == on_disk
    assert on_disk["schema_version"] == 2
    assert on_disk["payload"]["runtime"]["packages"]["setuptools"] == "80.9.0"
    added_keys = set(on_disk["payload"]) - set(legacy["payload"])
    assert added_keys == {
        "torch_attention_meta_patch",
        "static_kda_source_digest",
        "patched_file_hashes",
        "static_attention_backend",
    }
    assert "static_attention_probe" not in on_disk["payload"]
    migrated_legacy_fields = copy.deepcopy(on_disk["payload"])
    del migrated_legacy_fields["runtime"]["packages"]["setuptools"]
    for key in added_keys:
        del migrated_legacy_fields[key]
    assert migrated_legacy_fields == legacy["payload"]
    assert on_disk["digest"] == hashlib.sha256(
        json.dumps(
            {
                "schema_version": 2,
                "payload": on_disk["payload"],
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


@pytest.mark.parametrize("drift", ("digest", "package", "setuptools"))
def test_invalid_legacy_receipt_fails_without_modifying_source(
    tmp_path: Path,
    drift: str,
) -> None:
    fixture = _legacy_runtime_receipt(tmp_path)
    receipt_path = fixture[3]
    envelope = json.loads(receipt_path.read_text(encoding="utf-8"))
    if drift == "digest":
        envelope["digest"] = "0" * 64
    elif drift == "package":
        envelope["payload"]["runtime"]["packages"]["tensorboard"] = "2.21.0"
        envelope["digest"] = _canonical_digest(
            {"schema_version": 1, "payload": envelope["payload"]}
        )
    elif drift == "setuptools":
        runtime = _runtime_snapshot()
        runtime["packages"]["setuptools"] = "84.0.0"
        before = _file_state(receipt_path)
        with pytest.raises(RuntimeError, match="setuptools"):
            config, provenance, xformers, path, inventories, _ = fixture
            migrate_runtime_receipt_v1_to_v2(
                config,
                path,
                provenance=provenance,
                xformers_snapshot=xformers,
                installed_inventories=inventories,
                cuda_toolkit=ling_contract.expected_cuda_toolkit_snapshot(config),
                runtime_snapshot=runtime,
            )
        assert _file_state(receipt_path) == before
        return
    else:
        raise AssertionError(drift)
    receipt_path.write_text(json.dumps(envelope), encoding="utf-8")
    before = _file_state(receipt_path)

    with pytest.raises(RuntimeError, match="runtime receipt"):
        _migrate(fixture)

    assert _file_state(receipt_path) == before


def test_symlink_receipt_is_rejected_without_touching_target(tmp_path: Path) -> None:
    fixture = _legacy_runtime_receipt(tmp_path)
    receipt_path = fixture[3]
    target = receipt_path.with_name("real-runtime.json")
    receipt_path.replace(target)
    receipt_path.symlink_to(target.name)
    before = _file_state(target)
    redirected = (*fixture[:3], receipt_path, *fixture[4:])

    with pytest.raises(RuntimeError, match="symlink|unsafe"):
        _migrate(redirected)

    assert receipt_path.is_symlink()
    assert _file_state(target) == before


def test_stale_migration_temporary_is_fatal_and_source_is_unchanged(
    tmp_path: Path,
) -> None:
    fixture = _legacy_runtime_receipt(tmp_path)
    receipt_path = fixture[3]
    temporary = receipt_path.with_name(receipt_path.name + ".v2.tmp")
    temporary.write_text("stale\n", encoding="utf-8")
    before = _file_state(receipt_path)

    with pytest.raises(FileExistsError, match="temporary"):
        _migrate(fixture)

    assert _file_state(receipt_path) == before
    assert temporary.read_text(encoding="utf-8") == "stale\n"


def test_source_identity_change_before_replace_is_fatal_and_temp_is_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _legacy_runtime_receipt(tmp_path)
    receipt_path = fixture[3]
    before = _file_state(receipt_path)
    actual_identity = ling_contract._runtime_receipt_identity
    calls = 0

    def drifting_identity(path: Path):
        nonlocal calls
        identity = actual_identity(path)
        calls += 1
        if calls == 2:
            return (*identity[:-1], identity[-1] + 1)
        return identity

    monkeypatch.setattr(ling_contract, "_runtime_receipt_identity", drifting_identity)

    with pytest.raises(RuntimeError, match="source identity changed"):
        _migrate(fixture)

    assert _file_state(receipt_path) == before
    assert not receipt_path.with_name(receipt_path.name + ".v2.tmp").exists()


def test_runtime_receipt_transaction_lock_is_nonblocking_and_persistent(
    tmp_path: Path,
) -> None:
    receipt_path = tmp_path / "ling-runtime.json"

    with runtime_receipt_transaction_lock(receipt_path):
        with pytest.raises(RuntimeError, match="transaction lock is busy"):
            with runtime_receipt_transaction_lock(receipt_path):
                raise AssertionError("unreachable")

    lock_path = receipt_path.with_name(receipt_path.name + ".lock")
    assert lock_path.is_file()
    assert not lock_path.is_symlink()


def test_runtime_receipt_transaction_lock_rejects_symlink(tmp_path: Path) -> None:
    receipt_path = tmp_path / "ling-runtime.json"
    target = tmp_path / "lock-target"
    target.write_text("unsafe\n", encoding="utf-8")
    receipt_path.with_name(receipt_path.name + ".lock").symlink_to(target.name)

    with pytest.raises(RuntimeError, match="transaction lock"):
        with runtime_receipt_transaction_lock(receipt_path):
            raise AssertionError("unreachable")


def test_migrator_holds_the_shared_transaction_lock(tmp_path: Path) -> None:
    fixture = _legacy_runtime_receipt(tmp_path)
    receipt_path = fixture[3]
    before = _file_state(receipt_path)

    with runtime_receipt_transaction_lock(receipt_path):
        with pytest.raises(RuntimeError, match="transaction lock is busy"):
            _migrate(fixture)

    assert _file_state(receipt_path) == before


def _health_snapshot() -> TrainingHealthSnapshot:
    return TrainingHealthSnapshot(
        trainer=ProcessIdentity(101, 1001, "a" * 64),
        engine_core=ProcessIdentity(102, 1002, "b" * 64),
        tensorboard=ProcessIdentity(103, 1003, "c" * 64),
        trainer_session_alive=True,
        tensorboard_session_alive=True,
        trainer_gpu_memory_mib=5000,
        engine_core_gpu_memory_mib=9000,
        global_tokens=113_000_000,
        optimizer_steps=833,
        tensorboard_runs=("training",),
    )


def test_health_continuity_accepts_identical_processes_and_advancing_tokens() -> None:
    before = _health_snapshot()
    after = replace(
        before,
        global_tokens=before.global_tokens + 8192,
        optimizer_steps=before.optimizer_steps + 1,
    )

    assert_health_continuity(before, after, require_advance=True)


@pytest.mark.parametrize(
    "after",
    (
        replace(_health_snapshot(), trainer=ProcessIdentity(201, 2001, "d" * 64)),
        replace(_health_snapshot(), tensorboard_session_alive=False),
        replace(_health_snapshot(), trainer_gpu_memory_mib=None),
        replace(_health_snapshot(), tensorboard_runs=()),
        replace(_health_snapshot(), global_tokens=112_999_999),
    ),
)
def test_health_continuity_rejects_process_or_metric_regression(
    after: TrainingHealthSnapshot,
) -> None:
    with pytest.raises(RuntimeError, match="health|identity|GPU|TensorBoard|regressed"):
        assert_health_continuity(_health_snapshot(), after, require_advance=False)


def test_health_continuity_requires_bounded_token_advancement() -> None:
    before = _health_snapshot()

    with pytest.raises(RuntimeError, match="did not advance"):
        assert_health_continuity(before, before, require_advance=True)


def test_tensorboard_identity_does_not_match_its_data_server_logdir() -> None:
    assert _is_tensorboard_process(
        "tensorboard",
        (
            "/venv/bin/python",
            "/venv/bin/tensorboard",
            "--logdir",
            "/runs/tensorboard",
        ),
    )
    assert not _is_tensorboard_process(
        "server",
        (
            "/venv/site-packages/tensorboard_data_server/bin/server",
            "--logdir=/runs/tensorboard",
        ),
    )


def test_process_identity_rejects_stat_change_around_cmdline_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = iter(((1, 1001), (1, 2002)))
    monkeypatch.setattr(
        "migrate_ling_runtime_receipt._process_stat",
        lambda _: next(calls),
    )
    monkeypatch.setattr(
        "migrate_ling_runtime_receipt._process_cmdline",
        lambda _: (b"python\0trainer.py\0", ("python", "trainer.py")),
    )

    with pytest.raises(RuntimeError, match="changed while reading identity"):
        _process_identity(123)


def test_tmux_targets_are_exact_and_reject_unsafe_names() -> None:
    assert _exact_tmux_target("ling-router-phase1") == "=ling-router-phase1"
    with pytest.raises(RuntimeError, match="unsafe tmux session"):
        _exact_tmux_target("ling router")
