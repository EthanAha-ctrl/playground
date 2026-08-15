from __future__ import annotations

import json
from pathlib import Path

import pytest

from ling_dashboard import rebuild_training_history


PROVENANCE = "a" * 64


class _Writer:
    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []
        self.flushed = 0
        self.closed = 0

    def add_scalar(self, name: str, value: float, step: int) -> None:
        self.scalars.append((name, value, step))

    def flush(self) -> None:
        self.flushed += 1

    def close(self) -> None:
        self.closed += 1


def _metrics(*, norm: float | None) -> dict[str, float]:
    result = {
        "loss/total": 1.0,
        "performance/teacher_target_seconds": 2.0,
        "performance/student_forward_seconds": 0.25,
        "performance/loss_backward_seconds": 0.5,
    }
    if norm is not None:
        result["optimization/gradient_norm"] = norm
    return result


def _record(tokens: int, steps: int, *, norm: float | None) -> dict[str, object]:
    return {
        "global_tokens": tokens,
        "optimizer_steps": steps,
        "metrics": _metrics(norm=norm),
        "provenance_digest": PROVENANCE,
    }


def _write(path: Path, records: list[dict[str, object]]) -> bytes:
    payload = b"".join(
        (
            json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n"
        ).encode("utf-8")
        for record in records
    )
    path.write_bytes(payload)
    return payload


def _rebuild(
    tmp_path: Path,
    records: list[dict[str, object]],
    *,
    checkpoint_tokens: int,
    checkpoint_elapsed_seconds: float = 10.0,
    interval_tokens: int = 2_000_000,
):
    metrics_path = tmp_path / "metrics.jsonl"
    original = _write(metrics_path, records)
    destination = tmp_path / "rebuilt"
    writer = _Writer()
    factory_calls = []

    def writer_factory(path: Path, purge_step: int):
        factory_calls.append((path, purge_step))
        return writer

    report = rebuild_training_history(
        metrics_path,
        destination,
        checkpoint_tokens=checkpoint_tokens,
        checkpoint_elapsed_seconds=checkpoint_elapsed_seconds,
        interval_tokens=interval_tokens,
        provenance_digest=PROVENANCE,
        writer_factory=writer_factory,
    )
    return report, writer, factory_calls, metrics_path, original, destination


def test_rebuild_aggregates_tps_removes_legacy_zero_and_truncates_to_checkpoint(
    tmp_path,
):
    records = [
        _record(1_000_000, 0, norm=0.0),
        _record(2_000_000, 1, norm=0.75),
        _record(2_500_000, 1, norm=0.0),
    ]
    report, writer, calls, metrics_path, original, destination = _rebuild(
        tmp_path,
        records,
        checkpoint_tokens=2_000_000,
        checkpoint_elapsed_seconds=800.0,
    )

    assert report.records_seen == 3
    assert report.records_written == 1
    assert report.gradient_norm_points == 1
    assert report.checkpoint_tokens == 2_000_000
    assert calls == [(destination, 0)]
    assert destination.is_dir()
    assert writer.flushed >= 1
    assert writer.closed == 1
    assert metrics_path.read_bytes() == original

    by_step: dict[int, dict[str, float]] = {}
    for name, value, step in writer.scalars:
        by_step.setdefault(step, {})[name] = value
    assert set(by_step) == {2_000_000}
    point = by_step[2_000_000]
    assert point["performance/teacher_target_tokens_per_second"] == 500_000.0
    assert point["performance/student_forward_tokens_per_second"] == 4_000_000.0
    assert point["performance/loss_backward_tokens_per_second"] == 2_000_000.0
    assert point["performance/end_to_end_tokens_per_second"] == 2_500.0
    assert point["optimization/gradient_norm"] == 0.75
    assert not any(name.endswith("_fps") for name in point)
    assert not any(
        name.endswith("_seconds") for name, ignored_value, ignored_step in writer.scalars
    )
    assert all(step <= 2_000_000 for ignored_name, ignored_value, step in writer.scalars)


@pytest.mark.parametrize(
    ("records", "match"),
    [
        (
            [
                _record(8_192, 0, norm=0.0),
                {**_record(16_384, 1, norm=0.5), "provenance_digest": "b" * 64},
            ],
            "provenance",
        ),
        (
            [_record(8_192, 0, norm=0.0), _record(8_191, 1, norm=0.5)],
            "global tokens",
        ),
        (
            [_record(8_192, 0, norm=0.0), _record(16_384, 2, norm=0.5)],
            "optimizer step",
        ),
        (
            [_record(8_192, 0, norm=0.25), _record(16_384, 1, norm=0.5)],
            "non-step",
        ),
        (
            [_record(8_192, 0, norm=0.0), _record(16_384, 1, norm=0.0)],
            "step.*positive",
        ),
        (
            [_record(8_192, 0, norm=0.0), _record(16_384, 1, norm=None)],
            "step.*gradient norm",
        ),
    ],
)
def test_rebuild_rejects_inconsistent_history(tmp_path, records, match):
    metrics_path = tmp_path / "metrics.jsonl"
    _write(metrics_path, records)
    with pytest.raises((RuntimeError, ValueError), match=match):
        rebuild_training_history(
            metrics_path,
            tmp_path / "rebuilt",
            checkpoint_tokens=16_384,
            checkpoint_elapsed_seconds=10.0,
            provenance_digest=PROVENANCE,
            writer_factory=lambda path, purge_step: _Writer(),
        )


def test_rebuild_rejects_nonpositive_elapsed_value(tmp_path):
    record = _record(8_192, 0, norm=0.0)
    record["metrics"]["performance/teacher_target_seconds"] = 0.0
    metrics_path = tmp_path / "metrics.jsonl"
    _write(metrics_path, [record])
    with pytest.raises(ValueError, match="positive"):
        rebuild_training_history(
            metrics_path,
            tmp_path / "rebuilt",
            checkpoint_tokens=8_192,
            checkpoint_elapsed_seconds=10.0,
            provenance_digest=PROVENANCE,
            writer_factory=lambda path, purge_step: _Writer(),
        )


def test_rebuild_rejects_torn_jsonl_tail(tmp_path):
    metrics_path = tmp_path / "metrics.jsonl"
    metrics_path.write_bytes(
        (
            json.dumps(_record(8_192, 0, norm=0.0), separators=(",", ":"))
            + "\n"
        ).encode("utf-8")
        + b'{"torn":'
    )
    with pytest.raises(RuntimeError, match="complete newline"):
        rebuild_training_history(
            metrics_path,
            tmp_path / "rebuilt",
            checkpoint_tokens=8_192,
            checkpoint_elapsed_seconds=10.0,
            provenance_digest=PROVENANCE,
            writer_factory=lambda path, purge_step: _Writer(),
        )


def test_rebuild_rejects_symlink_destination(tmp_path):
    metrics_path = tmp_path / "metrics.jsonl"
    _write(metrics_path, [_record(8_192, 0, norm=0.0)])
    external = tmp_path / "external"
    external.mkdir()
    destination = tmp_path / "rebuilt"
    destination.symlink_to(external, target_is_directory=True)
    with pytest.raises((FileExistsError, RuntimeError), match="destination"):
        rebuild_training_history(
            metrics_path,
            destination,
            checkpoint_tokens=8_192,
            checkpoint_elapsed_seconds=10.0,
            provenance_digest=PROVENANCE,
            writer_factory=lambda path, purge_step: _Writer(),
        )
