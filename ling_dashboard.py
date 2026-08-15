#!/usr/bin/env python3
"""Strict projection and reconstruction of Ling training dashboard metrics."""

from __future__ import annotations

import math
from collections.abc import Mapping


RAW_SECONDS_TO_FPS = {
    "performance/teacher_target_seconds": "performance/teacher_target_fps",
    "performance/student_forward_seconds": "performance/student_forward_fps",
    "performance/loss_backward_seconds": "performance/loss_backward_fps",
}


def _metric_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise FloatingPointError(f"{label} must be finite")
    return number


def project_training_metrics(values: Mapping[str, object]) -> dict[str, float]:
    """Project durable raw metrics into the requested TensorBoard units."""

    if not isinstance(values, Mapping) or not values:
        raise TypeError("training metric projection requires a nonempty mapping")
    projected: dict[str, float] = {}
    for name, value in values.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"training metric projection name is invalid: {name!r}")
        projected[name] = _metric_number(value, f"training metric {name}")
    for seconds_name, fps_name in RAW_SECONDS_TO_FPS.items():
        if seconds_name not in projected:
            continue
        if fps_name in projected:
            raise ValueError(
                "training metric projection collision between raw and derived tags: "
                f"{seconds_name!r}/{fps_name!r}"
            )
        elapsed = projected.pop(seconds_name)
        if elapsed <= 0:
            raise ValueError(f"training metric {seconds_name} must be positive")
        projected[fps_name] = 1.0 / elapsed
    return dict(sorted(projected.items()))


__all__ = ["RAW_SECONDS_TO_FPS", "project_training_metrics"]
