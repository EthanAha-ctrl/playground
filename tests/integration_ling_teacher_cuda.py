from __future__ import annotations

from pathlib import Path

import pytest

from ling_contract import load_config
from ling_teacher import COMPILE_ONLY
from ling_teacher_selection import DEFAULT_TEACHER_SELECTION_ROOT
from ling_teacher_static_gate import run_teacher_production_gate


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/ling_router_distillation.json"
pytestmark = pytest.mark.cuda


def test_real_ling_fp8_teacher_static_progression_on_exact_5070_ti() -> None:
    config = load_config(CONFIG_PATH)

    result = run_teacher_production_gate(
        config,
        device_index=0,
        selection_root=DEFAULT_TEACHER_SELECTION_ROOT,
    )

    assert result.selection.selected_mode == COMPILE_ONLY
    assert result.selection.status == "piecewise-rejected-compile-only-selected"
    assert result.selection_path.is_file()
