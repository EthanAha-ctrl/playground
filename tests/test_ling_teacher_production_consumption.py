from __future__ import annotations

import inspect

import ling_phase1
import ling_phase2


def test_all_training_teacher_construction_points_consume_selected_mode() -> None:
    phase1_source = inspect.getsource(ling_phase1)
    phase1_training_source = inspect.getsource(ling_phase1.run_phase1)
    phase2_open_source = inspect.getsource(
        ling_phase2.ProductionPhase2Runtime.open_teacher
    )

    assert phase1_source.count("mode=require_selected_teacher_mode(context.config)") == 1
    assert "LingTeacher(" not in phase1_training_source
    assert "_launch_phase1_pinned_fleet(" in phase1_training_source
    assert "require_selected_teacher_mode(context.config)" in phase1_training_source
    assert "mode=require_selected_teacher_mode(context.config)" in phase2_open_source
    assert "LingTeacher(context.config)" not in phase1_source
