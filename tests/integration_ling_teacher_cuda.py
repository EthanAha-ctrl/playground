from __future__ import annotations

from smoke_vllm_ling_teacher_taps import run_smoke


def test_real_ling_fp8_teacher_extracts_thirteen_targets() -> None:
    summaries = run_smoke()

    assert len(summaries) == 3
    assert all(summary["slots"] == 13 for summary in summaries)
    assert all(summary["hidden_size"] == 1536 for summary in summaries)
    assert all(summary["dtype"] == "torch.bfloat16" for summary in summaries)
    assert all(summary["router_24_final_max_abs_diff"] > 0 for summary in summaries)

