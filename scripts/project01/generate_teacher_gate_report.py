#!/usr/bin/env python3
"""Generate a side-by-side Markdown report for the Project 01 teacher gate."""

from __future__ import annotations

from gate_common import (
    DEFAULT_CANDIDATE,
    DEFAULT_GOLDEN,
    DEFAULT_PROMPTS,
    DEFAULT_REPORT,
    load_prompts,
    markdown_escape,
    normalize_for_comparison,
    output_map,
    read_jsonl,
)


def classify(golden: str, candidate: str) -> str:
    if normalize_for_comparison(golden) == normalize_for_comparison(candidate):
        return "exact"
    if not candidate.strip():
        return "empty_candidate"
    if "\ufffd" in candidate:
        return "garbled_candidate"
    if "<|turn|>" in candidate or "<start_of_turn>" in candidate or "<end_of_turn>" in candidate:
        return "template_leak"
    golden_len = max(len(normalize_for_comparison(golden)), 1)
    delta = abs(len(normalize_for_comparison(candidate)) - golden_len) / golden_len
    if delta <= 0.25:
        return "near_length"
    return "review"


def main() -> None:
    prompts = load_prompts(DEFAULT_PROMPTS)
    golden = output_map(read_jsonl(DEFAULT_GOLDEN))
    candidate = output_map(read_jsonl(DEFAULT_CANDIDATE))

    counts = {
        "exact_match_count": 0,
        "near_match_count": 0,
        "clear_divergence_count": 0,
        "empty_output_count": 0,
        "garbled_output_count": 0,
        "template_leak_count": 0,
    }
    length_deltas: list[int] = []
    rows: list[str] = []

    for prompt in prompts:
        prompt_id = prompt["id"]
        g = golden.get(prompt_id, {})
        c = candidate.get(prompt_id, {})
        g_text = g.get("response", "")
        c_text = c.get("response", "")
        verdict = classify(g_text, c_text)
        length_deltas.append(len(c_text) - len(g_text))
        if verdict == "exact":
            counts["exact_match_count"] += 1
            pass_value = "auto-exact"
        elif verdict == "near_length":
            counts["near_match_count"] += 1
            pass_value = "review"
        elif verdict == "empty_candidate":
            counts["empty_output_count"] += 1
            counts["clear_divergence_count"] += 1
            pass_value = "no"
        elif verdict == "garbled_candidate":
            counts["garbled_output_count"] += 1
            counts["clear_divergence_count"] += 1
            pass_value = "no"
        elif verdict == "template_leak":
            counts["template_leak_count"] += 1
            counts["clear_divergence_count"] += 1
            pass_value = "no"
        else:
            counts["clear_divergence_count"] += 1
            pass_value = "review"

        notes = f"{verdict}; golden_ms={g.get('latency_ms', '')}; candidate_ms={c.get('latency_ms', '')}"
        rows.append(
            "| {id} | {prompt} | {golden} | {candidate} | {notes} | {pass_value} |".format(
                id=prompt_id,
                prompt=markdown_escape(prompt["prompt"]),
                golden=markdown_escape(g_text),
                candidate=markdown_escape(c_text),
                notes=markdown_escape(notes),
                pass_value=pass_value,
            )
        )

    avg_delta = sum(length_deltas) / len(length_deltas) if length_deltas else 0.0
    DEFAULT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with DEFAULT_REPORT.open("w", encoding="utf-8") as handle:
        handle.write("# Gemma 4 26B A4B Teacher Reproduction Gate\n\n")
        handle.write("Golden: LM Studio GGUF. Candidate: Project01 PyTorch implementation.\n\n")
        handle.write("## Summary\n\n")
        for key, value in counts.items():
            handle.write(f"- `{key}`: {value}\n")
        handle.write(f"- `avg_length_delta`: {avg_delta:.2f}\n\n")
        handle.write("## Side-by-side\n\n")
        handle.write("| # | Prompt | LM Studio GGUF Golden | Our Implementation | Notes | Pass? |\n")
        handle.write("|---|--------|------------------------|--------------------|-------|-------|\n")
        for row in rows:
            handle.write(row + "\n")
    print(f"Wrote report to {DEFAULT_REPORT}")


if __name__ == "__main__":
    main()
