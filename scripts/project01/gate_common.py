#!/usr/bin/env python3
"""Shared helpers for the Project 01 teacher reproduction gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_PROMPTS = Path("prompts/gemma4_26b_a4b_100.jsonl")
DEFAULT_GOLDEN = Path("reports/gemma4_26b_a4b_golden_outputs.jsonl")
DEFAULT_CANDIDATE = Path("reports/gemma4_26b_a4b_candidate_outputs.jsonl")
DEFAULT_REPORT = Path("reports/gemma4_26b_a4b_lmstudio_comparison.md")
DEFAULT_LMSTUDIO_BASE_URL = "http://localhost:1234/v1"
DEFAULT_LMSTUDIO_API_KEY = "lm-studio"
DEFAULT_LMSTUDIO_APPIMAGE = Path("/home/admin/Downloads/LM-Studio-0.4.12-1-x64.AppImage")
DEFAULT_LMSTUDIO_MODEL_ID = "google/gemma-4-26b-a4b"
DEFAULT_LMSTUDIO_MODEL_DIR = Path("/mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-GGUF")
DEFAULT_LMSTUDIO_MODEL_KEY = "gemma-4-26B-A4B-it-Q8_0.gguf"
DEFAULT_Q4_GGUF = Path(
    "/mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/"
    "gemma-4-26B-A4B-it-QAT-Q4_0.gguf"
)
DEFAULT_FP16_BASELINE_CHECKPOINT = Path(
    "/home/admin/Workspace/project01_checkpoints/gemma4_26b_a4b_it_q8_0_fp16_npy_tree_branchnormfix"
)
DEFAULT_Q4_DERIVED_FP16_CHECKPOINT = Path(
    "/home/admin/Workspace/project01_checkpoints/gemma4_26b_a4b_it_qat_q4_0_fp16_npy_tree"
)
DEFAULT_TOKENIZER = Path("cache/gemma/tokenizer/tokenizer_gemma4.model")
DEFAULT_CACHE_LENGTH = 4096
DEFAULT_PAD_LENGTH = (512, 1024, 2048, 4096)
DEFAULT_BATCH_SIZE = 1
DEFAULT_TOP_K = 20
DEFAULT_COMPARISON_PROMPT = "Explain why the sky appears blue during the day."
DEFAULT_TORCH_CANDIDATE = Path("reports/gemma4_26b_a4b_torch_fp16_outputs.jsonl")
DEFAULT_TORCH_CACHE_LOGITS_JSON = Path("reports/gemma4_26b_a4b_prompt7_torch_cache_logits.json")
DEFAULT_TORCH_CACHE_LOGITS_NPY = Path("reports/gemma4_26b_a4b_prompt7_torch_cache_logits.npy")
DEFAULT_TORCH_2048_RESULT = Path("reports/gemma4_26b_a4b_torch_fp16_compiled_prompt7_max2048.json")
DEFAULT_TORCH_2048_PROGRESS = Path("reports/gemma4_26b_a4b_torch_fp16_compiled_prompt7_max2048_progress.json")
DEFAULT_TORCH_Q4_COMPARE = Path("reports/gemma4_26b_a4b_torch_q4_cpu_compare.json")
DEFAULT_GGUF_METADATA_REPORT = Path("reports/gemma4_26b_a4b_gguf_metadata.json")
DEFAULT_RESUME = True
DEFAULT_LAUNCH_LMSTUDIO = False
DEFAULT_LMSTUDIO_SLEEP_AFTER_LAUNCH = 3.0

DEFAULT_SETTINGS: dict[str, Any] = {
    "temperature": 0.0,
    "top_p": 1.0,
    "max_new_tokens": 2048,
    "system_prompt": "",
    "chat_template": "Gemma 4 chat format via runtime tokenizer",
    "stop_tokens": None,
}


def render_gguf_chat_prompt(prompt: str, *, system_prompt: str = "") -> str:
    turns: list[str] = []
    if system_prompt.strip():
        turns.append(f"<|turn>system\n{system_prompt.strip()}<turn|>")
    turns.append(f"<|turn>user\n{prompt.strip()}<turn|>")
    turns.append("<|turn>model\n<|channel>thought\n<channel|>")
    return "\n".join(turns)


def trim_prediction_buffer(token_ids: list[int]) -> list[int]:
    ids = [int(token_id) for token_id in token_ids]
    try:
        first_pad = ids.index(0)
    except ValueError:
        return ids
    return ids[:first_pad]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSONL: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            records.append(value)
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def load_prompts(path: Path) -> list[dict[str, Any]]:
    prompts = read_jsonl(path)
    seen: set[int] = set()
    for record in prompts:
        prompt_id = record.get("id")
        prompt = record.get("prompt")
        if not isinstance(prompt_id, int):
            raise ValueError(f"{path}: prompt id must be an int: {record!r}")
        if prompt_id in seen:
            raise ValueError(f"{path}: duplicate prompt id {prompt_id}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path}: prompt {prompt_id} has empty text")
        seen.add(prompt_id)
    return sorted(prompts, key=lambda item: item["id"])


def output_map(records: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    mapped: dict[int, dict[str, Any]] = {}
    for record in records:
        prompt_id = record.get("id")
        if not isinstance(prompt_id, int):
            raise ValueError(f"output row has invalid id: {record!r}")
        if prompt_id in mapped:
            raise ValueError(f"duplicate output id {prompt_id}")
        mapped[prompt_id] = record
    return mapped


def markdown_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("|", "\\|")
    text = text.replace("\n", "<br>")
    return text


def normalize_for_comparison(text: str) -> str:
    return " ".join(text.strip().split())
