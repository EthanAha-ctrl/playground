#!/usr/bin/env python3
"""Collect LM Studio GGUF golden outputs for the Project 01 teacher gate."""

from __future__ import annotations

import subprocess
import time
from typing import Any

from openai import APIConnectionError, OpenAI

from gate_common import (
    DEFAULT_GOLDEN,
    DEFAULT_LAUNCH_LMSTUDIO,
    DEFAULT_LMSTUDIO_API_KEY,
    DEFAULT_LMSTUDIO_APPIMAGE,
    DEFAULT_LMSTUDIO_BASE_URL,
    DEFAULT_LMSTUDIO_MODEL_DIR,
    DEFAULT_LMSTUDIO_MODEL_ID,
    DEFAULT_LMSTUDIO_MODEL_KEY,
    DEFAULT_LMSTUDIO_SLEEP_AFTER_LAUNCH,
    DEFAULT_PROMPTS,
    DEFAULT_SETTINGS,
    load_prompts,
    render_gguf_chat_prompt,
    write_jsonl,
)


def validate_expected_model_dir(path, expected_key: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Expected LM Studio model directory not found: {path}")
    gguf_files = sorted(item for item in path.glob("*.gguf") if item.is_file())
    if not gguf_files:
        raise FileNotFoundError(f"No GGUF files found in expected LM Studio model directory: {path}")
    gguf_names = [item.name for item in gguf_files]
    if expected_key and expected_key not in gguf_names:
        raise RuntimeError(f"Expected GGUF {expected_key!r} not found in {path}. Found: {', '.join(gguf_names)}")
    return {
        "expected_model_dir": str(path),
        "expected_model_key": expected_key,
        "gguf_files": [str(item) for item in gguf_files],
    }


def maybe_launch_lmstudio() -> subprocess.Popen[Any] | None:
    if not DEFAULT_LAUNCH_LMSTUDIO:
        return None
    if not DEFAULT_LMSTUDIO_APPIMAGE.exists():
        raise FileNotFoundError(f"LM Studio AppImage not found: {DEFAULT_LMSTUDIO_APPIMAGE}")
    proc = subprocess.Popen([str(DEFAULT_LMSTUDIO_APPIMAGE)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(DEFAULT_LMSTUDIO_SLEEP_AFTER_LAUNCH)
    return proc


def resolve_model(client: OpenAI, requested: str | None, appimage_path: Path) -> str:
    try:
        models = list(client.models.list().data)
    except APIConnectionError as exc:
        raise RuntimeError(
            "Could not connect to LM Studio. Start the local server in LM Studio "
            f"or set DEFAULT_LAUNCH_LMSTUDIO=True. AppImage: {appimage_path}"
        ) from exc
    if requested:
        loaded_ids = {model.id for model in models}
        if requested not in loaded_ids:
            model_ids = ", ".join(sorted(loaded_ids)) or "<none>"
            raise RuntimeError(f"Requested LM Studio model {requested!r} is not loaded. Loaded: {model_ids}")
        return requested
    if len(models) == 1:
        return models[0].id
    if not models:
        raise RuntimeError("LM Studio is reachable, but no model is loaded.")
    model_ids = ", ".join(model.id for model in models)
    raise RuntimeError(f"Multiple LM Studio models are loaded; set DEFAULT_LMSTUDIO_MODEL_ID. Loaded: {model_ids}")


def main() -> None:
    golden_source = validate_expected_model_dir(DEFAULT_LMSTUDIO_MODEL_DIR, DEFAULT_LMSTUDIO_MODEL_KEY)
    maybe_launch_lmstudio()

    prompts = load_prompts(DEFAULT_PROMPTS)
    settings = dict(DEFAULT_SETTINGS)
    client = OpenAI(base_url=DEFAULT_LMSTUDIO_BASE_URL, api_key=DEFAULT_LMSTUDIO_API_KEY)
    model = resolve_model(client, DEFAULT_LMSTUDIO_MODEL_ID, DEFAULT_LMSTUDIO_APPIMAGE)

    rows: list[dict[str, Any]] = []
    for record in prompts:
        prompt_text = render_gguf_chat_prompt(record["prompt"], system_prompt=settings["system_prompt"])
        started = time.perf_counter()
        response = client.completions.create(
            model=model,
            prompt=prompt_text,
            temperature=settings["temperature"],
            top_p=settings["top_p"],
            max_tokens=settings["max_new_tokens"],
            stop=settings["stop_tokens"],
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        choice = response.choices[0]
        rows.append(
            {
                "id": record["id"],
                "category": record.get("category", ""),
                "prompt": record["prompt"],
                "model": model,
                "runtime": "lmstudio-gguf-raw-completions",
                "golden_source": golden_source,
                "settings": settings,
                "response": choice.text or "",
                "raw_prompt": prompt_text,
                "finish_reason": choice.finish_reason,
                "latency_ms": latency_ms,
            }
        )
        print(f"[golden] {record['id']:03d}/{len(prompts)} {latency_ms}ms", flush=True)

    write_jsonl(DEFAULT_GOLDEN, rows)
    print(f"Wrote {len(rows)} golden rows to {DEFAULT_GOLDEN}")


if __name__ == "__main__":
    main()
