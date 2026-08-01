#!/usr/bin/env python3
"""Dump GGUF metadata without loading tensor payloads."""

from __future__ import annotations

import json
from pathlib import Path

from gate_common import DEFAULT_GGUF_METADATA_REPORT, DEFAULT_LMSTUDIO_MODEL_DIR, DEFAULT_LMSTUDIO_MODEL_KEY
from gguf_reader import GGUFReader


def dump_metadata(path: Path, max_array_values: int) -> dict:
    return GGUFReader(path, max_array_values=max_array_values).metadata_json()


def main() -> None:
    gguf = DEFAULT_LMSTUDIO_MODEL_DIR / DEFAULT_LMSTUDIO_MODEL_KEY
    data = dump_metadata(gguf, max_array_values=32)
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)
    DEFAULT_GGUF_METADATA_REPORT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_GGUF_METADATA_REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote GGUF metadata to {DEFAULT_GGUF_METADATA_REPORT}")


if __name__ == "__main__":
    main()
