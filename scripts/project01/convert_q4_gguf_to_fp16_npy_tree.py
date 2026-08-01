#!/usr/bin/env python3
"""Convert the QAT Q4 Gemma 4 GGUF into the Project01 fp16 npy-tree layout."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gate_common import DEFAULT_FP16_BASELINE_CHECKPOINT, DEFAULT_Q4_GGUF
from gguf_reader import GGUFReader
from torch_gemma4_q4 import _apply_project01_transform


DEFAULT_OUTPUT = Path(
    "/home/admin/Workspace/project01_checkpoints/"
    "gemma4_26b_a4b_it_qat_q4_0_fp16_npy_tree"
)


def env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def expected_npy_path(output: Path, row: dict[str, Any]) -> Path:
    return output / str(row["file"])


def valid_existing_array(path: Path, shape: tuple[int, ...]) -> bool:
    if not path.exists():
        return False
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
    except Exception:
        return False
    return array.dtype == np.dtype("float16") and tuple(array.shape) == shape


def save_npy_atomic(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(tmp_path, path)


def convert_row(reader: GGUFReader, row: dict[str, Any]) -> np.ndarray:
    target_shape = tuple(int(dim) for dim in row["shape"])
    arrays = [reader.read_tensor(str(source), dtype=np.float32) for source in row["sources"]]
    transformed = _apply_project01_transform(str(row["transform"]), arrays, target_shape)
    if tuple(transformed.shape) != target_shape:
        raise ValueError(
            f"{row['target_text']}: expected {target_shape}, got {tuple(transformed.shape)}"
        )
    return np.ascontiguousarray(transformed, dtype=np.float16)


def build_output_manifest(
    source_manifest: dict[str, Any],
    *,
    q4_gguf: Path,
    mapping_checkpoint: Path,
) -> dict[str, Any]:
    return {
        "format": "project01-npy-tree",
        "version": 1,
        "dtype": "float16",
        "source_gguf": str(q4_gguf),
        "mapping_manifest_source": str(mapping_checkpoint / "manifest.json"),
        "mapping_count": len(source_manifest["arrays"]),
        "patch_note": (
            "Converted from QAT Q4 GGUF by dequantizing tensors to fp16 while reusing "
            "the existing Project01 tensor mapping manifest."
        ),
        "arrays": source_manifest["arrays"],
    }


def main() -> int:
    q4_gguf = env_path("PROJECT01_Q4_GGUF", DEFAULT_Q4_GGUF)
    mapping_checkpoint = env_path("PROJECT01_MAPPING_CHECKPOINT", DEFAULT_FP16_BASELINE_CHECKPOINT)
    output = env_path("PROJECT01_Q4_FP16_NPY_TREE", DEFAULT_OUTPUT)
    resume = env_bool("PROJECT01_CONVERT_RESUME", True)
    overwrite = env_bool("PROJECT01_CONVERT_OVERWRITE", False)

    if not q4_gguf.exists():
        raise FileNotFoundError(f"Q4 GGUF not found: {q4_gguf}")
    manifest_path = mapping_checkpoint / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"mapping manifest not found: {manifest_path}")
    if output.exists() and not resume and not overwrite:
        raise FileExistsError(
            f"output exists: {output}; set PROJECT01_CONVERT_RESUME=1 or "
            "PROJECT01_CONVERT_OVERWRITE=1"
        )
    if overwrite and output.exists():
        raise FileExistsError(
            f"refusing to delete existing output automatically: {output}. "
            "Remove it manually, or use resume."
        )

    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("format") != "project01-npy-tree":
        raise ValueError(f"mapping manifest is not a Project01 npy-tree manifest: {manifest_path}")
    rows = list(source_manifest["arrays"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "tensors").mkdir(parents=True, exist_ok=True)

    print(f"[q4-convert] source GGUF: {q4_gguf}", file=sys.stderr, flush=True)
    print(f"[q4-convert] mapping manifest: {manifest_path}", file=sys.stderr, flush=True)
    print(f"[q4-convert] output: {output}", file=sys.stderr, flush=True)
    reader = GGUFReader(q4_gguf, max_array_values=0)

    started_all = time.perf_counter()
    converted = 0
    skipped = 0
    for idx, row in enumerate(rows, start=1):
        out_path = expected_npy_path(output, row)
        target_shape = tuple(int(dim) for dim in row["shape"])
        if resume and valid_existing_array(out_path, target_shape):
            skipped += 1
            print(
                f"[q4-convert] {idx:04d}/{len(rows):04d} skip {row['target_text']}",
                file=sys.stderr,
                flush=True,
            )
            continue

        started = time.perf_counter()
        array = convert_row(reader, row)
        save_npy_atomic(out_path, array)
        converted += 1
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        mib = array.nbytes / 1024**2
        print(
            f"[q4-convert] {idx:04d}/{len(rows):04d} wrote {row['target_text']} "
            f"shape={tuple(array.shape)} {mib:.1f}MiB {elapsed_ms}ms",
            file=sys.stderr,
            flush=True,
        )
        del array

    output_manifest = build_output_manifest(
        source_manifest,
        q4_gguf=q4_gguf,
        mapping_checkpoint=mapping_checkpoint,
    )
    (output / "manifest.json").write_text(
        json.dumps(output_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    total_ms = int((time.perf_counter() - started_all) * 1000)
    print(
        json.dumps(
            {
                "output": str(output),
                "manifest": str(output / "manifest.json"),
                "converted": converted,
                "skipped": skipped,
                "total": len(rows),
                "elapsed_ms": total_ms,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
