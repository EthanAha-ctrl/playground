#!/usr/bin/env python3
"""Export the fixed Project01 full-width student checkpoint to F32 GGUF."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from project01_frozen_vocabulary import (
    load_frozen_teacher_embedding,
    load_frozen_teacher_final_norm,
)
from project01_student_checkpoint import load_checkpoint_strict
from project01_student_config import UNIFIED_PHASE1_CONFIG_PATH, load_student_config
from project01_student_gguf import (
    build_project01_gguf_tensor_map,
    write_project01_gguf,
)


DEFAULT_CHECKPOINT_PATH = Path(
    "artifacts/project01/"
    "student_full_random_pre_final_norm_mse_cosine_50m_78948d8/"
    "checkpoints/short-complete.pt"
)
DEFAULT_OUTPUT_PATH = Path(
    "artifacts/project01/"
    "student_full_random_pre_final_norm_mse_cosine_50m_78948d8/"
    "gguf/project01-student-f32.gguf"
)


def export_checkpoint(
    *,
    config_path: Path,
    checkpoint_path: Path,
    output_path: Path,
) -> Path:
    config = load_student_config(config_path)
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"student checkpoint is missing: {checkpoint_path}")
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    provenance = raw.get("provenance") if isinstance(raw, dict) else None
    if not isinstance(provenance, dict):
        raise RuntimeError("student checkpoint lacks provenance")
    del raw
    checkpoint = load_checkpoint_strict(checkpoint_path, provenance)
    if checkpoint.cursor.phase not in {"short_complete", "long_complete"}:
        raise RuntimeError(
            "GGUF export requires a complete student checkpoint, got "
            f"{checkpoint.cursor.phase!r}"
        )

    embedding = load_frozen_teacher_embedding(
        config.paths.teacher_gguf,
        config.architecture,
        device="cpu",
    )
    teacher_final_norm = load_frozen_teacher_final_norm(
        config.paths.teacher_gguf,
        config.architecture,
        device="cpu",
    )
    checkpoint_final_norm = checkpoint.model_state.get("final_norm.weight")
    if checkpoint_final_norm is None:
        raise KeyError("student checkpoint has no final_norm.weight")
    if not torch.equal(checkpoint_final_norm, teacher_final_norm):
        raise RuntimeError(
            "student checkpoint final RMSNorm differs from the frozen teacher final RMSNorm"
        )

    tensors = build_project01_gguf_tensor_map(
        architecture=config.architecture,
        model_state=checkpoint.model_state,
        frozen_embedding=embedding,
    )
    return write_project01_gguf(
        output_path=output_path,
        teacher_gguf_path=config.paths.teacher_gguf,
        architecture=config.architecture,
        tensors=tensors,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=UNIFIED_PHASE1_CONFIG_PATH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    output = export_checkpoint(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
    )
    print(output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
