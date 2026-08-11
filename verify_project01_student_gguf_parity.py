#!/usr/bin/env python3
"""Compare complete Project01 PyTorch and llama.cpp final-position logits."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from export_project01_student_gguf import DEFAULT_CHECKPOINT_PATH, DEFAULT_OUTPUT_PATH
from project01_frozen_vocabulary import (
    load_frozen_teacher_embedding,
    load_frozen_teacher_final_norm,
)
from project01_gguf_parity import (
    compare_logits,
    eager_reference_attention,
    read_logits_probe_output,
)
from project01_student_checkpoint import load_checkpoint_strict
from project01_student_config import UNIFIED_PHASE1_CONFIG_PATH, load_student_config
from project01_student_model import Project01Student, VarlenAttentionMetadata


DEFAULT_TOKEN_IDS = (2, 818, 5279, 529, 7001, 563)
MINIMUM_COSINE_SIMILARITY = 0.9999
MAXIMUM_NORMALIZED_RMSE = 0.01


def _load_complete_checkpoint(path: Path):
    raw = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    provenance = raw.get("provenance") if isinstance(raw, dict) else None
    if not isinstance(provenance, dict):
        raise RuntimeError("student checkpoint lacks provenance")
    del raw
    checkpoint = load_checkpoint_strict(path, provenance)
    if checkpoint.cursor.phase not in {"short_complete", "long_complete"}:
        raise RuntimeError(
            "GGUF parity requires a complete student checkpoint, got "
            f"{checkpoint.cursor.phase!r}"
        )
    return checkpoint


def pytorch_logits(
    *,
    config_path: Path,
    checkpoint_path: Path,
    token_ids: tuple[int, ...],
) -> np.ndarray:
    if not torch.cuda.is_available():
        raise RuntimeError("Project01 PyTorch parity requires CUDA; no device fallback is allowed")
    config = load_student_config(config_path)
    if not token_ids:
        raise ValueError("parity token IDs must not be empty")
    if any(type(token_id) is not int or token_id < 0 or token_id >= config.architecture.vocab_size for token_id in token_ids):
        raise ValueError("parity token IDs contain an out-of-vocabulary value")
    checkpoint = _load_complete_checkpoint(checkpoint_path)
    device = torch.device("cuda:0")
    embedding = load_frozen_teacher_embedding(
        config.paths.teacher_gguf,
        config.architecture,
        device=device,
    )
    final_norm = load_frozen_teacher_final_norm(
        config.paths.teacher_gguf,
        config.architecture,
        device=device,
    )
    student = Project01Student(
        config.architecture,
        frozen_embedding=embedding,
        sliding_attention_impl=eager_reference_attention,
        full_attention_impl=eager_reference_attention,
    )
    student = student.to(device)
    with torch.no_grad():
        student.final_norm.weight.copy_(final_norm)
    student.load_state_dict(checkpoint.model_state, strict=True)
    student.float()
    student.eval()
    input_ids = torch.tensor(token_ids, dtype=torch.long, device=device)
    metadata = VarlenAttentionMetadata(
        cu_seqlens=torch.tensor([0, len(token_ids)], dtype=torch.int32, device=device),
        positions=torch.arange(len(token_ids), dtype=torch.long, device=device),
        max_seqlen=len(token_ids),
    )
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad():
            output = student(input_ids, metadata, return_logits=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    if output.logits is None or output.logits.shape != (1, config.architecture.vocab_size):
        raise RuntimeError(
            "PyTorch student returned an unexpected logits shape: "
            f"{None if output.logits is None else tuple(output.logits.shape)}"
        )
    logits = output.logits[0].detach().cpu().float().numpy()
    if not np.isfinite(logits).all():
        raise FloatingPointError("PyTorch logits contain NaN or Inf")
    return np.ascontiguousarray(logits, dtype=np.float32)


def run_parity(
    *,
    config_path: Path,
    checkpoint_path: Path,
    gguf_path: Path,
    probe_path: Path,
    report_path: Path,
    llama_gpu_layers: int,
    token_ids: tuple[int, ...],
) -> dict[str, int | float | bool | list[int] | str]:
    config = load_student_config(config_path)
    if not gguf_path.is_file():
        raise FileNotFoundError(f"exported student GGUF is missing: {gguf_path}")
    if not probe_path.is_file() or not probe_path.stat().st_mode & 0o111:
        raise FileNotFoundError(f"llama.cpp logits probe is missing or not executable: {probe_path}")
    if type(llama_gpu_layers) is not int or llama_gpu_layers < 0:
        raise ValueError("llama_gpu_layers must be a nonnegative integer")

    reference = pytorch_logits(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        token_ids=token_ids,
    )
    with tempfile.TemporaryDirectory(prefix="project01-gguf-parity-") as directory:
        logits_path = Path(directory) / "llama-logits.bin"
        command = [
            str(probe_path),
            str(gguf_path),
            str(logits_path),
            str(llama_gpu_layers),
            *(str(token_id) for token_id in token_ids),
        ]
        subprocess.run(command, check=True)
        candidate = read_logits_probe_output(
            logits_path,
            expected_vocab_size=config.architecture.vocab_size,
        )

    metrics = compare_logits(reference, candidate, top_k=10)
    passed = (
        float(metrics["cosine_similarity"]) >= MINIMUM_COSINE_SIMILARITY
        and float(metrics["normalized_rmse"]) <= MAXIMUM_NORMALIZED_RMSE
    )
    report: dict[str, int | float | bool | list[int] | str] = {
        "checkpoint": str(checkpoint_path),
        "gguf": str(gguf_path),
        "probe": str(probe_path),
        "pytorch_reference_dtype": "float32",
        "pytorch_reference_attention": "eager_causal",
        "llama_gpu_layers": llama_gpu_layers,
        "token_ids": list(token_ids),
        **metrics,
        "minimum_cosine_similarity": MINIMUM_COSINE_SIMILARITY,
        "maximum_normalized_rmse": MAXIMUM_NORMALIZED_RMSE,
        "passed": passed,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(f"{report_path}.tmp")
    if temporary.exists():
        raise FileExistsError(f"stale parity report temporary file exists: {temporary}")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(report_path)
    if not passed:
        raise RuntimeError(
            "Project01 GGUF logits parity failed: "
            f"cosine={metrics['cosine_similarity']}, "
            f"normalized_rmse={metrics['normalized_rmse']}; report={report_path}"
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=UNIFIED_PHASE1_CONFIG_PATH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--gguf", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--llama-gpu-layers", type=int, default=0)
    parser.add_argument("token_ids", nargs="*", type=int, default=list(DEFAULT_TOKEN_IDS))
    args = parser.parse_args()
    token_ids = tuple(args.token_ids) if args.token_ids else DEFAULT_TOKEN_IDS
    report = run_parity(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        gguf_path=args.gguf,
        probe_path=args.probe,
        report_path=args.report,
        llama_gpu_layers=args.llama_gpu_layers,
        token_ids=token_ids,
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
