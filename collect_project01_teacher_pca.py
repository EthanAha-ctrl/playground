#!/usr/bin/env python3
"""Fixed CUDA-only Project01 aggressive PCA collector."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm
import torch

from build_project01_tokenizer import (
    CORPUS_ROOT,
    GEMMA_TOKENIZER_MODEL,
    SOURCE_WEIGHTS,
    _discover_shards,
    allocate_token_quotas,
    striped_row_group_order,
)
from llama_cpp_gemma4_teacher import (
    DEFAULT_MODEL_PATH,
    CudaHiddenPCAAccumulator,
    LayerPCA,
    LlamaCppGemma4Teacher,
    convergence_metrics,
    eigendecompose_accumulator,
)
from preflight_project01_teacher_reasoning_prompts import (
    NEW_TO_GEMMA_PATH,
    STUDENT_TOKENIZER_PATH,
    load_special_student_ids,
    sha256_file,
    validate_tokenizer_mapping,
)

from project01_teacher_pca import (
    CUDA_CHUNK_TOKENS,
    LOGICAL_BATCH_TOKENS,
    MAX_LOGICAL_SEQUENCES,
    PCA_LAYERS,
    RAW_HELDOUT_TARGET,
    RAW_PCA_TARGET,
    RAW_STAGE_TARGET,
    REASONING_HELDOUT_TARGET,
    REASONING_PCA_TARGET,
    REASONING_STAGE_TARGET,
    STAGE_COUNT,
    PackedBatch,
    RawSelection,
    ReasoningSelection,
    SelectedReasoningRecord,
    build_raw_stages,
    select_reasoning_records,
    split_reasoning_fit_stages,
)


REPO_ROOT = Path(__file__).resolve().parent
REASONING_MANIFEST = REPO_ROOT / "reports/project01_teacher_reasoning_trajectory_manifest_128k_50m.json"
REASONING_DIR = REPO_ROOT / "data/project01/teacher_reasoning_trajectories_128k_50m"
CORPUS_HASH_MANIFEST = CORPUS_ROOT / "project01_download_sha256.txt"
FOUNDATION_DOC = REPO_ROOT / "docs/project01_foundation_model.md"
PCA_DESIGN_DOC = REPO_ROOT / "docs/superpowers/specs/2026-08-06-project01-document-isolated-aggressive-pca-design.md"
PCA_OUTPUT_DIM = 768
FORMAL_CONTEXT_LENGTH = 131_072
SMOKE_RAW_TARGET = 4_096
SMOKE_REASONING_TARGET = 4_096
SMOKE_HELDOUT_TARGET = 1_024


@dataclasses.dataclass(frozen=True)
class CollectorPaths:
    checkpoint_dir: Path
    artifact_dir: Path
    state_path: Path
    status_path: Path
    progress_path: Path
    report_path: Path

    @classmethod
    def for_root(cls, root: Path, *, smoke: bool) -> "CollectorPaths":
        root = Path(root).resolve()
        suffix = "_smoke" if smoke else ""
        checkpoint_dir = root / "checkpoints" / f"project01_teacher_pca{suffix}"
        return cls(
            checkpoint_dir=checkpoint_dir,
            artifact_dir=root / "artifacts" / "project01" / f"teacher_pca{suffix}",
            state_path=checkpoint_dir / "state.json",
            status_path=root / "reports" / f"project01_teacher_pca{suffix}_status.json",
            progress_path=root / "reports" / f"project01_teacher_pca{suffix}_progress.jsonl",
            report_path=root / "reports" / f"project01_teacher_pca{suffix}_report.json",
        )


@dataclasses.dataclass(frozen=True)
class PCACollectionState:
    provenance_sha256: str
    status: str
    stage_index: int
    raw_eligible_count: int
    reasoning_eligible_count: int
    raw_batch_cursor: int
    reasoning_slice_cursor: int
    raw_stage_target: int = RAW_STAGE_TARGET
    reasoning_stage_target: int = REASONING_STAGE_TARGET
    stage_count: int = STAGE_COUNT


def _validate_collection_state(state: PCACollectionState) -> None:
    if (
        not isinstance(state.provenance_sha256, str)
        or len(state.provenance_sha256) != 64
        or any(character not in "0123456789abcdef" for character in state.provenance_sha256)
    ):
        raise RuntimeError("collector state has invalid provenance SHA-256")
    if state.status not in {"running", "failed", "complete"}:
        raise RuntimeError(f"collector state has invalid status: {state.status!r}")
    if state.raw_stage_target <= 0 or state.reasoning_stage_target <= 0 or state.stage_count <= 0:
        raise RuntimeError("collector state has invalid target configuration")
    if not 0 <= state.stage_index <= state.stage_count:
        raise RuntimeError(f"collector state has invalid stage index: {state.stage_index}")
    counters = (
        state.raw_eligible_count,
        state.reasoning_eligible_count,
        state.raw_batch_cursor,
        state.reasoning_slice_cursor,
    )
    if any(type(value) is not int or value < 0 for value in counters):
        raise RuntimeError("collector state has a negative or non-integer counter")
    completed = state.stage_index
    raw_total = state.raw_stage_target * state.stage_count
    reasoning_total = state.reasoning_stage_target * state.stage_count
    raw_min = completed * state.raw_stage_target
    reasoning_min = completed * state.reasoning_stage_target
    raw_max = min((completed + 1) * state.raw_stage_target, raw_total)
    reasoning_max = min((completed + 1) * state.reasoning_stage_target, reasoning_total)
    if not raw_min <= state.raw_eligible_count <= raw_max:
        raise RuntimeError(
            f"collector raw stage count mismatch: stage={completed}, count={state.raw_eligible_count}"
        )
    if not reasoning_min <= state.reasoning_eligible_count <= reasoning_max:
        raise RuntimeError(
            "collector reasoning stage count mismatch: "
            f"stage={completed}, count={state.reasoning_eligible_count}"
        )
    if completed == state.stage_count and (
        state.raw_eligible_count != raw_total
        or state.reasoning_eligible_count != reasoning_total
    ):
        raise RuntimeError("complete-stage collector counts are not exact")


def _state_payload(state: PCACollectionState) -> dict[str, object]:
    _validate_collection_state(state)
    return {"schema_version": 1, **dataclasses.asdict(state)}


def _atomic_replace_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"refusing stale temporary collector file: {temporary}")
    with temporary.open("x", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, sort_keys=True)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def publish_collection_state(paths: CollectorPaths, state: PCACollectionState) -> None:
    payload = _state_payload(state)
    _atomic_replace_json(paths.state_path, payload)
    _atomic_replace_json(paths.status_path, payload)


def _load_collection_state(path: Path) -> PCACollectionState:
    if not path.is_file():
        raise FileNotFoundError(f"collector state is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"invalid collector state JSON: {path}") from error
    if not isinstance(payload, dict) or payload.pop("schema_version", None) != 1:
        raise RuntimeError("invalid collector state schema")
    try:
        state = PCACollectionState(**payload)
    except TypeError as error:
        raise RuntimeError("invalid collector state fields") from error
    _validate_collection_state(state)
    return state


def initialize_collection(
    paths: CollectorPaths,
    provenance_sha256: str,
    *,
    resume: bool,
    raw_stage_target: int = RAW_STAGE_TARGET,
    reasoning_stage_target: int = REASONING_STAGE_TARGET,
    stage_count: int = STAGE_COUNT,
) -> PCACollectionState:
    if (
        not isinstance(provenance_sha256, str)
        or len(provenance_sha256) != 64
        or any(character not in "0123456789abcdef" for character in provenance_sha256)
    ):
        raise ValueError("collector provenance_sha256 must contain 64 hex characters")
    if resume:
        state = _load_collection_state(paths.state_path)
        if state.provenance_sha256 != provenance_sha256:
            raise RuntimeError(
                "collector resume provenance mismatch: "
                f"expected {provenance_sha256}, got {state.provenance_sha256}"
            )
        if (
            state.raw_stage_target != int(raw_stage_target)
            or state.reasoning_stage_target != int(reasoning_stage_target)
            or state.stage_count != int(stage_count)
        ):
            raise RuntimeError("collector resume target configuration mismatch")
        return state

    occupied = [
        path
        for path in (
            paths.checkpoint_dir,
            paths.artifact_dir,
            paths.status_path,
            paths.progress_path,
            paths.report_path,
        )
        if path.exists()
    ]
    if occupied:
        raise FileExistsError(
            "refusing to overwrite existing collector destination(s): "
            + ", ".join(str(path) for path in occupied)
        )
    paths.checkpoint_dir.mkdir(parents=True, exist_ok=False)
    state = PCACollectionState(
        provenance_sha256=provenance_sha256,
        status="running",
        stage_index=0,
        raw_eligible_count=0,
        reasoning_eligible_count=0,
        raw_batch_cursor=0,
        reasoning_slice_cursor=0,
        raw_stage_target=int(raw_stage_target),
        reasoning_stage_target=int(reasoning_stage_target),
        stage_count=int(stage_count),
    )
    publish_collection_state(paths, state)
    return state


def parse_cli(argv: Sequence[str]) -> tuple[bool, bool]:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args(list(argv))
    return bool(args.resume), bool(args.smoke)


def _json_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _verify_corpus_shards() -> tuple[tuple[Path, ...], dict[str, str]]:
    shards = tuple(_discover_shards(CORPUS_ROOT))
    if not CORPUS_HASH_MANIFEST.is_file():
        raise FileNotFoundError(f"corpus SHA-256 manifest is missing: {CORPUS_HASH_MANIFEST}")
    expected: dict[str, str] = {}
    for raw_line in CORPUS_HASH_MANIFEST.read_text(encoding="utf-8").splitlines():
        fields = raw_line.strip().split(maxsplit=1)
        if len(fields) != 2:
            raise RuntimeError(f"invalid corpus SHA-256 manifest line: {raw_line!r}")
        digest, windows_path = fields
        filename = windows_path.replace("\\", "/").rsplit("/", 1)[-1]
        if filename.startswith("train-") and filename.endswith("-of-00085.parquet"):
            if filename in expected:
                raise RuntimeError(f"duplicate corpus hash entry: {filename}")
            expected[filename] = digest
    if set(expected) != {path.name for path in shards}:
        raise RuntimeError("corpus SHA-256 manifest does not cover the exact 85 parquet shards")
    actual: dict[str, str] = {}
    for path in shards:
        digest = sha256_file(path)
        if digest != expected[path.name]:
            raise RuntimeError(
                f"corpus shard SHA-256 mismatch for {path}: expected {expected[path.name]}, got {digest}"
            )
        actual[path.name] = digest
    return shards, actual


def _raw_rows_factory(shards: Sequence[Path]) -> Any:
    shard_paths = tuple(Path(path) for path in shards)

    def rows() -> Iterator[tuple[str, str, str]]:
        files = tuple(pq.ParquetFile(path) for path in shard_paths)
        for path, parquet_file in zip(shard_paths, files):
            schema = parquet_file.schema_arrow
            if schema.names != ["text", "source"] or any(
                schema.field(name).type != pa.string() for name in ("text", "source")
            ):
                raise RuntimeError(f"unexpected corpus parquet schema: {path}")
        counts = [parquet_file.num_row_groups for parquet_file in files]
        for shard_index, row_group_index in striped_row_group_order(counts):
            table = files[shard_index].read_row_group(
                row_group_index,
                columns=["text", "source"],
            )
            texts = table["text"].to_pylist()
            sources = table["source"].to_pylist()
            for row_index, (text, source) in enumerate(zip(texts, sources)):
                if not isinstance(text, str) or not isinstance(source, str):
                    raise RuntimeError("raw corpus contains null or non-string text/source")
                if source not in SOURCE_WEIGHTS:
                    raise RuntimeError(f"raw corpus contains unknown source: {source!r}")
                yield (
                    source,
                    text,
                    f"{shard_paths[shard_index].name}:{row_group_index}:{row_index}",
                )

    return rows


def _selection_digest(raw: RawSelection, reasoning: ReasoningSelection) -> str:
    raw_payload = {
        "stages": [
            [
                {
                    "locators": list(batch.document_locators),
                    "sources": list(batch.document_sources),
                    "lengths": list(batch.document_lengths),
                    "mask_sha256": hashlib.sha256(batch.eligible_mask.tobytes()).hexdigest(),
                }
                for batch in stage
            ]
            for stage in raw.stages
        ],
        "heldout": [
            {
                "locators": list(batch.document_locators),
                "sources": list(batch.document_sources),
                "lengths": list(batch.document_lengths),
                "mask_sha256": hashlib.sha256(batch.eligible_mask.tobytes()).hexdigest(),
            }
            for batch in raw.heldout
        ],
    }
    reasoning_payload = {
        "provenance_sha256": reasoning.provenance_sha256,
        "fit": [
            (
                record.shard,
                record.record_index,
                record.physical_row_index,
                hashlib.sha256(record.eligible_mask.tobytes()).hexdigest(),
            )
            for record in reasoning.fit
        ],
        "heldout": [
            (
                record.shard,
                record.record_index,
                record.physical_row_index,
                hashlib.sha256(record.eligible_mask.tobytes()).hexdigest(),
            )
            for record in reasoning.heldout
        ],
    }
    return _json_sha256({"raw": raw_payload, "reasoning": reasoning_payload})


def _atomic_torch_save(path: Path, payload: object, *, replace: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"refusing stale temporary collector file: {temporary}")
    if path.exists() and not replace:
        raise FileExistsError(f"refusing to overwrite collector artifact: {path}")
    torch.save(payload, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _append_progress(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
        output.flush()
        os.fsync(output.fileno())


def _pca_to_cpu(pca: dict[int, LayerPCA]) -> dict[int, dict[str, torch.Tensor]]:
    return {
        layer: {
            "mean": values.mean.detach().cpu(),
            "eigenvalues": values.eigenvalues.detach().cpu(),
            "basis": values.basis.detach().cpu(),
        }
        for layer, values in pca.items()
    }


def _pca_from_cpu(payload: dict[int, dict[str, torch.Tensor]]) -> dict[int, LayerPCA]:
    if tuple(payload) != PCA_LAYERS:
        raise RuntimeError("saved provisional PCA layer contract mismatch")
    result: dict[int, LayerPCA] = {}
    for layer in PCA_LAYERS:
        values = payload[layer]
        result[layer] = LayerPCA(
            mean=values["mean"].to(device="cuda:0", dtype=torch.float64),
            eigenvalues=values["eigenvalues"].to(device="cuda:0", dtype=torch.float64),
            basis=values["basis"].to(device="cuda:0", dtype=torch.float64),
        )
    return result


def _validate_accumulator_counts(
    accumulator: CudaHiddenPCAAccumulator,
    expected: int,
    population: str,
) -> None:
    observed = set(accumulator.counts.values())
    if observed != {expected}:
        raise RuntimeError(
            f"{population} PCA layer counts mismatch: expected {expected}, got {accumulator.counts}"
        )


def _save_statistics(
    paths: CollectorPaths,
    state: PCACollectionState,
    raw: CudaHiddenPCAAccumulator,
    reasoning: CudaHiddenPCAAccumulator,
) -> None:
    _validate_accumulator_counts(raw, state.raw_eligible_count, "raw")
    _validate_accumulator_counts(reasoning, state.reasoning_eligible_count, "reasoning")
    _atomic_torch_save(
        paths.checkpoint_dir / "statistics.pt",
        {
            "schema_version": 1,
            "provenance_sha256": state.provenance_sha256,
            "stage_index": state.stage_index,
            "raw_eligible_count": state.raw_eligible_count,
            "reasoning_eligible_count": state.reasoning_eligible_count,
            "raw": raw.state_dict(),
            "reasoning": reasoning.state_dict(),
        },
        replace=True,
    )


def _load_statistics(
    paths: CollectorPaths,
    state: PCACollectionState,
) -> tuple[CudaHiddenPCAAccumulator, CudaHiddenPCAAccumulator]:
    path = paths.checkpoint_dir / "statistics.pt"
    if not path.is_file():
        if state.raw_eligible_count or state.reasoning_eligible_count or state.stage_index:
            raise FileNotFoundError(f"collector statistics are missing: {path}")
        return (
            CudaHiddenPCAAccumulator(PCA_LAYERS),
            CudaHiddenPCAAccumulator(PCA_LAYERS),
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "provenance_sha256": state.provenance_sha256,
        "stage_index": state.stage_index,
        "raw_eligible_count": state.raw_eligible_count,
        "reasoning_eligible_count": state.reasoning_eligible_count,
    }
    if payload.get("schema_version") != 1 or any(payload.get(key) != value for key, value in expected.items()):
        raise RuntimeError("collector statistics/state publication mismatch")
    raw = CudaHiddenPCAAccumulator(PCA_LAYERS)
    reasoning = CudaHiddenPCAAccumulator(PCA_LAYERS)
    raw.load_state_dict(payload["raw"])
    reasoning.load_state_dict(payload["reasoning"])
    _validate_accumulator_counts(raw, state.raw_eligible_count, "raw")
    _validate_accumulator_counts(reasoning, state.reasoning_eligible_count, "reasoning")
    return raw, reasoning


def _merge_pca(
    raw: CudaHiddenPCAAccumulator,
    reasoning: CudaHiddenPCAAccumulator,
) -> tuple[CudaHiddenPCAAccumulator, dict[int, LayerPCA]]:
    merged = CudaHiddenPCAAccumulator(PCA_LAYERS)
    merged.load_state_dict(raw.state_dict())
    merged.merge(reasoning)
    return merged, eigendecompose_accumulator(merged, output_dim=PCA_OUTPUT_DIM)


@torch.inference_mode()
def _heldout_energy_for_raw(
    teacher: LlamaCppGemma4Teacher,
    batches: Sequence[PackedBatch],
    pca: dict[int, LayerPCA],
) -> dict[int, float]:
    sums = {layer: 0.0 for layer in PCA_LAYERS}
    count = 0
    for batch in batches:
        for start in range(0, batch.teacher_ids.size, CUDA_CHUNK_TOKENS):
            end = min(start + CUDA_CHUNK_TOKENS, batch.teacher_ids.size)
            buffers = teacher._hidden_batch_chunk_cuda(
                batch.teacher_ids[start:end],
                batch.positions[start:end],
                batch.sequence_ids[start:end],
                clear_kv=start == 0,
                hidden_layer_numbers=PCA_LAYERS,
            )
            mask = torch.from_numpy(batch.eligible_mask[start:end]).to("cuda:0")
            selected = int(mask.sum().item())
            if selected:
                for layer in PCA_LAYERS:
                    samples = buffers.hidden_states[layer].reshape(-1, teacher.hidden_size)[mask]
                    projected = samples.to(torch.float64) @ pca[layer].basis
                    sums[layer] += float(projected.square().sum().item())
                count += selected
            torch.cuda.synchronize()
            del buffers, mask
    if count <= 0:
        raise RuntimeError("raw held-out set has no eligible positions")
    return {layer: sums[layer] / count for layer in PCA_LAYERS}


def _teacher_ids(record: SelectedReasoningRecord, new_to_gemma: np.ndarray) -> np.ndarray:
    if np.any(record.student_ids < 0) or np.any(record.student_ids >= new_to_gemma.size):
        raise RuntimeError(f"reasoning record contains student ID outside mapping: {record.shard}:{record.record_index}")
    return np.ascontiguousarray(new_to_gemma[record.student_ids], dtype=np.int32)


@torch.inference_mode()
def _heldout_energy_for_reasoning(
    teacher: LlamaCppGemma4Teacher,
    records: Sequence[SelectedReasoningRecord],
    new_to_gemma: np.ndarray,
    pca: dict[int, LayerPCA],
) -> dict[int, float]:
    sums = {layer: 0.0 for layer in PCA_LAYERS}
    count = 0
    for record in records:
        tokens = _teacher_ids(record, new_to_gemma)
        for start in range(0, tokens.size, CUDA_CHUNK_TOKENS):
            end = min(start + CUDA_CHUNK_TOKENS, tokens.size)
            buffers = teacher._hidden_chunk_cuda(
                tokens[start:end],
                position_start=start,
                clear_kv=start == 0,
                hidden_layer_numbers=PCA_LAYERS,
            )
            mask = torch.from_numpy(record.eligible_mask[start:end]).to("cuda:0")
            selected = int(mask.sum().item())
            if selected:
                for layer in PCA_LAYERS:
                    samples = buffers.hidden_states[layer].reshape(-1, teacher.hidden_size)[mask]
                    projected = samples.to(torch.float64) @ pca[layer].basis
                    sums[layer] += float(projected.square().sum().item())
                count += selected
            torch.cuda.synchronize()
            del buffers, mask
    if count <= 0:
        raise RuntimeError("reasoning held-out set has no eligible positions")
    return {layer: sums[layer] / count for layer in PCA_LAYERS}


def _publish_failure(paths: CollectorPaths, state: PCACollectionState, error: BaseException) -> None:
    failed = dataclasses.replace(state, status="failed")
    payload = {
        "schema_version": 1,
        "status": "failed",
        "error_type": type(error).__name__,
        "error": str(error),
        "state": dataclasses.asdict(failed),
        "time_unix": time.time(),
    }
    publish_collection_state(paths, failed)
    _atomic_replace_json(paths.report_path, payload)


def collect(*, resume: bool = False, smoke: bool = False) -> dict[str, object]:
    if resume and smoke:
        raise ValueError("smoke collection cannot resume")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Project01 teacher PCA collection")

    paths = CollectorPaths.for_root(REPO_ROOT, smoke=smoke)
    raw_stage_target = SMOKE_RAW_TARGET if smoke else RAW_STAGE_TARGET
    reasoning_stage_target = SMOKE_REASONING_TARGET if smoke else REASONING_STAGE_TARGET
    stage_count = 1 if smoke else STAGE_COUNT
    raw_heldout_target = SMOKE_HELDOUT_TARGET if smoke else RAW_HELDOUT_TARGET
    reasoning_heldout_target = SMOKE_HELDOUT_TARGET if smoke else REASONING_HELDOUT_TARGET

    required = (
        DEFAULT_MODEL_PATH,
        GEMMA_TOKENIZER_MODEL,
        STUDENT_TOKENIZER_PATH,
        NEW_TO_GEMMA_PATH,
        REASONING_MANIFEST,
        FOUNDATION_DOC,
        PCA_DESIGN_DOC,
    )
    missing = [str(path) for path in required if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("required PCA input(s) missing: " + ", ".join(missing))

    shards, corpus_hashes = _verify_corpus_shards()
    gemma = spm.SentencePieceProcessor(model_file=str(GEMMA_TOKENIZER_MODEL))
    student = spm.SentencePieceProcessor(model_file=str(STUDENT_TOKENIZER_PATH))
    new_to_gemma = np.load(NEW_TO_GEMMA_PATH, allow_pickle=False)
    validate_tokenizer_mapping(student, gemma, new_to_gemma)
    special_student_ids = load_special_student_ids(STUDENT_TOKENIZER_PATH)

    raw_selection = build_raw_stages(
        _raw_rows_factory(shards),
        student,
        gemma,
        new_to_gemma,
        special_student_ids,
        stage_quotas=allocate_token_quotas(raw_stage_target, SOURCE_WEIGHTS),
        heldout_quotas=allocate_token_quotas(raw_heldout_target, SOURCE_WEIGHTS),
        stage_count=stage_count,
    )
    reasoning_selection = select_reasoning_records(
        REASONING_MANIFEST,
        REASONING_DIR,
        special_student_ids,
        fit_target=reasoning_stage_target * stage_count,
        heldout_target=reasoning_heldout_target,
        enforce_live_contract=not smoke,
    )
    reasoning_stages = split_reasoning_fit_stages(
        reasoning_selection,
        stage_target=reasoning_stage_target,
        stage_count=stage_count,
    )
    selection_sha256 = _selection_digest(raw_selection, reasoning_selection)
    provenance = {
        "schema_version": 1,
        "teacher_model": {"path": str(DEFAULT_MODEL_PATH), "sha256": sha256_file(DEFAULT_MODEL_PATH)},
        "gemma_tokenizer": {"path": str(GEMMA_TOKENIZER_MODEL), "sha256": sha256_file(GEMMA_TOKENIZER_MODEL)},
        "student_tokenizer": {"path": str(STUDENT_TOKENIZER_PATH), "sha256": sha256_file(STUDENT_TOKENIZER_PATH)},
        "new_to_gemma": {"path": str(NEW_TO_GEMMA_PATH), "sha256": sha256_file(NEW_TO_GEMMA_PATH)},
        "corpus_root": str(CORPUS_ROOT),
        "corpus_shards": corpus_hashes,
        "corpus_hash_manifest_sha256": sha256_file(CORPUS_HASH_MANIFEST),
        "reasoning_manifest_sha256": sha256_file(REASONING_MANIFEST),
        "reasoning_provenance_sha256": reasoning_selection.provenance_sha256,
        "selection_sha256": selection_sha256,
        "foundation_doc_sha256": sha256_file(FOUNDATION_DOC),
        "pca_design_doc_sha256": sha256_file(PCA_DESIGN_DOC),
        "collector_sha256": sha256_file(Path(__file__)),
        "runtime_python_sha256": sha256_file(REPO_ROOT / "llama_cpp_gemma4_teacher.py"),
        "runtime_cpp_sha256": sha256_file(REPO_ROOT / "llama_cpp_gemma4_teacher.cpp"),
        "special_student_ids": sorted(special_student_ids),
        "layers": list(PCA_LAYERS),
        "output_dim": PCA_OUTPUT_DIM,
        "raw_stage_target": raw_stage_target,
        "reasoning_stage_target": reasoning_stage_target,
        "stage_count": stage_count,
        "raw_heldout_target": raw_heldout_target,
        "reasoning_heldout_target": reasoning_heldout_target,
        "logical_batch_tokens": LOGICAL_BATCH_TOKENS,
        "max_logical_sequences": MAX_LOGICAL_SEQUENCES,
        "cuda_chunk_tokens": CUDA_CHUNK_TOKENS,
        "projection": "teacher_hidden @ teacher_pca",
        "statistics_dtype": "float64",
        "teacher_hidden_dtype": "float32",
        "smoke": smoke,
    }
    provenance_sha256 = _json_sha256(provenance)
    state = initialize_collection(
        paths,
        provenance_sha256,
        resume=resume,
        raw_stage_target=raw_stage_target,
        reasoning_stage_target=reasoning_stage_target,
        stage_count=stage_count,
    )
    if state.status == "complete":
        raise RuntimeError("collector state is already complete")
    if resume:
        state = dataclasses.replace(state, status="running")
        publish_collection_state(paths, state)
    durable_state = state
    _append_progress(
        paths.progress_path,
        {"event": "initialized", "provenance_sha256": provenance_sha256, "time_unix": time.time()},
    )

    try:
        raw_accumulator, reasoning_accumulator = _load_statistics(paths, state)
        for stage_index in range(state.stage_index, stage_count):
            with LlamaCppGemma4Teacher(
                n_ctx=FORMAL_CONTEXT_LENGTH,
                n_batch=LOGICAL_BATCH_TOKENS,
                n_ubatch=CUDA_CHUNK_TOKENS,
                n_seq_max=MAX_LOGICAL_SEQUENCES,
            ) as raw_teacher:
                raw_stage = raw_selection.stages[stage_index]
                raw_stage_base = stage_index * raw_stage_target
                if state.raw_eligible_count < raw_stage_base:
                    raise RuntimeError("raw collector state precedes current stage")
                for batch_index, batch in enumerate(raw_stage):
                    if batch_index < state.raw_batch_cursor:
                        continue
                    accepted = raw_teacher.accumulate_pca_for_packed_batch(
                        batch.teacher_ids,
                        batch.positions,
                        batch.sequence_ids,
                        batch.eligible_mask,
                        raw_accumulator,
                        chunk_size=CUDA_CHUNK_TOKENS,
                    )
                    state = dataclasses.replace(
                        state,
                        raw_eligible_count=state.raw_eligible_count + accepted,
                        raw_batch_cursor=batch_index + 1,
                    )
                    if state.raw_eligible_count > (stage_index + 1) * raw_stage_target:
                        raise RuntimeError("raw collection exceeded its exact stage budget")
                    if state.raw_eligible_count % 1_000_000 < accepted:
                        _save_statistics(paths, state, raw_accumulator, reasoning_accumulator)
                        publish_collection_state(paths, state)
                        durable_state = state
                        _append_progress(
                            paths.progress_path,
                            {"event": "raw_checkpoint", "count": state.raw_eligible_count, "time_unix": time.time()},
                        )
                expected_raw = (stage_index + 1) * raw_stage_target
                if state.raw_eligible_count != expected_raw:
                    raise RuntimeError(
                        f"raw stage {stage_index + 1} count mismatch: {state.raw_eligible_count} != {expected_raw}"
                    )

            torch.cuda.empty_cache()
            with LlamaCppGemma4Teacher(
                n_ctx=FORMAL_CONTEXT_LENGTH,
                n_batch=LOGICAL_BATCH_TOKENS,
                n_ubatch=CUDA_CHUNK_TOKENS,
                n_seq_max=1,
            ) as reasoning_teacher:
                reasoning_stage = reasoning_stages[stage_index]
                for record_index, record in enumerate(reasoning_stage):
                    if record_index < state.reasoning_slice_cursor:
                        continue
                    accepted = reasoning_teacher.accumulate_pca_for_tokens(
                        _teacher_ids(record, new_to_gemma),
                        record.eligible_mask,
                        reasoning_accumulator,
                        chunk_size=CUDA_CHUNK_TOKENS,
                    )
                    if accepted != record.selected_eligible_count:
                        raise RuntimeError("reasoning record selected-count mismatch")
                    state = dataclasses.replace(
                        state,
                        reasoning_eligible_count=state.reasoning_eligible_count + accepted,
                        reasoning_slice_cursor=record_index + 1,
                    )
                expected_reasoning = (stage_index + 1) * reasoning_stage_target
                if state.reasoning_eligible_count != expected_reasoning:
                    raise RuntimeError(
                        "reasoning stage count mismatch: "
                        f"{state.reasoning_eligible_count} != {expected_reasoning}"
                    )

                merged, pca = _merge_pca(raw_accumulator, reasoning_accumulator)
                total_expected = expected_raw + expected_reasoning
                _validate_accumulator_counts(merged, total_expected, "merged")
                reasoning_energy = _heldout_energy_for_reasoning(
                    reasoning_teacher,
                    reasoning_selection.heldout,
                    new_to_gemma,
                    pca,
                )

            torch.cuda.empty_cache()
            with LlamaCppGemma4Teacher(
                n_ctx=FORMAL_CONTEXT_LENGTH,
                n_batch=LOGICAL_BATCH_TOKENS,
                n_ubatch=CUDA_CHUNK_TOKENS,
                n_seq_max=MAX_LOGICAL_SEQUENCES,
            ) as raw_teacher:
                raw_energy = _heldout_energy_for_raw(
                    raw_teacher,
                    raw_selection.heldout,
                    pca,
                )

            torch.cuda.empty_cache()
            heldout_energy = {
                layer: (
                    raw_energy[layer] * raw_heldout_target
                    + reasoning_energy[layer] * reasoning_heldout_target
                )
                / (raw_heldout_target + reasoning_heldout_target)
                for layer in PCA_LAYERS
            }
            provisional_path = paths.checkpoint_dir / f"stage-{stage_index + 1:02d}-pca.pt"
            _atomic_torch_save(
                provisional_path,
                {
                    "schema_version": 1,
                    "provenance_sha256": provenance_sha256,
                    "raw_count": expected_raw,
                    "reasoning_count": expected_reasoning,
                    "pca": _pca_to_cpu(pca),
                    "heldout_energy": heldout_energy,
                },
                replace=False,
            )
            state = dataclasses.replace(
                state,
                stage_index=stage_index + 1,
                raw_batch_cursor=0,
                reasoning_slice_cursor=0,
            )
            _save_statistics(paths, state, raw_accumulator, reasoning_accumulator)
            publish_collection_state(paths, state)
            durable_state = state
            _append_progress(
                paths.progress_path,
                {
                    "event": "stage_complete",
                    "stage": stage_index + 1,
                    "raw_count": expected_raw,
                    "reasoning_count": expected_reasoning,
                    "time_unix": time.time(),
                },
            )
            del merged, pca
            torch.cuda.empty_cache()

        final_checkpoint = torch.load(
            paths.checkpoint_dir / f"stage-{stage_count:02d}-pca.pt",
            map_location="cpu",
            weights_only=True,
        )
        audit: dict[str, object]
        if stage_count >= 2:
            previous_checkpoint = torch.load(
                paths.checkpoint_dir / f"stage-{stage_count - 1:02d}-pca.pt",
                map_location="cpu",
                weights_only=True,
            )
            previous_pca = _pca_from_cpu(previous_checkpoint["pca"])
            final_pca = _pca_from_cpu(final_checkpoint["pca"])
            per_layer = convergence_metrics(
                previous_pca,
                final_pca,
                previous_checkpoint["heldout_energy"],
                final_checkpoint["heldout_energy"],
            )
            audit = {str(layer): metrics for layer, metrics in per_layer.items()}
            if not all(bool(metrics["passed"]) for metrics in per_layer.values()):
                raise RuntimeError("final 14M-to-17.5M convergence gate failed")
        else:
            audit = {"smoke": "single-stage smoke; formal convergence threshold not evaluated"}

        final_payload = {
            "schema_version": 1,
            "provenance": provenance,
            "provenance_sha256": provenance_sha256,
            "raw_eligible_count": raw_stage_target * stage_count,
            "reasoning_eligible_count": reasoning_stage_target * stage_count,
            "projection": "teacher_hidden @ teacher_pca",
            "mean_subtracted_in_projection": False,
            "pca": final_checkpoint["pca"],
        }
        paths.artifact_dir.mkdir(parents=True, exist_ok=False)
        _atomic_torch_save(paths.artifact_dir / "teacher_pca.pt", final_payload, replace=False)
        report = {
            "schema_version": 1,
            "status": "complete",
            "provenance_sha256": provenance_sha256,
            "raw_eligible_count": raw_stage_target * stage_count,
            "reasoning_eligible_count": reasoning_stage_target * stage_count,
            "audit": audit,
        }
        _atomic_replace_json(paths.report_path, report)
        state = dataclasses.replace(state, status="complete")
        publish_collection_state(paths, state)
        return report
    except BaseException as error:
        _publish_failure(paths, durable_state, error)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    resume, smoke = parse_cli(sys.argv[1:] if argv is None else argv)
    report = collect(resume=resume, smoke=smoke)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
