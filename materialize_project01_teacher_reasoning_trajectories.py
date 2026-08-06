#!/usr/bin/env python3
"""Materialize the fixed 50M Project01 complete-reasoning trajectory stratum."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import sentencepiece as spm

from llama_cpp_gemma4_teacher import DEFAULT_MODEL_PATH, LlamaCppGemma4Teacher
from preflight_project01_teacher_reasoning_prompts import (
    DATASET_PATH,
    DATASET_SHA256,
    DATASET_SIZE_BYTES,
    NEW_TO_GEMMA_PATH,
    STUDENT_TOKENIZER_PATH,
    TOP_K,
    TOP_P,
    TEMPERATURE,
    encode_template_text,
    load_and_validate_chat_template,
    load_special_student_ids,
    sha256_file,
    validate_tokenizer_mapping,
)
from project01_reasoning_prompt_capacity import (
    PromptCandidate,
    Rejection,
    derive_seed,
    extract_initial_prompt,
    render_reasoning_prompt,
)
from project01_reasoning_trajectories import (
    AtomicTrajectoryShardWriter,
    CONTEXT_LENGTH,
    MaterializationState,
    REASONING_PCA_TARGET,
    audit_trajectory,
    load_resume_state,
    publish_state,
)
from torch_gemma4_fp16 import DEFAULT_TOKENIZER


TRAJECTORY_DIR = Path("data/project01/teacher_reasoning_trajectories_128k_50m")
MANIFEST_PATH = Path("reports/project01_teacher_reasoning_trajectory_manifest_128k_50m.json")
PROGRESS_PATH = Path(
    "reports/project01_teacher_reasoning_trajectory_materialization_128k_50m.jsonl"
)
STATUS_PATH = Path(
    "reports/project01_teacher_reasoning_trajectory_materialization_128k_50m_status.json"
)


@dataclasses.dataclass(frozen=True)
class MaterializationConfig:
    dataset_path: Path = DATASET_PATH
    dataset_size_bytes: int = DATASET_SIZE_BYTES
    dataset_sha256: str = DATASET_SHA256
    trajectory_dir: Path = TRAJECTORY_DIR
    manifest_path: Path = MANIFEST_PATH
    progress_path: Path = PROGRESS_PATH
    status_path: Path = STATUS_PATH
    target_eligible_positions: int = REASONING_PCA_TARGET
    shard_size: int = 128


@dataclasses.dataclass(frozen=True)
class RuntimeInputs:
    original: Any
    student: Any
    new_to_gemma: np.ndarray
    special_student_ids: frozenset[int]
    provenance: dict[str, Any]
    provenance_sha256: str


DEFAULT_CONFIG = MaterializationConfig()


def _json_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _publish_new_json(path: Path, payload: object) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite JSON artifact: {path}")
    if temporary.exists():
        raise FileExistsError(f"stale JSON artifact temporary file exists: {temporary}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with temporary.open("xb") as output:
        output.write(encoded)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def _append_progress(output: Any, payload: object) -> None:
    output.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    output.flush()
    os.fsync(output.fileno())


def _validate_dataset(config: MaterializationConfig) -> None:
    if not config.dataset_path.is_file():
        raise FileNotFoundError(f"reasoning dataset is missing: {config.dataset_path}")
    actual_size = config.dataset_path.stat().st_size
    if actual_size != config.dataset_size_bytes:
        raise RuntimeError(
            f"reasoning dataset size mismatch: expected {config.dataset_size_bytes}, got {actual_size}"
        )
    actual_hash = sha256_file(config.dataset_path)
    if actual_hash != config.dataset_sha256:
        raise RuntimeError(
            f"reasoning dataset SHA-256 mismatch: expected {config.dataset_sha256}, got {actual_hash}"
        )


def load_runtime_inputs() -> RuntimeInputs:
    for path in (DEFAULT_MODEL_PATH, DEFAULT_TOKENIZER, STUDENT_TOKENIZER_PATH, NEW_TO_GEMMA_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"required reasoning materialization input is missing: {path}")
    original = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER))
    student = spm.SentencePieceProcessor(model_file=str(STUDENT_TOKENIZER_PATH))
    new_to_gemma = np.load(NEW_TO_GEMMA_PATH, allow_pickle=False)
    validate_tokenizer_mapping(student, original, new_to_gemma)
    special_student_ids = load_special_student_ids(STUDENT_TOKENIZER_PATH)
    _, chat_template_hash = load_and_validate_chat_template(original)
    provenance = {
        "teacher_model_path": str(DEFAULT_MODEL_PATH),
        "teacher_model_size_bytes": DEFAULT_MODEL_PATH.stat().st_size,
        "teacher_model_sha256": sha256_file(DEFAULT_MODEL_PATH),
        "original_tokenizer_path": str(DEFAULT_TOKENIZER),
        "original_tokenizer_sha256": sha256_file(DEFAULT_TOKENIZER),
        "student_tokenizer_path": str(STUDENT_TOKENIZER_PATH),
        "student_tokenizer_sha256": sha256_file(STUDENT_TOKENIZER_PATH),
        "new_to_gemma_path": str(NEW_TO_GEMMA_PATH),
        "new_to_gemma_sha256": sha256_file(NEW_TO_GEMMA_PATH),
        "chat_template_sha256": chat_template_hash,
        "special_student_ids": sorted(special_student_ids),
    }
    return RuntimeInputs(
        original=original,
        student=student,
        new_to_gemma=new_to_gemma,
        special_student_ids=special_student_ids,
        provenance=provenance,
        provenance_sha256=_json_hash(provenance),
    )


def _global_provenance(config: MaterializationConfig, runtime: RuntimeInputs) -> tuple[dict[str, Any], str]:
    payload = {
        "schema_version": 1,
        "dataset_path": str(config.dataset_path),
        "dataset_size_bytes": config.dataset_size_bytes,
        "dataset_sha256": config.dataset_sha256,
        "runtime": runtime.provenance,
        "runtime_provenance_sha256": runtime.provenance_sha256,
        "context_length": CONTEXT_LENGTH,
        "n_batch": 4096,
        "n_ubatch": 512,
        "target_eligible_positions": config.target_eligible_positions,
        "shard_size": config.shard_size,
        "top_k": TOP_K,
        "top_p": TOP_P,
        "temperature": TEMPERATURE,
        "reasoning_budget": -1,
        "filter_policy": "initial-optional-system-plus-first-user-no-tools-v1",
    }
    return payload, _json_hash(payload)


def _initial_state(config: MaterializationConfig, provenance_sha256: str) -> MaterializationState:
    return MaterializationState(
        provenance_sha256=provenance_sha256,
        trajectory_dir=str(config.trajectory_dir.resolve()),
        next_byte_offset=0,
        next_physical_row=0,
        accepted_count=0,
        rejected_count=0,
        eligible_count=0,
        next_shard_index=0,
        published_shards=(),
        status="running",
    )


def materialize(
    *,
    resume: bool = False,
    config: MaterializationConfig = DEFAULT_CONFIG,
    runtime_inputs: RuntimeInputs | None = None,
    teacher_factory: Callable[..., Any] = LlamaCppGemma4Teacher,
) -> dict[str, object]:
    if config.target_eligible_positions <= 0 or config.shard_size <= 0:
        raise ValueError("materialization target and shard size must be positive")
    if config.target_eligible_positions != REASONING_PCA_TARGET and config is DEFAULT_CONFIG:
        raise RuntimeError("default materializer target drifted from the fixed 50M contract")
    _validate_dataset(config)
    runtime = load_runtime_inputs() if runtime_inputs is None else runtime_inputs
    provenance, provenance_sha256 = _global_provenance(config, runtime)

    if resume:
        if config.manifest_path.exists():
            raise FileExistsError(f"completed materialization manifest already exists: {config.manifest_path}")
        state = load_resume_state(config.status_path, provenance_sha256)
        if state.status == "complete":
            raise RuntimeError("completed materialization cannot be resumed")
        writer = AtomicTrajectoryShardWriter(
            config.trajectory_dir,
            shard_size=config.shard_size,
            next_shard_index=state.next_shard_index,
            resume=True,
        )
        if not config.progress_path.is_file():
            raise FileNotFoundError(f"resume progress log is missing: {config.progress_path}")
        progress_mode = "a"
    else:
        for destination in (
            config.trajectory_dir,
            config.manifest_path,
            config.progress_path,
            config.status_path,
        ):
            if destination.exists():
                raise FileExistsError(f"refusing to overwrite materialization destination: {destination}")
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            if temporary.exists():
                raise FileExistsError(f"stale materialization temporary exists: {temporary}")
        writer = AtomicTrajectoryShardWriter(
            config.trajectory_dir,
            shard_size=config.shard_size,
        )
        state = _initial_state(config, provenance_sha256)
        publish_state(config.status_path, state)
        config.progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_mode = "x"

    checkpoint = dataclasses.replace(state, status="running")
    try:
        with config.progress_path.open(progress_mode, encoding="utf-8") as progress:
            _append_progress(
                progress,
                {
                    "event": "start" if not resume else "resume",
                    "next_physical_row": checkpoint.next_physical_row,
                    "eligible_count": checkpoint.eligible_count,
                    "target_eligible_positions": config.target_eligible_positions,
                    "provenance_sha256": provenance_sha256,
                },
            )
            with config.dataset_path.open("rb") as source, teacher_factory(
                n_ctx=CONTEXT_LENGTH,
                n_batch=4096,
                n_ubatch=512,
            ) as teacher:
                source.seek(checkpoint.next_byte_offset)
                current_accepted = checkpoint.accepted_count
                current_rejected = checkpoint.rejected_count
                current_eligible = checkpoint.eligible_count
                current_row = checkpoint.next_physical_row
                published_shards = list(checkpoint.published_shards)

                while current_eligible < config.target_eligible_positions:
                    byte_offset = source.tell()
                    raw_line = source.readline()
                    if not raw_line:
                        raise RuntimeError(
                            "reasoning dataset exhausted before reaching target eligible positions: "
                            f"{current_eligible} < {config.target_eligible_positions}"
                        )
                    physical_row = current_row
                    next_byte_offset = source.tell()
                    current_row += 1
                    try:
                        record = json.loads(raw_line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as error:
                        raise ValueError(f"invalid JSON at physical row {physical_row + 1}: {error}") from error
                    try:
                        candidate = extract_initial_prompt(record)
                    except (TypeError, ValueError) as error:
                        raise type(error)(
                            f"invalid schema at physical row {physical_row + 1}: {error}"
                        ) from error

                    if isinstance(candidate, Rejection):
                        current_rejected += 1
                        _append_progress(
                            progress,
                            {
                                "event": "rejection",
                                "physical_row_index": physical_row,
                                "byte_offset": byte_offset,
                                "reason": candidate.reason,
                                "accepted_count": current_accepted,
                                "rejected_count": current_rejected,
                                "eligible_count": current_eligible,
                            },
                        )
                        continue
                    if not isinstance(candidate, PromptCandidate):
                        raise RuntimeError("prompt filter returned an unknown result type")

                    prompt_text = render_reasoning_prompt(candidate.messages)
                    prompt_ids = encode_template_text(runtime.original, prompt_text)
                    remaining = CONTEXT_LENGTH - len(prompt_ids)
                    if remaining <= 0:
                        current_rejected += 1
                        _append_progress(
                            progress,
                            {
                                "event": "rejection",
                                "physical_row_index": physical_row,
                                "byte_offset": byte_offset,
                                "reason": "prompt_too_long",
                                "accepted_count": current_accepted,
                                "rejected_count": current_rejected,
                                "eligible_count": current_eligible,
                            },
                        )
                        continue

                    seed = derive_seed(config.dataset_sha256, physical_row)
                    generated = teacher.generate_for_tokens(
                        prompt_ids,
                        max_new_tokens=remaining,
                        top_k=TOP_K,
                        top_p=TOP_P,
                        temperature=TEMPERATURE,
                        seed=seed,
                    )
                    audit = audit_trajectory(
                        prompt_text,
                        generated.generated_token_ids,
                        generated.stopped_on_eog,
                        runtime.original,
                        runtime.student,
                        runtime.new_to_gemma,
                        runtime.special_student_ids,
                    )
                    if not audit.materializable:
                        current_rejected += 1
                        _append_progress(
                            progress,
                            {
                                "event": "rejection",
                                "physical_row_index": physical_row,
                                "byte_offset": byte_offset,
                                "seed": seed,
                                "reason": list(audit.rejection_reasons),
                                "generated_gemma_tokens": len(generated.generated_token_ids),
                                "replay_student_tokens": len(audit.student_ids),
                                "prompt_ms": generated.prompt_ms,
                                "decode_ms": generated.decode_ms,
                                "accepted_count": current_accepted,
                                "rejected_count": current_rejected,
                                "eligible_count": current_eligible,
                            },
                        )
                        continue

                    trajectory_record = {
                        "physical_row_index": physical_row,
                        "byte_offset": byte_offset,
                        "seed": seed,
                        "prompt_gemma_ids": prompt_ids,
                        "generated_gemma_ids": list(generated.generated_token_ids),
                        "student_replay_ids": list(audit.student_ids),
                        "eligible_count": audit.eligible_count,
                        "generated_marker_records": list(audit.generated_marker_records),
                        "student_marker_records": list(audit.student_marker_records),
                        "prompt_ms": generated.prompt_ms,
                        "decode_ms": generated.decode_ms,
                    }
                    shard = writer.append(trajectory_record)
                    current_accepted += 1
                    current_eligible += audit.eligible_count
                    _append_progress(
                        progress,
                        {
                            "event": "accepted",
                            "physical_row_index": physical_row,
                            "byte_offset": byte_offset,
                            "seed": seed,
                            "eligible_positions": audit.eligible_count,
                            "generated_gemma_tokens": len(generated.generated_token_ids),
                            "replay_student_tokens": len(audit.student_ids),
                            "prompt_ms": generated.prompt_ms,
                            "decode_ms": generated.decode_ms,
                            "accepted_count": current_accepted,
                            "rejected_count": current_rejected,
                            "eligible_count": current_eligible,
                            "target_eligible_positions": config.target_eligible_positions,
                        },
                    )
                    if shard is not None:
                        published_shards.append(shard)
                        checkpoint = MaterializationState(
                            provenance_sha256=provenance_sha256,
                            trajectory_dir=str(config.trajectory_dir.resolve()),
                            next_byte_offset=next_byte_offset,
                            next_physical_row=current_row,
                            accepted_count=current_accepted,
                            rejected_count=current_rejected,
                            eligible_count=current_eligible,
                            next_shard_index=writer.next_shard_index,
                            published_shards=tuple(published_shards),
                            status="running",
                        )
                        publish_state(config.status_path, checkpoint)

                if writer.buffered_count:
                    published_shards.append(writer.publish_final_shard())
                checkpoint = MaterializationState(
                    provenance_sha256=provenance_sha256,
                    trajectory_dir=str(config.trajectory_dir.resolve()),
                    next_byte_offset=source.tell(),
                    next_physical_row=current_row,
                    accepted_count=current_accepted,
                    rejected_count=current_rejected,
                    eligible_count=current_eligible,
                    next_shard_index=writer.next_shard_index,
                    published_shards=tuple(published_shards),
                    status="complete",
                )
                publish_state(config.status_path, checkpoint)
                manifest: dict[str, object] = {
                    **dataclasses.asdict(checkpoint),
                    "schema_version": 1,
                    "target_eligible_positions": config.target_eligible_positions,
                    "overshoot_eligible_positions": current_eligible
                    - config.target_eligible_positions,
                    "provenance": provenance,
                }
                _publish_new_json(config.manifest_path, manifest)
                _append_progress(progress, {"event": "complete", **manifest})
                return manifest
    except BaseException:
        failed_state = dataclasses.replace(checkpoint, status="failed")
        publish_state(config.status_path, failed_state)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    report = materialize(resume=arguments.resume)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
