#!/usr/bin/env python3
"""Run the fixed Project01 reasoning-prompt capacity gate."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
from jinja2 import Template
from sentencepiece import sentencepiece_model_pb2

from gguf_reader import GGUFReader
from llama_cpp_gemma4_teacher import DEFAULT_MODEL_PATH, LlamaCppGemma4Teacher
from project01_reasoning_prompt_capacity import (
    PromptCandidate,
    derive_seed,
    extract_initial_prompt,
    publish_json_report,
    render_reasoning_prompt,
    scan_prompt_file,
)
from project01_reasoning_trajectories import CONTEXT_LENGTH, REASONING_PCA_TARGET
from torch_gemma4_fp16 import DEFAULT_TOKENIZER


DATASET_PATH = Path(
    "/mnt/s8t/dataset-corpus/jingyaogong/minimind_dataset/sft_t2t.jsonl"
)
DATASET_SHA256 = "b5dab3d590b3b4ae3bfeec891ba0c76b0de5acbec4f4b078dcd3912eb1735c79"
DATASET_SIZE_BYTES = 14_096_018_369
STUDENT_TOKENIZER_PATH = Path("artifacts/project01/tokenizer/tokenizer.model")
NEW_TO_GEMMA_PATH = Path("artifacts/project01/tokenizer/new_to_gemma.npy")
REPORT_PATH = Path("reports/project01_teacher_reasoning_prompt_capacity.json")
EXPECTED_CHAT_TEMPLATE_SHA256 = (
    "9abc5d44ba649151b05d8350315cda3040a678482c01bffa242fedf9b1fd5471"
)
FILTER_POLICY_VERSION = "project01-reasoning-prompts-v1"
PILOT_COUNT = 64
TARGET_ELIGIBLE_POSITIONS = REASONING_PCA_TARGET
TOP_K = 64
TOP_P = 0.95
TEMPERATURE = 1.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            chunk = source.read(16 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_special_student_ids(model_path: Path) -> frozenset[int]:
    model = sentencepiece_model_pb2.ModelProto()
    model.ParseFromString(model_path.read_bytes())
    excluded_types = {
        sentencepiece_model_pb2.ModelProto.SentencePiece.UNKNOWN,
        sentencepiece_model_pb2.ModelProto.SentencePiece.CONTROL,
        sentencepiece_model_pb2.ModelProto.SentencePiece.USER_DEFINED,
    }
    result = {
        index for index, piece in enumerate(model.pieces) if piece.type in excluded_types
    }
    pad_id = int(model.trainer_spec.pad_id)
    if pad_id >= 0:
        result.add(pad_id)
    if not result:
        raise RuntimeError("student tokenizer has no excluded special-token IDs")
    return frozenset(result)


def validate_tokenizer_mapping(
    student: spm.SentencePieceProcessor,
    original: spm.SentencePieceProcessor,
    new_to_gemma: np.ndarray,
) -> None:
    if new_to_gemma.shape != (student.vocab_size(),) or new_to_gemma.dtype.kind not in "iu":
        raise RuntimeError(
            "new_to_gemma must be an integer vector with one entry per student token"
        )
    if np.any(new_to_gemma < 0) or np.any(new_to_gemma >= original.vocab_size()):
        raise RuntimeError("new_to_gemma contains an out-of-range original Gemma ID")
    for student_id, gemma_id in enumerate(new_to_gemma.tolist()):
        student_piece = student.id_to_piece(student_id)
        gemma_piece = original.id_to_piece(int(gemma_id))
        if student_piece != gemma_piece:
            raise RuntimeError(
                "student/original tokenizer piece mismatch at student ID "
                f"{student_id}: {student_piece!r} != {gemma_piece!r}"
            )
    if student.id_to_piece(student.bos_id()) != "<bos>":
        raise RuntimeError("student tokenizer BOS ID does not map to '<bos>'")
    if int(new_to_gemma[student.bos_id()]) != original.bos_id():
        raise RuntimeError("student BOS ID does not map to original Gemma BOS ID")
    required_markers = (
        "<|think|>",
        "<|channel>",
        "<channel|>",
        "<|turn>",
        "<turn|>",
    )
    for marker in required_markers:
        ids = list(student.encode(marker, out_type=int))
        if len(ids) != 1 or student.id_to_piece(ids[0]) != marker:
            raise RuntimeError(
                f"student tokenizer must preserve marker {marker!r} as exactly one piece, got {ids}"
            )


def encode_template_text(
    tokenizer: spm.SentencePieceProcessor,
    text: str,
) -> list[int]:
    bos_piece = tokenizer.id_to_piece(tokenizer.bos_id())
    if not text.startswith(bos_piece):
        raise ValueError(f"serialized Gemma prompt/replay must start with {bos_piece!r}")
    return [int(tokenizer.bos_id())] + [
        int(token_id) for token_id in tokenizer.encode(text[len(bos_piece):], out_type=int)
    ]


def load_and_validate_chat_template(
    original: spm.SentencePieceProcessor,
) -> tuple[str, str]:
    reader = GGUFReader(DEFAULT_MODEL_PATH, max_array_values=0)
    template_source = reader.metadata.get("tokenizer.chat_template")
    if not isinstance(template_source, str) or not template_source:
        raise RuntimeError("GGUF tokenizer.chat_template metadata is missing")
    template_hash = hashlib.sha256(template_source.encode("utf-8")).hexdigest()
    if template_hash != EXPECTED_CHAT_TEMPLATE_SHA256:
        raise RuntimeError(
            "GGUF chat-template SHA-256 drift: expected "
            f"{EXPECTED_CHAT_TEMPLATE_SHA256}, got {template_hash}"
        )

    compiled = Template(template_source)
    examples = (
        ({"role": "user", "content": "Why?"},),
        (
            {"role": "system", "content": "Be exact."},
            {"role": "user", "content": "Why?"},
        ),
    )
    bos_token = original.id_to_piece(original.bos_id())
    for messages in examples:
        canonical = compiled.render(
            messages=list(messages),
            tools=None,
            bos_token=bos_token,
            enable_thinking=True,
            add_generation_prompt=True,
        )
        fast = render_reasoning_prompt(messages)
        if canonical != fast:
            raise RuntimeError(
                "fixed no-tools prompt renderer diverges from the embedded GGUF template: "
                f"canonical={canonical!r}, fast={fast!r}"
            )
    return template_source, template_hash


def read_candidate_at_offset(
    path: Path,
    *,
    byte_offset: int,
    expected_physical_row_index: int,
) -> PromptCandidate:
    with path.open("rb") as source:
        source.seek(byte_offset)
        raw_line = source.readline()
    if not raw_line:
        raise RuntimeError(
            f"pilot row {expected_physical_row_index + 1} byte offset points past EOF"
        )
    try:
        record = json.loads(raw_line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"pilot row {expected_physical_row_index + 1} changed after CPU scan: {error}"
        ) from error
    result = extract_initial_prompt(record)
    if not isinstance(result, PromptCandidate):
        raise RuntimeError(
            f"accepted pilot row {expected_physical_row_index + 1} no longer passes filtering"
        )
    return result


def replay_eligible_positions(
    *,
    prompt_text: str,
    generated_token_ids: list[int],
    original: spm.SentencePieceProcessor,
    student: spm.SentencePieceProcessor,
    new_to_gemma: np.ndarray,
    special_student_ids: frozenset[int],
) -> tuple[int, int, str]:
    generated_text = original.decode(generated_token_ids)
    if "<|channel>thought\n" not in generated_text:
        raise ValueError("missing_thought_channel_start")
    if "<channel|>" not in generated_text:
        raise ValueError("missing_thought_channel_end")
    if not generated_text.rstrip().endswith("<turn|>"):
        raise ValueError("missing_turn_terminator")
    replay_text = prompt_text + generated_text
    student_ids = encode_template_text(student, replay_text)
    if not student_ids:
        raise RuntimeError("student tokenizer returned an empty replay")
    if len(student_ids) > CONTEXT_LENGTH:
        raise ValueError("student_replay_too_long")
    for student_id in student_ids:
        gemma_id = int(new_to_gemma[student_id])
        if student.id_to_piece(student_id) != original.id_to_piece(gemma_id):
            raise RuntimeError(
                f"replay piece alignment failed at student ID {student_id}, Gemma ID {gemma_id}"
            )
    eligible = sum(token_id not in special_student_ids for token_id in student_ids)
    return eligible, len(student_ids), generated_text


def run() -> dict[str, Any]:
    for required in (
        DATASET_PATH,
        DEFAULT_MODEL_PATH,
        DEFAULT_TOKENIZER,
        STUDENT_TOKENIZER_PATH,
        NEW_TO_GEMMA_PATH,
    ):
        if not required.is_file():
            raise FileNotFoundError(f"required Project01 preflight input is missing: {required}")
    if REPORT_PATH.exists() or REPORT_PATH.with_suffix(REPORT_PATH.suffix + ".tmp").exists():
        raise FileExistsError(
            f"capacity report destination or temporary file already exists: {REPORT_PATH}"
        )

    original = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER))
    student = spm.SentencePieceProcessor(model_file=str(STUDENT_TOKENIZER_PATH))
    new_to_gemma = np.load(NEW_TO_GEMMA_PATH, allow_pickle=False)
    validate_tokenizer_mapping(student, original, new_to_gemma)
    special_student_ids = load_special_student_ids(STUDENT_TOKENIZER_PATH)
    template_source, template_hash = load_and_validate_chat_template(original)

    def tokenize_prompt(messages: tuple[dict[str, str], ...]) -> list[int]:
        return encode_template_text(student, render_reasoning_prompt(messages))

    scan = scan_prompt_file(
        DATASET_PATH,
        tokenize_prompt=tokenize_prompt,
        is_special_token=lambda token_id: token_id in special_student_ids,
        context_length=CONTEXT_LENGTH,
        sample_count=PILOT_COUNT,
        expected_file_sha256=DATASET_SHA256,
    )
    if scan.file_size_bytes != DATASET_SIZE_BYTES:
        raise RuntimeError(
            "dataset byte-size mismatch: expected "
            f"{DATASET_SIZE_BYTES}, got {scan.file_size_bytes}"
        )
    if scan.theoretical_eligible_upper_bound < TARGET_ELIGIBLE_POSITIONS:
        raise RuntimeError(
            "reasoning prompt theoretical capacity is insufficient: "
            f"{scan.theoretical_eligible_upper_bound} < {TARGET_ELIGIBLE_POSITIONS}"
        )

    pilot_rows: list[dict[str, Any]] = []
    eligible_total = 0
    natural_terminations = 0
    with LlamaCppGemma4Teacher(n_ctx=CONTEXT_LENGTH) as teacher:
        for physical_index, byte_offset in zip(
            scan.pilot_physical_row_indices, scan.pilot_byte_offsets, strict=True
        ):
            candidate = read_candidate_at_offset(
                DATASET_PATH,
                byte_offset=byte_offset,
                expected_physical_row_index=physical_index,
            )
            prompt_text = render_reasoning_prompt(candidate.messages)
            prompt_ids = encode_template_text(original, prompt_text)
            remaining = CONTEXT_LENGTH - len(prompt_ids)
            if remaining <= 0:
                raise RuntimeError(
                    f"accepted pilot row {physical_index + 1} has no generation capacity"
                )
            seed = derive_seed(DATASET_SHA256, physical_index)
            generated = teacher.generate_for_tokens(
                prompt_ids,
                max_new_tokens=remaining,
                top_k=TOP_K,
                top_p=TOP_P,
                temperature=TEMPERATURE,
                seed=seed,
            )
            rejection_reason: str | None = None
            eligible = 0
            replay_tokens = 0
            if not generated.stopped_on_eog:
                rejection_reason = "context_exhausted_without_eog"
            else:
                try:
                    eligible, replay_tokens, _ = replay_eligible_positions(
                        prompt_text=prompt_text,
                        generated_token_ids=generated.generated_token_ids,
                        original=original,
                        student=student,
                        new_to_gemma=new_to_gemma,
                        special_student_ids=special_student_ids,
                    )
                except ValueError as error:
                    rejection_reason = str(error)
                else:
                    natural_terminations += 1
                    eligible_total += eligible
            pilot_rows.append(
                {
                    "physical_row_index_one_based": physical_index + 1,
                    "byte_offset": byte_offset,
                    "seed": seed,
                    "prompt_gemma_tokens": len(prompt_ids),
                    "generated_gemma_tokens": len(generated.generated_token_ids),
                    "replay_student_tokens": replay_tokens,
                    "eligible_student_positions": eligible,
                    "stopped_on_eog": generated.stopped_on_eog,
                    "rejection_reason": rejection_reason,
                    "prompt_ms": generated.prompt_ms,
                    "decode_ms": generated.decode_ms,
                }
            )

    if len(pilot_rows) != PILOT_COUNT:
        raise RuntimeError(f"expected {PILOT_COUNT} pilot results, got {len(pilot_rows)}")
    if natural_terminations == 0:
        raise RuntimeError("all 64 pilot generations were rejected")
    estimated_capacity = eligible_total * scan.accepted_rows / PILOT_COUNT
    if estimated_capacity < TARGET_ELIGIBLE_POSITIONS:
        raise RuntimeError(
            "reasoning prompt estimated capacity is insufficient: "
            f"{estimated_capacity:.3f} < {TARGET_ELIGIBLE_POSITIONS}"
        )

    model_sha256 = sha256_file(DEFAULT_MODEL_PATH)
    report: dict[str, Any] = {
        "capacity_gates_passed": True,
        "target_eligible_positions": TARGET_ELIGIBLE_POSITIONS,
        "filter_policy_version": FILTER_POLICY_VERSION,
        "dataset": {
            "path": str(DATASET_PATH),
            "size_bytes": scan.file_size_bytes,
            "sha256": scan.file_sha256,
            "physical_rows": scan.physical_rows,
            "accepted_prompt_rows": scan.accepted_rows,
            "rejection_counts": scan.rejection_counts,
            "accepted_row_indices_sha256": scan.accepted_row_indices_sha256,
        },
        "prompt_tokens": {
            "min": scan.prompt_token_count_min,
            "max": scan.prompt_token_count_max,
            "sum": scan.prompt_token_count_sum,
            "mean": scan.prompt_token_count_mean,
        },
        "theoretical_eligible_upper_bound": scan.theoretical_eligible_upper_bound,
        "teacher": {
            "model_path": str(DEFAULT_MODEL_PATH),
            "model_size_bytes": DEFAULT_MODEL_PATH.stat().st_size,
            "model_sha256": model_sha256,
            "chat_template_sha256": template_hash,
            "chat_template_size_bytes": len(template_source.encode("utf-8")),
            "context_length": CONTEXT_LENGTH,
            "reasoning": "on",
            "reasoning_budget": -1,
            "top_k": TOP_K,
            "top_p": TOP_P,
            "temperature": TEMPERATURE,
        },
        "student_tokenizer": {
            "model_path": str(STUDENT_TOKENIZER_PATH),
            "model_sha256": sha256_file(STUDENT_TOKENIZER_PATH),
            "new_to_gemma_path": str(NEW_TO_GEMMA_PATH),
            "new_to_gemma_sha256": sha256_file(NEW_TO_GEMMA_PATH),
            "special_student_ids": sorted(special_student_ids),
        },
        "pilot": {
            "count": PILOT_COUNT,
            "natural_terminations": natural_terminations,
            "rejections": PILOT_COUNT - natural_terminations,
            "eligible_positions_sum_including_rejections_as_zero": eligible_total,
            "eligible_positions_mean_including_rejections_as_zero": eligible_total / PILOT_COUNT,
            "estimated_total_eligible_positions": estimated_capacity,
            "rows": pilot_rows,
        },
    }
    publish_json_report(REPORT_PATH, report)
    return report


def main() -> None:
    report = run()
    print(json.dumps({
        "report": str(REPORT_PATH),
        "capacity_gates_passed": report["capacity_gates_passed"],
        "accepted_prompt_rows": report["dataset"]["accepted_prompt_rows"],
        "estimated_total_eligible_positions": report["pilot"]["estimated_total_eligible_positions"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
