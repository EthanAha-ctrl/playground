#!/usr/bin/env python3
"""Deterministic CPU-side capacity scan for Project01 reasoning prompts."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from array import array
from collections import Counter
from pathlib import Path
from typing import Callable, Mapping, Sequence


@dataclasses.dataclass(frozen=True)
class PromptCandidate:
    messages: tuple[dict[str, str], ...]


@dataclasses.dataclass(frozen=True)
class Rejection:
    reason: str


@dataclasses.dataclass(frozen=True)
class CpuCapacityScan:
    file_size_bytes: int
    file_sha256: str
    physical_rows: int
    accepted_rows: int
    rejection_counts: dict[str, int]
    prompt_token_count_min: int
    prompt_token_count_max: int
    prompt_token_count_sum: int
    theoretical_eligible_upper_bound: int
    accepted_row_indices_sha256: str
    pilot_physical_row_indices: tuple[int, ...]
    pilot_byte_offsets: tuple[int, ...]

    @property
    def prompt_token_count_mean(self) -> float:
        if self.accepted_rows == 0:
            raise RuntimeError("accepted prompt count is zero")
        return self.prompt_token_count_sum / self.accepted_rows


def _nonempty_tool_field(mapping: Mapping[str, object]) -> bool:
    return any(key in mapping and bool(mapping[key]) for key in ("tools", "tool_calls"))


def extract_initial_prompt(record: object) -> PromptCandidate | Rejection:
    """Extract an optional system turn and the first user turn from one strict row."""

    if not isinstance(record, dict):
        raise TypeError("JSONL row must be an object")
    conversations = record.get("conversations")
    if not isinstance(conversations, list):
        raise TypeError("row.conversations must be a list")
    if _nonempty_tool_field(record):
        return Rejection("tool_sample")

    allowed_roles = {"system", "user", "assistant", "tool"}
    for message in conversations:
        if not isinstance(message, dict):
            raise TypeError("each conversation message must be an object")
        role = message.get("role")
        content = message.get("content")
        if role not in allowed_roles:
            raise ValueError(f"invalid conversation role: {role!r}")
        if not isinstance(content, str):
            raise TypeError(f"message content for role {role!r} must be a string")
        if role == "tool" or _nonempty_tool_field(message):
            return Rejection("tool_sample")

    cursor = 0
    selected: list[dict[str, str]] = []
    if conversations and conversations[0]["role"] == "system":
        system_content = conversations[0]["content"]
        if not system_content.strip():
            return Rejection("empty_system")
        selected.append({"role": "system", "content": system_content})
        cursor = 1
    if cursor >= len(conversations) or conversations[cursor]["role"] != "user":
        return Rejection("missing_initial_user")
    user_content = conversations[cursor]["content"]
    if not user_content.strip():
        return Rejection("empty_initial_user")
    selected.append({"role": "user", "content": user_content})
    return PromptCandidate(messages=tuple(selected))


def evenly_spaced_indices(count: int, sample_count: int) -> tuple[int, ...]:
    if count < 1:
        raise ValueError("count must be positive")
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if count < sample_count:
        raise ValueError(f"need at least {sample_count} accepted rows, got {count}")
    if sample_count == 1:
        return (0,)
    return tuple(
        math.floor(index * (count - 1) / (sample_count - 1))
        for index in range(sample_count)
    )


def derive_seed(dataset_sha256: str, physical_row_index: int) -> int:
    if (
        len(dataset_sha256) != 64
        or dataset_sha256.lower() != dataset_sha256
        or any(character not in "0123456789abcdef" for character in dataset_sha256)
    ):
        raise ValueError("dataset_sha256 must be 64 lowercase hexadecimal characters")
    if physical_row_index < 0:
        raise ValueError("physical_row_index must be nonnegative")
    digest = hashlib.sha256(
        f"{dataset_sha256}:{physical_row_index}".encode("ascii")
    ).digest()
    return int.from_bytes(digest[:4], "big", signed=False)


def render_reasoning_prompt(messages: tuple[dict[str, str], ...]) -> str:
    """Fast exact rendering for the validated no-tools Gemma 4 template path."""

    if not messages or messages[-1].get("role") != "user":
        raise ValueError("reasoning prompt must end with a user message")
    cursor = 0
    rendered = "<bos><|turn>system\n<|think|>\n"
    if messages[0].get("role") == "system":
        rendered += messages[0]["content"].strip()
        cursor = 1
    rendered += "<turn|>\n"
    if cursor != len(messages) - 1:
        raise ValueError("reasoning prompt supports one optional system and one user message")
    rendered += f"<|turn>user\n{messages[cursor]['content'].strip()}<turn|>\n"
    rendered += "<|turn>model\n"
    return rendered


def publish_json_report(path: Path, payload: object) -> None:
    """Publish a new JSON report atomically; refuse overwrite and stale temporary files."""

    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing report: {path}")
    if temporary.exists():
        raise FileExistsError(f"stale temporary report exists: {temporary}")
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("xb") as output:
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    except Exception:
        if path.exists():
            raise RuntimeError(f"report publication failed after destination appeared: {path}")
        raise


def scan_prompt_file(
    path: Path,
    *,
    tokenize_prompt: Callable[[tuple[dict[str, str], ...]], Sequence[int]],
    is_special_token: Callable[[int], bool],
    context_length: int,
    sample_count: int = 64,
    expected_file_sha256: str | None = None,
) -> CpuCapacityScan:
    """Stream a JSONL file once and return deterministic capacity metadata."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"reasoning prompt JSONL not found: {path}")
    if context_length < 1:
        raise ValueError("context_length must be positive")

    accepted_indices = array("Q")
    accepted_offsets = array("Q")
    accepted_hash = hashlib.sha256()
    rejection_counts: Counter[str] = Counter()
    prompt_min: int | None = None
    prompt_max = 0
    prompt_sum = 0
    theoretical_upper_bound = 0
    physical_rows = 0
    file_size_bytes = 0
    file_hash = hashlib.sha256()

    with path.open("rb") as source:
        while True:
            byte_offset = source.tell()
            raw_line = source.readline()
            if raw_line == b"":
                break
            file_size_bytes += len(raw_line)
            file_hash.update(raw_line)
            physical_row_index = physical_rows
            physical_rows += 1
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(
                    f"invalid UTF-8 at physical row {physical_row_index + 1}: {error}"
                ) from error
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSON at physical row {physical_row_index + 1}: {error}"
                ) from error
            try:
                extracted = extract_initial_prompt(record)
            except (TypeError, ValueError) as error:
                raise type(error)(
                    f"invalid schema at physical row {physical_row_index + 1}: {error}"
                ) from error
            if isinstance(extracted, Rejection):
                rejection_counts[extracted.reason] += 1
                continue

            token_ids = tuple(int(token_id) for token_id in tokenize_prompt(extracted.messages))
            if not token_ids:
                raise ValueError(
                    f"prompt tokenizer returned no tokens at physical row {physical_row_index + 1}"
                )
            if len(token_ids) > context_length:
                rejection_counts["context_too_long"] += 1
                continue
            special_count = sum(bool(is_special_token(token_id)) for token_id in token_ids)
            theoretical_upper_bound += context_length - special_count
            accepted_indices.append(physical_row_index)
            accepted_offsets.append(byte_offset)
            accepted_hash.update(f"{physical_row_index}\n".encode("ascii"))
            prompt_sum += len(token_ids)
            prompt_min = len(token_ids) if prompt_min is None else min(prompt_min, len(token_ids))
            prompt_max = max(prompt_max, len(token_ids))

    if physical_rows == 0:
        raise ValueError(f"reasoning prompt JSONL is empty: {path}")
    file_sha256 = file_hash.hexdigest()
    if expected_file_sha256 is not None and file_sha256 != expected_file_sha256:
        raise RuntimeError(
            f"dataset SHA-256 mismatch: expected {expected_file_sha256}, got {file_sha256}"
        )
    pilot_ordinals = evenly_spaced_indices(len(accepted_indices), sample_count)
    pilot_indices = tuple(int(accepted_indices[index]) for index in pilot_ordinals)
    pilot_offsets = tuple(int(accepted_offsets[index]) for index in pilot_ordinals)
    return CpuCapacityScan(
        file_size_bytes=file_size_bytes,
        file_sha256=file_sha256,
        physical_rows=physical_rows,
        accepted_rows=len(accepted_indices),
        rejection_counts=dict(sorted(rejection_counts.items())),
        prompt_token_count_min=prompt_min if prompt_min is not None else 0,
        prompt_token_count_max=prompt_max,
        prompt_token_count_sum=prompt_sum,
        theoretical_eligible_upper_bound=theoretical_upper_bound,
        accepted_row_indices_sha256=accepted_hash.hexdigest(),
        pilot_physical_row_indices=pilot_indices,
        pilot_byte_offsets=pilot_offsets,
    )
