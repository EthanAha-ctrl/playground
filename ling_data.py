#!/usr/bin/env python3
"""Strict Ling chat rendering, short packing, corpus estimation, and resume data flow."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import stat
import struct
import threading
import weakref
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence

import torch
from torch import Tensor

from ling_contract import Provenance, TrainingCursor


SHORT_TOKENS = 8_192
MAX_CONTEXT = 131_072
DEFERRED_MIN_TOKENS = SHORT_TOKENS + 1
EOG_TOKEN = "<|role_end|>"
EOG_TOKEN_ID = 156_895
VOCAB_SIZE = 157_184
DEFERRED_MANIFEST_SCHEMA_VERSION = 1
DEFERRED_JOURNAL_SCHEMA_VERSION = 1
DEFERRED_JOURNAL_SUFFIX = ".journal"
_SHA256 = re.compile(r"[0-9a-f]{64}", flags=re.ASCII)
_SEMANTIC_REJECTIONS = frozenset({"tool_sample", "over_max_context"})
_TOKENIZER_FILES = (
    "chat_template.jinja",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
_ROW_KEYS = frozenset({"conversations", "tools", "tool_calls"})
_MESSAGE_KEYS = frozenset(
    {"role", "content", "reasoning", "reasoning_content", "tools", "tool_calls"}
)
_ALLOWED_ROLES = frozenset({"system", "user", "assistant", "tool"})
_ASSISTANT_PREFIXES: weakref.WeakKeyDictionary[Any, tuple[int, ...]] = weakref.WeakKeyDictionary()
_ASSISTANT_PREFIX_LOCK = threading.RLock()


def _strict_integer(value: object, label: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}, got {value}")
    return value


def _validate_digest(value: object, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


@dataclasses.dataclass(frozen=True)
class LogicalConversation:
    input_ids: tuple[int, ...]
    valid_mask: tuple[bool, ...]
    eligible_mask: tuple[bool, ...]
    assistant_prefix_ids: tuple[int, ...]
    physical_row: int = -1

    def __post_init__(self) -> None:
        length = len(self.input_ids)
        if length <= 0 or length > MAX_CONTEXT:
            raise ValueError(
                f"logical conversation token count must be within [1, {MAX_CONTEXT}], got {length}"
            )
        if len(self.valid_mask) != length or len(self.eligible_mask) != length:
            raise ValueError("logical conversation token and mask lengths differ")
        if not self.assistant_prefix_ids:
            raise ValueError("logical conversation assistant prefix must be nonempty")
        for values in (self.input_ids, self.assistant_prefix_ids):
            for token_id in values:
                _strict_integer(token_id, "token ID", minimum=0)
                if token_id >= VOCAB_SIZE:
                    raise ValueError(f"token ID exceeds Ling vocabulary: {token_id}")
        if any(type(value) is not bool for value in self.valid_mask) or any(
            type(value) is not bool for value in self.eligible_mask
        ):
            raise TypeError("logical conversation masks must contain Boolean values")
        if any(eligible and not valid for eligible, valid in zip(self.eligible_mask, self.valid_mask)):
            raise ValueError("eligible mask cannot include an invalid token")
        _strict_integer(self.physical_row, "physical_row", minimum=-1)

    @property
    def token_count(self) -> int:
        return len(self.input_ids)

    @property
    def eligible_count(self) -> int:
        return sum(self.eligible_mask)


@dataclasses.dataclass(frozen=True)
class SemanticRejection:
    category: str
    physical_row: int
    token_count: int | None

    def __post_init__(self) -> None:
        if self.category not in _SEMANTIC_REJECTIONS:
            raise ValueError(f"unknown semantic rejection category: {self.category!r}")
        _strict_integer(self.physical_row, "physical_row", minimum=-1)
        if self.category == "tool_sample":
            if self.token_count is not None:
                raise ValueError("tool_sample rejection must not claim a token count")
            return
        count = _strict_integer(self.token_count, "overlength token_count", minimum=1)
        if count <= MAX_CONTEXT:
            raise ValueError("over_max_context rejection must exceed 131072 tokens")


@dataclasses.dataclass(frozen=True)
class ConversationSpan:
    physical_row: int
    start: int
    stop: int

    def __post_init__(self) -> None:
        _strict_integer(self.physical_row, "span physical_row", minimum=-1)
        start = _strict_integer(self.start, "span start", minimum=0)
        stop = _strict_integer(self.stop, "span stop", minimum=1)
        if stop <= start:
            raise ValueError(f"span must have positive length, got [{start}, {stop})")


@dataclasses.dataclass(frozen=True)
class PhysicalBatch:
    input_ids: Tensor
    positions: Tensor
    cu_seqlens: Tensor
    valid_mask: Tensor
    eligible_mask: Tensor
    spans: tuple[ConversationSpan, ...]
    epoch_index: int
    last_row: int
    max_seqlen: int

    def __post_init__(self) -> None:
        if self.input_ids.ndim != 1 or self.input_ids.dtype is not torch.int64:
            raise TypeError("physical input_ids must be one-dimensional int64")
        if self.positions.shape != self.input_ids.shape or self.positions.dtype is not torch.int64:
            raise TypeError("physical positions must match input_ids as int64")
        if self.valid_mask.shape != self.input_ids.shape or self.valid_mask.dtype is not torch.bool:
            raise TypeError("physical valid_mask must match input_ids as bool")
        if self.eligible_mask.shape != self.input_ids.shape or self.eligible_mask.dtype is not torch.bool:
            raise TypeError("physical eligible_mask must match input_ids as bool")
        if self.cu_seqlens.ndim != 1 or self.cu_seqlens.dtype is not torch.int32:
            raise TypeError("physical cu_seqlens must be one-dimensional int32")
        if self.input_ids.numel() != SHORT_TOKENS:
            raise ValueError(f"physical batch must contain exactly {SHORT_TOKENS} tokens")
        boundaries = tuple(int(value) for value in self.cu_seqlens.tolist())
        if (
            len(boundaries) < 2
            or boundaries[0] != 0
            or boundaries[-1] != SHORT_TOKENS
            or any(right <= left for left, right in zip(boundaries, boundaries[1:]))
        ):
            raise ValueError("physical cu_seqlens must be a strict complete positive partition")
        expected_positions = tuple(
            position
            for left, right in zip(boundaries, boundaries[1:])
            for position in range(right - left)
        )
        if tuple(int(value) for value in self.positions.tolist()) != expected_positions:
            raise ValueError("physical positions must restart at every conversation boundary")
        expected_max = max(right - left for left, right in zip(boundaries, boundaries[1:]))
        if self.max_seqlen != expected_max:
            raise ValueError(
                f"physical max_seqlen drift: expected {expected_max}, got {self.max_seqlen}"
            )
        if torch.any(self.eligible_mask & ~self.valid_mask).item():
            raise ValueError("physical eligible_mask cannot include invalid tokens")
        _strict_integer(self.epoch_index, "epoch_index", minimum=0)
        _strict_integer(self.last_row, "last_row", minimum=-1)

    @property
    def eligible_count(self) -> int:
        return int(self.eligible_mask.sum().item())

    @property
    def valid_count(self) -> int:
        return int(self.valid_mask.sum().item())

    def to(self, device: torch.device | str) -> "PhysicalBatch":
        target = torch.device(device)
        return dataclasses.replace(
            self,
            input_ids=self.input_ids.to(target),
            positions=self.positions.to(target),
            cu_seqlens=self.cu_seqlens.to(target),
            valid_mask=self.valid_mask.to(target),
            eligible_mask=self.eligible_mask.to(target),
        )


@dataclasses.dataclass(frozen=True)
class DeferredLongRow:
    physical_row: int
    token_count: int
    eligible_count: int
    token_digest: str
    mask_digest: str

    def __post_init__(self) -> None:
        _strict_integer(self.physical_row, "deferred physical_row", minimum=0)
        count = _strict_integer(self.token_count, "deferred token_count", minimum=1)
        if count < DEFERRED_MIN_TOKENS or count > MAX_CONTEXT:
            raise ValueError("deferred token_count must be within [8193, 131072]")
        eligible = _strict_integer(self.eligible_count, "deferred eligible_count", minimum=1)
        if eligible > count:
            raise ValueError("deferred eligible_count cannot exceed token_count")
        _validate_digest(self.token_digest, "deferred token_digest")
        _validate_digest(self.mask_digest, "deferred mask_digest")


@dataclasses.dataclass(frozen=True)
class DeferredManifest:
    provenance: Provenance
    rows: tuple[DeferredLongRow, ...]
    digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.provenance, Provenance):
            raise TypeError("deferred manifest provenance must be Provenance")
        _validate_digest(self.digest, "deferred manifest digest")
        previous = -1
        for row in self.rows:
            if not isinstance(row, DeferredLongRow):
                raise TypeError("deferred manifest rows must be DeferredLongRow values")
            if row.physical_row <= previous:
                raise ValueError("deferred physical rows must be strictly increasing")
            previous = row.physical_row


@dataclasses.dataclass(frozen=True)
class CorpusEstimate:
    file_size: int
    mtime_ns: int
    offsets: tuple[int, ...]
    sampled_rows: int
    accepted_short_rows: int
    deferred_rows: int
    semantic_rejections: Mapping[str, int]
    token_quantiles: Mapping[str, int]
    estimated_epoch_eligible_tokens: int
    tokenizer_hashes: Mapping[str, str]

    def __post_init__(self) -> None:
        _strict_integer(self.file_size, "estimate file_size", minimum=1)
        _strict_integer(self.mtime_ns, "estimate mtime_ns", minimum=0)
        _strict_integer(self.sampled_rows, "estimate sampled_rows", minimum=1)
        _strict_integer(self.accepted_short_rows, "estimate accepted_short_rows", minimum=0)
        _strict_integer(self.deferred_rows, "estimate deferred_rows", minimum=0)
        _strict_integer(
            self.estimated_epoch_eligible_tokens,
            "estimated epoch eligible tokens",
            minimum=0,
        )
        object.__setattr__(self, "semantic_rejections", MappingProxyType(dict(self.semantic_rejections)))
        object.__setattr__(self, "token_quantiles", MappingProxyType(dict(self.token_quantiles)))
        object.__setattr__(self, "tokenizer_hashes", MappingProxyType(dict(self.tokenizer_hashes)))


def _validate_tool_field(value: object, label: str) -> bool:
    if value is None:
        return False
    if isinstance(value, list):
        return bool(value)
    if isinstance(value, str):
        if not value:
            return False
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"{label} must contain a valid JSON list") from error
        if not isinstance(decoded, list):
            raise ValueError(f"{label} must contain a valid JSON list")
        return bool(decoded)
    raise TypeError(f"{label} must be a list, a JSON-encoded list, or null")


def _is_alternating_dialogue(roles: Sequence[str]) -> bool:
    return bool(roles) and roles[-1] == "assistant" and all(
        role == ("user" if index % 2 == 0 else "assistant")
        for index, role in enumerate(roles)
    )


def _messages_for_row(row: object, *, physical_row: int) -> tuple[list[dict[str, str]], bool]:
    if not isinstance(row, dict):
        raise TypeError(f"structured row must be an object, got {type(row).__name__}")
    unknown_row_keys = sorted(set(row) - _ROW_KEYS)
    if unknown_row_keys:
        raise ValueError(f"structured row {physical_row} has unknown row keys: {unknown_row_keys!r}")
    tool_sample = False
    for field in ("tools", "tool_calls"):
        if field in row:
            tool_sample = _validate_tool_field(
                row[field], f"structured row {physical_row} {field}"
            ) or tool_sample
    raw_messages = row.get("conversations")
    if not isinstance(raw_messages, list):
        raise TypeError(f"structured row {physical_row} conversations must be a list")
    if not raw_messages:
        raise ValueError(f"structured row {physical_row} conversations must be nonempty")

    roles: list[str] = []
    messages: list[dict[str, str]] = []
    for index, raw_message in enumerate(raw_messages):
        if not isinstance(raw_message, dict):
            raise TypeError(f"structured row {physical_row} message {index} must be an object")
        unknown_message_keys = sorted(set(raw_message) - _MESSAGE_KEYS)
        if unknown_message_keys:
            raise ValueError(
                f"structured row {physical_row} message {index} has unknown message keys: "
                f"{unknown_message_keys!r}"
            )
        role = raw_message.get("role")
        if not isinstance(role, str) or role not in _ALLOWED_ROLES:
            raise ValueError(
                f"structured row {physical_row} message {index} has invalid role {role!r}"
            )
        content = raw_message.get("content")
        if not isinstance(content, str):
            raise TypeError(f"structured row {physical_row} message {index} content must be a string")
        for private_field in ("reasoning", "reasoning_content"):
            if private_field in raw_message and raw_message[private_field] is not None and not isinstance(
                raw_message[private_field], str
            ):
                raise TypeError(
                    f"structured row {physical_row} message {index} {private_field} must be a string or null"
                )
        for tool_field in ("tools", "tool_calls"):
            if tool_field in raw_message:
                tool_sample = _validate_tool_field(
                    raw_message[tool_field],
                    f"structured row {physical_row} message {index} {tool_field}",
                ) or tool_sample
        if role == "tool":
            tool_sample = True
        roles.append(role)
        messages.append({"role": role, "content": content})

    if tool_sample:
        return messages, True
    dialogue_start = 1 if roles[0] == "system" else 0
    if (
        dialogue_start == 0
        and len(roles) >= 3
        and roles[:2] == ["user", "user"]
        and _is_alternating_dialogue(roles[1:])
    ):
        # A source segment in MiniMind's published sft_t2t.jsonl encodes the
        # leading system instruction as role=user, followed by the real user
        # turn. Preserve every byte of content while restoring that explicit
        # structural convention before invoking Ling's official template.
        roles[0] = "system"
        messages[0] = {"role": "system", "content": messages[0]["content"]}
        dialogue_start = 1
    if "system" in roles[dialogue_start:]:
        raise ValueError(f"structured row {physical_row} has invalid role order")
    dialogue = roles[dialogue_start:]
    if not _is_alternating_dialogue(dialogue):
        raise ValueError(f"structured row {physical_row} has invalid role order")
    return messages, False


def _template_ids(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool,
) -> tuple[int, ...]:
    result = tokenizer.apply_chat_template(
        [dict(message) for message in messages],
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
        return_dict=False,
    )
    if not isinstance(result, (list, tuple)) or not result:
        raise RuntimeError(
            "official Ling tokenizer returned an invalid token sequence from apply_chat_template"
        )
    ids = tuple(result)
    for token_id in ids:
        _strict_integer(token_id, "official template token ID", minimum=0)
        if token_id >= VOCAB_SIZE:
            raise RuntimeError(f"official template token ID exceeds vocabulary: {token_id}")
    return ids


def _validate_eog_contract(tokenizer: Any) -> None:
    token_id = tokenizer.convert_tokens_to_ids(EOG_TOKEN)
    token = tokenizer.convert_ids_to_tokens(EOG_TOKEN_ID)
    if token_id != EOG_TOKEN_ID or token != EOG_TOKEN:
        raise RuntimeError(
            "Ling EOG token contract drift: "
            f"expected {EOG_TOKEN!r}/{EOG_TOKEN_ID}, got {token!r}/{token_id!r}"
        )


def _official_assistant_prefix(tokenizer: Any) -> tuple[int, ...]:
    try:
        with _ASSISTANT_PREFIX_LOCK:
            cached = _ASSISTANT_PREFIXES.get(tokenizer)
    except (TypeError, ValueError) as error:
        raise TypeError("official Ling tokenizer must support identity-safe weak caching") from error
    if cached is not None:
        return cached

    canonical_prompt = ({"role": "user", "content": ""},)
    prompt_ids = _template_ids(
        tokenizer,
        canonical_prompt,
        add_generation_prompt=False,
    )
    generation_ids = _template_ids(
        tokenizer,
        canonical_prompt,
        add_generation_prompt=True,
    )
    if (
        len(generation_ids) <= len(prompt_ids)
        or generation_ids[: len(prompt_ids)] != prompt_ids
    ):
        raise RuntimeError(
            "official Ling assistant prefix is not a strict extension of its prompt"
        )
    prefix = generation_ids[len(prompt_ids) :]
    with _ASSISTANT_PREFIX_LOCK:
        existing = _ASSISTANT_PREFIXES.get(tokenizer)
        if existing is not None and existing != prefix:
            raise RuntimeError("official Ling assistant prefix changed during one process")
        _ASSISTANT_PREFIXES[tokenizer] = prefix
    return prefix


def _subsequence_count(values: Sequence[int], needle: Sequence[int]) -> int:
    if not needle or len(needle) > len(values):
        return 0
    width = len(needle)
    expected = tuple(needle)
    first = expected[0]
    count = 0
    start = 0
    final_start = len(values) - width
    while start <= final_start:
        try:
            index = values.index(first, start, final_start + 1)
        except ValueError:
            break
        if tuple(values[index : index + width]) == expected:
            count += 1
        start = index + 1
    return count


def render_training_row(
    tokenizer: Any,
    row: object,
    *,
    physical_row: int = -1,
) -> LogicalConversation | SemanticRejection:
    """Render one complete training conversation with the checkpoint's official template."""
    _strict_integer(physical_row, "physical_row", minimum=-1)
    _validate_eog_contract(tokenizer)
    messages, tool_sample = _messages_for_row(row, physical_row=physical_row)
    if tool_sample:
        return SemanticRejection(
            category="tool_sample",
            physical_row=physical_row,
            token_count=None,
        )

    assistant_prefix = _official_assistant_prefix(tokenizer)
    full_ids = _template_ids(tokenizer, messages, add_generation_prompt=False)
    assistant_turns = sum(message["role"] == "assistant" for message in messages)
    if _subsequence_count(full_ids, assistant_prefix) < assistant_turns:
        raise RuntimeError(
            f"structured row {physical_row} visible assistant answer lacks the official assistant prefix"
        )
    if full_ids[-1] != EOG_TOKEN_ID:
        raise RuntimeError(
            f"structured row {physical_row} does not end at official EOG {EOG_TOKEN_ID}"
        )
    if len(full_ids) > MAX_CONTEXT:
        return SemanticRejection(
            category="over_max_context",
            physical_row=physical_row,
            token_count=len(full_ids),
        )
    mask = (True,) * len(full_ids)
    return LogicalConversation(
        input_ids=full_ids,
        valid_mask=mask,
        eligible_mask=mask,
        assistant_prefix_ids=assistant_prefix,
        physical_row=physical_row,
    )


def pack_short(
    conversations: Sequence[LogicalConversation],
    *,
    dummy_id: int,
    epoch_index: int = 0,
    last_row: int | None = None,
) -> PhysicalBatch:
    """Greedily packed real conversations plus one isolated positive dummy tail."""
    if not conversations:
        raise ValueError("cannot pack an empty short conversation list")
    _strict_integer(dummy_id, "dummy_id", minimum=0)
    if dummy_id >= VOCAB_SIZE:
        raise ValueError(f"dummy_id exceeds Ling vocabulary: {dummy_id}")
    _strict_integer(epoch_index, "epoch_index", minimum=0)
    for conversation in conversations:
        if not isinstance(conversation, LogicalConversation):
            raise TypeError("short pack inputs must be LogicalConversation values")
        if conversation.token_count > SHORT_TOKENS:
            raise ValueError(
                f"short conversation has {conversation.token_count} tokens and exceeds 8192"
            )
    total_real = sum(conversation.token_count for conversation in conversations)
    if total_real > SHORT_TOKENS:
        raise ValueError(f"short physical token count {total_real} exceeds 8192")

    input_ids: list[int] = []
    positions: list[int] = []
    valid: list[bool] = []
    eligible: list[bool] = []
    boundaries = [0]
    spans: list[ConversationSpan] = []
    for conversation in conversations:
        start = len(input_ids)
        input_ids.extend(conversation.input_ids)
        positions.extend(range(conversation.token_count))
        valid.extend(conversation.valid_mask)
        eligible.extend(conversation.eligible_mask)
        stop = len(input_ids)
        boundaries.append(stop)
        spans.append(
            ConversationSpan(
                physical_row=conversation.physical_row,
                start=start,
                stop=stop,
            )
        )
    padding = SHORT_TOKENS - total_real
    if padding:
        input_ids.extend([dummy_id] * padding)
        positions.extend(range(padding))
        valid.extend([False] * padding)
        eligible.extend([False] * padding)
        boundaries.append(SHORT_TOKENS)
    if last_row is None:
        last_row = max(conversation.physical_row for conversation in conversations)
    _strict_integer(last_row, "last_row", minimum=-1)
    if any(span.physical_row > last_row for span in spans):
        raise ValueError("last_row cannot precede a packed conversation")
    max_seqlen = max(right - left for left, right in zip(boundaries, boundaries[1:]))
    return PhysicalBatch(
        input_ids=torch.tensor(input_ids, dtype=torch.int64),
        positions=torch.tensor(positions, dtype=torch.int64),
        cu_seqlens=torch.tensor(boundaries, dtype=torch.int32),
        valid_mask=torch.tensor(valid, dtype=torch.bool),
        eligible_mask=torch.tensor(eligible, dtype=torch.bool),
        spans=tuple(spans),
        epoch_index=epoch_index,
        last_row=last_row,
        max_seqlen=max_seqlen,
    )


def _jsonable(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(child) for child in value]
    return value


def _canonical_bytes(payload: Mapping[str, object]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _manifest_body(rows: Sequence[DeferredLongRow], provenance: Provenance) -> dict[str, object]:
    payload = _jsonable(provenance.payload)
    if not isinstance(payload, dict):
        raise RuntimeError("deferred manifest provenance payload must be an object")
    return {
        "schema_version": DEFERRED_MANIFEST_SCHEMA_VERSION,
        "provenance": {"payload": payload, "digest": provenance.digest},
        "rows": [_jsonable(row) for row in rows],
    }


def _temporary_manifest_path(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def _deferred_journal_path(manifest_path: Path) -> Path:
    path = Path(manifest_path)
    return path.with_name(path.name + DEFERRED_JOURNAL_SUFFIX)


def _verify_deferred_ancestors(
    path: Path,
    artifact: str,
    *,
    allow_missing: bool,
) -> None:
    absolute = Path(os.path.abspath(os.fspath(path)))
    parent = absolute.parent
    current = Path(parent.anchor)
    components = parent.parts[1:]
    candidates = (
        current,
        *(
            current.joinpath(*components[:index])
            for index in range(1, len(components) + 1)
        ),
    )
    for candidate in candidates:
        try:
            metadata = os.lstat(candidate)
        except FileNotFoundError:
            if allow_missing:
                continue
            raise FileNotFoundError(
                f"deferred {artifact} ancestor is missing: {candidate}"
            ) from None
        except OSError as error:
            raise RuntimeError(
                f"failed to inspect deferred {artifact} ancestor {candidate}: {error}"
            ) from error
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise RuntimeError(
                f"unsafe deferred {artifact} ancestor: {candidate}"
            )


def _lstat_deferred_path(path: Path, artifact: str) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise RuntimeError(
            f"failed to inspect deferred {artifact} {path}: {error}"
        ) from error


def _deferred_rows_equal(
    left: Sequence[DeferredLongRow],
    right: Sequence[DeferredLongRow],
) -> bool:
    return len(left) == len(right) and all(
        left[index] == right[index] for index in range(len(left))
    )


@dataclasses.dataclass(frozen=True)
class _DeferredJournalState:
    rows: list[DeferredLongRow]
    row_count: int
    final_digest: str
    size_bytes: int
    device: int
    inode: int

    def __post_init__(self) -> None:
        count = _strict_integer(
            self.row_count,
            "deferred journal row count",
            minimum=1,
        )
        if self.rows and len(self.rows) != count:
            raise ValueError("collected deferred journal row count mismatch")
        previous_row = -1
        for row in self.rows:
            if not isinstance(row, DeferredLongRow):
                raise TypeError("deferred journal rows must be DeferredLongRow values")
            if row.physical_row <= previous_row:
                raise ValueError("deferred journal physical rows must be strictly increasing")
            previous_row = row.physical_row
        _validate_digest(self.final_digest, "deferred journal final digest")
        _strict_integer(self.size_bytes, "deferred journal size", minimum=1)
        _strict_integer(self.device, "deferred journal device", minimum=0)
        _strict_integer(self.inode, "deferred journal inode", minimum=1)


def _journal_header_body(provenance: Provenance) -> dict[str, object]:
    if not isinstance(provenance, Provenance):
        raise TypeError("deferred journal provenance must be Provenance")
    payload = _jsonable(provenance.payload)
    if not isinstance(payload, dict):
        raise RuntimeError("deferred journal provenance payload must be an object")
    return {
        "schema_version": DEFERRED_JOURNAL_SCHEMA_VERSION,
        "provenance": {"payload": payload, "digest": provenance.digest},
    }


def _journal_row_body(
    *,
    sequence_number: int,
    previous_digest: str,
    row: DeferredLongRow,
) -> dict[str, object]:
    sequence = _strict_integer(
        sequence_number,
        "deferred journal sequence_number",
        minimum=0,
    )
    previous = _validate_digest(previous_digest, "deferred journal previous digest")
    if not isinstance(row, DeferredLongRow):
        raise TypeError("deferred journal row must be DeferredLongRow")
    return {
        "schema_version": DEFERRED_JOURNAL_SCHEMA_VERSION,
        "sequence_number": sequence,
        "previous_digest": previous,
        "row": _jsonable(row),
    }


def _scan_deferred_journal(
    path: Path,
    provenance: Provenance,
    *,
    expected_rows: Sequence[DeferredLongRow] | None = None,
    collect_rows: bool,
) -> _DeferredJournalState | None:
    path = Path(path)
    if not isinstance(provenance, Provenance):
        raise TypeError("expected deferred journal provenance must be Provenance")
    _verify_deferred_ancestors(path, "journal", allow_missing=True)
    metadata = _lstat_deferred_path(path, "journal")
    if metadata is None:
        return None
    if (
        stat.S_ISLNK(metadata.st_mode)
        or not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
    ):
        raise RuntimeError(f"deferred journal is unsafe: {path}")
    if not hasattr(os, "O_NOFOLLOW"):
        raise RuntimeError("deferred journal verification requires O_NOFOLLOW support")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
        try:
            opened = os.fstat(descriptor)
            if (
                not stat.S_ISREG(opened.st_mode)
                or opened.st_dev != metadata.st_dev
                or opened.st_ino != metadata.st_ino
            ):
                raise RuntimeError(
                    f"deferred journal identity changed during verification: {path}"
                )
            with os.fdopen(descriptor, "rb", closefd=False) as handle:
                header_encoded = handle.readline()
                if not header_encoded:
                    raise RuntimeError(f"deferred journal is empty/truncated: {path}")
                if not header_encoded.endswith(b"\n"):
                    raise RuntimeError(
                        f"deferred journal has a truncated header record: {path}"
                    )
                try:
                    header = json.loads(header_encoded)
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise RuntimeError("deferred journal header is malformed") from error
                header_keys = {"schema_version", "provenance", "digest"}
                if not isinstance(header, dict) or set(header) != header_keys:
                    raise RuntimeError("deferred journal header schema is invalid")
                if (
                    type(header["schema_version"]) is not int
                    or header["schema_version"] != DEFERRED_JOURNAL_SCHEMA_VERSION
                ):
                    raise RuntimeError("deferred journal schema version is unsupported")
                provenance_payload = header["provenance"]
                if not isinstance(provenance_payload, dict) or set(
                    provenance_payload
                ) != {"payload", "digest"}:
                    raise RuntimeError("deferred journal provenance schema is invalid")
                try:
                    actual_provenance = Provenance(
                        payload=provenance_payload["payload"],
                        digest=provenance_payload["digest"],
                    )
                except (TypeError, ValueError, RuntimeError) as error:
                    raise RuntimeError("deferred journal provenance is invalid") from error
                if (
                    actual_provenance.digest != provenance.digest
                    or _jsonable(actual_provenance.payload)
                    != _jsonable(provenance.payload)
                ):
                    raise RuntimeError("deferred journal provenance mismatch")
                header_body = {
                    key: header[key] for key in header_keys if key != "digest"
                }
                header_digest = _validate_digest(
                    header["digest"],
                    "deferred journal header digest",
                )
                expected_header_digest = hashlib.sha256(
                    _canonical_bytes(header_body)
                ).hexdigest()
                if header_digest != expected_header_digest:
                    raise RuntimeError(
                        "deferred journal header content digest mismatch"
                    )

                rows: list[DeferredLongRow] = []
                previous_digest = header_digest
                previous_physical_row = -1
                size_bytes = len(header_encoded)
                row_keys = {field.name for field in dataclasses.fields(DeferredLongRow)}
                record_keys = {
                    "schema_version",
                    "sequence_number",
                    "previous_digest",
                    "row",
                    "digest",
                }
                row_count = 0
                for expected_sequence, encoded in enumerate(handle):
                    size_bytes += len(encoded)
                    if encoded == b"\n":
                        raise RuntimeError(
                            "deferred journal contains an empty record at sequence "
                            f"{expected_sequence}"
                        )
                    if not encoded.endswith(b"\n"):
                        raise RuntimeError(
                            "deferred journal has a truncated final record at sequence "
                            f"{expected_sequence}"
                        )
                    try:
                        payload = json.loads(encoded)
                    except (UnicodeDecodeError, json.JSONDecodeError) as error:
                        raise RuntimeError(
                            f"deferred journal record {expected_sequence} is malformed"
                        ) from error
                    if not isinstance(payload, dict) or set(payload) != record_keys:
                        raise RuntimeError(
                            f"deferred journal record {expected_sequence} schema is invalid"
                        )
                    if (
                        type(payload["schema_version"]) is not int
                        or payload["schema_version"]
                        != DEFERRED_JOURNAL_SCHEMA_VERSION
                    ):
                        raise RuntimeError(
                            "deferred journal schema version is unsupported"
                        )
                    if (
                        type(payload["sequence_number"]) is not int
                        or payload["sequence_number"] != expected_sequence
                    ):
                        raise RuntimeError(
                            "deferred journal sequence is not a continuous prefix: "
                            f"expected {expected_sequence}, "
                            f"got {payload['sequence_number']!r}"
                        )
                    if payload["previous_digest"] != previous_digest:
                        raise RuntimeError(
                            "deferred journal digest chain mismatch at sequence "
                            f"{expected_sequence}"
                        )
                    row_payload = payload["row"]
                    if not isinstance(row_payload, dict) or set(row_payload) != row_keys:
                        raise RuntimeError(
                            "deferred journal row schema is invalid at sequence "
                            f"{expected_sequence}"
                        )
                    try:
                        row = DeferredLongRow(**row_payload)
                    except (TypeError, ValueError) as error:
                        raise RuntimeError(
                            "deferred journal row is invalid at sequence "
                            f"{expected_sequence}"
                        ) from error
                    if row.physical_row <= previous_physical_row:
                        raise RuntimeError(
                            "deferred journal physical rows are duplicate or out of order at "
                            f"sequence {expected_sequence}"
                        )
                    body = {
                        key: payload[key] for key in record_keys if key != "digest"
                    }
                    digest = _validate_digest(
                        payload["digest"],
                        f"deferred journal record {expected_sequence} digest",
                    )
                    expected_digest = hashlib.sha256(
                        _canonical_bytes(body)
                    ).hexdigest()
                    if digest != expected_digest:
                        raise RuntimeError(
                            "deferred journal record "
                            f"{expected_sequence} content digest mismatch"
                        )
                    if expected_rows is not None:
                        if (
                            expected_sequence >= len(expected_rows)
                            or row != expected_rows[expected_sequence]
                        ):
                            raise RuntimeError(
                                "deferred journal rows changed before compact cleanup"
                            )
                    if collect_rows:
                        rows.append(row)
                    row_count += 1
                    previous_physical_row = row.physical_row
                    previous_digest = digest
                if row_count == 0:
                    raise RuntimeError(
                        f"deferred journal contains no row records: {path}"
                    )
                if expected_rows is not None and row_count != len(expected_rows):
                    raise RuntimeError(
                        "deferred journal rows changed before compact cleanup"
                    )
                finished = os.fstat(descriptor)
                if (
                    finished.st_dev != opened.st_dev
                    or finished.st_ino != opened.st_ino
                    or finished.st_size != size_bytes
                ):
                    raise RuntimeError(
                        f"deferred journal changed during verification: {path}"
                    )
        finally:
            os.close(descriptor)
    except OSError as error:
        raise RuntimeError(f"failed reading deferred journal {path}: {error}") from error
    return _DeferredJournalState(
        rows=rows,
        row_count=row_count,
        final_digest=previous_digest,
        size_bytes=size_bytes,
        device=opened.st_dev,
        inode=opened.st_ino,
    )


def _load_deferred_journal(
    path: Path,
    provenance: Provenance,
) -> _DeferredJournalState | None:
    return _scan_deferred_journal(
        path,
        provenance,
        collect_rows=True,
    )


def _fsync_deferred_directory(path: Path) -> None:
    if not hasattr(os, "O_NOFOLLOW"):
        raise RuntimeError("deferred directory fsync requires O_NOFOLLOW support")
    _verify_deferred_ancestors(path, "directory", allow_missing=False)
    try:
        expected = os.lstat(path)
        if stat.S_ISLNK(expected.st_mode) or not stat.S_ISDIR(expected.st_mode):
            raise RuntimeError(f"deferred directory is unsafe: {path}")
        directory_fd = os.open(
            path,
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | os.O_NOFOLLOW,
        )
        try:
            opened = os.fstat(directory_fd)
            if (
                not stat.S_ISDIR(opened.st_mode)
                or opened.st_dev != expected.st_dev
                or opened.st_ino != expected.st_ino
            ):
                raise RuntimeError(
                    f"deferred directory identity changed during fsync: {path}"
                )
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError as error:
        raise RuntimeError(f"failed to fsync deferred directory {path}: {error}") from error


def _append_deferred_journal(
    path: Path,
    row: DeferredLongRow,
    provenance: Provenance,
    *,
    sequence_number: int,
    previous_digest: str,
    expected_size: int,
) -> tuple[str, int]:
    path = Path(path)
    size = _strict_integer(expected_size, "deferred journal expected size", minimum=0)
    supplied_previous = _validate_digest(
        previous_digest,
        "deferred journal previous digest",
    )
    header_encoded = b""
    chained_previous = supplied_previous
    if size == 0:
        if sequence_number != 0 or supplied_previous != "0" * 64:
            raise RuntimeError(
                "new deferred journal must start at sequence zero with the zero digest"
            )
        header_body = _journal_header_body(provenance)
        header_digest = hashlib.sha256(_canonical_bytes(header_body)).hexdigest()
        header_encoded = _canonical_bytes(
            {**header_body, "digest": header_digest}
        ) + b"\n"
        chained_previous = header_digest
    body = _journal_row_body(
        sequence_number=sequence_number,
        previous_digest=chained_previous,
        row=row,
    )
    digest = hashlib.sha256(_canonical_bytes(body)).hexdigest()
    encoded = (
        header_encoded
        + _canonical_bytes({**body, "digest": digest})
        + b"\n"
    )
    _verify_deferred_ancestors(path, "journal", allow_missing=True)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise RuntimeError(
            f"failed to create deferred journal directory {path.parent}: {error}"
        ) from error
    _verify_deferred_ancestors(path, "journal", allow_missing=False)
    try:
        parent_stat = os.lstat(path.parent)
    except OSError as error:
        raise RuntimeError(
            f"failed to inspect deferred journal directory {path.parent}: {error}"
        ) from error
    if stat.S_ISLNK(parent_stat.st_mode) or not stat.S_ISDIR(parent_stat.st_mode):
        raise RuntimeError(f"deferred journal directory is unsafe: {path.parent}")
    if not hasattr(os, "O_NOFOLLOW"):
        raise RuntimeError("deferred journal append requires O_NOFOLLOW support")
    flags = (
        os.O_WRONLY
        | os.O_APPEND
        | os.O_CREAT
        | getattr(os, "O_CLOEXEC", 0)
        | os.O_NOFOLLOW
    )
    try:
        descriptor = os.open(path, flags, 0o600)
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                raise RuntimeError(f"deferred journal file is unsafe: {path}")
            if metadata.st_size != size:
                raise RuntimeError(
                    "deferred journal size changed concurrently: "
                    f"expected {size}, got {metadata.st_size}"
                )
            written = 0
            while written < len(encoded):
                count = os.write(descriptor, encoded[written:])
                if count <= 0:
                    raise RuntimeError("deferred journal append made no forward progress")
                written += count
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        if size == 0:
            _fsync_deferred_directory(path.parent)
    except OSError as error:
        raise RuntimeError(f"failed appending deferred journal {path}: {error}") from error
    return digest, size + len(encoded)


def _remove_deferred_journal(
    path: Path,
    *,
    expected_rows: Sequence[DeferredLongRow],
    expected_digest: str,
    expected_size: int,
    provenance: Provenance,
) -> None:
    path = Path(path)
    verified = _scan_deferred_journal(
        path,
        provenance,
        expected_rows=expected_rows,
        collect_rows=False,
    )
    if verified is None:
        raise FileNotFoundError(
            f"deferred journal disappeared before compact cleanup: {path}"
        )
    if (
        verified.row_count != len(expected_rows)
        or verified.final_digest != expected_digest
        or verified.size_bytes != expected_size
    ):
        raise RuntimeError(
            "deferred journal identity/content changed before compact cleanup"
        )
    _verify_deferred_ancestors(path, "journal", allow_missing=False)
    try:
        metadata = os.lstat(path)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"deferred journal disappeared before compact cleanup: {path}"
        ) from error
    except OSError as error:
        raise RuntimeError(f"failed to inspect deferred journal {path}: {error}") from error
    if (
        stat.S_ISLNK(metadata.st_mode)
        or not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or metadata.st_dev != verified.device
        or metadata.st_ino != verified.inode
        or metadata.st_size != verified.size_bytes
    ):
        raise RuntimeError(f"refusing to remove unsafe deferred journal: {path}")
    try:
        path.unlink()
        _fsync_deferred_directory(path.parent)
    except OSError as error:
        raise RuntimeError(f"failed removing compacted deferred journal {path}: {error}") from error


def write_deferred_manifest_atomic(
    path: Path,
    rows: Sequence[DeferredLongRow],
    provenance: Provenance,
) -> None:
    path = Path(path)
    if not isinstance(provenance, Provenance):
        raise TypeError("deferred manifest provenance must be Provenance")
    records = tuple(rows)
    provisional = DeferredManifest(
        provenance=provenance,
        rows=records,
        digest="0" * 64,
    )
    del provisional
    temporary = _temporary_manifest_path(path)
    _verify_deferred_ancestors(path, "manifest", allow_missing=True)
    temporary_metadata = _lstat_deferred_path(temporary, "manifest temporary")
    if temporary_metadata is not None:
        raise FileExistsError(f"stale deferred-manifest temporary path exists: {temporary}")
    target_metadata = _lstat_deferred_path(path, "manifest")
    if target_metadata is not None and (
        stat.S_ISLNK(target_metadata.st_mode)
        or not stat.S_ISREG(target_metadata.st_mode)
        or target_metadata.st_nlink != 1
    ):
        raise RuntimeError(f"deferred manifest target is unsafe: {path}")
    if target_metadata is not None:
        existing = verify_deferred_manifest(path, provenance)
        if len(records) < len(existing.rows) or records[: len(existing.rows)] != existing.rows:
            raise RuntimeError("deferred manifest update violates the immutable continuous prefix")
        if records == existing.rows:
            return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise RuntimeError(f"failed to create deferred manifest directory {path.parent}: {error}") from error
    _verify_deferred_ancestors(path, "manifest", allow_missing=False)

    body = _manifest_body(records, provenance)
    digest = hashlib.sha256(_canonical_bytes(body)).hexdigest()
    encoded = _canonical_bytes({**body, "digest": digest}) + b"\n"
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_deferred_directory(path.parent)
    except OSError as error:
        raise RuntimeError(f"failed to publish deferred manifest {path}: {error}") from error


def _verify_deferred_manifest_file(
    path: Path,
    provenance: Provenance,
) -> DeferredManifest:
    path = Path(path)
    if not isinstance(provenance, Provenance):
        raise TypeError("expected deferred manifest provenance must be Provenance")
    _verify_deferred_ancestors(path, "manifest", allow_missing=True)
    metadata = _lstat_deferred_path(path, "manifest")
    if metadata is None or (
        stat.S_ISLNK(metadata.st_mode)
        or not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
    ):
        raise FileNotFoundError(f"deferred manifest is missing or unsafe: {path}")
    try:
        raw = path.read_bytes()
        payload = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"failed to parse deferred manifest {path}: {error}") from error
    expected_keys = {"schema_version", "provenance", "rows", "digest"}
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise RuntimeError("deferred manifest top-level schema is invalid")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != DEFERRED_MANIFEST_SCHEMA_VERSION:
        raise RuntimeError("deferred manifest schema version is unsupported")
    provenance_payload = payload["provenance"]
    if not isinstance(provenance_payload, dict) or set(provenance_payload) != {"payload", "digest"}:
        raise RuntimeError("deferred manifest provenance schema is invalid")
    try:
        actual_provenance = Provenance(
            payload=provenance_payload["payload"],
            digest=provenance_payload["digest"],
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"deferred manifest provenance is invalid: {error}") from error
    if actual_provenance.digest != provenance.digest or _jsonable(actual_provenance.payload) != _jsonable(
        provenance.payload
    ):
        raise RuntimeError("deferred manifest provenance mismatch")
    rows_payload = payload["rows"]
    row_keys = {field.name for field in dataclasses.fields(DeferredLongRow)}
    if not isinstance(rows_payload, list) or any(
        not isinstance(record, dict) or set(record) != row_keys for record in rows_payload
    ):
        raise RuntimeError("deferred manifest row schema is invalid")
    try:
        rows = tuple(DeferredLongRow(**record) for record in rows_payload)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"deferred manifest row is invalid: {error}") from error
    body = _manifest_body(rows, actual_provenance)
    expected_digest = hashlib.sha256(_canonical_bytes(body)).hexdigest()
    digest = _validate_digest(payload["digest"], "deferred manifest digest")
    if digest != expected_digest:
        raise RuntimeError(
            f"deferred manifest content digest mismatch: expected {expected_digest}, got {digest}"
        )
    return DeferredManifest(
        provenance=actual_provenance,
        rows=rows,
        digest=digest,
    )


def verify_deferred_manifest(path: Path, provenance: Provenance) -> DeferredManifest:
    path = Path(path)
    _verify_deferred_ancestors(path, "manifest", allow_missing=True)
    temporary = _temporary_manifest_path(path)
    if _lstat_deferred_path(temporary, "manifest temporary") is not None:
        raise FileExistsError(
            f"stale deferred-manifest temporary path exists: {temporary}"
        )
    return _verify_deferred_manifest_file(path, provenance)


def sample_offsets(file_size: int, count: int) -> tuple[int, ...]:
    size = _strict_integer(file_size, "file_size", minimum=1)
    samples = _strict_integer(count, "sample count", minimum=1)
    offsets = tuple((size * (2 * index + 1)) // (2 * samples) for index in range(samples))
    if len(set(offsets)) != samples:
        raise ValueError(
            f"sample count {samples} produces duplicate byte offsets for file_size {size}"
        )
    return offsets


def _sha256_file(path: Path, label: str) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise RuntimeError(f"failed to hash {label} {path}: {error}") from error
    return digest.hexdigest()


def _tokenizer_hashes(tokenizer: Any) -> Mapping[str, str]:
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if not isinstance(name_or_path, str) or not name_or_path:
        raise RuntimeError("tokenizer does not expose a local name_or_path for provenance")
    root = Path(name_or_path)
    if not root.is_absolute() or root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"tokenizer provenance root is missing or unsafe: {root}")
    hashes: dict[str, str] = {}
    for filename in _TOKENIZER_FILES:
        path = root / filename
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"required tokenizer provenance file is missing or unsafe: {path}")
        hashes[filename] = _sha256_file(path, "tokenizer provenance file")
    return MappingProxyType(hashes)


def _read_complete_sample_line(handle: Any, *, offset: int, file_size: int) -> bytes:
    if offset < 0 or offset >= file_size:
        raise ValueError(f"sample offset is outside file: {offset}")
    if offset == 0:
        handle.seek(0)
    else:
        handle.seek(offset - 1)
        previous = handle.read(1)
        if previous != b"\n":
            handle.readline()
    line = handle.readline()
    if not line:
        raise RuntimeError(f"byte-stratified offset {offset} has no next complete JSONL row")
    if not line.endswith(b"\n"):
        raise RuntimeError(f"sampled JSONL row after offset {offset} lacks a newline terminator")
    return line


def _token_quantiles(token_counts: Sequence[int]) -> Mapping[str, int]:
    if not token_counts:
        return MappingProxyType({"p0": 0, "p25": 0, "p50": 0, "p75": 0, "p100": 0})
    ordered = sorted(token_counts)
    last = len(ordered) - 1
    return MappingProxyType(
        {
            "p0": ordered[0],
            "p25": ordered[(last * 1) // 4],
            "p50": ordered[(last * 2) // 4],
            "p75": ordered[(last * 3) // 4],
            "p100": ordered[-1],
        }
    )


def estimate_epoch_tokens(
    path: Path,
    tokenizer: Any,
    sample_count: int = 4_096,
) -> CorpusEstimate:
    """Estimate Phase-1 short eligible tokens without a full corpus pre-count."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"structured corpus is missing or unsafe: {path}")
    before = path.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_size <= 0:
        raise RuntimeError(f"structured corpus is not a nonempty regular file: {path}")
    offsets = sample_offsets(before.st_size, sample_count)
    tokenizer_hashes = _tokenizer_hashes(tokenizer)
    accepted_short = 0
    deferred = 0
    semantic_counts: dict[str, int] = {}
    token_counts: list[int] = []
    eligible_per_byte: list[float] = []
    try:
        with path.open("rb") as handle:
            for offset in offsets:
                line = _read_complete_sample_line(handle, offset=offset, file_size=before.st_size)
                try:
                    decoded = line.decode("utf-8")
                    row = json.loads(decoded)
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise RuntimeError(
                        f"invalid sampled JSON after byte offset {offset}: {error}"
                    ) from error
                result = render_training_row(tokenizer, row)
                if isinstance(result, SemanticRejection):
                    semantic_counts[result.category] = semantic_counts.get(result.category, 0) + 1
                    if result.token_count is not None:
                        token_counts.append(result.token_count)
                    eligible_per_byte.append(0.0)
                elif result.token_count <= SHORT_TOKENS:
                    accepted_short += 1
                    token_counts.append(result.token_count)
                    eligible_per_byte.append(result.eligible_count / len(line))
                elif result.token_count <= MAX_CONTEXT:
                    deferred += 1
                    token_counts.append(result.token_count)
                    eligible_per_byte.append(0.0)
                else:
                    raise RuntimeError(
                        f"unknown rendered sample category at byte offset {offset}: {result.token_count}"
                    )
    except OSError as error:
        raise RuntimeError(f"failed to sample structured corpus {path}: {error}") from error
    after = path.stat()
    if after.st_size != before.st_size or after.st_mtime_ns != before.st_mtime_ns:
        raise RuntimeError("structured corpus changed during byte-stratified estimation")
    estimated = round(before.st_size * (sum(eligible_per_byte) / len(eligible_per_byte)))
    return CorpusEstimate(
        file_size=before.st_size,
        mtime_ns=before.st_mtime_ns,
        offsets=offsets,
        sampled_rows=len(offsets),
        accepted_short_rows=accepted_short,
        deferred_rows=deferred,
        semantic_rejections=MappingProxyType(dict(sorted(semantic_counts.items()))),
        token_quantiles=_token_quantiles(token_counts),
        estimated_epoch_eligible_tokens=estimated,
        tokenizer_hashes=tokenizer_hashes,
    )


def _token_digest(token_ids: Sequence[int]) -> str:
    digest = hashlib.sha256()
    packer = struct.Struct("<q")
    for token_id in token_ids:
        digest.update(packer.pack(token_id))
    return digest.hexdigest()


def _deferred_row(conversation: LogicalConversation) -> DeferredLongRow:
    if conversation.physical_row < 0:
        raise ValueError("deferred conversation requires a nonnegative physical_row")
    return DeferredLongRow(
        physical_row=conversation.physical_row,
        token_count=conversation.token_count,
        eligible_count=conversation.eligible_count,
        token_digest=_token_digest(conversation.input_ids),
        mask_digest=hashlib.sha256(bytes(conversation.eligible_mask)).hexdigest(),
    )


def _reconcile_epoch0_deferred_compaction(
    manifest_path: Path,
    journal_path: Path,
    journal_state: _DeferredJournalState | None,
    provenance: Provenance,
) -> _DeferredJournalState | None:
    if journal_state is None:
        return None
    _verify_deferred_ancestors(manifest_path, "manifest", allow_missing=True)
    if _lstat_deferred_path(manifest_path, "manifest") is None:
        return journal_state

    manifest = _verify_deferred_manifest_file(manifest_path, provenance)
    temporary = _temporary_manifest_path(manifest_path)
    if _lstat_deferred_path(temporary, "manifest temporary") is not None:
        if manifest.rows:
            raise RuntimeError(
                "compact temporary cannot coexist with a compact nonempty manifest"
            )
        try:
            staged = _verify_deferred_manifest_file(temporary, provenance)
        except (FileNotFoundError, RuntimeError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"compact temporary is invalid and cannot be reconciled: {temporary}"
            ) from error
        if not _deferred_rows_equal(staged.rows, journal_state.rows):
            raise RuntimeError("compact temporary does not match deferred journal")
        try:
            os.replace(temporary, manifest_path)
            _fsync_deferred_directory(manifest_path.parent)
        except OSError as error:
            raise RuntimeError(
                f"failed completing deferred manifest compact replace: {error}"
            ) from error
        _remove_deferred_journal(
            journal_path,
            expected_rows=journal_state.rows,
            expected_digest=journal_state.final_digest,
            expected_size=journal_state.size_bytes,
            provenance=provenance,
        )
        return None

    if manifest.rows:
        if not _deferred_rows_equal(manifest.rows, journal_state.rows):
            raise RuntimeError("compact manifest does not match deferred journal")
        _remove_deferred_journal(
            journal_path,
            expected_rows=journal_state.rows,
            expected_digest=journal_state.final_digest,
            expected_size=journal_state.size_bytes,
            provenance=provenance,
        )
        return None
    return journal_state


def _validate_phase1_cursor(cursor: TrainingCursor) -> None:
    if not isinstance(cursor, TrainingCursor):
        raise TypeError("phase1 cursor must be a TrainingCursor")
    if cursor.phase != "phase1":
        raise ValueError(f"phase1 cursor has wrong phase: {cursor.phase!r}")
    if cursor.epoch_index not in {0, 1, 2}:
        raise ValueError(f"phase1 cursor epoch_index is outside [0, 2]: {cursor.epoch_index}")
    _strict_integer(cursor.physical_row, "phase1 cursor physical_row", minimum=-1)
    if cursor.epoch_index == 2 and cursor.physical_row != -1:
        raise ValueError("complete phase1 cursor must use physical_row=-1")
    if cursor.target_shard_index != -1:
        raise ValueError("phase1 cursor target_shard_index must be -1")
    for name in ("global_eligible_tokens", "phase_eligible_tokens", "optimizer_steps"):
        _strict_integer(getattr(cursor, name), f"phase1 cursor {name}", minimum=0)


def _load_manifest_for_epoch(
    path: Path,
    provenance: Provenance,
    cursor: TrainingCursor,
) -> DeferredManifest:
    _verify_deferred_ancestors(path, "manifest", allow_missing=True)
    if _lstat_deferred_path(path, "manifest") is not None:
        return verify_deferred_manifest(path, provenance)
    journal_path = _deferred_journal_path(path)
    try:
        journal_metadata = os.lstat(journal_path)
    except FileNotFoundError:
        journal_metadata = None
    except OSError as error:
        raise RuntimeError(
            f"failed to inspect orphan deferred journal {journal_path}: {error}"
        ) from error
    if journal_metadata is not None:
        raise FileExistsError(
            f"orphan deferred journal exists without its manifest: {journal_path}"
        )
    if cursor.epoch_index == 0 and cursor.physical_row == -1:
        write_deferred_manifest_atomic(path, (), provenance)
        return verify_deferred_manifest(path, provenance)
    raise FileNotFoundError(
        f"deferred manifest is required for phase1 cursor {cursor.epoch_index}:{cursor.physical_row}: {path}"
    )


def reconcile_phase1_deferred_artifacts(
    manifest_path: Path,
    provenance: Provenance,
    cursor: TrainingCursor,
    *,
    allow_initialize: bool = False,
) -> DeferredManifest:
    """Reconcile only Phase-1 deferred artifacts, without opening corpus/model state."""

    _validate_phase1_cursor(cursor)
    path = Path(manifest_path)
    journal_path = _deferred_journal_path(path)
    journal_state = _load_deferred_journal(journal_path, provenance)
    journal_state = _reconcile_epoch0_deferred_compaction(
        path,
        journal_path,
        journal_state,
        provenance,
    )
    if cursor.epoch_index in {1, 2} and journal_state is not None:
        raise RuntimeError(
            f"epoch {cursor.epoch_index} refuses residual deferred journal: {journal_path}"
        )
    if _lstat_deferred_path(path, "manifest") is None:
        if journal_state is not None:
            raise FileExistsError(
                f"orphan deferred journal exists without its manifest: {journal_path}"
            )
        if (
            allow_initialize
            and cursor.epoch_index == 0
            and cursor.physical_row == -1
        ):
            write_deferred_manifest_atomic(path, (), provenance)
        else:
            raise FileNotFoundError(
                "deferred manifest is required for Phase 1 artifact reconciliation: "
                f"{path}"
            )
    manifest = verify_deferred_manifest(path, provenance)
    if journal_state is not None and manifest.rows:
        raise RuntimeError(
            "residual deferred journal cannot coexist with a compact nonempty manifest"
        )
    return manifest


def iter_phase1_batches(
    path: Path,
    tokenizer: Any,
    cursor: TrainingCursor,
    *,
    deferred_manifest_path: Path,
    provenance: Provenance,
    dummy_id: int,
) -> Iterator[PhysicalBatch]:
    """Replay exactly one Phase-1 epoch from the next physical JSONL row."""
    _validate_phase1_cursor(cursor)
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"structured corpus is missing or unsafe: {path}")
    manifest_path = Path(deferred_manifest_path)
    journal_path = _deferred_journal_path(manifest_path)
    manifest = reconcile_phase1_deferred_artifacts(
        manifest_path,
        provenance,
        cursor,
        allow_initialize=True,
    )
    journal_state = _load_deferred_journal(journal_path, provenance)
    if cursor.epoch_index == 2:
        return
    _strict_integer(dummy_id, "dummy_id", minimum=0)
    manifest_rows = (
        journal_state.rows if journal_state is not None else list(manifest.rows)
    )
    journal_previous_digest = (
        journal_state.final_digest if journal_state is not None else "0" * 64
    )
    journal_size = journal_state.size_bytes if journal_state is not None else 0
    journal_append_allowed = not manifest.rows
    manifest_index = sum(row.physical_row <= cursor.physical_row for row in manifest_rows)
    pending: list[LogicalConversation] = []
    pending_tokens = 0
    last_source_row = -1

    try:
        with path.open("r", encoding="utf-8") as handle:
            for physical_row, line in enumerate(handle):
                last_source_row = physical_row
                if physical_row <= cursor.physical_row:
                    continue
                if not line.endswith("\n"):
                    raise RuntimeError(
                        f"structured JSONL row {physical_row} lacks a newline terminator"
                    )
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise RuntimeError(
                        f"invalid structured JSON at {path}:{physical_row + 1}"
                    ) from error
                if (
                    manifest_index < len(manifest_rows)
                    and manifest_rows[manifest_index].physical_row < physical_row
                ):
                    raise RuntimeError(
                        f"expected deferred row {manifest_rows[manifest_index].physical_row} "
                        f"before physical row {physical_row}"
                    )
                rendered = render_training_row(tokenizer, row, physical_row=physical_row)
                if isinstance(rendered, LogicalConversation) and rendered.token_count > SHORT_TOKENS:
                    actual = _deferred_row(rendered)
                    if manifest_index < len(manifest_rows):
                        expected = manifest_rows[manifest_index]
                        if actual.physical_row != expected.physical_row:
                            raise RuntimeError(
                                "deferred row mismatch: "
                                f"expected physical row {expected.physical_row}, got {actual.physical_row}"
                            )
                        if actual != expected:
                            raise RuntimeError(
                                f"deferred row mismatch at physical row {physical_row}: "
                                f"expected {expected!r}, got {actual!r}"
                            )
                    elif cursor.epoch_index == 0:
                        if not journal_append_allowed:
                            raise RuntimeError(
                                "compact deferred manifest cannot be extended during epoch 0 resume"
                            )
                        journal_previous_digest, journal_size = (
                            _append_deferred_journal(
                                journal_path,
                                actual,
                                provenance,
                                sequence_number=len(manifest_rows),
                                previous_digest=journal_previous_digest,
                                expected_size=journal_size,
                            )
                        )
                        manifest_rows.append(actual)
                    else:
                        raise RuntimeError(
                            f"unexpected deferred row {physical_row} during epoch 1 verification"
                        )
                    manifest_index += 1
                    continue

                if (
                    manifest_index < len(manifest_rows)
                    and manifest_rows[manifest_index].physical_row == physical_row
                ):
                    raise RuntimeError(
                        f"expected deferred row {physical_row}, but rerendered category changed"
                    )
                if isinstance(rendered, SemanticRejection):
                    continue
                if rendered.token_count > SHORT_TOKENS:
                    raise RuntimeError(
                        f"unknown Phase-1 rendered category at physical row {physical_row}"
                    )
                if pending and pending_tokens + rendered.token_count > SHORT_TOKENS:
                    yield pack_short(
                        pending,
                        dummy_id=dummy_id,
                        epoch_index=cursor.epoch_index,
                        last_row=physical_row - 1,
                    )
                    pending = []
                    pending_tokens = 0
                pending.append(rendered)
                pending_tokens += rendered.token_count
                if pending_tokens == SHORT_TOKENS:
                    yield pack_short(
                        pending,
                        dummy_id=dummy_id,
                        epoch_index=cursor.epoch_index,
                        last_row=physical_row,
                    )
                    pending = []
                    pending_tokens = 0
    except OSError as error:
        raise RuntimeError(f"failed to replay structured corpus {path}: {error}") from error

    if last_source_row < 0:
        raise RuntimeError(f"structured corpus is empty: {path}")
    if cursor.physical_row > last_source_row:
        raise RuntimeError(
            f"phase1 resume cursor {cursor.physical_row} is outside the JSONL range "
            f"ending at {last_source_row}"
        )
    if manifest_index != len(manifest_rows):
        expected = manifest_rows[manifest_index]
        raise RuntimeError(
            f"expected deferred row {expected.physical_row} before corpus EOF"
        )
    if cursor.epoch_index == 0 and journal_size > 0:
        write_deferred_manifest_atomic(manifest_path, manifest_rows, provenance)
        compact = verify_deferred_manifest(manifest_path, provenance)
        if compact.rows != tuple(manifest_rows):
            raise RuntimeError("deferred manifest compact verification row drift")
        _remove_deferred_journal(
            journal_path,
            expected_rows=manifest_rows,
            expected_digest=journal_previous_digest,
            expected_size=journal_size,
            provenance=provenance,
        )
    if pending:
        yield pack_short(
            pending,
            dummy_id=dummy_id,
            epoch_index=cursor.epoch_index,
            last_row=last_source_row,
        )
