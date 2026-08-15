#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from ling_contract import CONFIG_PATH, load_config
from ling_data import (
    LogicalConversation,
    SemanticRejection,
    estimate_epoch_tokens,
    pack_short,
    render_training_row,
    sample_offsets,
)


EOG_ID = 156_895


class FakeLingTokenizer:
    """Behavioral fake for the official non-thinking chat-template boundary."""

    bos_token_id = 1

    def __init__(self, tokenizer_dir: Path, *, eog_id: int = EOG_ID) -> None:
        self.name_or_path = str(tokenizer_dir)
        self.eog_id = eog_id
        self.calls: list[tuple[tuple[tuple[str, str], ...], bool, bool, bool, bool]] = []

    def convert_tokens_to_ids(self, token: str) -> int:
        if token != "<|role_end|>":
            raise AssertionError(f"unexpected token lookup: {token!r}")
        return self.eog_id

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return "<|role_end|>" if token_id == self.eog_id else f"token-{token_id}"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
        return_dict: bool = False,
    ) -> list[int]:
        normalized = tuple((message["role"], message["content"]) for message in messages)
        self.calls.append(
            (
                normalized,
                tokenize,
                add_generation_prompt,
                enable_thinking,
                return_dict,
            )
        )
        if not tokenize or enable_thinking or return_dict:
            raise AssertionError("renderer must request token IDs, non-thinking, return_dict=False")

        # The real template injects this system turn when the row has no system turn.
        ids = [91, 92, self.eog_id]
        for role, content in normalized:
            role_id = {"system": 10, "user": 11, "assistant": 12}[role]
            ids.append(role_id)
            if role == "assistant":
                ids.extend([201, 202])  # official \n<think></think> prefix
            if role == "assistant" and content.startswith("@total:"):
                requested = int(content.split(":", 1)[1].split()[0])
                if requested <= len(ids):
                    raise AssertionError("requested fixture length cannot hold final EOG")
                ids.extend([77] * (requested - len(ids) - 1))
            else:
                ids.extend(300 + ord(character) for character in content)
            ids.append(self.eog_id)
        if add_generation_prompt:
            ids.extend([12, 201, 202])
        return ids


@pytest.fixture
def tokenizer_files(tmp_path: Path) -> Path:
    root = tmp_path / "tokenizer"
    root.mkdir()
    for index, filename in enumerate(
        (
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "special_tokens_map.json",
        )
    ):
        (root / filename).write_text(f"fixture-{index}\n", encoding="utf-8")
    return root


@pytest.fixture
def tokenizer(tokenizer_files: Path) -> FakeLingTokenizer:
    return FakeLingTokenizer(tokenizer_files)


def one_turn_row(*, assistant: str = "A") -> dict[str, object]:
    return {
        "conversations": [
            {"role": "user", "content": "Q", "reasoning_content": "private"},
            {"role": "assistant", "content": assistant, "reasoning_content": "secret"},
        ]
    }


def logical(length: int, *, physical_row: int) -> LogicalConversation:
    return LogicalConversation(
        input_ids=tuple(100 + index % 7 for index in range(length)),
        valid_mask=(True,) * length,
        eligible_mask=(True,) * length,
        assistant_prefix_ids=(12, 201, 202),
        physical_row=physical_row,
    )


def write_jsonl(path: Path, rows: list[object]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def pad_jsonl_row(row: dict[str, object], *, line_bytes: int = 1024) -> bytes:
    conversations = row["conversations"]
    assert isinstance(conversations, list)
    last = conversations[-1]
    assert isinstance(last, dict) and isinstance(last["content"], str)
    encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    padding = line_bytes - 1 - len(encoded)
    assert padding >= 0
    last["content"] += " " * padding
    result = json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
    assert len(result) == line_bytes
    return result


def test_training_and_generation_prefixes_match_official_tokenizer() -> None:
    config = load_config(CONFIG_PATH)
    tokenizer = AutoTokenizer.from_pretrained(
        config.tokenizer.path,
        local_files_only=True,
        trust_remote_code=True,
    )
    row = one_turn_row()

    train = render_training_row(tokenizer, row)
    assert isinstance(train, LogicalConversation)
    generation = tokenizer.apply_chat_template(
        row["conversations"][:-1],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )

    assert tuple(train.assistant_prefix_ids) == tuple(
        generation[-len(train.assistant_prefix_ids) :]
    )
    assert train.input_ids[-1] == EOG_ID
    decoded_prefix = tokenizer.decode(train.assistant_prefix_ids, skip_special_tokens=False)
    assert decoded_prefix == "<role>ASSISTANT</role>\n<think></think>"


def test_renderer_uses_only_official_nonthinking_template_and_strips_private_fields(
    tokenizer: FakeLingTokenizer,
) -> None:
    rendered = render_training_row(tokenizer, one_turn_row(), physical_row=7)
    second = render_training_row(tokenizer, one_turn_row(assistant="B"), physical_row=8)

    assert isinstance(rendered, LogicalConversation)
    assert isinstance(second, LogicalConversation)
    assert rendered.physical_row == 7
    assert rendered.input_ids[-1] == EOG_ID
    assert rendered.assistant_prefix_ids == (12, 201, 202)
    assert all(rendered.valid_mask)
    assert all(rendered.eligible_mask)
    # Two calls derive the tokenizer-global official prefix once; every row
    # thereafter requires exactly one full official-template tokenization.
    assert len(tokenizer.calls) == 4
    assert all(call[1:] == (True, call[2], False, False) for call in tokenizer.calls)
    assert all("private" not in content and "secret" not in content for call in tokenizer.calls for _, content in call[0])


def test_renderer_normalizes_minimind_initial_user_system_prompt(
    tokenizer: FakeLingTokenizer,
) -> None:
    row = {
        "conversations": [
            {"role": "user", "content": "You are a precise assistant."},
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]
    }

    rendered = render_training_row(tokenizer, row, physical_row=23)

    assert isinstance(rendered, LogicalConversation)
    assert rendered.physical_row == 23
    assert tokenizer.calls[-1][0] == (
        ("system", "You are a precise assistant."),
        ("user", "Question"),
        ("assistant", "Answer"),
    )


@pytest.mark.parametrize(
    ("row", "message"),
    (
        ([], "row must be an object"),
        ({}, "conversations"),
        ({"conversations": "bad"}, "conversations"),
        ({"conversations": []}, "nonempty"),
        ({"conversations": ["bad"]}, "message 0"),
        ({"conversations": [{"role": "user", "content": 1}]}, "content"),
        ({"conversations": [{"role": "alien", "content": "x"}]}, "invalid role"),
        (
            {
                "conversations": [
                    {"role": "user", "content": "a"},
                    {"role": "user", "content": "b"},
                ]
            },
            "role order",
        ),
        (
            {
                "conversations": [
                    {"role": "user", "content": "a"},
                    {"role": "assistant", "content": "b", "unknown": 1},
                ]
            },
            "unknown message keys",
        ),
        ({"conversations": one_turn_row()["conversations"], "unknown": 1}, "unknown row keys"),
    ),
)
def test_renderer_rejects_schema_and_role_errors_loudly(
    tokenizer: FakeLingTokenizer,
    row: object,
    message: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        render_training_row(tokenizer, row)


def test_tool_samples_are_explicit_counted_semantic_rejections(
    tokenizer: FakeLingTokenizer,
) -> None:
    row = one_turn_row()
    conversations = row["conversations"]
    assert isinstance(conversations, list) and isinstance(conversations[-1], dict)
    conversations[-1]["tool_calls"] = [{"name": "lookup"}]

    result = render_training_row(tokenizer, row, physical_row=9)

    assert result == SemanticRejection(
        category="tool_sample",
        physical_row=9,
        token_count=None,
    )
    assert tokenizer.calls == []


def test_json_encoded_tool_payloads_match_the_real_corpus_schema(
    tokenizer: FakeLingTokenizer,
) -> None:
    row = one_turn_row()
    conversations = row["conversations"]
    assert isinstance(conversations, list) and isinstance(conversations[0], dict)
    conversations[0]["tools"] = json.dumps(
        [{"function": {"name": "web_search", "parameters": {}}}],
        separators=(",", ":"),
    )

    result = render_training_row(tokenizer, row, physical_row=11)

    assert result == SemanticRejection(
        category="tool_sample",
        physical_row=11,
        token_count=None,
    )
    with pytest.raises(ValueError, match="valid JSON list"):
        conversations[0]["tools"] = "{broken"
        render_training_row(tokenizer, row, physical_row=11)


@pytest.mark.parametrize(
    ("token_count", "expected_type", "category"),
    (
        (8_192, LogicalConversation, None),
        (8_193, LogicalConversation, None),
        (131_072, LogicalConversation, None),
        (131_073, SemanticRejection, "over_max_context"),
    ),
)
def test_renderer_routes_exact_length_boundaries(
    tokenizer: FakeLingTokenizer,
    token_count: int,
    expected_type: type[object],
    category: str | None,
) -> None:
    result = render_training_row(tokenizer, one_turn_row(assistant=f"@total:{token_count}"))

    assert isinstance(result, expected_type)
    assert result.token_count == token_count
    if isinstance(result, SemanticRejection):
        assert result.category == category


def test_renderer_fails_on_eog_or_prefix_contract_drift(tokenizer_files: Path) -> None:
    with pytest.raises(RuntimeError, match="EOG token contract"):
        render_training_row(
            FakeLingTokenizer(tokenizer_files, eog_id=123),
            one_turn_row(),
        )

    class PrefixDriftTokenizer(FakeLingTokenizer):
        def apply_chat_template(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            result = super().apply_chat_template(messages, **kwargs)
            if messages and messages[-1]["role"] == "assistant":
                # For the one-character fixture, -4 is the first token of the
                # assistant prefix; -2 would only mutate the visible answer.
                result[len(result) - 4] = 999
            return result

    with pytest.raises(RuntimeError, match="assistant prefix"):
        render_training_row(PrefixDriftTokenizer(tokenizer_files), one_turn_row())


def test_pack_resets_positions_and_isolates_one_positive_dummy(
    tokenizer: FakeLingTokenizer,
) -> None:
    batch = pack_short(
        [logical(3, physical_row=4), logical(2, physical_row=7)],
        dummy_id=tokenizer.bos_token_id,
        epoch_index=1,
        last_row=9,
    )

    assert batch.input_ids.shape == (8_192,)
    assert batch.positions[:8].tolist() == [0, 1, 2, 0, 1, 0, 1, 2]
    assert batch.cu_seqlens.tolist() == [0, 3, 5, 8_192]
    assert batch.max_seqlen == 8_187
    assert batch.valid_mask[:5].tolist() == [True] * 5
    assert not batch.valid_mask[5:].any().item()
    assert not batch.eligible_mask[5:].any().item()
    assert [(span.physical_row, span.start, span.stop) for span in batch.spans] == [
        (4, 0, 3),
        (7, 3, 5),
    ]
    assert batch.epoch_index == 1
    assert batch.last_row == 9


def test_exact_full_pack_has_only_strict_positive_real_partitions() -> None:
    batch = pack_short(
        [logical(4_096, physical_row=0), logical(4_096, physical_row=1)],
        dummy_id=1,
    )

    assert batch.cu_seqlens.tolist() == [0, 4_096, 8_192]
    assert batch.max_seqlen == 4_096
    assert batch.valid_mask.all().item()
    assert batch.eligible_mask.all().item()


def test_pack_rejects_empty_or_overflowing_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        pack_short([], dummy_id=1)
    with pytest.raises(ValueError, match="exceeds 8192"):
        pack_short([logical(8_193, physical_row=0)], dummy_id=1)


def test_sample_offsets_are_deterministic_byte_strata_midpoints() -> None:
    assert sample_offsets(100, 4) == (12, 37, 62, 87)
    with pytest.raises(ValueError, match="file_size"):
        sample_offsets(0, 4)
    with pytest.raises(ValueError, match="count"):
        sample_offsets(100, 0)


def test_estimate_uses_only_byte_stratified_samples_and_records_taxonomy(
    tmp_path: Path,
    tokenizer: FakeLingTokenizer,
) -> None:
    ordinary = one_turn_row(assistant="A")
    rows = [ordinary for _ in range(16)]
    rows[2] = one_turn_row(assistant="@total:100")
    rows[6] = one_turn_row(assistant="@total:8193")
    rows[10] = one_turn_row()
    tool_messages = rows[10]["conversations"]
    assert isinstance(tool_messages, list) and isinstance(tool_messages[-1], dict)
    tool_messages[-1]["tools"] = [{"name": "x"}]
    rows[14] = one_turn_row(assistant="@total:131073")
    path = tmp_path / "corpus.jsonl"
    path.write_bytes(b"".join(pad_jsonl_row(row) for row in rows))

    estimate = estimate_epoch_tokens(path, tokenizer, sample_count=4)

    assert estimate.file_size == 16_384
    assert estimate.mtime_ns == path.stat().st_mtime_ns
    assert estimate.offsets == (2_048, 6_144, 10_240, 14_336)
    assert estimate.sampled_rows == 4
    assert estimate.accepted_short_rows == 1
    assert estimate.deferred_rows == 1
    assert dict(estimate.semantic_rejections) == {
        "over_max_context": 1,
        "tool_sample": 1,
    }
    assert estimate.estimated_epoch_eligible_tokens == 400
    assert dict(estimate.token_quantiles)["p0"] == 100
    assert dict(estimate.token_quantiles)["p100"] == 131_073
    assert set(estimate.tokenizer_hashes) == {
        "chat_template.jinja",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    for filename, digest in estimate.tokenizer_hashes.items():
        assert digest == hashlib.sha256((Path(tokenizer.name_or_path) / filename).read_bytes()).hexdigest()
    # Prefix derivation costs two calls once; the three rendered samples each
    # need one full official-template tokenization. Tool rejection does none.
    assert len(tokenizer.calls) == 5


def test_estimate_fails_on_malformed_sample_instead_of_skipping_it(
    tmp_path: Path,
    tokenizer: FakeLingTokenizer,
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_bytes(b"x" * 1_024 + b"\n" + b"{bad json}\n" + b"x" * 1_024 + b"\n")

    with pytest.raises(RuntimeError, match="sampled JSON"):
        estimate_epoch_tokens(path, tokenizer, sample_count=1)


def test_estimate_does_not_parse_unsampled_rows(
    tmp_path: Path,
    tokenizer: FakeLingTokenizer,
) -> None:
    valid_lines = [pad_jsonl_row(one_turn_row(assistant="@total:100")) for _ in range(16)]
    valid_lines[0] = b"{" + b" " * 1_022 + b"\n"
    path = tmp_path / "corpus-with-unsampled-malformed-row.jsonl"
    path.write_bytes(b"".join(valid_lines))

    estimate = estimate_epoch_tokens(path, tokenizer, sample_count=2)

    assert estimate.offsets == (4_096, 12_288)
    assert estimate.accepted_short_rows == 2
    assert len(tokenizer.calls) == 4
