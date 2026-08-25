from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn

import run_ling_student_oob
from ling_student import StudentForward
from run_ling_student_oob import GenerationResult, _write_report_atomic, generate_one


class _OfficialTokenizer:
    def __init__(
        self,
        prompt_ids: tuple[int, ...] = (1, 2),
        *,
        eos_token_id: int = 156_895,
        eog_token_id: int = 156_895,
    ) -> None:
        self.prompt_ids = prompt_ids
        self.eos_token_id = eos_token_id
        self.eog_token_id = eog_token_id
        self.calls = 0

    def convert_tokens_to_ids(self, token: str) -> int:
        if token != "<|role_end|>":
            raise AssertionError(f"unexpected token lookup: {token!r}")
        return self.eog_token_id

    def convert_ids_to_tokens(self, token_id: int) -> str:
        if token_id != 156_895:
            raise AssertionError(f"unexpected ID lookup: {token_id!r}")
        return "<|role_end|>"

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
        return_dict: bool,
    ):
        if messages not in (
            [{"role": "user", "content": "hello"}],
            [{"role": "user", "content": ""}],
        ):
            raise AssertionError(f"messages changed: {messages!r}")
        if tokenize is not True:
            raise AssertionError("generation must request token IDs")
        if enable_thinking is not False:
            raise AssertionError("generation must explicitly disable thinking")
        if return_dict is not False:
            raise AssertionError("generation must request a literal token sequence")
        self.calls += 1
        base = (50,) if messages[-1]["content"] == "" else self.prompt_ids
        return [*base, *([900, 901] if add_generation_prompt else [])]

    def decode(self, token_ids, *, skip_special_tokens: bool):
        if skip_special_tokens is not True:
            raise AssertionError("generation decode must remove official special tokens")
        visible = [token_id for token_id in token_ids if token_id != 156_895]
        return " ".join(str(token_id) for token_id in visible)


class _DriftingPrefixTokenizer(_OfficialTokenizer):
    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
        return_dict: bool,
    ):
        assert tokenize is True
        assert enable_thinking is False
        assert return_dict is False
        content = messages[-1]["content"]
        base = [50] if content == "" else [1, 2]
        if not add_generation_prompt:
            return base
        return [*base, 900 if content == "" else 901]


class _ScriptedHead(nn.Module):
    def __init__(self, tokens: tuple[int, ...], *, vocab_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.ones((1, 1), dtype=torch.bfloat16), requires_grad=False
        )
        self.tokens = tokens
        self.vocab_size = vocab_size
        self.calls = 0

    def forward(self, hidden: Tensor) -> Tensor:
        if self.calls >= len(self.tokens):
            raise RuntimeError("scripted LM head exhausted")
        token_id = self.tokens[self.calls]
        self.calls += 1
        logits = torch.full(
            (hidden.shape[0], self.vocab_size),
            -100.0,
            dtype=torch.bfloat16,
            device=hidden.device,
        )
        logits[:, token_id] = 100.0
        return logits


class _FailingHead(_ScriptedHead):
    def forward(self, hidden: Tensor) -> Tensor:
        raise RuntimeError("deliberate LM head failure")


class _GenerationStudent(nn.Module):
    def __init__(
        self,
        tokens: tuple[int, ...],
        *,
        context: int = 16,
        failing_head: bool = False,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=157_184,
            max_position_embeddings=context,
        )
        self.embedding = nn.Embedding(16, 2, dtype=torch.bfloat16)
        self.embedding.weight.requires_grad_(False)
        self.final_norm = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.final_norm.weight.copy_(torch.eye(2, dtype=torch.bfloat16))
        self.final_norm.weight.requires_grad_(False)
        head_type = _FailingHead if failing_head else _ScriptedHead
        self.lm_head = head_type(tokens, vocab_size=self.config.vocab_size)
        self.prefixes: list[tuple[int, ...]] = []
        self.return_logits_values: list[bool] = []

    def forward(self, input_ids: Tensor, attention, *, return_logits: bool = False):
        if self.training or not torch.is_inference_mode_enabled():
            raise AssertionError(
                "generation must use explicit eval mode inside inference_mode"
            )
        if return_logits:
            raise AssertionError("generation must call the independent LM head directly")
        self.return_logits_values.append(return_logits)
        prefix = tuple(int(value) for value in input_ids.tolist())
        self.prefixes.append(prefix)
        assert attention.cu_seqlens.tolist() == [0, len(prefix)]
        assert attention.positions.tolist() == list(range(len(prefix)))
        assert attention.max_seqlen == len(prefix)
        hidden = torch.ones(
            (len(prefix), 2), dtype=torch.bfloat16, device=input_ids.device
        )
        return StudentForward(
            router_inputs=tuple(hidden.clone() for _ in range(12)),
            final_output=hidden,
            logits=None,
        )


MESSAGES = ({"role": "user", "content": "hello"},)


def _training_flags(module: nn.Module) -> tuple[bool, ...]:
    return tuple(child.training for child in module.modules())


def test_generation_uses_official_non_thinking_template_and_stops_on_eog() -> None:
    tokenizer = _OfficialTokenizer()
    student = _GenerationStudent((7, 156_895))
    student.train()

    result = generate_one(student, tokenizer, MESSAGES, max_new_tokens=8)

    assert isinstance(result, GenerationResult)
    assert result.prompt_ids == (1, 2, 900, 901)
    assert result.generated_ids == (7, 156_895)
    assert result.text == "7"
    assert result.stop_reason == "eog"
    assert student.prefixes == [
        (1, 2, 900, 901),
        (1, 2, 900, 901, 7),
    ]
    assert student.return_logits_values == [False, False]
    assert tokenizer.calls == 4
    assert student.training is True


def test_eog_wins_when_it_coincides_with_explicit_token_cap() -> None:
    result = generate_one(
        _GenerationStudent((156_895,)),
        _OfficialTokenizer(),
        MESSAGES,
        max_new_tokens=1,
    )

    assert result.stop_reason == "eog"


def test_generation_stops_on_explicit_max_new_tokens() -> None:
    result = generate_one(
        _GenerationStudent((7, 8, 9)),
        _OfficialTokenizer(),
        MESSAGES,
        max_new_tokens=2,
    )

    assert result.generated_ids == (7, 8)
    assert result.stop_reason == "max_new_tokens"


def test_generation_stops_when_context_is_exhausted() -> None:
    tokenizer = _OfficialTokenizer(prompt_ids=(1, 2, 3))
    result = generate_one(
        _GenerationStudent((7, 8), context=6),
        tokenizer,
        MESSAGES,
        max_new_tokens=8,
    )

    assert result.generated_ids == (7,)
    assert result.stop_reason == "context_exhausted"


def test_prompt_that_leaves_no_generation_slot_is_fatal() -> None:
    tokenizer = _OfficialTokenizer(prompt_ids=(1, 2, 3, 4))

    with pytest.raises(ValueError, match="leaves no room"):
        generate_one(
            _GenerationStudent((7,), context=6),
            tokenizer,
            MESSAGES,
            max_new_tokens=8,
        )


def test_any_nonofficial_implicit_eos_contract_is_fatal() -> None:
    tokenizer = _OfficialTokenizer(eos_token_id=2)

    with pytest.raises(RuntimeError, match="EOS"):
        generate_one(
            _GenerationStudent((7,)), tokenizer, MESSAGES, max_new_tokens=1
        )


def test_eog_tokenizer_drift_is_fatal_without_fallback() -> None:
    tokenizer = _OfficialTokenizer(eog_token_id=156_894)

    with pytest.raises(RuntimeError, match="EOG"):
        generate_one(
            _GenerationStudent((7,)), tokenizer, MESSAGES, max_new_tokens=1
        )


def test_generation_rejects_noncanonical_assistant_prefix() -> None:
    with pytest.raises(RuntimeError, match="canonical non-thinking assistant prefix"):
        generate_one(
            _GenerationStudent((7,)),
            _DriftingPrefixTokenizer(),
            MESSAGES,
            max_new_tokens=1,
        )


def test_generation_restores_training_state_when_lm_head_fails() -> None:
    student = _GenerationStudent((7,), failing_head=True)
    student.train()
    student.embedding.eval()
    student.final_norm.eval()
    before = _training_flags(student)

    with pytest.raises(RuntimeError, match="deliberate LM head failure"):
        generate_one(student, _OfficialTokenizer(), MESSAGES, max_new_tokens=1)

    assert _training_flags(student) == before


def test_generation_rejects_trainable_or_tied_vocabulary_components() -> None:
    trainable = _GenerationStudent((7,))
    trainable.lm_head.weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="frozen"):
        generate_one(trainable, _OfficialTokenizer(), MESSAGES, max_new_tokens=1)

    tied = _GenerationStudent((7,))
    tied.lm_head.weight = tied.embedding.weight
    with pytest.raises(RuntimeError, match="independent"):
        generate_one(tied, _OfficialTokenizer(), MESSAGES, max_new_tokens=1)


@pytest.mark.parametrize("value", [None, True, 0, -1])
def test_max_new_tokens_must_be_an_explicit_positive_integer(value) -> None:
    with pytest.raises((TypeError, ValueError), match="max_new_tokens"):
        generate_one(
            _GenerationStudent((7,)),
            _OfficialTokenizer(),
            MESSAGES,
            max_new_tokens=value,
        )


def test_oob_report_rejects_nested_symlink_ancestor(tmp_path) -> None:
    real = tmp_path / "real"
    nested = real / "nested"
    nested.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)

    with pytest.raises(RuntimeError, match="symlink ancestor"):
        _write_report_atomic(alias / "nested" / "report.json", {"ok": True})

    assert not (nested / "report.json").exists()


def test_oob_report_lstat_error_is_fatal(tmp_path, monkeypatch) -> None:
    destination = tmp_path / "report.json"
    real_lstat = run_ling_student_oob.os.lstat

    def failing_lstat(candidate):
        if Path(candidate) == tmp_path:
            raise PermissionError("deliberate lstat denial")
        return real_lstat(candidate)

    monkeypatch.setattr(run_ling_student_oob.os, "lstat", failing_lstat)

    with pytest.raises(RuntimeError, match="lstat.*denial"):
        _write_report_atomic(destination, {"ok": True})
