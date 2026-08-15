#!/usr/bin/env python3
"""Strict non-thinking greedy generation for Ling student checkpoints."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import stat
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor, nn

from evaluate_ling_student import (
    EvalPrompt,
    load_fixed_prompts,
    render_official_generation_prompt,
)
from ling_checkpoint import load_checkpoint_strict
from ling_contract import CONFIG_PATH, build_provenance, load_config
from ling_data import EOG_TOKEN, EOG_TOKEN_ID, VOCAB_SIZE
from ling_student import LingStudent, PackedAttention, StudentForward


StopReason = Literal["eog", "context_exhausted", "max_new_tokens"]
_ALLOWED_ROLES = frozenset({"system", "user", "assistant"})


def _training_snapshot(module: nn.Module) -> tuple[tuple[nn.Module, bool], ...]:
    return tuple((child, child.training) for child in module.modules())


def _restore_training_snapshot(
    states: Sequence[tuple[nn.Module, bool]],
) -> None:
    for module, training in states:
        module.training = training


def _reject_symlink_ancestors(path: Path, label: str) -> Path:
    absolute = Path(path).absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current /= part
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            break
        except OSError as error:
            raise RuntimeError(
                f"lstat failed while inspecting {label} component {current}: {error}"
            ) from error
        if stat.S_ISLNK(metadata.st_mode):
            raise RuntimeError(
                f"{label} has a symlink ancestor path component: {current}"
            )
    return absolute


@dataclasses.dataclass(frozen=True)
class GenerationResult:
    prompt_ids: Sequence[int]
    generated_ids: Sequence[int]
    text: str
    stop_reason: StopReason

    def __post_init__(self) -> None:
        prompt_ids = _token_ids(self.prompt_ids, "generation prompt")
        generated_ids = tuple(self.generated_ids)
        if not generated_ids:
            raise ValueError("generation result must contain at least one generated token")
        for token_id in generated_ids:
            if type(token_id) is not int or not 0 <= token_id < VOCAB_SIZE:
                raise ValueError("generation result contains an invalid Ling token ID")
        if not isinstance(self.text, str):
            raise TypeError("generation result text must be a string")
        if self.stop_reason not in {"eog", "context_exhausted", "max_new_tokens"}:
            raise ValueError(f"generation stop reason is unsupported: {self.stop_reason!r}")
        if self.stop_reason == "eog" and generated_ids[-1] != EOG_TOKEN_ID:
            raise ValueError("eog generation result does not end in official EOG")
        if self.stop_reason != "eog" and EOG_TOKEN_ID in generated_ids:
            raise ValueError("non-eog generation result contains official EOG")
        object.__setattr__(self, "prompt_ids", prompt_ids)
        object.__setattr__(self, "generated_ids", generated_ids)


def _integer(value: object, label: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}, got {value}")
    return value


def _messages(value: object) -> tuple[dict[str, str], ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("generation messages must be a nonempty sequence")
    messages: list[dict[str, str]] = []
    for index, raw_message in enumerate(value):
        if not isinstance(raw_message, Mapping) or set(raw_message) != {
            "role",
            "content",
        }:
            raise ValueError(f"generation message {index} schema is invalid")
        role = raw_message["role"]
        content = raw_message["content"]
        if not isinstance(role, str) or role not in _ALLOWED_ROLES:
            raise ValueError(f"generation message {index} role is unsupported: {role!r}")
        if not isinstance(content, str) or not content:
            raise ValueError(f"generation message {index} content must be nonempty text")
        messages.append({"role": role, "content": content})
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("generation messages must end with a user message")
    return tuple(messages)


def _token_ids(value: object, label: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes, Tensor)) or not isinstance(value, Sequence):
        raise TypeError(f"{label} token IDs must be an integer sequence")
    result = tuple(value)
    if not result:
        raise ValueError(f"{label} token IDs must not be empty")
    for token_id in result:
        if type(token_id) is not int or not 0 <= token_id < VOCAB_SIZE:
            raise ValueError(f"{label} contains an invalid Ling token ID")
    return result


def _validate_tokenizer(tokenizer: Any) -> None:
    try:
        token_id = tokenizer.convert_tokens_to_ids(EOG_TOKEN)
        token = tokenizer.convert_ids_to_tokens(EOG_TOKEN_ID)
    except Exception as error:
        raise RuntimeError(f"official Ling tokenizer EOG lookup failed: {error}") from error
    if token_id != EOG_TOKEN_ID or token != EOG_TOKEN:
        raise RuntimeError(
            "Ling EOG token contract drift: expected "
            f"{EOG_TOKEN!r}/{EOG_TOKEN_ID}, got {token!r}/{token_id!r}"
        )
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id != EOG_TOKEN_ID:
        raise RuntimeError(
            "Ling tokenizer EOS contract drift: the only implicit EOS must be "
            f"official EOG {EOG_TOKEN_ID}, got {eos_token_id!r}"
        )


def _render_prompt(tokenizer: Any, messages: Sequence[Mapping[str, str]]) -> tuple[int, ...]:
    validated = _messages(messages)
    try:
        rendered = render_official_generation_prompt(
            tokenizer,
            validated,
            label="OOB generation prompt",
        )
    except Exception as error:
        raise RuntimeError(
            f"official Ling tokenizer failed rendering OOB prompt: {error}"
        ) from error
    return _token_ids(rendered, "generation prompt")


def _student_contract(
    student: nn.Module,
) -> tuple[torch.device, int, int, nn.Module, nn.Module]:
    if not isinstance(student, nn.Module):
        raise TypeError("generate_one student must be torch.nn.Module")
    config = getattr(student, "config", None)
    vocab_size = getattr(config, "vocab_size", None)
    context = getattr(config, "max_position_embeddings", None)
    if vocab_size != VOCAB_SIZE:
        raise RuntimeError(
            f"student generation vocabulary drift: expected {VOCAB_SIZE}, got {vocab_size!r}"
        )
    context = _integer(context, "student generation context", minimum=2)
    embedding = getattr(student, "embedding", None)
    final_norm = getattr(student, "final_norm", None)
    lm_head = getattr(student, "lm_head", None)
    embedding_weight = getattr(embedding, "weight", None)
    final_weight = getattr(final_norm, "weight", None)
    head_weight = getattr(lm_head, "weight", None)
    if not isinstance(embedding_weight, Tensor):
        raise TypeError("student generation requires embedding.weight")
    if not isinstance(final_norm, nn.Module) or not isinstance(lm_head, nn.Module):
        raise TypeError("student generation requires final_norm and lm_head modules")
    if not isinstance(final_weight, Tensor) or not isinstance(head_weight, Tensor):
        raise TypeError("student generation vocabulary modules must expose weights")
    if (
        embedding_weight.requires_grad
        or final_weight.requires_grad
        or head_weight.requires_grad
    ):
        raise RuntimeError(
            "student generation embedding, final norm, and LM head must be frozen"
        )
    if embedding_weight.data_ptr() == head_weight.data_ptr():
        raise RuntimeError("student embedding and LM head must use independent storage")
    if final_weight.device != embedding_weight.device or head_weight.device != embedding_weight.device:
        raise RuntimeError("student generation frozen vocabulary device mismatch")
    return embedding_weight.device, vocab_size, context, final_norm, lm_head


def _decode(tokenizer: Any, generated_ids: Sequence[int]) -> str:
    try:
        text = tokenizer.decode(
            list(generated_ids),
            skip_special_tokens=True,
        )
    except Exception as error:
        raise RuntimeError(f"official Ling tokenizer decode failed: {error}") from error
    if not isinstance(text, str):
        raise RuntimeError("official Ling tokenizer decode returned a non-string")
    return text


def generate_one(
    student: nn.Module,
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    max_new_tokens: int,
) -> GenerationResult:
    """Greedy full-prefix generation with exactly three permitted stop reasons."""

    token_cap = _integer(max_new_tokens, "max_new_tokens", minimum=1)
    _validate_tokenizer(tokenizer)
    prompt_ids = _render_prompt(tokenizer, messages)
    device, vocab_size, context, final_norm, lm_head = _student_contract(student)
    if len(prompt_ids) >= context:
        raise ValueError(
            f"generation prompt has {len(prompt_ids)} tokens and leaves no room in "
            f"the {context}-token context"
        )

    current_ids = list(prompt_ids)
    generated: list[int] = []
    stop_reason: StopReason | None = None
    training_snapshot = _training_snapshot(student)
    student.eval()
    try:
        with torch.inference_mode():
            while len(current_ids) < context:
                token_count = len(current_ids)
                input_ids = torch.tensor(
                    current_ids, dtype=torch.int64, device=device
                )
                attention = PackedAttention(
                    cu_seqlens=torch.tensor(
                        [0, token_count], dtype=torch.int32, device=device
                    ),
                    positions=torch.arange(token_count, dtype=torch.int64, device=device),
                    max_seqlen=token_count,
                )
                output = student(input_ids, attention, return_logits=False)
                if not isinstance(output, StudentForward):
                    raise TypeError("student generation must return StudentForward")
                if (
                    tuple(output.final_output.shape)[0] != token_count
                    or output.final_output.dtype is not torch.bfloat16
                    or output.final_output.device != device
                ):
                    raise RuntimeError("student generation final output contract drift")
                if not bool(torch.isfinite(output.final_output).all().item()):
                    raise FloatingPointError("student generation final output is non-finite")
                normalized = final_norm(output.final_output[-1:])
                logits = lm_head(normalized)
                if tuple(logits.shape) != (1, vocab_size):
                    raise RuntimeError(
                        "student generation frozen LM head shape drift: expected "
                        f"{(1, vocab_size)}, got {tuple(logits.shape)}"
                    )
                if not bool(torch.isfinite(logits).all().item()):
                    raise FloatingPointError("student generation logits are non-finite")
                token_id = int(torch.argmax(logits[0]).item())
                if not 0 <= token_id < vocab_size:
                    raise RuntimeError(
                        f"student generation produced invalid token ID {token_id}"
                    )
                generated.append(token_id)
                current_ids.append(token_id)
                if token_id == EOG_TOKEN_ID:
                    stop_reason = "eog"
                    break
                if len(generated) == token_cap:
                    stop_reason = "max_new_tokens"
                    break
                if len(current_ids) == context:
                    stop_reason = "context_exhausted"
                    break
            if stop_reason is None:
                raise RuntimeError("generation ended without an approved stop reason")
            text = _decode(tokenizer, generated)
    finally:
        _restore_training_snapshot(training_snapshot)
    return GenerationResult(prompt_ids, tuple(generated), text, stop_reason)


def _write_report_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path = _reject_symlink_ancestors(Path(path), "OOB report path")
    temporary = path.with_name(path.name + ".tmp")
    if path.parent.is_symlink() or not path.parent.is_dir():
        raise FileNotFoundError(f"OOB report directory is missing or unsafe: {path.parent}")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"OOB report already exists: {path}")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale OOB report temporary exists: {temporary}")
    encoded = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("utf-8")
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as error:
        raise RuntimeError(f"failed publishing OOB report {path}: {error}") from error


def _result_payload(prompt: EvalPrompt, result: GenerationResult, elapsed: float) -> dict[str, object]:
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError("OOB generation elapsed time must be finite and positive")
    return {
        "prompt_id": prompt.prompt_id,
        "prompt_token_ids": list(result.prompt_ids),
        "generated_token_ids": list(result.generated_ids),
        "generated_text": result.text,
        "stop_reason": result.stop_reason,
        "elapsed_seconds": elapsed,
        "tokens_per_second": len(result.generated_ids) / elapsed,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args(argv)

    config = load_config(arguments.config)
    provenance = build_provenance(config)
    checkpoint = load_checkpoint_strict(arguments.checkpoint, provenance)
    boundary = checkpoint.publication_boundary
    if boundary is None or "phase_complete" not in boundary.kind.split("+"):
        raise RuntimeError("OOB generation requires an immutable phase-complete checkpoint")
    if arguments.device != "cuda:0" or not torch.cuda.is_available():
        raise RuntimeError("production OOB generation requires exact device cuda:0")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config.tokenizer.path,
        trust_remote_code=True,
        local_files_only=True,
    )
    prompts = load_fixed_prompts(config.paths.eval_prompts, tokenizer)
    student = LingStudent()
    student.load_state_dict(dict(checkpoint.model), strict=True)
    student.to(torch.device(arguments.device))
    records: list[dict[str, object]] = []
    for prompt in prompts:
        started = time.monotonic()
        result = generate_one(
            student,
            tokenizer,
            prompt.messages,
            max_new_tokens=arguments.max_new_tokens,
        )
        torch.cuda.synchronize()
        records.append(_result_payload(prompt, result, time.monotonic() - started))
    _write_report_atomic(
        arguments.output,
        {
            "schema_version": 1,
            "checkpoint": str(arguments.checkpoint.absolute()),
            "provenance_digest": provenance.digest,
            "max_new_tokens": arguments.max_new_tokens,
            "prompt_count": len(records),
            "records": records,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["GenerationResult", "StopReason", "generate_one", "main"]
