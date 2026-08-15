#!/usr/bin/env python3
"""Fixed-prompt Ling prefill evaluation and immutable native-BF16 oracle."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn

from ling_contract import Provenance
from ling_data import (
    EOG_TOKEN,
    EOG_TOKEN_ID,
    MAX_CONTEXT,
    VOCAB_SIZE,
    _official_assistant_prefix,
    _template_ids,
)
from ling_loss import HIDDEN_ALIGNMENT_COUNT, TeacherTargets
from ling_student import PackedAttention, StudentForward


EVAL_ORACLE_SCHEMA_VERSION = 1
EVAL_ORACLE_SIDECAR_SCHEMA_VERSION = 1
_PROMPT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", flags=re.ASCII)
_SHA256 = re.compile(r"[0-9a-f]{64}", flags=re.ASCII)
_ALLOWED_ROLES = frozenset({"system", "user", "assistant"})


@runtime_checkable
class LiveTeacher(Protocol):
    """Teacher collection surface; importing evaluation never imports the backend."""

    def collect(self, logical_requests: Sequence[object]) -> Sequence[object]: ...


def _integer(value: object, label: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}, got {value}")
    return value


def _plain(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _plain(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(child) for child in value]
    return value


def _canonical_json(value: object) -> str:
    return json.dumps(
        _plain(value), ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )


def _training_snapshot(*roots: nn.Module) -> tuple[tuple[nn.Module, bool], ...]:
    states: list[tuple[nn.Module, bool]] = []
    seen: set[int] = set()
    for root in roots:
        for module in root.modules():
            identity = id(module)
            if identity in seen:
                continue
            seen.add(identity)
            states.append((module, module.training))
    return tuple(states)


def _restore_training_snapshot(
    states: Sequence[tuple[nn.Module, bool]],
) -> None:
    for module, training in states:
        module.training = training


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise RuntimeError(f"failed hashing eval oracle {path}: {error}") from error
    return digest.hexdigest()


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


def _token_digest(token_ids: Sequence[int]) -> str:
    tensor = torch.tensor(tuple(token_ids), dtype=torch.int64)
    return hashlib.sha256(tensor.numpy().tobytes(order="C")).hexdigest()


def _validate_messages(value: object, label: str) -> tuple[Mapping[str, str], ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{label} messages must be a nonempty sequence")
    messages: list[Mapping[str, str]] = []
    for index, raw_message in enumerate(value):
        if not isinstance(raw_message, Mapping) or set(raw_message) != {
            "role",
            "content",
        }:
            raise ValueError(f"{label} message {index} schema is invalid")
        role = raw_message["role"]
        content = raw_message["content"]
        if not isinstance(role, str) or role not in _ALLOWED_ROLES:
            raise ValueError(f"{label} message {index} role is unsupported: {role!r}")
        if not isinstance(content, str) or not content:
            raise ValueError(f"{label} message {index} content must be nonempty text")
        messages.append(MappingProxyType({"role": role, "content": content}))
    if not messages:
        raise ValueError(f"{label} messages must not be empty")
    if messages[-1]["role"] != "user":
        raise ValueError(f"{label} must end with a user message")
    return tuple(messages)


def _validate_token_ids(value: object, label: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes, Tensor)) or not isinstance(value, Sequence):
        raise TypeError(f"{label} token IDs must be an integer sequence")
    token_ids = tuple(value)
    if not token_ids or len(token_ids) > MAX_CONTEXT:
        raise ValueError(
            f"{label} token count must be within [1,{MAX_CONTEXT}], got {len(token_ids)}"
        )
    for token_id in token_ids:
        if type(token_id) is not int or not 0 <= token_id < VOCAB_SIZE:
            raise ValueError(f"{label} contains an invalid Ling token ID")
    return token_ids


@dataclasses.dataclass(frozen=True)
class EvalPrompt:
    prompt_id: str
    messages: Sequence[Mapping[str, str]]
    token_ids: Sequence[int]

    def __post_init__(self) -> None:
        if not isinstance(self.prompt_id, str) or _PROMPT_ID.fullmatch(
            self.prompt_id
        ) is None:
            raise ValueError(f"invalid eval prompt ID: {self.prompt_id!r}")
        object.__setattr__(
            self,
            "messages",
            _validate_messages(self.messages, f"eval prompt {self.prompt_id}"),
        )
        object.__setattr__(
            self,
            "token_ids",
            _validate_token_ids(self.token_ids, f"eval prompt {self.prompt_id}"),
        )

    @property
    def token_digest(self) -> str:
        return _token_digest(self.token_ids)


@dataclasses.dataclass(frozen=True)
class EvalOracleManifest:
    path: Path
    prompt_ids: Sequence[str]
    provenance: Provenance
    digest: str
    sidecar_path: Path
    sidecar_digest: str

    def __post_init__(self) -> None:
        path = Path(self.path)
        if not path.is_absolute():
            raise ValueError("eval oracle manifest path must be absolute")
        path = _reject_symlink_ancestors(path, "eval oracle manifest path")
        object.__setattr__(self, "path", path)
        prompt_ids = tuple(self.prompt_ids)
        if not prompt_ids or len(set(prompt_ids)) != len(prompt_ids):
            raise ValueError("eval oracle prompt IDs must be nonempty and unique")
        if any(
            not isinstance(prompt_id, str)
            or _PROMPT_ID.fullmatch(prompt_id) is None
            for prompt_id in prompt_ids
        ):
            raise ValueError("eval oracle contains an invalid prompt ID")
        object.__setattr__(self, "prompt_ids", prompt_ids)
        if not isinstance(self.provenance, Provenance):
            raise TypeError("eval oracle provenance must be Provenance")
        if not isinstance(self.digest, str) or _SHA256.fullmatch(self.digest) is None:
            raise ValueError("eval oracle digest must be a lowercase SHA-256 digest")
        sidecar_path = Path(self.sidecar_path)
        if not sidecar_path.is_absolute():
            raise ValueError("eval oracle sidecar path must be absolute")
        sidecar_path = _reject_symlink_ancestors(
            sidecar_path, "eval oracle sidecar manifest path"
        )
        expected_sidecar = path.with_name(path.name + ".manifest.json")
        if sidecar_path != expected_sidecar:
            raise ValueError(
                f"eval oracle sidecar path drift: expected {expected_sidecar}, "
                f"got {sidecar_path}"
            )
        object.__setattr__(self, "sidecar_path", sidecar_path)
        if (
            not isinstance(self.sidecar_digest, str)
            or _SHA256.fullmatch(self.sidecar_digest) is None
        ):
            raise ValueError(
                "eval oracle sidecar digest must be a lowercase SHA-256 digest"
            )


@dataclasses.dataclass(frozen=True)
class FrozenTeacherProjector:
    """Explicit frozen teacher final-norm/LM-head terminal projection."""

    final_norm: nn.Module
    lm_head: nn.Module

    def __post_init__(self) -> None:
        if not isinstance(self.final_norm, nn.Module) or not isinstance(
            self.lm_head, nn.Module
        ):
            raise TypeError("teacher projector requires final_norm and lm_head modules")
        final_weight = getattr(self.final_norm, "weight", None)
        head_weight = getattr(self.lm_head, "weight", None)
        if not isinstance(final_weight, Tensor) or not isinstance(head_weight, Tensor):
            raise TypeError("teacher projector modules must expose tensor weights")
        parameters = tuple(self.final_norm.parameters()) + tuple(
            self.lm_head.parameters()
        )
        if not parameters:
            raise RuntimeError("teacher projector modules expose no parameters")
        if any(parameter.requires_grad for parameter in parameters):
            raise RuntimeError("teacher projector final norm and LM head must be frozen")
        if any(parameter.dtype is not torch.bfloat16 for parameter in parameters):
            raise TypeError("teacher projector parameters must use BF16")
        devices = {parameter.device for parameter in parameters}
        if len(devices) != 1:
            raise RuntimeError("teacher projector parameters must share one device")
        if head_weight.ndim != 2 or tuple(head_weight.shape)[0] != VOCAB_SIZE:
            raise RuntimeError(
                "teacher projector LM head shape drift: expected vocabulary dimension "
                f"{VOCAB_SIZE}, got {tuple(head_weight.shape)}"
            )
        hidden_size = int(head_weight.shape[1])
        if hidden_size <= 0 or final_weight.shape[-1] != hidden_size:
            raise RuntimeError("teacher projector final norm/LM head hidden width mismatch")

    @property
    def device(self) -> torch.device:
        weight = getattr(self.lm_head, "weight")
        assert isinstance(weight, Tensor)
        return weight.device

    @property
    def hidden_size(self) -> int:
        weight = getattr(self.lm_head, "weight")
        assert isinstance(weight, Tensor)
        return int(weight.shape[1])

    def terminal_logits(self, final_output: Tensor) -> Tensor:
        if not isinstance(final_output, Tensor) or final_output.ndim != 2:
            raise TypeError("teacher projector final output must be a 2-D tensor")
        if final_output.dtype is not torch.bfloat16:
            raise TypeError("teacher projector final output must use native BF16")
        if final_output.shape[0] <= 0 or final_output.shape[1] != self.hidden_size:
            raise ValueError("teacher projector final output shape mismatch")
        if not bool(torch.isfinite(final_output).all().item()):
            raise FloatingPointError("teacher projector final output is non-finite")
        terminal = final_output[-1:].to(device=self.device, non_blocking=False)
        logits = self.lm_head(self.final_norm(terminal))
        if tuple(logits.shape) != (1, VOCAB_SIZE):
            raise RuntimeError(
                "teacher projector terminal logits shape drift: expected "
                f"{(1, VOCAB_SIZE)}, got {tuple(logits.shape)}"
            )
        if logits.dtype is not torch.bfloat16:
            raise TypeError(
                "teacher projector terminal logits must remain native BF16, got "
                f"{logits.dtype}"
            )
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("teacher projector terminal logits are non-finite")
        return logits[0].detach().to(device="cpu").clone().contiguous()


def _validated_target(
    target: object,
    *,
    expected_token_ids: Sequence[int],
    label: str,
    require_cpu: bool,
) -> TeacherTargets:
    if not isinstance(target, TeacherTargets):
        raise TypeError(f"{label} must be TeacherTargets")
    if isinstance(target.router_inputs, (str, bytes, Tensor)) or not isinstance(
        target.router_inputs, Sequence
    ):
        raise TypeError(f"{label} router inputs must be a tensor sequence")
    hidden = tuple(target.router_inputs)
    if len(hidden) != HIDDEN_ALIGNMENT_COUNT:
        raise ValueError(
            f"{label} must contain exactly {HIDDEN_ALIGNMENT_COUNT} hidden inputs"
        )
    expected_ids = tuple(expected_token_ids)
    tokens = len(expected_ids)
    if target.token_ids is None or not isinstance(target.token_ids, Tensor):
        raise TypeError(f"{label} must include token IDs")
    if (
        target.token_ids.dtype is not torch.int64
        or target.token_ids.ndim != 1
        or tuple(target.token_ids.tolist()) != expected_ids
    ):
        raise RuntimeError(f"{label} token identity mismatch")
    reference_shape: tuple[int, int] | None = None
    slots = (*hidden, target.final_output)
    for slot_index, tensor in enumerate(slots, start=1):
        if not isinstance(tensor, Tensor) or tensor.ndim != 2:
            raise TypeError(f"{label} slot {slot_index} must be a 2-D tensor")
        if tensor.dtype is not torch.bfloat16:
            raise TypeError(f"{label} slot {slot_index} must use native BF16")
        if tensor.shape[0] != tokens or tensor.shape[1] <= 0:
            raise ValueError(f"{label} slot {slot_index} shape is invalid")
        if reference_shape is None:
            reference_shape = tuple(tensor.shape)
        elif tuple(tensor.shape) != reference_shape:
            raise ValueError(f"{label} slot {slot_index} shape mismatch")
        if require_cpu and tensor.device.type != "cpu":
            raise TypeError(f"{label} slot {slot_index} must be a CPU tensor")
        if tensor.requires_grad:
            raise ValueError(f"{label} slot {slot_index} must not require gradients")
        if not bool(torch.isfinite(tensor).all().item()):
            raise FloatingPointError(f"{label} slot {slot_index} is non-finite")
    if require_cpu and target.token_ids.device.type != "cpu":
        raise TypeError(f"{label} token IDs must be on CPU")
    return target


_VERIFIED_ORACLE_SEAL = object()


@dataclasses.dataclass(frozen=True)
class EvalOracle:
    manifest: EvalOracleManifest
    prompts: Sequence[TeacherTargets]
    terminal_logits: Sequence[Tensor]
    _verification_seal: object = dataclasses.field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._verification_seal is not _VERIFIED_ORACLE_SEAL:
            raise RuntimeError("eval oracle verification seal is invalid")
        if not isinstance(self.manifest, EvalOracleManifest):
            raise TypeError("eval oracle manifest must be EvalOracleManifest")
        targets = tuple(self.prompts)
        if len(targets) != len(self.manifest.prompt_ids):
            raise ValueError("eval oracle target count does not match prompt IDs")
        for index, target in enumerate(targets):
            if target.token_ids is None:
                raise TypeError(f"eval oracle target {index} has no token IDs")
            _validated_target(
                target,
                expected_token_ids=tuple(target.token_ids.tolist()),
                label=f"eval oracle target {index}",
                require_cpu=True,
            )
        logits_values = tuple(self.terminal_logits)
        if len(logits_values) != len(targets):
            raise ValueError("eval oracle terminal logits count does not match prompts")
        for index, logits in enumerate(logits_values):
            if not isinstance(logits, Tensor):
                raise TypeError(f"eval oracle terminal logits {index} must be a tensor")
            if logits.dtype is not torch.bfloat16:
                raise TypeError(
                    f"eval oracle terminal logits {index} must use native BF16"
                )
            if tuple(logits.shape) != (VOCAB_SIZE,):
                raise ValueError(
                    f"eval oracle terminal logits {index} shape must be {(VOCAB_SIZE,)}"
                )
            if logits.device.type != "cpu" or logits.requires_grad:
                raise TypeError(
                    f"eval oracle terminal logits {index} must be an owned CPU tensor"
                )
            if not logits.is_contiguous():
                raise ValueError(
                    f"eval oracle terminal logits {index} must be contiguous"
                )
            if not bool(torch.isfinite(logits).all().item()):
                raise FloatingPointError(
                    f"eval oracle terminal logits {index} is non-finite"
                )
        object.__setattr__(self, "prompts", targets)
        object.__setattr__(self, "terminal_logits", logits_values)

    @property
    def prompt_count(self) -> int:
        return len(self.prompts)


@dataclasses.dataclass(frozen=True)
class EvalReport:
    metrics: Mapping[str, float]
    prompt_ids: Sequence[str]
    prompt_count: int

    def __post_init__(self) -> None:
        metrics = dict(self.metrics)
        if not metrics or any(
            not isinstance(name, str)
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for name, value in metrics.items()
        ):
            raise FloatingPointError("eval metrics must be finite numeric scalars")
        object.__setattr__(self, "metrics", MappingProxyType(metrics))
        prompt_ids = tuple(self.prompt_ids)
        object.__setattr__(self, "prompt_ids", prompt_ids)
        count = _integer(self.prompt_count, "eval prompt_count", minimum=1)
        if count != len(prompt_ids):
            raise ValueError("eval prompt_count does not match prompt IDs")


def _validate_eog_contract(tokenizer: Any) -> None:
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


def render_official_generation_prompt(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    label: str,
) -> tuple[int, ...]:
    """Require generation rendering to append exactly the canonical prefix."""

    prompt_ids = _template_ids(
        tokenizer, messages, add_generation_prompt=False
    )
    generation_ids = _template_ids(
        tokenizer, messages, add_generation_prompt=True
    )
    canonical_prefix = _official_assistant_prefix(tokenizer)
    if generation_ids != (*prompt_ids, *canonical_prefix):
        raise RuntimeError(
            f"{label} does not append the canonical non-thinking assistant prefix"
        )
    return generation_ids


def load_fixed_prompts(
    path: Path,
    tokenizer: Any,
    *,
    expected_count: int = 100,
) -> tuple[EvalPrompt, ...]:
    """Strictly render the fixed prompt file with the official non-thinking template."""

    count = _integer(expected_count, "expected eval prompt count", minimum=1)
    path = _reject_symlink_ancestors(Path(path), "fixed eval prompt path")
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"fixed eval prompt file is missing or unsafe: {path}")
    _validate_eog_contract(tokenizer)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise RuntimeError(f"failed reading fixed eval prompts {path}: {error}") from error
    if len(lines) != count:
        raise RuntimeError(
            f"fixed eval prompt count drift: expected {count}, got {len(lines)}"
        )
    prompts: list[EvalPrompt] = []
    seen: set[str] = set()
    for line_number, line in enumerate(lines, start=1):
        if not line:
            raise RuntimeError(f"fixed eval prompt line {line_number} is empty")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"fixed eval prompt line {line_number} is malformed JSON"
            ) from error
        if not isinstance(row, dict) or set(row) != {"id", "messages"}:
            raise ValueError(f"fixed eval prompt line {line_number} schema is invalid")
        prompt_id = row["id"]
        if not isinstance(prompt_id, str):
            raise TypeError(f"fixed eval prompt line {line_number} ID must be text")
        if prompt_id in seen:
            raise ValueError(f"fixed eval prompt ID is duplicate: {prompt_id}")
        messages = _validate_messages(row["messages"], f"fixed eval prompt {prompt_id}")
        try:
            rendered = render_official_generation_prompt(
                tokenizer,
                messages,
                label=f"fixed eval prompt {prompt_id}",
            )
        except Exception as error:
            raise RuntimeError(
                f"official Ling tokenizer failed rendering eval prompt {prompt_id}: {error}"
            ) from error
        token_ids = _validate_token_ids(rendered, f"fixed eval prompt {prompt_id}")
        prompts.append(EvalPrompt(prompt_id, messages, token_ids))
        seen.add(prompt_id)
    return tuple(prompts)


def _oracle_tensor_keys(prompt_count: int) -> set[str]:
    keys: set[str] = set()
    for prompt_index in range(prompt_count):
        prefix = f"prompt_{prompt_index:03d}"
        keys.add(f"{prefix}.token_ids")
        keys.add(f"{prefix}.final_output")
        keys.add(f"{prefix}.terminal_logits")
        keys.update(
            f"{prefix}.hidden_layer_{layer_index:02d}"
            for layer_index in range(1, HIDDEN_ALIGNMENT_COUNT + 1)
        )
    return keys


def _temporary(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def eval_oracle_sidecar_path(path: Path) -> Path:
    data_path = _reject_symlink_ancestors(Path(path), "eval oracle data path")
    return data_path.with_name(data_path.name + ".manifest.json")


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as error:
        raise RuntimeError(f"failed to fsync eval oracle directory {path}: {error}") from error


def _artifact_exists(path: Path, label: str) -> bool:
    _reject_symlink_ancestors(path, label)
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as error:
        raise RuntimeError(f"failed inspecting {label} {path}: {error}") from error
    if stat.S_ISLNK(metadata.st_mode):
        raise RuntimeError(f"{label} is a symlink: {path}")
    if not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError(f"{label} is not a regular file: {path}")
    return True


def _oracle_sidecar_body(
    *,
    data_digest: str,
    provenance: Provenance,
    prompt_ids: Sequence[str],
) -> dict[str, object]:
    if _SHA256.fullmatch(data_digest) is None:
        raise ValueError("eval oracle sidecar data digest is invalid")
    return {
        "schema_version": EVAL_ORACLE_SIDECAR_SCHEMA_VERSION,
        "data_digest": data_digest,
        "provenance": {
            "payload": _plain(provenance.payload),
            "digest": provenance.digest,
        },
        "prompt_ids": list(prompt_ids),
    }


def _read_oracle_sidecar(
    *,
    data_source: Path,
    sidecar_source: Path,
    final_data_path: Path,
    final_sidecar_path: Path,
    expected_prompt_ids: Sequence[str],
    expected_provenance: Provenance,
) -> EvalOracleManifest:
    try:
        encoded = sidecar_source.read_bytes()
        payload = json.loads(encoded)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"failed reading eval oracle sidecar {sidecar_source}: {error}"
        ) from error
    expected_keys = {
        "schema_version",
        "data_digest",
        "provenance",
        "prompt_ids",
        "digest",
    }
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise RuntimeError("eval oracle sidecar schema is invalid")
    if (
        type(payload["schema_version"]) is not int
        or payload["schema_version"] != EVAL_ORACLE_SIDECAR_SCHEMA_VERSION
    ):
        raise RuntimeError("eval oracle sidecar schema version is unsupported")
    digest = payload["digest"]
    body = {key: payload[key] for key in expected_keys if key != "digest"}
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise RuntimeError("eval oracle sidecar self digest is invalid")
    expected_digest = hashlib.sha256(
        _canonical_json(body).encode("utf-8")
    ).hexdigest()
    if digest != expected_digest:
        raise RuntimeError("eval oracle sidecar self digest mismatch")
    canonical_encoded = (
        _canonical_json({**body, "digest": digest}).encode("utf-8") + b"\n"
    )
    if encoded != canonical_encoded:
        raise RuntimeError("eval oracle sidecar encoding is noncanonical")
    data_digest = payload["data_digest"]
    if not isinstance(data_digest, str) or _SHA256.fullmatch(data_digest) is None:
        raise RuntimeError("eval oracle sidecar data digest is invalid")
    actual_data_digest = _sha256_file(data_source)
    if actual_data_digest != data_digest:
        raise RuntimeError(
            "eval oracle sidecar/data digest mismatch: expected "
            f"{data_digest}, got {actual_data_digest}"
        )
    provenance_payload = payload["provenance"]
    if not isinstance(provenance_payload, dict) or set(provenance_payload) != {
        "payload",
        "digest",
    }:
        raise RuntimeError("eval oracle sidecar provenance schema is invalid")
    try:
        provenance = Provenance(
            payload=provenance_payload["payload"],
            digest=provenance_payload["digest"],
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"eval oracle sidecar provenance is invalid: {error}") from error
    if (
        provenance.digest != expected_provenance.digest
        or _plain(provenance.payload) != _plain(expected_provenance.payload)
    ):
        raise RuntimeError("eval oracle sidecar provenance mismatch")
    prompt_ids = payload["prompt_ids"]
    if not isinstance(prompt_ids, list) or tuple(prompt_ids) != tuple(
        expected_prompt_ids
    ):
        raise RuntimeError("eval oracle sidecar prompt ID identity mismatch")
    try:
        return EvalOracleManifest(
            path=final_data_path,
            prompt_ids=tuple(prompt_ids),
            provenance=provenance,
            digest=data_digest,
            sidecar_path=final_sidecar_path,
            sidecar_digest=digest,
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"eval oracle sidecar values are invalid: {error}") from error


def _recover_eval_oracle_publication(
    destination: Path,
    *,
    expected_prompt_ids: Sequence[str],
    expected_provenance: Provenance,
) -> EvalOracleManifest | None:
    destination = _reject_symlink_ancestors(destination, "eval oracle destination")
    sidecar = eval_oracle_sidecar_path(destination)
    data_temporary = _temporary(destination)
    sidecar_temporary = _temporary(sidecar)
    states = {
        "data_final": _artifact_exists(destination, "eval oracle data final"),
        "data_tmp": _artifact_exists(data_temporary, "eval oracle data temporary"),
        "sidecar_final": _artifact_exists(sidecar, "eval oracle sidecar final"),
        "sidecar_tmp": _artifact_exists(
            sidecar_temporary, "eval oracle sidecar temporary"
        ),
    }
    if not any(states.values()):
        return None
    data_count = int(states["data_final"]) + int(states["data_tmp"])
    sidecar_count = int(states["sidecar_final"]) + int(states["sidecar_tmp"])
    if data_count != 1 or sidecar_count != 1:
        raise FileExistsError(
            "artifact exists in an unknown or inconsistent eval oracle publication state: "
            f"{states}"
        )
    data_source = destination if states["data_final"] else data_temporary
    sidecar_source = sidecar if states["sidecar_final"] else sidecar_temporary
    manifest = _read_oracle_sidecar(
        data_source=data_source,
        sidecar_source=sidecar_source,
        final_data_path=destination,
        final_sidecar_path=sidecar,
        expected_prompt_ids=expected_prompt_ids,
        expected_provenance=expected_provenance,
    )
    if states["data_tmp"] or states["sidecar_tmp"]:
        _fsync_directory(destination.parent)
        try:
            if states["data_tmp"]:
                os.replace(data_temporary, destination)
            if states["sidecar_tmp"]:
                os.replace(sidecar_temporary, sidecar)
        except OSError as error:
            raise RuntimeError(
                f"failed recovering eval oracle publication {destination}: {error}"
            ) from error
        _fsync_directory(destination.parent)
    return manifest


def recover_eval_oracle_manifest(
    destination: Path,
    *,
    expected_prompt_ids: Sequence[str],
    expected_provenance: Provenance,
) -> EvalOracleManifest:
    """Validate and finish any recognized oracle publication crash state."""

    if not isinstance(expected_provenance, Provenance):
        raise TypeError("eval oracle recovery requires Provenance")
    manifest = _recover_eval_oracle_publication(
        Path(destination),
        expected_prompt_ids=tuple(expected_prompt_ids),
        expected_provenance=expected_provenance,
    )
    if manifest is None:
        raise FileNotFoundError(
            f"eval oracle publication is absent: {Path(destination).absolute()}"
        )
    return manifest


def materialize_eval_oracle(
    teacher: LiveTeacher,
    prompts: Sequence[EvalPrompt],
    destination: Path,
    provenance: Provenance,
    *,
    teacher_projector: FrozenTeacherProjector,
) -> EvalOracleManifest:
    """Atomically publish one immutable native-BF16 fixed-prompt oracle."""

    if not isinstance(teacher, LiveTeacher):
        raise TypeError("eval oracle materialization requires a live teacher collector")
    if not isinstance(provenance, Provenance):
        raise TypeError("eval oracle materialization requires Provenance")
    if not isinstance(teacher_projector, FrozenTeacherProjector):
        raise TypeError(
            "eval oracle materialization requires explicit FrozenTeacherProjector"
        )
    prompt_values = tuple(prompts)
    if not prompt_values or any(
        not isinstance(prompt, EvalPrompt) for prompt in prompt_values
    ):
        raise TypeError("eval oracle prompts must be a nonempty EvalPrompt sequence")
    prompt_ids = tuple(prompt.prompt_id for prompt in prompt_values)
    if len(set(prompt_ids)) != len(prompt_ids):
        raise ValueError("eval oracle prompt IDs contain duplicates")
    destination = _reject_symlink_ancestors(
        Path(destination), "eval oracle destination"
    )
    if destination.parent.is_symlink() or not destination.parent.is_dir():
        raise FileNotFoundError(
            f"eval oracle destination directory is missing or unsafe: {destination.parent}"
        )
    recovered = _recover_eval_oracle_publication(
        destination,
        expected_prompt_ids=prompt_ids,
        expected_provenance=provenance,
    )
    if recovered is not None:
        return recovered

    temporary = _temporary(destination)
    sidecar = eval_oracle_sidecar_path(destination)
    sidecar_temporary = _temporary(sidecar)

    targets = tuple(teacher.collect(prompt_values))
    if len(targets) != len(prompt_values):
        raise RuntimeError(
            "eval teacher target count drift: expected "
            f"{len(prompt_values)}, got {len(targets)}"
        )
    tensors: dict[str, Tensor] = {}
    token_hashes: list[str] = []
    token_counts: list[int] = []
    projector_training = _training_snapshot(
        teacher_projector.final_norm, teacher_projector.lm_head
    )
    teacher_projector.final_norm.eval()
    teacher_projector.lm_head.eval()
    try:
        with torch.inference_mode():
            for prompt_index, (prompt, target) in enumerate(
                zip(prompt_values, targets, strict=True)
            ):
                validated = _validated_target(
                    target,
                    expected_token_ids=prompt.token_ids,
                    label=f"eval teacher target {prompt.prompt_id}",
                    require_cpu=True,
                )
                prefix = f"prompt_{prompt_index:03d}"
                assert validated.token_ids is not None
                tensors[f"{prefix}.token_ids"] = (
                    validated.token_ids.detach().clone().contiguous()
                )
                for layer_index, hidden in enumerate(
                    validated.router_inputs, start=1
                ):
                    tensors[f"{prefix}.hidden_layer_{layer_index:02d}"] = (
                        hidden.detach().clone().contiguous()
                    )
                tensors[f"{prefix}.final_output"] = (
                    validated.final_output.detach().clone().contiguous()
                )
                tensors[f"{prefix}.terminal_logits"] = (
                    teacher_projector.terminal_logits(validated.final_output)
                )
                token_hashes.append(prompt.token_digest)
                token_counts.append(len(prompt.token_ids))
    finally:
        _restore_training_snapshot(projector_training)
    if set(tensors) != _oracle_tensor_keys(len(prompt_values)):
        raise RuntimeError("internal eval oracle tensor schema assembly failed")
    metadata = {
        "schema_version": str(EVAL_ORACLE_SCHEMA_VERSION),
        "prompt_ids": _canonical_json(prompt_ids),
        "prompt_token_hashes": _canonical_json(token_hashes),
        "prompt_token_counts": _canonical_json(token_counts),
        "provenance_payload": _canonical_json(provenance.payload),
        "provenance_digest": provenance.digest,
    }
    try:
        save_file(tensors, temporary, metadata=metadata)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        data_digest = _sha256_file(temporary)
        sidecar_body = _oracle_sidecar_body(
            data_digest=data_digest,
            provenance=provenance,
            prompt_ids=prompt_ids,
        )
        sidecar_digest = hashlib.sha256(
            _canonical_json(sidecar_body).encode("utf-8")
        ).hexdigest()
        sidecar_encoded = (
            _canonical_json({**sidecar_body, "digest": sidecar_digest}).encode(
                "utf-8"
            )
            + b"\n"
        )
        with sidecar_temporary.open("xb") as handle:
            handle.write(sidecar_encoded)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_directory(destination.parent)
        os.replace(temporary, destination)
        os.replace(sidecar_temporary, sidecar)
        _fsync_directory(destination.parent)
    except OSError as error:
        raise RuntimeError(
            f"failed publishing eval oracle {destination}: {error}"
        ) from error
    return EvalOracleManifest(
        path=destination,
        prompt_ids=prompt_ids,
        provenance=provenance,
        digest=data_digest,
        sidecar_path=sidecar,
        sidecar_digest=sidecar_digest,
    )


def verify_eval_oracle(
    manifest: EvalOracleManifest,
    *,
    expected_provenance: Provenance | None = None,
) -> EvalOracle:
    """Verify file digest, metadata, token identity, and every native-BF16 tensor."""

    if not isinstance(manifest, EvalOracleManifest):
        raise TypeError("verify_eval_oracle requires EvalOracleManifest")
    if expected_provenance is not None and not isinstance(
        expected_provenance, Provenance
    ):
        raise TypeError("expected eval oracle provenance must be Provenance")
    if expected_provenance is not None and (
        manifest.provenance.digest != expected_provenance.digest
        or _plain(manifest.provenance.payload) != _plain(expected_provenance.payload)
    ):
        raise RuntimeError("eval oracle manifest provenance mismatch")
    path = manifest.path
    _reject_symlink_ancestors(path, "eval oracle verification path")
    temporary = _temporary(path)
    sidecar = eval_oracle_sidecar_path(path)
    sidecar_temporary = _temporary(sidecar)
    if _artifact_exists(temporary, "eval oracle data temporary"):
        raise FileExistsError(f"stale eval oracle temporary exists: {temporary}")
    if _artifact_exists(sidecar_temporary, "eval oracle sidecar temporary"):
        raise FileExistsError(
            f"stale eval oracle sidecar temporary exists: {sidecar_temporary}"
        )
    if not _artifact_exists(path, "eval oracle data final"):
        raise FileNotFoundError(f"eval oracle is missing or unsafe: {path}")
    if not _artifact_exists(sidecar, "eval oracle sidecar final"):
        raise FileNotFoundError(f"eval oracle sidecar is missing or unsafe: {sidecar}")
    sidecar_manifest = _read_oracle_sidecar(
        data_source=path,
        sidecar_source=sidecar,
        final_data_path=path,
        final_sidecar_path=sidecar,
        expected_prompt_ids=manifest.prompt_ids,
        expected_provenance=manifest.provenance,
    )
    if sidecar_manifest != manifest:
        raise RuntimeError("eval oracle manifest differs from its immutable sidecar")

    expected_metadata_keys = {
        "schema_version",
        "prompt_ids",
        "prompt_token_hashes",
        "prompt_token_counts",
        "provenance_payload",
        "provenance_digest",
    }
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
            if metadata is None or set(metadata) != expected_metadata_keys:
                raise RuntimeError("eval oracle metadata schema mismatch")
            if metadata["schema_version"] != str(EVAL_ORACLE_SCHEMA_VERSION):
                raise RuntimeError("eval oracle schema version mismatch")
            prompt_ids = tuple(json.loads(metadata["prompt_ids"]))
            token_hashes = tuple(json.loads(metadata["prompt_token_hashes"]))
            token_counts = tuple(json.loads(metadata["prompt_token_counts"]))
            provenance_payload = json.loads(metadata["provenance_payload"])
            embedded_provenance = Provenance(
                payload=provenance_payload,
                digest=metadata["provenance_digest"],
            )
            if prompt_ids != tuple(manifest.prompt_ids):
                raise RuntimeError("eval oracle prompt ID order mismatch")
            if (
                embedded_provenance.digest != manifest.provenance.digest
                or _plain(embedded_provenance.payload)
                != _plain(manifest.provenance.payload)
            ):
                raise RuntimeError("eval oracle embedded provenance mismatch")
            if len(token_hashes) != len(prompt_ids) or len(token_counts) != len(
                prompt_ids
            ):
                raise RuntimeError("eval oracle prompt metadata count mismatch")
            expected_keys = _oracle_tensor_keys(len(prompt_ids))
            if set(handle.keys()) != expected_keys:
                raise RuntimeError("eval oracle tensor schema mismatch")
            targets: list[TeacherTargets] = []
            terminal_logits_values: list[Tensor] = []
            for prompt_index, prompt_id in enumerate(prompt_ids):
                token_count = _integer(
                    token_counts[prompt_index],
                    f"eval oracle {prompt_id} token count",
                    minimum=1,
                )
                prefix = f"prompt_{prompt_index:03d}"
                token_ids = handle.get_tensor(f"{prefix}.token_ids").clone()
                hidden = tuple(
                    handle.get_tensor(
                        f"{prefix}.hidden_layer_{layer_index:02d}"
                    ).clone()
                    for layer_index in range(1, HIDDEN_ALIGNMENT_COUNT + 1)
                )
                final_output = handle.get_tensor(f"{prefix}.final_output").clone()
                terminal_logits = handle.get_tensor(
                    f"{prefix}.terminal_logits"
                ).clone()
                if token_ids.numel() != token_count:
                    raise RuntimeError(
                        f"eval oracle {prompt_id} token count metadata mismatch"
                    )
                actual_token_hash = _token_digest(tuple(token_ids.tolist()))
                if (
                    not isinstance(token_hashes[prompt_index], str)
                    or _SHA256.fullmatch(token_hashes[prompt_index]) is None
                    or actual_token_hash != token_hashes[prompt_index]
                ):
                    raise RuntimeError(
                        f"eval oracle {prompt_id} token identity digest mismatch"
                    )
                target = TeacherTargets(hidden, final_output, token_ids)
                targets.append(
                    _validated_target(
                        target,
                        expected_token_ids=tuple(token_ids.tolist()),
                        label=f"eval oracle target {prompt_id}",
                        require_cpu=True,
                    )
                )
                if terminal_logits.dtype is not torch.bfloat16:
                    raise TypeError(
                        f"eval oracle {prompt_id} terminal logits must use native BF16"
                    )
                if tuple(terminal_logits.shape) != (VOCAB_SIZE,):
                    raise ValueError(
                        f"eval oracle {prompt_id} terminal logits shape mismatch"
                    )
                if terminal_logits.device.type != "cpu" or not terminal_logits.is_contiguous():
                    raise TypeError(
                        f"eval oracle {prompt_id} terminal logits storage is invalid"
                    )
                if not bool(torch.isfinite(terminal_logits).all().item()):
                    raise FloatingPointError(
                        f"eval oracle {prompt_id} terminal logits are non-finite"
                    )
                terminal_logits_values.append(terminal_logits)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"failed verifying eval oracle {path}: {error}") from error
    return EvalOracle(
        manifest=manifest,
        prompts=tuple(targets),
        terminal_logits=tuple(terminal_logits_values),
        _verification_seal=_VERIFIED_ORACLE_SEAL,
    )


def _model_device(student: nn.Module) -> torch.device:
    embedding = getattr(student, "embedding", None)
    weight = getattr(embedding, "weight", None)
    if not isinstance(weight, Tensor):
        raise TypeError("student must expose frozen embedding.weight")
    if weight.requires_grad:
        raise RuntimeError("student eval embedding must be frozen")
    return weight.device


def _validate_frozen_vocabulary(student: nn.Module) -> tuple[nn.Module, nn.Module]:
    final_norm = getattr(student, "final_norm", None)
    lm_head = getattr(student, "lm_head", None)
    if not isinstance(final_norm, nn.Module) or not isinstance(lm_head, nn.Module):
        raise TypeError("student must expose final_norm and independent lm_head modules")
    final_weight = getattr(final_norm, "weight", None)
    head_weight = getattr(lm_head, "weight", None)
    embedding_weight = getattr(getattr(student, "embedding", None), "weight", None)
    if not all(
        isinstance(weight, Tensor)
        for weight in (final_weight, head_weight, embedding_weight)
    ):
        raise TypeError("student frozen vocabulary modules must expose weights")
    assert isinstance(final_weight, Tensor)
    assert isinstance(head_weight, Tensor)
    assert isinstance(embedding_weight, Tensor)
    if final_weight.requires_grad or head_weight.requires_grad:
        raise RuntimeError("student final norm and LM head must be frozen for evaluation")
    if embedding_weight.data_ptr() == head_weight.data_ptr():
        raise RuntimeError("student embedding and LM head must use independent storage")
    return final_norm, lm_head


def _targets_for_evaluation(
    prompts: tuple[EvalPrompt, ...], teacher_source: LiveTeacher | EvalOracle
) -> tuple[TeacherTargets, ...]:
    if isinstance(teacher_source, LiveTeacher):
        targets = tuple(teacher_source.collect(prompts))
    elif isinstance(teacher_source, EvalOracle):
        if tuple(prompt.prompt_id for prompt in prompts) != tuple(
            teacher_source.manifest.prompt_ids
        ):
            raise RuntimeError("eval oracle prompt ID order mismatch")
        targets = tuple(teacher_source.prompts)
    else:
        raise TypeError("teacher_source must be a live teacher collector or verified EvalOracle")
    if len(targets) != len(prompts):
        raise RuntimeError("eval teacher source target count mismatch")
    for prompt, target in zip(prompts, targets, strict=True):
        _validated_target(
            target,
            expected_token_ids=prompt.token_ids,
            label=f"eval target {prompt.prompt_id}",
            require_cpu=isinstance(teacher_source, EvalOracle),
        )
    return targets


def _finite_tensor(value: Tensor, label: str) -> None:
    if not bool(torch.isfinite(value).all().item()):
        raise FloatingPointError(f"{label} contains non-finite values")


def _slot_metrics(student: Tensor, teacher: Tensor, label: str) -> tuple[float, float]:
    if student.dtype is not torch.bfloat16 or teacher.dtype is not torch.bfloat16:
        raise TypeError(f"{label} requires native BF16 activations")
    if tuple(student.shape) != tuple(teacher.shape):
        raise ValueError(
            f"{label} shape mismatch: student {tuple(student.shape)}, "
            f"teacher {tuple(teacher.shape)}"
        )
    _finite_tensor(student, f"student {label}")
    _finite_tensor(teacher, f"teacher {label}")
    student_float = student.float()
    teacher_float = teacher.float()
    mse = float((student_float - teacher_float).square().mean().item())
    cosine = float(
        F.cosine_similarity(student_float, teacher_float, dim=-1, eps=1e-8)
        .mean()
        .item()
    )
    if not math.isfinite(mse) or not math.isfinite(cosine):
        raise FloatingPointError(f"{label} alignment is non-finite")
    return mse, cosine


def _entropy(logits: Tensor, label: str) -> float:
    _finite_tensor(logits, label)
    values = logits.float()
    probabilities = torch.softmax(values, dim=-1)
    entropy = float((-(probabilities * torch.log_softmax(values, dim=-1))).sum().item())
    if not math.isfinite(entropy):
        raise FloatingPointError(f"{label} entropy is non-finite")
    return entropy


def evaluate_prefill(
    student: nn.Module,
    prompts: Sequence[EvalPrompt],
    teacher_source: LiveTeacher | EvalOracle,
) -> EvalReport:
    """Evaluate all fixed prompts against live or fully verified teacher targets."""

    if not isinstance(student, nn.Module):
        raise TypeError("evaluate_prefill student must be torch.nn.Module")
    prompt_values = tuple(prompts)
    if not prompt_values or any(
        not isinstance(prompt, EvalPrompt) for prompt in prompt_values
    ):
        raise TypeError("evaluate_prefill prompts must be a nonempty EvalPrompt sequence")
    prompt_ids = tuple(prompt.prompt_id for prompt in prompt_values)
    if len(set(prompt_ids)) != len(prompt_ids):
        raise ValueError("evaluate_prefill prompt IDs contain duplicates")
    device = _model_device(student)
    final_norm, lm_head = _validate_frozen_vocabulary(student)
    config = getattr(student, "config", None)
    vocab_size = getattr(config, "vocab_size", None)
    context = getattr(config, "max_position_embeddings", None)
    if type(vocab_size) is not int or vocab_size <= 0:
        raise RuntimeError("student config has no valid vocabulary size")
    if type(context) is not int or context <= 1:
        raise RuntimeError("student config has no valid context size")
    targets = _targets_for_evaluation(prompt_values, teacher_source)

    metric_values: dict[str, list[float]] = {
        **{
            f"eval/hidden_layer_{index}_mse": []
            for index in range(1, HIDDEN_ALIGNMENT_COUNT + 1)
        },
        **{
            f"eval/hidden_layer_{index}_cosine_similarity": []
            for index in range(1, HIDDEN_ALIGNMENT_COUNT + 1)
        },
        "eval/final_output_mse": [],
        "eval/final_output_cosine_similarity": [],
        "eval/teacher_entropy": [],
        "eval/student_entropy": [],
        "eval/top1_agreement": [],
    }
    training_snapshot = _training_snapshot(student)
    student.eval()
    try:
        with torch.inference_mode():
            for prompt_index, (prompt, target) in enumerate(
                zip(prompt_values, targets, strict=True)
            ):
                token_count = len(prompt.token_ids)
                if token_count > context:
                    raise ValueError(
                        f"eval prompt {prompt.prompt_id} exceeds student context"
                    )
                input_ids = torch.tensor(
                    prompt.token_ids, dtype=torch.int64, device=device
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
                    raise TypeError("student prefill must return StudentForward")
                teacher_hidden = tuple(
                    hidden.to(device=device, non_blocking=False)
                    for hidden in target.router_inputs
                )
                teacher_final = target.final_output.to(device=device, non_blocking=False)
                for index, (student_hidden, expected_hidden) in enumerate(
                    zip(output.router_inputs, teacher_hidden, strict=True), start=1
                ):
                    mse, cosine = _slot_metrics(
                        student_hidden,
                        expected_hidden,
                        f"hidden layer {index}",
                    )
                    metric_values[f"eval/hidden_layer_{index}_mse"].append(mse)
                    metric_values[
                        f"eval/hidden_layer_{index}_cosine_similarity"
                    ].append(cosine)
                final_mse, final_cosine = _slot_metrics(
                    output.final_output, teacher_final, "final output"
                )
                metric_values["eval/final_output_mse"].append(final_mse)
                metric_values["eval/final_output_cosine_similarity"].append(
                    final_cosine
                )
                if isinstance(teacher_source, EvalOracle):
                    teacher_logits = teacher_source.terminal_logits[
                        prompt_index
                    ].to(device=device, non_blocking=False).unsqueeze(0)
                else:
                    teacher_logits = lm_head(final_norm(teacher_final[-1:]))
                student_logits = lm_head(final_norm(output.final_output[-1:]))
                expected_logit_shape = (1, vocab_size)
                if (
                    tuple(teacher_logits.shape) != expected_logit_shape
                    or tuple(student_logits.shape) != expected_logit_shape
                ):
                    raise RuntimeError(
                        "eval frozen LM head shape drift: expected "
                        f"{expected_logit_shape}, got teacher "
                        f"{tuple(teacher_logits.shape)} and student "
                        f"{tuple(student_logits.shape)}"
                    )
                teacher_entropy = _entropy(teacher_logits[0], "teacher logits")
                student_entropy = _entropy(student_logits[0], "student logits")
                teacher_top1 = int(torch.argmax(teacher_logits[0]).item())
                student_top1 = int(torch.argmax(student_logits[0]).item())
                metric_values["eval/teacher_entropy"].append(teacher_entropy)
                metric_values["eval/student_entropy"].append(student_entropy)
                metric_values["eval/top1_agreement"].append(
                    float(teacher_top1 == student_top1)
                )
    finally:
        _restore_training_snapshot(training_snapshot)

    metrics = {
        name: float(sum(values) / len(values))
        for name, values in metric_values.items()
    }
    metrics["eval/non_finite_count"] = 0.0
    return EvalReport(metrics=metrics, prompt_ids=prompt_ids, prompt_count=len(prompt_ids))


__all__ = [
    "EVAL_ORACLE_SCHEMA_VERSION",
    "EVAL_ORACLE_SIDECAR_SCHEMA_VERSION",
    "EvalOracle",
    "EvalOracleManifest",
    "EvalPrompt",
    "EvalReport",
    "FrozenTeacherProjector",
    "LiveTeacher",
    "evaluate_prefill",
    "eval_oracle_sidecar_path",
    "load_fixed_prompts",
    "materialize_eval_oracle",
    "recover_eval_oracle_manifest",
    "render_official_generation_prompt",
    "verify_eval_oracle",
]
