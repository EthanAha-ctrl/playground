#!/usr/bin/env python3
"""Phase 2 complete-trajectory replay, BF16 publication, and eval oracle."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import re
import stat
import struct
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import Any, ContextManager, Protocol, runtime_checkable

import torch
from torch import Tensor, nn

from evaluate_ling_student import (
    EvalOracleManifest,
    FrozenTeacherProjector,
    eval_oracle_sidecar_path,
    load_fixed_prompts,
    materialize_eval_oracle,
    recover_eval_oracle_manifest,
    verify_eval_oracle,
)
from ling_checkpoint import Boundary, load_checkpoint_strict
from ling_contract import (
    Provenance,
    RunContext,
    TrainingCursor,
    build_provenance,
    validate_runtime,
)
from ling_data import (
    DeferredLongRow,
    LogicalConversation,
    render_training_row,
    verify_deferred_manifest,
)
from ling_loss import TeacherTargets
from ling_targets import (
    BF16TrajectoryRecord,
    OrderedTargetWriter,
    PublishedShard,
    TARGET_MANIFEST_NAME,
    VerifiedManifest,
    verify_target_manifest,
)
from ling_student import LingStudentConfig, _RMSNorm
from ling_teacher import LingTeacher
from ling_teacher_selection import require_selected_teacher_mode


DEFERRED_MANIFEST_NAME = "deferred-long.json"
PHASE2_TARGET_DIRECTORY = "targets"
EVAL_ORACLE_NAME = "eval-oracle.safetensors"
PHASE2_COMPLETION_RECEIPT_NAME = "phase2-completion.json"
EVAL_PROMPT_COUNT = 100
PHASE2_RECEIPT_SCHEMA_VERSION = 2
_TOKEN_PACKER = struct.Struct("<q")
_SHA256 = re.compile(r"[0-9a-f]{64}", flags=re.ASCII)


@dataclasses.dataclass(frozen=True)
class _TeacherRequest:
    token_ids: tuple[int, ...]


@runtime_checkable
class Phase2Runtime(Protocol):
    """Explicit Phase 2 effects; tests inject fakes without weakening production checks."""

    def load_checkpoint(self, path: Path, expected: Provenance) -> object: ...

    def load_tokenizer(self, context: RunContext) -> object: ...

    def build_teacher_projector(
        self,
        context: RunContext,
        checkpoint: object,
    ) -> object: ...

    def open_teacher(self, context: RunContext) -> ContextManager[object]: ...

    def open_target_writer(
        self,
        directory: Path,
        provenance: Provenance,
    ) -> object: ...

    def verify_target_manifest(
        self,
        path: Path,
        provenance: Provenance,
        *,
        require_complete: bool,
    ) -> VerifiedManifest: ...

    def build_target_record(
        self,
        *,
        sequence_number: int,
        source_row: int,
        trajectory_id: str,
        conversation: LogicalConversation,
        teacher_target: object,
        provenance: Provenance,
    ) -> object: ...

    def load_eval_prompts(
        self,
        path: Path,
        tokenizer: object,
        *,
        expected_count: int,
    ) -> Sequence[object]: ...

    def publish_eval_oracle(
        self,
        teacher: object,
        prompts: Sequence[object],
        destination: Path,
        provenance: Provenance,
        *,
        teacher_projector: object,
    ) -> EvalOracleManifest: ...

    def verify_eval_oracle(
        self,
        manifest: EvalOracleManifest,
        *,
        expected_provenance: Provenance,
    ) -> object: ...

    def recover_eval_oracle_manifest(
        self,
        destination: Path,
        *,
        expected_prompt_ids: Sequence[str],
        expected_provenance: Provenance,
    ) -> EvalOracleManifest: ...


class ProductionPhase2Runtime:
    """Production bindings to the strict checkpoint/data/teacher/artifact APIs."""

    def load_checkpoint(self, path: Path, expected: Provenance) -> object:
        return load_checkpoint_strict(path, expected)

    def load_tokenizer(self, context: RunContext) -> object:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(
            context.config.tokenizer.path,
            revision=context.config.tokenizer.revision,
            local_files_only=True,
            trust_remote_code=True,
        )

    def build_teacher_projector(
        self,
        context: RunContext,
        checkpoint: object,
    ) -> FrozenTeacherProjector:
        model = getattr(checkpoint, "model", None)
        if not isinstance(model, Mapping):
            raise TypeError("Phase 1 checkpoint model state must be a mapping")
        student_config = LingStudentConfig()
        if (
            context.config.student.hidden_size != student_config.hidden_size
            or context.config.student.vocab_size != student_config.vocab_size
        ):
            raise RuntimeError("Phase 1 frozen projector dimensions drifted from Ling")
        final_weight = self._checkpoint_projector_weight(
            model,
            "final_norm.weight",
            (student_config.hidden_size,),
        )
        head_weight = self._checkpoint_projector_weight(
            model,
            "lm_head.weight",
            (student_config.vocab_size, student_config.hidden_size),
        )
        final_norm = _RMSNorm(
            student_config.hidden_size,
            student_config.rms_norm_eps,
            torch.bfloat16,
        )
        final_norm.weight = nn.Parameter(
            final_weight.detach().clone().contiguous(),
            requires_grad=False,
        )
        lm_head = nn.Linear(
            student_config.hidden_size,
            student_config.vocab_size,
            bias=False,
            dtype=torch.bfloat16,
            device="meta",
        )
        lm_head.weight = nn.Parameter(
            head_weight.detach().clone().contiguous(),
            requires_grad=False,
        )
        final_norm.eval()
        lm_head.eval()
        return FrozenTeacherProjector(final_norm=final_norm, lm_head=lm_head)

    @staticmethod
    def _checkpoint_projector_weight(
        model: Mapping[str, object],
        key: str,
        shape: tuple[int, ...],
    ) -> Tensor:
        value = model.get(key)
        if not isinstance(value, Tensor):
            raise TypeError(f"Phase 1 checkpoint is missing tensor {key}")
        if (
            value.dtype is not torch.bfloat16
            or value.device.type != "cpu"
            or tuple(value.shape) != shape
            or value.requires_grad
            or not value.is_contiguous()
        ):
            raise RuntimeError(
                f"Phase 1 checkpoint frozen projector tensor {key} has invalid "
                f"dtype/device/shape/storage: {value.dtype}/{value.device}/"
                f"{tuple(value.shape)}/contiguous={value.is_contiguous()}"
            )
        if not bool(torch.isfinite(value).all().item()):
            raise FloatingPointError(
                f"Phase 1 checkpoint frozen projector tensor {key} is non-finite"
            )
        return value

    def open_teacher(self, context: RunContext) -> ContextManager[object]:
        return LingTeacher(
            context.config,
            mode=require_selected_teacher_mode(context.config),
            max_request_tokens=context.config.schedule.deferred_max_tokens,
        )

    def open_target_writer(
        self,
        directory: Path,
        provenance: Provenance,
    ) -> OrderedTargetWriter:
        return OrderedTargetWriter(directory, provenance, max_pending=1)

    def verify_target_manifest(
        self,
        path: Path,
        provenance: Provenance,
        *,
        require_complete: bool,
    ) -> VerifiedManifest:
        return verify_target_manifest(
            path,
            provenance,
            require_complete=require_complete,
        )

    def build_target_record(
        self,
        *,
        sequence_number: int,
        source_row: int,
        trajectory_id: str,
        conversation: LogicalConversation,
        teacher_target: object,
        provenance: Provenance,
    ) -> BF16TrajectoryRecord:
        if not isinstance(teacher_target, TeacherTargets):
            raise TypeError("Phase 2 teacher output must be TeacherTargets")
        token_ids = teacher_target.token_ids
        if (
            not isinstance(token_ids, torch.Tensor)
            or token_ids.dtype is not torch.int64
            or token_ids.device.type != "cpu"
            or token_ids.ndim != 1
            or tuple(token_ids.tolist()) != conversation.input_ids
        ):
            raise RuntimeError("Phase 2 teacher token identity/order mismatch")
        return BF16TrajectoryRecord(
            sequence_number=sequence_number,
            source_row=source_row,
            trajectory_id=trajectory_id,
            token_ids=token_ids.detach().clone().contiguous(),
            positions=torch.arange(conversation.token_count, dtype=torch.int64),
            valid_mask=torch.tensor(conversation.valid_mask, dtype=torch.bool),
            eligible_mask=torch.tensor(conversation.eligible_mask, dtype=torch.bool),
            hidden=tuple(teacher_target.router_inputs),
            final_output=teacher_target.final_output,
            provenance=provenance,
        )

    def load_eval_prompts(
        self,
        path: Path,
        tokenizer: object,
        *,
        expected_count: int,
    ) -> Sequence[object]:
        return load_fixed_prompts(path, tokenizer, expected_count=expected_count)

    def publish_eval_oracle(
        self,
        teacher: object,
        prompts: Sequence[object],
        destination: Path,
        provenance: Provenance,
        *,
        teacher_projector: object,
    ) -> EvalOracleManifest:
        if not isinstance(teacher, LingTeacher):
            raise TypeError("production Phase 2 oracle requires LingTeacher")
        if not isinstance(teacher_projector, FrozenTeacherProjector):
            raise TypeError("production Phase 2 oracle requires FrozenTeacherProjector")
        return materialize_eval_oracle(
            teacher,
            prompts,  # type: ignore[arg-type]
            destination,
            provenance,
            teacher_projector=teacher_projector,
        )

    def verify_eval_oracle(
        self,
        manifest: EvalOracleManifest,
        *,
        expected_provenance: Provenance,
    ) -> object:
        return verify_eval_oracle(
            manifest,
            expected_provenance=expected_provenance,
        )

    def recover_eval_oracle_manifest(
        self,
        destination: Path,
        *,
        expected_prompt_ids: Sequence[str],
        expected_provenance: Provenance,
    ) -> EvalOracleManifest:
        return recover_eval_oracle_manifest(
            destination,
            expected_prompt_ids=expected_prompt_ids,
            expected_provenance=expected_provenance,
        )


@dataclasses.dataclass(frozen=True)
class Phase2CompletionReceipt:
    path: Path
    provenance: Provenance
    target_manifest_path: Path
    target_manifest_digest: str
    target_shard_count: int
    target_trajectory_ids: tuple[str, ...]
    oracle_manifest: EvalOracleManifest
    digest: str

    def __post_init__(self) -> None:
        path = Path(self.path)
        target_path = Path(self.target_manifest_path)
        if not path.is_absolute() or not target_path.is_absolute():
            raise ValueError("Phase 2 completion receipt paths must be absolute")
        if path.name != PHASE2_COMPLETION_RECEIPT_NAME:
            raise ValueError("Phase 2 completion receipt filename drift")
        if target_path != path.parent / PHASE2_TARGET_DIRECTORY / TARGET_MANIFEST_NAME:
            raise ValueError("Phase 2 completion receipt target manifest path drift")
        if self.oracle_manifest.path != path.parent / EVAL_ORACLE_NAME:
            raise ValueError("Phase 2 completion receipt eval oracle path drift")
        if self.oracle_manifest.sidecar_path != eval_oracle_sidecar_path(
            path.parent / EVAL_ORACLE_NAME
        ):
            raise ValueError("Phase 2 completion receipt eval oracle sidecar path drift")
        if not isinstance(self.provenance, Provenance) or not _same_provenance(
            self.provenance,
            self.oracle_manifest.provenance,
        ):
            raise RuntimeError("Phase 2 completion receipt provenance mismatch")
        for label, value in (
            ("target manifest digest", self.target_manifest_digest),
            ("receipt digest", self.digest),
        ):
            if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
                raise ValueError(f"Phase 2 completion {label} is invalid")
        if (
            isinstance(self.target_shard_count, bool)
            or not isinstance(self.target_shard_count, int)
            or self.target_shard_count <= 0
        ):
            raise ValueError("Phase 2 completion target_shard_count must be positive")
        trajectory_ids = tuple(self.target_trajectory_ids)
        if (
            len(trajectory_ids) != self.target_shard_count
            or len(set(trajectory_ids)) != len(trajectory_ids)
            or any(not isinstance(value, str) or not value for value in trajectory_ids)
        ):
            raise ValueError("Phase 2 completion trajectory identity list is invalid")
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "target_manifest_path", target_path)
        object.__setattr__(self, "target_trajectory_ids", trajectory_ids)


@dataclasses.dataclass(frozen=True)
class Phase2Result:
    actual_phase1_tokens: int
    threshold: int
    materialized_tokens: int
    trajectory_ids: tuple[str, ...]
    source_rows: tuple[int, ...]
    target_manifest: VerifiedManifest
    eval_oracle: EvalOracleManifest
    completion_receipt: Phase2CompletionReceipt

    def __post_init__(self) -> None:
        for label, value in (
            ("actual_phase1_tokens", self.actual_phase1_tokens),
            ("threshold", self.threshold),
            ("materialized_tokens", self.materialized_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"Phase2Result {label} must be a positive integer")
        if self.threshold != (self.actual_phase1_tokens + 5) // 6:
            raise RuntimeError("Phase2Result threshold is not ceil(A/6)")
        if self.materialized_tokens < self.threshold:
            raise RuntimeError("Phase2Result materialized token count is below threshold")
        if len(self.trajectory_ids) != len(self.source_rows):
            raise RuntimeError("Phase2Result trajectory/source row counts differ")
        if len(self.trajectory_ids) != len(self.target_manifest.shards):
            raise RuntimeError("Phase2Result trajectory/manifest counts differ")
        if self.target_manifest.status != "complete":
            raise RuntimeError("Phase2Result target manifest must be complete")
        if tuple(shard.trajectory_id for shard in self.target_manifest.shards) != (
            self.trajectory_ids
        ):
            raise RuntimeError("Phase2Result trajectory IDs differ from target manifest")
        if tuple(shard.source_row for shard in self.target_manifest.shards) != self.source_rows:
            raise RuntimeError("Phase2Result source rows differ from target manifest")
        if sum(shard.eligible_count for shard in self.target_manifest.shards) != (
            self.materialized_tokens
        ):
            raise RuntimeError("Phase2Result token count differs from target manifest")
        if not isinstance(self.eval_oracle, EvalOracleManifest):
            raise TypeError("Phase2Result eval oracle must be EvalOracleManifest")
        if not isinstance(self.completion_receipt, Phase2CompletionReceipt):
            raise TypeError(
                "Phase2Result completion receipt must be Phase2CompletionReceipt"
            )
        if self.completion_receipt.target_manifest_digest != self.target_manifest.digest:
            raise RuntimeError("Phase2Result receipt/target manifest digest mismatch")
        if self.completion_receipt.oracle_manifest != self.eval_oracle:
            raise RuntimeError("Phase2Result receipt/eval oracle identity mismatch")


def _same_provenance(left: Provenance, right: Provenance) -> bool:
    return left.digest == right.digest and left.payload == right.payload


def _jsonable(value: object) -> object:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(child) for child in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _canonical_bytes(payload: object) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _absolute_without_symlinks(path: Path, label: str) -> Path:
    absolute = Path(path).absolute()
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current /= component
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            break
        except OSError as error:
            raise RuntimeError(f"failed to inspect {label} path {current}: {error}") from error
        if stat.S_ISLNK(metadata.st_mode):
            raise RuntimeError(f"{label} contains a symlink component: {current}")
    return absolute


def _artifact_present(path: Path, label: str) -> bool:
    path = _absolute_without_symlinks(path, label)
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as error:
        raise RuntimeError(f"failed to inspect {label} {path}: {error}") from error
    if stat.S_ISLNK(metadata.st_mode):
        raise RuntimeError(f"{label} is a symlink: {path}")
    return True


def _phase1_actual_tokens(checkpoint: object) -> int:
    cursor = getattr(checkpoint, "cursor", None)
    if not isinstance(cursor, TrainingCursor):
        raise TypeError("Phase 1 checkpoint has no exact TrainingCursor")
    if (
        cursor.phase != "phase1"
        or cursor.epoch_index != 2
        or cursor.physical_row != -1
        or cursor.target_shard_index != -1
    ):
        raise RuntimeError(
            "Phase 2 requires the complete Phase 1 cursor "
            "(phase1, epoch_index=2, physical_row=-1, target_shard_index=-1)"
        )
    actual = cursor.phase_eligible_tokens
    if isinstance(actual, bool) or not isinstance(actual, int) or actual <= 0:
        raise RuntimeError("complete Phase 1 eligible-token count must be positive")
    if cursor.global_eligible_tokens != actual:
        raise RuntimeError(
            "complete Phase 1 global and phase eligible-token counts must match"
        )
    boundary = getattr(checkpoint, "publication_boundary", None)
    if not isinstance(boundary, Boundary) or "phase_complete" not in boundary.kind.split(
        "+"
    ):
        raise RuntimeError(
            "Phase 1 publication boundary must contain phase_complete"
        )
    if (
        boundary.global_tokens != cursor.global_eligible_tokens
        or boundary.optimizer_steps != cursor.optimizer_steps
    ):
        raise RuntimeError("Phase 1 publication boundary does not match its cursor")
    return actual


def _token_digest(token_ids: Sequence[int]) -> str:
    digest = hashlib.sha256()
    try:
        for token_id in token_ids:
            digest.update(_TOKEN_PACKER.pack(token_id))
    except (TypeError, ValueError, struct.error) as error:
        raise RuntimeError(f"failed hashing replayed token IDs: {error}") from error
    return digest.hexdigest()


def _replayed_metadata(conversation: LogicalConversation) -> DeferredLongRow:
    return DeferredLongRow(
        physical_row=conversation.physical_row,
        token_count=conversation.token_count,
        eligible_count=conversation.eligible_count,
        token_digest=_token_digest(conversation.input_ids),
        mask_digest=hashlib.sha256(bytes(conversation.eligible_mask)).hexdigest(),
    )


def _iter_deferred_conversations(
    corpus_path: Path,
    tokenizer: object,
    expected_rows: Sequence[DeferredLongRow],
) -> Generator[tuple[DeferredLongRow, LogicalConversation], None, None]:
    corpus_path = _absolute_without_symlinks(corpus_path, "structured corpus")
    if not corpus_path.is_file():
        raise FileNotFoundError(f"structured corpus is missing or unsafe: {corpus_path}")
    rows = tuple(expected_rows)
    next_index = 0
    try:
        with corpus_path.open("r", encoding="utf-8") as handle:
            for physical_row, line in enumerate(handle):
                if next_index >= len(rows):
                    break
                expected = rows[next_index]
                if physical_row < expected.physical_row:
                    continue
                if physical_row > expected.physical_row:
                    raise RuntimeError(
                        f"structured corpus skipped deferred physical row {expected.physical_row}"
                    )
                if not line.endswith("\n"):
                    raise RuntimeError(
                        f"structured JSONL deferred row {physical_row} lacks a newline terminator"
                    )
                try:
                    row_object = json.loads(line)
                except json.JSONDecodeError as error:
                    raise RuntimeError(
                        f"invalid structured JSON at {corpus_path}:{physical_row + 1}"
                    ) from error
                rendered = render_training_row(
                    tokenizer,
                    row_object,
                    physical_row=physical_row,
                )
                if not isinstance(rendered, LogicalConversation):
                    raise RuntimeError(
                        f"deferred row mismatch at physical row {physical_row}: "
                        f"rerendered as {rendered!r}"
                    )
                actual = _replayed_metadata(rendered)
                if actual != expected:
                    raise RuntimeError(
                        f"deferred row mismatch at physical row {physical_row}: "
                        f"expected {expected!r}, got {actual!r}"
                    )
                next_index += 1
                yield expected, rendered
    except (OSError, UnicodeDecodeError) as error:
        raise RuntimeError(f"failed replaying structured corpus {corpus_path}: {error}") from error
    if next_index != len(rows):
        missing = rows[next_index].physical_row
        raise RuntimeError(
            f"structured corpus ended before deferred physical row {missing}"
        )


def _trajectory_id(source_row: int) -> str:
    return f"phase2-row-{source_row:012d}"


def _validate_manifest(manifest: object, context: RunContext) -> VerifiedManifest:
    if not isinstance(manifest, VerifiedManifest):
        raise TypeError("Phase 2 target verifier must return VerifiedManifest")
    if not _same_provenance(manifest.provenance, context.provenance):
        raise RuntimeError("Phase 2 target manifest provenance mismatch")
    return manifest


def _validate_prefix_shard(
    shard: object,
    expected: DeferredLongRow,
    sequence_number: int,
) -> PublishedShard:
    if not isinstance(shard, PublishedShard):
        raise TypeError("Phase 2 target prefix contains a non-PublishedShard value")
    expected_id = _trajectory_id(expected.physical_row)
    if (
        shard.sequence_number != sequence_number
        or shard.source_row != expected.physical_row
        or shard.trajectory_id != expected_id
        or shard.token_count != expected.token_count
        or shard.eligible_count != expected.eligible_count
    ):
        raise RuntimeError(
            "Phase 2 resume manifest is not the continuous deferred prefix at "
            f"sequence {sequence_number}"
        )
    return shard


def _receipt_body(
    *,
    provenance: Provenance,
    target_manifest: VerifiedManifest,
    oracle_manifest: EvalOracleManifest,
) -> dict[str, object]:
    if target_manifest.status != "complete":
        raise RuntimeError("Phase 2 completion receipt requires a complete target manifest")
    if not _same_provenance(target_manifest.provenance, provenance) or not _same_provenance(
        oracle_manifest.provenance,
        provenance,
    ):
        raise RuntimeError("Phase 2 completion receipt artifact provenance mismatch")
    payload = _jsonable(provenance.payload)
    if not isinstance(payload, dict):
        raise RuntimeError("Phase 2 completion provenance payload must be an object")
    return {
        "schema_version": PHASE2_RECEIPT_SCHEMA_VERSION,
        "provenance": {"payload": payload, "digest": provenance.digest},
        "target_manifest": {
            "path": f"{PHASE2_TARGET_DIRECTORY}/{TARGET_MANIFEST_NAME}",
            "digest": target_manifest.digest,
            "shard_count": len(target_manifest.shards),
            "trajectory_ids": [
                shard.trajectory_id for shard in target_manifest.shards
            ],
        },
        "eval_oracle": {
            "path": EVAL_ORACLE_NAME,
            "sidecar_path": oracle_manifest.sidecar_path.name,
            "data_digest": oracle_manifest.digest,
            "sidecar_digest": oracle_manifest.sidecar_digest,
            "prompt_ids": list(oracle_manifest.prompt_ids),
        },
    }


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as error:
        raise RuntimeError(
            f"failed to fsync Phase 2 completion directory {path}: {error}"
        ) from error


def _publish_phase2_completion_receipt(
    path: Path,
    *,
    provenance: Provenance,
    target_manifest: VerifiedManifest,
    oracle_manifest: EvalOracleManifest,
) -> Phase2CompletionReceipt:
    path = _absolute_without_symlinks(path, "Phase 2 completion receipt")
    temporary = path.with_name(path.name + ".tmp")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Phase 2 completion receipt already exists: {path}")
    has_temporary = _artifact_present(
        temporary, "Phase 2 completion receipt temporary"
    )
    if not path.parent.is_dir():
        raise FileNotFoundError(
            f"Phase 2 completion receipt directory is missing: {path.parent}"
        )
    body = _receipt_body(
        provenance=provenance,
        target_manifest=target_manifest,
        oracle_manifest=oracle_manifest,
    )
    digest = hashlib.sha256(_canonical_bytes(body)).hexdigest()
    encoded = _canonical_bytes({**body, "digest": digest}) + b"\n"
    try:
        if has_temporary:
            if temporary.read_bytes() != encoded:
                raise RuntimeError(
                    "Phase 2 completion receipt temporary content is inconsistent"
                )
            _fsync_directory(path.parent)
        else:
            with temporary.open("xb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
        os.link(temporary, path, follow_symlinks=False)
        _fsync_directory(path.parent)
        os.unlink(temporary)
        _fsync_directory(path.parent)
    except OSError as error:
        raise RuntimeError(
            f"failed publishing Phase 2 completion receipt {path}: {error}"
        ) from error
    return Phase2CompletionReceipt(
        path=path,
        provenance=provenance,
        target_manifest_path=target_manifest.manifest_path,
        target_manifest_digest=target_manifest.digest,
        target_shard_count=len(target_manifest.shards),
        target_trajectory_ids=tuple(
            shard.trajectory_id for shard in target_manifest.shards
        ),
        oracle_manifest=oracle_manifest,
        digest=digest,
    )


def verify_phase2_completion_receipt(
    path: Path,
    *,
    expected_provenance: Provenance,
    target_manifest: VerifiedManifest,
) -> Phase2CompletionReceipt:
    """Load the persisted oracle trust root and bind it to one verified target manifest."""

    if not isinstance(expected_provenance, Provenance):
        raise TypeError("expected Phase 2 completion provenance must be Provenance")
    if not isinstance(target_manifest, VerifiedManifest):
        raise TypeError("Phase 2 completion target manifest must be VerifiedManifest")
    if target_manifest.status != "complete":
        raise RuntimeError("Phase 2 completion receipt requires complete target manifest")
    path = _absolute_without_symlinks(path, "Phase 2 completion receipt")
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(
            f"stale Phase 2 completion receipt temporary exists: {temporary}"
        )
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(
            f"Phase 2 completion receipt is missing or unsafe: {path}"
        )
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"failed parsing Phase 2 completion receipt {path}: {error}"
        ) from error
    top_keys = {
        "schema_version",
        "provenance",
        "target_manifest",
        "eval_oracle",
        "digest",
    }
    if not isinstance(payload, dict) or set(payload) != top_keys:
        raise RuntimeError("Phase 2 completion receipt top-level schema is invalid")
    if (
        type(payload["schema_version"]) is not int
        or payload["schema_version"] != PHASE2_RECEIPT_SCHEMA_VERSION
    ):
        raise RuntimeError("Phase 2 completion receipt schema version is unsupported")
    provenance_payload = payload["provenance"]
    if not isinstance(provenance_payload, dict) or set(provenance_payload) != {
        "payload",
        "digest",
    }:
        raise RuntimeError("Phase 2 completion receipt provenance schema is invalid")
    try:
        provenance = Provenance(
            payload=provenance_payload["payload"],
            digest=provenance_payload["digest"],
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise RuntimeError(
            f"Phase 2 completion receipt provenance is invalid: {error}"
        ) from error
    if not _same_provenance(provenance, expected_provenance):
        raise RuntimeError("Phase 2 completion receipt provenance mismatch")
    target_payload = payload["target_manifest"]
    target_keys = {"path", "digest", "shard_count", "trajectory_ids"}
    if not isinstance(target_payload, dict) or set(target_payload) != target_keys:
        raise RuntimeError("Phase 2 completion target manifest schema is invalid")
    oracle_payload = payload["eval_oracle"]
    oracle_keys = {
        "path",
        "sidecar_path",
        "data_digest",
        "sidecar_digest",
        "prompt_ids",
    }
    if not isinstance(oracle_payload, dict) or set(oracle_payload) != oracle_keys:
        raise RuntimeError("Phase 2 completion eval oracle schema is invalid")
    if target_payload["path"] != f"{PHASE2_TARGET_DIRECTORY}/{TARGET_MANIFEST_NAME}":
        raise RuntimeError("Phase 2 completion target manifest path identity mismatch")
    if oracle_payload["path"] != EVAL_ORACLE_NAME:
        raise RuntimeError("Phase 2 completion eval oracle path identity mismatch")
    expected_sidecar_name = eval_oracle_sidecar_path(
        path.parent / EVAL_ORACLE_NAME
    ).name
    if oracle_payload["sidecar_path"] != expected_sidecar_name:
        raise RuntimeError(
            "Phase 2 completion eval oracle sidecar path identity mismatch"
        )
    body = {key: payload[key] for key in top_keys if key != "digest"}
    digest = payload["digest"]
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise RuntimeError("Phase 2 completion receipt digest is invalid")
    expected_digest = hashlib.sha256(_canonical_bytes(body)).hexdigest()
    if digest != expected_digest:
        raise RuntimeError("Phase 2 completion receipt content digest mismatch")
    target_digest = target_payload["digest"]
    target_shard_count = target_payload["shard_count"]
    target_trajectory_ids = target_payload["trajectory_ids"]
    if (
        not isinstance(target_digest, str)
        or _SHA256.fullmatch(target_digest) is None
        or type(target_shard_count) is not int
        or not isinstance(target_trajectory_ids, list)
        or any(not isinstance(value, str) for value in target_trajectory_ids)
    ):
        raise RuntimeError("Phase 2 completion target manifest identity is invalid")
    actual_trajectory_ids = tuple(
        shard.trajectory_id for shard in target_manifest.shards
    )
    if (
        target_manifest.manifest_path
        != path.parent / PHASE2_TARGET_DIRECTORY / TARGET_MANIFEST_NAME
        or target_manifest.digest != target_digest
        or len(target_manifest.shards) != target_shard_count
        or actual_trajectory_ids != tuple(target_trajectory_ids)
    ):
        raise RuntimeError("Phase 2 completion target manifest identity mismatch")
    prompt_ids = oracle_payload["prompt_ids"]
    oracle_digest = oracle_payload["data_digest"]
    oracle_sidecar_digest = oracle_payload["sidecar_digest"]
    if (
        not isinstance(prompt_ids, list)
        or not prompt_ids
        or any(not isinstance(value, str) for value in prompt_ids)
        or not isinstance(oracle_digest, str)
        or _SHA256.fullmatch(oracle_digest) is None
        or not isinstance(oracle_sidecar_digest, str)
        or _SHA256.fullmatch(oracle_sidecar_digest) is None
    ):
        raise RuntimeError("Phase 2 completion eval oracle identity is invalid")
    try:
        oracle_manifest = EvalOracleManifest(
            path=path.parent / EVAL_ORACLE_NAME,
            prompt_ids=tuple(prompt_ids),
            provenance=provenance,
            digest=oracle_digest,
            sidecar_path=path.parent / expected_sidecar_name,
            sidecar_digest=oracle_sidecar_digest,
        )
        return Phase2CompletionReceipt(
            path=path,
            provenance=provenance,
            target_manifest_path=target_manifest.manifest_path,
            target_manifest_digest=target_digest,
            target_shard_count=target_shard_count,
            target_trajectory_ids=tuple(target_trajectory_ids),
            oracle_manifest=oracle_manifest,
            digest=digest,
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise RuntimeError(
            f"Phase 2 completion receipt values are invalid: {error}"
        ) from error


def _prompt_ids(prompts: Sequence[object]) -> tuple[str, ...]:
    values = tuple(prompts)
    if len(values) != EVAL_PROMPT_COUNT:
        raise RuntimeError(
            f"Phase 2 eval prompt count drift: expected {EVAL_PROMPT_COUNT}, got {len(values)}"
        )
    identifiers = tuple(getattr(prompt, "prompt_id", None) for prompt in values)
    if any(not isinstance(identifier, str) for identifier in identifiers):
        raise TypeError("Phase 2 eval prompts must expose text prompt_id values")
    if len(set(identifiers)) != len(identifiers):
        raise RuntimeError("Phase 2 eval prompt IDs contain duplicates")
    return identifiers  # type: ignore[return-value]


def _validate_oracle_manifest(
    manifest: object,
    *,
    destination: Path,
    prompt_ids: tuple[str, ...],
    provenance: Provenance,
) -> EvalOracleManifest:
    if not isinstance(manifest, EvalOracleManifest):
        raise TypeError("Phase 2 oracle publisher must return EvalOracleManifest")
    if manifest.path != destination or manifest.prompt_ids != prompt_ids:
        raise RuntimeError("Phase 2 eval oracle path/prompt identity drift")
    if not _same_provenance(manifest.provenance, provenance):
        raise RuntimeError("Phase 2 eval oracle provenance mismatch")
    return manifest


def _publish_new_oracle(
    *,
    runtime: Phase2Runtime,
    context: RunContext,
    tokenizer: object,
    teacher: object | None,
    acquire_teacher: Any,
    teacher_projector: object,
    destination: Path,
) -> EvalOracleManifest:
    prompts = tuple(
        runtime.load_eval_prompts(
            context.config.paths.eval_prompts,
            tokenizer,
            expected_count=EVAL_PROMPT_COUNT,
        )
    )
    prompt_ids = _prompt_ids(prompts)
    if teacher is None:
        teacher = acquire_teacher()
    manifest = runtime.publish_eval_oracle(
        teacher,
        prompts,
        destination,
        context.provenance,
        teacher_projector=teacher_projector,
    )
    validated = _validate_oracle_manifest(
        manifest,
        destination=destination,
        prompt_ids=prompt_ids,
        provenance=context.provenance,
    )
    oracle = runtime.verify_eval_oracle(
        validated,
        expected_provenance=context.provenance,
    )
    prompt_count = getattr(oracle, "prompt_count", None)
    if prompt_count != EVAL_PROMPT_COUNT:
        raise RuntimeError(
            f"verified eval oracle prompt count drift: expected {EVAL_PROMPT_COUNT}, "
            f"got {prompt_count!r}"
        )
    return validated


def _recover_persisted_oracle(
    *,
    runtime: Phase2Runtime,
    context: RunContext,
    tokenizer: object,
    destination: Path,
) -> EvalOracleManifest:
    prompts = tuple(
        runtime.load_eval_prompts(
            context.config.paths.eval_prompts,
            tokenizer,
            expected_count=EVAL_PROMPT_COUNT,
        )
    )
    prompt_ids = _prompt_ids(prompts)
    manifest = runtime.recover_eval_oracle_manifest(
        destination,
        expected_prompt_ids=prompt_ids,
        expected_provenance=context.provenance,
    )
    validated = _validate_oracle_manifest(
        manifest,
        destination=destination,
        prompt_ids=prompt_ids,
        provenance=context.provenance,
    )
    oracle = runtime.verify_eval_oracle(
        validated,
        expected_provenance=context.provenance,
    )
    prompt_count = getattr(oracle, "prompt_count", None)
    if prompt_count != EVAL_PROMPT_COUNT:
        raise RuntimeError(
            f"verified eval oracle prompt count drift: expected {EVAL_PROMPT_COUNT}, "
            f"got {prompt_count!r}"
        )
    return validated


def _verify_receipt_oracle(
    *,
    runtime: Phase2Runtime,
    context: RunContext,
    tokenizer: object,
    receipt: Phase2CompletionReceipt,
) -> EvalOracleManifest:
    prompts = tuple(
        runtime.load_eval_prompts(
            context.config.paths.eval_prompts,
            tokenizer,
            expected_count=EVAL_PROMPT_COUNT,
        )
    )
    prompt_ids = _prompt_ids(prompts)
    manifest = receipt.oracle_manifest
    if manifest.prompt_ids != prompt_ids:
        raise RuntimeError(
            "Phase 2 completion receipt prompt IDs differ from fixed eval prompts"
        )
    validated = _validate_oracle_manifest(
        manifest,
        destination=context.run_dir.absolute() / EVAL_ORACLE_NAME,
        prompt_ids=prompt_ids,
        provenance=context.provenance,
    )
    oracle = runtime.verify_eval_oracle(
        validated,
        expected_provenance=context.provenance,
    )
    prompt_count = getattr(oracle, "prompt_count", None)
    if prompt_count != EVAL_PROMPT_COUNT:
        raise RuntimeError(
            f"verified eval oracle prompt count drift: expected {EVAL_PROMPT_COUNT}, "
            f"got {prompt_count!r}"
        )
    return validated


def _abort_loudly(writer: object, error: BaseException) -> None:
    abort = getattr(writer, "abort", None)
    if not callable(abort):
        raise RuntimeError("Phase 2 target writer has no callable abort method") from error
    try:
        abort(error)
    except BaseException as abort_error:
        raise RuntimeError(
            f"Phase 2 failed with {error!r}, and target writer abort also failed"
        ) from abort_error


def run_phase2(
    context: RunContext,
    phase1_checkpoint: Path,
    *,
    resume_manifest: Path | None,
    runtime: Phase2Runtime | None = None,
) -> Phase2Result:
    """Materialize the smallest complete deferred prefix crossing ``ceil(A/6)``."""

    if not isinstance(context, RunContext):
        raise TypeError("run_phase2 requires RunContext")
    if runtime is None or isinstance(runtime, ProductionPhase2Runtime):
        validate_runtime(context.config, require_cuda=True)
        current_provenance = build_provenance(context.config)
        if not _same_provenance(current_provenance, context.provenance):
            raise RuntimeError(
                "Phase 2 context provenance drift: expected "
                f"{context.provenance.digest}, got {current_provenance.digest}"
            )
    selected_runtime: Phase2Runtime = (
        ProductionPhase2Runtime() if runtime is None else runtime
    )
    if not isinstance(selected_runtime, Phase2Runtime):
        raise TypeError("run_phase2 runtime does not implement the complete Phase2Runtime")
    schedule = context.config.schedule
    if (
        schedule.phase2_ratio_denominator != 6
        or schedule.complete_last_phase2_trajectory is not True
    ):
        raise RuntimeError("Phase 2 requires exact ceil(A/6) complete-trajectory policy")

    run_dir = _absolute_without_symlinks(context.run_dir, "Phase 2 run directory")
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Phase 2 run directory is missing or unsafe: {run_dir}")
    checkpoint_path = _absolute_without_symlinks(
        phase1_checkpoint,
        "Phase 1 checkpoint",
    )
    deferred_path = run_dir / DEFERRED_MANIFEST_NAME
    target_directory = run_dir / PHASE2_TARGET_DIRECTORY
    target_manifest_path = target_directory / TARGET_MANIFEST_NAME
    oracle_path = run_dir / EVAL_ORACLE_NAME
    oracle_sidecar = eval_oracle_sidecar_path(oracle_path)
    oracle_temporary = oracle_path.with_name(oracle_path.name + ".tmp")
    oracle_sidecar_temporary = oracle_sidecar.with_name(oracle_sidecar.name + ".tmp")
    receipt_path = run_dir / PHASE2_COMPLETION_RECEIPT_NAME
    receipt_temporary = receipt_path.with_name(receipt_path.name + ".tmp")

    checkpoint = selected_runtime.load_checkpoint(
        checkpoint_path,
        context.provenance,
    )
    actual_phase1_tokens = _phase1_actual_tokens(checkpoint)
    threshold = (actual_phase1_tokens + 5) // 6
    deferred = verify_deferred_manifest(deferred_path, context.provenance)
    tokenizer = selected_runtime.load_tokenizer(context)

    existing_manifest: VerifiedManifest | None = None
    existing_receipt: Phase2CompletionReceipt | None = None
    existing_oracle: EvalOracleManifest | None = None
    oracle_artifacts_present = False
    if resume_manifest is None:
        if target_manifest_path.exists() or target_manifest_path.is_symlink():
            raise FileExistsError(
                "existing Phase 2 target manifest requires explicit resume_manifest"
            )
        if _artifact_present(
            receipt_path, "fresh Phase 2 completion receipt"
        ) or _artifact_present(
            receipt_temporary, "fresh Phase 2 completion receipt temporary"
        ):
            raise FileExistsError(
                f"orphan Phase 2 completion receipt in fresh run: {receipt_path}"
            )
        oracle_artifacts = (
            oracle_path,
            oracle_temporary,
            oracle_sidecar,
            oracle_sidecar_temporary,
        )
        oracle_artifacts_present = any(
            _artifact_present(path, "fresh Phase 2 eval oracle artifact")
            for path in oracle_artifacts
        )
        if oracle_artifacts_present:
            raise FileExistsError(
                f"premature eval oracle collision in fresh run: {oracle_path}"
            )
    else:
        requested = _absolute_without_symlinks(
            resume_manifest,
            "Phase 2 resume manifest",
        )
        if requested != target_manifest_path:
            raise ValueError(
                f"Phase 2 resume manifest must be canonical {target_manifest_path}, "
                f"got {requested}"
            )
        existing_manifest = _validate_manifest(
            selected_runtime.verify_target_manifest(
                requested,
                context.provenance,
                require_complete=False,
            ),
            context,
        )
        oracle_artifacts_present = any(
            _artifact_present(path, "resumed Phase 2 eval oracle artifact")
            for path in (
                oracle_path,
                oracle_temporary,
                oracle_sidecar,
                oracle_sidecar_temporary,
            )
        )
        has_receipt = _artifact_present(
            receipt_path, "Phase 2 completion receipt"
        )
        has_receipt_temporary = _artifact_present(
            receipt_temporary, "Phase 2 completion receipt temporary"
        )
        if existing_manifest.status == "complete":
            if has_receipt:
                if not _artifact_present(
                    oracle_path, "completed Phase 2 eval oracle data"
                ) or not _artifact_present(
                    oracle_sidecar, "completed Phase 2 eval oracle sidecar"
                ):
                    raise RuntimeError(
                        "orphan completion receipt has no immutable eval oracle data+sidecar"
                    )
                existing_receipt = verify_phase2_completion_receipt(
                    receipt_path,
                    expected_provenance=context.provenance,
                    target_manifest=existing_manifest,
                )
            else:
                existing_oracle = _recover_persisted_oracle(
                    runtime=selected_runtime,
                    context=context,
                    tokenizer=tokenizer,
                    destination=oracle_path,
                )
        elif has_receipt or has_receipt_temporary:
            raise RuntimeError(
                "orphan completion receipt exists beside an in-progress target manifest"
            )
        elif oracle_artifacts_present and sum(
            shard.eligible_count for shard in existing_manifest.shards
        ) < threshold:
            raise RuntimeError(
                "eval oracle publication state exists before the Phase 2 target threshold"
            )

    teacher_projector: object | None = None
    manifest_status = "in_progress" if existing_manifest is None else existing_manifest.status
    if manifest_status != "complete":
        teacher_projector = selected_runtime.build_teacher_projector(
            context,
            checkpoint,
        )
        if teacher_projector is None:
            raise TypeError("Phase 2 runtime returned no frozen teacher projector")
    del checkpoint

    writer: object | None = None
    if existing_manifest is None or existing_manifest.status == "in_progress":
        writer = selected_runtime.open_target_writer(
            target_directory,
            context.provenance,
        )
        writer_manifest_path = getattr(writer, "manifest_path", None)
        if not isinstance(writer_manifest_path, Path) or writer_manifest_path != target_manifest_path:
            raise RuntimeError("Phase 2 target writer manifest path drift")

    prefix = () if existing_manifest is None else existing_manifest.shards
    status = "in_progress" if existing_manifest is None else existing_manifest.status
    total = 0
    source_rows: list[int] = []
    trajectory_ids: list[str] = []
    replay = _iter_deferred_conversations(
        context.config.paths.structured_corpus,
        tokenizer,
        deferred.rows,
    )

    try:
        with contextlib.ExitStack() as stack:
            teacher: object | None = None

            def acquire_teacher() -> object:
                nonlocal teacher
                if teacher is None:
                    teacher = stack.enter_context(selected_runtime.open_teacher(context))
                    collect = getattr(teacher, "collect", None)
                    if not callable(collect):
                        raise TypeError("Phase 2 teacher has no callable collect method")
                return teacher

            sequence_number = 0
            for expected, conversation in replay:
                if sequence_number < len(prefix):
                    shard = _validate_prefix_shard(
                        prefix[sequence_number],
                        expected,
                        sequence_number,
                    )
                else:
                    if total >= threshold:
                        break
                    if status == "complete":
                        raise RuntimeError(
                            "complete Phase 2 target manifest is below ceil(A/6)"
                        )
                    if oracle_path.exists() or oracle_path.is_symlink():
                        raise FileExistsError(
                            f"premature eval oracle exists before target threshold: {oracle_path}"
                        )
                    active_teacher = acquire_teacher()
                    outputs = active_teacher.collect(  # type: ignore[attr-defined]
                        (_TeacherRequest(conversation.input_ids),)
                    )
                    if (
                        isinstance(outputs, (str, bytes, torch.Tensor))
                        or not isinstance(outputs, Sequence)
                        or len(outputs) != 1
                    ):
                        raise RuntimeError(
                            "Phase 2 teacher must return exactly one complete trajectory target"
                        )
                    trajectory_id = _trajectory_id(expected.physical_row)
                    record = selected_runtime.build_target_record(
                        sequence_number=sequence_number,
                        source_row=expected.physical_row,
                        trajectory_id=trajectory_id,
                        conversation=conversation,
                        teacher_target=outputs[0],
                        provenance=context.provenance,
                    )
                    if writer is None:
                        raise RuntimeError("Phase 2 has no target writer for new trajectory")
                    publish = getattr(writer, "publish", None)
                    if not callable(publish):
                        raise TypeError("Phase 2 target writer has no callable publish method")
                    shard = _validate_prefix_shard(
                        publish(record),
                        expected,
                        sequence_number,
                    )

                total += shard.eligible_count
                source_rows.append(shard.source_row)
                trajectory_ids.append(shard.trajectory_id)
                sequence_number += 1
                if total >= threshold:
                    if sequence_number < len(prefix):
                        raise RuntimeError(
                            "Phase 2 resume prefix continues after its first threshold crossing"
                        )
                    break

            if sequence_number < len(prefix):
                raise RuntimeError(
                    "Phase 2 resume manifest contains more shards than the deferred manifest"
                )
            if total < threshold:
                if status == "complete":
                    raise RuntimeError(
                        "complete Phase 2 target manifest is below ceil(A/6)"
                    )
                raise RuntimeError(
                    "deferred-long manifest is insufficient for Phase 2 threshold: "
                    f"materialized {total}, required {threshold}"
                )

            if status == "complete":
                assert existing_manifest is not None
                complete_manifest = existing_manifest
                if existing_receipt is not None:
                    oracle = _verify_receipt_oracle(
                        runtime=selected_runtime,
                        context=context,
                        tokenizer=tokenizer,
                        receipt=existing_receipt,
                    )
                    completion_receipt = existing_receipt
                elif existing_oracle is not None:
                    oracle = existing_oracle
                    completion_receipt = _publish_phase2_completion_receipt(
                        receipt_path,
                        provenance=context.provenance,
                        target_manifest=complete_manifest,
                        oracle_manifest=oracle,
                    )
                else:
                    raise RuntimeError(
                        "complete Phase 2 target manifest has no verified eval oracle"
                    )
            else:
                if teacher_projector is None:
                    raise RuntimeError("Phase 2 has no frozen teacher projector")
                if oracle_artifacts_present:
                    oracle = _recover_persisted_oracle(
                        runtime=selected_runtime,
                        context=context,
                        tokenizer=tokenizer,
                        destination=oracle_path,
                    )
                else:
                    oracle = _publish_new_oracle(
                        runtime=selected_runtime,
                        context=context,
                        tokenizer=tokenizer,
                        teacher=teacher,
                        acquire_teacher=acquire_teacher,
                        teacher_projector=teacher_projector,
                        destination=oracle_path,
                    )
                if writer is None:
                    raise RuntimeError("Phase 2 has no target writer to complete")
                complete = getattr(writer, "complete", None)
                if not callable(complete):
                    raise TypeError("Phase 2 target writer has no callable complete method")
                complete_manifest = _validate_manifest(complete(), context)
                if complete_manifest.status != "complete":
                    raise RuntimeError("Phase 2 target writer did not publish complete status")
                completion_receipt = _publish_phase2_completion_receipt(
                    receipt_path,
                    provenance=context.provenance,
                    target_manifest=complete_manifest,
                    oracle_manifest=oracle,
                )

            return Phase2Result(
                actual_phase1_tokens=actual_phase1_tokens,
                threshold=threshold,
                materialized_tokens=total,
                trajectory_ids=tuple(trajectory_ids),
                source_rows=tuple(source_rows),
                target_manifest=complete_manifest,
                eval_oracle=oracle,
                completion_receipt=completion_receipt,
            )
    except BaseException as error:
        if writer is not None:
            _abort_loudly(writer, error)
        raise
    finally:
        replay.close()


__all__ = [
    "DEFERRED_MANIFEST_NAME",
    "EVAL_ORACLE_NAME",
    "EVAL_PROMPT_COUNT",
    "PHASE2_COMPLETION_RECEIPT_NAME",
    "PHASE2_RECEIPT_SCHEMA_VERSION",
    "PHASE2_TARGET_DIRECTORY",
    "Phase2CompletionReceipt",
    "Phase2Result",
    "Phase2Runtime",
    "ProductionPhase2Runtime",
    "run_phase2",
    "verify_phase2_completion_receipt",
]
