#!/usr/bin/env python3

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping, Sequence

import pytest
import torch
from torch import Tensor, nn

import ling_phase1
import ling_phase2
import ling_phase3
from evaluate_ling_student import EvalOracleManifest
from ling_checkpoint import Boundary, TokenCosineScheduler, load_checkpoint_strict
from ling_contract import (
    CONFIG_PATH,
    Provenance,
    RunContext,
    load_config,
    resolved_config_payload,
)
from ling_data import CorpusEstimate, LogicalConversation, render_training_row, verify_deferred_manifest
from ling_loss import AlignmentReport, TeacherTargets
from ling_launch import capture_launch_invocation
from ling_phase1 import run_phase1
from ling_phase2 import Phase2Runtime, run_phase2, verify_phase2_completion_receipt
from ling_phase3 import Phase3Runtime, Phase3TrainingState, run_phase3
from ling_student import StudentForward
from ling_targets import PublishedShard, TARGET_MANIFEST_NAME, VerifiedManifest


EOG_ID = 156_895
SHORT_LENGTHS = (7_000, 7_000, 7_000, 7_000)
LONG_LENGTHS = (8_193, 8_193)


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _provenance() -> Provenance:
    payload = {"fixture": "tiny-three-stage-v1"}
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return Provenance(payload=payload, digest=_digest(encoded))


class _Tokenizer:
    bos_token_id = 1

    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        for index, name in enumerate(
            (
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "special_tokens_map.json",
            )
        ):
            (root / name).write_text(f"tiny-tokenizer-{index}\n", encoding="utf-8")
        self.name_or_path = str(root.absolute())

    def convert_tokens_to_ids(self, token: str) -> int:
        if token != "<|role_end|>":
            raise AssertionError(f"unexpected token lookup: {token!r}")
        return EOG_ID

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return "<|role_end|>" if token_id == EOG_ID else f"token-{token_id}"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
        return_dict: bool = False,
    ) -> list[int]:
        if not tokenize or enable_thinking or return_dict:
            raise AssertionError("fixture requires official non-thinking token IDs")
        ids = [91, 92, EOG_ID]
        for message in messages:
            role = message["role"]
            content = message["content"]
            ids.append({"system": 10, "user": 11, "assistant": 12}[role])
            if role == "assistant":
                ids.extend((201, 202))
            if role == "assistant" and content.startswith("@total:"):
                requested = int(content.split(":", 1)[1])
                if requested <= len(ids):
                    raise AssertionError("requested fixture length is too small")
                ids.extend([77] * (requested - len(ids) - 1))
            else:
                ids.extend(300 + ord(character) for character in content)
            ids.append(EOG_ID)
        if add_generation_prompt:
            ids.extend((12, 201, 202))
        return ids


def _row(length: int) -> dict[str, object]:
    return {
        "conversations": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": f"@total:{length}"},
        ]
    }


def _make_context(root: Path) -> tuple[RunContext, _Tokenizer]:
    root.mkdir(parents=True, exist_ok=True)
    corpus = root / "corpus.jsonl"
    rows = [_row(length) for length in (*SHORT_LENGTHS, *LONG_LENGTHS)]
    corpus.write_text(
        "".join(
            json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    prompts = root / "eval-prompts.jsonl"
    prompts.write_text('{"prompt_id":"tiny"}\n', encoding="utf-8")
    tokenizer = _Tokenizer(root / "tokenizer")
    config = load_config(CONFIG_PATH)
    config = dataclasses.replace(
        config,
        paths=dataclasses.replace(
            config.paths,
            structured_corpus=corpus,
            eval_prompts=prompts,
            output_root=root / "run",
        ),
    )
    return RunContext(config, config.paths.output_root, _provenance()), tokenizer


class _Writer:
    def add_scalar(self, name: str, value: float, step: int) -> None:
        if not name or not math.isfinite(float(value)) or step < 0:
            raise RuntimeError("invalid tiny TensorBoard scalar")

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


class _Phase1Student(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5, dtype=torch.bfloat16))

    def forward(self, input_ids: Tensor, attention: object, *, return_logits: bool = False):
        del attention, return_logits
        hidden = self.weight.expand(input_ids.numel(), 1)
        return StudentForward((hidden,) * 12, hidden, None)


class _Phase1Teacher:
    def __init__(self, runtime: "_Phase1Runtime") -> None:
        self.runtime = runtime

    def __enter__(self) -> "_Phase1Teacher":
        self.runtime.teacher_constructs += 1
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback

    def collect(self, requests: Sequence[object]) -> tuple[TeacherTargets, ...]:
        result: list[TeacherTargets] = []
        for request in requests:
            token_ids = tuple(getattr(request, "token_ids"))
            self.runtime.teacher_request_lengths.append(len(token_ids))
            values = torch.full((len(token_ids), 1), 0.25, dtype=torch.bfloat16)
            result.append(
                TeacherTargets(
                    tuple(values.clone() for _ in range(12)),
                    values.clone(),
                    torch.tensor(token_ids, dtype=torch.int64),
                )
            )
        return tuple(result)


class _Phase1Runtime:
    def __init__(
        self,
        context: RunContext,
        tokenizer: _Tokenizer,
        *,
        fail_eval_call: int,
    ) -> None:
        self.context = context
        self.tokenizer = tokenizer
        self.fail_eval_call = fail_eval_call
        self.eval_calls = 0
        self.teacher_constructs = 0
        self.teacher_request_lengths: list[int] = []
        rendered = [
            render_training_row(tokenizer, _row(length), physical_row=index)
            for index, length in enumerate((*SHORT_LENGTHS, *LONG_LENGTHS))
        ]
        if any(not isinstance(value, LogicalConversation) for value in rendered):
            raise RuntimeError("tiny Phase 1 corpus rendered a semantic rejection")
        self.epoch_tokens = sum(
            value.eligible_count
            for value in rendered
            if isinstance(value, LogicalConversation) and value.token_count <= 8_192
        )

    def estimate(self) -> CorpusEstimate:
        corpus = self.context.config.paths.structured_corpus
        metadata = corpus.stat()
        tokenizer_root = Path(self.tokenizer.name_or_path)
        hashes = {
            path.name: _digest(path.read_bytes())
            for path in sorted(tokenizer_root.iterdir())
            if path.is_file()
        }
        return CorpusEstimate(
            file_size=metadata.st_size,
            mtime_ns=metadata.st_mtime_ns,
            offsets=tuple(
                (metadata.st_size * (2 * index + 1)) // (2 * 6)
                for index in range(6)
            ),
            sampled_rows=6,
            accepted_short_rows=len(SHORT_LENGTHS),
            deferred_rows=len(LONG_LENGTHS),
            semantic_rejections={},
            token_quantiles={
                "p0": min(SHORT_LENGTHS),
                "p25": min(SHORT_LENGTHS),
                "p50": max(SHORT_LENGTHS),
                "p75": min(LONG_LENGTHS),
                "p100": max(LONG_LENGTHS),
            },
            estimated_epoch_eligible_tokens=self.epoch_tokens,
            tokenizer_hashes=hashes,
        )

    def evaluate(self) -> Mapping[str, float]:
        self.eval_calls += 1
        if self.eval_calls == self.fail_eval_call:
            raise RuntimeError(f"injected Phase 1 publication {self.fail_eval_call} failure")
        return {"eval/loss": 0.25}


def _assemble_phase1(batch: object, logical: Sequence[TeacherTargets]) -> TeacherTargets:
    storage = torch.zeros((13, batch.input_ids.numel(), 1), dtype=torch.bfloat16)
    for span, target in zip(batch.spans, logical, strict=True):
        for slot, hidden in enumerate(target.router_inputs):
            storage[slot, span.start : span.stop].copy_(hidden)
        storage[-1, span.start : span.stop].copy_(target.final_output)
    return TeacherTargets(
        tuple(storage[index] for index in range(12)),
        storage[-1],
        batch.input_ids.clone(),
    )


def _phase1_loss(
    teacher: TeacherTargets,
    student: StudentForward,
    eligible_mask: Tensor,
) -> AlignmentReport:
    del teacher
    total = (student.final_output[eligible_mask].float() - 1.0).square().mean()
    metric = total.detach()
    return AlignmentReport(
        total,
        (metric,) * 13,
        (metric,) * 13,
        {"loss/total": metric},
    )


def _install_phase1_runtime(
    monkeypatch: pytest.MonkeyPatch,
    active: dict[str, _Phase1Runtime],
) -> None:
    for name, value in ling_phase1._ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(ling_phase1, "validate_runtime", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        ling_phase1,
        "build_provenance",
        lambda config: active["runtime"].context.provenance,
    )
    monkeypatch.setattr(
        ling_phase1,
        "_load_official_tokenizer",
        lambda config: active["runtime"].tokenizer,
    )
    monkeypatch.setattr(
        ling_phase1,
        "_load_phase1_eval_prompts",
        lambda *args: (SimpleNamespace(prompt_id="tiny", token_ids=(1,)),),
    )
    monkeypatch.setattr(
        ling_phase1,
        "estimate_epoch_tokens",
        lambda *args, **kwargs: active["runtime"].estimate(),
    )
    monkeypatch.setattr(ling_phase1, "_require_cuda_device", lambda: torch.device("cpu"))
    def build_student(config, device):
        del config
        student = _Phase1Student()
        return student if device is None else student.to(device)

    monkeypatch.setattr(ling_phase1, "_build_initialized_student", build_student)
    monkeypatch.setattr(
        ling_phase1,
        "LingTeacher",
        lambda config: _Phase1Teacher(active["runtime"]),
    )
    monkeypatch.setattr(ling_phase1, "assemble_physical_targets", _assemble_phase1)
    monkeypatch.setattr(ling_phase1, "alignment_loss", _phase1_loss)
    monkeypatch.setattr(ling_phase1, "_cuda_synchronize", lambda device: None)
    monkeypatch.setattr(ling_phase1, "_cuda_memory", lambda device: (0, 0))
    monkeypatch.setattr(
        ling_phase1,
        "_evaluate_live",
        lambda *args: active["runtime"].evaluate(),
    )
    monkeypatch.setattr(
        ling_phase1,
        "_make_summary_writer",
        lambda *args, **kwargs: _Writer(),
    )

    def oob(
        student,
        tokenizer,
        prompts,
        destination,
        provenance,
        *,
        complete_checkpoint,
        max_context,
    ):
        del student, tokenizer, prompts
        assert complete_checkpoint.is_file()
        assert max_context == 131_072
        destination.write_text(
            json.dumps(
                {"status": "complete", "provenance_digest": provenance.digest},
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return destination

    monkeypatch.setattr(ling_phase1, "_run_phase1_oob", oob)


def _run_phase1_crash_repair(
    context: RunContext,
    tokenizer: _Tokenizer,
    active: dict[str, _Phase1Runtime],
    *,
    fail_eval_call: int,
    monkeypatch: pytest.MonkeyPatch,
):
    source_config = context.run_dir.parent / "tiny-source-config.json"
    source_config.write_text(
        json.dumps(resolved_config_payload(context.config), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    argv = ("--config", str(source_config.absolute()))
    cmdline = (str(Path(__import__("sys").executable).absolute()), *argv)
    raw = b"\0".join(__import__("os").fsencode(value) for value in cmdline) + b"\0"
    monkeypatch.setattr("ling_launch._process_cmdline", lambda pid: (raw, cmdline))
    runtime = _Phase1Runtime(
        context,
        tokenizer,
        fail_eval_call=fail_eval_call,
    )
    active["runtime"] = runtime
    with pytest.raises(
        RuntimeError,
        match=f"injected Phase 1 publication {fail_eval_call} failure",
    ):
        run_phase1(
            context,
            resume=None,
            launch=capture_launch_invocation(
                argv,
                executable=Path(__import__("sys").executable),
                config_path=source_config.absolute(),
                expected_config=context.config,
            ),
        )
    result = run_phase1(context, resume=context.run_dir / "rolling.pt")
    records = [
        json.loads(line)
        for line in (context.run_dir / "periodic_eval_metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    if [record["kind"] for record in records] != ["epoch", "phase_complete"]:
        raise RuntimeError("Phase 1 publication repair did not preserve both EOF boundaries")
    if result.cursor.epoch_index != 2:
        raise RuntimeError("Phase 1 did not complete exactly two epochs")
    if len(runtime.teacher_request_lengths) != len(SHORT_LENGTHS) * 2:
        raise RuntimeError("Phase 1 did not visit every short trajectory in both epochs")
    verify_deferred_manifest(context.run_dir / "deferred-long.json", context.provenance)
    load_checkpoint_strict(result.complete_checkpoint, context.provenance)
    return result, runtime


@dataclass(frozen=True)
class _TargetRecord:
    sequence_number: int
    source_row: int
    trajectory_id: str
    token_count: int
    eligible_count: int
    token_ids: Tensor
    valid_mask: Tensor
    eligible_mask: Tensor
    hidden: tuple[Tensor, ...]
    final_output: Tensor
    provenance: Provenance


class _Phase2Teacher:
    def __init__(self, runtime: "_Phase2Runtime") -> None:
        self.runtime = runtime

    def collect(self, requests: Sequence[object]) -> tuple[TeacherTargets, ...]:
        if len(requests) != 1:
            raise RuntimeError("tiny Phase 2 teacher requires one complete trajectory")
        token_ids = tuple(getattr(requests[0], "token_ids"))
        self.runtime.teacher_collections.append(token_ids)
        values = torch.ones((len(token_ids), 2), dtype=torch.bfloat16)
        return (
            TeacherTargets(
                tuple(values.clone() for _ in range(12)),
                values.clone(),
                torch.tensor(token_ids, dtype=torch.int64),
            ),
        )


class _TargetWriter:
    def __init__(self, runtime: "_Phase2Runtime", directory: Path) -> None:
        self.runtime = runtime
        self.directory = directory.absolute()
        self.manifest_path = self.directory / TARGET_MANIFEST_NAME
        self.directory.mkdir(parents=True, exist_ok=True)

    def publish(self, record: _TargetRecord) -> PublishedShard:
        if record.sequence_number != len(self.runtime.shards):
            raise RuntimeError("tiny target writer sequence drift")
        encoded = json.dumps(
            {
                "eligible_count": record.eligible_count,
                "source_row": record.source_row,
                "token_count": record.token_count,
                "trajectory_id": record.trajectory_id,
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
        filename = (
            f"trajectory-{record.sequence_number:08d}-"
            f"row-{record.source_row:012d}.parquet"
        )
        path = self.directory / filename
        path.write_bytes(encoded)
        shard = PublishedShard(
            filename=filename,
            sequence_number=record.sequence_number,
            source_row=record.source_row,
            trajectory_id=record.trajectory_id,
            token_count=record.token_count,
            eligible_count=record.eligible_count,
            size_bytes=len(encoded),
            sha256=_digest(encoded),
            content_digest=_digest(encoded + b"|semantic"),
        )
        self.runtime.records.append(record)
        self.runtime.shards.append(shard)
        self.runtime._publish_manifest("in_progress")
        self.runtime._fail(f"target:{record.sequence_number}")
        return shard

    def complete(self) -> VerifiedManifest:
        self.runtime._publish_manifest("complete")
        self.runtime._fail("manifest:complete")
        return self.runtime.verify_target_manifest(
            self.manifest_path,
            self.runtime.context.provenance,
            require_complete=True,
        )

    def abort(self, error: BaseException) -> None:
        self.runtime.aborts.append(type(error).__name__)


class _Phase2Runtime(Phase2Runtime):
    def __init__(
        self,
        context: RunContext,
        tokenizer: _Tokenizer,
        *,
        fail_at: str | None,
    ) -> None:
        self.context = context
        self.tokenizer = tokenizer
        self.fail_at = fail_at
        self.shards: list[PublishedShard] = []
        self.records: list[_TargetRecord] = []
        self.status = "in_progress"
        self.manifest_digest: str | None = None
        self.teacher_collections: list[tuple[int, ...]] = []
        self.teacher_constructs = 0
        self.aborts: list[str] = []
        self.oracle_manifest: EvalOracleManifest | None = None
        self.digest_verifications = 0
        self.prompts = tuple(
            SimpleNamespace(prompt_id=f"tiny-{index:03d}", token_ids=(1, 2))
            for index in range(100)
        )

    @property
    def target_directory(self) -> Path:
        return self.context.run_dir / "targets"

    @property
    def target_manifest_path(self) -> Path:
        return self.target_directory / TARGET_MANIFEST_NAME

    def _fail(self, event: str) -> None:
        if self.fail_at == event:
            self.fail_at = None
            raise RuntimeError(f"injected Phase 2 {event} failure")

    def _publish_manifest(self, status: str) -> None:
        self.status = status
        payload = {
            "provenance_digest": self.context.provenance.digest,
            "shards": [dataclasses.asdict(shard) for shard in self.shards],
            "status": status,
        }
        encoded = (
            json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
        ).encode()
        self.target_directory.mkdir(parents=True, exist_ok=True)
        self.target_manifest_path.write_bytes(encoded)
        self.manifest_digest = _digest(encoded)

    def load_checkpoint(self, path: Path, expected: Provenance) -> object:
        checkpoint = load_checkpoint_strict(path, expected)
        self.digest_verifications += 1
        return checkpoint

    def load_tokenizer(self, context: RunContext) -> object:
        if context is not self.context:
            raise RuntimeError("Phase 2 context identity drift")
        return self.tokenizer

    def build_teacher_projector(self, context: RunContext, checkpoint: object) -> object:
        del checkpoint
        if context is not self.context:
            raise RuntimeError("Phase 2 projector context drift")
        return object()

    @contextlib.contextmanager
    def open_teacher(self, context: RunContext):
        if context is not self.context:
            raise RuntimeError("Phase 2 teacher context drift")
        self.teacher_constructs += 1
        yield _Phase2Teacher(self)

    def open_target_writer(self, directory: Path, provenance: Provenance) -> _TargetWriter:
        if provenance != self.context.provenance:
            raise RuntimeError("Phase 2 writer provenance drift")
        return _TargetWriter(self, directory)

    def verify_target_manifest(
        self,
        path: Path,
        provenance: Provenance,
        *,
        require_complete: bool,
    ) -> VerifiedManifest:
        if path.absolute() != self.target_manifest_path.absolute():
            raise RuntimeError("target manifest path drift")
        if provenance != self.context.provenance:
            raise RuntimeError("target manifest provenance drift")
        encoded = path.read_bytes()
        if self.manifest_digest is None or _digest(encoded) != self.manifest_digest:
            raise RuntimeError("target manifest digest mismatch")
        for shard, record in zip(self.shards, self.records, strict=True):
            data = (path.parent / shard.filename).read_bytes()
            if (
                _digest(data) != shard.sha256
                or _digest(data + b"|semantic") != shard.content_digest
                or shard.trajectory_id != record.trajectory_id
            ):
                raise RuntimeError("target shard digest or identity mismatch")
        if require_complete and self.status != "complete":
            raise RuntimeError("target manifest is not complete")
        self.digest_verifications += 1 + 2 * len(self.shards)
        return VerifiedManifest(
            status=self.status,
            provenance=self.context.provenance,
            shards=tuple(self.shards),
            digest=self.manifest_digest,
            directory=path.parent.absolute(),
            manifest_path=path.absolute(),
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
    ) -> _TargetRecord:
        if not isinstance(teacher_target, TeacherTargets):
            raise TypeError("tiny Phase 2 teacher target type drift")
        if tuple(teacher_target.token_ids.tolist()) != conversation.input_ids:
            raise RuntimeError("tiny Phase 2 teacher token identity drift")
        return _TargetRecord(
            sequence_number=sequence_number,
            source_row=source_row,
            trajectory_id=trajectory_id,
            token_count=conversation.token_count,
            eligible_count=conversation.eligible_count,
            token_ids=teacher_target.token_ids,
            valid_mask=torch.tensor(conversation.valid_mask, dtype=torch.bool),
            eligible_mask=torch.tensor(conversation.eligible_mask, dtype=torch.bool),
            hidden=teacher_target.router_inputs,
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
        del path
        if tokenizer is not self.tokenizer or expected_count != 100:
            raise RuntimeError("tiny Phase 2 prompt contract drift")
        return self.prompts

    def publish_eval_oracle(
        self,
        teacher: object,
        prompts: Sequence[object],
        destination: Path,
        provenance: Provenance,
        *,
        teacher_projector: object,
    ) -> EvalOracleManifest:
        del teacher, teacher_projector
        if tuple(prompts) != self.prompts or provenance != self.context.provenance:
            raise RuntimeError("tiny Phase 2 oracle identity drift")
        data = b"tiny-eval-oracle-v1"
        sidecar_data = b"tiny-eval-oracle-sidecar-v1"
        destination.write_bytes(data)
        sidecar = destination.with_name(destination.name + ".manifest.json")
        sidecar.write_bytes(sidecar_data)
        self.oracle_manifest = EvalOracleManifest(
            path=destination.absolute(),
            prompt_ids=tuple(prompt.prompt_id for prompt in prompts),
            provenance=provenance,
            digest=_digest(data),
            sidecar_path=sidecar.absolute(),
            sidecar_digest=_digest(sidecar_data),
        )
        self._fail("oracle")
        return self.oracle_manifest

    def recover_eval_oracle_manifest(
        self,
        destination: Path,
        *,
        expected_prompt_ids: Sequence[str],
        expected_provenance: Provenance,
    ) -> EvalOracleManifest:
        manifest = self.oracle_manifest
        if (
            manifest is None
            or manifest.path != destination
            or manifest.prompt_ids != tuple(expected_prompt_ids)
            or manifest.provenance != expected_provenance
        ):
            raise RuntimeError("tiny oracle recovery identity mismatch")
        self._verify_oracle_files(manifest)
        return manifest

    def _verify_oracle_files(self, manifest: EvalOracleManifest) -> None:
        if (
            _digest(manifest.path.read_bytes()) != manifest.digest
            or _digest(manifest.sidecar_path.read_bytes()) != manifest.sidecar_digest
        ):
            raise RuntimeError("eval oracle digest mismatch")
        self.digest_verifications += 2

    def verify_eval_oracle(
        self,
        manifest: EvalOracleManifest,
        *,
        expected_provenance: Provenance,
    ) -> object:
        if manifest.provenance != expected_provenance:
            raise RuntimeError("eval oracle provenance mismatch")
        self._verify_oracle_files(manifest)
        target_values = torch.ones((2, 2), dtype=torch.bfloat16)
        target = TeacherTargets(
            tuple(target_values.clone() for _ in range(12)),
            target_values.clone(),
            torch.tensor((1, 2), dtype=torch.int64),
        )
        return SimpleNamespace(
            manifest=manifest,
            prompts=tuple(target for _ in self.prompts),
            terminal_logits=tuple(torch.zeros(1) for _ in self.prompts),
            prompt_count=len(self.prompts),
        )


def _copy_phase1_inputs(source: RunContext, destination_root: Path) -> tuple[RunContext, _Tokenizer]:
    context, tokenizer = _make_context(destination_root)
    destination_run = context.run_dir
    destination_run.mkdir(parents=True, exist_ok=False)
    for name in ("deferred-long.json", "phase1-complete.pt"):
        shutil.copy2(source.run_dir / name, destination_run / name)
    return context, tokenizer


def _phase2_call(context: RunContext, runtime: _Phase2Runtime, *, resume: bool):
    return run_phase2(
        context,
        context.run_dir / "phase1-complete.pt",
        resume_manifest=(
            context.run_dir / "targets" / TARGET_MANIFEST_NAME if resume else None
        ),
        runtime=runtime,
    )


def _run_phase2_crash_repair(
    source: RunContext,
    root: Path,
    *,
    fail_at: str,
    monkeypatch: pytest.MonkeyPatch,
):
    context, tokenizer = _copy_phase1_inputs(source, root)
    runtime = _Phase2Runtime(context, tokenizer, fail_at=fail_at)
    teacher_before_resume: tuple[tuple[int, ...], ...] | None = None
    if fail_at == "receipt":
        real_link = ling_phase2.os.link
        receipt = context.run_dir / "phase2-completion.json"
        failed = False

        def crash_before_receipt_link(
            source_path, destination_path, *, follow_symlinks
        ):
            nonlocal failed
            if Path(destination_path) == receipt and not failed:
                failed = True
                raise OSError("injected Phase 2 receipt failure")
            return real_link(
                source_path,
                destination_path,
                follow_symlinks=follow_symlinks,
            )

        with monkeypatch.context() as crash:
            crash.setattr(ling_phase2.os, "link", crash_before_receipt_link)
            with pytest.raises(RuntimeError, match="injected Phase 2 receipt failure"):
                _phase2_call(context, runtime, resume=False)
        runtime.fail_at = None
        teacher_before_resume = tuple(runtime.teacher_collections)
    else:
        with pytest.raises(RuntimeError, match=f"injected Phase 2 {fail_at} failure"):
            _phase2_call(context, runtime, resume=False)
        teacher_before_resume = tuple(runtime.teacher_collections)
    result = _phase2_call(context, runtime, resume=True)
    if fail_at in {"oracle", "manifest:complete", "receipt"} and (
        tuple(runtime.teacher_collections) != teacher_before_resume
    ):
        raise RuntimeError("Phase 2 resume repeated an already materialized teacher target")
    if len(runtime.teacher_collections) != len(result.target_manifest.shards):
        raise RuntimeError("Phase 2 crash repair duplicated or omitted a teacher trajectory")
    verified_manifest = runtime.verify_target_manifest(
        result.target_manifest.manifest_path,
        context.provenance,
        require_complete=True,
    )
    receipt = verify_phase2_completion_receipt(
        result.completion_receipt.path,
        expected_provenance=context.provenance,
        target_manifest=verified_manifest,
    )
    runtime.verify_eval_oracle(
        receipt.oracle_manifest,
        expected_provenance=context.provenance,
    )
    return context, runtime, result


class _Phase3Student(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5, dtype=torch.bfloat16))


class _Phase3Runtime(Phase3Runtime):
    def __init__(
        self,
        context: RunContext,
        phase2_runtime: _Phase2Runtime,
        *,
        fail_rolling_save: int,
    ) -> None:
        self.context = context
        self.phase2_runtime = phase2_runtime
        self.fail_rolling_save = fail_rolling_save
        self.rolling_saves = 0
        self.saved: dict[Path, object] = {}
        self.completed_publications: set[tuple[str, int, int]] = set()
        self.training_metrics: dict[tuple[str, int, int], dict[str, float]] = {}
        self.forward_ids: list[str] = []
        self.teacher_construct_count = 0
        self.digest_verifications = 0

    @staticmethod
    def _boundary_key(boundary: Boundary) -> tuple[str, int, int]:
        return (boundary.kind, boundary.global_tokens, boundary.optimizer_steps)

    def validate_environment(self, context: RunContext) -> Provenance:
        if context is not self.context:
            raise RuntimeError("Phase 3 context identity drift")
        return context.provenance

    def load_checkpoint(self, path: Path, provenance: Provenance) -> object:
        absolute = path.absolute()
        if absolute in self.saved:
            return self.saved[absolute]
        checkpoint = load_checkpoint_strict(path, provenance)
        self.digest_verifications += 1
        return checkpoint

    def verify_target_manifest(self, path: Path, provenance: Provenance) -> object:
        manifest = self.phase2_runtime.verify_target_manifest(
            path,
            provenance,
            require_complete=True,
        )
        self.digest_verifications += 1
        return manifest

    def verify_completion_receipt(
        self,
        path: Path,
        provenance: Provenance,
        manifest: object,
        eval_path: Path,
    ) -> object:
        if not isinstance(manifest, VerifiedManifest) or eval_path != (
            self.context.run_dir / "eval-oracle.safetensors"
        ).absolute():
            raise RuntimeError("Phase 3 receipt preflight identity drift")
        receipt = verify_phase2_completion_receipt(
            path,
            expected_provenance=provenance,
            target_manifest=manifest,
        )
        self.digest_verifications += 1
        return receipt

    def verify_eval_oracle(self, receipt: object, provenance: Provenance) -> object:
        oracle = self.phase2_runtime.verify_eval_oracle(
            receipt.oracle_manifest,
            expected_provenance=provenance,
        )
        self.digest_verifications += 2
        return oracle

    def load_eval_prompts(self, context: RunContext) -> Sequence[object]:
        if context is not self.context:
            raise RuntimeError("Phase 3 prompt context drift")
        return self.phase2_runtime.prompts

    def build_training_state(self, context: RunContext, checkpoint: object) -> Phase3TrainingState:
        student = _Phase3Student()
        parameters = tuple(student.parameters())
        optimizer = ling_phase3._build_optimizer(context, parameters)
        estimate = int(checkpoint.corpus_estimate["estimated_epoch_eligible_tokens"])
        scheduler = TokenCosineScheduler(
            estimate,
            context.config.schedule.warmup_fraction,
            context.config.optimizer.peak_lr,
            context.config.schedule.final_lr_fraction,
        )
        scheduler.load_state_dict(checkpoint.scheduler)
        optimizer.load_state_dict(checkpoint.optimizer)
        if checkpoint.cursor.phase in {"phase3", "complete"}:
            student.load_state_dict(checkpoint.model, strict=True)
        return Phase3TrainingState(
            student,
            optimizer,
            scheduler,
            parameters,
        )

    def verify_resume_binding(
        self,
        path: Path,
        checkpoint: object,
        phase1_checkpoint: object,
        manifest: object,
        receipt: object,
    ) -> object:
        if self.saved.get(path.absolute()) is not checkpoint:
            raise RuntimeError("Phase 3 resume checkpoint identity drift")
        if (
            phase1_checkpoint.provenance != self.context.provenance
            or manifest.digest != receipt.target_manifest_digest
        ):
            raise RuntimeError("Phase 3 resume immutable binding drift")
        key = self._boundary_key(checkpoint.publication_boundary)
        metrics = self.training_metrics.get(key)
        if metrics is None:
            raise RuntimeError("Phase 3 resume training metrics binding is missing")
        self.digest_verifications += 1
        return SimpleNamespace(training_metrics=dict(metrics))

    def prepare_publication(self, boundary: Boundary, metrics: object) -> None:
        if not isinstance(metrics, Mapping) or not metrics:
            raise RuntimeError("Phase 3 publication training metrics are empty")
        values = {name: float(value) for name, value in metrics.items()}
        if any(not math.isfinite(value) for value in values.values()):
            raise RuntimeError("Phase 3 publication training metrics are non-finite")
        self.training_metrics[self._boundary_key(boundary)] = values

    def iter_targets(self, manifest: object, bound: int):
        if bound != 2 or tuple(manifest.shards) != tuple(self.phase2_runtime.shards):
            raise RuntimeError("Phase 3 bounded target iteration drift")
        yield from self.phase2_runtime.records

    def forward_student(self, state: Phase3TrainingState, record: _TargetRecord):
        self.forward_ids.append(record.trajectory_id)
        values = torch.ones(
            (record.token_count, 2), dtype=torch.bfloat16
        ) * state.student.weight
        output = StudentForward(tuple(values for _ in range(12)), values, None)
        target = TeacherTargets(record.hidden, record.final_output, record.token_ids)
        return target, output, record.eligible_mask

    def build_checkpoint_state(self, **values: object) -> object:
        return SimpleNamespace(**values)

    def save_checkpoint(self, state: object, destination: Path) -> None:
        absolute = destination.absolute()
        self.saved[absolute] = state
        destination.write_text(
            json.dumps(
                {
                    "kind": state.publication_boundary.kind,
                    "tokens": state.cursor.global_eligible_tokens,
                },
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        if destination.name == self.context.config.checkpoint.rolling_filename:
            self.rolling_saves += 1
            if self.rolling_saves == self.fail_rolling_save:
                self.fail_rolling_save = -1
                raise RuntimeError(
                    f"injected Phase 3 publication {self.rolling_saves} failure"
                )

    def ensure_complete_checkpoint(self, state: object, destination: Path) -> None:
        self.saved[destination.absolute()] = state
        destination.write_text("complete\n", encoding="utf-8")

    def evaluate(self, state: Phase3TrainingState, prompts: object, oracle: object):
        del state
        if tuple(prompts) != self.phase2_runtime.prompts or oracle.prompt_count != 100:
            raise RuntimeError("Phase 3 eval identity drift")
        return {"eval/loss": 0.125}

    def publication_status(self, boundary: Boundary) -> str:
        return (
            "complete"
            if self._boundary_key(boundary) in self.completed_publications
            else "missing"
        )

    def publish_tensorboard(self, boundary: Boundary, metrics: object) -> None:
        if not metrics:
            raise RuntimeError("Phase 3 TensorBoard metrics are empty")

    def append_metrics(self, boundary: Boundary, metrics: object) -> None:
        if not metrics:
            raise RuntimeError("Phase 3 JSONL metrics are empty")
        self.completed_publications.add(self._boundary_key(boundary))

    def run_oob(
        self,
        state: Phase3TrainingState,
        prompts: object,
        destination: Path,
        provenance: Provenance,
    ) -> Path:
        del state
        if tuple(prompts) != self.phase2_runtime.prompts or provenance != self.context.provenance:
            raise RuntimeError("Phase 3 OOB identity drift")
        destination.write_text("tiny-oob-complete\n", encoding="utf-8")
        return destination


def _phase3_context(context: RunContext) -> RunContext:
    config = dataclasses.replace(
        context.config,
        schedule=dataclasses.replace(
            context.config.schedule,
            valid_tokens_per_step=8_193,
        ),
    )
    return RunContext(config, context.run_dir, context.provenance)


def _run_phase3_crash_repair(
    context: RunContext,
    phase2_runtime: _Phase2Runtime,
    *,
    fail_rolling_save: int,
):
    runtime = _Phase3Runtime(
        _phase3_context(context),
        phase2_runtime,
        fail_rolling_save=fail_rolling_save,
    )
    phase3_context = runtime.context
    with pytest.raises(
        RuntimeError,
        match=f"injected Phase 3 publication {fail_rolling_save} failure",
    ):
        run_phase3(
            phase3_context,
            context.run_dir / "phase1-complete.pt",
            context.run_dir / "targets" / TARGET_MANIFEST_NAME,
            context.run_dir / "eval-oracle.safetensors",
            resume=None,
            runtime=runtime,
            prefetch_bound=2,
        )
    result = run_phase3(
        phase3_context,
        context.run_dir / "phase1-complete.pt",
        context.run_dir / "targets" / TARGET_MANIFEST_NAME,
        context.run_dir / "eval-oracle.safetensors",
        resume=context.run_dir / "rolling.pt",
        runtime=runtime,
        prefetch_bound=2,
    )
    expected_ids = tuple(shard.trajectory_id for shard in phase2_runtime.shards)
    if tuple(runtime.forward_ids) != expected_ids:
        raise RuntimeError("Phase 3 resume changed or duplicated trajectory identity/order")
    if len(runtime.completed_publications) != 2:
        raise RuntimeError("Phase 3 did not repair and finish both publication boundaries")
    if runtime.teacher_construct_count != 0:
        raise RuntimeError("Phase 3 constructed a teacher")
    return runtime, result


@dataclass(frozen=True)
class _Phase1Summary:
    epochs: int
    actual_tokens: int


@dataclass(frozen=True)
class _Phase2Summary:
    materialized_tokens: int
    trajectory_ids: tuple[str, ...]
    final_trajectory_complete: bool


@dataclass(frozen=True)
class _Phase3Summary:
    trajectory_ids: tuple[str, ...]
    teacher_construct_count: int


@dataclass(frozen=True)
class _ThreeStageResult:
    phase1: _Phase1Summary
    phase2: _Phase2Summary
    phase3: _Phase3Summary
    all_digests_verified: bool
    all_boundaries_resumed_and_repaired: bool


def run_tiny_three_stage(
    root: Path,
    *,
    inject_resume_after_each_boundary: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> _ThreeStageResult:
    if inject_resume_after_each_boundary is not True:
        raise RuntimeError("tiny three-stage gate requires every crash/recovery injection")
    active: dict[str, _Phase1Runtime] = {}
    _install_phase1_runtime(monkeypatch, active)

    first_context, first_tokenizer = _make_context(root / "phase1-epoch-boundary")
    _, first_phase1_runtime = _run_phase1_crash_repair(
        first_context,
        first_tokenizer,
        active,
        fail_eval_call=1,
        monkeypatch=monkeypatch,
    )
    final_context, final_tokenizer = _make_context(root / "phase1-complete-boundary")
    phase1_result, phase1_runtime = _run_phase1_crash_repair(
        final_context,
        final_tokenizer,
        active,
        fail_eval_call=2,
        monkeypatch=monkeypatch,
    )

    phase2_runs = []
    for name, failure in (
        ("target", "target:0"),
        ("oracle", "oracle"),
        ("manifest", "manifest:complete"),
        ("receipt", "receipt"),
    ):
        phase2_runs.append(
            _run_phase2_crash_repair(
                final_context,
                root / f"phase2-{name}-boundary",
                fail_at=failure,
                monkeypatch=monkeypatch,
            )
        )
    phase2_context, phase2_runtime, phase2_result = phase2_runs[-1]

    original_interval = ling_phase3.MILESTONE_INTERVAL_TOKENS
    ling_phase3.MILESTONE_INTERVAL_TOKENS = 10
    try:
        first_phase3_runtime, _ = _run_phase3_crash_repair(
            phase2_context,
            phase2_runtime,
            fail_rolling_save=1,
        )
        phase3_runtime, phase3_result = _run_phase3_crash_repair(
            phase2_context,
            phase2_runtime,
            fail_rolling_save=2,
        )
    finally:
        ling_phase3.MILESTONE_INTERVAL_TOKENS = original_interval

    trajectory_ids = tuple(phase2_result.trajectory_ids)
    if phase3_result.consumed_trajectory_ids != trajectory_ids:
        raise RuntimeError("complete Phase 3 resume result lost Phase 2 trajectory IDs")
    digest_checks = (
        sum(runtime.digest_verifications for _, runtime, _ in phase2_runs)
        + phase3_runtime.digest_verifications
    )
    final_trajectory_complete = (
        len(phase2_result.target_manifest.shards) == 2
        and phase2_result.threshold
        > phase2_result.target_manifest.shards[0].eligible_count
        and phase2_result.materialized_tokens
        == sum(
            shard.eligible_count for shard in phase2_result.target_manifest.shards
        )
        and phase2_runtime.records[-1].token_count == LONG_LENGTHS[-1]
        and phase2_runtime.records[-1].token_ids.numel() == LONG_LENGTHS[-1]
    )
    repaired = (
        first_phase1_runtime.eval_calls == 3
        and phase1_runtime.eval_calls == 3
        and all(
            runtime.fail_at is None
            and runtime.status == "complete"
            and len(runtime.teacher_collections) == len(result.target_manifest.shards)
            for _, runtime, result in phase2_runs
        )
        and first_phase3_runtime.fail_rolling_save == -1
        and len(first_phase3_runtime.completed_publications) == 2
        and phase3_runtime.fail_rolling_save == -1
        and len(phase3_runtime.completed_publications) == 2
    )
    return _ThreeStageResult(
        phase1=_Phase1Summary(
            epochs=phase1_result.cursor.epoch_index,
            actual_tokens=phase1_result.actual_tokens,
        ),
        phase2=_Phase2Summary(
            materialized_tokens=phase2_result.materialized_tokens,
            trajectory_ids=trajectory_ids,
            final_trajectory_complete=final_trajectory_complete,
        ),
        phase3=_Phase3Summary(
            trajectory_ids=phase3_result.consumed_trajectory_ids,
            teacher_construct_count=phase3_result.teacher_construct_count,
        ),
        all_digests_verified=(
            digest_checks > 0
            and phase1_runtime.eval_calls >= 3
            and all(runtime.digest_verifications > 0 for _, runtime, _ in phase2_runs)
        ),
        all_boundaries_resumed_and_repaired=repaired,
    )


def test_three_stage_resume_and_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = run_tiny_three_stage(
        tmp_path,
        inject_resume_after_each_boundary=True,
        monkeypatch=monkeypatch,
    )

    assert result.phase1.epochs == 2
    assert result.phase1.actual_tokens == 2 * sum(SHORT_LENGTHS)
    assert result.phase2.materialized_tokens >= math.ceil(
        result.phase1.actual_tokens / 6
    )
    assert result.phase2.final_trajectory_complete
    assert result.phase3.trajectory_ids == result.phase2.trajectory_ids
    assert result.phase3.teacher_construct_count == 0
    assert result.all_digests_verified
    assert result.all_boundaries_resumed_and_repaired
