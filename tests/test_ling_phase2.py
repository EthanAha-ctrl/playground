#!/usr/bin/env python3

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import pytest
import torch

import ling_phase2
from evaluate_ling_student import EvalOracleManifest, FrozenTeacherProjector
from ling_contract import CONFIG_PATH, Provenance, RunContext, TrainingCursor, load_config
from ling_checkpoint import Boundary
from ling_data import (
    DeferredLongRow,
    LogicalConversation,
    render_training_row,
    write_deferred_manifest_atomic,
)
from ling_phase2 import (
    DEFERRED_MANIFEST_NAME,
    EVAL_ORACLE_NAME,
    PHASE2_COMPLETION_RECEIPT_NAME,
    PHASE2_TARGET_DIRECTORY,
    Phase2Runtime,
    ProductionPhase2Runtime,
    run_phase2,
    verify_phase2_completion_receipt,
)
from ling_targets import PublishedShard, TARGET_MANIFEST_NAME, VerifiedManifest
from tests.test_ling_data import FakeLingTokenizer, one_turn_row, write_jsonl


def _provenance() -> Provenance:
    payload = {"run": "phase2-fixture", "schema": 1}
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return Provenance(payload=payload, digest=hashlib.sha256(encoded).hexdigest())


def _context(tmp_path: Path) -> RunContext:
    config = load_config(CONFIG_PATH)
    paths = dataclasses.replace(
        config.paths,
        structured_corpus=tmp_path / "corpus.jsonl",
        eval_prompts=tmp_path / "eval-prompts.jsonl",
        output_root=tmp_path,
    )
    config = dataclasses.replace(config, paths=paths)
    tmp_path.mkdir(parents=True, exist_ok=True)
    return RunContext(config=config, run_dir=tmp_path, provenance=_provenance())


def _token_digest(token_ids: Sequence[int]) -> str:
    digest = hashlib.sha256()
    packer = struct.Struct("<q")
    for token_id in token_ids:
        digest.update(packer.pack(token_id))
    return digest.hexdigest()


def _deferred_row(conversation: LogicalConversation) -> DeferredLongRow:
    return DeferredLongRow(
        physical_row=conversation.physical_row,
        token_count=conversation.token_count,
        eligible_count=conversation.eligible_count,
        token_digest=_token_digest(conversation.input_ids),
        mask_digest=hashlib.sha256(bytes(conversation.eligible_mask)).hexdigest(),
    )


def _prepare_corpus(
    context: RunContext,
    tokenizer: FakeLingTokenizer,
    trajectory_lengths: Sequence[int],
) -> tuple[int, ...]:
    rows: list[dict[str, object]] = [one_turn_row(assistant="short")]
    expected_rows: list[DeferredLongRow] = []
    for index, length in enumerate(trajectory_lengths):
        rows.append(one_turn_row(assistant=f"@total:{length}"))
        if index == 0:
            rows.append(one_turn_row(assistant="also-short"))
    write_jsonl(context.config.paths.structured_corpus, rows)
    for physical_row, row in enumerate(rows):
        rendered = render_training_row(tokenizer, row, physical_row=physical_row)
        assert isinstance(rendered, LogicalConversation)
        if rendered.token_count > context.config.schedule.short_tokens:
            expected_rows.append(_deferred_row(rendered))
    write_deferred_manifest_atomic(
        context.run_dir / DEFERRED_MANIFEST_NAME,
        expected_rows,
        context.provenance,
    )
    return tuple(row.physical_row for row in expected_rows)


@dataclasses.dataclass(frozen=True)
class _FakeRecord:
    sequence_number: int
    source_row: int
    trajectory_id: str
    token_count: int
    eligible_count: int


class _FakeWriter:
    def __init__(self, runtime: "_FakeRuntime", directory: Path) -> None:
        self.runtime = runtime
        self.directory = directory.absolute()
        self.manifest_path = self.directory / TARGET_MANIFEST_NAME
        self.directory.mkdir(parents=True, exist_ok=True)
        self.manifest_path.touch(exist_ok=True)

    def publish(self, record: _FakeRecord) -> PublishedShard:
        assert record.sequence_number == len(self.runtime.shards)
        shard = PublishedShard(
            filename=(
                f"trajectory-{record.sequence_number:08d}-"
                f"row-{record.source_row:012d}.parquet"
            ),
            sequence_number=record.sequence_number,
            source_row=record.source_row,
            trajectory_id=record.trajectory_id,
            token_count=record.token_count,
            eligible_count=record.eligible_count,
            size_bytes=1,
            sha256="a" * 64,
            content_digest="b" * 64,
        )
        self.runtime.shards.append(shard)
        self.runtime.events.append(f"target:{record.sequence_number}")
        return shard

    def complete(self) -> VerifiedManifest:
        self.runtime.events.append("complete")
        self.runtime.status = "complete"
        return self.runtime._manifest(self.manifest_path)

    def abort(self, error: BaseException) -> None:
        self.runtime.aborts.append(error)
        self.runtime.events.append("abort")


class _FakeTeacher:
    def __init__(self, runtime: "_FakeRuntime") -> None:
        self.runtime = runtime

    def collect(self, requests: Sequence[object]) -> tuple[object, ...]:
        if len(requests) != 1:
            raise AssertionError("Phase 2 must collect one complete trajectory at a time")
        token_ids = tuple(getattr(requests[0], "token_ids"))
        self.runtime.teacher_lengths.append(len(token_ids))
        return (SimpleNamespace(token_ids=token_ids),)


class _FakeRuntime(Phase2Runtime):
    def __init__(
        self,
        tokenizer: FakeLingTokenizer,
        *,
        phase1_tokens: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.phase1_tokens = phase1_tokens
        self.cursor_override: TrainingCursor | None = None
        self.boundary_override: Boundary | None | object = object()
        self.shards: list[PublishedShard] = []
        self.status = "in_progress"
        self.teacher_lengths: list[int] = []
        self.events: list[str] = []
        self.aborts: list[BaseException] = []
        self.fail_oracle = False
        self.loaded_checkpoint: object | None = None
        self.projector = object()
        self.oracle_manifest: EvalOracleManifest | None = None

    def load_checkpoint(self, path: Path, expected: Provenance) -> object:
        del path, expected
        cursor = self.cursor_override or TrainingCursor(
            phase="phase1",
            epoch_index=2,
            physical_row=-1,
            target_shard_index=-1,
            global_eligible_tokens=self.phase1_tokens,
            phase_eligible_tokens=self.phase1_tokens,
            optimizer_steps=7,
        )
        boundary = (
            Boundary(
                "phase_complete",
                cursor.global_eligible_tokens,
                cursor.optimizer_steps,
            )
            if type(self.boundary_override) is object
            else self.boundary_override
        )
        checkpoint = SimpleNamespace(
            cursor=cursor,
            publication_boundary=boundary,
            model={"checkpoint": "phase1"},
        )
        self.loaded_checkpoint = checkpoint
        return checkpoint

    def build_teacher_projector(
        self,
        context: RunContext,
        checkpoint: object,
    ) -> object:
        del context
        assert checkpoint is self.loaded_checkpoint
        assert getattr(checkpoint, "model") == {"checkpoint": "phase1"}
        self.events.append("projector")
        return self.projector

    def load_tokenizer(self, context: RunContext) -> object:
        del context
        return self.tokenizer

    @contextlib.contextmanager
    def open_teacher(self, context: RunContext):
        del context
        self.events.append("teacher-open")
        yield _FakeTeacher(self)
        self.events.append("teacher-close")

    def open_target_writer(
        self,
        directory: Path,
        provenance: Provenance,
    ) -> _FakeWriter:
        del provenance
        return _FakeWriter(self, directory)

    def verify_target_manifest(
        self,
        path: Path,
        provenance: Provenance,
        *,
        require_complete: bool,
    ) -> VerifiedManifest:
        del provenance
        manifest = self._manifest(path.absolute())
        if require_complete and manifest.status != "complete":
            raise RuntimeError("target manifest is not complete")
        return manifest

    def build_target_record(
        self,
        *,
        sequence_number: int,
        source_row: int,
        trajectory_id: str,
        conversation: LogicalConversation,
        teacher_target: object,
        provenance: Provenance,
    ) -> _FakeRecord:
        del provenance
        assert tuple(getattr(teacher_target, "token_ids")) == conversation.input_ids
        return _FakeRecord(
            sequence_number=sequence_number,
            source_row=source_row,
            trajectory_id=trajectory_id,
            token_count=conversation.token_count,
            eligible_count=conversation.eligible_count,
        )

    def load_eval_prompts(
        self,
        path: Path,
        tokenizer: object,
        *,
        expected_count: int,
    ) -> tuple[object, ...]:
        del path, tokenizer
        return tuple(SimpleNamespace(prompt_id=f"p{index:03d}") for index in range(expected_count))

    def publish_eval_oracle(
        self,
        teacher: object,
        prompts: Sequence[object],
        destination: Path,
        provenance: Provenance,
        *,
        teacher_projector: object,
    ) -> EvalOracleManifest:
        del teacher
        assert teacher_projector is self.projector
        self.events.append("oracle")
        if self.fail_oracle:
            raise RuntimeError("injected oracle publication failure")
        destination.write_bytes(b"atomic-oracle")
        sidecar = destination.with_name(destination.name + ".manifest.json")
        sidecar.write_bytes(b"atomic-sidecar")
        manifest = EvalOracleManifest(
            path=destination.absolute(),
            prompt_ids=tuple(getattr(prompt, "prompt_id") for prompt in prompts),
            provenance=provenance,
            digest=hashlib.sha256(destination.read_bytes()).hexdigest(),
            sidecar_path=sidecar.absolute(),
            sidecar_digest=hashlib.sha256(sidecar.read_bytes()).hexdigest(),
        )
        self.oracle_manifest = manifest
        return manifest

    def recover_eval_oracle_manifest(
        self,
        destination: Path,
        *,
        expected_prompt_ids: Sequence[str],
        expected_provenance: Provenance,
    ) -> EvalOracleManifest:
        manifest = self.oracle_manifest
        if manifest is None:
            raise FileNotFoundError("fake eval oracle publication is absent")
        if (
            manifest.path != destination
            or manifest.prompt_ids != tuple(expected_prompt_ids)
            or manifest.provenance != expected_provenance
            or not manifest.path.is_file()
            or not manifest.sidecar_path.is_file()
        ):
            raise RuntimeError("fake eval oracle recovery identity mismatch")
        self.events.append("oracle-recovered")
        return manifest

    def verify_eval_oracle(
        self,
        manifest: EvalOracleManifest,
        *,
        expected_provenance: Provenance,
    ) -> object:
        if manifest.provenance != expected_provenance:
            raise RuntimeError("eval oracle provenance mismatch")
        if hashlib.sha256(manifest.path.read_bytes()).hexdigest() != manifest.digest:
            raise RuntimeError("eval oracle digest mismatch")
        if (
            hashlib.sha256(manifest.sidecar_path.read_bytes()).hexdigest()
            != manifest.sidecar_digest
        ):
            raise RuntimeError("eval oracle sidecar digest mismatch")
        self.events.append("oracle-verified")
        return SimpleNamespace(prompt_count=len(manifest.prompt_ids))

    def _manifest(self, path: Path) -> VerifiedManifest:
        return VerifiedManifest(
            status=self.status,
            provenance=_provenance(),
            shards=tuple(self.shards),
            digest="c" * 64,
            directory=path.parent.absolute(),
            manifest_path=path.absolute(),
        )


def _run(
    context: RunContext,
    runtime: _FakeRuntime,
    *,
    resume: bool = False,
):
    checkpoint = context.run_dir / "phase1-complete.pt"
    checkpoint.touch(exist_ok=True)
    resume_manifest = (
        context.run_dir / PHASE2_TARGET_DIRECTORY / TARGET_MANIFEST_NAME
        if resume
        else None
    )
    return run_phase2(
        context,
        checkpoint,
        resume_manifest=resume_manifest,
        runtime=runtime,
    )


def test_phase2_runs_final_trajectory_to_completion_in_manifest_order(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    expected_rows = _prepare_corpus(context, tokenizer, (9_000, 9_000, 9_000))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=102_000)

    result = _run(context, runtime)

    assert result.threshold == 17_000
    assert result.materialized_tokens == 18_000
    assert result.source_rows == expected_rows[:2]
    assert result.trajectory_ids == tuple(
        f"phase2-row-{row:012d}" for row in expected_rows[:2]
    )
    assert runtime.teacher_lengths == [9_000, 9_000]
    assert [shard.source_row for shard in result.target_manifest.shards] == list(
        expected_rows[:2]
    )
    assert result.target_manifest.status == "complete"


def test_phase2_publishes_and_verifies_100_prompt_oracle_before_completion(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000,))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=54_000)

    result = _run(context, runtime)

    assert len(result.eval_oracle.prompt_ids) == 100
    assert runtime.events.index("projector") < runtime.events.index("oracle")
    assert runtime.events.index("oracle") < runtime.events.index("oracle-verified")
    assert runtime.events.index("oracle-verified") < runtime.events.index("complete")

    receipt = verify_phase2_completion_receipt(
        result.completion_receipt.path,
        expected_provenance=context.provenance,
        target_manifest=result.target_manifest,
    )
    assert receipt.oracle_manifest == result.eval_oracle
    assert receipt.target_manifest_digest == result.target_manifest.digest
    receipt_payload = json.loads(result.completion_receipt.path.read_bytes())
    assert receipt_payload["eval_oracle"]["sidecar_digest"] == (
        result.eval_oracle.sidecar_digest
    )


def test_phase2_completion_receipt_never_overwrites_a_racing_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000,))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=54_000)
    destination = context.run_dir / PHASE2_COMPLETION_RECEIPT_NAME
    original_link = ling_phase2.os.link

    def racing_link(source, target, *, follow_symlinks):
        destination.write_text("racer\n", encoding="utf-8")
        return original_link(source, target, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(ling_phase2.os, "link", racing_link)

    with pytest.raises(RuntimeError, match="publishing Phase 2 completion receipt"):
        _run(context, runtime)

    assert destination.read_text(encoding="utf-8") == "racer\n"


def test_phase2_resume_rebuilds_missing_final_receipt_from_complete_targets_and_sidecar(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000,))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=54_000)
    initial = _run(context, runtime)
    expected_receipt = initial.completion_receipt.path.read_bytes()
    initial.completion_receipt.path.unlink()
    teacher_lengths = tuple(runtime.teacher_lengths)

    resumed = _run(context, runtime, resume=True)

    assert resumed.completion_receipt.path.read_bytes() == expected_receipt
    assert resumed.eval_oracle == initial.eval_oracle
    assert tuple(runtime.teacher_lengths) == teacher_lengths
    assert "oracle-recovered" in runtime.events


def test_phase2_resume_finishes_matching_temporary_completion_receipt(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000,))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=54_000)
    initial = _run(context, runtime)
    receipt_path = initial.completion_receipt.path
    temporary = receipt_path.with_name(receipt_path.name + ".tmp")
    expected_receipt = receipt_path.read_bytes()
    receipt_path.replace(temporary)
    teacher_lengths = tuple(runtime.teacher_lengths)

    resumed = _run(context, runtime, resume=True)

    assert resumed.completion_receipt.path.read_bytes() == expected_receipt
    assert not temporary.exists()
    assert tuple(runtime.teacher_lengths) == teacher_lengths


def test_phase2_resume_reuses_only_verified_prefix_without_repeating_teacher(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000, 9_000, 9_000))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=102_000)
    runtime.fail_oracle = True

    with pytest.raises(RuntimeError, match="injected oracle"):
        _run(context, runtime)
    assert runtime.teacher_lengths == [9_000, 9_000]
    assert len(runtime.shards) == 2
    assert runtime.status == "in_progress"

    runtime.fail_oracle = False
    result = _run(context, runtime, resume=True)

    assert runtime.teacher_lengths == [9_000, 9_000]
    assert len(runtime.shards) == 2
    assert result.target_manifest.status == "complete"
    assert result.materialized_tokens == 18_000


def test_phase2_insufficient_manifest_fails_and_never_cycles_trajectories(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000, 9_000, 9_000))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=180_006)

    with pytest.raises(RuntimeError, match="insufficient"):
        _run(context, runtime)
    assert runtime.teacher_lengths == [9_000, 9_000, 9_000]
    assert len(runtime.shards) == 3

    with pytest.raises(RuntimeError, match="insufficient"):
        _run(context, runtime, resume=True)
    assert runtime.teacher_lengths == [9_000, 9_000, 9_000]
    assert len(runtime.shards) == 3


def test_phase2_rejects_noncontinuous_resume_prefix(tmp_path: Path) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    rows = _prepare_corpus(context, tokenizer, (9_000, 9_000))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=102_000)
    targets = context.run_dir / PHASE2_TARGET_DIRECTORY
    targets.mkdir()
    (targets / TARGET_MANIFEST_NAME).touch()
    runtime.shards.append(
        PublishedShard(
            filename=f"trajectory-00000000-row-{rows[1]:012d}.parquet",
            sequence_number=0,
            source_row=rows[1],
            trajectory_id=f"phase2-row-{rows[1]:012d}",
            token_count=9_000,
            eligible_count=9_000,
            size_bytes=1,
            sha256="a" * 64,
            content_digest="b" * 64,
        )
    )

    with pytest.raises(RuntimeError, match="continuous deferred prefix"):
        _run(context, runtime, resume=True)
    assert runtime.teacher_lengths == []


def test_phase2_rejects_source_digest_drift_before_teacher_collection(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000,))
    write_jsonl(
        context.config.paths.structured_corpus,
        [one_turn_row(assistant="short"), one_turn_row(assistant="@total:9001")],
    )
    runtime = _FakeRuntime(tokenizer, phase1_tokens=54_000)

    with pytest.raises(RuntimeError, match="deferred row mismatch"):
        _run(context, runtime)
    assert runtime.teacher_lengths == []


def test_phase2_requires_explicit_resume_for_existing_target_manifest(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000,))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=54_000)
    targets = context.run_dir / PHASE2_TARGET_DIRECTORY
    targets.mkdir()
    (targets / TARGET_MANIFEST_NAME).touch()

    with pytest.raises(FileExistsError, match="explicit resume"):
        _run(context, runtime)


def test_phase2_requires_a_complete_two_epoch_phase1_cursor(tmp_path: Path) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000,))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=54_000)
    runtime.cursor_override = dataclasses.replace(
        runtime.load_checkpoint(Path("unused"), context.provenance).cursor,
        epoch_index=1,
        physical_row=7,
    )

    with pytest.raises(RuntimeError, match="complete Phase 1 cursor"):
        _run(context, runtime)
    assert runtime.teacher_lengths == []


@pytest.mark.parametrize(
    "boundary",
    (
        None,
        Boundary("milestone", 54_000, 7),
        Boundary("milestone+epoch", 54_000, 7),
    ),
)
def test_phase2_requires_phase_complete_publication_boundary(
    tmp_path: Path,
    boundary: Boundary | None,
) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000,))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=54_000)
    runtime.boundary_override = boundary

    with pytest.raises(RuntimeError, match="publication boundary.*phase_complete"):
        _run(context, runtime)

    assert runtime.teacher_lengths == []


@pytest.mark.parametrize(
    "boundary",
    (
        Boundary("phase_complete", 54_001, 7),
        Boundary("phase_complete", 54_000, 8),
    ),
)
def test_phase2_requires_publication_boundary_to_match_cursor_exactly(
    tmp_path: Path,
    boundary: Boundary,
) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000,))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=54_000)
    runtime.boundary_override = boundary

    with pytest.raises(RuntimeError, match="publication boundary.*cursor"):
        _run(context, runtime)

    assert runtime.teacher_lengths == []


def test_phase2_rejects_premature_eval_oracle_collision(tmp_path: Path) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000, 9_000))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=102_000)
    (context.run_dir / EVAL_ORACLE_NAME).write_bytes(b"premature")

    with pytest.raises(FileExistsError, match="premature eval oracle"):
        _run(context, runtime)
    assert runtime.teacher_lengths == []


def test_phase2_resume_uses_receipt_digest_and_rejects_replaced_oracle(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000,))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=54_000)
    result = _run(context, runtime)
    result.eval_oracle.path.write_bytes(b"structurally-valid-replacement")

    with pytest.raises(RuntimeError, match="oracle digest mismatch"):
        _run(context, runtime, resume=True)


@pytest.mark.parametrize("orphan", (EVAL_ORACLE_NAME, PHASE2_COMPLETION_RECEIPT_NAME))
def test_phase2_fresh_rejects_orphan_oracle_or_receipt(
    tmp_path: Path,
    orphan: str,
) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000,))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=54_000)
    (context.run_dir / orphan).write_bytes(b"orphan")

    with pytest.raises(FileExistsError, match="orphan|premature"):
        _run(context, runtime)
    assert runtime.teacher_lengths == []


def test_phase2_resume_rejects_receipt_without_oracle(tmp_path: Path) -> None:
    context = _context(tmp_path)
    tokenizer = FakeLingTokenizer(tmp_path / "tokenizer")
    _prepare_corpus(context, tokenizer, (9_000,))
    runtime = _FakeRuntime(tokenizer, phase1_tokens=54_000)
    targets = context.run_dir / PHASE2_TARGET_DIRECTORY
    targets.mkdir()
    (targets / TARGET_MANIFEST_NAME).touch()
    (context.run_dir / PHASE2_COMPLETION_RECEIPT_NAME).write_bytes(b"orphan")

    with pytest.raises(RuntimeError, match="orphan completion receipt"):
        _run(context, runtime, resume=True)
    assert runtime.teacher_lengths == []


def test_production_projector_clones_only_phase1_checkpoint_frozen_tables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(tmp_path)
    context = dataclasses.replace(
        context,
        config=dataclasses.replace(
            context.config,
            student=dataclasses.replace(context.config.student, hidden_size=1),
        ),
    )
    monkeypatch.setattr(
        "ling_phase2.LingStudentConfig",
        lambda: SimpleNamespace(
            hidden_size=1,
            vocab_size=157_184,
            rms_norm_eps=1e-6,
        ),
    )
    final_weight = torch.tensor([2.0], dtype=torch.bfloat16)
    head_weight = torch.arange(157_184, dtype=torch.float32).to(torch.bfloat16).view(-1, 1)
    checkpoint = SimpleNamespace(
        model={
            "final_norm.weight": final_weight,
            "lm_head.weight": head_weight,
        }
    )

    projector = ProductionPhase2Runtime().build_teacher_projector(
        context,
        checkpoint,
    )

    assert isinstance(projector, FrozenTeacherProjector)
    assert torch.equal(projector.final_norm.weight, final_weight)
    assert torch.equal(projector.lm_head.weight, head_weight)
    assert projector.final_norm.weight.data_ptr() != final_weight.data_ptr()
    assert projector.lm_head.weight.data_ptr() != head_weight.data_ptr()
    assert all(not parameter.requires_grad for parameter in projector.final_norm.parameters())
    assert all(not parameter.requires_grad for parameter in projector.lm_head.parameters())


def test_production_phase2_runtime_drift_is_fatal_before_checkpoint_or_teacher_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(tmp_path)
    events: list[str] = []

    def reject_runtime(config: object, *, require_cuda: bool) -> object:
        del config
        assert require_cuda is True
        events.append("validate-runtime")
        raise RuntimeError("injected runtime drift")

    def forbidden_load(self: object, path: Path, expected: Provenance) -> object:
        del self, path, expected
        events.append("checkpoint")
        raise AssertionError("checkpoint touched before runtime preflight")

    monkeypatch.setattr(ling_phase2, "validate_runtime", reject_runtime, raising=False)
    monkeypatch.setattr(ProductionPhase2Runtime, "load_checkpoint", forbidden_load)

    with pytest.raises(RuntimeError, match="runtime drift"):
        run_phase2(
            context,
            tmp_path / "phase1-complete.pt",
            resume_manifest=None,
        )

    assert events == ["validate-runtime"]


def test_explicit_production_runtime_still_requires_early_runtime_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(tmp_path)
    events: list[str] = []

    def reject_runtime(config: object, *, require_cuda: bool) -> object:
        del config
        assert require_cuda is True
        events.append("validate-runtime")
        raise RuntimeError("explicit production runtime drift")

    def forbidden_load(self: object, path: Path, expected: Provenance) -> object:
        del self, path, expected
        events.append("checkpoint")
        raise AssertionError("checkpoint touched before explicit runtime preflight")

    monkeypatch.setattr(ling_phase2, "validate_runtime", reject_runtime)
    monkeypatch.setattr(ProductionPhase2Runtime, "load_checkpoint", forbidden_load)

    with pytest.raises(RuntimeError, match="explicit production runtime drift"):
        run_phase2(
            context,
            tmp_path / "phase1-complete.pt",
            resume_manifest=None,
            runtime=ProductionPhase2Runtime(),
        )

    assert events == ["validate-runtime"]


def test_production_phase2_provenance_drift_is_fatal_before_checkpoint_or_teacher_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(tmp_path)
    foreign_payload = {"run": "drifted"}
    foreign = Provenance(
        payload=foreign_payload,
        digest=hashlib.sha256(
            json.dumps(
                foreign_payload,
                separators=(",", ":"),
                sort_keys=True,
            ).encode()
        ).hexdigest(),
    )
    events: list[str] = []

    def validate(config: object, *, require_cuda: bool) -> object:
        del config
        assert require_cuda is True
        events.append("validate-runtime")
        return object()

    def build(config: object) -> Provenance:
        del config
        events.append("build-provenance")
        return foreign

    def forbidden_load(self: object, path: Path, expected: Provenance) -> object:
        del self, path, expected
        events.append("checkpoint")
        raise AssertionError("checkpoint touched before provenance preflight")

    monkeypatch.setattr(ling_phase2, "validate_runtime", validate, raising=False)
    monkeypatch.setattr(ling_phase2, "build_provenance", build, raising=False)
    monkeypatch.setattr(ProductionPhase2Runtime, "load_checkpoint", forbidden_load)

    with pytest.raises(RuntimeError, match="context provenance drift"):
        run_phase2(
            context,
            tmp_path / "phase1-complete.pt",
            resume_manifest=None,
        )

    assert events == ["validate-runtime", "build-provenance"]
