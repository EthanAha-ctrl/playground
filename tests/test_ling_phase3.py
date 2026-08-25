from __future__ import annotations

import copy
import subprocess
import sys
import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import pytest
import torch
from torch import Tensor, nn

import ling_phase3

from ling_checkpoint import (
    Boundary,
    CheckpointState,
    TokenCosineScheduler,
    save_checkpoint_atomic,
)
from ling_contract import CONFIG_PATH, Provenance, RunContext, TrainingCursor, load_config
from ling_loss import TeacherTargets, alignment_loss
from ling_student import StudentForward
from ling_phase3 import Phase3Runtime, Phase3TrainingState, run_phase3


WORKSPACE = Path(__file__).resolve().parents[1]


def _provenance() -> Provenance:
    payload = {"run": "phase3-test"}
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return Provenance(payload=payload, digest=hashlib.sha256(encoded).hexdigest())


def _context(tmp_path: Path) -> RunContext:
    config = load_config(CONFIG_PATH)
    config = dataclasses.replace(
        config,
        schedule=dataclasses.replace(config.schedule, valid_tokens_per_step=2),
        paths=dataclasses.replace(config.paths, output_root=tmp_path),
    )
    tmp_path.mkdir(parents=True, exist_ok=True)
    return RunContext(config=config, run_dir=tmp_path, provenance=_provenance())


def _phase1_checkpoint_state(
    provenance: Provenance, weight: float
) -> CheckpointState:
    cursor = TrainingCursor("phase1", 2, -1, -1, 17, 17, 3)
    scheduler = TokenCosineScheduler(600, 0.02, 3e-4, 0.1)
    scheduler.last_tokens = cursor.global_eligible_tokens
    corpus_estimate = {
        "file_size": 1_000,
        "mtime_ns": 123_456,
        "offsets": [250, 750],
        "sampled_rows": 2,
        "accepted_short_rows": 1,
        "deferred_rows": 1,
        "semantic_rejections": {},
        "token_quantiles": {
            "p0": 10,
            "p25": 10,
            "p50": 10,
            "p75": 20,
            "p100": 20,
        },
        "estimated_epoch_eligible_tokens": 600,
        "tokenizer_hashes": {"tokenizer.json": "a" * 64},
    }
    return CheckpointState(
        model={"weight": torch.tensor([weight])},
        optimizer={},
        scheduler=scheduler.state_dict(),
        cursor=cursor,
        provenance=provenance,
        rng_states={},
        elapsed_seconds=1.0,
        corpus_estimate=corpus_estimate,
        projected_total_tokens=scheduler.total_tokens,
        next_milestone_tokens=10_000_000,
        tensorboard_purge_step=cursor.global_eligible_tokens,
        publication_boundary=Boundary(
            "phase_complete", cursor.global_eligible_tokens, cursor.optimizer_steps
        ),
    )


class _TinyStudent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))


class _Runtime(Phase3Runtime):
    def _optimizer_state(
        self,
        step: int,
        global_tokens: int,
        scheduler: TokenCosineScheduler,
    ) -> dict[str, object]:
        common = {
            "lr": scheduler.lr(global_tokens),
            "betas": tuple(self.context.config.optimizer.betas),
            "eps": self.context.config.optimizer.eps,
            "weight_decay": self.context.config.optimizer.weight_decay,
        }
        moments = {
            "exp_avg": torch.zeros(1, dtype=torch.bfloat16),
            "exp_avg_sq": torch.zeros(1, dtype=torch.bfloat16),
        }
        return {
            "schema_version": 1,
            "body_indices": (0,),
            "fp32_indices": (1,),
            "body": {
                "state": {
                    0: {
                        "step": torch.tensor(float(step), dtype=torch.float32),
                        **copy.deepcopy(moments),
                    }
                },
                "param_groups": [
                    {
                        **common,
                        "amsgrad": False,
                        "maximize": False,
                        "foreach": False,
                        "capturable": False,
                        "differentiable": False,
                        "fused": False,
                        "decoupled_weight_decay": True,
                        "params": [0],
                    }
                ],
            },
            "fp32": {
                "state": {
                    0: {
                        "step": torch.tensor(step, dtype=torch.int64),
                        **copy.deepcopy(moments),
                    }
                },
                "param_groups": [{**common, "params": [0]}],
            },
        }

    def __init__(
        self,
        context: RunContext,
        *,
        fail_at: str | None = None,
        resume_publication: str = "complete",
        resume_complete: bool = False,
    ) -> None:
        self.context = context
        self.fail_at = fail_at
        self.resume_publication = resume_publication
        self.resume_complete = resume_complete
        self.events: list[str] = []
        self.forward_token_counts: list[int] = []
        self.prefetch_bounds: list[int] = []
        self.published_metrics: list[dict[str, float]] = []
        self.initial_global = 9_999_998
        self.initial_steps = 4
        estimate = 5_000_000
        scheduler = TokenCosineScheduler(
            estimate,
            context.config.schedule.warmup_fraction,
            context.config.optimizer.peak_lr,
            context.config.schedule.final_lr_fraction,
        )
        scheduler.last_tokens = self.initial_global
        self.checkpoint = SimpleNamespace(
            cursor=TrainingCursor(
                "phase1",
                2,
                -1,
                -1,
                self.initial_global,
                self.initial_global,
                self.initial_steps,
            ),
            publication_boundary=Boundary(
                "phase_complete", self.initial_global, self.initial_steps
            ),
            provenance=context.provenance,
            model={"model": "phase1"},
            optimizer=self._optimizer_state(
                self.initial_steps, self.initial_global, scheduler
            ),
            scheduler=scheduler.state_dict(),
            rng_states={"rng": "phase1"},
            elapsed_seconds=1.0,
            corpus_estimate={"estimated_epoch_eligible_tokens": estimate},
            projected_total_tokens=scheduler.total_tokens,
        )
        resumed_scheduler = TokenCosineScheduler(
            estimate,
            context.config.schedule.warmup_fraction,
            context.config.optimizer.peak_lr,
            context.config.schedule.final_lr_fraction,
        )
        resumed_scheduler.last_tokens = self.initial_global + 2
        self.resume_checkpoint = SimpleNamespace(
            cursor=TrainingCursor(
                "phase3",
                0,
                11,
                1,
                self.initial_global + 2,
                2,
                self.initial_steps + 1,
            ),
            publication_boundary=Boundary(
                "milestone", self.initial_global + 2, self.initial_steps + 1
            ),
            provenance=context.provenance,
            model={"model": "phase3"},
            optimizer=self._optimizer_state(
                self.initial_steps + 1, self.initial_global + 2, resumed_scheduler
            ),
            scheduler=resumed_scheduler.state_dict(),
            rng_states={"rng": "phase3"},
            elapsed_seconds=2.0,
            corpus_estimate={"estimated_epoch_eligible_tokens": estimate},
            projected_total_tokens=resumed_scheduler.total_tokens,
        )
        complete_scheduler = TokenCosineScheduler(
            estimate,
            context.config.schedule.warmup_fraction,
            context.config.optimizer.peak_lr,
            context.config.schedule.final_lr_fraction,
        )
        complete_scheduler.last_tokens = self.initial_global + 5
        self.complete_resume_checkpoint = SimpleNamespace(
            cursor=TrainingCursor(
                "complete",
                1,
                -1,
                2,
                self.initial_global + 5,
                5,
                self.initial_steps + 2,
            ),
            publication_boundary=Boundary(
                "phase_complete", self.initial_global + 5, self.initial_steps + 2
            ),
            provenance=context.provenance,
            model={"model": "phase3-complete"},
            optimizer=self._optimizer_state(
                self.initial_steps + 2, self.initial_global + 5, complete_scheduler
            ),
            scheduler=complete_scheduler.state_dict(),
            rng_states={"rng": "phase3-complete"},
            elapsed_seconds=3.0,
            corpus_estimate={"estimated_epoch_eligible_tokens": estimate},
            projected_total_tokens=complete_scheduler.total_tokens,
        )
        self.records = (
            self._record(0, "trajectory-0", 1),
            self._record(1, "trajectory-1", 1),
            self._record(2, "trajectory-2", 3),
        )
        self.manifest = SimpleNamespace(
            status="complete",
            provenance=context.provenance,
            digest="a" * 64,
            directory=context.run_dir / "targets",
            manifest_path=context.run_dir / "targets" / "manifest.json",
            shards=tuple(
                SimpleNamespace(
                    sequence_number=record.sequence_number,
                    trajectory_id=record.trajectory_id,
                    token_count=record.token_count,
                    eligible_count=record.eligible_count,
                    source_row=record.sequence_number + 10,
                )
                for record in self.records
            ),
        )
        self.eval_prompts = tuple(
            SimpleNamespace(prompt_id=f"eval-{index:03d}", token_ids=(1, 2))
            for index in range(100)
        )
        oracle_target = self._teacher((1, 2))
        terminal_logits = torch.zeros(157_184, dtype=torch.bfloat16)
        self.oracle = SimpleNamespace(
            manifest=SimpleNamespace(
                path=context.run_dir / "eval-oracle.safetensors",
                prompt_ids=tuple(prompt.prompt_id for prompt in self.eval_prompts),
                provenance=context.provenance,
            ),
            prompts=tuple(oracle_target for _ in self.eval_prompts),
            terminal_logits=tuple(terminal_logits for _ in self.eval_prompts),
            prompt_count=100,
        )
        self.receipt = SimpleNamespace(
            target_manifest_digest=self.manifest.digest,
            target_trajectory_ids=tuple(
                shard.trajectory_id for shard in self.manifest.shards
            ),
            oracle_manifest=self.oracle.manifest,
            provenance=context.provenance,
            digest="b" * 64,
        )
        self.resume_training_metrics = {
            "loss/total": 0.25,
            "progress/global_eligible_tokens": float(self.initial_global + 2),
            "progress/phase_eligible_tokens": 2.0,
            "progress/optimizer_steps": float(self.initial_steps + 1),
        }

    @staticmethod
    def _teacher(token_ids: Sequence[int]) -> TeacherTargets:
        values = torch.ones((len(token_ids), 2), dtype=torch.bfloat16)
        return TeacherTargets(
            router_inputs=tuple(values.clone() for _ in range(12)),
            final_output=values.clone(),
            token_ids=torch.tensor(tuple(token_ids), dtype=torch.int64),
        )

    def _record(self, sequence: int, trajectory_id: str, tokens: int):
        return SimpleNamespace(
            sequence_number=sequence,
            trajectory_id=trajectory_id,
            token_count=tokens,
            eligible_count=tokens,
            provenance=self.context.provenance,
            token_ids=torch.arange(1, tokens + 1, dtype=torch.int64),
            valid_mask=torch.ones(tokens, dtype=torch.bool),
            eligible_mask=torch.ones(tokens, dtype=torch.bool),
            hidden=self._teacher(tuple(range(1, tokens + 1))).router_inputs,
            final_output=self._teacher(tuple(range(1, tokens + 1))).final_output,
        )

    def _event(self, name: str) -> None:
        self.events.append(name)
        if self.fail_at == name:
            raise RuntimeError(f"injected {name} failure")

    def validate_environment(self, context: RunContext) -> Provenance:
        assert context is self.context
        self._event("runtime")
        return context.provenance

    def load_checkpoint(self, path: Path, provenance: Provenance):
        assert provenance == self.context.provenance
        self._event("checkpoint")
        if path.name == self.context.config.checkpoint.rolling_filename:
            if self.resume_complete:
                return self.complete_resume_checkpoint
            return self.resume_checkpoint
        return self.checkpoint

    def verify_target_manifest(self, path: Path, provenance: Provenance):
        del path
        assert provenance == self.context.provenance
        self._event("targets")
        return self.manifest

    def verify_completion_receipt(
        self, path: Path, provenance: Provenance, manifest: object, eval_path: Path
    ):
        del path
        assert provenance == self.context.provenance
        assert manifest is self.manifest
        assert eval_path == self.oracle.manifest.path
        self._event("receipt")
        return self.receipt

    def verify_eval_oracle(self, receipt: object, provenance: Provenance):
        assert receipt is self.receipt
        assert provenance == self.context.provenance
        self._event("oracle")
        return self.oracle

    def load_eval_prompts(self, context: RunContext):
        assert context is self.context
        self._event("prompts")
        return self.eval_prompts

    def preflight_student_runtime(self) -> None:
        self._event("student-preflight")

    def build_training_state(self, context: RunContext, checkpoint: object):
        assert context is self.context
        assert any(
            checkpoint is candidate
            for candidate in (
                self.checkpoint,
                self.resume_checkpoint,
                self.complete_resume_checkpoint,
            )
        )
        self._event("build")
        student = _TinyStudent()
        optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
        scheduler = TokenCosineScheduler(
            5_000_000,
            context.config.schedule.warmup_fraction,
            context.config.optimizer.peak_lr,
            context.config.schedule.final_lr_fraction,
        )
        scheduler.load_state_dict(checkpoint.scheduler)
        return Phase3TrainingState(
            student=student,
            optimizer=optimizer,
            scheduler=scheduler,
            parameters=tuple(student.parameters()),
        )

    def verify_resume_binding(
        self,
        path: Path,
        checkpoint: object,
        phase1_checkpoint: object,
        manifest: object,
        receipt: object,
    ):
        del path
        assert checkpoint is self.resume_checkpoint or checkpoint is self.complete_resume_checkpoint
        assert phase1_checkpoint is self.checkpoint
        assert manifest is self.manifest
        assert receipt is self.receipt
        self._event("binding")
        return SimpleNamespace(training_metrics=self.resume_training_metrics)

    def prepare_publication(self, boundary: Boundary, metrics: object) -> None:
        del boundary
        self.resume_training_metrics = dict(metrics)

    def iter_targets(self, manifest: object, bound: int):
        assert manifest is self.manifest
        self.prefetch_bounds.append(bound)
        yield from self.records

    def forward_student(self, state: Phase3TrainingState, record: object):
        self.forward_token_counts.append(record.token_count)
        scale = state.student.scale.to(dtype=torch.bfloat16)
        values = torch.ones((record.token_count, 2), dtype=torch.bfloat16) * scale
        output = StudentForward(
            router_inputs=tuple(values for _ in range(12)),
            final_output=values,
            logits=None,
        )
        target = TeacherTargets(record.hidden, record.final_output, record.token_ids)
        return alignment_loss(target, output, record.eligible_mask)

    def build_checkpoint_state(self, **values):
        return SimpleNamespace(**values)

    def save_checkpoint(self, state: object, destination: Path) -> None:
        label = "complete" if destination.name == "phase3-complete.pt" else "rolling"
        self._event(f"save:{label}")
        destination.write_text(label, encoding="utf-8")

    def ensure_complete_checkpoint(self, state: object, destination: Path) -> None:
        assert state is self.complete_resume_checkpoint
        self._event("ensure:complete")
        destination.write_text("complete", encoding="utf-8")

    def evaluate(self, state: Phase3TrainingState, prompts: object, oracle: object):
        del state
        assert prompts is self.eval_prompts
        assert oracle is self.oracle
        self._event("eval")
        return {"eval/teacher_entropy": 1.0, "eval/top1_agreement": 1.0}

    def publication_status(self, boundary: Boundary) -> str:
        expected = (
            self.complete_resume_checkpoint.publication_boundary
            if self.resume_complete
            else self.resume_checkpoint.publication_boundary
        )
        assert boundary == expected
        self._event("publication")
        return self.resume_publication

    def publish_tensorboard(self, boundary: Boundary, metrics: object) -> None:
        del boundary
        self.published_metrics.append(dict(metrics))
        self._event("tensorboard")

    def append_metrics(self, boundary: Boundary, metrics: object) -> None:
        del boundary, metrics
        self._event("jsonl")

    def run_oob(
        self,
        state: Phase3TrainingState,
        prompts: object,
        destination: Path,
        provenance: Provenance,
    ) -> Path:
        del state
        assert prompts is self.eval_prompts
        assert provenance == self.context.provenance
        self._event("oob")
        destination.write_text("oob", encoding="utf-8")
        return destination


def test_teacher_free_phase3_import_graph_never_loads_ling_teacher() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, types; import evaluate_ling_student; "
                "import run_ling_student_oob; "
                "import ling_phase3; "
                "import train_ling_student; "
                "sys.modules['ling_phase3']=types.SimpleNamespace(run_phase3=lambda *a, **k: None); "
                "runner=train_ling_student.ProductionControllerRuntime(); "
                "runner.run_phase3(None, None, None, None, resume=None); "
                "assert 'ling_teacher' not in sys.modules"
            ),
        ],
        cwd=WORKSPACE,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


def test_production_phase3_rejects_phase1_path_swap_before_binding_state_and_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provenance = _provenance()
    source = tmp_path / "phase1-complete.pt"
    replacement = tmp_path / "phase1-replacement.pt"
    save_checkpoint_atomic(_phase1_checkpoint_state(provenance, 1.0), source)
    save_checkpoint_atomic(_phase1_checkpoint_state(provenance, 2.0), replacement)
    real_load = torch.load
    swapped = False

    def load_then_swap(*args: object, **kwargs: object) -> object:
        nonlocal swapped
        payload = real_load(*args, **kwargs)
        if not swapped:
            replacement.replace(source)
            swapped = True
        return payload

    monkeypatch.setattr(torch, "load", load_then_swap)
    runtime = ling_phase3.ProductionPhase3Runtime()

    with pytest.raises(RuntimeError, match="identity changed"):
        runtime.load_checkpoint(source, provenance)

    assert runtime._phase1_state is None
    assert runtime._phase1_sha256 is None


@pytest.mark.parametrize(
    "failure",
    ("runtime", "checkpoint", "targets", "receipt", "oracle", "prompts", "student-preflight"),
)
def test_phase3_completes_every_preflight_before_training_allocation(
    tmp_path: Path,
    failure: str,
) -> None:
    context = _context(tmp_path)
    runtime = _Runtime(context, fail_at=failure)

    with pytest.raises(RuntimeError, match=f"injected {failure} failure"):
        run_phase3(
            context,
            tmp_path / "phase1-complete.pt",
            tmp_path / "targets" / "manifest.json",
            tmp_path / "eval-oracle.safetensors",
            resume=None,
            runtime=runtime,
            prefetch_bound=2,
        )

    assert "build" not in runtime.events


def test_phase3_consumes_every_complete_trajectory_and_publishes_ordered_boundaries(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    runtime = _Runtime(context)

    result = run_phase3(
        context,
        tmp_path / "phase1-complete.pt",
        tmp_path / "targets" / "manifest.json",
        tmp_path / "eval-oracle.safetensors",
        resume=None,
        runtime=runtime,
        prefetch_bound=2,
    )

    assert result.consumed_trajectory_ids == (
        "trajectory-0",
        "trajectory-1",
        "trajectory-2",
    )
    assert runtime.forward_token_counts == [1, 1, 3]
    assert runtime.prefetch_bounds == [2]
    assert result.cursor.global_eligible_tokens == runtime.initial_global + 5
    assert result.cursor.phase_eligible_tokens == 5
    assert result.cursor.optimizer_steps == runtime.initial_steps + 2
    assert result.teacher_construct_count == 0
    assert runtime.events[:8] == [
        "runtime",
        "checkpoint",
        "targets",
        "receipt",
        "oracle",
        "prompts",
        "student-preflight",
        "build",
    ]
    milestone = ["save:rolling", "eval", "tensorboard", "jsonl"]
    complete = [
        "save:rolling",
        "save:complete",
        "eval",
        "tensorboard",
        "jsonl",
        "oob",
    ]
    assert runtime.events[8:12] == milestone
    assert runtime.events[-6:] == complete
    assert result.complete_checkpoint.is_file()
    assert result.oob_report.is_file()


def test_production_phase3_forward_uses_compiled_static_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    student = _TinyStudent()
    optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
    scheduler = TokenCosineScheduler(10, 0.1, 1e-3, 0.1)
    calls: list[tuple[torch.Tensor, ...]] = []

    def compiled(*inputs: torch.Tensor):
        calls.append(inputs)
        total = student.scale.float().square()
        outputs = tuple(torch.zeros((8_192, 2), dtype=torch.bfloat16) for _ in range(13))
        components = torch.zeros((13, 2), dtype=torch.float32)
        return total, outputs, components

    state = Phase3TrainingState(
        student=student,
        optimizer=optimizer,
        scheduler=scheduler,
        parameters=tuple(student.parameters()),
        compiled_student=compiled,
    )
    tensors = tuple(torch.zeros((), dtype=torch.float32) for _ in range(7))
    monkeypatch.setattr(
        ling_phase3,
        "pack_static_microbatch",
        lambda records: SimpleNamespace(tensors=lambda: tensors),
    )

    report = ling_phase3.ProductionPhase3Runtime().forward_student(
        state,
        SimpleNamespace(),
    )

    assert len(calls) == 1
    assert len(calls[0]) == 7
    assert report.total.requires_grad


def test_phase3_resume_replays_manifest_but_skips_already_committed_prefix(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    runtime = _Runtime(context)
    rolling = tmp_path / context.config.checkpoint.rolling_filename

    result = run_phase3(
        context,
        tmp_path / "phase1-complete.pt",
        tmp_path / "targets" / "manifest.json",
        tmp_path / "eval-oracle.safetensors",
        resume=rolling,
        runtime=runtime,
        prefetch_bound=2,
    )

    assert runtime.forward_token_counts == [3]
    assert result.consumed_trajectory_ids == ("trajectory-2",)
    assert result.cursor.global_eligible_tokens == runtime.initial_global + 5
    assert result.cursor.phase_eligible_tokens == 5
    assert result.cursor.optimizer_steps == runtime.initial_steps + 2
    assert runtime.events[:10] == [
        "runtime",
        "checkpoint",
        "targets",
        "receipt",
        "oracle",
        "prompts",
        "checkpoint",
        "binding",
        "student-preflight",
        "build",
    ]
    assert runtime.events[10] == "publication"


def test_phase3_resume_repairs_checkpointed_but_unpublished_eval_before_replay(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    runtime = _Runtime(context, resume_publication="missing")

    run_phase3(
        context,
        tmp_path / "phase1-complete.pt",
        tmp_path / "targets" / "manifest.json",
        tmp_path / "eval-oracle.safetensors",
        resume=tmp_path / context.config.checkpoint.rolling_filename,
        runtime=runtime,
        prefetch_bound=2,
    )

    assert runtime.events[6:15] == [
        "checkpoint",
        "binding",
        "student-preflight",
        "build",
        "publication",
        "eval",
        "tensorboard",
        "jsonl",
        "save:rolling",
    ]
    repaired = runtime.published_metrics[0]
    assert repaired["loss/total"] == 0.25
    assert repaired["progress/phase_eligible_tokens"] == 2.0
    assert repaired["eval/top1_agreement"] == 1.0


def test_phase3_resume_rejects_unknown_publication_state_before_replay(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    runtime = _Runtime(context, resume_publication="corrupt")

    with pytest.raises(RuntimeError, match="publication status"):
        run_phase3(
            context,
            tmp_path / "phase1-complete.pt",
            tmp_path / "targets" / "manifest.json",
            tmp_path / "eval-oracle.safetensors",
            resume=tmp_path / context.config.checkpoint.rolling_filename,
            runtime=runtime,
            prefetch_bound=2,
        )

    assert runtime.forward_token_counts == []


def test_phase3_complete_resume_repairs_final_publication_and_runs_only_oob(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    runtime = _Runtime(
        context,
        resume_publication="missing",
        resume_complete=True,
    )

    result = run_phase3(
        context,
        tmp_path / "phase1-complete.pt",
        tmp_path / "targets" / "manifest.json",
        tmp_path / "eval-oracle.safetensors",
        resume=tmp_path / context.config.checkpoint.rolling_filename,
        runtime=runtime,
        prefetch_bound=2,
    )

    assert runtime.forward_token_counts == []
    assert result.cursor.phase == "complete"
    assert result.consumed_trajectory_ids == (
        "trajectory-0",
        "trajectory-1",
        "trajectory-2",
    )
    assert runtime.events[8:] == [
        "student-preflight",
        "build",
        "ensure:complete",
        "publication",
        "eval",
        "tensorboard",
        "jsonl",
        "oob",
    ]


def test_phase3_resume_binding_failure_is_before_gpu_build(tmp_path: Path) -> None:
    context = _context(tmp_path)
    runtime = _Runtime(context, fail_at="binding")

    with pytest.raises(RuntimeError, match="injected binding failure"):
        run_phase3(
            context,
            tmp_path / "phase1-complete.pt",
            tmp_path / "targets" / "manifest.json",
            tmp_path / "eval-oracle.safetensors",
            resume=tmp_path / context.config.checkpoint.rolling_filename,
            runtime=runtime,
            prefetch_bound=2,
        )

    assert "build" not in runtime.events


@pytest.mark.parametrize(
    "field,value,match",
    (
        ("phase_eligible_tokens", 3, "eligible-token prefix"),
        ("global_eligible_tokens", 9_999_999, "global-token baseline"),
        ("physical_row", 10, "source row"),
        ("optimizer_steps", 4, "optimizer-step baseline"),
    ),
)
def test_phase3_resume_cursor_must_equal_verified_manifest_prefix_before_build(
    tmp_path: Path,
    field: str,
    value: int,
    match: str,
) -> None:
    context = _context(tmp_path)
    runtime = _Runtime(context)
    runtime.resume_checkpoint.cursor = dataclasses.replace(
        runtime.resume_checkpoint.cursor, **{field: value}
    )

    with pytest.raises(RuntimeError, match=match):
        run_phase3(
            context,
            tmp_path / "phase1-complete.pt",
            tmp_path / "targets" / "manifest.json",
            tmp_path / "eval-oracle.safetensors",
            resume=tmp_path / context.config.checkpoint.rolling_filename,
            runtime=runtime,
            prefetch_bound=2,
        )

    assert "build" not in runtime.events


def test_phase3_resume_rejects_phase1_scheduler_or_corpus_drift_before_build(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    runtime = _Runtime(context)
    drifted = dict(runtime.resume_checkpoint.scheduler)
    drifted["total_tokens"] += 1
    runtime.resume_checkpoint.scheduler = drifted

    with pytest.raises(RuntimeError, match="scheduler immutable"):
        run_phase3(
            context,
            tmp_path / "phase1-complete.pt",
            tmp_path / "targets" / "manifest.json",
            tmp_path / "eval-oracle.safetensors",
            resume=tmp_path / context.config.checkpoint.rolling_filename,
            runtime=runtime,
            prefetch_bound=2,
        )

    assert "build" not in runtime.events


@pytest.mark.parametrize(
    ("corruption", "match"),
    (
        ("string_param_groups", "param_groups"),
        ("weight_decay", "weight_decay"),
        ("partition", "partition.*Phase 1"),
        ("params", "parameter IDs"),
        ("state_ids", "state parameter IDs"),
        ("learning_rate", "learning rate"),
        ("body_flag", "foreach"),
    ),
)
def test_phase3_resume_rejects_optimizer_contract_corruption_before_build(
    tmp_path: Path,
    corruption: str,
    match: str,
) -> None:
    context = _context(tmp_path)
    runtime = _Runtime(context)
    optimizer = copy.deepcopy(runtime.resume_checkpoint.optimizer)
    body = optimizer["body"]
    fp32 = optimizer["fp32"]

    if corruption == "string_param_groups":
        fp32["param_groups"] = "corrupt"
    elif corruption == "weight_decay":
        fp32["param_groups"][0]["weight_decay"] = 9.0
    elif corruption == "partition":
        optimizer["body_indices"] = (1,)
        optimizer["fp32_indices"] = (0,)
    elif corruption == "params":
        fp32["param_groups"][0]["params"] = [0, 0]
    elif corruption == "state_ids":
        fp32["state"] = {1: fp32["state"][0]}
    elif corruption == "learning_rate":
        fp32["param_groups"][0]["lr"] += 1e-6
    elif corruption == "body_flag":
        body["param_groups"][0]["foreach"] = True
    else:  # pragma: no cover - parametrization is deliberately exhaustive.
        raise AssertionError(corruption)
    runtime.resume_checkpoint.optimizer = optimizer

    with pytest.raises(RuntimeError, match=match):
        run_phase3(
            context,
            tmp_path / "phase1-complete.pt",
            tmp_path / "targets" / "manifest.json",
            tmp_path / "eval-oracle.safetensors",
            resume=tmp_path / context.config.checkpoint.rolling_filename,
            runtime=runtime,
            prefetch_bound=2,
        )

    assert "build" not in runtime.events


def test_phase3_target_record_requires_explicit_provenance(tmp_path: Path) -> None:
    context = _context(tmp_path)
    runtime = _Runtime(context)
    del runtime.records[0].provenance

    with pytest.raises(RuntimeError, match="target record provenance is missing"):
        run_phase3(
            context,
            tmp_path / "phase1-complete.pt",
            tmp_path / "targets" / "manifest.json",
            tmp_path / "eval-oracle.safetensors",
            resume=None,
            runtime=runtime,
            prefetch_bound=2,
        )

    assert runtime.forward_token_counts == []


def test_phase3_composite_optimizer_strictly_restores_phase1_state() -> None:
    from ling_phase1 import _CompositeAdamW as Phase1CompositeAdamW

    options = {
        "lr": 0.01,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0.1,
    }
    phase1_parameters = (
        nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16)),
        nn.Parameter(torch.tensor([2.0], dtype=torch.float32)),
    )
    phase1_optimizer = Phase1CompositeAdamW(phase1_parameters, **options)
    sum(value.float().square().sum() for value in phase1_parameters).backward()
    phase1_optimizer.step()

    phase3_parameters = (
        nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16)),
        nn.Parameter(torch.tensor([2.0], dtype=torch.float32)),
    )
    phase3_optimizer = ling_phase3._CompositeAdamW(phase3_parameters, **options)
    phase3_optimizer.load_state_dict(phase1_optimizer.state_dict())
    ling_phase3._validate_optimizer_moments(
        phase3_optimizer,
        phase3_parameters,
        require_initialized=True,
    )

    states = phase3_optimizer.state
    assert states[phase3_parameters[0]]["exp_avg"].dtype is torch.bfloat16
    assert states[phase3_parameters[1]]["exp_avg"].dtype is torch.bfloat16
    assert int(states[phase3_parameters[0]]["step"].item()) == 1
    assert int(states[phase3_parameters[1]]["step"].item()) == 1

    states[phase3_parameters[1]]["step"].add_(1)
    with pytest.raises(RuntimeError, match="step counts diverged"):
        ling_phase3._validate_optimizer_moments(
            phase3_optimizer,
            phase3_parameters,
            require_initialized=True,
        )


def _binding_document(state_digest: str) -> dict[str, object]:
    return ling_phase3._binding_document(
        {
            "schema_version": 1,
            "provenance_digest": _provenance().digest,
            "checkpoint_state_digest": state_digest,
            "checkpoint_boundary": {
                "kind": "milestone",
                "global_tokens": 10_000_000,
                "optimizer_steps": 5,
            },
            "checkpoint_cursor": {"phase": "phase3"},
            "phase1": {"checkpoint_sha256": "1" * 64},
            "target_manifest": {"digest": "2" * 64},
            "completion_receipt": {"digest": "3" * 64},
            "eval_oracle": {"data_digest": "4" * 64},
            "training_metrics": {"loss/total": 0.5},
        }
    )


def test_binding_temp_is_durable_before_checkpoint_and_matching_crash_recovers(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "rolling.pt"
    state_digest = "a" * 64
    document = _binding_document(state_digest)

    def publish_checkpoint() -> None:
        assert ling_phase3._binding_temporary(checkpoint).is_file()
        checkpoint.write_bytes(b"new-checkpoint")
        raise RuntimeError("injected checkpoint publication failure")

    with pytest.raises(RuntimeError, match="injected checkpoint"):
        ling_phase3._publish_checkpoint_and_binding(
            checkpoint, document, publish_checkpoint
        )

    assert ling_phase3._binding_temporary(checkpoint).is_file()
    recovered = ling_phase3._load_or_recover_binding(checkpoint, state_digest)
    assert recovered == document
    assert ling_phase3._binding_path(checkpoint).is_file()
    assert not ling_phase3._binding_temporary(checkpoint).exists()


def test_old_checkpoint_with_new_binding_temp_fails_loudly(tmp_path: Path) -> None:
    checkpoint = tmp_path / "rolling.pt"
    checkpoint.write_bytes(b"old-checkpoint")
    old_document = _binding_document("a" * 64)
    ling_phase3._write_binding_temporary(checkpoint, old_document)
    ling_phase3._finalize_binding(checkpoint)
    new_document = _binding_document("b" * 64)
    ling_phase3._write_binding_temporary(checkpoint, new_document)

    with pytest.raises(RuntimeError, match="stale Phase 3 binding temporary"):
        ling_phase3._load_or_recover_binding(checkpoint, "a" * 64)


def test_complete_checkpoint_identity_digest_covers_every_checkpoint_field() -> None:
    state = SimpleNamespace(
        model={"weight": torch.tensor([1.0])},
        optimizer={"step": torch.tensor(1)},
        scheduler={"last_tokens": 10},
        cursor=TrainingCursor("phase3", 0, 3, 2, 10, 4, 1),
        provenance=_provenance(),
        rng_states={"torch": torch.tensor([1], dtype=torch.uint8)},
        elapsed_seconds=1.0,
        corpus_estimate={"estimate": 10},
        projected_total_tokens=11,
        next_milestone_tokens=10_000_000,
        tensorboard_purge_step=10,
        publication_boundary=Boundary("milestone", 10, 1),
    )
    original = ling_phase3._checkpoint_state_digest(state)
    replacements = {
        "model": {"weight": torch.tensor([2.0])},
        "optimizer": {"step": torch.tensor(2)},
        "scheduler": {"last_tokens": 11},
        "cursor": TrainingCursor("phase3", 0, 3, 2, 11, 5, 1),
        "provenance": Provenance(
            {"run": "different"},
            hashlib.sha256(b'{"run":"different"}').hexdigest(),
        ),
        "rng_states": {"torch": torch.tensor([2], dtype=torch.uint8)},
        "elapsed_seconds": 2.0,
        "corpus_estimate": {"estimate": 11},
        "projected_total_tokens": 12,
        "next_milestone_tokens": 20_000_000,
        "tensorboard_purge_step": 11,
        "publication_boundary": Boundary("milestone", 11, 1),
    }
    for field, replacement in replacements.items():
        values = dict(vars(state))
        values[field] = replacement
        assert ling_phase3._checkpoint_state_digest(SimpleNamespace(**values)) != original


def test_complete_checkpoint_copy_never_overwrites_existing_destination(
    tmp_path: Path,
) -> None:
    source = tmp_path / "rolling.pt"
    destination = tmp_path / "phase3-complete.pt"
    source.write_bytes(b"new-complete")
    destination.write_bytes(b"existing-complete")

    with pytest.raises(FileExistsError, match="already exists"):
        ling_phase3._copy_file_atomic(source, destination)

    assert destination.read_bytes() == b"existing-complete"
    assert not (tmp_path / "phase3-complete.pt.tmp").exists()


def test_oob_report_binds_complete_checkpoint_and_validates_every_record() -> None:
    prompts = tuple(
        SimpleNamespace(prompt_id=f"eval-{index:03d}", token_ids=(1, 2))
        for index in range(100)
    )
    records = [
        {
            "prompt_id": prompt.prompt_id,
            "prompt_token_ids": [1, 2],
            "generated_token_ids": [3] * 256,
            "text": "ok",
            "stop_reason": "max_new_tokens",
            "elapsed_seconds": 1.0,
        }
        for prompt in prompts
    ]
    payload = {
        "schema_version": 1,
        "status": "complete",
        "provenance_digest": _provenance().digest,
        "complete_checkpoint_sha256": "c" * 64,
        "max_new_tokens": 256,
        "prompt_count": 100,
        "prompts": records,
    }

    ling_phase3._validate_oob_report(
        payload, prompts, _provenance(), "c" * 64, max_context=131_072
    )
    with pytest.raises(RuntimeError, match="identity drift"):
        ling_phase3._validate_oob_report(
            payload, prompts, _provenance(), "d" * 64, max_context=131_072
        )
    records[7]["stop_reason"] = "context_exhausted"
    with pytest.raises(RuntimeError, match="context invariant"):
        ling_phase3._validate_oob_report(
            payload, prompts, _provenance(), "c" * 64, max_context=258
        )
    records[7]["stop_reason"] = "max_new_tokens"
    records[7]["generated_token_ids"] = [157_184]
    with pytest.raises(RuntimeError, match="generated tokens"):
        ling_phase3._validate_oob_report(
            payload, prompts, _provenance(), "c" * 64, max_context=131_072
        )


def test_final_json_publication_does_not_overwrite_fsync_race_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "phase3-oob.json"
    competitor = b'{"winner":"competitor"}\n'
    real_fsync = ling_phase3.os.fsync
    injected = False

    def fsync_then_publish_competitor(descriptor: int) -> None:
        nonlocal injected
        real_fsync(descriptor)
        if not injected:
            destination.write_bytes(competitor)
            injected = True

    monkeypatch.setattr(ling_phase3.os, "fsync", fsync_then_publish_competitor)

    with pytest.raises(FileExistsError, match="already exists"):
        ling_phase3._write_json_atomic(destination, {"winner": "phase3"})

    assert destination.read_bytes() == competitor
