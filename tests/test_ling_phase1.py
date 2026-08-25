from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import math
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import ling_checkpoint
import ling_observability
from ling_checkpoint import MILESTONE_INTERVAL_TOKENS
from ling_contract import Provenance, RunContext, load_config, resolved_config_payload
from ling_data import CorpusEstimate, LogicalConversation, pack_short, sample_offsets
from ling_loss import AlignmentReport, TeacherTargets
from ling_launch import capture_launch_invocation
from ling_observability import (
    PROFILE_REQUIRED_ENVIRONMENT,
    ProfileExecutionIdentity,
    ProfileReceipt,
    ProfileSample,
)
from ling_student import StudentForward
from run_ling_student_oob import GenerationResult


def _provenance() -> Provenance:
    payload = {"fixture": "phase1"}
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return Provenance(payload, hashlib.sha256(encoded).hexdigest())


def _context(tmp_path: Path) -> RunContext:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"fixture":true}\n', encoding="utf-8")
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"fixture":true}\n', encoding="utf-8")
    config = load_config(Path("configs/ling_router_distillation.json"))
    config = dataclasses.replace(
        config,
        paths=dataclasses.replace(
            config.paths,
            structured_corpus=corpus,
            eval_prompts=prompts,
            output_root=tmp_path / "run",
        ),
    )
    return RunContext(config, config.paths.output_root, _provenance())


def _launch(context: RunContext, monkeypatch: pytest.MonkeyPatch):
    source_config = context.run_dir.parent / "source-config.json"
    source_config.write_text(
        json.dumps(resolved_config_payload(context.config), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    argv = ("--config", str(source_config.absolute()))
    cmdline = (str(Path(__import__("sys").executable).absolute()), *argv)
    raw = b"\0".join(__import__("os").fsencode(value) for value in cmdline) + b"\0"
    monkeypatch.setattr("ling_launch._process_cmdline", lambda pid: (raw, cmdline))
    return capture_launch_invocation(
        argv,
        executable=Path(__import__("sys").executable),
        config_path=source_config.absolute(),
        expected_config=context.config,
    )


def _profile_identity(
    context: RunContext,
    launch,
    monkeypatch: pytest.MonkeyPatch,
) -> ProfileExecutionIdentity:
    uuid = "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9"
    for name, expected in PROFILE_REQUIRED_ENVIRONMENT.items():
        monkeypatch.setenv(name, expected)
    monkeypatch.setattr(ling_observability.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ling_observability.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(ling_observability.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        ling_observability.torch.cuda,
        "get_device_properties",
        lambda logical: __import__("types").SimpleNamespace(
            uuid=uuid.removeprefix("GPU-"),
            name="NVIDIA RTX 6000 Ada Generation",
            major=8,
            minor=9,
        ),
    )
    monkeypatch.setattr(
        ling_observability,
        "build_provenance",
        lambda config: context.provenance,
    )
    return ling_observability.capture_profile_execution_identity(
        "serial_baseline",
        launch=launch,
        expected_config=context.config,
        context_digest=context.provenance.digest,
    )


def _conversation(row: int, token_count: int = 12) -> LogicalConversation:
    return LogicalConversation(
        input_ids=tuple(range(10, 10 + token_count)),
        valid_mask=(True,) * token_count,
        eligible_mask=(True,) * token_count,
        assistant_prefix_ids=(7,),
        physical_row=row,
    )


class _TinyStudent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5, dtype=torch.bfloat16))

    def forward(self, input_ids, attention, *, return_logits=False):
        del attention, return_logits
        hidden = self.weight.expand(input_ids.numel(), 1)
        return StudentForward((hidden,) * 12, hidden, None)


class _Writer:
    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []
        self.flushed = 0
        self.closed = 0

    def add_scalar(self, name: str, value: float, step: int) -> None:
        self.scalars.append((name, value, step))

    def flush(self) -> None:
        self.flushed += 1

    def close(self) -> None:
        self.closed += 1


class _Teacher:
    instances: list["_Teacher"] = []

    def __init__(self, config, *, mode, artifact_wall_observer=None) -> None:
        assert mode == __import__("ling_teacher").COMPILE_ONLY
        self.config = config
        self.artifact_wall_observer = artifact_wall_observer
        self.requests: list[tuple[tuple[int, ...], ...]] = []
        self.target_refs: list[weakref.ReferenceType[TeacherTargets]] = []
        self._next_batch_id = 0
        self._pending: dict[int, tuple[object, torch.Tensor]] = {}
        self.pipeline = SimpleNamespace(
            fifo=SimpleNamespace(
                snapshot=lambda: SimpleNamespace(
                    depth=len(self._pending),
                    max_depth=16,
                    max_reorder_depth=1,
                    producer_reservations=(1, 1),
                    student_empty_waits=0,
                )
            )
        )
        self.closed = False
        self.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.closed = True

    def collect(self, requests):
        if self.closed:
            raise RuntimeError("test teacher collect called after context exit")
        streams = tuple(tuple(request.token_ids) for request in requests)
        self.requests.append(streams)
        def load_artifacts():
            targets = []
            for stream in streams:
                token_ids = torch.tensor(stream, dtype=torch.int64)
                hidden = tuple(
                    torch.full((len(stream), 1), 0.25, dtype=torch.bfloat16)
                    for _ in range(12)
                )
                target = TeacherTargets(
                    hidden,
                    torch.full((len(stream), 1), 0.25, dtype=torch.bfloat16),
                    token_ids,
                )
                self.target_refs.append(weakref.ref(target))
                targets.append(target)
            return tuple(targets)

        if self.artifact_wall_observer is None:
            return load_artifacts()
        return self.artifact_wall_observer(load_artifacts)

    def submit_spans(self, batch, requests, *, dummy_token_id):
        assert dummy_token_id == 1
        streams = tuple(tuple(request.token_ids) for request in requests)
        self.requests.append(streams)
        payload = torch.zeros((13, 8192, 1), dtype=torch.bfloat16)
        offset = 0
        for stream in streams:
            stop = offset + len(stream)
            payload[:, offset:stop].fill_(0.25)
            offset = stop
        batch_id = self._next_batch_id
        self._next_batch_id += 1
        self._pending[batch_id] = (batch, payload)
        return SimpleNamespace(batch_id=batch_id)

    def consume_next(self, batch_id):
        batch, payload = self._pending[batch_id]
        return SimpleNamespace(batch_id=batch_id, cpu_batch=batch, payload=payload)

    def release(self, consumed):
        del self._pending[consumed.batch_id]

    def abort(self, error: BaseException):
        raise RuntimeError("test pinned fleet aborted") from error

    def fail_and_close(self, error: BaseException) -> None:
        del error
        self._pending.clear()
        self.closed = True

    def close(self) -> None:
        if self._pending:
            raise RuntimeError("test pinned fleet has unreleased batches")
        self.closed = True


def _assemble_width_one(batch, logical):
    storage = torch.zeros((13, batch.input_ids.numel(), 1), dtype=torch.bfloat16)
    for span, target in zip(batch.spans, logical, strict=True):
        for slot, hidden in enumerate(target.router_inputs):
            storage[slot, span.start : span.stop].copy_(hidden)
        storage[-1, span.start : span.stop].copy_(target.final_output)
    assembled = TeacherTargets(
        tuple(storage[index] for index in range(12)),
        storage[-1],
        batch.input_ids.clone(),
    )
    _ASSEMBLED_REFS.append(weakref.ref(assembled))
    return assembled


_ASSEMBLED_REFS: list[weakref.ReferenceType[TeacherTargets]] = []


def _serial_profile_receipt() -> ProfileReceipt:
    cuda_always = {
        "student_target_h2d": 0.01,
        "student_forward_loss": 0.01,
        "loss_finite_check": 0.01,
        "student_backward": 0.01,
    }
    all_cuda = {
        *cuda_always,
        "gradient_clip",
        "optimizer_step",
        "finite_checks",
    }
    samples = []
    for index in range(20):
        cuda = dict(cuda_always)
        if index == 14:
            cuda.update(
                {
                    "finite_checks": 0.01,
                    "gradient_clip": 0.01,
                    "optimizer_step": 0.01,
                }
            )
        host = {
            "teacher_forward_hidden": 0.02,
            "teacher_artifact_load": 0.02,
            "target_assembly": 0.02,
            "student_target_h2d": 0.02,
            "student_forward_loss": 0.02,
            "loss_finite_check": 0.02,
            "student_backward": 0.02,
            "finite_checks": 0.02 if index == 14 else 0.0,
            "gradient_clip": 0.02 if index == 14 else 0.0,
            "optimizer_step": 0.02 if index == 14 else 0.0,
            "tokenize_pack": 0.02,
            "metrics_fsync": 0.02,
            "checkpoint": 0.0,
            "evaluation": 0.0,
        }
        samples.append(
            ProfileSample(
                index=index,
                physical_tokens=8_192,
                eligible_tokens=8_000,
                host_wall_seconds=host,
                cuda_seconds=cuda,
            )
        )
    return ProfileReceipt(
        schema_version=1,
        profile_kind="serial_baseline",
        warmups=2,
        samples=tuple(samples),
        component_mfu={},
        unavailable_component_mfu={
            **{name: "FLOP model unavailable" for name in all_cuda},
            "teacher_forward_hidden": (
                "EngineCore child-process boundary prevents CUDA-event timing"
            ),
        },
    )


def _loss(teacher, student, mask):
    del teacher
    total = (student.final_output[mask].float() - 1.0).square().mean()
    metric = total.detach()
    return AlignmentReport(
        total=total,
        component_mse=(metric,) * 13,
        component_cosine_loss=(metric,) * 13,
        metrics={"loss/total": metric},
    )


def test_phase1_static_step_uses_seven_tensor_compiled_boundary() -> None:
    import ling_phase1

    tokens = 8_192
    batch = SimpleNamespace(
        input_ids=torch.arange(tokens, dtype=torch.int64),
        positions=torch.arange(tokens, dtype=torch.int64),
        cu_seqlens=torch.tensor([0, tokens], dtype=torch.int32),
        valid_mask=torch.ones(tokens, dtype=torch.bool),
        eligible_mask=torch.ones(tokens, dtype=torch.bool),
    )
    values = torch.zeros((tokens, 1), dtype=torch.bfloat16)
    targets = TeacherTargets((values,) * 12, values)
    calls: list[tuple[torch.Tensor, ...]] = []

    def compiled(*inputs: torch.Tensor):
        calls.append(inputs)
        total = torch.ones((), dtype=torch.float32, requires_grad=True)
        outputs = tuple(values.clone() for _ in range(13))
        components = torch.zeros((13, 2), dtype=torch.float32)
        return total, outputs, components

    output, report = ling_phase1._forward_static_student(compiled, batch, targets)

    assert len(calls) == 1
    assert len(calls[0]) == 7
    assert calls[0][2].shape == (257,)
    assert torch.equal(calls[0][2][2:], torch.full((255,), tokens, dtype=torch.int32))
    assert calls[0][5].shape == (13, tokens, 1)
    assert len(output.router_inputs) == 12
    assert report.total.item() == 1.0


def test_phase1_pinned_static_step_passes_fixed_payload_without_stack() -> None:
    import ling_phase1

    tokens = 8_192
    batch = SimpleNamespace(
        input_ids=torch.arange(tokens, dtype=torch.int64),
        positions=torch.arange(tokens, dtype=torch.int64),
        cu_seqlens=torch.tensor([0, tokens], dtype=torch.int32),
        valid_mask=torch.ones(tokens, dtype=torch.bool),
        eligible_mask=torch.ones(tokens, dtype=torch.bool),
    )
    payload = torch.empty((13, tokens, 1536), dtype=torch.bfloat16, device="meta")
    seen: list[torch.Tensor] = []

    def compiled(*inputs: torch.Tensor):
        seen.append(inputs[5])
        total = torch.ones((), dtype=torch.float32, requires_grad=True)
        outputs = tuple(
            torch.empty((tokens, 1536), dtype=torch.bfloat16, device="meta")
            for _ in range(13)
        )
        components = torch.zeros((13, 2), dtype=torch.float32)
        return total, outputs, components

    output, report = ling_phase1._forward_static_student_pinned(
        compiled,
        batch,
        payload,
    )

    assert seen == [payload]
    assert len(output.router_inputs) == 12
    assert report.total.item() == 1.0


def test_phase1_pinned_training_step_releases_only_after_backward_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_phase1

    trace: list[str] = []
    cpu_batch = SimpleNamespace(
        to=lambda device: SimpleNamespace(
            input_ids=torch.zeros(8192, dtype=torch.int64),
            eligible_mask=torch.ones(8192, dtype=torch.bool),
            valid_count=8192,
            eligible_count=8192,
        )
    )
    consumed = SimpleNamespace(
        cpu_batch=cpu_batch,
        payload=torch.empty((13, 8192, 1536), dtype=torch.bfloat16, device="meta"),
    )

    class Fleet:
        def release(self, value) -> None:
            assert value is consumed
            trace.append("release")

        def abort(self, error: BaseException) -> None:
            raise AssertionError(f"unexpected abort: {error}")

    class Accumulation:
        def backward(self, total, *, valid_positions, eligible_tokens) -> None:
            del total, valid_positions, eligible_tokens
            trace.append("backward")

    total = torch.ones((), dtype=torch.float32, requires_grad=True)
    hidden = torch.zeros((8192, 1), dtype=torch.bfloat16)
    output = StudentForward((hidden,) * 12, hidden, None)
    report = AlignmentReport(
        total=total,
        component_mse=(total.detach(),) * 13,
        component_cosine_loss=(total.detach(),) * 13,
        metrics={},
    )

    def forward(compiled, batch, payload):
        del compiled, batch, payload
        trace.append("forward")
        return output, report

    monkeypatch.setattr(ling_phase1, "_forward_static_student_pinned", forward)
    monkeypatch.setattr(
        ling_phase1,
        "_cuda_synchronize",
        lambda device: trace.append("sync"),
    )

    result = ling_phase1._run_pinned_training_step(
        Fleet(),
        consumed,
        compiled_student=object(),
        device=torch.device("cuda:0"),
        accumulation=Accumulation(),
    )

    assert result.batch.eligible_count == 8192
    assert result.output is output
    assert result.report is report
    assert trace == ["forward", "sync", "backward", "sync", "release"]


def test_phase1_pinned_training_step_aborts_without_recycling_on_backward_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_phase1

    trace: list[str] = []
    cpu_batch = SimpleNamespace(
        to=lambda device: SimpleNamespace(
            input_ids=torch.zeros(8192, dtype=torch.int64),
            eligible_mask=torch.ones(8192, dtype=torch.bool),
            valid_count=8192,
            eligible_count=8192,
        )
    )
    consumed = SimpleNamespace(
        cpu_batch=cpu_batch,
        payload=torch.empty((13, 8192, 1536), dtype=torch.bfloat16, device="meta"),
    )

    class Fleet:
        def release(self, value) -> None:
            del value
            trace.append("release")

        def abort(self, error: BaseException) -> None:
            trace.append(f"abort:{error}")
            raise RuntimeError("fleet aborted") from error

    class Accumulation:
        def backward(self, total, *, valid_positions, eligible_tokens) -> None:
            del total, valid_positions, eligible_tokens
            raise RuntimeError("backward exploded")

    report = AlignmentReport(
        total=torch.ones((), dtype=torch.float32, requires_grad=True),
        component_mse=(torch.zeros(()),) * 13,
        component_cosine_loss=(torch.zeros(()),) * 13,
        metrics={},
    )
    monkeypatch.setattr(
        ling_phase1,
        "_forward_static_student_pinned",
        lambda compiled, batch, payload: (
            StudentForward(
                (torch.zeros((8192, 1), dtype=torch.bfloat16),) * 12,
                torch.zeros((8192, 1), dtype=torch.bfloat16),
                None,
            ),
            report,
        ),
    )
    monkeypatch.setattr(ling_phase1, "_cuda_synchronize", lambda device: None)

    with pytest.raises(RuntimeError, match="fleet aborted"):
        ling_phase1._run_pinned_training_step(
            Fleet(),
            consumed,
            compiled_student=object(),
            device=torch.device("cuda:0"),
            accumulation=Accumulation(),
        )

    assert trace == ["abort:backward exploded"]


def test_phase1_pinned_prefetch_is_bounded_and_consumed_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_phase1

    monkeypatch.setattr(ling_phase1, "logical_teacher_requests", lambda batch: (object(),))

    events: list[tuple[str, int]] = []

    class Fleet:
        def submit_spans(self, batch, requests, *, dummy_token_id):
            del requests
            assert dummy_token_id == 1
            events.append(("submit", batch.batch_id))
            return SimpleNamespace(batch_id=batch.batch_id)

        def consume_next(self, batch_id):
            events.append(("consume", batch_id))
            return SimpleNamespace(
                batch_id=batch_id,
                cpu_batch=SimpleNamespace(batch_id=batch_id),
                payload=torch.empty(
                    (13, 8192, 1536), dtype=torch.bfloat16, device="meta"
                ),
            )

    batches = tuple(SimpleNamespace(batch_id=index) for index in range(20))
    fleet = Fleet()
    consumed = []
    last_flags = []
    window_flags = []
    for (
        submitted,
        submitted_at,
        is_last,
        is_window_last,
    ) in ling_phase1._iter_pinned_phase1_batches(
        fleet,
        iter(batches),
        dummy_token_id=1,
    ):
        consumed.append((fleet.consume_next(submitted.batch_id), submitted_at))
        last_flags.append(is_last)
        window_flags.append(is_window_last)

    assert [item.batch_id for item, ignored in consumed] == list(range(20))
    assert all(seconds > 0 for ignored, seconds in consumed)
    assert events[:16] == [("submit", index) for index in range(16)]
    assert events[16] == ("consume", 0)
    assert events[17] == ("consume", 1)
    assert last_flags == [False] * 19 + [True]
    assert window_flags == [False] * 15 + [True, False, False, False, True]


def test_phase1_periodic_eval_uses_pinned_slot_then_releases_after_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_phase1

    trace: list[str] = []
    payload = torch.zeros((13, 8192, 1536), dtype=torch.bfloat16)
    prompts = (
        SimpleNamespace(prompt_id="a", token_ids=(1, 2, 3)),
        SimpleNamespace(prompt_id="b", token_ids=(4, 5)),
    )

    class Fleet:
        def submit_spans(self, batch, requests, *, dummy_token_id):
            assert batch.eligible_count == 5
            assert tuple(batch.input_ids[:5].tolist()) == (1, 2, 3, 4, 5)
            assert set(batch.input_ids[5:].tolist()) == {dummy_token_id}
            assert tuple(requests) == prompts
            trace.append("submit")
            return SimpleNamespace(batch_id=7)

        def consume_next(self, batch_id):
            assert batch_id == 7
            trace.append("consume")
            return SimpleNamespace(batch_id=7, payload=payload)

        def release(self, consumed):
            assert consumed.batch_id == 7
            trace.append("release")

        def abort(self, error):
            raise AssertionError(f"unexpected eval abort: {error}")

    student = nn.Linear(1, 1, bias=False)

    def evaluate(student_arg, prompt_values, source):
        assert student_arg is student
        assert tuple(prompt_values) == prompts
        targets = tuple(source.collect(prompt_values))
        assert [target.final_output.shape for target in targets] == [
            torch.Size((3, 1536)),
            torch.Size((2, 1536)),
        ]
        assert tuple(targets[0].token_ids.tolist()) == (1, 2, 3)
        trace.append("evaluate")
        return SimpleNamespace(metrics={"eval/value": 1.0})

    monkeypatch.setattr(ling_phase1, "evaluate_prefill", evaluate)
    monkeypatch.setattr(
        ling_phase1,
        "_cuda_synchronize",
        lambda device: trace.append("sync"),
    )

    metrics = ling_phase1._evaluate_live_pinned(student, prompts, Fleet(), 9)

    assert metrics == {"eval/value": 1.0}
    assert trace == ["submit", "consume", "evaluate", "sync", "release"]


def test_phase1_fifo_generation_advances_past_abandoned_attempt(
    tmp_path: Path,
) -> None:
    import ling_phase1

    cursor = __import__("ling_contract").TrainingCursor(
        "phase1", 0, -1, -1, 0, 0, 0
    )
    first = ling_phase1._next_phase1_fifo_generation(
        tmp_path,
        _provenance(),
        cursor,
    )
    cache = tmp_path / "teacher-cache"
    cache.mkdir(mode=0o700)
    (cache / f"generation-{first}").mkdir(mode=0o700)

    second = ling_phase1._next_phase1_fifo_generation(
        tmp_path,
        _provenance(),
        cursor,
    )

    assert second == first + 1


def test_phase1_static_preflight_fails_before_student_or_run_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_phase1
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    fixture = _install_fixture(monkeypatch, context)
    monkeypatch.setattr(
        ling_phase1,
        "preflight_static_student_runtime",
        lambda: (_ for _ in ()).throw(RuntimeError("static preflight rejected")),
    )

    with pytest.raises(RuntimeError, match="static preflight rejected"):
        run_phase1(context, resume=None, launch=_launch(context, monkeypatch))


def test_phase1_three_gpu_admission_fails_before_student_or_run_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_phase1
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    fixture = _install_fixture(monkeypatch, context)
    monkeypatch.setattr(
        ling_phase1,
        "require_three_gpu_production_admission",
        lambda config: (_ for _ in ()).throw(
            RuntimeError("three-GPU launch receipt rejected")
        ),
    )

    with pytest.raises(RuntimeError, match="three-GPU launch receipt rejected"):
        run_phase1(context, resume=None, launch=_launch(context, monkeypatch))

    assert fixture["students"] == []
    assert not context.run_dir.exists()

    assert fixture["students"] == []
    assert not context.run_dir.exists()


def _install_fixture(
    monkeypatch,
    context: RunContext,
    *,
    trace_rows: bool = True,
    profile_batches: bool = False,
):
    import ling_phase1

    _Teacher.instances.clear()
    _ASSEMBLED_REFS.clear()
    estimate_calls: list[tuple[Path, int]] = []
    census_calls: list[CorpusEstimate] = []
    writers: list[_Writer] = []
    students: list[_TinyStudent] = []
    optimizers: list[torch.optim.Optimizer] = []

    monkeypatch.setenv("FLA_FLASH_KDA", "0")
    monkeypatch.setenv("FLA_TILELANG", "0")
    monkeypatch.setenv("FLA_CONV_BACKEND", "triton")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")
    monkeypatch.setattr(ling_phase1, "validate_runtime", lambda config, require_cuda: object())
    monkeypatch.setattr(ling_phase1, "build_provenance", lambda config: context.provenance)
    monkeypatch.setattr(
        ling_phase1,
        "require_selected_teacher_mode",
        lambda config: __import__("ling_teacher").COMPILE_ONLY,
    )
    monkeypatch.setattr(
        ling_phase1,
        "require_three_gpu_production_admission",
        lambda config: object(),
    )
    class Tokenizer:
        bos_token_id = 1

    monkeypatch.setattr(ling_phase1, "_load_official_tokenizer", lambda config: Tokenizer())

    def estimate(path, tokenizer, sample_count):
        del tokenizer
        estimate_calls.append((Path(path), sample_count))
        stat = Path(path).stat()
        return CorpusEstimate(
            file_size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            offsets=sample_offsets(stat.st_size, 1),
            sampled_rows=1,
            accepted_short_rows=1,
            deferred_rows=0,
            semantic_rejections={},
            token_quantiles={
                name: 8_192 if profile_batches else 12
                for name in ("p0", "p25", "p50", "p75", "p100")
            },
            estimated_epoch_eligible_tokens=(
                22 * 8_192 if profile_batches else 12
            ),
            tokenizer_hashes={"tokenizer.json": "0" * 64},
        )

    monkeypatch.setattr(ling_phase1, "estimate_epoch_tokens", estimate)

    def verify_census(path, tokenizer, estimate):
        del path, tokenizer
        census_calls.append(estimate)

    monkeypatch.setattr(ling_phase1, "verify_persisted_census", verify_census)
    def build_student(config, device):
        del config
        student = _TinyStudent()
        if device is not None:
            student.to(device)
        students.append(student)
        return student

    monkeypatch.setattr(ling_phase1, "_build_initialized_student", build_student)
    monkeypatch.setattr(
        ling_phase1,
        "preflight_static_student_runtime",
        lambda: object(),
    )
    monkeypatch.setattr(
        ling_phase1,
        "compile_static_student",
        lambda student, *, preflight: student,
    )

    def forward_static(student, batch, targets):
        attention = __import__("ling_student").PackedAttention(
            batch.cu_seqlens,
            batch.positions,
            batch.max_seqlen,
        )
        output = student(batch.input_ids, attention, return_logits=False)
        return output, _loss(targets, output, batch.eligible_mask)

    monkeypatch.setattr(ling_phase1, "_forward_static_student", forward_static)

    def forward_static_pinned(student, batch, payload):
        attention = __import__("ling_student").PackedAttention(
            batch.cu_seqlens,
            batch.positions,
            batch.max_seqlen,
        )
        output = student(batch.input_ids, attention, return_logits=False)
        targets = TeacherTargets(tuple(payload[index] for index in range(12)), payload[12])
        return output, _loss(targets, output, batch.eligible_mask)

    monkeypatch.setattr(
        ling_phase1,
        "_forward_static_student_pinned",
        forward_static_pinned,
    )
    real_build_optimizer = ling_phase1._build_optimizer

    def build_optimizer(config, parameters):
        optimizer = real_build_optimizer(config, parameters)
        optimizers.append(optimizer)
        return optimizer

    monkeypatch.setattr(ling_phase1, "_build_optimizer", build_optimizer)
    monkeypatch.setattr(
        ling_phase1,
        "_launch_phase1_pinned_fleet",
        lambda **kwargs: _Teacher(
            context.config,
            mode=__import__("ling_teacher").COMPILE_ONLY,
        ),
        raising=False,
    )
    monkeypatch.setattr(ling_phase1, "LingTeacher", _Teacher)
    monkeypatch.setattr(ling_phase1, "_load_phase1_eval_prompts", lambda *args: (object(),))
    monkeypatch.setattr(ling_phase1, "assemble_physical_targets", _assemble_width_one)
    monkeypatch.setattr(ling_phase1, "alignment_loss", _loss)
    monkeypatch.setattr(ling_phase1, "_require_cuda_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(ling_phase1, "_cuda_synchronize", lambda device: None)
    monkeypatch.setattr(ling_phase1, "_cuda_memory", lambda device: (0, 0))
    monkeypatch.setattr(
        ling_phase1,
        "_evaluate_live",
        lambda student, prompts, teacher: {"eval/non_finite_count": 0.0},
    )
    monkeypatch.setattr(
        ling_phase1,
        "_evaluate_live_pinned",
        lambda student, prompts, fleet, dummy_token_id: {
            "eval/non_finite_count": 0.0
        },
        raising=False,
    )

    def writer_factory(path, purge_step):
        del path, purge_step
        writer = _Writer()
        writers.append(writer)
        return writer

    monkeypatch.setattr(ling_phase1, "_make_summary_writer", writer_factory)

    def batches(path, tokenizer, cursor, **kwargs):
        del path, tokenizer, kwargs
        if profile_batches:
            if cursor.epoch_index == 0:
                for row in range(22):
                    yield pack_short(
                        [_conversation(row, 8_192)],
                        dummy_id=1,
                        epoch_index=0,
                        last_row=row,
                    )
            return
        if cursor.epoch_index in {0, 1}:
            yield pack_short(
                [_conversation(0)],
                dummy_id=1,
                epoch_index=cursor.epoch_index,
                last_row=0,
            )

    monkeypatch.setattr(ling_phase1, "iter_phase1_batches", batches)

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
        payload = {"provenance_digest": provenance.digest, "status": "complete"}
        if destination.exists():
            assert json.loads(destination.read_text()) == payload
            return destination
        destination.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        return destination

    monkeypatch.setattr(ling_phase1, "_run_phase1_oob", oob)
    if trace_rows:
        monkeypatch.setattr(
            ling_phase1,
            "_new_test_row_trace",
            lambda: {0: [], 1: []},
            raising=False,
        )
    return {
        "estimate_calls": estimate_calls,
        "census_calls": census_calls,
        "writers": writers,
        "students": students,
        "optimizers": optimizers,
    }


def _install_profile_static_admission(monkeypatch, module) -> tuple[object, object]:
    preflight = object()
    mode = __import__("ling_teacher").COMPILE_ONLY
    monkeypatch.setattr(module, "preflight_static_student_runtime", lambda: preflight)
    monkeypatch.setattr(module, "require_selected_teacher_mode", lambda config: mode)
    return preflight, mode


def _assert_tree_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
        return
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key in expected:
            _assert_tree_equal(actual[key], expected[key])
        return
    if isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_value, expected_value in zip(actual, expected, strict=True):
            _assert_tree_equal(actual_value, expected_value)
        return
    assert actual == expected


def test_environment_contract_rejects_every_missing_or_drifted_value(monkeypatch):
    from ling_phase1 import validate_phase1_environment

    required = {
        "FLA_FLASH_KDA": "0",
        "FLA_TILELANG": "0",
        "FLA_CONV_BACKEND": "triton",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    }
    for name, value in required.items():
        monkeypatch.setenv(name, value)
    validate_phase1_environment()
    for name in required:
        monkeypatch.delenv(name)
        with pytest.raises(RuntimeError, match=name):
            validate_phase1_environment()
        monkeypatch.setenv(name, required[name])
    monkeypatch.setenv("FLA_CONV_BACKEND", "eager")
    with pytest.raises(RuntimeError, match="FLA_CONV_BACKEND"):
        validate_phase1_environment()


def test_phase1_profile_uses_fresh_isolated_output_and_publishes_no_training_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_phase1

    context = _context(tmp_path)
    _install_profile_static_admission(monkeypatch, ling_phase1)
    launch = _launch(context, monkeypatch)
    identity = _profile_identity(context, launch, monkeypatch)
    receipt = _serial_profile_receipt()
    calls = []
    monkeypatch.setattr(ling_phase1, "validate_phase1_environment", lambda: None)
    monkeypatch.setattr(ling_phase1, "validate_runtime", lambda *args, **kwargs: None)
    monkeypatch.setattr(ling_phase1, "build_provenance", lambda config: context.provenance)
    identity_captures = []

    def capture_identity(kind, *, launch, expected_config, context_digest):
        identity_captures.append(
            (kind, launch, expected_config, context_digest)
        )
        return identity

    monkeypatch.setattr(
        ling_phase1,
        "capture_profile_execution_identity",
        capture_identity,
        raising=False,
    )

    def execute(actual_context, **kwargs):
        assert set(kwargs) == {"student_preflight", "teacher_mode"}
        calls.append(actual_context)
        assert actual_context.run_dir.is_dir()
        assert tuple(actual_context.run_dir.iterdir()) == ()
        return receipt

    monkeypatch.setattr(ling_phase1, "_execute_serial_baseline_profile", execute)

    destination = ling_phase1.run_phase1_profile(
        context,
        resume=None,
        launch=launch,
    )

    assert calls == [context]
    assert identity_captures == [
        ("serial_baseline", launch, context.config, context.provenance.digest),
        ("serial_baseline", launch, context.config, context.provenance.digest),
    ]
    assert identity_captures[0][1] is not launch
    assert identity_captures[1][1] is not identity_captures[0][1]
    assert destination.is_file()
    assert destination.parent.name == "profiles"
    assert "serial-baseline" in destination.name
    assert not (context.run_dir / "metrics.jsonl").exists()
    assert not (context.run_dir / "tensorboard").exists()
    assert not (context.run_dir / "rolling.pt").exists()
    assert not (context.run_dir / "phase1-complete.pt").exists()
    assert not (context.run_dir / "resolved_config.json").exists()
    assert not (context.run_dir / "run_manifest.json").exists()


def test_phase1_profile_rejects_resume_or_existing_output_before_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_phase1

    context = _context(tmp_path)
    _install_profile_static_admission(monkeypatch, ling_phase1)
    launch = _launch(context, monkeypatch)
    monkeypatch.setattr(ling_phase1, "validate_phase1_environment", lambda: None)
    monkeypatch.setattr(ling_phase1, "validate_runtime", lambda *args, **kwargs: None)
    monkeypatch.setattr(ling_phase1, "build_provenance", lambda config: context.provenance)
    monkeypatch.setattr(
        ling_phase1,
        "_execute_serial_baseline_profile",
        lambda ignored, **kwargs: pytest.fail("profile work must not start"),
    )

    with pytest.raises(RuntimeError, match="profile.*resume"):
        ling_phase1.run_phase1_profile(context, resume=context.run_dir / "rolling.pt")
    context.run_dir.mkdir()
    with pytest.raises(FileExistsError, match="fresh.*profile"):
        ling_phase1.run_phase1_profile(context, resume=None, launch=launch)


def test_phase1_profile_requires_launch_identity_before_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_phase1

    context = _context(tmp_path)
    monkeypatch.setattr(ling_phase1, "validate_phase1_environment", lambda: None)
    monkeypatch.setattr(
        ling_phase1,
        "_execute_serial_baseline_profile",
        lambda ignored: pytest.fail("profile work must not start"),
    )

    with pytest.raises(TypeError, match="launch"):
        ling_phase1.run_phase1_profile(context, resume=None, launch=None)


def test_phase1_profile_revalidates_live_launch_and_source_config_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_phase1

    context = _context(tmp_path)
    _install_profile_static_admission(monkeypatch, ling_phase1)
    launch = dataclasses.replace(
        _launch(context, monkeypatch), config_sha256="0" * 64
    )
    monkeypatch.setattr(ling_phase1, "validate_phase1_environment", lambda: None)
    monkeypatch.setattr(ling_phase1, "validate_runtime", lambda *args, **kwargs: None)
    monkeypatch.setattr(ling_phase1, "build_provenance", lambda config: context.provenance)
    monkeypatch.setattr(
        ling_phase1,
        "capture_profile_execution_identity",
        lambda kind, *, launch, expected_config, context_digest: _profile_identity(
            context, launch, monkeypatch
        ),
    )
    monkeypatch.setattr(
        ling_phase1,
        "_execute_serial_baseline_profile",
        lambda ignored, **kwargs: pytest.fail("profile work must not start"),
    )

    with pytest.raises(RuntimeError, match="launch identity drift"):
        ling_phase1.run_phase1_profile(context, resume=None, launch=launch)


def test_phase1_profile_rejects_source_config_drift_during_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_phase1

    context = _context(tmp_path)
    _install_profile_static_admission(monkeypatch, ling_phase1)
    launch = _launch(context, monkeypatch)
    identity = _profile_identity(context, launch, monkeypatch)
    receipt = _serial_profile_receipt()
    monkeypatch.setattr(ling_phase1, "validate_phase1_environment", lambda: None)
    monkeypatch.setattr(ling_phase1, "validate_runtime", lambda *args, **kwargs: None)
    monkeypatch.setattr(ling_phase1, "build_provenance", lambda config: context.provenance)
    monkeypatch.setattr(
        ling_phase1,
        "capture_profile_execution_identity",
        lambda kind, *, launch, expected_config, context_digest: identity,
    )

    def execute(ignored, **kwargs):
        launch.config_path.write_text("{}\n", encoding="utf-8")
        return receipt

    monkeypatch.setattr(ling_phase1, "_execute_serial_baseline_profile", execute)

    with pytest.raises(RuntimeError, match="source config|launch identity"):
        ling_phase1.run_phase1_profile(context, resume=None, launch=launch)


def test_phase1_profile_rejects_process_launch_drift_during_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_phase1

    context = _context(tmp_path)
    _install_profile_static_admission(monkeypatch, ling_phase1)
    launch = _launch(context, monkeypatch)
    drifted = dataclasses.replace(
        launch,
        process_start_ticks=launch.process_start_ticks + 1,
    )
    identity = _profile_identity(context, launch, monkeypatch)
    captures = iter((launch, drifted))
    monkeypatch.setattr(ling_phase1, "validate_phase1_environment", lambda: None)
    monkeypatch.setattr(ling_phase1, "validate_runtime", lambda *args, **kwargs: None)
    monkeypatch.setattr(ling_phase1, "build_provenance", lambda config: context.provenance)
    monkeypatch.setattr(
        ling_phase1,
        "capture_launch_invocation",
        lambda *args, **kwargs: next(captures),
    )
    monkeypatch.setattr(
        ling_phase1,
        "capture_profile_execution_identity",
        lambda kind, *, launch, expected_config, context_digest: identity,
    )
    monkeypatch.setattr(
        ling_phase1,
        "_execute_serial_baseline_profile",
        lambda ignored, **kwargs: _serial_profile_receipt(),
    )

    with pytest.raises(RuntimeError, match="launch identity drift"):
        ling_phase1.run_phase1_profile(context, resume=None, launch=launch)


def test_phase1_profile_rejects_provenance_drift_during_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_phase1

    context = _context(tmp_path)
    _install_profile_static_admission(monkeypatch, ling_phase1)
    launch = _launch(context, monkeypatch)
    identity = _profile_identity(context, launch, monkeypatch)
    drifted_payload = {"fixture": "drifted"}
    drifted = Provenance(
        drifted_payload,
        hashlib.sha256(
            json.dumps(
                drifted_payload,
                separators=(",", ":"),
                sort_keys=True,
            ).encode()
        ).hexdigest(),
    )
    provenances = iter((context.provenance, drifted))
    monkeypatch.setattr(ling_phase1, "validate_phase1_environment", lambda: None)
    monkeypatch.setattr(ling_phase1, "validate_runtime", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        ling_phase1,
        "build_provenance",
        lambda config: next(provenances),
    )
    monkeypatch.setattr(
        ling_phase1,
        "capture_launch_invocation",
        lambda *args, **kwargs: launch,
    )
    monkeypatch.setattr(
        ling_phase1,
        "capture_profile_execution_identity",
        lambda kind, *, launch, expected_config, context_digest: identity,
    )
    monkeypatch.setattr(
        ling_phase1,
        "_execute_serial_baseline_profile",
        lambda ignored, **kwargs: _serial_profile_receipt(),
    )

    with pytest.raises(RuntimeError, match="provenance drift"):
        ling_phase1.run_phase1_profile(context, resume=None, launch=launch)


def test_profile_context_mode_allows_independent_output_without_relaxing_production(
    tmp_path: Path,
) -> None:
    import ling_phase1

    base = _context(tmp_path)
    independent = RunContext(
        base.config,
        tmp_path / "independent-profile-output",
        base.provenance,
    )

    ling_phase1._validate_context(independent, profile_output=True)
    with pytest.raises(RuntimeError, match="run directory.*output contract"):
        ling_phase1._validate_context(independent)


def test_serial_profile_reuses_production_accumulator_scheduler_and_metrics_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ling_observability
    import ling_phase1

    context = _context(tmp_path)
    _install_fixture(
        monkeypatch,
        context,
        trace_rows=False,
        profile_batches=True,
    )
    context.run_dir.mkdir()

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing is True
            self.stream = None
            self.synchronized = False

        def record(self, stream):
            self.stream = stream

        def synchronize(self):
            self.synchronized = True

        def elapsed_time(self, end):
            assert self.stream is end.stream
            assert end.synchronized is True
            return 1.0

    monkeypatch.setattr(ling_observability.torch.cuda, "Event", Event)
    monkeypatch.setattr(
        ling_phase1,
        "_profile_cuda_stream",
        lambda device: object(),
        raising=False,
    )

    scheduler_tokens: list[int] = []
    real_scheduler_apply = ling_phase1.TokenCosineScheduler.apply

    def scheduler_apply(self, optimizer, tokens):
        scheduler_tokens.append(tokens)
        return real_scheduler_apply(self, optimizer, tokens)

    monkeypatch.setattr(ling_phase1.TokenCosineScheduler, "apply", scheduler_apply)

    backward_calls = 0
    step_calls = 0
    real_backward = ling_checkpoint.TokenWeightedAccumulator.backward
    real_step = ling_checkpoint.TokenWeightedAccumulator.step

    def backward(self, *args, **kwargs):
        nonlocal backward_calls
        backward_calls += 1
        return real_backward(self, *args, **kwargs)

    def step(self, *args, **kwargs):
        nonlocal step_calls
        step_calls += 1
        return real_step(self, *args, **kwargs)

    monkeypatch.setattr(ling_checkpoint.TokenWeightedAccumulator, "backward", backward)
    monkeypatch.setattr(ling_checkpoint.TokenWeightedAccumulator, "step", step)

    metric_directories: list[Path] = []
    real_publish = ling_phase1._TrainingMetricPublisher.publish

    def publish(self, **kwargs):
        metric_directories.append(self.path.parent)
        return real_publish(self, **kwargs)

    monkeypatch.setattr(ling_phase1._TrainingMetricPublisher, "publish", publish)

    receipt = ling_phase1._execute_serial_baseline_profile(
        context,
        student_preflight=ling_phase1.preflight_static_student_runtime(),
        teacher_mode=ling_phase1.require_selected_teacher_mode(context.config),
    )

    assert backward_calls == 22
    assert step_calls == 1
    assert scheduler_tokens == [0, 131_072]
    assert len(metric_directories) == 22
    assert len(set(metric_directories)) == 1
    assert not metric_directories[0].exists()
    assert not (context.run_dir / "metrics.jsonl").exists()
    assert not (context.run_dir / "tensorboard").exists()
    boundary_samples = [
        sample.index
        for sample in receipt.samples
        if sample.host_wall_seconds["finite_checks"] > 0.0
    ]
    assert boundary_samples == [13]
    assert all(
        sample.host_wall_seconds["loss_finite_check"] > 0.0
        for sample in receipt.samples
    )
    assert all(
        sample.host_wall_seconds["teacher_artifact_load"] > 0.0
        and sample.host_wall_seconds["target_assembly"] > 0.0
        for sample in receipt.samples
    )


def test_kda_fp32_parameters_use_native_bf16_adamw_moments():
    import ling_phase1

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.A_log = nn.Parameter(torch.tensor([0.25], dtype=torch.float32))
            self.dt_bias = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = Attention()
            self.weight = nn.Parameter(torch.tensor([0.75], dtype=torch.bfloat16))

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([Block()])

    student = Student()
    parameters = ling_phase1._trainable_parameters(student)
    config = load_config(Path("configs/ling_router_distillation.json"))
    optimizer = ling_phase1._build_optimizer(config, parameters)
    before = tuple(parameter.detach().clone() for parameter in parameters)
    gradients = tuple(2.0 * parameter.detach().float() for parameter in parameters)
    loss = sum(parameter.float().square().sum() for parameter in parameters)
    accumulator = ling_checkpoint.TokenWeightedAccumulator(1, 100.0)
    accumulator.backward(loss, valid_positions=1, eligible_tokens=1)
    accumulator.step(optimizer, parameters)
    beta1, beta2 = config.optimizer.betas
    for parameter, old, gradient in zip(parameters, before, gradients, strict=True):
        state = optimizer.state[parameter]
        native_gradient = gradient.to(parameter.dtype)
        expected_first = torch.zeros_like(old, dtype=torch.bfloat16)
        expected_second = torch.zeros_like(old, dtype=torch.bfloat16)
        if parameter.dtype is torch.bfloat16:
            expected_first.lerp_(native_gradient, 1.0 - beta1)
            expected_second.mul_(beta2).addcmul_(
                native_gradient,
                native_gradient,
                value=1.0 - beta2,
            )
            denominator = expected_second.sqrt().div(math.sqrt(1.0 - beta2))
            denominator.add_(config.optimizer.eps)
            expected_parameter = old.clone().mul_(
                1.0 - config.optimizer.peak_lr * config.optimizer.weight_decay
            )
            expected_parameter.addcdiv_(
                expected_first,
                denominator,
                value=-(config.optimizer.peak_lr / (1.0 - beta1)),
            )
        else:
            first_float = expected_first.float().mul_(beta1)
            first_float.add_(native_gradient, alpha=1.0 - beta1)
            expected_first.copy_(first_float)
            second_float = expected_second.float().mul_(beta2)
            second_float.addcmul_(
                native_gradient, native_gradient, value=1.0 - beta2
            )
            expected_second.copy_(second_float)
            denominator = expected_second.float().sqrt().div(
                math.sqrt(1.0 - beta2)
            )
            denominator.add_(config.optimizer.eps)
            expected_parameter = old.clone().mul_(
                1.0 - config.optimizer.peak_lr * config.optimizer.weight_decay
            )
            expected_parameter.addcdiv_(
                expected_first.float(),
                denominator,
                value=-(config.optimizer.peak_lr / (1.0 - beta1)),
            )
        torch.testing.assert_close(parameter, expected_parameter, rtol=0, atol=0)
        torch.testing.assert_close(state["exp_avg"], expected_first, rtol=0, atol=0)
        torch.testing.assert_close(state["exp_avg_sq"], expected_second, rtol=0, atol=0)
        assert state["exp_avg"].dtype is torch.bfloat16
        assert state["exp_avg_sq"].dtype is torch.bfloat16
        assert state["step"].device.type == "cpu"
        if parameter.dtype is torch.float32:
            assert state["step"].dtype is torch.int64
        else:
            assert state["step"].dtype is torch.float32
        assert state["step"].item() == 1
        assert torch.isfinite(state["exp_avg"]).all()
        assert torch.isfinite(state["exp_avg_sq"]).all()
    optimizer_state = optimizer.state_dict()
    assert optimizer_state["body_indices"] == tuple(
        index
        for index, parameter in enumerate(parameters)
        if parameter.dtype is torch.bfloat16
    )
    assert optimizer_state["fp32_indices"] == tuple(
        index
        for index, parameter in enumerate(parameters)
        if parameter.dtype is torch.float32
    )
    scheduler = ling_checkpoint.TokenCosineScheduler(100, 0.1, 1e-3, 0.1)
    learning_rate = scheduler.apply(optimizer, 17)
    assert {group["lr"] for group in optimizer.param_groups} == {learning_rate}
    optimizer_state = optimizer.state_dict()
    resumed_student = Student()
    resumed_parameters = ling_phase1._trainable_parameters(resumed_student)
    resumed_optimizer = ling_phase1._build_optimizer(config, resumed_parameters)
    resumed_optimizer.load_state_dict(optimizer_state)
    _assert_tree_equal(resumed_optimizer.state_dict(), optimizer_state)
    for parameter in resumed_parameters:
        assert resumed_optimizer.state[parameter]["exp_avg"].dtype is torch.bfloat16
        assert resumed_optimizer.state[parameter]["exp_avg_sq"].dtype is torch.bfloat16


def test_logical_teacher_requests_preserve_spans_and_exclude_dummy():
    from ling_phase1 import logical_teacher_requests

    first = _conversation(4, 3)
    second = _conversation(9, 2)
    batch = pack_short([first, second], dummy_id=1, epoch_index=0, last_row=9)
    requests = logical_teacher_requests(batch)
    assert tuple(request.token_ids for request in requests) == (
        first.input_ids,
        second.input_ids,
    )
    assert sum(len(request.token_ids) for request in requests) == 5


def test_persisted_census_detects_corpus_and_tokenizer_drift(tmp_path):
    from ling_phase1 import verify_persisted_census

    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("{}\n", encoding="utf-8")
    tokenizer_root = tmp_path / "tokenizer"
    tokenizer_root.mkdir()
    tokenizer_file = tokenizer_root / "tokenizer.json"
    tokenizer_file.write_bytes(b"tokenizer")
    digest = hashlib.sha256(b"tokenizer").hexdigest()
    stat = corpus.stat()
    estimate = CorpusEstimate(
        file_size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        offsets=sample_offsets(stat.st_size, 1),
        sampled_rows=1,
        accepted_short_rows=1,
        deferred_rows=0,
        semantic_rejections={},
        token_quantiles={"p0": 1, "p25": 1, "p50": 1, "p75": 1, "p100": 1},
        estimated_epoch_eligible_tokens=1,
        tokenizer_hashes={"tokenizer.json": digest},
    )

    class Tokenizer:
        name_or_path = str(tokenizer_root)

    verify_persisted_census(corpus, Tokenizer(), estimate)
    tokenizer_file.write_bytes(b"drift")
    with pytest.raises(RuntimeError, match="tokenizer hash drift"):
        verify_persisted_census(corpus, Tokenizer(), estimate)
    tokenizer_file.write_bytes(b"tokenizer")
    corpus.write_text("{}\n{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="corpus census drift"):
        verify_persisted_census(corpus, Tokenizer(), estimate)


def test_phase1_oob_serializes_the_real_generation_result_contract(
    tmp_path, monkeypatch
):
    import ling_phase1
    from evaluate_ling_student import EvalPrompt

    prompt = EvalPrompt(
        "prompt-1",
        ({"role": "user", "content": "answer"},),
        (1, 2),
    )
    monkeypatch.setattr(
        ling_phase1,
        "generate_one",
        lambda student, tokenizer, messages, max_new_tokens: GenerationResult(
            (1, 2), (156_895,), "done", "eog"
        ),
    )
    destination = tmp_path / "phase1-oob.json"
    complete = tmp_path / "phase1-complete.pt"
    complete.write_bytes(b"checkpoint")

    class _Tokenizer:
        @staticmethod
        def decode(token_ids, *, skip_special_tokens):
            assert token_ids == [156_895]
            assert skip_special_tokens is True
            return "done"

    ling_phase1._run_phase1_oob(
        object(),
        _Tokenizer(),
        (prompt,),
        destination,
        _provenance(),
        complete_checkpoint=complete,
        max_context=131_072,
    )

    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["prompts"][0]["prompt_token_ids"] == [1, 2]
    assert payload["prompts"][0]["generated_token_ids"] == [156_895]


def test_phase1_oob_rejects_an_incomplete_existing_success_record(tmp_path):
    import ling_phase1
    from evaluate_ling_student import EvalPrompt

    prompt = EvalPrompt(
        "prompt-1",
        ({"role": "user", "content": "answer"},),
        (1, 2),
    )
    destination = tmp_path / "phase1-oob.json"
    complete = tmp_path / "phase1-complete.pt"
    complete.write_bytes(b"checkpoint")
    destination.write_text(
        json.dumps(
            {
                "status": "complete",
                "provenance_digest": _provenance().digest,
                "prompt_count": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="schema"):
        ling_phase1._run_phase1_oob(
            object(),
            object(),
            (prompt,),
            destination,
            _provenance(),
            complete_checkpoint=complete,
            max_context=131_072,
        )


def test_phase1_oob_binds_the_complete_checkpoint(tmp_path, monkeypatch):
    import ling_phase1
    from evaluate_ling_student import EvalPrompt

    prompt = EvalPrompt(
        "prompt-1",
        ({"role": "user", "content": "answer"},),
        (1, 2),
    )
    monkeypatch.setattr(
        ling_phase1,
        "generate_one",
        lambda student, tokenizer, messages, max_new_tokens: GenerationResult(
            (1, 2), (156_895,), "done", "eog"
        ),
    )

    class _Tokenizer:
        @staticmethod
        def decode(token_ids, *, skip_special_tokens):
            return "done"

    complete = tmp_path / "phase1-complete.pt"
    complete.write_bytes(b"checkpoint")
    destination = tmp_path / "phase1-oob.json"

    ling_phase1._run_phase1_oob(
        object(),
        _Tokenizer(),
        (prompt,),
        destination,
        _provenance(),
        complete_checkpoint=complete,
        max_context=131_072,
    )

    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["complete_checkpoint_sha256"] == hashlib.sha256(
        b"checkpoint"
    ).hexdigest()


def test_phase1_oob_rejects_early_context_exhausted_claim(tmp_path, monkeypatch):
    import ling_phase1
    from evaluate_ling_student import EvalPrompt

    prompt = EvalPrompt(
        "prompt-1",
        ({"role": "user", "content": "answer"},),
        (1, 2),
    )
    monkeypatch.setattr(
        ling_phase1,
        "generate_one",
        lambda student, tokenizer, messages, max_new_tokens: GenerationResult(
            (1, 2), (3,), "3", "context_exhausted"
        ),
    )

    class _Tokenizer:
        @staticmethod
        def decode(token_ids, *, skip_special_tokens):
            return "3"

    complete = tmp_path / "phase1-complete.pt"
    complete.write_bytes(b"checkpoint")
    with pytest.raises(RuntimeError, match="context stop invariant"):
        ling_phase1._run_phase1_oob(
            object(),
            _Tokenizer(),
            (prompt,),
            tmp_path / "phase1-oob.json",
            _provenance(),
            complete_checkpoint=complete,
            max_context=10,
        )


def test_phase1_oob_rejects_context_stop_when_token_cap_has_precedence(
    tmp_path, monkeypatch
):
    import ling_phase1
    from evaluate_ling_student import EvalPrompt

    prompt = EvalPrompt(
        "prompt-1",
        ({"role": "user", "content": "answer"},),
        (1, 2),
    )
    generated = (3,) * 256
    monkeypatch.setattr(
        ling_phase1,
        "generate_one",
        lambda student, tokenizer, messages, max_new_tokens: GenerationResult(
            (1, 2), generated, "tokens", "context_exhausted"
        ),
    )

    class _Tokenizer:
        @staticmethod
        def decode(token_ids, *, skip_special_tokens):
            return "tokens"

    complete = tmp_path / "phase1-complete.pt"
    complete.write_bytes(b"checkpoint")
    with pytest.raises(RuntimeError, match="context stop invariant"):
        ling_phase1._run_phase1_oob(
            object(),
            _Tokenizer(),
            (prompt,),
            tmp_path / "phase1-oob.json",
            _provenance(),
            complete_checkpoint=complete,
            max_context=258,
        )


def test_phase1_json_publish_never_overwrites_a_racing_destination(
    tmp_path, monkeypatch
):
    import ling_phase1

    destination = tmp_path / "artifact.json"
    original_link = ling_phase1.os.link

    def racing_link(source, target, *, follow_symlinks):
        destination.write_text("racer\n", encoding="utf-8")
        return original_link(source, target, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(ling_phase1.os, "link", racing_link)

    with pytest.raises(RuntimeError, match="publishing"):
        ling_phase1._write_json_atomic(destination, {"winner": "trainer"})

    assert destination.read_text(encoding="utf-8") == "racer\n"


def test_phase1_optimizer_validation_binds_step_count_to_cursor():
    import ling_phase1

    parameter = nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
    optimizer = ling_phase1._CompositeAdamW(
        (parameter,), lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01
    )
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()

    with pytest.raises(RuntimeError, match="optimizer/cursor step drift"):
        ling_phase1._validate_optimizer_moments(
            optimizer,
            (parameter,),
            require_initialized=True,
            expected_steps=2,
        )


def test_training_metric_reconcile_removes_a_torn_tail(tmp_path, monkeypatch):
    import ling_phase1

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    writer = _Writer()
    monkeypatch.setattr(
        ling_phase1, "_make_summary_writer", lambda path, purge_step: writer
    )
    publisher = ling_phase1._TrainingMetricPublisher(
        run_dir, _provenance(), purge_step=0
    )
    valid = {
        "global_tokens": 0,
        "optimizer_steps": 0,
        "metrics": {"loss/total": 1.0},
        "provenance_digest": _provenance().digest,
    }
    expected = (
        json.dumps(valid, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode()
    publisher.path.write_bytes(expected + b'{"torn":')
    publisher.reconcile(0)
    assert publisher.path.read_bytes() == expected
    publisher.close()


def test_training_metric_publish_preserves_raw_seconds_and_aggregates_tps_at_2m(
    tmp_path, monkeypatch
):
    import ling_phase1

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    writer = _Writer()
    monkeypatch.setattr(
        ling_phase1, "_make_summary_writer", lambda path, purge_step: writer
    )
    publisher = ling_phase1._TrainingMetricPublisher(
        run_dir, _provenance(), purge_step=0
    )
    publisher.publish(
        global_tokens=1_000_000,
        optimizer_steps=0,
        eligible_tokens=1_000_000,
        elapsed_seconds=100.0,
        metrics={
            "loss/total": 1.0,
            "performance/teacher_target_seconds": 2.0,
            "performance/student_forward_seconds": 0.25,
            "performance/loss_backward_seconds": 0.5,
        },
    )
    assert writer.scalars == []
    publisher.publish(
        global_tokens=2_000_000,
        optimizer_steps=0,
        eligible_tokens=1_000_000,
        elapsed_seconds=200.0,
        metrics={
            "loss/total": 0.5,
            "performance/teacher_target_seconds": 3.0,
            "performance/student_forward_seconds": 0.75,
            "performance/loss_backward_seconds": 1.5,
        },
    )
    publisher.close()

    records = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 2
    assert records[0]["metrics"]["performance/teacher_target_seconds"] == 2.0
    assert records[1]["metrics"]["performance/teacher_target_seconds"] == 3.0
    assert all(
        not any(name.endswith("_tokens_per_second") for name in record["metrics"])
        for record in records
    )

    scalars = {name: value for name, value, step in writer.scalars if step == 2_000_000}
    assert scalars["performance/teacher_target_tokens_per_second"] == 400_000.0
    assert scalars["performance/student_forward_tokens_per_second"] == 2_000_000.0
    assert scalars["performance/loss_backward_tokens_per_second"] == 1_000_000.0
    assert scalars["performance/end_to_end_tokens_per_second"] == 10_000.0
    assert not any(name.endswith("_fps") for name in scalars)
    assert "performance/teacher_target_seconds" not in scalars
    assert "performance/student_forward_seconds" not in scalars
    assert "performance/loss_backward_seconds" not in scalars


@pytest.mark.parametrize("elapsed", [True, "1.0", 0.0, -1.0, float("nan"), float("inf")])
def test_training_metric_projection_rejects_invalid_elapsed_values(elapsed):
    from ling_dashboard import project_training_metrics

    with pytest.raises((TypeError, ValueError, FloatingPointError)):
        project_training_metrics(
            {"performance/teacher_target_seconds": elapsed},
            eligible_tokens=8_000,
            global_tokens=8_000,
            elapsed_seconds=4.0,
        )


def test_training_metric_projection_rejects_raw_and_derived_tag_collision():
    from ling_dashboard import project_training_metrics

    with pytest.raises(ValueError, match="collision"):
        project_training_metrics(
            {
                "performance/teacher_target_seconds": 2.0,
                "performance/teacher_target_tokens_per_second": 4_000.0,
            },
            eligible_tokens=8_000,
            global_tokens=8_000,
            elapsed_seconds=4.0,
        )


def test_phase1_emits_gradient_norm_only_on_optimizer_steps(tmp_path, monkeypatch):
    import ling_phase1
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    monkeypatch.setattr(ling_phase1, "TRAINING_TENSORBOARD_INTERVAL_TOKENS", 8_192)
    fixture = _install_fixture(monkeypatch, context)

    def batches(path, tokenizer, cursor, **kwargs):
        del path, tokenizer, kwargs
        if cursor.epoch_index not in {0, 1}:
            return
        for row in range(16):
            yield pack_short(
                [_conversation(row, token_count=8_192)],
                dummy_id=1,
                epoch_index=cursor.epoch_index,
                last_row=row,
            )

    monkeypatch.setattr(ling_phase1, "iter_phase1_batches", batches)
    result = run_phase1(context, resume=None, launch=_launch(context, monkeypatch))

    records = [
        json.loads(line)
        for line in (context.run_dir / "metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(records) == 32
    norm_records = [
        record
        for record in records
        if "optimization/gradient_norm" in record["metrics"]
    ]
    assert len(norm_records) == result.cursor.optimizer_steps == 2
    assert all(
        record["metrics"]["optimization/gradient_norm"] > 0
        for record in norm_records
    )
    assert [record["optimizer_steps"] for record in norm_records] == [1, 2]

    tensorboard_norms = [
        (value, step)
        for writer in fixture["writers"]
        for name, value, step in writer.scalars
        if name == "optimization/gradient_norm"
    ]
    assert len(tensorboard_norms) == 2
    assert all(value > 0 for value, ignored in tensorboard_norms)


def test_training_metric_publish_rejects_a_symlink_destination(tmp_path, monkeypatch):
    import ling_phase1

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    external = tmp_path / "external.jsonl"
    external.write_text("untouched", encoding="utf-8")
    (run_dir / "metrics.jsonl").symlink_to(external)
    monkeypatch.setattr(
        ling_phase1, "_make_summary_writer", lambda path, purge_step: _Writer()
    )
    publisher = ling_phase1._TrainingMetricPublisher(
        run_dir, _provenance(), purge_step=0
    )
    with pytest.raises(RuntimeError, match="unsafe"):
        publisher.publish(
            global_tokens=1,
            optimizer_steps=0,
            eligible_tokens=1,
            elapsed_seconds=1.0,
            metrics={"loss/total": 1.0},
        )
    assert external.read_text(encoding="utf-8") == "untouched"
    publisher.close()


def test_tensorboard_and_output_ancestor_symlinks_are_fatal(tmp_path, monkeypatch):
    import ling_phase1

    real_parent = tmp_path / "real"
    real_parent.mkdir()
    linked_parent = tmp_path / "linked"
    linked_parent.symlink_to(real_parent, target_is_directory=True)
    with pytest.raises(RuntimeError, match="symlink"):
        ling_phase1._require_no_symlink_ancestors(
            linked_parent / "run", "Phase 1 output"
        )

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    external = tmp_path / "external-tensorboard"
    external.mkdir()
    (run_dir / "tensorboard").symlink_to(external, target_is_directory=True)
    monkeypatch.setattr(
        ling_phase1, "_make_summary_writer", lambda path, purge_step: _Writer()
    )
    with pytest.raises(RuntimeError, match="TensorBoard.*symlink"):
        ling_phase1._TrainingMetricPublisher(run_dir, _provenance(), purge_step=0)


def test_output_component_lstat_error_is_fatal(tmp_path, monkeypatch):
    import ling_phase1

    original = ling_phase1.os.lstat

    def fail(path):
        if Path(path) == tmp_path:
            raise PermissionError("denied")
        return original(path)

    monkeypatch.setattr(ling_phase1.os, "lstat", fail)
    with pytest.raises(RuntimeError, match="failed to inspect"):
        ling_phase1._require_no_symlink_ancestors(
            tmp_path / "run", "Phase 1 output"
        )


def test_phase1_visits_two_epochs_uses_online_targets_and_publishes_only_at_steps(
    tmp_path, monkeypatch
):
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    fixture = _install_fixture(monkeypatch, context)
    monkeypatch.setattr(ling_phase1 := __import__("ling_phase1"), "MILESTONE_INTERVAL_TOKENS", 10)
    monkeypatch.setattr(ling_checkpoint, "MILESTONE_INTERVAL_TOKENS", 10)

    result = run_phase1(context, resume=None, launch=_launch(context, monkeypatch))

    assert result.row_counts_by_epoch == {0: 1, 1: 1}
    assert result.last_rows_by_epoch == {0: 0, 1: 0}
    assert result.test_rows_by_epoch == {0: [0], 1: [0]}
    assert result.actual_tokens == 24
    assert result.cursor.epoch_index == 2
    assert result.cursor.physical_row == -1
    assert result.cursor.target_shard_index == -1
    assert result.cursor.global_eligible_tokens == result.actual_tokens
    assert result.cursor.phase_eligible_tokens == result.actual_tokens
    assert result.cursor.optimizer_steps == 2
    assert [publication.boundary.kind for publication in result.publications] == [
        "milestone+epoch",
        "milestone+phase_complete",
    ]
    assert all(publication.pending_gradients == 0 for publication in result.publications)
    assert fixture["estimate_calls"] == [(context.config.paths.structured_corpus, 4096)]
    assert len(fixture["census_calls"]) == 3
    assert not list(context.run_dir.rglob("*.parquet"))
    assert (context.run_dir / "deferred-long.json").is_file()
    assert (context.run_dir / "phase1-epoch-0.pt").is_file()
    assert (context.run_dir / "phase1-complete.pt").is_file()
    assert (context.run_dir / "phase1-oob.json").is_file()
    assert (context.run_dir / "metrics.jsonl").is_file()
    assert (context.run_dir / "resolved_config.json").is_file()
    assert (context.run_dir / "run_manifest.json").is_file()
    assert fixture["writers"] and all(writer.flushed for writer in fixture["writers"])
    assert all(writer.closed == 1 for writer in fixture["writers"])
    assert all(teacher.closed for teacher in _Teacher.instances)
    gc.collect()
    assert all(reference() is None for reference in _ASSEMBLED_REFS)
    assert all(
        reference() is None
        for teacher in _Teacher.instances
        for reference in teacher.target_refs
    )


def test_phase1_fatally_rechecks_sampled_corpus_after_each_epoch(
    tmp_path, monkeypatch
):
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    _install_fixture(monkeypatch, context)
    checks = 0

    def drift_after_first_epoch(path, tokenizer, estimate):
        nonlocal checks
        del path, tokenizer, estimate
        checks += 1
        if checks == 2:
            raise RuntimeError("injected corpus census drift")

    monkeypatch.setattr(
        __import__("ling_phase1"),
        "verify_persisted_census",
        drift_after_first_epoch,
    )

    with pytest.raises(RuntimeError, match="corpus census drift"):
        run_phase1(context, resume=None, launch=_launch(context, monkeypatch))

    assert checks == 2
    assert all(teacher.closed for teacher in _Teacher.instances)
    assert not (context.run_dir / "phase1-oob.json").exists()


def test_complete_resume_reuses_persisted_estimate_and_exact_cursor(tmp_path, monkeypatch):
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    fixture = _install_fixture(monkeypatch, context)
    first = run_phase1(context, resume=None, launch=_launch(context, monkeypatch))
    assert len(fixture["estimate_calls"]) == 1

    monkeypatch.setattr(
        __import__("ling_phase1"),
        "verify_persisted_census",
        lambda path, tokenizer, estimate: None,
    )
    resumed = run_phase1(context, resume=context.run_dir / "rolling.pt")
    assert len(fixture["estimate_calls"]) == 1
    assert resumed.cursor == first.cursor
    assert resumed.row_counts_by_epoch == {0: 0, 1: 0}
    assert resumed.test_rows_by_epoch == {0: [], 1: []}
    assert resumed.actual_tokens == first.actual_tokens
    checkpoint = torch.load(
        context.run_dir / "rolling.pt", map_location="cpu", weights_only=False
    )
    _assert_tree_equal(fixture["students"][-1].state_dict(), checkpoint["model"])
    _assert_tree_equal(fixture["optimizers"][-1].state_dict(), checkpoint["optimizer"])


def test_fresh_output_preflight_happens_before_student_build(tmp_path, monkeypatch):
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    context.run_dir.mkdir()
    fixture = _install_fixture(monkeypatch, context)

    with pytest.raises(FileExistsError, match="already exists"):
        run_phase1(context, resume=None, launch=_launch(context, monkeypatch))

    assert fixture["students"] == []
    assert _Teacher.instances == []


def test_resume_reconciles_then_strictly_verifies_before_gpu_build(
    tmp_path, monkeypatch
):
    import ling_phase1
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    fixture = _install_fixture(monkeypatch, context)
    run_phase1(context, resume=None, launch=_launch(context, monkeypatch))
    fixture["students"].clear()
    _Teacher.instances.clear()
    monkeypatch.setattr(
        ling_phase1,
        "verify_persisted_census",
        lambda path, tokenizer, estimate: None,
    )
    events: list[str] = []

    def reconcile(*args, **kwargs):
        del args, kwargs
        events.append("reconcile")

    def strict_verify(*args, **kwargs):
        del args, kwargs
        events.append("strict_verify")
        raise RuntimeError("strict deferred verification failed")

    def require_device():
        events.append("device")
        return torch.device("cpu")

    monkeypatch.setattr(
        ling_phase1,
        "reconcile_phase1_deferred_artifacts",
        reconcile,
        raising=False,
    )
    monkeypatch.setattr(ling_phase1, "verify_deferred_manifest", strict_verify)
    monkeypatch.setattr(ling_phase1, "_require_cuda_device", require_device)

    with pytest.raises(RuntimeError, match="strict deferred verification failed"):
        run_phase1(context, resume=context.run_dir / "rolling.pt")

    assert events == ["reconcile", "strict_verify"]
    assert fixture["students"] == []
    assert _Teacher.instances == []


def test_invalid_resume_path_is_rejected_before_student_build(tmp_path, monkeypatch):
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    fixture = _install_fixture(monkeypatch, context)

    with pytest.raises(RuntimeError, match="exact rolling checkpoint"):
        run_phase1(context, resume=context.run_dir / "wrong.pt")

    assert fixture["students"] == []
    assert _Teacher.instances == []


def test_malformed_rolling_checkpoint_is_rejected_before_student_build(
    tmp_path, monkeypatch
):
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    context.run_dir.mkdir()
    rolling = context.run_dir / "rolling.pt"
    rolling.write_bytes(b"not a checkpoint")
    fixture = _install_fixture(monkeypatch, context)

    with pytest.raises(RuntimeError, match="failed to load checkpoint"):
        run_phase1(context, resume=rolling)

    assert fixture["students"] == []
    assert _Teacher.instances == []


def test_corpus_estimate_failure_happens_before_student_build(tmp_path, monkeypatch):
    import ling_phase1
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    fixture = _install_fixture(monkeypatch, context)
    monkeypatch.setattr(
        ling_phase1,
        "estimate_epoch_tokens",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("census preflight failed")
        ),
    )

    with pytest.raises(RuntimeError, match="census preflight failed"):
        run_phase1(context, resume=None, launch=_launch(context, monkeypatch))

    assert fixture["students"] == []
    assert _Teacher.instances == []


def test_cpu_model_mapping_failure_does_not_publish_or_create_output(
    tmp_path, monkeypatch
):
    import ling_phase1
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    _install_fixture(monkeypatch, context)
    monkeypatch.setattr(
        ling_phase1,
        "_build_initialized_student",
        lambda config, device: (_ for _ in ()).throw(
            RuntimeError("student mapping preflight failed")
        ),
    )

    with pytest.raises(RuntimeError, match="student mapping preflight failed"):
        run_phase1(context, resume=None, launch=_launch(context, monkeypatch))

    assert not context.run_dir.exists()
    assert _Teacher.instances == []


def test_launch_bundle_commits_after_cpu_model_mapping_before_device_allocation(
    tmp_path, monkeypatch
):
    import ling_phase1
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    _install_fixture(monkeypatch, context)
    events: list[str] = []
    original_build = ling_phase1._build_initialized_student
    original_publish = ling_phase1.publish_launch_bundle_atomic

    def build(config, device):
        events.append(f"student:{device}")
        return original_build(config, device)

    def publish(*args, **kwargs):
        events.append("launch")
        return original_publish(*args, **kwargs)

    def require_device():
        events.append("device")
        return torch.device("cpu")

    monkeypatch.setattr(ling_phase1, "_build_initialized_student", build)
    monkeypatch.setattr(ling_phase1, "publish_launch_bundle_atomic", publish)
    monkeypatch.setattr(ling_phase1, "_require_cuda_device", require_device)

    run_phase1(context, resume=None, launch=_launch(context, monkeypatch))

    assert events[:3] == ["student:None", "launch", "device"]
    assert len(_Teacher.instances) == 1


def test_launch_manifest_failure_never_enters_device_or_teacher(
    tmp_path, monkeypatch
):
    import ling_phase1
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    _install_fixture(monkeypatch, context)
    device_calls = 0

    def fail_publish(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("run manifest fsync failed")

    def require_device():
        nonlocal device_calls
        device_calls += 1
        return torch.device("cpu")

    monkeypatch.setattr(ling_phase1, "publish_launch_bundle_atomic", fail_publish)
    monkeypatch.setattr(ling_phase1, "_require_cuda_device", require_device)

    with pytest.raises(RuntimeError, match="manifest fsync failed"):
        run_phase1(context, resume=None, launch=_launch(context, monkeypatch))

    assert context.run_dir.is_dir()
    assert device_calls == 0
    assert _Teacher.instances == []


def test_production_result_keeps_only_constant_space_row_counters(tmp_path, monkeypatch):
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    _install_fixture(monkeypatch, context, trace_rows=False)
    result = run_phase1(context, resume=None, launch=_launch(context, monkeypatch))
    assert result.row_counts_by_epoch == {0: 1, 1: 1}
    assert result.last_rows_by_epoch == {0: 0, 1: 0}
    assert result.test_rows_by_epoch is None


def test_mid_epoch_resume_starts_at_exact_next_row(tmp_path, monkeypatch):
    import ling_phase1
    from ling_phase1 import run_phase1

    context = _context(tmp_path)
    fixture = _install_fixture(monkeypatch, context)
    monkeypatch.setattr(ling_phase1, "MILESTONE_INTERVAL_TOKENS", 10)
    monkeypatch.setattr(ling_checkpoint, "MILESTONE_INTERVAL_TOKENS", 10)
    real_accumulator = ling_checkpoint.TokenWeightedAccumulator
    monkeypatch.setattr(
        ling_phase1,
        "TokenWeightedAccumulator",
        lambda valid_tokens_per_step, grad_clip: real_accumulator(1, grad_clip),
    )

    def batches(path, tokenizer, cursor, **kwargs):
        del path, tokenizer, kwargs
        if cursor.epoch_index not in {0, 1}:
            return
        for row in range(cursor.physical_row + 1, 18):
            yield pack_short(
                [_conversation(row)],
                dummy_id=1,
                epoch_index=cursor.epoch_index,
                last_row=row,
            )

    monkeypatch.setattr(ling_phase1, "iter_phase1_batches", batches)
    original_consume = _Teacher.consume_next
    collect_calls = 0

    def fail_after_first_boundary(self, batch_id):
        nonlocal collect_calls
        collect_calls += 1
        if collect_calls == 17:
            raise RuntimeError("injected mid-epoch crash")
        return original_consume(self, batch_id)

    monkeypatch.setattr(_Teacher, "consume_next", fail_after_first_boundary)
    with pytest.raises(RuntimeError, match="injected mid-epoch crash"):
        run_phase1(context, resume=None, launch=_launch(context, monkeypatch))
    checkpoint = torch.load(
        context.run_dir / "rolling.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["cursor"]["epoch_index"] == 0
    assert checkpoint["cursor"]["physical_row"] == 15

    monkeypatch.setattr(_Teacher, "consume_next", original_consume)
    monkeypatch.setattr(
        ling_phase1,
        "verify_persisted_census",
        lambda path, tokenizer, estimate: None,
    )
    resumed = run_phase1(context, resume=context.run_dir / "rolling.pt")
    assert resumed.test_rows_by_epoch[0] == [16, 17]
    assert resumed.test_rows_by_epoch[1] == list(range(18))
    assert len(fixture["estimate_calls"]) == 1
