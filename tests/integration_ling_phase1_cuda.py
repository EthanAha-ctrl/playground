from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from ling_checkpoint import Boundary, CheckpointState, TokenCosineScheduler, TokenWeightedAccumulator, load_checkpoint_strict, save_checkpoint_atomic
from ling_contract import Provenance, TrainingCursor, load_config, validate_runtime
from ling_data import LogicalConversation, pack_short
from ling_loss import alignment_loss
from ling_phase1 import (
    _TrainingMetricPublisher,
    _build_initialized_student,
    _build_optimizer,
    _capture_rng_states,
    _targets_to_device,
    _trainable_parameters,
    logical_teacher_requests,
    validate_phase1_environment,
)
from ling_student import LingStudent, PackedAttention
from ling_targets import assemble_physical_targets
from ling_teacher import LingTeacher, validate_teacher_storage


MODEL_DIR = Path("/mnt/s8t/lm_studio/models/Ling-3.0-tiny-fp8")


def _provenance() -> Provenance:
    payload = {"gate": "combined-phase1-8192-v1"}
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return Provenance(payload, hashlib.sha256(encoded).hexdigest())


def _corpus_estimate() -> dict[str, object]:
    return {
        "file_size": 1,
        "mtime_ns": 0,
        "offsets": [0],
        "sampled_rows": 1,
        "accepted_short_rows": 1,
        "deferred_rows": 0,
        "semantic_rejections": {},
        "token_quantiles": {
            "p0": 8192,
            "p25": 8192,
            "p50": 8192,
            "p75": 8192,
            "p100": 8192,
        },
        "estimated_epoch_eligible_tokens": 8192,
        "tokenizer_hashes": {"tokenizer.json": "0" * 64},
    }


def _assert_optimizer_state_equal(actual, expected) -> None:
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(
            actual.detach().cpu(), expected.detach().cpu(), rtol=0, atol=0
        )
        return
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key in expected:
            _assert_optimizer_state_equal(actual[key], expected[key])
        return
    if isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_value, expected_value in zip(actual, expected, strict=True):
            _assert_optimizer_state_equal(actual_value, expected_value)
        return
    assert actual == expected


def test_real_combined_teacher_student_8192_step_checkpoint_resume(
    tmp_path, record_property
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("real combined Phase 1 CUDA gate requires an available CUDA device")
    validate_phase1_environment()
    config = load_config(Path("configs/ling_router_distillation.json"))
    validate_runtime(config, require_cuda=True)
    assert config.teacher.path == MODEL_DIR
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    student = _build_initialized_student(config, device)
    parameters = _trainable_parameters(student)
    optimizer = _build_optimizer(config, parameters)
    scheduler = TokenCosineScheduler(
        8192,
        config.schedule.warmup_fraction,
        config.optimizer.peak_lr,
        config.schedule.final_lr_fraction,
    )
    accumulator = TokenWeightedAccumulator(8192, config.optimizer.grad_clip)
    token_ids = (156903, 156904, *([991] * 8189), 156895)
    conversation = LogicalConversation(
        input_ids=token_ids,
        valid_mask=(True,) * 8192,
        eligible_mask=(True,) * 8192,
        assistant_prefix_ids=(156904,),
        physical_row=0,
    )
    cpu_batch = pack_short([conversation], dummy_id=1, epoch_index=0, last_row=0)

    with LingTeacher(config) as teacher:
        teacher_started = time.perf_counter()
        logical = teacher.collect(logical_teacher_requests(cpu_batch))
        cpu_targets = assemble_physical_targets(cpu_batch, logical)
        targets = _targets_to_device(cpu_targets, device)
        torch.cuda.synchronize(device)
        teacher_target_seconds = time.perf_counter() - teacher_started
        assert teacher_target_seconds > 0
        batch = cpu_batch.to(device)
        attention = PackedAttention(batch.cu_seqlens, batch.positions, batch.max_seqlen)
        output = student(batch.input_ids, attention, return_logits=False)
        report = alignment_loss(targets, output, batch.eligible_mask)
        assert torch.isfinite(report.total)
        accumulator.backward(report.total, valid_positions=8192, eligible_tokens=8192)
        scheduler.apply(optimizer, 8192)
        step = accumulator.step(optimizer, parameters)
        assert step.eligible_tokens == 8192
        assert step.valid_positions == 8192
        assert torch.isfinite(torch.tensor(step.gradient_norm))
        assert student.backend_report == {"kda": "triton", "mla": "cutlass"}
        for name, parameter in student.named_parameters():
            if parameter.requires_grad:
                assert parameter.grad is None, name
        allocated = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
        total_memory = torch.cuda.get_device_properties(device).total_memory
        assert 0 < allocated <= reserved < total_memory
        gate_metrics = {
            "teacher_target_seconds": teacher_target_seconds,
            "peak_allocated_bytes": allocated,
            "peak_reserved_bytes": reserved,
            "gpu_total_bytes": total_memory,
        }
        for name, value in gate_metrics.items():
            record_property(name, value)
        print(
            "LING_PHASE1_CUDA_GATE="
            + json.dumps(gate_metrics, separators=(",", ":"), sort_keys=True),
            flush=True,
        )

        provenance = _provenance()
        cursor = TrainingCursor("phase1", 0, 0, -1, 8192, 8192, 1)
        boundary = Boundary("milestone", 8192, 1)
        state = CheckpointState(
            model=student.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            cursor=cursor,
            provenance=provenance,
            rng_states=_capture_rng_states(),
            elapsed_seconds=1.0,
            corpus_estimate=_corpus_estimate(),
            projected_total_tokens=scheduler.total_tokens,
            next_milestone_tokens=10_000_000,
            tensorboard_purge_step=8192,
            publication_boundary=boundary,
        )
        checkpoint_path = tmp_path / "rolling.pt"
        save_checkpoint_atomic(state, checkpoint_path)
        publisher = _TrainingMetricPublisher(tmp_path, provenance, purge_step=0)
        publisher.publish(
            global_tokens=8192,
            optimizer_steps=1,
            eligible_tokens=8192,
            elapsed_seconds=1.0,
            metrics={
                "loss/total": report.total,
                "performance/teacher_target_seconds": teacher_target_seconds,
                "memory/allocated_bytes": allocated,
                "memory/reserved_bytes": reserved,
            },
        )
        publisher.close()
        events = tuple((tmp_path / "tensorboard").rglob("events.out.tfevents.*"))
        assert events and all(path.stat().st_size > 0 for path in events)

    validate_teacher_storage(require_empty=True, min_free_bytes=1)
    del report, output, targets, cpu_targets, logical
    del state, batch, attention, parameters, accumulator, optimizer, student
    torch.cuda.empty_cache()

    loaded = load_checkpoint_strict(checkpoint_path, provenance)
    resumed = LingStudent().to(device)
    resumed.load_state_dict(loaded.model, strict=True)
    resumed_parameters = _trainable_parameters(resumed)
    resumed_optimizer = _build_optimizer(config, resumed_parameters)
    resumed_optimizer.load_state_dict(loaded.optimizer)
    resumed_scheduler = TokenCosineScheduler(
        8192,
        config.schedule.warmup_fraction,
        config.optimizer.peak_lr,
        config.schedule.final_lr_fraction,
    )
    resumed_scheduler.load_state_dict(loaded.scheduler)
    for name, expected in loaded.model.items():
        torch.testing.assert_close(
            resumed.state_dict()[name].detach().cpu(),
            expected.detach().cpu(),
            rtol=0,
            atol=0,
        )
    _assert_optimizer_state_equal(resumed_optimizer.state_dict(), loaded.optimizer)
    assert resumed_scheduler.state_dict() == loaded.scheduler
    assert loaded.cursor == cursor
