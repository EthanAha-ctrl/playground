#!/usr/bin/env python3
"""Explicit process-isolated CUDA gates for Project01 three-stage distillation."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import torch

from llama_cpp_gemma4_teacher import LlamaCppGemma4Teacher
from project01_student_config import load_student_config, validate_runtime_inputs
from project01_student_data import (
    LogicalSequence,
    ReasoningTrainingStream,
    StructuredChatTrainingStream,
    apply_sequence_budget,
    pack_static_student_bucket,
    pack_student_batch,
)
from project01_student_loss import chunked_project01_alignment
from project01_frozen_vocabulary import (
    load_frozen_teacher_embedding,
    load_frozen_teacher_final_norm,
)
from project01_periodic_eval import run_periodic_training_evaluation
from project01_student_model import build_student
from project01_teacher_target_parquet import (
    LongTeacherTargetRecord,
    TeacherTargetShardMetadata,
    offload_teacher_target_record_to_cpu,
    read_teacher_target_shard_strict,
    write_teacher_target_shard_atomic,
)
from train_project01_student import (
    MIN_128K_GATE_TOKENS,
    TokenCosineScheduler,
    TokenWeightedGradientAccumulator,
    _atomic_json,
    _load_training_data_contracts,
    _sha256_file,
    assert_bf16_optimizer_moments,
    build_optimizer,
    collect_teacher_targets,
    compile_student_buckets_strict,
    iter_static_short_batches,
)


def _base(config_path: Path, stage: str) -> dict[str, object]:
    return {
        "schema_version": 1,
        "status": "running",
        "stage": stage,
        "config_sha256": _sha256_file(config_path),
    }


def _memory() -> dict[str, float]:
    return {
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }


def _student_backward(
    config,
    student,
    compiled,
    batch,
    teacher_router_inputs,
    teacher_final_output,
    valid_mask,
    eligible_positions: int,
):
    optimizer = build_optimizer(student, config.optimizer)
    scheduler = TokenCosineScheduler(
        config.profile.total_tokens,
        config.schedule.warmup_fraction,
        config.optimizer.peak_lr,
        config.schedule.final_lr_fraction,
    )
    accumulator = TokenWeightedGradientAccumulator(
        parameters=tuple(
            parameter for parameter in student.parameters() if parameter.requires_grad
        ),
        optimizer=optimizer,
        scheduler=scheduler,
        grad_clip_norm=config.optimizer.grad_clip_norm,
        global_eligible_tokens=scheduler.warmup_tokens,
    )
    output = compiled(batch)
    if output.logits is not None:
        raise RuntimeError("CUDA gate student constructed forbidden full logits")
    real_tokens = valid_mask.numel()
    loss = chunked_project01_alignment(
        teacher_router_inputs,
        {block: value[:real_tokens] for block, value in output.router_inputs.items()},
        teacher_final_output,
        output.final_output[:real_tokens],
        valid_mask,
        chunk_size=2_048,
        checkpoint_chunks=True,
    )
    step = accumulator.backward(
        loss.total,
        valid_positions=int(valid_mask.sum().item()),
        eligible_positions=eligible_positions,
    )
    if step is None:
        step = accumulator.force_partial_step()
    if step is None:
        raise RuntimeError("CUDA gate did not execute an optimizer step")
    assert_bf16_optimizer_moments(optimizer)
    torch.cuda.synchronize()
    return loss, step


def _static_bucket_probe_batch(
    token_count: int,
    *,
    student_id: int,
    teacher_id: int,
):
    sequence = LogicalSequence(
        student_ids=(student_id,) * token_count,
        teacher_ids=(teacher_id,) * token_count,
        eligible_mask=(True,) * token_count,
        valid_loss_mask=(True,) * token_count,
    )
    return pack_static_student_bucket(
        [sequence],
        phase="reasoning",
        remaining_eligible_budget=token_count,
        dummy_student_id=student_id,
        dummy_teacher_id=teacher_id,
    )


def run_bucket_cache(config_path: Path, workspace: Path) -> dict[str, object]:
    del workspace
    config = load_student_config(config_path)
    validate_runtime_inputs(config)
    tokenizer, _chat_template = _load_training_data_contracts(config)
    student_id = int(tokenizer.bos_id())
    teacher_id = student_id
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    frozen = load_frozen_teacher_embedding(
        config.paths.teacher_gguf, config.architecture, device="cuda:0"
    )
    student = build_student(
        config.architecture,
        frozen_embedding=frozen,
        frozen_final_norm_weight=load_frozen_teacher_final_norm(
            config.paths.teacher_gguf, config.architecture, device="cuda:0"
        ),
        device="cuda:0",
    )
    compiled = compile_student_buckets_strict(student)
    bucket_order = (8_192, 16_384, 8_192)
    started = time.monotonic()
    for bucket_tokens in bucket_order:
        batch = _static_bucket_probe_batch(
            bucket_tokens,
            student_id=student_id,
            teacher_id=teacher_id,
        )
        cuda_batch = batch.to("cuda:0")
        output = compiled(cuda_batch)
        if output.final_hidden.shape != (bucket_tokens, config.architecture.hidden_size):
            raise RuntimeError("compiled bucket cache gate returned the wrong final-hidden shape")
        if not bool(torch.isfinite(output.final_hidden).all().item()):
            raise FloatingPointError("compiled bucket cache gate returned NaN or Inf")
        torch.cuda.synchronize()
        del output, cuda_batch, batch
        torch.cuda.empty_cache()
    return {
        **_base(config_path, "bucket-cache"),
        "status": "passed",
        "bucket_order": list(bucket_order),
        "elapsed_seconds": time.monotonic() - started,
        **_memory(),
    }


def run_short(config_path: Path, workspace: Path) -> dict[str, object]:
    config = load_student_config(config_path)
    validate_runtime_inputs(config)
    tokenizer, chat_template = _load_training_data_contracts(config)
    structured = StructuredChatTrainingStream(
        config.paths.structured_corpus,
        tokenizer,
        chat_template,
        required_eligible_positions=config.profile.phase1_schedule_tokens,
    )
    batch = next(
        iter_static_short_batches(
            structured,
            phase="short_structured",
            dummy_student_id=int(tokenizer.bos_id()),
            dummy_teacher_id=int(tokenizer.bos_id()),
        )
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    frozen = load_frozen_teacher_embedding(
        config.paths.teacher_gguf, config.architecture, device="cuda:0"
    )
    student = build_student(
        config.architecture,
        frozen_embedding=frozen,
        frozen_final_norm_weight=load_frozen_teacher_final_norm(
            config.paths.teacher_gguf, config.architecture, device="cuda:0"
        ),
        device="cuda:0",
    )
    compiled = compile_student_buckets_strict(student)
    started = time.monotonic()
    with LlamaCppGemma4Teacher(
        config.paths.teacher_gguf,
        n_ctx=8_192,
        n_batch=4_096,
        n_ubatch=512,
        n_seq_max=1,
    ) as teacher:
        cuda_batch = batch.to("cuda:0")
        targets = collect_teacher_targets(teacher, cuda_batch)
        loss, step = _student_backward(
            config,
            student,
            compiled,
            cuda_batch,
            targets.router_inputs,
            targets.final_output,
            cuda_batch.valid_loss_mask,
            batch.eligible_positions,
        )
        periodic_eval = run_periodic_training_evaluation(
            teacher,
            student,
            tokenizer,
            chat_template,
            frozen,
            batch.eligible_positions,
            prompt_ids=(1,),
        )
    return {
        **_base(config_path, "short-distill"),
        "status": "passed",
        "physical_tokens": batch.student_ids.numel(),
        "valid_positions": batch.valid_positions,
        "total_loss": float(loss.total.detach().item()),
        "gradient_norm": step.gradient_norm,
        "periodic_eval": periodic_eval,
        "elapsed_seconds": time.monotonic() - started,
        **_memory(),
    }


def _near_128k_sequence(config) -> LogicalSequence:
    stream = ReasoningTrainingStream(
        config.paths.reasoning_corpus,
        required_eligible_positions=config.profile.reasoning_tokens,
        loader_workers=config.pipeline.phase2_input_workers,
    )
    remaining = config.profile.reasoning_tokens
    for sequence in stream:
        routed, taken = apply_sequence_budget(
            sequence, remaining_eligible_budget=remaining
        )
        remaining -= taken
        if len(routed.student_ids) >= MIN_128K_GATE_TOKENS:
            return routed
        if remaining == 0:
            break
    raise RuntimeError(
        f"reasoning reservoir contains no complete trajectory with at least "
        f"{MIN_128K_GATE_TOKENS} tokens"
    )


def run_materialize(config_path: Path, workspace: Path) -> dict[str, object]:
    config = load_student_config(config_path)
    validate_runtime_inputs(config)
    _tokenizer, _chat_template = _load_training_data_contracts(config)
    sequence = _near_128k_sequence(config)
    batch = pack_student_batch(
        [sequence],
        phase="reasoning",
        max_tokens=131_072,
        remaining_eligible_budget=sequence.eligible_count,
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with LlamaCppGemma4Teacher(
        config.paths.teacher_gguf,
        n_ctx=131_072,
        n_batch=4_096,
        n_ubatch=512,
        n_seq_max=1,
    ) as teacher:
        cuda_batch = batch.to("cuda:0")
        targets = collect_teacher_targets(teacher, cuda_batch)
        cuda_record = LongTeacherTargetRecord(
            physical_row_index=sequence.physical_row or 0,
            token_ids=cuda_batch.student_ids.to(torch.int32),
            valid_loss_mask=cuda_batch.valid_loss_mask,
            eligible_mask=cuda_batch.eligible_mask,
            router_inputs=targets.router_inputs,
            final_output=targets.final_output,
        )
        record = offload_teacher_target_record_to_cpu(cuda_record)
        record_devices = {
            record.token_ids.device.type,
            record.valid_loss_mask.device.type,
            record.eligible_mask.device.type,
            *(target.values.device.type for target in record.router_inputs.values()),
            record.final_output.values.device.type,
        }
        if record_devices != {"cpu"}:
            raise RuntimeError(f"CUDA gate target offload left devices {record_devices}")
        del cuda_record, targets, cuda_batch, batch
        torch.cuda.empty_cache()
        metadata = write_teacher_target_shard_atomic(
            workspace / "near-128k.parquet", record
        )
        peak = _memory()
    result = {
        **_base(config_path, "materialize-long"),
        "status": "passed",
        "physical_row_index": record.physical_row_index,
        "physical_tokens": record.token_count,
        "eligible_positions": record.eligible_count,
        "target_metadata": dataclasses.asdict(metadata),
        "target_device": "cpu",
        "input_workers": config.pipeline.phase2_input_workers,
        "writer_workers": config.pipeline.phase2_writer_workers,
        "max_inflight_targets": config.pipeline.phase2_max_inflight_targets,
        "elapsed_seconds": time.monotonic() - started,
        **peak,
    }
    _atomic_json(workspace / "target_metadata.json", result)
    return result


def run_long(config_path: Path, workspace: Path) -> dict[str, object]:
    config = load_student_config(config_path)
    validate_runtime_inputs(config)
    tokenizer, _chat_template = _load_training_data_contracts(config)
    materialize = json.loads((workspace / "target_metadata.json").read_text())
    metadata = TeacherTargetShardMetadata(**materialize["target_metadata"])
    record = read_teacher_target_shard_strict(
        workspace / metadata.filename, expected_metadata=metadata
    )
    sequence = LogicalSequence(
        student_ids=tuple(record.token_ids.tolist()),
        teacher_ids=tuple(record.token_ids.tolist()),
        eligible_mask=tuple(record.eligible_mask.tolist()),
        valid_loss_mask=tuple(record.valid_loss_mask.tolist()),
        physical_row=record.physical_row_index,
    )
    batch = pack_static_student_bucket(
        [sequence],
        phase="reasoning",
        remaining_eligible_budget=record.eligible_count,
        dummy_student_id=int(tokenizer.bos_id()),
        dummy_teacher_id=int(tokenizer.bos_id()),
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    frozen = load_frozen_teacher_embedding(
        config.paths.teacher_gguf, config.architecture, device="cuda:0"
    )
    student = build_student(
        config.architecture,
        frozen_embedding=frozen,
        frozen_final_norm_weight=load_frozen_teacher_final_norm(
            config.paths.teacher_gguf, config.architecture, device="cuda:0"
        ),
        device="cuda:0",
    )
    compiled = compile_student_buckets_strict(student)
    started = time.monotonic()
    loss, step = _student_backward(
        config,
        student,
        compiled,
        batch.to("cuda:0"),
        dict(record.router_inputs),
        record.final_output,
        record.valid_loss_mask,
        record.eligible_count,
    )
    return {
        **_base(config_path, "long-distill"),
        "status": "passed",
        "physical_tokens": record.token_count,
        "valid_positions": int(record.valid_loss_mask.sum().item()),
        "total_loss": float(loss.total.detach().item()),
        "gradient_norm": step.gradient_norm,
        "verification_workers": config.pipeline.phase3_verification_workers,
        "reader_workers": config.pipeline.phase3_reader_workers,
        "max_prefetched_records": config.pipeline.phase3_max_prefetched_records,
        "elapsed_seconds": time.monotonic() - started,
        **_memory(),
    }


def parse_cli(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("bucket-cache", "short", "materialize", "long"),
        required=True,
    )
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_cli(sys.argv[1:] if argv is None else argv)
    args.workspace.mkdir(parents=True, exist_ok=True)
    functions = {
        "bucket-cache": run_bucket_cache,
        "short": run_short,
        "materialize": run_materialize,
        "long": run_long,
    }
    report = _base(args.profile, args.stage)
    try:
        report = functions[args.stage](args.profile, args.workspace)
        _atomic_json(args.report, report)
        print(json.dumps(report, sort_keys=True), flush=True)
        return 0
    except BaseException as error:
        report.update(
            status="failed",
            error_type=type(error).__name__,
            error=str(error),
        )
        _atomic_json(args.report, report)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
