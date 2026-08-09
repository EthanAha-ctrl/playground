#!/usr/bin/env python3

from __future__ import annotations

import dataclasses
import tempfile
import unittest
import hashlib
import json
import threading
import time
from pathlib import Path
from unittest import mock

import torch
import numpy as np

import train_project01_student as student_training

from project01_student_config import OptimizerConfig
from project01_student_data import (
    STATIC_BUCKET_TOKENS,
    LogicalSequence,
    pack_static_student_bucket,
)
from train_project01_student import (
    _write_optimizer_metric,
    _prepare_teacher_cpu_inputs,
    _split_teacher_cpu_sequences,
    _validate_compile_gate_metrics,
    TokenCosineScheduler,
    _load_passing_gate,
    build_optimizer,
    CompiledStudentBuckets,
    compile_student_buckets_strict,
    iter_physical_batches,
    load_teacher_pca_bases,
    TeacherTargets,
    TokenWeightedGradientAccumulator,
    GradientStepResult,
)
from project01_student_loss import DistillationLossOutput, HiddenLossOutput, OutputKDLoss
from project01_teacher_target_fp8 import quantize_teacher_target_fp8
from project01_teacher_target_parquet import TeacherTargetShardMetadata


class SchedulerTests(unittest.TestCase):
    def test_scheduler_is_global_and_phase_transparent(self) -> None:
        scheduler = TokenCosineScheduler(
            total_tokens=100_000_000,
            warmup_fraction=0.02,
            peak_lr=3e-4,
            final_lr_fraction=0.1,
        )
        before = scheduler.lr_at(49_999_999)
        after = scheduler.lr_at(50_000_000)
        self.assertLess(abs(after - before), 1e-10)
        self.assertEqual(scheduler.lr_at(0), 0.0)
        self.assertAlmostEqual(scheduler.lr_at(100_000_000), 3e-5)

    def test_optimizer_metric_writes_identical_jsonl_and_tensorboard_payloads(self) -> None:
        class CaptureWriter:
            def __init__(self) -> None:
                self.rows = []

            def write(self, metrics) -> None:
                self.rows.append(dict(metrics))

        jsonl_writer = CaptureWriter()
        tensorboard_writer = CaptureWriter()
        loss = DistillationLossOutput(
            total=torch.tensor(1.25),
            hidden=HiddenLossOutput(
                mean=torch.tensor(0.75),
                per_layer=tuple(torch.tensor(0.75) for _ in range(15)),
            ),
            output=OutputKDLoss(
                loss=torch.tensor(5.75),
                teacher_entropy=torch.tensor(0.5),
                student_entropy=torch.tensor(4.5),
                top1_agreement=torch.tensor(0.25),
            ),
        )
        step = GradientStepResult(
            valid_positions=131_072,
            eligible_positions=129_000,
            learning_rate=3e-4,
            gradient_norm=1.5,
        )
        with mock.patch("train_project01_student.time.monotonic", return_value=12.0), mock.patch(
            "train_project01_student.torch.cuda.memory_allocated", return_value=800 * 2**20
        ), mock.patch(
            "train_project01_student.torch.cuda.memory_reserved", return_value=2400 * 2**20
        ):
            _write_optimizer_metric(
                jsonl_writer,
                tensorboard_writer,
                objective="raw_projected_hidden_mse_v1",
                step_number=7,
                phase="short_raw",
                step=step,
                global_eligible_tokens=917_504,
                loss=loss,
                phase_eligible_tokens=917_504,
                started=2.0,
            )

        self.assertEqual(jsonl_writer.rows, tensorboard_writer.rows)
        self.assertEqual(jsonl_writer.rows[0]["objective"], "raw_projected_hidden_mse_v1")
        self.assertEqual(jsonl_writer.rows[0]["hidden_mse"], 0.75)
        self.assertNotIn("hidden_ce", jsonl_writer.rows[0])

    def test_scheduler_rejects_out_of_range_progress(self) -> None:
        scheduler = TokenCosineScheduler(100, 0.02, 3e-4, 0.1)
        for progress in (-1, 101):
            with self.assertRaises(ValueError):
                scheduler.lr_at(progress)


class GateBatchTests(unittest.TestCase):
    def test_reasoning_gate_uses_largest_complete_prefix_without_splitting(self) -> None:
        mapping = np.arange(32, dtype=np.int64)
        sequences = [
            LogicalSequence.from_student_ids(
                list(range(length)),
                mapping,
                special_student_ids=frozenset(),
                physical_row=row,
            )
            for row, length in enumerate((6, 4, 3))
        ]
        batch = next(
            iter_physical_batches(
                sequences,
                phase="reasoning",
                eligible_budget=13,
                max_tokens=10,
            )
        )
        self.assertEqual(batch.student_ids.numel(), 10)
        self.assertEqual(batch.physical_rows, (0, 1))
        self.assertEqual(batch.cu_seqlens.tolist(), [0, 6, 10])

    def test_passing_gate_accepts_near_capacity_complete_trajectories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "profile.json"
            config.write_text("{}\n", encoding="utf-8")
            report = root / "gate.json"
            report.write_text(
                json.dumps(
                    {
                        "status": "passed",
                        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                        "short_distill": {"status": "passed", "physical_tokens": 8192},
                        "materialize_long": {
                            "status": "passed",
                            "physical_tokens": 129_963,
                        },
                        "long_distill": {
                            "status": "passed",
                            "physical_tokens": 129_963,
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "parallel pipeline"):
                _load_passing_gate(report, config)
            payload = json.loads(report.read_text())
            payload["materialize_long"].update(
                target_device="cpu",
                input_workers=4,
                writer_workers=4,
                max_inflight_targets=4,
            )
            payload["long_distill"].update(
                verification_workers=4,
                reader_workers=4,
                max_prefetched_records=4,
            )
            report.write_text(json.dumps(payload), encoding="utf-8")
            loaded = _load_passing_gate(report, config)
            self.assertEqual(loaded["long_distill"]["physical_tokens"], 129_963)


class CompileMetricTests(unittest.TestCase):
    def test_late_layer_drift_is_reported_without_rejecting_healthy_first_layer(self) -> None:
        _validate_compile_gate_metrics(
            eager_repeat_error=0.0,
            layer_cosines={1: 0.9999, 15: 0.25},
            compiled_values_finite=True,
            compiled_gradients_finite=True,
        )

    def test_low_first_layer_cosine_is_fatal(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "first-layer cosine"):
            _validate_compile_gate_metrics(
                eager_repeat_error=0.0,
                layer_cosines={1: 0.998, 15: 0.998},
                compiled_values_finite=True,
                compiled_gradients_finite=True,
            )


class TeacherBoundaryTests(unittest.TestCase):
    def test_teacher_targets_reject_fp32_storage(self) -> None:
        fp32 = torch.ones(2, 3, dtype=torch.float32)
        with self.assertRaisesRegex(TypeError, "scaled FP8"):
            TeacherTargets(
                projected_hidden={layer: fp32 for layer in range(2, 31, 2)},
                logits_8k=fp32,
            )

        encoded = quantize_teacher_target_fp8(fp32)
        targets = TeacherTargets(
            projected_hidden={layer: encoded for layer in range(2, 31, 2)},
            logits_8k=encoded,
        )
        self.assertEqual(targets.logits_8k.values.dtype, torch.float8_e4m3fn)

    def test_teacher_metadata_is_explicit_contiguous_cpu_int32(self) -> None:
        teacher_ids, positions, sequence_ids = _prepare_teacher_cpu_inputs(
            torch.tensor([10, 11, 12], dtype=torch.long),
            torch.tensor([0, 1, 0], dtype=torch.long),
            torch.tensor([0, 0, 1], dtype=torch.long),
        )
        for tensor in (teacher_ids, positions, sequence_ids):
            self.assertEqual(tensor.device.type, "cpu")
            self.assertEqual(tensor.dtype, torch.int32)
            self.assertTrue(tensor.is_contiguous())

    def test_teacher_sequences_are_serialized_with_local_sequence_zero(self) -> None:
        teacher_ids = torch.tensor([10, 11, 12, 13, 14], dtype=torch.int32)
        positions = torch.tensor([0, 1, 2, 0, 1], dtype=torch.int32)
        sequence_ids = torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32)
        sequences = _split_teacher_cpu_sequences(
            teacher_ids,
            positions,
            sequence_ids,
            torch.tensor([0, 3, 5], dtype=torch.int32),
        )
        self.assertEqual(len(sequences), 2)
        self.assertEqual(sequences[0][0].tolist(), [10, 11, 12])
        self.assertEqual(sequences[1][1].tolist(), [0, 1])
        self.assertEqual(sequences[0][2].tolist(), [0, 0, 0])
        self.assertEqual(sequences[1][2].tolist(), [0, 0])

    def test_teacher_serialization_skips_static_trailing_zero_length_slots(self) -> None:
        sequences = _split_teacher_cpu_sequences(
            torch.tensor([10, 11, 12, 13, 14], dtype=torch.int32),
            torch.tensor([0, 1, 2, 0, 1], dtype=torch.int32),
            torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32),
            torch.tensor([0, 3, 5, 5, 5], dtype=torch.int32),
        )
        self.assertEqual(len(sequences), 2)
        self.assertEqual(sequences[0][0].tolist(), [10, 11, 12])
        self.assertEqual(sequences[1][0].tolist(), [13, 14])


class OptimizerTests(unittest.TestCase):
    def test_token_weighted_accumulation_normalizes_once_and_keeps_scheduler_progress(self) -> None:
        parameter = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.bfloat16))

        class RecordingOptimizer:
            def __init__(self) -> None:
                self.param_groups = [{"params": [parameter], "lr": 0.0}]
                self.observed_gradients: list[float] = []

            def zero_grad(self, *, set_to_none: bool) -> None:
                parameter.grad = None if set_to_none else torch.zeros_like(parameter)

            def step(self) -> None:
                self.observed_gradients.append(float(parameter.grad.float().item()))

        class RecordingScheduler:
            def __init__(self) -> None:
                self.progress: list[int] = []

            def apply(self, optimizer, global_eligible_tokens: int) -> float:
                self.progress.append(global_eligible_tokens)
                optimizer.param_groups[0]["lr"] = 0.25
                return 0.25

        optimizer = RecordingOptimizer()
        scheduler = RecordingScheduler()
        accumulator = TokenWeightedGradientAccumulator(
            parameters=(parameter,),
            optimizer=optimizer,
            scheduler=scheduler,
            target_valid_positions=4,
            grad_clip_norm=100.0,
        )
        self.assertIsNone(
            accumulator.backward(
                parameter.float() * 2.0,
                valid_positions=3,
                eligible_positions=2,
            )
        )
        step = accumulator.backward(
            parameter.float() * 4.0,
            valid_positions=1,
            eligible_positions=1,
        )
        self.assertIsNotNone(step)
        self.assertEqual(optimizer.observed_gradients, [2.5])
        self.assertEqual(scheduler.progress, [0])
        self.assertEqual(accumulator.global_eligible_tokens, 3)
        self.assertEqual(accumulator.pending_valid_positions, 0)

        accumulator.backward(
            parameter.float() * 6.0,
            valid_positions=2,
            eligible_positions=2,
        )
        partial = accumulator.force_partial_step()
        self.assertIsNotNone(partial)
        self.assertEqual(optimizer.observed_gradients, [2.5, 6.0])
        self.assertEqual(scheduler.progress, [0, 3])
        self.assertEqual(accumulator.global_eligible_tokens, 5)

    def test_adam_moments_are_bf16_after_first_step(self) -> None:
        model = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
        config = OptimizerConfig("AdamW", 3e-4, (0.9, 0.95), 1e-8, 0.01, 1.0)
        optimizer = build_optimizer(model, config)
        model(torch.ones(2, 4, dtype=torch.bfloat16)).float().sum().backward()
        optimizer.step()
        for state in optimizer.state.values():
            self.assertEqual(state["exp_avg"].dtype, torch.bfloat16)
            self.assertEqual(state["exp_avg_sq"].dtype, torch.bfloat16)

    def test_compile_contract_has_no_eager_fallback(self) -> None:
        model = torch.nn.Linear(2, 2)
        compiled_values = [f"compiled-{bucket}" for bucket in STATIC_BUCKET_TOKENS]
        with mock.patch("torch.compile", side_effect=compiled_values) as compile_mock:
            compiled = compile_student_buckets_strict(model)
        self.assertEqual(tuple(compiled.runners), STATIC_BUCKET_TOKENS)
        self.assertEqual(tuple(compiled.runners.values()), tuple(compiled_values))
        self.assertEqual(compile_mock.call_count, 5)
        runner_ids = set()
        for call, bucket in zip(compile_mock.call_args_list, STATIC_BUCKET_TOKENS):
            runner = call.args[0]
            runner_ids.add(id(runner))
            self.assertEqual(runner.bucket_tokens, bucket)
            self.assertEqual(
                call.kwargs,
                {
                    "backend": "inductor",
                    "mode": "default",
                    "fullgraph": True,
                    "dynamic": False,
                },
            )
        self.assertEqual(len(runner_ids), 5)
        self.assertTrue(torch._dynamo.config.error_on_recompile)
        self.assertFalse(torch._dynamo.config.suppress_errors)

    def test_static_bucket_runners_have_isolated_forward_code_objects(self) -> None:
        runners = student_training.build_static_student_bucket_runners(
            torch.nn.Linear(2, 2)
        )
        forward_codes = {type(runner).forward.__code__ for runner in runners.values()}
        self.assertEqual(len(forward_codes), len(STATIC_BUCKET_TOKENS))

    def test_static_bucket_runners_do_not_recompile_across_bucket_shapes(self) -> None:
        class EchoModel(torch.nn.Module):
            def forward(
                self,
                input_ids,
                metadata,
                *,
                return_logits,
                activation_checkpointing,
            ):
                self.assert_contract(return_logits, activation_checkpointing)
                return input_ids + metadata.positions

            @staticmethod
            def assert_contract(return_logits, activation_checkpointing) -> None:
                if return_logits or not activation_checkpointing:
                    raise RuntimeError("static bucket runner changed the student call contract")

        torch._dynamo.reset()
        try:
            runners = student_training.build_static_student_bucket_runners(EchoModel())
            with torch._dynamo.config.patch(
                error_on_recompile=True,
                suppress_errors=False,
            ):
                compiled = {
                    bucket: torch.compile(
                        runner,
                        backend="eager",
                        fullgraph=True,
                        dynamic=False,
                    )
                    for bucket, runner in runners.items()
                    if bucket in (8_192, 16_384)
                }
                cu_seqlens = torch.zeros(65, dtype=torch.int32)
                for bucket in (8_192, 16_384, 8_192):
                    values = torch.arange(bucket, dtype=torch.int64)
                    output = compiled[bucket](values, cu_seqlens, values)
                    self.assertEqual(output.shape, (bucket,))
        finally:
            torch._dynamo.reset()

    def test_compiled_bucket_dispatch_requires_exact_static_shapes(self) -> None:
        mapping = np.arange(32, dtype=np.int64) + 100
        sequence = LogicalSequence.from_student_ids(
            [2, 4, 5],
            mapping,
            special_student_ids=frozenset({2}),
        )
        batch = pack_static_student_bucket(
            [sequence],
            phase="reasoning",
            remaining_eligible_budget=2,
            dummy_student_id=2,
            dummy_teacher_id=102,
        )
        calls: list[tuple[int, int, int]] = []
        runners = {
            bucket: (
                lambda input_ids, cu_seqlens, positions, bucket=bucket: calls.append(
                    (input_ids.numel(), cu_seqlens.numel(), positions.numel())
                )
                or bucket
            )
            for bucket in STATIC_BUCKET_TOKENS
        }
        compiled = CompiledStudentBuckets(runners)
        self.assertEqual(compiled(batch), 8192)
        self.assertEqual(calls, [(8192, 65, 8192)])

        malformed = dataclasses.replace(batch, cu_seqlens=batch.cu_seqlens[:-1])
        with self.assertRaisesRegex(ValueError, "65"):
            compiled(malformed)


class WriterPipelineTests(unittest.TestCase):
    def test_later_writer_failure_wakes_capacity_waiter_before_oldest_finishes(self) -> None:
        release_oldest = threading.Event()
        release_others = threading.Event()

        def write_temporary(path, record):
            if record == 0:
                release_oldest.wait(timeout=2.0)
            elif record == 1:
                time.sleep(0.05)
                raise RuntimeError("writer boom")
            else:
                release_others.wait(timeout=2.0)
            return TeacherTargetShardMetadata(
                filename=path.name,
                physical_row_index=record,
                token_count=1,
                eligible_count=1,
                size_bytes=1,
                sha256=f"{record + 1:064x}",
            )

        pipeline = student_training._OrderedTargetWriterPipeline(
            writer_workers=4,
            max_inflight_targets=4,
            write_temporary=write_temporary,
            publish_temporary=lambda path, metadata: None,
            publish_manifest=lambda metadata: None,
        )
        for row in range(4):
            pipeline.submit(Path(f"row-{row}.parquet"), row)

        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "writer boom"):
            pipeline.wait_for_capacity()
        self.assertLess(time.monotonic() - started, 0.5)
        self.assertFalse(release_oldest.is_set())

        release_oldest.set()
        release_others.set()
        pipeline.abort()

    def test_four_unpublished_targets_block_capacity_before_fifth_launch(self) -> None:
        releases = [threading.Event() for _ in range(4)]
        published: list[int] = []

        def write_temporary(path, record):
            releases[record].wait(timeout=2.0)
            return TeacherTargetShardMetadata(
                filename=path.name,
                physical_row_index=record,
                token_count=1,
                eligible_count=1,
                size_bytes=1,
                sha256=f"{record + 1:064x}",
            )

        pipeline = student_training._OrderedTargetWriterPipeline(
            writer_workers=4,
            max_inflight_targets=4,
            write_temporary=write_temporary,
            publish_temporary=lambda path, metadata: None,
            publish_manifest=lambda metadata: published.append(
                metadata.physical_row_index
            ),
        )
        for row in range(4):
            pipeline.wait_for_capacity()
            pipeline.submit(Path(f"row-{row}.parquet"), row)

        fifth_launched = threading.Event()
        failure: list[BaseException] = []

        def wait_then_launch() -> None:
            try:
                pipeline.wait_for_capacity()
                fifth_launched.set()
            except BaseException as error:
                failure.append(error)

        waiter = threading.Thread(target=wait_then_launch)
        waiter.start()
        time.sleep(0.05)
        self.assertFalse(fifth_launched.is_set())
        releases[0].set()
        waiter.join(timeout=1.0)
        self.assertFalse(waiter.is_alive())
        self.assertFalse(failure)
        self.assertTrue(fifth_launched.is_set())
        self.assertEqual(published, [0])

        for release in releases[1:]:
            release.set()
        pipeline.drain()
        pipeline.close()
        self.assertEqual(published, [0, 1, 2, 3])
        self.assertEqual(pipeline.maximum_inflight_targets, 4)
        self.assertEqual(pipeline.pause_count, 1)


class PCALoaderTests(unittest.TestCase):
    def test_loader_requires_direct_projection_and_exact_layers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pca.pt"
            pca = {
                layer: {
                    "mean": torch.zeros(5, dtype=torch.float64),
                    "eigenvalues": torch.ones(5, dtype=torch.float64),
                    "basis": torch.eye(5, 3, dtype=torch.float64),
                }
                for layer in range(2, 31, 2)
            }
            torch.save(
                {
                    "schema_version": 1,
                    "projection": "teacher_hidden @ teacher_pca",
                    "mean_subtracted_in_projection": False,
                    "provenance_sha256": "a" * 64,
                    "pca": pca,
                },
                path,
            )
            bases, provenance = load_teacher_pca_bases(
                path,
                device="cpu",
                teacher_hidden_size=5,
                student_hidden_size=3,
            )
            self.assertEqual(tuple(bases), tuple(range(2, 31, 2)))
            self.assertEqual(bases[2].dtype, torch.float32)
            self.assertEqual(provenance, "a" * 64)


if __name__ == "__main__":
    unittest.main()
