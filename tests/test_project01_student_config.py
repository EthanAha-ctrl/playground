#!/usr/bin/env python3

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import project01_student_config
from project01_distillation_contract import HIDDEN_OBJECTIVE
from project01_student_config import load_student_config, validate_runtime_inputs


class StudentConfigTests(unittest.TestCase):
    def test_canonical_phase1_uses_one_pass_schedule_and_10m_checkpoints(self) -> None:
        config = load_student_config(Path("configs/project01_student_phase1.json"))

        self.assertEqual(config.profile.name, "unified_phase1")
        self.assertEqual(config.profile.phase1_schedule_tokens, 1_870_000_000)
        self.assertEqual(config.profile.reasoning_tokens, 0)
        self.assertEqual(config.profile.total_tokens, 1_870_000_000)
        self.assertEqual(config.profile.rolling_checkpoint_tokens, 10_000_000)
        self.assertEqual(
            int(config.profile.total_tokens * config.schedule.warmup_fraction),
            37_400_000,
        )

    def test_phase1_guard_rejects_every_legacy_profile(self) -> None:
        canonical = load_student_config(Path("configs/project01_student_phase1.json"))
        project01_student_config.require_unified_phase1_profile(canonical)

        for filename in (
            "project01_student_100m.json",
            "project01_student_350m.json",
            "project01_student_10b.json",
        ):
            with self.subTest(filename=filename):
                legacy = load_student_config(Path("configs") / filename)
                with self.assertRaisesRegex(ValueError, "unified_phase1"):
                    project01_student_config.require_unified_phase1_profile(legacy)

    def test_phase1_runtime_inputs_do_not_require_deferred_reasoning_manifest(self) -> None:
        payload = json.loads(Path("configs/project01_student_phase1.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            required = {
                name: root / name
                for name in ("teacher_gguf", "tokenizer_model", "structured_corpus")
            }
            for path in required.values():
                path.write_text("fixture", encoding="utf-8")
            config_path = root / "phase1.json"
            config_path.write_text(
                json.dumps(
                    {
                        **payload,
                        "paths": {
                            **{name: str(path) for name, path in required.items()},
                            "reasoning_corpus": str(root / "missing-reasoning.json"),
                        },
                    }
                ),
                encoding="utf-8",
            )
            config = load_student_config(config_path)

            resolved = project01_student_config.validate_phase1_runtime_inputs(config)

        self.assertEqual(
            resolved,
            {name: str(path.resolve()) for name, path in required.items()},
        )

    def test_three_profiles_have_exact_fixed_contracts(self) -> None:
        expected = {
            "project01_student_100m.json": (
                (50_000_000, 50_000_000, 10_000_000),
                "reports/project01_teacher_reasoning_trajectory_manifest_128k_50m.json",
            ),
            "project01_student_350m.json": (
                (300_000_000, 50_000_000, 25_000_000),
                "reports/project01_teacher_reasoning_trajectory_manifest_128k_50m.json",
            ),
            "project01_student_10b.json": (
                (8_571_428_571, 1_428_571_429, 100_000_000),
                "reports/project01_teacher_reasoning_trajectory_manifest_128k_1428571429.json",
            ),
        }
        for filename, (budgets, reasoning_corpus) in expected.items():
            with self.subTest(filename=filename):
                config = load_student_config(Path("configs") / filename)
                self.assertEqual(
                    (
                        config.profile.phase1_schedule_tokens,
                        config.profile.reasoning_tokens,
                        config.profile.rolling_checkpoint_tokens,
                    ),
                    budgets,
                )
                self.assertEqual(config.architecture.layers, 15)
                self.assertEqual(config.architecture.hidden_size, 2816)
                self.assertEqual(config.architecture.q_heads, 16)
                self.assertEqual(config.architecture.local_kv_heads, 8)
                self.assertEqual(config.architecture.full_kv_heads, 2)
                self.assertEqual(config.architecture.local_head_dim, 256)
                self.assertEqual(config.architecture.full_head_dim, 512)
                self.assertEqual(config.architecture.intermediate_size, 2112)
                self.assertEqual(config.architecture.vocab_size, 262_144)
                self.assertEqual(config.architecture.max_physical_tokens, 131_072)
                self.assertEqual(config.architecture.short_max_sequence_tokens, 8_192)
                self.assertEqual(config.architecture.sliding_window, 1_024)
                self.assertEqual(
                    config.hidden_objective,
                    HIDDEN_OBJECTIVE,
                )
                self.assertEqual(
                    set(config.paths.__dict__),
                    {"teacher_gguf", "tokenizer_model", "structured_corpus", "reasoning_corpus"},
                )
                self.assertEqual(
                    config.paths.tokenizer_model,
                    Path("cache/gemma/tokenizer/tokenizer_gemma4.model"),
                )
                self.assertEqual(
                    config.paths.structured_corpus,
                    Path(
                        "/mnt/s8t/dataset-corpus/jingyaogong/minimind_dataset/"
                        "sft_t2t.jsonl"
                    ),
                )
                self.assertEqual(config.paths.reasoning_corpus, Path(reasoning_corpus))
                self.assertEqual(
                    set(config.__dict__),
                    {
                        "profile",
                        "architecture",
                        "optimizer",
                        "schedule",
                        "precision",
                        "pipeline",
                        "paths",
                        "hidden_objective",
                    },
                )
                self.assertEqual(config.optimizer.name, "AdamW")
                self.assertEqual(config.precision.parameter_dtype, "bfloat16")
                self.assertEqual(
                    (
                        config.pipeline.phase2_input_workers,
                        config.pipeline.phase2_writer_workers,
                        config.pipeline.phase2_max_inflight_targets,
                        config.pipeline.phase3_verification_workers,
                        config.pipeline.phase3_reader_workers,
                        config.pipeline.phase3_max_prefetched_records,
                    ),
                    (4, 4, 4, 4, 4, 4),
                )

    def test_unknown_keys_and_wrong_optimizer_fail_loudly(self) -> None:
        payload = json.loads(Path("configs/project01_student_100m.json").read_text())
        cases = (
            ("unknown root key", {**payload, "mystery": 1}, "unknown keys"),
            (
                "missing hidden objective",
                {
                    **payload,
                    "loss": {
                        key: value
                        for key, value in payload["loss"].items()
                        if key != "hidden_objective"
                    },
                },
                "loss keys must be exactly",
            ),
            (
                "wrong optimizer",
                {**payload, "optimizer": {**payload["optimizer"], "name": "Muon"}},
                "optimizer.name must be AdamW",
            ),
            (
                "stale hidden objective",
                {
                    **payload,
                    "loss": {
                        **payload["loss"],
                        "hidden_objective": "hidden_channel_ce_v1",
                    },
                },
                f"loss.hidden_objective must be {HIDDEN_OBJECTIVE!r}",
            ),
        )
        for label, invalid, message in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad.json"
                path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_student_config(path)

    def test_every_mapping_rejects_unknown_and_missing_keys(self) -> None:
        payload = json.loads(Path("configs/project01_student_100m.json").read_text())
        expected_keys = {
            "profile": {
                "name",
                "phase1_schedule_tokens",
                "reasoning_tokens",
                "rolling_checkpoint_tokens",
            },
            "architecture": {
                "layers",
                "hidden_size",
                "q_heads",
                "local_kv_heads",
                "full_kv_heads",
                "local_head_dim",
                "full_head_dim",
                "intermediate_size",
                "vocab_size",
                "max_physical_tokens",
                "short_max_sequence_tokens",
                "sliding_window",
            },
            "optimizer": {
                "name",
                "peak_lr",
                "betas",
                "eps",
                "weight_decay",
                "grad_clip_norm",
            },
            "schedule": {"warmup_fraction", "final_lr_fraction"},
            "precision": {
                "parameter_dtype",
                "gradient_dtype",
                "optimizer_moment_dtype",
                "loss_dtype",
            },
            "pipeline": {
                "phase2_input_workers",
                "phase2_writer_workers",
                "phase2_max_inflight_targets",
                "phase3_verification_workers",
                "phase3_reader_workers",
                "phase3_max_prefetched_records",
            },
            "paths": {
                "teacher_gguf",
                "tokenizer_model",
                "structured_corpus",
                "reasoning_corpus",
            },
            "loss": {"hidden_objective"},
        }
        for section, keys in expected_keys.items():
            unknown = {**payload[section], "mystery": 1}
            missing_key = sorted(keys)[0]
            missing = {
                key: value
                for key, value in payload[section].items()
                if key != missing_key
            }
            for mutation, section_payload, message in (
                ("unknown", unknown, "unknown keys"),
                ("missing", missing, "keys must be exactly"),
            ):
                with (
                    self.subTest(section=section, mutation=mutation),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    path = Path(directory) / "bad.json"
                    path.write_text(
                        json.dumps({**payload, section: section_payload}),
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        load_student_config(path)

    def test_pipeline_rejects_noninteger_and_invalid_worker_bounds(self) -> None:
        payload = json.loads(Path("configs/project01_student_100m.json").read_text())
        cases = (
            (
                "noninteger worker",
                {**payload["pipeline"], "phase2_input_workers": 4.0},
                TypeError,
                "positive integer",
            ),
            (
                "writer bound",
                {
                    **payload["pipeline"],
                    "phase2_max_inflight_targets": 3,
                },
                ValueError,
                "writers exceed",
            ),
            (
                "reader bound",
                {
                    **payload["pipeline"],
                    "phase3_max_prefetched_records": 3,
                },
                ValueError,
                "readers exceed",
            ),
        )
        for label, pipeline, error_type, message in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad.json"
                path.write_text(json.dumps({**payload, "pipeline": pipeline}), encoding="utf-8")
                with self.assertRaisesRegex(error_type, message):
                    load_student_config(path)

    def test_runtime_inputs_use_only_the_four_path_contract_fields(self) -> None:
        payload = json.loads(Path("configs/project01_student_100m.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime_paths = {
                name: root / name
                for name in (
                    "teacher_gguf",
                    "tokenizer_model",
                    "structured_corpus",
                    "reasoning_corpus",
                )
            }
            for path in runtime_paths.values():
                path.write_text("fixture", encoding="utf-8")
            config_path = root / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        **payload,
                        "paths": {
                            name: str(path) for name, path in runtime_paths.items()
                        },
                    }
                ),
                encoding="utf-8",
            )
            config = load_student_config(config_path)
            self.assertEqual(
                validate_runtime_inputs(config),
                {name: str(path.resolve()) for name, path in runtime_paths.items()},
            )

            runtime_paths["tokenizer_model"].unlink()
            with self.assertRaisesRegex(
                FileNotFoundError,
                r"tokenizer_model=.*tokenizer_model",
            ):
                validate_runtime_inputs(config)


if __name__ == "__main__":
    unittest.main()
