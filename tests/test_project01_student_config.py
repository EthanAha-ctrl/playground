#!/usr/bin/env python3

from __future__ import annotations

import json
import unittest
from pathlib import Path

from project01_student_config import load_student_config


CANONICAL_CONFIG = Path("configs/project01_student_phase1.json")
LEGACY_CONFIGS = (
    Path("configs/project01_student_100m.json"),
    Path("configs/project01_student_350m.json"),
    Path("configs/project01_student_10b.json"),
)


class StudentConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = json.loads(CANONICAL_CONFIG.read_text(encoding="utf-8"))

    def test_canonical_ling_schema_has_exact_keys_and_integer_counts(self) -> None:
        expected_keys = {
            "teacher": {
                "model",
                "revision",
                "model_class",
                "runtime_repository",
                "runtime_branch",
                "runtime_commit",
                "weight_precision",
            },
            "architecture": {
                "layers",
                "hidden_size",
                "vocab_size",
                "max_context_tokens",
                "attention_pattern",
                "attention_groups",
                "tie_word_embeddings",
            },
            "supervision": {
                "router_teacher_layers",
                "router_student_blocks",
                "final_output_teacher_layer",
                "router_capture",
                "final_output_capture",
            },
            "vocabulary": {
                "input_embedding",
                "lm_head",
                "tables_independent",
                "frozen",
            },
            "loss": {
                "hidden_objective",
                "mse_weight",
                "cosine_weight",
                "alignment_count",
                "dtype",
            },
            "optimizer": {
                "name",
                "peak_lr",
                "betas",
                "eps",
                "weight_decay",
                "grad_clip_norm",
                "moment_dtype",
            },
            "schedule": {
                "eligible_tokens",
                "rolling_checkpoint_tokens",
                "warmup_fraction",
                "final_lr_fraction",
            },
            "paths": {"structured_corpus"},
        }

        self.assertEqual(set(self.payload), set(expected_keys))
        for section, keys in expected_keys.items():
            with self.subTest(section=section):
                self.assertEqual(set(self.payload[section]), keys)

        integer_fields = (
            self.payload["architecture"]["layers"],
            self.payload["architecture"]["hidden_size"],
            self.payload["architecture"]["vocab_size"],
            self.payload["architecture"]["max_context_tokens"],
            self.payload["architecture"]["attention_groups"],
            self.payload["supervision"]["final_output_teacher_layer"],
            self.payload["loss"]["alignment_count"],
            self.payload["schedule"]["eligible_tokens"],
            self.payload["schedule"]["rolling_checkpoint_tokens"],
            *self.payload["supervision"]["router_teacher_layers"],
            *self.payload["supervision"]["router_student_blocks"],
        )
        self.assertTrue(all(type(value) is int for value in integer_fields))

    def test_canonical_ling_teacher_is_fully_pinned_fp8_only(self) -> None:
        self.assertIn("teacher", self.payload)
        teacher = self.payload["teacher"]

        self.assertEqual(teacher["model"], "inclusionAI/Ling-3.0-tiny-fp8")
        self.assertEqual(
            teacher["revision"], "94219734724fb6be94c2d5574333b499cf8cb632"
        )
        self.assertEqual(teacher["model_class"], "BailingMoeV3ForCausalLM")
        self.assertEqual(
            teacher["runtime_repository"],
            "https://github.com/inclusionAI/vllm-ling-v3.git",
        )
        self.assertEqual(teacher["runtime_branch"], "ling_3_0")
        self.assertEqual(
            teacher["runtime_commit"],
            "92c1041123ddd8b40ae6faf7eafabac71a4c0b34",
        )
        self.assertEqual(teacher["weight_precision"], "fp8")

    def test_canonical_student_is_twelve_block_three_to_one_hybrid(self) -> None:
        architecture = self.payload["architecture"]

        self.assertEqual(architecture["layers"], 12)
        self.assertEqual(architecture["hidden_size"], 1536)
        self.assertEqual(architecture["vocab_size"], 157184)
        self.assertEqual(architecture["max_context_tokens"], 131072)
        self.assertEqual(
            architecture["attention_pattern"], ["KDA", "KDA", "KDA", "MLA"]
        )
        self.assertEqual(architecture["attention_groups"], 3)
        self.assertIs(architecture["tie_word_embeddings"], False)

        vocabulary = self.payload["vocabulary"]
        self.assertEqual(vocabulary["input_embedding"], "teacher_checkpoint")
        self.assertEqual(vocabulary["lm_head"], "teacher_checkpoint")
        self.assertIs(vocabulary["tables_independent"], True)
        self.assertIs(vocabulary["frozen"], True)

    def test_canonical_supervision_is_twelve_router_targets_plus_t24_final(self) -> None:
        self.assertIn("supervision", self.payload)
        supervision = self.payload["supervision"]

        self.assertEqual(
            supervision["router_teacher_layers"],
            [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24],
        )
        self.assertEqual(
            supervision["router_student_blocks"],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        )
        self.assertEqual(supervision["final_output_teacher_layer"], 24)
        self.assertEqual(
            supervision["router_capture"],
            "pre_post_attention_layernorm_residual",
        )
        self.assertEqual(
            supervision["final_output_capture"], "pre_final_normalization"
        )
        self.assertEqual(self.payload["loss"]["alignment_count"], 13)

    def test_canonical_optimizer_and_loss_are_exact(self) -> None:
        self.assertEqual(
            self.payload["loss"],
            {
                "hidden_objective": "router_input_2to1_aux_output_mse_cosine_v1",
                "mse_weight": 0.5,
                "cosine_weight": 0.5,
                "alignment_count": 13,
                "dtype": "float32",
            },
        )
        self.assertEqual(
            self.payload["optimizer"],
            {
                "name": "AdamW",
                "peak_lr": 0.0003,
                "betas": [0.9, 0.95],
                "eps": 1e-8,
                "weight_decay": 0.01,
                "grad_clip_norm": 1.0,
                "moment_dtype": "bfloat16",
            },
        )
        self.assertEqual(
            self.payload["paths"],
            {
                "structured_corpus": (
                    "/mnt/s8t/dataset-corpus/jingyaogong/minimind_dataset/"
                    "sft_t2t.jsonl"
                )
            },
        )

    def test_canonical_phase1_uses_1_87b_schedule_and_10m_checkpoints(self) -> None:
        schedule = self.payload["schedule"]

        self.assertIn("eligible_tokens", schedule)
        self.assertEqual(schedule["eligible_tokens"], 1_870_000_000)
        self.assertEqual(schedule["rolling_checkpoint_tokens"], 10_000_000)
        self.assertEqual(schedule["warmup_fraction"], 0.02)
        self.assertEqual(schedule["final_lr_fraction"], 0.1)
        self.assertEqual(
            int(schedule["eligible_tokens"] * schedule["warmup_fraction"]),
            37_400_000,
        )

    def test_only_canonical_phase1_config_remains(self) -> None:
        self.assertTrue(CANONICAL_CONFIG.is_file())
        for path in LEGACY_CONFIGS:
            with self.subTest(path=path):
                self.assertFalse(path.exists())

    def test_legacy_parser_explicitly_rejects_ling_schema(self) -> None:
        with self.assertRaisesRegex(ValueError, "config contains unknown keys"):
            load_student_config(CANONICAL_CONFIG)


if __name__ == "__main__":
    unittest.main()
