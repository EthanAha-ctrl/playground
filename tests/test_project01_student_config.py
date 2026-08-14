#!/usr/bin/env python3

from __future__ import annotations

import copy
import json
import tempfile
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
                "model_type",
                "config_class",
                "architecture",
                "runtime_repository",
                "runtime_branch",
                "runtime_commit",
                "weight_precision",
                "compute_dtype",
            },
            "teacher_runtime": {
                "hidden_size", "num_hidden_layers", "vocab_size",
                "max_position_embeddings", "tie_word_embeddings",
                "layer_group_size", "attention_pattern", "num_experts",
                "num_experts_per_tok", "num_shared_experts", "torch_dtype",
                "quantization", "kda", "mla",
            },
            "tokenizer": {
                "eog_token", "eog_token_id", "system_role", "human_role",
                "assistant_role", "enable_thinking", "generation_suffix",
                "assistant_training_prefix",
            },
            "architecture": {
                "layers",
                "hidden_size",
                "vocab_size",
                "max_context_tokens",
                "attention_pattern",
                "attention_groups",
                "layer_group_size",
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
                "checkpoint_format",
                "index_file",
                "input_embedding_key",
                "lm_head_key",
                "final_norm_key",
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
            "checkpoint": {"schema_version", "profile_name", "rolling_filename"},
            "paths": {"structured_corpus"},
        }

        self.assertEqual(
            set(self.payload),
            {"schema_version", "profile_name", *expected_keys},
        )
        self.assertEqual(self.payload["schema_version"], 7)
        self.assertEqual(self.payload["profile_name"], "ling_phase1")
        for section, keys in expected_keys.items():
            with self.subTest(section=section):
                self.assertEqual(set(self.payload[section]), keys)

        integer_fields = (
            self.payload["architecture"]["layers"],
            self.payload["architecture"]["hidden_size"],
            self.payload["architecture"]["vocab_size"],
            self.payload["architecture"]["max_context_tokens"],
            self.payload["architecture"]["attention_groups"],
            self.payload["architecture"]["layer_group_size"],
            self.payload["teacher_runtime"]["num_hidden_layers"],
            self.payload["teacher_runtime"]["max_position_embeddings"],
            self.payload["teacher_runtime"]["num_experts"],
            self.payload["tokenizer"]["eog_token_id"],
            self.payload["checkpoint"]["schema_version"],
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
        self.assertEqual(teacher["model_type"], "bailing_hybrid")
        self.assertEqual(teacher["config_class"], "BailingMoeV3Config")
        self.assertEqual(teacher["architecture"], "BailingMoeV3ForCausalLM")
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
        self.assertEqual(teacher["compute_dtype"], "bfloat16")

    def test_canonical_raw_runtime_kda_mla_and_fp8_fields_are_exact(self) -> None:
        runtime = self.payload["teacher_runtime"]
        self.assertEqual(
            {key: runtime[key] for key in (
                "hidden_size", "num_hidden_layers", "vocab_size",
                "max_position_embeddings", "tie_word_embeddings",
                "layer_group_size", "attention_pattern", "num_experts",
                "num_experts_per_tok", "num_shared_experts", "torch_dtype",
            )},
            {
                "hidden_size": 1536,
                "num_hidden_layers": 24,
                "vocab_size": 157184,
                "max_position_embeddings": 131072,
                "tie_word_embeddings": False,
                "layer_group_size": 4,
                "attention_pattern": ["KDA", "KDA", "KDA", "MLA"],
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "num_shared_experts": 1,
                "torch_dtype": "bfloat16",
            },
        )
        self.assertEqual(runtime["quantization"], {
            "quant_method": "fp8", "fmt": "e4m3", "scale_fmt": "ue8m0",
            "activation_scheme": "dynamic", "weight_block_size": [128, 128],
        })
        self.assertEqual(runtime["kda"], {
            "short_conv_kernel_size": 4, "head_dim": 128,
            "num_attention_heads": 16, "no_kda_lora": True,
            "kda_safe_gate": True, "kda_lower_bound": -5,
            "state": ["q_proj", "k_proj", "v_proj", "q_conv1d", "k_conv1d", "v_conv1d", "A_log", "f_proj", "dt_bias", "b_proj", "g_proj", "o_norm", "o_proj"],
        })
        self.assertEqual(runtime["mla"], {
            "q_lora_rank": 256, "kv_lora_rank": 512,
            "qk_nope_head_dim": 128, "qk_rope_head_dim": 64,
            "qk_head_dim": 192, "v_head_dim": 128,
            "gated_attention_proj_granularity_type": "head_wise",
            "state": ["q_a_proj", "q_a_layernorm", "q_b_proj", "kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj", "g_proj", "dense"],
        })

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
        self.assertEqual(architecture["layer_group_size"], 4)
        self.assertIs(architecture["tie_word_embeddings"], False)

        vocabulary = self.payload["vocabulary"]
        self.assertEqual(vocabulary["checkpoint_format"], "indexed_safetensors")
        self.assertEqual(vocabulary["index_file"], "model.safetensors.index.json")
        self.assertEqual(vocabulary["input_embedding_key"], "model.word_embeddings.weight")
        self.assertEqual(vocabulary["lm_head_key"], "lm_head.weight")
        self.assertEqual(vocabulary["final_norm_key"], "model.norm.weight")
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

    def test_canonical_tokenizer_checkpoint_profile_and_path_are_exact(self) -> None:
        self.assertEqual(self.payload["tokenizer"], {
            "eog_token": "<|role_end|>",
            "eog_token_id": 156895,
            "system_role": "<role>SYSTEM</role>",
            "human_role": "<role>HUMAN</role>",
            "assistant_role": "<role>ASSISTANT</role>",
            "enable_thinking": False,
            "generation_suffix": "<role>ASSISTANT</role>\n<think></think>",
            "assistant_training_prefix": "\n<think></think>",
        })
        self.assertEqual(self.payload["checkpoint"], {
            "schema_version": 7,
            "profile_name": "ling_phase1",
            "rolling_filename": "phase1-rolling.pt",
        })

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

    def test_parser_accepts_only_the_exact_canonical_ling_schema(self) -> None:
        try:
            load_student_config(CANONICAL_CONFIG)
        except (TypeError, ValueError) as error:
            self.fail(f"exact Ling schema v7 parser is not implemented: {error}")

        dictionaries: list[tuple[tuple[str, ...], dict[str, object]]] = []
        leaves: list[tuple[tuple[str, ...], object]] = []

        def walk(value: object, path: tuple[str, ...] = ()) -> None:
            if isinstance(value, dict):
                dictionaries.append((path, value))
                for key, child in value.items():
                    walk(child, (*path, key))
            else:
                leaves.append((path, value))

        def parent_at(payload: dict[str, object], path: tuple[str, ...]) -> dict[str, object]:
            parent = payload
            for key in path:
                parent = parent[key]  # type: ignore[assignment,index]
            return parent

        def rejected(payload: dict[str, object], label: str) -> None:
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "mutated.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(label=label):
                    with self.assertRaisesRegex(ValueError, "schema|field|key|config|unknown|missing"):
                        load_student_config(path)

        walk(self.payload)
        for path, mapping in dictionaries:
            extra = copy.deepcopy(self.payload)
            parent_at(extra, path)["unexpected_field"] = "forbidden"
            rejected(extra, f"extra:{'.'.join(path) or '<root>'}")
            for key in mapping:
                missing = copy.deepcopy(self.payload)
                del parent_at(missing, path)[key]
                rejected(missing, f"missing:{'.'.join((*path, key))}")

        for path, value in leaves:
            wrong = copy.deepcopy(self.payload)
            if type(value) is bool:
                replacement: object = not value
            elif type(value) is int:
                replacement = value + 1
            elif type(value) is float:
                replacement = value + 1.0
            elif isinstance(value, str):
                replacement = value + "-wrong"
            elif isinstance(value, list):
                replacement = [*value, None]
            else:
                raise AssertionError(f"unsupported canonical leaf at {path!r}: {value!r}")
            parent_at(wrong, path[:-1])[path[-1]] = replacement
            rejected(wrong, f"wrong:{'.'.join(path)}")


if __name__ == "__main__":
    unittest.main()
