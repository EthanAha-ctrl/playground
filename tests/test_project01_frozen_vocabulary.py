#!/usr/bin/env python3

from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path
from typing import get_type_hints

import torch
from safetensors.torch import save_file

import project01_frozen_vocabulary as frozen_vocabulary_module
from project01_student_config import StudentArchitecture


INDEX_NAME = "model.safetensors.index.json"
EMBEDDING_KEY = "model.word_embeddings.weight"
LM_HEAD_KEY = "lm_head.weight"
FINAL_NORM_KEY = "model.norm.weight"
OFFICIAL_KEYS = (EMBEDDING_KEY, LM_HEAD_KEY, FINAL_NORM_KEY)


def tiny_architecture() -> StudentArchitecture:
    try:
        return StudentArchitecture(
            layers=12,
            hidden_size=8,
            intermediate_size=16,
            vocab_size=32,
            max_context_tokens=16,
            attention_pattern=("KDA", "KDA", "KDA", "MLA"),
            attention_groups=3,
            layer_group_size=4,
            short_conv_kernel_size=4,
            head_dim=4,
            num_attention_heads=2,
            no_kda_lora=True,
            kda_safe_gate=True,
            kda_lower_bound=-5,
            q_lora_rank=4,
            kv_lora_rank=4,
            qk_nope_head_dim=2,
            qk_rope_head_dim=2,
            qk_head_dim=4,
            v_head_dim=4,
            gated_attention_proj_granularity_type="head_wise",
        )
    except TypeError as error:
        raise AssertionError(
            f"real Ling KDA/MLA StudentArchitecture fields are missing: {error}"
        ) from error


def checkpoint_tensors(architecture: StudentArchitecture) -> dict[str, torch.Tensor]:
    shape = (architecture.vocab_size, architecture.hidden_size)
    return {
        EMBEDDING_KEY: torch.full(shape, 1.0, dtype=torch.bfloat16),
        LM_HEAD_KEY: torch.full(shape, 2.0, dtype=torch.bfloat16),
        FINAL_NORM_KEY: torch.linspace(
            0.5,
            1.5,
            architecture.hidden_size,
            dtype=torch.bfloat16,
        ),
    }


class FrozenVocabularyTests(unittest.TestCase):
    def frozen_vocabulary_weights_type(self) -> type:
        weights_type = getattr(frozen_vocabulary_module, "FrozenVocabularyWeights", None)
        if weights_type is None:
            self.fail("Ling FrozenVocabularyWeights public type is missing")
        return weights_type

    def frozen_vocabulary_loader(self):
        loader = getattr(
            frozen_vocabulary_module,
            "load_frozen_teacher_vocabulary",
            None,
        )
        if loader is None:
            self.fail("Ling indexed-safetensors frozen-vocabulary loader is missing")
        return loader

    def load_weights(self, checkpoint_directory: Path, architecture: StudentArchitecture):
        loader = self.frozen_vocabulary_loader()
        weights_type = self.frozen_vocabulary_weights_type()
        try:
            weights = loader(checkpoint_directory, architecture, device="cpu")
        except (AttributeError, TypeError) as error:
            self.fail(f"Ling indexed-safetensors loader contract is missing: {error}")
        self.assertIsInstance(weights, weights_type)
        return weights

    def write_checkpoint(
        self,
        directory: str,
        tensors: dict[str, torch.Tensor],
        *,
        weight_map: dict[str, str] | None = None,
    ) -> Path:
        root = Path(directory)
        shard_one = "model-00001-of-00002.safetensors"
        shard_two = "model-00002-of-00002.safetensors"
        save_file({EMBEDDING_KEY: tensors[EMBEDDING_KEY]}, root / shard_one)
        second_shard = {
            key: tensor for key, tensor in tensors.items() if key != EMBEDDING_KEY
        }
        if second_shard:
            save_file(second_shard, root / shard_two)
        if weight_map is None:
            weight_map = {
                EMBEDDING_KEY: shard_one,
                LM_HEAD_KEY: shard_two,
                FINAL_NORM_KEY: shard_two,
            }
        payload = {
            "metadata": {
                "total_size": sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
            },
            "weight_map": weight_map,
        }
        (root / INDEX_NAME).write_text(json.dumps(payload), encoding="utf-8")
        return root

    def test_public_weights_type_has_exact_frozen_vocabulary_fields(self) -> None:
        weights_type = self.frozen_vocabulary_weights_type()
        self.assertEqual(
            get_type_hints(weights_type),
            {
                "input_embedding": torch.Tensor,
                "lm_head": torch.Tensor,
                "final_norm": torch.Tensor,
            },
        )

    def test_loader_has_fixed_keyword_only_device_signature_and_return_type(self) -> None:
        loader = self.frozen_vocabulary_loader()
        weights_type = self.frozen_vocabulary_weights_type()
        signature = inspect.signature(loader)
        self.assertEqual(
            tuple(signature.parameters),
            ("checkpoint_path", "architecture", "device"),
        )
        self.assertEqual(
            signature.parameters["checkpoint_path"].kind,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        self.assertEqual(
            signature.parameters["architecture"].kind,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        self.assertEqual(
            signature.parameters["device"].kind,
            inspect.Parameter.KEYWORD_ONLY,
        )
        self.assertTrue(
            all(
                parameter.default is inspect.Parameter.empty
                for parameter in signature.parameters.values()
            )
        )
        self.assertEqual(
            get_type_hints(loader),
            {
                "checkpoint_path": Path,
                "architecture": StudentArchitecture,
                "device": torch.device | str,
                "return": weights_type,
            },
        )

    def test_loader_reads_distinct_indexed_shards_as_independent_frozen_bf16(self) -> None:
        architecture = tiny_architecture()
        tensors = checkpoint_tensors(architecture)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = self.write_checkpoint(directory, tensors)
            index = json.loads((checkpoint / INDEX_NAME).read_text(encoding="utf-8"))
            self.assertEqual(set(index), {"metadata", "weight_map"})
            self.assertNotIn("digest", index)
            self.assertNotEqual(
                index["weight_map"][EMBEDDING_KEY],
                index["weight_map"][LM_HEAD_KEY],
            )
            weights = self.load_weights(checkpoint, architecture)

        self.assertEqual(weights.input_embedding.shape, (32, 8))
        self.assertEqual(weights.lm_head.shape, (32, 8))
        self.assertEqual(weights.input_embedding.dtype, torch.bfloat16)
        self.assertEqual(weights.lm_head.dtype, torch.bfloat16)
        self.assertFalse(weights.input_embedding.requires_grad)
        self.assertFalse(weights.lm_head.requires_grad)
        self.assertNotEqual(
            weights.input_embedding.untyped_storage().data_ptr(),
            weights.lm_head.untyped_storage().data_ptr(),
        )
        torch.testing.assert_close(weights.input_embedding, tensors[EMBEDDING_KEY])
        torch.testing.assert_close(weights.lm_head, tensors[LM_HEAD_KEY])
        self.assertFalse(torch.equal(weights.input_embedding, weights.lm_head))

    def test_loader_reads_teacher_final_norm_from_indexed_checkpoint(self) -> None:
        architecture = tiny_architecture()
        tensors = checkpoint_tensors(architecture)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = self.write_checkpoint(directory, tensors)
            weights = self.load_weights(checkpoint, architecture)
        self.assertEqual(weights.final_norm.shape, (8,))
        self.assertEqual(weights.final_norm.dtype, torch.bfloat16)
        self.assertFalse(weights.final_norm.requires_grad)
        torch.testing.assert_close(weights.final_norm, tensors[FINAL_NORM_KEY])

    def test_loader_rejects_missing_shard_malformed_index_and_wrong_index_schema(self) -> None:
        architecture = tiny_architecture()
        tensors = checkpoint_tensors(architecture)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "index|safetensors"):
                self.load_weights(Path(directory), architecture)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = self.write_checkpoint(directory, tensors)
            (checkpoint / "model-00002-of-00002.safetensors").unlink()
            with self.assertRaisesRegex((FileNotFoundError, ValueError), "shard|safetensors"):
                self.load_weights(checkpoint, architecture)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            (checkpoint / INDEX_NAME).write_text("{malformed", encoding="utf-8")
            with self.assertRaisesRegex((ValueError, json.JSONDecodeError), "index|JSON|json"):
                self.load_weights(checkpoint, architecture)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            (checkpoint / INDEX_NAME).write_text(
                json.dumps({"metadata": {}, "weight_map": [], "digest": "invented"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex((TypeError, ValueError), "weight_map|schema|digest"):
                self.load_weights(checkpoint, architecture)

    def test_loader_rejects_missing_official_key(self) -> None:
        architecture = tiny_architecture()
        for tensor_name in OFFICIAL_KEYS:
            with self.subTest(tensor_name=tensor_name):
                tensors = checkpoint_tensors(architecture)
                del tensors[tensor_name]
                weight_map = {
                    key: ("model-00001-of-00002.safetensors" if key == EMBEDDING_KEY else "model-00002-of-00002.safetensors")
                    for key in tensors
                }
                with tempfile.TemporaryDirectory() as directory:
                    checkpoint = self.write_checkpoint(
                        directory,
                        tensors if EMBEDDING_KEY in tensors else {**tensors, EMBEDDING_KEY: torch.zeros(32, 8, dtype=torch.bfloat16)},
                        weight_map=weight_map,
                    )
                    with self.assertRaisesRegex(KeyError, tensor_name):
                        self.load_weights(checkpoint, architecture)

    def test_loader_rejects_wrong_shape_dtype_and_nonfinite_data(self) -> None:
        architecture = tiny_architecture()
        invalid_cases = (
            (EMBEDDING_KEY, torch.zeros(31, 8, dtype=torch.bfloat16), ValueError, "shape"),
            (LM_HEAD_KEY, torch.zeros(32, 7, dtype=torch.bfloat16), ValueError, "shape"),
            (FINAL_NORM_KEY, torch.zeros(7, dtype=torch.bfloat16), ValueError, "shape"),
            (EMBEDDING_KEY, torch.zeros(32, 8, dtype=torch.float32), TypeError, "BF16|bfloat16|dtype"),
            (LM_HEAD_KEY, torch.zeros(32, 8, dtype=torch.float32), TypeError, "BF16|bfloat16|dtype"),
        )
        for tensor_name, replacement, error_type, message in invalid_cases:
            with self.subTest(tensor_name=tensor_name, message=message):
                tensors = checkpoint_tensors(architecture)
                tensors[tensor_name] = replacement
                with tempfile.TemporaryDirectory() as directory:
                    checkpoint = self.write_checkpoint(directory, tensors)
                    with self.assertRaisesRegex(error_type, message):
                        self.load_weights(checkpoint, architecture)
        for tensor_name, value in ((EMBEDDING_KEY, float("nan")), (LM_HEAD_KEY, float("inf"))):
            with self.subTest(tensor_name=tensor_name, value=value):
                tensors = checkpoint_tensors(architecture)
                tensors[tensor_name][7, 3] = value
                with tempfile.TemporaryDirectory() as directory:
                    checkpoint = self.write_checkpoint(directory, tensors)
                    with self.assertRaisesRegex(FloatingPointError, "NaN|Inf|non-finite"):
                        self.load_weights(checkpoint, architecture)


if __name__ == "__main__":
    unittest.main()
