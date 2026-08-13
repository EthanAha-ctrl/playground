#!/usr/bin/env python3

from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path
from typing import get_type_hints

import torch

import project01_frozen_vocabulary as frozen_vocabulary_module
from project01_student_config import StudentArchitecture


def tiny_architecture() -> StudentArchitecture:
    return StudentArchitecture(
        layers=12,
        hidden_size=8,
        q_heads=2,
        local_kv_heads=1,
        full_kv_heads=1,
        local_head_dim=4,
        full_head_dim=8,
        intermediate_size=16,
        vocab_size=32,
        max_physical_tokens=16,
        short_max_sequence_tokens=8,
        sliding_window=4,
    )


def checkpoint_tensors(
    architecture: StudentArchitecture,
) -> dict[str, torch.Tensor]:
    shape = (architecture.vocab_size, architecture.hidden_size)
    return {
        "model.embed_tokens.weight": torch.full(shape, 1.0, dtype=torch.bfloat16),
        "lm_head.weight": torch.full(shape, 2.0, dtype=torch.bfloat16),
        "model.norm.weight": torch.linspace(
            0.5,
            1.5,
            architecture.hidden_size,
            dtype=torch.bfloat16,
        ),
    }


class FrozenVocabularyTests(unittest.TestCase):
    def frozen_vocabulary_weights_type(self) -> type:
        weights_type = getattr(
            frozen_vocabulary_module,
            "FrozenVocabularyWeights",
            None,
        )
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
            self.fail("Ling checkpoint frozen-vocabulary loader is missing")
        return loader

    def load_weights(self, path: Path, architecture: StudentArchitecture):
        loader = self.frozen_vocabulary_loader()
        weights_type = self.frozen_vocabulary_weights_type()
        weights = loader(
            path,
            architecture,
            device="cpu",
        )
        self.assertIsInstance(weights, weights_type)
        return weights

    def write_checkpoint(
        self,
        directory: str,
        tensors: dict[str, torch.Tensor],
    ) -> Path:
        path = Path(directory) / "tiny_teacher.pt"
        torch.save(tensors, path)
        return path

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

    def test_loader_has_fixed_keyword_only_device_signature_and_return_type(
        self,
    ) -> None:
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

    def test_loader_reads_independent_embedding_and_lm_head_as_frozen_bf16(self) -> None:
        architecture = tiny_architecture()
        tensors = checkpoint_tensors(architecture)
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_checkpoint(directory, tensors)
            weights = self.load_weights(path, architecture)

        self.assertEqual(weights.input_embedding.shape, (32, 8))
        self.assertEqual(weights.lm_head.shape, (32, 8))
        self.assertEqual(weights.input_embedding.dtype, torch.bfloat16)
        self.assertEqual(weights.lm_head.dtype, torch.bfloat16)
        self.assertFalse(weights.input_embedding.requires_grad)
        self.assertFalse(weights.lm_head.requires_grad)
        self.assertNotEqual(
            weights.input_embedding.data_ptr(),
            weights.lm_head.data_ptr(),
        )
        self.assertNotEqual(
            weights.input_embedding.untyped_storage().data_ptr(),
            weights.lm_head.untyped_storage().data_ptr(),
        )
        torch.testing.assert_close(
            weights.input_embedding,
            tensors["model.embed_tokens.weight"],
        )
        torch.testing.assert_close(weights.lm_head, tensors["lm_head.weight"])
        self.assertFalse(torch.equal(weights.input_embedding, weights.lm_head))

    def test_loader_reads_teacher_final_norm_from_same_checkpoint(self) -> None:
        architecture = tiny_architecture()
        tensors = checkpoint_tensors(architecture)
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_checkpoint(directory, tensors)
            weights = self.load_weights(path, architecture)

        self.assertEqual(weights.final_norm.shape, (8,))
        self.assertEqual(weights.final_norm.dtype, torch.bfloat16)
        self.assertFalse(weights.final_norm.requires_grad)
        torch.testing.assert_close(weights.final_norm, tensors["model.norm.weight"])

    def test_loader_rejects_wrong_embedding_shape(self) -> None:
        architecture = tiny_architecture()
        tensors = checkpoint_tensors(architecture)
        tensors["model.embed_tokens.weight"] = torch.zeros(
            31, 8, dtype=torch.bfloat16
        )
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_checkpoint(directory, tensors)
            with self.assertRaisesRegex(ValueError, "embed.*shape|shape.*embed"):
                self.load_weights(path, architecture)

    def test_loader_rejects_wrong_lm_head_shape(self) -> None:
        architecture = tiny_architecture()
        tensors = checkpoint_tensors(architecture)
        tensors["lm_head.weight"] = torch.zeros(32, 7, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_checkpoint(directory, tensors)
            with self.assertRaisesRegex(ValueError, "lm_head.*shape|shape.*lm_head"):
                self.load_weights(path, architecture)

    def test_loader_rejects_missing_vocabulary_table(self) -> None:
        architecture = tiny_architecture()
        for tensor_name in ("model.embed_tokens.weight", "lm_head.weight"):
            with self.subTest(tensor_name=tensor_name):
                tensors = checkpoint_tensors(architecture)
                del tensors[tensor_name]
                with tempfile.TemporaryDirectory() as directory:
                    path = self.write_checkpoint(directory, tensors)
                    with self.assertRaisesRegex(KeyError, tensor_name):
                        self.load_weights(path, architecture)

    def test_loader_rejects_nonfinite_vocabulary_values(self) -> None:
        architecture = tiny_architecture()
        for tensor_name, value in (
            ("model.embed_tokens.weight", float("nan")),
            ("lm_head.weight", float("inf")),
        ):
            with self.subTest(tensor_name=tensor_name):
                tensors = checkpoint_tensors(architecture)
                tensors[tensor_name][7, 3] = value
                with tempfile.TemporaryDirectory() as directory:
                    path = self.write_checkpoint(directory, tensors)
                    with self.assertRaisesRegex(FloatingPointError, "NaN|Inf|non-finite"):
                        self.load_weights(path, architecture)

    def test_loader_rejects_unexpected_vocabulary_dtype(self) -> None:
        architecture = tiny_architecture()
        for tensor_name in ("model.embed_tokens.weight", "lm_head.weight"):
            with self.subTest(tensor_name=tensor_name):
                tensors = checkpoint_tensors(architecture)
                tensors[tensor_name] = tensors[tensor_name].float()
                with tempfile.TemporaryDirectory() as directory:
                    path = self.write_checkpoint(directory, tensors)
                    with self.assertRaisesRegex(TypeError, "BF16|bfloat16|dtype"):
                        self.load_weights(path, architecture)


if __name__ == "__main__":
    unittest.main()
