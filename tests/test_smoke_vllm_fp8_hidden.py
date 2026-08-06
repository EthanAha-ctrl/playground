from __future__ import annotations

import unittest

import torch

try:
    from smoke_vllm_fp8_hidden import (
        validate_fp8_config,
        validate_hidden_artifact,
        validate_runtime_schemes,
    )
except ModuleNotFoundError:
    validate_fp8_config = None
    validate_hidden_artifact = None
    validate_runtime_schemes = None

try:
    from smoke_vllm_fp8_hidden import build_engine_kwargs, required_process_environment
except ImportError:
    build_engine_kwargs = None
    required_process_environment = None


def valid_fp8_config() -> dict[str, object]:
    return {
        "hidden_size": 896,
        "num_hidden_layers": 24,
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "quantization_status": "compressed",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "float",
                        "dynamic": False,
                    },
                    "input_activations": {
                        "num_bits": 8,
                        "type": "float",
                        "dynamic": True,
                        "strategy": "token",
                    },
                }
            },
        },
    }


class Fp8MetadataValidationTests(unittest.TestCase):
    def test_engine_kwargs_use_vllm_026_api(self) -> None:
        self.assertIsNotNone(build_engine_kwargs, "engine config builder is missing")
        assert build_engine_kwargs is not None
        kwargs = build_engine_kwargs("/model", "/hidden")
        self.assertNotIn("device", kwargs)
        self.assertNotIn("swap_space", kwargs)
        self.assertEqual(kwargs["dtype"], "bfloat16")
        self.assertEqual(kwargs["cpu_offload_gb"], 0)
        self.assertFalse(kwargs["enable_chunked_prefill"])
        self.assertEqual(
            kwargs["worker_extension_cls"],
            "smoke_vllm_fp8_hidden.Fp8InspectionWorkerExtension",
        )

    def test_flashinfer_jit_sampler_is_explicitly_disabled(self) -> None:
        self.assertIsNotNone(
            required_process_environment, "runtime environment builder is missing"
        )
        assert required_process_environment is not None
        self.assertEqual(
            required_process_environment(), {"VLLM_USE_FLASHINFER_SAMPLER": "0"}
        )

    def test_requires_w8a8_dynamic_fp8(self) -> None:
        self.assertIsNotNone(validate_fp8_config, "smoke module is missing")
        assert validate_fp8_config is not None
        validate_fp8_config(valid_fp8_config())

        weight_only = valid_fp8_config()
        group = weight_only["quantization_config"]["config_groups"]["group_0"]  # type: ignore[index]
        group["input_activations"] = None
        with self.assertRaisesRegex(RuntimeError, "activation"):
            validate_fp8_config(weight_only)

    def test_runtime_scheme_must_be_w8a8(self) -> None:
        self.assertIsNotNone(validate_runtime_schemes, "smoke module is missing")
        assert validate_runtime_schemes is not None
        valid = [
            {
                "module": "model.layers.0.mlp.gate_proj",
                "scheme": "CompressedTensorsW8A8Fp8",
                "kernel": "CutlassScaledMMLinearKernel",
                "weight_dtype": "torch.float8_e4m3fn",
            }
        ]
        validate_runtime_schemes(valid)
        with self.assertRaisesRegex(RuntimeError, "W8A16"):
            validate_runtime_schemes(
                [{**valid[0], "scheme": "CompressedTensorsW8A16Fp8"}]
            )
        with self.assertRaisesRegex(RuntimeError, "FP8 kernel"):
            validate_runtime_schemes([])


class HiddenArtifactValidationTests(unittest.TestCase):
    def test_accepts_aligned_bf16_selected_layers(self) -> None:
        self.assertIsNotNone(validate_hidden_artifact, "smoke module is missing")
        assert validate_hidden_artifact is not None
        validate_hidden_artifact(
            token_ids=torch.tensor([1, 2, 3]),
            hidden_states=torch.ones((3, 3, 896), dtype=torch.bfloat16),
            expected_layer_count=3,
            expected_token_ids=[1, 2, 3],
        )

    def test_rejects_misaligned_fp32_and_nonfinite_outputs(self) -> None:
        self.assertIsNotNone(validate_hidden_artifact, "smoke module is missing")
        assert validate_hidden_artifact is not None
        good = torch.ones((3, 3, 896), dtype=torch.bfloat16)
        cases = (
            (torch.tensor([1, 2, 4]), good, "token IDs"),
            (torch.tensor([1, 2, 3]), good[:, :2], "shape"),
            (torch.tensor([1, 2, 3]), good.float(), "bfloat16"),
            (
                torch.tensor([1, 2, 3]),
                good.clone().index_put_((torch.tensor([0]),), torch.full((1, 3, 896), float("nan"), dtype=torch.bfloat16)),
                "non-finite",
            ),
        )
        for token_ids, hidden_states, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(RuntimeError, message):
                    validate_hidden_artifact(
                        token_ids=token_ids,
                        hidden_states=hidden_states,
                        expected_layer_count=3,
                        expected_token_ids=[1, 2, 3],
                    )


if __name__ == "__main__":
    unittest.main()
