from __future__ import annotations

import builtins
import inspect
from pathlib import Path
import runpy
import unittest
from unittest import mock
from typing import Callable, cast, get_type_hints

import torch

try:
    import smoke_vllm_fp8_hidden as smoke
except ModuleNotFoundError as error:
    if error.name != "smoke_vllm_fp8_hidden":
        raise
    smoke = None


MODEL_ID = "inclusionAI/Ling-3.0-tiny-fp8"
MODEL_REVISION = "94219734724fb6be94c2d5574333b499cf8cb632"
ROUTER_LAYER_IDS = tuple(range(2, 25, 2))
FINAL_LAYER_ID = 24
HIDDEN_SIZE = 1_536
TARGET_COUNT = 13


class SmokeModuleImportGuardTests(unittest.TestCase):
    def test_internal_missing_dependency_is_not_silenced(self) -> None:
        original_import = builtins.__import__

        def import_with_missing_dependency(
            name: str,
            *args: object,
            **kwargs: object,
        ):
            if name == "smoke_vllm_fp8_hidden":
                raise ModuleNotFoundError(
                    "No module named 'smoke_internal_dependency'",
                    name="smoke_internal_dependency",
                )
            return original_import(name, *args, **kwargs)

        with mock.patch(
            "builtins.__import__",
            side_effect=import_with_missing_dependency,
        ):
            with self.assertRaises(ModuleNotFoundError) as raised:
                runpy.run_path(
                    str(Path(__file__)),
                    run_name="_smoke_import_guard_probe",
                )
        self.assertEqual(raised.exception.name, "smoke_internal_dependency")


def require_helper(name: str) -> Callable[..., object]:
    if smoke is None:
        raise AssertionError("smoke module smoke_vllm_fp8_hidden is missing")
    helper = getattr(smoke, name, None)
    if helper is None:
        raise AssertionError(f"future smoke helper {name} is missing")
    if not callable(helper):
        raise AssertionError(f"smoke attribute {name} is not callable")
    return cast(Callable[..., object], helper)


def assert_runtime_error(
    case: unittest.TestCase,
    function: Callable[..., object],
    message: str,
    /,
    *args: object,
    **kwargs: object,
) -> None:
    try:
        function(*args, **kwargs)
    except RuntimeError as error:
        case.assertRegex(str(error), message)
    except Exception as error:
        case.fail(
            f"expected RuntimeError matching {message!r}, got "
            f"{type(error).__name__}: {error}"
        )
    else:
        case.fail(f"RuntimeError matching {message!r} was not raised")


def valid_fp8_config() -> dict[str, object]:
    return {
        "_name_or_path": MODEL_ID,
        "_commit_hash": MODEL_REVISION,
        "model_type": "bailing_hybrid",
        "architectures": ["BailingMoeV3ForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_bailing_moe_v3.BailingMoeV3Config",
            "AutoModelForCausalLM": (
                "modeling_bailing_moe_v3.BailingMoeV3ForCausalLM"
            ),
        },
        "hidden_size": HIDDEN_SIZE,
        "num_hidden_layers": 24,
        "vocab_size": 157_184,
        "tie_word_embeddings": False,
        "layer_types": ["KDA", "KDA", "KDA", "MLA"] * 6,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "num_shared_experts": 1,
        "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "scale_fmt": "ue8m0",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        },
    }


class LingFp8MetadataValidationTests(unittest.TestCase):
    def test_engine_kwargs_pin_official_ling_fp8_with_bf16_compute(self) -> None:
        build_engine_kwargs = require_helper("build_engine_kwargs")
        self.assertEqual(
            tuple(inspect.signature(build_engine_kwargs).parameters),
            ("model", "revision"),
            "engine signature must be build_engine_kwargs(model: str, revision: str)",
        )
        self.assertEqual(
            get_type_hints(build_engine_kwargs),
            {"model": str, "revision": str, "return": dict[str, object]},
        )

        kwargs = cast(
            dict[str, object],
            build_engine_kwargs(MODEL_ID, MODEL_REVISION),
        )

        self.assertEqual(kwargs["model"], MODEL_ID)
        self.assertEqual(kwargs["revision"], MODEL_REVISION)
        self.assertEqual(kwargs["dtype"], "bfloat16")
        self.assertEqual(kwargs["quantization"], "fp8")
        self.assertIs(kwargs["trust_remote_code"], True)
        self.assertEqual(kwargs["cpu_offload_gb"], 0)

    def test_engine_builder_rejects_non_fp8_models_and_wrong_revision(self) -> None:
        build_engine_kwargs = require_helper("build_engine_kwargs")
        invalid_cases = (
            ("inclusionAI/Ling-3.0-tiny", MODEL_REVISION, "BF16"),
            ("inclusionAI/Ling-3.0-tiny-int4", MODEL_REVISION, "INT4"),
            ("/models/Ling-3.0-tiny.gguf", MODEL_REVISION, "GGUF"),
            (MODEL_ID, "0" * 40, "revision"),
        )
        for model, revision, message in invalid_cases:
            with self.subTest(message=message):
                assert_runtime_error(
                    self,
                    build_engine_kwargs,
                    message,
                    model,
                    revision,
                )

    def test_accepts_official_bailing_moe_v3_fp8_metadata(self) -> None:
        validate_fp8_config = require_helper("validate_fp8_config")
        try:
            validate_fp8_config(valid_fp8_config())
        except Exception as error:
            self.fail(
                "official BailingMoeV3 FP8 metadata was rejected: "
                f"{type(error).__name__}: {error}"
            )

    def test_rejects_non_fp8_quantization_and_wrong_model_metadata(self) -> None:
        validate_fp8_config = require_helper("validate_fp8_config")
        invalid_cases: list[tuple[dict[str, object], str]] = []

        bf16 = valid_fp8_config()
        bf16["quantization_config"] = None
        invalid_cases.append((bf16, "BF16"))

        int4 = valid_fp8_config()
        cast(dict[str, object], int4["quantization_config"])["quant_method"] = "int4"
        invalid_cases.append((int4, "INT4"))

        gguf = valid_fp8_config()
        cast(dict[str, object], gguf["quantization_config"])["quant_method"] = "gguf"
        invalid_cases.append((gguf, "GGUF"))

        wrong_config_class = valid_fp8_config()
        cast(dict[str, object], wrong_config_class["auto_map"])["AutoConfig"] = (
            "configuration_auto.AutoConfig"
        )
        invalid_cases.append((wrong_config_class, "BailingMoeV3Config"))

        wrong_model_class = valid_fp8_config()
        wrong_model_class["architectures"] = ["AutoModelForCausalLM"]
        invalid_cases.append((wrong_model_class, "BailingMoeV3ForCausalLM"))

        wrong_revision = valid_fp8_config()
        wrong_revision["_commit_hash"] = "0" * 40
        invalid_cases.append((wrong_revision, "revision"))

        for config, message in invalid_cases:
            with self.subTest(message=message):
                assert_runtime_error(
                    self,
                    validate_fp8_config,
                    message,
                    config,
                )


class LingHiddenArtifactValidationTests(unittest.TestCase):
    def test_accepts_twelve_router_targets_and_independent_t24_final_target(self) -> None:
        validate_hidden_artifact = require_helper("validate_hidden_artifact")
        hidden_states = torch.ones(
            (TARGET_COUNT, 3, HIDDEN_SIZE),
            dtype=torch.bfloat16,
        )
        hidden_states[-1].mul_(2)

        try:
            validate_hidden_artifact(
                token_ids=torch.tensor([1, 2, 3]),
                hidden_states=hidden_states,
                router_layer_ids=ROUTER_LAYER_IDS,
                final_layer_id=FINAL_LAYER_ID,
                expected_token_ids=[1, 2, 3],
            )
        except Exception as error:
            self.fail(
                "valid Ling capture artifact was rejected: "
                f"{type(error).__name__}: {error}"
            )

    def test_rejects_bad_target_layout_dtype_values_and_capture_selection(self) -> None:
        validate_hidden_artifact = require_helper("validate_hidden_artifact")
        good = torch.ones(
            (TARGET_COUNT, 3, HIDDEN_SIZE),
            dtype=torch.bfloat16,
        )
        good[-1].mul_(2)
        nonfinite = good.clone()
        nonfinite[0, 0, 0] = float("nan")
        duplicate_final = good.clone()
        duplicate_final[-1].copy_(duplicate_final[-2])
        invalid_cases = (
            (
                torch.tensor([1, 2, 4]),
                good,
                ROUTER_LAYER_IDS,
                FINAL_LAYER_ID,
                "token IDs",
            ),
            (
                torch.tensor([1, 2, 3]),
                good[:12],
                ROUTER_LAYER_IDS,
                FINAL_LAYER_ID,
                "shape",
            ),
            (
                torch.tensor([1, 2, 3]),
                good.float(),
                ROUTER_LAYER_IDS,
                FINAL_LAYER_ID,
                "bfloat16",
            ),
            (
                torch.tensor([1, 2, 3]),
                nonfinite,
                ROUTER_LAYER_IDS,
                FINAL_LAYER_ID,
                "non-finite",
            ),
            (
                torch.tensor([1, 2, 3]),
                good,
                tuple(range(1, 24, 2)),
                FINAL_LAYER_ID,
                "router",
            ),
            (
                torch.tensor([1, 2, 3]),
                good,
                ROUTER_LAYER_IDS,
                23,
                "final",
            ),
            (
                torch.tensor([1, 2, 3]),
                duplicate_final,
                ROUTER_LAYER_IDS,
                FINAL_LAYER_ID,
                "independent",
            ),
        )
        for token_ids, hidden_states, router_layers, final_layer, message in invalid_cases:
            with self.subTest(message=message):
                assert_runtime_error(
                    self,
                    validate_hidden_artifact,
                    message,
                    token_ids=token_ids,
                    hidden_states=hidden_states,
                    router_layer_ids=router_layers,
                    final_layer_id=final_layer,
                    expected_token_ids=[1, 2, 3],
                )


if __name__ == "__main__":
    unittest.main()
