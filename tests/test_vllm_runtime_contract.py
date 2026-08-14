from __future__ import annotations

import inspect
import unittest
from pathlib import Path
from typing import Callable, Mapping, cast, get_type_hints

try:
    import install_vllm_binary as installer
except ModuleNotFoundError:
    installer = None


MODEL_ID = "inclusionAI/Ling-3.0-tiny-fp8"
MODEL_REVISION = "94219734724fb6be94c2d5574333b499cf8cb632"
MODEL_CLASS = "BailingMoeV3ForCausalLM"
RUNTIME_REPOSITORY = "https://github.com/inclusionAI/vllm-ling-v3.git"
RUNTIME_COMMIT = "92c1041123ddd8b40ae6faf7eafabac71a4c0b34"
RUNTIME_REQUIREMENT = f"git+{RUNTIME_REPOSITORY}@{RUNTIME_COMMIT}"


def require_helper(name: str) -> Callable[..., object]:
    if installer is None:
        raise AssertionError("installer module install_vllm_binary is missing")
    helper = getattr(installer, name, None)
    if helper is None:
        raise AssertionError(f"future installer helper {name} is missing")
    if not callable(helper):
        raise AssertionError(f"installer attribute {name} is not callable")
    return cast(Callable[..., object], helper)


def valid_runtime_payload() -> dict[str, object]:
    return {
        "vllm_file": "/repo/.venv/lib/python3.12/site-packages/vllm/__init__.py",
        "vllm_direct_url": {
            "url": RUNTIME_REPOSITORY,
            "vcs_info": {
                "vcs": "git",
                "requested_revision": RUNTIME_COMMIT,
                "commit_id": RUNTIME_COMMIT,
            },
        },
        "cuda_available": True,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_class": MODEL_CLASS,
        "model_class_registered": True,
        "quantization": "fp8",
        "official_fp8_path_enabled": True,
        "silent_fallback": False,
    }


class VllmForkInstallerContractTests(unittest.TestCase):
    def test_install_command_pins_the_inclusionai_fork(self) -> None:
        build_install_command = require_helper("build_install_command")
        self.assertEqual(
            tuple(inspect.signature(build_install_command).parameters),
            ("python",),
            "installer signature must be build_install_command(python: Path)",
        )
        self.assertEqual(
            get_type_hints(build_install_command),
            {"python": Path, "return": list[str]},
        )

        command = build_install_command(Path(".venv/bin/python"))

        self.assertEqual(
            command,
            [
                "uv",
                "pip",
                "install",
                "--python",
                ".venv/bin/python",
                RUNTIME_REQUIREMENT,
                "--torch-backend=auto",
            ],
        )
        self.assertNotIn("vllm==", " ".join(cast(list[str], command)))


class VllmRuntimeValidationContractTests(unittest.TestCase):
    def test_runtime_validation_accepts_only_pinned_cuda_ling_fp8(self) -> None:
        validate_runtime = require_helper("validate_runtime")
        self.assertEqual(
            tuple(inspect.signature(validate_runtime).parameters),
            ("payload",),
            "validator signature must be validate_runtime(payload: Mapping[str, object])",
        )
        self.assertEqual(
            get_type_hints(validate_runtime),
            {"payload": Mapping[str, object], "return": type(None)},
        )

        validate_runtime(cast(Mapping[str, object], valid_runtime_payload()))

    def test_runtime_validation_rejects_every_fallback_path(self) -> None:
        validate_runtime = require_helper("validate_runtime")
        valid = valid_runtime_payload()
        invalid_cases = (
            (
                {
                    **valid,
                    "vllm_direct_url": {
                        "url": "https://github.com/vllm-project/vllm.git",
                        "vcs_info": {
                            "vcs": "git",
                            "requested_revision": RUNTIME_COMMIT,
                            "commit_id": RUNTIME_COMMIT,
                        },
                    },
                },
                "InclusionAI",
            ),
            (
                {
                    **valid,
                    "vllm_direct_url": None,
                    "vllm_file": "/usr/lib/python3.12/site-packages/vllm/__init__.py",
                },
                "InclusionAI",
            ),
            (
                {
                    **valid,
                    "vllm_direct_url": {
                        "url": RUNTIME_REPOSITORY,
                        "vcs_info": {
                            "vcs": "git",
                            "requested_revision": "0" * 40,
                            "commit_id": "0" * 40,
                        },
                    },
                },
                "commit",
            ),
            ({**valid, "cuda_available": False}, "CUDA"),
            ({**valid, "quantization": "int4"}, "FP8"),
            ({**valid, "quantization": "gguf"}, "GGUF"),
            ({**valid, "silent_fallback": True}, "fallback"),
        )
        for payload, message in invalid_cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(RuntimeError, message):
                    validate_runtime(cast(Mapping[str, object], payload))

    def test_runtime_validation_requires_registered_ling_model_and_official_fp8_path(self) -> None:
        validate_runtime = require_helper("validate_runtime")
        valid = valid_runtime_payload()
        invalid_cases = (
            ({**valid, "model": "inclusionAI/Ling-3.0-tiny"}, "model"),
            ({**valid, "model_revision": "0" * 40}, "revision"),
            ({**valid, "model_class": "AutoModelForCausalLM"}, "BailingMoeV3"),
            ({**valid, "model_class_registered": False}, "registered"),
            ({**valid, "official_fp8_path_enabled": False}, "FP8"),
        )
        for payload, message in invalid_cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(RuntimeError, message):
                    validate_runtime(cast(Mapping[str, object], payload))


if __name__ == "__main__":
    unittest.main()
