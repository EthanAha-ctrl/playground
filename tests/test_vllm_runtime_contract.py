from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

try:
    from install_vllm_binary import build_install_command, validate_runtime
except ModuleNotFoundError:
    build_install_command = None
    validate_runtime = None


REPO_ROOT = Path(__file__).resolve().parents[1]


class VllmRepositoryContractTests(unittest.TestCase):
    def test_vllm_submodule_and_environment_contract(self) -> None:
        modules = (REPO_ROOT / ".gitmodules").read_text(encoding="utf-8")
        self.assertIn("path = reference/vllm", modules)
        self.assertIn(
            "url = https://github.com/vllm-project/vllm.git",
            modules,
        )
        ignored_paths = (REPO_ROOT / ".gitignore").read_text(
            encoding="utf-8"
        ).splitlines()
        self.assertIn(".venv-vllm/", ignored_paths)

        tag = subprocess.run(
            ["git", "describe", "--tags", "--exact-match"],
            cwd=REPO_ROOT / "reference" / "vllm",
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        self.assertEqual(tag, "v0.26.0")


class VllmBinaryInstallerContractTests(unittest.TestCase):
    def test_install_command_targets_only_vllm_environment(self) -> None:
        self.assertIsNotNone(build_install_command, "installer module is missing")
        assert build_install_command is not None
        command = build_install_command(Path(".venv-vllm/bin/python"))
        self.assertEqual(
            command,
            [
                "uv",
                "pip",
                "install",
                "--python",
                ".venv-vllm/bin/python",
                "vllm==0.26.0",
                "--torch-backend=auto",
            ],
        )

    def test_runtime_validation_accepts_only_cuda_ada_vllm_environment(self) -> None:
        self.assertIsNotNone(validate_runtime, "installer module is missing")
        assert validate_runtime is not None
        valid = {
            "vllm_version": "0.26.0",
            "cuda_available": True,
            "device_name": "NVIDIA RTX 6000 Ada Generation",
            "compute_capability": [8, 9],
            "vllm_file": "/repo/.venv-vllm/lib/python3.10/site-packages/vllm/__init__.py",
            "torch_file": "/repo/.venv-vllm/lib/python3.10/site-packages/torch/__init__.py",
        }
        validate_runtime(valid)

        invalid_cases = (
            ({**valid, "cuda_available": False}, "CUDA"),
            ({**valid, "vllm_version": "0.25.1"}, "vLLM"),
            ({**valid, "device_name": "CPU"}, "RTX 6000 Ada"),
            ({**valid, "compute_capability": [9, 0]}, "compute capability"),
            ({**valid, "vllm_file": "/repo/.venv/lib/vllm/__init__.py"}, ".venv-vllm"),
        )
        for payload, message in invalid_cases:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(RuntimeError, message):
                    validate_runtime(payload)


if __name__ == "__main__":
    unittest.main()
