from __future__ import annotations

import subprocess
import unittest
from pathlib import Path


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


if __name__ == "__main__":
    unittest.main()
