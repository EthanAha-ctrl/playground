from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "module",
    (
        "project01_student_model",
        "project01_teacher_target_fp8",
        "llama_cpp_gemma4_teacher",
        "gguf_reader",
    ),
)
def test_retired_production_modules_cannot_be_imported(module: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        cwd=REPOSITORY_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode != 0
    assert "ModuleNotFoundError" in result.stderr


@pytest.mark.parametrize("path", ("reference/llama.cpp", "reference/vllm"))
def test_retired_gitlinks_do_not_resolve(path: str) -> None:
    result = subprocess.run(
        ["git", "submodule", "status", path],
        cwd=REPOSITORY_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode != 0


@pytest.mark.parametrize(
    "path", ("reference/minimind", "reference/modded-nanogpt")
)
def test_retained_gitlinks_still_resolve(path: str) -> None:
    result = subprocess.run(
        ["git", "submodule", "status", path],
        cwd=REPOSITORY_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_gitmodules_exposes_exactly_the_retained_submodule_paths() -> None:
    result = subprocess.run(
        [
            "git",
            "config",
            "--file",
            ".gitmodules",
            "--get-regexp",
            r"^submodule\..*\.path$",
        ],
        cwd=REPOSITORY_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    paths = {line.split(maxsplit=1)[1] for line in result.stdout.splitlines()}
    assert paths == {"reference/minimind", "reference/modded-nanogpt"}


def test_retired_gemma_prompt_path_is_absent() -> None:
    retired_prompt_path = (
        REPOSITORY_ROOT / "prompts" / "gemma4_26b_a4b_100.jsonl"
    )
    assert not retired_prompt_path.exists()


def test_ling_eval_prompts_preserve_exact_texts_in_model_neutral_schema() -> None:
    ling_prompt_path = REPOSITORY_ROOT / "prompts" / "ling_router_eval_100.jsonl"
    assert ling_prompt_path.is_file()

    rows = [
        json.loads(line)
        for line in ling_prompt_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 100
    for index, row in enumerate(rows, start=1):
        assert list(row) == ["id", "messages"]
        assert row["id"] == f"eval-{index:03d}"
        assert len(row["messages"]) == 1
        assert list(row["messages"][0]) == ["role", "content"]
        assert row["messages"][0]["role"] == "user"
        assert isinstance(row["messages"][0]["content"], str)

    prompt_texts = [row["messages"][0]["content"] for row in rows]
    prompt_digest = hashlib.sha256(
        json.dumps(
            prompt_texts,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert prompt_digest == (
        "b8a90548fbdb3483135d8b1bd1614bd0084e7503bc19f44df0ffd8ebc209eb32"
    )


@pytest.mark.parametrize(
    "path",
    (
        "configs/project01_student_phase1.json",
        "tools/CMakeLists.txt",
        "tools/project01_gguf_logits.cpp",
        "gate_baselines/llama_cpp_cuda_teacher_speed_baseline.json",
    ),
)
def test_obsolete_project01_artifacts_are_absent(path: str) -> None:
    assert not (REPOSITORY_ROOT / path).exists()
