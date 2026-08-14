from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TARGET_MODULE_MISSING_EXIT_CODE = 0
RETIRED_MODULE_IMPORTED_EXIT_CODE = 40
TRANSITIVE_DEPENDENCY_MISSING_EXIT_CODE = 41
RETIRED_MODULE_PROBE = """\
import importlib
import sys

target = sys.argv[1]
try:
    importlib.import_module(target)
except ModuleNotFoundError as error:
    if error.name == target:
        raise SystemExit(0)
    print(
        f"retired module {target!r} exists but dependency {error.name!r} is missing",
        file=sys.stderr,
    )
    raise SystemExit(41)
except BaseException as error:
    print(
        f"retired module {target!r} raised {type(error).__name__}: {error}",
        file=sys.stderr,
    )
    raise SystemExit(42)
print(f"retired module {target!r} imported successfully", file=sys.stderr)
raise SystemExit(40)
"""


def _run_retired_module_probe(
    module: str, *, cwd: Path = REPOSITORY_ROOT
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", RETIRED_MODULE_PROBE, module],
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def _assert_path_absent(path: Path) -> None:
    assert not os.path.lexists(path)


def _assert_regular_file(path: Path) -> None:
    assert path.is_file() and not path.is_symlink()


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
    result = _run_retired_module_probe(module)

    assert result.returncode == TARGET_MODULE_MISSING_EXIT_CODE, result.stderr


def test_retired_module_probe_rejects_missing_transitive_dependency(
    tmp_path: Path,
) -> None:
    module = "project01_student_model"
    missing_dependency = (
        "_ling_repository_boundary_definitely_missing_dependency_7d5c8d"
    )
    (tmp_path / f"{module}.py").write_text(
        f"import {missing_dependency}\n",
        encoding="utf-8",
    )

    result = _run_retired_module_probe(module, cwd=tmp_path)

    assert result.returncode == TRANSITIVE_DEPENDENCY_MISSING_EXIT_CODE
    assert missing_dependency in result.stderr


def test_retired_module_probe_rejects_successful_import(tmp_path: Path) -> None:
    module = "project01_student_model"
    (tmp_path / f"{module}.py").write_text("VALUE = 1\n", encoding="utf-8")

    result = _run_retired_module_probe(module, cwd=tmp_path)

    assert result.returncode == RETIRED_MODULE_IMPORTED_EXIT_CODE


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
    _assert_path_absent(retired_prompt_path)


def test_retired_path_absence_check_rejects_broken_symlink(
    tmp_path: Path,
) -> None:
    retired_path = tmp_path / "configs" / "project01_student_phase1.json"
    retired_path.parent.mkdir()
    retired_path.symlink_to(tmp_path / "missing-config.json")

    with pytest.raises(AssertionError):
        _assert_path_absent(retired_path)


def test_ling_eval_prompts_preserve_exact_texts_in_model_neutral_schema() -> None:
    ling_prompt_path = REPOSITORY_ROOT / "prompts" / "ling_router_eval_100.jsonl"
    _assert_regular_file(ling_prompt_path)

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


def test_ling_prompt_file_check_rejects_symlink(tmp_path: Path) -> None:
    regular_file = tmp_path / "actual-prompts.jsonl"
    regular_file.write_text("{}\n", encoding="utf-8")
    linked_prompt = tmp_path / "ling_router_eval_100.jsonl"
    linked_prompt.symlink_to(regular_file)

    with pytest.raises(AssertionError):
        _assert_regular_file(linked_prompt)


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
    _assert_path_absent(REPOSITORY_ROOT / path)
