#!/usr/bin/env python3
"""Run the fixed 128K GPU gate and launch the 50M reasoning materializer."""

from __future__ import annotations

import dataclasses
import hashlib
import html
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from llama_cpp_gemma4_teacher import LlamaCppGemma4Teacher
from materialize_project01_teacher_reasoning_trajectories import (
    DEFAULT_CONFIG as DEFAULT_MATERIALIZER_CONFIG,
    MaterializationConfig,
    RuntimeInputs,
    load_runtime_inputs,
)
from preflight_project01_teacher_reasoning_prompts import (
    DATASET_PATH,
    DATASET_SHA256,
    TOP_K,
    TOP_P,
    TEMPERATURE,
    encode_template_text,
    read_candidate_at_offset,
)
from project01_reasoning_prompt_capacity import render_reasoning_prompt
from project01_reasoning_trajectories import (
    CONTEXT_LENGTH,
    MAX_GATE_GPU_MEMORY_MIB,
    audit_trajectory,
)


SOURCE_REPORT_PATH = Path("reports/project01_teacher_reasoning_trajectory_inspection_32.json")
JSON_REPORT_PATH = Path(
    "reports/project01_teacher_reasoning_trajectory_inspection_2_128k.json"
)
MARKDOWN_REPORT_PATH = Path(
    "reports/project01_teacher_reasoning_trajectory_inspection_2_128k.md"
)
TMUX_SESSION = "project01-reasoning-128k-50m"


@dataclasses.dataclass(frozen=True)
class GateConfig:
    source_report_path: Path = SOURCE_REPORT_PATH
    dataset_path: Path = DATASET_PATH
    dataset_sha256: str = DATASET_SHA256
    json_report_path: Path = JSON_REPORT_PATH
    markdown_report_path: Path = MARKDOWN_REPORT_PATH


DEFAULT_GATE_CONFIG = GateConfig()


def gpu_memory_used_mib() -> int:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
            "--id=0",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(lines) != 1 or not lines[0].isdigit():
        raise RuntimeError(f"unexpected nvidia-smi memory output: {result.stdout!r}")
    return int(lines[0])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            block = source.read(16 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _first_text_divergence(left: str, right: str) -> int | None:
    for index, (left_character, right_character) in enumerate(zip(left, right)):
        if left_character != right_character:
            return index
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def _read_first_progress_event(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        first_line = source.readline()
    if not first_line:
        raise RuntimeError("materializer progress log contains no startup event")
    event = json.loads(first_line)
    if not isinstance(event, dict):
        raise RuntimeError("materializer first progress event must be a JSON object")
    return event


def _read_verified_gate_report(
    path: Path,
    expected_report: dict[str, Any],
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"published 128K gate report is missing: {path}")
    published = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(published, dict):
        raise RuntimeError("published 128K gate report must be a JSON object")
    if published != expected_report:
        raise RuntimeError("published 128K gate report differs from the audited in-memory report")
    return published


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Project01 two-sample 128K launch gate",
        "",
        f"- gate passed: {report['gate_passed']}",
        f"- peak GPU memory: {report['max_gpu_memory_used_mib']} MiB",
        f"- context / n_batch / n_ubatch: {CONTEXT_LENGTH} / 4096 / 512",
        f"- comparison basis: {report['comparison_basis']}",
        "",
    ]
    for index, row in enumerate(report["rows"], start=1):
        lines.extend(
            [
                f"## Sample {index}: physical row {row['physical_row_index_one_based']}",
                "",
                f"- generated Gemma tokens: {row['generated_gemma_tokens']}",
                f"- replay student tokens: {row['replay_student_tokens']}",
                f"- materializable: {row['materializable']}",
                f"- decoded text equal to 64K: {row['decoded_text_equal_to_64k']}",
                f"- first decoded-text divergence: {row['first_decoded_text_divergence']}",
                f"- rejection reasons: {row['rejection_reasons']}",
                "",
                "<pre>" + html.escape(row["generated_text"]) + "</pre>",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def _publish_reports(config: GateConfig, report: dict[str, Any]) -> None:
    destinations = (config.json_report_path, config.markdown_report_path)
    temporaries = tuple(path.with_suffix(path.suffix + ".tmp") for path in destinations)
    for path in (*destinations, *temporaries):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite 128K gate artifact: {path}")
    for path in destinations:
        path.parent.mkdir(parents=True, exist_ok=True)
    json_bytes = (json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    markdown_bytes = _markdown(report).encode("utf-8")
    for temporary, payload in zip(temporaries, (json_bytes, markdown_bytes), strict=True):
        with temporary.open("xb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
    os.replace(temporaries[0], destinations[0])
    os.replace(temporaries[1], destinations[1])


def run_gate(
    *,
    config: GateConfig = DEFAULT_GATE_CONFIG,
    runtime_inputs: RuntimeInputs | None = None,
    teacher_factory: Callable[..., Any] = LlamaCppGemma4Teacher,
    gpu_memory_reader: Callable[[], int] = gpu_memory_used_mib,
) -> dict[str, Any]:
    for path in (config.source_report_path, config.dataset_path):
        if not path.is_file():
            raise FileNotFoundError(f"required 128K gate input is missing: {path}")
    source_report = json.loads(config.source_report_path.read_text(encoding="utf-8"))
    if source_report.get("schema_version") != 1:
        raise RuntimeError("legacy 32-row inspection has an unknown schema version")
    if source_report.get("inputs", {}).get("dataset_sha256") != config.dataset_sha256:
        raise RuntimeError("legacy 32-row inspection dataset hash mismatch")
    source_rows = source_report.get("rows")
    if not isinstance(source_rows, list) or len(source_rows) < 2:
        raise RuntimeError("legacy inspection must contain at least two rows")
    selected_rows = source_rows[:2]
    runtime = load_runtime_inputs() if runtime_inputs is None else runtime_inputs

    memory_observations = [gpu_memory_reader()]
    rows: list[dict[str, Any]] = []
    with teacher_factory(n_ctx=CONTEXT_LENGTH, n_batch=4096, n_ubatch=512) as teacher:
        for attribute, expected in (("n_ctx", CONTEXT_LENGTH), ("n_batch", 4096), ("n_ubatch", 512)):
            if hasattr(teacher, attribute) and int(getattr(teacher, attribute)) != expected:
                raise RuntimeError(
                    f"128K gate teacher {attribute} mismatch: expected {expected}, "
                    f"got {getattr(teacher, attribute)}"
                )
        memory_observations.append(gpu_memory_reader())
        for source_row in selected_rows:
            physical_one_based = int(source_row["physical_row_index_one_based"])
            byte_offset = int(source_row["byte_offset"])
            seed = int(source_row["seed"])
            candidate = read_candidate_at_offset(
                config.dataset_path,
                byte_offset=byte_offset,
                expected_physical_row_index=physical_one_based - 1,
            )
            prompt_text = render_reasoning_prompt(candidate.messages)
            prompt_ids = encode_template_text(runtime.original, prompt_text)
            remaining = CONTEXT_LENGTH - len(prompt_ids)
            if remaining <= 0:
                raise RuntimeError(f"128K gate prompt row {physical_one_based} fills the context")
            generated = teacher.generate_for_tokens(
                prompt_ids,
                max_new_tokens=remaining,
                top_k=TOP_K,
                top_p=TOP_P,
                temperature=TEMPERATURE,
                seed=seed,
            )
            audit = audit_trajectory(
                prompt_text,
                generated.generated_token_ids,
                generated.stopped_on_eog,
                runtime.original,
                runtime.student,
                runtime.new_to_gemma,
                runtime.special_student_ids,
            )
            old_text = source_row.get("generated_text")
            if not isinstance(old_text, str):
                raise RuntimeError("legacy inspection row is missing decoded generated text")
            rows.append(
                {
                    "physical_row_index_one_based": physical_one_based,
                    "byte_offset": byte_offset,
                    "seed": seed,
                    "prompt_text": prompt_text,
                    "prompt_gemma_ids": prompt_ids,
                    "generated_gemma_ids": list(generated.generated_token_ids),
                    "generated_text": audit.generated_text,
                    "student_replay_ids": list(audit.student_ids),
                    "generated_marker_records": list(audit.generated_marker_records),
                    "student_marker_records": list(audit.student_marker_records),
                    "generated_gemma_tokens": len(generated.generated_token_ids),
                    "replay_student_tokens": len(audit.student_ids),
                    "eligible_count": audit.eligible_count,
                    "stopped_on_eog": generated.stopped_on_eog,
                    "materializable": audit.materializable,
                    "rejection_reasons": list(audit.rejection_reasons),
                    "prompt_ms": generated.prompt_ms,
                    "decode_ms": generated.decode_ms,
                    "decoded_text_equal_to_64k": audit.generated_text == old_text,
                    "first_decoded_text_divergence": _first_text_divergence(
                        audit.generated_text, old_text
                    ),
                }
            )
            memory_observations.append(gpu_memory_reader())

    max_memory = max(memory_observations)
    gate_passed = max_memory <= MAX_GATE_GPU_MEMORY_MIB and all(
        row["materializable"] for row in rows
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "gate_passed": gate_passed,
        "context_length": CONTEXT_LENGTH,
        "n_batch": 4096,
        "n_ubatch": 512,
        "max_allowed_gpu_memory_mib": MAX_GATE_GPU_MEMORY_MIB,
        "max_gpu_memory_used_mib": max_memory,
        "memory_observations_mib": memory_observations,
        "comparison_basis": "decoded_text_only_due_legacy_artifact",
        "source_report_path": str(config.source_report_path),
        "source_report_sha256": _sha256_file(config.source_report_path),
        "dataset_path": str(config.dataset_path),
        "dataset_sha256": config.dataset_sha256,
        "runtime_provenance_sha256": runtime.provenance_sha256,
        "rows": rows,
    }
    _publish_reports(config, report)
    if max_memory > MAX_GATE_GPU_MEMORY_MIB:
        raise RuntimeError(
            f"128K gate used {max_memory} MiB, exceeding {MAX_GATE_GPU_MEMORY_MIB} MiB"
        )
    if not all(row["materializable"] for row in rows):
        raise RuntimeError("128K gate produced a non-materializable trajectory")
    return report


def launch_materializer(
    gate_report: dict[str, Any],
    *,
    materializer_config: MaterializationConfig = DEFAULT_MATERIALIZER_CONFIG,
    run_command: Callable[..., Any] = subprocess.run,
    wait_seconds: int = 900,
) -> dict[str, Any]:
    if gate_report.get("gate_passed") is not True:
        raise RuntimeError("refusing to launch materializer because the 128K gate did not pass")
    if int(gate_report.get("max_gpu_memory_used_mib", MAX_GATE_GPU_MEMORY_MIB + 1)) > MAX_GATE_GPU_MEMORY_MIB:
        raise RuntimeError("refusing to launch materializer after an over-memory gate")
    rows = gate_report.get("rows")
    if not isinstance(rows, list) or len(rows) != 2 or not all(
        isinstance(row, dict) and row.get("materializable") is True for row in rows
    ):
        raise RuntimeError("128K gate report does not contain two valid rows")
    for destination in (
        materializer_config.trajectory_dir,
        materializer_config.manifest_path,
        materializer_config.progress_path,
        materializer_config.status_path,
    ):
        if destination.exists() or destination.with_suffix(destination.suffix + ".tmp").exists():
            raise FileExistsError(f"materializer destination already exists: {destination}")

    existing = run_command(
        ["tmux", "has-session", "-t", TMUX_SESSION],
        capture_output=True,
        text=True,
        check=False,
    )
    if existing.returncode == 0:
        raise RuntimeError(f"tmux session already exists: {TMUX_SESSION}")
    if existing.returncode != 1:
        raise RuntimeError(f"tmux session probe failed: {existing.stderr}")

    command = [
        "tmux",
        "new-session",
        "-d",
        "-s",
        TMUX_SESSION,
        ".venv/bin/python",
        "materialize_project01_teacher_reasoning_trajectories.py",
    ]
    launched = run_command(command, capture_output=True, text=True, check=False)
    if launched.returncode != 0:
        raise RuntimeError(f"tmux materializer launch failed: {launched.stderr}")

    deadline = time.monotonic() + max(0, wait_seconds)
    while True:
        session = run_command(
            ["tmux", "has-session", "-t", TMUX_SESSION],
            capture_output=True,
            text=True,
            check=False,
        )
        status_ready = materializer_config.status_path.is_file()
        progress_ready = materializer_config.progress_path.is_file()
        if session.returncode == 0 and status_ready and progress_ready:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "materializer launch did not expose tmux session, status, and progress before timeout"
            )
        time.sleep(1)

    status = json.loads(materializer_config.status_path.read_text(encoding="utf-8"))
    first_progress = _read_first_progress_event(materializer_config.progress_path)
    if status.get("status") != "running":
        raise RuntimeError(f"materializer entered unexpected startup status: {status}")
    if first_progress.get("event") != "start":
        raise RuntimeError(f"materializer first progress event is invalid: {first_progress}")

    pid_result = run_command(
        ["tmux", "display-message", "-p", "-t", TMUX_SESSION, "#{pane_pid}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if pid_result.returncode != 0 or not pid_result.stdout.strip().isdigit():
        raise RuntimeError(f"unable to resolve materializer tmux PID: {pid_result.stderr}")
    return {
        "tmux_session": TMUX_SESSION,
        "pid": int(pid_result.stdout.strip()),
        "status_path": str(materializer_config.status_path),
        "progress_path": str(materializer_config.progress_path),
        "status": status,
        "first_progress": first_progress,
    }


def main() -> None:
    gate_report = run_gate()
    published_gate_report = _read_verified_gate_report(JSON_REPORT_PATH, gate_report)
    launch_report = launch_materializer(published_gate_report)
    print(json.dumps({"gate": gate_report, "launch": launch_report}, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
