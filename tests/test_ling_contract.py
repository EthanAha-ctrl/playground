from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path
from types import MappingProxyType

import pytest

from ling_contract import (
    RunContext,
    TrainingCursor,
    build_provenance,
    load_config,
    validate_runtime,
)


CONFIG_PATH = Path("configs/ling_router_distillation.json")


def _payload() -> dict[str, object]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _write_payload(tmp_path: Path, payload: dict[str, object]) -> Path:
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")
    return changed


def test_loader_returns_the_exact_canonical_contract() -> None:
    cfg = load_config(CONFIG_PATH)

    assert cfg.teacher.path == Path(
        "/mnt/s8t/lm_studio/models/Ling-3.0-tiny-fp8"
    )
    assert cfg.teacher.revision == "94219734724fb6be94c2d5574333b499cf8cb632"
    assert tuple(cfg.teacher.tap_layers) == tuple(range(2, 25, 2))
    assert cfg.teacher.final_sentinel == 25
    assert (cfg.teacher.hidden_size, cfg.teacher.vocab_size) == (1536, 157184)
    assert cfg.student.layers == 12
    assert tuple(cfg.student.attention_sources) == (
        2,
        3,
        6,
        8,
        10,
        11,
        14,
        16,
        18,
        19,
        22,
        24,
    )
    assert tuple(cfg.student.ffn_sources) == tuple(range(2, 25, 2))
    assert tuple(cfg.student.attention_pattern) == (
        "KDA",
        "KDA",
        "KDA",
        "MLA",
    ) * 3
    assert cfg.student.max_context == 131_072
    assert cfg.tokenizer.eog_token_id == 156_895
    assert cfg.tokenizer.enable_thinking is False
    assert cfg.optimizer.peak_lr == 3e-4
    assert tuple(cfg.optimizer.betas) == (0.9, 0.95)
    assert cfg.optimizer.eps == 1e-8
    assert cfg.optimizer.weight_decay == 0.01
    assert cfg.optimizer.grad_clip == 1.0
    assert cfg.optimizer.moment_dtype == "bfloat16"
    assert cfg.schedule.epochs == 2
    assert cfg.schedule.short_tokens == 8_192
    assert cfg.schedule.valid_tokens_per_step == 131_072
    assert cfg.schedule.census_sample_rows == 4_096
    assert cfg.schedule.warmup_fraction == 0.02
    assert cfg.schedule.final_lr_fraction == 0.1
    assert cfg.schedule.checkpoint_interval_tokens == 10_000_000
    assert cfg.schedule.phase2_ratio_denominator == 6
    assert cfg.paths.output_root == Path(
        "/mnt/s8t/scratch-up-llm/playground/runs/ling-router-distill"
    )
    assert cfg.runtime.torch == "2.13.0+cu130"
    assert cfg.runtime.transformers == "5.15.0"
    assert cfg.runtime.triton == "3.7.1"
    assert cfg.runtime.fla_core == "0.5.2"
    assert (
        cfg.runtime.fla_core_sha256
        == "5e830c85bad3d0d34677f98ac7074d08687a3756f0f0499d95ceb96eb6920761"
    )
    assert cfg.runtime.xformers == "0.0.35"
    assert cfg.runtime.xformers_commit == "03b91d7"
    assert cfg.runtime.vllm_commit == "ba1cdcfcf05f581d1f58cc911644fed62317c8c6"
    assert cfg.runtime.flashinfer == "0.6.16.post4"
    assert cfg.runtime.safetensors == "0.8.0"
    assert cfg.runtime.pyarrow == "24.0.0"
    assert cfg.runtime.tensorboard == "2.20.0"
    assert cfg.runtime.pytest == "8.4.2"
    assert cfg.policy.allow_fallback is False


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda payload: payload.update({"unknown": True}), "unknown.*root"),
        (
            lambda payload: payload["teacher"].update({"revision": "wrong"}),
            "teacher revision",
        ),
        (
            lambda payload: payload["schedule"].update(
                {"phase2_ratio_denominator": 5}
            ),
            "phase 2 ratio",
        ),
        (
            lambda payload: payload["policy"].update({"allow_fallback": True}),
            "fallback",
        ),
        (
            lambda payload: payload["runtime"]["vllm_patch_preimages"].update(
                {"vllm/model_executor/models/bailing_moe_v3.py": "0" * 64}
            ),
            "patch preimage",
        ),
    ],
)
def test_loader_rejects_contract_drift(
    tmp_path: Path,
    mutation: object,
    message: str,
) -> None:
    payload = _payload()
    mutation(payload)  # type: ignore[operator]

    with pytest.raises(RuntimeError, match=message):
        load_config(_write_payload(tmp_path, payload))


def test_loader_rejects_wrong_depth_mapping(tmp_path: Path) -> None:
    payload = _payload()
    payload["student"]["attention_sources"][0] = 1

    with pytest.raises(RuntimeError, match="attention source mapping"):
        load_config(_write_payload(tmp_path, payload))


def test_public_run_state_is_immutable_and_has_exact_cursor_fields() -> None:
    cfg = load_config(CONFIG_PATH)
    provenance = build_provenance(cfg)
    cursor = TrainingCursor(
        phase="phase1",
        epoch_index=0,
        physical_row=0,
        target_shard_index=0,
        global_eligible_tokens=0,
        phase_eligible_tokens=0,
        optimizer_steps=0,
    )
    context = RunContext(
        config=cfg,
        run_dir=cfg.paths.output_root,
        provenance=provenance,
    )

    assert tuple(field.name for field in fields(TrainingCursor)) == (
        "phase",
        "epoch_index",
        "physical_row",
        "target_shard_index",
        "global_eligible_tokens",
        "phase_eligible_tokens",
        "optimizer_steps",
    )
    assert isinstance(provenance.payload, MappingProxyType)
    assert context.run_dir == cfg.paths.output_root
    with pytest.raises(FrozenInstanceError):
        cursor.optimizer_steps = 1  # type: ignore[misc]
    with pytest.raises(TypeError):
        provenance.payload["unexpected"] = True  # type: ignore[index]


def test_build_provenance_is_deterministic_and_binds_the_runtime_contract() -> None:
    cfg = load_config(CONFIG_PATH)

    first = build_provenance(cfg)
    second = build_provenance(cfg)

    assert first == second
    assert len(first.digest) == 64
    assert first.payload["teacher_model_revision"] == cfg.teacher.revision
    assert first.payload["tokenizer_revision"] == cfg.tokenizer.revision
    assert first.payload["vllm_commit"] == cfg.runtime.vllm_commit
    assert first.payload["config_sha256"] != first.digest


def test_runtime_accepts_exact_versions_without_requiring_a_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    cfg = load_config(CONFIG_PATH)
    versions = {
        "transformers": "5.15.0",
        "triton": "3.7.1",
        "fla-core": "0.5.2",
        "xformers": "0.0.35",
        "safetensors": "0.8.0",
        "pyarrow": "24.0.0",
        "tensorboard": "2.20.0",
        "pytest": "8.4.2",
        "flashinfer-python": "0.6.16.post4",
    }
    monkeypatch.setattr(
        "ling_contract.metadata.version",
        lambda name: versions[name],
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    report = validate_runtime(cfg, require_cuda=False)

    assert report.python_version == "3.10.16"
    assert report.torch_version == "2.13.0+cu130"
    assert report.torch_cuda_version == "13.0"
    assert report.cuda_available is False
    assert dict(report.package_versions) == versions


def test_runtime_drift_is_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    cfg = load_config(CONFIG_PATH)
    monkeypatch.setattr(torch, "__version__", "wrong")

    with pytest.raises(RuntimeError, match="torch version"):
        validate_runtime(cfg, require_cuda=False)


def test_runtime_requires_cuda_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    cfg = load_config(CONFIG_PATH)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA"):
        validate_runtime(cfg, require_cuda=True)
