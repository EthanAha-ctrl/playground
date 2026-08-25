from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn

import evaluate_ling_student
from evaluate_ling_student import (
    EvalOracle,
    EvalOracleManifest,
    EvalPrompt,
    FrozenTeacherProjector,
    evaluate_prefill,
    load_fixed_prompts,
    materialize_eval_oracle,
    verify_eval_oracle,
)
from ling_contract import Provenance
from ling_loss import TeacherTargets
from ling_student import StudentForward
from ling_teacher import LingTeacher


def _provenance(label: str = "evaluation-test") -> Provenance:
    payload = {"case": label}
    digest = hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    return Provenance(payload=payload, digest=digest)


class _OfficialTokenizer:
    def __init__(self) -> None:
        self.rendered: list[tuple[tuple[tuple[str, str], ...], bool, bool]] = []

    def convert_tokens_to_ids(self, token: str) -> int:
        if token != "<|role_end|>":
            raise AssertionError(f"unexpected token lookup: {token!r}")
        return 156_895

    def convert_ids_to_tokens(self, token_id: int) -> str:
        if token_id != 156_895:
            raise AssertionError(f"unexpected ID lookup: {token_id!r}")
        return "<|role_end|>"

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
        return_dict: bool,
    ):
        if tokenize is not True:
            raise AssertionError("fixed eval must request token IDs")
        if enable_thinking is not False:
            raise AssertionError("fixed eval must disable thinking")
        if return_dict is not False:
            raise AssertionError("fixed eval must request a literal token sequence")
        frozen = tuple((message["role"], message["content"]) for message in messages)
        self.rendered.append((frozen, add_generation_prompt, enable_thinking))
        content = messages[-1]["content"]
        base = {
            "": [50],
            "alpha": [1, 11],
            "beta": [1, 12],
            "a": [1, 13],
            "b": [1, 14],
        }.get(content, [1, 15])
        return [*base, *([900, 901] if add_generation_prompt else [])]


class _DriftingPrefixTokenizer(_OfficialTokenizer):
    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
        return_dict: bool,
    ):
        assert tokenize is True
        assert enable_thinking is False
        assert return_dict is False
        content = messages[-1]["content"]
        base = [50] if content == "" else [1, 2]
        if not add_generation_prompt:
            return base
        return [*base, 900 if content == "" else 901]


def _write_prompt_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_fixed_prompt_loader_uses_official_non_thinking_template_and_order(
    tmp_path: Path,
) -> None:
    path = tmp_path / "prompts.jsonl"
    _write_prompt_rows(
        path,
        [
            {
                "id": "eval-001",
                "messages": [{"role": "user", "content": "alpha"}],
            },
            {
                "id": "eval-002",
                "messages": [{"role": "user", "content": "beta"}],
            },
        ],
    )
    tokenizer = _OfficialTokenizer()

    prompts = load_fixed_prompts(path, tokenizer, expected_count=2)

    assert [prompt.prompt_id for prompt in prompts] == ["eval-001", "eval-002"]
    assert [prompt.token_ids for prompt in prompts] == [
        (1, 11, 900, 901),
        (1, 12, 900, 901),
    ]
    assert [(call[0], call[1]) for call in tokenizer.rendered] == [
        ((("user", "alpha"),), False),
        ((("user", "alpha"),), True),
        ((("user", ""),), False),
        ((("user", ""),), True),
        ((("user", "beta"),), False),
        ((("user", "beta"),), True),
    ]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (
            [
                {"id": "eval-001", "messages": [{"role": "user", "content": "a"}]},
                {"id": "eval-001", "messages": [{"role": "user", "content": "b"}]},
            ],
            "duplicate",
        ),
        (
            [{"id": "eval-001", "messages": [{"role": "user", "content": "a"}], "extra": 1}],
            "schema",
        ),
        (
            [{"id": "eval-001", "messages": [{"role": "tool", "content": "a"}]}],
            "role",
        ),
    ],
)
def test_fixed_prompt_schema_drift_is_fatal(
    tmp_path: Path,
    rows: list[dict[str, object]],
    message: str,
) -> None:
    path = tmp_path / "prompts.jsonl"
    _write_prompt_rows(path, rows)

    with pytest.raises((TypeError, ValueError, RuntimeError), match=message):
        load_fixed_prompts(path, _OfficialTokenizer(), expected_count=len(rows))


def test_fixed_prompt_rejects_noncanonical_assistant_prefix(tmp_path: Path) -> None:
    path = tmp_path / "prompts.jsonl"
    _write_prompt_rows(
        path,
        [
            {
                "id": "eval-001",
                "messages": [{"role": "user", "content": "alpha"}],
            }
        ],
    )

    with pytest.raises(RuntimeError, match="canonical non-thinking assistant prefix"):
        load_fixed_prompts(
            path, _DriftingPrefixTokenizer(), expected_count=1
        )


def _prompt(prompt_id: str, token_ids: tuple[int, ...]) -> EvalPrompt:
    return EvalPrompt(
        prompt_id=prompt_id,
        messages=({"role": "user", "content": prompt_id},),
        token_ids=token_ids,
    )


def _targets(token_ids: tuple[int, ...], *, value: float = 1.0) -> TeacherTargets:
    hidden = torch.tensor(
        [[value, 0.0] for _ in token_ids], dtype=torch.bfloat16
    )
    return TeacherTargets(
        router_inputs=tuple(hidden.clone() for _ in range(12)),
        final_output=hidden.clone(),
        token_ids=torch.tensor(token_ids, dtype=torch.int64),
    )


class _FrozenScriptHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weight = torch.zeros((157_184, 2), dtype=torch.bfloat16)
        weight[:4].copy_(
            torch.tensor(
                [[2.0, 0.0], [0.0, 2.0], [-1.0, 0.0], [0.0, -1.0]],
                dtype=torch.bfloat16,
            )
        )
        self.weight = nn.Parameter(
            weight,
            requires_grad=False,
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return hidden @ self.weight.t()


class _EvalStudent(nn.Module):
    def __init__(self, *, fail: bool = False, context: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=157_184, max_position_embeddings=context
        )
        self.embedding = nn.Embedding(16, 2, dtype=torch.bfloat16)
        self.embedding.weight.requires_grad_(False)
        self.final_norm = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.final_norm.weight.copy_(torch.eye(2, dtype=torch.bfloat16))
        self.final_norm.weight.requires_grad_(False)
        self.lm_head = _FrozenScriptHead()
        self.fail = fail
        self.return_logits_values: list[bool] = []

    def forward(self, input_ids: Tensor, attention, *, return_logits: bool = False):
        if self.training or not torch.is_inference_mode_enabled():
            raise AssertionError(
                "evaluation must use explicit eval mode inside inference_mode"
            )
        self.return_logits_values.append(return_logits)
        if self.fail:
            raise RuntimeError("deliberate student failure")
        if return_logits:
            raise AssertionError("evaluation must call the independent LM head directly")
        token_count = int(input_ids.numel())
        hidden = torch.tensor(
            [[1.0, 0.0] for _ in range(token_count)],
            dtype=torch.bfloat16,
            device=input_ids.device,
        )
        return StudentForward(
            router_inputs=tuple(hidden.clone() for _ in range(12)),
            final_output=hidden.clone(),
            logits=None,
        )


class _LiveTeacher(LingTeacher):
    def __init__(self, targets: tuple[TeacherTargets, ...]) -> None:
        self._targets = targets

    def collect(self, logical_requests):
        assert [tuple(request.token_ids) for request in logical_requests] == [
            tuple(target.token_ids.tolist()) for target in self._targets
        ]
        return self._targets


class _NoCollectTeacher(LingTeacher):
    def __init__(self) -> None:
        pass

    def collect(self, logical_requests):
        del logical_requests
        raise AssertionError("crash recovery must not recollect teacher targets")


def _oracle(tmp_path: Path, prompts: tuple[EvalPrompt, ...]) -> EvalOracle:
    provenance = _provenance()
    projector_student = _EvalStudent()
    manifest = materialize_eval_oracle(
        _LiveTeacher(tuple(_targets(prompt.token_ids) for prompt in prompts)),
        prompts,
        tmp_path / "oracle.safetensors",
        provenance,
        teacher_projector=FrozenTeacherProjector(
            projector_student.final_norm, projector_student.lm_head
        ),
    )
    return verify_eval_oracle(manifest, expected_provenance=provenance)


def _training_flags(module: nn.Module) -> tuple[bool, ...]:
    return tuple(child.training for child in module.modules())


def test_eval_names_are_generic_and_all_thirteen_alignments_are_recorded(
    tmp_path: Path,
) -> None:
    prompts = (_prompt("eval-001", (1, 2)), _prompt("eval-002", (3,)))
    student = _EvalStudent()

    report = evaluate_prefill(student, prompts, _oracle(tmp_path, prompts))

    expected = {
        *(f"eval/hidden_layer_{index}_mse" for index in range(1, 13)),
        *(f"eval/hidden_layer_{index}_cosine_similarity" for index in range(1, 13)),
        "eval/final_output_mse",
        "eval/final_output_cosine_similarity",
        "eval/teacher_entropy",
        "eval/student_entropy",
        "eval/top1_agreement",
        "eval/non_finite_count",
    }
    assert set(report.metrics) == expected
    assert report.prompt_ids == ("eval-001", "eval-002")
    assert report.prompt_count == 2
    assert not any(
        forbidden in name
        for name in report.metrics
        for forbidden in ("teacher_layer", "router", "routing", "top_k", "topk")
    )
    for index in range(1, 13):
        assert report.metrics[f"eval/hidden_layer_{index}_mse"] == 0.0
        assert report.metrics[f"eval/hidden_layer_{index}_cosine_similarity"] == 1.0
    assert report.metrics["eval/final_output_mse"] == 0.0
    assert report.metrics["eval/final_output_cosine_similarity"] == 1.0
    assert report.metrics["eval/teacher_entropy"] == report.metrics["eval/student_entropy"]
    assert report.metrics["eval/top1_agreement"] == 1.0
    assert report.metrics["eval/non_finite_count"] == 0.0
    assert student.return_logits_values == [False, False]


def test_live_teacher_and_verified_oracle_are_metric_identical(tmp_path: Path) -> None:
    prompts = (_prompt("eval-001", (1, 2)), _prompt("eval-002", (3, 4)))
    targets = tuple(_targets(prompt.token_ids) for prompt in prompts)
    student = _EvalStudent()

    live = evaluate_prefill(student, prompts, _LiveTeacher(targets))
    materialized = evaluate_prefill(student, prompts, _oracle(tmp_path, prompts))

    assert live.metrics == materialized.metrics


def test_evaluation_restores_training_state_when_student_fails(tmp_path: Path) -> None:
    prompts = (_prompt("eval-001", (1, 2)),)
    student = _EvalStudent(fail=True)
    student.train()
    student.embedding.eval()
    student.final_norm.eval()
    before = _training_flags(student)

    with pytest.raises(RuntimeError, match="deliberate student failure"):
        evaluate_prefill(student, prompts, _oracle(tmp_path, prompts))

    assert _training_flags(student) == before


def test_oracle_round_trip_is_atomic_verified_and_bitwise_bf16(tmp_path: Path) -> None:
    prompts = (_prompt("eval-001", (1, 2)), _prompt("eval-002", (3,)))
    targets = tuple(
        _targets(prompt.token_ids, value=1.0 + index)
        for index, prompt in enumerate(prompts)
    )
    destination = tmp_path / "eval-oracle.safetensors"
    provenance = _provenance("round-trip")

    manifest = materialize_eval_oracle(
        _LiveTeacher(targets),
        prompts,
        destination,
        provenance,
        teacher_projector=FrozenTeacherProjector(
            _EvalStudent().final_norm, _EvalStudent().lm_head
        ),
    )
    oracle = verify_eval_oracle(manifest, expected_provenance=provenance)

    assert manifest.path == destination.absolute()
    assert manifest.prompt_ids == ("eval-001", "eval-002")
    assert destination.is_file()
    assert not destination.with_name(destination.name + ".tmp").exists()
    assert manifest.sidecar_path.is_file()
    assert not manifest.sidecar_path.with_name(
        manifest.sidecar_path.name + ".tmp"
    ).exists()
    sidecar = json.loads(manifest.sidecar_path.read_bytes())
    assert set(sidecar) == {
        "schema_version",
        "data_digest",
        "provenance",
        "prompt_ids",
        "digest",
    }
    assert sidecar["schema_version"] == 1
    assert sidecar["data_digest"] == manifest.digest
    assert sidecar["provenance"] == {
        "payload": provenance.payload,
        "digest": provenance.digest,
    }
    assert sidecar["prompt_ids"] == ["eval-001", "eval-002"]
    sidecar_body = {key: value for key, value in sidecar.items() if key != "digest"}
    expected_sidecar_digest = hashlib.sha256(
        json.dumps(
            sidecar_body,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    assert sidecar["digest"] == expected_sidecar_digest
    assert manifest.sidecar_digest == expected_sidecar_digest
    assert oracle.manifest == manifest
    assert oracle.prompt_count == 2
    assert len(oracle.prompts) == 2
    assert len(oracle.terminal_logits) == 2
    assert oracle.terminal_logits[0].dtype is torch.bfloat16
    assert oracle.terminal_logits[0].shape == (157_184,)
    torch.testing.assert_close(
        oracle.terminal_logits[0][:4],
        torch.tensor([2.0, 0.0, -1.0, 0.0], dtype=torch.bfloat16),
        rtol=0,
        atol=0,
    )
    assert bool((oracle.terminal_logits[0][4:] == 0).all())
    for expected, actual in zip(targets, oracle.prompts, strict=True):
        assert actual.token_ids is not None
        assert torch.equal(actual.token_ids, expected.token_ids)
        for expected_hidden, actual_hidden in zip(
            expected.router_inputs, actual.router_inputs, strict=True
        ):
            assert actual_hidden.dtype is torch.bfloat16
            assert torch.equal(actual_hidden.view(torch.int16), expected_hidden.view(torch.int16))
        assert torch.equal(
            actual.final_output.view(torch.int16),
            expected.final_output.view(torch.int16),
        )


def test_oracle_corruption_and_prompt_identity_drift_are_fatal(tmp_path: Path) -> None:
    prompts = (_prompt("eval-001", (1, 2)),)
    destination = tmp_path / "eval-oracle.safetensors"
    provenance = _provenance("corruption")
    manifest = materialize_eval_oracle(
        _LiveTeacher((_targets((1, 2)),)),
        prompts,
        destination,
        provenance,
        teacher_projector=FrozenTeacherProjector(
            _EvalStudent().final_norm, _EvalStudent().lm_head
        ),
    )
    payload = bytearray(destination.read_bytes())
    payload[-1] ^= 1
    destination.write_bytes(payload)

    with pytest.raises(RuntimeError, match="digest"):
        verify_eval_oracle(manifest, expected_provenance=provenance)

    clean_destination = tmp_path / "clean.safetensors"
    clean_manifest = materialize_eval_oracle(
        _LiveTeacher((_targets((1, 2)),)),
        prompts,
        clean_destination,
        provenance,
        teacher_projector=FrozenTeacherProjector(
            _EvalStudent().final_norm, _EvalStudent().lm_head
        ),
    )
    clean_oracle = verify_eval_oracle(
        clean_manifest, expected_provenance=provenance
    )
    with pytest.raises(RuntimeError, match="token identity"):
        evaluate_prefill(
            _EvalStudent(), (_prompt("eval-001", (1, 3)),), clean_oracle
        )


def test_oracle_refuses_existing_destination_and_stale_temporary(tmp_path: Path) -> None:
    prompts = (_prompt("eval-001", (1,)),)
    teacher = _LiveTeacher((_targets((1,)),))
    provenance = _provenance("publication")
    existing = tmp_path / "existing.safetensors"
    existing.write_bytes(b"occupied")

    with pytest.raises(FileExistsError, match="exists"):
        materialize_eval_oracle(
            teacher,
            prompts,
            existing,
            provenance,
            teacher_projector=FrozenTeacherProjector(
                _EvalStudent().final_norm, _EvalStudent().lm_head
            ),
        )

    destination = tmp_path / "stale.safetensors"
    destination.with_name(destination.name + ".tmp").write_bytes(b"stale")
    with pytest.raises((FileExistsError, RuntimeError), match="temporary|state|orphan"):
        materialize_eval_oracle(
            teacher,
            prompts,
            destination,
            provenance,
            teacher_projector=FrozenTeacherProjector(
                _EvalStudent().final_norm, _EvalStudent().lm_head
            ),
        )


@pytest.mark.parametrize(
    ("data_state", "sidecar_state"),
    (
        ("tmp", "tmp"),
        ("final", "tmp"),
        ("tmp", "final"),
        ("final", "final"),
    ),
)
def test_oracle_resume_validates_and_recovers_all_four_crash_states_without_teacher(
    tmp_path: Path,
    data_state: str,
    sidecar_state: str,
) -> None:
    prompts = (_prompt("eval-001", (1, 2)),)
    provenance = _provenance(f"recovery-{data_state}-{sidecar_state}")
    source = tmp_path / "source.safetensors"
    source_manifest = materialize_eval_oracle(
        _LiveTeacher((_targets((1, 2)),)),
        prompts,
        source,
        provenance,
        teacher_projector=FrozenTeacherProjector(
            _EvalStudent().final_norm, _EvalStudent().lm_head
        ),
    )
    destination = tmp_path / "recovered.safetensors"
    sidecar = destination.with_name(destination.name + ".manifest.json")
    data_path = (
        destination
        if data_state == "final"
        else destination.with_name(destination.name + ".tmp")
    )
    sidecar_path = (
        sidecar if sidecar_state == "final" else sidecar.with_name(sidecar.name + ".tmp")
    )
    data_path.write_bytes(source.read_bytes())
    sidecar_path.write_bytes(source_manifest.sidecar_path.read_bytes())

    recovered = materialize_eval_oracle(
        _NoCollectTeacher(),
        prompts,
        destination,
        provenance,
        teacher_projector=FrozenTeacherProjector(
            _EvalStudent().final_norm, _EvalStudent().lm_head
        ),
    )

    assert recovered.path == destination.absolute()
    assert recovered.sidecar_path == sidecar.absolute()
    assert destination.is_file()
    assert sidecar.is_file()
    assert not destination.with_name(destination.name + ".tmp").exists()
    assert not sidecar.with_name(sidecar.name + ".tmp").exists()
    assert verify_eval_oracle(
        recovered,
        expected_provenance=provenance,
    ).prompt_count == 1


@pytest.mark.parametrize("orphan", ("data", "sidecar", "duplicate-data"))
def test_oracle_resume_rejects_unknown_or_inconsistent_artifact_states(
    tmp_path: Path,
    orphan: str,
) -> None:
    prompts = (_prompt("eval-001", (1,)),)
    destination = tmp_path / "unknown.safetensors"
    sidecar = destination.with_name(destination.name + ".manifest.json")
    if orphan in {"data", "duplicate-data"}:
        destination.write_bytes(b"orphan-data")
    if orphan == "sidecar":
        sidecar.write_bytes(b"orphan-sidecar")
    if orphan == "duplicate-data":
        destination.with_name(destination.name + ".tmp").write_bytes(b"duplicate")
        sidecar.write_bytes(b"orphan-sidecar")

    with pytest.raises((FileExistsError, RuntimeError), match="state|orphan|inconsistent"):
        materialize_eval_oracle(
            _NoCollectTeacher(),
            prompts,
            destination,
            _provenance("unknown-state"),
            teacher_projector=FrozenTeacherProjector(
                _EvalStudent().final_norm, _EvalStudent().lm_head
            ),
        )


def test_oracle_publication_fsyncs_both_files_before_ordered_renames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts = (_prompt("eval-001", (1,)),)
    destination = tmp_path / "ordered.safetensors"
    sidecar = destination.with_name(destination.name + ".manifest.json")
    events: list[str] = []
    real_fsync = evaluate_ling_student.os.fsync
    real_replace = evaluate_ling_student.os.replace

    def recording_fsync(descriptor: int) -> None:
        target = Path(f"/proc/self/fd/{descriptor}").resolve()
        if target == destination.with_name(destination.name + ".tmp"):
            events.append("fsync:data.tmp")
        elif target == sidecar.with_name(sidecar.name + ".tmp"):
            events.append("fsync:sidecar.tmp")
        elif target == tmp_path:
            events.append("fsync:parent")
        real_fsync(descriptor)

    def recording_replace(source: object, target: object) -> None:
        source_path = Path(source)
        target_path = Path(target)
        if target_path == destination:
            events.append("rename:data")
        elif target_path == sidecar:
            events.append("rename:sidecar")
        real_replace(source_path, target_path)

    monkeypatch.setattr(evaluate_ling_student.os, "fsync", recording_fsync)
    monkeypatch.setattr(evaluate_ling_student.os, "replace", recording_replace)

    materialize_eval_oracle(
        _LiveTeacher((_targets((1,)),)),
        prompts,
        destination,
        _provenance("fsync-order"),
        teacher_projector=FrozenTeacherProjector(
            _EvalStudent().final_norm, _EvalStudent().lm_head
        ),
    )

    assert events == [
        "fsync:data.tmp",
        "fsync:sidecar.tmp",
        "fsync:parent",
        "rename:data",
        "rename:sidecar",
        "fsync:parent",
    ]

def test_oracle_materialization_requires_explicit_frozen_teacher_projector(
    tmp_path: Path,
) -> None:
    prompts = (_prompt("eval-001", (1,)),)

    with pytest.raises(TypeError, match="teacher_projector"):
        materialize_eval_oracle(
            _LiveTeacher((_targets((1,)),)),
            prompts,
            tmp_path / "missing-projector.safetensors",
            _provenance("missing-projector"),
        )


def test_verified_oracle_cannot_be_forged_without_module_private_seal(
    tmp_path: Path,
) -> None:
    prompts = (_prompt("eval-001", (1,)),)
    oracle = _oracle(tmp_path, prompts)

    with pytest.raises(RuntimeError, match="verification seal"):
        EvalOracle(
            manifest=oracle.manifest,
            prompts=oracle.prompts,
            terminal_logits=oracle.terminal_logits,
            _verification_seal=object(),
        )


def test_oracle_teacher_distribution_does_not_use_current_student_head(
    tmp_path: Path,
) -> None:
    prompts = (_prompt("eval-001", (1, 2)),)
    oracle = _oracle(tmp_path, prompts)
    student = _EvalStudent()
    with torch.no_grad():
        student.lm_head.weight.zero_()
        student.lm_head.weight[1, 0] = 4.0

    report = evaluate_prefill(student, prompts, oracle)

    assert int(torch.argmax(oracle.terminal_logits[0]).item()) == 0
    assert report.metrics["eval/top1_agreement"] == 0.0


def test_prefill_accepts_prompt_equal_to_student_context(tmp_path: Path) -> None:
    prompts = (_prompt("eval-001", (1, 2)),)

    report = evaluate_prefill(
        _EvalStudent(context=2), prompts, _oracle(tmp_path, prompts)
    )

    assert report.prompt_count == 1
    assert report.metrics["eval/non_finite_count"] == 0.0


def test_prompt_and_oracle_paths_reject_any_symlink_ancestor(tmp_path: Path) -> None:
    real = tmp_path / "real"
    nested = real / "nested"
    nested.mkdir(parents=True)
    prompt_path = nested / "prompts.jsonl"
    _write_prompt_rows(
        prompt_path,
        [
            {
                "id": "eval-001",
                "messages": [{"role": "user", "content": "alpha"}],
            }
        ],
    )
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)

    with pytest.raises(RuntimeError, match="symlink ancestor"):
        load_fixed_prompts(
            alias / "nested" / "prompts.jsonl",
            _OfficialTokenizer(),
            expected_count=1,
        )

    prompts = (_prompt("eval-001", (1,)),)
    with pytest.raises(RuntimeError, match="symlink ancestor"):
        materialize_eval_oracle(
            _LiveTeacher((_targets((1,)),)),
            prompts,
            alias / "nested" / "blocked.safetensors",
            _provenance("symlink-destination"),
            teacher_projector=FrozenTeacherProjector(
                _EvalStudent().final_norm, _EvalStudent().lm_head
            ),
        )
    assert not (nested / "blocked.safetensors").exists()

    manifest = materialize_eval_oracle(
        _LiveTeacher((_targets((1,)),)),
        prompts,
        nested / "real-oracle.safetensors",
        _provenance("symlink-verification"),
        teacher_projector=FrozenTeacherProjector(
            _EvalStudent().final_norm, _EvalStudent().lm_head
        ),
    )
    with pytest.raises(RuntimeError, match="symlink ancestor"):
        verify_eval_oracle(
            dataclasses.replace(
                manifest,
                path=(alias / "nested" / "real-oracle.safetensors").absolute(),
            ),
            expected_provenance=manifest.provenance,
        )


def test_path_lstat_error_is_fatal_instead_of_treated_as_not_symlink(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "prompts.jsonl"
    _write_prompt_rows(
        path,
        [
            {
                "id": "eval-001",
                "messages": [{"role": "user", "content": "alpha"}],
            }
        ],
    )
    real_lstat = evaluate_ling_student.os.lstat

    def failing_lstat(candidate):
        if Path(candidate) == tmp_path:
            raise PermissionError("deliberate lstat denial")
        return real_lstat(candidate)

    monkeypatch.setattr(evaluate_ling_student.os, "lstat", failing_lstat)

    with pytest.raises(RuntimeError, match="lstat.*denial"):
        load_fixed_prompts(path, _OfficialTokenizer(), expected_count=1)
