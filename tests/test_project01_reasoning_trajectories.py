from __future__ import annotations

import unittest
import json
import hashlib
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from project01_reasoning_trajectories import (
    AtomicTrajectoryShardWriter,
    CONTEXT_LENGTH,
    MAX_GATE_GPU_MEMORY_MIB,
    MaterializationState,
    RAW_PCA_TARGET,
    REASONING_PCA_TARGET,
    audit_trajectory,
    load_resume_state,
    merge_population_weights,
    publish_state,
)
from materialize_project01_teacher_reasoning_trajectories import (
    MaterializationConfig,
    RuntimeInputs,
    materialize,
)
from gate_and_launch_project01_teacher_reasoning_128k import (
    GateConfig,
    TMUX_SESSION,
    _read_first_progress_event,
    _read_verified_gate_report,
    launch_materializer,
    run_gate,
)


class FakeTokenizer:
    def __init__(self, pieces: dict[int, str], encoded: list[int]) -> None:
        self._pieces = pieces
        self._encoded = encoded

    def bos_id(self) -> int:
        return 2

    def id_to_piece(self, token_id: int) -> str:
        return self._pieces[token_id]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._pieces[token_id] for token_id in token_ids)

    def encode(self, text: str, *, out_type: type[int]) -> list[int]:
        if out_type is not int:
            raise AssertionError("test tokenizer only supports integer output")
        return list(self._encoded)


def make_tokenizers(*, with_close: bool = True) -> tuple[FakeTokenizer, FakeTokenizer, np.ndarray]:
    original_pieces = {
        2: "<bos>",
        10: "P",
        100: "<|channel>",
        101: "<channel|>",
        106: "<turn|>",
        200: "thought\n",
        201: "answer",
    }
    student_pieces = {
        2: "<bos>",
        8: "P",
        14: "<|channel>",
        15: "<channel|>",
        17: "<turn|>",
        20: "thought\n",
        21: "answer",
    }
    encoded = [8, 14, 20]
    if with_close:
        encoded.append(15)
    encoded.extend([21, 17])
    mapping = np.zeros((22,), dtype=np.int32)
    mapping[[2, 8, 14, 15, 17, 20, 21]] = [2, 10, 100, 101, 106, 200, 201]
    return (
        FakeTokenizer(original_pieces, []),
        FakeTokenizer(student_pieces, encoded),
        mapping,
    )


class FixedConfigurationTests(unittest.TestCase):
    def test_context_budgets_gate_and_actual_count_weights_are_fixed(self) -> None:
        self.assertEqual(CONTEXT_LENGTH, 131_072)
        self.assertEqual(RAW_PCA_TARGET, 300_000_000)
        self.assertEqual(REASONING_PCA_TARGET, 50_000_000)
        self.assertEqual(MAX_GATE_GPU_MEMORY_MIB, 45_000)
        self.assertEqual(
            merge_population_weights(RAW_PCA_TARGET, REASONING_PCA_TARGET),
            (6 / 7, 1 / 7),
        )

    def test_population_weights_reject_empty_or_negative_counts(self) -> None:
        for counts in ((0, 0), (-1, 1), (1, -1)):
            with self.subTest(counts=counts):
                with self.assertRaises(ValueError):
                    merge_population_weights(*counts)


class TrajectoryAuditTests(unittest.TestCase):
    def test_valid_complete_trajectory_records_mapping_and_excludes_special_positions(self) -> None:
        original, student, mapping = make_tokenizers()
        audit = audit_trajectory(
            "<bos>P",
            [100, 200, 101, 201, 106],
            True,
            original,
            student,
            mapping,
            frozenset({2, 14, 15, 17}),
        )

        self.assertTrue(audit.materializable)
        self.assertEqual(audit.rejection_reasons, ())
        self.assertEqual(audit.student_ids, (2, 8, 14, 20, 15, 21, 17))
        self.assertEqual(audit.eligible_count, 3)
        self.assertEqual(
            [record["piece"] for record in audit.generated_marker_records],
            ["<|channel>", "<channel|>", "<turn|>"],
        )
        self.assertEqual(
            [record["gemma_token_id"] for record in audit.student_marker_records],
            [2, 100, 101, 106],
        )

    def test_missing_channel_close_and_context_exhaustion_are_explicit_rejections(self) -> None:
        original, student, mapping = make_tokenizers(with_close=False)
        audit = audit_trajectory(
            "<bos>P",
            [100, 200, 201, 106],
            False,
            original,
            student,
            mapping,
            frozenset({2, 14, 15, 17}),
        )

        self.assertFalse(audit.materializable)
        self.assertEqual(
            audit.rejection_reasons,
            ("context_exhausted_without_eog", "unexpected_generated_marker_sequence"),
        )

    def test_piece_mapping_mismatch_is_fatal(self) -> None:
        original, student, mapping = make_tokenizers()
        mapping[21] = 200
        with self.assertRaisesRegex(RuntimeError, "piece mapping mismatch"):
            audit_trajectory(
                "<bos>P",
                [100, 200, 101, 201, 106],
                True,
                original,
                student,
                mapping,
                frozenset({2, 14, 15, 17}),
            )


class AtomicShardTests(unittest.TestCase):
    def test_full_and_final_shards_are_published_atomically_with_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "trajectories"
            writer = AtomicTrajectoryShardWriter(output_dir, shard_size=2)

            self.assertIsNone(writer.append({"row": 1}))
            first = writer.append({"row": 2})
            self.assertEqual(first["filename"], "shard-00000.jsonl")
            self.assertEqual(first["record_count"], 2)
            self.assertEqual(
                [json.loads(line) for line in (output_dir / first["filename"]).read_text().splitlines()],
                [{"row": 1}, {"row": 2}],
            )
            self.assertFalse((output_dir / "shard-00000.jsonl.tmp").exists())

            self.assertIsNone(writer.append({"row": 3}))
            final = writer.publish_final_shard()
            self.assertEqual(final["filename"], "shard-00001.jsonl")
            self.assertEqual(final["record_count"], 1)
            self.assertEqual(writer.next_shard_index, 2)

    def test_new_writer_refuses_existing_directory_and_stale_temporary_shard(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "trajectories"
            output_dir.mkdir()
            with self.assertRaises(FileExistsError):
                AtomicTrajectoryShardWriter(output_dir)

            writer = AtomicTrajectoryShardWriter(output_dir, shard_size=1, resume=True)
            (output_dir / "shard-00000.jsonl.tmp").write_text("stale", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                writer.append({"row": 1})


class ResumeStateTests(unittest.TestCase):
    def _state(self, trajectory_dir: Path, shards: tuple[dict[str, object], ...]) -> MaterializationState:
        return MaterializationState(
            provenance_sha256="a" * 64,
            trajectory_dir=str(trajectory_dir.resolve()),
            next_byte_offset=123,
            next_physical_row=7,
            accepted_count=2,
            rejected_count=1,
            eligible_count=99,
            next_shard_index=len(shards),
            published_shards=shards,
        )

    def test_state_round_trip_verifies_provenance_and_published_shards(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            writer = AtomicTrajectoryShardWriter(root / "trajectories", shard_size=2)
            writer.append({"row": 1})
            shard = writer.append({"row": 2})
            state_path = root / "status.json"
            state = self._state(writer.output_dir, (shard,))
            publish_state(state_path, state)

            loaded = load_resume_state(state_path, expected_provenance="a" * 64)
            self.assertEqual(loaded, state)
            self.assertFalse(state_path.with_suffix(".json.tmp").exists())

            with self.assertRaisesRegex(RuntimeError, "provenance"):
                load_resume_state(state_path, expected_provenance="b" * 64)

            (writer.output_dir / shard["filename"]).write_text("tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                load_resume_state(state_path, expected_provenance="a" * 64)

    def test_state_refuses_stale_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trajectory_dir = root / "trajectories"
            trajectory_dir.mkdir()
            state_path = root / "status.json"
            state_path.with_suffix(".json.tmp").write_text("stale", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                publish_state(state_path, self._state(trajectory_dir, ()))


class FakeTeacher:
    def __init__(self, results: list[SimpleNamespace], calls: list[dict[str, object]], **options: object) -> None:
        self._results = results
        self._calls = calls
        self.options = options

    def __enter__(self) -> "FakeTeacher":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def generate_for_tokens(self, prompt_ids: list[int], **sampling: object) -> SimpleNamespace:
        self._calls.append({"prompt_ids": prompt_ids, **sampling})
        if not self._results:
            raise AssertionError("fake teacher received an unexpected generation call")
        return self._results.pop(0)


class MaterializerPolicyTests(unittest.TestCase):
    def _config(self, root: Path, dataset: Path, *, target: int = 5) -> MaterializationConfig:
        raw = dataset.read_bytes()
        return MaterializationConfig(
            dataset_path=dataset,
            dataset_size_bytes=len(raw),
            dataset_sha256=hashlib.sha256(raw).hexdigest(),
            trajectory_dir=root / "trajectories",
            manifest_path=root / "manifest.json",
            progress_path=root / "progress.jsonl",
            status_path=root / "status.json",
            target_eligible_positions=target,
            shard_size=2,
        )

    def _runtime(self) -> RuntimeInputs:
        original, student, mapping = make_tokenizers()
        return RuntimeInputs(
            original=original,
            student=student,
            new_to_gemma=mapping,
            special_student_ids=frozenset({2, 14, 15, 17}),
            provenance={"fixture": "fixed"},
            provenance_sha256="c" * 64,
        )

    @staticmethod
    def _result(*, stopped: bool) -> SimpleNamespace:
        return SimpleNamespace(
            generated_token_ids=[100, 200, 101, 201, 106],
            stopped_on_eog=stopped,
            prompt_ms=1.0,
            decode_ms=2.0,
        )

    def test_streams_physical_rows_records_rejections_and_stops_without_truncating(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "source.jsonl"
            records = [
                {"conversations": [{"role": "tool", "content": "skip"}]},
                {"conversations": [{"role": "user", "content": "bad generation"}]},
                {"conversations": [{"role": "user", "content": "first valid"}]},
                {"conversations": [{"role": "user", "content": "second valid"}]},
                {"conversations": [{"role": "user", "content": "must not run"}]},
            ]
            dataset.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            calls: list[dict[str, object]] = []
            results = [self._result(stopped=False), self._result(stopped=True), self._result(stopped=True)]
            teacher_factory = lambda **options: FakeTeacher(results, calls, **options)

            report = materialize(
                config=self._config(root, dataset),
                runtime_inputs=self._runtime(),
                teacher_factory=teacher_factory,
            )

            self.assertEqual(len(calls), 3)
            self.assertEqual(report["accepted_count"], 2)
            self.assertEqual(report["rejected_count"], 2)
            self.assertEqual(report["eligible_count"], 6)
            self.assertEqual(report["status"], "complete")
            self.assertTrue((root / "manifest.json").is_file())
            shard_rows = [
                json.loads(line)
                for line in (root / "trajectories" / "shard-00000.jsonl").read_text().splitlines()
            ]
            self.assertEqual([row["physical_row_index"] for row in shard_rows], [2, 3])
            self.assertEqual([row["eligible_count"] for row in shard_rows], [3, 3])
            self.assertEqual(len(shard_rows[1]["student_replay_ids"]), 7)

    def test_schema_error_is_fatal_and_never_publishes_final_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "source.jsonl"
            dataset.write_text('{"conversations":[{"role":"alien","content":"x"}]}\n', encoding="utf-8")
            config = self._config(root, dataset)
            with self.assertRaisesRegex(ValueError, "physical row 1"):
                materialize(
                    config=config,
                    runtime_inputs=self._runtime(),
                    teacher_factory=lambda **options: FakeTeacher([], [], **options),
                )
            self.assertFalse(config.manifest_path.exists())
            status = json.loads(config.status_path.read_text())
            self.assertEqual(status["status"], "failed")


class GateAndLauncherTests(unittest.TestCase):
    def _gate_fixture(self, root: Path) -> tuple[GateConfig, RuntimeInputs]:
        dataset = root / "source.jsonl"
        first = json.dumps({"conversations": [{"role": "user", "content": "first"}]}) + "\n"
        second_offset = len(first.encode("utf-8"))
        second = json.dumps({"conversations": [{"role": "user", "content": "second"}]}) + "\n"
        dataset.write_text(first + second, encoding="utf-8")
        source_report = root / "inspection32.json"
        source_report.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "inputs": {"dataset_sha256": "d" * 64},
                    "rows": [
                        {
                            "physical_row_index_one_based": 1,
                            "byte_offset": 0,
                            "seed": 11,
                            "generated_text": "<|channel>thought\n<channel|>answer<turn|>",
                        },
                        {
                            "physical_row_index_one_based": 2,
                            "byte_offset": second_offset,
                            "seed": 22,
                            "generated_text": "<|channel>thought\n<channel|>answer<turn|>",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        config = GateConfig(
            source_report_path=source_report,
            dataset_path=dataset,
            dataset_sha256="d" * 64,
            json_report_path=root / "gate.json",
            markdown_report_path=root / "gate.md",
        )
        return config, MaterializerPolicyTests()._runtime()

    def test_gate_uses_exact_two_rows_128k_batch_limits_and_memory_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, runtime = self._gate_fixture(root)
            calls: list[dict[str, object]] = []
            results = [
                MaterializerPolicyTests._result(stopped=True),
                MaterializerPolicyTests._result(stopped=True),
            ]
            teachers: list[FakeTeacher] = []

            def teacher_factory(**options: object) -> FakeTeacher:
                teacher = FakeTeacher(results, calls, **options)
                teachers.append(teacher)
                return teacher

            memory_values = iter((1000, 32000, 32100, 32150))
            report = run_gate(
                config=config,
                runtime_inputs=runtime,
                teacher_factory=teacher_factory,
                gpu_memory_reader=lambda: next(memory_values),
            )

            self.assertTrue(report["gate_passed"])
            self.assertEqual(report["max_gpu_memory_used_mib"], 32150)
            self.assertEqual(teachers[0].options, {"n_ctx": 131_072, "n_batch": 4096, "n_ubatch": 512})
            self.assertEqual([call["seed"] for call in calls], [11, 22])
            self.assertEqual(len(report["rows"]), 2)
            self.assertTrue(all(row["materializable"] for row in report["rows"]))
            self.assertEqual(report["comparison_basis"], "decoded_text_only_due_legacy_artifact")
            self.assertTrue(config.json_report_path.is_file())
            self.assertTrue(config.markdown_report_path.is_file())

    def test_gate_over_memory_limit_is_published_then_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, runtime = self._gate_fixture(root)
            results = [
                MaterializerPolicyTests._result(stopped=True),
                MaterializerPolicyTests._result(stopped=True),
            ]
            with self.assertRaisesRegex(RuntimeError, "45000"):
                run_gate(
                    config=config,
                    runtime_inputs=runtime,
                    teacher_factory=lambda **options: FakeTeacher(results, [], **options),
                    gpu_memory_reader=lambda: 45_001,
                )
            self.assertFalse(json.loads(config.json_report_path.read_text())["gate_passed"])

    def test_launcher_uses_exact_tmux_command_and_requires_status_and_progress(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "source.jsonl"
            dataset.write_text("{}\n", encoding="utf-8")
            materializer_config = MaterializerPolicyTests()._config(root, dataset)
            commands: list[list[str]] = []

            def run_command(command: list[str], **options: object) -> SimpleNamespace:
                commands.append(command)
                if command[:2] == ["tmux", "has-session"] and len(commands) == 1:
                    return SimpleNamespace(returncode=1, stdout="", stderr="")
                if command[:2] == ["tmux", "new-session"]:
                    materializer_config.status_path.write_text('{"status":"running"}\n')
                    materializer_config.progress_path.write_text('{"event":"start"}\n')
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                if command[:2] == ["tmux", "display-message"]:
                    return SimpleNamespace(returncode=0, stdout="123\n", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            launch = launch_materializer(
                {
                    "gate_passed": True,
                    "max_gpu_memory_used_mib": 32_000,
                    "rows": [{"materializable": True}, {"materializable": True}],
                },
                materializer_config=materializer_config,
                run_command=run_command,
                wait_seconds=0,
            )

            self.assertEqual(launch["tmux_session"], TMUX_SESSION)
            self.assertEqual(launch["pid"], 123)
            self.assertIn(
                [
                    "tmux",
                    "new-session",
                    "-d",
                    "-s",
                    TMUX_SESSION,
                    ".venv/bin/python",
                    "materialize_project01_teacher_reasoning_trajectories.py",
                ],
                commands,
            )

    def test_first_progress_reader_closes_the_file(self) -> None:
        class FakePath:
            def __init__(self) -> None:
                self.file = __import__("io").StringIO('{"event":"start"}\n')

            def open(self, **options: object) -> object:
                self.options = options
                return self.file

        path = FakePath()
        self.assertEqual(_read_first_progress_event(path), {"event": "start"})
        self.assertTrue(path.file.closed)
        self.assertEqual(path.options, {"encoding": "utf-8"})

    def test_published_gate_report_is_re_read_and_must_match(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "gate.json"
            expected = {"schema_version": 1, "gate_passed": True, "rows": [1, 2]}
            path.write_text(json.dumps(expected), encoding="utf-8")
            self.assertEqual(_read_verified_gate_report(path, expected), expected)

            path.write_text(
                json.dumps({**expected, "gate_passed": False}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "differs"):
                _read_verified_gate_report(path, expected)

    def test_launcher_rejects_rows_without_explicit_materializable_true(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "source.jsonl"
            dataset.write_text("{}\n", encoding="utf-8")
            config = MaterializerPolicyTests()._config(root, dataset)
            commands: list[list[str]] = []

            with self.assertRaisesRegex(RuntimeError, "two valid rows"):
                launch_materializer(
                    {
                        "gate_passed": True,
                        "max_gpu_memory_used_mib": 32_000,
                        "rows": [{}, {}],
                    },
                    materializer_config=config,
                    run_command=lambda command, **options: commands.append(command),
                    wait_seconds=0,
                )
            self.assertEqual(commands, [])


if __name__ == "__main__":
    unittest.main()
