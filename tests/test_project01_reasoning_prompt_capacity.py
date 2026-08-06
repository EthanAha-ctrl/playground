from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from project01_reasoning_prompt_capacity import (
    PromptCandidate,
    Rejection,
    derive_seed,
    evenly_spaced_indices,
    extract_initial_prompt,
    publish_json_report,
    render_reasoning_prompt,
    scan_prompt_file,
)
from preflight_project01_teacher_reasoning_prompts import (
    CONTEXT_LENGTH as PREFLIGHT_CONTEXT_LENGTH,
    TARGET_ELIGIBLE_POSITIONS as PREFLIGHT_TARGET_ELIGIBLE_POSITIONS,
)


DATASET_SHA256 = "b5dab3d590b3b4ae3bfeec891ba0c76b0de5acbec4f4b078dcd3912eb1735c79"


class PromptFilteringTests(unittest.TestCase):
    def test_extracts_optional_system_and_first_user(self) -> None:
        candidate = extract_initial_prompt(
            {
                "conversations": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Why?"},
                    {"role": "assistant", "content": "Old answer", "reasoning_content": "Old thought"},
                ]
            }
        )
        self.assertEqual(
            candidate,
            PromptCandidate(
                messages=(
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Why?"},
                )
            ),
        )

    def test_rejects_any_tool_sample(self) -> None:
        records = (
            {"tools": [{"type": "function"}], "conversations": [{"role": "user", "content": "x"}]},
            {"conversations": [{"role": "user", "content": "x", "tool_calls": [{}]}]},
            {"conversations": [{"role": "tool", "content": "x"}]},
        )
        for record in records:
            with self.subTest(record=record):
                self.assertEqual(extract_initial_prompt(record), Rejection("tool_sample"))

    def test_rejects_missing_or_empty_initial_user(self) -> None:
        self.assertEqual(
            extract_initial_prompt({"conversations": [{"role": "assistant", "content": "x"}]}),
            Rejection("missing_initial_user"),
        )
        self.assertEqual(
            extract_initial_prompt({"conversations": [{"role": "user", "content": "  "}]}),
            Rejection("empty_initial_user"),
        )

    def test_malformed_schema_is_fatal(self) -> None:
        for record in (
            [],
            {},
            {"conversations": "bad"},
            {"conversations": [{"role": "alien", "content": "x"}]},
            {"conversations": [{"role": "user", "content": 42}]},
        ):
            with self.subTest(record=record):
                with self.assertRaises((TypeError, ValueError)):
                    extract_initial_prompt(record)


class DeterminismTests(unittest.TestCase):
    def test_formal_preflight_uses_the_fixed_reasoning_stratum_budget(self) -> None:
        self.assertEqual(PREFLIGHT_CONTEXT_LENGTH, 131_072)
        self.assertEqual(PREFLIGHT_TARGET_ELIGIBLE_POSITIONS, 50_000_000)

    def test_evenly_spaced_indices(self) -> None:
        self.assertEqual(evenly_spaced_indices(64, 64), tuple(range(64)))
        result = evenly_spaced_indices(1000, 64)
        self.assertEqual(result[0], 0)
        self.assertEqual(result[-1], 999)
        self.assertEqual(result[1], 15)
        self.assertEqual(len(set(result)), 64)
        with self.assertRaises(ValueError):
            evenly_spaced_indices(63, 64)

    def test_seed_contract(self) -> None:
        expected = int.from_bytes(
            hashlib.sha256(f"{DATASET_SHA256}:17".encode("ascii")).digest()[:4],
            "big",
        )
        self.assertEqual(derive_seed(DATASET_SHA256, 17), expected)
        with self.assertRaises(ValueError):
            derive_seed("bad", 17)
        with self.assertRaises(ValueError):
            derive_seed(DATASET_SHA256, -1)


class CpuScanTests(unittest.TestCase):
    @staticmethod
    def _tokenize(messages: tuple[dict[str, str], ...]) -> list[int]:
        return [10] * sum(len(message["content"]) for message in messages)

    @staticmethod
    def _special(token_id: int) -> bool:
        return token_id < 10

    def test_scan_counts_rejections_upper_bound_hash_and_pilot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "prompts.jsonl"
            records = [
                {"conversations": [{"role": "user", "content": "x"}]}
                for _ in range(64)
            ]
            records.insert(1, {"conversations": [{"role": "user", "content": "123456789"}]})
            records.insert(2, {"conversations": [{"role": "user", "content": " "}]})
            records.insert(3, {"conversations": [{"role": "tool", "content": "x"}]})
            path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")

            scan = scan_prompt_file(
                path,
                tokenize_prompt=self._tokenize,
                is_special_token=self._special,
                context_length=8,
                sample_count=64,
            )

            accepted_rows = (0,) + tuple(range(4, 67))
            expected_hash = hashlib.sha256(
                "".join(f"{index}\n" for index in accepted_rows).encode("ascii")
            ).hexdigest()
            self.assertEqual(scan.physical_rows, 67)
            self.assertEqual(scan.file_size_bytes, path.stat().st_size)
            self.assertEqual(scan.file_sha256, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(scan.accepted_rows, 64)
            self.assertEqual(scan.rejection_counts["context_too_long"], 1)
            self.assertEqual(scan.rejection_counts["empty_initial_user"], 1)
            self.assertEqual(scan.rejection_counts["tool_sample"], 1)
            self.assertEqual(scan.accepted_row_indices_sha256, expected_hash)
            self.assertEqual(scan.pilot_physical_row_indices[0], 0)
            self.assertEqual(scan.pilot_physical_row_indices[-1], 66)
            self.assertEqual(len(scan.pilot_byte_offsets), 64)
            self.assertEqual(scan.theoretical_eligible_upper_bound, 64 * 8)

            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                scan_prompt_file(
                    path,
                    tokenize_prompt=self._tokenize,
                    is_special_token=self._special,
                    context_length=8,
                    sample_count=64,
                    expected_file_sha256="0" * 64,
                )

    def test_invalid_json_is_fatal_with_line_number(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.jsonl"
            path.write_text("{bad}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"physical row 1"):
                scan_prompt_file(
                    path,
                    tokenize_prompt=self._tokenize,
                    is_special_token=self._special,
                    context_length=8,
                    sample_count=1,
                )


class RenderingAndPublicationTests(unittest.TestCase):
    def test_fixed_reasoning_prompt_rendering(self) -> None:
        self.assertEqual(
            render_reasoning_prompt(({"role": "user", "content": "  Why?  "},)),
            "<bos><|turn>system\n<|think|>\n<turn|>\n"
            "<|turn>user\nWhy?<turn|>\n<|turn>model\n",
        )
        self.assertEqual(
            render_reasoning_prompt(
                (
                    {"role": "system", "content": "  Be exact.  "},
                    {"role": "user", "content": "  Why?  "},
                )
            ),
            "<bos><|turn>system\n<|think|>\nBe exact.<turn|>\n"
            "<|turn>user\nWhy?<turn|>\n<|turn>model\n",
        )

    def test_atomic_report_refuses_existing_destination_or_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "report.json"
            publish_json_report(destination, {"passed": True})
            self.assertEqual(json.loads(destination.read_text()), {"passed": True})
            with self.assertRaises(FileExistsError):
                publish_json_report(destination, {"passed": False})

            second = Path(temporary) / "second.json"
            second.with_suffix(".json.tmp").write_text("stale", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                publish_json_report(second, {"passed": True})
            self.assertFalse(second.exists())


if __name__ == "__main__":
    unittest.main()
