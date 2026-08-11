from __future__ import annotations

import unittest
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from project01_student_config import StudentArchitecture
from project01_student_gguf import (
    build_project01_gguf_tensor_map,
    physical_attention_kinds,
    write_project01_gguf,
)
from project01_student_model import Project01Student


def _tiny_architecture() -> StudentArchitecture:
    return StudentArchitecture(
        layers=15,
        hidden_size=4,
        q_heads=2,
        local_kv_heads=1,
        full_kv_heads=1,
        local_head_dim=2,
        full_head_dim=4,
        intermediate_size=3,
        vocab_size=8,
        max_physical_tokens=32,
        short_max_sequence_tokens=8,
        sliding_window=4,
    )


def _student_fixture() -> tuple[StudentArchitecture, dict[str, torch.Tensor], torch.Tensor]:
    architecture = _tiny_architecture()
    embedding = torch.arange(
        architecture.vocab_size * architecture.hidden_size,
        dtype=torch.float32,
    ).reshape(architecture.vocab_size, architecture.hidden_size).to(torch.bfloat16)
    embedding.requires_grad_(False)
    student = Project01Student(architecture, frozen_embedding=embedding)
    with torch.no_grad():
        for index, parameter in enumerate(student.parameters(), start=1):
            parameter.fill_(index / 128.0)
    return architecture, dict(student.state_dict()), embedding


class Project01StudentGGUFTests(unittest.TestCase):
    def test_physical_attention_pattern_includes_both_teacher_faithful_tail_blocks(self) -> None:
        architecture = _tiny_architecture()

        self.assertEqual(
            physical_attention_kinds(architecture),
            (
                "sliding",
                "sliding",
                "full",
                "sliding",
                "sliding",
                "full",
                "sliding",
                "sliding",
                "full",
                "sliding",
                "sliding",
                "full",
                "sliding",
                "sliding",
                "sliding",
                "full",
            ),
        )

    def test_tensor_map_preserves_dense_and_tail_weights_and_ties_output(self) -> None:
        architecture, state, embedding = _student_fixture()

        tensors = build_project01_gguf_tensor_map(
            architecture=architecture,
            model_state=state,
            frozen_embedding=embedding,
        )

        np.testing.assert_array_equal(
            tensors["blk.0.attn_q.weight"],
            state["blocks.0.attention.q_proj.weight"].float().numpy(),
        )
        np.testing.assert_array_equal(
            tensors["blk.0.attn_output.weight"],
            state["blocks.0.attention.o_proj.weight"].float().numpy(),
        )
        np.testing.assert_array_equal(
            tensors["blk.14.post_ffw_norm_1.weight"],
            state["tail_blocks.0.shared_post_ffn_norm.weight"].float().numpy(),
        )
        np.testing.assert_array_equal(
            tensors["blk.14.post_ffw_norm.weight"],
            state["tail_blocks.0.combined_post_ffn_norm.weight"].float().numpy(),
        )
        self.assertIn("blk.0.post_attention_norm.weight", tensors)
        self.assertIn("blk.0.post_ffw_norm.weight", tensors)
        self.assertNotIn("blk.0.attn_post_norm.weight", tensors)
        self.assertNotIn("blk.0.ffn_post_norm.weight", tensors)
        np.testing.assert_array_equal(tensors["token_embd.weight"], embedding.float().numpy())
        np.testing.assert_array_equal(
            tensors["output_norm.weight"], state["final_norm.weight"].float().numpy()
        )
        self.assertNotIn("output.weight", tensors)
        self.assertNotIn("blk.13.ffn_gate_inp.weight", tensors)

    def test_tail_routed_branch_is_present_and_exactly_zero(self) -> None:
        architecture, state, embedding = _student_fixture()

        tensors = build_project01_gguf_tensor_map(
            architecture=architecture,
            model_state=state,
            frozen_embedding=embedding,
        )

        for layer in (14, 15):
            self.assertEqual(tensors[f"blk.{layer}.ffn_gate_inp.weight"].shape, (1, 4))
            self.assertEqual(tensors[f"blk.{layer}.ffn_gate_exps.weight"].shape, (1, 1, 4))
            self.assertEqual(tensors[f"blk.{layer}.ffn_up_exps.weight"].shape, (1, 1, 4))
            self.assertEqual(tensors[f"blk.{layer}.ffn_down_exps.weight"].shape, (1, 4, 1))
            for suffix in (
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ):
                self.assertTrue(np.count_nonzero(tensors[f"blk.{layer}.{suffix}"]) == 0)

    def test_full_attention_rope_frequency_mask_matches_gemma4_proportional_rope(self) -> None:
        architecture, state, embedding = _student_fixture()

        tensors = build_project01_gguf_tensor_map(
            architecture=architecture,
            model_state=state,
            frozen_embedding=embedding,
        )

        np.testing.assert_array_equal(
            tensors["rope_freqs.weight"],
            np.array([1.0e30, 1.0e30], dtype=np.float32),
        )

    def test_unexpected_checkpoint_tensor_is_fatal(self) -> None:
        architecture, state, embedding = _student_fixture()
        state["unexpected.weight"] = torch.ones(1, dtype=torch.bfloat16)

        with self.assertRaisesRegex(ValueError, "unexpected checkpoint tensors"):
            build_project01_gguf_tensor_map(
                architecture=architecture,
                model_state=state,
                frozen_embedding=embedding,
            )

    def test_writer_publishes_readable_f32_gguf_and_copies_tokenizer_metadata(self) -> None:
        gguf_python = Path("reference/llama.cpp/gguf-py").resolve()
        if str(gguf_python) not in sys.path:
            sys.path.insert(0, str(gguf_python))
        import gguf

        architecture, state, embedding = _student_fixture()
        tensors = build_project01_gguf_tensor_map(
            architecture=architecture,
            model_state=state,
            frozen_embedding=embedding,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            teacher_path = root / "teacher.gguf"
            writer = gguf.GGUFWriter(teacher_path, "gemma4")
            writer.add_name("teacher-fixture")
            writer.add_tokenizer_model("gemma4")
            writer.add_token_list(["<pad>", "<eos>", "<bos>", "a", "b", "c", "d", "e"])
            writer.add_token_scores([-1.0] * 8)
            writer.add_token_types([3, 3, 3, 1, 1, 1, 1, 1])
            writer.add_token_merges(["a b"])
            writer.add_bos_token_id(2)
            writer.add_eos_token_id(1)
            writer.add_pad_token_id(0)
            writer.add_add_bos_token(True)
            writer.add_add_space_prefix(False)
            writer.add_chat_template("{{ bos_token }}{{ messages[0]['content'] }}")
            writer.add_tensor("token_embd.weight", np.zeros((8, 4), dtype=np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()

            output_path = root / "student.gguf"
            written = write_project01_gguf(
                output_path=output_path,
                teacher_gguf_path=teacher_path,
                architecture=architecture,
                tensors=tensors,
            )

            self.assertEqual(written, output_path)
            self.assertTrue(output_path.is_file())
            self.assertFalse(output_path.with_suffix(".gguf.tmp").exists())
            reader = gguf.GGUFReader(output_path)
            self.assertEqual(reader.fields["general.architecture"].contents(), "gemma4")
            self.assertEqual(reader.fields["gemma4.block_count"].contents(), 16)
            self.assertEqual(
                reader.fields["gemma4.attention.sliding_window_pattern"].contents(),
                [True, True, False, True, True, False, True, True, False, True, True, False, True, True, True, False],
            )
            self.assertEqual(reader.fields["tokenizer.ggml.tokens"].contents()[3], "a")
            self.assertEqual(reader.fields["tokenizer.ggml.merges"].contents(), ["a b"])
            self.assertEqual(reader.fields["tokenizer.chat_template"].contents(), "{{ bos_token }}{{ messages[0]['content'] }}")
            tensor_types = {tensor.name: tensor.tensor_type.name for tensor in reader.tensors}
            self.assertEqual(tensor_types["token_embd.weight"], "F32")
            self.assertIn("blk.0.post_attention_norm.weight", tensor_types)
            self.assertIn("blk.0.post_ffw_norm.weight", tensor_types)
            self.assertNotIn("output.weight", tensor_types)


if __name__ == "__main__":
    unittest.main()
