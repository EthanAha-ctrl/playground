from __future__ import annotations

import ctypes
import types
import unittest
from unittest import mock

import numpy as np
import torch

import llama_cpp_gemma4_teacher as teacher_module

from llama_cpp_gemma4_teacher import (
    CudaHiddenPCAAccumulator,
    LlamaCppDistillationBuffers,
    LlamaCppGemma4Teacher,
    LlamaCppGenerationResult,
    NUM_LAYERS,
    _merge_mean_m2,
    _normalize_eligible_mask,
    _normalize_hidden_layer_numbers,
    _normalize_packed_hidden_metadata,
    _llama_split_equal_output_order,
    _resolve_batch_sizes,
    _token_chunk_ranges,
    _validate_hidden_chunk_request,
    _validate_generation_parameters,
)


class HiddenLayerContractTests(unittest.TestCase):
    def test_layer_numbers_preserve_requested_order(self) -> None:
        self.assertEqual(
            _normalize_hidden_layer_numbers([2, 4, NUM_LAYERS]),
            (2, 4, NUM_LAYERS),
        )

    def test_layer_numbers_must_be_nonempty_unique_and_in_range(self) -> None:
        for invalid in ([], [0], [NUM_LAYERS + 1], [2, 2]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    _normalize_hidden_layer_numbers(invalid)

    def test_distillation_layer_30_and_post_norm_final_hidden_are_distinct(self) -> None:
        pre_norm = torch.randn(1, 3, 8)
        post_norm = torch.randn(1, 3, 8)
        buffers = LlamaCppDistillationBuffers(
            hidden_states={NUM_LAYERS: pre_norm},
            post_norm_final_hidden=post_norm,
        )
        self.assertIs(buffers.hidden_states[NUM_LAYERS], pre_norm)
        self.assertIs(buffers.final_hidden, post_norm)

    def test_missing_post_norm_final_hidden_fails_loudly(self) -> None:
        buffers = LlamaCppDistillationBuffers(hidden_states={NUM_LAYERS: torch.randn(1, 3, 8)})
        with self.assertRaisesRegex(RuntimeError, "post-final-RMSNorm"):
            _ = buffers.final_hidden

    def test_private_final_hidden_capture_id_is_separate_from_public_layers(self) -> None:
        capture_builder = getattr(teacher_module, "_hidden_capture_ids", None)
        self.assertTrue(callable(capture_builder), "teacher hidden capture ID builder is missing")
        self.assertEqual(
            capture_builder((2, NUM_LAYERS), include_post_norm_final_hidden=True),
            (2, NUM_LAYERS, NUM_LAYERS + 1),
        )
        with self.assertRaises(ValueError):
            _normalize_hidden_layer_numbers([NUM_LAYERS + 1])


class BatchSizingTests(unittest.TestCase):
    def test_defaults_are_bounded_by_fixed_project_limits(self) -> None:
        self.assertEqual(_resolve_batch_sizes(2048, None, None), (2048, 512))
        self.assertEqual(_resolve_batch_sizes(65536, None, None), (4096, 512))
        self.assertEqual(_resolve_batch_sizes(256, None, None), (256, 256))

    def test_explicit_valid_sizes_are_preserved(self) -> None:
        self.assertEqual(_resolve_batch_sizes(65536, 8192, 256), (8192, 256))

    def test_invalid_sizes_fail_loudly(self) -> None:
        for values in (
            (0, None, None),
            (2048, 0, None),
            (2048, 2049, None),
            (2048, 1024, 0),
            (2048, 1024, 1025),
        ):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    _resolve_batch_sizes(*values)


class HiddenChunkContractTests(unittest.TestCase):
    def test_first_and_later_chunks_have_contiguous_capacity_contract(self) -> None:
        _validate_hidden_chunk_request(
            position_start=0,
            token_count=512,
            clear_kv=True,
            n_ctx=65536,
            n_batch=4096,
        )
        _validate_hidden_chunk_request(
            position_start=512,
            token_count=4096,
            clear_kv=False,
            n_ctx=65536,
            n_batch=4096,
        )

    def test_invalid_chunk_requests_fail_loudly(self) -> None:
        cases = (
            {"position_start": -1, "token_count": 1, "clear_kv": False},
            {"position_start": 0, "token_count": 0, "clear_kv": True},
            {"position_start": 0, "token_count": 4097, "clear_kv": True},
            {"position_start": 65000, "token_count": 537, "clear_kv": False},
            {"position_start": 0, "token_count": 1, "clear_kv": False},
            {"position_start": 1, "token_count": 1, "clear_kv": True},
        )
        for values in cases:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    _validate_hidden_chunk_request(
                        n_ctx=65536,
                        n_batch=4096,
                        **values,
                    )


class HybridLayer28ContractTests(unittest.TestCase):
    def test_injection_rejects_host_tensor(self) -> None:
        validator = getattr(teacher_module, "_validate_hybrid_layer28_input", None)
        self.assertTrue(callable(validator), "hybrid layer28 validator is missing")
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            validator(
                torch.zeros((2, 8), dtype=torch.float32),
                token_count=2,
                hidden_size=8,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_injection_requires_exact_cuda_fp32_contiguous_shape(self) -> None:
        validator = teacher_module._validate_hybrid_layer28_input
        valid = torch.zeros((2, 8), dtype=torch.float32, device="cuda:0")
        self.assertIs(validator(valid, token_count=2, hidden_size=8), valid)
        invalid = (
            torch.zeros((2, 8), dtype=torch.bfloat16, device="cuda:0"),
            torch.zeros((2, 9), dtype=torch.float32, device="cuda:0"),
            torch.zeros((8, 2), dtype=torch.float32, device="cuda:0").T,
        )
        for tensor in invalid:
            with self.subTest(dtype=tensor.dtype, shape=tuple(tensor.shape), device=tensor.device):
                with self.assertRaises((TypeError, ValueError, RuntimeError)):
                    validator(tensor, token_count=2, hidden_size=8)

    def test_prefill_and_decode_return_c_argmax_and_keep_exact_positions(self) -> None:
        class CFunction:
            def __init__(self, token_id: int) -> None:
                self.token_id = token_id
                self.calls: list[tuple[object, ...]] = []

            def __call__(self, *args):
                self.calls.append(args)
                args[-1]._obj.value = self.token_id
                return 0

        prefill = CFunction(41)
        decode = CFunction(42)
        teacher = object.__new__(LlamaCppGemma4Teacher)
        teacher._handle = ctypes.c_void_p(1)
        teacher._lib = types.SimpleNamespace(
            project01_llama_teacher_hybrid_prefill_argmax=prefill,
            project01_llama_teacher_hybrid_decode_argmax=decode,
        )
        teacher.hidden_size = 8
        teacher.vocab_size = 64
        teacher.n_ctx = 16
        teacher.n_batch = 16
        prompt_hidden = torch.zeros((3, 8), dtype=torch.float32)
        decode_hidden = torch.zeros((1, 8), dtype=torch.float32)

        prefill_method = getattr(teacher, "hybrid_prefill_argmax", None)
        decode_method = getattr(teacher, "hybrid_decode_argmax", None)
        self.assertTrue(callable(prefill_method), "hybrid prefill method is missing")
        self.assertTrue(callable(decode_method), "hybrid decode method is missing")
        with mock.patch.object(
            teacher_module,
            "_validate_hybrid_layer28_input",
            side_effect=lambda tensor, **_kwargs: tensor,
            create=True,
        ):
            self.assertEqual(prefill_method([1, 2, 3], prompt_hidden), 41)
            self.assertEqual(decode_method(41, 3, decode_hidden), 42)
        self.assertEqual(prefill.calls[0][2].value, 3)
        self.assertEqual(decode.calls[0][2].value, 3)


class MultiSequenceHiddenContractTests(unittest.TestCase):
    def test_distillation_chunk_error_reports_exact_range(self) -> None:
        teacher = object.__new__(LlamaCppGemma4Teacher)
        teacher.n_ctx = 16
        teacher.n_batch = 16
        teacher.n_ubatch = 4
        teacher.n_seq_max = 2
        teacher._hidden_batch_chunk_cuda = mock.Mock(
            side_effect=RuntimeError("hidden prefill llama_decode failed with code 1")
        )
        chunks = teacher.distillation_chunks_for_packed_batch(
            [10, 11, 12, 13],
            [0, 1, 0, 1],
            [0, 0, 1, 1],
            hidden_layer_numbers=[2],
            chunk_size=4,
        )
        with self.assertRaisesRegex(RuntimeError, "chunk 0:4.*sequences 0:1"):
            next(chunks)

    def test_llama_equal_sequence_callback_order_is_explicit(self) -> None:
        self.assertEqual(
            _llama_split_equal_output_order(
                np.asarray([0, 0, 0, 0, 1, 1, 1], dtype=np.int32),
                n_ubatch=8,
            ).tolist(),
            [0, 1, 2, 4, 5, 6, 3],
        )

    def test_valid_document_isolated_metadata_is_normalized(self) -> None:
        token_ids, positions, sequence_ids, eligible = _normalize_packed_hidden_metadata(
            [2, 4, 5, 2, 6],
            [0, 1, 2, 0, 1],
            [0, 0, 0, 1, 1],
            [False, True, True, False, True],
            n_ctx=8,
            n_batch=8,
            n_seq_max=4,
        )
        np.testing.assert_array_equal(token_ids, np.asarray([2, 4, 5, 2, 6], dtype=np.int32))
        np.testing.assert_array_equal(positions, np.asarray([0, 1, 2, 0, 1], dtype=np.int32))
        np.testing.assert_array_equal(sequence_ids, np.asarray([0, 0, 0, 1, 1], dtype=np.int32))
        np.testing.assert_array_equal(
            eligible, np.asarray([False, True, True, False, True], dtype=np.bool_)
        )

    def test_invalid_document_metadata_fails_loudly(self) -> None:
        cases = (
            ([2, 4], [0], [0, 0]),
            ([2, 4], [0, 2], [0, 0]),
            ([2, 4], [0, 0], [0, 0]),
            ([2, 4], [0, 0], [0, 2]),
            ([2, 4, 5], [0, 0, 1], [0, 1, 0]),
            (list(range(9)), list(range(9)), [0] * 9),
        )
        for token_ids, positions, sequence_ids in cases:
            with self.subTest(
                token_ids=token_ids,
                positions=positions,
                sequence_ids=sequence_ids,
            ):
                with self.assertRaises((TypeError, ValueError)):
                    _normalize_packed_hidden_metadata(
                        token_ids,
                        positions,
                        sequence_ids,
                        [True] * len(token_ids),
                        n_ctx=8,
                        n_batch=8,
                        n_seq_max=4,
                    )


class StreamingPCAContractTests(unittest.TestCase):
    def test_boolean_eligible_mask_is_normalized_without_integer_coercion(self) -> None:
        expected = np.asarray([True, False, True], dtype=np.bool_)
        np.testing.assert_array_equal(
            _normalize_eligible_mask([True, False, True], token_count=3),
            expected,
        )
        np.testing.assert_array_equal(
            _normalize_eligible_mask(expected, token_count=3),
            expected,
        )
        np.testing.assert_array_equal(
            _normalize_eligible_mask(torch.tensor([True, False, True]), token_count=3),
            expected,
        )

    def test_invalid_eligible_masks_fail_loudly(self) -> None:
        for mask, token_count in (
            ([1, 0], 2),
            (np.asarray([1, 0], dtype=np.int32), 2),
            (np.asarray([[True, False]], dtype=np.bool_), 2),
            (np.asarray([True], dtype=np.bool_), 2),
        ):
            with self.subTest(mask=mask, token_count=token_count):
                with self.assertRaises((TypeError, ValueError)):
                    _normalize_eligible_mask(mask, token_count=token_count)

    def test_chunk_ranges_are_contiguous_and_complete(self) -> None:
        self.assertEqual(
            _token_chunk_ranges(1025, 512),
            ((0, 512), (512, 1024), (1024, 1025)),
        )
        for values in ((0, 512), (1, 0), (513, 513)):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    _token_chunk_ranges(*values)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_masked_accumulator_matches_direct_selected_statistics(self) -> None:
        accumulator = CudaHiddenPCAAccumulator([2], hidden_size=3)
        hidden = torch.tensor(
            [[[1.0, 2.0, 3.0], [4.0, 8.0, 2.0], [7.0, 1.0, 9.0], [2.0, 6.0, 3.0]]],
            dtype=torch.float32,
            device="cuda:0",
        )
        mask = torch.tensor([True, False, True, True], dtype=torch.bool, device="cuda:0")
        accumulator.update({2: hidden}, selection_mask=mask)

        selected = hidden[0, mask].to(torch.float64)
        self.assertEqual(accumulator.counts[2], selected.shape[0])
        torch.testing.assert_close(accumulator.means[2], selected.mean(dim=0))
        expected_centered = selected - selected.mean(dim=0)
        torch.testing.assert_close(accumulator.m2[2], expected_centered.T @ expected_centered)

        empty = torch.zeros((4,), dtype=torch.bool, device="cuda:0")
        accumulator.update({2: hidden}, selection_mask=empty)
        self.assertEqual(accumulator.counts[2], selected.shape[0])


class ChanMergeTests(unittest.TestCase):
    def test_merged_mean_and_m2_match_direct_statistics(self) -> None:
        first = torch.tensor(
            [[1.0, 2.0, 4.0], [3.0, 8.0, 5.0]],
            dtype=torch.float64,
        )
        second = torch.tensor(
            [[7.0, 1.0, 9.0], [2.0, 6.0, 3.0], [5.0, 4.0, 8.0]],
            dtype=torch.float64,
        )

        first_mean = first.mean(dim=0)
        first_centered = first - first_mean
        first_m2 = first_centered.T @ first_centered
        second_mean = second.mean(dim=0)
        second_centered = second - second_mean
        second_m2 = second_centered.T @ second_centered

        count, mean, m2 = _merge_mean_m2(
            first.shape[0],
            first_mean,
            first_m2,
            second.shape[0],
            second_mean,
            second_m2,
        )

        combined = torch.cat((first, second), dim=0)
        expected_mean = combined.mean(dim=0)
        expected_centered = combined - expected_mean
        expected_m2 = expected_centered.T @ expected_centered
        self.assertEqual(count, combined.shape[0])
        torch.testing.assert_close(mean, expected_mean)
        torch.testing.assert_close(m2, expected_m2)


class SampledGenerationContractTests(unittest.TestCase):
    def test_result_contract(self) -> None:
        result = LlamaCppGenerationResult(
            generated_token_ids=[1, 2],
            stopped_on_eog=True,
            prompt_ms=3.0,
            decode_ms=4.0,
        )
        self.assertEqual(result.generated_token_ids, [1, 2])
        self.assertTrue(result.stopped_on_eog)

    def test_sampling_parameters_accept_fixed_project_values(self) -> None:
        _validate_generation_parameters(
            max_new_tokens=1024,
            top_k=64,
            top_p=0.95,
            temperature=1.0,
            seed=0xFFFFFFFF,
            vocab_size=262144,
        )

    def test_sampling_parameters_fail_loudly(self) -> None:
        cases = (
            {"max_new_tokens": 0, "top_k": 64, "top_p": 0.95, "temperature": 1.0, "seed": 0},
            {"max_new_tokens": 1, "top_k": 0, "top_p": 0.95, "temperature": 1.0, "seed": 0},
            {"max_new_tokens": 1, "top_k": 64, "top_p": 0.0, "temperature": 1.0, "seed": 0},
            {"max_new_tokens": 1, "top_k": 64, "top_p": 1.01, "temperature": 1.0, "seed": 0},
            {"max_new_tokens": 1, "top_k": 64, "top_p": 0.95, "temperature": 0.0, "seed": 0},
            {"max_new_tokens": 1, "top_k": 64, "top_p": 0.95, "temperature": 1.0, "seed": -1},
            {"max_new_tokens": 1, "top_k": 64, "top_p": 0.95, "temperature": 1.0, "seed": 0x100000000},
        )
        for values in cases:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    _validate_generation_parameters(vocab_size=262144, **values)


if __name__ == "__main__":
    unittest.main()
