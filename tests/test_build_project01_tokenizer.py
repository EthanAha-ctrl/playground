import time
import unittest

import numpy as np
from sentencepiece import sentencepiece_model_pb2

from build_project01_tokenizer import (
    PieceKind,
    allocate_token_quotas,
    build_reduced_model_proto,
    consume_token_batch,
    select_gemma_token_ids,
    striped_row_group_order,
)


class AllocateTokenQuotasTests(unittest.TestCase):
    def test_largest_remainder_is_exact_and_breaks_ties_by_source_name(self) -> None:
        quotas = allocate_token_quotas(2, {"c": 1, "b": 1, "a": 1})

        self.assertEqual(quotas, {"a": 1, "b": 1, "c": 0})
        self.assertEqual(sum(quotas.values()), 2)


class ConsumeTokenBatchTests(unittest.TestCase):
    def test_each_source_is_truncated_at_its_exact_quota(self) -> None:
        frequencies = np.zeros(5, dtype=np.int64)
        remaining = {"alpha": 2, "beta": 1}

        accepted = consume_token_batch(
            token_ids_batch=[[1, 2, 3], [2, 2]],
            sources=["alpha", "beta"],
            remaining=remaining,
            frequencies=frequencies,
        )

        self.assertEqual(accepted, 3)
        self.assertEqual(remaining, {"alpha": 0, "beta": 0})
        np.testing.assert_array_equal(frequencies, np.array([0, 1, 2, 0, 0]))

    def test_unknown_source_is_fatal(self) -> None:
        with self.assertRaisesRegex(ValueError, "unexpected corpus source"):
            consume_token_batch(
                token_ids_batch=[[1]],
                sources=["unknown"],
                remaining={"known": 1},
                frequencies=np.zeros(2, dtype=np.int64),
            )


class SelectGemmaTokenIdsTests(unittest.TestCase):
    def test_forced_tokens_survive_and_unused_tokens_are_excluded(self) -> None:
        pieces = [
            "<pad>",
            "<eos>",
            "<bos>",
            "<unk>",
            "<unused0>",
            "<tool>",
            "0",
            "!",
            "x",
            "y",
            "z",
        ]
        kinds = [
            PieceKind.CONTROL,
            PieceKind.CONTROL,
            PieceKind.CONTROL,
            PieceKind.UNKNOWN,
            PieceKind.USER_DEFINED,
            PieceKind.USER_DEFINED,
            PieceKind.NORMAL,
            PieceKind.NORMAL,
            PieceKind.NORMAL,
            PieceKind.NORMAL,
            PieceKind.NORMAL,
        ]
        frequencies = np.array([0, 0, 0, 0, 999, 0, 0, 0, 100, 100, 50])

        selected = select_gemma_token_ids(
            frequencies=frequencies,
            pieces=pieces,
            kinds=kinds,
            target_vocab_size=9,
        )

        self.assertEqual(selected, [0, 1, 2, 3, 5, 6, 7, 8, 9])

    def test_large_vocab_selection_does_not_rebuild_exclusions_per_token(self) -> None:
        vocab_size = 20_000
        forced_size = 5_000
        pieces = [f"<active{i}>" for i in range(forced_size)] + [
            f"piece{i}" for i in range(forced_size, vocab_size)
        ]
        kinds = [PieceKind.USER_DEFINED] * forced_size + [
            PieceKind.NORMAL
        ] * (vocab_size - forced_size)

        started = time.monotonic()
        selected = select_gemma_token_ids(
            frequencies=np.zeros(vocab_size, dtype=np.int64),
            pieces=pieces,
            kinds=kinds,
            target_vocab_size=8_000,
        )
        elapsed = time.monotonic() - started

        self.assertEqual(len(selected), 8_000)
        self.assertLess(elapsed, 1.0)


class StripedRowGroupOrderTests(unittest.TestCase):
    def test_row_groups_are_striped_across_shards(self) -> None:
        order = list(striped_row_group_order([2, 1]))

        self.assertEqual(order, [(0, 0), (1, 0), (0, 1)])


class BuildReducedModelProtoTests(unittest.TestCase):
    def test_selected_piece_order_defines_dense_ids_without_mutating_original(self) -> None:
        original = sentencepiece_model_pb2.ModelProto()
        original.trainer_spec.vocab_size = 6
        for index, piece in enumerate(["<pad>", "<eos>", "<bos>", "<unk>", "drop", "keep"]):
            item = original.pieces.add()
            item.piece = piece
            item.score = float(-index)
            item.type = (
                sentencepiece_model_pb2.ModelProto.SentencePiece.CONTROL
                if index < 3
                else sentencepiece_model_pb2.ModelProto.SentencePiece.UNKNOWN
                if index == 3
                else sentencepiece_model_pb2.ModelProto.SentencePiece.NORMAL
            )

        reduced = build_reduced_model_proto(original, [0, 1, 2, 3, 5])

        self.assertEqual(
            [piece.piece for piece in reduced.pieces],
            ["<pad>", "<eos>", "<bos>", "<unk>", "keep"],
        )
        self.assertEqual(reduced.trainer_spec.vocab_size, 5)
        self.assertEqual(len(original.pieces), 6)


if __name__ == "__main__":
    unittest.main()
