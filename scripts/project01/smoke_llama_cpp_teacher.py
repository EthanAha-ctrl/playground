#!/usr/bin/env python3
"""Smoke test for the llama.cpp-backed Project01 Gemma4 teacher."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from llama_cpp_gemma4_teacher import DEFAULT_MODEL_PATH, LlamaCppGemma4Teacher


def parse_layers(raw: str) -> tuple[int, ...]:
    layers = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not layers:
        raise argparse.ArgumentTypeError("at least one layer is required")
    return layers


def make_probe_tokens(seq_len: int) -> np.ndarray:
    base = [2, 149, 603, 4766, 575, 573, 3813, 235265]
    if seq_len <= len(base):
        return np.asarray([base[:seq_len]], dtype=np.int64)
    extra = [1000 + i for i in range(seq_len - len(base))]
    return np.asarray([base + extra], dtype=np.int64)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--layers", type=parse_layers, default=(2, 4, 30))
    parser.add_argument("--subset-size", type=int, default=64)
    parser.add_argument("--n-ctx", type=int, default=64)
    parser.add_argument("--n-threads", type=int, default=16)
    parser.add_argument("--n-gpu-layers", type=int, default=None)
    args = parser.parse_args()

    tokens = make_probe_tokens(args.seq_len)
    loss_mask = np.ones_like(tokens, dtype=np.bool_)
    logit_token_ids = np.arange(args.subset_size, dtype=np.int64)

    with LlamaCppGemma4Teacher(
        args.model,
        n_ctx=max(args.n_ctx, args.seq_len),
        n_threads=args.n_threads,
        n_threads_batch=args.n_threads,
        n_gpu_layers=args.n_gpu_layers,
    ) as teacher:
        buffers = teacher.distillation_buffers_for_tokens(
            tokens,
            loss_mask,
            hidden_layer_numbers=args.layers,
            logit_token_ids=logit_token_ids,
        )

    hidden_stack = torch.stack([buffers.hidden_states[layer] for layer in args.layers], dim=2)
    expected_hidden_shape = (1, args.seq_len, len(args.layers), 2816)
    expected_logits_shape = (1, args.seq_len, args.subset_size)
    assert tuple(hidden_stack.shape) == expected_hidden_shape, tuple(hidden_stack.shape)
    assert tuple(buffers.logits.shape) == expected_logits_shape, tuple(buffers.logits.shape)
    assert torch.isfinite(hidden_stack).all()
    assert torch.isfinite(buffers.logits).all()

    print(
        json.dumps(
            {
                "model": str(args.model),
                "tokens_shape": list(tokens.shape),
                "hidden_shape": list(hidden_stack.shape),
                "logits_shape": list(buffers.logits.shape),
                "hidden_dtype": str(hidden_stack.dtype),
                "logits_dtype": str(buffers.logits.dtype),
                "hidden_layers": [int(layer) for layer in args.layers],
                "logit_token_count": int(args.subset_size),
                "n_gpu_layers": args.n_gpu_layers if args.n_gpu_layers is not None else "auto",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
