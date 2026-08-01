#!/usr/bin/env python3
"""Run the fixed normal-prompt Torch fp16 CPU generation with a 2048-token cap."""

from __future__ import annotations

import json
import sys
import time

from gate_common import (
    DEFAULT_CACHE_LENGTH,
    DEFAULT_COMPARISON_PROMPT,
    DEFAULT_FP16_BASELINE_CHECKPOINT,
    DEFAULT_SETTINGS,
    DEFAULT_TORCH_2048_PROGRESS,
    DEFAULT_TOKENIZER,
    DEFAULT_TORCH_2048_RESULT,
    render_gguf_chat_prompt,
)
from torch_gemma4_fp16 import (
    DEFAULT_TORCH_CPU_THREADS,
    SentencePieceGemma4Tokenizer,
    TorchGemma4ForCausalLM,
    configure_torch_cpu_threads,
    load_torch_npy_tree_checkpoint,
)


def main() -> None:
    settings = dict(DEFAULT_SETTINGS)
    threads = configure_torch_cpu_threads(DEFAULT_TORCH_CPU_THREADS)
    tokenizer = SentencePieceGemma4Tokenizer(DEFAULT_TOKENIZER)
    prompt_text = render_gguf_chat_prompt(
        DEFAULT_COMPARISON_PROMPT,
        system_prompt=str(settings["system_prompt"]),
    )
    token_ids = tokenizer.encode(
        prompt_text,
        add_bos=True,
    )

    started = time.perf_counter()
    params = load_torch_npy_tree_checkpoint(DEFAULT_FP16_BASELINE_CHECKPOINT, mmap_mode="r")
    model = TorchGemma4ForCausalLM(params)

    def write_progress(generated_count: int, last_token_id: int, generated_token_ids: list[int]) -> None:
        DEFAULT_TORCH_2048_PROGRESS.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_TORCH_2048_PROGRESS.write_text(
            json.dumps(
                {
                    "prompt": DEFAULT_COMPARISON_PROMPT,
                    "generated_token_count": generated_count,
                    "generated_token_ids": [int(token_id) for token_id in generated_token_ids],
                    "last_token_id": int(last_token_id),
                    "finish_token_id": int(last_token_id),
                    "end_token_positions": {
                        "1": generated_token_ids.index(1) if 1 in generated_token_ids else None,
                        "106": generated_token_ids.index(106) if 106 in generated_token_ids else None,
                        "50": generated_token_ids.index(50) if 50 in generated_token_ids else None,
                    },
                    "elapsed_ms": int((time.perf_counter() - started) * 1000),
                    "max_new_tokens": int(settings["max_new_tokens"]),
                    "cache_length": DEFAULT_CACHE_LENGTH,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    predicted_ids = model.generate(
        token_ids,
        max_new_tokens=int(settings["max_new_tokens"]),
        cache_length=DEFAULT_CACHE_LENGTH,
        progress_callback=write_progress,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    response = tokenizer.decode(predicted_ids)

    result = {
        "prompt": DEFAULT_COMPARISON_PROMPT,
        "prompt_text": prompt_text,
        "settings": settings,
        "checkpoint": str(DEFAULT_FP16_BASELINE_CHECKPOINT),
        "runtime": "torch-cpu-fp16-torch-compiled-generate",
        "torch_compile": "embed, all transformer blocks, and final logits compiled with torch.compile",
        "torch_num_threads": threads,
        "cache_length": DEFAULT_CACHE_LENGTH,
        "prompt_token_count": len(token_ids),
        "prompt_token_ids": token_ids,
        "generated_token_count": len(predicted_ids),
        "generated_token_ids": [int(token_id) for token_id in predicted_ids],
        "latency_ms": latency_ms,
        "finish_token_id": int(predicted_ids[-1]) if predicted_ids else None,
        "response": response,
    }
    DEFAULT_TORCH_2048_RESULT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_TORCH_2048_RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
