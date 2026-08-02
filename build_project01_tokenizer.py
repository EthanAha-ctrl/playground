#!/usr/bin/env python3
"""Build Project01's deterministic 8k tokenizer on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import string
import tempfile
import time
from enum import Enum
from pathlib import Path
from typing import Iterable, Mapping, MutableMapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2


CORPUS_ROOT = Path("/mnt/s8t/dataset-corpus/EleutherAI/SmolLM2-135M-10B")
GEMMA_TOKENIZER_MODEL = Path("cache/gemma/tokenizer/tokenizer_gemma4.model")
EVALUATION_PROMPTS = Path("prompts/gemma4_26b_a4b_100.jsonl")
OUTPUT_DIR = Path("artifacts/project01/tokenizer")
TARGET_GEMMA_TOKENS = 350_000_000
TARGET_VOCAB_SIZE = 8_000
EXPECTED_GEMMA_VOCAB_SIZE = 262_144
SOURCE_POLICY = "smollm2-release-weights-striped-row-groups-v1"

# Tenths of billions from the release README's 2.005T-token mixture.
SOURCE_WEIGHTS = {
    "finemath": 340,
    "stack_edu": 1_250,
    "infimm_webmath": 400,
    "cosmopedia_v2": 300,
    "fineweb_edu": 7_104,
    "dclm_edu": 10_656,
}


class PieceKind(str, Enum):
    NORMAL = "NORMAL"
    UNKNOWN = "UNKNOWN"
    CONTROL = "CONTROL"
    USER_DEFINED = "USER_DEFINED"
    UNUSED = "UNUSED"
    BYTE = "BYTE"


_UNUSED = re.compile(r"<unused[0-9]+>")
_FORCED_ASCII = frozenset(string.digits + string.punctuation)
_WHITESPACE = frozenset("\n\r\t▁")


def allocate_token_quotas(total_tokens: int, source_weights: Mapping[str, int]) -> dict[str, int]:
    """Allocate an exact budget with Hamilton's largest-remainder method."""
    if total_tokens <= 0 or not source_weights or any(
        not source or weight <= 0 for source, weight in source_weights.items()
    ):
        raise ValueError("token budget and all source weights must be positive")
    weight_sum = sum(source_weights.values())
    sources = sorted(source_weights)
    quotas = {source: total_tokens * source_weights[source] // weight_sum for source in sources}
    left = total_tokens - sum(quotas.values())
    remainders = sorted(
        sources,
        key=lambda source: (-(total_tokens * source_weights[source] % weight_sum), source),
    )
    for source in remainders[:left]:
        quotas[source] += 1
    return quotas


def consume_token_batch(
    *,
    token_ids_batch: Sequence[Sequence[int]],
    sources: Sequence[str],
    remaining: MutableMapping[str, int],
    frequencies: np.ndarray,
) -> int:
    """Count tokens without allowing a source to exceed its quota."""
    if len(token_ids_batch) != len(sources):
        raise ValueError("token_ids_batch and sources must have equal length")
    chunks: list[np.ndarray] = []
    accepted = 0
    for token_ids, source in zip(token_ids_batch, sources):
        if source not in remaining:
            raise ValueError(f"unexpected corpus source: {source!r}")
        take = min(remaining[source], len(token_ids))
        if take:
            chunk = np.asarray(token_ids[:take], dtype=np.int64)
            if np.any(chunk < 0) or np.any(chunk >= frequencies.size):
                raise ValueError("token id outside Gemma vocabulary")
            chunks.append(chunk)
            remaining[source] -= take
            accepted += take
    if chunks:
        token_ids = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        frequencies += np.bincount(token_ids, minlength=frequencies.size)
    return accepted


def _is_forced(piece: str, kind: PieceKind) -> bool:
    if _UNUSED.fullmatch(piece):
        return False
    if kind in {PieceKind.CONTROL, PieceKind.UNKNOWN, PieceKind.BYTE, PieceKind.USER_DEFINED}:
        return True
    return (len(piece) == 1 and piece in _FORCED_ASCII) or (
        bool(piece) and all(char in _WHITESPACE for char in piece)
    )


def select_gemma_token_ids(
    *,
    frequencies: np.ndarray,
    pieces: Sequence[str],
    kinds: Sequence[PieceKind],
    target_vocab_size: int,
) -> list[int]:
    """Keep required pieces, then fill by frequency and original ID."""
    if frequencies.size != len(pieces) or len(pieces) != len(kinds):
        raise ValueError("frequency and vocabulary sizes differ")
    excluded = {index for index, piece in enumerate(pieces) if _UNUSED.fullmatch(piece)}
    forced = {
        index for index, (piece, kind) in enumerate(zip(pieces, kinds)) if _is_forced(piece, kind)
    }
    if len(forced) > target_vocab_size:
        raise ValueError("forced pieces exceed target vocabulary size")
    candidates = (
        index
        for index in range(len(pieces))
        if index not in forced and index not in excluded
    )
    ranked = sorted(candidates, key=lambda index: (-int(frequencies[index]), index))
    selected = sorted(forced | set(ranked[: target_vocab_size - len(forced)]))
    if len(selected) != target_vocab_size:
        raise ValueError("not enough eligible pieces to fill target vocabulary")
    return selected


def striped_row_group_order(row_group_counts: Sequence[int]) -> Iterable[tuple[int, int]]:
    """Visit each shard in a row-group stripe before advancing the stripe."""
    if any(count < 0 for count in row_group_counts):
        raise ValueError("row-group counts must be non-negative")
    for row_group_index in range(max(row_group_counts, default=0)):
        for shard_index, count in enumerate(row_group_counts):
            if row_group_index < count:
                yield shard_index, row_group_index


def build_reduced_model_proto(
    original: sentencepiece_model_pb2.ModelProto,
    selected_gemma_ids: Sequence[int],
) -> sentencepiece_model_pb2.ModelProto:
    """Copy a SentencePiece model with dense IDs for selected Gemma pieces."""
    selected = list(selected_gemma_ids)
    if selected != sorted(set(selected)) or not selected or selected[-1] >= len(original.pieces):
        raise ValueError("selected Gemma IDs must be unique, sorted, and in range")
    old_to_new = {old: new for new, old in enumerate(selected)}
    reduced = sentencepiece_model_pb2.ModelProto()
    reduced.CopyFrom(original)
    del reduced.pieces[:]
    for old_id in selected:
        reduced.pieces.add().CopyFrom(original.pieces[old_id])
    reduced.trainer_spec.vocab_size = len(selected)
    for field in ("unk_id", "bos_id", "eos_id", "pad_id"):
        old_id = getattr(original.trainer_spec, field)
        if old_id >= 0:
            if old_id not in old_to_new:
                raise ValueError(f"selected vocabulary omits {field}={old_id}")
            setattr(reduced.trainer_spec, field, old_to_new[old_id])
    return reduced


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _discover_shards(corpus_root: Path) -> list[Path]:
    data_dir = corpus_root / "data"
    expected = [f"train-{index:05d}-of-00085.parquet" for index in range(85)]
    actual = sorted(path.name for path in data_dir.glob("train-*-of-00085.parquet"))
    if actual != expected:
        raise RuntimeError(f"expected the exact 85-shard corpus at {data_dir}")
    return [data_dir / name for name in expected]


def _load_gemma_model(path: Path) -> sentencepiece_model_pb2.ModelProto:
    if not path.is_file():
        raise FileNotFoundError(f"Gemma tokenizer not found: {path}")
    model = sentencepiece_model_pb2.ModelProto()
    model.ParseFromString(path.read_bytes())
    special_ids = (
        model.trainer_spec.pad_id,
        model.trainer_spec.eos_id,
        model.trainer_spec.bos_id,
        model.trainer_spec.unk_id,
    )
    if len(model.pieces) != EXPECTED_GEMMA_VOCAB_SIZE or special_ids != (0, 1, 2, 3):
        raise RuntimeError("unexpected Gemma tokenizer vocabulary or special IDs")
    if not model.trainer_spec.byte_fallback:
        raise RuntimeError("Gemma tokenizer byte fallback is disabled")
    return model


def collect_frequencies(
    *,
    shards: Sequence[Path],
    tokenizer: spm.SentencePieceProcessor,
    source_quotas: Mapping[str, int],
    threads: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Run the deterministic CPU frequency scan."""
    if threads <= 0 or tokenizer.vocab_size() != EXPECTED_GEMMA_VOCAB_SIZE:
        raise RuntimeError("invalid thread count or Gemma tokenizer vocabulary")
    files = [pq.ParquetFile(path) for path in shards]
    for path, parquet_file in zip(shards, files):
        schema = parquet_file.schema_arrow
        if schema.names != ["text", "source"] or any(
            schema.field(name).type != pa.string() for name in ("text", "source")
        ):
            raise RuntimeError(f"unexpected parquet schema: {path}")

    remaining = dict(source_quotas)
    frequencies = np.zeros(tokenizer.vocab_size(), dtype=np.int64)
    accepted = documents = row_groups = 0
    started = time.monotonic()
    next_progress = 10_000_000
    counts = [parquet_file.num_row_groups for parquet_file in files]
    for shard_index, row_group_index in striped_row_group_order(counts):
        table = files[shard_index].read_row_group(row_group_index, columns=["text", "source"])
        texts = table["text"].to_pylist()
        sources = table["source"].to_pylist()
        row_groups += 1
        active_texts: list[str] = []
        active_sources: list[str] = []
        for text, source in zip(texts, sources):
            if not isinstance(text, str) or not isinstance(source, str) or source not in remaining:
                raise RuntimeError("null text or unexpected corpus source")
            if remaining[source]:
                active_texts.append(text)
                active_sources.append(source)
        documents += len(active_texts)
        if active_texts:
            token_ids = tokenizer.encode(
                active_texts,
                out_type=int,
                add_bos=False,
                add_eos=False,
                num_threads=threads,
            )
            accepted += consume_token_batch(
                token_ids_batch=token_ids,
                sources=active_sources,
                remaining=remaining,
                frequencies=frequencies,
            )
        if accepted >= next_progress:
            elapsed = time.monotonic() - started
            print(f"[tokenizer-reduction] {accepted:,} tokens, {accepted / elapsed:,.0f} token/s", flush=True)
            next_progress += 10_000_000
        if not any(remaining.values()):
            break

    expected = sum(source_quotas.values())
    if any(remaining.values()) or accepted != expected or frequencies.sum() != expected:
        raise RuntimeError(f"frequency scan failed exact quotas: remaining={remaining}")
    elapsed = time.monotonic() - started
    return frequencies, {
        "accepted_tokens": accepted,
        "documents_tokenized": documents,
        "row_groups_read": row_groups,
        "elapsed_seconds": elapsed,
        "throughput_tokens_per_second": accepted / elapsed,
    }


def _load_prompts(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        prompts = [json.loads(line).get("prompt") for line in handle]
    if not prompts or any(not isinstance(prompt, str) or not prompt for prompt in prompts):
        raise RuntimeError(f"invalid evaluation prompts: {path}")
    return prompts


def _evaluate(
    original: spm.SentencePieceProcessor,
    reduced_path: Path,
    new_to_gemma: np.ndarray,
    kinds: Sequence[PieceKind],
    prompts: Sequence[str],
) -> dict[str, float | int]:
    reduced = spm.SentencePieceProcessor(model_file=str(reduced_path))
    chars = byte_count = tokens = byte_tokens = 0
    for prompt in prompts:
        student_ids = reduced.encode(prompt, out_type=int, add_bos=False, add_eos=False)
        mapped = new_to_gemma[np.asarray(student_ids, dtype=np.int64)].tolist()
        if reduced.decode(student_ids) != original.decode(mapped):
            raise RuntimeError("student and mapped Gemma decode differ")
        if any(
            reduced.id_to_piece(sid) != original.id_to_piece(gid)
            for sid, gid in zip(student_ids, mapped)
        ):
            raise RuntimeError("student and mapped Gemma pieces differ")
        chars += len(prompt)
        byte_count += len(prompt.encode("utf-8"))
        tokens += len(student_ids)
        byte_tokens += sum(kinds[gemma_id] == PieceKind.BYTE for gemma_id in mapped)
    return {
        "prompt_count": len(prompts),
        "student_tokens": tokens,
        "chars_per_token": chars / tokens,
        "bytes_per_token": byte_count / tokens,
        "byte_fallback_tokens": byte_tokens,
        "byte_fallback_rate": byte_tokens / tokens,
    }


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_artifacts(
    *,
    output_dir: Path,
    original_model: sentencepiece_model_pb2.ModelProto,
    original_tokenizer: spm.SentencePieceProcessor,
    original_kinds: Sequence[PieceKind],
    selected_gemma_ids: Sequence[int],
    prompts: Sequence[str],
    report: MutableMapping[str, object],
) -> None:
    """Atomically publish the five tokenizer artifacts."""
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent))
    try:
        new_to_gemma = np.asarray(selected_gemma_ids, dtype=np.int32)
        gemma_to_new = np.full(len(original_model.pieces), -1, dtype=np.int32)
        gemma_to_new[new_to_gemma] = np.arange(len(new_to_gemma), dtype=np.int32)
        reduced = build_reduced_model_proto(original_model, selected_gemma_ids)
        model_path = temporary / "tokenizer.model"
        model_path.write_bytes(reduced.SerializeToString())
        np.save(temporary / "new_to_gemma.npy", new_to_gemma, allow_pickle=False)
        (temporary / "gemma_to_new.json").write_text(
            json.dumps(gemma_to_new.tolist(), separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        _write_json(
            temporary / "tokenizer_config.json",
            {
                "type": "sentencepiece",
                "vocab_size": TARGET_VOCAB_SIZE,
                "model_file": "tokenizer.model",
                "new_to_gemma_file": "new_to_gemma.npy",
                "gemma_to_new_file": "gemma_to_new.json",
                "add_bos": False,
                "add_eos": False,
                "pad_token_id": reduced.trainer_spec.pad_id,
                "eos_token_id": reduced.trainer_spec.eos_id,
                "bos_token_id": reduced.trainer_spec.bos_id,
                "unk_token_id": reduced.trainer_spec.unk_id,
            },
        )
        report["evaluation"] = _evaluate(
            original_tokenizer, model_path, new_to_gemma, original_kinds, prompts
        )
        _write_json(temporary / "report.json", report)
        temporary.rename(output_dir)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def build_tokenizer(
    corpus_root: Path,
    tokenizer_path: Path,
    prompts_path: Path,
    output_dir: Path,
    threads: int,
) -> None:
    shards = _discover_shards(corpus_root)
    manifest = corpus_root / "project01_download_sha256.txt"
    if not manifest.is_file():
        raise FileNotFoundError(f"missing corpus SHA-256 manifest: {manifest}")
    model = _load_gemma_model(tokenizer_path)
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    enum = sentencepiece_model_pb2.ModelProto.SentencePiece.Type
    kinds = [PieceKind(enum.Name(piece.type)) for piece in model.pieces]
    quotas = allocate_token_quotas(TARGET_GEMMA_TOKENS, SOURCE_WEIGHTS)
    print(f"[tokenizer-reduction] CPU threads={threads}, target={TARGET_GEMMA_TOKENS:,}", flush=True)
    frequencies, stats = collect_frequencies(
        shards=shards,
        tokenizer=tokenizer,
        source_quotas=quotas,
        threads=threads,
    )
    selected = select_gemma_token_ids(
        frequencies=frequencies,
        pieces=[piece.piece for piece in model.pieces],
        kinds=kinds,
        target_vocab_size=TARGET_VOCAB_SIZE,
    )
    report: dict[str, object] = {
        "policy": SOURCE_POLICY,
        "source_weights_tenth_billions": SOURCE_WEIGHTS,
        "source_token_quotas": quotas,
        "frequency_collection": stats,
        "forced_piece_count": sum(_is_forced(model.pieces[i].piece, kinds[i]) for i in selected),
        "inputs": {
            "corpus_manifest_sha256": _sha256(manifest),
            "gemma_tokenizer_sha256": _sha256(tokenizer_path),
            "evaluation_prompts_sha256": _sha256(prompts_path),
        },
    }
    write_artifacts(
        output_dir=output_dir,
        original_model=model,
        original_tokenizer=tokenizer,
        original_kinds=kinds,
        selected_gemma_ids=selected,
        prompts=_load_prompts(prompts_path),
        report=report,
    )
    print(f"[tokenizer-reduction] wrote {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, default=CORPUS_ROOT)
    parser.add_argument("--tokenizer-model", type=Path, default=GEMMA_TOKENIZER_MODEL)
    parser.add_argument("--evaluation-prompts", type=Path, default=EVALUATION_PROMPTS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    build_tokenizer(
        args.corpus_root,
        args.tokenizer_model,
        args.evaluation_prompts,
        args.output_dir,
        args.threads,
    )


if __name__ == "__main__":
    main()
