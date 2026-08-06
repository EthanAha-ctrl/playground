#!/usr/bin/env python3
"""Fatal GPU smoke test for vLLM W8A8 FP8 hidden-state extraction."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parent
VENV = REPO_ROOT / ".venv-vllm"
CACHE_ROOT = REPO_ROOT / "cache" / "vllm"
HF_CACHE = CACHE_ROOT / "huggingface"
RECEIPT = CACHE_ROOT / "smoke.json"
MODEL_ID = "RedHatAI/Qwen2.5-0.5B-FP8-dynamic"
MODEL_REVISION = "fb2c26b7b486f5ff9c810b225c810d826898c923"
REQUIRED_GPU = "NVIDIA RTX 6000 Ada Generation"
REQUIRED_CAPABILITY = (8, 9)
SELECTED_LAYERS = [1, 12, 24]
HIDDEN_SIZE = 896
PROMPT = "Explain why FP8 matrix multiplication can accelerate teacher inference."


def _require_mapping(value: object, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RuntimeError(f"{context} must be an object")
    return value


def validate_fp8_config(config: dict[str, object]) -> None:
    if config.get("hidden_size") != HIDDEN_SIZE:
        raise RuntimeError(
            f"checkpoint hidden_size must be {HIDDEN_SIZE}, got {config.get('hidden_size')!r}"
        )
    if config.get("num_hidden_layers") != 24:
        raise RuntimeError("checkpoint must expose exactly 24 transformer layers")
    if config.get("torch_dtype") != "bfloat16":
        raise RuntimeError("checkpoint residual/hidden dtype must be bfloat16")

    quant = _require_mapping(config.get("quantization_config"), "quantization_config")
    if quant.get("quant_method") != "compressed-tensors":
        raise RuntimeError("checkpoint must use compressed-tensors quantization")
    if quant.get("format") != "float-quantized":
        raise RuntimeError("checkpoint must use float-quantized storage")
    if quant.get("quantization_status") != "compressed":
        raise RuntimeError("checkpoint quantization must already be compressed")
    groups = _require_mapping(quant.get("config_groups"), "config_groups")
    if not groups:
        raise RuntimeError("checkpoint has no compressed-tensors config groups")

    for name, raw_group in groups.items():
        group = _require_mapping(raw_group, f"quantization group {name}")
        if "Linear" not in group.get("targets", []):
            raise RuntimeError(f"{name} does not target Linear layers")
        weights = _require_mapping(group.get("weights"), f"{name} weights")
        if (
            weights.get("num_bits") != 8
            or weights.get("type") != "float"
            or weights.get("dynamic") is not False
        ):
            raise RuntimeError(f"{name} weights are not static FP8")
        activations = _require_mapping(
            group.get("input_activations"), f"{name} input activation"
        )
        if (
            activations.get("num_bits") != 8
            or activations.get("type") != "float"
            or activations.get("dynamic") is not True
            or activations.get("strategy") != "token"
        ):
            raise RuntimeError(f"{name} input activation is not dynamic per-token FP8")


def validate_hidden_artifact(
    token_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    expected_layer_count: int,
    expected_token_ids: list[int],
) -> None:
    if token_ids.ndim != 1 or token_ids.tolist() != expected_token_ids:
        raise RuntimeError("hidden-state token IDs do not match the prompt token IDs")
    expected_shape = (len(expected_token_ids), expected_layer_count, HIDDEN_SIZE)
    if tuple(hidden_states.shape) != expected_shape:
        raise RuntimeError(
            f"hidden-state shape {tuple(hidden_states.shape)} != {expected_shape}"
        )
    if hidden_states.dtype != torch.bfloat16:
        raise RuntimeError(
            f"hidden-state dtype must be bfloat16, got {hidden_states.dtype}"
        )
    if not torch.isfinite(hidden_states).all().item():
        raise RuntimeError("hidden states contain non-finite values")


def validate_runtime_schemes(schemes: list[dict[str, str]]) -> None:
    if not schemes:
        raise RuntimeError("no compressed-tensors FP8 kernel was attached to the model")
    names = {item.get("scheme") for item in schemes}
    if "CompressedTensorsW8A16Fp8" in names:
        raise RuntimeError("fatal W8A16 fallback detected")
    unexpected = sorted(name for name in names if name != "CompressedTensorsW8A8Fp8")
    if unexpected:
        raise RuntimeError(f"unexpected quantization schemes: {unexpected}")
    for item in schemes:
        if not item.get("kernel"):
            raise RuntimeError(f"FP8 kernel missing on {item.get('module')}")
        if not item.get("weight_dtype", "").startswith("torch.float8"):
            raise RuntimeError(
                f"FP8 weights missing on {item.get('module')}: {item.get('weight_dtype')}"
            )


def inspect_worker_fp8_schemes(worker: object) -> list[dict[str, str]]:
    """Runs inside the vLLM worker through collective_rpc."""
    model_runner = getattr(worker, "model_runner", None)
    model = getattr(model_runner, "model", None)
    if model is None:
        raise RuntimeError("vLLM worker.model_runner.model is unavailable")
    result: list[dict[str, str]] = []
    for module_name, module in model.named_modules():
        scheme = getattr(module, "scheme", None)
        if scheme is None:
            continue
        scheme_name = type(scheme).__name__
        if not scheme_name.startswith("CompressedTensors"):
            continue
        kernel = getattr(scheme, "fp8_linear", None)
        weight = getattr(module, "weight", None)
        result.append(
            {
                "module": module_name,
                "scheme": scheme_name,
                "kernel": type(kernel).__name__ if kernel is not None else "",
                "weight_dtype": str(getattr(weight, "dtype", "")),
            }
        )
    return result


class Fp8InspectionWorkerExtension:
    """Safe string-addressable worker RPC used without pickle serialization."""

    def inspect_fp8_schemes(self) -> list[dict[str, str]]:
        return inspect_worker_fp8_schemes(self)


def build_engine_kwargs(model_path: str, hidden_path: str) -> dict[str, object]:
    """Build only arguments accepted by the pinned vLLM 0.26.0 LLM API."""
    return {
        "model": model_path,
        "tokenizer": model_path,
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "max_model_len": 512,
        "max_num_seqs": 1,
        "gpu_memory_utilization": 0.50,
        "cpu_offload_gb": 0,
        "enforce_eager": True,
        "enable_chunked_prefill": False,
        "disable_log_stats": True,
        "trust_remote_code": False,
        "worker_extension_cls": (
            "smoke_vllm_fp8_hidden.Fp8InspectionWorkerExtension"
        ),
        "speculative_config": {
            "method": "extract_hidden_states",
            "num_speculative_tokens": 1,
            "draft_model_config": {
                "hf_config": {
                    "eagle_aux_hidden_state_layer_ids": SELECTED_LAYERS,
                },
            },
        },
        "kv_transfer_config": {
            "kv_connector": "ExampleHiddenStatesConnector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {
                "shared_storage_path": hidden_path,
                "allow_custom_save_path": False,
            },
        },
    }


def required_process_environment() -> dict[str, str]:
    # FlashInfer's sampling JIT requires a CUDA-supported host compiler.  The
    # host has GCC 16 while CUDA 13.1 supports GCC <=15, so select vLLM's own
    # PyTorch sampler explicitly.  This does not affect the FP8 linear backend.
    return {"VLLM_USE_FLASHINFER_SAMPLER": "0"}


def _configure_process_environment() -> dict[str, str]:
    required = required_process_environment()
    for name, value in required.items():
        existing = os.environ.get(name)
        if existing not in (None, value):
            raise RuntimeError(
                f"conflicting process environment: {name}={existing!r}, "
                f"required {value!r}"
            )
        os.environ[name] = value
        print(f"CONFIG: {name}={value}", flush=True)
    return required


def _require_runtime() -> dict[str, object]:
    if Path(sys.prefix).resolve() != VENV.resolve():
        raise RuntimeError(
            f"run with {VENV / 'bin' / 'python'}; current prefix is {sys.prefix}"
        )
    import vllm

    if vllm.__version__ != "0.26.0":
        raise RuntimeError(f"vLLM must be 0.26.0, got {vllm.__version__}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; CPU execution is forbidden")
    device_name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    if device_name != REQUIRED_GPU:
        raise RuntimeError(f"required GPU is {REQUIRED_GPU}, got {device_name}")
    if capability != REQUIRED_CAPABILITY:
        raise RuntimeError(
            f"required compute capability is {REQUIRED_CAPABILITY}, got {capability}"
        )
    return {
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "device_name": device_name,
        "compute_capability": list(capability),
    }


def _download_checkpoint() -> Path:
    from huggingface_hub import snapshot_download

    HF_CACHE.mkdir(parents=True, exist_ok=True)
    snapshot = Path(
        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            cache_dir=HF_CACHE,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.model",
                "merges.txt",
                "tokenizer*",
                "vocab*",
            ],
        )
    )
    if snapshot.name != MODEL_REVISION:
        raise RuntimeError(
            f"Hugging Face snapshot is not pinned revision {MODEL_REVISION}: {snapshot}"
        )
    config_path = snapshot / "config.json"
    if not config_path.is_file():
        raise RuntimeError(f"checkpoint config is missing: {config_path}")
    with config_path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    validate_fp8_config(config)
    return snapshot


def _run_once(
    llm: object,
    sampling_params: object,
    expected_token_ids: list[int],
    connector: object,
) -> dict[str, object]:
    started = time.perf_counter()
    outputs = llm.generate(  # type: ignore[attr-defined]
        [{"prompt_token_ids": expected_token_ids}], sampling_params, use_tqdm=False
    )
    elapsed = time.perf_counter() - started
    if len(outputs) != 1:
        raise RuntimeError(f"expected one vLLM output, got {len(outputs)}")
    output = outputs[0]
    if list(output.prompt_token_ids) != expected_token_ids:
        raise RuntimeError("vLLM output prompt token IDs changed")
    if len(output.outputs) != 1 or len(output.outputs[0].token_ids) != 1:
        raise RuntimeError("vLLM did not execute exactly one decode token")
    params = output.kv_transfer_params
    if not isinstance(params, dict):
        raise RuntimeError("vLLM output has no hidden-state transfer metadata")
    hidden_path = params.get("hidden_states_path")
    if not isinstance(hidden_path, str):
        raise RuntimeError("vLLM output has no hidden_states_path")
    artifact = connector.load_hidden_states(hidden_path)  # type: ignore[attr-defined]
    try:
        token_ids = artifact.get("token_ids")
        hidden_states = artifact.get("hidden_states")
        if not isinstance(token_ids, torch.Tensor):
            raise RuntimeError("hidden-state artifact token_ids is not a tensor")
        if not isinstance(hidden_states, torch.Tensor):
            raise RuntimeError("hidden-state artifact hidden_states is not a tensor")
        validate_hidden_artifact(
            token_ids,
            hidden_states,
            expected_layer_count=len(SELECTED_LAYERS),
            expected_token_ids=expected_token_ids,
        )
        return {
            "prompt_tokens": len(expected_token_ids),
            "generated_tokens": len(output.outputs[0].token_ids),
            "hidden_shape": list(hidden_states.shape),
            "hidden_dtype": str(hidden_states.dtype),
            "finite": True,
            "elapsed_seconds": elapsed,
        }
    finally:
        connector.cleanup_hidden_states(hidden_path)  # type: ignore[attr-defined]


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    process_environment = _configure_process_environment()
    runtime = _require_runtime()
    snapshot = _download_checkpoint()

    from vllm import LLM, SamplingParams
    from vllm.distributed.kv_transfer.kv_connector.v1 import (
        example_hidden_states_connector,
    )

    with tempfile.TemporaryDirectory(prefix="vllm-hidden-", dir=CACHE_ROOT) as hidden_dir:
        load_started = time.perf_counter()
        llm = LLM(**build_engine_kwargs(str(snapshot), hidden_dir))
        load_seconds = time.perf_counter() - load_started

        worker_results = llm.collective_rpc("inspect_fp8_schemes")
        if len(worker_results) != 1 or not isinstance(worker_results[0], list):
            raise RuntimeError(f"unexpected collective_rpc result: {worker_results!r}")
        schemes = worker_results[0]
        validate_runtime_schemes(schemes)

        tokenizer = llm.get_tokenizer()
        expected_token_ids = tokenizer.encode(PROMPT, add_special_tokens=False)
        if not expected_token_ids:
            raise RuntimeError("smoke prompt tokenization produced no tokens")
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=1,
            seed=1234,
        )
        runs = [
            _run_once(
                llm,
                sampling_params,
                expected_token_ids,
                example_hidden_states_connector,
            )
            for _ in range(2)
        ]
        if runs[0]["hidden_shape"] != runs[1]["hidden_shape"]:
            raise RuntimeError("repeated hidden-state extraction changed shape")

        scheme_counts = Counter(item["scheme"] for item in schemes)
        kernel_counts = Counter(item["kernel"] for item in schemes)
        receipt: dict[str, object] = {
            "status": "pass",
            "runtime": runtime,
            "model": {
                "id": MODEL_ID,
                "revision": MODEL_REVISION,
                "local_snapshot": str(snapshot),
                "quantization": "compressed-tensors W8A8 FP8 dynamic per-token",
                "residual_dtype": "bfloat16",
            },
            "engine": {
                "device": "cuda",
                "cpu_offload_gb": 0,
                "chunked_prefill": False,
                "enforce_eager": True,
                "process_environment": process_environment,
                "sampler": "pytorch-native",
                "selected_layers": SELECTED_LAYERS,
                "load_seconds": load_seconds,
            },
            "fp8_runtime": {
                "scheme_counts": dict(scheme_counts),
                "kernel_counts": dict(kernel_counts),
                "module_count": len(schemes),
                "sample_modules": schemes[:8],
                "w8a16_fallback": False,
            },
            "runs": runs,
        }
        _write_json_atomic(RECEIPT, receipt)
        print(
            "PASS: CUDA W8A8 FP8 inference and selected-layer BF16 hidden-state "
            f"extraction verified; receipt: {RECEIPT}"
        )


if __name__ == "__main__":
    main()
