#!/usr/bin/env python3
"""llama.cpp-backed Gemma 4 teacher buffers for Project 01 distillation."""

from __future__ import annotations

import ctypes
import dataclasses
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from torch_gemma4_fp16 import (
        EMBED_DIM,
        NUM_LAYERS,
        VOCAB_SIZE,
        TorchGemma4DistillationBuffers,
    )
except ModuleNotFoundError:
    from scripts.project01.torch_gemma4_fp16 import (
        EMBED_DIM,
        NUM_LAYERS,
        VOCAB_SIZE,
        TorchGemma4DistillationBuffers,
    )


DEFAULT_MODEL_PATH = Path(
    "/mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/"
    "gemma-4-26B-A4B-it-QAT-Q4_0.gguf"
)
DEFAULT_LLAMA_CPP_CPU_BUILD = Path("/mnt/s8t/scratch-up-llm/probes/llama_cpp_build_cpu")
DEFAULT_LLAMA_CPP_CUDA_BUILD = Path("/mnt/s8t/scratch-up-llm/probes/llama_cpp_build_cuda")


def _select_default_llama_cpp_build() -> Path:
    cuda_lib = DEFAULT_LLAMA_CPP_CUDA_BUILD / "bin" / "libggml-cuda.so"
    return DEFAULT_LLAMA_CPP_CUDA_BUILD if cuda_lib.exists() else DEFAULT_LLAMA_CPP_CPU_BUILD


DEFAULT_LLAMA_CPP_BUILD = _select_default_llama_cpp_build()
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LLAMA_CPP_DIR = REPO_ROOT / "reference" / "llama.cpp"
DEFAULT_WRAPPER_BUILD_DIR = REPO_ROOT / ".project01_build"
WRAPPER_SOURCE = Path(__file__).with_suffix(".cpp")
WRAPPER_LIBRARY_NAME = "libproject01_llama_cpp_gemma4_teacher.so"


@dataclasses.dataclass(frozen=True)
class LlamaCppBuildConfig:
    """Build/link settings for the tiny Project01 llama.cpp ctypes wrapper."""

    llama_cpp_dir: Path = DEFAULT_LLAMA_CPP_DIR
    llama_cpp_build: Path = DEFAULT_LLAMA_CPP_BUILD
    wrapper_build_dir: Path = DEFAULT_WRAPPER_BUILD_DIR
    cxx: str = "g++"

    @classmethod
    def from_env(cls) -> "LlamaCppBuildConfig":
        return cls(
            llama_cpp_dir=Path(os.environ.get("PROJECT01_LLAMA_CPP_DIR", DEFAULT_LLAMA_CPP_DIR)),
            llama_cpp_build=Path(
                os.environ.get("PROJECT01_LLAMA_CPP_BUILD", DEFAULT_LLAMA_CPP_BUILD)
            ),
            wrapper_build_dir=Path(
                os.environ.get("PROJECT01_LLAMA_CPP_WRAPPER_BUILD_DIR", DEFAULT_WRAPPER_BUILD_DIR)
            ),
            cxx=os.environ.get("CXX", "g++"),
        )

    @property
    def build_bin_dir(self) -> Path:
        bin_dir = self.llama_cpp_build / "bin"
        return bin_dir if bin_dir.exists() else self.llama_cpp_build

    @property
    def wrapper_library(self) -> Path:
        return self.wrapper_build_dir / WRAPPER_LIBRARY_NAME

    @property
    def has_cuda_backend(self) -> bool:
        return (self.build_bin_dir / "libggml-cuda.so").exists()


class _TeacherOptions(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("n_ctx", ctypes.c_int32),
        ("n_batch", ctypes.c_int32),
        ("n_ubatch", ctypes.c_int32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("n_gpu_layers", ctypes.c_int32),
        ("use_mmap", ctypes.c_bool),
        ("quiet", ctypes.c_bool),
    ]


class _TeacherInfo(ctypes.Structure):
    _fields_ = [
        ("hidden_size", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("n_layers", ctypes.c_int32),
    ]


class _TeacherGateMetrics(ctypes.Structure):
    _fields_ = [
        ("prompt_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("prompt_tokens_per_second", ctypes.c_double),
        ("decode_tokens_per_second", ctypes.c_double),
        ("prompt_tokens", ctypes.c_int32),
        ("decode_tokens", ctypes.c_int32),
    ]


@dataclasses.dataclass(frozen=True)
class LlamaCppGenerationGateResult:
    """Deterministic llama.cpp CUDA gate payload."""

    prompt_token_ids: list[int]
    top_token_ids: list[int]
    top_logits: list[float]
    generated_token_ids: list[int]
    prompt_ms: float
    decode_ms: float
    prompt_tokens_per_second: float
    decode_tokens_per_second: float


def _as_path(value: str | os.PathLike[str] | Path) -> Path:
    return Path(value).expanduser().resolve()


def _newer_than_inputs(output: Path, inputs: tuple[Path, ...]) -> bool:
    if not output.exists():
        return False
    output_mtime = output.stat().st_mtime
    return all(output_mtime >= path.stat().st_mtime for path in inputs if path.exists())


def build_wrapper(config: LlamaCppBuildConfig | None = None, *, force: bool = False) -> Path:
    """Build the small C ABI wrapper around llama.cpp if needed."""

    config = config or LlamaCppBuildConfig.from_env()
    llama_h = config.llama_cpp_dir / "include" / "llama.h"
    llama_ext_h = config.llama_cpp_dir / "src" / "llama-ext.h"
    ggml_include = config.llama_cpp_dir / "ggml" / "include"
    libllama = config.build_bin_dir / "libllama.so"
    output = config.wrapper_library

    required = (WRAPPER_SOURCE, llama_h, llama_ext_h, libllama)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing llama.cpp wrapper build input(s): " + ", ".join(missing)
        )
    if not force and _newer_than_inputs(output, required):
        return output

    config.wrapper_build_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        config.cxx,
        "-std=c++17",
        "-O2",
        "-fPIC",
        "-shared",
        str(WRAPPER_SOURCE),
        "-o",
        str(output),
        "-I",
        str(config.llama_cpp_dir / "include"),
        "-I",
        str(config.llama_cpp_dir / "src"),
        "-I",
        str(ggml_include),
        str(libllama),
        "-Wl,-rpath," + str(config.build_bin_dir),
    ]
    subprocess.run(cmd, check=True)
    return output


def _load_cdll(config: LlamaCppBuildConfig | None = None) -> ctypes.CDLL:
    config = config or LlamaCppBuildConfig.from_env()
    wrapper = build_wrapper(config)
    mode = getattr(ctypes, "RTLD_GLOBAL", 0)

    for name in (
        "libggml-base.so",
        "libggml-cpu.so",
        "libggml-cuda.so",
        "libggml.so",
        "libllama.so",
    ):
        path = config.build_bin_dir / name
        if path.exists():
            ctypes.CDLL(str(path), mode=mode)

    lib = ctypes.CDLL(str(wrapper), mode=mode)
    lib.project01_llama_teacher_default_options.argtypes = [
        ctypes.POINTER(_TeacherOptions),
    ]
    lib.project01_llama_teacher_default_options.restype = None
    lib.project01_llama_teacher_last_error.argtypes = []
    lib.project01_llama_teacher_last_error.restype = ctypes.c_char_p
    lib.project01_llama_teacher_create.argtypes = [
        ctypes.POINTER(_TeacherOptions),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_TeacherInfo),
    ]
    lib.project01_llama_teacher_create.restype = ctypes.c_int32
    lib.project01_llama_teacher_free.argtypes = [ctypes.c_void_p]
    lib.project01_llama_teacher_free.restype = None
    lib.project01_llama_teacher_distillation_prefill.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.project01_llama_teacher_distillation_prefill.restype = ctypes.c_int32
    lib.project01_llama_teacher_generation_gate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(_TeacherGateMetrics),
    ]
    lib.project01_llama_teacher_generation_gate.restype = ctypes.c_int32
    return lib


def _last_error(lib: ctypes.CDLL) -> str:
    raw = lib.project01_llama_teacher_last_error()
    return raw.decode("utf-8", errors="replace") if raw else "unknown llama.cpp wrapper error"


def _normalize_tokens(tokens: torch.Tensor | np.ndarray | list[int] | list[list[int]]) -> np.ndarray:
    if isinstance(tokens, torch.Tensor):
        arr = tokens.detach().cpu().numpy()
    else:
        arr = np.asarray(tokens)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"tokens must be 1D or 2D [B, T], got shape {arr.shape}")
    if arr.shape[0] != 1:
        raise NotImplementedError("llama.cpp Project01 teacher currently supports batch size 1")
    if arr.shape[1] == 0:
        raise ValueError("tokens must not be empty")
    return np.ascontiguousarray(arr[0], dtype=np.int32)


def _validate_loss_mask(loss_mask: Any, seq_len: int) -> None:
    if loss_mask is None:
        return
    if isinstance(loss_mask, torch.Tensor):
        arr = loss_mask.detach().cpu().numpy()
    else:
        arr = np.asarray(loss_mask)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 1 or arr.shape[0] != seq_len:
        raise ValueError(f"loss_mask must have shape [T] or [1, T], got {arr.shape}")


def _normalize_hidden_layers(hidden_layer_numbers: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    if hidden_layer_numbers is None:
        raise ValueError("hidden_layer_numbers must be provided")
    normalized = tuple(int(layer) for layer in hidden_layer_numbers)
    if not normalized:
        raise ValueError("hidden_layer_numbers must not be empty")
    seen: set[int] = set()
    for layer in normalized:
        if layer < 1 or layer > NUM_LAYERS:
            raise ValueError(f"hidden layer number must be in [1, {NUM_LAYERS}], got {layer}")
        if layer in seen:
            raise ValueError(f"duplicate hidden layer number: {layer}")
        seen.add(layer)
    return normalized


def _normalize_logit_token_ids(logit_token_ids: torch.Tensor | np.ndarray | list[int] | tuple[int, ...] | None) -> np.ndarray:
    if logit_token_ids is None:
        arr = np.arange(VOCAB_SIZE, dtype=np.int32)
    elif isinstance(logit_token_ids, torch.Tensor):
        arr = logit_token_ids.detach().cpu().numpy()
    else:
        arr = np.asarray(logit_token_ids)
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    if arr.ndim != 1:
        raise ValueError(f"logit_token_ids must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("logit_token_ids must not be empty")
    min_id = int(arr.min())
    max_id = int(arr.max())
    if min_id < 0 or max_id >= VOCAB_SIZE:
        raise ValueError(f"logit_token_ids out of range: min={min_id}, max={max_id}")
    return arr


class LlamaCppGemma4Teacher:
    """Minimal llama.cpp Gemma4 Q4 teacher for Project01 distillation extraction.

    The backend is intentionally prefill-only and batch-size-1-first. `loss_mask`
    is accepted for pipeline parity and shape validation; returned buffers keep
    the current Project01 full-block shape so downstream losses can apply the
    mask consistently.
    """

    def __init__(
        self,
        model_path: str | os.PathLike[str] | Path = DEFAULT_MODEL_PATH,
        *,
        n_ctx: int = 2048,
        n_batch: int | None = None,
        n_ubatch: int | None = None,
        n_threads: int | None = None,
        n_threads_batch: int | None = None,
        n_gpu_layers: int | None = None,
        use_mmap: bool = True,
        quiet: bool = True,
        build_config: LlamaCppBuildConfig | None = None,
        output_device: torch.device | str = "cpu",
    ):
        self.model_path = _as_path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Gemma4 GGUF model not found: {self.model_path}")
        self.output_device = torch.device(output_device)
        self._build_config = build_config or LlamaCppBuildConfig.from_env()
        self._lib = _load_cdll(self._build_config)
        self._handle = ctypes.c_void_p()

        if n_gpu_layers is None:
            env_n_gpu_layers = os.environ.get("PROJECT01_LLAMA_CPP_N_GPU_LAYERS")
            n_gpu_layers = (
                int(env_n_gpu_layers)
                if env_n_gpu_layers is not None
                else (-1 if self._build_config.has_cuda_backend else 0)
            )

        options = _TeacherOptions()
        self._lib.project01_llama_teacher_default_options(ctypes.byref(options))
        options.model_path = str(self.model_path).encode("utf-8")
        options.n_ctx = int(n_ctx)
        options.n_batch = int(n_batch or n_ctx)
        options.n_ubatch = int(n_ubatch or options.n_batch)
        options.n_threads = int(n_threads or options.n_threads)
        options.n_threads_batch = int(n_threads_batch or options.n_threads_batch)
        options.n_gpu_layers = int(n_gpu_layers)
        options.use_mmap = bool(use_mmap)
        options.quiet = bool(quiet)

        info = _TeacherInfo()
        rc = self._lib.project01_llama_teacher_create(
            ctypes.byref(options),
            ctypes.byref(self._handle),
            ctypes.byref(info),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))

        self.hidden_size = int(info.hidden_size)
        self.vocab_size = int(info.vocab_size)
        self.num_layers = int(info.n_layers)
        if self.hidden_size != EMBED_DIM or self.vocab_size != VOCAB_SIZE or self.num_layers != NUM_LAYERS:
            self.close()
            raise RuntimeError(
                "loaded model metadata does not match Project01 Gemma4 expectations: "
                f"hidden={self.hidden_size}, vocab={self.vocab_size}, layers={self.num_layers}"
            )

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.project01_llama_teacher_free(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "LlamaCppGemma4Teacher":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @torch.inference_mode()
    def distillation_buffers_for_tokens(
        self,
        tokens: torch.Tensor | np.ndarray | list[int] | list[list[int]],
        loss_mask: torch.Tensor | np.ndarray | list[int] | list[bool] | None = None,
        *,
        hidden_layer_numbers: tuple[int, ...] | list[int],
        logit_token_ids: torch.Tensor | np.ndarray | list[int] | tuple[int, ...] | None = None,
        return_last_only: bool = False,
        return_final_hidden_states: bool = False,
    ) -> TorchGemma4DistillationBuffers:
        token_ids = _normalize_tokens(tokens)
        _validate_loss_mask(loss_mask, int(token_ids.shape[0]))
        requested_layers = _normalize_hidden_layers(hidden_layer_numbers)
        capture_layers = list(requested_layers)
        if return_final_hidden_states and NUM_LAYERS not in capture_layers:
            capture_layers.append(NUM_LAYERS)
        capture_layers_tuple = tuple(capture_layers)
        logit_ids = _normalize_logit_token_ids(logit_token_ids)

        hidden_np = np.empty(
            (len(capture_layers_tuple), token_ids.shape[0], EMBED_DIM),
            dtype=np.float32,
        )
        logits_np = np.empty((token_ids.shape[0], logit_ids.shape[0]), dtype=np.float32)

        rc = self._lib.project01_llama_teacher_distillation_prefill(
            self._handle,
            token_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(token_ids.shape[0]),
            np.asarray(capture_layers_tuple, dtype=np.int32).ctypes.data_as(
                ctypes.POINTER(ctypes.c_int32)
            ),
            ctypes.c_int32(len(capture_layers_tuple)),
            logit_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(logit_ids.shape[0]),
            hidden_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            logits_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))

        layer_to_idx = {layer: idx for idx, layer in enumerate(capture_layers_tuple)}
        hidden_states = {
            layer: torch.from_numpy(hidden_np[layer_to_idx[layer]])
            .unsqueeze(0)
            .to(self.output_device)
            for layer in requested_layers
        }
        final_hidden_states = None
        if return_final_hidden_states:
            final_hidden_states = (
                torch.from_numpy(hidden_np[layer_to_idx[NUM_LAYERS]])
                .unsqueeze(0)
                .to(self.output_device)
            )

        logits = torch.from_numpy(logits_np).to(self.output_device)
        if return_last_only:
            logits = logits[-1:, :]
        else:
            logits = logits.unsqueeze(0)

        return TorchGemma4DistillationBuffers(
            logits=logits,
            hidden_states=hidden_states,
            final_hidden_states=final_hidden_states,
        )

    @torch.inference_mode()
    def logits_for_tokens(
        self,
        tokens: torch.Tensor | np.ndarray | list[int] | list[list[int]],
        *,
        logit_token_ids: torch.Tensor | np.ndarray | list[int] | tuple[int, ...] | None = None,
        return_last_only: bool = True,
    ) -> torch.Tensor:
        buffers = self.distillation_buffers_for_tokens(
            tokens,
            hidden_layer_numbers=(NUM_LAYERS,),
            logit_token_ids=logit_token_ids,
            return_last_only=return_last_only,
        )
        return buffers.logits

    @torch.inference_mode()
    def generation_gate_for_tokens(
        self,
        tokens: torch.Tensor | np.ndarray | list[int] | list[list[int]],
        *,
        max_new_tokens: int = 100,
        top_k: int = 20,
    ) -> LlamaCppGenerationGateResult:
        token_ids = _normalize_tokens(tokens)
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if top_k <= 0 or top_k > self.vocab_size:
            raise ValueError(f"top_k must be in [1, {self.vocab_size}], got {top_k}")

        top_token_ids = np.empty((top_k,), dtype=np.int32)
        top_logits = np.empty((top_k,), dtype=np.float32)
        generated_token_ids = np.empty((max_new_tokens,), dtype=np.int32)
        metrics = _TeacherGateMetrics()

        rc = self._lib.project01_llama_teacher_generation_gate(
            self._handle,
            token_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(token_ids.shape[0]),
            ctypes.c_int32(max_new_tokens),
            ctypes.c_int32(top_k),
            top_token_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            top_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            generated_token_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(metrics),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))

        return LlamaCppGenerationGateResult(
            prompt_token_ids=[int(token_id) for token_id in token_ids.tolist()],
            top_token_ids=[int(token_id) for token_id in top_token_ids.tolist()],
            top_logits=[float(value) for value in top_logits.tolist()],
            generated_token_ids=[int(token_id) for token_id in generated_token_ids.tolist()],
            prompt_ms=float(metrics.prompt_ms),
            decode_ms=float(metrics.decode_ms),
            prompt_tokens_per_second=float(metrics.prompt_tokens_per_second),
            decode_tokens_per_second=float(metrics.decode_tokens_per_second),
        )
