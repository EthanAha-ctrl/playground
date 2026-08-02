#!/usr/bin/env python3
"""Fixed llama.cpp CUDA Gemma 4 teacher runtime for Project 01."""

from __future__ import annotations

import ctypes
import dataclasses
import subprocess
from os import PathLike
from pathlib import Path
from typing import NoReturn

import numpy as np
import torch

from torch_gemma4_fp16 import EMBED_DIM, NUM_LAYERS, VOCAB_SIZE


DEFAULT_MODEL_PATH = Path(
    "/mnt/s8t/lm_studio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/"
    "gemma-4-26B-A4B-it-QAT-Q4_0.gguf"
)
DEFAULT_LLAMA_CPP_CUDA_BUILD = Path("/mnt/s8t/scratch-up-llm/probes/llama_cpp_build_cuda")
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_LLAMA_CPP_DIR = REPO_ROOT / "reference" / "llama.cpp"
DEFAULT_WRAPPER_BUILD_DIR = REPO_ROOT / ".project01_build"
WRAPPER_SOURCE = Path(__file__).with_suffix(".cpp")
WRAPPER_LIBRARY_NAME = "libproject01_llama_cpp_gemma4_teacher.so"
FIXED_CXX = Path("/usr/bin/g++")
DISTILLATION_BACKEND_ERROR = (
    "Project01 hidden distillation is unavailable: the retired wrapper copied complete "
    "hidden sequences through host/NumPy memory. Implement and gate CUDA-to-CUDA hidden "
    "transport plus GPU-side PCA statistics before PCA collection or training."
)


@dataclasses.dataclass(frozen=True)
class LlamaCppBuildConfig:
    """Build/link settings for the tiny Project01 llama.cpp ctypes wrapper."""

    llama_cpp_dir: Path = DEFAULT_LLAMA_CPP_DIR
    llama_cpp_build: Path = DEFAULT_LLAMA_CPP_CUDA_BUILD
    wrapper_build_dir: Path = DEFAULT_WRAPPER_BUILD_DIR

    @property
    def build_bin_dir(self) -> Path:
        return self.llama_cpp_build / "bin"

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


def _as_path(value: str | PathLike[str] | Path) -> Path:
    return Path(value).expanduser().resolve()


def _newer_than_inputs(output: Path, inputs: tuple[Path, ...]) -> bool:
    if not output.exists():
        return False
    output_mtime = output.stat().st_mtime
    return all(output_mtime >= path.stat().st_mtime for path in inputs if path.exists())


def build_wrapper(config: LlamaCppBuildConfig | None = None, *, force: bool = False) -> Path:
    """Build the small C ABI wrapper around llama.cpp if needed."""

    config = config or LlamaCppBuildConfig()
    llama_h = config.llama_cpp_dir / "include" / "llama.h"
    llama_ext_h = config.llama_cpp_dir / "src" / "llama-ext.h"
    ggml_include = config.llama_cpp_dir / "ggml" / "include"
    libllama = config.build_bin_dir / "libllama.so"
    libggml_cuda = config.build_bin_dir / "libggml-cuda.so"
    output = config.wrapper_library

    required = (FIXED_CXX, WRAPPER_SOURCE, llama_h, llama_ext_h, libllama, libggml_cuda)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing llama.cpp wrapper build input(s): " + ", ".join(missing)
        )
    if not force and _newer_than_inputs(output, required):
        return output

    config.wrapper_build_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(FIXED_CXX),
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
    config = config or LlamaCppBuildConfig()
    required_runtime_libraries = tuple(
        config.build_bin_dir / name
        for name in (
            "libggml-base.so",
            "libggml-cpu.so",
            "libggml-cuda.so",
            "libggml.so",
            "libllama.so",
        )
    )
    missing = [str(path) for path in required_runtime_libraries if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required llama.cpp CUDA runtime library/libraries: " + ", ".join(missing)
        )
    wrapper = build_wrapper(config)
    mode = getattr(ctypes, "RTLD_GLOBAL", 0)

    for path in required_runtime_libraries:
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


class LlamaCppGemma4Teacher:
    """Fixed llama.cpp CUDA Q4 teacher used by the numeric and speed gate.

    Hidden distillation stays disabled until a CUDA-to-CUDA transport exists.
    """

    def __init__(
        self,
        model_path: str | PathLike[str] | Path = DEFAULT_MODEL_PATH,
        *,
        n_ctx: int = 2048,
        n_batch: int | None = None,
        n_ubatch: int | None = None,
        n_threads: int | None = None,
        n_threads_batch: int | None = None,
        n_gpu_layers: int = -1,
        use_mmap: bool = True,
        quiet: bool = True,
        build_config: LlamaCppBuildConfig | None = None,
    ):
        self.model_path = _as_path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Gemma4 GGUF model not found: {self.model_path}")
        self._build_config = build_config or LlamaCppBuildConfig()
        if not self._build_config.has_cuda_backend:
            raise RuntimeError(
                "Required llama.cpp CUDA backend is missing: "
                f"{self._build_config.build_bin_dir / 'libggml-cuda.so'}"
            )
        if n_gpu_layers != -1:
            raise ValueError(
                "Project01 teacher requires all model layers on CUDA; n_gpu_layers must be -1"
            )
        self._lib = _load_cdll(self._build_config)
        self._handle = ctypes.c_void_p()

        options = _TeacherOptions()
        self._lib.project01_llama_teacher_default_options(ctypes.byref(options))
        options.model_path = str(self.model_path).encode("utf-8")
        options.n_ctx = int(n_ctx)
        options.n_batch = int(n_ctx if n_batch is None else n_batch)
        options.n_ubatch = int(options.n_batch if n_ubatch is None else n_ubatch)
        options.n_threads = int(options.n_threads if n_threads is None else n_threads)
        options.n_threads_batch = int(
            options.n_threads_batch if n_threads_batch is None else n_threads_batch
        )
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

    def distillation_buffers_for_tokens(
        self,
        tokens: torch.Tensor | np.ndarray | list[int] | list[list[int]],
        loss_mask: torch.Tensor | np.ndarray | list[int] | list[bool] | None = None,
        *,
        hidden_layer_numbers: tuple[int, ...] | list[int],
        logit_token_ids: torch.Tensor | np.ndarray | list[int] | tuple[int, ...] | None = None,
        return_last_only: bool = False,
        return_final_hidden_states: bool = False,
    ) -> NoReturn:
        raise RuntimeError(DISTILLATION_BACKEND_ERROR)

    def logits_for_tokens(
        self,
        tokens: torch.Tensor | np.ndarray | list[int] | list[list[int]],
        *,
        logit_token_ids: torch.Tensor | np.ndarray | list[int] | tuple[int, ...] | None = None,
        return_last_only: bool = True,
    ) -> NoReturn:
        raise RuntimeError(
            "Project01 teacher logits are gate-only; use generation_gate_for_tokens(). "
            + DISTILLATION_BACKEND_ERROR
        )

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
