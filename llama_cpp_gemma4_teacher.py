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
FIXED_CUDA_TOOLKIT = Path("/usr/local/cuda-13.1")
DISTILLATION_BACKEND_ERROR = (
    "Project01 teacher distillation exposes hidden states only. Logits, host tensors, "
    "NumPy hidden buffers, and CPU fallback are forbidden."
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


@dataclasses.dataclass(frozen=True)
class LlamaCppGenerationResult:
    """Variable-length sampled generation payload."""

    generated_token_ids: list[int]
    stopped_on_eog: bool
    prompt_ms: float
    decode_ms: float


@dataclasses.dataclass(frozen=True)
class LlamaCppDistillationBuffers:
    """CUDA-resident teacher hidden states keyed by one-based layer number."""

    hidden_states: dict[int, torch.Tensor]


def _normalize_hidden_layer_numbers(
    hidden_layer_numbers: tuple[int, ...] | list[int],
) -> tuple[int, ...]:
    normalized = tuple(int(layer_number) for layer_number in hidden_layer_numbers)
    if not normalized:
        raise ValueError("hidden_layer_numbers must not be empty")
    seen: set[int] = set()
    for layer_number in normalized:
        if layer_number < 1 or layer_number > NUM_LAYERS:
            raise ValueError(
                f"hidden layer number must be in [1, {NUM_LAYERS}], got {layer_number}"
            )
        if layer_number in seen:
            raise ValueError(f"duplicate hidden layer number: {layer_number}")
        seen.add(layer_number)
    return normalized


def _merge_mean_m2(
    count: int,
    mean: torch.Tensor,
    m2: torch.Tensor,
    batch_count: int,
    batch_mean: torch.Tensor,
    batch_m2: torch.Tensor,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Merge two populations with the Chan parallel-variance identity."""

    if count <= 0 or batch_count <= 0:
        raise ValueError("both populations must contain at least one sample")
    total_count = count + batch_count
    delta = batch_mean - mean
    merged_mean = mean + delta * (batch_count / total_count)
    correction = torch.outer(delta, delta) * (count * batch_count / total_count)
    return total_count, merged_mean, m2 + batch_m2 + correction


class CudaHiddenPCAAccumulator:
    """Per-layer CUDA float64 mean/M2 statistics for exact hidden-state PCA."""

    def __init__(
        self,
        hidden_layer_numbers: tuple[int, ...] | list[int],
        *,
        hidden_size: int = EMBED_DIM,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.hidden_layer_numbers = _normalize_hidden_layer_numbers(hidden_layer_numbers)
        self.hidden_size = int(hidden_size)
        self.device = torch.device(device)
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if self.device.type != "cuda":
            raise ValueError("Project01 PCA statistics require a CUDA device")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Project01 PCA statistics")

        self.counts = {layer_number: 0 for layer_number in self.hidden_layer_numbers}
        self.means = {
            layer_number: torch.zeros(
                (self.hidden_size,), dtype=torch.float64, device=self.device
            )
            for layer_number in self.hidden_layer_numbers
        }
        self.m2 = {
            layer_number: torch.zeros(
                (self.hidden_size, self.hidden_size),
                dtype=torch.float64,
                device=self.device,
            )
            for layer_number in self.hidden_layer_numbers
        }

    @torch.inference_mode()
    def update(self, hidden_states: dict[int, torch.Tensor]) -> None:
        if tuple(hidden_states) != self.hidden_layer_numbers:
            raise ValueError(
                "hidden state layers/order must exactly match the PCA accumulator: "
                f"expected {self.hidden_layer_numbers}, got {tuple(hidden_states)}"
            )
        for layer_number in self.hidden_layer_numbers:
            hidden = hidden_states[layer_number]
            if hidden.device != self.device or not hidden.is_cuda:
                raise ValueError(
                    f"layer {layer_number} hidden state must be on {self.device}, got {hidden.device}"
                )
            if hidden.dtype != torch.float32:
                raise ValueError(
                    f"layer {layer_number} hidden state must be float32, got {hidden.dtype}"
                )
            if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[2] != self.hidden_size:
                raise ValueError(
                    f"layer {layer_number} hidden state must have shape [1, T, {self.hidden_size}], "
                    f"got {tuple(hidden.shape)}"
                )
            if not hidden.is_contiguous():
                raise ValueError(f"layer {layer_number} hidden state must be contiguous")

            samples = hidden.reshape(-1, self.hidden_size).to(dtype=torch.float64)
            batch_count = samples.shape[0]
            if batch_count <= 0:
                raise ValueError(f"layer {layer_number} hidden state contains no token positions")
            batch_mean = samples.mean(dim=0)
            centered = samples - batch_mean
            batch_m2 = centered.T @ centered

            count = self.counts[layer_number]
            if count == 0:
                self.counts[layer_number] = batch_count
                self.means[layer_number].copy_(batch_mean)
                self.m2[layer_number].copy_(batch_m2)
                continue
            merged_count, merged_mean, merged_m2 = _merge_mean_m2(
                count,
                self.means[layer_number],
                self.m2[layer_number],
                batch_count,
                batch_mean,
                batch_m2,
            )
            self.counts[layer_number] = merged_count
            self.means[layer_number] = merged_mean
            self.m2[layer_number] = merged_m2

    def covariance(self, layer_number: int) -> torch.Tensor:
        if layer_number not in self.counts:
            raise KeyError(f"layer {layer_number} is not tracked")
        count = self.counts[layer_number]
        if count < 2:
            raise RuntimeError(
                f"layer {layer_number} needs at least two samples, currently has {count}"
            )
        return self.m2[layer_number] / (count - 1)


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
    ggml_h = ggml_include / "ggml.h"
    ggml_backend_h = ggml_include / "ggml-backend.h"
    libllama = config.build_bin_dir / "libllama.so"
    libggml_cuda = config.build_bin_dir / "libggml-cuda.so"
    cuda_runtime_header = FIXED_CUDA_TOOLKIT / "include" / "cuda_runtime_api.h"
    cuda_runtime_library = FIXED_CUDA_TOOLKIT / "lib64" / "libcudart.so"
    output = config.wrapper_library

    required = (
        FIXED_CXX,
        WRAPPER_SOURCE,
        llama_h,
        llama_ext_h,
        ggml_h,
        ggml_backend_h,
        libllama,
        libggml_cuda,
        cuda_runtime_header,
        cuda_runtime_library,
    )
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
        "-I",
        str(FIXED_CUDA_TOOLKIT / "include"),
        str(libllama),
        str(cuda_runtime_library),
        "-Wl,-rpath," + str(config.build_bin_dir),
        "-Wl,-rpath," + str(FIXED_CUDA_TOOLKIT / "lib64"),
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
    lib.project01_llama_teacher_hidden_cuda.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int32,
    ]
    lib.project01_llama_teacher_hidden_cuda.restype = ctypes.c_int32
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
    lib.project01_llama_teacher_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_bool),
        ctypes.POINTER(_TeacherGateMetrics),
    ]
    lib.project01_llama_teacher_generate.restype = ctypes.c_int32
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


def _validate_generation_parameters(
    *,
    max_new_tokens: int,
    top_k: int,
    top_p: float,
    temperature: float,
    seed: int,
    vocab_size: int,
) -> None:
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if top_k < 1 or top_k > vocab_size:
        raise ValueError(f"top_k must be in [1, {vocab_size}], got {top_k}")
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if seed < 0 or seed > 0xFFFFFFFF:
        raise ValueError(f"seed must be an unsigned 32-bit integer, got {seed}")


class LlamaCppGemma4Teacher:
    """Fixed llama.cpp CUDA Q4 teacher for hidden distillation and runtime gates."""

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
    ) -> LlamaCppDistillationBuffers:
        if loss_mask is not None:
            raise ValueError(
                "loss_mask is unsupported: Project01 PCA consumes every packed token position"
            )
        if logit_token_ids is not None:
            raise ValueError(DISTILLATION_BACKEND_ERROR)
        if return_last_only:
            raise ValueError("return_last_only is incompatible with full-sequence hidden distillation")
        if return_final_hidden_states:
            raise ValueError(
                "request teacher layer 30 explicitly for the post-output-norm final hidden state"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Project01 teacher hidden extraction")

        token_ids = _normalize_tokens(tokens)
        layers = _normalize_hidden_layer_numbers(hidden_layer_numbers)
        cuda_device = torch.device("cuda", 0)
        hidden_states = {
            layer_number: torch.empty(
                (1, token_ids.shape[0], self.hidden_size),
                dtype=torch.float32,
                device=cuda_device,
            )
            for layer_number in layers
        }
        layer_array = np.ascontiguousarray(layers, dtype=np.int32)
        pointer_array_type = ctypes.c_void_p * len(layers)
        output_pointers = pointer_array_type(
            *(ctypes.c_void_p(hidden_states[layer_number].data_ptr()) for layer_number in layers)
        )

        rc = self._lib.project01_llama_teacher_hidden_cuda(
            self._handle,
            token_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(token_ids.shape[0]),
            layer_array.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            output_pointers,
            ctypes.c_int32(len(layers)),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))
        return LlamaCppDistillationBuffers(hidden_states=hidden_states)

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
    def generate_for_tokens(
        self,
        tokens: torch.Tensor | np.ndarray | list[int] | list[list[int]],
        *,
        max_new_tokens: int,
        top_k: int,
        top_p: float,
        temperature: float,
        seed: int,
    ) -> LlamaCppGenerationResult:
        token_ids = _normalize_tokens(tokens)
        _validate_generation_parameters(
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            seed=seed,
            vocab_size=self.vocab_size,
        )

        generated = np.empty((max_new_tokens,), dtype=np.int32)
        generated_count = ctypes.c_int32()
        stopped_on_eog = ctypes.c_bool()
        metrics = _TeacherGateMetrics()
        rc = self._lib.project01_llama_teacher_generate(
            self._handle,
            token_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(token_ids.shape[0]),
            ctypes.c_int32(max_new_tokens),
            ctypes.c_int32(top_k),
            ctypes.c_float(top_p),
            ctypes.c_float(temperature),
            ctypes.c_uint32(seed),
            generated.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(generated_count),
            ctypes.byref(stopped_on_eog),
            ctypes.byref(metrics),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))
        count = int(generated_count.value)
        if count < 1 or count > max_new_tokens:
            raise RuntimeError(
                f"llama.cpp returned invalid generated token count {count} for capacity {max_new_tokens}"
            )
        return LlamaCppGenerationResult(
            generated_token_ids=[int(token_id) for token_id in generated[:count].tolist()],
            stopped_on_eog=bool(stopped_on_eog.value),
            prompt_ms=float(metrics.prompt_ms),
            decode_ms=float(metrics.decode_ms),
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
