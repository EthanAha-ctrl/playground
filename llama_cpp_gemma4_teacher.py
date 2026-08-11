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
DEFAULT_N_BATCH_LIMIT = 4096
DEFAULT_N_UBATCH_LIMIT = 512
DISTILLATION_BACKEND_ERROR = (
    "Project01 teacher distillation exposes CUDA hidden states. Arbitrary full-vocabulary "
    "logits, host tensors, NumPy hidden buffers, and CPU fallback are forbidden; retained "
    "8K logits are derived directly from the final CUDA hidden state."
)
_POST_NORM_FINAL_HIDDEN_CAPTURE_ID = NUM_LAYERS + 1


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
        ("n_seq_max", ctypes.c_int32),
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
    """CUDA-resident pre-final-norm layer taps and optional post-norm final hidden."""

    hidden_states: dict[int, torch.Tensor]
    post_norm_final_hidden: torch.Tensor | None = None

    @property
    def final_hidden(self) -> torch.Tensor:
        if self.post_norm_final_hidden is None:
            raise RuntimeError(
                "post-final-RMSNorm teacher hidden is absent; "
                "request return_final_hidden_states=True"
            )
        return self.post_norm_final_hidden


@dataclasses.dataclass(frozen=True)
class LayerPCA:
    mean: torch.Tensor
    eigenvalues: torch.Tensor
    basis: torch.Tensor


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


def _hidden_capture_ids(
    hidden_layer_numbers: tuple[int, ...] | list[int],
    *,
    include_post_norm_final_hidden: bool,
) -> tuple[int, ...]:
    layers = _normalize_hidden_layer_numbers(hidden_layer_numbers)
    if include_post_norm_final_hidden:
        return (*layers, _POST_NORM_FINAL_HIDDEN_CAPTURE_ID)
    return layers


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
    def update(
        self,
        hidden_states: dict[int, torch.Tensor],
        *,
        selection_mask: torch.Tensor | None = None,
    ) -> None:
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

            if selection_mask is not None:
                if not isinstance(selection_mask, torch.Tensor):
                    raise TypeError("selection_mask must be a torch.Tensor")
                if selection_mask.dtype != torch.bool:
                    raise TypeError(
                        f"selection_mask must have bool dtype, got {selection_mask.dtype}"
                    )
                if selection_mask.device != self.device or not selection_mask.is_cuda:
                    raise ValueError(
                        f"selection_mask must be on {self.device}, got {selection_mask.device}"
                    )
                if selection_mask.ndim != 1 or selection_mask.shape[0] != hidden.shape[1]:
                    raise ValueError(
                        "selection_mask must have shape "
                        f"[{hidden.shape[1]}], got {tuple(selection_mask.shape)}"
                    )

            samples = hidden.reshape(-1, self.hidden_size).to(dtype=torch.float64)
            if selection_mask is not None:
                samples = samples[selection_mask]
            batch_count = samples.shape[0]
            if batch_count == 0:
                continue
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

    def state_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "hidden_layer_numbers": self.hidden_layer_numbers,
            "hidden_size": self.hidden_size,
            "counts": dict(self.counts),
            "means": {
                layer_number: tensor.detach().to(device="cpu", dtype=torch.float64).clone()
                for layer_number, tensor in self.means.items()
            },
            "m2": {
                layer_number: tensor.detach().to(device="cpu", dtype=torch.float64).clone()
                for layer_number, tensor in self.m2.items()
            },
        }

    @torch.inference_mode()
    def load_state_dict(self, state: dict[str, object]) -> None:
        if not isinstance(state, dict) or state.get("schema_version") != 1:
            raise RuntimeError("invalid PCA accumulator state schema")
        if tuple(state.get("hidden_layer_numbers", ())) != self.hidden_layer_numbers:
            raise RuntimeError("PCA accumulator state layer contract mismatch")
        if state.get("hidden_size") != self.hidden_size:
            raise RuntimeError("PCA accumulator state hidden size mismatch")
        counts = state.get("counts")
        means = state.get("means")
        m2_values = state.get("m2")
        if not isinstance(counts, dict) or not isinstance(means, dict) or not isinstance(m2_values, dict):
            raise RuntimeError("PCA accumulator state dictionaries are missing")
        for layer_number in self.hidden_layer_numbers:
            count = counts.get(layer_number)
            mean = means.get(layer_number)
            m2 = m2_values.get(layer_number)
            if type(count) is not int or count < 0:
                raise RuntimeError(f"invalid PCA count for layer {layer_number}: {count!r}")
            if not isinstance(mean, torch.Tensor) or mean.dtype != torch.float64 or mean.shape != (self.hidden_size,):
                raise RuntimeError(f"invalid PCA mean for layer {layer_number}")
            if not isinstance(m2, torch.Tensor) or m2.dtype != torch.float64 or m2.shape != (
                self.hidden_size,
                self.hidden_size,
            ):
                raise RuntimeError(f"invalid PCA M2 for layer {layer_number}")
            if not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(m2).all()):
                raise RuntimeError(f"non-finite PCA state for layer {layer_number}")
            if not torch.allclose(m2, m2.T, rtol=1e-10, atol=1e-10):
                raise RuntimeError(f"asymmetric PCA M2 for layer {layer_number}")
            self.counts[layer_number] = count
            self.means[layer_number].copy_(mean.to(self.device))
            self.m2[layer_number].copy_(m2.to(self.device))

    @torch.inference_mode()
    def merge(self, other: "CudaHiddenPCAAccumulator") -> None:
        if not isinstance(other, CudaHiddenPCAAccumulator):
            raise TypeError("other must be a CudaHiddenPCAAccumulator")
        if (
            other.hidden_layer_numbers != self.hidden_layer_numbers
            or other.hidden_size != self.hidden_size
            or other.device != self.device
        ):
            raise ValueError("PCA accumulator merge contract mismatch")
        for layer_number in self.hidden_layer_numbers:
            other_count = other.counts[layer_number]
            if other_count == 0:
                continue
            count = self.counts[layer_number]
            if count == 0:
                self.counts[layer_number] = other_count
                self.means[layer_number].copy_(other.means[layer_number])
                self.m2[layer_number].copy_(other.m2[layer_number])
                continue
            merged_count, merged_mean, merged_m2 = _merge_mean_m2(
                count,
                self.means[layer_number],
                self.m2[layer_number],
                other_count,
                other.means[layer_number],
                other.m2[layer_number],
            )
            self.counts[layer_number] = merged_count
            self.means[layer_number].copy_(merged_mean)
            self.m2[layer_number].copy_(merged_m2)


@torch.inference_mode()
def eigendecompose_accumulator(
    accumulator: CudaHiddenPCAAccumulator,
    *,
    output_dim: int = 768,
) -> dict[int, LayerPCA]:
    if not isinstance(accumulator, CudaHiddenPCAAccumulator):
        raise TypeError("accumulator must be a CudaHiddenPCAAccumulator")
    output_dim = int(output_dim)
    if output_dim <= 0 or output_dim > accumulator.hidden_size:
        raise ValueError(f"output_dim must be in [1, {accumulator.hidden_size}]")
    result: dict[int, LayerPCA] = {}
    for layer_number in accumulator.hidden_layer_numbers:
        covariance = accumulator.covariance(layer_number)
        if covariance.dtype != torch.float64 or not covariance.is_cuda:
            raise RuntimeError("PCA covariance must be CUDA float64")
        if not bool(torch.isfinite(covariance).all()):
            raise RuntimeError(f"non-finite covariance for layer {layer_number}")
        if not torch.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-10):
            raise RuntimeError(f"asymmetric covariance for layer {layer_number}")
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        eigenvalues = torch.flip(eigenvalues, dims=(0,))
        eigenvectors = torch.flip(eigenvectors, dims=(1,))
        if eigenvalues[0] <= 0 or eigenvalues[-1] < -eigenvalues[0] * 1e-8:
            raise RuntimeError(f"covariance is not positive semidefinite for layer {layer_number}")
        eigenvalues = torch.clamp_min(eigenvalues, 0.0)
        basis = eigenvectors[:, :output_dim].contiguous()
        pivot_rows = torch.argmax(torch.abs(basis), dim=0)
        pivot_values = basis[pivot_rows, torch.arange(output_dim, device=basis.device)]
        signs = torch.where(pivot_values < 0, -torch.ones_like(pivot_values), torch.ones_like(pivot_values))
        basis = (basis * signs).contiguous()
        result[layer_number] = LayerPCA(
            mean=accumulator.means[layer_number].clone(),
            eigenvalues=eigenvalues.contiguous(),
            basis=basis,
        )
    return result


def project_hidden_direct(
    hidden: torch.Tensor,
    basis: torch.Tensor,
    *,
    saved_mean: torch.Tensor,
) -> torch.Tensor:
    if hidden.shape[-1] != basis.shape[0] or saved_mean.shape != (basis.shape[0],):
        raise ValueError("hidden, basis, and saved mean shapes are incompatible")
    if hidden.device != basis.device or saved_mean.device != basis.device:
        raise ValueError("hidden, basis, and saved mean must use the same device")
    return hidden @ basis


def convergence_metrics(
    previous: dict[int, LayerPCA],
    final: dict[int, LayerPCA],
    heldout_energy_previous: dict[int, float],
    heldout_energy_final: dict[int, float],
) -> dict[int, dict[str, object]]:
    if tuple(previous) != tuple(final):
        raise ValueError("previous and final PCA layers/order differ")
    if set(previous) != set(heldout_energy_previous) or set(previous) != set(heldout_energy_final):
        raise ValueError("held-out energy layers differ from PCA layers")
    result: dict[int, dict[str, object]] = {}
    for layer_number in previous:
        previous_layer = previous[layer_number]
        final_layer = final[layer_number]
        if previous_layer.basis.shape != final_layer.basis.shape:
            raise ValueError(f"PCA basis shape drift for layer {layer_number}")
        output_dim = previous_layer.basis.shape[1]
        cross = previous_layer.basis.T @ final_layer.basis
        singular_values = torch.linalg.svdvals(cross).clamp(0.0, 1.0)
        projector_overlap = float(torch.sum(singular_values.square()) / output_dim)
        previous_explained = float(
            previous_layer.eigenvalues[:output_dim].sum() / previous_layer.eigenvalues.sum()
        )
        final_explained = float(
            final_layer.eigenvalues[:output_dim].sum() / final_layer.eigenvalues.sum()
        )
        if previous_explained <= 0:
            raise RuntimeError(f"nonpositive explained variance for layer {layer_number}")
        explained_drift = abs(final_explained - previous_explained) / previous_explained
        previous_eigen = previous_layer.eigenvalues[:output_dim]
        final_eigen = final_layer.eigenvalues[:output_dim]
        previous_eigen = previous_eigen / torch.linalg.vector_norm(previous_eigen)
        final_eigen = final_eigen / torch.linalg.vector_norm(final_eigen)
        eigenvalue_drift = float(torch.linalg.vector_norm(final_eigen - previous_eigen))
        previous_energy = float(heldout_energy_previous[layer_number])
        final_energy = float(heldout_energy_final[layer_number])
        if previous_energy <= 0 or final_energy < 0:
            raise RuntimeError(f"invalid held-out energy for layer {layer_number}")
        energy_drift = abs(final_energy - previous_energy) / previous_energy
        passed = (
            projector_overlap >= 0.99
            and explained_drift <= 0.01
            and eigenvalue_drift <= 0.01
            and energy_drift <= 0.01
        )
        result[layer_number] = {
            "projector_overlap": projector_overlap,
            "explained_variance_previous": previous_explained,
            "explained_variance_final": final_explained,
            "explained_variance_drift": explained_drift,
            "normalized_eigenvalue_l2_drift": eigenvalue_drift,
            "heldout_energy_previous": previous_energy,
            "heldout_energy_final": final_energy,
            "heldout_energy_drift": energy_drift,
            "principal_angles_radians": torch.arccos(singular_values).detach().cpu().tolist(),
            "passed": passed,
        }
    return result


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
    lib.project01_llama_teacher_hidden_cuda_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_bool,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int32,
    ]
    lib.project01_llama_teacher_hidden_cuda_chunk.restype = ctypes.c_int32
    lib.project01_llama_teacher_hidden_cuda_batch_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_bool,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int32,
    ]
    lib.project01_llama_teacher_hidden_cuda_batch_chunk.restype = ctypes.c_int32
    lib.project01_llama_teacher_hybrid_prefill_argmax.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.project01_llama_teacher_hybrid_prefill_argmax.restype = ctypes.c_int32
    lib.project01_llama_teacher_hybrid_decode_argmax.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.project01_llama_teacher_hybrid_decode_argmax.restype = ctypes.c_int32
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


def _validate_hybrid_layer28_input(
    hidden: torch.Tensor,
    *,
    token_count: int,
    hidden_size: int,
) -> torch.Tensor:
    if not isinstance(hidden, torch.Tensor):
        raise TypeError("hybrid layer28 input must be a torch.Tensor")
    if hidden.device.type != "cuda" or hidden.device.index not in (None, 0):
        raise RuntimeError("hybrid layer28 input must reside on CUDA device 0")
    if hidden.dtype != torch.float32:
        raise TypeError(f"hybrid layer28 input must be FP32, got {hidden.dtype}")
    expected_shape = (int(token_count), int(hidden_size))
    if hidden.shape != expected_shape:
        raise ValueError(
            f"hybrid layer28 input must have shape {expected_shape}, got {tuple(hidden.shape)}"
        )
    if not hidden.is_contiguous():
        raise ValueError("hybrid layer28 input must be contiguous")
    return hidden


def _resolve_batch_sizes(
    n_ctx: int,
    n_batch: int | None,
    n_ubatch: int | None,
) -> tuple[int, int]:
    n_ctx = int(n_ctx)
    if n_ctx <= 0:
        raise ValueError("n_ctx must be positive")
    resolved_batch = min(n_ctx, DEFAULT_N_BATCH_LIMIT) if n_batch is None else int(n_batch)
    if resolved_batch <= 0 or resolved_batch > n_ctx:
        raise ValueError(f"n_batch must be in [1, {n_ctx}], got {resolved_batch}")
    resolved_ubatch = (
        min(resolved_batch, DEFAULT_N_UBATCH_LIMIT)
        if n_ubatch is None
        else int(n_ubatch)
    )
    if resolved_ubatch <= 0 or resolved_ubatch > resolved_batch:
        raise ValueError(
            f"n_ubatch must be in [1, {resolved_batch}], got {resolved_ubatch}"
        )
    return resolved_batch, resolved_ubatch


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


def _validate_hidden_chunk_request(
    *,
    position_start: int,
    token_count: int,
    clear_kv: bool,
    n_ctx: int,
    n_batch: int,
) -> None:
    if position_start < 0:
        raise ValueError("position_start must be nonnegative")
    if token_count <= 0:
        raise ValueError("hidden chunk must contain at least one token")
    if token_count > n_batch:
        raise ValueError(
            f"hidden chunk token count {token_count} exceeds n_batch {n_batch}"
        )
    if position_start + token_count > n_ctx:
        raise ValueError(
            f"hidden chunk end {position_start + token_count} exceeds n_ctx {n_ctx}"
        )
    if clear_kv != (position_start == 0):
        raise ValueError("clear_kv must be true exactly for the position-zero chunk")


def _normalize_eligible_mask(
    mask: torch.Tensor | np.ndarray | list[bool],
    *,
    token_count: int,
) -> np.ndarray:
    if isinstance(mask, torch.Tensor):
        if mask.device.type != "cpu":
            raise ValueError("eligible_mask input must be CPU-resident")
        if mask.dtype != torch.bool:
            raise TypeError(f"eligible_mask must be Boolean, got {mask.dtype}")
        array = mask.numpy()
    elif isinstance(mask, np.ndarray):
        if mask.dtype != np.bool_:
            raise TypeError(f"eligible_mask must be Boolean, got {mask.dtype}")
        array = mask
    else:
        if not isinstance(mask, list) or any(type(value) is not bool for value in mask):
            raise TypeError("eligible_mask list must contain only Boolean values")
        array = np.asarray(mask, dtype=np.bool_)
    if array.ndim != 1:
        raise ValueError(f"eligible_mask must be one-dimensional, got shape {array.shape}")
    if array.shape[0] != token_count:
        raise ValueError(
            f"eligible_mask length must equal token count {token_count}, got {array.shape[0]}"
        )
    return np.ascontiguousarray(array, dtype=np.bool_)


def _normalize_int32_vector(
    name: str,
    values: torch.Tensor | np.ndarray | list[int],
) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        if values.device.type != "cpu":
            raise ValueError(f"{name} input must be CPU-resident")
        if values.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"{name} must have an integer dtype, got {values.dtype}")
        array = values.numpy()
    elif isinstance(values, np.ndarray):
        if values.dtype.kind not in "iu":
            raise TypeError(f"{name} must have an integer dtype, got {values.dtype}")
        array = values
    else:
        if not isinstance(values, list) or any(type(value) is not int for value in values):
            raise TypeError(f"{name} list must contain only integers")
        array = np.asarray(values, dtype=np.int32)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    if np.any(array < np.iinfo(np.int32).min) or np.any(array > np.iinfo(np.int32).max):
        raise ValueError(f"{name} contains a value outside int32")
    return np.ascontiguousarray(array, dtype=np.int32)


def _normalize_packed_hidden_metadata(
    tokens: torch.Tensor | np.ndarray | list[int],
    positions: torch.Tensor | np.ndarray | list[int],
    sequence_ids: torch.Tensor | np.ndarray | list[int],
    eligible_mask: torch.Tensor | np.ndarray | list[bool],
    *,
    n_ctx: int,
    n_batch: int,
    n_seq_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate one logical document-isolated batch before any CUDA call."""

    token_ids = _normalize_tokens(tokens)
    normalized_positions = _normalize_int32_vector("positions", positions)
    normalized_sequence_ids = _normalize_int32_vector("sequence_ids", sequence_ids)
    eligible = _normalize_eligible_mask(eligible_mask, token_count=token_ids.shape[0])
    token_count = int(token_ids.shape[0])
    if token_count > int(n_ctx):
        raise ValueError(f"packed token count {token_count} exceeds n_ctx {n_ctx}")
    if normalized_positions.shape[0] != token_count or normalized_sequence_ids.shape[0] != token_count:
        raise ValueError("tokens, positions, and sequence_ids must have equal lengths")
    if n_ctx <= 0 or n_batch <= 0 or n_seq_max <= 0:
        raise ValueError("n_ctx, n_batch, and n_seq_max must be positive")

    start = 0
    expected_sequence_id = 0
    while start < token_count:
        sequence_id = int(normalized_sequence_ids[start])
        if sequence_id != expected_sequence_id or sequence_id >= n_seq_max:
            raise ValueError(
                f"packed sequence IDs must be contiguous from zero; expected "
                f"{expected_sequence_id}, got {sequence_id}"
            )
        end = start + 1
        while end < token_count and int(normalized_sequence_ids[end]) == sequence_id:
            end += 1
        expected_positions = np.arange(end - start, dtype=np.int32)
        if not np.array_equal(normalized_positions[start:end], expected_positions):
            raise ValueError(
                f"positions for sequence {sequence_id} must be contiguous from zero"
            )
        if end - start > n_ctx:
            raise ValueError(f"sequence {sequence_id} exceeds n_ctx {n_ctx}")
        if np.any(normalized_sequence_ids[end:] == sequence_id):
            raise ValueError(f"sequence ID {sequence_id} is reused after its document ends")
        expected_sequence_id += 1
        start = end
    return token_ids, normalized_positions, normalized_sequence_ids, eligible


def _llama_split_equal_output_order(
    sequence_ids: np.ndarray,
    *,
    n_ubatch: int,
) -> np.ndarray:
    """Reproduce llama.cpp split_equal callback rows for uncoupled contiguous sequences."""

    if sequence_ids.ndim != 1 or sequence_ids.dtype.kind not in "iu" or not sequence_ids.size:
        raise ValueError("sequence_ids must be a nonempty one-dimensional integer array")
    n_ubatch = int(n_ubatch)
    if n_ubatch <= 0:
        raise ValueError("n_ubatch must be positive")
    runs: list[tuple[int, int]] = []
    start = 0
    while start < sequence_ids.shape[0]:
        end = start + 1
        while end < sequence_ids.shape[0] and sequence_ids[end] == sequence_ids[start]:
            end += 1
        runs.append((start, end))
        start = end

    cursors = [start for start, _ in runs]
    order: list[int] = []
    while len(order) < sequence_ids.shape[0]:
        active = [index for index, ((_, end), cursor) in enumerate(zip(runs, cursors)) if cursor < end]
        if not active or len(active) > n_ubatch:
            raise RuntimeError("llama split_equal order cannot make progress")
        take = min(
            n_ubatch // len(active),
            min(runs[index][1] - cursors[index] for index in active),
        )
        if take <= 0:
            raise RuntimeError("llama split_equal produced a zero-length sequence slice")
        for index in active:
            order.extend(range(cursors[index], cursors[index] + take))
            cursors[index] += take
    return np.ascontiguousarray(order, dtype=np.int32)


def _token_chunk_ranges(token_count: int, chunk_size: int) -> tuple[tuple[int, int], ...]:
    if token_count <= 0:
        raise ValueError("token_count must be positive")
    if chunk_size <= 0 or chunk_size > DEFAULT_N_UBATCH_LIMIT:
        raise ValueError(
            f"chunk_size must be in [1, {DEFAULT_N_UBATCH_LIMIT}], got {chunk_size}"
        )
    return tuple(
        (start, min(start + chunk_size, token_count))
        for start in range(0, token_count, chunk_size)
    )


class LlamaCppGemma4Teacher:
    """Fixed llama.cpp CUDA Q4 teacher for hidden distillation and runtime gates."""

    def __init__(
        self,
        model_path: str | PathLike[str] | Path = DEFAULT_MODEL_PATH,
        *,
        n_ctx: int = 2048,
        n_batch: int | None = None,
        n_ubatch: int | None = None,
        n_seq_max: int = 1,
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

        resolved_batch, resolved_ubatch = _resolve_batch_sizes(n_ctx, n_batch, n_ubatch)
        n_seq_max = int(n_seq_max)
        if n_seq_max <= 0 or n_seq_max > resolved_batch:
            raise ValueError(
                f"n_seq_max must be in [1, {resolved_batch}], got {n_seq_max}"
            )

        options = _TeacherOptions()
        self._lib.project01_llama_teacher_default_options(ctypes.byref(options))
        options.model_path = str(self.model_path).encode("utf-8")
        options.n_ctx = int(n_ctx)
        options.n_batch = resolved_batch
        options.n_ubatch = resolved_ubatch
        options.n_seq_max = n_seq_max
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

        self.n_ctx = int(options.n_ctx)
        self.n_batch = int(options.n_batch)
        self.n_ubatch = int(options.n_ubatch)
        self.n_seq_max = int(options.n_seq_max)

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

    def _hidden_chunk_cuda(
        self,
        tokens: torch.Tensor | np.ndarray | list[int] | list[list[int]],
        *,
        position_start: int,
        clear_kv: bool,
        hidden_layer_numbers: tuple[int, ...] | list[int],
        include_post_norm_final_hidden: bool = False,
    ) -> LlamaCppDistillationBuffers:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Project01 teacher hidden extraction")
        token_ids = _normalize_tokens(tokens)
        _validate_hidden_chunk_request(
            position_start=position_start,
            token_count=token_ids.shape[0],
            clear_kv=clear_kv,
            n_ctx=self.n_ctx,
            n_batch=self.n_batch,
        )
        layers = _normalize_hidden_layer_numbers(hidden_layer_numbers)
        capture_ids = _hidden_capture_ids(
            layers,
            include_post_norm_final_hidden=include_post_norm_final_hidden,
        )
        cuda_device = torch.device("cuda", 0)
        captured = {
            capture_id: torch.empty(
                (1, token_ids.shape[0], self.hidden_size),
                dtype=torch.float32,
                device=cuda_device,
            )
            for capture_id in capture_ids
        }
        layer_array = np.ascontiguousarray(capture_ids, dtype=np.int32)
        pointer_array_type = ctypes.c_void_p * len(capture_ids)
        output_pointers = pointer_array_type(
            *(ctypes.c_void_p(captured[capture_id].data_ptr()) for capture_id in capture_ids)
        )
        rc = self._lib.project01_llama_teacher_hidden_cuda_chunk(
            self._handle,
            token_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(token_ids.shape[0]),
            ctypes.c_int32(position_start),
            ctypes.c_bool(clear_kv),
            layer_array.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            output_pointers,
            ctypes.c_int32(len(capture_ids)),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))
        return LlamaCppDistillationBuffers(
            hidden_states={layer_number: captured[layer_number] for layer_number in layers},
            post_norm_final_hidden=(
                captured[_POST_NORM_FINAL_HIDDEN_CAPTURE_ID]
                if include_post_norm_final_hidden
                else None
            ),
        )

    def _hidden_batch_chunk_cuda(
        self,
        tokens: torch.Tensor | np.ndarray | list[int],
        positions: torch.Tensor | np.ndarray | list[int],
        sequence_ids: torch.Tensor | np.ndarray | list[int],
        *,
        clear_kv: bool,
        hidden_layer_numbers: tuple[int, ...] | list[int],
    ) -> LlamaCppDistillationBuffers:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Project01 teacher hidden extraction")
        token_ids = _normalize_tokens(tokens)
        normalized_positions = _normalize_int32_vector("positions", positions)
        normalized_sequence_ids = _normalize_int32_vector("sequence_ids", sequence_ids)
        if not (
            token_ids.shape == normalized_positions.shape == normalized_sequence_ids.shape
        ):
            raise ValueError("packed hidden chunk arrays must have equal lengths")
        if token_ids.shape[0] > self.n_ubatch:
            raise ValueError(
                f"packed hidden chunk length {token_ids.shape[0]} exceeds n_ubatch {self.n_ubatch}"
            )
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
        rc = self._lib.project01_llama_teacher_hidden_cuda_batch_chunk(
            self._handle,
            token_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            normalized_positions.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            normalized_sequence_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(token_ids.shape[0]),
            ctypes.c_bool(clear_kv),
            layer_array.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            output_pointers,
            ctypes.c_int32(len(layers)),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))
        callback_order = _llama_split_equal_output_order(
            normalized_sequence_ids,
            n_ubatch=self.n_ubatch,
        )
        if not np.array_equal(callback_order, np.arange(token_ids.shape[0], dtype=np.int32)):
            inverse_order = torch.as_tensor(
                np.argsort(callback_order),
                dtype=torch.long,
                device=cuda_device,
            )
            hidden_states = {
                layer_number: hidden.index_select(1, inverse_order).contiguous()
                for layer_number, hidden in hidden_states.items()
            }
        return LlamaCppDistillationBuffers(hidden_states=hidden_states)

    @torch.inference_mode()
    def accumulate_pca_for_packed_batch(
        self,
        tokens: torch.Tensor | np.ndarray | list[int],
        positions: torch.Tensor | np.ndarray | list[int],
        sequence_ids: torch.Tensor | np.ndarray | list[int],
        eligible_mask: torch.Tensor | np.ndarray | list[bool],
        accumulator: CudaHiddenPCAAccumulator,
        *,
        chunk_size: int = DEFAULT_N_UBATCH_LIMIT,
    ) -> int:
        token_ids, normalized_positions, normalized_sequence_ids, eligible = (
            _normalize_packed_hidden_metadata(
                tokens,
                positions,
                sequence_ids,
                eligible_mask,
                n_ctx=self.n_ctx,
                n_batch=self.n_batch,
                n_seq_max=self.n_seq_max,
            )
        )
        if not isinstance(accumulator, CudaHiddenPCAAccumulator):
            raise TypeError("accumulator must be a CudaHiddenPCAAccumulator")
        if accumulator.hidden_size != self.hidden_size:
            raise ValueError(
                f"accumulator hidden size {accumulator.hidden_size} does not match teacher "
                f"hidden size {self.hidden_size}"
            )
        if accumulator.device != torch.device("cuda", 0):
            raise ValueError(f"accumulator must use cuda:0, got {accumulator.device}")
        chunk_size = int(chunk_size)
        if chunk_size <= 0 or chunk_size > self.n_ubatch:
            raise ValueError(f"chunk_size must be in [1, {self.n_ubatch}], got {chunk_size}")

        for start in range(0, token_ids.shape[0], chunk_size):
            end = min(start + chunk_size, token_ids.shape[0])
            buffers = self._hidden_batch_chunk_cuda(
                token_ids[start:end],
                normalized_positions[start:end],
                normalized_sequence_ids[start:end],
                clear_kv=start == 0,
                hidden_layer_numbers=accumulator.hidden_layer_numbers,
            )
            chunk_mask = torch.from_numpy(eligible[start:end]).to(
                device=accumulator.device,
                non_blocking=False,
            )
            accumulator.update(buffers.hidden_states, selection_mask=chunk_mask)
            torch.cuda.synchronize(accumulator.device)
            del buffers, chunk_mask
        return int(eligible.sum(dtype=np.int64))

    def distillation_chunks_for_packed_batch(
        self,
        tokens: torch.Tensor | np.ndarray | list[int],
        positions: torch.Tensor | np.ndarray | list[int],
        sequence_ids: torch.Tensor | np.ndarray | list[int],
        *,
        hidden_layer_numbers: tuple[int, ...] | list[int],
        chunk_size: int = DEFAULT_N_UBATCH_LIMIT,
    ):
        """Yield CUDA hidden chunks while retaining isolated per-sequence KV state."""
        token_ids, normalized_positions, normalized_sequence_ids, _ = (
            _normalize_packed_hidden_metadata(
                tokens,
                positions,
                sequence_ids,
                np.ones(len(tokens), dtype=np.bool_),
                n_ctx=self.n_ctx,
                n_batch=self.n_batch,
                n_seq_max=self.n_seq_max,
            )
        )
        chunk_size = int(chunk_size)
        if chunk_size <= 0 or chunk_size > self.n_ubatch:
            raise ValueError(f"chunk_size must be in [1, {self.n_ubatch}], got {chunk_size}")
        for start in range(0, token_ids.shape[0], chunk_size):
            end = min(start + chunk_size, token_ids.shape[0])
            chunk_sequences = normalized_sequence_ids[start:end]
            chunk_positions = normalized_positions[start:end]
            try:
                buffers = self._hidden_batch_chunk_cuda(
                    token_ids[start:end],
                    chunk_positions,
                    chunk_sequences,
                    clear_kv=start == 0,
                    hidden_layer_numbers=hidden_layer_numbers,
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"teacher packed hidden chunk {start}:{end} failed; "
                    f"sequences {int(chunk_sequences.min())}:{int(chunk_sequences.max())}, "
                    f"positions {int(chunk_positions.min())}:{int(chunk_positions.max())}: {exc}"
                ) from exc
            yield start, end, buffers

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
                "loss_mask is unsupported by raw hidden extraction; "
                "use accumulate_pca_for_tokens() with an explicit Boolean eligible_mask"
            )
        if logit_token_ids is not None:
            raise ValueError(DISTILLATION_BACKEND_ERROR)
        if return_last_only:
            raise ValueError("return_last_only is incompatible with full-sequence hidden distillation")
        return self._hidden_chunk_cuda(
            tokens,
            position_start=0,
            clear_kv=True,
            hidden_layer_numbers=hidden_layer_numbers,
            include_post_norm_final_hidden=return_final_hidden_states,
        )

    @torch.inference_mode()
    def accumulate_pca_for_tokens(
        self,
        tokens: torch.Tensor | np.ndarray | list[int] | list[list[int]],
        eligible_mask: torch.Tensor | np.ndarray | list[bool],
        accumulator: CudaHiddenPCAAccumulator,
        *,
        chunk_size: int = DEFAULT_N_UBATCH_LIMIT,
    ) -> int:
        token_ids = _normalize_tokens(tokens)
        if token_ids.shape[0] > self.n_ctx:
            raise ValueError(
                f"token count {token_ids.shape[0]} exceeds teacher n_ctx {self.n_ctx}"
            )
        if not isinstance(accumulator, CudaHiddenPCAAccumulator):
            raise TypeError("accumulator must be a CudaHiddenPCAAccumulator")
        if accumulator.hidden_size != self.hidden_size:
            raise ValueError(
                f"accumulator hidden size {accumulator.hidden_size} does not match teacher "
                f"hidden size {self.hidden_size}"
            )
        if accumulator.device != torch.device("cuda", 0):
            raise ValueError(
                f"accumulator must use cuda:0, got {accumulator.device}"
            )
        if chunk_size > self.n_ubatch:
            raise ValueError(
                f"chunk_size {chunk_size} exceeds teacher n_ubatch {self.n_ubatch}"
            )
        ranges = _token_chunk_ranges(token_ids.shape[0], chunk_size)
        eligible = _normalize_eligible_mask(
            eligible_mask,
            token_count=token_ids.shape[0],
        )

        for start, end in ranges:
            buffers = self._hidden_chunk_cuda(
                token_ids[start:end],
                position_start=start,
                clear_kv=start == 0,
                hidden_layer_numbers=accumulator.hidden_layer_numbers,
            )
            chunk_mask = torch.from_numpy(eligible[start:end]).to(
                device=accumulator.device,
                non_blocking=False,
            )
            accumulator.update(
                buffers.hidden_states,
                selection_mask=chunk_mask,
            )
            torch.cuda.synchronize(accumulator.device)
            del buffers, chunk_mask
        return int(eligible.sum(dtype=np.int64))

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
    def hybrid_prefill_argmax(
        self,
        tokens: torch.Tensor | np.ndarray | list[int] | list[list[int]],
        layer28_input: torch.Tensor,
    ) -> int:
        token_ids = _normalize_tokens(tokens)
        if token_ids.shape[0] > self.n_batch or token_ids.shape[0] > self.n_ctx:
            raise ValueError("hybrid prompt exceeds llama.cpp context or batch capacity")
        hidden = _validate_hybrid_layer28_input(
            layer28_input,
            token_count=token_ids.shape[0],
            hidden_size=self.hidden_size,
        )
        next_token = ctypes.c_int32()
        rc = self._lib.project01_llama_teacher_hybrid_prefill_argmax(
            self._handle,
            token_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(token_ids.shape[0]),
            ctypes.c_void_p(hidden.data_ptr()),
            ctypes.byref(next_token),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))
        result = int(next_token.value)
        if result < 0 or result >= self.vocab_size:
            raise RuntimeError(f"hybrid prefill returned out-of-range token id {result}")
        return result

    @torch.inference_mode()
    def hybrid_decode_argmax(
        self,
        token_id: int,
        position: int,
        layer28_input: torch.Tensor,
    ) -> int:
        if type(token_id) is not int or token_id < 0 or token_id >= self.vocab_size:
            raise ValueError("hybrid decode token id is out of range")
        if type(position) is not int or position < 0 or position >= self.n_ctx:
            raise ValueError("hybrid decode position is outside the llama.cpp context")
        hidden = _validate_hybrid_layer28_input(
            layer28_input,
            token_count=1,
            hidden_size=self.hidden_size,
        )
        next_token = ctypes.c_int32()
        rc = self._lib.project01_llama_teacher_hybrid_decode_argmax(
            self._handle,
            ctypes.c_int32(token_id),
            ctypes.c_int32(position),
            ctypes.c_void_p(hidden.data_ptr()),
            ctypes.byref(next_token),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))
        result = int(next_token.value)
        if result < 0 or result >= self.vocab_size:
            raise RuntimeError(f"hybrid decode returned out-of-range token id {result}")
        return result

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
