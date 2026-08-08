#!/usr/bin/env python3
"""Strict per-row scaled FP8 storage for detached Project01 teacher targets."""

from __future__ import annotations

import dataclasses

import torch


FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = float(torch.finfo(FP8_DTYPE).max)
FP8_VALIDATION_CHUNK_ELEMENTS = 8 * 1024 * 1024


def _validate_fp8_values_finite_chunked(
    raw_values: torch.Tensor,
    *,
    chunk_elements: int = FP8_VALIDATION_CHUNK_ELEMENTS,
) -> None:
    if raw_values.dtype != torch.uint8:
        raise TypeError("FP8 finite validation requires a uint8 tensor view")
    if chunk_elements <= 0:
        raise ValueError("FP8 finite validation chunk size must be positive")
    flattened = raw_values.reshape(-1)
    for start in range(0, flattened.numel(), chunk_elements):
        chunk = flattened[start : start + chunk_elements]
        nonfinite = chunk == 0x7F
        nonfinite.logical_or_(chunk == 0xFF)
        if bool(torch.any(nonfinite).item()):
            raise FloatingPointError("scaled teacher target values contain non-finite data")


@dataclasses.dataclass(frozen=True)
class ScaledFP8Tensor:
    values: torch.Tensor
    scales: torch.Tensor

    def __post_init__(self) -> None:
        if self.values.dtype != FP8_DTYPE:
            raise TypeError(f"scaled teacher target values must use FP8 E4M3FN, got {self.values.dtype}")
        if self.values.ndim != 2 or self.values.shape[0] <= 0 or self.values.shape[1] <= 0:
            raise ValueError("scaled teacher target values must be a non-empty matrix")
        if self.scales.dtype != torch.bfloat16:
            raise TypeError(f"scaled teacher target scales must be BF16, got {self.scales.dtype}")
        if self.scales.shape != (self.values.shape[0], 1):
            raise ValueError(
                "scaled teacher target scales must have shape "
                f"({self.values.shape[0]}, 1), got {tuple(self.scales.shape)}"
            )
        if self.values.device != self.scales.device:
            raise ValueError("scaled teacher target values and scales must share one device")
        if self.values.requires_grad or self.scales.requires_grad:
            raise ValueError("scaled teacher targets must remain detached")
        raw_values = self.values.view(torch.uint8)
        _validate_fp8_values_finite_chunked(raw_values)
        scales_fp32 = self.scales.float()
        if not torch.isfinite(scales_fp32).all():
            raise FloatingPointError("scaled teacher target scales contain non-finite data")
        if not torch.all(scales_fp32 > 0):
            raise ValueError("scaled teacher target scales must be positive")

    @property
    def shape(self) -> torch.Size:
        return self.values.shape

    @property
    def device(self) -> torch.device:
        return self.values.device

    def to_fp32(self) -> torch.Tensor:
        decoded = self.values.float() * self.scales.float()
        if not torch.isfinite(decoded).all():
            raise FloatingPointError("decoded teacher target contains non-finite data")
        return decoded


@torch.no_grad()
def quantize_teacher_target_fp8(source: torch.Tensor) -> ScaledFP8Tensor:
    if source.dtype != torch.float32:
        raise TypeError(f"teacher target source must be FP32, got {source.dtype}")
    if source.ndim != 2 or source.shape[0] <= 0 or source.shape[1] <= 0:
        raise ValueError("teacher target source must be a non-empty matrix")
    if not torch.isfinite(source).all():
        raise FloatingPointError("teacher target source contains non-finite data")

    row_absmax = source.abs().amax(dim=1, keepdim=True)
    scale_fp32 = torch.where(row_absmax == 0, torch.ones_like(row_absmax), row_absmax / FP8_MAX)
    normalized = torch.clamp(source / scale_fp32, min=-FP8_MAX, max=FP8_MAX)
    values = normalized.to(dtype=FP8_DTYPE).detach()
    scales = scale_fp32.to(dtype=torch.bfloat16).detach()
    del normalized, row_absmax, scale_fp32
    return ScaledFP8Tensor(values=values, scales=scales)
