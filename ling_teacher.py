#!/usr/bin/env python3
"""Strict Ling FP8 teacher extraction into thirteen native-BF16 targets."""

from __future__ import annotations

import fcntl
import os
import re
import shutil
import stat
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import Tensor

from ling_contract import LingConfig
from ling_loss import TeacherTargets


LING_AUX_LAYERS = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25)
LING_STORAGE_PATH = Path("/dev/shm/ling-router-teacher")
LING_STORAGE_LEASE_PATH = Path("/dev/shm/ling-router-teacher.lease")
LING_ARTIFACT_WINDOWS = 2
LING_NATIVE_BF16_BYTES = 2
LING_MIN_FREE_BYTES = (
    LING_ARTIFACT_WINDOWS
    * 8_192
    * len(LING_AUX_LAYERS)
    * 1_536
    * LING_NATIVE_BF16_BYTES
)
LING_ENGINE_SHUTDOWN_TIMEOUT_SECONDS = 120


class LogicalTeacherRequest(Protocol):
    token_ids: Sequence[int]


class TeacherStorageLease:
    """Process-wide exclusive ownership of the fixed teacher artifact directory."""

    def __init__(self, fd: int) -> None:
        self._fd: int | None = fd

    def release(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
        except OSError as error:
            raise RuntimeError("failed to release Ling teacher storage lease") from error
        self._fd = None


def acquire_teacher_storage_lease() -> TeacherStorageLease:
    flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC
    if not hasattr(os, "O_NOFOLLOW"):
        raise RuntimeError("Ling teacher storage lease requires O_NOFOLLOW support")
    flags |= os.O_NOFOLLOW
    try:
        fd = os.open(LING_STORAGE_LEASE_PATH, flags, 0o600)
    except OSError as error:
        raise RuntimeError(
            f"failed to open Ling teacher storage lease: {LING_STORAGE_LEASE_PATH}"
        ) from error
    try:
        lease_stat = os.fstat(fd)
        if (
            not stat.S_ISREG(lease_stat.st_mode)
            or lease_stat.st_uid != os.geteuid()
            or stat.S_IMODE(lease_stat.st_mode) != 0o600
            or lease_stat.st_nlink != 1
        ):
            raise RuntimeError(
                "Ling teacher storage lease must be one owner-only regular file"
            )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Ling teacher storage is already owned") from error
    except BaseException:
        os.close(fd)
        raise
    return TeacherStorageLease(fd)


def teacher_min_free_bytes(max_request_tokens: int, hidden_size: int) -> int:
    if (
        type(max_request_tokens) is not int
        or max_request_tokens <= 0
        or type(hidden_size) is not int
        or hidden_size <= 0
    ):
        raise ValueError("Ling teacher storage dimensions must be positive integers")
    return (
        LING_ARTIFACT_WINDOWS
        * max_request_tokens
        * len(LING_AUX_LAYERS)
        * hidden_size
        * LING_NATIVE_BF16_BYTES
    )


def validate_teacher_storage(*, require_empty: bool, min_free_bytes: int) -> None:
    if type(min_free_bytes) is not int or min_free_bytes <= 0:
        raise ValueError("Ling teacher minimum free bytes must be a positive integer")
    try:
        path_stat = os.lstat(LING_STORAGE_PATH)
    except OSError as error:
        raise RuntimeError(
            "Ling teacher storage must be an existing non-symlink directory: "
            f"{LING_STORAGE_PATH}"
        ) from error
    if stat.S_ISLNK(path_stat.st_mode) or not stat.S_ISDIR(path_stat.st_mode):
        raise RuntimeError(
            "Ling teacher storage must be an existing non-symlink directory: "
            f"{LING_STORAGE_PATH}"
        )
    free_bytes = shutil.disk_usage(LING_STORAGE_PATH).free
    if free_bytes < min_free_bytes:
        raise RuntimeError(
            "Ling teacher storage free space is insufficient: expected at least "
            f"{min_free_bytes} bytes, got {free_bytes}"
        )
    if require_empty:
        entries = tuple(sorted(path.name for path in LING_STORAGE_PATH.iterdir()))
        if entries:
            raise RuntimeError(
                "Ling teacher storage contains stale artifacts; refusing cleanup or "
                f"fallback: {entries!r}"
            )


def _resolve_max_request_tokens(
    config: LingConfig,
    max_request_tokens: int | None,
) -> int:
    resolved = (
        config.schedule.short_tokens
        if max_request_tokens is None
        else max_request_tokens
    )
    allowed = {
        config.schedule.short_tokens,
        config.schedule.deferred_max_tokens,
    }
    if type(resolved) is not int or resolved not in allowed:
        raise ValueError(
            "Ling teacher max_request_tokens must select the exact Phase 1 or "
            f"Phase 2 window {tuple(sorted(allowed))}, got {resolved!r}"
        )
    return resolved


def build_teacher_engine_kwargs(
    config: LingConfig,
    *,
    max_request_tokens: int | None = None,
) -> dict[str, Any]:
    expected_layers = (*config.teacher.tap_layers, config.teacher.final_sentinel)
    if expected_layers != LING_AUX_LAYERS:
        raise RuntimeError(
            f"Ling teacher auxiliary layer drift: expected {LING_AUX_LAYERS}, "
            f"got {expected_layers}"
        )
    if (
        config.schedule.short_tokens != 8_192
        or config.schedule.deferred_max_tokens != 131_072
    ):
        raise RuntimeError(
            "Ling teacher extraction requires exact 8192/131072 token windows"
        )
    request_window = _resolve_max_request_tokens(config, max_request_tokens)
    engine_context = request_window + 1
    gpu_memory_utilization = (
        0.35 if request_window == config.schedule.short_tokens else 0.85
    )
    return {
        "model": str(config.teacher.path),
        "trust_remote_code": True,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "dtype": "bfloat16",
        "quantization": "fp8",
        "max_model_len": engine_context,
        "max_num_batched_tokens": engine_context,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": False,
        "speculative_config": {
            "method": "extract_hidden_states",
            "num_speculative_tokens": 1,
            "draft_model_config": {
                "hf_config": {
                    "eagle_aux_hidden_state_layer_ids": list(LING_AUX_LAYERS)
                }
            },
        },
        "kv_transfer_config": {
            "kv_connector": "ExampleHiddenStatesConnector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {
                "shared_storage_path": str(LING_STORAGE_PATH),
                "use_synchronization_lock": True,
                "num_writer_threads": 4,
                "enable_cross_layers_blocks": True,
            },
        },
    }


def validate_teacher_artifact(
    payload: Mapping[str, Tensor],
    *,
    expected_token_ids: Sequence[int],
    hidden_size: int,
) -> TeacherTargets:
    if not isinstance(payload, Mapping) or set(payload) != {
        "hidden_states",
        "token_ids",
    }:
        keys = sorted(payload) if isinstance(payload, Mapping) else type(payload).__name__
        raise RuntimeError(f"Ling teacher artifact schema drift: {keys!r}")
    token_ids = payload["token_ids"]
    hidden_states = payload["hidden_states"]
    if not isinstance(token_ids, Tensor) or not isinstance(hidden_states, Tensor):
        raise TypeError("Ling teacher artifact values must be torch tensors")
    if token_ids.dtype is not torch.int64:
        raise TypeError(
            f"Ling teacher token_ids dtype drift: expected torch.int64, got {token_ids.dtype}"
        )
    if token_ids.device.type != "cpu":
        raise RuntimeError(
            f"Ling teacher token_ids device drift: expected cpu, got {token_ids.device}"
        )
    if token_ids.ndim != 1:
        raise RuntimeError(
            f"Ling teacher token_ids shape drift: expected 1-D, got {tuple(token_ids.shape)}"
        )
    expected_ids = tuple(expected_token_ids)
    if tuple(token_ids.tolist()) != expected_ids:
        raise RuntimeError(
            "Ling teacher token_ids value drift: expected "
            f"{expected_ids!r}, got {tuple(token_ids.tolist())!r}"
        )
    expected_shape = (len(expected_ids), len(LING_AUX_LAYERS), hidden_size)
    if tuple(hidden_states.shape) != expected_shape:
        raise RuntimeError(
            f"Ling teacher hidden_states shape drift: expected {expected_shape}, "
            f"got {tuple(hidden_states.shape)}"
        )
    if hidden_states.dtype is not torch.bfloat16:
        raise TypeError(
            "Ling teacher hidden_states dtype drift: expected torch.bfloat16, "
            f"got {hidden_states.dtype}"
        )
    if hidden_states.device.type != "cpu":
        raise RuntimeError(
            "Ling teacher hidden_states device drift: expected cpu, "
            f"got {hidden_states.device}"
        )
    if not bool(torch.isfinite(hidden_states).all().item()):
        raise FloatingPointError("Ling teacher hidden_states contain non-finite values")

    slots = tuple(
        hidden_states[:, slot_index, :].clone()
        for slot_index in range(len(LING_AUX_LAYERS))
    )
    pointers = tuple(tensor.untyped_storage().data_ptr() for tensor in slots)
    if len(set(pointers)) != len(LING_AUX_LAYERS):
        raise RuntimeError("Ling teacher split target storage aliases another slot")
    return TeacherTargets(
        router_inputs=slots[:-1],
        final_output=slots[-1],
        token_ids=token_ids.clone(),
    )


def _build_vllm_engine(**kwargs: Any):
    from vllm import LLM

    return LLM(**kwargs)


def _load_hidden_artifact(path: Path) -> Mapping[str, Tensor]:
    from vllm.distributed.kv_transfer.kv_connector.v1 import (
        example_hidden_states_connector,
    )

    return example_hidden_states_connector.load_hidden_states(str(path))


def _cleanup_hidden_artifact(path: Path) -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1 import (
        example_hidden_states_connector,
    )

    example_hidden_states_connector.cleanup_hidden_states(str(path))


def _validate_request_token_ids(
    request: LogicalTeacherRequest,
    *,
    request_index: int,
    max_tokens: int,
    vocab_size: int,
) -> tuple[int, ...]:
    try:
        raw_ids = request.token_ids
    except AttributeError as error:
        raise TypeError(
            f"Ling teacher request {request_index} does not expose token_ids"
        ) from error
    if isinstance(raw_ids, (str, bytes, Tensor)) or not isinstance(raw_ids, Sequence):
        raise TypeError(
            f"Ling teacher request {request_index} token_ids must be an integer sequence"
        )
    token_ids = tuple(raw_ids)
    if not token_ids or len(token_ids) > max_tokens:
        raise ValueError(
            f"Ling teacher request {request_index} token count must be in [1,{max_tokens}], "
            f"got {len(token_ids)}"
        )
    if any(
        type(token_id) is not int or not 0 <= token_id < vocab_size
        for token_id in token_ids
    ):
        raise TypeError(
            f"Ling teacher request {request_index} contains invalid token IDs"
        )
    return token_ids


class LingTeacher:
    """One strict vLLM teacher engine with synchronous artifact validation."""

    def __init__(
        self,
        config: LingConfig,
        *,
        engine_factory: Callable[..., Any] = _build_vllm_engine,
        artifact_loader: Callable[[Path], Mapping[str, Tensor]] = _load_hidden_artifact,
        artifact_cleanup: Callable[[Path], None] = _cleanup_hidden_artifact,
        artifact_wall_observer: Callable[
            [Callable[[], tuple[TeacherTargets, ...]]],
            tuple[TeacherTargets, ...],
        ]
        | None = None,
        storage_lease_factory: Callable[[], TeacherStorageLease] = (
            acquire_teacher_storage_lease
        ),
        max_request_tokens: int | None = None,
    ) -> None:
        if artifact_wall_observer is not None and not callable(
            artifact_wall_observer
        ):
            raise TypeError("Ling teacher artifact wall observer must be callable")
        request_window = _resolve_max_request_tokens(config, max_request_tokens)
        min_free_bytes = teacher_min_free_bytes(
            request_window,
            config.teacher.hidden_size,
        )
        lease = storage_lease_factory()
        try:
            validate_teacher_storage(
                require_empty=True,
                min_free_bytes=min_free_bytes,
            )
            engine = engine_factory(
                **build_teacher_engine_kwargs(
                    config,
                    max_request_tokens=request_window,
                )
            )
        except BaseException:
            lease.release()
            raise
        self.config = config
        self.max_request_tokens = request_window
        self._min_free_bytes = min_free_bytes
        self._storage_lease = lease
        self._artifact_loader = artifact_loader
        self._artifact_cleanup = artifact_cleanup
        self._artifact_wall_observer = artifact_wall_observer
        self._engine = engine
        self._engine_shutdown = False
        self._lease_released = False
        self._closed = False

    def collect(
        self,
        logical_requests: Sequence[LogicalTeacherRequest],
    ) -> tuple[TeacherTargets, ...]:
        if self._closed:
            raise RuntimeError("Ling teacher engine is closed")
        if not logical_requests:
            raise ValueError("Ling teacher collect requires at least one logical request")
        token_streams = tuple(
            _validate_request_token_ids(
                request,
                request_index=index,
                max_tokens=self.max_request_tokens,
                vocab_size=self.config.teacher.vocab_size,
            )
            for index, request in enumerate(logical_requests)
        )
        total_tokens = sum(map(len, token_streams))
        if total_tokens > self.max_request_tokens:
            raise ValueError(
                "Ling teacher logical-request total token count exceeds engine "
                f"window: expected at most {self.max_request_tokens}, got {total_tokens}"
            )

        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        prompts = [
            TokensPrompt(prompt_token_ids=list(token_ids)) for token_ids in token_streams
        ]
        outputs = self._engine.generate(
            prompts,
            SamplingParams(temperature=0.0, max_tokens=1),
            use_tqdm=False,
        )
        if len(outputs) != len(token_streams):
            raise RuntimeError(
                "Ling teacher output count drift: expected "
                f"{len(token_streams)}, got {len(outputs)}"
            )

        artifact_identities: list[tuple[int, Any, tuple[int, ...], str, Path]] = []
        request_ids: set[str] = set()
        paths: set[Path] = set()
        for index, (output, expected_ids) in enumerate(
            zip(outputs, token_streams, strict=True)
        ):
            if tuple(output.prompt_token_ids) != expected_ids:
                raise RuntimeError(
                    f"Ling teacher request {index} output prompt token IDs drifted"
                )
            request_id = getattr(output, "request_id", None)
            if (
                not isinstance(request_id, str)
                or not request_id
                or Path(request_id).name != request_id
                or request_id in {".", ".."}
            ):
                raise RuntimeError(
                    f"Ling teacher request {index} has invalid output request ID"
                )
            if request_id in request_ids:
                raise RuntimeError(
                    f"Ling teacher output has duplicate request ID: {request_id}"
                )
            params = output.kv_transfer_params
            if not isinstance(params, dict):
                raise RuntimeError(
                    f"Ling teacher request {index} has no kv_transfer_params"
                )
            raw_path = params.get("hidden_states_path")
            if not isinstance(raw_path, str):
                raise RuntimeError(
                    f"Ling teacher request {index} has no hidden_states_path"
                )
            path = Path(raw_path)
            expected_prefix = f"{request_id}-"
            if (
                path.parent != LING_STORAGE_PATH
                or not path.name.startswith(expected_prefix)
                or re.fullmatch(
                    re.escape(request_id) + r"-[0-9a-f]{8}\.safetensors",
                    path.name,
                )
                is None
            ):
                raise RuntimeError(
                    "Ling teacher request ID/path drift: expected fixed storage, "
                    f"external ID {request_id!r}, and one 8-hex internal nonce; got {path}"
                )
            if path in paths:
                raise RuntimeError(
                    f"Ling teacher output has duplicate artifact path: {path}"
                )
            request_ids.add(request_id)
            paths.add(path)
            artifact_identities.append(
                (index, output, expected_ids, request_id, path)
            )

        observed_result: tuple[TeacherTargets, ...] | None = None

        def load_validate_cleanup() -> tuple[TeacherTargets, ...]:
            nonlocal observed_result
            if observed_result is not None:
                raise RuntimeError(
                    "Ling teacher artifact wall observer invoked its operation twice"
                )
            validated: list[tuple[TeacherTargets, Path]] = []
            for index, _, expected_ids, _, path in artifact_identities:
                payload = self._artifact_loader(path)
                targets = validate_teacher_artifact(
                    payload,
                    expected_token_ids=expected_ids,
                    hidden_size=self.config.teacher.hidden_size,
                )
                validated.append((targets, path))
            for _, path in validated:
                self._artifact_cleanup(path)
            observed_result = tuple(targets for targets, _ in validated)
            return observed_result

        observer = self._artifact_wall_observer
        if observer is None:
            targets = load_validate_cleanup()
        else:
            targets = observer(load_validate_cleanup)
            if observed_result is None:
                raise RuntimeError(
                    "Ling teacher artifact wall observer did not execute its operation"
                )
            if targets is not observed_result:
                raise RuntimeError(
                    "Ling teacher artifact wall observer replaced its operation result"
                )
        validate_teacher_storage(
            require_empty=True,
            min_free_bytes=self._min_free_bytes,
        )
        return targets

    def close(self) -> None:
        if self._closed:
            return
        if not self._engine_shutdown:
            self._engine.llm_engine.engine_core.shutdown(
                timeout=LING_ENGINE_SHUTDOWN_TIMEOUT_SECONDS
            )
            self._engine_shutdown = True
        if not self._lease_released:
            self._storage_lease.release()
            self._lease_released = True
        self._closed = True

    def __enter__(self) -> "LingTeacher":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
