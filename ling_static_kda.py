from __future__ import annotations

import hashlib
import builtins
import dis
import enum
import inspect
import importlib.metadata as metadata
import json
import os
import stat
import struct
import sys
import types
import typing
from collections import deque
from pathlib import Path
from typing import Callable, NamedTuple

import torch
from torch import Tensor


_REQUIRED_FLA_ENV = {
    "FLA_DISABLE_BACKEND_DISPATCH": "1",
    "FLA_DISABLE_TENSOR_CACHE": "1",
    "FLA_FLASH_KDA": "0",
    "FLA_TILELANG": "0",
}
_CHUNK_SIZE = 64
_FLA_RUNTIME: "_FlaRuntime | None" = None


class _FlaRuntime(NamedTuple):
    chunk_kda_fwd: Callable[..., object]
    chunk_kda_bwd: Callable[..., object]
    prepare_chunk_indices: Callable[..., Tensor]
    l2norm_fwd: Callable[..., tuple[Tensor, Tensor]]
    l2norm_bwd: Callable[..., Tensor]


def validate_kda_environment() -> None:
    for name, expected in _REQUIRED_FLA_ENV.items():
        actual = os.environ.get(name)
        if actual != expected:
            if name == "FLA_FLASH_KDA":
                raise RuntimeError(
                    "FlashKDA is forbidden for Student training; "
                    f"require FLA_FLASH_KDA=0 before FLA import, got {actual!r}"
                )
            if name == "FLA_TILELANG":
                raise RuntimeError(
                    "TileLang is forbidden for Student training; "
                    f"require FLA_TILELANG=0 before FLA import, got {actual!r}"
                )
            raise RuntimeError(
                f"{name}={expected} is required before FLA import, got {actual!r}"
            )
    flash_train = os.environ.get("FLA_FLASH_KDA_TRAIN")
    if flash_train not in {None, "0"}:
        raise RuntimeError(
            "FLA_FLASH_KDA_TRAIN is forbidden for Student training; "
            f"got {flash_train!r}"
        )
    fla_is_imported = any(
        name == "fla" or name.startswith("fla.") for name in sys.modules
    )
    if fla_is_imported and _FLA_RUNTIME is None:
        raise RuntimeError(
            "FLA was imported before the static KDA environment was sealed"
        )


def _load_fla_runtime() -> _FlaRuntime:
    global _FLA_RUNTIME
    validate_kda_environment()
    if _FLA_RUNTIME is not None:
        return _FLA_RUNTIME
    from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
    from fla.ops.kda.chunk_bwd import chunk_kda_bwd
    from fla.ops.kda.chunk_fwd import chunk_kda_fwd
    from fla.ops.utils.index import prepare_chunk_indices

    functions = {
        "chunk_kda_fwd": chunk_kda_fwd,
        "chunk_kda_bwd": chunk_kda_bwd,
        "prepare_chunk_indices": prepare_chunk_indices,
        "l2norm_fwd": l2norm_fwd,
        "l2norm_bwd": l2norm_bwd,
    }
    for name, function in functions.items():
        if not callable(function) or hasattr(function, "_torchdynamo_disable"):
            raise RuntimeError(
                f"static KDA raw implementation drift for {name}: {function!r}"
            )
    _FLA_RUNTIME = _FlaRuntime(**functions)
    return _FLA_RUNTIME


def _validate_kda_metadata(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    cu_seqlens: Tensor,
) -> None:
    tensors = (q, k, v, g, beta, a_log, dt_bias, cu_seqlens)
    if any(tensor.device != q.device for tensor in tensors):
        raise RuntimeError("static KDA inputs must share one CUDA device")
    if q.dtype is not torch.bfloat16:
        raise RuntimeError(f"static KDA q must be BF16, got {q.dtype}")
    if k.dtype is not torch.bfloat16 or v.dtype is not torch.bfloat16:
        raise RuntimeError("static KDA k and v must be BF16")
    if g.dtype is not torch.bfloat16 or beta.dtype is not torch.bfloat16:
        raise RuntimeError("static KDA g and beta must be BF16")
    if a_log.dtype is not torch.float32 or dt_bias.dtype is not torch.float32:
        raise RuntimeError("static KDA A_log and dt_bias must be FP32")
    if cu_seqlens.dtype is not torch.int32 or cu_seqlens.ndim != 1:
        raise RuntimeError("static KDA cu_seqlens must be one-dimensional int32")
    if q.ndim != 4 or tuple(k.shape) != tuple(q.shape):
        raise RuntimeError(
            f"static KDA q/k shape drift: q={tuple(q.shape)}, k={tuple(k.shape)}"
        )
    batch, tokens, heads, width = q.shape
    if batch != 1 or heads <= 0 or width <= 0 or width > 256:
        raise RuntimeError(
            "static KDA requires flattened batch=1 and head width <=256, "
            f"got {tuple(q.shape)}"
        )
    if tuple(v.shape) != (batch, tokens, heads, width):
        raise RuntimeError(f"static KDA v shape drift: got {tuple(v.shape)}")
    if tuple(g.shape) != tuple(v.shape):
        raise RuntimeError(f"static KDA g shape drift: got {tuple(g.shape)}")
    if tuple(beta.shape) != (batch, tokens, heads):
        raise RuntimeError(f"static KDA beta shape drift: got {tuple(beta.shape)}")
    if tuple(a_log.shape) != (heads,):
        raise RuntimeError(f"static KDA A_log shape drift: got {tuple(a_log.shape)}")
    if tuple(dt_bias.shape) != (heads * width,):
        raise RuntimeError(
            f"static KDA dt_bias shape drift: got {tuple(dt_bias.shape)}"
        )
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise RuntimeError("static KDA requires contiguous inputs")


def _validate_real_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    cu_seqlens: Tensor,
) -> None:
    _validate_kda_metadata(q, k, v, g, beta, a_log, dt_bias, cu_seqlens)
    if q.device.type != "cuda":
        raise RuntimeError(f"static KDA requires CUDA inputs, got {q.device}")


def _validate_grad_output_metadata(v: Tensor, grad_output: Tensor) -> None:
    if grad_output.device != v.device:
        raise RuntimeError(
            "static KDA grad_output device drift: "
            f"expected {v.device}, got {grad_output.device}"
        )
    if grad_output.dtype is not v.dtype:
        raise RuntimeError(
            "static KDA grad_output dtype drift: "
            f"expected {v.dtype}, got {grad_output.dtype}"
        )
    if tuple(grad_output.shape) != tuple(v.shape):
        raise RuntimeError(
            "static KDA grad_output shape drift: "
            f"expected {tuple(v.shape)}, got {tuple(grad_output.shape)}"
        )
    if not grad_output.is_contiguous():
        raise RuntimeError("static KDA grad_output must be contiguous")


def _raw_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    cu_seqlens: Tensor,
    *,
    disable_recompute: bool,
) -> tuple[object, ...]:
    runtime = _load_fla_runtime()
    q_normalized, q_rstd = runtime.l2norm_fwd(q)
    k_normalized, k_rstd = runtime.l2norm_fwd(k)
    chunk_indices = runtime.prepare_chunk_indices(cu_seqlens, _CHUNK_SIZE)
    outputs = runtime.chunk_kda_fwd(
        q=q_normalized,
        k=k_normalized,
        v=v,
        g=g,
        beta=beta,
        scale=q.shape[-1] ** -0.5,
        initial_state=None,
        output_final_state=False,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=_CHUNK_SIZE,
        safe_gate=True,
        lower_bound=-5.0,
        use_gate_in_kernel=True,
        A_log=a_log,
        dt_bias=dt_bias,
        disable_recompute=disable_recompute,
    )
    return (
        q_normalized,
        q_rstd,
        k_normalized,
        k_rstd,
        chunk_indices,
        *outputs,
    )


@torch.library.custom_op(
    "ling::kda_fwd",
    mutates_args=(),
    device_types="cuda",
)
def _kda_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    cu_seqlens: Tensor,
) -> Tensor:
    _validate_real_inputs(q, k, v, g, beta, A_log, dt_bias, cu_seqlens)
    values = _raw_forward(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        cu_seqlens,
        disable_recompute=False,
    )
    output = values[5]
    if not isinstance(output, Tensor) or tuple(output.shape) != tuple(v.shape):
        raise RuntimeError(
            "static KDA forward output shape drift: "
            f"expected {tuple(v.shape)}, got {getattr(output, 'shape', None)}"
        )
    return output.to(q)


@_kda_fwd.register_fake
def _kda_fwd_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    cu_seqlens: Tensor,
) -> Tensor:
    _validate_kda_metadata(q, k, v, g, beta, A_log, dt_bias, cu_seqlens)
    return torch.empty_like(v)


@torch.library.custom_op(
    "ling::kda_bwd",
    mutates_args=(),
    device_types="cuda",
)
def _kda_bwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    cu_seqlens: Tensor,
    grad_output: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _validate_real_inputs(q, k, v, g, beta, A_log, dt_bias, cu_seqlens)
    _validate_grad_output_metadata(v, grad_output)
    runtime = _load_fla_runtime()
    values = _raw_forward(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        cu_seqlens,
        disable_recompute=True,
    )
    (
        q_normalized,
        q_rstd,
        k_normalized,
        k_rstd,
        chunk_indices,
        _output,
        _final_state,
        g_cumsum,
        aqk,
        akk,
        w,
        u,
        qg,
        kg,
        v_new,
        h,
        initial_state,
    ) = values
    gradients = runtime.chunk_kda_bwd(
        q=q_normalized,
        k=k_normalized,
        v=v,
        beta=beta,
        Aqk=aqk,
        Akk=akk,
        scale=q.shape[-1] ** -0.5,
        initial_state=initial_state,
        do=grad_output,
        dht=None,
        g=g_cumsum,
        g_org=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=_CHUNK_SIZE,
        safe_gate=True,
        lower_bound=-5.0,
        use_gate_in_kernel=True,
        A_log=A_log,
        dt_bias=dt_bias,
        disable_recompute=True,
        w=w,
        u=u,
        qg=qg,
        kg=kg,
        v_new=v_new,
        h=h,
    )
    dq, dk, dv, dbeta, dg, _dh0, da_log, ddt_bias = gradients
    dq = runtime.l2norm_bwd(q_normalized, q_rstd, dq)
    dk = runtime.l2norm_bwd(k_normalized, k_rstd, dk)
    return (
        dq.to(q),
        dk.to(k),
        dv.to(v),
        dg.to(g),
        dbeta.to(beta),
        da_log.to(A_log),
        ddt_bias.to(dt_bias),
    )


@_kda_bwd.register_fake
def _kda_bwd_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    cu_seqlens: Tensor,
    grad_output: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _validate_kda_metadata(q, k, v, g, beta, A_log, dt_bias, cu_seqlens)
    _validate_grad_output_metadata(v, grad_output)
    return tuple(
        torch.empty_like(tensor)
        for tensor in (q, k, v, g, beta, A_log, dt_bias)
    )


def _setup_kda_context(ctx: object, inputs: tuple[Tensor, ...], output: Tensor) -> None:
    del output
    ctx.save_for_backward(*inputs)  # type: ignore[attr-defined]


def _backward_kda_context(
    ctx: object,
    grad_output: Tensor,
) -> tuple[Tensor | None, ...]:
    q, k, v, g, beta, a_log, dt_bias, cu_seqlens = ctx.saved_tensors  # type: ignore[attr-defined]
    gradients = torch.ops.ling.kda_bwd.default(
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        cu_seqlens,
        grad_output.contiguous(),
    )
    return (*gradients, None)


torch.library.register_autograd(
    torch.ops.ling.kda_fwd.default,
    _backward_kda_context,
    setup_context=_setup_kda_context,
)


def static_kda(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    cu_seqlens: Tensor,
) -> Tensor:
    return torch.ops.ling.kda_fwd.default(
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        cu_seqlens,
    )


def static_kda_source_digest() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _secure_provider_source_identity(
    path: Path,
    distribution_root: Path,
) -> tuple[str, dict[str, object]]:
    if not path.is_absolute():
        raise RuntimeError(f"static KDA provider source path is not absolute: {path}")
    try:
        distribution_relative = path.relative_to(distribution_root).as_posix()
        runtime_relative = path.relative_to(Path(sys.prefix).absolute()).as_posix()
        before = os.lstat(path)
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"static KDA provider source is outside the pinned distribution: {path}"
        ) from error
    if stat.S_ISLNK(before.st_mode):
        raise RuntimeError(f"static KDA provider source is a symlink: {path}")
    if not stat.S_ISREG(before.st_mode):
        raise RuntimeError(f"static KDA provider source is not regular: {path}")
    if before.st_uid != os.getuid():
        raise RuntimeError(
            "static KDA provider source owner drift: "
            f"expected uid {os.getuid()}, got {before.st_uid}: {path}"
        )
    if before.st_nlink != 1:
        raise RuntimeError(
            "static KDA provider source link-count drift: "
            f"expected 1, got {before.st_nlink}: {path}"
        )
    identity = lambda value: (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_uid,
        value.st_nlink,
        stat.S_IFMT(value.st_mode),
    )
    descriptor: int | None = None
    digest = hashlib.sha256()
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        opened = os.fstat(descriptor)
        if identity(opened) != identity(before):
            raise RuntimeError(
                f"static KDA provider source changed while opening: {path}"
            )
        while True:
            block = os.read(descriptor, 1024 * 1024)
            if not block:
                break
            digest.update(block)
        after_read = os.fstat(descriptor)
        after_path = os.lstat(path)
        if (
            identity(after_read) != identity(before)
            or identity(after_path) != identity(before)
        ):
            raise RuntimeError(
                f"static KDA provider source changed while reading: {path}"
            )
    except OSError as error:
        raise RuntimeError(
            f"failed securely reading static KDA provider source {path}: {error}"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return runtime_relative, {
        "distribution_relative_path": distribution_relative,
        "sha256": digest.hexdigest(),
        "device": before.st_dev,
        "inode": before.st_ino,
        "size": before.st_size,
        "owner_uid": before.st_uid,
        "nlink": before.st_nlink,
        "regular": True,
    }


def _canonical_json_digest(payload: object) -> str:
    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            "static KDA identity payload is not canonical JSON"
        ) from error
    return hashlib.sha256(encoded).hexdigest()


def _canonical_symbol(value: object, label: str) -> dict[str, str]:
    module_name = getattr(value, "__module__", None)
    qualname = getattr(value, "__qualname__", None)
    if not isinstance(qualname, str) or not qualname:
        qualname = getattr(value, "__name__", None)
    if (
        not isinstance(module_name, str)
        or not module_name
        or not isinstance(qualname, str)
        or not qualname
    ):
        raise RuntimeError(
            f"static KDA cannot safely canonicalize {label} symbol"
        )
    return {"module": module_name, "qualname": qualname}


def _canonical_annotation(
    value: object,
    *,
    active: set[int],
) -> object:
    if value is inspect.Parameter.empty:
        return {"kind": "empty"}
    if value is Ellipsis:
        return {"kind": "ellipsis"}
    if value is None:
        return {"kind": "none"}
    origin = typing.get_origin(value)
    if origin is not None:
        return {
            "kind": "generic",
            "origin": _canonical_annotation(origin, active=active),
            "arguments": [
                _canonical_annotation(argument, active=active)
                for argument in typing.get_args(value)
            ],
        }
    if isinstance(value, type):
        return {"kind": "type", **_canonical_symbol(value, "annotation")}
    if type(value).__module__ == "typing":
        name = getattr(value, "_name", None)
        if (
            not isinstance(name, str)
            or not name
            or getattr(typing, name, None) is not value
        ):
            raise RuntimeError(
                "static KDA cannot safely canonicalize typing annotation"
            )
        return {"kind": "typing-special", "name": name}
    if type(value).__module__ == "torch" and (
        type(value).__qualname__ == "tensortype"
    ):
        return {"kind": "torch-tensor-type", **_canonical_symbol(value, "annotation")}
    if isinstance(value, str):
        return {"kind": "forward-reference", "value": value}
    raise RuntimeError(
        "static KDA cannot safely canonicalize callable annotation of type "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _canonical_signature(
    function: Callable[..., object],
    *,
    follow_wrapped: bool,
    active: set[int],
    graph: "_CallableIdentityGraph | None" = None,
) -> dict[str, object]:
    try:
        signature = inspect.signature(function, follow_wrapped=follow_wrapped)
    except (TypeError, ValueError) as error:
        raise RuntimeError("static KDA callable signature is not inspectable") from error
    parameters: list[dict[str, object]] = []
    for parameter in signature.parameters.values():
        parameters.append(
            {
                "name": parameter.name,
                "kind": parameter.kind.name,
                "default": (
                    {"kind": "empty"}
                    if parameter.default is inspect.Parameter.empty
                    else _canonical_value(
                        parameter.default,
                        active=active,
                        graph=graph,
                    )
                ),
                "annotation": _canonical_annotation(
                    parameter.annotation,
                    active=active,
                ),
            }
        )
    return {
        "parameters": parameters,
        "return_annotation": _canonical_annotation(
            signature.return_annotation,
            active=active,
        ),
    }


def _canonical_code_object(
    code: types.CodeType,
    *,
    active: set[int],
    graph: "_CallableIdentityGraph | None" = None,
) -> dict[str, object]:
    exception_table = getattr(code, "co_exceptiontable", None)
    if exception_table is not None and not isinstance(exception_table, bytes):
        raise RuntimeError(
            "static KDA code exception table has an unsafe identity type"
        )
    identity = id(code)
    if identity in active:
        raise RuntimeError("static KDA cannot safely canonicalize recursive code")
    active.add(identity)
    try:
        constants = [
            _canonical_value(value, active=active, graph=graph)
            for value in code.co_consts
        ]
        return {
            "bytecode_hex": code.co_code.hex(),
            "exceptiontable_hex": (
                None if exception_table is None else exception_table.hex()
            ),
            "constants": constants,
            "names": list(code.co_names),
            "varnames": list(code.co_varnames),
            "freevars": list(code.co_freevars),
            "cellvars": list(code.co_cellvars),
            "argcount": code.co_argcount,
            "posonlyargcount": code.co_posonlyargcount,
            "kwonlyargcount": code.co_kwonlyargcount,
            "nlocals": code.co_nlocals,
            "stacksize": code.co_stacksize,
            "flags": code.co_flags,
            "name": code.co_name,
            "firstlineno": code.co_firstlineno,
        }
    finally:
        active.remove(identity)


def _canonical_local_callable_payload(
    function: Callable[..., object],
    *,
    active: set[int],
    graph: "_CallableIdentityGraph",
    include_globals: bool,
) -> dict[str, object]:
    if not isinstance(function, types.FunctionType):
        raise RuntimeError(
            "static KDA cannot safely canonicalize callable of type "
            f"{type(function).__module__}.{type(function).__qualname__}"
        )
    module_name = getattr(function, "__module__", None)
    qualname = getattr(function, "__qualname__", None)
    if not isinstance(module_name, str) or not module_name:
        raise RuntimeError("static KDA callable module identity is missing")
    if not isinstance(qualname, str) or not qualname:
        raise RuntimeError("static KDA callable qualname identity is missing")
    defaults = function.__defaults__
    if defaults is not None and not isinstance(defaults, tuple):
        raise RuntimeError("static KDA callable defaults identity is malformed")
    kwdefaults = function.__kwdefaults__
    if kwdefaults is not None and not isinstance(kwdefaults, dict):
        raise RuntimeError("static KDA callable kwdefaults identity is malformed")
    closure = function.__closure__
    if closure is not None and len(closure) != len(function.__code__.co_freevars):
        raise RuntimeError("static KDA callable closure identity is malformed")
    closure_payload: list[dict[str, object]] = []
    for freevar, cell in zip(
        function.__code__.co_freevars,
        closure or (),
        strict=True,
    ):
        try:
            contents = cell.cell_contents
        except ValueError as error:
            raise RuntimeError(
                "static KDA cannot safely canonicalize empty closure cell"
            ) from error
        closure_payload.append(
            {
                "freevar": freevar,
                "contents": _canonical_value(
                    contents,
                    active=active,
                    graph=graph,
                ),
            }
        )
    wrapped = getattr(function, "__wrapped__", None)
    if wrapped is not None and not isinstance(wrapped, types.FunctionType):
        raise RuntimeError("static KDA callable wrapper is not a Python function")
    payload = {
        "module": module_name,
        "qualname": qualname,
        "signature": _canonical_signature(
            function,
            follow_wrapped=True,
            active=active,
            graph=graph,
        ),
        "implementation_signature": _canonical_signature(
            function,
            follow_wrapped=False,
            active=active,
            graph=graph,
        ),
        "code": _canonical_code_object(
            function.__code__,
            active=active,
            graph=graph,
        ),
        "defaults": _canonical_value(defaults, active=active, graph=graph),
        "kwdefaults": _canonical_value(
            kwdefaults,
            active=active,
            graph=graph,
        ),
        "closure": closure_payload,
        "wrapped": None if wrapped is None else graph.reference(wrapped),
    }
    payload["globals"] = (
        graph.referenced_globals(function)
        if include_globals
        else {"kind": "secure-external-source-boundary"}
    )
    return payload


class _CallableIdentityGraph:
    def __init__(self, root: types.FunctionType) -> None:
        module_name = getattr(root, "__module__", None)
        if not isinstance(module_name, str) or not module_name:
            raise RuntimeError("static KDA callable module identity is missing")
        self._root_namespace = (
            "fla" if module_name == "fla" or module_name.startswith("fla.")
            else module_name
        )
        self._object_nodes: dict[int, int] = {}
        self.nodes: list[dict[str, object]] = []
        self.source_objects: list[object] = []

    def _recursive_python(self, function: types.FunctionType) -> bool:
        module_name = getattr(function, "__module__", None)
        if self._root_namespace == "fla":
            return isinstance(module_name, str) and (
                module_name == "fla" or module_name.startswith("fla.")
            )
        return module_name == self._root_namespace

    def _reserve(self, value: object, kind: str) -> tuple[int, bool]:
        identity = id(value)
        existing = self._object_nodes.get(identity)
        if existing is not None:
            return existing, False
        node_id = len(self.nodes)
        self._object_nodes[identity] = node_id
        self.nodes.append({"node_id": node_id, "kind": kind})
        return node_id, True

    def reference(self, value: object) -> dict[str, object]:
        if isinstance(value, types.FunctionType):
            return self._function_reference(value)
        type_module = type(value).__module__
        type_name = type(value).__qualname__
        if type_module == "triton.runtime.jit" and type_name in {
            "JITFunction",
            "ConstexprFunction",
        }:
            return self._triton_jit_reference(value)
        if type_module in {"triton.runtime.autotuner", "fla.ops.utils.cache"} and (
            type_name in {"Autotuner", "Heuristics", "CachedAutotuner"}
        ):
            return self._triton_wrapper_reference(value)
        if type_module == "functools" and type_name == "_lru_cache_wrapper":
            return self._lru_cache_reference(value)
        raise RuntimeError(
            "static KDA cannot safely canonicalize global callable/kernel of type "
            f"{type_module}.{type_name}"
        )

    @staticmethod
    def _reference(node_id: int) -> dict[str, object]:
        return {"kind": "reference", "node_id": node_id}

    def _function_reference(
        self,
        function: types.FunctionType,
    ) -> dict[str, object]:
        if function.__builtins__ is not builtins.__dict__:
            raise RuntimeError(
                "static KDA Python function builtins must be the exact "
                "standard builtins namespace"
            )
        node_id, created = self._reserve(function, "python-function")
        if not created:
            return self._reference(node_id)
        self.source_objects.append(function)
        self.nodes[node_id]["identity"] = _canonical_local_callable_payload(
            function,
            active=set(),
            graph=self,
            include_globals=self._recursive_python(function),
        )
        return self._reference(node_id)

    def _triton_jit_reference(self, value: object) -> dict[str, object]:
        node_id, created = self._reserve(value, "triton-jit")
        if not created:
            return self._reference(node_id)
        function = getattr(value, "fn", None)
        if not isinstance(function, types.FunctionType):
            raise RuntimeError("static KDA Triton JIT object has no Python function")
        self.source_objects.extend((value, function))
        attributes: dict[str, object] = {}
        for name in (
            "arg_names",
            "constexprs",
            "do_not_specialize",
            "do_not_specialize_on_alignment",
            "debug",
            "noinline",
            "version",
            "module",
            "starting_line_number",
        ):
            if hasattr(value, name):
                attributes[name] = _canonical_immutable_configuration(
                    getattr(value, name),
                    f"Triton JIT {name}",
                )
        self.nodes[node_id]["identity"] = {
            "type": _canonical_symbol(type(value), "Triton JIT type"),
            "python_function": self._function_reference(function),
            "configuration": attributes,
        }
        return self._reference(node_id)

    def _class_attribute_identity(
        self,
        owner: type,
        name: str,
    ) -> object:
        try:
            inspect.getattr_static(owner, name)
            value = getattr(owner, name)
        except Exception as error:
            raise RuntimeError(
                "static KDA bound class attribute cannot be resolved: "
                f"{owner.__module__}.{owner.__qualname__}.{name}"
            ) from error
        if isinstance(value, types.MethodType):
            return self._bound_method_identity(value)
        if isinstance(value, types.FunctionType) or callable(value):
            return self.reference(value)
        return _canonical_receiver_constant(
            value,
            f"bound class attribute {owner.__qualname__}.{name}",
        )

    def _referenced_class_attributes(
        self,
        owner: type,
        function: types.FunctionType,
    ) -> list[dict[str, object]]:
        if function.__code__.co_argcount < 1:
            raise RuntimeError("static KDA bound class method has no receiver argument")
        receiver_name = function.__code__.co_varnames[0]
        references: list[dict[str, object]] = []
        seen: set[str] = set()
        instructions = list(dis.get_instructions(function))
        for index, instruction in enumerate(instructions):
            if (
                instruction.opname != "LOAD_FAST"
                or instruction.argval != receiver_name
            ):
                continue
            next_index = index + 1
            if next_index >= len(instructions) or instructions[
                next_index
            ].opname not in {"LOAD_ATTR", "LOAD_METHOD"}:
                if issubclass(owner, enum.Enum):
                    continue
                raise RuntimeError(
                    "static KDA cannot safely canonicalize dynamic bound class "
                    "receiver use"
                )
            name = instructions[next_index].argval
            if not isinstance(name, str) or not name:
                raise RuntimeError(
                    "static KDA bound class attribute bytecode is malformed"
                )
            if name in seen:
                continue
            seen.add(name)
            references.append(
                {
                    "name": name,
                    "identity": self._class_attribute_identity(owner, name),
                }
            )
        return references

    def _class_receiver_reference(
        self,
        owner: type,
        function: types.FunctionType,
    ) -> dict[str, object]:
        metaclass = type(owner)
        if metaclass not in {type, enum.EnumMeta}:
            raise RuntimeError(
                "static KDA bound class receiver has an unsupported metaclass"
            )
        node_id, created = self._reserve(owner, "bound-class-receiver")
        if not created:
            return self._reference(node_id)
        self.source_objects.extend((owner, metaclass, *owner.__mro__))
        enum_members: list[dict[str, object]] | None = None
        if issubclass(owner, enum.Enum):
            enum_members = [
                {
                    "name": name,
                    "canonical_name": member.name,
                    "value": _canonical_receiver_constant(
                        member.value,
                        f"bound enum member {owner.__qualname__}.{name}",
                    ),
                }
                for name, member in owner.__members__.items()
            ]
        try:
            inspect.getattr_static(owner, "DEFAULT")
        except AttributeError:
            default: object = {"kind": "missing"}
        else:
            default = self._class_attribute_identity(owner, "DEFAULT")
        self.nodes[node_id]["identity"] = {
            "class": _canonical_symbol(owner, "bound class receiver"),
            "metaclass": _canonical_symbol(
                metaclass,
                "bound class receiver metaclass",
            ),
            "mro": [
                _canonical_symbol(base, "bound class receiver MRO")
                for base in owner.__mro__
            ],
            "enum_members": enum_members,
            "default": default,
            "referenced_class_attributes": self._referenced_class_attributes(
                owner,
                function,
            ),
        }
        return self._reference(node_id)

    def _bound_method_identity(self, value: types.MethodType) -> object:
        function = value.__func__
        owner = value.__self__
        if not isinstance(function, types.FunctionType):
            raise RuntimeError("static KDA bound method function is unsafe")
        if not isinstance(owner, type):
            raise RuntimeError(
                "static KDA ordinary instance receiver is not provably immutable"
            )
        method_name = getattr(value, "__name__", None)
        if not isinstance(method_name, str) or not method_name:
            raise RuntimeError("static KDA bound class method name is missing")
        try:
            descriptor = inspect.getattr_static(owner, method_name)
        except AttributeError as error:
            raise RuntimeError(
                "static KDA bound class method descriptor is missing"
            ) from error
        if (
            not isinstance(descriptor, classmethod)
            or descriptor.__func__ is not function
        ):
            raise RuntimeError(
                "static KDA bound class method executable identity drift"
            )
        self.source_objects.extend((value, function, owner))
        return {
            "kind": "bound-class-method",
            "function": self._function_reference(function),
            "receiver": self._class_receiver_reference(owner, function),
        }

    def _triton_wrapper_reference(self, value: object) -> dict[str, object]:
        node_id, created = self._reserve(value, "triton-kernel-wrapper")
        if not created:
            return self._reference(node_id)
        self.source_objects.append(value)
        function = getattr(value, "fn", None)
        if function is None:
            raise RuntimeError("static KDA Triton wrapper has no kernel function")
        type_name = type(value).__qualname__
        if type_name == "Heuristics":
            values = getattr(value, "values", None)
            if not isinstance(values, dict) or not all(
                type(name) is str for name in values
            ):
                raise RuntimeError("static KDA Triton heuristics are malformed")
            heuristic_values = {
                name: self.reference(heuristic)
                for name, heuristic in sorted(values.items())
            }
            configuration = {
                "arg_names": _canonical_immutable_configuration(
                    getattr(value, "arg_names", None),
                    "Triton heuristic arg_names",
                ),
                "values": heuristic_values,
            }
        else:
            configs = getattr(value, "configs", None)
            if not isinstance(configs, list) or not configs:
                raise RuntimeError("static KDA Triton autotuner configs are malformed")
            configuration = {
                "arg_names": _canonical_immutable_configuration(
                    getattr(value, "arg_names", None),
                    "Triton autotuner arg_names",
                ),
                "configs": [
                    _canonical_triton_config(config, self) for config in configs
                ],
            }
            for name in (
                "keys",
                "reset_to_zero",
                "restore_value",
                "num_warmups",
                "num_reps",
                "use_cuda_graph",
                "configs_top_k",
                "cache_results",
                "kernel_name",
            ):
                if hasattr(value, name):
                    configuration[name] = _canonical_immutable_configuration(
                        getattr(value, name),
                        f"Triton autotuner {name}",
                    )
            for name in (
                "perf_model",
                "early_config_prune",
                "user_defined_pre_hook",
                "user_defined_post_hook",
            ):
                item = getattr(value, name, None)
                if item in {None, False}:
                    configuration[name] = _canonical_immutable_configuration(
                        item,
                        f"Triton autotuner {name}",
                    )
                elif callable(item):
                    configuration[name] = self.reference(item)
                else:
                    raise RuntimeError(
                        f"static KDA Triton autotuner {name} is dynamic"
                    )
        self.nodes[node_id]["identity"] = {
            "type": _canonical_symbol(type(value), "Triton wrapper type"),
            "kernel": self.reference(function),
            "configuration": configuration,
        }
        return self._reference(node_id)

    def _lru_cache_reference(self, value: object) -> dict[str, object]:
        node_id, created = self._reserve(value, "lru-cache-wrapper")
        if not created:
            return self._reference(node_id)
        wrapped = getattr(value, "__wrapped__", None)
        parameters = getattr(value, "cache_parameters", None)
        if not isinstance(wrapped, types.FunctionType) or not callable(parameters):
            raise RuntimeError("static KDA LRU callable identity is malformed")
        self.source_objects.extend((value, wrapped))
        self.nodes[node_id]["identity"] = {
            "type": _canonical_symbol(type(value), "LRU wrapper type"),
            "wrapped": self._function_reference(wrapped),
            "configuration": _canonical_immutable_configuration(
                parameters(),
                "LRU cache configuration",
            ),
        }
        return self._reference(node_id)

    def referenced_globals(
        self,
        function: types.FunctionType,
    ) -> list[dict[str, object]]:
        instructions = list(dis.get_instructions(function))
        references: list[dict[str, object]] = []
        seen: set[tuple[str, tuple[str, ...]]] = set()
        for index, instruction in enumerate(instructions):
            if instruction.opname not in {"LOAD_GLOBAL", "LOAD_NAME"}:
                continue
            name = instruction.argval
            if not isinstance(name, str) or not name:
                raise RuntimeError("static KDA global bytecode name is malformed")
            if name in function.__globals__:
                value = function.__globals__[name]
                scope = "module-global"
            elif hasattr(builtins, name):
                value = getattr(builtins, name)
                scope = "builtin"
            else:
                raise RuntimeError(f"static KDA referenced global {name!r} is missing")
            attributes: list[str] = []
            cursor = index + 1
            while cursor < len(instructions) and instructions[cursor].opname in {
                "LOAD_ATTR",
                "LOAD_METHOD",
            }:
                attribute = instructions[cursor].argval
                if not isinstance(attribute, str) or not attribute:
                    raise RuntimeError(
                        "static KDA global attribute bytecode is malformed"
                    )
                attributes.append(attribute)
                try:
                    value = getattr(value, attribute)
                except Exception as error:
                    raise RuntimeError(
                        "static KDA referenced global attribute cannot be resolved: "
                        f"{name}.{'.'.join(attributes)}"
                    ) from error
                cursor += 1
            key = (name, tuple(attributes))
            if key in seen:
                continue
            seen.add(key)
            try:
                value_identity = self.global_value(value)
            except RuntimeError as error:
                path = ".".join((name, *attributes))
                raise RuntimeError(
                    "static KDA cannot bind referenced global "
                    f"{function.__module__}.{function.__qualname__}:{path}: "
                    f"{error}"
                ) from error
            references.append(
                {
                    "name": name,
                    "scope": scope,
                    "attributes": attributes,
                    "identity": value_identity,
                }
            )
        return references

    def global_value(self, value: object) -> object:
        if isinstance(value, types.ModuleType):
            raise RuntimeError("static KDA referenced a dynamic module global")
        if isinstance(value, types.FunctionType) or (
            type(value).__module__ in {
                "triton.runtime.jit",
                "triton.runtime.autotuner",
                "fla.ops.utils.cache",
                "functools",
            }
        ):
            return self.reference(value)
        if isinstance(value, types.MethodType):
            return self._bound_method_identity(value)
        if inspect.isbuiltin(value):
            module_name = getattr(value, "__module__", None)
            qualname = getattr(value, "__qualname__", None)
            if isinstance(module_name, str) and module_name and isinstance(
                qualname, str
            ) and qualname:
                self.source_objects.append(value)
                return {
                    "kind": "builtin-callable",
                    "symbol": _canonical_symbol(value, "builtin callable"),
                    "type": _canonical_symbol(
                        type(value),
                        "builtin callable type",
                    ),
                }
            owner = getattr(value, "__self__", None)
            method_name = getattr(value, "__name__", None)
            if owner is None or not isinstance(method_name, str) or not method_name:
                raise RuntimeError("static KDA builtin callable identity is missing")
            try:
                inspect.getattr_static(type(owner), method_name)
            except AttributeError as error:
                raise RuntimeError(
                    "static KDA builtin bound method descriptor is missing"
                ) from error
            return {
                "kind": "builtin-bound-method",
                "owner_type": _canonical_symbol(
                    type(owner),
                    "builtin bound method owner",
                ),
                "method_name": method_name,
            }
        if isinstance(value, type):
            existing = self._object_nodes.get(id(value))
            if existing is not None:
                return self._reference(existing)
            self.source_objects.append(value)
            return {"kind": "type", **_canonical_symbol(value, "global type")}
        if isinstance(value, enum.Enum):
            self.source_objects.append(type(value))
            return {
                "kind": "enum",
                "type": _canonical_symbol(type(value), "global enum"),
                "name": value.name,
            }
        value_type = type(value)
        if value_type.__module__ == "torch" and value_type.__qualname__ == "dtype":
            return {"kind": "torch-dtype", "value": str(value)}
        if value_type.__module__ == "triton.language.core" and (
            value_type.__qualname__ == "dtype"
        ):
            self.source_objects.append(type(value))
            return {"kind": "triton-dtype", "value": str(value)}
        if value_type.__module__ == "triton.language.core" and (
            value_type.__qualname__ == "constexpr"
        ):
            contents = getattr(value, "value", None)
            return {
                "kind": "triton-constexpr",
                "value": _canonical_immutable_configuration(
                    contents,
                    "Triton constexpr",
                ),
            }
        if type(value) in {
            type(None),
            bool,
            int,
            float,
            complex,
            str,
            bytes,
            tuple,
            frozenset,
        }:
            return _canonical_immutable_configuration(value, "global constant")
        raise RuntimeError(
            "static KDA cannot safely canonicalize mutable/dynamic global of type "
            f"{value_type.__module__}.{value_type.__qualname__}"
        )


def _canonical_receiver_constant(value: object, label: str) -> object:
    if isinstance(value, enum.Enum):
        return {
            "kind": "enum-member",
            "type": _canonical_symbol(type(value), label),
            "name": value.name,
            "value": _canonical_receiver_constant(value.value, label),
        }
    if type(value) in {
        type(None),
        bool,
        int,
        float,
        complex,
        str,
        bytes,
    }:
        return _canonical_immutable_configuration(value, label)
    if type(value) is tuple:
        return {
            "kind": "tuple",
            "items": [
                _canonical_receiver_constant(item, label) for item in value
            ],
        }
    if type(value) is frozenset:
        items = [_canonical_receiver_constant(item, label) for item in value]
        items.sort(key=_canonical_json_digest)
        return {"kind": "frozenset", "items": items}
    raise RuntimeError(
        f"static KDA {label} has mutable/dynamic receiver state of type "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _canonical_immutable_configuration(value: object, label: str) -> object:
    if value is None:
        return {"kind": "none"}
    if type(value) is bool:
        return {"kind": "bool", "value": value}
    if type(value) is int:
        return {"kind": "int", "value": str(value)}
    if type(value) is float:
        return {"kind": "float64", "hex": struct.pack(">d", value).hex()}
    if type(value) is complex:
        return {
            "kind": "complex128",
            "real_hex": struct.pack(">d", value.real).hex(),
            "imag_hex": struct.pack(">d", value.imag).hex(),
        }
    value_type = type(value)
    if value_type.__module__ == "torch" and value_type.__qualname__ == "dtype":
        return {"kind": "torch-dtype", "value": str(value)}
    if value_type.__module__ == "triton.language.core" and (
        value_type.__qualname__ == "dtype"
    ):
        return {"kind": "triton-dtype", "value": str(value)}
    if value_type.__module__ == "triton.language.core" and (
        value_type.__qualname__ == "constexpr"
    ):
        return {
            "kind": "triton-constexpr",
            "value": _canonical_immutable_configuration(
                getattr(value, "value", None),
                "Triton constexpr",
            ),
        }
    if isinstance(value, enum.Enum):
        return {
            "kind": "enum",
            "type": _canonical_symbol(type(value), "value enum"),
            "name": value.name,
        }
    if type(value) is str:
        return {"kind": "str", "value": value}
    if type(value) is bytes:
        return {"kind": "bytes", "hex": value.hex()}
    if type(value) in {tuple, list}:
        return {
            "kind": "tuple" if type(value) is tuple else "list",
            "items": [
                _canonical_immutable_configuration(item, label) for item in value
            ],
        }
    if type(value) in {set, frozenset}:
        items = [_canonical_immutable_configuration(item, label) for item in value]
        items.sort(key=_canonical_json_digest)
        return {
            "kind": "set" if type(value) is set else "frozenset",
            "items": items,
        }
    if type(value) is dict:
        if not all(type(key) is str for key in value):
            raise RuntimeError(f"static KDA {label} keys are not strings")
        return {
            "kind": "dict",
            "items": {
                key: _canonical_immutable_configuration(item, label)
                for key, item in sorted(value.items())
            },
        }
    raise RuntimeError(
        f"static KDA {label} has mutable/dynamic type "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _canonical_triton_config(
    value: object,
    graph: _CallableIdentityGraph,
) -> dict[str, object]:
    if (
        type(value).__module__ != "triton.runtime.autotuner"
        or type(value).__qualname__ != "Config"
    ):
        raise RuntimeError("static KDA Triton autotuner config type drift")
    graph.source_objects.append(value)
    payload: dict[str, object] = {
        "type": _canonical_symbol(type(value), "Triton config type")
    }
    for name in (
        "kwargs",
        "num_warps",
        "num_stages",
        "num_ctas",
        "maxnreg",
        "ir_override",
    ):
        payload[name] = _canonical_immutable_configuration(
            getattr(value, name, None),
            f"Triton config {name}",
        )
    pre_hook = getattr(value, "pre_hook", None)
    payload["pre_hook"] = (
        _canonical_immutable_configuration(None, "Triton config pre_hook")
        if pre_hook is None
        else graph.reference(pre_hook)
    )
    return payload


def _build_canonical_callable_payload(
    function: Callable[..., object],
) -> tuple[dict[str, object], _CallableIdentityGraph]:
    if not isinstance(function, types.FunctionType):
        raise RuntimeError(
            "static KDA cannot safely canonicalize callable of type "
            f"{type(function).__module__}.{type(function).__qualname__}"
        )
    graph = _CallableIdentityGraph(function)
    root = graph.reference(function)
    root_identity = graph.nodes[0].get("identity")
    if not isinstance(root_identity, dict):
        raise RuntimeError("static KDA root callable identity is malformed")
    payload = {
        **root_identity,
        "dependency_graph": {
            "root": root,
            "nodes": graph.nodes,
        },
    }
    return payload, graph


def _canonical_callable_payload(
    function: Callable[..., object],
) -> dict[str, object]:
    payload, _graph = _build_canonical_callable_payload(function)
    return payload


def _canonical_value(
    value: object,
    *,
    active: set[int],
    graph: _CallableIdentityGraph | None = None,
) -> object:
    if value is None:
        return {"kind": "none"}
    if value is Ellipsis:
        return {"kind": "ellipsis"}
    if value is NotImplemented:
        return {"kind": "not-implemented"}
    if type(value) is bool:
        return {"kind": "bool", "value": value}
    if type(value) is int:
        return {"kind": "int", "value": str(value)}
    if type(value) is str:
        return {"kind": "str", "value": value}
    if type(value) is bytes:
        return {"kind": "bytes", "hex": value.hex()}
    if type(value) is float:
        return {"kind": "float64", "hex": struct.pack(">d", value).hex()}
    if type(value) is complex:
        return {
            "kind": "complex128",
            "real_hex": struct.pack(">d", value.real).hex(),
            "imag_hex": struct.pack(">d", value.imag).hex(),
        }
    value_type = type(value)
    if value_type.__module__ == "torch" and value_type.__qualname__ == "dtype":
        return {"kind": "torch-dtype", "value": str(value)}
    if value_type.__module__ == "triton.language.core" and (
        value_type.__qualname__ == "dtype"
    ):
        return {"kind": "triton-dtype", "value": str(value)}
    if value_type.__module__ == "triton.language.core" and (
        value_type.__qualname__ == "constexpr"
    ):
        return {
            "kind": "triton-constexpr",
            "value": _canonical_immutable_configuration(
                getattr(value, "value", None),
                "Triton constexpr",
            ),
        }
    if isinstance(value, enum.Enum):
        return {
            "kind": "enum",
            "type": _canonical_symbol(type(value), "value enum"),
            "name": value.name,
        }
    if isinstance(value, types.CodeType):
        return {
            "kind": "code",
            "identity": _canonical_code_object(
                value,
                active=active,
                graph=graph,
            ),
        }
    if isinstance(value, types.FunctionType):
        if graph is not None:
            return graph.reference(value)
        return {
            "kind": "function",
            "identity": _canonical_callable_payload(value),
        }
    identity = id(value)
    if type(value) in {tuple, list, dict, set, frozenset, deque}:
        if identity in active:
            raise RuntimeError("static KDA cannot safely canonicalize container cycle")
        active.add(identity)
        try:
            if type(value) is tuple:
                return {
                    "kind": "tuple",
                    "items": [
                        _canonical_value(item, active=active, graph=graph)
                        for item in value
                    ],
                }
            if type(value) is list:
                return {
                    "kind": "list",
                    "items": [
                        _canonical_value(item, active=active, graph=graph)
                        for item in value
                    ],
                }
            if type(value) is dict:
                entries = [
                    {
                        "key": _canonical_value(
                            key,
                            active=active,
                            graph=graph,
                        ),
                        "value": _canonical_value(
                            item,
                            active=active,
                            graph=graph,
                        ),
                    }
                    for key, item in value.items()
                ]
                entries.sort(key=_canonical_json_digest)
                return {"kind": "dict", "entries": entries}
            if type(value) in {set, frozenset}:
                items = [
                    _canonical_value(item, active=active, graph=graph)
                    for item in value
                ]
                items.sort(key=_canonical_json_digest)
                return {
                    "kind": "set" if type(value) is set else "frozenset",
                    "items": items,
                }
            if type(value) is deque:
                return {
                    "kind": "deque",
                    "maxlen": value.maxlen,
                    "items": [
                        _canonical_value(item, active=active, graph=graph)
                        for item in value
                    ],
                }
        finally:
            active.remove(identity)
    if isinstance(value, type):
        return {"kind": "type", **_canonical_symbol(value, "value")}
    raise RuntimeError(
        "static KDA cannot safely canonicalize object of type "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _canonical_callable_digest(function: Callable[..., object]) -> str:
    return _canonical_json_digest(_canonical_callable_payload(function))


def _configured_provider_payload(value: object) -> object:
    if type(value) in {type(None), bool, int, str}:
        return value
    if isinstance(value, list):
        return [_configured_provider_payload(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _configured_provider_payload(item)
            for key, item in value.items()
            if key not in {
                "configured_identity_sha256",
                "device",
                "inode",
            }
        }
    raise RuntimeError(
        "static KDA provider identity contains a non-canonical value of type "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _record_dependency_source_identity(
    value: object,
    source_files: dict[str, dict[str, object]],
) -> None:
    if isinstance(value, types.FunctionType):
        module_name = value.__module__
        source_path = Path(value.__code__.co_filename).absolute()
    else:
        module_name = getattr(value, "__module__", None)
        if not isinstance(module_name, str) or not module_name:
            module_name = type(value).__module__
        module = sys.modules.get(module_name)
        origin = getattr(getattr(module, "__spec__", None), "origin", None)
        if not isinstance(origin, str) or not origin or origin in {
            "built-in",
            "frozen",
        }:
            return
        source_path = Path(origin).absolute()
    top_level = module_name.partition(".")[0]
    distribution_name = {
        "fla": "fla-core",
        "torch": "torch",
        "triton": "triton",
    }.get(top_level)
    if distribution_name is None:
        return
    installed = metadata.distribution(distribution_name)
    distribution_root = Path(installed.locate_file("")).absolute()
    relative_path, source_identity = _secure_provider_source_identity(
        source_path,
        distribution_root,
    )
    source_identity = {
        **source_identity,
        "distribution_name": installed.metadata["Name"],
        "distribution_version": installed.version,
    }
    existing = source_files.get(relative_path)
    if existing is not None:
        for name, item in existing.items():
            if source_identity.get(name) != item:
                raise RuntimeError(
                    "static KDA dependency source identity collision: "
                    f"{relative_path}"
                )
    source_files[relative_path] = source_identity


def _provider_callable_identity(
    function: Callable[..., object],
    distribution_root: Path,
    source_files: dict[str, dict[str, object]],
) -> dict[str, object]:
    module_name = getattr(function, "__module__", None)
    qualname = getattr(function, "__qualname__", None)
    if not isinstance(module_name, str) or not module_name:
        raise RuntimeError("static KDA callable module identity is missing")
    if not isinstance(qualname, str) or not qualname:
        raise RuntimeError("static KDA callable qualname identity is missing")
    module = sys.modules.get(module_name)
    module_origin = getattr(getattr(module, "__spec__", None), "origin", None)
    if not isinstance(module_origin, str):
        raise RuntimeError("static KDA callable module origin is missing")
    module_source_path, module_source = _secure_provider_source_identity(
        Path(module_origin).absolute(),
        distribution_root,
    )
    source_files.setdefault(module_source_path, module_source)

    chain: list[dict[str, object]] = []
    seen: set[int] = set()
    current: object = function
    while True:
        identity = id(current)
        if identity in seen:
            raise RuntimeError("static KDA callable wrapper cycle")
        seen.add(identity)
        if not isinstance(current, types.FunctionType):
            raise RuntimeError(
                "static KDA callable wrapper is not a Python function"
            )
        code = current.__code__
        source_path, source_identity = _secure_provider_source_identity(
            Path(code.co_filename).absolute(),
            distribution_root,
        )
        source_files.setdefault(source_path, source_identity)
        callable_payload, callable_graph = _build_canonical_callable_payload(current)
        for dependency in callable_graph.source_objects:
            _record_dependency_source_identity(dependency, source_files)
        chain.append(
            {
                "source_relative_path": source_path,
                "firstlineno": code.co_firstlineno,
                "code_name": code.co_name,
                "callable_identity_sha256": _canonical_json_digest(
                    callable_payload
                ),
                "code_identity_sha256": _canonical_json_digest(
                    callable_payload["code"]
                ),
                "defaults_sha256": _canonical_json_digest(
                    callable_payload["defaults"]
                ),
                "kwdefaults_sha256": _canonical_json_digest(
                    callable_payload["kwdefaults"]
                ),
                "closure_sha256": _canonical_json_digest(
                    callable_payload["closure"]
                ),
            }
        )
        wrapped = getattr(current, "__wrapped__", None)
        if wrapped is None:
            break
        current = wrapped
    top_level_identity = _canonical_callable_payload(function)
    return {
        "module": module_name,
        "qualname": qualname,
        "signature": top_level_identity["signature"],
        "implementation_signature": top_level_identity[
            "implementation_signature"
        ],
        "canonical_identity_sha256": _canonical_json_digest(
            top_level_identity
        ),
        "dependency_graph_sha256": _canonical_json_digest(
            top_level_identity["dependency_graph"]
        ),
        "dependency_node_count": len(
            top_level_identity["dependency_graph"]["nodes"]
        ),
        "dependency_kinds": sorted(
            {
                node["kind"]
                for node in top_level_identity["dependency_graph"]["nodes"]
            }
        ),
        "module_source_relative_path": module_source_path,
        "code_chain": chain,
    }


def resolve_static_kda_backend() -> dict[str, object]:
    runtime = _load_fla_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("static KDA backend resolution requires CUDA")
    capability = torch.cuda.get_device_capability()
    if capability != (8, 9):
        raise RuntimeError(
            f"static KDA requires Ada compute capability (8, 9), got {capability!r}"
        )
    installed = metadata.distribution("fla-core")
    distribution_root = Path(installed.locate_file("")).absolute()
    try:
        root_metadata = os.lstat(distribution_root)
        root_relative = distribution_root.relative_to(
            Path(sys.prefix).absolute()
        ).as_posix()
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"static KDA distribution root is unsafe: {distribution_root}"
        ) from error
    if (
        stat.S_ISLNK(root_metadata.st_mode)
        or not stat.S_ISDIR(root_metadata.st_mode)
        or root_metadata.st_uid != os.getuid()
    ):
        raise RuntimeError(
            f"static KDA distribution root identity drift: {distribution_root}"
        )
    source_files: dict[str, dict[str, object]] = {}
    callables = {
        name: _provider_callable_identity(function, distribution_root, source_files)
        for name, function in zip(_FlaRuntime._fields, runtime, strict=True)
    }
    evidence = {
        "backend": f"{installed.metadata['Name']}=={installed.version}:opaque",
        "forward_schema": str(torch.ops.ling.kda_fwd.default._schema),
        "backward_schema": str(torch.ops.ling.kda_bwd.default._schema),
        "compute_capability": [8, 9],
        "chunk_size": _CHUNK_SIZE,
        "provider": {
            "distribution": {
                "name": installed.metadata["Name"],
                "version": installed.version,
                "root_relative_path": root_relative,
                "device": root_metadata.st_dev,
                "inode": root_metadata.st_ino,
                "owner_uid": root_metadata.st_uid,
                "directory": True,
            },
            "callables": callables,
            "source_files": dict(sorted(source_files.items())),
        },
    }
    configured_payload = _configured_provider_payload(evidence)
    return {
        **evidence,
        "configured_identity_sha256": _canonical_json_digest(
            configured_payload
        ),
    }
