"""Repair of transformers' ``use_kernel_func_from_hub_with_fallback``: route each call by its first tensor's device
(upstream calls the CUDA-only package on CPU too), and import the mapped submodule chain ahead of upstream, which turns
any failure of that import into a silent capture of the ~10x slower torch body."""

import functools
import importlib
import importlib.util
import inspect
import logging
import sys
import types

import torch
import transformers.integrations
from transformers.integrations import hub_kernels

from halo.log import warn_once

logger = logging.getLogger(__name__)

_PATCHED_FLAG = "_halo_device_aware_kernel_dispatch"
# A kernel and package name no install provides: decorated once by upstream's factory, it yields the code object every
# function that factory returns shares.
_CAPTURE_PROBE = "_halo_hub_kernel_capture_probe"
_warned_torch_captures: set[tuple[str, str]] = set()


def _segmented_conv1d(torch_function, hidden_states, *args, **kwargs):
    """Per packed document, as the torch conv swallows ``seq_idx`` and would carry left context across documents. The
    conv is causal and depthwise, so this matches the CUDA kernel exactly."""
    seq_idx = kwargs.pop("seq_idx", None)
    if seq_idx is None:
        return torch_function(hidden_states, *args, **kwargs)
    out = torch.empty_like(hidden_states)
    for row in range(hidden_states.shape[0]):
        boundaries = (seq_idx[row][1:] != seq_idx[row][:-1]).nonzero().flatten() + 1
        edges = [0, *boundaries.tolist(), hidden_states.shape[-1]]
        for start, end in zip(edges[:-1], edges[1:], strict=False):
            out[row : row + 1, :, start:end] = torch_function(
                hidden_states[row : row + 1, :, start:end], *args, **kwargs
            )
    return out


def _segmented_chunk_gated_delta_rule(torch_function, query, key, value, **kwargs):
    """Per packed document, as the torch delta rule swallows ``cu_seqlens`` and would carry recurrent state across
    documents. ``initial_state`` holds one state per document, as the CUDA kernel takes it."""
    cu_seqlens, cu_seqlens_cpu = kwargs.pop("cu_seqlens", None), kwargs.pop("cu_seqlens_cpu", None)
    if cu_seqlens is None:
        return torch_function(query, key, value, **kwargs)
    g, beta, initial_state = kwargs.pop("g"), kwargs.pop("beta"), kwargs.pop("initial_state", None)
    outputs, states = [], []
    edges = (cu_seqlens if cu_seqlens_cpu is None else cu_seqlens_cpu).tolist()
    if initial_state is not None and initial_state.shape[0] != len(edges) - 1:
        raise ValueError(
            f"initial_state holds {initial_state.shape[0]} states for {len(edges) - 1} segments: with "
            f"cu_seqlens the delta rule takes one initial state per segment."
        )
    for segment, (start, end) in enumerate(zip(edges[:-1], edges[1:], strict=False)):
        out, state = torch_function(
            query[:, start:end],
            key[:, start:end],
            value[:, start:end],
            g=g[:, start:end],
            beta=beta[:, start:end],
            initial_state=None if initial_state is None else initial_state[segment : segment + 1],
            **kwargs,
        )
        outputs.append(out)
        states.append(state)
    state = torch.cat(states, dim=0) if states and states[0] is not None else None
    return torch.cat(outputs, dim=1), state


# Torch fallbacks not faithful to their CUDA package on packed rows, by the kernel name the factory takes.
_CPU_FALLBACK_FIXUPS = {
    "causal_conv1d_fn": _segmented_conv1d,
    "chunk_gated_delta_rule": _segmented_chunk_gated_delta_rule,
    "chunk_kda": _segmented_chunk_gated_delta_rule,  # KDA: the same scan contract, its gate per channel
}


def _import_mapped_chain(func_name: str, package: str, internal_path: str | None) -> None:
    """A missing module is left to upstream's fallback and the capture check; any other error propagates."""
    chain = getattr(hub_kernels, "_KERNELS_INTERNAL_PATH_MAPPINGS", {}).get(func_name, internal_path)
    if not chain:
        return
    try:
        importlib.import_module(f"{package}.{chain}")
    except ModuleNotFoundError:
        return


def _kernels_module_function(value, forward_code):
    """The function a kernels wrapper module runs.

    ``kernels`` replaces a decorated function with a module whose ``forward`` closes over that function, so the
    module has no ``__code__``. ``forward_code`` is that ``forward``'s code, shared by every wrapper of the kind.
    """
    if forward_code is None:
        return None
    forward = getattr(type(value), "forward", None)
    if type(forward) is not types.FunctionType or forward.__code__ is not forward_code:
        return None
    inner = inspect.getclosurevars(forward).nonlocals.get("func")
    if type(inner) is not types.FunctionType:
        return None
    return inner


def _decorated_kernel(value):
    """The function behind ``value``: itself when it is a function, or the body of a kernels wrapper module."""
    if type(value) is types.FunctionType:
        return value
    forward = getattr(type(value), "forward", None)
    forward_code = forward.__code__ if type(forward) is types.FunctionType else None
    return _kernels_module_function(value, forward_code)


def _capture_fell_back(dispatched, torch_function) -> bool | None:
    """Best effort; None when unreadable."""
    fn = _decorated_kernel(dispatched)
    for _ in range(4):
        if fn is None:
            return None
        try:
            nonlocals = inspect.getclosurevars(fn).nonlocals
        except TypeError:
            return None
        if "implementation" in nonlocals:
            return nonlocals["implementation"] is torch_function
        fn = getattr(fn, "__wrapped__", None)
    return None


def _warn_if_torch_captured(dispatched, torch_function, func_name: str, package: str) -> None:
    try:
        installed = importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        installed = False
    if installed and _capture_fell_back(dispatched, torch_function):
        warn_once(
            logger,
            _warned_torch_captures,
            (func_name, package),
            f"kernel dispatch for '{func_name}' captured the torch fallback although '{package}' is "
            f"installed — CUDA forwards will run the slow torch path; the '{package}' kernel failed to "
            f"resolve (import layout changed?)",
        )


def _redecorate_earlier_captures(original_factory, factory) -> None:
    """A modeling module decorates at its own import, so one imported ahead of ``halo`` would keep the CUDA-only
    package for every call. One re-decoration per capture keeps an imported name the same function as its source."""
    produced = original_factory(_CAPTURE_PROBE, _CAPTURE_PROBE)(lambda: None)
    kernel = _decorated_kernel(produced)
    if type(kernel) is not types.FunctionType:
        raise RuntimeError(
            "use_kernel_func_from_hub_with_fallback's capture has no function body, so a module imported ahead of "
            f"halo cannot be re-decorated. The factory returned {type(produced).__name__}."
        )
    capture_code = kernel.__code__
    forward = getattr(type(produced), "forward", None)
    forward_code = None
    if type(produced) is not types.FunctionType and type(forward) is types.FunctionType:
        forward_code = forward.__code__
    redecorated = {}
    for module in list(sys.modules.values()):
        if not isinstance(module, types.ModuleType):
            continue
        for name, value in list(vars(module).items()):
            captured_fn = value if type(value) is types.FunctionType else _kernels_module_function(value, forward_code)
            if type(captured_fn) is not types.FunctionType or captured_fn.__code__ is not capture_code:
                continue
            if value not in redecorated:
                captured = inspect.getclosurevars(captured_fn).nonlocals
                redecorated[value] = factory(captured["func_name"], captured["package"])(captured["torch_function"])
            setattr(module, name, redecorated[value])


def ensure_device_aware_kernel_dispatch() -> None:
    if getattr(hub_kernels, _PATCHED_FLAG, False):
        return
    original_factory = hub_kernels.use_kernel_func_from_hub_with_fallback

    def device_aware_factory(func_name, package, internal_path=None):
        _import_mapped_chain(func_name, package, internal_path)
        original_decorator = original_factory(func_name, package, internal_path)

        def decorator(torch_function):
            dispatched = original_decorator(torch_function)
            _warn_if_torch_captured(dispatched, torch_function, func_name, package)

            fixup = _CPU_FALLBACK_FIXUPS.get(func_name)

            @functools.wraps(torch_function)
            def device_aware(*args, **kwargs):
                tensor = next((a for a in args if isinstance(a, torch.Tensor)), None)
                if tensor is not None and tensor.device.type != "cuda":
                    if fixup is not None:
                        return fixup(torch_function, *args, **kwargs)
                    return torch_function(*args, **kwargs)
                return dispatched(*args, **kwargs)

            # ``use_kernelized_func`` accepts only what ``use_kernel_forward_from_hub`` returns. When hub kernels
            # are off, that decorator is the identity and this is the plain function.
            return hub_kernels.use_kernel_forward_from_hub(func_name)(device_aware)

        return decorator

    hub_kernels.use_kernel_func_from_hub_with_fallback = device_aware_factory
    # The lazy ``transformers.integrations`` package caches resolved attributes in its __dict__.
    if "use_kernel_func_from_hub_with_fallback" in vars(transformers.integrations):
        transformers.integrations.use_kernel_func_from_hub_with_fallback = device_aware_factory
    _redecorate_earlier_captures(original_factory, device_aware_factory)
    setattr(hub_kernels, _PATCHED_FLAG, True)


ensure_device_aware_kernel_dispatch()
