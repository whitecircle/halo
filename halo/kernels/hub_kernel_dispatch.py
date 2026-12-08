"""Repair of transformers' ``use_kernel_func_from_hub_with_fallback``: run a packed call of the causal conv or fla's
chunked scans per document off CUDA, where upstream refuses it, and import the mapped submodule chain ahead of
upstream, which turns any failure of that import into a silent capture of the ~10x slower torch body. With hub kernels
off, modeling modules imported afterwards keep plain functions and forwards, free of kernels' per-call wrappers."""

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
# function that factory captures shares.
_CAPTURE_PROBE = "_halo_hub_kernel_capture_probe"
_warned_torch_captures: set[tuple[str, str]] = set()


def _build_kernels_wrapper_codes() -> tuple[types.CodeType, types.CodeType]:
    """The code each kernels wrapper of one kind shares: the ``forward`` of the module a decorated function becomes,
    and the ``__init__`` ``use_kernelized_func`` puts on a class."""
    func_module = hub_kernels.use_kernel_forward_from_hub(_CAPTURE_PROBE)(lambda: None)

    @hub_kernels.use_kernelized_func(func_module)
    class Probe(torch.nn.Module):
        pass

    return type(func_module).forward.__code__, Probe.__init__.__code__


_FUNC_MODULE_FORWARD_CODE, _KERNELIZED_INIT_CODE = _build_kernels_wrapper_codes()


def _is_func_module(value) -> bool:
    return getattr(getattr(type(value), "forward", None), "__code__", None) is _FUNC_MODULE_FORWARD_CODE


def resolve_kernels_wrapped(function):
    """What a kernels wrapper runs: the function behind the module a decorated function becomes, or the ``__init__``
    that ``use_kernelized_func`` replaced. Any other callable is returned as it is."""
    if _is_func_module(function):
        return inspect.getclosurevars(type(function).forward).nonlocals["func"]
    if getattr(function, "__code__", None) is _KERNELIZED_INIT_CODE:
        return inspect.getclosurevars(function).nonlocals["orig_init"]
    return function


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


def _capture_fell_back(dispatched, torch_function) -> bool | None:
    """Best effort; None when unreadable."""
    try:
        nonlocals = inspect.getclosurevars(resolve_kernels_wrapped(dispatched)).nonlocals
    except TypeError:
        return None
    if "implementation" not in nonlocals:
        return None
    return nonlocals["implementation"] is torch_function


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
    """A modeling module decorates at its own import, so one imported ahead of ``halo`` would keep upstream's capture,
    which refuses a packed CPU call. One re-decoration per capture keeps an imported name the same object as its
    source."""
    capture_code = resolve_kernels_wrapped(original_factory(_CAPTURE_PROBE, _CAPTURE_PROBE)(lambda: None)).__code__
    redecorated = {}
    for module in list(sys.modules.values()):
        if not isinstance(module, types.ModuleType):
            continue
        for name, value in list(vars(module).items()):
            if not _is_func_module(value):
                continue
            captured = resolve_kernels_wrapped(value)
            if captured.__code__ is not capture_code:
                continue
            if value not in redecorated:
                nonlocals = inspect.getclosurevars(captured).nonlocals
                redecorated[value] = factory(nonlocals["func_name"], nonlocals["package"])(nonlocals["torch_function"])
            setattr(module, name, redecorated[value])


def _plain_decorator(*_args, **_kwargs):
    """A kernels decorator factory's stand-in: what it decorates comes back unchanged."""

    def decorator(obj):
        return obj

    return decorator


def _patch_hub_kernels_attr(name: str, value) -> None:
    setattr(hub_kernels, name, value)
    # The lazy ``transformers.integrations`` package caches resolved attributes in its __dict__.
    if name in vars(transformers.integrations):
        setattr(transformers.integrations, name, value)


def ensure_device_aware_kernel_dispatch() -> None:
    if getattr(hub_kernels, _PATCHED_FLAG, False):
        return
    kernels_enabled = getattr(hub_kernels, "_kernels_enabled", None)
    if kernels_enabled is None:
        raise RuntimeError(
            "transformers.integrations.hub_kernels no longer defines _kernels_enabled, the USE_HUB_KERNELS switch its "
            "kernelize obeys, so ensure_device_aware_kernel_dispatch cannot tell whether kernels' per-call wrappers "
            "may be left off; update it to read this transformers release's switch."
        )
    original_factory = hub_kernels.use_kernel_func_from_hub_with_fallback

    def device_aware_factory(func_name, package, internal_path=None):
        _import_mapped_chain(func_name, package, internal_path)
        original_decorator = original_factory(func_name, package, internal_path)

        def decorator(torch_function):
            dispatched = original_decorator(torch_function)
            _warn_if_torch_captured(dispatched, torch_function, func_name, package)
            fixup = _CPU_FALLBACK_FIXUPS.get(func_name)
            if fixup is None:
                return dispatched

            @functools.wraps(torch_function)
            def device_aware(*args, **kwargs):
                tensor = next((a for a in args if isinstance(a, torch.Tensor)), None)
                if tensor is not None and tensor.device.type != "cuda":
                    return fixup(torch_function, *args, **kwargs)
                return dispatched(*args, **kwargs)

            # Through the decorator hub_kernels holds: kernels' own for a module imported ahead of this one, whose
            # class lists the function in ``use_kernelized_func``, which takes only what that decorator made.
            return hub_kernels.use_kernel_forward_from_hub(func_name)(device_aware)

        return decorator

    _patch_hub_kernels_attr("use_kernel_func_from_hub_with_fallback", device_aware_factory)
    _redecorate_earlier_captures(original_factory, device_aware_factory)
    # kernels makes each decorated function a module and wraps each listed layer's forward in a ContextVar swap, host
    # work on every layer forward that only kernelize reads, which hub kernels switched off refuses.
    if not kernels_enabled():
        for name in ("use_kernel_forward_from_hub", "use_kernelized_func"):
            _patch_hub_kernels_attr(name, _plain_decorator)
    setattr(hub_kernels, _PATCHED_FLAG, True)


ensure_device_aware_kernel_dispatch()
