"""The guard on a toolkit replacement written against one upstream release (transformers, PEFT), so a release that
moved what it replaces fails at load."""

import functools
import inspect
from collections.abc import Callable

from halo.kernels.hub_kernel_dispatch import resolve_kernels_wrapped
from halo.models.gradient_checkpointing import patch_layer_forward

_LEGACY_CACHE_NAMES = ("past_key_values", "cache_params")


def takes_legacy_cache_names(forward):
    """``forward`` with ``past_key_values=`` and ``cache_params=`` taken as ``cache=``, as transformers' own forwards
    take them. A replacement naming ``cache`` would otherwise take a legacy cache into ``**kwargs`` and run, or refuse,
    as if it had none."""

    @functools.wraps(forward)
    def with_legacy_cache_names(*args, **kwargs):
        for name in _LEGACY_CACHE_NAMES:
            if name in kwargs:
                if "cache" in kwargs:
                    raise ValueError(f"You cannot specify both `cache` and `{name}`. Use `cache` only.")
                kwargs["cache"] = kwargs.pop(name)
        return forward(*args, **kwargs)

    return with_legacy_cache_names


def resolve_cache_name(forward) -> str:
    """The keyword ``forward`` takes a cache under, and returns it under: ``cache`` on a forward transformers ships, else
    the legacy name a remote-code forward declares. A forward declaring none takes ``cache`` through ``**kwargs``."""
    parameters = inspect.signature(forward).parameters
    return next((name for name in ("cache", *_LEGACY_CACHE_NAMES) if name in parameters), "cache")


def verify_upstream_parameters(function, expected: tuple[str, ...], patch: str) -> None:
    """Raise when ``function`` no longer takes ``expected``, in order; ``patch`` names the replacement written for it.
    A function kernels wraps is read behind the wrapper, whose own signature is ``(*args, **kwargs)``."""
    function = resolve_kernels_wrapped(function)
    names = tuple(inspect.signature(function).parameters)
    if names != expected:
        library = function.__module__.partition(".")[0]
        raise RuntimeError(
            f"{function.__qualname__} takes {names} in this {library} release, but the toolkit's replacement "
            f"({patch}) is written for {expected}: re-derive it on this release's code."
        )


def patch_upstream_forward(owner: type, forward: Callable) -> None:
    """Replace ``owner``'s upstream forward with ``forward``, a plain function that names upstream's parameters in
    order; raises when upstream's moved. Idempotent."""
    if inspect.unwrap(owner.forward) is forward:
        return
    verify_upstream_parameters(owner.forward, tuple(inspect.signature(forward).parameters), forward.__qualname__)
    patch_layer_forward(owner, forward)
