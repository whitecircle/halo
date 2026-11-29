"""The guard on a toolkit forward written against one transformers release, so a release that moved it fails at load,
and the cache keyword such a forward takes and hands on: ``cache``, or a legacy name a caller or remote code uses."""

import functools
import inspect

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
    """Raise when ``function`` no longer takes ``expected``, in order; ``patch`` names the replacement written for it."""
    names = tuple(inspect.signature(function).parameters)
    if names != expected:
        raise RuntimeError(
            f"{function.__qualname__} takes {names} in this transformers release, but the toolkit's replacement "
            f"({patch}) is written for {expected}: re-derive it on this release's forward."
        )
