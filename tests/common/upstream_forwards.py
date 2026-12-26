"""The forward a transformers class ships, behind any patch the toolkit installed on it."""

import functools
import importlib.util
from collections.abc import Callable
from types import ModuleType


def execute_module_again(name: str) -> ModuleType:
    """``name`` executed a second time, beside the imported module and out of ``sys.modules``."""
    spec = importlib.util.find_spec(name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.cache
def upstream_forward(owner: type) -> Callable:
    """``owner``'s forward off a second execution of its module: a patch replaces the imported class's process-wide, so
    an earlier test in the session may have installed it."""
    return getattr(execute_module_again(owner.__module__), owner.__name__).forward
