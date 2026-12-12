"""Reference-benchmark CPU suite support. A CPU launch makes the driver the child subreaper of what it starts for the
rest of its life (``ensure_child_subreaper``), and these tests run the driver's code in their xdist worker, so each
test hands the worker back with the flag it found."""

import ctypes

import pytest

from scripts.benchmarks.reference.host import PR_SET_CHILD_SUBREAPER

# <linux/prctl.h>
_PR_GET_CHILD_SUBREAPER = 37
_LIBC = ctypes.CDLL(None, use_errno=True)


def _is_child_subreaper() -> bool:
    flag = ctypes.c_int()
    if _LIBC.prctl(_PR_GET_CHILD_SUBREAPER, ctypes.byref(flag), 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_GET_CHILD_SUBREAPER) failed")
    return bool(flag.value)


@pytest.fixture(autouse=True)
def _reset_child_subreaper():
    """Put the worker's child-subreaper flag back as the test found it: the flag is the process's, and a later test in
    the same worker would otherwise start as a subreaper."""
    held = _is_child_subreaper()
    yield
    # prctl reads the flag as an unsigned long, whose upper half a C int leaves unset.
    if _is_child_subreaper() != held and _LIBC.prctl(PR_SET_CHILD_SUBREAPER, ctypes.c_ulong(held), 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_CHILD_SUBREAPER) failed")
