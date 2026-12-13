"""Reference-benchmark CPU suite support. A CPU launch makes the driver the child subreaper of what it starts for the
rest of its life (``ensure_child_subreaper``), and these tests run the driver's code in their xdist worker, so each
test hands the worker back with the flag it found."""

import pytest

from halo.environments.sandbox.bubblewrap import _is_child_subreaper, _set_child_subreaper


@pytest.fixture(autouse=True)
def _reset_child_subreaper():
    """Put the worker's child-subreaper flag back as the test found it: the flag is the process's, and a later test in
    the same worker would otherwise start as a subreaper."""
    held = _is_child_subreaper()
    yield
    if _is_child_subreaper() != held:
        _set_child_subreaper(int(held))
