"""CPU-tier setup: each test process copies remote code into a dynamic-module cache of its own, since
``$HF_HOME/modules`` is shared across xdist workers and unwritable on a read-only mount. transformers reads it at
import, so it is set here; ``SCRATCH_DIR_TAG`` lets the root conftest reclaim it. A gloo group a test destroys is
freed by the process that made it."""

import gc
import os
import shutil
import sys
import tempfile

import pytest

from tests.common.gloo_threads import gloo_work_loop_threads
from tests.common.scratch import SCRATCH_DIR_TAG

# Per process: an xdist worker inherits the controller's value and replaces it with its own. A test's
# spawned children share their worker's cache, and their copies land whole (model_loading.remote_code).
_MODULES_CACHE = None if "transformers" in sys.modules else tempfile.mkdtemp(prefix=f"{SCRATCH_DIR_TAG}hf_modules_")
if _MODULES_CACHE is not None:
    os.environ["HF_MODULES_CACHE"] = _MODULES_CACHE


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Collect garbage after a test that left more gloo work-loop threads than it started with, once pytest has dropped
    its fixture values. A destroyed group that a reference cycle still holds (a wrapped model's) is otherwise freed by
    the next forked child that collects, a ``datasets`` map worker, where its destructor waits for good on a condition
    variable whose waiters, the parent's work-loop threads, are not in the child."""
    threads = gloo_work_loop_threads()
    try:
        return (yield)
    finally:
        if gloo_work_loop_threads() > threads:
            gc.collect()


def pytest_unconfigure(config):
    if _MODULES_CACHE is not None:
        shutil.rmtree(_MODULES_CACHE, ignore_errors=True)
