#!/usr/bin/env python
"""``tests/cpu/conftest.py`` frees a gloo group that a test destroyed but left to a reference cycle, before a later
test forks: a forked child that collects the group hangs in its destructor."""

import os
import subprocess
import sys

import pytest

from tests.common.repo import REPO_ROOT

# A healthy child collects and exits in well under a second.
_CHILD_DEADLINE_S = 20

_SESSION = f"""
import gc
import os
import signal
import time

import pytest
import torch.distributed as dist


# Holds the group as a fixture's mesh or wrapped model does: in a reference cycle that outlives the destroy.
@pytest.fixture
def group_in_a_cycle(tmp_path):
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{{tmp_path / 'pg'}}")
    holder = {{"group": dist.group.WORLD}}
    holder["self"] = holder
    yield holder
    # Leaves the cycle in the oldest generation, which only a full collection reaches.
    gc.collect()
    dist.destroy_process_group()


def test_holds_the_default_group(group_in_a_cycle):
    assert group_in_a_cycle["group"] is dist.group.WORLD


def test_a_forked_child_that_collects_exits():
    pid = os.fork()
    if pid == 0:
        gc.collect()
        os._exit(0)
    deadline = time.monotonic() + {_CHILD_DEADLINE_S}
    while time.monotonic() < deadline:
        reaped, status = os.waitpid(pid, os.WNOHANG)
        if reaped:
            assert os.waitstatus_to_exitcode(status) == 0
            return
        time.sleep(0.1)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    raise AssertionError("the forked child hung in its collection, freeing the earlier test's gloo group")
"""


@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="the guard counts gloo threads through procfs")
def test_a_fork_after_a_test_that_left_a_gloo_group_to_a_cycle_does_not_hang(tmp_path):
    session = tmp_path / "test_session.py"
    session.write_text(_SESSION)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tests.cpu.conftest", str(session)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=10 * _CHILD_DEADLINE_S,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "2 passed" in proc.stdout, proc.stdout


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
