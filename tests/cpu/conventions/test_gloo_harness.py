#!/usr/bin/env python
"""``tests.common.gloo.run_gloo_ranks`` keeps the store up until every rank exits, spawns each rank with torchrun's
``OMP_NUM_THREADS`` and one work thread per gloo group, and kills a run once no rank works or at its ceiling, naming
where each rank stood. A store dying with an early-exiting rank resets its peer's connection, a pool ``PartialState``
resized lets two forwards disagree on a loaded xdist host, a wall-clock bound kills a healthy run the host starves, a
rank waiting in gloo still uses CPU, a rank's stderr can hold it, and a signal waits for a main thread in D."""

import contextlib
import ctypes
import datetime
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from accelerate import PartialState
from torch.distributed import distributed_c10d as c10d

from tests.common import gloo
from tests.common.gloo import run_gloo_ranks
from tests.common.gloo_threads import gloo_work_loop_threads

WORLD_SIZE = 2
# Measured in this image: a rank waiting in gloo past init gains a CPU tick every 6 to 8 s, and a working rank, one of
# 48 on 2 CPUs, about four a second. The starved series works at half that.
_WAITING_SHARE = 0.01 / 6
_STARVED_SHARE = 0.02
# When the series' ranks stop working.
_WORK_END_S = 10
# clone(2)'s flag that holds the caller until its child exits or execs.
_CLONE_VFORK = 0x4000
# How long a rank's main thread is held in D: past the 4 s stall bound and both ranks' stack reads.
_HELD_IN_D_S = 20
# Any timeout but the 30 minutes init_process_group gives a gloo group.
_SET_PG_TIMEOUT = datetime.timedelta(seconds=77)


def _store_after_rank0_exits(rank: int, tmp_dir: str) -> None:
    """Rank 0 holds a lock only its process exit releases; rank 1 takes it, then sets and reads a key."""
    store = c10d._get_default_store()
    # A raw descriptor, never closed: the lock lasts exactly as long as the process holding it.
    lock = os.open(os.path.join(tmp_dir, "rank0.lock"), os.O_RDWR | os.O_CREAT)
    if rank == 0:
        fcntl.flock(lock, fcntl.LOCK_EX)
        store.set("rank0_locked", "1")
        return
    store.wait(["rank0_locked"])
    fcntl.flock(lock, fcntl.LOCK_EX)
    store.set("after_rank0_exit", "served")
    with open(os.path.join(tmp_dir, "rank1.txt"), "w") as fh:
        fh.write(store.get("after_rank0_exit").decode())


def test_the_store_outlives_the_first_rank_to_exit(tmp_path):
    run_gloo_ranks(_store_after_rank0_exits, WORLD_SIZE, str(tmp_path))
    assert (tmp_path / "rank1.txt").read_text() == "served"


def _thread_counts(rank: int, tmp_dir: str) -> None:
    """The intra-op thread count before and after accelerate's process state, and the OMP_NUM_THREADS the rank sees."""
    before = torch.get_num_threads()
    PartialState()
    record = {"before": before, "after": torch.get_num_threads(), "omp": os.environ.get("OMP_NUM_THREADS")}
    Path(tmp_dir, f"rank{rank}.json").write_text(json.dumps(record))


@pytest.mark.parametrize("world_size", [1, WORLD_SIZE], ids=["one_rank", "two_ranks"])
@pytest.mark.parametrize(("exported", "threads"), [(None, 1), ("3", 3)], ids=["torchrun_default", "caller_export"])
def test_each_rank_starts_with_torchrun_omp_threads_and_partial_state_keeps_them(
    tmp_path, monkeypatch, exported, threads, world_size
):
    """One rank too: several one-rank spawns under xdist would each start a pool the size of the host."""
    if exported is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", exported)
    run_gloo_ranks(_thread_counts, world_size, str(tmp_path))
    records = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(world_size)]
    assert records == [{"before": threads, "after": threads, "omp": str(threads)}] * world_size, records
    assert os.environ.get("OMP_NUM_THREADS") == exported, "the spawn's export leaked into the calling process"


def _work_loops_by_group_count(rank: int, tmp_dir: str) -> None:
    """The work-loop threads with the default group alone, then with one new group beside it, and the default
    group's timeout in seconds after ``_set_pg_timeout``. A work thread names itself only once it runs, before its
    first work, so a barrier on each group comes before each count."""
    dist.barrier()
    alone = gloo_work_loop_threads()
    group = gloo.new_groups(rank, [list(range(WORLD_SIZE))], datetime.timedelta(seconds=60))
    dist.barrier(group=group)
    with_group = gloo_work_loop_threads()
    c10d._set_pg_timeout(_SET_PG_TIMEOUT)
    timeout = dist.group.WORLD._get_backend(torch.device("cpu")).options._timeout
    Path(tmp_dir, f"rank{rank}.json").write_text(json.dumps([alone, with_group, timeout.total_seconds()]))


def test_each_gloo_group_of_a_rank_runs_its_works_on_one_thread(tmp_path):
    """torch 2.11's two workers per group write its last-op name with no lock and free that string's buffer twice.
    The group stays a ``ProcessGroupGloo`` to torch, so ``_set_pg_timeout`` still reaches it."""
    run_gloo_ranks(_work_loops_by_group_count, WORLD_SIZE, str(tmp_path))
    records = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(WORLD_SIZE)]
    assert records == [[1, 2, _SET_PG_TIMEOUT.total_seconds()]] * WORLD_SIZE, records


def _rank(
    share: float, *, until: int | None = None, then: float | None = _WAITING_SHARE
) -> Callable[[int], float | None]:
    """The CPU seconds a rank has used ``t`` seconds after the spawn: ``share`` of a core, from ``until`` on ``then``
    (``None``: exited)."""

    def cpu_s(t: int) -> float | None:
        if until is None or t <= until:
            return share * t
        return None if then is None else share * until + then * (t - until)

    return cpu_s


def _first_hang(*ranks: Callable[[int], float | None], seconds: int) -> tuple[int, str] | None:
    """The first second the harness's poll would call the run hung, and why: one sample a second from the spawn."""
    hz = os.sysconf("SC_CLK_TCK")
    samples: list[tuple[float, list[int | None]]] = [(0.0, [0] * len(ranks))]
    for t in range(1, seconds + 1):
        samples.append((float(t), [None if (cpu := rank(t)) is None else int(cpu * hz) for rank in ranks]))
        reason = gloo._hang_reason(samples)
        if reason is not None:
            return t, reason
    return None


@pytest.mark.parametrize(
    "peer",
    [_rank(1.0, until=_WORK_END_S), _rank(1.0, until=_WORK_END_S, then=None)],
    ids=["peer_waits_too", "peer_exited"],
)
def test_a_run_whose_ranks_wait_in_gloo_is_hung_one_stall_bound_after_the_work_ends(peer):
    """gloo's event loop keeps a waiting rank ticking, so a rule counting any CPU at all never ends the run."""
    hang = _first_hang(_rank(1.0, until=_WORK_END_S), peer, seconds=600)
    assert hang is not None, "ranks waiting in gloo were never called hung"
    killed_at, reason = hang
    assert _WORK_END_S + gloo.GLOO_STALL_TIMEOUT_S <= killed_at <= _WORK_END_S + gloo.GLOO_STALL_TIMEOUT_S + 1
    assert reason.startswith(f"used under 1% of a core for {gloo.GLOO_STALL_TIMEOUT_S}s")


def test_ranks_found_exited_keep_the_work_they_did_before_exiting():
    """The poll can read every rank exited before the join reports them; their last minute of work still counts."""
    exits_at = int(gloo.GLOO_STALL_TIMEOUT_S) + _WORK_END_S
    assert _first_hang(*[_rank(1.0, until=exits_at, then=None)] * 2, seconds=exits_at + 1) is None


@pytest.mark.parametrize(
    "peer", [_rank(_STARVED_SHARE), _rank(_WAITING_SHARE)], ids=["peer_starved_too", "peer_waits_on_it"]
)
def test_a_starved_rank_still_working_runs_until_the_ceiling(peer):
    """A wall-clock bound short of the ceiling, or a working floor above what a starved host leaves a rank, ends the
    run first."""
    hang = _first_hang(_rank(_STARVED_SHARE), peer, seconds=int(gloo.GLOO_RUN_CEILING_S) + 1)
    assert hang is not None, "a run past the ceiling was never killed"
    killed_at, reason = hang
    assert killed_at == gloo.GLOO_RUN_CEILING_S
    assert reason.startswith(f"still running at the {gloo.GLOO_RUN_CEILING_S}s ceiling")


def _recv_from_a_peer_that_polls_without_end(rank: int, tmp_dir: str) -> None:
    """Rank 0 waits in a collective on rank 1, which polls for an event no one sets at about half a percent of a core:
    under the working floor, yet a CPU tick every two or three seconds."""
    (Path(tmp_dir) / f"pid_{rank}").write_text(str(os.getpid()))
    if rank == 0:
        dist.recv(torch.zeros(1), src=1)
        return
    never = threading.Event()
    while not never.wait(0.25):
        spun_from = time.thread_time()
        while time.thread_time() - spun_from < 7e-4:
            pass


def _where_each_rank_stood(error: TimeoutError, worker: str) -> None:
    """The error names each rank's thread states, then holds its stacks, the worker's frame once."""
    sections = re.split(r"^rank (\d+): ", str(error), flags=re.M)[1:]
    assert sections[::2] == [str(rank) for rank in range(WORLD_SIZE)], str(error)
    for section in sections[1::2]:
        assert re.match(r"main thread [RSD] \S+; others \d+x [RSD] ", section), section
        assert section.count(f"in {worker}") == 1, section


def test_ranks_waiting_on_a_peer_that_polls_without_end_are_killed_at_the_stall_bound(monkeypatch, tmp_path):
    """The poller ticks more often than the bound, so a rule counting any CPU at all never sees the run stop and the
    collective times out instead. The error holds where each rank stood."""
    monkeypatch.setattr(gloo, "GLOO_STALL_TIMEOUT_S", 4.0)
    with pytest.raises(TimeoutError, match=r"rank\(s\) \[0, 1\] of 2 used under 1% of a core for 4.0s") as raised:
        run_gloo_ranks(
            _recv_from_a_peer_that_polls_without_end,
            WORLD_SIZE,
            str(tmp_path),
            pg_timeout=datetime.timedelta(seconds=30),
        )
    for rank in range(WORLD_SIZE):
        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / f"pid_{rank}").read_text()), 0)
    _where_each_rank_stood(raised.value, "_recv_from_a_peer_that_polls_without_end")


def _recv_from_a_peer_held_writing_its_stderr(rank: int) -> None:
    """Rank 0 waits in a collective on rank 1, whose stderr is a pipe no one reads: it fills the pipe, then blocks on
    one more write."""
    if rank == 0:
        dist.recv(torch.zeros(1), src=1)
        return
    unread, stderr = os.pipe()
    os.dup2(stderr, 2)
    os.set_blocking(2, False)
    with contextlib.suppress(BlockingIOError):
        while True:
            os.write(2, bytes(1 << 16))
    os.set_blocking(2, True)
    os.write(2, b"\n")


def test_a_rank_held_writing_its_stderr_still_reports_its_stacks(monkeypatch):
    """Stacks a rank wrote to its stderr would queue behind the write that holds it."""
    monkeypatch.setattr(gloo, "GLOO_STALL_TIMEOUT_S", 4.0)
    with pytest.raises(TimeoutError, match=r"rank\(s\) \[0, 1\] of 2 used under 1% of a core") as raised:
        run_gloo_ranks(
            _recv_from_a_peer_held_writing_its_stderr, WORLD_SIZE, pg_timeout=datetime.timedelta(seconds=30)
        )
    _where_each_rank_stood(raised.value, "_recv_from_a_peer_held_writing_its_stderr")


def _recv_from_a_peer_held_in_uninterruptible_sleep(rank: int) -> None:
    """Rank 0 waits in a collective on rank 1, whose main thread sleeps in D with no signal blocked, as one writing to
    a stalled disk: its clone waits for the child, as vfork does, while the child only runs libc's ``sleep`` on a copy
    of memory. posix_spawn and subprocess block every signal around the same wait."""
    if rank == 0:
        dist.recv(torch.zeros(1), src=1)
        return
    libc = ctypes.CDLL(None)
    libc.clone.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    stack = ctypes.create_string_buffer(1 << 16)
    child_stack_top = ctypes.addressof(stack) + len(stack)
    libc.clone(ctypes.cast(libc.sleep, ctypes.c_void_p), child_stack_top, _CLONE_VFORK | signal.SIGCHLD, _HELD_IN_D_S)


def test_a_rank_whose_main_thread_waits_on_the_host_still_reports_its_stacks(monkeypatch):
    """A signal sent to the process would wait for the main thread to leave D, past the kill."""
    monkeypatch.setattr(gloo, "GLOO_STALL_TIMEOUT_S", 4.0)
    with pytest.raises(TimeoutError, match=r"rank\(s\) \[0, 1\] of 2 used under 1% of a core") as raised:
        run_gloo_ranks(
            _recv_from_a_peer_held_in_uninterruptible_sleep, WORLD_SIZE, pg_timeout=datetime.timedelta(seconds=30)
        )
    assert re.search(r"^rank 1: main thread D ", str(raised.value), flags=re.M), str(raised.value)
    _where_each_rank_stood(raised.value, "_recv_from_a_peer_held_in_uninterruptible_sleep")


def test_the_tick_reader_counts_the_cpu_a_process_used_and_reads_none_once_it_is_reaped():
    hz = os.sysconf("SC_CLK_TCK")
    before, spun_from = gloo._cpu_ticks(os.getpid()), time.process_time()
    while time.process_time() - spun_from < 0.5:
        pass
    gained, used = gloo._cpu_ticks(os.getpid()) - before, time.process_time() - spun_from
    assert abs(gained - used * hz) <= 2, (gained, used)
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert gloo._cpu_ticks(child.pid) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
