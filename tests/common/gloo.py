"""Spawned gloo ranks for CPU tests needing a real process group; a leaf, since every spawned rank re-imports it."""

import datetime
import faulthandler
import os
import pickle
import signal
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from multiprocessing.connection import Connection
from pathlib import Path

import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed import distributed_c10d

from tests.common.ports import free_port

# A run in which no rank used _WORKING_CPU_SHARE of a core over this long is killed as hung. A wall-clock bound alone
# would kill healthy ranks on a starved host, where a run takes minutes longer. Twice the longest stretch a test stages
# with every rank idle, the 30 s hang of test_reentrant_tower_gradient.py.
GLOO_STALL_TIMEOUT_S = 60.0
# A rank counts as working only above this share of a core, so a healthy run must keep one rank above it, on its own
# CPU, in every GLOO_STALL_TIMEOUT_S: ranks that take turns or wait on child processes can fall under it on a starved
# host. A rank waiting in a collective, a store wait or a lock uses less, not none: each gloo group it holds runs an
# event loop that wakes about 100 times a second, about 0.14% of a core. A rank holding eight groups or more stays
# above the share while it waits, so its own collective timeout or GLOO_RUN_CEILING_S ends its hang.
_WORKING_CPU_SHARE = 0.01
# A run still going this long is killed whatever its CPU, so a rank that spins or polls without end cannot hold its
# xdist worker. Over twice the slowest healthy run measured: the reentrant FSDP2 fixture, 27 minutes on a starved host.
GLOO_RUN_CEILING_S = 3600.0
# How often the ranks' CPU time is read while they run.
_STALL_POLL_S = 1.0
# A hung rank's stacks are read until its pipe stays quiet this long; a starved rank can take a while to run its handler.
_STACK_DUMP_S = 1.0
# Bounds the store's connect and untimed ops, among them the barrier that waits out the ranks' spawn skew on a loaded
# host.
STORE_TIMEOUT = datetime.timedelta(seconds=420)
# Set by a rank on reaching a step every rank must reach before any goes past it.
_STEP_KEY = "run_gloo_ranks/{step}/{rank}"
# What torchrun exports for several ranks when a launch sets none, exported here for one rank too. Without it accelerate
# sizes a gloo rank's pool past one thread: on a loaded xdist host two identical forwards in one rank can disagree, and
# several one-rank spawns of an 8-CPU container each start a pool the size of the host.
TORCHRUN_OMP_NUM_THREADS = "1"
# torch's own initializer, which _one_worker_gloo_init calls once patch_gloo_to_one_worker has replaced it.
_STOCK_GLOO_INIT = distributed_c10d.ProcessGroupGloo.__init__


def _cpu_ticks(pid: int) -> int | None:
    """User plus system CPU ``pid`` has used, in clock ticks; ``None`` once it is reaped."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # utime and stime are fields 14 and 15; the command name before them may hold spaces, so split past its ")".
    utime, stime = stat.rsplit(")", 1)[1].split()[11:13]
    return int(utime) + int(stime)


def _thread_states(pid: int) -> dict[int, str]:
    """``pid``'s threads by id, each as its state and the kernel function it sleeps in; empty once it is reaped. A
    thread waiting on a peer (a collective, a store, a lock) sleeps in S; one in D waits on the host, such as a write on
    a busy disk."""
    try:
        threads = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return {}
    states = {}
    for thread in threads:
        try:
            state = Path(f"/proc/{pid}/task/{thread}/stat").read_text().rsplit(")", 1)[1].split()[0]
            states[int(thread)] = f"{state} {Path(f'/proc/{pid}/task/{thread}/wchan').read_text().strip()}"
        except OSError:  # the thread exited after the listing
            continue
    return states


def _state_summary(pid: int, states: Mapping[int, str]) -> str:
    """Where ``pid``'s main thread sleeps, then how many of its other threads sleep where."""
    if not states:
        return "gone"
    others = Counter(where for thread, where in states.items() if thread != pid)
    main = states.get(pid, "gone")
    return f"main thread {main}; others " + ", ".join(f"{count}x {where}" for where, count in others.most_common())


def _ask_for_stacks(pid: int, states: Mapping[int, str]) -> None:
    """Send ``pid`` the SIGUSR1 its stacks are dumped on, through its main thread unless that one sleeps in D. A signal
    sent to the process waits for a main thread in D, such as one writing to a stalled disk, until its wait ends, while
    kill(2) on another thread's id queues the same process-wide signal and wakes that thread to take it."""
    awake = [thread for thread, where in states.items() if where[0] in "RS"]
    target = pid if pid in awake or not awake else awake[0]
    try:
        os.kill(target, signal.SIGUSR1)
    except ProcessLookupError:  # the thread exited since its state was read
        os.kill(pid, signal.SIGUSR1)


def _read_stacks(pipe: Connection) -> str:
    """What a rank's faulthandler wrote into ``pipe``, read until it stays quiet for :data:`_STACK_DUMP_S`."""
    chunks = []
    while pipe.poll(_STACK_DUMP_S):
        chunk = os.read(pipe.fileno(), 1 << 16)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks).decode(errors="replace").rstrip() or "(no stacks written)"


def _ticks_by(samples: Sequence[tuple[float, Sequence[int | None]]], rank: int, by: float) -> int:
    """``rank``'s CPU ticks at its last reading no later than ``by``."""
    return next(ticks[rank] for when, ticks in reversed(samples) if when <= by and ticks[rank] is not None)


def _hang_reason(samples: Sequence[tuple[float, Sequence[int | None]]]) -> str | None:
    """Why the run counts as hung at its last sample, else ``None``: no rank used :data:`_WORKING_CPU_SHARE` of a core
    over the last :data:`GLOO_STALL_TIMEOUT_S`, or the run reached :data:`GLOO_RUN_CEILING_S`. A sample is a time and
    each rank's own CPU ticks, its children's never counted; the first is the spawn, at zero. An exited rank reads
    ``None`` and keeps its last count, so the work it did before exiting still counts."""
    at = samples[-1][0]
    if at - samples[0][0] >= GLOO_RUN_CEILING_S:
        return f"still running at the {GLOO_RUN_CEILING_S}s ceiling, far past the slowest healthy run"
    if at - samples[0][0] < GLOO_STALL_TIMEOUT_S:
        return None
    floor = _WORKING_CPU_SHARE * GLOO_STALL_TIMEOUT_S * os.sysconf("SC_CLK_TCK")
    window_start = at - GLOO_STALL_TIMEOUT_S
    if any(
        _ticks_by(samples, rank, at) - _ticks_by(samples, rank, window_start) >= floor
        for rank in range(len(samples[0][1]))
    ):
        return None
    return (
        f"used under {_WORKING_CPU_SHARE:.0%} of a core for {GLOO_STALL_TIMEOUT_S}s: waiting in a collective, a store "
        f"wait, a lock or a poll that no peer will end, or crashed and not yet exited"
    )


def _all_ranks_reach(store: dist.Store, step: str, rank: int, nprocs: int) -> None:
    """Return once every rank has reached ``step``: a barrier over the store, bounded by its timeout."""
    store.set(_STEP_KEY.format(step=step, rank=rank), "1")
    store.wait([_STEP_KEY.format(step=step, rank=peer) for peer in range(nprocs)])


def _one_worker_gloo_init(self, store: dist.Store, rank: int, size: int, timeout: datetime.timedelta) -> None:
    """``ProcessGroupGloo.__init__`` with one work thread where torch's runs two. In torch 2.11 both threads write the
    group's last-op name with no lock (pytorch/pytorch#179848) and can free that string's buffer twice."""
    options = distributed_c10d.ProcessGroupGloo._Options()
    options._timeout = timeout
    options._devices = [distributed_c10d.ProcessGroupGloo.create_default_device()]
    options._threads = 1
    _STOCK_GLOO_INIT(self, store, rank, size, options)


def patch_gloo_to_one_worker() -> None:
    """Build every gloo group this process creates from here on with :func:`_one_worker_gloo_init`. The class keeps
    its identity: a subclass would fail torch's ``isinstance`` checks on a backend C++ hands back, and
    ``_set_pg_timeout`` would skip the group."""
    distributed_c10d.ProcessGroupGloo.__init__ = _one_worker_gloo_init


def _gloo_rank(
    rank: int,
    worker: Callable[..., object],
    nprocs: int,
    port: int,
    pg_timeout: datetime.timedelta | None,
    env: dict[str, str],
    stack_pipes: tuple[Connection, ...],
    args: tuple,
) -> None:
    # A rank that crashes on a fatal signal prints its threads' stacks. One the harness is about to kill as hung writes
    # them into its own pipe, not into the stderr it shares with its peers, where a stalled write would hold them.
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, file=stack_pipes[rank], all_threads=True)
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(nprocs),
        LOCAL_RANK=str(rank),
        LOCAL_WORLD_SIZE=str(nprocs),
    )
    os.environ.update(env)
    patch_gloo_to_one_worker()
    # STORE_TIMEOUT in place of pg_timeout.
    store = dist.TCPStore("127.0.0.1", port, is_master=False, timeout=STORE_TIMEOUT)
    # Spawn and import skew is waited out here under STORE_TIMEOUT, not in init's rendezvous, which ``pg_timeout``
    # bounds.
    _all_ranks_reach(store, "joined", rank, nprocs)
    timeout_kwargs = {} if pg_timeout is None else {"timeout": pg_timeout}
    dist.init_process_group("gloo", rank=rank, world_size=nprocs, store=store, **timeout_kwargs)
    try:
        # gloo's init returns on one rank while a peer is still connecting, and a peer whose pair closes mid-connect
        # fails its init. So no worker starts before every rank is through init.
        _all_ranks_reach(store, "initialized", rank, nprocs)
        worker(rank, *args)
    finally:
        dist.destroy_process_group()


def new_groups(rank: int, rank_lists: list[list[int]], timeout: datetime.timedelta) -> dist.ProcessGroup | None:
    """Create a group for every list in ``rank_lists`` and return the one holding ``rank``. COLLECTIVE, same lists in
    the same order. ``dist.new_group`` without ``timeout`` gets gloo's 30-minute default, so a stuck collective would
    raise nothing before the harness kills the run."""
    mine = None
    for ranks in rank_lists:
        group = dist.new_group(ranks, timeout=timeout)
        if rank in ranks:
            mine = group
    return mine


def _watch(
    context: mp.ProcessContext, worker: Callable[..., object], nprocs: int, stack_readers: Sequence[Connection]
) -> None:
    """Join the ranks, killing them once :func:`_hang_reason` calls the run hung."""
    samples: list[tuple[float, list[int | None]]] = [(time.monotonic(), [0] * nprocs)]
    while not context.join(timeout=_STALL_POLL_S):
        # An exited rank is not read: once joined, its pid may name another process.
        ticks = [None if process.exitcode is not None else _cpu_ticks(process.pid) for process in context.processes]
        samples.append((time.monotonic(), ticks))
        reason = _hang_reason(samples)
        if reason is not None:
            stuck = [rank for rank, process in enumerate(context.processes) if process.is_alive()]
            pids = {rank: context.processes[rank].pid for rank in stuck}
            states = {rank: _thread_states(pids[rank]) for rank in stuck}
            for rank in stuck:
                _ask_for_stacks(pids[rank], states[rank])
            report = "".join(
                f"\nrank {rank}: {_state_summary(pids[rank], states[rank])}\n{_read_stacks(stack_readers[rank])}"
                for rank in stuck
            )
            for process in context.processes:
                if process.is_alive():
                    process.kill()
                process.join()
            raise TimeoutError(f"{worker.__qualname__}: rank(s) {stuck} of {nprocs} {reason}; killed{report}")


def run_gloo_ranks(
    worker: Callable[..., object],
    nprocs: int,
    *args,
    pg_timeout: datetime.timedelta | None = None,
    env: Mapping[str, str] | None = None,
) -> None:
    """Run ``worker(rank, *args)`` in ``nprocs`` spawned processes sharing one gloo group, with torchrun's env plus
    ``env``. ``worker`` must be module-level, since spawn pickles it by reference. A rank that raises or dies fails
    this call once peers stop. ``OMP_NUM_THREADS`` in ``env`` lands too late for OpenMP. The ranks are killed once
    none has used :data:`_WORKING_CPU_SHARE` of a core over :data:`GLOO_STALL_TIMEOUT_S`, or once the run reaches
    :data:`GLOO_RUN_CEILING_S`, with a ``TimeoutError`` holding each live rank's thread states and Python stacks."""
    # Hosted here so the store outlives every rank: a rank may exit while a peer still has store traffic to send.
    store = dist.TCPStore("127.0.0.1", free_port(), is_master=True, timeout=STORE_TIMEOUT, wait_for_workers=False)
    stack_readers, stack_writers = zip(*(mp.Pipe(duplex=False) for _ in range(nprocs)), strict=True)
    try:
        # By key rather than patch.dict, which rewrites the whole environment under the store's live thread.
        exports_omp = "OMP_NUM_THREADS" not in os.environ
        if exports_omp:
            os.environ["OMP_NUM_THREADS"] = TORCHRUN_OMP_NUM_THREADS
        try:
            context = mp.start_processes(
                _gloo_rank,
                args=(worker, nprocs, store.port, pg_timeout, dict(env or {}), stack_writers, args),
                nprocs=nprocs,
                join=False,
                start_method="spawn",
            )
        finally:
            if exports_omp:
                del os.environ["OMP_NUM_THREADS"]
        _watch(context, worker, nprocs, stack_readers)
    finally:
        for pipe in stack_readers + stack_writers:
            pipe.close()


class _ReturnThroughFile:
    """``worker`` writing what it returns into ``directory``, under its own name in a hang report."""

    def __init__(self, worker: Callable[..., object], directory: str):
        self.__qualname__ = worker.__qualname__
        self.worker = worker
        self.directory = directory

    def __call__(self, rank: int, *args) -> None:
        Path(self.directory, str(rank)).write_bytes(pickle.dumps(self.worker(rank, *args)))


def gloo_rank_results(
    worker: Callable[..., object],
    nprocs: int,
    *args,
    pg_timeout: datetime.timedelta | None = None,
    env: Mapping[str, str] | None = None,
) -> list:
    """What ``worker(rank, *args)`` returned on each rank, in rank order, under :func:`run_gloo_ranks`."""
    with tempfile.TemporaryDirectory() as directory:
        run_gloo_ranks(_ReturnThroughFile(worker, directory), nprocs, *args, pg_timeout=pg_timeout, env=env)
        return [pickle.loads(Path(directory, str(rank)).read_bytes()) for rank in range(nprocs)]
