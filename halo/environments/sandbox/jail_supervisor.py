"""The init of a batch jail: PID 1 of a bubblewrap jail's PID namespace, standard library and :mod:`limits` only (the
host inlines it), so it runs inside the jail without the toolkit. Per request it runs the program once, as a uid of its
own, on the stdio files the host sends, under the run's rlimits and time limit; then it kills every process the run left
and removes the System V IPC objects and POSIX message queues the run left in the jail's IPC namespace. Running as
another uid, a program cannot signal, limit, trace or reach the fds of the init."""

import contextlib
import ctypes
import functools
import json
import math
import os
import select
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator

from halo.environments.sandbox.limits import Limits, apply_limits

# Bytes a protocol message may take; the configuration (argv, environment, rlimits) is the largest.
MESSAGE_BYTES = 1 << 16
# Seconds a jail's processes may take to die and be reaped after their kill (a fork bomb leaves thousands), and how
# often the wait looks. Past it this init counts its jail unclean, and the host gives the jail's init up to a later
# reap.
TEARDOWN_SECONDS = 5.0
TEARDOWN_POLL_SECONDS = 0.002
# Mounted by the host's jail command; a queue a program creates appears here.
MQUEUE_DIR = "/dev/mqueue"

# <sys/ipc.h>; the /proc/sysvipc tables, one per kind of System V object.
_IPC_RMID = 0
_SYSV_TABLES = ("shm", "sem", "msg")
# <linux/prctl.h>
_PR_SET_PDEATHSIG = 1

_LIBC = ctypes.CDLL(None, use_errno=True)


@contextlib.contextmanager
def _acting_as(uid: int) -> Iterator[None]:
    """Run as the program's uid, which may signal its processes and remove its IPC objects, as this init's own uid
    may not without capabilities it does not hold. A change of effective uid clears the parent-death signal bwrap's
    ``--die-with-parent`` set, so it is set again."""
    os.seteuid(uid)
    try:
        yield
    finally:
        os.seteuid(0)
        if _LIBC.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
            raise SystemExit(f"prctl(PR_SET_PDEATHSIG) failed: {os.strerror(ctypes.get_errno())}")


def _sysv_ids(table: str) -> list[int]:
    try:
        with open(f"/proc/sysvipc/{table}") as fh:
            rows = fh.read().splitlines()[1:]
    except FileNotFoundError:  # a kernel without System V IPC: nothing a program could leave
        return []
    return [int(row.split()[1]) for row in rows if row.strip()]


def _remove_sysv(table: str, ident: int) -> None:
    if table == "shm":
        _LIBC.shmctl(ident, _IPC_RMID, None)
    elif table == "sem":
        _LIBC.semctl(ident, 0, _IPC_RMID)
    else:
        _LIBC.msgctl(ident, _IPC_RMID, None)


def _clear_ipc() -> bool:
    """Remove the IPC objects a run left in the jail's namespace; whether none is left."""
    for table in _SYSV_TABLES:
        for ident in _sysv_ids(table):
            _remove_sysv(table, ident)
    for name in os.listdir(MQUEUE_DIR):
        os.unlink(os.path.join(MQUEUE_DIR, name))
    return not any(_sysv_ids(table) for table in _SYSV_TABLES) and not os.listdir(MQUEUE_DIR)


def _signal_every_process() -> None:
    """SIGKILL every process of the program's uid."""
    with contextlib.suppress(ProcessLookupError):
        os.kill(-1, signal.SIGKILL)


def _reap_leader(proc: subprocess.Popen, deadline: float) -> int | None:
    """The program's exit status once reaped by ``deadline``; None if it has not died by then, as a killed process
    in uninterruptible sleep does not. Before the reap of the rest, which would take the status from it."""
    try:
        return proc.wait(timeout=max(deadline - time.monotonic(), 0))
    except subprocess.TimeoutExpired:
        return None


def _kill_every_process(deadline: float) -> bool:
    """Kill and reap every process of the program's uid; whether that took until ``deadline`` at most. As PID 1 this
    process adopts every orphan, so the reap meets each of them."""
    while True:
        _signal_every_process()
        try:
            while os.waitpid(-1, os.WNOHANG) != (0, 0):
                pass
        except ChildProcessError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(TEARDOWN_POLL_SECONDS)


def _run(config: dict, stdio: list[int]) -> dict:
    """One run, its time limit starting once the program has been exec'd (``Popen`` returns after the exec). Every
    process is killed when the program exits, before its status is read. The child drops to the program's uid and
    gid, which clears every capability, before it applies the rlimits and execs."""
    try:
        proc = subprocess.Popen(
            config["argv"],
            stdin=stdio[0],
            stdout=stdio[1],
            stderr=stdio[2],
            cwd=config["cwd"],
            env=config["env"],
            start_new_session=True,
            user=config["uid"],
            group=config["gid"],
            extra_groups=[],
            preexec_fn=functools.partial(apply_limits, Limits(**config["limits"])),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        with _acting_as(config["uid"]):
            clean = _kill_every_process(time.monotonic() + TEARDOWN_SECONDS)
        return {"launch_error": f"{type(exc).__name__}: {exc}", "clean": clean}
    pidfd = os.pidfd_open(proc.pid)
    try:
        poller = select.poll()
        poller.register(pidfd, select.POLLIN)
        timed_out = not poller.poll(math.ceil(config["timeout"] * 1000))
    finally:
        os.close(pidfd)
    deadline = time.monotonic() + TEARDOWN_SECONDS
    with _acting_as(config["uid"]):
        _signal_every_process()
        returncode = _reap_leader(proc, deadline)
        if returncode is None:  # killed past its limit and not dead by the deadline: a time limit in an unclean jail
            return {"returncode": None, "timed_out": True, "clean": False}
        clean = _kill_every_process(deadline) and _clear_ipc()
    return {"returncode": returncode, "timed_out": timed_out, "clean": clean}


def main() -> None:
    """Serve the host over the SOCK_SEQPACKET socket on fd 0: the configuration, then one request per run carrying
    its stdin, stdout and stderr fds, each answered with the run's status. The host's close, or an unclean run, ends
    the jail."""
    if os.getpid() != 1:
        raise SystemExit("jail_supervisor runs only as the init of its own PID namespace (bwrap --as-pid-1)")
    channel = socket.socket(fileno=0)
    config = json.loads(channel.recv(MESSAGE_BYTES))
    if config["uid"] == os.getuid():
        raise SystemExit("the program must run as a uid other than the init's, or it can signal and limit it")
    channel.send(json.dumps({"ready": True}).encode())
    while True:
        request, stdio, _flags, _address = socket.recv_fds(channel, MESSAGE_BYTES, 3)
        if not request:
            return
        try:
            if len(stdio) != 3:
                raise SystemExit(f"a run request carries {len(stdio)} fds, not its stdin, stdout and stderr")
            report = _run(config, stdio)
        finally:
            for fd in stdio:
                os.close(fd)
        channel.send(json.dumps(report).encode())
        if not report["clean"]:
            return


if __name__ == "__main__":
    sys.exit(main())
