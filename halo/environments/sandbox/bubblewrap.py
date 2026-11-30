"""The local backend under a bubblewrap namespace jail: fresh user/mount/PID/IPC/UTS namespaces, no network unless
``allow_network``, only the working directory writable, and the jail's root a subordinate uid of this process's user,
so a program owns no host file and ``RLIMIT_NPROC`` binds it. A session's batch runs every stdin in one jail, under
an init (:mod:`jail_supervisor`) that gives each run a fresh process tree, working directory and IPC objects."""

import contextlib
import ctypes
import dataclasses
import errno
import itertools
import json
import logging
import os
import platform
import shutil
import signal
import socket
import stat
import struct
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator
from typing import NamedTuple

from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT
from halo.environments.sandbox.inlined_source import JAIL_SUPERVISOR_FILES, inlined_source
from halo.environments.sandbox.jail_supervisor import (
    MESSAGE_BYTES,
    MQUEUE_DIR,
    TEARDOWN_POLL_SECONDS,
    TEARDOWN_SECONDS,
)
from halo.environments.sandbox.languages import LanguageSpec
from halo.environments.sandbox.local import (
    LAUNCH_TIMEOUT_SECONDS,
    PYTHON_INTERPRETER,
    LocalSession,
    LocalSubprocessSandbox,
    captured_text,
    readable_within,
    require_run_timeout,
    sandbox_execution_gate,
    stdio_files,
)
from halo.environments.sandbox.results import SandboxInfraError, SandboxResult, host_fault_result
from halo.environments.sandbox.workspace import Owner, Workspace

logger = logging.getLogger(__name__)

# Bound read-only into the jail (``--ro-bind-try`` skips absent paths); ``/usr/local`` carries pip/uv interpreters.
_DEFAULT_RO_BINDS = ("/usr", "/usr/local", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt")

# <linux/prctl.h>; the stdlib exposes no prctl.
_PR_SET_CHILD_SUBREAPER = 36
_PR_GET_CHILD_SUBREAPER = 37
_LIBC = ctypes.CDLL(None, use_errno=True)

# Fixed, so a traceback, which names its source by absolute path, shows this path rather than the host's.
_JAIL_WORKDIR = "/sandbox"

# ``<user>:<start>:<count>`` subordinate id ranges, which newuidmap/newgidmap map.
_SUBORDINATE_ID_FILES = ("/etc/subuid", "/etc/subgid")

# bwrap's messages: the kernel refused the jail a fresh /proc; the jail's root cannot reach a path it binds; bwrap or
# the kernel refused the seccomp program.
_PROC_MOUNT_REFUSED = "Can't mount proc"
_BIND_SOURCE_UNREACHABLE = "Can't find source path"
_SECCOMP_REFUSED = "seccomp"

# The kernel grants a user namespace a fresh proc only beside one already fully visible, and a container's /proc is
# not (Docker masks parts of it, the NVIDIA runtime more). A clean one elsewhere is, and leaves those masks in place.
_CLEAN_PROC_MOUNT = "mkdir -p /run/fullproc && mount -t proc proc /run/fullproc"

# The keyring syscalls (add_key, request_key, keyctl) of each ABI a machine's kernel runs, by audit arch: a jail
# inherits this process's session keyring and may use it whatever its uid, so its seccomp filter refuses them.
# x86_64 also runs the x32 ABI (its numbers with bit 30 set) and i386; aarch64 runs arm.
_KEYRING_SYSCALLS = {
    "x86_64": (
        (0xC000003E, (248, 249, 250, 0x40000000 | 248, 0x40000000 | 249, 0x40000000 | 250)),
        (0x40000003, (286, 287, 288)),
    ),
    "aarch64": ((0xC00000B7, (217, 218, 219)), (0x40000028, (309, 310, 311))),
}
# <linux/filter.h>, <linux/seccomp.h>: the instructions the filter uses, the fields of seccomp_data it reads, and
# its verdicts (a call under an ABI it does not know kills the program).
_BPF_LD_W_ABS = 0x20
_BPF_JEQ_K = 0x15
_BPF_RET_K = 0x06
_SECCOMP_DATA_NR = 0
_SECCOMP_DATA_ARCH = 4
_SECCOMP_RET_ALLOW = 0x7FFF0000
_SECCOMP_RET_ERRNO = 0x00050000
_SECCOMP_RET_KILL_PROCESS = 0x80000000
# Stands in a jail command for the descriptor bwrap reads its seccomp filter from, opened per launch.
_FILTER_FD_PLACEHOLDER = "$SECCOMP_FD"

# Run by the jail's interpreter with ``-c``: the toolkit is not inside the jail.
_SUPERVISOR_SOURCE = inlined_source(JAIL_SUPERVISOR_FILES)
# Seconds a batch jail's answer may take past its run's time limit before the jail counts as lost.
_BATCH_ANSWER_SLACK_SECONDS = TEARDOWN_SECONDS + LAUNCH_TIMEOUT_SECONDS
# What the shell that execs a one-shot run's program adds to its environment, given a batch jail's program too.
_SHELL_EXEC_ENV = {"PWD": _JAIL_WORKDIR, "SHLVL": "0"}
# A batch jail maps its root (the init) and, one past it, the uid and gid its programs run as, which lets no program
# signal, limit or trace the init; the init keeps only what it needs to hand each program that uid and gid.
_BATCH_PROGRAM_ID = 1
_BATCH_INIT_CAPABILITIES = ("CAP_SETUID", "CAP_SETGID")
# A batch jail's writable directories, the init's own: sticky and world-writable, so its program may add entries but
# not change the directory itself (mode, ACLs, extended attributes, chosen times), which would outlast its run.
_BATCH_DIR_MODE = 0o1777


def _is_child_subreaper() -> bool:
    flag = ctypes.c_int()
    return _LIBC.prctl(_PR_GET_CHILD_SUBREAPER, ctypes.byref(flag), 0, 0, 0) == 0 and bool(flag.value)


def _set_child_subreaper(flag: int) -> None:
    """While set, this process adopts its orphaned descendants."""
    if _LIBC.prctl(
        _PR_SET_CHILD_SUBREAPER, ctypes.c_ulong(flag), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0)
    ):
        raise RuntimeError(
            f"bubblewrap sandbox: prctl(PR_SET_CHILD_SUBREAPER) failed ({os.strerror(ctypes.get_errno())}); "
            "without it every run leaves the jail's init a zombie. Use the 'local' or 'remote' sandbox backend."
        )


def _subordinate_id(path: str) -> int | None:
    """The first id of root's first subordinate range in ``path`` that holds a batch jail's ids, or None."""
    with contextlib.suppress(FileNotFoundError), open(path) as fh:
        for line in fh:
            name, _, rest = line.strip().partition(":")
            start, _, count = rest.partition(":")
            if name in ("root", "0") and start.isdigit() and count.isdigit() and int(count) > _BATCH_PROGRAM_ID:
                return int(start)
    return None


def _keyring_filter_program(machine: str) -> bytes:
    """The seccomp program (cBPF, as bwrap's ``--seccomp`` reads it) refusing the keyring syscalls with ENOSYS under
    each ABI of ``machine`` and killing a program calling under any other. Raises for a machine without a table."""
    abis = _KEYRING_SYSCALLS.get(machine)
    if abis is None:
        raise RuntimeError(
            f"bubblewrap sandbox has no keyring syscall table for machine {machine!r} (known: "
            f"{', '.join(_KEYRING_SYSCALLS)}); without it a jailed program reaches this process's session keyring. "
            "Use the 'local' or 'remote' sandbox backend."
        )
    starts = list(itertools.accumulate((2 + len(numbers) for _, numbers in abis[:-1]), initial=len(abis) + 2))
    deny = starts[-1] + len(abis[-1][1]) + 2
    program = [(_BPF_LD_W_ABS, 0, 0, _SECCOMP_DATA_ARCH)]
    program += [
        (_BPF_JEQ_K, start - index - 2, 0, arch)
        for index, ((arch, _), start) in enumerate(zip(abis, starts, strict=True))
    ]
    program.append((_BPF_RET_K, 0, 0, _SECCOMP_RET_KILL_PROCESS))
    for _, numbers in abis:
        program.append((_BPF_LD_W_ABS, 0, 0, _SECCOMP_DATA_NR))
        for number in numbers:
            program.append((_BPF_JEQ_K, deny - len(program) - 1, 0, number))
        program.append((_BPF_RET_K, 0, 0, _SECCOMP_RET_ALLOW))
    program.append((_BPF_RET_K, 0, 0, _SECCOMP_RET_ERRNO | errno.ENOSYS))
    return b"".join(struct.pack("=HBBI", *instruction) for instruction in program)


def _with_filter_fd(argv: list[str], fd: int) -> list[str]:
    if argv.count(_FILTER_FD_PLACEHOLDER) != 1:
        raise RuntimeError("a bubblewrap jail command must name its seccomp filter descriptor exactly once")
    return [str(fd) if token == _FILTER_FD_PLACEHOLDER else token for token in argv]


def _reap_group(pgid: int) -> bool:
    """Reap exited children in group ``pgid`` without blocking; whether none is left there."""
    try:
        while os.waitid(os.P_PGID, pgid, os.WEXITED | os.WNOHANG) is not None:
            pass
    except ChildProcessError:
        return True
    return False


class _JailReaper:
    """Reaps the init (the jail's PID 1) that ``bwrap`` exits without reaping on every run.

    Holds ``PR_SET_CHILD_SUBREAPER`` while any jailed run is in flight, so the orphaned init is reparented here. The
    flag belongs to a process and no fork or unpickled sandbox carries it, so it is taken where a run starts; released
    between runs, it leaves other orphans (a trainer rank's Ray daemons) to the container's init. The init stays in the
    run's process group, whose id no new process can take while a member is unreaped, so a wait on the group reaps it
    and no other child. It exits only once every task in the jail has, so a later run finishes one that outlives it.
    """

    def __init__(self) -> None:
        self._reset()
        os.register_at_fork(after_in_child=self._reset)

    def _reset(self) -> None:
        self._lock = threading.Lock()
        self._runs = 0
        self._held_before = False
        self._unreaped: set[int] = set()

    @contextlib.contextmanager
    def held(self):
        with self._lock:
            if self._runs == 0:
                self._held_before = _is_child_subreaper()
                if not self._held_before:
                    _set_child_subreaper(1)
            self._runs += 1
        try:
            yield
        finally:
            with self._lock:
                self._runs -= 1
                if self._runs == 0 and not self._held_before:
                    _set_child_subreaper(0)

    def reap(self, leader: int) -> None:
        """Reap ``leader``'s group, waiting at most :data:`TEARDOWN_SECONDS`, then what earlier runs left."""
        deadline = time.monotonic() + TEARDOWN_SECONDS
        while not _reap_group(leader):
            if time.monotonic() >= deadline:
                logger.warning(
                    "bubblewrap sandbox: the jail of run %d did not exit within %gs of its kill; a later run reaps it",
                    leader,
                    TEARDOWN_SECONDS,
                )
                with self._lock:
                    self._unreaped.add(leader)
                break
            time.sleep(TEARDOWN_POLL_SECONDS)
        with self._lock:
            self._unreaped = {group for group in self._unreaped if not _reap_group(group)}


_jail_reaper = _JailReaper()


def _signal_status(returncode: int | None) -> int | None:
    """``bwrap`` exits ``128 + n`` for a program killed by signal ``n``, read back as ``subprocess`` reports it, ``-n``.
    A program that exits with such a code itself reads as that signal, in a batch jail too."""
    if returncode is not None and 128 < returncode < 128 + signal.NSIG:
        return 128 - returncode
    return returncode


def _copy_tree(source: str, destination: str, owner: Owner) -> None:
    """Copy the directories and regular files under ``source`` into the empty ``destination``, keeping their modes
    and handing each to ``owner``; links and special files stay behind."""
    for root, dirs, files in os.walk(source):
        target = os.path.join(destination, os.path.relpath(root, source))
        dirs[:] = [name for name in dirs if not os.path.islink(os.path.join(root, name))]
        for name in dirs:
            os.mkdir(os.path.join(target, name), stat.S_IMODE(os.lstat(os.path.join(root, name)).st_mode))
            os.chown(os.path.join(target, name), *owner, follow_symlinks=False)
        for name in files:
            path = os.path.join(root, name)
            if stat.S_ISREG(os.lstat(path).st_mode):
                shutil.copyfile(path, os.path.join(target, name), follow_symlinks=False)
                shutil.copymode(path, os.path.join(target, name), follow_symlinks=False)
                os.chown(os.path.join(target, name), *owner, follow_symlinks=False)


class _BatchDirs(NamedTuple):
    """The host directories a batch jail binds writable, at ``/sandbox``, ``/tmp`` and ``/dev/shm``."""

    workdir: str
    tmp: str
    shm: str


class _BatchJail:
    """One jail whose init (:mod:`jail_supervisor`) runs a session's prepared program once per :meth:`run`, launched
    by the first. Each run starts from a fresh copy of the session's working directory and empty ``/tmp`` and
    ``/dev/shm``, host directories cleared here before it, and holds an execution slot only while its program runs."""

    def __init__(self, sandbox: "BubblewrapSandbox", spec: LanguageSpec, timeout: float):
        self._sandbox = sandbox
        self._answer_seconds = require_run_timeout(timeout) + _BATCH_ANSWER_SLACK_SECONDS
        self._program_ids = Owner(*(host_id + _BATCH_PROGRAM_ID for host_id in sandbox.program_owner))
        self._config = {
            "argv": sandbox._run_argv(spec),
            "cwd": _JAIL_WORKDIR,
            "env": {**sandbox._child_env(_JAIL_WORKDIR), **_SHELL_EXEC_ENV},
            "limits": dataclasses.asdict(sandbox.limits.for_run(spec, timeout)),
            "timeout": timeout,
            "uid": _BATCH_PROGRAM_ID,
            "gid": _BATCH_PROGRAM_ID,
        }
        self._proc: subprocess.Popen | None = None
        with contextlib.ExitStack() as resources:
            root = Workspace(tempfile.mkdtemp(prefix="halo_batch_"), sandbox.program_owner)
            resources.callback(root.remove)
            root.hand_over()
            self._dirs = _BatchDirs(*(os.path.join(root.path, name) for name in _BatchDirs._fields))
            for path in self._dirs:
                os.mkdir(path)
                os.chown(path, *sandbox.program_owner)
                os.chmod(path, _BATCH_DIR_MODE)
            self._made_ns = os.stat(self._dirs.workdir).st_mtime_ns
            self._resources = resources.pop_all()

    def run(self, workdir: str, stdin: str) -> tuple[SandboxResult, bool]:
        """Run the program once on ``stdin`` from a copy of ``workdir``: its result, and whether the jail is clean for
        another run. A launch or answer past its bound, or an init that dies, raises :class:`SandboxInfraError`."""
        self._reset(workdir)
        with stdio_files(stdin) as (feed, out, err):
            with sandbox_execution_gate.slot():
                if self._proc is None:
                    self._launch()
                socket.send_fds(self._channel, [b"run"], [feed.fileno(), out.fileno(), err.fileno()])
                report = self._answer(self._answer_seconds)
            if "launch_error" in report:
                raise SandboxInfraError(f"the batch jail could not start the program: {report['launch_error']}")
            result = self._sandbox._program_result(
                captured_text(out), captured_text(err), _signal_status(report["returncode"]), report["timed_out"]
            )
        return result, report["clean"]

    def close(self) -> None:
        """End the jail and remove its directories. Idempotent; never raises, as a grade's cleanup."""
        try:
            self._resources.close()
        except Exception:
            logger.warning("A batch jail failed to close cleanly", exc_info=True)

    def _reset(self, workdir: str) -> None:
        """Empty the three directories and copy ``workdir`` in. Their times go back too: a program cannot set them, but
        when it last changed an entry would still reach the next run."""
        for path in self._dirs:
            Workspace(path).keep_only(set())
            if os.listdir(path):
                raise SandboxInfraError(f"a batch jail's directory {path} could not be emptied between runs")
        _copy_tree(workdir, self._dirs.workdir, self._program_ids)
        for path in self._dirs:
            os.utime(path, ns=(self._made_ns, self._made_ns))

    def _launch(self) -> None:
        """Start the jail inside its first run's slot, as a run's launch is; the reaper's window spans its life."""
        self._resources.enter_context(_jail_reaper.held())
        self._diagnostics = self._resources.enter_context(tempfile.TemporaryFile())  # noqa: SIM115 — closed with the jail
        self._channel, jail_end = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self._resources.callback(self._channel.close)
        with jail_end, self._sandbox._filter_fd() as filter_fd:
            self._proc = subprocess.Popen(
                _with_filter_fd(self._sandbox._batch_jail_command(self._dirs), filter_fd),
                stdin=jail_end,
                stdout=subprocess.DEVNULL,
                stderr=self._diagnostics,
                cwd=self._dirs.workdir,
                env=self._sandbox._child_env(_JAIL_WORKDIR),
                start_new_session=True,
                pass_fds=(filter_fd,),
            )
        self._resources.callback(self._sandbox._end_group, self._proc)
        self._channel.send(json.dumps(self._config).encode())
        if self._answer(LAUNCH_TIMEOUT_SECONDS) != {"ready": True}:
            raise SandboxInfraError("the batch jail's init did not report ready")

    def _answer(self, seconds: float) -> dict:
        if not readable_within((self._channel.fileno(),), seconds):
            raise SandboxInfraError(f"the batch jail did not answer within {seconds:g} s")
        message = self._channel.recv(MESSAGE_BYTES)
        if not message:
            detail = captured_text(self._diagnostics).strip().splitlines()
            raise SandboxInfraError(f"the batch jail's init exited: {detail[-1] if detail else 'no message'}")
        return json.loads(message)


class BubblewrapSession(LocalSession):
    """A local session whose :meth:`run_batch` runs every stdin in one jail (:class:`_BatchJail`). A run the jail could
    not clean up after ends it, and the next run opens another. Once the host loses a jail, the session's remaining
    tests, the lost one's first, run each in a jail of its own, as the base :meth:`~LocalSession.run_batch` runs
    them."""

    def __init__(self, workspace: Workspace, executor: "BubblewrapSandbox"):
        super().__init__(workspace, executor)
        self._batch_lost = False

    def run_batch(
        self, code: str, stdins: Iterable[str], *, timeout: float = SANDBOX_DEFAULT_TIMEOUT, language: str = "python"
    ) -> Iterator[SandboxResult]:
        jail: _BatchJail | None = None
        pending = iter(stdins)
        try:
            for stdin in pending:
                if not self._batch_lost:
                    jail, result = self._batched_run(jail, code, stdin, timeout, language)
                    if result is not None:
                        yield result
                        continue
                # One base batch for this test and the rest, so a failed reset stops every later run.
                yield from super().run_batch(
                    code, itertools.chain([stdin], pending), timeout=timeout, language=language
                )
                return
        finally:
            if jail is not None:
                jail.close()

    def _batched_run(
        self, jail: _BatchJail | None, code: str, stdin: str, timeout: float, language: str
    ) -> tuple[_BatchJail | None, SandboxResult | None]:
        """The jail for the next run and this run's result; no result when the host lost the jail, no verdict on the
        program, which marks the session's batch lost."""
        try:
            spec, refused = self._ready(code, language, None)
        except Exception as exc:  # writing or building the source failed on the host's side, as a one-shot run reports
            return jail, host_fault_result("backend", exc)
        if refused is not None:
            return jail, refused
        try:
            jail = jail or _BatchJail(self._executor, spec, timeout)
            result, clean = jail.run(self.workdir, stdin)
        except Exception as exc:
            logger.warning(
                "A batch jail was lost (%s: %s); this session's remaining tests run each in a jail of its own",
                type(exc).__name__,
                exc,
            )
            self._batch_lost = True
            clean, result = False, None
        if not clean and jail is not None:
            jail.close()
            jail = None
        return jail, result


class BubblewrapSandbox(LocalSubprocessSandbox):
    """Local backend with bubblewrap namespace isolation (network + filesystem). The jail's root runs as
    :attr:`program_owner`, this process's user's first subordinate uid and gid; a batch jail's programs run as the
    next ones."""

    # A session builds once, on an empty stdin, and the jailed program can neither remove its working
    # directory (a mount point) to force a rebuild nor write outside it for one to include.
    COMPILES_WITHOUT_TEST_INPUT = True

    def __init__(
        self,
        *args,
        allow_network: bool = False,
        bwrap_path: str | None = None,
        extra_ro_binds: list[str] | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if bwrap_path:
            # An explicit path must point at a real executable; a typo would otherwise be accepted.
            resolved = bwrap_path if (os.path.isfile(bwrap_path) and os.access(bwrap_path, os.X_OK)) else None
        else:
            resolved = shutil.which("bwrap")
        if not resolved:
            raise RuntimeError(
                "bubblewrap sandbox requires the 'bwrap' binary "
                f"({bwrap_path!r} is not an executable; install the 'bubblewrap' package, "
                "or use the 'local'/'remote' backend)"
                if bwrap_path
                else "bubblewrap sandbox requires the 'bwrap' binary on PATH "
                "(install the 'bubblewrap' package, or use the 'local'/'remote' backend)"
            )
        self.bwrap_path = resolved
        self.allow_network = allow_network
        self.extra_ro_binds = tuple(extra_ro_binds or ())
        self._keyring_filter = _keyring_filter_program(platform.machine())
        if os.geteuid() != 0:
            raise RuntimeError(
                "bubblewrap sandbox runs the jail's root as a subordinate uid of root and hands it the working "
                "directory, which only root may do: run the trainer as root, as the training containers do, or use "
                "the 'local' or 'remote' sandbox backend."
            )
        ids = tuple(_subordinate_id(path) for path in _SUBORDINATE_ID_FILES)
        self._unshare_path = shutil.which("unshare")
        if None in ids or not (self._unshare_path and shutil.which("newuidmap") and shutil.which("newgidmap")):
            raise RuntimeError(
                "bubblewrap sandbox runs the jail's root as a subordinate uid and gid of root, so a jailed program "
                "owns no host file and its process count is bounded. It needs util-linux `unshare`, the uidmap "
                "package (newuidmap, newgidmap) and a range of at least two ids for root in /etc/subuid and "
                "/etc/subgid, which the training image ships. Otherwise use the 'local' or 'remote' sandbox backend."
            )
        self.program_owner = Owner(*ids)
        self._verify_can_sandbox()

    @property
    def isolated(self) -> bool:
        """Confined only while the jail has its own network namespace."""
        return not self.allow_network

    def open_session(self) -> BubblewrapSession:
        return BubblewrapSession(self._new_workspace(), self)

    def _verify_can_sandbox(self) -> None:
        """Raise at construction if bwrap cannot create a sandbox here: a blocked namespace makes ``bwrap`` exit
        before the child runs, which grading would read as a failed solution."""
        try:
            probe = self.run("pass")  # exercises the real wrapped python run path once
        except PermissionError as exc:
            raise RuntimeError(
                f"bubblewrap sandbox cannot hand its working directory under {tempfile.gettempdir()} to the jail's "
                f"root, uid {self.program_owner.uid} ({exc}): that filesystem refuses root's chown (a root-squashed "
                "NFS mount, a user-namespace-remapped runtime). Point TMPDIR at a local filesystem, or use the "
                "'local' or 'remote' sandbox backend."
            ) from exc
        if probe.ok:
            self._verify_batch_jail()
            return
        detail = (probe.error or probe.stderr or "").strip().splitlines()
        tail = detail[-1] if detail else f"exit code {probe.returncode}"
        if _SECCOMP_REFUSED in tail or probe.returncode == -signal.SIGSYS:
            raise RuntimeError(
                f"bubblewrap's jail cannot run under its keyring seccomp filter ({tail}): bwrap refused the program "
                f"built for machine {platform.machine()!r}, or the filter killed a call the jail itself makes "
                "(SIGSYS). The filter is the toolkit's own (_keyring_filter_program), not the host's to change: use "
                "the 'local' or 'remote' sandbox backend."
            )
        if _PROC_MOUNT_REFUSED in tail:
            raise RuntimeError(
                f"bubblewrap cannot mount the jail's /proc ({tail}): the kernel grants one only while a proc "
                "mount in the container is fully visible, and the container's /proc has masks over parts of it "
                "(Docker's; in a GPU container, the NVIDIA runtime's). Mount a clean one beside it before the "
                f"trainer starts: `{_CLEAN_PROC_MOUNT}` (needs CAP_SYS_ADMIN). Otherwise use the 'local' or "
                "'remote' sandbox backend."
            )
        if _BIND_SOURCE_UNREACHABLE in tail:
            raise RuntimeError(
                f"bubblewrap's jail cannot reach a path it binds ({tail}): its root is uid {self.program_owner.uid}, "
                "not this process's, so every directory above a bound path must be searchable by other users, "
                f"as /tmp is. The working directories live under {tempfile.gettempdir()}: point TMPDIR at such a "
                "directory, or use the 'local' or 'remote' sandbox backend."
            )
        raise RuntimeError(
            f"bubblewrap cannot create a sandbox in this environment ({tail}). The container needs "
            "permission to create namespaces — run it with --privileged (or --cap-add SYS_ADMIN "
            "--security-opt seccomp=unconfined --security-opt apparmor=unconfined). Otherwise use the "
            "'local' or 'remote' sandbox backend."
        )

    def _verify_batch_jail(self) -> None:
        """Raise at construction unless a batch jail runs a program and comes back clean: grading would otherwise lose
        every test to it (bwrap without ``--as-pid-1`` or ``--mqueue``, a kernel refusing the init's System V calls) or
        open a jail per test."""
        with self.open_session() as session:
            spec, refused = session._ready("pass", "python", None)
            probe, clean = refused, False
            if refused is None:
                jail = _BatchJail(self, spec, SANDBOX_DEFAULT_TIMEOUT)
                try:
                    probe, clean = jail.run(session.workdir, "")
                except SandboxInfraError as exc:
                    probe = SandboxResult(error=str(exc))
                finally:
                    jail.close()
        if not (probe.ok and clean):
            raise RuntimeError(
                f"bubblewrap sandbox cannot run a submission's tests in one jail ({probe.error or probe.stderr}): "
                "the jail's init needs bwrap's --as-pid-1, --mqueue and --remount-ro, and the kernel's System V IPC "
                "calls. Otherwise use the 'local' or 'remote' sandbox backend."
            )

    def _run_in_new_session(
        self,
        argv: list[str],
        *,
        stdin: str,
        timeout: float,
        cwd: str,
        env: dict[str, str],
        started: tuple[int, int] | None = None,
        inherited: tuple[int, ...] = (),
    ) -> tuple[str, str, int | None, bool]:
        """Runs inside the subreaper window :meth:`_reap_adopted` needs, handing the jail its seccomp filter. The init
        cannot die of its program's signal, so ``bwrap`` reports one as an exit status (:func:`_signal_status`)."""
        with _jail_reaper.held(), self._filter_fd() as filter_fd:
            stdout, stderr, returncode, timed_out = super()._run_in_new_session(
                _with_filter_fd(argv, filter_fd),
                stdin=stdin,
                timeout=timeout,
                cwd=cwd,
                env=env,
                started=started,
                inherited=(*inherited, filter_fd),
            )
        return stdout, stderr, _signal_status(returncode), timed_out

    @contextlib.contextmanager
    def _filter_fd(self) -> Iterator[int]:
        """A descriptor of one launch's own on the keyring seccomp program: bwrap reads it to its end, so concurrent
        launches sharing one would each read part of it."""
        fd = os.memfd_create("halo-keyring-filter")
        try:
            os.write(fd, self._keyring_filter)
            os.lseek(fd, 0, os.SEEK_SET)
            yield fd
        finally:
            os.close(fd)

    @staticmethod
    def _child_env(workdir: str) -> dict[str, str]:
        return LocalSubprocessSandbox._child_env(_JAIL_WORKDIR)

    def _reap_adopted(self, leader: int) -> None:
        _jail_reaper.reap(leader)

    def _wrap_command(self, argv: list[str], workdir: str) -> list[str]:
        # The program gets its own session inside the jail, so a `kill(0, ...)` it sends reaches neither bwrap nor the
        # init, as on `local`.
        return self._jail_prefix() + [
            "--tmpfs",
            "/tmp",
            "--bind",
            workdir,
            _JAIL_WORKDIR,  # the only writable mount
            "--chdir",
            _JAIL_WORKDIR,
            "--",
            "setsid",
            *argv,
        ]

    def _batch_jail_command(self, dirs: "_BatchDirs") -> list[str]:
        """A jail whose init is :mod:`jail_supervisor`. Its root and ``/dev`` are read-only, so every place a run can
        write is a host directory :class:`_BatchJail` empties between runs, or an IPC table the init clears."""
        return self._jail_prefix(mapped_ids=_BATCH_PROGRAM_ID + 1, kept_capabilities=_BATCH_INIT_CAPABILITIES) + [
            "--bind",
            dirs.shm,
            "/dev/shm",
            "--mqueue",
            MQUEUE_DIR,
            "--remount-ro",
            "/dev",
            "--bind",
            dirs.tmp,
            "/tmp",
            "--bind",
            dirs.workdir,
            _JAIL_WORKDIR,
            "--remount-ro",
            "/",
            "--chdir",
            _JAIL_WORKDIR,
            "--as-pid-1",
            "--",
            PYTHON_INTERPRETER,
            "-I",
            "-S",
            "-c",
            _SUPERVISOR_SOURCE,
        ]

    def _jail_prefix(self, *, mapped_ids: int = 1, kept_capabilities: tuple[str, ...] = ()) -> list[str]:
        """The namespaces, identity, read-only system and ``/proc`` and ``/dev`` every jail shares, up to its writable
        mounts: ``mapped_ids`` uids and gids from :attr:`program_owner` on, the jail's root the first. Not
        --new-session, which takes the init out of the run's process group, where the group kill reaches it and
        _reap_adopted finds it."""
        uid, gid = self.program_owner
        wrapper: list[str] = [
            self._unshare_path,
            "--user",
            f"--map-users=0:{uid}:{mapped_ids}",
            f"--map-groups=0:{gid}:{mapped_ids}",
            "--setuid",
            "0",
            "--setgid",
            "0",
            "--",
            self.bwrap_path,
            # Kill the jail if the thread that launched it dies; a batch jail's init also ends at its socket's close.
            "--die-with-parent",
            "--cap-drop",  # no program keeps a capability in its namespace: it cannot remount a
            "ALL",  # read-only bind writable and reach the host files under it
            "--seccomp",  # no program reaches a keyring: every jail inherits this process's session keyring
            _FILTER_FD_PLACEHOLDER,
        ]
        for capability in kept_capabilities:
            wrapper += ["--cap-add", capability]
        wrapper += [
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--unshare-cgroup",
        ]
        if not self.allow_network:
            wrapper.append("--unshare-net")
        for path in (*_DEFAULT_RO_BINDS, *self.extra_ro_binds):
            wrapper += ["--ro-bind-try", path, path]
        return wrapper + ["--proc", "/proc", "--dev", "/dev"]
