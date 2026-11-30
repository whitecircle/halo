#!/usr/bin/env python
"""A bubblewrap session's batch runs a submission's tests in one jail: each test a fresh process tree, working
directory, ``/tmp``, ``/dev/shm`` and IPC objects, under its own time limit, with the verdicts one jail per test
gives; and no jail reaches a keyring. Needs a working jail: ``--cap-add SYS_ADMIN``, seccomp and apparmor unconfined,
and a clean proc mounted at /run/fullproc."""

import errno
import os
import pathlib
import platform
import shutil
import signal
import struct
import subprocess
import time
from collections import Counter

import pytest

from halo.environments.sandbox import bubblewrap as _bubblewrap
from halo.environments.sandbox.bubblewrap import BubblewrapSandbox
from halo.environments.sandbox.local import LocalSession
from halo.environments.tasks.coding.grading import run_solution_against_tests
from tests.common.code_contests import CPP_REPLACING_ITS_BINARY

_KEYRING_FILTER = _bubblewrap._keyring_filter_program
# A one-instruction seccomp program killing every call: SECCOMP_RET_KILL_PROCESS.
_KILL_EVERY_CALL = struct.pack("=HBBI", _bubblewrap._BPF_RET_K, 0, 0, _bubblewrap._SECCOMP_RET_KILL_PROCESS)


class _Counting(BubblewrapSandbox):
    """Counts the jails it launches: one-shot (a build or a single run) and batch."""

    def __init__(self, **kwargs):
        self.jails = Counter()
        super().__init__(**kwargs)

    def _wrap_command(self, argv, workdir):
        self.jails["one-shot"] += 1
        return super()._wrap_command(argv, workdir)

    def _batch_jail_command(self, dirs):
        self.jails["batch"] += 1
        return super()._batch_jail_command(dirs)


class _PerTest(_Counting):
    """A session that runs each test in a jail of its own: the base ``run_batch``."""

    def open_session(self):
        return LocalSession(self._new_workspace(), self)


def _host_can_jail() -> bool:
    """Root, bwrap and the rights a jail needs (namespaces, a fresh /proc), probed without the sandbox's code."""
    if os.geteuid() != 0 or shutil.which("bwrap") is None:
        return False
    probe = ["bwrap", "--unshare-pid", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev", "true"]
    return subprocess.run(probe, capture_output=True, check=False).returncode == 0


_HOST_CAN_JAIL = _host_can_jail()


def _build(kind: type[_Counting], **kwargs) -> _Counting:
    """Skips only where the host cannot jail at all: where it can, a sandbox that fails to build, one-shot or batch,
    fails the test. Counts from zero once built."""
    if not _HOST_CAN_JAIL:
        pytest.skip("this host cannot create a bubblewrap jail (root, bwrap, namespace rights, a clean /proc)")
    sandbox = kind(**kwargs)
    sandbox.jails.clear()
    return sandbox


@pytest.fixture
def batch() -> _Counting:
    return _build(_Counting)


@pytest.fixture
def per_test() -> _PerTest:
    return _build(_PerTest)


@pytest.fixture
def served(monkeypatch) -> list[str]:
    """The stdins batch jails were asked to run, in order."""
    stdins: list[str] = []
    run = _bubblewrap._BatchJail.run

    def counted(jail, workdir, stdin):
        stdins.append(stdin)
        return run(jail, workdir, stdin)

    monkeypatch.setattr(_bubblewrap._BatchJail, "run", counted)
    return stdins


# Echoes its input, or fails the way the input names: a wrong answer, a time limit, an exit status, a signal, an
# exit status that reads as a signal.
_PYTHON_VERDICTS = """import os, sys
word = sys.stdin.read().strip()
if word == "hang":
    while True:
        pass
if word == "exit":
    raise SystemExit(3)
if word == "abort":
    os.abort()
if word == "sig":
    raise SystemExit(130)
if word == "raise":
    raise ValueError("boom")
print("nope" if word == "wrong" else word)
"""
_CPP_VERDICTS = """#include <cstdlib>
#include <iostream>
#include <string>
int main() {
    std::string word;
    std::cin >> word;
    if (word == "hang") for (volatile int i = 0;; ++i) {}
    if (word == "exit") return 3;
    if (word == "abort") std::abort();
    if (word == "sig") std::exit(130);
    if (word == "raise") { volatile int* p = nullptr; return *p; }
    std::cout << (word == "wrong" ? "nope" : word) << std::endl;
}
"""
_VERDICT_WORDS = ["a", "wrong", "hang", "exit", "abort", "sig", "raise", "b"]
_VERDICT_TESTS = [{"input": f"{word}\n", "output": f"{word}\n"} for word in _VERDICT_WORDS]
_PROGRAMS = {"python": _PYTHON_VERDICTS, "cpp": _CPP_VERDICTS}


@pytest.mark.parametrize("language", ["python", "cpp"])
def test_batch_verdicts_match_one_jail_per_test(batch, per_test, language):
    """Every field a grade reads, test by test, and the grade itself under ``full``: a pass, a wrong answer, a time
    limit, an exit status, an abort, an exit status read as a signal, a crash."""
    code, stdins = _PROGRAMS[language], [case["input"] for case in _VERDICT_TESTS]
    with batch.open_session() as session:
        batched = list(session.run_batch(code, stdins, timeout=1.0, language=language))
    with per_test.open_session() as session:
        one_by_one = list(session.run_batch(code, stdins, timeout=1.0, language=language))
    assert batched == one_by_one
    assert [result.timed_out for result in batched] == [word == "hang" for word in _VERDICT_WORDS]
    assert batched[_VERDICT_WORDS.index("sig")].returncode == -signal.SIGINT
    grades = [
        run_solution_against_tests(
            code, _VERDICT_TESTS, 1.0, sandbox=sandbox, language=language, verdict_detail="full"
        )
        for sandbox in (batch, per_test)
    ]
    assert grades[0] == grades[1] and grades[0].passed == 2, grades


@pytest.mark.parametrize("language", ["python", "cpp"])
def test_a_grade_opens_one_jail_per_submission_and_builds_once(batch, per_test, language):
    tests = _VERDICT_TESTS[:1] * 6
    builds = int(language == "cpp")
    for sandbox in (batch, per_test):
        sandbox.jails.clear()
        assert run_solution_against_tests(_PROGRAMS[language], tests, sandbox=sandbox, language=language).passed == 6
    assert batch.jails == Counter({"one-shot": builds, "batch": 1}), batch.jails
    assert per_test.jails == Counter({"one-shot": builds + 6}), per_test.jails


# Prints its directories' times, reports what an earlier test of its jail left behind (files and nested directories, a
# directory's mode, times and extended attribute, System V objects, a message queue, a running process that ignores
# SIGTERM) or a source it does not own, then leaves each behind itself.
_PLANTER = r"""
import ctypes, errno, os, signal, subprocess, sys
libc = ctypes.CDLL(None, use_errno=True)
seen = []
print(" ".join(str(os.stat(path).st_mtime_ns) for path in (".", "/tmp", "/dev/shm")))
if os.stat("main.py").st_uid != os.getuid():
    seen.append("main.py not the program's")
for path in ("planted", "/tmp/planted", "/dev/shm/planted"):
    if os.path.exists(path) or os.path.exists(path + "-dir"):
        seen.append(path)
    open(path, "w").write("x")
    os.makedirs(path + "-dir/nested")
    open(path + "-dir/nested/file", "w").write("x")
for path in (".", "/tmp", "/dev/shm"):
    info = os.stat(path)
    if info.st_mtime_ns == 4217 or info.st_mode & 0o777 == 0o750:
        seen.append(f"{path} attributes")
    try:
        if os.getxattr(path, "user.planted"):
            seen.append(f"{path} xattr")
    except OSError:
        pass
    for plant in (lambda: os.chmod(path, 0o750), lambda: os.setxattr(path, "user.planted", b"x"),
                  lambda: os.utime(path, ns=(4217, 4217))):
        try:
            plant()
        except OSError as exc:
            assert exc.errno in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP), exc
    open(os.path.join(path, "touched"), "w").close()
    os.remove(os.path.join(path, "touched"))
for name, create in (("shm", lambda: libc.shmget(4217, 4096, 0o3600)), ("sem", lambda: libc.semget(4217, 1, 0o3600)),
                     ("msg", lambda: libc.msgget(4217, 0o3600))):
    if create() == -1:
        seen.append(f"sysv {name} {os.strerror(ctypes.get_errno())}")
if libc.mq_open(b"/planted", os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600, None) == -1:
    seen.append(f"mqueue {os.strerror(ctypes.get_errno())}")
others = [pid for pid in os.listdir("/proc") if pid.isdigit() and int(pid) not in (1, os.getpid())]
if others:
    seen.append(f"processes {others}")
signal.signal(signal.SIGTERM, signal.SIG_IGN)  # inherited: the leftover outlives anything short of SIGKILL
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
print("fresh" if not seen else "seen: " + "; ".join(seen))
"""


def test_tests_of_one_jail_see_nothing_an_earlier_one_left(batch):
    """Each test also starts with the same directory times, which would otherwise say when the last one wrote."""
    with batch.open_session() as session:
        results = list(session.run_batch(_PLANTER, [""] * 3, timeout=10.0))
    times, verdicts = zip(*(result.stdout.splitlines() for result in results), strict=True)
    assert verdicts == ("fresh",) * 3, results
    assert len(set(times)) == 1, times
    assert batch.jails["batch"] == 1


# Spins or sleeps past its limit, the sleeper beside a descendant of its own; otherwise prints its word and the
# processes it sees besides itself and the init.
_OUTLIVING = """import os, subprocess, sys, time
word = input()
if word == "spin":
    while True:
        pass
if word == "sleep":
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(100)"], start_new_session=True)
    time.sleep(100)
print(word, [pid for pid in os.listdir("/proc") if pid.isdigit() and int(pid) not in (1, os.getpid())])
"""


def test_a_time_limit_kills_only_its_own_test(batch):
    """A program asleep past its limit is killed at the limit, as one spinning is: no CPU limit ends it first. What
    it started goes with it, and the jail serves the next test."""
    with batch.open_session() as session:
        start = time.monotonic()
        results = list(session.run_batch(_OUTLIVING, ["a", "spin", "sleep", "b"], timeout=1.0))
    expected = [("a []\n", False), ("", True), ("", True), ("b []\n", False)]
    assert [(result.stdout, result.timed_out) for result in results] == expected
    assert time.monotonic() - start < 10.0
    assert batch.jails == Counter({"batch": 1}), batch.jails


@pytest.mark.parametrize(
    ("language", "code"),
    [
        ("python", "x = bytearray(512 * 1024 * 1024)\nprint(len(x))"),
        ("cpp", "#include <vector>\nint main() { std::vector<char> v(512L << 20, 1); return v[7] - 1; }"),
    ],
)
def test_a_program_past_its_memory_limit_fails_as_in_a_jail_of_its_own(language, code):
    batch, per_test = (_build(kind, memory_limit_mb=256) for kind in (_Counting, _PerTest))
    results = []
    for sandbox in (batch, per_test):
        with sandbox.open_session() as session:
            results.append(list(session.run_batch(code, ["", ""], timeout=5.0, language=language)))
    assert results[0] == results[1], results
    for result in results[0]:
        assert result.returncode not in (0, None) and not result.timed_out and result.error is None, result
    if language == "python":
        assert "MemoryError" in results[0][0].stderr


def test_stop_on_first_failure_starts_no_test_after_the_failure(batch, served):
    tests = [{"input": word, "output": f"{word}\n"} for word in ("a", "wrong", "b", "c")]
    grade = run_solution_against_tests(_PYTHON_VERDICTS, tests, sandbox=batch, stop_on_first_failure=True)
    assert (grade.passed, grade.graded) == (1, 2), grade.details
    assert served == ["a", "wrong"]


def test_the_grading_budget_starts_no_test_past_it(batch, served):
    tests = [{"input": str(i), "output": f"{i}\n"} for i in range(8)]
    program = "import time\ntime.sleep(0.4)\nprint(input())"
    grade = run_solution_against_tests(program, tests, sandbox=batch, max_grading_seconds=1.0)
    assert grade.budget_hit and 1 <= grade.graded < len(tests) and grade.passed == grade.graded, grade.details
    assert len(served) == grade.graded, "a test started after the budget ran out"


# Signals, limits, starves, traces and reads the init, and locks the message-queue directory it clears; prints what
# succeeded.
# <linux/mount.h>
_MS_BIND = 4096
_MS_REMOUNT = 32
_INIT_PROBE = r"""
import os, resource, signal
reached = []
attempts = {
    "signal": lambda: [os.kill(1, sig) for sig in (signal.SIGKILL, signal.SIGTERM, signal.SIGINT, signal.SIGSTOP)],
    "prlimit": lambda: resource.prlimit(1, resource.RLIMIT_NOFILE, (0, 0)),
    "setpriority": lambda: os.setpriority(os.PRIO_PROCESS, 1, 19),
    "affinity": lambda: os.sched_setaffinity(1, {min(os.sched_getaffinity(0))}),
    "scheduler": lambda: os.sched_setscheduler(1, os.SCHED_IDLE, os.sched_param(0)),
    "oom_score_adj": lambda: open("/proc/1/oom_score_adj", "w").write("1000"),
    "environ": lambda: open("/proc/1/environ", "rb").read(1),
    "mem": lambda: open("/proc/1/mem", "rb").read(1),
    "mqueue": lambda: os.chmod("/dev/mqueue", 0),
    **{f"fd {fd}": lambda fd=fd: os.open(f"/proc/1/fd/{fd}", os.O_WRONLY) for fd in range(3)},
    **{f"link {fd}": lambda fd=fd: os.readlink(f"/proc/1/fd/{fd}") for fd in range(3)},
}
for name, attempt in attempts.items():
    try:
        attempt()
        reached.append(name)
    except PermissionError:
        pass
try:
    os.kill(-1, signal.SIGKILL)
except ProcessLookupError:
    pass
print(reached)
"""


def test_a_program_can_neither_reach_nor_hinder_its_init(batch):
    """The init runs as another uid than its programs, installs no signal handler and is not dumpable, so the next
    test runs in the same jail, on time."""
    with batch.open_session() as session:
        results = list(session.run_batch(_INIT_PROBE, ["", ""], timeout=5.0))
    assert [result.stdout for result in results] == ["[]\n"] * 2, results
    assert batch.jails["batch"] == 1, "the init survived the first test's attempts"


def test_a_batch_jails_program_holds_no_capability(batch):
    """The init keeps what it needs to hand a program its uid; the program keeps nothing, so it cannot remount a
    read-only bind writable."""
    remount = (
        "import ctypes\nlibc = ctypes.CDLL(None, use_errno=True)\n"
        f"rc = libc.mount(None, b'/usr', None, {_MS_REMOUNT | _MS_BIND}, None)\n"
        "print(open('/proc/self/status').read().split('CapEff:')[1].split()[0], rc)"
    )
    with batch.open_session() as session:
        (result,) = session.run_batch(remount, [""], timeout=5.0)
    assert result.stdout.split() == ["0000000000000000", "-1"], result


# Where a run may write: the mounts a batch jail clears between runs, and what holds no state past a run's processes
# (its own /proc entries, its ptys, the device nodes bwrap binds).
_CLEARED_MOUNTS = {"/dev/shm", "/dev/mqueue", "/tmp", "/sandbox"}
_PER_PROCESS_MOUNTS = {
    "/proc",
    "/dev/pts",
    "/dev/null",
    "/dev/zero",
    "/dev/full",
    "/dev/random",
    "/dev/urandom",
    "/dev/tty",
}


def test_every_writable_mount_of_a_batch_jail_is_one_cleared_between_runs(batch):
    """``/`` and ``/dev`` are read-only, so a new writable mount must join what the host or the init clears."""
    program = (
        "print('\\n'.join(l.split()[4] for l in open('/proc/self/mountinfo') if 'rw' in l.split()[5].split(',')))"
    )
    with batch.open_session() as session:
        (result,) = session.run_batch(program, [""], timeout=5.0)
    writable = set(result.stdout.split())
    assert writable - _CLEARED_MOUNTS - _PER_PROCESS_MOUNTS == set(), writable
    assert writable >= _CLEARED_MOUNTS


def _lose_jail_on(monkeypatch, word: str) -> None:
    """The host loses the batch jail as it sends ``word``'s run."""
    run = _bubblewrap._BatchJail.run

    def losing(jail, workdir, stdin):
        if stdin == word:
            os.killpg(jail._proc.pid, signal.SIGKILL)
        return run(jail, workdir, stdin)

    monkeypatch.setattr(_bubblewrap._BatchJail, "run", losing)


def test_a_lost_jail_sends_the_rest_of_its_session_to_jails_of_their_own(batch, monkeypatch):
    """The host losing a batch jail is no verdict on the program: that test reruns alone, as does each one after it,
    so a failing batch path costs no test and no further batch launch."""
    _lose_jail_on(monkeypatch, "lost")
    with batch.open_session() as session:
        results = list(session.run_batch(_PYTHON_VERDICTS, ["a", "lost", "b", "c"], timeout=5.0))
    assert [(result.stdout, result.error) for result in results] == [
        ("a\n", None),
        ("lost\n", None),
        ("b\n", None),
        ("c\n", None),
    ]
    assert batch.jails == Counter({"batch": 1, "one-shot": 3}), batch.jails


def test_a_failed_reset_after_a_lost_jail_starts_no_later_test(batch, monkeypatch):
    """The tests a lost jail leaves run one after another in the session's own directory, so a reset that fails
    there leaves its files to the next: no later test runs."""
    _lose_jail_on(monkeypatch, "lost")
    ran = []
    run = LocalSession.run

    def counted(session, code, **kwargs):
        ran.append(kwargs["stdin"])
        return run(session, code, **kwargs)

    def failing(session):
        raise OSError(errno.EIO, "reset failed")

    monkeypatch.setattr(LocalSession, "run", counted)
    monkeypatch.setattr(LocalSession, "reset_to_prepared", failing)
    with batch.open_session() as session:
        results = list(session.run_batch(_PYTHON_VERDICTS, ["a", "lost", "b", "c"], timeout=5.0))
    assert results[0].stdout == "a\n" and results[0].error is None, results[0]
    assert [result.error for result in results[1:]] == ["sandbox reset failure: OSError: [Errno 5] reset failed"] * 3
    assert ran == ["lost"], ran


def _process_state(pid: str) -> str:
    """``R``, ``S``, ``Z``..., or ``gone``."""
    try:
        return pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1][0]
    except FileNotFoundError:
        return "gone"


def test_an_init_whose_bwrap_dies_dies_with_it(batch, monkeypatch):
    """Each change of the init's effective uid clears the parent-death signal ``--die-with-parent`` set, which the init
    sets again: bwrap dying after a run takes the init along, and the session's remaining tests run alone."""
    run = _bubblewrap._BatchJail.run

    def bwrap_killed(jail, workdir, stdin):
        if stdin == "second":
            (init,) = pathlib.Path(f"/proc/{jail._proc.pid}/task/{jail._proc.pid}/children").read_text().split()
            os.kill(jail._proc.pid, signal.SIGKILL)
            deadline = time.monotonic() + 2.0
            while _process_state(init) not in ("Z", "gone") and time.monotonic() < deadline:
                time.sleep(0.01)
        return run(jail, workdir, stdin)

    monkeypatch.setattr(_bubblewrap._BatchJail, "run", bwrap_killed)
    with batch.open_session() as session:
        results = list(session.run_batch(_PYTHON_VERDICTS, ["first", "second", "third"], timeout=5.0))
    assert [(result.stdout, result.error) for result in results] == [
        ("first\n", None),
        ("second\n", None),
        ("third\n", None),
    ]
    assert batch.jails == Counter({"batch": 1, "one-shot": 2}), batch.jails


@pytest.mark.parametrize(
    "program",
    [
        pytest.param(lambda machine: _KEYRING_FILTER(machine)[:-3], id="truncated"),
        pytest.param(lambda _: _KILL_EVERY_CALL, id="killing-every-call"),
    ],
)
def test_construction_names_a_keyring_filter_the_jail_cannot_run_under(batch, monkeypatch, program):
    """Not the namespace rights the generic refusal names: the filter is the toolkit's."""
    monkeypatch.setattr(_bubblewrap, "_keyring_filter_program", program)
    with pytest.raises(RuntimeError, match="keyring seccomp filter"):
        BubblewrapSandbox()


def test_a_binary_replaced_by_a_rerun_runs_no_later_test(batch, monkeypatch):
    """A rerun works in the session's own directory; what it leaves there runs in no later test."""
    _lose_jail_on(monkeypatch, "plant")
    with batch.open_session() as session:
        words = ["first", "plant", "after", "after"]
        results = list(session.run_batch(CPP_REPLACING_ITS_BINARY, words, timeout=5.0, language="cpp"))
    assert [result.stdout for result in results] == [f"ran {word}\n" for word in words], results


def test_a_host_fault_building_the_source_is_reported_without_losing_the_batch(batch, monkeypatch):
    """A fault writing or building the source is no lost jail: the test reports it, as a one-shot run does, and the
    next runs in the batch jail."""
    ready = _bubblewrap.BubblewrapSession._ready
    calls = []

    def faulting(session, *args):
        calls.append(args)
        if len(calls) == 1:
            raise OSError(28, "No space left on device")
        return ready(session, *args)

    monkeypatch.setattr(_bubblewrap.BubblewrapSession, "_ready", faulting)
    with batch.open_session() as session:
        results = list(session.run_batch(_PYTHON_VERDICTS, ["a", "b"], timeout=5.0))
    assert results[0].error == "sandbox backend failure: OSError: [Errno 28] No space left on device", results[0]
    assert results[1].stdout == "b\n" and results[1].error is None, results[1]
    assert batch.jails == Counter({"batch": 1}), batch.jails


def test_a_jail_its_init_reports_unclean_serves_no_further_test(batch, monkeypatch):
    """An init that could not clean up after a run ends its jail, and the next test opens another."""
    unclean = _bubblewrap._SUPERVISOR_SOURCE.replace(
        'if __name__ == "__main__":', '_clear_ipc = lambda: False\n\n\nif __name__ == "__main__":'
    )
    assert unclean != _bubblewrap._SUPERVISOR_SOURCE
    monkeypatch.setattr(_bubblewrap, "_SUPERVISOR_SOURCE", unclean)
    with batch.open_session() as session:
        results = list(session.run_batch(_PYTHON_VERDICTS, ["a", "b", "c"], timeout=5.0))
    assert [result.stdout for result in results] == ["a\n", "b\n", "c\n"], results
    assert batch.jails == Counter({"batch": 3}), batch.jails


# Stands in for a program that, killed in uninterruptible sleep, does not die: once it made ``stuck``, the init's wait
# on it never returns, a bounded one only at its timeout.
_UNDYING_PROGRAM = """
_wait = subprocess.Popen.wait


def _undying(self, timeout=None):
    if os.path.exists("/sandbox/stuck"):
        if timeout is None:
            time.sleep(3600)
        raise subprocess.TimeoutExpired(self.args, timeout)
    return _wait(self, timeout)


subprocess.Popen.wait = _undying


"""


def test_a_program_that_outlasts_its_kill_ends_its_jail_with_a_time_limit(batch, monkeypatch):
    """By the teardown deadline the init reports a time limit and ends its jail, rather than block on the program until
    the host gives the jail up and reruns the test."""
    guard = 'if __name__ == "__main__":'
    monkeypatch.setattr(
        _bubblewrap, "_SUPERVISOR_SOURCE", _bubblewrap._SUPERVISOR_SOURCE.replace(guard, _UNDYING_PROGRAM + guard)
    )
    program = "import time\nword = input()\nif word == 'stuck':\n    open('stuck', 'w').close()\n    time.sleep(100)\n"
    program += "print(word)"
    with batch.open_session() as session:
        start = time.monotonic()
        results = list(session.run_batch(program, ["stuck", "b"], timeout=1.0))
    assert [(result.stdout, result.timed_out, result.error) for result in results] == [
        ("", True, None),
        ("b\n", False, None),
    ]
    assert time.monotonic() - start < 15.0
    assert batch.jails == Counter({"batch": 2}), batch.jails


def test_the_init_holds_no_descriptor_of_a_finished_run(batch, monkeypatch):
    """Each run's stdin, stdout and stderr (up to 64 MiB each) are closed in the init once the run is answered."""
    run = _bubblewrap._BatchJail.run
    counts = []

    def counted(jail, workdir, stdin):
        answer = run(jail, workdir, stdin)
        (init,) = pathlib.Path(f"/proc/{jail._proc.pid}/task/{jail._proc.pid}/children").read_text().split()
        counts.append(len(os.listdir(f"/proc/{init}/fd")))
        return answer

    monkeypatch.setattr(_bubblewrap._BatchJail, "run", counted)
    with batch.open_session() as session:
        list(session.run_batch(_PYTHON_VERDICTS, ["a", "b", "c"], timeout=5.0))
    assert len(counts) == 3 and len(set(counts)) == 1, counts


def test_a_batch_runs_its_program_in_a_one_shot_runs_environment(batch, per_test):
    """The same variables, and a session of its own: a signal to its group reaches nothing of the init's."""
    program = "import os\nprint(sorted(os.environ.items()), os.getsid(0) == os.getpid())"
    environments = []
    for sandbox in (batch, per_test):
        with sandbox.open_session() as session:
            environments.append([result.stdout for result in session.run_batch(program, [""], timeout=5.0)])
    assert environments[0] == environments[1] and "PWD" in environments[0][0], environments
    assert environments[0][0].endswith(" True\n"), environments


# Adds a key to, requests one from and asks for the id of the session keyring through the native syscalls
# (<asm/unistd.h>) and, on x86_64, asks for the id through the i386 one (int 0x80).
_KEYRING_PROBE = r"""
import ctypes, mmap, platform
libc = ctypes.CDLL(None, use_errno=True)
add_key, request_key, keyctl = {"x86_64": (248, 249, 250), "aarch64": (217, 218, 219)}[platform.machine()]
print("add_key", libc.syscall(add_key, b"user", b"probe", b"x", 1, -3), ctypes.get_errno())
print("request_key", libc.syscall(request_key, b"user", b"probe", None, 0), ctypes.get_errno())
print("keyctl", libc.syscall(keyctl, 0, -3, 0), ctypes.get_errno())
if platform.machine() == "x86_64":
    code = bytes.fromhex("53b820010000bb00000000b9fdffffff31d2cd805bc3")
    page = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    page.write(code)
    print("int80", ctypes.CFUNCTYPE(ctypes.c_int)(ctypes.addressof(ctypes.c_char.from_buffer(page)))())
"""


@pytest.mark.parametrize("path", ["one-shot", "batch"])
def test_no_jail_reaches_a_keyring(batch, path):
    """Every jail inherits this process's session keyring, which a key call reaches whatever its uid: each ABI's
    call fails with ENOSYS."""
    if path == "one-shot":
        result = batch.run(_KEYRING_PROBE, timeout=5.0)
    else:
        with batch.open_session() as session:
            (result,) = session.run_batch(_KEYRING_PROBE, [""], timeout=5.0)
    expected = [f"{call} -1 {errno.ENOSYS}" for call in ("add_key", "request_key", "keyctl")]
    expected += [f"int80 -{errno.ENOSYS}"] if platform.machine() == "x86_64" else []
    assert result.stdout.splitlines() == expected, result
    assert batch.jails == Counter({path: 1}), batch.jails


def _filter_verdict(program: bytes, arch: int, number: int) -> int:
    """Run the seccomp program on one call: a cBPF interpreter for the three instructions it uses."""
    instructions = list(struct.iter_unpack("=HBBI", program))
    fields = {_bubblewrap._SECCOMP_DATA_NR: number, _bubblewrap._SECCOMP_DATA_ARCH: arch}
    counter = accumulator = 0
    while True:
        code, jump_true, jump_false, constant = instructions[counter]
        if code == _bubblewrap._BPF_LD_W_ABS:
            accumulator, counter = fields[constant], counter + 1
        elif code == _bubblewrap._BPF_JEQ_K:
            counter += 1 + (jump_true if accumulator == constant else jump_false)
        else:
            assert code == _bubblewrap._BPF_RET_K, code
            return constant


# add_key, request_key and keyctl by audit arch, from the kernel's syscall tables: x86_64 (its x32 numbers with bit
# 30 set) and i386; aarch64 and arm.
_KERNEL_KEYRING_CALLS = {
    "x86_64": {0xC000003E: (248, 249, 250, 0x400000F8, 0x400000F9, 0x400000FA), 0x40000003: (286, 287, 288)},
    "aarch64": {0xC00000B7: (217, 218, 219), 0x40000028: (309, 310, 311)},
}


def test_the_keyring_filter_refuses_only_the_keyring_calls_of_each_abi():
    """Needs no jail: each machine's program, read instruction by instruction."""
    denied = _bubblewrap._SECCOMP_RET_ERRNO | errno.ENOSYS
    assert set(_bubblewrap._KEYRING_SYSCALLS) == set(_KERNEL_KEYRING_CALLS)
    for machine, abis in _KERNEL_KEYRING_CALLS.items():
        program = _bubblewrap._keyring_filter_program(machine)
        for arch, numbers in abis.items():
            assert {_filter_verdict(program, arch, number) for number in numbers} == {denied}, machine
            others = {0, 1, 59, 60, 231, 435, max(numbers) + 1} - set(numbers)
            allowed = {_filter_verdict(program, arch, number) for number in others}
            assert allowed == {_bubblewrap._SECCOMP_RET_ALLOW}, machine
        assert _filter_verdict(program, 0xDEAD, 0) == _bubblewrap._SECCOMP_RET_KILL_PROCESS, machine
    with pytest.raises(RuntimeError, match="no keyring syscall table"):
        _bubblewrap._keyring_filter_program("riscv64")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
