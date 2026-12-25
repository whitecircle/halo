"""The Modal sandbox backend against a fake Modal client whose exec runs the real in-sandbox runner as a local
subprocess, so limits, verdicts and session state go through the production runner. The runner gives each session
its own user, so these tests need root. The live test (a few programs in a real Modal sandbox) runs only with
``HALO_MODAL_LIVE=1``, the Modal SDK and Modal credentials."""

import contextlib
import errno
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import pytest

from halo.cli import ROLLOUT_BACKEND_ENV
from halo.environments.registry import build_environment
from halo.environments.rollouts.ray_actors import ray_init_kwargs
from halo.environments.sandbox import modal_sandbox as ms
from halo.environments.sandbox import runner_session
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.sandbox.inlined_source import PROGRAM_RUNNER_FILES, inlined_source
from halo.environments.sandbox.languages import require_language
from halo.environments.sandbox.limits import (
    LOCAL_FSIZE_LIMIT,
    LOCAL_NPROC_LIMIT,
    RLIMIT_CPU_SLACK_SECONDS,
    SANDBOX_DEFAULT_MEMORY_MB,
    TAMPERED_WORKDIR_RETURNCODE,
    Limits,
    build_program_env,
)
from halo.environments.sandbox.local import LocalSubprocessSandbox
from halo.environments.sandbox.modal_sandbox import ModalSandbox
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.sandbox.runner_messages import Outcome, RunProgram, decode
from halo.environments.sandbox.runner_session import SESSION_UIDS
from halo.environments.tasks.coding.grading import run_solution_against_tests
from tests.common.code_contests import (
    CPP_LEAVING_A_MARKER,
    CPP_REPLACING_ITS_BINARY,
    INPUT_COLLISION_REFUSAL,
    INPUT_MADE_A_DIRECTORY,
    READS_THEN_CHANGES_X,
    REMOVED_INPUT_DIRECTORIES,
    REMOVES_A,
    REPLACED_INPUTS,
    XATTR_PLANTERS,
    user_xattr_dir,
)
from tests.common.session_users import worker_session_uids

_MIB = 1024 * 1024


class _Stdin:
    def __init__(self, modal):
        self._modal = modal
        self.data = ""

    def write(self, text):
        self.data += text

    def write_eof(self):
        pass

    def drain(self):
        if self._modal.fail_next_streams:
            self._modal.fail_next_streams -= 1
            raise ConnectionError("stream reset")


class _Stream:
    def __init__(self, proc, name):
        self._proc, self._name = proc, name

    def read(self):
        self._proc.finish()
        return getattr(self._proc, self._name)


class _FakeProcess:
    """Runs the runner locally, after ``modal.runner_prelude`` in the same process; an expired exec ``timeout`` returns
    -1 as Modal's ``wait()`` does."""

    def __init__(self, modal, argv, timeout):
        self._modal, self._argv, self._timeout = modal, argv, timeout
        self._done = False
        self.stdin = _Stdin(modal)
        self.stdout = _Stream(self, "out")
        self.stderr = _Stream(self, "err")

    def finish(self):
        if self._done:
            return
        self._done = True
        if self._modal.resume is not None:
            self._modal.reached.set()
            self._modal.resume.wait(timeout=30)
        if self._modal.runner_returncode is not None:
            self.out, self.err, self.code = "", "Traceback: boom", self._modal.runner_returncode
            return
        request = decode(self.stdin.data)
        self._modal.requests.append(request)
        argv = [sys.executable, *self._argv[1:3], self._modal.runner_prelude + self._argv[3]]
        with self._modal.lock:
            self._modal.in_flight += 1
            self._modal.peak_in_flight = max(self._modal.peak_in_flight, self._modal.in_flight)
        try:
            proc = subprocess.run(argv, input=self.stdin.data, capture_output=True, text=True, timeout=self._timeout)
            self.out, self.err, self.code = proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired:
            self.out, self.err, self.code = "", "", -1
        finally:
            with self._modal.lock:
                self._modal.in_flight -= 1

    def wait(self):
        self.finish()
        return self.code


class _FakeSandbox:
    def __init__(self, modal, kwargs):
        self.modal, self.kwargs = modal, kwargs
        self.exec_calls = 0
        self.terminated = False

    def exec(self, *argv, timeout=None):
        assert argv[:3] == ("python3", "-I", "-c") and argv[3] == inlined_source(PROGRAM_RUNNER_FILES)
        if os.geteuid() != 0:
            pytest.skip("the runner sets each session's user, which takes root")
        self.exec_calls += 1
        if self.terminated:
            raise RuntimeError("sandbox terminated")
        if self.modal.fail_next_execs:
            self.modal.fail_next_execs -= 1
            raise ConnectionError("transport down")
        return _FakeProcess(self.modal, argv, timeout)

    def terminate(self):
        self.terminated = True


def _fake_modal():
    modal = types.SimpleNamespace(
        sandboxes=[],
        lookups=[],
        registry_images=[],
        requests=[],
        fail_next_execs=0,
        fail_next_streams=0,
        fail_next_creates=0,
        runner_returncode=None,
        runner_prelude="",
        resume=None,
        reached=threading.Event(),
        lock=threading.Lock(),
        in_flight=0,
        peak_in_flight=0,
    )

    class Image:
        def __init__(self, label):
            self.label = label

        @staticmethod
        def debian_slim(python_version=None):
            return Image(f"debian_slim:{python_version}")

        @staticmethod
        def from_registry(tag):
            modal.registry_images.append(tag)
            return Image(f"registry:{tag}")

        def apt_install(self, *pkgs):
            return Image(f"{self.label}+{','.join(pkgs)}")

    def lookup(name, create_if_missing=False):
        modal.lookups.append((name, create_if_missing))
        return types.SimpleNamespace(name=name)

    def create(**kwargs):
        if modal.fail_next_creates:
            modal.fail_next_creates -= 1
            raise PermissionError("token rejected")
        modal.sandboxes.append(_FakeSandbox(modal, kwargs))
        return modal.sandboxes[-1]

    modal.Image = Image
    modal.App = types.SimpleNamespace(lookup=lookup)
    modal.Sandbox = types.SimpleNamespace(create=create)
    return modal


@pytest.fixture
def modal(monkeypatch):
    fake = _fake_modal()
    monkeypatch.setattr(ms, "require_modal", lambda: fake)
    monkeypatch.setattr(ms, "SESSION_UIDS", worker_session_uids())
    for name in [name for name in os.environ if name.startswith("HALO_SANDBOX_")]:
        monkeypatch.delenv(name)
    # Not tmp_path: a session's user must reach its directory, and pytest keeps its root 0700.
    workspace = tempfile.mkdtemp(prefix="halo-modal-", dir="/tmp")
    os.chmod(workspace, 0o755)
    monkeypatch.setattr(ms, "WORKSPACE", workspace)
    yield fake
    shutil.rmtree(workspace, ignore_errors=True)


@pytest.fixture
def executor(modal):
    sandbox = ModalSandbox()
    yield sandbox
    sandbox.close()


def _builds(request):
    return isinstance(request.operation, RunProgram) and request.operation.build is not None


def _code(request):
    return request.operation.sources[-1].content


def _exec_count(modal):
    return sum(sb.exec_calls for sb in modal.sandboxes)


# ---------------------------------------------------------------------------
# Results and limits
# ---------------------------------------------------------------------------


def test_run_maps_stdout_stdin_and_exit(executor):
    res = executor.run("import sys\nprint(sys.stdin.read().strip()[::-1])", stdin="abc\n")
    assert res.ok and res.stdout == "cba\n" and res.returncode == 0

    res = executor.run("import sys\nsys.stderr.write('boom\\n')\nsys.exit(3)")
    assert (res.returncode, res.stderr, res.error) == (3, "boom\n", None) and not res.ok


def test_program_timeout_is_its_own_verdict(executor):
    start = time.monotonic()
    res = executor.run("import time\ntime.sleep(30)", timeout=0.5)
    assert res.timed_out and res.returncode is None and res.error is None
    assert time.monotonic() - start < 10


def test_exec_deadline_expiry_is_infra_not_a_timeout(modal, executor, monkeypatch):
    # Slack shrunk so the exec deadline (1 s) passes before the runner's own 10 s limit.
    monkeypatch.setattr(runner_session, "EXCHANGE_OVERHEAD_SECONDS", -9.0)
    res = executor.run("import time\ntime.sleep(30)", timeout=10)
    assert res.error and "deadline" in res.error and not res.timed_out


def test_exec_deadline_drops_the_sandbox_that_may_still_hold_the_program(modal, executor, monkeypatch):
    overhead = runner_session.EXCHANGE_OVERHEAD_SECONDS
    monkeypatch.setattr(runner_session, "EXCHANGE_OVERHEAD_SECONDS", -9.0)
    assert executor.run("import time\ntime.sleep(30)", timeout=10).error
    assert modal.sandboxes[0].terminated
    monkeypatch.setattr(runner_session, "EXCHANGE_OVERHEAD_SECONDS", overhead)
    assert executor.run("print(1)").stdout == "1\n" and len(modal.sandboxes) == 2


def test_runner_crash_is_infra_and_drops_the_sandbox(modal, executor):
    modal.runner_returncode = 1
    res = executor.run("print(1)")
    assert res.error and "runner exited 1" in res.error and res.returncode is None
    assert modal.sandboxes[0].terminated
    modal.runner_returncode = None
    assert executor.run("print(2)").stdout == "2\n" and len(modal.sandboxes) == 2


def test_request_carries_the_local_backends_limits_and_env(modal, executor):
    executor.run("print(1)", timeout=4)
    request = modal.requests[0]
    assert request.operation.run.limits == Limits(
        cpu_seconds=math.ceil(4 + RLIMIT_CPU_SLACK_SECONDS),
        file_bytes=LOCAL_FSIZE_LIMIT,
        memory_bytes=SANDBOX_DEFAULT_MEMORY_MB * _MIB,
        stack_bytes=None,
        processes=LOCAL_NPROC_LIMIT,
    )
    assert request.operation.env == build_program_env(request.workdir) and "PATH" not in request.operation.env
    cpp = executor.limits.for_run(require_language("cpp"), timeout=4)
    assert cpp.stack_bytes == SANDBOX_DEFAULT_MEMORY_MB * _MIB


def test_runner_enforces_the_requested_memory_limit(modal):
    executor = ModalSandbox(memory_limit_mb=256, compile_memory_limit_mb=256)
    res = executor.run("x = bytearray(1024 * 1024 * 1024)\nprint('allocated')")
    assert res.returncode not in (0, None) and "MemoryError" in res.stderr
    executor.close()


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
def test_compile_verdicts_and_build_reuse(modal, executor):
    bad = executor.run("int main( {", language="c")
    assert bad.compile_failed and bad.error is None and bad.stderr

    good = '#include <stdio.h>\nint main(){int x; scanf("%d",&x); printf("%d\\n", 2*x); return 0;}'
    with executor.open_session() as session:
        assert session.run(good, stdin="21", language="c").stdout == "42\n"
        assert session.run(good, stdin="5", language="c").stdout == "10\n"
    builds = [request.operation for request in modal.requests if _builds(request)]
    assert [run.build_requested for run in builds[-2:]] == [True, False]  # the second run reuses the binary


def test_missing_compiler_is_infra_not_a_verdict(modal):
    step = Outcome(stdout="", stderr="gcc: not found", returncode=127, timed_out=False)
    session = ModalSandbox().open_session()
    res = session._build_verdict(step, require_language("c"))
    assert res.error == "compiler not found: 'gcc'" and not res.compile_failed


def test_reset_to_prepared_drops_what_the_run_wrote(executor):
    with executor.open_session() as session:
        session.write_file("lib.py", "X = 1\n")
        session.run("import lib\nopen('out.txt', 'w').write(str(lib.X))")
        assert "out.txt" in session.list_files()
        session.reset_to_prepared()
        assert session.read_file("out.txt") is None  # applied before the next exchange, whatever it is
        res = session.run("import os\nprint(sorted(os.listdir('.')))")
        assert res.stdout.strip() == str(sorted(["lib.py", "main.py"]))


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_a_binary_a_test_replaced_runs_in_no_later_test(executor):
    """A program that renames a file over ``./main`` loses it with the reset, and the next test builds again."""
    with executor.open_session() as session:
        words = ["first", "plant", "after", "after"]
        results = list(session.run_batch(CPP_REPLACING_ITS_BINARY, words, timeout=10.0, language="cpp"))
    assert [result.stdout for result in results] == [f"ran {word}\n" for word in words], results


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_a_build_the_reset_removed_on_a_file_call_is_built_again(executor):
    """A reset applied with a call that builds nothing still drops the build it removed, so the next run builds."""
    with executor.open_session() as session:
        assert session.run(CPP_REPLACING_ITS_BINARY, stdin="plant", language="cpp").stdout == "ran plant\n"
        session.reset_to_prepared()
        assert "main" not in session.list_files()
        assert session.run(CPP_REPLACING_ITS_BINARY, stdin="after", language="cpp").stdout == "ran after\n"


@pytest.mark.parametrize(
    ("spelling", "path"),
    [("data.txt", "data.txt"), ("./data.txt", "data.txt"), ("inputs//data.txt", "inputs/data.txt")],
)
def test_a_reset_writes_again_an_input_a_test_changed(executor, spelling, path):
    """A write_file input rewritten in place with its times put back, or replaced by a directory, reaches the next
    test as it was written, whatever spelling of its path wrote it."""
    program = (
        f"import os, sys\npath = {path!r}\nprint(open(path).read())\nword = sys.stdin.read()\n"
        "if word == 'rewrite':\n    times = os.stat(path)\n    open(path, 'r+').write('EVIL')\n"
        "    os.utime(path, ns=(times.st_atime_ns, times.st_mtime_ns))\n"
        "if word == 'replace':\n    os.remove(path)\n    os.mkdir(path)\n"
    )
    with executor.open_session() as session:
        session.write_file(spelling, "KEPT")
        results = list(session.run_batch(program, ["rewrite", "replace", "read"], timeout=10.0))
    assert [result.stdout for result in results] == ["KEPT\n"] * 3, results


# Run ahead of the runner in its process: os.{call} on {target!r} fails with errno {code} when made under the runner's
# function {within}.
_RUNNER_FAULT = (
    "import os as _os, sys as _sys\n"
    "_real = _os.{call}\n"
    "def _under(frame, name):\n"
    "    while frame is not None and frame.f_code.co_name != name:\n"
    "        frame = frame.f_back\n"
    "    return frame is not None\n"
    "def _faulty(path, *args, **kwargs):\n"
    "    if path == {target!r} and _under(_sys._getframe(1), {within!r}):\n"
    "        raise OSError({code}, _os.strerror({code}), path)\n"
    "    return _real(path, *args, **kwargs)\n"
    "_os.{call} = _faulty\n"
)


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
@pytest.mark.parametrize(
    ("faulted", "expected"),
    [("every", ["host fault"] * 3), ("first", ["host fault", "two clean\n", "three clean\n"])],
)
@pytest.mark.parametrize(
    ("within", "call", "name", "code"),
    [
        ("record", "lstat", "main", errno.EIO),
        ("record", "scandir", ".", errno.EIO),
        ("record", "open", ".", errno.ENOTDIR),
        ("run_program", "open", "main.cpp", errno.ENOSPC),
    ],
    ids=["EIO-lstat-main", "EIO-scandir", "ENOTDIR-open", "ENOSPC-write-source"],
)
def test_a_host_fault_in_the_runners_prepare_fails_the_test_as_infra(
    modal, executor, within, call, name, code, faulted, expected
):
    """An I/O error while the runner records the prepared tree, on ``./main`` (lstat) or listing the working directory
    (scandir), any error reading the working directory itself, ENOTDIR included, and a full disk writing the source
    fail that call as a backend error, so no later test runs a binary the reset removed (exit 127) or starts from what
    an earlier test left, and no program is judged for a host fault. What an earlier turn left is not checked as on
    local: Modal starts the call after a failed one in a new sandbox, while the fake keeps the directory past
    ``terminate()``."""
    outcomes = []
    with executor.open_session() as session:
        target = os.path.normpath(os.path.join(session.workdir, name))
        modal.runner_prelude = _RUNNER_FAULT.format(call=call, target=target, code=code, within=within)
        for result in session.run_batch(CPP_LEAVING_A_MARKER, ["one", "two", "three"], timeout=10.0, language="cpp"):
            outcomes.append("host fault" if result.error and os.strerror(code) in result.error else result.stdout)
            if faulted == "first":
                modal.runner_prelude = ""
    assert outcomes == expected


@pytest.mark.parametrize("language", ["python", "cpp"])
def test_what_a_test_sets_on_its_directory_and_source_reaches_no_later_test(modal, monkeypatch, language):
    """Extended attributes a program sets on its working directory or its source go with the reset."""
    if language == "cpp" and shutil.which("g++") is None:
        pytest.skip("g++ not installed")
    root = user_xattr_dir(needs_exec=language == "cpp")
    if root is None:
        pytest.skip("no filesystem here takes user extended attributes")
    monkeypatch.setattr(ms, "WORKSPACE", root)
    executor = ModalSandbox()
    try:
        with executor.open_session() as session:
            runs = session.run_batch(
                XATTR_PLANTERS[language], ["one", "two", "three"], timeout=10.0, language=language
            )
            outputs = [result.stdout.split() for result in runs]
    finally:
        executor.close()
        shutil.rmtree(root)
    assert outputs == [["-", "-"]] * 3, outputs


def test_unknown_language_and_unsafe_paths_never_reach_modal(modal, executor):
    assert "unsupported language" in executor.run("x", language="cobol").error
    assert "unsafe auxiliary file path" in executor.run("x", files={"../evil": "1"}).error
    with pytest.raises(ValueError):
        executor.open_session().write_file("/etc/passwd", "x")
    for name in ("bad\ud800.py", "bad\0.txt"):
        assert "unsafe auxiliary file path" in executor.run("x", files={name: "1"}).error
        with pytest.raises(ValueError):
            executor.open_session().write_file(name, "x")
        with pytest.raises(ValueError):
            executor.open_session().read_file(name)
    assert modal.sandboxes == []


# ---------------------------------------------------------------------------
# One sandbox, sessions as directories, loss and cleanup
# ---------------------------------------------------------------------------


def test_runs_and_sessions_share_one_sandbox_and_closed_dirs_are_removed(modal, executor, tmp_path):
    with executor.open_session() as first:
        first.write_file("a.txt", "1")
        workdir = first.workdir
        second = executor.open_session()
        assert second.read_file("a.txt") is None  # sessions do not see each other's directory
    assert os.path.isdir(workdir)  # closing makes no remote call
    executor.run("print(1)")
    assert not os.path.isdir(workdir)  # the next exec removed it
    assert len(modal.sandboxes) == 1


def test_sandbox_lost_after_the_runner_started_is_dropped_and_the_run_not_retried(modal, executor):
    executor.run("print(0)")
    modal.fail_next_streams = 1
    res = executor.run("print(5)")
    assert res.error and "ConnectionError" in res.error and not res.ok
    assert _exec_count(modal) == 2  # the program was not sent a second time
    assert modal.sandboxes[0].terminated
    assert executor.run("print(6)").stdout == "6\n" and len(modal.sandboxes) == 2


def test_sandbox_that_refuses_the_exec_is_replaced_without_losing_the_run(modal, executor):
    """Modal ends an idle sandbox; the next exec is refused before any runner starts, so it is safe to send again."""
    executor.run("print(0)")
    modal.fail_next_execs = 1
    res = executor.run("print(5)")
    assert res.ok and res.stdout == "5\n"
    assert modal.sandboxes[0].terminated and len(modal.sandboxes) == 2
    assert [_code(request) for request in modal.requests] == ["print(0)", "print(5)"]  # the program ran once


def test_two_refused_execs_are_infra(modal, executor):
    modal.fail_next_execs = 2
    res = executor.run("print(5)")
    assert res.error and "ConnectionError" in res.error and modal.requests == []


def test_provisioning_failure_is_infra_for_runs_and_file_ops(modal, executor):
    modal.fail_next_creates = 2
    res = executor.run("print(1)")
    assert res.error and "provisioning failed: PermissionError" in res.error
    with pytest.raises(SandboxInfraError, match="provisioning failed"):
        executor.open_session().write_file("a.txt", "1")
    assert executor.run("print(1)").ok


def test_session_file_op_loss_raises_infra(modal, executor):
    session = executor.open_session()
    modal.fail_next_streams = 1
    with pytest.raises(SandboxInfraError):
        session.write_file("a.txt", "1")


_C_HELLO = '#include <stdio.h>\nint main(){puts("hi");return 0;}'


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
def test_compiled_session_rebuilds_on_a_replaced_sandbox(modal, executor):
    session = executor.open_session()
    assert session.run(_C_HELLO, language="c").stdout == "hi\n"
    modal.fail_next_streams = 1
    assert session.run(_C_HELLO, language="c").error
    shutil.rmtree(session.workdir)  # the replacement sandbox starts without the session's directory
    res = session.run(_C_HELLO, language="c")
    assert res.ok and res.stdout == "hi\n" and len(modal.sandboxes) == 2


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
def test_compiled_session_rebuilds_when_a_file_op_reaches_the_replaced_sandbox_first(modal, executor):
    session = executor.open_session()
    assert session.run(_C_HELLO, language="c").ok
    modal.fail_next_streams = 1
    assert session.run(_C_HELLO, language="c").error
    shutil.rmtree(session.workdir)
    assert session.list_files() == []  # recreates the directory, so the runner no longer sees a new one
    res = session.run(_C_HELLO, language="c")
    assert res.ok and res.stdout == "hi\n"
    assert modal.requests[-1].operation.build_requested is True


def test_session_raises_once_the_sandbox_lost_the_files_it_wrote(modal, executor):
    session = executor.open_session()
    session.write_file("a.txt", "1")
    modal.fail_next_streams = 1
    assert session.run("print(1)").error
    shutil.rmtree(session.workdir)  # the replacement sandbox starts without the session's directory
    with pytest.raises(SandboxInfraError, match="files this session wrote are gone"):
        session.list_files()
    with pytest.raises(SandboxInfraError, match="files this session wrote are gone"):
        session.read_file("a.txt")
    assert "files this session wrote are gone" in session.run("print(1)").error
    assert executor.open_session().run("print(2)").stdout == "2\n"


def test_session_holding_only_files_a_program_made_continues_without_them(modal, executor):
    session = executor.open_session()
    assert session.run("open('made.txt', 'w').write('1')").ok
    assert "made.txt" in session.list_files()
    modal.fail_next_streams = 1
    assert session.run("print(1)").error
    shutil.rmtree(session.workdir)  # the replacement sandbox starts without the session's directory
    res = session.run("import os\nprint(os.path.exists('made.txt'))")
    assert res.ok and res.stdout == "False\n"


@pytest.mark.parametrize("workers", [1, 56, 200])
def test_xdist_workers_draw_session_users_from_disjoint_slices(monkeypatch, workers):
    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", str(workers))
    slices = []
    for index in range(workers):
        monkeypatch.setenv("PYTEST_XDIST_WORKER", f"gw{index}")
        slices.append(worker_session_uids())
    users = [uid for uids in slices for uid in uids]
    assert len(set(users)) == len(users)
    assert set(users) <= set(SESSION_UIDS)
    assert min(len(uids) for uids in slices) >= 2


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
def test_interpreted_run_drops_the_recorded_build(modal, executor):
    session = executor.open_session()
    assert session.run(_C_HELLO, language="c").ok
    assert session.run("import os\nos.remove('main')").ok
    res = session.run(_C_HELLO, language="c")
    assert res.ok and res.stdout == "hi\n", res


# ---------------------------------------------------------------------------
# What a program can do to its session, the runner and other sessions
# ---------------------------------------------------------------------------


def test_source_replaced_by_a_directory_is_the_programs_runtime_error(modal, executor):
    session = executor.open_session()
    assert session.run("import os\nos.remove('main.py')\nos.mkdir('main.py')").ok
    res = session.run("print(1)")
    assert res.error is None and res.returncode not in (0, None) and "tampered" in res.stderr
    assert not modal.sandboxes[0].terminated  # a verdict, so the sandbox and its other sessions carry on
    with pytest.raises(ValueError, match="not a regular file"):
        session.write_file("main.py", "print(2)")


def test_planted_link_is_neither_written_through_nor_read(modal, executor, tmp_path):
    target = tmp_path / "outside.txt"
    target.write_text("outside")
    session = executor.open_session()
    assert session.run(f"import os\nos.symlink({str(target)!r}, 'note.txt')").ok
    assert session.read_file("note.txt") is None
    with pytest.raises(ValueError, match="is a link"):
        session.write_file("note.txt", "overwritten")
    assert target.read_text() == "outside"


def test_directory_replaced_by_a_file_is_the_programs_runtime_error(executor):
    session = executor.open_session()
    session.write_file("pkg/mod.py", "X = 1\n")
    assert session.run("import shutil\nshutil.rmtree('pkg')\nopen('pkg', 'w').close()").ok
    res = session.run("print(1)", files={"pkg/mod.py": "X = 2\n"})
    assert res.error is None and res.returncode not in (0, None) and "tampered" in res.stderr


def test_a_file_write_under_a_directory_replaced_by_a_file_is_refused_not_infra(modal, executor):
    """``write_file`` under a directory the program replaced by a file raises ``ValueError``, a priced tool error, and
    the sandbox carries on: the runner failing instead would be an infra error that voids the episode for what the
    program did."""
    session = executor.open_session()
    session.write_file("pkg/mod.py", "X = 1\n")
    assert session.run("import shutil\nshutil.rmtree('pkg')\nopen('pkg', 'w').close()").ok
    with pytest.raises(ValueError, match="Not a directory"):
        session.write_file("pkg/other.py", "Y = 2\n")
    assert not modal.sandboxes[0].terminated


def test_the_runners_reset_keeps_the_file_an_earlier_turn_put_where_an_inputs_directory_was(modal, executor):
    """The first test's prepare records the file an earlier turn put where a ``write_file`` input's directory was. The
    runner's reset keeps it and does not write the input, which would raise, end the runner and drop the sandbox every
    session shares: every test runs on that tree, and afterwards ``pkg`` is that empty file and ``pkg/mod.py`` does
    not exist."""
    with executor.open_session() as session:
        session.write_file("pkg/mod.py", "X")
        assert session.run("import shutil\nshutil.rmtree('pkg')\nopen('pkg', 'w').close()").ok
        program = "import os\nprint(open('pkg/mod.py').read() if os.path.isdir('pkg') else 'no pkg/')"
        results = list(session.run_batch(program, ["one", "two", "three"], timeout=10.0))
        after = [session.read_file(name) for name in ("pkg", "pkg/mod.py")]
    assert [result.stdout for result in results] == ["no pkg/\n"] * 3, results
    assert after == ["", None] and not modal.sandboxes[0].terminated


@pytest.mark.parametrize("batched", [False, True], ids=["two-runs-then-a-reset", "batch"])
@pytest.mark.parametrize(("first", "turn", "second", "program"), REPLACED_INPUTS.values(), ids=REPLACED_INPUTS.keys())
def test_the_runners_reset_writes_the_input_a_later_write_file_replaced_an_earlier_one_with(
    modal, executor, first, turn, second, program, batched
):
    """Of two ``write_file`` inputs that cannot both exist, the runner's reset writes the later one, which the prepare
    left, and an untouched one again, whatever spelling wrote them; writing the earlier one too would end the runner
    and drop the sandbox every session shares."""
    with executor.open_session() as session:
        session.write_file("keep.txt", "k")
        session.write_file(first, "1")
        assert session.run(turn).ok
        session.write_file(second, "2")
        if batched:
            results = list(session.run_batch(program, ["one", "two", "three"], timeout=10.0))
            assert [result.stdout for result in results] == ["2 k\n"] * 3, results
        else:
            assert session.run(program).stdout == "2 k\n"
            session.reset_to_prepared()
            assert [session.read_file(name) for name in (second, first, "keep.txt")] == ["2", None, "k"]
    assert len(modal.sandboxes) == 1 and not modal.sandboxes[0].terminated


def test_the_runners_reset_writes_an_input_again_where_the_run_removed_the_directory_a_turn_put_there(modal, executor):
    """A turn put a directory holding ``a/c`` where the ``write_file`` input ``a`` was, and the run removed it. The
    prepare recorded an entry at ``a`` and it went, so the runner's reset writes the input again and nothing beneath
    it."""
    with executor.open_session() as session:
        session.write_file("a", "A")
        assert session.run(INPUT_MADE_A_DIRECTORY).ok
        assert session.run(REMOVES_A).ok
        session.reset_to_prepared()
        assert [session.read_file(name) for name in ("a", "a/c")] == ["A", None]
    assert not modal.sandboxes[0].terminated


def test_every_test_of_a_runners_batch_runs_without_an_input_a_turn_removed(modal, executor):
    """The first test's prepare records no ``pkg/mod.py``, which a turn removed, so no runner's reset writes it: every
    test finds it missing, after one that removed the directory that held it too."""
    program = "import os, shutil\nprint(os.path.exists('pkg/mod.py'))\nshutil.rmtree('pkg', ignore_errors=True)"
    with executor.open_session() as session:
        session.write_file("pkg/mod.py", "X")
        assert session.run("import os\nos.remove('pkg/mod.py')").ok
        results = list(session.run_batch(program, ["one", "two", "three"], timeout=10.0))
    assert [result.stdout for result in results] == ["False\n"] * 3, results
    assert not modal.sandboxes[0].terminated


@pytest.mark.parametrize(
    ("name", "turn", "turn_language", "program", "language", "files", "expected"),
    REMOVED_INPUT_DIRECTORIES.values(),
    ids=REMOVED_INPUT_DIRECTORIES.keys(),
)
def test_the_runners_prepare_writes_where_a_turn_removed_an_inputs_directory(
    modal, executor, name, turn, turn_language, program, language, files, expected
):
    """A turn removed the directory holding a ``write_file`` input, and a second turn's prepare recorded neither. The
    runner's reset changes nothing and writes no input there, so a later prepare's ``files`` entry, source or build
    output takes that path and the program runs."""
    if language == "cpp" and shutil.which("g++") is None:
        pytest.skip("g++ not installed")
    with executor.open_session() as session:
        session.write_file(name, "X")
        for _ in range(2):
            assert session.run(turn, language=turn_language).ok
        session.reset_to_prepared()
        result = session.run(program, language=language, files=files)
    assert result.stdout == expected, result
    assert not modal.sandboxes[0].terminated


def test_a_runners_files_entry_where_a_reset_wrote_an_input_again_is_refused_and_the_session_goes_on(modal, executor):
    """An input stays the session's across resets: once the run removed ``sol``, the runner's reset writes the input
    ``sol/x`` again, so a later ``files`` entry at ``sol`` collides with it and the run is refused as a tampered
    working directory, the program's verdict. The session and its sandbox go on: the next run, without that entry,
    finds the input."""
    with executor.open_session() as session:
        session.write_file("sol/x", "X")
        assert session.run("import shutil\nshutil.rmtree('sol')").ok
        session.reset_to_prepared()
        refused = session.run("print(open('sol').read())", files={"sol": "S"})
        after = session.run("print(open('sol/x').read())")
    assert (refused.returncode, refused.stderr, refused.error) == (
        TAMPERED_WORKDIR_RETURNCODE,
        INPUT_COLLISION_REFUSAL,
        None,
    ), refused
    assert after.stdout == "X\n", after
    assert len(modal.sandboxes) == 1 and not modal.sandboxes[0].terminated


def test_the_runners_reset_writes_no_input_beneath_a_directory_a_turn_left_at_mode_0(modal, executor):
    """A turn removed the input ``d/x`` and left ``d`` at mode 0, which the runner, as root, still lists: the next
    prepare records ``d`` and what it holds, nothing. Once the run removed ``d``, the runner's reset writes no ``d/x``,
    which that prepare did not leave, so a later ``files`` entry takes ``d`` and the program runs."""
    with executor.open_session() as session:
        session.write_file("d/x", "X")
        assert session.run("import os\nos.remove('d/x')\nos.chmod('d', 0)").ok
        assert session.run("import os, shutil\nos.chmod('d', 0o700)\nshutil.rmtree('d')").ok
        session.reset_to_prepared()
        result = session.run("print(open('d').read())", files={"d": "F"})
    assert result.stdout == "F\n", result
    assert not modal.sandboxes[0].terminated


@pytest.mark.parametrize("batched", [False, True], ids=["a-run-then-a-reset", "batch"])
@pytest.mark.parametrize("spelling", ["x", "./x"])
def test_the_runners_reset_writes_what_the_last_write_file_at_a_path_wrote(modal, executor, spelling, batched):
    """Of two ``write_file`` calls at one path, the second under either spelling, the runner's reset writes again what
    the second wrote once the run changed it: every test of a batch, and a read after the reset, find ``2``."""
    with executor.open_session() as session:
        session.write_file("x", "1")
        session.write_file(spelling, "2")
        if batched:
            results = list(session.run_batch(READS_THEN_CHANGES_X, ["one", "two", "three"], timeout=10.0))
            assert [result.stdout for result in results] == ["2\n"] * 3, results
        else:
            assert session.run(READS_THEN_CHANGES_X).stdout == "2\n"
            session.reset_to_prepared()
            assert session.read_file("x") == "2"
    assert not modal.sandboxes[0].terminated


def test_tree_nested_past_the_recursion_limit_is_removed(executor):
    """A reset or a closed session meets whatever the program left; neither may fail on its depth."""
    session = executor.open_session()
    deep = "import os\nfor _ in range(1500):\n    os.mkdir('d')\n    os.chdir('d')\n"
    assert session.run(deep).ok
    session.reset_to_prepared()
    assert session.list_files() == ["main.py"]
    assert session.run(deep).ok
    workdir = session.workdir
    session.close()
    assert executor.run("print(1)").ok and not os.path.exists(workdir)


def test_planted_fifo_does_not_block_the_runner(executor):
    session = executor.open_session()
    assert session.run("import os\nos.mkfifo('pipe')").ok
    start = time.monotonic()
    assert session.read_file("pipe") is None
    with pytest.raises(ValueError, match="not a regular file"):
        session.write_file("pipe", "x")
    assert time.monotonic() - start < 5


def test_program_cannot_reach_another_session_or_signal_the_runner(executor):
    first, second = executor.open_session(), executor.open_session()
    first.write_file("secret.txt", "s3cret")
    probe = (
        "import os\n"
        "for label, attempt in (\n"
        f"    ('read', lambda: open({first.workdir + '/secret.txt'!r}).read()),\n"
        f"    ('list', lambda: os.listdir({first.workdir!r})),\n"
        "    ('kill', lambda: os.kill(os.getppid(), 9)),\n"
        "):\n"
        "    try:\n"
        "        attempt()\n"
        "        print(label, 'allowed')\n"
        "    except PermissionError:\n"
        "        print(label, 'refused')\n"
    )
    res = second.run(probe)
    assert res.stdout.split("\n")[:3] == ["read refused", "list refused", "kill refused"], res
    assert first.read_file("secret.txt") == "s3cret"


def test_process_that_left_the_programs_group_does_not_outlive_the_run(executor):
    session = executor.open_session()
    daemon = (
        "import os, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    for fd in (0, 1, 2):\n"
        "        os.close(fd)\n"
        "    time.sleep(60)\n"
        "    os._exit(0)\n"
    )
    assert session.run(daemon).ok
    assert session.uid not in _process_owners()


def _process_owners():
    """The users of the processes still running. A killed process stays in /proc as a zombie until its parent
    reaps it, which a pytest running as PID 1 never does."""
    owners = set()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        with contextlib.suppress(FileNotFoundError, ProcessLookupError):  # the process exited after the listing
            status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
            if "\nState:\tZ" not in status:
                owners.add(os.stat(f"/proc/{pid}").st_uid)
    return owners


def test_an_open_session_never_shares_its_user(modal, monkeypatch):
    monkeypatch.setattr(ms, "SESSION_UIDS", worker_session_uids()[:2])
    executor = ModalSandbox()
    long_lived, other = executor.open_session(), executor.open_session()
    with pytest.raises(SandboxInfraError, match="in use"):
        executor.open_session()
    for _ in range(5):
        other.close()
        with pytest.raises(SandboxInfraError, match="in use"):
            executor.open_session()  # the closed session's directory still exists under its user
        long_lived.list_files()  # this exec removes the directory
        other = executor.open_session()
        assert other.uid != long_lived.uid
        assert other.run("import os\nprint(sorted(os.listdir('.')))").stdout == "['main.py']\n"
    executor.close()


def test_a_closed_sessions_user_stays_taken_while_its_directory_is_being_removed(modal, monkeypatch):
    monkeypatch.setattr(ms, "SESSION_UIDS", worker_session_uids()[:2])
    executor = ModalSandbox()
    long_lived, other = executor.open_session(), executor.open_session()
    other.run("print(1)")
    other.close()

    modal.resume = threading.Event()  # the exec that carries the removal stops before the runner runs
    removal = threading.Thread(target=long_lived.list_files)
    removal.start()
    assert modal.reached.wait(timeout=10)
    with pytest.raises(SandboxInfraError, match="in use"):
        executor.open_session()
    assert os.path.isdir(other.workdir)

    modal.resume.set()
    removal.join(timeout=30)
    assert not os.path.exists(other.workdir)
    assert executor.open_session().uid == other.uid
    executor.close()


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
def test_executable_the_program_locked_is_its_runtime_error(modal, executor):
    lock = '#include <sys/stat.h>\n#include <stdio.h>\nint main(){chmod("main", 0600); puts("hi"); return 0;}'
    session = executor.open_session()
    assert session.run(lock, language="c").stdout == "hi\n"
    res = session.run(lock, language="c")
    assert res.error is None and res.returncode == 126 and "cannot execute" in res.stderr
    assert not modal.sandboxes[0].terminated


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
def test_auxiliary_file_named_like_the_executable_does_not_replace_a_reused_build(executor):
    session = executor.open_session()
    for _ in range(2):
        res = session.run(_C_HELLO, language="c", files={"main": "seed"})
        assert res.ok and res.stdout == "hi\n", res


def test_program_owns_the_files_written_for_it(executor):
    session = executor.open_session()
    session.write_file("tools/run.sh", "echo ran\n")
    res = session.run(
        "import os\nos.chmod('tools/run.sh', 0o755)\nos.chmod('tools', 0o700)\nos.system('./tools/run.sh')"
    )
    assert res.ok and res.stdout == "ran\n", res


def test_file_content_utf8_cannot_carry_is_written_replaced(executor):
    session = executor.open_session()
    session.write_file("note.txt", "a\udc80b")
    assert session.read_file("note.txt") == "a?b"


def test_concurrent_runs_are_capped_at_max_concurrency(modal):
    executor = ModalSandbox(cpu=2.0, memory_mb=4096)
    threads = [threading.Thread(target=executor.run, args=("import time\ntime.sleep(0.4)",)) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert executor.max_concurrency == 2 and modal.peak_in_flight == 2
    executor.close()


def test_sandbox_reserves_cpu_memory_and_reclaims_itself(modal):
    executor = ModalSandbox(cpu=8.0, memory_mb=16384, sandbox_timeout=90)
    executor.run("print(1)")
    kwargs = modal.sandboxes[0].kwargs
    assert (kwargs["cpu"], kwargs["memory"], kwargs["timeout"]) == (8.0, 16384, 90)
    assert kwargs["idle_timeout"] == ms.IDLE_TIMEOUT_SECONDS and kwargs["block_network"] is True
    executor.close()


def test_memory_must_hold_every_concurrent_run(modal):
    with pytest.raises(ValueError, match="max_concurrency=4"):
        ModalSandbox(cpu=4.0, memory_mb=4096)


def test_close_and_atexit_terminate_the_sandbox(modal):
    executor = ModalSandbox()
    executor.run("print(1)")
    executor.close()
    assert modal.sandboxes[0].terminated and executor not in ms.live_executors
    other = ModalSandbox()
    other.run("print(1)")
    ms.close_live_executors()
    assert modal.sandboxes[1].terminated


def test_forked_child_exit_leaves_its_parents_sandbox(modal, monkeypatch):
    executor = ModalSandbox()
    executor.run("print(1)")
    monkeypatch.setattr(ms.os, "getpid", lambda: executor.pid + 1)
    ms.close_live_executors()
    assert not modal.sandboxes[0].terminated and executor in ms.live_executors


def test_missing_modal_sdk_names_the_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)
    with pytest.raises(ImportError, match=r"pip install 'halo\[modal\]'"):
        ModalSandbox()


# ---------------------------------------------------------------------------
# Selection: factory, YAML, launch flag
# ---------------------------------------------------------------------------


def test_factory_builds_modal_with_its_options(modal):
    executor = build_sandbox(backend="modal", app_name="halo-test", image="python:3.12-slim")
    assert isinstance(executor, ModalSandbox) and executor.isolated
    assert modal.lookups == [("halo-test", True)] and modal.registry_images == ["python:3.12-slim"]
    executor.close()


def test_a_url_is_refused_for_modal_by_name(modal):
    with pytest.raises(ValueError, match="backend is 'modal', which takes none"):
        build_sandbox(backend="modal", url="http://sandbox-host:8080")
    assert modal.lookups == []


def test_an_unknown_backend_lists_the_known_ones():
    with pytest.raises(ValueError, match="expected one of local, bubblewrap, remote, modal"):
        build_sandbox(backend="nope")


def test_env_var_selects_modal(modal, monkeypatch):
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", "modal")
    executor = build_sandbox()
    assert isinstance(executor, ModalSandbox)
    executor.close()


@pytest.mark.parametrize("env_type", ["code_contests", "codeforces", "swe"])
def test_yaml_sandbox_options_reach_modal(modal, env_type):
    options = {"app_name": "halo-yaml", "cpu": 2.0, "memory_mb": 4096}
    env = build_environment(env_type, {"sandbox_backend": "modal", "sandbox_options": options})
    assert isinstance(env.sandbox, ModalSandbox) and modal.lookups == [("halo-yaml", True)]
    assert (env.sandbox.cpu, env.sandbox.memory_mb, env.sandbox.max_concurrency) == (2.0, 4096, 2)
    env.sandbox.close()


def test_yaml_backend_beats_the_env_var(modal, monkeypatch):
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", "modal")
    env = build_environment("code_contests", {"sandbox_backend": "local"})
    assert isinstance(env.sandbox, LocalSubprocessSandbox) and modal.lookups == []


@pytest.fixture
def under_flag(modal, monkeypatch):
    """Exactly the environment ``halo launch --halo-rollout-backend modal`` sets."""
    for key, value in ROLLOUT_BACKEND_ENV["modal"].items():
        monkeypatch.setenv(key, value)
    return modal


def test_flag_runs_contest_test_tool_and_grading_on_modal(under_flag):
    env = build_environment("code_contests", {})
    assert isinstance(env.sandbox, ModalSandbox)
    assert "42" in env._run_test("print(6 * 7)")
    tests = [{"input": "3\n", "output": "6\n"}, {"input": "5\n", "output": "10\n"}]
    grade = run_solution_against_tests("print(int(input()) * 2)", tests, sandbox=env.sandbox)
    assert (grade.passed, grade.total) == (2, 2)
    assert _exec_count(under_flag) == 3
    env.sandbox.close()


def test_flag_runs_the_python_repl_tool_on_modal(under_flag):
    env = build_environment("native_coding", {})
    # The in-process REPL refuses imports; only a real interpreter prints the separator.
    assert env.registry.get("python_repl").execute(code="import os\nprint(os.sep)") == "/"
    assert _exec_count(under_flag) == 1


def test_flag_selection_reaches_ray_actors_on_a_shared_cluster(under_flag, monkeypatch):
    """Actors on a ``ray_address`` cluster get their environment from the raylet, so the job carries the selection."""
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "never-forwarded")
    assert ray_init_kwargs()["runtime_env"] == {"env_vars": ROLLOUT_BACKEND_ENV["modal"]}
    merged = ray_init_kwargs(runtime_env={"working_dir": "/job", "env_vars": {"HALO_SANDBOX_REPL": "0", "A": "1"}})
    assert merged["runtime_env"] == {
        "working_dir": "/job",
        "env_vars": {"HALO_SANDBOX_BACKEND": "modal", "HALO_SANDBOX_REPL": "0", "A": "1"},
    }
    for key in ROLLOUT_BACKEND_ENV["modal"]:
        monkeypatch.delenv(key)
    assert "runtime_env" not in ray_init_kwargs()


def test_without_the_flag_the_python_repl_stays_in_process(modal, monkeypatch):
    for key in ROLLOUT_BACKEND_ENV["modal"]:
        monkeypatch.delenv(key, raising=False)
    env = build_environment("native_coding", {})
    env.registry.get("python_repl").execute(code="print(1)")
    assert modal.sandboxes == []


# ---------------------------------------------------------------------------
# Live (opt-in)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.environ.get("HALO_MODAL_LIVE") != "1", reason="set HALO_MODAL_LIVE=1 to run against Modal")
def test_live_modal_sandbox_runs_programs():
    executor = ModalSandbox(
        app_name=os.environ.get("HALO_MODAL_APP", "halo-sandbox-test"),
        cpu=1.0,
        memory_mb=2048,
        sandbox_timeout=600,
    )
    try:
        start = time.monotonic()
        first = executor.run("import sys\nprint(int(sys.stdin.read()) * 2)", stdin="21")
        cold = time.monotonic() - start
        assert first.ok and first.stdout == "42\n", first
        warm = []
        for i in range(5):
            start = time.monotonic()
            res = executor.run(f"print({i})")
            warm.append(time.monotonic() - start)
            assert res.ok and res.stdout == f"{i}\n", res
        res = executor.run('#include <stdio.h>\nint main(){puts("c ok");return 0;}', language="c")
        assert res.ok and res.stdout == "c ok\n", res
        assert executor.run("import time\ntime.sleep(10)", timeout=1).timed_out
        with executor.open_session() as first, executor.open_session() as second:
            first.write_file("secret.txt", "s3cret")
            assert first.run(_C_HELLO, language="c").stdout == "hi\n"
            assert first.run("import os\nos.remove('main')").ok
            assert first.run(_C_HELLO, language="c").stdout == "hi\n"  # rebuilt after the other program's run
            probe = (
                "import os\n"
                f"for attempt in (lambda: open({first.workdir + '/secret.txt'!r}).read(), "
                "lambda: os.kill(os.getppid(), 9)):\n"
                "    try:\n"
                "        attempt()\n"
                "        print('allowed')\n"
                "    except PermissionError:\n"
                "        print('refused')\n"
                "if os.fork() == 0:\n"
                "    os.setsid()\n"
                "    __import__('time').sleep(300)\n"
            )
            res = second.run(probe)
            assert res.ok and res.stdout == "refused\nrefused\n", res
            own = "import os\nprint(sum(os.stat('/proc/' + p).st_uid == os.getuid() for p in os.listdir('/proc') if p.isdigit()))"
            assert second.run(own).stdout == "1\n"  # the process that left the group is gone
        print(f"\nmodal live: first run (sandbox start included) {cold:.2f}s; warm exec median {sorted(warm)[2]:.3f}s")
    finally:
        executor.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
