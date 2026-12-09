"""DaytonaSandbox against a local fake of the Daytona API (sandbox create, poll, delete) and a sandbox's toolbox (file
upload, process execute). Each fake sandbox runs the real in-sandbox runner under its own root directory, so these
tests check the wire contract, per-session isolation and the compile/run/reset behavior offline, without Daytona
credentials. The runner sets the session's user, so the tests that use the fake need root."""

import contextlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from halo.environments.registry import build_environment
from halo.environments.rollouts.ray_actors import ray_init_kwargs
from halo.environments.sandbox import daytona, runner_session
from halo.environments.sandbox.daytona import (
    REQUEST_PATH,
    RUNNER_PATH,
    SESSION_DIR,
    DaytonaSandbox,
    runner_command,
)
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.sandbox.inlined_source import PROGRAM_RUNNER_FILES, inlined_source
from halo.environments.sandbox.languages import require_language
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.sandbox.runner_messages import Request, RunProgram, decode
from halo.environments.tasks.coding.code_contests import CodeContestsEnvironment
from tests.common.code_contests import CPP_REPLACING_ITS_BINARY
from tests.common.ports import free_port
from tests.common.session_users import worker_session_uids

API_KEY = "dtn-secret-key-0123456789"


def _multipart_file(content_type: str, body: bytes) -> bytes:
    message = BytesParser(policy=policy.default).parsebytes(f"Content-Type: {content_type}\r\n\r\n".encode() + body)
    (part,) = [part for part in message.iter_parts() if part.get_param("name", header="content-disposition") == "file"]
    return part.get_payload(decode=True)


class FakeDaytona:
    """The API under /api; sandbox ``sbx-N``'s toolbox under /toolbox/sbx-N, its ``/tmp`` and session directory mapped
    into a private host directory. ``faults`` maps a ``METHOD path`` prefix to statuses returned once each before the
    real handler runs; ``fail_after_create`` statuses each answer one create the fake carried out; ``bodies`` maps a
    path prefix to bodies that each replace one 2xx answer; ``polls_to_start`` is how many answers a new sandbox gives
    ``creating`` before ``started``, or ``failed_state`` when set; ``bin_dir`` goes first on the PATH of each executed
    command; ``runner_requests`` are the requests the backend handed the runner."""

    def __init__(self):
        self.requests: list[dict] = []
        self.faults: dict[str, list[int]] = {}
        self.bodies: dict[str, list[bytes]] = {}
        self.delay: dict[str, float] = {}
        self.roots: dict[str, str] = {}
        self.polls_left: dict[str, int] = {}
        self.deleted: list[str] = []
        self.named: dict[str, str] = {}
        self.polls_to_start = 0
        self.failed_state: str | None = None
        self.fail_after_create: list[int] = []
        self.toolbox_proxy_url: str | None = None
        self.bin_dir: str | None = None
        self.runner_requests: list[Request] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, status, payload=None):
                data = json.dumps(payload or {}).encode()
                for prefix, bodies in fake.bodies.items():
                    if status < 300 and self.path.startswith(prefix) and bodies:
                        data = bodies.pop(0)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if status == 429:
                    self.send_header("Retry-After", "0")
                self.end_headers()
                with contextlib.suppress(BrokenPipeError):
                    self.wfile.write(data)

            def _record(self, path):
                return {
                    "id": path,
                    "name": next(name for name, sid in fake.named.items() if sid == path),
                    "state": "creating" if fake.polls_left[path] > 0 else fake.failed_state or "started",
                    "errorReason": "injected" if fake.failed_state else None,
                    "toolboxProxyUrl": (
                        f"http://127.0.0.1:{fake.port}/toolbox"
                        if fake.toolbox_proxy_url is None
                        else fake.toolbox_proxy_url
                    ),
                }

            def _handle(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                url = urlsplit(self.path)
                ctype = self.headers.get("Content-Type") or ""
                body = json.loads(raw) if raw and ctype.startswith("application/json") else None
                fake.requests.append(
                    {"method": self.command, "path": url.path, "auth": self.headers.get("Authorization"), "body": body}
                )
                for prefix, statuses in fake.faults.items():
                    if f"{self.command} {url.path}".startswith(prefix) and statuses:
                        return self._reply(statuses.pop(0), {"message": "injected"})
                for prefix, seconds in list(fake.delay.items()):
                    if url.path.startswith(prefix):
                        time.sleep(seconds)
                if self.headers.get("Authorization") != f"Bearer {API_KEY}":
                    return self._reply(401, {"message": "bad key"})
                if url.path == "/api/sandbox" and self.command == "POST":
                    sid = f"sbx-{len(fake.roots) + 1}"
                    fake.named[body["name"]] = sid
                    # Under /tmp and traversable: the session's user must reach its directory.
                    fake.roots[sid] = tempfile.mkdtemp(prefix=f"fake-{sid}-", dir="/tmp")
                    os.chmod(fake.roots[sid], 0o755)
                    os.makedirs(fake.roots[sid] + "/tmp")
                    fake.polls_left[sid] = fake.polls_to_start
                    if fake.fail_after_create:
                        return self._reply(fake.fail_after_create.pop(0), {"message": "injected"})
                    return self._reply(200, self._record(sid))
                if url.path.startswith("/api/sandbox/"):
                    requested = url.path.rsplit("/", 1)[-1]
                    sid = fake.named.get(requested, requested)
                    if sid not in fake.roots or sid in fake.deleted:
                        return self._reply(404, {"message": f"Sandbox {requested} not found"})
                    if self.command == "DELETE":
                        fake.deleted.append(sid)
                        return self._reply(200)
                    fake.polls_left[sid] -= 1
                    return self._reply(200, self._record(sid))
                _, _, sid, rest = url.path.split("/", 3)
                root = fake.roots.get(sid)
                if root is None or sid in fake.deleted:
                    return self._reply(404, {"message": f"Sandbox {sid} not found"})

                def mapped(text: str) -> str:
                    return text.replace("/tmp/halo_", root + "/tmp/halo_").replace(SESSION_DIR, root + SESSION_DIR)

                if rest == "files/upload-v2":
                    (path,) = parse_qs(url.query)["path"]
                    content = _multipart_file(ctype, raw).decode()
                    if path == REQUEST_PATH:
                        fake.runner_requests.append(decode(content))
                    with open(mapped(path), "w") as fh:
                        fh.write(mapped(content))
                    return self._reply(200, {"path": path})
                if rest == "process/execute":
                    env = dict(os.environ)
                    if fake.bin_dir is not None:
                        env["PATH"] = f"{fake.bin_dir}:{env['PATH']}"
                    try:
                        proc = subprocess.run(
                            mapped(body["command"]), shell=True, cwd=body["cwd"], capture_output=True, text=True,
                            timeout=body["timeout"], env=env,
                        )  # fmt: skip
                    except subprocess.TimeoutExpired:
                        return self._reply(408, {"message": "command timed out"})
                    return self._reply(200, {"exitCode": proc.returncode, "result": proc.stdout})
                return self._reply(404, {"message": "no route"})

            do_GET = do_POST = do_DELETE = _handle

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.api_url = f"http://127.0.0.1:{self.port}/api"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def calls(self, path_prefix: str, method: str | None = None) -> list[dict]:
        return [
            r for r in self.requests if r["path"].startswith(path_prefix) and (method is None or r["method"] == method)
        ]

    def program_runs(self) -> list[RunProgram]:
        return [r.operation for r in self.runner_requests if isinstance(r.operation, RunProgram)]


@pytest.fixture
def fake(monkeypatch):
    if os.geteuid() != 0:
        pytest.skip("the runner sets the session's user, which takes root")
    monkeypatch.setenv("DAYTONA_API_KEY", API_KEY)
    for name in ("DAYTONA_API_URL", "DAYTONA_TARGET"):
        monkeypatch.delenv(name, raising=False)
    for name in [name for name in os.environ if name.startswith("HALO_SANDBOX_")]:
        monkeypatch.delenv(name)
    monkeypatch.setattr(daytona, "SESSION_UIDS", worker_session_uids())
    monkeypatch.setattr(daytona, "CREATE_POLL_SECONDS", 0.01)
    server = FakeDaytona()
    yield server
    server.server.shutdown()
    server.server.server_close()
    for root in server.roots.values():
        shutil.rmtree(root, ignore_errors=True)
    if server.bin_dir is not None:
        shutil.rmtree(server.bin_dir, ignore_errors=True)


def _sandbox(fake, **kwargs):
    return DaytonaSandbox(api_url=fake.api_url, backoff_factor=0, **kwargs)


def _bin_dir(fake, scripts: dict[str, str]) -> str:
    fake.bin_dir = tempfile.mkdtemp(prefix="fake-bin-")
    for name, text in scripts.items():
        path = os.path.join(fake.bin_dir, name)
        with open(path, "w") as fh:
            fh.write(f"#!/bin/sh\n{text}\n")
        os.chmod(path, 0o755)
    return fake.bin_dir


def test_request_shape_and_auth(fake):
    sandbox = _sandbox(fake, snapshot="halo-cpp", auto_stop_minutes=5)
    result = sandbox.run("print('hi')", timeout=7)

    assert result.ok and result.stdout == "hi\n"
    (create,) = fake.calls("/api/sandbox", "POST")
    assert create["body"]["name"].startswith("halo-")
    assert {key: value for key, value in create["body"].items() if key != "name"} == {
        "snapshot": "halo-cpp",
        "labels": {"app": "halo"},
        "networkBlockAll": True,
        "autoStopInterval": 5,
        "autoDeleteInterval": 0,
    }
    assert len(fake.calls("/toolbox/sbx-1/files/upload-v2", "POST")) == 2  # the runner, then the request
    with open(fake.roots["sbx-1"] + RUNNER_PATH) as fh:
        assert fh.read() == inlined_source(PROGRAM_RUNNER_FILES)
    (process,) = fake.calls("/toolbox/sbx-1/process/execute", "POST")
    assert process["body"] == {
        "command": runner_command("python3"),
        "cwd": "/",
        "timeout": math.ceil(runner_session.EXCHANGE_OVERHEAD_SECONDS + 7),
    }
    (program,) = fake.program_runs()
    assert fake.runner_requests[-1].workdir == SESSION_DIR
    assert program.run.timeout == 7 and program.run.limits == sandbox.limits.for_run(require_language("python"), 7)
    assert all(r["auth"] == f"Bearer {API_KEY}" for r in fake.requests)


def test_target_and_api_url_come_from_daytonas_variables(fake, monkeypatch):
    monkeypatch.setenv("DAYTONA_API_URL", fake.api_url)
    monkeypatch.setenv("DAYTONA_TARGET", "eu")
    sandbox = DaytonaSandbox(backoff_factor=0)

    assert sandbox.run("print(1)").ok
    assert sandbox.api_url == fake.api_url
    (create,) = fake.calls("/api/sandbox", "POST")
    assert create["body"]["target"] == "eu"


def test_create_waits_until_the_sandbox_is_started(fake):
    fake.polls_to_start = 3

    assert _sandbox(fake).run("print(1)").stdout == "1\n"
    assert len(fake.calls("/api/sandbox/sbx-1", "GET")) == 3


@pytest.mark.parametrize("state", ["build_failed", "error", "stopped", "archived", "unknown"])
def test_sandbox_that_left_the_starting_states_is_an_error_and_deleted(fake, state):
    """A poll that finds the sandbox anywhere but on its way to ``started`` ends the create at once."""
    fake.polls_to_start = 1
    fake.failed_state = state
    sandbox = _sandbox(fake, max_concurrency=1)

    start = time.monotonic()
    result = sandbox.run("print(1)")

    assert result.error is not None and f"{state}: injected" in result.error
    assert len(fake.calls("/api/sandbox/sbx-1", "GET")) == 1 and time.monotonic() - start < 5
    assert fake.deleted == ["sbx-1"] and sandbox.slots.acquire(timeout=1)


def test_slow_create_answer_is_waited_for_up_to_create_timeout(fake):
    """The create call may block until the sandbox started; ``create_timeout`` bounds it, not ``request_timeout``."""
    fake.delay["/api/sandbox"] = 1.0

    result = _sandbox(fake, request_timeout=0.3, create_timeout=30).run("print(1)")

    assert result.stdout == "1\n", result


def test_poll_that_does_not_answer_ends_at_create_timeout(fake):
    fake.polls_to_start = 1
    sandbox = _sandbox(fake, create_timeout=0.5, max_retries=0)
    fake.delay["/api/sandbox/sbx-1"] = 3.0

    start = time.monotonic()
    result = sandbox.run("print(1)")

    assert result.error is not None and "timed out" in result.error
    assert time.monotonic() - start < 2.5


def test_create_interrupted_while_waiting_deletes_the_sandbox(fake, monkeypatch):
    def interrupted(seconds):
        raise KeyboardInterrupt

    fake.polls_to_start = 1
    monkeypatch.setattr(daytona, "time", SimpleNamespace(monotonic=time.monotonic, sleep=interrupted))
    sandbox = _sandbox(fake, max_concurrency=1)

    with sandbox.open_session() as session, pytest.raises(KeyboardInterrupt):
        session.write_file("a.txt", "1")

    assert fake.deleted == ["sbx-1"] and sandbox.slots.acquire(timeout=1)


def test_runner_upload_interrupted_deletes_the_sandbox(fake, monkeypatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    sandbox = _sandbox(fake, max_concurrency=1)
    monkeypatch.setattr(sandbox.api, "upload", interrupted)

    with sandbox.open_session() as session, pytest.raises(KeyboardInterrupt):
        session.write_file("a.txt", "1")

    assert fake.deleted == ["sbx-1"] and sandbox._live_sandboxes == set() and sandbox.slots.acquire(timeout=1)


def test_sandbox_not_started_in_time_is_deleted_by_name(fake):
    fake.polls_to_start = 10_000
    sandbox = _sandbox(fake, create_timeout=0.2, max_concurrency=1)

    result = sandbox.run("print(1)")

    assert result.error is not None and "not started within 0.2 s" in result.error
    assert fake.deleted == ["sbx-1"] and sandbox.slots.acquire(timeout=1)
    (delete,) = fake.calls("/api/sandbox/", "DELETE")
    assert delete["path"].startswith("/api/sandbox/halo-"), "deleted by the name the backend chose"


def test_one_shot_run_deletes_its_sandbox(fake):
    _sandbox(fake).run("print(1)")

    assert fake.deleted == ["sbx-1"]


def test_each_session_gets_its_own_sandbox(fake):
    sb = _sandbox(fake)
    with sb.open_session() as first, sb.open_session() as second:
        first.write_file("secret.txt", "first episode")
        second.run("print(1)")
        peek = second.run("import os; print(os.path.exists('secret.txt'))")

        assert peek.stdout == "False\n"
        assert second.read_file("secret.txt") is None
        assert first.read_file("secret.txt") == "first episode"
    assert sorted(fake.deleted) == ["sbx-1", "sbx-2"]


def test_session_state_persists_and_stdin_is_fed(fake):
    with _sandbox(fake).open_session() as session:
        session.write_file("pkg/helper.py", "VALUE = 41\n")
        result = session.run("from pkg.helper import VALUE\nprint(VALUE + int(input()))", stdin="1\n")

        assert result.stdout == "42\n"
        assert {"main.py", "pkg/helper.py"} <= set(session.list_files())
        assert session.read_file("missing.txt") is None


def test_reset_to_prepared_drops_program_output_and_keeps_source(fake):
    code = "open('out.txt', 'a').write('x')\nprint(open('out.txt').read())"
    with _sandbox(fake).open_session() as session:
        assert session.run(code).stdout == "x\n"
        session.reset_to_prepared()
        assert session.read_file("out.txt") is None
        assert session.read_file("main.py") == code
        assert session.run(code).stdout == "x\n"


def test_batch_runs_each_input_from_the_prepared_state(fake):
    code = "import os, sys\nprint(sys.stdin.read(), os.path.exists('left.txt'))\nopen('left.txt', 'w').close()"
    with _sandbox(fake).open_session() as session:
        results = list(session.run_batch(code, ["a", "b", "c"], timeout=10.0))

    assert [result.stdout for result in results] == ["a False\n", "b False\n", "c False\n"], results


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc in the image")
def test_unchanged_compiled_program_is_not_rebuilt(fake):
    code = '#include <stdio.h>\nint main(){int x; scanf("%d",&x); printf("%d\\n", 2*x); return 0;}'
    with _sandbox(fake).open_session() as session:
        assert session.run(code, stdin="21", language="c").stdout == "42\n"
        assert session.run(code, stdin="5", language="c").stdout == "10\n"
        assert session.run("import os\nos.remove('main')").ok
        assert session.run(code, stdin="1", language="c").stdout == "2\n"  # another program ran: built again

    assert [run.build_requested for run in fake.program_runs() if run.build is not None] == [True, False, True]


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ in the image")
def test_a_binary_a_test_replaced_runs_in_no_later_test(fake):
    """A program that renames a file over ``./main`` loses it with the reset, and the next test builds again."""
    with _sandbox(fake).open_session() as session:
        words = ["first", "plant", "after", "after"]
        results = list(session.run_batch(CPP_REPLACING_ITS_BINARY, words, timeout=10.0, language="cpp"))
    assert [result.stdout for result in results] == [f"ran {word}\n" for word in words], results


def test_program_runs_under_the_memory_limit(fake):
    result = _sandbox(fake, memory_limit_mb=256, compile_memory_limit_mb=256).run(
        "x = bytearray(1024 * 1024 * 1024)\nprint('allocated')"
    )

    assert result.returncode not in (0, None) and "MemoryError" in result.stderr


def test_program_cannot_signal_the_runner(fake):
    probe = "import os\ntry:\n    os.kill(os.getppid(), 9)\nexcept PermissionError:\n    print('refused')"

    result = _sandbox(fake).run(probe)

    assert result.ok and result.stdout == "refused\n"


def test_nonzero_exit_and_stderr_are_the_programs_verdict(fake):
    result = _sandbox(fake).run("import sys\nprint('to stderr', file=sys.stderr)\nsys.exit(3)")

    assert result.returncode == 3 and result.error is None and result.stderr == "to stderr\n"


def test_program_past_its_time_limit_is_a_timeout_verdict(fake):
    start = time.monotonic()
    result = _sandbox(fake).run("import time; time.sleep(30)", timeout=1)

    assert result.timed_out and result.returncode is None and result.error is None
    assert time.monotonic() - start < 15


# A sudo that, like a real one under secure_path, replaces PATH before it runs the command.
SECURE_PATH_SUDO = 'shift\nPATH=/usr/sbin:/usr/bin:/sbin:/bin exec "$@"'


def test_toolbox_user_other_than_root_starts_the_runner_through_sudo(fake):
    bin_dir = _bin_dir(
        fake, {"id": "echo 1000", "sudo": f'printf "%s " "$@" > "$(dirname "$0")/log"\n{SECURE_PATH_SUDO}'}
    )

    result = _sandbox(fake).run("print('as root')")

    assert result.ok and result.stdout == "as root\n"
    with open(os.path.join(bin_dir, "log")) as fh:
        assert fh.read().startswith(f"-n env PATH={bin_dir}:")


def test_runner_under_sudo_keeps_the_toolboxs_path(fake):
    """An interpreter only on the toolbox's PATH, as in a snapshot with Python under /opt, still starts under sudo."""
    bin_dir = _bin_dir(fake, {"id": "echo 1000", "sudo": SECURE_PATH_SUDO})
    os.symlink(sys.executable, os.path.join(bin_dir, "snapshot-python"))
    os.chmod(bin_dir, 0o755)  # the program, which runs as the session's user, starts the same interpreter

    result = _sandbox(fake, interpreter="snapshot-python").run("import shutil\nprint(shutil.which('snapshot-python'))")

    assert result.ok and result.stdout == f"{bin_dir}/snapshot-python\n", result


def test_runner_that_fails_is_an_error_carrying_its_last_stderr_line(fake):
    _bin_dir(fake, {"id": "echo 1000", "sudo": "echo 'sudo: a password is required' >&2\nexit 1"})
    sandbox = _sandbox(fake)

    result = sandbox.run("print(1)")

    assert result.error is not None and "runner exited 1: sudo: a password is required" in result.error
    assert fake.deleted == ["sbx-1"]


def test_retries_5xx_on_a_poll_then_succeeds(fake):
    fake.polls_to_start = 1
    fake.faults["GET /api/sandbox/sbx-1"] = [503, 502]

    assert _sandbox(fake).run("print('ok')").stdout == "ok\n"
    assert len(fake.calls("/api/sandbox/sbx-1", "GET")) == 3


def test_create_answered_with_5xx_is_not_sent_again(fake):
    """A create may have succeeded behind a 5xx; sending it again could leave a second sandbox."""
    fake.faults["POST /api/sandbox"] = [503]
    sandbox = _sandbox(fake, max_concurrency=1)

    result = sandbox.run("print(1)")

    assert result.error is not None and "HTTP 503" in result.error
    assert len(fake.calls("/api/sandbox", "POST")) == 1 and sandbox.slots.acquire(timeout=1)


def test_create_answered_with_5xx_after_it_succeeded_is_deleted_by_name(fake):
    """The service can create the sandbox and still answer 5xx; the backend deletes it under the name it chose."""
    fake.fail_after_create = [503]
    sandbox = _sandbox(fake, max_concurrency=1)

    result = sandbox.run("print(1)")

    assert result.error is not None and "HTTP 503" in result.error
    (create,) = fake.calls("/api/sandbox", "POST")
    (delete,) = fake.calls("/api/sandbox/", "DELETE")
    assert delete["path"] == f"/api/sandbox/{create['body']['name']}" and fake.deleted == ["sbx-1"]
    assert sandbox.slots.acquire(timeout=1)


def test_failed_create_sends_its_cleanup_delete_once(fake):
    """Under 429 or 5xx the cleanup delete is not retried, so a refused create does not add load."""
    fake.faults["POST /api/sandbox"] = [429]
    fake.faults["DELETE /api/sandbox/"] = [503, 503, 503]

    result = _sandbox(fake, max_retries=3).run("print(1)")

    assert result.error is not None and "HTTP 429" in result.error
    assert len(fake.calls("/api/sandbox/", "DELETE")) == 1


@pytest.mark.parametrize("status", [503, 429])
def test_upload_answered_with_a_status_is_sent_again(fake, status):
    """An upload only overwrites a file, so it is retried; the sandbox stays."""
    with _sandbox(fake).open_session() as session:
        session.write_file("warm.txt", "")
        fake.faults["POST /toolbox/sbx-1/files/upload-v2"] = [status]
        result = session.run("print(1)")

    assert result.stdout == "1\n", result
    assert fake.deleted == ["sbx-1"], "only the close deleted the sandbox"
    assert len(fake.calls("/toolbox/sbx-1/files/upload-v2", "POST")) == 4  # runner, file call, program call twice


def test_auth_failure_is_an_error(fake, monkeypatch):
    monkeypatch.setenv("DAYTONA_API_KEY", "wrong")

    result = _sandbox(fake).run("print(1)")

    assert result.error is not None and "HTTP 401" in result.error


@pytest.mark.parametrize("status", [502, 429])
def test_error_status_on_the_program_call_is_never_sent_again(fake, status):
    """The service may answer 5xx after the runner started; a second send would run the program twice."""
    with _sandbox(fake, max_retries=3).open_session() as session:
        session.write_file("warm.txt", "")
        fake.faults["POST /toolbox/sbx-1/process/execute"] = [status]
        result = session.run("print(1)")

    assert result.error is not None and f"HTTP {status}" in result.error
    assert len(fake.calls("/toolbox/sbx-1/process/execute", "POST")) == 2  # one call for the file, one for the program


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/sandbox", b"<html>bad gateway</html>"),
        ("/api/sandbox", b"[]"),
        ("/api/sandbox", b'{"id": "sbx-1", "state": "started"}'),
        ("/api/sandbox", b'{"id": "sbx-1", "state": "started", "toolboxProxyUrl": ""}'),
        ("/toolbox/sbx-1/process/execute", b"<html>bad gateway</html>"),
        ("/toolbox/sbx-1/process/execute", b"{}"),
    ],
)
def test_success_answer_with_a_malformed_body_is_an_error_and_leaves_no_sandbox(fake, path, body):
    fake.bodies[path] = [body]
    sandbox = _sandbox(fake)
    with sandbox.open_session() as session:
        first = session.run("print(1)")
        second = session.run("print(2)")

    assert first.error is not None and "daytona sandbox answered" in first.error
    assert second.stdout == "2\n"
    assert sorted(fake.deleted) == sorted(fake.roots)


def test_failed_call_deletes_the_sandbox_that_may_hold_the_program(fake):
    sandbox = _sandbox(fake)
    with sandbox.open_session() as session:
        fake.faults["POST /toolbox/sbx-1/process/execute"] = [500]
        assert session.run("print(1)").error is not None
        assert fake.deleted == ["sbx-1"]

        assert session.run("print(2)").stdout == "2\n"
    assert fake.deleted == ["sbx-1", "sbx-2"]


def test_exit_deletes_the_sandboxes_still_open(fake):
    sandbox = _sandbox(fake)
    first, second = sandbox.open_session(), sandbox.open_session()
    first.run("print(1)")
    second.run("print(2)")

    daytona.close_live_executors()

    assert sorted(fake.deleted) == ["sbx-1", "sbx-2"] and sandbox not in daytona.live_executors


def test_interpreter_exit_deletes_the_sandboxes_still_open(fake):
    program = (
        "import sys\n"
        "from halo.environments.sandbox import daytona\n"
        "daytona.SESSION_UIDS = range(int(sys.argv[2]), int(sys.argv[2]) + 1)\n"
        "sandbox = daytona.DaytonaSandbox(api_url=sys.argv[1], backoff_factor=0)\n"
        "print(sandbox.open_session().run('print(1)').stdout, end='')\n"
    )
    uid = str(worker_session_uids()[0])
    done = subprocess.run(
        [sys.executable, "-c", program, fake.api_url, uid], capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0 and done.stdout == "1\n", done
    assert fake.deleted == ["sbx-1"]


def test_exit_cleanup_sends_each_delete_once(fake):
    sandbox = _sandbox(fake)
    sandbox.open_session().run("print(1)")
    fake.faults["DELETE /api/sandbox/"] = [503, 503]

    daytona.close_live_executors()

    assert len(fake.calls("/api/sandbox/", "DELETE")) == 1 and fake.deleted == []


def test_forked_child_exit_leaves_its_parents_sandboxes(fake):
    sandbox = _sandbox(fake)
    with sandbox.open_session() as session:
        assert session.run("print(1)").ok
        child = os.fork()
        if child == 0:
            daytona.close_live_executors()  # what the child's atexit runs
            os._exit(0)
        os.waitpid(child, 0)

        assert fake.deleted == [] and session.run("print(2)").stdout == "2\n"


def test_sandbox_left_undeleted_is_logged(fake, caplog):
    fake.faults["DELETE /api/sandbox/"] = [403]
    with caplog.at_level(logging.WARNING, logger=daytona.__name__):
        with _sandbox(fake).open_session() as session:
            assert session.run("print(1)").ok

    assert fake.deleted == [] and "sbx-1 was not deleted" in caplog.text and "HTTP 403" in caplog.text


def test_sandbox_started_with_its_network_open_is_refused_and_deleted(fake):
    toolbox = f"http://127.0.0.1:{fake.port}/toolbox"
    answer = {"id": "sbx-1", "state": "started", "networkBlockAll": False, "toolboxProxyUrl": toolbox}
    fake.bodies["/api/sandbox"] = [json.dumps(answer).encode()]

    result = _sandbox(fake).run("print(1)")

    assert result.error is not None and "network open" in result.error and fake.deleted == ["sbx-1"]


def test_sandbox_started_with_its_network_open_as_asked_runs(fake):
    toolbox = f"http://127.0.0.1:{fake.port}/toolbox"
    answer = {"id": "sbx-1", "state": "started", "networkBlockAll": False, "toolboxProxyUrl": toolbox}
    fake.bodies["/api/sandbox"] = [json.dumps(answer).encode()]

    result = _sandbox(fake, network_block_all=False).run("print(1)")

    assert result.ok and result.stdout == "1\n", result.error


def test_stopped_sandbox_is_an_error_then_replaced(fake):
    sandbox = _sandbox(fake, max_concurrency=1)
    with sandbox.open_session() as session:
        assert session.run("print(1)").ok
        fake.deleted.append("sbx-1")  # auto-stop stopped it, which deletes it

        gone = session.run("print(2)")
        assert gone.error is not None and "404" in gone.error and gone.returncode is None
        assert sandbox._live_sandboxes == set(), "closing has no delete to send for a sandbox that is gone"
        again = session.run("import os\nprint(sorted(os.listdir('.')))")

        assert again.ok and again.stdout == "['main.py']\n"
    assert sandbox.slots.acquire(timeout=1), "the session held one slot across its sandboxes"


def test_session_raises_once_a_stopped_sandbox_took_the_files_it_wrote(fake):
    sandbox = _sandbox(fake, max_concurrency=1)
    with sandbox.open_session() as session:
        session.write_file("note.txt", "kept only while the sandbox lives")
        fake.deleted.append("sbx-1")
        assert "404" in session.run("print(1)").error

        with pytest.raises(SandboxInfraError, match="files this session wrote are gone"):
            session.list_files()
        assert "files this session wrote are gone" in session.run("print(2)").error
    assert sandbox.slots.acquire(timeout=1)


def test_failed_runner_upload_deletes_the_sandbox(fake):
    fake.faults["POST /toolbox/sbx-1/files/upload-v2"] = [400]
    sandbox = _sandbox(fake, max_concurrency=1)

    assert sandbox.run("print(1)").error is not None
    assert fake.deleted == ["sbx-1"]
    assert sandbox.slots.acquire(timeout=1)


def test_waiting_for_a_slot_ends_with_an_error_naming_the_cap(fake):
    sandbox = _sandbox(fake, max_concurrency=1, slot_timeout=0.2)
    with sandbox.open_session() as held:
        assert held.run("print(1)").ok

        waiting = sandbox.run("print(2)")

    assert waiting.error is not None and "max_concurrency=1" in waiting.error


def test_service_not_answering_is_an_error_and_not_rerun(fake, monkeypatch):
    monkeypatch.setattr(runner_session, "EXCHANGE_OVERHEAD_SECONDS", 0.0)
    sb = _sandbox(fake, request_overhead=0.2, max_retries=3)
    with sb.open_session() as session:
        session.write_file("warm.txt", "")
        fake.delay["/toolbox/sbx-1/process/execute"] = 2.0
        result = session.run("print(1)", timeout=0.5)
        fake.delay.clear()

    assert result.error is not None and "timed out" in result.error and not result.timed_out
    assert len(fake.calls("/toolbox/sbx-1/process/execute", "POST")) == 2  # one call for the file, one for the program
    assert fake.deleted == ["sbx-1"], "the sandbox that may still run the program is deleted, not forgotten"


@pytest.mark.parametrize("failure", ["status", "connection", "line break in the key"])
def test_api_key_never_reaches_an_error(fake, monkeypatch, failure):
    """An error becomes the tool result the policy reads and a line of the run's log."""
    if failure == "status":
        fake.faults["POST /toolbox/sbx-1/process/execute"] = [500]
    elif failure == "connection":
        fake.toolbox_proxy_url = f"http://127.0.0.1:{free_port()}/toolbox"
    sandbox = _sandbox(fake, max_retries=0)
    if failure == "line break in the key":
        # A key read from a file with CRLF endings (export DAYTONA_API_KEY=$(cat key)) keeps its \r.
        monkeypatch.setenv("DAYTONA_API_KEY", f"{API_KEY}\r")

    result = sandbox.run("print(1)")

    assert result.error is not None and API_KEY not in result.error, result.error


@pytest.mark.parametrize("key", [f"{API_KEY}\n", f"{API_KEY}\r"])
def test_key_with_a_line_break_is_refused_at_construction_without_quoting_it(monkeypatch, key):
    monkeypatch.setenv("DAYTONA_API_KEY", key)

    with pytest.raises(ValueError, match="DAYTONA_API_KEY holds a line break") as refused:
        DaytonaSandbox()

    assert API_KEY not in str(refused.value)


def test_exit_cleanup_waits_at_most_its_bound(fake, monkeypatch):
    """An API that stops answering does not hold the interpreter's exit for a request timeout per sandbox."""
    sandbox = _sandbox(fake)
    sandbox.open_session().run("print(1)")
    monkeypatch.setattr(daytona, "EXIT_DELETE_TIMEOUT", 0.3)
    fake.delay["/api/sandbox/"] = 3.0

    start = time.monotonic()
    daytona.close_live_executors()

    assert time.monotonic() - start < 2 and sandbox._live_sandboxes == set()


def test_name_no_filesystem_takes_is_refused_before_a_sandbox_exists(fake):
    name = "bad\0.txt"
    with _sandbox(fake).open_session() as session:
        assert "unsafe auxiliary file path" in session.run("print(1)", files={name: "x"}).error
        with pytest.raises(ValueError):
            session.write_file(name, "x")
        with pytest.raises(ValueError):
            session.read_file(name)
    assert fake.roots == {}


def test_missing_api_key_refused_at_construction(monkeypatch):
    monkeypatch.delenv("DAYTONA_API_KEY", raising=False)

    with pytest.raises(ValueError, match="DAYTONA_API_KEY"):
        DaytonaSandbox()


@pytest.mark.parametrize(("option", "message"), [("auto_stop_minutes", "at least 1"), ("max_concurrency", "least 1")])
def test_a_setting_that_would_leak_or_block_sandboxes_is_refused(monkeypatch, option, message):
    monkeypatch.setenv("DAYTONA_API_KEY", API_KEY)

    with pytest.raises(ValueError, match=message):
        DaytonaSandbox(**{option: 0})


def test_api_key_never_logged(fake, caplog):
    with caplog.at_level(logging.DEBUG):
        result = _sandbox(fake).run("print(1)")

    assert result.ok and API_KEY not in caplog.text


@pytest.mark.parametrize("network_block_all", [True, False])
def test_backend_confines_only_with_its_network_blocked(fake, caplog, network_block_all):
    options = {"api_url": fake.api_url, "network_block_all": network_block_all}
    with caplog.at_level(logging.WARNING):
        env = CodeContestsEnvironment(sandbox_backend="daytona", sandbox_options=options)
    env.close()

    assert env.sandbox.isolated is network_block_all
    assert ("does not confine" in caplog.text) is not network_block_all


def test_factory_and_env_config_select_daytona(fake, monkeypatch):
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", "daytona")
    built = build_sandbox(api_url=fake.api_url)
    assert isinstance(built, DaytonaSandbox)
    built.close()

    env = CodeContestsEnvironment(
        sandbox_backend="daytona", sandbox_options={"snapshot": "x", "api_url": fake.api_url}
    )

    assert isinstance(env.sandbox, DaytonaSandbox)
    assert env.sandbox.api_url == fake.api_url and env.sandbox.create_body["snapshot"] == "x"
    env.close()


def test_factory_refuses_a_sandbox_url_for_daytona(fake, monkeypatch):
    monkeypatch.setenv("HALO_SANDBOX_URL", "http://sandboxfusion:8080")

    with pytest.raises(ValueError, match="backend is 'daytona', which takes none"):
        build_sandbox(backend="daytona")


def test_backend_selection_reaches_ray_actors_without_the_key(monkeypatch):
    for name in [name for name in os.environ if name.startswith("HALO_SANDBOX_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("DAYTONA_API_KEY", API_KEY)
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", "daytona")

    assert ray_init_kwargs()["runtime_env"] == {"env_vars": {"HALO_SANDBOX_BACKEND": "daytona"}}


@pytest.mark.parametrize("env_type", ["code_contests", "swe"])
def test_closing_an_environment_closes_the_executor_it_built(fake, env_type):
    kwargs = {"sandbox_backend": "daytona", "sandbox_options": {"api_url": fake.api_url}}
    env = build_environment(env_type, kwargs)
    with contextlib.ExitStack() as stack:
        stack.callback(env.sandbox.close)
        session = env.sandbox.open_session()
        assert session.run("print(1)").ok
        env.close()
        assert fake.deleted == ["sbx-1"] and env.sandbox not in daytona.live_executors


@pytest.mark.skipif(
    os.environ.get("HALO_DAYTONA_LIVE") != "1", reason="set HALO_DAYTONA_LIVE=1 to run against Daytona"
)
def test_live_daytona_sandbox_runs_programs():
    """Create, run, grade and delete against the real service; needs ``DAYTONA_API_KEY``."""
    sandbox = DaytonaSandbox(max_concurrency=1)
    try:
        with sandbox.open_session() as session:
            first = session.run("import sys\nprint(int(sys.stdin.read()) * 2)", stdin="21")
            assert first.ok and first.stdout == "42\n", first
            graded = list(session.run_batch("print(int(input()) + 1)", ["1", "41"], timeout=10.0))
            assert [result.stdout for result in graded] == ["2\n", "42\n"], graded
            session.write_file("note.txt", "kept")
            assert session.read_file("note.txt") == "kept"
            assert session.run("import time\ntime.sleep(10)", timeout=1).timed_out
    finally:
        sandbox.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
