"""DaytonaSandbox against a local fake of the Daytona API (sandbox create, poll, delete) and a sandbox's toolbox (file
upload, process execute). Each fake sandbox runs the real in-sandbox runner under its own root directory, so these
tests check the wire contract, per-session isolation and the compile/run/reset behavior offline, without Daytona
credentials. The runner sets the session's user, so the tests that use the fake need root."""

import json
import logging
import math
import os
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest

from halo.environments.rollouts.ray_actors import ray_init_kwargs
from halo.environments.sandbox import daytona, runner_session
from halo.environments.sandbox.daytona import (
    RUNNER_PATH,
    SESSION_DIR,
    DaytonaSandbox,
    runner_command,
)
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.sandbox.inlined_source import PROGRAM_RUNNER_FILES, inlined_source
from halo.environments.sandbox.languages import require_language
from halo.environments.tasks.coding.code_contests import CodeContestsEnvironment
from tests.common.ports import free_port
from tests.common.sandbox_services import API_KEY, serve


@pytest.fixture
def fake(monkeypatch):
    with serve("daytona", monkeypatch) as service:
        yield service.fake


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


def test_batch_runs_each_input_from_the_prepared_state(fake):
    code = "import os, sys\nprint(sys.stdin.read(), os.path.exists('left.txt'))\nopen('left.txt', 'w').close()"
    with _sandbox(fake).open_session() as session:
        results = list(session.run_batch(code, ["a", "b", "c"], timeout=10.0))

    assert [result.stdout for result in results] == ["a False\n", "b False\n", "c False\n"], results


def test_nonzero_exit_and_stderr_are_the_programs_verdict(fake):
    result = _sandbox(fake).run("import sys\nprint('to stderr', file=sys.stderr)\nsys.exit(3)")

    assert result.returncode == 3 and result.error is None and result.stderr == "to stderr\n"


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


def test_exit_cleanup_waits_at_most_its_bound(fake, monkeypatch):
    """An API that stops answering does not hold the interpreter's exit for a request timeout per sandbox."""
    sandbox = _sandbox(fake)
    sandbox.open_session().run("print(1)")
    monkeypatch.setattr(daytona, "EXIT_DELETE_TIMEOUT", 0.3)
    fake.delay["/api/sandbox/"] = 3.0

    start = time.monotonic()
    daytona.close_live_executors()

    assert time.monotonic() - start < 2 and sandbox._live_sandboxes == set()


@pytest.mark.parametrize(("option", "message"), [("auto_stop_minutes", "at least 1"), ("max_concurrency", "least 1")])
def test_a_setting_that_would_leak_or_block_sandboxes_is_refused(monkeypatch, option, message):
    monkeypatch.setenv("DAYTONA_API_KEY", API_KEY)

    with pytest.raises(ValueError, match=message):
        DaytonaSandbox(**{option: 0})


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


def test_backend_selection_reaches_ray_actors_without_the_key(monkeypatch):
    for name in [name for name in os.environ if name.startswith("HALO_SANDBOX_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("DAYTONA_API_KEY", API_KEY)
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", "daytona")

    assert ray_init_kwargs()["runtime_env"] == {"env_vars": {"HALO_SANDBOX_BACKEND": "daytona"}}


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
