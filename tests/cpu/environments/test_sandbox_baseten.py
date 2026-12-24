"""BasetenSandbox against a local fake of the Baseten Sandboxes API (token, instances, filesystem, process). Each fake
sandbox runs the real in-sandbox runner under its own root directory, so these tests check the wire contract,
per-session isolation and the compile/run/reset behavior offline, without Baseten credentials. The runner sets the
session's user, so the tests that use the fake need root."""

import contextlib
import logging
import math
import os
import shutil

import pytest

from halo.environments.registry import build_environment
from halo.environments.rollouts.ray_actors import ray_init_kwargs
from halo.environments.sandbox import baseten, runner_session
from halo.environments.sandbox.baseten import (
    BASETEN_SANDBOX_LIMIT,
    REQUEST_PATH,
    RUNNER_PATH,
    SESSION_DIR,
    BasetenSandbox,
)
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.sandbox.inlined_source import PROGRAM_RUNNER_FILES, inlined_source
from halo.environments.sandbox.languages import require_language
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tasks.coding.code_contests import CodeContestsEnvironment
from tests.common.sandbox_services import API_KEY, BASETEN_TOKEN, UNKNOWN_BASETEN_IMAGE, serve


@pytest.fixture
def fake(monkeypatch):
    with serve("baseten", monkeypatch) as service:
        yield service.fake


def _sandbox(fake, **kwargs):
    return BasetenSandbox(api_url=fake.api_url, backoff_factor=0, **kwargs)


def test_request_shape_and_auth(fake):
    sandbox = _sandbox(fake, cpu=4, idle_ttl="5m")
    result = sandbox.run("print('hi')", timeout=7)

    assert result.ok and result.stdout == "hi\n"
    (token_req,) = fake.calls("/v1/token")
    assert token_req["auth"] == f"Bearer {API_KEY}"
    assert token_req["body"] == {"scopes": ["sandboxes"]}
    (create,) = fake.calls("/v1/sandboxes/instances", "POST")
    assert create["body"]["cpu"] == 4
    assert create["body"]["image"] == "baseten/base-image:latest"
    assert create["body"]["lifecycle"]["expiration_policies"] == [
        {"type": "TTL_IDLE", "value": "5m", "action": "DELETE"}
    ]
    (runner_put,) = fake.calls(f"/sbx-1/filesystem/%2F{RUNNER_PATH.lstrip('/')}", "PUT")
    assert runner_put["body"] == {"content": inlined_source(PROGRAM_RUNNER_FILES)}
    (process,) = fake.calls("/sbx-1/process", "POST")
    assert process["body"] == {
        "command": f"python3 -I {RUNNER_PATH} {REQUEST_PATH}",
        "workingDir": "/",
        "timeout": math.ceil(runner_session.EXCHANGE_OVERHEAD_SECONDS + 7),
        "waitForCompletion": True,
    }
    (program,) = fake.program_runs()
    assert fake.runner_requests[-1].workdir == SESSION_DIR
    assert program.run.timeout == 7 and program.run.limits == sandbox.limits.for_run(require_language("python"), 7)
    # The API key only ever mints the token; every sandbox call carries the token.
    assert all(r["auth"] == f"Bearer {BASETEN_TOKEN}" for r in fake.requests if r["path"] != "/v1/token")


def test_source_replaced_by_a_directory_is_the_programs_runtime_error(fake):
    with _sandbox(fake).open_session() as session:
        assert session.run("import os\nos.remove('main.py')\nos.mkdir('main.py')").ok
        result = session.run("print(1)")

        assert result.error is None and result.returncode not in (0, None) and "tampered" in result.stderr
        with pytest.raises(ValueError, match="not a regular file"):
            session.write_file("main.py", "print(2)")


def test_nonzero_exit_is_a_program_verdict(fake):
    result = _sandbox(fake).run("import sys; sys.exit(3)")

    assert result.returncode == 3 and result.error is None and not result.ok


def test_retries_5xx_then_succeeds(fake):
    fake.faults["POST /v1/sandboxes/instances"] = [503, 502]

    result = _sandbox(fake).run("print('ok')")

    assert result.stdout == "ok\n"
    assert len(fake.calls("/v1/sandboxes/instances", "POST")) == 3


def test_create_answered_with_an_error_after_it_succeeded_leaves_one_sandbox(fake):
    """The service can create the sandbox and still answer 5xx; the retry must return that sandbox."""
    fake.fail_after_create = [502]

    result = _sandbox(fake).run("print('ok')")

    assert result.stdout == "ok\n"
    creates = [call["body"] for call in fake.calls("/v1/sandboxes/instances", "POST")]
    assert len(creates) == 2 and creates[0]["name"] == creates[1]["name"] and creates[0]["create_if_not_exists"]
    assert list(fake.roots) == ["sbx-1"] and fake.deleted == ["sbx-1"]


def test_sandbox_that_is_not_deployed_is_deleted(fake):
    fake.create_status = "DEPLOYING"
    sandbox = _sandbox(fake, max_concurrency=1)

    result = sandbox.run("print(1)")

    assert result.error is not None and "DEPLOYING, not DEPLOYED" in result.error
    assert fake.deleted == ["sbx-1"] and sandbox.slots.acquire(timeout=1)


def test_create_whose_answer_is_lost_is_deleted_by_name(fake):
    fake.delay_after_create = 1.0
    sandbox = _sandbox(fake, create_timeout=0.3, max_concurrency=1)

    result = sandbox.run("print(1)")

    assert result.error is not None and "timed out" in result.error
    assert fake.deleted == ["sbx-1"] and sandbox.slots.acquire(timeout=1)


def test_retry_budget_on_429_is_bounded_and_reported(fake):
    fake.faults["POST /v1/sandboxes/instances"] = [429, 429, 429]

    result = _sandbox(fake, max_retries=1).run("print(1)")

    assert result.error is not None and "HTTP 429" in result.error
    assert len(fake.calls("/v1/sandboxes/instances", "POST")) == 2


def test_auth_failure_is_an_error_and_not_retried(fake, monkeypatch):
    monkeypatch.setenv("BASETEN_API_KEY", "wrong")

    result = _sandbox(fake).run("print(1)")

    assert result.error is not None and "HTTP 401" in result.error
    assert len(fake.calls("/v1/token")) == 1


def test_failed_create_releases_its_slot(fake):
    fake.faults["POST /v1/sandboxes/instances"] = [400]
    sb = _sandbox(fake, max_concurrency=1)

    assert sb.run("print(1)").error is not None
    assert sb.slots.acquire(timeout=1), "a failed create must give its slot back"


def test_runner_that_did_not_complete_is_an_error_not_a_verdict(fake):
    """The service kills a runner past the exchange deadline; that is never the program's timeout."""
    fake.process_status = "killed"

    result = _sandbox(fake).run("print(1)")

    assert result.error is not None and "killed" in result.error and not result.timed_out


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/token", b"<html>bad gateway</html>"),
        ("/v1/sandboxes/instances", b"[]"),
        ("/v1/token", b"{}"),
        ("/v1/sandboxes/instances", b"{}"),
        ("/sbx-1/process", b"<html>bad gateway</html>"),
        ("/sbx-1/process", b"{}"),
    ],
)
def test_success_answer_with_a_malformed_body_is_an_error_and_leaves_no_sandbox(fake, path, body):
    fake.bodies[path] = [body]
    sandbox = _sandbox(fake)
    with sandbox.open_session() as session:
        first = session.run("print(1)")
        second = session.run("print(2)")

    if path.endswith("/process") and body == b"{}":
        assert "runner unknown" in first.error
    else:
        assert "baseten sandbox answered" in first.error
    assert second.stdout == "2\n"
    assert sorted(fake.deleted) == sorted(fake.roots)


def test_failed_call_deletes_the_sandbox_that_may_hold_the_program(fake):
    sandbox = _sandbox(fake)
    with sandbox.open_session() as session:
        fake.process_status = "killed"
        assert session.run("print(1)").error is not None
        assert fake.deleted == ["sbx-1"]
        fake.process_status = None

        assert session.run("print(2)").stdout == "2\n"
    assert fake.deleted == ["sbx-1", "sbx-2"]


def test_backend_does_not_claim_to_confine(fake, caplog):
    with caplog.at_level(logging.WARNING):
        env = CodeContestsEnvironment(sandbox_backend="baseten", sandbox_options={"api_url": fake.api_url})

    assert not env.sandbox.isolated and "does not confine" in caplog.text


def test_expired_sandbox_is_an_error_then_replaced(fake):
    sandbox = _sandbox(fake)
    with sandbox.open_session() as session:
        assert session.run("print(1)").ok
        fake.deleted.append("sbx-1")  # the idle expiration removed it

        gone = session.run("print(2)")
        assert gone.error is not None and "404" in gone.error and gone.returncode is None
        assert "Resource 'sbx-1' is currently not available." in gone.error
        assert sandbox._live_sandboxes == set(), "closing has no delete to send for a sandbox that is gone"
        with pytest.raises(SandboxInfraError):
            fake.deleted.append("sbx-2")
            session.write_file("a.txt", "1")
        again = session.run("import os\nprint(sorted(os.listdir('.')))")

        assert again.ok and again.stdout == "['main.py']\n"
    assert sandbox.slots.acquire(timeout=1), "the session held one slot across its sandboxes"


def test_session_file_ops_raise_infra_on_a_backend_failure(fake):
    fake.faults["POST /v1/sandboxes/instances"] = [400]

    with _sandbox(fake).open_session() as session, pytest.raises(SandboxInfraError, match="HTTP 400"):
        session.write_file("a.txt", "1")


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc in the image")
def test_compile_error_is_a_compile_verdict(fake):
    result = _sandbox(fake).run("int main( {", language="c")

    assert result.compile_failed and result.error is None and result.stderr


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc in the image")
def test_reset_after_two_runs_of_one_build_drops_what_both_wrote(fake):
    code = '#include <stdio.h>\nint main(){fclose(fopen("artifact.txt", "w")); return 0;}'
    with _sandbox(fake).open_session() as session:
        assert session.run(code, language="c").ok
        assert session.run(code, language="c").ok
        session.reset_to_prepared()
        assert session.read_file("artifact.txt") is None
        assert session.read_file("main.c") == code


def test_registry_reference_refused_at_construction(fake):
    with pytest.raises(ValueError, match="image='sandbox/<name>:<tag>'"):
        _sandbox(fake, image="docker.io/library/python:3.12")
    for held_by_baseten in ("baseten/base-image:latest", "sandbox/with-gcc:b019fe15", "with-gcc:b019fe15"):
        _sandbox(fake, image=held_by_baseten).close()


def test_unknown_image_error_carries_the_services_sentence(fake):
    result = _sandbox(fake, image=UNKNOWN_BASETEN_IMAGE).run("print(1)")

    assert result.error is not None and f"Image '{UNKNOWN_BASETEN_IMAGE}' not found" in result.error


def test_concurrency_past_the_org_limit_refused_at_construction(fake):
    with pytest.raises(ValueError, match="at most 10"):
        _sandbox(fake, max_concurrency=BASETEN_SANDBOX_LIMIT + 1)


def test_api_key_with_a_line_break_never_reaches_an_error(fake, monkeypatch):
    """An error becomes the tool result the policy reads and a line of the run's log."""
    sandbox = _sandbox(fake, max_retries=0)
    # A key read from a file with CRLF endings (export BASETEN_API_KEY=$(cat key)) keeps its \r.
    monkeypatch.setenv("BASETEN_API_KEY", f"{API_KEY}\r")

    result = sandbox.run("print(1)")

    assert result.error is not None and API_KEY not in result.error, result.error


def test_factory_and_env_config_select_baseten(fake, monkeypatch):
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", "baseten")
    assert isinstance(build_sandbox(), BasetenSandbox)

    env = CodeContestsEnvironment(sandbox_backend="baseten", sandbox_options={"cpu": 4, "api_url": fake.api_url})

    assert isinstance(env.sandbox, BasetenSandbox)
    assert env.sandbox.api_url == fake.api_url and env.sandbox.cpu == 4


def test_backend_selection_reaches_ray_actors_on_a_shared_cluster(monkeypatch):
    """Actors on a ``ray_address`` cluster get their environment from the raylet, so the job carries the selection
    and never the key."""
    for name in [name for name in os.environ if name.startswith("HALO_SANDBOX_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("BASETEN_API_KEY", API_KEY)
    assert "runtime_env" not in ray_init_kwargs()
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", "baseten")
    assert ray_init_kwargs()["runtime_env"] == {"env_vars": {"HALO_SANDBOX_BACKEND": "baseten"}}


def test_key_in_a_variable_named_like_a_sandbox_setting_stays_out_of_the_ray_job(monkeypatch):
    for name in [name for name in os.environ if name.startswith("HALO_SANDBOX_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HALO_SANDBOX_API_KEY", API_KEY)
    BasetenSandbox(api_key_env="HALO_SANDBOX_API_KEY").close()
    assert "runtime_env" not in ray_init_kwargs()
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", "baseten")
    monkeypatch.setenv("HALO_SANDBOX_MAX_CONCURRENCY", "4")
    assert ray_init_kwargs()["runtime_env"] == {
        "env_vars": {"HALO_SANDBOX_BACKEND": "baseten", "HALO_SANDBOX_MAX_CONCURRENCY": "4"}
    }


@pytest.mark.parametrize("env_type", ["code_contests", "swe"])
def test_closing_an_environment_leaves_an_executor_it_was_given(fake, env_type):
    sandbox = _sandbox(fake)
    with contextlib.ExitStack() as stack:
        stack.callback(sandbox.close)
        env = build_environment(env_type, {"sandbox": sandbox})
        session = sandbox.open_session()
        assert session.run("print(1)").ok
        env.close()
        assert fake.deleted == [] and sandbox in baseten.live_executors


@pytest.mark.skipif(
    os.environ.get("HALO_BASETEN_LIVE") != "1", reason="set HALO_BASETEN_LIVE=1 to run against Baseten"
)
def test_live_baseten_sandbox_runs_programs():
    """Create, run and delete against the real service; needs ``BASETEN_API_KEY``."""
    sandbox = BasetenSandbox(max_concurrency=1)
    try:
        with sandbox.open_session() as session:
            first = session.run("import sys\nprint(int(sys.stdin.read()) * 2)", stdin="21")
            assert first.ok and first.stdout == "42\n", first
            session.write_file("note.txt", "kept")
            assert session.read_file("note.txt") == "kept"
            assert session.run("import time\ntime.sleep(10)", timeout=1).timed_out
    finally:
        sandbox.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
