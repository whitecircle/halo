"""What every hosted sandbox service owes a session, whichever API carries it: Baseten and Daytona, each against a local
fake of its API whose sandboxes run the real in-sandbox runner. A service's own wire contract is in its own module. The
runner sets the session's user, so these tests need root."""

import contextlib
import logging
import os
import shutil
import subprocess
import sys
import time

import pytest

from halo.environments.registry import build_environment
from halo.environments.sandbox import runner_session
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.sandbox.results import SandboxInfraError
from tests.common.code_contests import CPP_REPLACING_ITS_BINARY
from tests.common.sandbox_services import API_KEY, SERVICES, serve
from tests.common.session_users import worker_session_uids


@pytest.fixture(params=SERVICES)
def service(request, monkeypatch):
    with serve(request.param, monkeypatch) as served:
        yield served


def test_one_shot_run_deletes_its_sandbox(service):
    service.sandbox().run("print(1)")

    assert service.fake.deleted == ["sbx-1"]


def test_each_session_gets_its_own_sandbox(service):
    sb = service.sandbox()
    with sb.open_session() as first, sb.open_session() as second:
        first.write_file("secret.txt", "first episode")
        second.run("print(1)")
        peek = second.run("import os; print(os.path.exists('secret.txt'))")

        assert peek.stdout == "False\n"
        assert second.read_file("secret.txt") is None
        assert first.read_file("secret.txt") == "first episode"
    assert sorted(service.fake.deleted) == ["sbx-1", "sbx-2"]


def test_session_state_persists_and_stdin_is_fed(service):
    with service.sandbox().open_session() as session:
        session.write_file("pkg/helper.py", "VALUE = 41\n")
        result = session.run("from pkg.helper import VALUE\nprint(VALUE + int(input()))", stdin="1\n")

        assert result.stdout == "42\n"
        assert {"main.py", "pkg/helper.py"} <= set(session.list_files())
        assert session.read_file("missing.txt") is None


def test_reset_to_prepared_drops_program_output_and_keeps_source(service):
    code = "open('out.txt', 'a').write('x')\nprint(open('out.txt').read())"
    with service.sandbox().open_session() as session:
        assert session.run(code).stdout == "x\n"
        session.reset_to_prepared()
        assert session.read_file("out.txt") is None
        assert session.read_file("main.py") == code
        assert session.run(code).stdout == "x\n"


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc in the image")
def test_unchanged_compiled_program_is_not_rebuilt(service):
    code = '#include <stdio.h>\nint main(){int x; scanf("%d",&x); printf("%d\\n", 2*x); return 0;}'
    with service.sandbox().open_session() as session:
        assert session.run(code, stdin="21", language="c").stdout == "42\n"
        assert session.run(code, stdin="5", language="c").stdout == "10\n"
        assert session.run("import os\nos.remove('main')").ok
        assert session.run(code, stdin="1", language="c").stdout == "2\n"  # another program ran: built again

    assert [run.build_requested for run in service.fake.program_runs() if run.build is not None] == [True, False, True]


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ in the image")
def test_a_binary_a_test_replaced_runs_in_no_later_test(service):
    """A program that renames a file over ``./main`` loses it with the reset, and the next test builds again."""
    with service.sandbox().open_session() as session:
        words = ["first", "plant", "after", "after"]
        results = list(session.run_batch(CPP_REPLACING_ITS_BINARY, words, timeout=10.0, language="cpp"))
    assert [result.stdout for result in results] == [f"ran {word}\n" for word in words], results


def test_program_runs_under_the_memory_limit(service):
    result = service.sandbox(memory_limit_mb=256, compile_memory_limit_mb=256).run(
        "x = bytearray(1024 * 1024 * 1024)\nprint('allocated')"
    )

    assert result.returncode not in (0, None) and "MemoryError" in result.stderr


def test_program_cannot_signal_the_runner(service):
    probe = "import os\ntry:\n    os.kill(os.getppid(), 9)\nexcept PermissionError:\n    print('refused')"

    result = service.sandbox().run(probe)

    assert result.ok and result.stdout == "refused\n"


def test_program_past_its_time_limit_is_a_timeout_verdict(service):
    start = time.monotonic()
    result = service.sandbox().run("import time; time.sleep(30)", timeout=1)

    assert result.timed_out and result.returncode is None and result.error is None
    assert time.monotonic() - start < 15


def test_waiting_for_a_slot_ends_with_an_error_naming_the_cap(service):
    sandbox = service.sandbox(max_concurrency=1, slot_timeout=0.2)
    with sandbox.open_session() as held:
        assert held.run("print(1)").ok

        waiting = sandbox.run("print(2)")

    assert waiting.error is not None and "max_concurrency=1" in waiting.error


@pytest.mark.parametrize("status", [502, 429])
def test_error_status_on_the_program_call_is_never_sent_again(service, status):
    """The service may answer 5xx after the runner started; a second send would run the program twice."""
    with service.sandbox(max_retries=3).open_session() as session:
        session.write_file("warm.txt", "")
        service.fake.faults[f"POST {service.process_path}"] = [status]
        result = session.run("print(1)")

    assert result.error is not None and f"HTTP {status}" in result.error
    assert len(service.fake.calls(service.process_path, "POST")) == 2  # one call for the file, one for the program


def test_exit_deletes_the_sandboxes_still_open(service):
    sandbox = service.sandbox()
    first, second = sandbox.open_session(), sandbox.open_session()
    first.run("print(1)")
    second.run("print(2)")

    service.module.close_live_executors()

    assert sorted(service.fake.deleted) == ["sbx-1", "sbx-2"] and sandbox not in service.module.live_executors


def test_interpreter_exit_deletes_the_sandboxes_still_open(service):
    backend = service.module.__name__
    program = (
        f"import sys\nimport {backend} as backend\n"
        "backend.SESSION_UIDS = range(int(sys.argv[2]), int(sys.argv[2]) + 1)\n"
        f"sandbox = backend.{service.executor.__name__}(api_url=sys.argv[1], backoff_factor=0)\n"
        "print(sandbox.open_session().run('print(1)').stdout, end='')\n"
    )
    uid = str(worker_session_uids()[0])
    done = subprocess.run(
        [sys.executable, "-c", program, service.fake.api_url, uid],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0 and done.stdout == "1\n", done
    assert service.fake.deleted == ["sbx-1"]


def test_exit_cleanup_sends_each_delete_once(service):
    sandbox = service.sandbox()
    sandbox.open_session().run("print(1)")
    service.fake.faults[f"DELETE {service.sandbox_path}"] = [503, 503]

    service.module.close_live_executors()

    assert len(service.fake.calls(service.sandbox_path, "DELETE")) == 1 and service.fake.deleted == []


def test_forked_child_exit_leaves_its_parents_sandboxes(service):
    sandbox = service.sandbox()
    with sandbox.open_session() as session:
        assert session.run("print(1)").ok
        child = os.fork()
        if child == 0:
            service.module.close_live_executors()  # what the child's atexit runs
            os._exit(0)
        os.waitpid(child, 0)

        assert service.fake.deleted == [] and session.run("print(2)").stdout == "2\n"


def test_failed_runner_upload_deletes_the_sandbox(service):
    service.fake.faults[service.runner_upload] = [400]
    sandbox = service.sandbox(max_concurrency=1)

    assert sandbox.run("print(1)").error is not None
    assert service.fake.deleted == ["sbx-1"]
    assert sandbox.slots.acquire(timeout=1)


def test_a_failed_create_frees_its_slot_while_the_session_stays_open(service):
    service.fake.faults[service.runner_upload] = [400]
    sandbox = service.sandbox(max_concurrency=1, slot_timeout=0.2)
    with sandbox.open_session() as failed:
        assert failed.run("print(1)").error is not None
        assert sandbox.run("print(2)").ok


def test_service_not_answering_is_an_error_and_not_rerun(service, monkeypatch):
    monkeypatch.setattr(runner_session, "EXCHANGE_OVERHEAD_SECONDS", 0.0)
    sb = service.sandbox(request_overhead=0.2, max_retries=3)
    with sb.open_session() as session:
        session.write_file("warm.txt", "")
        service.fake.delay[service.process_path] = 2.0
        result = session.run("print(1)", timeout=0.5)
        service.fake.delay.clear()

    assert result.error is not None and "timed out" in result.error and not result.timed_out
    assert len(service.fake.calls(service.process_path, "POST")) == 2  # one call for the file, one for the program
    assert service.fake.deleted == ["sbx-1"], "the sandbox that may still run the program is deleted, not forgotten"


def test_name_no_filesystem_takes_is_refused_before_a_sandbox_exists(service):
    name = "bad\0.txt"
    with service.sandbox().open_session() as session:
        assert "unsafe auxiliary file path" in session.run("print(1)", files={name: "x"}).error
        with pytest.raises(ValueError):
            session.write_file(name, "x")
        with pytest.raises(ValueError):
            session.read_file(name)
    assert service.fake.roots == {}


def test_missing_api_key_refused_at_construction(service, monkeypatch):
    monkeypatch.delenv(service.key_variable)

    with pytest.raises(ValueError, match=service.key_variable):
        service.executor()


@pytest.mark.parametrize("key", [f"{API_KEY}\n", f"{API_KEY}\r"])
def test_key_with_a_line_break_is_refused_at_construction_without_quoting_it(service, monkeypatch, key):
    monkeypatch.setenv(service.key_variable, key)

    with pytest.raises(ValueError, match=f"{service.key_variable} holds a line break") as refused:
        service.executor()

    assert API_KEY not in str(refused.value)


@pytest.mark.parametrize("env_type", ["code_contests", "swe"])
def test_closing_an_environment_closes_the_executor_it_built(service, env_type):
    kwargs = {"sandbox_backend": service.backend, "sandbox_options": {"api_url": service.fake.api_url}}
    env = build_environment(env_type, kwargs)
    with contextlib.ExitStack() as stack:
        stack.callback(env.sandbox.close)
        session = env.sandbox.open_session()
        assert session.run("print(1)").ok
        env.close()
        assert service.fake.deleted == ["sbx-1"] and env.sandbox not in service.module.live_executors


def test_api_key_never_logged(service, caplog):
    with caplog.at_level(logging.DEBUG):
        result = service.sandbox().run("print(1)")

    assert result.ok and not any(secret in caplog.text for secret in service.secrets)


def test_session_raises_once_a_deleted_sandbox_took_the_files_it_wrote(service):
    sandbox = service.sandbox(max_concurrency=1)
    with sandbox.open_session() as session:
        session.write_file("note.txt", "kept only while the sandbox lives")
        service.fake.deleted.append("sbx-1")
        assert "404" in session.run("print(1)").error

        with pytest.raises(SandboxInfraError, match="files this session wrote are gone"):
            session.list_files()
        assert "files this session wrote are gone" in session.run("print(2)").error
    assert sandbox.slots.acquire(timeout=1)


def test_factory_refuses_a_sandbox_url(service, monkeypatch):
    monkeypatch.setenv("HALO_SANDBOX_URL", "http://sandboxfusion:8080")

    with pytest.raises(ValueError, match=f"backend is {service.backend!r}, which takes none"):
        build_sandbox(backend=service.backend)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
