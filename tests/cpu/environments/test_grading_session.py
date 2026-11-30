#!/usr/bin/env python
"""Grading runs a submission's tests through one sandbox session's batch, so a compiled program is built once, a
compile failure grades the whole pool once, and no test runs before the last is judged."""

import errno
import logging
from types import SimpleNamespace

import pytest

from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.local import LocalSubprocessSandbox
from halo.environments.sandbox.results import SandboxResult
from halo.environments.tasks.coding import grading
from halo.environments.tasks.coding.grading import GradingSpec, grade_solution, run_solution_against_tests

_TESTS = [{"input": f"{i}\n", "output": "ok\n"} for i in range(3)]
_OK = SandboxResult(stdout="ok\n", returncode=0)


class _Session(SandboxSession):
    def __init__(self, owner, result):
        self.owner, self.result, self.runs, self.closed, self.resets = owner, result, [], False, 0

    def run(self, code, *, stdin="", timeout=15.0, language="python", files=None):
        self.runs.append((language, stdin))
        return self.result

    def reset_to_prepared(self):
        self.resets += 1

    def write_file(self, path, content):  # pragma: no cover
        raise NotImplementedError

    def read_file(self, path):  # pragma: no cover
        raise NotImplementedError

    def list_files(self):  # pragma: no cover
        raise NotImplementedError

    def close(self):
        self.closed = True


class _SessionSandbox(SandboxExecutor):
    """Counts the sessions it opens and the one-shot runs it is asked for."""

    def __init__(self, result=_OK, sessions=True):
        self.result, self.sessions, self.opened, self.one_shot = result, sessions, [], 0

    def open_session(self):
        if not self.sessions:
            raise NotImplementedError
        session = _Session(self, self.result)
        self.opened.append(session)
        return session

    def run(self, code, *, stdin="", timeout=15.0, language="python", files=None):
        self.one_shot += 1
        return self.result


class _DeniedSession(_Session):
    """Fails at ``stage`` with a host-side exception whose text quotes a name the program chose."""

    def __init__(self, stage):
        super().__init__(None, _OK)
        self.stage = stage

    def _deny(self, stage):
        if stage == self.stage:
            raise PermissionError(errno.EACCES, "Permission denied", "/tmp/work/HIDDEN-4217")

    def run(self, code, **kwargs):
        self._deny("run")
        return super().run(code, **kwargs)

    def reset_to_prepared(self):
        self._deny("reset")


class _DeniedSandbox(_SessionSandbox):
    def __init__(self, stage):
        super().__init__()
        self.stage = stage

    def open_session(self):
        session = _DeniedSession(self.stage)
        self.opened.append(session)
        return session


class _BatchSession(_Session):
    """Serves :meth:`run_batch` itself, as a backend running every test from one launch does: records each stdin it
    was asked to run and whether the grade closed the batch."""

    def __init__(self, results):
        super().__init__(None, None)
        self.results, self.served, self.batch_closed = results, [], False

    def run_batch(self, code, stdins, *, timeout=15.0, language="python"):
        try:
            for stdin, result in zip(stdins, self.results, strict=False):
                self.served.append(stdin)
                yield result
        finally:
            self.batch_closed = True


class _BatchSandbox(_SessionSandbox):
    def __init__(self, results):
        super().__init__()
        self.results = results

    def open_session(self):
        session = _BatchSession(self.results)
        self.opened.append(session)
        return session


_FAIL = SandboxResult(stdout="no\n", returncode=0)


def test_a_grade_asks_for_no_test_after_its_first_failure_and_closes_the_batch():
    sandbox = _BatchSandbox([_OK, _FAIL, _OK])
    grade = run_solution_against_tests("code", _TESTS, sandbox=sandbox, stop_on_first_failure=True)
    assert (grade.passed, grade.graded) == (1, 2), grade.details
    (session,) = sandbox.opened
    assert session.served == ["0\n", "1\n"], "a test past the first failure was run"
    assert session.batch_closed and session.closed and session.runs == []


def test_a_grade_asks_for_no_test_past_its_budget(monkeypatch):
    """The deadline is read before each test after the first; the clock reads 1, 2, 3 s there."""
    ticks = iter(range(10))
    monkeypatch.setattr(grading, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    sandbox = _BatchSandbox([_OK] * 5)
    tests = [{"input": f"{i}\n", "output": "ok\n"} for i in range(5)]
    grade = run_solution_against_tests("code", tests, sandbox=sandbox, max_grading_seconds=2.5)
    assert grade.budget_hit and (grade.passed, grade.graded) == (3, 3), grade.details
    assert sandbox.opened[0].served == ["0\n", "1\n", "2\n"]
    assert sandbox.opened[0].batch_closed


def test_a_grade_runs_every_test_through_one_session_and_closes_it():
    sandbox = _SessionSandbox()
    grade = run_solution_against_tests("code", _TESTS, sandbox=sandbox, language="cpp")
    assert grade.passed == 3 and sandbox.one_shot == 0
    assert len(sandbox.opened) == 1
    (session,) = sandbox.opened
    assert session.runs == [("cpp", "0\n"), ("cpp", "1\n"), ("cpp", "2\n")]
    assert session.resets == 3, "the session is reset to its prepared state after every test"
    assert session.closed


@pytest.mark.parametrize("stage", ["run", "reset"])
def test_a_host_fault_shows_its_class_alone_under_outcome(stage, caplog):
    grade = run_solution_against_tests("code", _TESTS[:1], sandbox=_DeniedSandbox(stage))
    assert grade.infra_errors == 1
    assert grade.details.splitlines()[1:] == ["Test 1: ERROR -- grading infrastructure failure, not your program"], (
        grade.details
    )
    assert "HIDDEN-4217" in caplog.text, "the log keeps what the verdict leaves out"
    full = run_solution_against_tests("code", _TESTS[:1], sandbox=_DeniedSandbox(stage), verdict_detail="full")
    assert "HIDDEN-4217" in full.details


def test_no_test_runs_after_a_failed_reset():
    """A failed reset leaves the last run's files for the next: every later test takes its error unrun."""
    sandbox = _DeniedSandbox("reset")
    grade = run_solution_against_tests("code", _TESTS, sandbox=sandbox)
    assert grade.infra_errors == len(_TESTS) and grade.passed == 0, grade.details
    (session,) = sandbox.opened
    assert len(session.runs) == 1, session.runs


def test_garbage_output_is_a_wrong_answer_not_an_infra_error():
    program = "import sys\nsys.stdout.buffer.write(b'\\x80\\x80\\n')"
    grade = run_solution_against_tests(program, [{"input": "", "output": "ok\n"}], sandbox=LocalSubprocessSandbox())
    assert (grade.passed, grade.infra_errors, grade.ran_ok) == (0, 0, 1), grade.details
    assert "FAIL" in grade.details and "ERROR" not in grade.details


def test_tests_of_one_grade_cannot_see_each_others_files():
    """A program that leaves a file behind in one test must not find it in the next: the session reuses
    the build, never the run's leftovers, so a grade matches a per-test fresh directory."""
    program = "import os\nprint('seen' if os.path.exists('marker') else 'fresh')\nopen('marker', 'w').write('x')\n"
    tests = [{"input": "", "output": "fresh\n"}] * 3
    grade = run_solution_against_tests(program, tests, sandbox=LocalSubprocessSandbox(), language="python")
    assert grade.passed == 3, grade.details


def test_an_executor_without_sessions_grades_one_shot_without_a_warning(caplog):
    sandbox = _SessionSandbox(sessions=False)
    with caplog.at_level(logging.WARNING, logger="halo.environments.tasks.coding.grading"):
        grade = run_solution_against_tests("code", _TESTS, sandbox=sandbox)
    assert grade.passed == 3 and sandbox.one_shot == 3
    assert caplog.records == []


def test_a_compile_failure_grades_the_whole_pool_once():
    failure = SandboxResult(compile_failed=True, returncode=1, stderr="main.cpp:1:11: error: expected ';'")
    sandbox = _SessionSandbox(result=failure)
    grade = run_solution_against_tests("code", _TESTS, sandbox=sandbox, language="cpp", verdict_detail="full")
    assert (grade.passed, grade.total, grade.ran_ok, grade.graded, grade.infra_errors) == (0, 3, 0, 3, 0)
    assert not grade.budget_hit
    assert "COMPILATION ERROR (every test fails)" in grade.details
    assert "expected ';'" in grade.details
    assert "RUNTIME ERROR" not in grade.details
    assert len(sandbox.opened[0].runs) == 1, "no further test runs a source that never built"


def test_grade_solution_passes_the_call_language_and_falls_back_to_the_contract():
    sandbox = _SessionSandbox()
    spec = GradingSpec(sandbox=sandbox, language="python")
    grade_solution("code", _TESTS[:1], spec)
    grade_solution("code", _TESTS[:1], spec, language="cpp")
    assert [session.runs[0][0] for session in sandbox.opened] == ["python", "cpp"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
