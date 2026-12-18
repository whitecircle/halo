#!/usr/bin/env python
"""A sandbox fault is booked by its class. An infrastructure fault (:class:`SandboxInfraError`) is unpriced and
voids the episode; a sandbox the program broke (:class:`SandboxAgentFault`) is the policy's and stays in the
baseline; nothing the program controls may read as infra."""

import asyncio
import dataclasses
import errno
import json
import logging
import os
import pathlib
import resource
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time

import pytest
import torch

from halo.environments.episodes.episode_keys import (
    EPISODE_INVALID_REASON_KEY,
    REWARD_COMPONENTS_KEY,
    SANDBOX_FAULT_INFRA,
    SANDBOX_FAULT_KEY,
)
from halo.environments.episodes.episode_scoring import REWARD_PENDING_KEY
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment, NativeToolUseEnvironment
from halo.environments.protocols.react import ReActEnvironment
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.environments.sandbox.bubblewrap import BubblewrapSandbox
from halo.environments.sandbox.limits import LOCAL_FSIZE_LIMIT, TAMPERED_WORKDIR_RETURNCODE
from halo.environments.sandbox.local import LocalSubprocessSandbox
from halo.environments.sandbox.remote import RemoteSandbox
from halo.environments.sandbox.repl import format_sandbox_repl_output
from halo.environments.sandbox.results import SandboxAgentFault, SandboxInfraError, SandboxResult, run_reporting_faults
from halo.environments.sandbox.workspace import Workspace, grant_owner
from halo.environments.tasks.coding.code_contests import CodeContestsEnvironment
from halo.environments.tasks.coding.grading import GradingSpec, grade_solution, run_solution_against_tests
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from halo.environments.tools.toolsets import build_session_code_tools
from halo.rewards import composer as scorers_module
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import JudgeTerm
from halo.trainers.grpo.environmental.step_batch import rollout_valid_mask
from halo.trainers.grpo.objective.advantages import group_relative_advantages
from tests.common.code_contests import (
    CPP_LEAVING_A_MARKER,
    INPUT_COLLISION_REFUSAL,
    INPUT_MADE_A_DIRECTORY,
    READS_THEN_CHANGES_X,
    REMOVED_INPUT_DIRECTORIES,
    REMOVES_A,
    REPLACED_INPUTS,
    RecordingSandboxSession,
    StubSandbox,
)
from tests.common.repo import REPO_ROOT

_TOOL_ERROR_PENALTY = 0.1
_REMOVE_OWN_WORKDIR = "import os, shutil\nprint('hello')\nshutil.rmtree(os.getcwd())\n"
_HOST_OPEN_TIMEOUT_S = 10.0


def _replace_own_workdir(target) -> str:
    """A program that replaces its working directory with a link to ``target``."""
    return (
        "import os, shutil\nworkdir = os.getcwd()\nos.chdir('/')\nshutil.rmtree(workdir)\n"
        f"os.symlink({str(target)!r}, workdir)\n"
    )


def _registry() -> NativeToolRegistry:
    """``run`` raises the fault its ``mode`` argument names, or answers ``ok``."""

    def run(mode: str) -> str:
        if mode == "infra":
            raise SandboxInfraError("sandbox backend failure: 503")
        if mode == "agent":
            raise SandboxAgentFault("the program removed its working directory")
        if mode == "crash":
            raise RuntimeError("tool bug")
        return "ok"

    registry = NativeToolRegistry()
    registry.register(
        NativeTool(name="run", description="Run.", parameters=[ToolParameter("mode", "string", "")], handler=run)
    )
    return registry


def _knobs() -> dict:
    return {"tool_success_reward": 0.0, "tool_error_penalty": _TOOL_ERROR_PENALTY}


def _call(mode: str, call_id: str = "c1") -> dict:
    return {"id": call_id, "function": {"name": "run", "arguments": json.dumps({"mode": mode})}}


def _native_episode(*modes: str, cls=NativeToolUseEnvironment):
    """One turn calling ``run`` once per mode; the trajectory after it."""
    env = cls(tool_registry=_registry(), **_knobs())
    ids, _ = env.reset(["task"], [{"answer": "4"}])
    context = {"answer": "4", "tool_calls": [_call(mode, f"c{i}") for i, mode in enumerate(modes)]}
    if cls is AsyncNativeToolUseEnvironment:
        step = asyncio.run(env.step_async(ids, ["calling"], [context]))[0]
    else:
        step = env.step(ids, ["calling"], [context])[0]
    return step, env


def _react_episode(mode: str):
    env = ReActEnvironment(tool_registry=_registry(), thought_reward=0.0, no_thought_penalty=0.0, **_knobs())
    ids, _ = env.reset(["task"], [{"answer": "4"}])
    return env.step(ids, [f'Thought: go\nAction: run(mode="{mode}")'], [{}])[0], env


@pytest.mark.parametrize("cls", [NativeToolUseEnvironment, AsyncNativeToolUseEnvironment])
def test_infra_fault_ends_the_episode_unpriced_and_out_of_the_baseline(cls):
    step, env = _native_episode("infra", cls=cls)
    traj = step.trajectory
    assert step.done and not traj.truncated and not traj.info["completed"]
    assert traj.episode_invalid
    assert "503" in traj.info[EPISODE_INVALID_REASON_KEY]
    assert traj.total_reward == pytest.approx(0.0), "the backend's outage must not be priced as the policy's"
    assert traj.info["successful_tool_calls"] == 0
    metrics = env.rollout_metrics(traj)
    assert (metrics["episode/sandbox_infra_fault"], metrics["episode/sandbox_agent_fault"]) == (1.0, 0.0)


@pytest.mark.parametrize("cls", [NativeToolUseEnvironment, AsyncNativeToolUseEnvironment])
def test_agent_fault_ends_the_episode_failed_and_priced_in_the_baseline(cls):
    step, env = _native_episode("agent", cls=cls)
    traj = step.trajectory
    assert step.done and not traj.truncated and not traj.info["completed"]
    assert not traj.episode_invalid, "the policy's own fault must stay in the baseline"
    assert traj.total_reward == pytest.approx(-_TOOL_ERROR_PENALTY)
    metrics = env.rollout_metrics(traj)
    assert (metrics["episode/sandbox_infra_fault"], metrics["episode/sandbox_agent_fault"]) == (0.0, 1.0)


def test_each_agent_faulted_call_is_a_failed_call_and_infra_dominates_a_mixed_turn():
    agent_twice, _ = _native_episode("agent", "agent")
    assert agent_twice.done and agent_twice.trajectory.total_reward == pytest.approx(-2 * _TOOL_ERROR_PENALTY)
    for order in (("agent", "infra"), ("infra", "agent")):
        mixed, _ = _native_episode(*order)
        assert mixed.done and mixed.trajectory.episode_invalid
        assert mixed.trajectory.info[SANDBOX_FAULT_KEY] == SANDBOX_FAULT_INFRA, order


@pytest.mark.parametrize("cls", [NativeToolUseEnvironment, AsyncNativeToolUseEnvironment])
@pytest.mark.parametrize("mode", ["infra", "agent", "crash"])
def test_a_fault_or_a_broken_tool_never_flags_its_turn_rejected(mode, cls):
    """Only a refused or unknown call flags a turn untrainable: a sandbox fault is booked by its
    class and a tool that raised failed for real, so the turn keeps its training signal."""
    step, _ = _native_episode(mode, cls=cls)
    assert [m.calls_rejected for m in step.trajectory.messages if m.role == "assistant"] == [False]


def test_an_ordinary_raising_tool_stays_a_priced_tool_error():
    step, env = _native_episode("crash")
    assert not step.done and not step.trajectory.episode_invalid
    assert step.trajectory.total_reward == pytest.approx(-_TOOL_ERROR_PENALTY)
    metrics = env.rollout_metrics(step.trajectory)
    assert (metrics["episode/sandbox_infra_fault"], metrics["episode/sandbox_agent_fault"]) == (0.0, 0.0)


@pytest.mark.parametrize("cls", [NativeToolUseEnvironment, AsyncNativeToolUseEnvironment])
def test_a_typed_sandbox_fault_logs_no_tool_traceback(cls, caplog):
    """A sandbox fault is booked by its class, not reported as a tool that broke: the traceback the
    protocol logs for any other raising tool stays off it."""
    caplog.set_level(logging.DEBUG)
    for mode in ("infra", "agent"):
        _native_episode(mode, cls=cls)
    assert not [record for record in caplog.records if record.exc_info]
    _native_episode("crash", cls=cls)
    assert [record for record in caplog.records if record.exc_info], "a tool that broke keeps its traceback"


def test_react_books_the_faults_the_same_way():
    infra, _ = _react_episode("infra")
    assert infra.done and infra.trajectory.episode_invalid and infra.trajectory.total_reward == pytest.approx(0.0)
    agent, _ = _react_episode("agent")
    assert agent.done and not agent.trajectory.episode_invalid
    assert agent.trajectory.total_reward == pytest.approx(-_TOOL_ERROR_PENALTY)


class _ScratchpadOutage(StubSandbox):
    """Grades every submission cleanly and loses each scratchpad run to the backend."""

    def run(self, code, *, stdin="", timeout=15.0, language="python", files=None):
        return SandboxResult(error="backend down") if "scratch" in code else super().run(code)


def test_a_turn_that_spends_the_last_submission_and_faults_ends_uncompleted():
    env = CodeContestsEnvironment(sandbox=_ScratchpadOutage(), max_submissions=1, **_knobs())
    context = {"answer": {"tests": [{"input": "", "output": "X"}]}}
    ids, _ = env.reset(["solve it"], [context])
    calls = [
        {"id": "s", "function": {"name": "submit_solution", "arguments": json.dumps({"code": "print('X')"})}},
        {"id": "r", "function": {"name": "python_repl", "arguments": json.dumps({"code": "# scratch"})}},
    ]
    step = env.step(ids, ["both"], [{**context, "tool_calls": calls}])[0]
    assert step.done and step.trajectory.info[SANDBOX_FAULT_KEY] == SANDBOX_FAULT_INFRA
    assert not step.trajectory.info["completed"], "a fault-ended episode is uncompleted"


@pytest.mark.parametrize("mode", ["infra", "agent"])
def test_a_fault_ended_episode_is_never_sent_to_a_scorer(mode, monkeypatch):
    """A judge verdict on a crashed fragment would be paid for and taught; on an outage, paid for a
    row the trainer drops anyway."""
    built = []

    class _Judge(Scorer):
        def __init__(self, term):
            super().__init__(term)
            built.append(self)

        async def score_one(self, sample):
            return ScoreResult(1.0)

        async def verify(self):
            pass

    monkeypatch.setitem(scorers_module.SCORERS, JudgeTerm, _Judge)
    judge = {"source": "judge", "name": "quality", "requirements": [{"name": "done", "description": "Done."}]}
    env = NativeToolUseEnvironment(
        tool_registry=_registry(), reward_terms=[{"source": "environment"}, judge], **_knobs()
    )
    ids, _ = env.reset(["task"], [{"answer": "4"}])
    step = env.step(ids, ["calling"], [{"answer": "4", "tool_calls": [_call(mode)]}])[0]
    assert step.done and REWARD_PENDING_KEY not in step.trajectory.info
    env.settle(ids)
    assert built == [], "no scorer may be built for a fault-ended episode"
    assert step.trajectory.info[REWARD_COMPONENTS_KEY]["reward/quality"] == 0.0
    assert "episode/reward_scored" not in env.rollout_metrics(step.trajectory), "nothing was scored"


def test_the_trainer_trains_on_the_repercussion_and_drops_the_outage():
    """The classes land where the trainer already reads them: an infra-faulted row leaves the group
    baseline, an agent-faulted one stays in it, scored against its siblings."""
    rows = []
    for mode in ("ok", "ok", "agent", "infra"):
        step, env = _native_episode(mode)
        if not step.done:
            step = env.step([step.trajectory.info["episode_id"]], ["4"], [{"answer": "4"}])[0]
        assert step.done
        rows.append(
            RolloutResult(prompt="task", trajectory=step.trajectory, total_reward=step.trajectory.total_reward)
        )
    valid = rollout_valid_mask(rows, torch.device("cpu"))
    assert valid.tolist() == [True, True, True, False]
    rewards = torch.tensor([r.total_reward for r in rows])
    assert rewards.tolist() == pytest.approx([1.0, 1.0, -_TOOL_ERROR_PENALTY, 0.0])
    advantages = group_relative_advantages(rewards, 4, "none", valid_mask=valid)
    assert advantages[2] < 0, "below solving siblings, the agent-caused crash trains with a negative advantage"
    baseline = rewards[:3].mean()
    assert advantages[0].item() == pytest.approx((rewards[0] - baseline).item()), "the outage is out of the mean"


def test_the_repl_raises_each_fault_class_by_the_result():
    with pytest.raises(SandboxInfraError):
        format_sandbox_repl_output(SandboxResult(error="remote sandbox error: 503"), timeout=5)
    with pytest.raises(SandboxAgentFault):
        format_sandbox_repl_output(
            SandboxResult(stderr="x", returncode=TAMPERED_WORKDIR_RETURNCODE, agent_fault="x"), timeout=5
        )
    assert not issubclass(SandboxAgentFault, SandboxInfraError) and not issubclass(
        SandboxInfraError, SandboxAgentFault
    )


def test_remote_failed_run_is_the_programs_verdict():
    """SandboxFusion answers ``Failed`` for any non-zero exit: a runtime error of the program. A ``Failed`` body
    naming no step, and a ``SandboxError``, stay the service's."""
    payload = {
        "status": "Failed",
        "message": "",
        "run_result": {"status": "Finished", "stdout": "", "stderr": "ZeroDivisionError", "return_code": 1},
    }
    result = RemoteSandbox("http://sandbox:8080", session=RecordingSandboxSession(payload)).run("1/0")
    assert result.error is None and result.returncode == 1 and not result.ok
    assert format_sandbox_repl_output(result, timeout=5) == "Error: ZeroDivisionError"
    contradictory = {"status": "Failed", "run_result": {"status": "Finished", "stdout": "1", "return_code": 0}}
    assert (
        RemoteSandbox("http://sandbox:8080", session=RecordingSandboxSession(contradictory)).run("print(1)").error
        == "Failed"
    )
    down = RemoteSandbox(
        "http://sandbox:8080", session=RecordingSandboxSession({"status": "SandboxError", "message": "oom"})
    )
    assert down.run("print(1)").error == "oom"


class _CompileTimesOut(LocalSubprocessSandbox):
    """Every launch reports its wall-clock limit hit, as an ``#include`` bomb's build does."""

    @staticmethod
    def _run_in_new_session(argv, *, stdin, timeout, cwd, env):
        return "", "", -9, True


def test_a_build_past_the_compile_limit_is_a_compile_verdict():
    with _CompileTimesOut(compile_timeout=1.0).open_session() as session:
        result = session.run("#include </dev/zero>", language="cpp")
    assert result.error is None and result.compile_failed and not result.ok
    assert (
        format_sandbox_repl_output(result, timeout=5) == "Error: compilation failed\ncompilation timed out after 1 s"
    )


def test_the_run_step_file_size_limit_is_the_documented_one():
    result = LocalSubprocessSandbox().run("import resource\nprint(resource.getrlimit(resource.RLIMIT_FSIZE)[0])")
    assert result.ok and int(result.stdout) == LOCAL_FSIZE_LIMIT


def test_an_output_flood_is_the_programs_failure_at_the_file_size_limit():
    """Output is captured in files under the child's ``RLIMIT_FSIZE``, so a flood ends as the program's failure and
    not as gigabytes of host memory."""
    chunks = LOCAL_FSIZE_LIMIT // (1 << 20) + 16
    flood = f"import sys\nchunk = 'x' * (1 << 20)\nfor _ in range({chunks}):\n    sys.stdout.write(chunk)\n"
    result = LocalSubprocessSandbox().run(flood, timeout=60)
    assert result.error is None and not result.timed_out
    assert result.returncode != 0 and "File too large" in result.stderr, "the flood must fail at the limit"
    assert len(result.stdout) == LOCAL_FSIZE_LIMIT, "the capture holds the output up to the limit"


def _executor(backend: str):
    if backend == "local":
        return LocalSubprocessSandbox()
    try:
        return BubblewrapSandbox()
    except RuntimeError as exc:
        pytest.skip(f"bubblewrap cannot sandbox here: {exc}")


@pytest.mark.parametrize("backend", ["local", "bubblewrap"])
def test_a_lone_surrogate_in_submitted_code_is_graded_not_voided(backend):
    """What UTF-8 cannot carry in the program's source is replaced, as in its stdin, so writing it can
    never fail into an infra error the policy controls."""
    tests = [{"input": "", "output": "ok"}]
    grade = run_solution_against_tests("print('ok')  # \ud83d\n", tests, sandbox=_executor(backend))
    assert grade.infra_errors == 0 and grade.passed == 1, grade.details


def test_a_remote_payload_carries_no_lone_surrogate():
    service = RecordingSandboxSession()
    RemoteSandbox("http://sandbox:8080", session=service).run(
        "print(1)  # \ud83d", stdin="a\ud83d", files={"h.py": "\ud83d"}
    )
    sent = service.posts[-1].payload
    assert (sent["code"], sent["stdin"], sent["files"]["h.py"]) == ("print(1)  # ?", "a?", "?")


_CHECKER_WANTS_EMPTY_INPUT = (
    "import sys\n"
    "given = open(sys.argv[1]).read()\n"
    "produced = open(sys.argv[3]).read().split()\n"
    "print(1 if given == '' and produced == ['ok'] else 0)\n"
)


def test_a_null_test_input_reaches_a_checker_as_an_empty_input():
    spec = GradingSpec(sandbox=LocalSubprocessSandbox())
    grade = grade_solution("print('ok')", [{"input": None, "output": "ok"}], spec, checker=_CHECKER_WANTS_EMPTY_INPUT)
    assert grade.infra_errors == 0 and grade.passed == 1, grade.details


@pytest.mark.parametrize(
    ("path", "reason"),
    [("a\ud83d.py", "not valid UTF-8"), ("", "unsafe"), (".", "unsafe"), ("..", "unsafe"), ("/abs", "unsafe")]
    + [("a\0.py", "unsafe")]
    + [("../up.py", "unsafe"), ("sub/../../up.py", "unsafe")],
)
@pytest.mark.parametrize("backend", ["local", "remote"])
def test_a_session_path_no_backend_can_take_is_refused_as_an_argument(backend, path, reason):
    """A priced tool error on every backend, never a name the backend fails on (an infra error)."""
    service = RecordingSandboxSession()
    if backend == "local":
        session = LocalSubprocessSandbox().open_session()
    else:
        session = RemoteSandbox("http://sandbox:8080", session=service).open_session()
    with session:
        for operation in (lambda: session.write_file(path, "x"), lambda: session.read_file(path)):
            with pytest.raises(ValueError, match=reason):
                operation()
        session.write_file("ok.py", "x")
        assert session.run("print(1)").error is None
    if backend == "remote":
        assert [list(post.payload["files"]) for post in service.posts] == [["ok.py"]], "no refused name is sent"


def test_a_removed_working_directory_is_recreated_not_a_fault():
    with LocalSubprocessSandbox().open_session() as session:
        session.write_file("notes.txt", "x")
        removed = session.run(_REMOVE_OWN_WORKDIR)
        assert removed.ok and removed.agent_fault is None and removed.stdout.strip() == "hello"
        session.reset_to_prepared()
        again = session.run("print(1)")
        assert again.ok and again.stdout.strip() == "1"
        assert session.read_file("notes.txt") is None, "the program's own removal takes its files with it"


def test_a_replaced_working_directory_is_an_agent_fault_and_never_followed(tmp_path):
    host = tmp_path / "host"
    host.mkdir()
    (host / "keep.txt").write_text("host data")
    session = LocalSubprocessSandbox().open_session()
    result = session.run(_replace_own_workdir(host))
    assert result.agent_fault and "replaced" in result.agent_fault and result.error is None
    assert result.returncode == TAMPERED_WORKDIR_RETURNCODE and not result.ok
    assert session.run("print(1)").agent_fault
    assert sorted(os.listdir(host)) == ["keep.txt"], "a broken session never writes into the replaced path"
    session.reset_to_prepared()
    assert (host / "keep.txt").read_text() == "host data", "reset must not delete through the link"
    for operation in (lambda: session.read_file("keep.txt"), session.list_files, lambda: session.write_file("a", "")):
        with pytest.raises(SandboxAgentFault):
            operation()
    session.close()
    assert not os.path.lexists(session.workdir), "close removes the link the program left in its place"
    assert (host / "keep.txt").read_text() == "host data"


def _completes_promptly(fn) -> bool:
    """Whether ``fn`` returns within the host-open bound (a daemon thread, so a hang cannot wedge pytest)."""
    worker = threading.Thread(target=fn, daemon=True)
    worker.start()
    worker.join(_HOST_OPEN_TIMEOUT_S)
    return not worker.is_alive()


# Takes back the owner's access to everything it wrote and to what the host prepared.
_LOCK_THE_WORKDIR = (
    "import os\n"
    "os.makedirs('sub/deeper', exist_ok=True)\n"
    "open('sub/deeper/kept.txt', 'w').close()\n"
    "open('left.txt', 'w').close()\n"
    "os.chmod('sub/deeper/kept.txt', 0o000)\n"
    "os.chmod('sub/deeper', 0o500)\n"
    "os.chmod('sub', 0o000)\n"
    "os.chmod('main.py', 0o000)\n"
    "os.chmod('.', 0o500)\n"
    "print('wrong')\n"
)
# Grades the locking program, then drives one session through the two host steps that must give the
# owner its access back first: a reset (else the lock keeps the program's files) and the source write of the
# next run (else it cannot write its source).
_GRADE_AND_REPORT = f"""
import json, os, tempfile
from halo.environments.tasks.coding.grading import run_solution_against_tests
from halo.environments.sandbox.local import LocalSubprocessSandbox
tempfile.tempdir = tempfile.mkdtemp()
tests = [{{"input": "", "output": "right"}}] * 3
sandbox = LocalSubprocessSandbox()
grade = run_solution_against_tests({_LOCK_THE_WORKDIR!r}, tests, sandbox=sandbox)
with sandbox.open_session() as session:
    session.run({_LOCK_THE_WORKDIR!r})
    session.reset_to_prepared()
    after_reset = sorted(os.listdir(session.workdir))
    session.run({_LOCK_THE_WORKDIR!r})
    rerun = session.run("print(1)")
report = {{
    "uid": os.getuid(),
    "grade": grade._asdict(),
    "after_reset": after_reset,
    "rerun": [rerun.returncode, rerun.stdout.strip()],
    "left": os.listdir(tempfile.tempdir),
}}
print(json.dumps(report))
"""
# The uid a grader that is not root runs the program as, when the suite itself runs as root.
_UNPRIVILEGED_UID = "65534"


def _readable_by_others(root: pathlib.Path) -> bool:
    """Whether a uid that owns nothing on the host can import the toolkit from ``root``."""
    listable = stat.S_IROTH | stat.S_IXOTH
    return root.stat().st_mode & listable == listable and all(p.stat().st_mode & stat.S_IXOTH for p in root.parents)


def test_a_program_that_locks_its_workdir_gets_a_verdict_not_an_infra_error():
    """Graded by a user that is not root, which the program shares: every test is judged, its
    working directory is removed at the end, and nothing it locked reads as a grading outage."""
    command = [sys.executable, "-c", _GRADE_AND_REPORT]
    env = {**os.environ, "HOME": "/tmp"}
    if os.geteuid() == 0:
        if shutil.which("setpriv") is None:
            pytest.skip("running as root without setpriv to drop to an unprivileged uid")
        if not _readable_by_others(REPO_ROOT):
            pytest.skip(f"uid {_UNPRIVILEGED_UID} cannot read the checkout at {REPO_ROOT}")
        command = [
            "setpriv",
            f"--reuid={_UNPRIVILEGED_UID}",
            f"--regid={_UNPRIVILEGED_UID}",
            "--clear-groups",
            *command,
        ]
        # Importing torch latches its compile cache dir, under the suite's temp dir, into the environment; that dir
        # may be private to root, so the dropped uid derives its own.
        env.pop("TORCHINDUCTOR_CACHE_DIR", None)
    proc = subprocess.run(command, capture_output=True, text=True, cwd=REPO_ROOT, check=False, env=env)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout.splitlines()[-1])
    assert report["uid"] != 0
    grade = report["grade"]
    assert (grade["graded"], grade["infra_errors"], grade["passed"]) == (3, 0, 0), grade["details"]
    assert "Tests 1, 2, 3: FAIL" in grade["details"], "each test judges the program's own output"
    assert "tampered" not in grade["details"] and "ERROR --" not in grade["details"], grade["details"]
    assert report["after_reset"] == [], "the reset removes what the program locked, its source too, which it changed"
    assert report["rerun"] == [0, "1"], "the next run writes over the lock"
    assert report["left"] == [], "the session removes the working directory the program locked"


_NEST_PAST_THE_RECURSION_LIMIT = (
    "import os\nfor _ in range(1100):\n    os.mkdir('d')\n    os.chdir('d')\nprint('right')\n"
)


@pytest.mark.parametrize("backend", ["local", "bubblewrap"])
def test_a_tree_nested_past_the_recursion_limit_is_graded_and_removed(backend, monkeypatch):
    """The reset between tests and the removal after the grade walk the program's tree without
    recursion, so nesting it deep is judged like any program, never a host error that voids the grade."""
    # Under the system temp dir, searchable by the jail's root as pytest's private tmp_path is not.
    base = tempfile.mkdtemp()
    os.chmod(base, 0o711)
    monkeypatch.setattr(tempfile, "tempdir", base)
    try:
        tests = [{"input": "", "output": "right"}, {"input": "", "output": "wrong"}]
        grade = run_solution_against_tests(_NEST_PAST_THE_RECURSION_LIMIT, tests, sandbox=_executor(backend))
        assert (grade.graded, grade.infra_errors, grade.passed) == (2, 0, 1), grade.details
        assert "Test 2: FAIL" in grade.details, grade.details
        assert os.listdir(base) == [], "the nested working directory is removed"
    finally:
        shutil.rmtree(base, ignore_errors=True)


_LONG_NAME = "d" * 240
# Prints how deep the chain of _LONG_NAME reaches; on "nest", nests it 18 levels deeper by relative names, past the
# PATH_MAX of any absolute path.
_NEST_PAST_PATH_MAX = (
    f"import os, sys\nname = {_LONG_NAME!r}\ndepth = 0\n"
    "while os.path.isdir(name):\n    os.chdir(name)\n    depth += 1\n"
    "if sys.stdin.read() == 'nest':\n    for _ in range(18):\n        os.mkdir(name)\n        os.chdir(name)\n"
    "print(depth)\n"
)


@pytest.mark.parametrize("backend", ["local", "bubblewrap"])
def test_a_tree_nested_past_path_max_breaks_no_later_turn(backend, monkeypatch):
    """The next turn's prepare records a tree whose deepest entries no absolute path reaches, and a reset lists it:
    an entry neither can stat is left unprepared and the reset removes it, never an error out of a later turn."""
    base = tempfile.mkdtemp()
    os.chmod(base, 0o711)
    monkeypatch.setattr(tempfile, "tempdir", base)
    try:
        with _executor(backend).open_session() as session:
            assert session.run(_NEST_PAST_PATH_MAX, stdin="nest").stdout == "0\n"
            assert session.run(_NEST_PAST_PATH_MAX).stdout == "18\n"
            session.reset_to_prepared()
            kept = session.run(_NEST_PAST_PATH_MAX)
            assert kept.ok, kept
            deepest = os.path.join(session.workdir, *[_LONG_NAME] * int(kept.stdout))
            assert os.path.isdir(deepest), "the reset removes every level no absolute path reaches"
        assert os.listdir(base) == [], "the nested working directory is removed"
    finally:
        shutil.rmtree(base, ignore_errors=True)


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
@pytest.mark.parametrize(
    ("faulted_records", "expected"),
    [(3, ["host fault"] * 3), (1, ["host fault", "two clean\n", "three clean\n"])],
)
@pytest.mark.parametrize(("call", "name"), [("lstat", "earlier"), ("lstat", "."), ("scandir", ".")])
@pytest.mark.parametrize("backend", ["local", "bubblewrap"])
def test_a_host_fault_in_the_record_fails_the_test_as_infra(
    backend, call, name, faulted_records, expected, monkeypatch
):
    """An I/O error while a prepare records its tree, on what an earlier turn left or on the working directory's own
    entry (lstat), or listing that directory (scandir), is the host's, not a program's leftover: its test is a backend
    error and the session keeps neither its build nor an earlier prepare's record, so no later test runs a binary the
    reset removed (exit 127) or starts from what an earlier test left, and no reset removes what an earlier turn left."""
    real = getattr(os, call)
    faults_left = faulted_records
    with _executor(backend).open_session() as session:
        assert session.run("open('earlier', 'w').close()").ok
        target = os.path.normpath(os.path.join(session.workdir, name))

        def faulty(path, *args, **kwargs):
            nonlocal faults_left
            # Only the record's own call: through _prepared_entry, or os.walk's listing.
            if faults_left and path == target and sys._getframe(1).f_code.co_name in ("_prepared_entry", "walk"):
                faults_left -= 1
                raise OSError(errno.EIO, os.strerror(errno.EIO), path)
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, call, faulty)
        results = list(session.run_batch(CPP_LEAVING_A_MARKER, ["one", "two", "three"], timeout=10.0, language="cpp"))
        kept = os.path.isfile(os.path.join(session.workdir, "earlier"))
    outcomes = [
        "host fault" if result.error and "Input/output error" in result.error else result.stdout for result in results
    ]
    assert outcomes == expected and kept, results


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
@pytest.mark.parametrize(
    ("step", "code"), [("_write_sources", errno.ENOSPC), ("_compile", errno.EAGAIN)], ids=["write", "compile"]
)
def test_a_prepare_step_the_host_fails_keeps_what_an_earlier_turn_left(monkeypatch, step, code):
    """A source write the host fails (a full disk) or a compile whose launch raises (a fork refused for lack of
    processes) fails its test as a backend error and leaves the session no earlier prepare's record, so the reset after
    it removes nothing an earlier turn left and the next test builds afresh."""
    executor = LocalSubprocessSandbox()
    real = getattr(executor, step)
    failures = [OSError(code, os.strerror(code))]

    def failing_once(*args):
        if failures:
            raise failures.pop()
        return real(*args)

    with executor.open_session() as session:
        assert session.run("open('earlier', 'w').close()").ok
        monkeypatch.setattr(executor, step, failing_once)
        results = list(session.run_batch(CPP_LEAVING_A_MARKER, ["one", "two", "three"], timeout=10.0, language="cpp"))
        kept = os.path.isfile(os.path.join(session.workdir, "earlier"))
    outcomes = [
        "host fault" if result.error and os.strerror(code) in result.error else result.stdout for result in results
    ]
    assert outcomes == ["host fault", "two clean\n", "three clean\n"] and kept, results


def _called_under(function_name: str) -> bool:
    """Whether a function of that name is on the caller's stack."""
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_name != function_name:
        frame = frame.f_back
    return frame is not None


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
@pytest.mark.parametrize(
    ("faulted_writes", "expected"),
    [(3, ["host fault"] * 3), (1, ["host fault", "two clean\n", "three clean\n"])],
    ids=["every", "first"],
)
def test_a_full_disk_opening_the_source_is_a_backend_error(monkeypatch, faulted_writes, expected):
    """ENOSPC opening the source inside the source write is the host's, not what a program left in the way: its test
    is a backend error, never the tampered verdict, and the earlier turn's file stays."""
    real = os.open
    faults_left = faulted_writes
    with LocalSubprocessSandbox().open_session() as session:
        assert session.run("open('earlier', 'w').close()").ok
        target = os.path.join(os.path.realpath(session.workdir), "main.cpp")

        def faulty(path, *args, **kwargs):
            nonlocal faults_left
            if faults_left and path == target and _called_under("_write_sources"):
                faults_left -= 1
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), path)
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, "open", faulty)
        results = list(session.run_batch(CPP_LEAVING_A_MARKER, ["one", "two", "three"], timeout=10.0, language="cpp"))
        kept = os.path.isfile(os.path.join(session.workdir, "earlier"))
    outcomes = [
        "host fault" if result.error and os.strerror(errno.ENOSPC) in result.error else result.stdout
        for result in results
    ]
    assert outcomes == expected and kept, results


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_a_source_write_refused_for_a_planted_link_fails_only_its_own_test():
    """A link an earlier turn left at the source's name refuses the first test's write, as that test's runtime error;
    the reset after it, to the earlier prepare's record, removes the link, so the next test writes, builds and runs."""
    with LocalSubprocessSandbox().open_session() as session:
        assert session.run("import os\nos.symlink('/nonexistent', 'main.cpp')").ok
        results = list(session.run_batch(CPP_LEAVING_A_MARKER, ["one", "two", "three"], timeout=10.0, language="cpp"))
    outcomes = ["tampered" if "tampered" in result.stderr else result.stdout for result in results]
    assert outcomes == ["tampered", "two clean\n", "three clean\n"], results


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_a_files_write_under_a_directory_replaced_by_a_file_fails_only_its_own_test():
    """A file an earlier turn put where a ``files=`` directory was refuses the first test's write, as that test's
    runtime error; the reset after it removes the file, so the next tests write, build and run."""
    files = {"lib/data.txt": "D"}
    results = []
    with LocalSubprocessSandbox().open_session() as session:
        assert session.run("import shutil\nshutil.rmtree('lib')\nopen('lib', 'w').close()", files=files).ok
        for word in ("one", "two", "three"):
            results.append(
                run_reporting_faults(
                    session.run, CPP_LEAVING_A_MARKER, stdin=word, timeout=10.0, language="cpp", files=files
                )
            )
            session.reset_to_prepared()
    outcomes = ["tampered" if "tampered" in result.stderr else result.stdout for result in results]
    assert outcomes == ["tampered", "two clean\n", "three clean\n"], results


def test_a_reset_after_two_runs_keeps_the_file_the_first_put_where_an_inputs_directory_was():
    """The second run's prepare records the file the first put where a ``write_file`` input's directory was, and no
    input beneath it. The reset keeps that file and writes no input there, which would raise: afterwards ``pkg`` is
    that empty file, ``pkg/mod.py`` does not exist, and a batch runs every test on that tree."""
    with LocalSubprocessSandbox().open_session() as session:
        session.write_file("pkg/mod.py", "X")
        assert session.run("import shutil\nshutil.rmtree('pkg')\nopen('pkg', 'w').close()").ok
        assert session.run("print(1)").ok
        session.reset_to_prepared()
        assert [session.read_file(name) for name in ("pkg", "pkg/mod.py")] == ["", None]
        program = "import os\nprint('pkg is a file' if os.path.isfile('pkg') else 'pkg is not a file')"
        results = list(session.run_batch(program, ["one", "two", "three"], timeout=10.0))
    assert [result.stdout for result in results] == ["pkg is a file\n"] * 3, results


@pytest.mark.parametrize("batched", [False, True], ids=["two-runs-then-a-reset", "batch"])
@pytest.mark.parametrize(("first", "turn", "second", "program"), REPLACED_INPUTS.values(), ids=REPLACED_INPUTS.keys())
def test_a_reset_writes_the_input_a_later_write_file_replaced_an_earlier_one_with(
    first, turn, second, program, batched
):
    """Of two ``write_file`` inputs that cannot both exist, the reset writes the later one, which the prepare left, and
    an untouched one again, whatever spelling wrote them; writing the earlier one too would raise and fail every test
    left in a batch."""
    with LocalSubprocessSandbox().open_session() as session:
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


def test_a_reset_writes_an_input_again_where_the_run_removed_the_directory_a_turn_put_there():
    """A turn put a directory holding ``a/c`` where the ``write_file`` input ``a`` was, and the run removed it. The
    prepare recorded an entry at ``a`` and it went, so the reset writes the input again and nothing beneath it."""
    with LocalSubprocessSandbox().open_session() as session:
        session.write_file("a", "A")
        assert session.run(INPUT_MADE_A_DIRECTORY).ok
        assert session.run(REMOVES_A).ok
        session.reset_to_prepared()
        assert [session.read_file(name) for name in ("a", "a/c")] == ["A", None]


def test_every_test_of_a_batch_runs_without_an_input_a_turn_removed():
    """The batch's prepare records no ``pkg/mod.py``, which a turn removed, so no reset writes it: every test finds it
    missing, after one that removed the directory that held it too."""
    program = "import os, shutil\nprint(os.path.exists('pkg/mod.py'))\nshutil.rmtree('pkg', ignore_errors=True)"
    with LocalSubprocessSandbox().open_session() as session:
        session.write_file("pkg/mod.py", "X")
        assert session.run("import os\nos.remove('pkg/mod.py')").ok
        results = list(session.run_batch(program, ["one", "two", "three"], timeout=10.0))
    assert [result.stdout for result in results] == ["False\n"] * 3, results


@pytest.mark.parametrize(
    ("name", "turn", "turn_language", "program", "language", "files", "expected"),
    REMOVED_INPUT_DIRECTORIES.values(),
    ids=REMOVED_INPUT_DIRECTORIES.keys(),
)
def test_a_prepare_writes_where_a_turn_removed_an_inputs_directory(
    name, turn, turn_language, program, language, files, expected
):
    """A turn removed the directory holding a ``write_file`` input, and a second turn's prepare recorded neither. The
    reset after it changes nothing and writes no input there, so a later prepare's ``files`` entry, source or build
    output takes that path and the program runs."""
    if language == "cpp" and shutil.which("g++") is None:
        pytest.skip("g++ not installed")
    with LocalSubprocessSandbox().open_session() as session:
        session.write_file(name, "X")
        for _ in range(2):
            assert session.run(turn, language=turn_language).ok
        session.reset_to_prepared()
        result = session.run(program, language=language, files=files)
    assert result.stdout == expected, result


def test_a_files_entry_where_a_reset_wrote_an_input_again_is_refused_and_the_session_goes_on():
    """An input stays the session's across resets: once the run removed ``sol``, the reset writes the input ``sol/x``
    again, so a later ``files`` entry at ``sol`` collides with it and the run is refused as a tampered working
    directory, the program's verdict. The session goes on: the next run, without that entry, finds the input."""
    with LocalSubprocessSandbox().open_session() as session:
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


@pytest.mark.parametrize("batched", [False, True], ids=["a-run-then-a-reset", "batch"])
@pytest.mark.parametrize("spelling", ["x", "./x"])
def test_a_reset_writes_what_the_last_write_file_at_a_path_wrote(spelling, batched):
    """Of two ``write_file`` calls at one path, the second under either spelling, the reset writes again what the
    second wrote once the run changed it: every test of a batch, and a read after the reset, find ``2``."""
    with LocalSubprocessSandbox().open_session() as session:
        session.write_file("x", "1")
        session.write_file(spelling, "2")
        if batched:
            results = list(session.run_batch(READS_THEN_CHANGES_X, ["one", "two", "three"], timeout=10.0))
            assert [result.stdout for result in results] == ["2\n"] * 3, results
        else:
            assert session.run(READS_THEN_CHANGES_X).stdout == "2\n"
            session.reset_to_prepared()
            assert session.read_file("x") == "2"


def test_closing_a_session_never_raises(tmp_path, monkeypatch):
    """What the removal cannot delete stays on disk; the episode's cleanup goes on."""

    def refused(path, *args, **kwargs):
        raise PermissionError(errno.EPERM, os.strerror(errno.EPERM), path)

    nested, replaced = LocalSubprocessSandbox().open_session(), LocalSubprocessSandbox().open_session()
    assert nested.run("import os\nos.makedirs('a/b')\nopen('a/b/f', 'w').close()").ok
    assert replaced.run(_replace_own_workdir(tmp_path)).agent_fault
    with monkeypatch.context() as patched:
        patched.setattr(os, "unlink", refused)
        patched.setattr(os, "rmdir", refused)
        nested.close()
        replaced.close()
    assert os.path.isfile(os.path.join(nested.workdir, "a", "b", "f")) and os.path.islink(replaced.workdir)
    nested.close()
    replaced.close()
    assert not os.path.lexists(nested.workdir) and not os.path.lexists(replaced.workdir)


def test_a_link_raced_in_after_the_type_check_is_left_alone(tmp_path, monkeypatch):
    """The walk checks an entry's type, then changes its mode without following a link: one swapped in
    between is refused and left alone, relative to a directory descriptor or not, never raised."""
    host = tmp_path / "host"
    host.mkdir()
    host.chmod(0o500)
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "entry").symlink_to(host)
    real_stat = os.stat

    def a_directory_when_checked(path, *args, **kwargs):
        found = real_stat(path, *args, **kwargs)
        if os.path.basename(path) == "entry":
            return os.stat_result((stat.S_IFDIR | 0o500, *found[1:10]))
        return found

    dir_fd = os.open(workdir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with monkeypatch.context() as patched:
            patched.setattr(os, "stat", a_directory_when_checked)
            grant_owner("entry", stat.S_IRWXU, dir_fd)
            grant_owner(str(workdir / "entry"), stat.S_IRWXU)
    finally:
        os.close(dir_fd)
    assert host.stat().st_mode & 0o777 == 0o500


def test_a_source_write_refused_after_the_restore_is_the_programs_runtime_error(monkeypatch):
    """A child that escaped the process group can lock a written file again between the host's restore
    and its write: the refusal is the program's runtime error, never an infra error."""

    def locked(self, name, content):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), os.path.join(self.path, name))

    monkeypatch.setattr(Workspace, "write", locked)
    tests = [{"input": "", "output": "1"}] * 2
    grade = run_solution_against_tests("print(1)", tests, sandbox=LocalSubprocessSandbox())
    assert (grade.graded, grade.infra_errors, grade.passed) == (2, 0, 0), grade.details
    assert "RUNTIME ERROR" in grade.details


def test_a_reset_refused_after_the_restore_leaves_the_entry(monkeypatch):
    def locked(path, *args, **kwargs):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)

    with LocalSubprocessSandbox().open_session() as session:
        assert session.run("open('left.txt', 'w').close()").ok
        with monkeypatch.context() as patched:
            patched.setattr(os, "remove", locked)
            session.reset_to_prepared()
        assert "left.txt" in session.list_files()


def test_a_host_that_refuses_pidfd_open_refuses_the_sandbox(monkeypatch):
    """Every run waits on its program through a pidfd; refused, each would fail as a backend error and
    void its episode, so construction raises instead."""

    def refused(pid, flags=0):
        raise OSError(errno.EPERM, os.strerror(errno.EPERM))

    monkeypatch.setattr(os, "pidfd_open", refused)
    with pytest.raises(RuntimeError, match="pidfd_open"):
        LocalSubprocessSandbox()


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("nan"), float("inf")])
def test_a_run_refuses_a_timeout_poll_cannot_bound(timeout):
    with pytest.raises(ValueError, match="timeout"):
        LocalSubprocessSandbox()._run_in_new_session(["true"], stdin="", timeout=timeout, cwd="/", env={})


def test_the_group_is_killed_before_its_leader_is_reaped(monkeypatch):
    """Until it is reaped, the leader's zombie holds the process group's id; a kill after the reap
    could land on a group that reused it."""
    states = []
    real_killpg = os.killpg

    def recording(pgid, sig):
        with open(f"/proc/{pgid}/stat") as fh:
            record = fh.read()
        states.append(record[record.rindex(")") + 2])
        real_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", recording)
    assert LocalSubprocessSandbox().run("print(1)").ok
    assert states == ["Z"]


def test_restoring_owner_access_reaches_nested_entries_and_never_follows_a_link(tmp_path):
    host = tmp_path / "host"
    host.mkdir()
    (host / "secret").write_text("host data")
    (host / "secret").chmod(0o400)
    workdir = tmp_path / "work"
    (workdir / "sub").mkdir(parents=True)
    (workdir / "sub" / "kept.txt").write_text("x")
    (workdir / "file_link").symlink_to(host / "secret")
    (workdir / "sub" / "dir_link").symlink_to(host)
    (workdir / "sub" / "kept.txt").chmod(0o000)
    (workdir / "sub").chmod(0o000)
    workdir.chmod(0o500)
    host.chmod(0o500)
    try:
        Workspace(str(workdir)).restore_owner_access()
        assert workdir.stat().st_mode & 0o700 == 0o700
        assert (workdir / "sub").stat().st_mode & 0o700 == 0o700
        assert (workdir / "sub" / "kept.txt").stat().st_mode & 0o700 == 0o600
        assert host.stat().st_mode & 0o777 == 0o500, "a link to a directory is never followed"
        assert (host / "secret").stat().st_mode & 0o777 == 0o400, "a link to a file is never followed"
    finally:
        host.chmod(0o700)


def _nested_workspace(root: pathlib.Path) -> Workspace:
    (root / "sub").mkdir()
    (root / "sub" / "data.txt").write_text("x")
    (root / "kept.txt").write_text("y")
    return Workspace(str(root))


@pytest.mark.parametrize("unexamined", ["kept.txt", "sub"])
def test_an_entry_the_record_could_not_examine_counts_as_changed(tmp_path, monkeypatch, unexamined):
    """The reset removes it and reports a prepared entry gone, so a build it may belong to is dropped."""
    workspace = _nested_workspace(tmp_path)
    lstat, target = os.lstat, str(tmp_path / unexamined)

    def too_long(path, *args, **kwargs):
        if os.fspath(path) == target:
            raise OSError(errno.ENAMETOOLONG, os.strerror(errno.ENAMETOOLONG), path)
        return lstat(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(os, "lstat", too_long)
        prepared = workspace.record()
    assert workspace.reset_to(prepared, {})
    assert not (tmp_path / unexamined).exists()
    assert {"kept.txt", "sub"} - {unexamined} <= set(os.listdir(tmp_path))
    assert not workspace.reset_to(workspace.record(), {})


@pytest.mark.parametrize("name", ["sub/data.txt", "sub/deeper/data.txt"])
def test_a_reset_writes_again_an_input_under_a_directory_the_record_could_not_list(tmp_path, monkeypatch, name):
    """The record holds that directory as changed and nothing beneath it, so the reset removes it and writes an input
    there again, at any depth: afterwards the input holds what was written and ``kept.txt`` stays."""
    workspace = _nested_workspace(tmp_path)
    scandir, target = os.scandir, str(tmp_path / "sub")

    def unlistable(path, *args, **kwargs):
        if path == target:
            raise OSError(errno.EACCES, os.strerror(errno.EACCES), path)
        return scandir(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(os, "scandir", unlistable)
        prepared = workspace.record()
    sub = [(entry.path, entry.kind, entry.inode) for entry in prepared if entry.path.split("/")[0] == "sub"]
    assert sub == [("sub", stat.S_IFDIR, 0)]
    assert workspace.reset_to(prepared, {name: "x"})
    assert (tmp_path / name).read_text() == "x" and (tmp_path / "kept.txt").read_text() == "y"


_NOT_A_DIRECTORY = {
    "file": lambda path: path.write_text(""),
    "dangling-link": lambda path: path.symlink_to("/nonexistent"),
    "link-to-the-workdir": lambda path: path.symlink_to("."),
    "fifo": os.mkfifo,
}


@pytest.mark.parametrize("planted", _NOT_A_DIRECTORY.values(), ids=_NOT_A_DIRECTORY.keys())
@pytest.mark.parametrize("name", ["sub/data.txt", "sub/deeper/data.txt"])
def test_a_reset_keeps_a_prepared_entry_that_is_not_a_directory_above_an_input(tmp_path, planted, name):
    """A turn put another type where an input's directory was, and a later prepare recorded it with no reset between.
    The reset keeps that entry and writes no input beneath it, which the prepare did not leave and whose write would
    raise or remove the entry, and still writes the input the run removed: afterwards ``sub`` is the same planted
    entry, the directory holds only ``sub`` and ``kept.txt`` with its input, and nothing is written through a link."""
    workspace = _nested_workspace(tmp_path)
    shutil.rmtree(tmp_path / "sub")
    planted(tmp_path / "sub")
    before = os.lstat(tmp_path / "sub")
    prepared = workspace.record()
    (tmp_path / "kept.txt").unlink()
    assert workspace.reset_to(prepared, {name: "x", "kept.txt": "y"})
    after = os.lstat(tmp_path / "sub")
    assert (after.st_mode, after.st_ino, after.st_ctime_ns) == (before.st_mode, before.st_ino, before.st_ctime_ns)
    assert sorted(os.listdir(tmp_path)) == ["kept.txt", "sub"] and (tmp_path / "kept.txt").read_text() == "y"


def _replaced_by_a_dangling_link(path: pathlib.Path) -> None:
    path.unlink()
    path.symlink_to("/nonexistent")


@pytest.mark.parametrize("spoil", [pathlib.Path.unlink, _replaced_by_a_dangling_link], ids=["removed", "replaced"])
def test_a_reset_writes_no_input_where_the_prepared_tree_held_a_file(tmp_path, spoil):
    """A file a turn put where an input's directory was, which a later prepare recorded, goes once the run removed or
    replaced it, and the input, which the prepare did not leave, stays unwritten, so a later prepare can write a file
    there: afterwards only ``kept.txt`` is left, written again."""
    workspace = _nested_workspace(tmp_path)
    shutil.rmtree(tmp_path / "sub")
    (tmp_path / "sub").write_text("")
    prepared = workspace.record()
    spoil(tmp_path / "sub")
    (tmp_path / "kept.txt").unlink()
    assert workspace.reset_to(prepared, {"sub/deeper/data.txt": "x", "kept.txt": "y"})
    assert os.listdir(tmp_path) == ["kept.txt"] and (tmp_path / "kept.txt").read_text() == "y"


def test_a_reset_writes_only_the_lowest_of_nested_inputs_whose_entries_went(tmp_path):
    """Inputs at ``a``, ``a/b/c`` and ``a/b/c/d``, whose recorded entries all went, cannot all exist: the reset writes
    ``a/b/c/d``, below a directory at each of the others, and ``ab``, which only shares a name prefix with ``a``."""
    (tmp_path / "a" / "b" / "c").mkdir(parents=True)
    (tmp_path / "a" / "b" / "c" / "d").write_text("p")
    (tmp_path / "ab").write_text("p")
    workspace = Workspace(str(tmp_path))
    prepared = workspace.record()
    shutil.rmtree(tmp_path / "a")
    (tmp_path / "ab").unlink()
    assert workspace.reset_to(prepared, {"a": "1", "a/b/c": "2", "a/b/c/d": "3", "ab": "4"})
    assert (tmp_path / "a" / "b" / "c" / "d").read_text() == "3" and (tmp_path / "ab").read_text() == "4"


def _on_call(monkeypatch, call: str, path: pathlib.Path, effect) -> list[int]:
    """``os.<call>`` on ``path``, named or through a descriptor on it, returns ``effect(made)``, ``made()`` making the
    call. Returns the errno of each ``OSError`` the call raises there."""
    real = getattr(os, call)
    target = str(path)
    raised = []

    def instead(subject, *args, **kwargs):
        def made():
            return real(subject, *args, **kwargs)

        named = os.readlink(f"/proc/self/fd/{subject}") if isinstance(subject, int) else os.fspath(subject)
        if named != target:
            return made()
        try:
            return effect(made)
        except OSError as error:
            raised.append(error.errno)
            raise

    monkeypatch.setattr(os, call, instead)
    return raised


def _raising(code: int, path: pathlib.Path):
    """An effect that fails the call on ``path`` as the call itself would, naming it."""

    def effect(made):
        raise OSError(code, os.strerror(code), str(path))

    return effect


def _after(change, path: pathlib.Path):
    """An effect that makes ``change(path)`` the first time, then the call."""
    pending = [True]

    def effect(made):
        if pending:
            pending.clear()
            change(path)
        return made()

    return effect


def _removed(path: pathlib.Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def _parent_replaced_by_a_file(path: pathlib.Path) -> None:
    shutil.rmtree(path.parent)
    path.parent.write_text("")


def _parent_replaced_by_a_link_to_itself(path: pathlib.Path) -> None:
    shutil.rmtree(path.parent)
    path.parent.symlink_to(path.parent.name)


# Each errno a program can cause while the record reads its tree: the call that returns it, the entry that call is
# made on, what the program does to the tree just before it, and what the record then holds no entry for. With no
# change the call raises the errno in its place, as only NFS (ESTALE), a deeper tree (ENAMETOOLONG), a recorder that is
# not root (EACCES), a race (ENODATA) or a filesystem with no per-inode attribute cap (E2BIG) makes it.
_PROGRAM_CAUSED_FAULTS = (
    (errno.ENOENT, "lstat", "kept.txt", _removed, ()),
    (errno.ENOTDIR, "lstat", "sub/data.txt", _parent_replaced_by_a_file, ()),
    (errno.ELOOP, "lstat", "sub/data.txt", _parent_replaced_by_a_link_to_itself, ()),
    (errno.ESTALE, "lstat", "kept.txt", None, ()),
    (errno.ENAMETOOLONG, "lstat", "kept.txt", None, ()),
    (errno.EACCES, "open", "sub", None, ()),
    (errno.ENODATA, "getxattr", "sub", None, ()),
    (errno.E2BIG, "listxattr", "sub", None, ()),
    (errno.ENOENT, "scandir", "sub", _removed, ("sub/data.txt",)),
)


@pytest.mark.parametrize(
    ("code", "call", "name", "change", "unlisted"),
    _PROGRAM_CAUSED_FAULTS,
    ids=[f"{errno.errorcode[code]}-{call}" for code, call, *_ in _PROGRAM_CAUSED_FAULTS],
)
def test_the_record_counts_what_its_program_spoiled_as_changed_and_raises_on_a_host_fault(
    tmp_path, monkeypatch, code, call, name, change, unlisted
):
    """An errno a program can cause at a call the record makes records the entry it hits as changed (kind 0), or the
    directory whose listing it hits as one it could not list (kind ``S_IFDIR``), at inode 0, which no stamp matches; an
    I/O error at that call is the host's and raises."""
    workspace = _nested_workspace(tmp_path)
    entry = tmp_path / name
    if call == "getxattr":  # read only for a name listxattr gives, here one removed before it is read
        _on_call(monkeypatch, "listxattr", entry, lambda made: ["user.gone"])
    with monkeypatch.context() as patched:
        _on_call(patched, call, entry, _raising(errno.EIO, entry))
        with pytest.raises(OSError) as host_fault:
            workspace.record()
    assert host_fault.value.errno == errno.EIO
    raised = _on_call(monkeypatch, call, entry, _raising(code, entry) if change is None else _after(change, entry))
    entries = {prepared.path: prepared for prepared in workspace.record()}
    assert raised == [code]
    assert entries.keys() == {"", "sub", "sub/data.txt", "kept.txt"} - set(unlisted)
    unexamined = [(path, entry.kind) for path, entry in entries.items() if entry.inode == 0]
    assert unexamined == [(name, stat.S_IFDIR if unlisted else 0)]


@pytest.mark.parametrize("code", [errno.ESTALE, errno.EACCES, errno.E2BIG], ids=errno.errorcode.get)
@pytest.mark.parametrize("call", ["lstat", "open", "listxattr", "scandir"])
def test_the_record_raises_on_any_error_reading_or_listing_the_working_directory(tmp_path, monkeypatch, call, code):
    """Any errno, even one a program can cause, since a reset cannot remove the directory itself: recorded as
    unexamined, it would be given mode 0 by the reset; left unlisted, the reset would remove what the prepare built and
    report no change."""
    workspace = _nested_workspace(tmp_path)
    raised = _on_call(monkeypatch, call, tmp_path, _raising(code, tmp_path))
    with pytest.raises(OSError) as error:
        workspace.record()
    assert error.value.errno == code and raised == [code]


def test_a_reset_writes_again_an_input_the_record_could_not_read(tmp_path, monkeypatch):
    """An input removed while the record reads it, as by a process a run left behind, is recorded as changed, and the
    reset writes it again."""
    workspace = _nested_workspace(tmp_path)
    with monkeypatch.context() as patched:
        raised = _on_call(patched, "lstat", tmp_path / "kept.txt", _after(_removed, tmp_path / "kept.txt"))
        prepared = workspace.record()
    assert raised == [errno.ENOENT]
    assert workspace.reset_to(prepared, {"kept.txt": "written"})
    assert (tmp_path / "kept.txt").read_text() == "written"


def test_a_reset_writes_no_input_beneath_a_file_the_record_could_not_read(tmp_path, monkeypatch):
    """A file a prepare wrote where an input's directory was, removed while the record reads it, is recorded as
    changed and goes. The input beneath it, which the prepare did not leave, stays unwritten, so the next prepare can
    write that file again: afterwards only ``kept.txt`` is left."""
    workspace = _nested_workspace(tmp_path)
    shutil.rmtree(tmp_path / "sub")
    (tmp_path / "sub").write_text("F")
    with monkeypatch.context() as patched:
        raised = _on_call(patched, "lstat", tmp_path / "sub", _after(_removed, tmp_path / "sub"))
        prepared = workspace.record()
    assert raised == [errno.ENOENT]
    assert workspace.reset_to(prepared, {"sub/data.txt": "x"})
    assert os.listdir(tmp_path) == ["kept.txt"]


def test_a_reset_writes_the_input_beneath_a_directory_the_record_could_not_list_not_the_one_at_it(
    tmp_path, monkeypatch
):
    """Inputs at ``sub``, a directory the record could not list, and at ``sub/data.txt`` cannot both exist: the reset
    writes only the one beneath, which the prepare may have left, and raises on neither."""
    workspace = _nested_workspace(tmp_path)
    with monkeypatch.context() as patched:
        raised = _on_call(patched, "scandir", tmp_path / "sub", _raising(errno.EACCES, tmp_path / "sub"))
        prepared = workspace.record()
    assert raised == [errno.EACCES]
    assert workspace.reset_to(prepared, {"sub": "1", "sub/data.txt": "2"})
    assert (tmp_path / "sub" / "data.txt").read_text() == "2" and os.listdir(tmp_path / "sub") == ["data.txt"]


def test_a_reset_writes_again_an_input_at_a_directory_the_record_could_not_list(tmp_path, monkeypatch):
    """An input at a directory the record could not list, with none beneath it, as where a turn put a directory in
    place of a ``write_file`` input: the reset removes that directory, an entry that went, and writes the input there
    again."""
    workspace = _nested_workspace(tmp_path)
    with monkeypatch.context() as patched:
        raised = _on_call(patched, "scandir", tmp_path / "sub", _raising(errno.EACCES, tmp_path / "sub"))
        prepared = workspace.record()
    assert raised == [errno.EACCES]
    assert workspace.reset_to(prepared, {"sub": "A"})
    assert (tmp_path / "sub").read_text() == "A"


@pytest.mark.parametrize("name", ["pkg/mod.py", "gone.txt"], ids=["under-a-kept-file", "removed-by-a-turn"])
def test_a_reset_writes_no_input_beside_a_directory_the_record_could_not_list(tmp_path, monkeypatch, name):
    """A directory the record could not list makes due only the inputs beneath it. An input beside it, under the file
    ``pkg`` the prepare left in place or one a turn removed before the prepare, stays unwritten, where its write would
    raise or add what the prepare did not leave: afterwards the input beneath is written again, ``pkg`` is still a
    file and the directory holds the names it held."""
    workspace = _nested_workspace(tmp_path)
    (tmp_path / "pkg").write_text("")
    with monkeypatch.context() as patched:
        raised = _on_call(patched, "scandir", tmp_path / "sub", _raising(errno.EACCES, tmp_path / "sub"))
        prepared = workspace.record()
    assert raised == [errno.EACCES]
    assert workspace.reset_to(prepared, {name: "x", "sub/data.txt": "y"})
    assert sorted(os.listdir(tmp_path)) == ["kept.txt", "pkg", "sub"] and (tmp_path / "pkg").is_file()
    assert (tmp_path / "sub" / "data.txt").read_text() == "y"


def test_a_reset_writes_again_only_the_inputs_it_does_not_find_in_place(tmp_path, monkeypatch):
    """An input the run removed is written again; one still in place is left as it is, so its change time stays and
    the next reset still finds it in place."""
    workspace = _nested_workspace(tmp_path)
    prepared = workspace.record()
    (tmp_path / "kept.txt").unlink()
    written = []
    write = Workspace.write

    def recording(self, name, content):
        written.append(name)
        write(self, name, content)

    monkeypatch.setattr(Workspace, "write", recording)
    assert workspace.reset_to(prepared, {"sub/data.txt": "x", "kept.txt": "y"})
    assert written == ["kept.txt"] and (tmp_path / "kept.txt").read_text() == "y"


@pytest.mark.parametrize("field", ["kind", "inode", "changed_ns"])
def test_a_prepared_entry_whose_stamp_differs_in_any_field_goes_with_the_reset(tmp_path, field):
    """Type, inode and change time each count: where timestamps are coarse, a replacement can keep the change time.
    The entry goes and the rest stays; an unchanged tree keeps everything."""
    workspace = _nested_workspace(tmp_path)
    info = os.lstat(tmp_path / "sub" / "data.txt")
    prepared = workspace.record()
    recorded = {entry.path: entry for entry in prepared}
    assert recorded["sub/data.txt"].stamp == (stat.S_IFREG, info.st_ino, info.st_ctime_ns)
    assert not workspace.reset_to(prepared, {})
    assert sorted(os.listdir(tmp_path)) == ["kept.txt", "sub"] and os.listdir(tmp_path / "sub") == ["data.txt"]
    changed = [
        dataclasses.replace(entry, **{field: -1}) if entry.path == "sub/data.txt" else entry for entry in prepared
    ]
    assert workspace.reset_to(changed, {})
    assert sorted(os.listdir(tmp_path)) == ["kept.txt", "sub"] and os.listdir(tmp_path / "sub") == []


def test_a_fifo_where_the_host_writes_or_reads_never_blocks_it():
    with LocalSubprocessSandbox().open_session() as session:
        assert session.run("import os\nos.remove('main.py')\nos.mkfifo('main.py')\nos.mkfifo('pipe')\n").ok
        results = {}
        assert _completes_promptly(lambda: results.update(written=session.run("print(1)")))
        assert _completes_promptly(lambda: results.update(read=session.read_file("pipe")))
    written = results["written"]
    assert written.error is None and written.returncode == TAMPERED_WORKDIR_RETURNCODE, written
    assert results["read"] is None


def test_a_lone_surrogate_in_stdin_is_replaced_not_a_host_hang():
    """A model-written stdin can carry a lone surrogate UTF-8 cannot encode: it reaches the program as
    ``?`` and never raises once the child has started, where the host would wait on it unbounded."""
    sandbox = LocalSubprocessSandbox()
    results = {}
    echo = "import sys\nprint(repr(sys.stdin.read()))"
    assert _completes_promptly(lambda: results.update(echo=sandbox.run(echo, stdin="a\ud83db")))
    sleeper = "import time\ntime.sleep(60)"
    assert _completes_promptly(lambda: results.update(slept=sandbox.run(sleeper, stdin="\ud83d", timeout=1)))
    assert results["echo"].stdout.strip() == "'a?b'"
    assert results["slept"].timed_out


def _live_group_members(pgid: int) -> list[int]:
    """Processes of group ``pgid`` still alive (a zombie awaiting its reaper is not)."""
    members = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as fh:
                state, _ppid, pgrp = fh.read().rsplit(")", 1)[1].split()[:3]
        except OSError:
            continue
        if int(pgrp) == pgid and state != "Z":
            members.append(int(entry))
    return members


def test_a_forked_child_the_program_leaves_behind_dies_with_the_run():
    """The run is judged on the leader's exit and output, and no process of its group outlives it."""
    program = "import os, time\nif os.fork() == 0:\n    time.sleep(60)\n    os._exit(0)\nprint(os.getpgrp())\n"
    start = time.monotonic()
    result = LocalSubprocessSandbox().run(program, timeout=30)
    assert result.ok and not result.timed_out
    assert time.monotonic() - start < 10, "judged on the leader's exit, not on the child it left behind"
    pgid = int(result.stdout)
    deadline = time.monotonic() + 5
    while _live_group_members(pgid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _live_group_members(pgid), "a forked child outlived the run"


def test_a_run_waits_on_its_child_past_select_s_descriptor_limit():
    """A busy host (many sandbox slots, Ray) hands the run descriptors past ``FD_SETSIZE``."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = 2048
    if hard != resource.RLIM_INFINITY and hard < wanted:
        pytest.skip(f"RLIMIT_NOFILE hard limit {hard} is below {wanted}")
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, wanted), hard))
    held = [os.open(os.devnull, os.O_RDONLY) for _ in range(1100)]
    try:
        assert max(held) >= 1024
        result = LocalSubprocessSandbox().run("print(1)")
    finally:
        for fd in held:
            os.close(fd)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert result.ok and result.stdout.strip() == "1"


@pytest.mark.parametrize(
    ("expected", "produced"), [("1\n2\n", "1\r\n2\r\n"), ("1\r\n2\r\n", "1\n2\n"), ("1\r2", "1\n2")]
)
def test_crlf_and_lf_output_compare_equal_on_every_backend(expected, produced):
    """An exact comparison judges lines, not line endings: raw CRLF output (as a remote service returns
    it, or a CRLF test file) grades like LF."""
    raw = StubSandbox(SandboxResult(stdout=produced, returncode=0))
    assert run_solution_against_tests("code", [{"input": "", "output": expected}], sandbox=raw).passed == 1
    assert not run_solution_against_tests("code", [{"input": "", "output": "1 2"}], sandbox=raw).passed


def test_grading_judges_a_workdir_removing_program_instead_of_voiding_it():
    tests = [{"input": "", "output": "hello"}] * 3
    grade = run_solution_against_tests(_REMOVE_OWN_WORKDIR, tests, sandbox=LocalSubprocessSandbox())
    assert grade.infra_errors == 0, "the program's own act must never read as a grading outage"
    assert (grade.graded, grade.passed) == (3, 3), grade.details


def test_grading_rebuilds_a_compiled_program_whose_workdir_it_removed():
    if shutil.which("g++") is None:
        pytest.skip("g++ not installed")
    program = (
        "#include <filesystem>\n#include <iostream>\n"
        'int main() { std::cout << "hello"; std::filesystem::remove_all(std::filesystem::current_path()); }\n'
    )
    grade = run_solution_against_tests(
        program, [{"input": "", "output": "hello"}] * 3, sandbox=LocalSubprocessSandbox(), language="cpp"
    )
    assert grade.infra_errors == 0 and grade.passed == 3, grade.details


def test_repl_path_raises_the_agent_fault_for_a_workdir_replacing_program(tmp_path):
    with LocalSubprocessSandbox().open_session() as session, pytest.raises(SandboxAgentFault):
        format_sandbox_repl_output(session.run(_replace_own_workdir(tmp_path)), timeout=5)


def _bash(command: str) -> dict:
    return {"id": "c1", "function": {"name": "run_bash_command", "arguments": json.dumps({"command": command})}}


def test_a_swe_command_that_replaces_its_workspace_fails_the_episode(tmp_path):
    env = SweEnvironment(sandbox_backend="local", **_knobs())
    replace = f'd="$PWD"; cd /; rm -rf "$d"; ln -s {tmp_path} "$d"'
    try:
        ids, _ = env.reset(["fix the bug"], [{"answer": "done"}])
        step = env.step(ids, ["breaking"], [{"answer": "done", "tool_calls": [_bash(replace)]}])[0]
    finally:
        env.close()
    traj = step.trajectory
    assert step.done and not traj.info["completed"] and not traj.episode_invalid
    assert "replaced its working directory" in [m for m in traj.messages if m.role == "tool"][-1].content
    assert traj.total_reward == pytest.approx(-_TOOL_ERROR_PENALTY)


def test_a_swe_command_that_removes_its_workspace_just_loses_its_files():
    env = SweEnvironment(sandbox_backend="local", **_knobs())
    note = {"id": "c0", "function": {"name": "write_file", "arguments": json.dumps({"path": "n.txt", "content": "x"})}}
    try:
        ids, _ = env.reset(["fix the bug"], [{"answer": "done"}])
        env.step(ids, ["noting"], [{"answer": "done", "tool_calls": [note]}])
        step = env.step(ids, ["cleaning"], [{"answer": "done", "tool_calls": [_bash('rm -rf "$PWD"')]}])[0]
        assert not step.done and SANDBOX_FAULT_KEY not in step.trajectory.info
        check = _bash("test -e n.txt && echo kept || echo gone")
        step = env.step(ids, ["checking"], [{"answer": "done", "tool_calls": [check]}])[0]
    finally:
        env.close()
    assert not step.done and step.trajectory.messages[-1].content.strip() == "gone"


def test_a_missing_session_is_an_infra_fault():
    handler = build_session_code_tools(lambda: None).get("run_python").handler
    with pytest.raises(SandboxInfraError):
        handler(code="print(1)")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
