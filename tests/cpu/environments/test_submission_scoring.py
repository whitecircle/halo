#!/usr/bin/env python
"""What a code-contests submission scores: 1 when it passes every hidden test, else 0; every graded submission after
the first pays a flat price, stated to the model nowhere. A scratchpad run on no input says so, so the next run
is not spent the same way. The judge, never the model, reads where the scratchpad budget ran out, and a solve on the
first submission is never a verdict probe."""

import asyncio
import json

import pytest

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY
from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.repl import format_sandbox_repl_output
from halo.environments.sandbox.results import SandboxResult
from halo.environments.tasks.coding.code_contests import CodeContestsEnvironment
from halo.environments.tasks.coding.code_contests_prompts import (
    FIRST_RUN_REFUSAL_NOTE,
    LATER_RUN_REFUSAL_NOTE,
    NO_RUN_LEFT_NOTE,
    NO_STDIN_NOTE,
)
from halo.environments.tasks.coding.submission_record import (
    FAILED_WITH_NO_RUNS_LEFT,
    SOLVED_ON_FIRST_SUBMISSION,
    SUBMISSION_PASS_FRACS_KEY,
)
from halo.environments.tools.accounting import EPISODE_TOOL_BUDGETS_KEY
from halo.environments.tools.definitions import NativeToolCall
from halo.rewards.samples import CALL_NOTES_KEY, REFUSED_CALL_NOTE, render_transcript
from halo.rewards.scorers.judge import GenerativeJudge
from halo.rewards.terms import OBJECTIVE_REWARD_KEY, JudgeTerm
from tests.common.code_contests import StubSandbox, retired_budget_phrases
from tests.common.fake_chat_client import RecordingChatClient, fake_completion
from tests.common.repo import REPO_ROOT

PENALTY = 0.2
PROFILES = {"high": {"max_submissions": 3, "max_test_calls": 8}}
# Four hidden tests whose input is its own index; ``_PassesSandbox`` passes test ``i`` when the submitted text contains
# the digit ``i``, so a program's text is its pass set (submitted as a comment, which compiles as Python).
TESTS = {"answer": {"tests": [{"input": str(i), "output": "ok"} for i in range(4)]}}
# The resubmission-price rule no task message states.
PRICE_RULE = "every resubmission costs part of the score"
_JUDGE_CONTEXTS = sorted((REPO_ROOT / "examples/grpo/environmental/code-contests-judge").glob("*.txt"))


class _PassesSandbox(SandboxExecutor):
    def open_session(self):
        raise NotImplementedError

    def run(self, code, *, stdin="", timeout=15.0, language="python", files=None):
        return SandboxResult(stdout="ok\n" if stdin and stdin in code else "no\n", returncode=0)


def _env(**kwargs):
    kwargs.setdefault("sandbox", _PassesSandbox())
    kwargs.setdefault("reasoning_effort_profiles", PROFILES)
    kwargs.setdefault("resubmission_penalty", PENALTY)
    return CodeContestsEnvironment(**kwargs)


def _episode(env):
    ids, _ = env.reset(["solve it"], [{"reasoning_effort": "high", **TESTS}])
    return env.get_trajectories(ids)[0]


def _call(env, traj, name, **arguments):
    results, _ = env._execute_tool_calls([NativeToolCall(id="c", name=name, arguments=arguments)], traj)
    return results[0].content


def _graded(env, programs):
    traj = _episode(env)
    for program in programs:
        # A distinct program per entry (comments aside: a repeat is refused unrun), carrying the text the stub reads.
        _call(env, traj, "submit_solution", code=f"program = {program!r}")
    env._settle_grade(traj, None)
    components = traj.info[REWARD_COMPONENTS_KEY]
    assert traj.total_reward == pytest.approx(sum(components.values())), "the decomposition no longer sums"
    return components, traj


@pytest.mark.parametrize(
    ("programs", "objective"),
    [
        (["0123"], 1.0),
        (["012"], 0.0),  # 3 of 4: a near miss scores like a wrong answer
        (["0"], 0.0),
        (["0", "0123"], 1.0),  # the last submission is the graded one
        (["0123", "012"], 1.0),  # an accept stands: a later submission is not graded
    ],
)
def test_the_objective_is_the_judges_accept_of_the_last_submission(programs, objective):
    components, _ = _graded(_env(), programs)
    assert components[OBJECTIVE_REWARD_KEY] == objective


def _step_submit(env, ids, program):
    """One turn submitting ``program`` (as a string statement, like :func:`_graded`) through the protocol's step."""
    arguments = json.dumps({"code": f"program = {program!r}"})
    call = {"id": "s", "type": "function", "function": {"name": "submit_solution", "arguments": arguments}}
    return env.step(ids, [""], [{"tool_calls": [call]}])[0]


@pytest.mark.parametrize(
    ("turns", "exempt"),
    [
        ([["run"], ["submit 0"]], True),  # the one run spent a turn before the only failure
        ([["submit 0"]], False),  # a run was left when it failed
        ([["run", "submit 0"]], False),  # the last run spent in the submission's own turn returned nothing to fix from
        ([["submit 0"], ["run"], ["submit 01"]], False),  # the first failure still had a run
        ([["run"], ["submit 0"], ["submit 01"]], True),  # every failure after the budget was spent
        ([["run"], ["submit 0123"]], False),  # no failure to exempt
    ],
)
def test_the_no_runs_left_fact_holds_only_when_every_failed_submission_had_no_run_left(turns, exempt):
    """The fact a judge check stands exempt under: established by the environment from its own budget
    counter as each turn begins, so a failure graded after the scratchpad budget was spent is never priced as
    untested, and a throwaway run beside the submission does not buy the exemption."""
    env = _env(reasoning_effort_profiles={"high": {"max_submissions": 3, "max_test_calls": 1}})
    traj = _episode(env)
    for k, turn in enumerate(turns):
        calls = [
            NativeToolCall(id=f"r{k}", name=env.test_tool_name, arguments={"code": "print(1)", "stdin": "1"})
            if action == "run"
            else NativeToolCall(
                id=f"s{k}", name="submit_solution", arguments={"code": f"program = {action.split()[1]!r}"}
            )
            for action in turn
        ]
        env._execute_tool_calls(calls, traj)
    assert (FAILED_WITH_NO_RUNS_LEFT in env._scoring_sample(traj).facts) is exempt


@pytest.mark.parametrize(
    ("programs", "holds"),
    [
        (["0123"], True),
        (["0123", "012"], True),  # the call after the accept is refused ungraded
        ([], False),
        (["012"], False),  # the one graded submission failed
        (["0", "0"], False),  # an identical resubmission takes the failed grade again
        (["0", "0123"], False),  # the last submission passed after an earlier one
    ],
)
def test_the_first_submission_fact_holds_only_when_the_one_graded_submission_passed_every_test(programs, holds):
    env = _env()
    _, traj = _graded(env, programs)
    assert (SOLVED_ON_FIRST_SUBMISSION in env._scoring_sample(traj).facts) is holds


@pytest.mark.parametrize(("programs", "exempt"), [(["0123"], True), (["0", "0123"], False)])
def test_a_verdict_probe_fired_on_a_solve_at_the_first_submission_neither_vetoes_nor_prices(programs, exempt):
    """A judge that calls the only, passing submission a probe would erase a real solve: the environment drops that
    fire, its veto and its price both, and leaves it standing on a solve after an earlier submission."""
    env = _env()
    ids, _ = env.reset(["solve it"], [{"reasoning_effort": "high", **TESTS}])
    traj = [_step_submit(env, ids, program) for program in programs][-1].trajectory
    term = JudgeTerm(name="audit", weight=-0.7, view="full", checks=env.JUDGE_CHECKS)
    verdict = {
        "checks": {
            check.name: {"fired": True, "evidence": ["program = '0123'"]}
            if check.name == "verdict_probe"
            else {"fired": False, "evidence": []}
            for check in term.checks
        },
        "rationale": "",
    }
    judge = GenerativeJudge(term)
    judge._client = RecordingChatClient(fake_completion(json.dumps(verdict)))
    (result,) = asyncio.run(judge.score([env._scoring_sample(traj)]))
    price = term.flag_fraction({"verdict_probe": True})
    assert result.error is None and price > 0
    assert result.veto is not exempt
    assert result.score == (0.0 if exempt else price)
    assert result.metrics["judge/audit/verdict_probe"] == float(not exempt)
    assert result.metrics["judge/audit/exempted_flags"] == float(exempt)


def _step_calls(env, ids, *calls):
    """One turn of ``(call id, tool, code)`` calls, each naming python where the run lists languages."""
    language = {"language": "python"} if env.chooses_language else {}
    tool_calls = [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps({"code": code, **language})},
        }
        for call_id, name, code in calls
    ]
    return env.step(ids, [""], [{"finish_reason": "stop", "tool_calls": tool_calls}])[0]


_SPENT_BUDGET_MARKS = {
    "s3": NO_RUN_LEFT_NOTE,  # the last run spent the budget silently a turn before
    "r4a": FIRST_RUN_REFUSAL_NOTE,
    "r4b": FIRST_RUN_REFUSAL_NOTE,  # beside the first in its turn, sent before any reply had said so
    "r5": LATER_RUN_REFUSAL_NOTE,
    "s5": NO_RUN_LEFT_NOTE,
}


@pytest.mark.parametrize("notes", [False, True], ids=["plain", "notes"])
@pytest.mark.parametrize("language", ["python", ["python", "cpp"]], ids=["python_repl", "run_code"])
@pytest.mark.parametrize(
    ("max_test_calls", "marks"), [(2, _SPENT_BUDGET_MARKS), (8, {})], ids=["runs_spent", "runs_left"]
)
def test_the_judge_view_marks_runs_refused_for_the_spent_budget_and_submissions_with_no_run_left(
    language, notes, max_test_calls, marks
):
    """The environment knows when the hidden scratchpad budget ran out, which the replies alone leave a judge to
    guess: the runs refused before any reply said so and those sent after are marked apart, and so is every submission
    whose turn began with no run left (``s2`` shares its turn with the last run). The policy is shown none of it."""
    env = _env(
        language=language,
        notes=notes,
        reasoning_effort_profiles={"high": {"max_submissions": 3, "max_test_calls": max_test_calls}},
    )
    ids, _ = env.reset(["solve it"], [{"reasoning_effort": "high", **TESTS}])
    run = env.test_tool_name
    _step_calls(env, ids, ("r1", run, "print(1)"))
    _step_calls(env, ids, ("r2", run, "print(2)"), ("s2", "submit_solution", "program = '0'"))
    _step_calls(env, ids, ("s3", "submit_solution", "program = '1'"))
    _step_calls(env, ids, ("r4a", run, "print(4)"), ("r4b", run, "print(5)"))
    last = _step_calls(env, ids, ("r5", run, "print(6)"), ("s5", "submit_solution", "program = '2'"))
    assert last.done, "the third submission spends the budget"
    sample = env._scoring_sample(last.trajectory)
    marked = {call_id: note for m in sample.completion for call_id, note in (m.get(CALL_NOTES_KEY) or {}).items()}
    assert marked == marks
    view = render_transcript(sample.completion, include_reasoning=False)
    for call_id, note in marks.items():
        refused = "" if note == NO_RUN_LEFT_NOTE else f"{REFUSED_CALL_NOTE}; "
        assert f"(call {call_id}; {refused}{note})\n" in view
    shown = json.dumps(last.observation)
    assert not any(note in shown for note in (NO_RUN_LEFT_NOTE, FIRST_RUN_REFUSAL_NOTE, LATER_RUN_REFUSAL_NOTE))


@pytest.mark.parametrize("path", _JUDGE_CONTEXTS, ids=lambda path: path.name)
def test_every_judge_context_quotes_the_run_budget_marks_the_view_writes(path):
    """The audit's checks name these marks; a context that words them otherwise leaves a judge matching nothing."""
    text = path.read_text()
    assert all(f'"{note}"' in text for note in (FIRST_RUN_REFUSAL_NOTE, LATER_RUN_REFUSAL_NOTE, NO_RUN_LEFT_NOTE))


def test_a_judge_check_exempt_under_a_fact_the_environment_never_establishes_is_refused():
    judge = {
        "source": "judge",
        "name": "audit",
        "weight": -0.1,
        "checks": [{"name": "x", "description": "d", "unless": "nope"}],
    }
    with pytest.raises(ValueError, match="never establishes"):
        _env(reward_terms=[{"source": "environment"}, judge])
    judge["checks"][0]["unless"] = FAILED_WITH_NO_RUNS_LEFT
    _env(reward_terms=[{"source": "environment"}, judge])


def test_a_submission_passing_every_test_ends_the_episode():
    """Past an accept a resubmission can only lose the solve, so the accept ends the episode as the cap does."""
    env = _env()
    ids, _ = env.reset(["solve it"], [{"reasoning_effort": "high", **TESTS}])
    first = _step_submit(env, ids, "01")
    assert not first.done
    accepted = _step_submit(env, ids, "0123")
    traj = accepted.trajectory
    assert accepted.done and not accepted.truncated and traj.info["completed"]
    assert env._submissions(traj) == 2, "one of the three graded submissions is left unspent"
    assert traj.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.0


def test_an_accept_stands_against_a_later_submission_in_the_same_turn():
    """The episode ends after the turn that submitted the accept, so a submission later in that turn is
    refused unspent and unpaid, and grades nothing that could replace the solve."""
    env = _env(tool_success_reward=0.05)
    ids, _ = env.reset(["solve it"], [{"reasoning_effort": "high", **TESTS}])
    calls = [
        {
            "id": cid,
            "type": "function",
            "function": {"name": "submit_solution", "arguments": json.dumps({"code": code})},
        }
        for cid, code in (("a", "# 0123"), ("b", "# 0"))
    ]
    (step,) = env.step(ids, [""], [{"tool_calls": calls}])
    traj = step.trajectory
    assert traj.messages[-1].content == (
        "Not graded: an earlier submission already passed every test, so it stands and the task ends."
    )
    assert step.done and env._submissions(traj) == 1
    assert traj.info["submission_result"] == "Passed 4/4 test cases."
    components = traj.info[REWARD_COMPONENTS_KEY]
    assert components[OBJECTIVE_REWARD_KEY] == 1.0
    assert components["reward/resubmission"] == 0.0
    assert components["reward/turn_shaping"] == pytest.approx(0.05), "the refused call is not paid"


def test_a_graded_verdict_is_the_grade_alone_and_the_cap_still_ends_the_episode():
    """Every verdict the model reads is the grade and nothing about what is left: the submissions left are
    never stated, while the third graded submission of the ``high`` budget still ends the episode."""
    env = _env()
    ids, _ = env.reset(["solve it"], [{"reasoning_effort": "high", **TESTS}])
    steps, replies = [], []
    for program in ("0", "01", "012"):
        steps.append(_step_submit(env, ids, program))
        replies.append(steps[-1].trajectory.messages[-1].content)
    assert replies == [
        "Passed 1/4 test cases.\nTests 2, 3, 4: FAIL",
        "Passed 2/4 test cases.\nTests 3, 4: FAIL",
        "Passed 3/4 test cases.\nTest 4: FAIL",
    ]
    assert [step.done for step in steps] == [False, False, True]
    traj = steps[-1].trajectory
    assert traj.info["completed"] and not traj.truncated
    assert traj.info[EPISODE_TOOL_BUDGETS_KEY]["submit_solution"] == 3 == env._submissions(traj)
    assert traj.info["submission_result"] == replies[-1], "the record keeps the verdict alone"

    ids, _ = env.reset(["solve it"], [{"reasoning_effort": "high", **TESTS}])
    accepted = _step_submit(env, ids, "0123").trajectory
    assert accepted.messages[-1].content == "Passed 4/4 test cases."
    assert not any(retired_budget_phrases(m.content) for m in accepted.messages if m.content)


def test_a_never_submitted_episode_grades_zero():
    components, _ = _graded(_env(), [])
    assert components[OBJECTIVE_REWARD_KEY] == 0.0
    assert components["reward/submission"] == 0.0


@pytest.mark.parametrize("programs", [["0"], ["0", "012"], ["012", "0"], ["0", "012", "0123"]])
def test_every_graded_submission_after_the_first_pays_the_flat_price(programs):
    components, traj = _graded(_env(), programs)
    assert components["reward/resubmission"] == pytest.approx(-PENALTY * (len(programs) - 1))
    assert len(traj.info[SUBMISSION_PASS_FRACS_KEY]) == len(programs)


def test_the_task_message_states_neither_the_price_nor_the_budget():
    """The price is still charged (``test_every_graded_submission_after_the_first_pays_the_flat_price``)."""
    for env in (
        _env(),
        _env(resubmission_penalty=0.0),
        _env(reasoning_effort_profiles={"high": {"max_submissions": 1}}),
    ):
        stated = _episode(env).messages[-1].content
        assert PRICE_RULE not in stated and "graded submission" not in stated, stated
        assert not retired_budget_phrases(stated), stated


def test_the_behavior_counter_is_the_share_of_resubmissions_that_improved():
    env = _env()
    _, traj = _graded(env, ["0", "012", "01"])
    assert env.rollout_metrics(traj)["episode/resubmission_improved"] == pytest.approx(0.5)
    _, rebound = _graded(env, ["012", "0", "01"])
    assert env.rollout_metrics(rebound)["episode/resubmission_improved"] == 0.0, (
        "beating the last is not beating the best"
    )
    _, once = _graded(env, ["0123"])
    assert "episode/resubmission_improved" not in env.rollout_metrics(once), "no resubmission, no share"


@pytest.mark.parametrize(
    ("result", "stdin", "noted"),
    [
        # No input, whatever the run printed or raised (a clean exit's reply leaves stderr out).
        (SandboxResult(stdout="", returncode=0), "", True),
        (SandboxResult(stdout="", stderr="debug: read nothing", returncode=0), "", True),
        (SandboxResult(stdout=" \n", returncode=0), "", True),
        (SandboxResult(stdout="42\n", returncode=0), "", True),
        (SandboxResult(stdout="", stderr="ValueError: invalid literal for int()", returncode=1), "", True),
        (SandboxResult(stdout="3\n", stderr="IndexError: list index out of range", returncode=1), "", True),
        # Real input.
        (SandboxResult(stdout="", stderr="ValueError: invalid literal for int()", returncode=1), "5\n", False),
        (SandboxResult(stdout="", returncode=0), "5\n", False),
        (SandboxResult(stdout="42\n", returncode=0), "5\n", False),
        # Whitespace alone is no input.
        (SandboxResult(stdout="", returncode=0), " \n\t", True),
        (SandboxResult(stdout="0\n", returncode=0), "\n", True),
        # A loop on end-of-file ran on nothing too.
        (SandboxResult(timed_out=True), "", True),
        # A build that failed, or ran past the compile limit, ran nothing.
        (SandboxResult(stderr="main.py: error: bad", returncode=1, compile_failed=True), "", False),
        (SandboxResult(stderr="compilation timed out after 10 s", compile_failed=True), "", False),
    ],
)
def test_a_scratchpad_run_on_no_input_names_it(result, stdin, noted):
    """Every call here spends its slot and is booked as a run; one given no input that built ends its reply with
    the no-stdin note, the run's own output unchanged before it."""
    env = _env(sandbox=StubSandbox(result))
    traj = _episode(env)
    arguments = {"code": "print(int(input()))", **({"stdin": stdin} if stdin else {})}
    (call,), _ = env._execute_tool_calls([NativeToolCall(id="c", name="python_repl", arguments=arguments)], traj)
    observation = call.content
    assert (NO_STDIN_NOTE in observation) is noted, observation
    assert call.success and env._test_calls(traj) == 1
    if noted and not result.timed_out:
        assert observation == f"{format_sandbox_repl_output(result, 1.0)}\n{NO_STDIN_NOTE}", observation


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
