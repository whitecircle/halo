#!/usr/bin/env python
import asyncio
import dataclasses
import json
import logging
import time
import warnings

import httpx
import numpy as np
import pytest

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.environment_base import AsyncEnvironmentBase, EnvironmentBase
from halo.environments.episodes.episode_keys import (
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
    REWARD_COMPONENTS_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.protocols.mcp import (
    MCP_SERVERS,
    build_mcp_environment,
    get_mcp_server_config,
)
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment, NativeToolUseEnvironment
from halo.environments.protocols.react import (
    ReActEnvironment,
    build_react_math_environment,
    build_react_search_environment,
    parse_react_output,
)
from halo.environments.registry import build_environment, get_registered_environments, register_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.ray_actors import RolloutManager
from halo.environments.sandbox.results import SandboxResult
from halo.environments.tasks.coding.code_contests import CodeContestsEnvironment
from halo.environments.tasks.coding.grading import run_solution_against_tests
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tasks.qa import (
    ExamQAEnvironment,
    build_qa_search_environment,
    multiple_choice_match,
    render_choices,
)
from halo.environments.tools import web_search as ws
from halo.environments.tools.definitions import NativeTool, NativeToolCall, NativeToolRegistry, ToolParameter
from halo.environments.tools.toolsets import (
    build_code_tools,
    build_combined_tools,
    build_math_tools,
    build_python_tools,
    build_search_tools,
    build_simulated_file_tools,
)
from halo.environments.tools.web_search import _format_results, async_web_search, web_search, web_search_raw
from halo.rewards.graders.matching import exact_match, is_correct_answer, normalize_text, numeric_match
from halo.rewards.terms import OBJECTIVE_REWARD_KEY, EnvironmentTerm
from tests.common.code_contests import StubSandbox


@pytest.fixture
def allow_mock_search(monkeypatch):
    """Opt into the fabricated-results search backend: ``build_search_tools`` refuses an unselectable backend at
    construction."""
    monkeypatch.setenv("HALO_ALLOW_MOCK_SEARCH", "1")


@pytest.fixture
def keenable_http(monkeypatch):
    """Answer both search transports with one Keenable result and record each request, with ``KEENABLE_API_KEY`` set.
    The result is shaped as the API returns it: ``description`` empty, multi-line page text in ``snippet``."""
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        text = "Paris is the capital\nand largest city of France.\n\n" + "x" * 2000
        result = {"title": "Paris", "url": "https://en.wikipedia.org/wiki/Paris", "description": "", "snippet": text}
        return httpx.Response(200, json={"results": [result]})

    transport = httpx.MockTransport(handler)
    async_client = httpx.AsyncClient

    def request(method, url, **kwargs):
        with httpx.Client(transport=transport) as client:
            return client.request(method, url, **kwargs)

    monkeypatch.setattr(ws.httpx, "request", request)
    monkeypatch.setattr(ws.httpx, "AsyncClient", lambda **kwargs: async_client(transport=transport, **kwargs))
    monkeypatch.setenv("KEENABLE_API_KEY", "kn-test")
    return sent


def test_message_creation():
    msg = Message(role="user", content="Hello")
    assert msg.role == "user"
    assert msg.content == "Hello"

    d = msg.to_dict()
    assert d["role"] == "user"
    assert d["content"] == "Hello"

    user_msg = Message.user("User content")
    assert user_msg.role == "user"

    assistant_msg = Message.assistant("Assistant content")
    assert assistant_msg.role == "assistant"

    system_msg = Message.system("System content")
    assert system_msg.role == "system"

    tool_msg = Message.tool("Result", "tool_123", "my_tool")
    assert tool_msg.role == "tool"
    assert tool_msg.tool_call_id == "tool_123"
    assert tool_msg.name == "my_tool"

    msg2 = Message.from_dict({"role": "user", "content": "Test"})
    assert msg2.role == "user"
    assert msg2.content == "Test"


def test_trajectory_tool_messages_are_not_turns():
    """Counting a tool observation would spend ``max_turns`` on observations."""
    traj = Trajectory()
    traj.add_message(Message.user("What is the square root of 144?"))
    traj.add_message(Message.assistant('Action: calculate(expression="sqrt(144)")'))
    traj.add_message(Message.tool("12.0", "call_001", "calculate"))
    traj.add_message(Message.assistant("Final Answer: 12"))

    assert traj.num_turns == 2
    assert [m.role for m in traj.messages] == ["user", "assistant", "tool", "assistant"]


def test_append_to_last_user_refuses_a_trajectory_without_a_user_message():
    traj = Trajectory()
    with pytest.raises(ValueError, match="no user message"):
        traj.append_to_last_user("\n\nEach test of this problem runs under 5 s.")
    traj.add_message(Message.system("s"))
    traj.add_message(Message.user("q"))
    traj.add_message(Message.assistant("a"))
    traj.append_to_last_user(" + more")
    assert [m.content for m in traj.messages] == ["s", "q + more", "a"]


class SimpleTestEnvironment:
    def __init__(self, max_turns: int = 5):
        class TestEnv(EnvironmentBase):
            def _reset_single(self, prompt, context=None):
                traj = Trajectory()
                traj.add_message(Message.user(str(prompt)))
                traj.info["expected"] = (context or {}).get("answer", "42")
                return traj

            def _step_single(self, trajectory, action, context=None):
                done = "Final Answer:" in action
                trajectory.info["completed"] = done
                return trajectory, 0.1, done, False, {}

            def _grade_episode(self, trajectory, context=None):
                expected = trajectory.info.get("expected", "42")
                solved = trajectory.info.get("completed") and str(expected) in str(trajectory.messages[-1].content)
                return EpisodeGrade(1.0 if solved else 0.0)

        self.env = TestEnv(max_turns=max_turns)

    def get_env(self):
        return self.env


def test_base_environment_reset():
    test_env = SimpleTestEnvironment()
    env = test_env.get_env()

    prompts = ["What is 6 * 7?", "What is 2 + 2?"]
    contexts = [{"answer": "42"}, {"answer": "4"}]

    episode_ids, steps = env.reset(prompts, contexts)

    assert len(episode_ids) == 2
    assert len(steps) == 2

    assert steps[0].observation[0]["content"] == "What is 6 * 7?"
    assert not steps[0].done

    trajs = env.get_trajectories(episode_ids)
    assert len(trajs) == 2
    assert trajs[0].info["expected"] == "42"
    assert trajs[1].info["expected"] == "4"


def test_base_environment_step():
    test_env = SimpleTestEnvironment()
    env = test_env.get_env()

    prompts = ["What is 6 * 7?"]
    contexts = [{"answer": "42"}]

    episode_ids, steps = env.reset(prompts, contexts)
    episode_id = episode_ids[0]

    steps = env.step([episode_id], ["Let me think..."])
    assert len(steps) == 1
    assert not steps[0].done

    steps = env.step([episode_id], ["Final Answer: 42"])
    assert steps[0].done
    # The base prices the episode at its end: the two accrued step deltas plus the grade at weight 1.
    traj = steps[0].trajectory
    assert traj.info[REWARD_COMPONENTS_KEY] == {
        "reward/turn_shaping": pytest.approx(0.2),
        OBJECTIVE_REWARD_KEY: 1.0,
    }
    assert traj.total_reward == pytest.approx(1.2)


def test_base_environment_max_turns():
    test_env = SimpleTestEnvironment(max_turns=2)
    env = test_env.get_env()

    episode_ids, steps = env.reset(["Test"])
    episode_id = episode_ids[0]

    # max_turns=2, so the second step truncates.
    env.step([episode_id], ["Step 1"])
    steps = env.step([episode_id], ["Step 2"])

    assert steps[0].done
    assert steps[0].truncated
    assert steps[0].trajectory.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 0.0


def test_environment_cleanup():
    test_env = SimpleTestEnvironment()
    env = test_env.get_env()

    episode_ids, _ = env.reset(["Test"])

    trajs = env.get_trajectories(episode_ids)
    assert trajs[0] is not None

    env.step(episode_ids, ["Final Answer: done"])
    env.cleanup(episode_ids)

    trajs = env.get_trajectories(episode_ids)
    assert trajs[0] is None


def test_native_tool_registry():
    registry = NativeToolRegistry()

    tool1 = NativeTool(
        name="tool1",
        description="First tool",
        parameters=[],
        handler=lambda: "result1",
    )
    tool2 = NativeTool(
        name="tool2",
        description="Second tool",
        parameters=[],
        handler=lambda: "result2",
    )

    registry.register(tool1).register(tool2)

    assert len(registry) == 2
    assert registry.names() == ["tool1", "tool2"]
    assert registry.get("tool1") is tool1
    assert registry.get("nonexistent") is None

    tools = registry.to_openai_tools()
    assert len(tools) == 2


def test_build_math_tools():
    registry = build_math_tools()

    assert "calculate" in registry.names()

    calc_tool = registry.get("calculate")

    result = calc_tool.execute(expression="2 + 3 * 4")
    assert result == "14"

    result = calc_tool.execute(expression="sqrt(16)")
    assert result == "4.0"

    result = calc_tool.execute(expression="1/0")
    assert "Error" in result


def test_build_python_tools():
    registry = build_python_tools()
    python_tool = registry.get("python")

    result = python_tool.execute(code="2 ** 10")
    assert result == "1024"

    result = python_tool.execute(code="for i in range(3): print(i)")
    assert "0" in result and "1" in result and "2" in result


def test_build_search_tools(allow_mock_search):
    registry = build_search_tools(backend="mock")

    assert "web_search" in registry.names()
    assert len(registry) == 1

    search_tool = registry.get("web_search")
    result = search_tool.execute(query="Python programming")
    assert "Python programming" in result


def test_build_simulated_file_tools():
    registry = build_simulated_file_tools()

    assert "list_files" in registry.names()
    assert "read_file" in registry.names()
    assert "write_file" in registry.names()
    assert len(registry) == 3

    list_tool = registry.get("list_files")
    result = list_tool.execute(directory="/home/user")
    assert "notes.txt" in result or "No files" not in result

    read_tool = registry.get("read_file")
    result = read_tool.execute(path="/home/user/notes.txt")
    assert "notes" in result.lower() or "Error" not in result or "My notes" in result

    write_tool = registry.get("write_file")
    result = write_tool.execute(path="/home/user/test.txt", content="Hello World")
    assert "Successfully" in result or "wrote" in result.lower()


def test_build_code_tools_named_repl():
    registry = build_code_tools(language="python", tool_name="python_repl")

    assert "python_repl" in registry.names()
    assert len(registry) == 1

    python_repl = registry.get("python_repl")

    result = python_repl.execute(code="sum(range(10))")
    assert result == "45"

    # Multi-statement code forces the exec path.
    result = python_repl.execute(code="x = 5\nprint(x * 2)")
    assert "10" in result

    result = python_repl.execute(code="sqrt(144)")
    assert "12" in result


def test_parse_react_output_thought_action():
    text = """Thought: I need to calculate 2 + 2
Action: calculate(expression="2 + 2")"""

    step = parse_react_output(text)

    assert step.thought == "I need to calculate 2 + 2"
    assert step.action == "calculate"
    assert step.action_args == {"expression": "2 + 2"}
    assert not step.has_final_answer


def test_parse_react_output_reads_a_triple_quoted_code_argument_whole():
    """Read by pattern alone, the value stops at its first matching quote and the code's ``x = 5`` line becomes an
    argument of its own."""
    text = "Thought: compute\nAction: python(code='''import math\nx = 5\nprint(math.sqrt(x), \"done\")''')"
    step = parse_react_output(text)
    assert step.action == "python"
    assert step.action_args == {"code": 'import math\nx = 5\nprint(math.sqrt(x), "done")'}


def test_parse_react_output_reads_a_call_with_a_comment_after_its_last_argument():
    """Wrapped on one line, the comment swallows the call's close, and the pattern reader takes the triple quotes for
    an empty string."""
    step = parse_react_output("Thought: t\nAction: python(\n    code='''\nprint(1)\n''',  # run it\n)")
    assert step.action_args == {"code": "\nprint(1)\n"}


def test_parse_react_output_keeps_the_pattern_for_text_that_is_no_python_call():
    step = parse_react_output('Thought: t\nAction: search(query="a b", filters={"exact": true}, limit=3)')
    assert step.action_args == {"query": "a b", "filters": {"exact": True}, "limit": 3}


@pytest.mark.parametrize(
    ("action", "parsed"),
    [
        ('calculate(expression="2 + 2")', ("calculate", {"expression": "2 + 2"})),
        ('calculate: expression="2 + 2"', ("calculate", {"expression": "2 + 2"})),
        ("list_files", ("list_files", {})),
        ("not a call!", (None, None)),
    ],
    ids=["call", "colon", "bare", "none"],
)
def test_parse_react_output_reads_every_action_spelling(action, parsed):
    """``tool(arg=...)`` and ``tool: arg=...`` carry the same arguments; a bare name calls with none."""
    step = parse_react_output(f"Thought: t\nAction: {action}")
    assert (step.action, step.action_args) == parsed


def test_parse_react_output_final_answer():
    text = """Thought: I have the answer now
Final Answer: 42"""

    step = parse_react_output(text)

    assert step.thought == "I have the answer now"
    assert step.has_final_answer
    assert step.final_answer == "42"


def test_parse_react_output_json_action():
    text = """Thought: Let me search
Action: {"name": "web_search", "arguments": {"query": "python tutorials"}}"""

    step = parse_react_output(text)

    assert step.action == "web_search"
    assert step.action_args == {"query": "python tutorials"}


def test_parse_react_output_malformed_json_degrades_instead_of_raising():
    """A string under ``function`` raises AttributeError out of ``env.step``, and the Ray actor turns the episode
    into an errored zero. A malformed action degrades to no usable action, which the protocol answers with a
    retry hint."""
    malformed = [
        '{"function": "calculate"}',  # `function` a string, not an object
        '{"function": null, "name": null}',
        '{"name": {"nested": 1}, "arguments": {}}',
        '{"name": "calculate", "arguments": [1, 2]}',
    ]
    for action in malformed:
        step = parse_react_output(f"Thought: t\nAction: {action}")
        assert step.action is None or isinstance(step.action, str), action
        assert step.action_args is None or isinstance(step.action_args, dict), action


@pytest.mark.parametrize(
    "action",
    [
        "run(code={[1]: 2})",
        "run(code=" + "[" * 100_000 + "1])",
        '{"name": "run", "arguments": ' + "[" * 100_000 + "]" * 100_000 + "}",
        '{"name": "run", "arguments": {"code": ' + "1" * 5000 + "}}",
        "run(code=[" + "1" * 5000 + "])",
        "run: code=[" + "1" * 5000 + "]",
    ],
    ids=[
        "unhashable-key",
        "deep-pattern-value",
        "deep-json-action",
        "huge-int-json-action",
        "huge-int-call-value",
        "huge-int-colon-value",
    ],
)
def test_a_react_action_no_literal_can_build_degrades_instead_of_voiding_the_episode(action):
    """An unhashable key, deep nesting or a 4300+-digit integer raises out of the literal and JSON readers;
    uncaught, the policy voids its own episode."""
    registry = NativeToolRegistry().register(
        NativeTool(name="run", description="run", parameters=[], handler=lambda **kwargs: "ran")
    )
    env = ReActEnvironment(tool_registry=registry, max_turns=3)
    ids, _ = env.reset(["task"], [{"answer": "4"}])
    (step,) = env.step(ids, [f"Thought: t\nAction: {action}"], [{}])
    assert not step.done


def test_parse_react_output_reads_an_escape_python_rejects_without_a_syntax_warning():
    """A regex escape in a code argument is read as Python reads it, silently: a ``SyntaxWarning`` per parse would
    print once per action."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        step = parse_react_output("Thought: t\nAction: python(code=\"import re; re.findall('\\d', 'a1')\")")
    assert step.action_args == {"code": "import re; re.findall('\\d', 'a1')"}
    assert not [w for w in caught if issubclass(w.category, SyntaxWarning)]


@pytest.mark.parametrize(
    "second",
    [
        'Action: calculate(expression="10*10")',
        'Action: python(code="print(5)")',
        'ACTION: {"name": "python"}',
        'Thought: next\nAction: calculate(expression="10*10")',
    ],
    ids=["same-tool", "other-tool", "json", "thought-between"],
)
def test_parse_react_output_runs_the_first_of_two_actions_with_its_own_arguments(second):
    """A turn holding a second ``Action:`` runs its first, as one that runs on into a made-up ``Observation`` does;
    read together, the first tool would run with the later call's arguments."""
    step = parse_react_output(f'Thought: t\nAction: calculate(expression="1+1")\n{second}')
    assert (step.action, step.action_args) == ("calculate", {"expression": "1+1"})


@pytest.mark.parametrize("label", ["Thought", "THOUGHT", "Think", "THINK", "Reasoning", "REASONING"])
def test_parse_react_output_ends_the_action_at_a_thought_line(label):
    """Read into the call, the Thought line leaves it unparseable and the turn gets the format hint."""
    step = parse_react_output(f'Thought: t\nAction: calculate(expression="1+1")\n{label}: that should do it')
    assert (step.action, step.action_args) == ("calculate", {"expression": "1+1"})


@pytest.mark.parametrize(
    "line",
    ["action = x + 1", "action: int = x + 1", "thought: int = x + 1", "Action = x + 1"],
    ids=["action-assignment", "action-annotation", "thought-annotation", "Action-assignment"],
)
def test_parse_react_output_keeps_a_code_line_that_starts_with_action_or_thought(line):
    code = f"x = 1\n{line}\nprint(x)"
    step = parse_react_output(f"Thought: t\nAction: python(code='''{code}''')")
    assert step.action_args == {"code": code}


@pytest.mark.parametrize(
    "line",
    [
        "answer: int = x",
        "Answer: int = x",
        "observation = x + 2",
        "observations.append(x)",
        "Thought: int = x",
        "Action: int = x",
        "Action: print(x)",
    ],
    ids=["answer", "Answer", "observation", "observations", "Thought", "Action", "Action-call"],
)
@pytest.mark.parametrize("quote", ['"""', "'''", '"', "'"], ids=["triple-double", "triple-single", "double", "single"])
def test_parse_react_output_reads_no_label_inside_a_call_argument(line, quote):
    """Read as a label, an ``answer:`` line drops the call for a Final Answer, and the others cut the call mid-code.
    A one-quote string spanning lines is no Python literal, but the pattern reader takes it."""
    code = f"x = 2 + 2\n{line}\nprint(x)"
    step = parse_react_output(f"Thought: t\nAction: python(code={quote}{code}{quote})")
    assert (step.thought, step.action, step.action_args, step.final_answer) == ("t", "python", {"code": code}, None)


@pytest.mark.parametrize(
    ("action", "args"),
    [
        ("python(code='''\nprint(\")\")\nanswer: int = 4''')", {"code": '\nprint(")")\nanswer: int = 4'}),
        ("python(code='''\n# it's four\nanswer: int = 4''')", {"code": "\n# it's four\nanswer: int = 4"}),
        ("run(sizes=[(1, 2)], code='''\nanswer: int = 4''')", {"sizes": [(1, 2)], "code": "\nanswer: int = 4"}),
        ("python (code='''\nanswer: int = 4''')", {"code": "\nanswer: int = 4"}),
        ("python(  # step 1)\n    code='''\nanswer: int = 4''')", {"code": "\nanswer: int = 4"}),
        ("python(code=r'''\nanswer: int = 4\n''')", {"code": "\nanswer: int = 4\n"}),
    ],
    ids=[
        "bracket-in-string",
        "quote-in-triple-quotes",
        "nested-brackets",
        "space-before-bracket",
        "bracket-in-comment",
        "string-prefix",
    ],
)
def test_parse_react_output_reads_the_arguments_to_their_closing_bracket(action, args):
    """A bracket inside a string literal or a comment closes nothing, a lone quote inside triple quotes opens nothing,
    an inner bracket's close is not the call's, and a quote after a string prefix still opens a string."""
    step = parse_react_output(f"Thought: t\nAction: {action}")
    assert (step.action_args, step.final_answer) == (args, None)


@pytest.mark.parametrize(
    ("action", "answer"),
    [
        ('calculate(\n    expression="1+1", # don\'t change this\n)', "2 (it's two)"),
        ('calculate(\n    expression="1+1",  # the \'90s way\n)', "2 (it's two)"),
        ("web_search(query=O'Reilly)", "A publisher (that's the answer)"),
    ],
    ids=["apostrophe-in-comment", "quote-in-comment", "apostrophe-in-unquoted-value"],
)
def test_parse_react_output_reads_a_final_answer_after_a_stray_quote_in_a_call(action, answer):
    """A quote in a comment or inside an unquoted word opens nothing: read as a string, it would carry the search for
    the call's close past the Final Answer line, which the call would then hide."""
    step = parse_react_output(f"Thought: t\nAction: {action}\nFinal Answer: {answer}")
    assert step.final_answer == answer


@pytest.mark.parametrize(
    "action", ['calculate(expression="1+1"', "web_search(query=#tag)"], ids=["call-left-open", "close-in-comment"]
)
def test_parse_react_output_reads_a_final_answer_after_a_call_left_open(action):
    """The ``)`` in the answer balances a call left open, or one whose close a comment took, but the line break before
    the answer is outside any string, so the answer is still read."""
    step = parse_react_output(f"Thought: t\nAction: {action}\nFinal Answer: 1) two")
    assert step.final_answer == "1) two"


@pytest.mark.parametrize(
    "action",
    ["python(code='''\nAnswer: 4\n''']", "python(sizes=[1, 2), code='''\nAnswer: 4\n''')"],
    ids=["closed-by-another-kind", "inner-bracket-closed-by-the-call's"],
)
def test_parse_react_output_reads_a_label_in_a_call_no_matching_bracket_closes(action):
    """A closing bracket of another kind than its opener closes nothing, so the call counts as left open and the lines
    of its string keep their labels."""
    step = parse_react_output(f"Thought: t\nAction: {action}")
    assert (step.action, step.final_answer) == (None, action.partition("Answer: ")[2])


def test_parse_react_output_reads_no_label_inside_a_json_action():
    """An escaped quote stays inside its string, so the raw line break after it is still inside the string."""
    step = parse_react_output(
        'Thought: t\nAction: {"name": "python", "arguments": {"code": "s = \\"(\\"\nanswer: 4"}}'
    )
    assert step.final_answer is None


@pytest.mark.parametrize(
    ("after", "parsed"),
    [
        ("Observation: 4", ("python", None)),
        ("Observation: 4\nFinal Answer: 4", (None, "4")),
        ('Thought: next\nAction: calculate(expression="1+1")', ("python", None)),
    ],
    ids=["made-up-observation", "final-answer", "second-action"],
)
def test_parse_react_output_reads_labels_after_a_multi_line_call(after, parsed):
    """Labels count again once the call closes: a made-up Observation still ends the action, and a Final Answer
    still wins over it."""
    code = "\nanswer: int = 4\nAction: print(answer)\n"
    step = parse_react_output(f"Thought: t\nAction: python(code='''{code}''')\n{after}")
    assert (step.action, step.final_answer) == parsed


@pytest.mark.parametrize(
    ("first", "parsed"),
    [
        ('calculate(expression="1+1")', ("calculate", {"expression": "1+1"})),
        ('calculate: expression="1+1"', ("calculate", {"expression": "1+1"})),
        ("list_files", ("list_files", {})),
        ("web_search(query=O'Reilly)", ("web_search", {"query": "O'Reilly"})),
        ("web_search(query=C#)", ("web_search", {"query": "C#"})),
    ],
    ids=["call", "colon", "bare", "apostrophe-in-unquoted-value", "hash-in-unquoted-value"],
)
def test_parse_react_output_reads_no_label_inside_a_later_call(first, parsed):
    """A first action spelled without brackets, or with an apostrophe or a ``#`` in an unquoted value, still lets the
    later call's arguments be found."""
    second = "Action: python(code='''\nanswer: int = 4''')"
    step = parse_react_output(f"Thought: t\nAction: {first}\n{second}")
    assert (step.action, step.action_args, step.final_answer) == (*parsed, None)


def test_parse_react_output_reads_the_arguments_after_a_lowercase_action_label():
    """The parser takes ``Action:`` in any case, so the scan for a call's arguments must too."""
    step = parse_react_output("Thought: t\naction: python(code='''\nanswer: int = 4''')")
    assert (step.action, step.action_args, step.final_answer) == ("python", {"code": "\nanswer: int = 4"}, None)


def test_parse_react_output_credits_no_thought_from_inside_a_call():
    step = parse_react_output("Action: python(code='''\nthought: int = 4\nprint(thought)\n''')")
    assert (step.thought, step.action) == (None, "python")


def test_parse_react_output_reads_a_call_that_never_closes_line_by_line():
    """Where an unclosed call's arguments end is unknown, so its lines keep their labels and a Final Answer after it
    still ends the episode."""
    step = parse_react_output('Thought: t\nAction: calculate(expression="1+1"\nObservation: 2\nFinal Answer: 2')
    assert step.final_answer == "2"


def test_parse_react_output_is_linear_in_the_number_of_action_lines():
    """A lowercase ``action:`` line starts an action but does not end one, so finding each call with the whole action
    pattern would read every such line on to the end of the text. The budget is ~90x the linear cost and ~1/10 of the
    quadratic one."""
    text = "Thought: t\n" + "action: x\naction: f(x)\n" * 5000
    start = time.monotonic()
    step = parse_react_output(text)
    assert time.monotonic() - start < 1.0
    assert (step.action, step.final_answer) == (None, None)


def test_parse_react_output_numeric_args():
    text = """Thought: Calculate
Action: multiply(a=5, b=3.14)"""

    step = parse_react_output(text)

    assert step.action == "multiply"
    assert step.action_args["a"] == 5
    assert step.action_args["b"] == 3.14


def test_react_environment_basic():
    registry = build_math_tools()
    env = ReActEnvironment(tool_registry=registry, max_turns=5)

    episode_ids, steps = env.reset(["What is 25 * 4?"], [{"answer": "100"}])

    assert len(episode_ids) == 1

    action1 = """Thought: I need to multiply 25 by 4
Action: calculate(expression="25 * 4")"""

    steps = env.step(episode_ids, [action1])

    assert not steps[0].done
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.info["total_tool_calls"] == 1

    action2 = """Thought: The result is 100
Final Answer: 100"""

    steps = env.step(episode_ids, [action2])

    assert steps[0].done
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.info["completed"]
    assert traj.info["final_answer"] == "100"


def test_react_environment_reward():
    """A correct Final Answer earns the thought credit plus the objective at weight 1; ReAct has no
    protocol shaping component of its own."""
    registry = build_math_tools()
    env = ReActEnvironment(tool_registry=registry, max_turns=5, thought_reward=0.02)

    episode_ids, _ = env.reset(["Test"], [{"answer": "42"}])

    action = """Thought: The answer is 42
Final Answer: 42"""

    env.step(episode_ids, [action])

    traj = env.get_trajectories(episode_ids)[0]
    assert traj.info[REWARD_COMPONENTS_KEY] == {"reward/turn_shaping": pytest.approx(0.02), OBJECTIVE_REWARD_KEY: 1.0}
    assert traj.total_reward == pytest.approx(1.02)


def test_react_environment_unknown_tool():
    """One wording for both protocols: a message built here would show a Python list repr in registration order."""
    registry = build_math_tools()
    env = ReActEnvironment(
        tool_registry=registry,
        max_turns=5,
        tool_error_penalty=0.1,
    )

    episode_ids, _ = env.reset(["Test"])

    action = """Thought: Use a fake tool
Action: fake_tool(arg="test")"""

    env.step(episode_ids, [action])

    traj = env.get_trajectories(episode_ids)[0]
    observations = [
        m.content.removeprefix("Observation: ") for m in traj.messages if m.content.startswith("Observation: ")
    ]
    assert len(observations) > 0
    assert "Unknown tool 'fake_tool'" in observations[0]
    assert f"Available tools: {', '.join(sorted(registry.names()))}" in observations[0]
    assert "[" not in observations[0], f"tool list rendered as a repr, not prose: {observations[0]}"


def test_react_tool_that_raises_is_logged_and_charged(caplog):
    """Without the log the episode grades 0 with nothing saying why: the observation is trained on, not read by an
    operator."""

    def _explode(**_kwargs):
        raise RuntimeError("tool backend is down")

    registry = NativeToolRegistry()
    registry.register(
        NativeTool(
            name="calculate",
            description="calculate",
            parameters=[ToolParameter("expression", "string", "expr")],
            handler=_explode,
        )
    )
    env = ReActEnvironment(tool_registry=registry, max_turns=5, tool_error_penalty=0.1, thought_reward=0.0)
    episode_ids, _ = env.reset(["Test"])

    with caplog.at_level(logging.WARNING, logger="halo.environments.tools.accounting"):
        steps = env.step(episode_ids, ['Thought: compute\nAction: calculate(expression="1+1")'])

    assert any("raised during execution" in record.getMessage() for record in caplog.records), (
        "a raising ReAct tool must be logged; the observation alone never reaches an operator"
    )
    assert any(record.exc_info for record in caplog.records), "the traceback is what localizes the fault"
    assert steps[0].reward == pytest.approx(-0.1)


def test_native_call_missing_a_required_argument_is_a_refusal_not_a_fault(caplog):
    """A model that calls ``submit_solution`` with no ``code`` is charged the tool error and told which
    argument it dropped, without the traceback the log reserves for a tool that actually broke."""
    env = CodeContestsEnvironment(language="python", sandbox_backend="local", tool_error_penalty=0.05)
    caplog.clear()  # the local sandbox's once-per-process isolation warning fires at construction
    trajectory = Trajectory()
    trajectory.info.update(total_tool_calls=0, successful_tool_calls=0)
    call = NativeToolCall(id="1", name="submit_solution", arguments={})
    with caplog.at_level(logging.WARNING, logger="halo.environments.tools.accounting"):
        results, reward = env._execute_tool_calls([call], trajectory)

    assert results[0].success is False
    assert results[0].content == "Error: submit_solution: missing a required argument: 'code'"
    assert reward == pytest.approx(-0.05)
    assert trajectory.info["total_tool_calls"] == 1 and trajectory.info["successful_tool_calls"] == 0
    assert not caplog.records, "a refused call is control flow, not a tool fault: no warning, no traceback"


def test_react_call_missing_a_required_argument_is_a_refusal_not_a_fault(caplog):
    """The ReAct twin of the native refusal: charged, told, not traced."""
    registry = NativeToolRegistry()
    registry.register(
        NativeTool(
            name="calculate",
            description="calculate",
            parameters=[ToolParameter("expression", "string", "expr")],
            handler=lambda expression: "2",
        )
    )
    env = ReActEnvironment(tool_registry=registry, max_turns=5, tool_error_penalty=0.1, thought_reward=0.0)
    episode_ids, _ = env.reset(["Test"])
    with caplog.at_level(logging.WARNING, logger="halo.environments.tools.accounting"):
        steps = env.step(episode_ids, ["Thought: compute\nAction: calculate()"])

    assert steps[0].reward == pytest.approx(-0.1)
    assert steps[0].info["tool_error"] == "calculate: missing a required argument: 'expression'"
    assert not caplog.records, "a refused call is control flow, not a tool fault: no warning, no traceback"


def test_react_math_factory():
    """ReAct advertises its tools in the system prompt, never as a native ``tools=`` schema: the
    action is parsed out of plain text, so a server-side parser would strip it into a burnt turn."""
    env = build_react_math_environment(max_turns=10, reward_terms=[{"source": "environment", "weight": 2.0}])

    assert env.get_tools_schema() is None
    assert {"calculate", "python"}.issubset(env.registry.names())
    assert "calculate" in env.system_prompt and "python" in env.system_prompt
    assert [term.weight for term in env.reward_terms] == [2.0], "the factory forwards the reward terms"


def test_rollout_manager_round_robin():
    manager = RolloutManager(
        num_workers=2,
        env_type="react_math",
        env_config={},
        server_urls=["http://server1:8000", "http://server2:8000", "http://server3:8000"],
        rollout_config=RolloutConfig(),
        max_concurrent_rollouts=2,
    )

    # Stand-in actors: the real ones would need a live Ray cluster.
    manager._actors = ["actor0", "actor1"]
    manager._started = True

    actors = [manager._next_actor() for _ in range(4)]
    assert actors == ["actor0", "actor1", "actor0", "actor1"]


def test_build_environment_class_tuple():
    registry = build_math_tools()
    env = build_environment(
        (ReActEnvironment, {"tool_registry": registry, "max_turns": 5}),
        {},
    )
    assert env is not None
    assert isinstance(env, ReActEnvironment)


def test_registry_resolve_unknown():
    try:
        build_environment("nonexistent_env", {})
        raise AssertionError("Should raise ValueError")
    except ValueError as e:
        assert "Unknown environment type" in str(e)
        assert "nonexistent_env" in str(e)


def test_registry_forwards_environment_kwargs():
    """A dropped sandbox_backend is a silent isolation downgrade; a dropped max_submissions keeps the default
    budget."""
    env = build_environment(
        "code_contests",
        {"sandbox_backend": "local", "max_submissions": 3, "max_test_calls": 7, "max_turns": 9},
    )
    assert env.max_submissions == 3
    assert env.max_test_calls == 7
    assert env.max_turns == 9

    # The codeforces preset keeps its token-compare default while forwarding the extras.
    cf = build_environment("codeforces", {"max_submissions": 5})
    assert cf.grading_spec.comparison == "tokens"
    assert cf.max_submissions == 5


def test_registry_register_custom(isolated_registry):
    class TestCustomEnv(EnvironmentBase):
        def _reset_single(self, prompt, context=None):
            traj = Trajectory()
            traj.add_message(Message.user(str(prompt)))
            return traj

        def _step_single(self, trajectory, action, context=None):
            return trajectory, 0.0, True, False, {}

        def _grade_episode(self, trajectory, context=None):
            return EpisodeGrade(1.0)

    def factory(config):
        return TestCustomEnv(max_turns=config.get("max_turns", 5))

    register_environment("test_custom_env", factory)
    # The entry script refuses any environment_type absent from this listing.
    assert "test_custom_env" in get_registered_environments()

    env = build_environment("test_custom_env", {"max_turns": 3})
    assert env is not None
    assert isinstance(env, TestCustomEnv)


def test_registry_override(isolated_registry):
    def factory1(config):
        return "factory1"

    def factory2(config):
        return "factory2"

    register_environment("test_override_env", factory1)
    assert build_environment("test_override_env", {}) == "factory1"

    try:
        register_environment("test_override_env", factory2)
        raise AssertionError("Should raise ValueError")
    except ValueError:
        pass
    assert build_environment("test_override_env", {}) == "factory1", "a rejected register still replaced"

    register_environment("test_override_env", factory2, override=True)
    assert build_environment("test_override_env", {}) == "factory2"


def test_registry_resolve_swe():
    env = build_environment("swe", {"max_turns": 5})
    assert env is not None
    assert isinstance(env, SweEnvironment)


def test_code_environment_init():
    env = SweEnvironment(max_turns=10)

    tools_schema = env.get_tools_schema()
    tool_names = [t["function"]["name"] for t in tools_schema]

    assert "list_files" in tool_names
    assert "read_file" in tool_names
    assert "write_file" in tool_names
    assert "run_code" in tool_names


def test_code_environment_reset_step():
    env = SweEnvironment(max_turns=5)

    episode_ids, steps = env.reset(["Fix the bug in the code"], [{"answer": "fixed"}])

    assert len(episode_ids) == 1
    assert len(steps[0].observation) > 0

    tool_calls = [{"id": "call_1", "function": {"name": "run_code", "arguments": '{"code": "print(42)"}'}}]

    steps = env.step(episode_ids, ["Running code..."], [{"tool_calls": tool_calls}])
    assert not steps[0].done

    traj = env.get_trajectories(episode_ids)[0]
    assert traj.info["total_tool_calls"] == 1


async def test_async_base_environment():
    class TestAsyncEnv(AsyncEnvironmentBase):
        def _reset_single(self, prompt, context=None):
            traj = Trajectory()
            traj.add_message(Message.user(str(prompt)))
            return traj

        def _step_single(self, trajectory, action, context=None):
            done = "done" in action.lower()
            return trajectory, 0.1, done, False, {}

        def _grade_episode(self, trajectory, context=None):
            return EpisodeGrade(1.0)

        async def _reset_single_async(self, prompt, context=None):
            await asyncio.sleep(0.01)
            return self._reset_single(prompt, context)

        async def _step_single_async(self, trajectory, action, context=None):
            await asyncio.sleep(0.01)
            return self._step_single(trajectory, action, context)

    env = TestAsyncEnv(max_turns=5)

    episode_ids, steps = await env.reset_async(["Test1", "Test2"])

    assert len(episode_ids) == 2
    assert len(steps) == 2

    steps = await env.step_async(episode_ids, ["action1", "done"])

    assert not steps[0].done
    assert steps[1].done
    # The async path prices the finished episode the same way: the step delta plus the grade.
    assert steps[1].trajectory.total_reward == pytest.approx(1.1)
    assert steps[0].trajectory.total_reward == pytest.approx(0.1)


def test_mcp_server_presets():
    expected_servers = ["brave_search", "filesystem", "fetch", "memory", "github", "slack"]
    for server_name in expected_servers:
        assert server_name in MCP_SERVERS, f"Missing MCP server: {server_name}"

    for name, config in MCP_SERVERS.items():
        assert "command" in config, f"Missing 'command' in {name}"
        assert "args" in config, f"Missing 'args' in {name}"
        assert "env" in config, f"Missing 'env' in {name}"

        assert isinstance(config["args"], list), f"args should be list in {name}"
        assert isinstance(config["env"], list), f"env should be list in {name}"


def test_get_mcp_server_config():
    config = get_mcp_server_config("filesystem")
    assert config["command"] == "npx"
    assert "@modelcontextprotocol/server-filesystem" in " ".join(config["args"])

    config = get_mcp_server_config("brave_search")
    assert "BRAVE_API_KEY" in config["env"]

    config = get_mcp_server_config("github")
    assert "GITHUB_PERSONAL_ACCESS_TOKEN" in config["env"]

    try:
        get_mcp_server_config("nonexistent_server")
        raise AssertionError("Should raise ValueError for unknown server")
    except ValueError as e:
        assert "Unknown MCP server" in str(e)
        assert "nonexistent_server" in str(e)


def test_build_mcp_environment():
    env = build_mcp_environment(
        "filesystem",
        max_turns=10,
        reward_terms=[{"source": "environment", "weight": 1.5}],
    )

    assert env.server_command == "npx"
    assert env.max_turns == 10
    assert [term.weight for term in env.reward_terms] == [1.5]

    env2 = build_mcp_environment(
        "brave_search",
        env_vars={"BRAVE_API_KEY": "test-key"},
        max_turns=5,
    )

    assert env2.server_env == {"BRAVE_API_KEY": "test-key"}


def test_multi_tool_environment_with_all_tools(allow_mock_search):
    registry = build_combined_tools(search_backend="mock")
    env = NativeToolUseEnvironment(tool_registry=registry, max_turns=10)

    tools_schema = env.get_tools_schema()
    assert len(tools_schema) >= 6

    tool_names = [t["function"]["name"] for t in tools_schema]
    assert "calculate" in tool_names
    assert "python" in tool_names
    assert "web_search" in tool_names
    assert "list_files" in tool_names

    episode_ids, steps = env.reset(["Use various tools to help me"], [{"answer": "done"}])

    assert len(episode_ids) == 1

    tool_calls1 = [{"id": "call_1", "function": {"name": "calculate", "arguments": '{"expression": "2 * 3 + 4"}'}}]
    steps = env.step(episode_ids, ["Calculating..."], [{"tool_calls": tool_calls1}])
    assert not steps[0].done

    tool_calls2 = [{"id": "call_2", "function": {"name": "python", "arguments": '{"code": "sum([1,2,3,4,5])"}'}}]
    steps = env.step(episode_ids, ["Running Python..."], [{"tool_calls": tool_calls2}])
    assert not steps[0].done

    tool_calls3 = [{"id": "call_3", "function": {"name": "web_search", "arguments": '{"query": "Python tutorials"}'}}]
    steps = env.step(episode_ids, ["Searching..."], [{"tool_calls": tool_calls3}])
    assert not steps[0].done

    traj = env.get_trajectories(episode_ids)[0]
    assert traj.info["total_tool_calls"] == 3
    assert traj.info["successful_tool_calls"] == 3


def test_multi_tool_parallel_calls(allow_mock_search):
    registry = build_combined_tools(search_backend="mock")
    env = NativeToolUseEnvironment(
        tool_registry=registry,
        max_turns=10,
        max_tool_calls_per_turn=5,
    )

    episode_ids, _ = env.reset(["Multi-tool task"])

    tool_calls = [
        {"id": "call_a", "function": {"name": "calculate", "arguments": '{"expression": "10 + 20"}'}},
        {"id": "call_b", "function": {"name": "python", "arguments": '{"code": "2 ** 8"}'}},
        {"id": "call_c", "function": {"name": "web_search", "arguments": '{"query": "math"}'}},
    ]

    env.step(episode_ids, ["Using multiple tools..."], [{"tool_calls": tool_calls}])

    traj = env.get_trajectories(episode_ids)[0]
    assert traj.info["total_tool_calls"] == 3
    assert traj.info["successful_tool_calls"] == 3

    tool_messages = [m for m in traj.messages if m.role == "tool"]
    assert [m.tool_call_id for m in tool_messages] == ["call_a", "call_b", "call_c"]
    assert not any(m.content.startswith("Error") for m in tool_messages)


def test_tool_error_handling():
    def failing_tool(param: str) -> str:
        raise ValueError("Tool execution failed!")

    registry = NativeToolRegistry()
    registry.register(
        NativeTool(
            name="failing_tool",
            description="A tool that always fails",
            parameters=[ToolParameter("param", "string", "Input parameter")],
            handler=failing_tool,
        )
    )

    env = NativeToolUseEnvironment(
        tool_registry=registry,
        max_turns=5,
        tool_error_penalty=0.5,
    )

    episode_ids, _ = env.reset(["Test failure"])

    tool_calls = [{"id": "call_1", "function": {"name": "failing_tool", "arguments": '{"param": "test"}'}}]

    env.step(episode_ids, ["Using tool..."], [{"tool_calls": tool_calls}])

    traj = env.get_trajectories(episode_ids)[0]
    assert traj.info["total_tool_calls"] == 1
    assert traj.info["successful_tool_calls"] == 0

    tool_messages = [m for m in traj.messages if m.role == "tool"]
    assert len(tool_messages) == 1
    assert "Error" in tool_messages[0].content


def test_unknown_tool_handling():
    registry = build_math_tools()
    env = NativeToolUseEnvironment(
        tool_registry=registry,
        max_turns=5,
        tool_error_penalty=0.2,
    )

    episode_ids, _ = env.reset(["Test unknown tool"])

    tool_calls = [{"id": "call_1", "function": {"name": "nonexistent_tool", "arguments": '{"x": 1}'}}]

    env.step(episode_ids, ["Using unknown tool..."], [{"tool_calls": tool_calls}])

    traj = env.get_trajectories(episode_ids)[0]
    tool_messages = [m for m in traj.messages if m.role == "tool"]

    assert len(tool_messages) == 1
    assert traj.info["successful_tool_calls"] == 0
    assert "Unknown tool" in tool_messages[0].content


def test_react_search_environment():
    env = build_react_search_environment(max_turns=8, reward_terms=[{"source": "environment", "weight": 1.5}])

    assert env.get_tools_schema() is None
    assert "web_search" in env.registry.names()
    assert "web_search" in env.system_prompt

    episode_ids, _ = env.reset(["What is the capital of France?"], [{"answer": "Paris"}])

    action1 = """Thought: I need to search for this information
Action: web_search(query="capital of France")"""

    steps = env.step(episode_ids, [action1])
    assert not steps[0].done

    traj = env.get_trajectories(episode_ids)[0]
    assert traj.info["total_tool_calls"] == 1

    action2 = """Thought: I found the answer
Final Answer: Paris"""

    steps = env.step(episode_ids, [action2])
    assert steps[0].done
    assert traj.info["final_answer"] == "Paris"
    assert traj.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.5, "the factory forwards the term weight"


def test_react_environment_with_python_tool():
    env = build_react_math_environment(max_turns=10)

    episode_ids, _ = env.reset(["Calculate the factorial of 10"], [{"answer": "3628800"}])

    action1 = """Thought: I'll use Python to calculate factorial
Action: python(code="factorial(10)")"""

    steps = env.step(episode_ids, [action1])
    assert not steps[0].done

    traj = env.get_trajectories(episode_ids)[0]
    assert traj.info["total_tool_calls"] == 1

    observations = [
        m.content.removeprefix("Observation: ") for m in traj.messages if m.content.startswith("Observation: ")
    ]
    assert len(observations) > 0
    assert "3628800" in observations[-1]


def test_react_math_runs_a_python_call_whose_code_holds_an_answer_line():
    """Read as a label, the ``answer:`` line would end the episode with the code's tail as its Final Answer."""
    env = build_react_math_environment(max_turns=3)
    ids, _ = env.reset(["What is 2 + 2?"], [{"answer": "4"}])
    turn = 'Thought: compute\nAction: python(code="""\nx = 2 + 2\nanswer: int = x\nprint(answer)\n""")'
    (step,) = env.step(ids, [turn], [{}])
    assert not step.done
    assert step.trajectory.messages[-1].content == "Observation: 4"


def test_build_environment_native_coding():
    env = build_environment("native_coding", {"max_turns": 5})
    assert env is not None

    tools_schema = env.get_tools_schema()
    tool_names = [t["function"]["name"] for t in tools_schema]
    assert "python_repl" in tool_names


def test_build_environment_native_math():
    env = build_environment("native_math", {"max_turns": 5})

    tool_names = [t["function"]["name"] for t in env.get_tools_schema()]
    assert "calculate" in tool_names


def test_build_environment_react_math():
    env = build_environment("react_math", {"max_turns": 5})

    assert env.get_tools_schema() is None
    assert "calculate" in env.registry.names()


def test_build_environment_native_combined():
    env = build_environment("native_combined", {"max_turns": 10})
    assert env is not None

    tools_schema = env.get_tools_schema()
    tool_names = [t["function"]["name"] for t in tools_schema]

    assert "calculate" in tool_names
    assert "python" in tool_names
    assert "web_search" in tool_names


def test_build_environment_react_search():
    env = build_environment("react_search", {"max_turns": 5})
    assert env is not None

    # ReAct names its tools in the system prompt; it advertises no native tools= schema.
    assert env.get_tools_schema() is None
    assert "web_search" in env.registry.names()


async def test_async_concurrent_tool_execution():
    async def slow_tool(x: str) -> str:
        await asyncio.sleep(0.1)
        return f"Slow: {x}"

    async def fast_tool(x: str) -> str:
        await asyncio.sleep(0.01)
        return f"Fast: {x}"

    registry = NativeToolRegistry()
    registry.register(
        NativeTool(
            name="slow_tool",
            description="A slow tool",
            parameters=[ToolParameter("x", "string", "Input")],
            async_handler=slow_tool,
        )
    )
    registry.register(
        NativeTool(
            name="fast_tool",
            description="A fast tool",
            parameters=[ToolParameter("x", "string", "Input")],
            async_handler=fast_tool,
        )
    )

    env = AsyncNativeToolUseEnvironment(
        tool_registry=registry,
        max_turns=5,
        max_tool_calls_per_turn=5,
    )

    episode_ids, _ = await env.reset_async(["Test concurrent"])

    start = time.time()

    tool_calls = [
        {"id": "call_1", "function": {"name": "slow_tool", "arguments": '{"x": "a"}'}},
        {"id": "call_2", "function": {"name": "fast_tool", "arguments": '{"x": "b"}'}},
        {"id": "call_3", "function": {"name": "slow_tool", "arguments": '{"x": "c"}'}},
    ]

    await env.step_async(episode_ids, ["Concurrent tools"], [{"tool_calls": tool_calls}])

    elapsed = time.time() - start

    # Sequential would take 3 * 0.1 = 0.3 s; concurrent is closer to 0.1 s.
    assert elapsed < 0.25, f"Expected concurrent execution, but took {elapsed}s"

    traj = env.get_trajectories(episode_ids)[0]
    assert traj.info["total_tool_calls"] == 3
    assert traj.info["successful_tool_calls"] == 3


def test_web_search_mock_backend(monkeypatch):
    monkeypatch.setenv("HALO_ALLOW_MOCK_SEARCH", "1")

    result = web_search("quantum computing", backend="mock")
    assert "quantum computing" in result.lower()
    assert isinstance(result, str)
    assert len(result) > 0

    raw = web_search_raw("quantum computing", max_results=2, backend="mock")
    assert isinstance(raw, list)
    assert len(raw) == 2
    for r in raw:
        assert "title" in r
        assert "url" in r
        assert "snippet" in r


async def test_web_search_async_mock(monkeypatch):
    monkeypatch.setenv("HALO_ALLOW_MOCK_SEARCH", "1")

    result = await async_web_search("machine learning", backend="mock")
    assert "machine learning" in result.lower()
    assert isinstance(result, str)


def test_web_search_raises_on_backend_failure_no_mock_fabrication():
    """Returned on error, ``_search_mock()`` output would feed the model invented evidence and score a tool success."""

    def _boom(**kwargs):
        raise RuntimeError("network down")

    original = ws._BACKENDS["serper"]
    ws._BACKENDS["serper"] = dataclasses.replace(original, sync=_boom)
    try:
        with pytest.raises(RuntimeError):
            ws.web_search("anything", backend="serper")
        with pytest.raises(RuntimeError):
            ws.web_search_raw("anything", backend="serper")
    finally:
        ws._BACKENDS["serper"] = original


def test_a_failing_search_backend_is_logged_once_by_the_protocol(monkeypatch, caplog):
    """The backend fault reaches the log through the protocol that ran the tool, traceback included;
    a second warning from the search module would log the same failure twice per call."""

    def _boom(**kwargs):
        raise RuntimeError("network down")

    monkeypatch.setitem(ws._BACKENDS, "serper", dataclasses.replace(ws._BACKENDS["serper"], sync=_boom))
    env = NativeToolUseEnvironment(tool_registry=build_search_tools(backend="serper"), max_turns=3)
    ids, _ = env.reset(["task"])
    call = {"id": "c1", "function": {"name": "web_search", "arguments": '{"query": "q"}'}}
    with caplog.at_level(logging.DEBUG, logger="halo.environments"):
        env.step(ids, ["searching"], [{"finish_reason": "tool_calls", "tool_calls": [call]}])
    warnings_logged = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings_logged) == 1 and warnings_logged[0].exc_info is not None
    assert "network down" in env.get_trajectories(ids)[0].messages[-1].content


def test_web_search_format_results():
    assert _format_results([], max_results=5) == "No results found."

    results = [
        {"title": "Title 1", "url": "https://example.com/1", "snippet": "Snippet 1"},
        {"title": "Title 2", "url": "https://example.com/2", "snippet": "Snippet 2"},
    ]
    formatted = _format_results(results, max_results=5)
    assert "Title 1" in formatted
    assert "Title 2" in formatted
    assert "https://example.com/1" in formatted

    formatted_1 = _format_results(results, max_results=1)
    assert "Title 1" in formatted_1
    assert "Title 2" not in formatted_1


def test_web_search_invalid_backend():
    try:
        web_search("test", backend="nonexistent")
        raise AssertionError("Should have raised ValueError")
    except ValueError as e:
        assert "nonexistent" in str(e)


def test_mock_search_backend_is_not_selectable_from_a_config(monkeypatch):
    """Fabricated snippets pay ``tool_success_reward`` like a real search, so a training YAML naming
    ``mock`` must fail loudly instead of teaching the policy that invented evidence works."""
    monkeypatch.delenv("HALO_ALLOW_MOCK_SEARCH", raising=False)
    with pytest.raises(ValueError, match="HALO_ALLOW_MOCK_SEARCH"):
        web_search("test", backend="mock")


def test_mock_search_backend_is_available_to_an_opted_in_demo(monkeypatch):
    monkeypatch.setenv("HALO_ALLOW_MOCK_SEARCH", "1")
    assert "Wikipedia: pytest" in web_search("pytest", backend="mock")


def test_an_unselectable_search_backend_is_refused_when_the_ENV_IS_BUILT(monkeypatch):
    """Every protocol wraps tool execution in ``except Exception``, so a gate inside the handler lets the run
    proceed with every search erroring and charged."""
    monkeypatch.delenv("HALO_ALLOW_MOCK_SEARCH", raising=False)
    with pytest.raises(ValueError, match="HALO_ALLOW_MOCK_SEARCH"):
        build_search_tools(backend="mock")
    with pytest.raises(ValueError, match="Unknown search backend: nonexistent"):
        build_qa_search_environment(max_turns=3, search_backend="nonexistent")


async def test_keenable_posts_the_query_with_its_key_on_both_transports(keenable_http):
    web_search_raw("capital of France", max_results=3, backend="keenable")
    await async_web_search("capital of France", max_results=3, backend="keenable")
    assert len(keenable_http) == 2
    for request in keenable_http:
        assert (request.method, str(request.url)) == ("POST", "https://api.keenable.ai/v1/search")
        assert json.loads(request.content) == {"query": "capital of France", "max_results": 3}
        assert request.headers["X-API-Key"] == "kn-test"


def test_keenable_reads_its_page_text_from_snippet_on_one_line_capped(keenable_http):
    [result] = web_search_raw("capital of France", backend="keenable")
    assert (result["title"], result["url"]) == ("Paris", "https://en.wikipedia.org/wiki/Paris")
    assert result["snippet"].startswith("Paris is the capital and largest city of France. xxx")
    assert len(result["snippet"]) == 500


def test_keenable_is_auto_selected_by_its_key_after_the_other_keyed_backends(monkeypatch):
    """A run with no key stays on DuckDuckGo, and one that also sets an earlier backend's key keeps that backend."""
    for var in ("SERPER_API_KEY", "BRAVE_API_KEY", "TAVILY_API_KEY", "KEENABLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert ws._resolve_backend(None)[0] == "duckduckgo"
    monkeypatch.setenv("KEENABLE_API_KEY", "kn-test")
    assert ws._resolve_backend(None)[0] == "keenable"
    for var, backend in (("SERPER_API_KEY", "serper"), ("BRAVE_API_KEY", "brave"), ("TAVILY_API_KEY", "tavily")):
        monkeypatch.setenv(var, "test-key")
        assert ws._resolve_backend(None)[0] == backend
        monkeypatch.delenv(var)


def test_normalize_text():
    assert normalize_text("  The Answer is 42  ") == "42"
    assert normalize_text("\\boxed{42}") == "42"
    assert normalize_text("**Paris**") == "paris"
    assert normalize_text("Therefore, 100.") == "100"
    assert normalize_text("HELLO") == "hello"


def test_exact_match():
    assert exact_match("Paris", "paris")
    assert exact_match("42", "42")
    assert exact_match("  Hello World  ", "hello world")
    assert not exact_match("Paris", "London")


def test_numeric_match():
    assert numeric_match("42", "42")
    assert numeric_match("42.001", "42", rtol=0.01)
    assert numeric_match("3.14159", "3.14159")
    assert not numeric_match("42", "43")
    assert numeric_match("50%", "0.5")
    assert numeric_match("The answer is 110", "110")
    assert not numeric_match("no numbers here", "42")


def test_choices_render_with_the_letter_the_grader_scores():
    """MMLU ships bare option texts with an index answer, so each line must carry the letter the grader
    expects; a choice already labelled with its own letter is shown as written."""
    assert render_choices(["Mars", "Jupiter"]) == "A. Mars\nB. Jupiter"
    assert render_choices(["A: Mars", "B: Jupiter"]) == "A: Mars\nB: Jupiter"
    assert render_choices(["(A) Mars", "Jupiter"]) == "(A) Mars\nB. Jupiter"
    assert render_choices(["B: Mars"]) == "A. B: Mars", "a label naming another letter is option text"
    with pytest.raises(ValueError, match="gradable"):
        render_choices([str(i) for i in range(11)])


def test_multiple_choice_match():
    assert multiple_choice_match("The answer is B", "B")
    assert multiple_choice_match("(A)", "A")
    assert multiple_choice_match("C. Saturn", "C")
    assert multiple_choice_match("A", "A")
    assert not multiple_choice_match("A", "B")
    assert multiple_choice_match("I think the answer is (D)", "D")
    assert multiple_choice_match("B) Jupiter", "B")

    assert multiple_choice_match("The answer is F", "F")
    assert multiple_choice_match("(G)", "G")
    assert multiple_choice_match("H. Some option", "H")
    assert multiple_choice_match("J", "J")
    assert not multiple_choice_match("F", "G")

    # Prose that merely starts with the expected letter must not score as that choice.
    assert not multiple_choice_match("Although I'm not sure, the reasoning is complex", "A")
    assert not multiple_choice_match("Based on the above, several options apply", "B")


def test_is_correct_answer():
    assert is_correct_answer("42", "42")
    assert not is_correct_answer("wrong", "42")

    assert is_correct_answer("The result is 110", "110")

    # Substring containment is no match: it must not inflate the score
    # (an expected "7" inside "17" would otherwise score a full match).
    assert not is_correct_answer("17", "7")


def test_answer_grading_is_all_or_nothing():
    """A near-miss validates as wrong, priced at the term's full weight or 0, never a similarity-scaled credit."""
    assert is_correct_answer("42", "42")
    assert not is_correct_answer("wrong", "42")
    assert not is_correct_answer("Leonardo da Vinchi", "Leonardo da Vinci")

    env = NativeToolUseEnvironment(tool_registry=NativeToolRegistry(), max_turns=2)
    episode_ids, _ = env.reset(["Who painted the Mona Lisa?"] * 3, [{"answer": "Leonardo da Vinci"}] * 3)
    env.step(episode_ids, ["Leonardo da Vinci", "Leonardo da Vinchi", "Michelangelo"])
    objectives = [t.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] for t in env.get_trajectories(episode_ids)]
    assert objectives == [1.0, 0.0, 0.0]


def test_native_tool_use_reward_with_answer():
    registry = build_math_tools()
    env = NativeToolUseEnvironment(tool_registry=registry, max_turns=5)

    episode_ids, steps = env.reset(["What is 2 + 2?"], [{"answer": "4"}])

    # A plain-text response (no tool calls) ends the episode.
    env.step(episode_ids, ["The answer is 4"])
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.done
    assert traj.info[REWARD_COMPONENTS_KEY] == {
        "reward/turn_shaping": 0.0,
        "reward/tool_shaping": 0.0,
        OBJECTIVE_REWARD_KEY: 1.0,
    }
    assert traj.total_reward == 1.0

    env.cleanup(episode_ids)


def test_native_tool_use_reward_wrong_answer():
    registry = build_math_tools()
    env = NativeToolUseEnvironment(tool_registry=registry, max_turns=5)

    episode_ids, steps = env.reset(["What is 2 + 2?"], [{"answer": "4"}])

    env.step(episode_ids, ["The answer is 7"])
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.done
    assert traj.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 0.0
    assert traj.total_reward == 0.0
    assert not traj.episode_invalid

    env.cleanup(episode_ids)


def test_native_tool_use_reward_no_answer():
    """With no ``answer`` in the context, completing IS the objective: the episode grades 1."""
    registry = build_math_tools()
    env = NativeToolUseEnvironment(tool_registry=registry, max_turns=5)

    episode_ids, steps = env.reset(["Do something"], [{}])
    env.step(episode_ids, ["Done!"])
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.total_reward == 1.0

    env.cleanup(episode_ids)


def test_native_tool_use_null_answer_is_invalid_not_a_free_success():
    """Taking the completion fallback pays the full objective to any episode that finished, so the whole GRPO group
    learns only to stop."""
    env = NativeToolUseEnvironment(tool_registry=build_math_tools(), max_turns=5)

    episode_ids, _ = env.reset(["What is 2 + 2?"], [{"answer": None}])
    env.step(episode_ids, ["Done!"])
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.info["completed"] is True
    assert traj.total_reward == 0.0  # graded 0, never the completion payout
    assert traj.episode_invalid is True  # and dropped from the group baseline
    # Named where the all-invalid step halt and the eval runner read the cause.
    assert "null" in traj.info[EPISODE_INVALID_REASON_KEY]

    env.cleanup(episode_ids)


def test_react_null_answer_is_invalid_not_a_free_success():
    """Same contract as the native protocol's null cell: dropped from the baseline, never taught as a success."""
    env = build_react_math_environment(thought_reward=0.0)

    episode_ids, _ = env.reset(["What is 2 + 2?"], [{"answer": None}])
    env.step(episode_ids, ["Thought: add\nFinal Answer: 4"], [{}])
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.info["completed"] is True
    assert traj.total_reward == 0.0
    assert traj.info[EPISODE_INVALID_KEY] is True
    assert "null" in traj.info[EPISODE_INVALID_REASON_KEY]

    env.cleanup(episode_ids)


def test_react_missing_answer_key_still_pays_for_finishing():
    """With no ``answer`` key there is nothing to verify, and reaching a Final Answer is the objective."""
    env = build_react_math_environment(thought_reward=0.0)

    episode_ids, _ = env.reset(["What is 2 + 2?"], [{}])
    env.step(episode_ids, ["Thought: add\nFinal Answer: 4"], [{}])
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.total_reward == 1.0
    assert not traj.episode_invalid

    env.cleanup(episode_ids)


@pytest.mark.parametrize("step_context", [None, {"finish_reason": "stop"}], ids=["reset-context", "step-context"])
def test_react_grades_off_the_context_and_keeps_no_copy_of_the_answer(step_context):
    """A settled episode sheds its grading payload before it rides Ray and the TP broadcast. ReAct
    grades the answer off the row's context, as the native protocol does, so no copy of it outlives
    the grade in ``info``; the drivers' step context carries the row as well, and grades the same."""
    env = build_react_math_environment(thought_reward=0.0)
    answer = "4.000-graded"
    row = {"answer": answer}
    episode_ids, _ = env.reset(["What is 2 + 2?", "What is 2 + 2?"], [row, row])
    contexts = None if step_context is None else [{**row, **step_context}] * 2
    env.step(episode_ids, ["Thought: add\nFinal Answer: 4.000-graded", "Thought: add\nFinal Answer: 5"], contexts)
    right, wrong = env.get_trajectories(episode_ids)

    assert (right.total_reward, wrong.total_reward) == (1.0, 0.0)
    for traj in (right, wrong):
        assert answer not in repr({key: value for key, value in traj.info.items() if key != "final_answer"})


def test_qa_search_environment_correct_answer(allow_mock_search):
    env = build_qa_search_environment(max_turns=5, search_backend="mock")

    episode_ids, _ = env.reset(
        ["What year was the Eiffel Tower completed?"],
        [{"answer": "1889"}],
    )

    # The zero-tool-call price is ``no_tool_use_penalty`` (default 0), so a correct answer scores exactly 1.0; charging
    # ``tool_error_penalty`` too would double-bill.
    env.step(episode_ids, ["1889"])
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.done
    assert abs(traj.total_reward - 1.0) < 1e-9, traj.total_reward

    env.cleanup(episode_ids)


def test_no_tool_use_is_charged_once_by_the_dedicated_knob(allow_mock_search):
    """Costs exactly ``no_tool_use_penalty``, once, under ``reward/tool_shaping``."""
    env = build_qa_search_environment(max_turns=5, search_backend="mock", no_tool_use_penalty=0.3)
    episode_ids, _ = env.reset(["Q?"], [{"answer": "A"}])
    env.step(episode_ids, ["A"])
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.info[REWARD_COMPONENTS_KEY] == {
        "reward/turn_shaping": 0.0,
        "reward/tool_shaping": pytest.approx(-0.3),
        OBJECTIVE_REWARD_KEY: 1.0,
    }
    assert abs(traj.total_reward - 0.7) < 1e-9, traj.total_reward  # 1.0 objective - 0.3 once, not twice
    env.cleanup(episode_ids)


def test_qa_search_environment_wrong_answer(allow_mock_search):
    env = build_qa_search_environment(max_turns=5, search_backend="mock")

    episode_ids, _ = env.reset(
        ["What year was the Eiffel Tower completed?"],
        [{"answer": "1889"}],
    )

    env.step(episode_ids, ["2005"])
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.done
    assert traj.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 0.0
    assert traj.total_reward == 0.0

    env.cleanup(episode_ids)


def test_qa_search_registry(allow_mock_search):
    env = build_environment("qa_search", {"search_backend": "mock"})
    assert env is not None
    tools = env.get_tools_schema()
    assert any(t["function"]["name"] == "web_search" for t in tools)


def test_code_contests_environment_init():
    env = CodeContestsEnvironment(max_turns=10)
    tools = env.get_tools_schema()
    tool_names = [t["function"]["name"] for t in tools]
    assert "python_repl" in tool_names
    assert "submit_solution" in tool_names


def test_code_contests_run_tests():
    code = "n = int(input())\nprint(n * 2)"
    test_cases = [
        {"input": "5", "output": "10"},
        {"input": "0", "output": "0"},
        {"input": "3", "output": "6"},
    ]

    passed, total, details, *_ = run_solution_against_tests(code, test_cases)
    assert total == 3
    assert passed == 3
    assert "3/3" in details


def test_code_contests_registry():
    env = build_environment("code_contests", {})
    assert env is not None
    tools = env.get_tools_schema()
    assert any(t["function"]["name"] == "submit_solution" for t in tools)


def test_exam_qa_closed_book_refuses_a_search_backend():
    """Read only inside the open-book branch, a misspelled or unselectable backend would launch a closed-book run
    with no warning."""
    with pytest.raises(ValueError, match="search_backend"):
        ExamQAEnvironment(max_turns=3, search_backend="duckduckgo")

    # Open-book still binds it, and an unselectable name still fails at construction.
    assert ExamQAEnvironment(max_turns=3, open_book=True, search_backend="duckduckgo").registry.names()
    with pytest.raises(ValueError, match="Unknown search backend"):
        ExamQAEnvironment(max_turns=3, open_book=True, search_backend="nonexistent")


def test_exam_qa_multiple_choice_correct():
    env = ExamQAEnvironment(max_turns=3)

    episode_ids, _ = env.reset(
        ["Which is the largest planet?"],
        [{"answer": "B", "choices": ["A: Mars", "B: Jupiter", "C: Saturn", "D: Neptune"]}],
    )

    env.step(episode_ids, ["The answer is B"])
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.done
    assert traj.total_reward == 1.0

    env.cleanup(episode_ids)


def test_exam_qa_multiple_choice_wrong():
    env = ExamQAEnvironment(max_turns=3)

    episode_ids, _ = env.reset(
        ["Which is the largest planet?"],
        [{"answer": "B", "choices": ["A: Mars", "B: Jupiter", "C: Saturn", "D: Neptune"]}],
    )

    env.step(episode_ids, ["The answer is A"])
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.done
    assert traj.total_reward == 0.0

    env.cleanup(episode_ids)


def test_exam_qa_index_answer_is_graded_as_its_choice_letter():
    """``multiple_choice_match`` scores anything but a single letter as wrong, so an unconverted index grades every
    completion 0: a zero-variance GRPO group, with nothing in the logs."""
    env = ExamQAEnvironment(max_turns=3)
    choices = ["Mars", "Jupiter", "Saturn", "Neptune"]

    episode_ids, _ = env.reset(["Which is the largest planet?"], [{"answer": 1, "choices": choices}])
    assert env.get_trajectories(episode_ids)[0].info["expected_answer"] == "B"
    env.step(episode_ids, ["The answer is B"])
    assert env.get_trajectories(episode_ids)[0].total_reward == 1.0

    # A numpy integer is the same index; and the conversion must still grade a wrong letter as wrong.
    other_ids, _ = env.reset(["Which is the largest planet?"], [{"answer": np.int64(2), "choices": choices}])
    assert env.get_trajectories(other_ids)[0].info["expected_answer"] == "C"
    env.step(other_ids, ["The answer is B"])
    assert env.get_trajectories(other_ids)[0].total_reward == 0.0

    env.cleanup(episode_ids + other_ids)


def test_exam_qa_rewards_the_letter_a_reply_settles_on():
    env = ExamQAEnvironment(max_turns=3)
    choices = ["A: Mars", "B: Jupiter", "C: Saturn", "D: Neptune"]

    episode_ids, _ = env.reset(
        ["Which is the largest planet?"] * 2,
        [{"answer": "B", "choices": choices}, {"answer": "C", "choices": choices}],
    )
    env.step(episode_ids, ["The answer is C.\n\nOn a second look, the answer is B."] * 2)
    assert [traj.total_reward for traj in env.get_trajectories(episode_ids)] == [1.0, 0.0]

    env.cleanup(episode_ids)


def test_exam_qa_hands_a_scorer_the_letter_not_the_index():
    """A judge's reference is the answer as the grader compares it: an MMLU row's int index arrives
    as its letter, an open-ended row's answer as is."""
    env = ExamQAEnvironment(max_turns=3)
    choices = ["Mars", "Jupiter", "Saturn", "Neptune"]
    (mc_id,), _ = env.reset(["Which is the largest planet?"], [{"answer": 1, "choices": choices}])
    (open_id,), _ = env.reset(["What is the capital of France?"], [{"answer": "Paris"}])
    multiple_choice, open_ended = env.get_trajectories([mc_id, open_id])

    assert multiple_choice.info["context"]["answer"] == 1
    assert env._scoring_reference(multiple_choice) == "B"
    assert env._scoring_reference(open_ended) == "Paris"
    env.cleanup([mc_id, open_id])


def test_exam_qa_digit_string_answer_is_refused_not_read_as_an_index():
    """ARC's ``answerKey`` labels some rows ``"1"``-``"4"``, 1-based, so a 0-based reading misgrades; a digit string
    raises at episode start."""
    env = ExamQAEnvironment(max_turns=3)
    choices = ["Mars", "Jupiter", "Saturn", "Neptune"]
    with pytest.raises(ValueError, match="is a digit string"):
        env.reset(["Which is the largest planet?"], [{"answer": "1", "choices": choices}])


def test_exam_qa_letter_answers_pass_through_and_bad_shapes_fail_loud():
    """A real letter keeps grading unchanged; any shape the grader cannot score raises at episode
    start, because a constant-reward run costs far more than a refused one."""
    env = ExamQAEnvironment(max_turns=3)
    choices = ["Mars", "Jupiter", "Saturn", "Neptune"]

    episode_ids, _ = env.reset(["Which is the largest planet?"], [{"answer": "b", "choices": choices}])
    assert env.get_trajectories(episode_ids)[0].info["expected_answer"] == "B"

    with pytest.raises(ValueError, match="neither a choice letter"):
        env.reset(["Which is the largest planet?"], [{"answer": "Jupiter", "choices": choices}])
    with pytest.raises(ValueError, match="does not address"):
        env.reset(["Which is the largest planet?"], [{"answer": 9, "choices": choices}])
    with pytest.raises(ValueError, match="neither a choice letter"):
        # bool is an int subclass: True must not silently index choice "B".
        env.reset(["Which is the largest planet?"], [{"answer": True, "choices": choices}])

    # Open-ended rows (no choices) are untouched by the letter contract.
    open_ids, _ = env.reset(["What is the capital of France?"], [{"answer": "Paris"}])
    assert env.get_trajectories(open_ids)[0].info["expected_answer"] == "Paris"

    env.cleanup(episode_ids + open_ids)


def test_exam_qa_open_ended():
    env = ExamQAEnvironment(max_turns=3)

    episode_ids, _ = env.reset(
        ["What is the capital of France?"],
        [{"answer": "Paris"}],
    )

    env.step(episode_ids, ["Paris"])
    traj = env.get_trajectories(episode_ids)[0]
    assert traj.done
    assert traj.total_reward == 1.0

    env.cleanup(episode_ids)


def test_exam_qa_open_book(allow_mock_search):
    env = ExamQAEnvironment(max_turns=5, open_book=True, search_backend="mock")
    tools = env.get_tools_schema()
    tool_names = [t["function"]["name"] for t in tools]
    assert "web_search" in tool_names


def test_exam_qa_states_the_choices_inside_the_prompt_the_model_reads():
    """The choices ride in the last user message, not in a message of their own: the model plans against
    the question and its options as one prompt, and a persisted trajectory shows them where the model saw them."""
    env = ExamQAEnvironment(max_turns=2)
    traj = env._reset_single("Which planet is largest?", {"answer": 1, "choices": ["Mars", "Jupiter"]})
    last_user = [m for m in traj.messages if m.role == "user"][-1]
    assert last_user.content.endswith("\n\nChoices:\nA. Mars\nB. Jupiter")
    assert traj.info["expected_answer"] == "B"


def test_environment_config_defaults():
    config = EnvironmentConfig()
    assert config.environment_type == "react_math"
    # The default reward is the environment's own grade alone, at weight 1 and exponent 1.
    assert config.rewards == [{"source": "environment"}]
    assert config.reward_terms == (EnvironmentTerm(),)
    # None sentinel: the env class default wins unless the YAML sets max_turns explicitly.
    assert config.max_turns is None
    assert config.environment_kwargs == {}


def test_environment_config_to_env_config():
    config = EnvironmentConfig()
    env_dict = config.to_env_config()

    # The reward terms are always emitted, as the raw term dicts; max_turns is omitted when unset so
    # the env class default (CodeContests 15, SWE 20, ExamQA 8, ...) wins.
    assert env_dict == {"reward_terms": [{"source": "environment"}]}
    assert "max_turns" not in env_dict
    assert EnvironmentConfig(max_turns=12).to_env_config()["max_turns"] == 12


def test_environment_config_env_specific_kwargs():
    config = EnvironmentConfig(
        environment_type="qa_search",
        rewards=[{"source": "environment", "weight": 2.0}],
        max_turns=15,
        environment_kwargs={"search_backend": "mock", "include_python_tools": True},
    )
    env_dict = config.to_env_config()

    assert env_dict["reward_terms"] == [{"source": "environment", "weight": 2.0}]
    assert env_dict["max_turns"] == 15
    assert env_dict["search_backend"] == "mock"
    assert env_dict["include_python_tools"] is True


def test_all_registered_envs_resolvable():
    """A factory ignoring ``env_config`` would keep an ``is not None`` check green while every rollout ran the class
    default turns."""
    registered = [name for name in get_registered_environments() if name != "mcp"]  # MCP needs a server
    assert len(registered) >= 5, f"the registry went (nearly) empty — the loop below tests nothing: {registered}"
    for env_name in registered:
        config = EnvironmentConfig(environment_type=env_name, max_turns=3)
        env = build_environment(config.environment_type, config.to_env_config())
        assert isinstance(env, EnvironmentBase), f"{env_name} resolved to {type(env).__name__}"
        assert env.max_turns == 3, f"{env_name} ignored max_turns from env_config (got {env.max_turns})"


def test_react_step_does_not_double_add_assistant_message():
    """EnvironmentBase.step already appends the assistant action, so a double-add corrupts the history and halves
    max_turns."""
    env = ReActEnvironment(tool_registry=NativeToolRegistry(), no_thought_penalty=0.0)
    episode_ids, _ = env.reset(["Solve: 1+1"])
    eid = episode_ids[0]

    steps = env.step([eid], ["Thought: done\nFinal Answer: 2"])
    assert steps[0].done

    traj = env.get_trajectories([eid])[0]
    assert traj is not None
    roles = [m.role for m in traj.messages]
    assert roles.count("assistant") == 1, f"expected exactly 1 assistant message, got roles={roles}"
    assert not any(roles[i] == "assistant" and roles[i + 1] == "assistant" for i in range(len(roles) - 1)), roles


@pytest.mark.parametrize(("penalty", "reward"), [(0.05, -0.05), (0.0, 0.0)])
def test_react_prices_an_answer_with_no_thought_at_its_penalty(penalty, reward):
    env = ReActEnvironment(
        tool_registry=NativeToolRegistry(), no_thought_penalty=penalty, answer_validator=lambda answer, expected: False
    )
    ids, _ = env.reset(["Solve: 1+1"])
    assert env.step(ids, ["Final Answer: 8"], [{}])[0].trajectory.total_reward == pytest.approx(reward)


def test_react_refuses_a_thought_gate_beside_its_penalty():
    with pytest.raises(TypeError, match="require_thought"):
        ReActEnvironment(tool_registry=NativeToolRegistry(), require_thought=False)


def test_grading_nonzero_exit_is_runtime_error_not_pass():
    """It fails even though stdout matches."""
    tests = [{"input": "", "output": "42"}]

    crashed = StubSandbox(SandboxResult(stdout="42", returncode=1))
    assert run_solution_against_tests("code", tests, sandbox=crashed)[:2] == (0, 1), "non-zero exit must not pass"

    clean = StubSandbox(SandboxResult(stdout="42", returncode=0))
    assert run_solution_against_tests("code", tests, sandbox=clean)[:2] == (1, 1), "clean exit must pass"


def test_react_parse_empty_string_argument_preserved():
    """A truthiness-based group selection would hand the tool None."""
    step = parse_react_output('Thought: try it\nAction: calculate(expression="")')
    assert step.action == "calculate"
    assert step.action_args == {"expression": ""}

    step = parse_react_output("Thought: mix\nAction: run(code='', count=3)")
    assert step.action_args == {"code": "", "count": 3}


def test_native_step_tool_calls_counts_executed_not_requested():
    """Counting the requested list would make the two metrics disagree on a capped turn."""
    registry = NativeToolRegistry()
    registry.register(NativeTool(name="echo", description="echo", parameters=[], handler=lambda **a: "ok"))
    env = NativeToolUseEnvironment(tool_registry=registry, max_tool_calls_per_turn=2)
    episode_ids, _ = env.reset(["task"])
    eid = episode_ids[0]

    calls = [{"id": f"c{i}", "function": {"name": "echo", "arguments": "{}"}} for i in range(5)]
    steps = env.step([eid], [""], [{"tool_calls": calls}])
    traj = env.get_trajectories([eid])[0]
    assert steps[0].info["step_tool_calls"] == 2  # executed (capped), not the 5 requested
    assert traj.info["total_tool_calls"] == 2  # and consistent with the per-episode counter


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
