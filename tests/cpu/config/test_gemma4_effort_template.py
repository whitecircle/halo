#!/usr/bin/env python
"""``jinja-templates/gemma4/gemma4-reasoning-effort.jinja`` states the episode's reasoning effort level and what it
asks for in the system turn, never a token count, thinks unless ``enable_thinking`` is false, and otherwise renders the
hub template token-for-token under the same switch on string content; a turn carrying no reasoning renders no thought
channel."""

import functools

import pytest

from halo.environments.rollout_config import (
    VALID_REASONING_EFFORTS,
    verify_template_closes_thinking,
    verify_template_states_effort,
)
from tests.common.effort_templates import LEVEL_LINES, RUN_CODE_TOOLS, render_template, stock_template
from tests.common.models import GEMMA4_26B_A4B
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"
STOCK_TEMPLATE_REPO = GEMMA4_26B_A4B


CONVERSATION = [
    {"role": "system", "content": "You are an expert competitive programmer."},
    {"role": "user", "content": "Print 1."},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "A one-liner will do.",
        "tool_calls": [
            {"id": "c0", "function": {"name": "run_code", "arguments": {"code": "print(1)", "language": "python"}}}
        ],
    },
    {"role": "tool", "tool_call_id": "c0", "content": "1"},
    {"role": "assistant", "content": "Done.", "reasoning_content": "Output matches."},
    {"role": "user", "content": "Now print 2."},
]


_render = functools.partial(render_template, bos_token="<bos>")


@pytest.fixture(scope="module")
def template() -> str:
    return TEMPLATE_PATH.read_text()


@pytest.mark.parametrize("level", sorted(LEVEL_LINES))
def test_effort_line_sits_after_the_system_text_before_the_tools(template, level):
    text = _render(template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort=level)
    system_turn = text.split("<turn|>\n", 1)[0]
    assert system_turn.startswith(
        "<bos><|turn>system\n<|think|>\nYou are an expert competitive programmer.\n\n" + LEVEL_LINES[level]
    )
    assert system_turn.index(LEVEL_LINES[level]) < system_turn.index("<|tool>declaration:run_code")
    assert text.count("Reasoning effort") == 1
    assert text.endswith("<|turn>model\n")


@pytest.mark.parametrize("level", sorted(LEVEL_LINES))
def test_the_line_states_no_token_count_whatever_the_caller_passes(template, level):
    """A stale budget variable a caller still passes changes nothing in the render."""
    text = _render(template, CONVERSATION[:2], reasoning_effort=level)
    assert "You are an expert competitive programmer.\n\n" + LEVEL_LINES[level] + "<turn|>" in text
    assert "tokens" not in text
    assert (
        _render(template, CONVERSATION[:2], reasoning_effort=level, reasoning_budget=16384, reasoning_budget_soft=True)
        == text
    )


def test_thinking_is_on_where_the_switch_is_unset_or_true(template):
    text = _render(template, [{"role": "user", "content": "q"}], add_generation_prompt=True)
    assert text == "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nq<turn|>\n<|turn>model\n"
    assert (
        _render(template, [{"role": "user", "content": "q"}], add_generation_prompt=True, enable_thinking=True) == text
    )


def test_enable_thinking_false_drops_the_marker_and_closes_the_channel(template):
    """The hub's thinking-off form: no ``<|think|>``, no system turn with nothing to say, an empty closed thought
    channel opening the model turn, and nothing after a tool response."""
    question = [{"role": "user", "content": "q"}]
    off = _render(template, question, add_generation_prompt=True, enable_thinking=False)
    assert off == "<bos><|turn>user\nq<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    stated = _render(template, question, add_generation_prompt=True, enable_thinking=False, reasoning_effort="low")
    assert stated == "<bos><|turn>system\n" + LEVEL_LINES["low"] + "<turn|>\n" + off.removeprefix("<bos>")
    after_tool = _render(
        template, CONVERSATION[:4], tools=RUN_CODE_TOOLS, add_generation_prompt=True, enable_thinking=False
    )
    assert "<|think|>" not in after_tool
    assert after_tool.endswith('<|tool_response>response:run_code{value:<|"|>1<|"|>}<tool_response|>')
    on = _render(template, CONVERSATION[:4], tools=RUN_CODE_TOOLS, add_generation_prompt=True)
    assert on.endswith("<tool_response|><|channel>thought\n")


def test_the_run_checks_accept_the_template(template):
    """The run refuses a template rendering one generation prompt for both switch values under ``rollout_thinking:
    false``, and one rendering one prompt at every level it draws."""
    tokenizer = load_cached_tokenizer(STOCK_TEMPLATE_REPO)
    tokenizer.chat_template = template
    verify_template_closes_thinking(tokenizer, {"reasoning_effort": "medium"})
    for switch in ({}, {"enable_thinking": False}):
        verify_template_states_effort(tokenizer, switch, VALID_REASONING_EFFORTS)
        verify_template_states_effort(tokenizer, switch, (None,))


def test_an_unknown_level_states_the_level_alone_and_no_level_no_line(template):
    unknown = _render(template, CONVERSATION[:2], add_generation_prompt=False, reasoning_effort="extreme")
    assert "You are an expert competitive programmer.\n\nReasoning effort: extreme.<turn|>" in unknown
    assert "Reasoning effort" not in _render(template, CONVERSATION[:2], tools=RUN_CODE_TOOLS)


def test_assistant_turns_render_reasoning_tool_calls_and_tool_responses(template):
    text = _render(template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=False)
    assert (
        "<|turn>model\n<|channel>thought\nA one-liner will do.\n<channel|>"
        '<|tool_call>call:run_code{code:<|"|>print(1)<|"|>,language:<|"|>python<|"|>}<tool_call|>'
        '<|tool_response>response:run_code{value:<|"|>1<|"|>}<tool_response|>'
    ) in text
    # The turn after a tool response continues the same model turn, as in the hub template.
    assert (
        "<tool_response|><|channel>thought\nOutput matches.\n<channel|>Done.<turn|>\n<|turn>user\nNow print 2.<turn|>\n"
        in text
    )


def test_media_items_are_not_rendered(template):
    text = _render(
        template, [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image", "image": "x"}]}]
    )
    assert text.endswith("<|turn>user\nhi<turn|>\n")
    assert "<|image|>" not in text


def _as_content_parts(conversation):
    """The OpenAI content-parts form a vLLM server renders for this template; the trainer renders strings."""
    return [
        {**message, "content": [{"type": "text", "text": message["content"]}]}
        if isinstance(message.get("content"), str)
        else message
        for message in conversation
    ]


def test_string_and_content_parts_render_the_same_prompt(template):
    """A system turn that renders differently between vLLM's content parts and the trainer's strings scores a prompt
    the policy never saw."""
    kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True, "reasoning_effort": "high"}
    assert _render(template, _as_content_parts(CONVERSATION), **kwargs) == _render(template, CONVERSATION, **kwargs)


@pytest.mark.parametrize(
    ("switch", "hub_thinking"),
    [({}, True), ({"enable_thinking": True}, True), ({"enable_thinking": False}, False)],
    ids=["unset", "on", "off"],
)
@pytest.mark.parametrize("conversation", [CONVERSATION[:-1], CONVERSATION[:4]], ids=["answered", "after-tool"])
def test_matches_the_hub_template_apart_from_the_effort_line(template, switch, hub_thinking, conversation):
    """Thinking is on where the hub's switch is unset (the hub defaults it off). The conversations stop before a last
    user message: the hub template renders a turn's reasoning only after it, while this one renders whatever a turn
    carries."""
    stock = stock_template(STOCK_TEMPLATE_REPO)
    kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True}
    theirs = _render(stock, conversation, enable_thinking=hub_thinking, preserve_thinking=True, **kwargs)
    assert _render(template, conversation, **switch, **kwargs) == theirs
    ours = _render(template, conversation, reasoning_effort="high", **switch, **kwargs)
    assert ours.replace("\n\n" + LEVEL_LINES["high"], "") == theirs


# A tool loop whose turns carry no reasoning: the history a run with the reasoning step on and none carried sends.
TOOL_LOOP = [
    CONVERSATION[1],
    {"role": "assistant", "content": "Testing.", "tool_calls": CONVERSATION[2]["tool_calls"]},
    CONVERSATION[3],
    {"role": "user", "content": "Go on."},
]


@pytest.mark.parametrize("preserve", [{}, {"preserve_thinking": True}, {"preserve_thinking": False}], ids=str)
@pytest.mark.parametrize("thinking", [True, False])
def test_a_turn_carrying_no_reasoning_renders_no_channel(template, preserve, thinking):
    """The hub renders no channel on a turn without reasoning, so no switch value leaves an empty block in history."""
    stock = stock_template(STOCK_TEMPLATE_REPO)
    kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True, "enable_thinking": thinking, **preserve}
    ours = _render(template, TOOL_LOOP, **kwargs)
    assert "<|turn>model\n<|tool_call>call:run_code{" in ours
    assert "<|channel>" not in ours[: ours.rindex("<|turn>model\n")]
    assert ours == _render(stock, TOOL_LOOP, **kwargs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
