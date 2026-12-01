#!/usr/bin/env python
"""``jinja-templates/glm/glm4.7-reasoning-effort.jinja`` states the episode's reasoning effort level and what it asks
for in a system turn of its own ahead of the tools, never a token count, and otherwise renders the hub template
token-for-token: its ``enable_thinking`` switch, and a lone ``</think>`` rather than an empty block on a turn showing no
reasoning, so ``preserve_thinking`` changes nothing."""

import re

import pytest

from halo.environments.rollout_config import verify_template_closes_thinking, verify_template_states_effort
from tests.common.effort_templates import LEVEL_LINES, RUN_CODE_TOOLS, as_text_parts, render_template, stock_template
from tests.common.models import GLM4_FLASH
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "glm" / "glm4.7-reasoning-effort.jinja"
STOCK_TEMPLATE_REPO = GLM4_FLASH
PREAMBLE = "[gMASK]<sop>"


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

# A tool loop whose turns carry no reasoning: the history a run with the reasoning step on and none carried sends.
TOOL_LOOP = [
    {"role": "user", "content": "Print 1."},
    {"role": "assistant", "content": "Testing.", "tool_calls": CONVERSATION[2]["tool_calls"]},
    {"role": "tool", "tool_call_id": "c0", "content": "1"},
]

LEVELS = sorted(LEVEL_LINES)


@pytest.fixture(scope="module")
def template() -> str:
    return TEMPLATE_PATH.read_text()


@pytest.mark.parametrize("level", LEVELS)
def test_each_level_is_stated_once_in_a_system_turn_ahead_of_the_tools(template, level):
    text = render_template(
        template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort=level
    )
    assert text.startswith(PREAMBLE + "<|system|>" + LEVEL_LINES[level] + "<|system|>\n# Tools\n")
    assert text.count("Reasoning effort") == 1
    assert "<|system|>You are an expert competitive programmer.<|user|>Print 1." in text
    assert text.endswith("<|assistant|><think>")


@pytest.mark.parametrize("level", LEVELS)
def test_the_line_states_no_token_count_whatever_the_caller_passes(template, level):
    """The model is told its level, never a count: the line carries no digit, and a stale budget variable a caller
    still passes changes nothing in the render."""
    text = render_template(template, CONVERSATION[:2], add_generation_prompt=True, reasoning_effort=level)
    effort_line = text.split("<|system|>")[1]
    assert effort_line == LEVEL_LINES[level] and not re.search(r"\d", effort_line)
    assert "tokens" not in text
    stale = {"reasoning_budget": 16384, "reasoning_budget_soft": True}
    assert (
        render_template(template, CONVERSATION[:2], add_generation_prompt=True, reasoning_effort=level, **stale)
        == text
    )


def test_an_unknown_level_states_the_level_alone_and_no_level_renders_no_turn(template):
    unknown = render_template(template, CONVERSATION[:2], add_generation_prompt=True, reasoning_effort="extreme")
    assert unknown.startswith(PREAMBLE + "<|system|>Reasoning effort: extreme.<|system|>You are an expert")
    plain = render_template(template, CONVERSATION[:2], add_generation_prompt=True)
    assert plain.startswith(PREAMBLE + "<|system|>You are an expert") and "Reasoning effort" not in plain
    assert render_template(template, CONVERSATION[1:2], reasoning_effort="medium").startswith(
        PREAMBLE + "<|system|>" + LEVEL_LINES["medium"] + "<|user|>Print 1."
    )


def test_assistant_turns_render_reasoning_tool_calls_and_tool_responses(template):
    """After the last user query a turn renders the reasoning it carries; before it, the hub's default clears it to a
    lone ``</think>`` unless ``clear_thinking`` is false."""
    tool_round = (
        "<|assistant|><think>A one-liner will do.</think><tool_call>run_code<arg_key>code</arg_key>"
        "<arg_value>print(1)</arg_value><arg_key>language</arg_key><arg_value>python</arg_value></tool_call>"
        "<|observation|><tool_response>1</tool_response><|assistant|><think>Output matches.</think>Done."
    )
    assert render_template(template, CONVERSATION[:-1], tools=RUN_CODE_TOOLS).endswith("<|user|>Print 1." + tool_round)
    cleared = render_template(template, CONVERSATION, tools=RUN_CODE_TOOLS)
    assert "<|assistant|></think><tool_call>run_code" in cleared and "<think>" not in cleared
    assert tool_round + "<|user|>Now print 2." in render_template(
        template, CONVERSATION, tools=RUN_CODE_TOOLS, clear_thinking=False
    )


def test_enable_thinking_false_closes_the_block_the_assistant_turn_renders(template):
    """Thinking stays on unless the switch is false, which closes the block in the generation prompt exactly as a turn
    without reasoning renders it, so that turn's row extends the prompt it was sampled from."""
    on = render_template(template, CONVERSATION[:2], add_generation_prompt=True)
    assert on.endswith("<|assistant|><think>")
    assert render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=True) == on
    off = render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=False)
    assert off == on.removesuffix("<think>") + "</think>"
    row = render_template(template, [*CONVERSATION[:2], {"role": "assistant", "content": "1"}], enable_thinking=False)
    assert row == off + "1"


def test_the_runs_template_checks_accept_the_switch_and_the_levels(template):
    """``rollout_thinking: false`` and an environment drawing among levels both accept this template and refuse the hub
    template, which states no level."""
    tokenizer = load_cached_tokenizer(STOCK_TEMPLATE_REPO)
    with pytest.raises(ValueError, match="renders the same generation prompt at two of them"):
        verify_template_states_effort(tokenizer, {}, LEVELS)
    tokenizer.chat_template = template
    verify_template_closes_thinking(tokenizer, {})
    verify_template_states_effort(tokenizer, {}, LEVELS)


def test_the_closed_prompt_is_a_token_prefix_of_the_assistant_turn(template):
    tokenizer = load_cached_tokenizer(STOCK_TEMPLATE_REPO)
    off = render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=False)
    row = render_template(template, [*CONVERSATION[:2], {"role": "assistant", "content": "1"}])
    prompt_ids = tokenizer(off, add_special_tokens=False)["input_ids"]
    assert tokenizer(row, add_special_tokens=False)["input_ids"][: len(prompt_ids)] == prompt_ids


def test_a_turn_showing_no_reasoning_renders_a_lone_close_whatever_preserve_thinking_says(template):
    default = render_template(
        template, TOOL_LOOP, tools=RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort="medium"
    )
    assert "<|assistant|></think>Testing.<tool_call>run_code" in default
    assert "<think></think>" not in default and default.endswith("<|assistant|><think>")
    dropped = render_template(
        template,
        TOOL_LOOP,
        tools=RUN_CODE_TOOLS,
        add_generation_prompt=True,
        reasoning_effort="medium",
        preserve_thinking=False,
    )
    assert dropped == default


def test_string_and_content_parts_render_the_same_prompt(template):
    kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True, "reasoning_effort": "high"}
    assert render_template(template, as_text_parts(CONVERSATION), **kwargs) == render_template(
        template, CONVERSATION, **kwargs
    )


@pytest.mark.parametrize(
    "conversation", [CONVERSATION, CONVERSATION[:-1], TOOL_LOOP], ids=["cleared", "carried", "bare"]
)
@pytest.mark.parametrize(
    "switch", [{}, {"enable_thinking": True}, {"enable_thinking": False}, {"preserve_thinking": False}], ids=str
)
def test_matches_the_hub_template_apart_from_the_effort_turn(template, conversation, switch):
    stock = stock_template(STOCK_TEMPLATE_REPO)
    kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True, **switch}
    theirs = render_template(stock, conversation, **kwargs)
    assert render_template(template, conversation, **kwargs) == theirs
    ours = render_template(template, conversation, reasoning_effort="high", **kwargs)
    assert ours.replace("<|system|>" + LEVEL_LINES["high"], "", 1) == theirs


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
