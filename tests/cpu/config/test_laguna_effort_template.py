#!/usr/bin/env python
"""``jinja-templates/laguna/laguna-reasoning-effort.jinja`` states the episode's reasoning effort level and what it
asks for in the system block, never a token count, thinks unless ``enable_thinking`` is false, and otherwise renders
the Laguna-S-2.1 hub template token-for-token (Laguna-XS-2.1's under an explicit switch); under ``preserve_thinking:
false`` a turn carrying no reasoning renders the bare ``</think>`` of a turn without thinking, not an empty block."""

import pytest

from halo.environments.rollout_config import (
    VALID_REASONING_EFFORTS,
    verify_template_closes_thinking,
    verify_template_states_effort,
)
from tests.common.effort_templates import LEVEL_LINES, RUN_CODE_TOOLS, render_template, stock_template
from tests.common.models import LAGUNA_S_2_1, LAGUNA_XS_2_1
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "laguna" / "laguna-reasoning-effort.jinja"
DEFAULT_SYSTEM = (
    "You are a helpful, conversationally-fluent assistant made by Poolside. You are here to be helpful to users through "
    "natural language conversations."
)


CONVERSATION = [
    {"role": "system", "content": "You are an expert competitive programmer."},
    {"role": "user", "content": "Print 1."},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "A one-liner will do.",
        "tool_calls": [{"function": {"name": "run_code", "arguments": {"code": "print(1)", "language": "python"}}}],
    },
    {"role": "tool", "content": "1"},
    {"role": "assistant", "content": "Done.", "reasoning_content": "Output matches."},
    {"role": "user", "content": "Now print 2."},
]

# A tool loop whose turns carry no reasoning: the history a run with the reasoning step on and none carried sends.
TOOL_LOOP = [
    CONVERSATION[0],
    CONVERSATION[1],
    {"role": "assistant", "content": "Testing.", "tool_calls": CONVERSATION[2]["tool_calls"]},
    CONVERSATION[3],
]
TOOL_LOOP_TURN = "<assistant>{}Testing.<tool_call>run_code<arg_key>code</arg_key><arg_value>print(1)</arg_value>"


@pytest.fixture(scope="module")
def template() -> str:
    return TEMPLATE_PATH.read_text()


@pytest.mark.parametrize("level", sorted(LEVEL_LINES))
def test_each_level_follows_the_system_text_before_the_tools(template, level):
    text = render_template(
        template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort=level
    )
    system_block = text.split("</system>\n", 1)[0]
    assert system_block.startswith(
        "〈|EOS|〉<system>You are an expert competitive programmer.\n\n" + LEVEL_LINES[level] + "\n\n### Tools\n\n"
    )
    assert text.count("Reasoning effort") == 1
    assert text.endswith("<assistant><think>")


def test_an_unknown_level_states_the_level_alone_and_no_level_no_line(template):
    unknown = render_template(template, CONVERSATION[:2], reasoning_effort="extreme")
    assert unknown.startswith(
        "〈|EOS|〉<system>You are an expert competitive programmer.\n\nReasoning effort: extreme.</"
    )
    assert "Reasoning effort" not in render_template(template, CONVERSATION[:2], tools=RUN_CODE_TOOLS)


def test_the_line_follows_the_default_system_message_and_stands_alone_without_one(template):
    """The hub fills in a default system message, and an empty one opts out of it."""
    default = render_template(template, CONVERSATION[1:2], reasoning_effort="medium")
    assert default.startswith(f"〈|EOS|〉<system>{DEFAULT_SYSTEM}\n\n{LEVEL_LINES['medium']}</system>\n<user>Print 1.")
    opted_out = [{"role": "system", "content": ""}, CONVERSATION[1]]
    alone = render_template(template, opted_out, reasoning_effort="medium", enable_thinking=False)
    assert alone.startswith(f"〈|EOS|〉<system>{LEVEL_LINES['medium']}</system>\n<user>Print 1.")
    assert render_template(template, opted_out, enable_thinking=False).startswith("〈|EOS|〉<user>Print 1.")


def test_enable_thinking_false_opens_the_turn_with_a_bare_close(template):
    """Thinking stays on unless the switch is false, which closes the block in the generation prompt exactly as an
    assistant turn without thinking renders it, so that turn's row extends the prompt it was sampled from."""
    on = render_template(template, CONVERSATION[:2], add_generation_prompt=True)
    assert on.endswith("<user>Print 1.</user>\n<assistant><think>")
    assert render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=True) == on
    off = render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=False)
    assert off == on.removesuffix("<think>") + "</think>"
    row = render_template(template, [*CONVERSATION[:2], {"role": "assistant", "content": "1"}], enable_thinking=False)
    assert row.startswith(off) and row[len(off) :] == "1</assistant>\n"


def test_the_run_checks_accept_the_template(template):
    """The run refuses a template rendering one generation prompt for both switch values under ``rollout_thinking:
    false``, and one rendering one prompt at every level it draws."""
    tokenizer = load_cached_tokenizer(LAGUNA_S_2_1)
    tokenizer.chat_template = template
    verify_template_closes_thinking(tokenizer, {"reasoning_effort": "medium"})
    for switch in ({}, {"enable_thinking": False}):
        verify_template_states_effort(tokenizer, switch, VALID_REASONING_EFFORTS)
        verify_template_states_effort(tokenizer, switch, (None,))


@pytest.mark.parametrize("preserve", [{}, {"preserve_thinking": True}], ids=["preserve-unset", "preserve-true"])
@pytest.mark.parametrize("switch", [{}, {"enable_thinking": True}, {"enable_thinking": False}], ids=str)
def test_matches_the_s_hub_template_apart_from_the_effort_line(template, switch, preserve):
    stock = stock_template(LAGUNA_S_2_1)
    for conversation in (CONVERSATION, TOOL_LOOP):
        kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True, **switch, **preserve}
        theirs = render_template(stock, conversation, **kwargs)
        assert render_template(template, conversation, **kwargs) == theirs
        ours = render_template(template, conversation, reasoning_effort="high", **kwargs)
        assert ours.replace("\n\n" + LEVEL_LINES["high"], "") == theirs


@pytest.mark.parametrize("thinking", [True, False])
def test_matches_the_xs_hub_template_under_an_explicit_switch(template, thinking):
    """XS-2.1's template is S-2.1's without preserve_thinking and with thinking off by default."""
    stock = stock_template(LAGUNA_XS_2_1)
    for conversation in (CONVERSATION, TOOL_LOOP):
        kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True, "enable_thinking": thinking}
        assert render_template(template, conversation, **kwargs) == render_template(stock, conversation, **kwargs)


def test_without_preserved_thinking_a_turn_carrying_no_reasoning_renders_a_bare_close(template):
    """The hub renders an empty block on such a turn under thinking; preserve_thinking: false renders the close an
    assistant turn without thinking opens with, while a turn's own reasoning still renders."""
    assert TOOL_LOOP_TURN.format("<think></think>") in render_template(template, TOOL_LOOP)
    dropped = render_template(
        template, TOOL_LOOP, tools=RUN_CODE_TOOLS, add_generation_prompt=True, preserve_thinking=False
    )
    assert TOOL_LOOP_TURN.format("</think>") in dropped
    assert "<think></think>" not in dropped
    assert dropped.endswith("<tool_response>1</tool_response>\n<assistant><think>")
    carried = [*TOOL_LOOP[:2], {**TOOL_LOOP[2], "reasoning_content": "Try it."}, TOOL_LOOP[3]]
    assert TOOL_LOOP_TURN.format("<think>Try it.</think>") in render_template(
        template, carried, preserve_thinking=False
    )


def test_without_preserved_thinking_thinking_off_matches_the_hub(template):
    stock = stock_template(LAGUNA_S_2_1)
    kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True, "enable_thinking": False}
    ours = render_template(template, TOOL_LOOP, preserve_thinking=False, **kwargs)
    assert ours == render_template(stock, TOOL_LOOP, preserve_thinking=False, **kwargs)
    assert TOOL_LOOP_TURN.format("</think>") in ours


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
