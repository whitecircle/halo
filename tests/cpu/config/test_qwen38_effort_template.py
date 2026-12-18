#!/usr/bin/env python
"""``jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja`` renders the Qwen3.8 hub template token-for-token, its own
reasoning-effort wording and levels included, except that ``high`` renders as the hub's ``xhigh`` and under
``preserve_thinking: false`` a turn carrying no reasoning renders no block, where the hub renders an empty one on every
turn after the last user query."""

import pytest
from jinja2 import TemplateError

from halo.environments.rollout_config import (
    VALID_REASONING_EFFORTS,
    verify_template_closes_thinking,
    verify_template_states_effort,
)
from tests.common.effort_templates import FLAGGED_RUN_CODE_TOOLS, build_run_code_call, render_template, stock_template
from tests.common.models import QWEN3_8_27B
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "qwen3" / "qwen3.8-reasoning-effort.jinja"
STOCK_TEMPLATE_REPO = QWEN3_8_27B
# The hub's own lines; medium renders none, and no level reads as xhigh.
NATIVE_LINES = {
    "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
    "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
    "low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
    "without unnecessary elaboration.",
}


CONVERSATION = [
    {"role": "system", "content": "You are an expert competitive programmer."},
    {"role": "user", "content": "Print 1."},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "A one-liner will do.",
        "tool_calls": build_run_code_call(code="print(1)"),
    },
    {"role": "tool", "content": "1"},
    {"role": "assistant", "content": "Done."},
    {"role": "user", "content": "Now print 2."},
    {"role": "assistant", "content": "Testing.", "tool_calls": build_run_code_call(code="print(2)", verbose=True)},
    {"role": "tool", "content": "2"},
]
# A tool loop whose turns carry no reasoning: the history a run with the reasoning step on and none carried sends.
TOOL_LOOP = [
    {"role": "user", "content": "Print 1."},
    {"role": "assistant", "content": "Testing.", "tool_calls": build_run_code_call(code="print(1)")},
    {"role": "tool", "content": "1"},
]


@pytest.fixture(scope="module")
def template() -> str:
    return TEMPLATE_PATH.read_text()


@pytest.fixture(scope="module")
def stock() -> str:
    return stock_template(STOCK_TEMPLATE_REPO)


@pytest.mark.parametrize(("level", "line"), [(None, NATIVE_LINES["xhigh"]), ("low", NATIVE_LINES["low"])])
def test_the_level_is_stated_in_the_hub_wording_ahead_of_the_tools(template, level, line):
    effort = {} if level is None else {"reasoning_effort": level}
    text = render_template(template, CONVERSATION, tools=FLAGGED_RUN_CODE_TOOLS, add_generation_prompt=True, **effort)
    assert text.startswith(f"<|im_start|>system\n{line}\n\n# Tools\n\n")
    assert text.count("Reasoning effort") == 1
    plain = render_template(template, CONVERSATION[1:2], add_generation_prompt=True, **effort)
    assert plain.startswith(f"<|im_start|>system\n{line}<|im_end|>\n<|im_start|>user\nPrint 1.")


def test_medium_and_thinking_off_state_no_level(template):
    assert "Reasoning effort" not in render_template(
        template, CONVERSATION, tools=FLAGGED_RUN_CODE_TOOLS, reasoning_effort="medium"
    )
    off = render_template(
        template, CONVERSATION, tools=FLAGGED_RUN_CODE_TOOLS, add_generation_prompt=True, enable_thinking=False
    )
    assert "Reasoning effort" not in off
    assert off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_high_renders_the_hubs_xhigh_and_an_unknown_level_raises(template, stock):
    for tools in (FLAGGED_RUN_CODE_TOOLS, None):
        assert render_template(
            template, CONVERSATION, tools=tools, add_generation_prompt=True, reasoning_effort="high"
        ) == render_template(stock, CONVERSATION, tools=tools, add_generation_prompt=True, reasoning_effort="xhigh")
    with pytest.raises(TemplateError, match="Unexpected reasoning effort max"):
        render_template(template, CONVERSATION, reasoning_effort="max")
    assert "Reasoning effort" not in render_template(
        template, CONVERSATION, reasoning_effort="high", enable_thinking=False
    )


def test_a_thinking_run_takes_every_level_and_a_thinking_off_run_one(template):
    """`random` draws among low, medium and high, which render three prompts with thinking on; with thinking off the
    hub states no level, so a draw is refused."""
    tokenizer = load_cached_tokenizer(STOCK_TEMPLATE_REPO)
    tokenizer.chat_template = template
    verify_template_closes_thinking(tokenizer, {})
    verify_template_states_effort(tokenizer, {}, VALID_REASONING_EFFORTS)
    with pytest.raises(ValueError, match="renders the same generation prompt at two of them"):
        verify_template_states_effort(tokenizer, {"enable_thinking": False}, ("low", "medium"))


PARITY_CONVERSATIONS = {
    "two_queries": CONVERSATION,
    "nudged_tool_loop": [*TOOL_LOOP, {"role": "user", "content": "Go on."}],
    "carried_tool_loop": [TOOL_LOOP[0], {**TOOL_LOOP[1], "reasoning_content": "Try it."}, TOOL_LOOP[2]],
}


@pytest.mark.parametrize("name", sorted(PARITY_CONVERSATIONS))
@pytest.mark.parametrize("level", [None, "low", "medium"])
@pytest.mark.parametrize("switch", [{}, {"enable_thinking": True}, {"enable_thinking": False}], ids=str)
@pytest.mark.parametrize("preserve", [{}, {"preserve_thinking": True}], ids=str)
def test_matches_the_hub_template(template, stock, name, level, switch, preserve):
    kwargs = {"add_generation_prompt": True, **switch, **preserve}
    if level is not None:
        kwargs["reasoning_effort"] = level
    messages = PARITY_CONVERSATIONS[name]
    for tools in (FLAGGED_RUN_CODE_TOOLS, None):
        assert render_template(template, messages, tools=tools, **kwargs) == render_template(
            stock, messages, tools=tools, **kwargs
        )


def test_without_preserved_thinking_a_turn_carrying_no_reasoning_renders_no_block(template, stock):
    """With no reasoning carried, a history of empty think blocks leads the model to end its turn inside its reasoning;
    the hub's preserve_thinking: false form still renders one on every turn after the last user query."""
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\nTesting." in render_template(
        stock, TOOL_LOOP, preserve_thinking=False
    )
    dropped = render_template(template, TOOL_LOOP, add_generation_prompt=True, preserve_thinking=False)
    assert "<|im_start|>assistant\nTesting.\n\n<tool_call>" in dropped and "</think>" not in dropped
    assert dropped.endswith("<|im_start|>assistant\n<think>\n")
    # Before the last user query, and on a turn carrying reasoning after it, the two forms agree.
    for messages in (CONVERSATION[:6], PARITY_CONVERSATIONS["carried_tool_loop"]):
        assert render_template(template, messages, preserve_thinking=False) == render_template(
            stock, messages, preserve_thinking=False
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
