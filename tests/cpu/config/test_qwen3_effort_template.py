#!/usr/bin/env python
"""``jinja-templates/qwen3/qwen3-reasoning-effort.jinja`` states the episode's reasoning effort level and what it asks
for after the system text, never a token count, and otherwise renders the Qwen3 hybrid-thinking hub template
token-for-token, which already leaves the empty think block off every past turn."""

import pytest

from halo.environments.rollout_config import (
    VALID_REASONING_EFFORTS,
    verify_template_closes_thinking,
    verify_template_states_effort,
)
from tests.common.effort_templates import LEVEL_LINES, RUN_CODE_TOOLS, render_template
from tests.common.models import QWEN3_0_6B, QWEN3_8B
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "qwen3" / "qwen3-reasoning-effort.jinja"
STOCK_TEMPLATE_REPOS = (QWEN3_0_6B, QWEN3_8B)

CALL = [{"function": {"name": "run_code", "arguments": {"code": "print(1)", "language": "python"}}}]
CONVERSATION = [
    {"role": "system", "content": "You are an expert competitive programmer."},
    {"role": "user", "content": "Print 1."},
    {"role": "assistant", "content": "", "reasoning_content": "A one-liner will do.", "tool_calls": CALL},
    {"role": "tool", "content": "1"},
    {"role": "assistant", "content": "Done.", "reasoning_content": "Output matches."},
    {"role": "user", "content": "Now print 2."},
]
# A tool loop whose turns carry no reasoning: the history a run with the reasoning step on and none carried sends.
TOOL_LOOP = [
    {"role": "user", "content": "Print 1."},
    {"role": "assistant", "content": "Testing.", "tool_calls": CALL},
    {"role": "tool", "content": "1"},
]


@pytest.fixture(scope="module")
def template() -> str:
    return TEMPLATE_PATH.read_text()


@pytest.mark.parametrize("level", sorted(LEVEL_LINES))
def test_each_level_is_stated_once_after_the_system_text(template, level):
    text = render_template(
        template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort=level
    )
    assert text.startswith(
        "<|im_start|>system\nYou are an expert competitive programmer.\n\n" + LEVEL_LINES[level] + "\n\n# Tools\n\n"
    )
    assert text.count("Reasoning effort") == 1
    assert "tokens" not in text
    plain = render_template(template, CONVERSATION[:2], add_generation_prompt=True, reasoning_effort=level)
    assert plain.startswith(
        "<|im_start|>system\nYou are an expert competitive programmer.\n\n" + LEVEL_LINES[level] + "<|im_end|>\n"
    )


def test_effort_without_a_system_message_opens_the_system_block(template):
    text = render_template(template, CONVERSATION[1:2], tools=RUN_CODE_TOOLS, reasoning_effort="medium")
    assert text.startswith("<|im_start|>system\n" + LEVEL_LINES["medium"] + "\n\n# Tools\n\n")
    plain = render_template(template, CONVERSATION[1:2], reasoning_effort="medium")
    assert plain.startswith("<|im_start|>system\n" + LEVEL_LINES["medium"] + "<|im_end|>\n<|im_start|>user\nPrint 1.")


def test_an_unknown_level_states_the_level_alone_and_no_level_no_line(template):
    text = render_template(template, CONVERSATION[:2], reasoning_effort="extreme")
    assert "You are an expert competitive programmer.\n\nReasoning effort: extreme.<|im_end|>\n" in text
    assert "Reasoning effort" not in render_template(
        template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True
    )


def test_enable_thinking_false_closes_the_block_and_otherwise_the_model_opens_it(template):
    on = render_template(template, CONVERSATION[:2], add_generation_prompt=True)
    assert on.endswith("<|im_start|>user\nPrint 1.<|im_end|>\n<|im_start|>assistant\n")
    assert render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=True) == on
    off = render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=False)
    assert off == on + "<think>\n\n</think>\n\n"


def test_the_run_accepts_it_for_thinking_off_and_for_drawn_levels(template):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    tokenizer.chat_template = template
    verify_template_closes_thinking(tokenizer, {})
    verify_template_states_effort(tokenizer, {}, VALID_REASONING_EFFORTS)
    verify_template_states_effort(tokenizer, {"enable_thinking": False}, VALID_REASONING_EFFORTS)


@pytest.mark.parametrize("preserve", [{}, {"preserve_thinking": False}], ids=str)
def test_no_past_turn_carrying_no_reasoning_renders_a_block(template, preserve):
    """With no reasoning carried, a history of empty think blocks leads the model to end its turn inside its
    reasoning; the hub form renders none on a past turn, so preserve_thinking changes nothing."""
    text = render_template(template, TOOL_LOOP, tools=RUN_CODE_TOOLS, add_generation_prompt=True, **preserve)
    assert "<|im_start|>assistant\nTesting.\n<tool_call>\n" in text and "<think>" not in text
    carried = [TOOL_LOOP[0], {**TOOL_LOOP[1], "reasoning_content": "Try it."}, TOOL_LOOP[2]]
    assert "<|im_start|>assistant\n<think>\nTry it.\n</think>\n\nTesting.\n<tool_call>" in render_template(
        template, carried, **preserve
    )


PARITY_CONVERSATIONS = {
    "two_queries": CONVERSATION,
    "tool_loop": TOOL_LOOP,
    "nudged_tool_loop": [*TOOL_LOOP, {"role": "user", "content": "Go on."}],
    "carried_tool_loop": [TOOL_LOOP[0], {**TOOL_LOOP[1], "reasoning_content": "Try it."}, TOOL_LOOP[2]],
    "closed_turn": [*CONVERSATION[:2], {"role": "assistant", "content": "1"}],
}


@pytest.mark.parametrize("repo", STOCK_TEMPLATE_REPOS)
@pytest.mark.parametrize("name", sorted(PARITY_CONVERSATIONS))
@pytest.mark.parametrize("switch", [{}, {"enable_thinking": True}, {"enable_thinking": False}], ids=str)
def test_matches_the_hub_template_apart_from_the_effort_line(template, repo, name, switch):
    stock = load_cached_tokenizer(repo).chat_template
    messages = PARITY_CONVERSATIONS[name]
    generation = {"add_generation_prompt": name != "closed_turn"}
    for tools in (RUN_CODE_TOOLS, None):
        theirs = render_template(stock, messages, tools=tools, **generation, **switch)
        assert render_template(template, messages, tools=tools, **generation, **switch) == theirs
        assert (
            render_template(template, messages, tools=tools, preserve_thinking=False, **generation, **switch) == theirs
        )
    theirs = render_template(stock, messages, tools=RUN_CODE_TOOLS, **generation, **switch)
    ours = render_template(template, messages, tools=RUN_CODE_TOOLS, reasoning_effort="high", **generation, **switch)
    assert ours.replace(LEVEL_LINES["high"] + "\n\n", "", 1) == theirs


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
