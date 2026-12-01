#!/usr/bin/env python
"""``jinja-templates/lfm2/lfm2-reasoning-effort.jinja`` states the episode's reasoning effort level and what it asks
for in the system block, never a token count, and otherwise renders the LFM2-24B-A2B hub template token-for-token. The
model has no reasoning mode, so the template reads no switch and ``rollout_thinking: false`` refuses it."""

import functools

import pytest

from halo.environments.rollout_config import (
    VALID_REASONING_EFFORTS,
    verify_template_closes_thinking,
    verify_template_states_effort,
)
from tests.common.effort_templates import LEVEL_LINES, RUN_CODE_TOOLS, render_template, stock_template
from tests.common.models import LFM2_24B_A2B
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "lfm2" / "lfm2-reasoning-effort.jinja"


CONVERSATION = [
    {"role": "system", "content": "You are an expert competitive programmer."},
    {"role": "user", "content": "Print 1."},
    {
        "role": "assistant",
        "content": "Testing.",
        "tool_calls": [{"function": {"name": "run_code", "arguments": {"code": "print(1)", "language": "python"}}}],
    },
    {"role": "tool", "content": "1"},
    {"role": "assistant", "content": "Done."},
    {"role": "user", "content": "Now print 2."},
]


_render = functools.partial(render_template, bos_token="<|startoftext|>")


@pytest.fixture(scope="module")
def template() -> str:
    return TEMPLATE_PATH.read_text()


@pytest.fixture(scope="module")
def stock() -> str:
    return stock_template(LFM2_24B_A2B)


@pytest.mark.parametrize("level", sorted(LEVEL_LINES))
def test_each_level_follows_the_system_text_before_the_tools(template, level):
    text = _render(template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort=level)
    assert text.startswith(
        "<|startoftext|><|im_start|>system\nYou are an expert competitive programmer.\n\n"
        + LEVEL_LINES[level]
        + '\nList of tools: [{"type": "function"'
    )
    assert text.count("Reasoning effort") == 1
    assert text.endswith("<|im_start|>assistant\n")


def test_an_unknown_level_states_the_level_alone_and_no_level_no_line(template):
    unknown = _render(template, CONVERSATION[:2], reasoning_effort="extreme")
    assert (
        "<|im_start|>system\nYou are an expert competitive programmer.\n\nReasoning effort: extreme.<|im_end|>"
        in unknown
    )
    assert "Reasoning effort" not in _render(template, CONVERSATION, tools=RUN_CODE_TOOLS)


def test_effort_without_a_system_message_opens_a_system_block(template):
    text = _render(template, CONVERSATION[1:2], add_generation_prompt=True, reasoning_effort="medium")
    assert text.startswith(
        "<|startoftext|><|im_start|>system\n" + LEVEL_LINES["medium"] + "<|im_end|>\n<|im_start|>user"
    )


@pytest.mark.parametrize("conversation", [CONVERSATION, CONVERSATION[1:4]], ids=["with-system", "tool-loop"])
def test_matches_the_hub_template_apart_from_the_effort_line(template, stock, conversation):
    kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True}
    theirs = _render(stock, conversation, **kwargs)
    assert _render(template, conversation, **kwargs) == theirs
    ours = _render(template, conversation, reasoning_effort="high", **kwargs)
    separator = "\n\n" if conversation[0]["role"] == "system" else ""
    trailing = "" if separator else "\n"
    assert ours.replace(separator + LEVEL_LINES["high"] + trailing, "") == theirs


def test_the_run_takes_drawn_levels_only_from_this_template_and_refuses_thinking_off(template, stock):
    """The hub template renders one prompt at every level, so a run drawing levels refuses it; the model has no
    reasoning mode to switch off, so the generation prompt is one either way."""
    tokenizer = load_cached_tokenizer(LFM2_24B_A2B)
    tokenizer.chat_template = stock
    with pytest.raises(ValueError, match="same generation prompt at two of them"):
        verify_template_states_effort(tokenizer, {}, VALID_REASONING_EFFORTS)
    tokenizer.chat_template = template
    verify_template_states_effort(tokenizer, {}, VALID_REASONING_EFFORTS)
    verify_template_states_effort(tokenizer, {}, (None,))
    with pytest.raises(ValueError, match="renders the same generation prompt either way"):
        verify_template_closes_thinking(tokenizer, {"reasoning_effort": "medium"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
