#!/usr/bin/env python
"""``jinja-templates/qwen3/qwen3-instruct-2507-reasoning-effort.jinja`` states the episode's reasoning effort level and
what it asks for after the system text, never a token count, and otherwise renders the Qwen3 Instruct-2507 hub
template token-for-token: no think block anywhere, whatever thinking variables a run sends."""

import pytest

from halo.environments.rollout_config import (
    VALID_REASONING_EFFORTS,
    verify_template_closes_thinking,
    verify_template_states_effort,
)
from tests.common.effort_templates import LEVEL_LINES, RUN_CODE_TOOLS, render_template
from tests.common.models import QWEN3_4B_INSTRUCT, QWEN3_30B_A3B
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "qwen3" / "qwen3-instruct-2507-reasoning-effort.jinja"
STOCK_TEMPLATE_REPOS = (QWEN3_4B_INSTRUCT, QWEN3_30B_A3B)

CALL = [{"function": {"name": "run_code", "arguments": {"code": "print(1)", "language": "python"}}}]
CONVERSATION = [
    {"role": "system", "content": "You are an expert competitive programmer."},
    {"role": "user", "content": "Print 1."},
    {"role": "assistant", "content": "Testing.", "tool_calls": CALL},
    {"role": "tool", "content": "1"},
    {"role": "assistant", "content": "Done."},
    {"role": "user", "content": "Now print 2."},
]
THINKING_VARIABLES = [{}, {"enable_thinking": True}, {"enable_thinking": False}, {"preserve_thinking": False}]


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
    plain = render_template(template, CONVERSATION[1:2], add_generation_prompt=True, reasoning_effort=level)
    assert plain == f"<|im_start|>system\n{LEVEL_LINES[level]}<|im_end|>\n<|im_start|>user\nPrint 1.<|im_end|>\n" + (
        "<|im_start|>assistant\n"
    )


def test_an_unknown_level_states_the_level_alone_and_no_level_no_line(template):
    text = render_template(template, CONVERSATION[:2], reasoning_effort="extreme")
    assert "You are an expert competitive programmer.\n\nReasoning effort: extreme.<|im_end|>\n" in text
    assert "Reasoning effort" not in render_template(
        template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True
    )


def test_the_run_accepts_drawn_levels_where_the_hub_template_is_refused(template):
    """A draw among levels needs the level in the prompt; the model has no reasoning block for thinking off to close."""
    tokenizer = load_cached_tokenizer(QWEN3_4B_INSTRUCT)
    with pytest.raises(ValueError, match="renders the same generation prompt at two of them"):
        verify_template_states_effort(tokenizer, {}, VALID_REASONING_EFFORTS)
    tokenizer.chat_template = template
    verify_template_states_effort(tokenizer, {}, VALID_REASONING_EFFORTS)
    with pytest.raises(ValueError, match="renders the same generation prompt either way"):
        verify_template_closes_thinking(tokenizer, {})


@pytest.mark.parametrize("repo", STOCK_TEMPLATE_REPOS)
@pytest.mark.parametrize("variables", THINKING_VARIABLES, ids=str)
@pytest.mark.parametrize("closed", [False, True], ids=["open", "closed"])
def test_matches_the_hub_template_apart_from_the_effort_line(template, repo, variables, closed):
    stock = load_cached_tokenizer(repo).chat_template
    messages = [*CONVERSATION[:2], {"role": "assistant", "content": "1"}] if closed else CONVERSATION
    kwargs = {"add_generation_prompt": not closed, **variables}
    for tools in (RUN_CODE_TOOLS, None):
        theirs = render_template(stock, messages, tools=tools, **kwargs)
        assert render_template(template, messages, tools=tools, **kwargs) == theirs
        assert "<think>" not in theirs
    ours = render_template(template, messages, tools=RUN_CODE_TOOLS, reasoning_effort="low", **kwargs)
    assert ours.replace(LEVEL_LINES["low"] + "\n\n", "", 1) == render_template(
        stock, messages, tools=RUN_CODE_TOOLS, **kwargs
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
