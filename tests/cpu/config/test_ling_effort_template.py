#!/usr/bin/env python
"""``jinja-templates/ling/ling-reasoning-effort.jinja`` states the episode's reasoning effort level and what it asks for
in the system block, never a token count, and otherwise renders the Ling-mini-2.0 hub template token-for-token. Its
hub template pins ``detailed thinking off``, so it reads no switch and ``rollout_thinking: false`` refuses it."""

import json
from pathlib import Path

import pytest
from huggingface_hub import try_to_load_from_cache

from halo.environments.rollout_config import (
    VALID_REASONING_EFFORTS,
    verify_template_closes_thinking,
    verify_template_states_effort,
)
from tests.common.effort_templates import LEVEL_LINES, RUN_CODE_TOOLS, render_template
from tests.common.models import BAILING_MOE_LING_MINI
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer, skip_uncached

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "ling" / "ling-reasoning-effort.jinja"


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


@pytest.fixture(scope="module")
def template() -> str:
    return TEMPLATE_PATH.read_text()


@pytest.fixture(scope="module")
def stock() -> str:
    """The hub template (in ``tokenizer_config.json``) at the revision ``from_pretrained`` loads, from the local cache
    only."""
    path = try_to_load_from_cache(BAILING_MOE_LING_MINI, "tokenizer_config.json")
    if not isinstance(path, str):
        skip_uncached(BAILING_MOE_LING_MINI, "chat template of")
    return json.loads(Path(path).read_text())["chat_template"]


@pytest.mark.parametrize("level", sorted(LEVEL_LINES))
def test_each_level_follows_the_system_text_before_the_tools(template, level):
    text = render_template(
        template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort=level
    )
    assert text.startswith(
        "<role>SYSTEM</role>You are an expert competitive programmer.\n" + LEVEL_LINES[level] + "\n# Tools\n\n"
    )
    assert text.count("Reasoning effort") == 1
    assert text.endswith("<role>ASSISTANT</role>")


def test_an_unknown_level_states_the_level_alone_and_no_level_no_line(template):
    unknown = render_template(template, CONVERSATION[:2], reasoning_effort="extreme")
    assert unknown.startswith(
        "<role>SYSTEM</role>You are an expert competitive programmer.\nReasoning effort: extreme.\ndetailed thinking off"
    )
    assert "Reasoning effort" not in render_template(template, CONVERSATION, tools=RUN_CODE_TOOLS)


def test_effort_without_a_system_message_leads_the_system_block(template):
    text = render_template(template, CONVERSATION[1:2], add_generation_prompt=True, reasoning_effort="medium")
    assert text.startswith("<role>SYSTEM</role>" + LEVEL_LINES["medium"] + "\ndetailed thinking off<|role_end|>")


@pytest.mark.parametrize("conversation", [CONVERSATION, CONVERSATION[1:4]], ids=["with-system", "tool-loop"])
def test_matches_the_hub_template_apart_from_the_effort_line(template, stock, conversation):
    kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True}
    theirs = render_template(stock, conversation, **kwargs)
    assert render_template(template, conversation, **kwargs) == theirs
    ours = render_template(template, conversation, reasoning_effort="high", **kwargs)
    assert ours.replace(LEVEL_LINES["high"] + "\n", "") == theirs


def test_the_run_takes_drawn_levels_only_from_this_template_and_refuses_thinking_off(template, stock):
    """The hub template renders one prompt at every level, so a run drawing levels refuses it; it pins thinking off,
    so the generation prompt is one either way."""
    tokenizer = load_cached_tokenizer(BAILING_MOE_LING_MINI, trust_remote_code=True)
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
