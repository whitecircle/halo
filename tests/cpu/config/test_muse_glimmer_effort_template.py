#!/usr/bin/env python
"""``jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja`` renders the Muse Glimmer hub template
token-for-token, except that it states ``reasoning_effort`` in the model's own reasoning-strength line and never stamps
the day it renders. The hub template is the copy vendored at the pinned revision."""

import pytest

from halo.data.chat_render import render_chat_template, supports_wire_form_arguments
from halo.environments.rollout_config import (
    VALID_REASONING_EFFORTS,
    verify_template_closes_thinking,
    verify_template_states_effort,
)
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort
from tests.common.effort_templates import RUN_CODE_TOOLS, render_template
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import word_level_tokenizer

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
HUB_TEMPLATE_PATH = REPO_ROOT / "tests" / "common" / "hub_templates" / "muse-glimmer-30b.jinja"
BOS = "<|begin_of_text|>"
# Two days a run could render the same row on.
DAYS = ("2026-12-01", "2027-03-15")
# The model card's levels.
STRENGTHS = ("low", "medium", "high", "xhigh")

RUN_CODE = {"name": "run_code", "arguments": {"code": "print(1)", "language": "python"}}
CONVERSATIONS = {
    "plain": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
    "system": [
        {"role": "system", "content": "You are an expert competitive programmer."},
        {"role": "user", "content": "Print 1."},
        {"role": "assistant", "content": "Done."},
    ],
    "tool-loop": [
        {"role": "user", "content": "Print 1."},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "A one-liner will do.",
            "tool_calls": [{"id": "c0", "function": RUN_CODE}, {"id": "c1", "function": RUN_CODE}],
        },
        {"role": "tool", "tool_call_id": "c0", "content": "1"},
        {"role": "tool", "tool_call_id": "c1", "content": "1"},
        {"role": "assistant", "content": "Done.", "reasoning_content": "Output matches."},
    ],
    "image": [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe it."}]},
        {"role": "assistant", "content": "A square."},
    ],
}


@pytest.fixture(scope="module")
def template() -> str:
    return TEMPLATE_PATH.read_text()


@pytest.fixture(scope="module")
def hub() -> str:
    return HUB_TEMPLATE_PATH.read_text()


def _on_day(day: str):
    return lambda fmt: day


def _render(text: str, conversation, **variables) -> str:
    return render_template(text, conversation, bos_token=BOS, **variables)


def _tokenizer(template: str):
    tokenizer = word_level_tokenizer()
    tokenizer.chat_template = template
    tokenizer.bos_token = BOS
    return tokenizer


@pytest.mark.parametrize("name", sorted(CONVERSATIONS))
def test_a_row_renders_alike_on_any_day_and_the_hub_template_does_not(template, hub, name):
    conversation = CONVERSATIONS[name]
    ours = {_render(template, conversation, tools=RUN_CODE_TOOLS, strftime_now=_on_day(day)) for day in DAYS}
    theirs = {_render(hub, conversation, tools=RUN_CODE_TOOLS, strftime_now=_on_day(day)) for day in DAYS}
    assert len(ours) == 1
    assert "Current date" not in next(iter(ours))
    if conversation[0]["role"] != "system":
        assert len(theirs) == 2, "premise: the hub template's default system block states the render's own day"


@pytest.mark.parametrize("name", sorted(CONVERSATIONS))
@pytest.mark.parametrize("generation_prompt", [False, True])
def test_with_a_stated_date_and_strength_it_renders_the_hub_template_token_for_token(
    template, hub, name, generation_prompt
):
    variables = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": generation_prompt, "current_date": DAYS[0]}
    for strength in (None, *STRENGTHS):
        level = {} if strength is None else {"reasoning_strength": strength}
        expected = _render(hub, CONVERSATIONS[name], **variables, **level)
        assert _render(template, CONVERSATIONS[name], **variables, **level) == expected
        if strength is not None:
            assert _render(template, CONVERSATIONS[name], **variables, reasoning_effort=strength) == expected


@pytest.mark.parametrize("level", VALID_REASONING_EFFORTS)
def test_reasoning_effort_states_the_level_as_the_models_reasoning_strength(template, level):
    text = _render(template, CONVERSATIONS["plain"], add_generation_prompt=True, reasoning_effort=level)
    assert f"\n\nReasoning strength: {level}.\n\n# Valid recipients" in text
    assert text.count("Reasoning strength") == 1
    assert text.endswith("<|start|>assistant")


def test_reasoning_effort_wins_over_the_hub_variable_and_the_default_is_high(template):
    both = _render(template, CONVERSATIONS["plain"], reasoning_effort="low", reasoning_strength="xhigh")
    assert "Reasoning strength: low." in both
    assert "Reasoning strength: high." in _render(template, CONVERSATIONS["plain"])


def test_a_system_prompt_stating_its_own_effort_keeps_it(template):
    """The hub's normalization: a prompt carrying the line keeps its own level over the row's."""
    conversation = [{"role": "system", "content": "Reasoning effort: medium."}, {"role": "user", "content": "Hi"}]
    text = _render(template, conversation, reasoning_effort="low")
    assert "Reasoning strength: medium." in text and "Reasoning strength: low." not in text


def test_the_run_takes_drawn_and_row_levels_only_from_this_template(template, hub):
    """The hub template reads no ``reasoning_effort``: an environment drawing levels and a dataset's level column are
    both refused on it, and both pass on this one."""
    tokenizer = _tokenizer(hub)
    with pytest.raises(ValueError, match="same generation prompt at two of them"):
        verify_template_states_effort(tokenizer, {}, VALID_REASONING_EFFORTS)
    with pytest.raises(ValueError, match="reasoning_effort_field='level'"):
        reject_unrendered_reasoning_effort(tokenizer, "level")
    tokenizer = _tokenizer(template)
    verify_template_states_effort(tokenizer, {}, VALID_REASONING_EFFORTS)
    reject_unrendered_reasoning_effort(tokenizer, "level")


def test_thinking_cannot_be_switched_off(template):
    """Reasoning strength is the model's only reasoning control, so ``rollout_thinking: false`` is refused."""
    with pytest.raises(ValueError, match="renders the same generation prompt either way"):
        verify_template_closes_thinking(_tokenizer(template), {"reasoning_effort": "low"})


@pytest.mark.parametrize("with_tools", [False, True])
def test_wire_form_tool_arguments_render_as_their_mapping(template, with_tools):
    """The template raises on a call's argument text, so the renderer hands it the mapping, as an engine does."""
    tokenizer = _tokenizer(template)
    assert not supports_wire_form_arguments(tokenizer, with_tools=with_tools)
    as_mapping = CONVERSATIONS["tool-loop"]
    as_text = [
        {
            **message,
            "tool_calls": [
                {**call, "function": {**call["function"], "arguments": '{"code": "print(1)", "language": "python"}'}}
                for call in message["tool_calls"]
            ],
        }
        if message.get("tool_calls")
        else message
        for message in as_mapping
    ]
    tools = {"tools": RUN_CODE_TOOLS} if with_tools else {}
    rendered = render_chat_template(tokenizer, as_text, **tools)
    assert rendered == render_chat_template(tokenizer, as_mapping, **tools)
    assert '<atem:parameter name="code">print(1)</atem:parameter>' in rendered


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
