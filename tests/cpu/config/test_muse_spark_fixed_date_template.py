#!/usr/bin/env python
"""``jinja-templates/muse-spark/muse-spark-fixed-date.jinja`` renders the Muse Spark Open hub template token-for-token,
except that it never stamps the day it renders. The hub template is the copy vendored at the pinned revision."""

import pytest
from jinja2.exceptions import TemplateError

from halo.data.chat_render import render_chat_template, supports_wire_form_arguments
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort
from tests.common.effort_templates import RUN_CODE_TOOLS, render_template
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import word_level_tokenizer

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "muse-spark" / "muse-spark-fixed-date.jinja"
HUB_TEMPLATE_PATH = REPO_ROOT / "tests" / "common" / "hub_templates" / "muse-spark-open.jinja"
BOS = "<|begin_of_text|>"
# Two days a run could render the same row on.
DAYS = ("2026-12-01", "2027-03-15")
# The levels the hub template takes; any other raises.
LEVELS = ("low", "medium", "high", "xhigh")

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
            "content": "Running it.",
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
    assert len(theirs) == 2, "premise: the hub template's default system block states the render's own day"


@pytest.mark.parametrize("name", sorted(CONVERSATIONS))
@pytest.mark.parametrize("generation_prompt", [False, True])
def test_with_a_stated_date_it_renders_the_hub_template_token_for_token(template, hub, name, generation_prompt):
    variables = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": generation_prompt, "current_date": DAYS[0]}
    for level in (None, *LEVELS):
        effort = {} if level is None else {"reasoning_effort": level}
        expected = _render(hub, CONVERSATIONS[name], **variables, **effort)
        assert f"Current date: {DAYS[0]}." in expected
        assert _render(template, CONVERSATIONS[name], **variables, **effort) == expected


def test_a_rows_level_reaches_the_render(template):
    """The hub's own ``reasoning_effort`` variable states each level as its reasoning strength, so a dataset's level
    column is admitted; a level the hub does not take raises, as on the hub."""
    lines = {
        level: _render(template, CONVERSATIONS["plain"], reasoning_effort=level).split("Reasoning strength: ")[1][:4]
        for level in LEVELS
    }
    assert len(set(lines.values())) == len(LEVELS), lines
    default = _render(template, CONVERSATIONS["plain"])
    assert default == _render(template, CONVERSATIONS["plain"], reasoning_effort="xhigh")
    reject_unrendered_reasoning_effort(_tokenizer(template), "level")
    with pytest.raises(TemplateError, match="Unsupported reasoning_effort: none"):
        _render(template, CONVERSATIONS["plain"], reasoning_effort="none")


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
