#!/usr/bin/env python
"""``jinja-templates/glm/glm5.3-reasoning-effort.jinja`` states the episode's reasoning effort level and what it asks
for in the hub template's effort turn, never a token count, keeps thinking always on as the hub does, and otherwise
renders the hub template token-for-token; under ``preserve_thinking: false`` a turn showing no reasoning renders no
block. The hub template is the copy vendored at the pinned revision."""

import re

import pytest

from halo.environments.rollout_config import verify_template_closes_thinking, verify_template_states_effort
from tests.common.effort_templates import LEVEL_LINES, RUN_CODE_TOOLS, as_text_parts, render_template
from tests.common.models import GLM5_3_FLASH, PINNED_REVISIONS
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "glm" / "glm5.3-reasoning-effort.jinja"
HUB_TEMPLATE_PATH = REPO_ROOT / "tests" / "common" / "hub_templates" / "glm-5.3-flash.jinja"
PREAMBLE = "[gMASK]<sop>"
# The hub's own effort turn per level: it reads low and high, and anything else, medium included, as Max.
HUB_EFFORT_TURNS = {level: f"<|system|>Reasoning Effort: {level.capitalize()}" for level in ("low", "high")}
HUB_DEFAULT_EFFORT_TURN = "<|system|>Reasoning Effort: Max"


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


@pytest.fixture(scope="module")
def hub_template() -> str:
    return HUB_TEMPLATE_PATH.read_text()


def _tokenizer():
    return load_cached_tokenizer(GLM5_3_FLASH, revision=PINNED_REVISIONS[GLM5_3_FLASH])


@pytest.mark.parametrize("level", LEVELS)
def test_each_level_is_stated_once_in_the_effort_turn_ahead_of_the_tools(template, level):
    text = render_template(
        template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort=level
    )
    assert text.startswith(PREAMBLE + "<|system|>" + LEVEL_LINES[level] + "<|system|>\n# Tools\n")
    assert text.count("Reasoning effort") == 1 and "Reasoning Effort" not in text
    assert text.endswith("<|assistant|><think>")


@pytest.mark.parametrize("level", LEVELS)
def test_the_line_states_no_token_count_whatever_the_caller_passes(template, level):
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
    assert plain.startswith(PREAMBLE + "<|system|>You are an expert") and "effort" not in plain.lower()


@pytest.mark.parametrize("level", LEVELS)
def test_the_line_takes_the_slot_of_the_hubs_effort_turn(template, hub_template, level):
    """The hub states medium as Max, above high, so its own turn would invert the run's middle level."""
    kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True, "reasoning_effort": level}
    hub_turn = HUB_EFFORT_TURNS.get(level, HUB_DEFAULT_EFFORT_TURN)
    ours = render_template(template, CONVERSATION, **kwargs)
    assert ours.replace("<|system|>" + LEVEL_LINES[level], hub_turn, 1) == render_template(
        hub_template, CONVERSATION, **kwargs
    )


def test_assistant_turns_render_reasoning_tool_calls_and_tool_responses(template):
    text = render_template(template, CONVERSATION, tools=RUN_CODE_TOOLS)
    assert (
        "<|user|>Print 1.<|assistant|><think>A one-liner will do.</think><tool_call>run_code<arg_key>code</arg_key>"
        "<arg_value>print(1)</arg_value><arg_key>language</arg_key><arg_value>python</arg_value></tool_call>"
        "<|observation|><tool_response>1</tool_response><|assistant|><think>Output matches.</think>Done."
        "<|user|>Now print 2."
    ) in text
    plain = render_template(template, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])
    assert plain == PREAMBLE + "<|user|>q<|assistant|><think></think>a"


def test_thinking_is_always_on_so_the_runs_checks_refuse_thinking_off_and_accept_the_levels(template):
    """The hub has no non-thinking mode, so the template reads no switch and ``rollout_thinking: false`` refuses it."""
    on = render_template(template, CONVERSATION[:2], add_generation_prompt=True)
    assert on.endswith("<|assistant|><think>")
    assert render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=False) == on
    tokenizer = _tokenizer()
    tokenizer.chat_template = template
    with pytest.raises(ValueError, match="renders the same generation prompt either way"):
        verify_template_closes_thinking(tokenizer, {})
    verify_template_states_effort(tokenizer, {}, LEVELS)


def test_the_sampled_turn_extends_the_prompt_token_for_token(template):
    tokenizer = _tokenizer()
    prompt = render_template(
        template, CONVERSATION[:2], tools=RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort="low"
    )
    turn = {"role": "assistant", "content": "1", "reasoning_content": "Easy."}
    row = render_template(template, [*CONVERSATION[:2], turn], tools=RUN_CODE_TOOLS, reasoning_effort="low")
    assert row == prompt + "Easy.</think>1"
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    assert tokenizer(row, add_special_tokens=False)["input_ids"][: len(prompt_ids)] == prompt_ids


def test_without_preserved_thinking_a_turn_showing_no_reasoning_renders_no_block(template):
    """With no reasoning carried, a history of empty blocks leads the model to end its turn inside its reasoning;
    under preserve_thinking: false such a turn renders none, while a turn's own reasoning still renders."""
    assert "<|assistant|><think></think>Testing.<tool_call>" in render_template(template, TOOL_LOOP)
    dropped = render_template(template, TOOL_LOOP, add_generation_prompt=True, preserve_thinking=False)
    assert "<|assistant|>Testing.<tool_call>run_code" in dropped and "</think>" not in dropped
    assert dropped.endswith("<|assistant|><think>")
    blank = [TOOL_LOOP[0], {**TOOL_LOOP[1], "reasoning_content": " \n"}, TOOL_LOOP[2]]
    assert render_template(template, blank, preserve_thinking=False) == render_template(
        template, TOOL_LOOP, preserve_thinking=False
    )
    carried = [TOOL_LOOP[0], {**TOOL_LOOP[1], "reasoning_content": "Try it."}, TOOL_LOOP[2]]
    assert "<|assistant|><think>Try it.</think>Testing." in render_template(template, carried, preserve_thinking=False)
    cleared = render_template(template, CONVERSATION, clear_thinking=True, preserve_thinking=False)
    assert "<|user|>Print 1.<|assistant|><tool_call>run_code" in cleared and "think>" not in cleared


def test_string_and_content_parts_render_the_same_prompt(template):
    kwargs = {
        "tools": RUN_CODE_TOOLS,
        "add_generation_prompt": True,
        "reasoning_effort": "high",
        "preserve_thinking": False,
    }
    assert render_template(template, as_text_parts(CONVERSATION), **kwargs) == render_template(
        template, CONVERSATION, **kwargs
    )


@pytest.mark.parametrize("conversation", [CONVERSATION, TOOL_LOOP], ids=["carried", "bare"])
@pytest.mark.parametrize("switch", [{}, {"preserve_thinking": True}, {"clear_thinking": True}], ids=str)
def test_matches_the_hub_template_apart_from_the_effort_turn(template, hub_template, conversation, switch):
    kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True, **switch}
    theirs = render_template(hub_template, conversation, **kwargs).replace(HUB_DEFAULT_EFFORT_TURN, "", 1)
    assert render_template(template, conversation, **kwargs) == theirs
    ours = render_template(template, conversation, reasoning_effort="high", **kwargs)
    assert ours.replace("<|system|>" + LEVEL_LINES["high"], "", 1) == theirs


def test_without_preserved_thinking_a_history_carrying_reasoning_matches_the_hub(template, hub_template):
    """Every turn carrying reasoning, preserve_thinking: false changes nothing."""
    kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True, "reasoning_effort": "high"}
    theirs = render_template(hub_template, CONVERSATION, **kwargs).replace(HUB_EFFORT_TURNS["high"], "", 1)
    ours = render_template(template, CONVERSATION, preserve_thinking=False, **kwargs)
    assert ours.replace("<|system|>" + LEVEL_LINES["high"], "", 1) == theirs


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
