#!/usr/bin/env python
"""``jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja`` states the episode's reasoning effort level and what it
asks for in the system block, never a token count, and otherwise renders every Qwen3.5 hub template token-for-token,
reasoning dropped before the last user query included; under ``preserve_thinking: false`` a turn carrying no reasoning
renders no block."""

import pytest

from halo.environments.rollout_config import (
    VALID_REASONING_EFFORTS,
    verify_template_closes_thinking,
    verify_template_states_effort,
)
from tests.common.effort_templates import (
    FLAGGED_RUN_CODE_TOOLS,
    LEVEL_LINES,
    build_run_code_call,
    render_template,
    stock_template,
)
from tests.common.models import QWEN3_5_2B, QWEN3_5_9B, QWEN3_5_MOE, QWEN3_5_MOE_35B, QWEN3_5_MOE_122B
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "qwen3" / "qwen3.5-reasoning-effort.jinja"
# The 2B's hub template thinks only under enable_thinking: true; the larger releases share one that thinks unless false.
SWITCH_OFF_BY_DEFAULT = {QWEN3_5_2B}
STOCK_TEMPLATE_REPOS = (QWEN3_5_2B, QWEN3_5_9B, QWEN3_5_MOE_35B, QWEN3_5_MOE_122B, QWEN3_5_MOE)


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
    {"role": "assistant", "content": "Done.", "reasoning_content": "Output matches."},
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


@pytest.mark.parametrize("level", sorted(LEVEL_LINES))
def test_each_level_is_stated_once_in_the_system_block(template, level):
    text = render_template(
        template, CONVERSATION, tools=FLAGGED_RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort=level
    )
    system_block, rest = text.split("<|im_end|>\n", 1)
    assert system_block.startswith("<|im_start|>system\n# Tools\n\nYou have access to the following functions:")
    assert system_block.endswith("You are an expert competitive programmer.\n\n" + LEVEL_LINES[level])
    assert "Reasoning effort" not in rest, "the effort line belongs to the system block only"
    assert "tokens" not in text


def test_an_unknown_level_states_the_level_alone_and_no_level_no_line(template):
    text = render_template(template, CONVERSATION[:2], add_generation_prompt=True, reasoning_effort="extreme")
    assert text.startswith(
        "<|im_start|>system\nYou are an expert competitive programmer.\n\nReasoning effort: extreme.<|im_end|>\n"
    )
    assert "Reasoning effort" not in render_template(
        template, CONVERSATION[:2], tools=FLAGGED_RUN_CODE_TOOLS, add_generation_prompt=True
    )


def test_effort_without_a_system_message_opens_a_system_block(template):
    text = render_template(template, CONVERSATION[1:2], add_generation_prompt=True, reasoning_effort="medium")
    assert text.startswith("<|im_start|>system\n" + LEVEL_LINES["medium"] + "<|im_end|>\n<|im_start|>user\nPrint 1.")


def test_past_reasoning_renders_after_the_last_user_query_only(template):
    text = render_template(template, CONVERSATION, tools=FLAGGED_RUN_CODE_TOOLS)
    assert (
        "<|im_start|>assistant\n<tool_call>\n<function=run_code>\n<parameter=code>\nprint(1)\n</parameter>\n</function>"
        "\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n1\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\nDone.<|im_end|>\n"
    ) in text
    assert "A one-liner" not in text and "Output matches" not in text
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\nTesting.\n\n<tool_call>" in text
    assert "<parameter=verbose>\nTrue\n</parameter>" in text, "a boolean argument keeps the hub's spelling"


def test_thinking_is_on_unless_the_switch_is_false(template):
    on = render_template(template, CONVERSATION[:2], add_generation_prompt=True)
    assert on.endswith("<|im_start|>assistant\n<think>\n")
    assert render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=True) == on
    off = render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=False)
    assert off == on + "\n</think>\n\n"


def test_the_closed_prompt_is_a_token_prefix_of_the_assistant_turn(template):
    tokenizer = load_cached_tokenizer(QWEN3_5_2B)
    off = render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=False)
    row = render_template(template, [*CONVERSATION[:2], {"role": "assistant", "content": "1"}])
    prompt_ids = tokenizer(off, add_special_tokens=False)["input_ids"]
    assert tokenizer(row, add_special_tokens=False)["input_ids"][: len(prompt_ids)] == prompt_ids


def test_the_run_accepts_it_for_thinking_off_and_for_drawn_levels(template):
    tokenizer = load_cached_tokenizer(QWEN3_5_2B)
    tokenizer.chat_template = template
    verify_template_closes_thinking(tokenizer, {})
    verify_template_states_effort(tokenizer, {}, VALID_REASONING_EFFORTS)
    verify_template_states_effort(tokenizer, {"enable_thinking": False}, VALID_REASONING_EFFORTS)


PARITY_CONVERSATIONS = {
    "two_queries": CONVERSATION,
    "nudged_tool_loop": [*TOOL_LOOP, {"role": "user", "content": "Go on."}],
    "empty_system": [{"role": "system", "content": ""}, *TOOL_LOOP],
}


@pytest.mark.parametrize("repo", STOCK_TEMPLATE_REPOS)
@pytest.mark.parametrize("switch", [{}, {"enable_thinking": True}, {"enable_thinking": False}], ids=str)
@pytest.mark.parametrize("name", sorted(PARITY_CONVERSATIONS))
def test_matches_the_hub_template_apart_from_the_effort_line(template, repo, switch, name):
    """Every hub form, the 2B's default aside: it does not think unless asked, and this template thinks unless told
    not to, the run's default."""
    if not switch and repo in SWITCH_OFF_BY_DEFAULT:
        switch = {"enable_thinking": True}
    stock, messages = stock_template(repo), PARITY_CONVERSATIONS[name]
    for tools in (FLAGGED_RUN_CODE_TOOLS, None):
        theirs = render_template(stock, messages, tools=tools, add_generation_prompt=True, **switch)
        assert render_template(template, messages, tools=tools, add_generation_prompt=True, **switch) == theirs
    theirs = render_template(stock, messages, tools=FLAGGED_RUN_CODE_TOOLS, add_generation_prompt=True, **switch)
    ours = render_template(
        template, messages, tools=FLAGGED_RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort="high", **switch
    )
    assert ours.replace("\n\n" + LEVEL_LINES["high"], "") == theirs


def test_without_preserved_thinking_a_turn_carrying_no_reasoning_renders_no_block(template):
    """With no reasoning carried, a history of empty think blocks leads the model to end its turn inside its reasoning;
    under preserve_thinking: false such a turn renders none, while a turn's own reasoning still renders."""
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\nTesting." in render_template(template, TOOL_LOOP)
    dropped = render_template(template, TOOL_LOOP, add_generation_prompt=True, preserve_thinking=False)
    assert "<|im_start|>assistant\nTesting.\n\n<tool_call>" in dropped and "</think>" not in dropped
    assert dropped.endswith("<|im_start|>assistant\n<think>\n")
    carried = [TOOL_LOOP[0], {**TOOL_LOOP[1], "reasoning_content": "Try it."}, TOOL_LOOP[2]]
    assert "<think>\nTry it.\n</think>" in render_template(template, carried, preserve_thinking=False)
    assert render_template(template, CONVERSATION[:6], preserve_thinking=False) == render_template(
        template, CONVERSATION[:6]
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
