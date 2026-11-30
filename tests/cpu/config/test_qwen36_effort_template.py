#!/usr/bin/env python
"""``jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja`` states the episode's reasoning effort level and what it
asks for in the system block, never a token count, and otherwise renders the hub template's ``preserve_thinking=true`` form
token-for-token; under ``preserve_thinking: false`` a turn carrying no reasoning renders no block."""

import re

import pytest

from tests.common.effort_templates import (
    LEVEL_LINES,
    QWEN3_6_EFFORT_TEMPLATE,
    RUN_CODE_TOOLS,
    render_template,
    stock_template,
)
from tests.common.models import QWEN3_6_MOE_35B
from tests.common.tokenizers import load_cached_tokenizer

STOCK_TEMPLATE_REPO = QWEN3_6_MOE_35B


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


@pytest.fixture(scope="module")
def template() -> str:
    return QWEN3_6_EFFORT_TEMPLATE.read_text()


@pytest.mark.parametrize("level", sorted(LEVEL_LINES))
def test_each_level_is_stated_once_in_the_system_block(template, level):
    text = render_template(
        template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort=level
    )
    system_block, rest = text.split("<|im_end|>\n", 1)
    assert system_block.startswith("<|im_start|>system\n# Tools\n\nYou have access to the following functions:")
    assert system_block.endswith("You are an expert competitive programmer.\n\n" + LEVEL_LINES[level])
    assert "Reasoning effort" not in rest, "the effort line belongs to the system block only"
    assert text.endswith("<|im_start|>assistant\n<think>\n")


@pytest.mark.parametrize("level", sorted(LEVEL_LINES))
def test_the_line_states_no_token_count_whatever_the_caller_passes(template, level):
    """The model is told its level, never a count: the line carries no digit, and a stale budget variable a
    caller still passes changes nothing in the render."""
    text = render_template(template, CONVERSATION[:2], add_generation_prompt=True, reasoning_effort=level)
    effort_line = next(line for line in text.splitlines() if line.startswith("Reasoning effort"))
    assert not re.search(r"\d", effort_line), effort_line
    assert "tokens" not in text
    stale = render_template(
        template,
        CONVERSATION[:2],
        add_generation_prompt=True,
        reasoning_effort=level,
        reasoning_budget=16384,
        reasoning_budget_soft=True,
    )
    assert stale == text


def test_an_unknown_level_states_the_level_alone(template):
    text = render_template(template, CONVERSATION[:2], add_generation_prompt=True, reasoning_effort="extreme")
    assert text.startswith(
        "<|im_start|>system\nYou are an expert competitive programmer.\n\nReasoning effort: extreme.<|im_end|>\n"
    )


def test_no_effort_renders_no_effort_line(template):
    text = render_template(template, CONVERSATION[:2], tools=RUN_CODE_TOOLS, add_generation_prompt=True)
    assert "Reasoning effort" not in text
    assert text.count("<|im_start|>system\n") == 1


def test_effort_without_a_system_message_opens_a_system_block(template):
    text = render_template(template, CONVERSATION[1:2], add_generation_prompt=True, reasoning_effort="medium")
    assert text.startswith("<|im_start|>system\n" + LEVEL_LINES["medium"] + "<|im_end|>\n<|im_start|>user\nPrint 1.")
    assert text.count("<|im_start|>system\n") == 1


def test_assistant_turns_render_reasoning_tool_calls_and_tool_responses(template):
    text = render_template(template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=False)
    assert (
        "<|im_start|>assistant\n<think>\nA one-liner will do.\n</think>\n\n<tool_call>\n<function=run_code>\n"
        "<parameter=code>\nprint(1)\n</parameter>\n<parameter=language>\npython\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n1\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\nOutput matches.\n</think>\n\nDone.<|im_end|>\n"
        "<|im_start|>user\nNow print 2.<|im_end|>\n"
    ) in text
    # A turn that carries no reasoning still renders the (empty) think block the hub's preserved form emits.
    plain = render_template(template, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])
    assert plain.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\na<|im_end|>\n")


def test_enable_thinking_false_closes_the_block_the_assistant_turn_renders(template):
    """Thinking stays on unless the switch is false, which closes the block in the generation prompt exactly as an
    assistant turn without reasoning renders it, so that turn's row extends the prompt it was sampled from."""
    on = render_template(template, CONVERSATION[:2], add_generation_prompt=True)
    assert on.endswith("<|im_start|>assistant\n<think>\n")
    assert render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=True) == on
    off = render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=False)
    assert off == on + "\n</think>\n\n"
    row = render_template(template, [*CONVERSATION[:2], {"role": "assistant", "content": "1"}], enable_thinking=False)
    assert row.startswith(off) and row[len(off) :] == "1<|im_end|>\n"


def test_the_closed_prompt_is_a_token_prefix_of_the_assistant_turn(template):
    tokenizer = load_cached_tokenizer(STOCK_TEMPLATE_REPO)
    off = render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=False)
    row = render_template(template, [*CONVERSATION[:2], {"role": "assistant", "content": "1"}])
    prompt_ids = tokenizer(off, add_special_tokens=False)["input_ids"]
    assert tokenizer(row, add_special_tokens=False)["input_ids"][: len(prompt_ids)] == prompt_ids


def test_text_item_lists_render_and_other_items_are_refused(template):
    text = render_template(template, [{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    assert text == "<|im_start|>user\nhi<|im_end|>\n"
    with pytest.raises(Exception, match="Unexpected item type"):
        render_template(template, [{"role": "user", "content": [{"type": "image", "image": "x"}]}])


@pytest.mark.parametrize("switch", [{}, {"enable_thinking": True}, {"enable_thinking": False}], ids=str)
def test_matches_the_hub_template_apart_from_the_effort_line(template, switch):
    stock = stock_template(STOCK_TEMPLATE_REPO)
    ours = render_template(
        template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort="high", **switch
    )
    theirs = render_template(
        stock, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True, preserve_thinking=True, **switch
    )
    assert ours.replace("\n\n" + LEVEL_LINES["high"], "") == theirs
    assert (
        render_template(template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True, **switch) == theirs
    )


# A tool loop whose turns carry no reasoning: the history a run with the reasoning step on and none carried sends.
TOOL_LOOP = [
    {"role": "user", "content": "Print 1."},
    {"role": "assistant", "content": "Testing.", "tool_calls": CONVERSATION[2]["tool_calls"]},
    {"role": "tool", "content": "1"},
]


def test_without_preserved_thinking_a_turn_carrying_no_reasoning_renders_no_block(template):
    """With no reasoning carried, a history of empty think blocks leads the model to end its turn inside its reasoning;
    under preserve_thinking: false such a turn renders none, while a turn's own reasoning still renders."""
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\nTesting." in render_template(template, TOOL_LOOP)
    dropped = render_template(template, TOOL_LOOP, add_generation_prompt=True, preserve_thinking=False)
    assert "<|im_start|>assistant\nTesting.\n\n<tool_call>" in dropped and "</think>" not in dropped
    assert dropped.endswith("<|im_start|>assistant\n<think>\n")
    carried = [TOOL_LOOP[0], {**TOOL_LOOP[1], "reasoning_content": "Try it."}, TOOL_LOOP[2]]
    assert "<think>\nTry it.\n</think>" in render_template(template, carried, preserve_thinking=False)
    off = render_template(
        template, TOOL_LOOP, add_generation_prompt=True, preserve_thinking=False, enable_thinking=False
    )
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\nTesting." in off, (
        "thinking off: the sampled closed block stays"
    )


def test_without_preserved_thinking_a_history_before_a_user_turn_matches_the_hub_default_form(template):
    """With thinking on, the hub's default form renders no block before the last user query either, so there the two
    agree; with thinking off the closed block a turn was sampled after stays (asserted above)."""
    stock = stock_template(STOCK_TEMPLATE_REPO)
    history = [*TOOL_LOOP, {"role": "user", "content": "Go on."}]
    ours = render_template(
        template, history, tools=RUN_CODE_TOOLS, add_generation_prompt=True, preserve_thinking=False
    )
    assert ours == render_template(stock, history, tools=RUN_CODE_TOOLS, add_generation_prompt=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
