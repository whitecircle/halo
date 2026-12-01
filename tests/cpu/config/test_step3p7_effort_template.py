#!/usr/bin/env python
"""``jinja-templates/step3p7/step3.7-reasoning-effort.jinja`` is the Step-3.7 Flash hub template token-for-token, its
native ``Reasoning: <level>`` line included, except under ``preserve_thinking: false``, where a turn carrying no
reasoning renders no think block, and at a null level, which renders no line. The model has no mode without
reasoning, so ``rollout_thinking: false`` refuses it."""

import functools

import pytest

from halo.environments.rollout_config import (
    VALID_REASONING_EFFORTS,
    verify_template_closes_thinking,
    verify_template_states_effort,
)
from tests.common.effort_templates import RUN_CODE_TOOLS, render_template, stock_template
from tests.common.models import PINNED_REVISIONS, STEP3P7_FLASH
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "step3p7" / "step3.7-reasoning-effort.jinja"
REVISION = PINNED_REVISIONS[STEP3P7_FLASH]
LEVELS = ("low", "medium", "high")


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

# A tool loop whose turns carry no reasoning: the history a run with the reasoning step on and none carried sends.
TOOL_LOOP = [
    {"role": "user", "content": "Print 1."},
    {"role": "assistant", "content": "Testing.", "tool_calls": CONVERSATION[2]["tool_calls"]},
    {"role": "tool", "content": "1"},
]


_render = functools.partial(render_template, bos_token="<bos>")


@pytest.fixture(scope="module")
def template() -> str:
    return TEMPLATE_PATH.read_text()


@pytest.fixture(scope="module")
def stock() -> str:
    return stock_template(STEP3P7_FLASH, REVISION)


@pytest.mark.parametrize("level", LEVELS)
def test_each_level_opens_the_system_block_in_the_models_own_words(template, level):
    text = _render(template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort=level)
    assert text.startswith(
        f"<bos><|im_start|>system\nReasoning: {level}\n\nYou are an expert competitive programmer.\n\n# Tools\n\n"
    )
    assert text.count("Reasoning: ") == 1
    assert text.endswith("<|im_start|>assistant\n<think>\n")


def test_no_level_renders_no_line_and_an_effort_alone_opens_a_system_block(template):
    """A null level renders as no level, where the hub's line concatenates it and raises."""
    unstated = _render(template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True)
    assert "Reasoning: " not in unstated
    assert (
        _render(template, CONVERSATION, tools=RUN_CODE_TOOLS, add_generation_prompt=True, reasoning_effort=None)
        == unstated
    )
    alone = _render(template, CONVERSATION[1:2], add_generation_prompt=True, reasoning_effort="medium")
    assert alone.startswith("<bos><|im_start|>system\nReasoning: medium\n\n<|im_end|>\n<|im_start|>user\nPrint 1.")


@pytest.mark.parametrize("preserve", [{}, {"preserve_thinking": True}], ids=["preserve-unset", "preserve-true"])
@pytest.mark.parametrize("level", [*LEVELS, None])
def test_matches_the_hub_template(template, stock, preserve, level):
    effort = {} if level is None else {"reasoning_effort": level}
    for conversation in (CONVERSATION, TOOL_LOOP, [*TOOL_LOOP, {"role": "user", "content": "Go on."}]):
        kwargs = {"tools": RUN_CODE_TOOLS, "add_generation_prompt": True, **effort}
        assert _render(template, conversation, **preserve, **kwargs) == _render(stock, conversation, **kwargs)


def test_the_hub_renders_an_empty_block_on_a_turn_carrying_no_reasoning(stock):
    """The stock form this template's switch exists for."""
    assert "<|im_start|>assistant\n<think>\n\n</think>\nTesting.<tool_call>" in _render(stock, TOOL_LOOP)


def test_without_preserved_thinking_a_turn_carrying_no_reasoning_renders_no_block(template):
    dropped = _render(template, TOOL_LOOP, add_generation_prompt=True, preserve_thinking=False)
    assert "<|im_start|>assistant\nTesting.<tool_call>\n<function=run_code>" in dropped
    assert "</think>" not in dropped
    assert dropped.endswith("<|im_start|>assistant\n<think>\n")
    carried = [TOOL_LOOP[0], {**TOOL_LOOP[1], "reasoning_content": "Try it."}, TOOL_LOOP[2]]
    assert "<|im_start|>assistant\n<think>\nTry it.\n</think>\nTesting." in _render(
        template, carried, preserve_thinking=False
    )


def test_without_preserved_thinking_a_history_before_a_user_turn_matches_the_hub(template, stock):
    """Before the last user query the hub renders no block either, so there the two agree."""
    history = [*TOOL_LOOP, {"role": "user", "content": "Go on."}]
    ours = _render(template, history, tools=RUN_CODE_TOOLS, add_generation_prompt=True, preserve_thinking=False)
    assert ours == _render(stock, history, tools=RUN_CODE_TOOLS, add_generation_prompt=True)


def test_the_run_takes_every_level_and_refuses_thinking_off(template):
    """The generation prompt always opens a think block: Step-3.7 has no mode without reasoning."""
    tokenizer = load_cached_tokenizer(STEP3P7_FLASH, revision=REVISION)
    tokenizer.chat_template = template
    verify_template_states_effort(tokenizer, {}, VALID_REASONING_EFFORTS)
    verify_template_states_effort(tokenizer, {}, (None,))
    with pytest.raises(ValueError, match="renders the same generation prompt either way"):
        verify_template_closes_thinking(tokenizer, {"reasoning_effort": "medium"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
