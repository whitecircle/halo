#!/usr/bin/env python
"""A run setting ``preserve_thinking`` needs a chat template it changes: one rendering a tool loop alike with and
without it, as the stock Qwen3.6 template does at ``false``, is refused at startup, one changing a turn before the last
user message passes, and every shipped recipe setting it passes with the template it pins.

Run: python tests/cpu/grpo/test_rollout_preserve_thinking_template.py  (or pytest)
"""

import pytest
import yaml

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.environments.rollout_config import verify_template_reads_preserve_thinking
from tests.common.effort_templates import QWEN3_6_EFFORT_TEMPLATE, stock_template
from tests.common.models import GEMMA4_26B_A4B, QWEN3_6_MOE_35B
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import TemplateTokenizer

FALSE = {"preserve_thinking": False, "reasoning_effort": "medium"}


def test_the_stock_qwen3_6_template_at_false_changes_nothing_and_is_refused():
    """The hub reads only ``preserve_thinking: true``; ``false`` is its default form, empty blocks included."""
    with pytest.raises(ValueError, match="renders alike with and without, so it changes nothing"):
        verify_template_reads_preserve_thinking(TemplateTokenizer(stock_template(QWEN3_6_MOE_35B)), FALSE)


@pytest.mark.parametrize("thinking", [{}, {"enable_thinking": False}], ids=["thinking-on", "thinking-off"])
@pytest.mark.parametrize("repo", [QWEN3_6_MOE_35B, GEMMA4_26B_A4B])
def test_a_stock_template_keeping_reasoning_before_a_user_turn_at_true_passes(repo, thinking):
    """Both hubs render a past turn's reasoning before the last user message only at ``preserve_thinking: true``
    (Qwen3.6 its empty block too), so a probe holding no such turn, or none carrying reasoning, would refuse a setting
    that changes the render."""
    tokenizer = TemplateTokenizer(stock_template(repo))
    verify_template_reads_preserve_thinking(
        tokenizer, {"preserve_thinking": True, "reasoning_effort": "medium", **thinking}
    )


def test_the_effort_template_reads_it_with_thinking_on_only():
    tokenizer = TemplateTokenizer(QWEN3_6_EFFORT_TEMPLATE.read_text())
    verify_template_reads_preserve_thinking(tokenizer, FALSE)
    with pytest.raises(ValueError, match="changes nothing"):
        verify_template_reads_preserve_thinking(tokenizer, {**FALSE, "enable_thinking": False})


_PRESERVING_EXAMPLES = sorted(
    path
    for path in (REPO_ROOT / "examples" / "grpo" / "environmental").rglob("*.yaml")
    if isinstance(config := yaml.safe_load(path.read_text()), dict)
    and "preserve_thinking" in (config.get("rollout_chat_template_kwargs") or {})
)


def test_some_example_sets_preserve_thinking():
    """Guards the sweep below: an empty one would pass asserting nothing."""
    assert _PRESERVING_EXAMPLES


@pytest.mark.parametrize("path", _PRESERVING_EXAMPLES, ids=lambda p: p.name)
def test_every_example_setting_it_pins_a_template_it_changes(path):
    config = yaml.safe_load(path.read_text())
    run = AsyncRolloutConfig(
        rollout_thinking=config.get("rollout_thinking", True),
        rollout_chat_template_kwargs=config["rollout_chat_template_kwargs"],
    )
    tokenizer = TemplateTokenizer((REPO_ROOT / config["chat_template"]).read_text())
    verify_template_reads_preserve_thinking(tokenizer, {**run.rollout_chat_template_kwargs, "reasoning_effort": "low"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
