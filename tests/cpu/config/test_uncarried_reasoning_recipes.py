#!/usr/bin/env python
"""A recipe on the Qwen3.6 effort template that samples reasoning and carries none sets ``preserve_thinking: false``,
so no past turn renders an empty think block: with no reasoning carried, a history of them leads the model to end its
turn inside its reasoning. On the shipped recipes that is the thinking notes recipe and the SGLang recipes."""

import pytest
import yaml

from halo.configs.grpo_environmental import AsyncRolloutConfig
from tests.common.effort_templates import QWEN3_6_EFFORT_TEMPLATE
from tests.common.repo import REPO_ROOT

_DEFAULTS = AsyncRolloutConfig()


def _config(path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _samples_uncarried_reasoning_on_the_qwen3_6_file(config: dict) -> bool:
    return (
        "chat_template" in config
        and REPO_ROOT / config["chat_template"] == QWEN3_6_EFFORT_TEMPLATE
        and config.get("rollout_thinking", _DEFAULTS.rollout_thinking)
        and not (config.get("environment_kwargs") or {}).get("carry_reasoning")
    )


_UNCARRIED = sorted(
    path
    for path in (REPO_ROOT / "examples" / "grpo" / "environmental").rglob("*.yaml")
    if _samples_uncarried_reasoning_on_the_qwen3_6_file(_config(path))
)


def test_every_such_recipe_renders_no_empty_block_on_a_past_turn(subtests):
    assert _UNCARRIED, "no recipe samples reasoning it never carries on the Qwen3.6 effort template"
    for path in _UNCARRIED:
        with subtests.test(path.relative_to(REPO_ROOT).as_posix()):
            kwargs = _config(path).get("rollout_chat_template_kwargs") or {}
            assert kwargs.get("preserve_thinking") is False, (
                "this recipe samples reasoning and carries none on the Qwen3.6 effort template, so without "
                "rollout_chat_template_kwargs: {preserve_thinking: false} every past turn renders an empty think block"
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
