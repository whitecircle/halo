#!/usr/bin/env python
"""An environment that draws among several reasoning effort levels needs a chat template that states the level: one
rendering the same generation prompt at every level, or refusing a level an episode can draw, is refused at startup,
and every shipped recipe that draws levels passes with the template it pins.

Run: python tests/cpu/grpo/test_rollout_effort_template.py  (or pytest)
"""

import ast

import pytest
import yaml

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.environments.episodes.reasoning_effort import drawable_levels
from halo.environments.registry import build_environment
from halo.environments.rollout_config import VALID_REASONING_EFFORTS, verify_template_states_effort
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import TemplateTokenizer

LEVEL_BLIND = "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
STATING = (
    "{% if reasoning_effort is defined %}Reasoning effort: {{ reasoning_effort }}.{% endif %}"
    "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
)
REFUSING_NULL = (
    "{% if reasoning_effort is defined and reasoning_effort is none %}{{ raise_exception('null') }}{% endif %}"
)
REFUSING_HIGH = "{% if reasoning_effort == 'high' %}{{ raise_exception('high is not a level') }}{% endif %}" + STATING


def test_a_template_blind_to_the_level_is_refused_when_levels_are_drawn():
    with pytest.raises(ValueError, match="renders the same generation prompt at two of them"):
        verify_template_states_effort(TemplateTokenizer(LEVEL_BLIND), {}, VALID_REASONING_EFFORTS)


def test_a_template_telling_two_drawn_levels_apart_from_the_third_only_is_refused():
    tokenizer = TemplateTokenizer("{% if reasoning_effort == 'high' %}High.{% endif %}" + LEVEL_BLIND)
    with pytest.raises(ValueError, match="renders the same generation prompt at two of them"):
        verify_template_states_effort(tokenizer, {}, VALID_REASONING_EFFORTS)


def test_one_level_needs_no_statement_and_a_stating_template_passes():
    verify_template_states_effort(TemplateTokenizer(LEVEL_BLIND), {}, ("medium",))
    verify_template_states_effort(TemplateTokenizer(LEVEL_BLIND), {}, (None,))
    # No level is sent as no variable: a template that raises on a null level still runs a level-less env.
    verify_template_states_effort(TemplateTokenizer(REFUSING_NULL), {}, (None,))
    verify_template_states_effort(TemplateTokenizer(STATING), {"reasoning_effort": "low"}, VALID_REASONING_EFFORTS)


@pytest.mark.parametrize("levels", [VALID_REASONING_EFFORTS, ("high",)], ids=["drawn", "fixed"])
def test_a_template_refusing_a_level_an_episode_can_draw_is_refused_naming_it(levels):
    with pytest.raises(ValueError, match="refuses reasoning_effort='high'"):
        verify_template_states_effort(TemplateTokenizer(REFUSING_HIGH), {}, levels)
    verify_template_states_effort(TemplateTokenizer(REFUSING_HIGH), {}, ("low",))


_DRAWING_EXAMPLES = sorted(
    path
    for path in (REPO_ROOT / "examples" / "grpo" / "environmental").rglob("*.yaml")
    if isinstance(config := yaml.safe_load(path.read_text()), dict)
    and (config.get("environment_kwargs") or {}).get("reasoning_effort")
    and len(drawable_levels(build_environment(config["environment_type"], config["environment_kwargs"]))) > 1
)


def test_some_example_draws_levels():
    """Guards the sweep below: an empty one would pass asserting nothing."""
    assert _DRAWING_EXAMPLES


@pytest.mark.parametrize("path", _DRAWING_EXAMPLES, ids=lambda p: p.name)
def test_every_example_drawing_levels_pins_a_template_that_states_them(path):
    config = yaml.safe_load(path.read_text())
    assert config.get("chat_template"), "a recipe drawing levels must pin a template that states them"
    tokenizer = TemplateTokenizer((REPO_ROOT / config["chat_template"]).read_text())
    # The run's template variables as the config writes them: rollout_thinking: false adds enable_thinking: false.
    run = AsyncRolloutConfig(
        rollout_thinking=config.get("rollout_thinking", True),
        rollout_chat_template_kwargs=config.get("rollout_chat_template_kwargs") or {},
    )
    verify_template_states_effort(tokenizer, run.rollout_chat_template_kwargs, VALID_REASONING_EFFORTS)


def test_the_script_checks_the_level_before_it_probes_the_servers():
    """Dropped, a template blind to the level on both sides passes the server probe, which compares the renders."""
    first_line = {}
    for node in ast.walk(ast.parse((REPO_ROOT / "scripts/training/grpo/environmental.py").read_text())):
        if isinstance(node, ast.Call):
            first_line.setdefault(ast.unparse(node.func), node.lineno)
    assert first_line["verify_template_states_effort"] < first_line["verify_served_template"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
