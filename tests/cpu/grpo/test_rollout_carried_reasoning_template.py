#!/usr/bin/env python
"""``carry_reasoning: true`` needs a chat template that renders the reasoning of a tool-calling turn: one dropping it
is refused at startup, every effort template renders it, and every shipped recipe carrying reasoning passes with the
template it pins.

Run: python tests/cpu/grpo/test_rollout_carried_reasoning_template.py  (or pytest)
"""

import ast

import pytest
import yaml

from halo.environments.rollout_config import verify_template_carries_reasoning
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import TemplateTokenizer

TEMPLATES = REPO_ROOT / "jinja-templates"
# A tool-calling turn whose reasoning the template leaves out, as the shipped harmony file does.
DROPPING = (
    "{% for m in messages %}{% if m.role == 'assistant' %}<a>{{ m.content }}{% for c in m.tool_calls %}"
    "{{ c.function.name }}{% endfor %}{% else %}{{ m.content }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<a>{% endif %}"
)
# The families that never reason, whose files have nothing to carry.
NON_REASONING = ("qwen3-instruct-2507", "lfm2", "ling")


def test_a_template_dropping_a_tool_turns_reasoning_is_refused():
    with pytest.raises(ValueError, match="drops the reasoning of a tool-calling turn"):
        verify_template_carries_reasoning(TemplateTokenizer(DROPPING), {})


def test_the_harmony_file_drops_it_and_is_refused():
    template = (TEMPLATES / "gpt-oss" / "gpt-oss-harmony.jinja").read_text()
    with pytest.raises(ValueError, match="drops the reasoning of a tool-calling turn"):
        verify_template_carries_reasoning(TemplateTokenizer(template), {"reasoning_effort": "medium"})


@pytest.mark.parametrize(
    "path",
    sorted(
        path
        for path in TEMPLATES.glob("*/*-reasoning-effort.jinja")
        if not path.name.startswith(tuple(f"{family}-" for family in NON_REASONING))
    ),
    ids=lambda path: path.name,
)
def test_every_reasoning_effort_template_renders_it(path):
    verify_template_carries_reasoning(TemplateTokenizer(path.read_text()), {"reasoning_effort": "medium"})


_CARRYING_EXAMPLES = sorted(
    path
    for path in (REPO_ROOT / "examples" / "grpo" / "environmental").rglob("*.yaml")
    if isinstance(config := yaml.safe_load(path.read_text()), dict)
    and (config.get("environment_kwargs") or {}).get("carry_reasoning")
)


def test_some_example_carries_reasoning():
    """Guards the sweep below: an empty one would pass asserting nothing."""
    assert _CARRYING_EXAMPLES


@pytest.mark.parametrize("path", _CARRYING_EXAMPLES, ids=lambda p: p.name)
def test_every_example_carrying_reasoning_pins_a_template_that_renders_it(path):
    config = yaml.safe_load(path.read_text())
    tokenizer = TemplateTokenizer((REPO_ROOT / config["chat_template"]).read_text())
    verify_template_carries_reasoning(tokenizer, config.get("rollout_chat_template_kwargs") or {})


def test_the_script_checks_the_carry_before_it_probes_the_servers():
    first_line = {}
    for node in ast.walk(ast.parse((REPO_ROOT / "scripts/training/grpo/environmental.py").read_text())):
        if isinstance(node, ast.Call):
            first_line.setdefault(ast.unparse(node.func), node.lineno)
    assert first_line["verify_template_carries_reasoning"] < first_line["verify_served_template"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
