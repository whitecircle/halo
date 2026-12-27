#!/usr/bin/env python
"""Every effort template renders a tool loop as its hub template does from the first user turn on, but where a hub
breaks the turn its generation prompt continues (``HUB_DEPARTURES``): two calls in one turn, consecutive replies, a
nudge mid-loop, and arguments of every JSON kind, a program's newlines, quotes and backslashes included, which the
server's tool parser reads back. Under thinking off, ``preserve_thinking: false`` changes nothing, since the closed
block is what each turn was sampled after. Real tokenizers, through the trainer's argument resolution."""

import json
import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from halo.data.chat_render import resolve_template_conversation
from tests.common.effort_templates import LEVEL_LINES, render_template
from tests.common.models import (
    BAILING_MOE_LING_MINI,
    GEMMA4_26B_A4B,
    GLM4_FLASH,
    GLM5_3_FLASH,
    LAGUNA_S_2_1,
    LFM2_24B_A2B,
    PINNED_REVISIONS,
    QWEN3_5_9B,
    QWEN3_6_MOE_35B,
    QWEN3_8_27B,
    QWEN3_8B,
    QWEN3_30B_A3B,
    STEP3P7_FLASH,
)
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

THINKING = {"enable_thinking": True}
# Each effort template, a model whose hub template it was cut from, and the variables that put ours and the hub's in one
# documented form (the Qwen3.6 file defaults to the hub's preserve_thinking=true form; Gemma 4 and the Qwen3.5-2B hub
# default to thinking off; Step-3.7's and Qwen3.8's hubs read the level in their own words).
TEMPLATES = {
    "qwen3/qwen3-reasoning-effort.jinja": (QWEN3_8B, {}, {}),
    "qwen3/qwen3-instruct-2507-reasoning-effort.jinja": (QWEN3_30B_A3B, {}, {}),
    "qwen3/qwen3.5-reasoning-effort.jinja": (QWEN3_5_9B, THINKING, THINKING),
    "qwen3/qwen3.6-reasoning-effort.jinja": (QWEN3_6_MOE_35B, {}, {"preserve_thinking": True}),
    "qwen3/qwen3.8-reasoning-effort.jinja": (QWEN3_8_27B, {"reasoning_effort": "low"}, {"reasoning_effort": "low"}),
    "glm/glm4.7-reasoning-effort.jinja": (GLM4_FLASH, {}, {}),
    "glm/glm5.3-reasoning-effort.jinja": (GLM5_3_FLASH, {}, {}),
    "gemma4/gemma4-reasoning-effort.jinja": (GEMMA4_26B_A4B, THINKING, THINKING),
    "laguna/laguna-reasoning-effort.jinja": (LAGUNA_S_2_1, {}, {}),
    "step3p7/step3.7-reasoning-effort.jinja": (
        STEP3P7_FLASH,
        {"reasoning_effort": "medium"},
        {"reasoning_effort": "medium"},
    ),
    "lfm2/lfm2-reasoning-effort.jinja": (LFM2_24B_A2B, {}, {}),
    "ling/ling-reasoning-effort.jinja": (BAILING_MOE_LING_MINI, {}, {}),
}
# The files that read preserve_thinking beside a thinking switch with no hub variable of that name: under thinking off
# it changes nothing there, since the closed block is what each turn was sampled after.
PRESERVING_WITH_SWITCH = ("qwen3/qwen3.5-reasoning-effort.jinja", "qwen3/qwen3.6-reasoning-effort.jinja")
# Qwen3.8's hub reads preserve_thinking itself, and the file renders it as the hub does under thinking off.
QWEN3_8_FILE = "qwen3/qwen3.8-reasoning-effort.jinja"
# Where a file departs from its hub on this loop, as (hub text, file text): Gemma 4's hub closes the model turn that its
# own generation prompt then continues, after the replies to a call with text beside it.
HUB_DEPARTURES = {"gemma4/gemma4-reasoning-effort.jinja": ("Next.<turn|>\n<|channel>", "Next.<|channel>")}
PROBLEM = "PROBLEM-TEXT"
PROGRAM = 'import sys\nprint("a\\tb", end="")\nsys.stdout.write("\\\\n")\n'
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_code",
            "description": "Run a program.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "language": {"type": "string"},
                    "timeout": {"type": "integer"},
                    "verbose": {"type": "boolean"},
                    "stdin": {"type": ["string", "null"]},
                    "options": {"type": "object"},
                },
                "required": ["code", "language"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notes",
            "description": "Your notes.",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        },
    },
]


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


RUN = {
    "code": PROGRAM,
    "language": "python",
    "timeout": 3,
    "verbose": True,
    "stdin": None,
    "options": {"flags": ["-O2"]},
}
CONVERSATION = [
    {"role": "system", "content": "SYSTEM-TEXT"},
    {"role": "user", "content": PROBLEM},
    {
        "role": "assistant",
        "content": "Testing the idea.",
        "tool_calls": [_call("c1", "notes", {"text": "## idea\nsort by deadline"}), _call("c2", "run_code", RUN)],
    },
    {"role": "tool", "content": "Notes saved; sections: idea.", "tool_call_id": "c1"},
    {"role": "tool", "content": "a\tb\n4\n", "tool_call_id": "c2"},
    {"role": "user", "content": "Go on."},
    {
        "role": "assistant",
        "content": "Next.",
        "tool_calls": [_call("c3", "run_code", {"code": "print(1)", "language": "cpp"})],
    },
    {"role": "tool", "content": "1", "tool_call_id": "c3"},
]


def _tokenizer(repo: str):
    """The tokenizer at the revision the repo pins, else the one ``from_pretrained`` loads; its chat template is the
    hub's."""
    revision = {"revision": PINNED_REVISIONS[repo]} if repo in PINNED_REVISIONS else {}
    return load_cached_tokenizer(repo, trust_remote_code=True, **revision)


def _render(tokenizer, template: str, conversation: list[dict], **variables) -> str:
    return tokenizer.apply_chat_template(
        resolve_template_conversation(tokenizer, conversation, with_tools=True),
        tools=TOOLS,
        chat_template=template,
        tokenize=False,
        add_generation_prompt=True,
        **variables,
    )


@pytest.mark.parametrize("path", sorted(TEMPLATES))
def test_a_tool_loop_renders_as_the_hub_renders_it(path):
    repo, ours, hubs = TEMPLATES[path]
    tokenizer = _tokenizer(repo)
    template = (REPO_ROOT / "jinja-templates" / path).read_text()
    mine = _render(tokenizer, template, CONVERSATION, **ours)
    hub = _render(tokenizer, tokenizer.chat_template, CONVERSATION, **hubs)
    if path in HUB_DEPARTURES:
        hub_text, file_text = HUB_DEPARTURES[path]
        assert hub.endswith(hub_text + "thought\n")
        hub = hub.replace(hub_text, file_text)
    assert mine[mine.index(PROBLEM) :] == hub[hub.index(PROBLEM) :]


@pytest.mark.parametrize("history", [CONVERSATION, CONVERSATION[:5]], ids=["nudged", "tool-loop"])
@pytest.mark.parametrize("path", PRESERVING_WITH_SWITCH)
def test_under_thinking_off_preserve_thinking_false_changes_nothing(path, history):
    repo, ours, _ = TEMPLATES[path]
    tokenizer = _tokenizer(repo)
    template = (REPO_ROOT / "jinja-templates" / path).read_text()
    variables = {**ours, "enable_thinking": False}
    preserved = _render(tokenizer, template, history, **variables)
    assert _render(tokenizer, template, history, **variables, preserve_thinking=False) == preserved
    assert "</think>" in preserved[preserved.index(PROBLEM) : preserved.rindex("<|im_start|>assistant")]


@pytest.mark.parametrize("history", [CONVERSATION, CONVERSATION[:5]], ids=["nudged", "tool-loop"])
def test_under_thinking_off_qwen3_8_renders_preserve_thinking_false_as_its_hub(history):
    repo, ours, hubs = TEMPLATES[QWEN3_8_FILE]
    tokenizer = _tokenizer(repo)
    template = (REPO_ROOT / "jinja-templates" / QWEN3_8_FILE).read_text()
    off = {"enable_thinking": False, "preserve_thinking": False}
    mine = _render(tokenizer, template, history, **ours, **off)
    hub = _render(tokenizer, tokenizer.chat_template, history, **hubs, **off)
    assert mine[mine.index(PROBLEM) :] == hub[hub.index(PROBLEM) :]


# Qwen3.8 and Step-3.7 state the level in their hub's own words.
@pytest.mark.parametrize("path", sorted(TEMPLATES.keys() - {QWEN3_8_FILE, "step3p7/step3.7-reasoning-effort.jinja"}))
def test_the_level_is_stated_without_a_token_count_whatever_the_caller_passes(path):
    """A stale budget variable a caller still passes changes nothing in the render."""
    template = (REPO_ROOT / "jinja-templates" / path).read_text()
    for level, line in LEVEL_LINES.items():
        variables = {"bos_token": "", "add_generation_prompt": True, "reasoning_effort": level}
        text = render_template(template, CONVERSATION[:2], **variables)
        assert "tokens" not in text
        # Nothing follows the line, a bare number included, before the text or token after it.
        assert text.partition(line)[2][:1] in ("<", "\n"), text
        assert (
            render_template(
                template, CONVERSATION[:2], **variables, reasoning_budget=16384, reasoning_budget_soft=True
            )
            == text
        )


@pytest.mark.parametrize(
    "path",
    [
        "glm/glm4.7-reasoning-effort.jinja",
        "qwen3/qwen3.5-reasoning-effort.jinja",
        "qwen3/qwen3.6-reasoning-effort.jinja",
    ],
)
def test_the_closed_prompt_is_a_token_prefix_of_the_assistant_turn(path):
    tokenizer = _tokenizer(TEMPLATES[path][0])
    template = (REPO_ROOT / "jinja-templates" / path).read_text()
    off = render_template(template, CONVERSATION[:2], add_generation_prompt=True, enable_thinking=False)
    row = render_template(template, [*CONVERSATION[:2], {"role": "assistant", "content": "1"}])
    prompt_ids = tokenizer(off, add_special_tokens=False)["input_ids"]
    assert tokenizer(row, add_special_tokens=False)["input_ids"][: len(prompt_ids)] == prompt_ids


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
