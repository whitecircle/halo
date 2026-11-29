#!/usr/bin/env python
"""The notes harness's prompt is the conversation itself, and it renders on every roster family's chat template, or on
the one its RL recipes pin: every tool call and reply survives (the notes calls are the model's one copy of its notes),
no turn of the environment's own is added, and no empty reasoning block sits on a past turn where the template can
leave it out. Real tokenizers on purpose, since the shapes live in the shipped jinja."""

import functools
import json
import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from halo.data.chat_render import resolve_template_conversation
from halo.environments.episodes.messages import Message
from halo.environments.sandbox.local import LocalSubprocessSandbox
from halo.environments.tasks.coding.code_contests import CodeContestsEnvironment
from tests.common.models import (
    BAILING_MOE_RING_MINI,
    GEMMA4_31B_QAT,
    GLM4_FLASH,
    GPT_OSS_20B_OPENAI,
    LFM2_24B_A2B,
    MISTRAL3_119B_MOE,
    QWEN3_0_6B,
    QWEN3_5_2B,
    QWEN3_6_MOE_35B,
    ZAYA_8B,
)
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import try_cached_tokenizer

ROSTER = (
    QWEN3_0_6B,
    QWEN3_5_2B,
    QWEN3_6_MOE_35B,
    ZAYA_8B,
    GPT_OSS_20B_OPENAI,
    GLM4_FLASH,
    GEMMA4_31B_QAT,
    MISTRAL3_119B_MOE,
    BAILING_MOE_RING_MINI,
    LFM2_24B_A2B,
)
# The template a family's RL recipes pin and the variables the notes recipes send; the rest render their stock one.
PINNED = {
    QWEN3_6_MOE_35B: (
        "qwen3/qwen3.6-reasoning-effort.jinja",
        {"reasoning_effort": "medium", "preserve_thinking": False},
    ),
    GEMMA4_31B_QAT: ("gemma4/gemma4-reasoning-effort.jinja", {"reasoning_effort": "medium"}),
    GPT_OSS_20B_OPENAI: ("gpt-oss/gpt-oss-harmony.jinja", {"reasoning_effort": "medium"}),
}
# Harmony ends a turn at its first call (<|call|>), so a gpt-oss turn holds one call and writes its notes in a turn of
# their own; the other families take several calls in one turn.
ONE_CALL_PER_TURN = {GPT_OSS_20B_OPENAI}
# The stock Qwen3.5 template renders the hub's tool-loop form, an empty block on every turn after the last user query;
# a run with the reasoning step on and none carried needs a template that leaves it out.
EMPTY_BLOCK_IN_THE_TOOL_LOOP = {QWEN3_5_2B}
EMPTY_REASONING_BLOCKS = (
    "<think>\n\n</think>",
    "<think></think>",
    "<|channel|>analysis<|message|><|end|>",
    "[THINK][/THINK]",
)
IDEA = "sort by deadline"
SAVED = "Notes saved; sections: idea."
RAN = "4114"


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


@functools.cache
def _env() -> CodeContestsEnvironment:
    return CodeContestsEnvironment(language=["python", "cpp"], sandbox=LocalSubprocessSandbox(), notes=True)


def _conversation(model) -> list[dict]:
    """The prompt for the turn after one notes write and one run, as the environment hands it to the engine."""
    env = _env()
    notes = _call("c1", "notes", {"text": f"## idea\n{IDEA}"})
    run = _call("c2", "run_code", {"code": "print(41 * 100 + 14)", "language": "python", "stdin": "1"})
    saved = {"role": "tool", "content": SAVED, "tool_call_id": "c1"}
    ran = {"role": "tool", "content": RAN, "tool_call_id": "c2"}
    if model in ONE_CALL_PER_TURN:
        turns = [
            {"role": "assistant", "content": "Recording the idea.", "tool_calls": [notes]},
            saved,
            {"role": "assistant", "content": "Testing it.", "tool_calls": [run]},
            ran,
        ]
    else:
        turns = [{"role": "assistant", "content": "Testing the idea.", "tool_calls": [notes, run]}, saved, ran]
    history = [Message.system(env.system_prompt), Message.user("PROBLEM"), *map(Message.from_dict, turns)]
    return [m.to_dict() for m in env.observation_view(history)]


def _prompt(model) -> str | None:
    """The rendered prompt; ``None`` when the tokenizer is not cached."""
    tok = try_cached_tokenizer(model, trust_remote_code=True)
    if tok is None:
        return None
    path, variables = PINNED.get(model, (None, {}))
    template = (REPO_ROOT / "jinja-templates" / path).read_text() if path else None
    return tok.apply_chat_template(
        resolve_template_conversation(tok, _conversation(model), with_tools=True),
        tools=_env().get_tools_schema(),
        chat_template=template,
        tokenize=False,
        add_generation_prompt=True,
        **variables,
    )


@pytest.mark.parametrize("model", ROSTER)
def test_the_notes_prompt_is_the_conversation_with_every_call_kept(model):
    conversation = _conversation(model)
    assert [m["role"] for m in conversation[:2]] == ["system", "user"]
    assert all(m["role"] in ("assistant", "tool") for m in conversation[2:]), "the environment added a turn"
    prompt = _prompt(model)
    if prompt is None:
        pytest.skip(f"{model} tokenizer unavailable")
    history = prompt[prompt.index("PROBLEM") :]
    for shown in ("notes", IDEA, "run_code", "print(41 * 100 + 14)", SAVED, RAN):
        assert shown in history, f"{model} drops {shown!r} from the history"
    assert history.index(IDEA) < history.index(SAVED) < history.index(RAN), f"{model} reorders the turn"


@pytest.mark.parametrize("model", ROSTER)
def test_no_empty_reasoning_block_sits_on_a_past_turn(model):
    """With no reasoning carried, an empty block on past turns leads a reasoning model to end its turn inside its
    reasoning."""
    prompt = _prompt(model)
    if prompt is None:
        pytest.skip(f"{model} tokenizer unavailable")
    history = prompt[prompt.index("PROBLEM") : prompt.rindex(RAN)]
    found = [block for block in EMPTY_REASONING_BLOCKS if block in history]
    if model in EMPTY_BLOCK_IN_THE_TOOL_LOOP:
        assert found, f"{model}'s stock template no longer renders the hub's tool-loop form: drop it from the set"
    else:
        assert not found, f"{model} renders an empty reasoning block on a past turn: {found}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
