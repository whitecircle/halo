#!/usr/bin/env python
"""The notes harness's prompt renders on every roster family's chat template, or on the one its RL recipes pin: every
tool call and reply survives, the notes follow the last tool reply as the final user turn, and no empty reasoning block
precedes them when no turn's reasoning is carried. Real tokenizers on purpose, since the shapes live in the shipped
jinja."""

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
    return CodeContestsEnvironment(language=["python", "cpp"], sandbox=LocalSubprocessSandbox(), notes={})


def _prompt(model) -> str | None:
    """The next turn's prompt after one notes write and one run, as the engine renders it; ``None`` when uncached."""
    tok = try_cached_tokenizer(model, trust_remote_code=True)
    if tok is None:
        return None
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
    conversation = [m.to_dict() for m in env.observation_view(history)]
    path, variables = PINNED.get(model, (None, {}))
    template = (REPO_ROOT / "jinja-templates" / path).read_text() if path else None
    return tok.apply_chat_template(
        resolve_template_conversation(tok, conversation, with_tools=True),
        tools=env.get_tools_schema(),
        chat_template=template,
        tokenize=False,
        add_generation_prompt=True,
        **variables,
    )


@pytest.mark.parametrize("model", ROSTER)
def test_the_notes_prompt_keeps_every_call_and_ends_on_the_notes(model):
    prompt = _prompt(model)
    if prompt is None:
        pytest.skip(f"{model} tokenizer unavailable")
    history = prompt[prompt.index("PROBLEM") :]
    for shown in ("notes", "run_code", "print(41 * 100 + 14)", SAVED, RAN):
        assert shown in history, f"{model} drops {shown!r} from the history"
    assert history.count("<notes>") == 1, f"{model} renders the notes block {history.count('<notes>')} times"
    assert history.index(SAVED) < history.index(RAN) < history.index("<notes>"), (
        f"{model} does not put the notes after the last tool reply"
    )
    assert IDEA in history[history.index("<notes>") :], f"{model} renders the notes block without the notes"
    assert "run_code" not in history[history.index("</notes>") :], f"{model} renders history after the notes"


@pytest.mark.parametrize("model", ROSTER)
def test_no_empty_reasoning_block_precedes_the_notes(model):
    """With no reasoning carried, an empty block on the past turns before the last user turn leads a reasoning model to
    end its turn inside its reasoning."""
    prompt = _prompt(model)
    if prompt is None:
        pytest.skip(f"{model} tokenizer unavailable")
    before_notes = prompt[: prompt.index("<notes>")]
    found = [block for block in EMPTY_REASONING_BLOCKS if block in before_notes]
    assert not found, f"{model} renders an empty reasoning block before the notes: {found}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
