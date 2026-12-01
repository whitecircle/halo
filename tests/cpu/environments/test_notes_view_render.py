#!/usr/bin/env python
"""The notes harness's prompt is the conversation itself, and it renders on the chat template every family env-GRPO
serves pins for RL: every tool call and reply survives (the notes calls are the model's one copy of its notes), no turn
of the environment's own is added, and no empty reasoning block sits on a past turn. Real tokenizers on purpose, since
the shapes live in the shipped jinja."""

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
    BAILING_MOE_LING_MINI,
    GEMMA4_31B_QAT,
    GLM4_FLASH,
    GLM5_3_FLASH,
    GPT_OSS_20B_OPENAI,
    LAGUNA_S_2_1,
    LFM2_24B_A2B,
    PINNED_REVISIONS,
    QWEN3_0_6B,
    QWEN3_5_2B,
    QWEN3_6_MOE_35B,
    QWEN3_8_27B,
    QWEN3_30B_A3B,
    STEP3P7_FLASH,
)
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import try_cached_tokenizer

MEDIUM = {"reasoning_effort": "medium"}
# Reasoning with none carried: the recipes' preserve_thinking: false, where the template reads it.
NO_CARRY = {**MEDIUM, "preserve_thinking": False}
# One model per family env-GRPO serves, with the effort template its RL runs pin and the variables a notes run sends.
PINNED = {
    QWEN3_0_6B: ("qwen3/qwen3-reasoning-effort.jinja", MEDIUM),
    QWEN3_30B_A3B: ("qwen3/qwen3-instruct-2507-reasoning-effort.jinja", MEDIUM),
    QWEN3_5_2B: ("qwen3/qwen3.5-reasoning-effort.jinja", NO_CARRY),
    QWEN3_6_MOE_35B: ("qwen3/qwen3.6-reasoning-effort.jinja", NO_CARRY),
    QWEN3_8_27B: ("qwen3/qwen3.8-reasoning-effort.jinja", NO_CARRY),
    GPT_OSS_20B_OPENAI: ("gpt-oss/gpt-oss-harmony.jinja", MEDIUM),
    GLM4_FLASH: ("glm/glm4.7-reasoning-effort.jinja", MEDIUM),
    GLM5_3_FLASH: ("glm/glm5.3-reasoning-effort.jinja", NO_CARRY),
    GEMMA4_31B_QAT: ("gemma4/gemma4-reasoning-effort.jinja", MEDIUM),
    BAILING_MOE_LING_MINI: ("ling/ling-reasoning-effort.jinja", MEDIUM),
    LFM2_24B_A2B: ("lfm2/lfm2-reasoning-effort.jinja", MEDIUM),
    LAGUNA_S_2_1: ("laguna/laguna-reasoning-effort.jinja", NO_CARRY),
    STEP3P7_FLASH: ("step3p7/step3.7-reasoning-effort.jinja", NO_CARRY),
}
ROSTER = tuple(PINNED)
# Harmony ends a turn at its first call (<|call|>), so a gpt-oss turn holds one call and writes its notes in a turn of
# their own; the other families take several calls in one turn.
ONE_CALL_PER_TURN = {GPT_OSS_20B_OPENAI}
EMPTY_REASONING_BLOCKS = (
    "<think>\n\n</think>",
    "<think></think>",
    "<|channel|>analysis<|message|><|end|>",
    "<|channel>thought\n<channel|>",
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
    revision = {"revision": PINNED_REVISIONS[model]} if model in PINNED_REVISIONS else {}
    tok = try_cached_tokenizer(model, trust_remote_code=True, **revision)
    if tok is None:
        return None
    path, variables = PINNED[model]
    template = (REPO_ROOT / "jinja-templates" / path).read_text()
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
    assert not found, f"{model} renders an empty reasoning block on a past turn: {found}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
