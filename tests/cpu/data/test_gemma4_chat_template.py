#!/usr/bin/env python
"""Every Gemma 4 chat template Halo ships renders a turn for training after the generation prompt the model answers
after: a conversation's render up to an assistant turn starts with the generation prompt of the conversation before
it, for a single turn, a system prompt, a multi-turn history, a tool round, a tool round in history, a call with text
beside it and an image row, with thinking off and no turn carrying reasoning, and with thinking on and every turn
carrying its reasoning. With thinking off, the one render of a whole row starts with every one of its turns' generation
prompts too, and under every switch a last turn without reasoning after a tool reply renders after its generation
prompt, also where its call's reply ends the row, and a preference prompt ending in such a turn renders it as history,
as Halo splits it and as TRL's KTO tokenizes it, the replies after it trained after the served prompt.
``gemma4-chat.jinja`` is the hub template it was cut from, byte for byte with thinking on but for that last turn, which
opens with the closed thought channel, and with thinking off the closed channel opens every model turn the hub leaves
without one; either way it keeps open the model turn the hub closes before a generation prompt that continues it, and
closes a Gemma-native turn holding its tool responses and an answer, as the hub does."""

import copy
import functools
import re

import pytest
from trl.data_utils import _tokenize as trl_tokenize
from trl.data_utils import common_prefix_length

from halo.data.chat_render import render_chat_template, render_generation_prompt, tokenize_rendered
from halo.data.pipeline.preferences import render_preference_row
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.data.vlm_render import render_vlm_text, render_vlm_training_text
from tests.common.effort_templates import render_template, stock_template
from tests.common.models import GEMMA4_26B_A4B
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_processor, load_cached_tokenizer, resolve_cached_eos_token_ids

TEMPLATES = sorted((REPO_ROOT / "jinja-templates" / "gemma4").glob("*.jinja"))
CHAT_TEMPLATE = REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-chat.jinja"
# The hub revision gemma4-chat.jinja was cut from.
HUB_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
CLOSED_CHANNEL = "<|channel>thought\n<channel|>"
MODEL_TURN = "<|turn>model\n"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
]
CALL = {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
SECOND_CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}}
REPLY = {"role": "tool", "tool_call_id": "call_0", "name": "get_weather", "content": "SUNNY"}
SECOND_REPLY = {**REPLY, "tool_call_id": "call_1", "content": "RAINY"}
THIRD_CALL = {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}
THIRD_REPLY = {**REPLY, "tool_call_id": "call_2", "content": "SNOWY"}
CALL_TEXT = "Let me look it up."
SHAPES = ("single", "system", "multi-turn", "tool-round", "tool-round-in-history", "text-beside-call", "image")
# Gemma's native form, a model turn holding its own tool responses and the answer to them, which only the chat template
# renders.
HUB_SHAPES = (*SHAPES, "native-tool-round")
SWITCHES = ("off", "on", "unset")


def _user(content) -> dict:
    return {"role": "user", "content": content}


def _reply(content: str, reasoning: bool, **fields) -> dict:
    message = {"role": "assistant", "content": content, **fields}
    if reasoning:
        message["reasoning_content"] = f"Thinking about {content or 'a call'}."
    return message


# Rows whose last turn follows a tool reply and carries no reasoning: it calls a tool, answers in text, or answers after
# a call with text beside it.
UNREASONED_AFTER_REPLY = {
    "call": [
        _user("Weather in Paris?"),
        _reply("", False, tool_calls=[CALL]),
        REPLY,
        _reply("", False, tool_calls=[SECOND_CALL]),
    ],
    "answer": [_user("Weather in Paris?"), _reply("", False, tool_calls=[CALL]), REPLY, _reply("It is sunny.", False)],
    "text-beside-call": [
        _user("Weather in Paris?"),
        _reply(CALL_TEXT, False, tool_calls=[CALL]),
        REPLY,
        _reply("It is sunny.", False),
    ],
}


def _conversation(shape: str, reasoning: bool) -> tuple[list[dict], dict]:
    """The row and the template variables it renders with; every assistant turn carries reasoning under
    ``reasoning``."""
    tool_round = [
        _user("Weather in Paris?"),
        _reply("", reasoning, tool_calls=[CALL]),
        REPLY,
        _reply("It is sunny.", reasoning),
    ]
    rows = {
        "single": ([_user("hi"), _reply("ok", reasoning)], {}),
        "system": ([{"role": "system", "content": "You are terse."}, _user("hi"), _reply("ok", reasoning)], {}),
        "multi-turn": ([_user("hi"), _reply("ok", reasoning), _user("and then?"), _reply("done", reasoning)], {}),
        "tool-round": (tool_round, {"tools": TOOLS}),
        "tool-round-in-history": ([*tool_round, _user("Thanks."), _reply("Welcome.", reasoning)], {"tools": TOOLS}),
        "text-beside-call": (
            [tool_round[0], _reply(CALL_TEXT, reasoning, tool_calls=[CALL]), REPLY, _reply("It is sunny.", reasoning)],
            {"tools": TOOLS},
        ),
        "image": (
            [_user([{"type": "image"}, {"type": "text", "text": "What is this?"}]), _reply("A cat.", reasoning)],
            {},
        ),
        "native-tool-round": (
            [
                tool_round[0],
                _reply(
                    "It is sunny.",
                    reasoning,
                    tool_calls=[CALL],
                    tool_responses=[{"name": "get_weather", "response": "SUNNY"}],
                ),
            ],
            {"tools": TOOLS},
        ),
    }
    return rows[shape]


def _thinks_by_default(template: str) -> bool:
    return "<|think|>" in render_template(template, [_user("q")], add_generation_prompt=True, bos_token="<bos>")


def _mode(template: str, switch: str) -> tuple[dict, bool]:
    """The switch's template variables, and whether the rows carry reasoning: a thinking row does, as the model writes
    it."""
    if switch == "unset":
        return {}, _thinks_by_default(template)
    return {"enable_thinking": switch == "on"}, switch == "on"


def _assistant_turns(messages: list[dict]) -> list[int]:
    return [k for k, message in enumerate(messages) if message["role"] == "assistant"]


@pytest.mark.parametrize("switch", SWITCHES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("path", TEMPLATES, ids=lambda path: path.name)
def test_each_turn_renders_after_its_generation_prompt(path, shape, switch):
    template = path.read_text()
    variables, reasoning = _mode(template, switch)
    messages, extra = _conversation(shape, reasoning)
    render = functools.partial(render_template, template, bos_token="<bos>", **extra, **variables)
    whole = render(messages)
    for k in _assistant_turns(messages):
        prompt = render(messages[:k], add_generation_prompt=True)
        assert render(messages[: k + 1]).startswith(prompt), (
            f"{path.name}: the render up to turn {k} does not start with its generation prompt {prompt[-60:]!r}"
        )
        if not reasoning:
            # With thinking on, the hub drops a past turn's reasoning, as Google's card says history must.
            assert whole.startswith(prompt), (
                f"{path.name}: the whole row's render trains turn {k} after a prefix other than {prompt[-60:]!r}"
            )


def test_the_suite_covers_every_shipped_template():
    """Guards the sweep: an empty glob would pass asserting nothing."""
    assert {path.name for path in TEMPLATES} >= {"gemma4-chat.jinja", "gemma4-reasoning-effort.jinja"}


def _close_every_model_turn(text: str) -> str:
    return re.sub(re.escape(MODEL_TURN) + r"(?!<\|channel>)", MODEL_TURN + CLOSED_CHANNEL, text)


@pytest.mark.parametrize("generation", [False, True], ids=["training", "generation"])
@pytest.mark.parametrize("switch", SWITCHES)
@pytest.mark.parametrize("shape", HUB_SHAPES)
def test_the_chat_template_is_the_hub_template_but_the_closed_channel(shape, switch, generation):
    hub = stock_template(GEMMA4_26B_A4B, revision=HUB_REVISION)
    ours = CHAT_TEMPLATE.read_text()
    variables, reasoning = _mode(hub, switch)
    messages, extra = _conversation(shape, reasoning)
    if generation:
        messages = messages[: _assistant_turns(messages)[-1]]
    kwargs = {"bos_token": "<bos>", "add_generation_prompt": generation, **extra, **variables}
    theirs = render_template(hub, messages, **kwargs)
    mine = render_template(ours, messages, **kwargs)
    expected = theirs if reasoning else _close_every_model_turn(theirs)
    if generation and shape == "text-beside-call":
        # The hub closes the model turn its generation prompt goes on to continue.
        closed = f"{CALL_TEXT}<turn|>\n"
        assert closed in expected
        expected = expected.replace(closed, CALL_TEXT)
    assert mine == expected
    assert reasoning or generation or mine != theirs, (
        "the row renders no model turn the hub leaves open: nothing tested"
    )


@pytest.mark.parametrize("switch", SWITCHES)
@pytest.mark.parametrize("row", sorted(UNREASONED_AFTER_REPLY))
@pytest.mark.parametrize("path", TEMPLATES, ids=lambda path: path.name)
def test_an_unreasoned_last_turn_after_a_tool_reply_renders_after_its_generation_prompt(path, row, switch):
    """With thinking on, the generation prompt after a tool reply opens the thought channel, so the trained row opens
    that turn with it, closed, where the turn carries no reasoning."""
    template = path.read_text()
    variables, _ = _mode(template, switch)
    messages = UNREASONED_AFTER_REPLY[row]
    render = functools.partial(render_template, template, bos_token="<bos>", tools=TOOLS, **variables)
    prompt = render(messages[:-1], add_generation_prompt=True)
    assert render(messages).startswith(prompt), (
        f"{path.name}: the row trains its last turn after a prefix other than {prompt[-60:]!r}"
    )


# Rows ending on the reply to their last call, which carries no reasoning and follows the reply to one earlier call or
# to two.
ENDING_ON_A_REPLY = {
    "two-calls": [*UNREASONED_AFTER_REPLY["call"], SECOND_REPLY],
    "three-calls": [
        *UNREASONED_AFTER_REPLY["call"],
        SECOND_REPLY,
        _reply("", False, tool_calls=[THIRD_CALL]),
        THIRD_REPLY,
    ],
}


@pytest.mark.parametrize("switch", SWITCHES)
@pytest.mark.parametrize("row", sorted(ENDING_ON_A_REPLY))
@pytest.mark.parametrize("path", TEMPLATES, ids=lambda path: path.name)
def test_a_row_ending_on_the_last_calls_reply_trains_that_call_after_its_generation_prompt(path, row, switch):
    """The reply follows the call, but no assistant turn does, so the call is still the row's last trained turn; an
    earlier call renders as the history its generation prompt holds."""
    template = path.read_text()
    variables, _ = _mode(template, switch)
    messages = ENDING_ON_A_REPLY[row]
    render = functools.partial(render_template, template, bos_token="<bos>", tools=TOOLS, **variables)
    prompt = render(messages[:-2], add_generation_prompt=True)
    assert render(messages).startswith(prompt), (
        f"{path.name}: the row trains its last call after a prefix other than {prompt[-60:]!r}"
    )


@pytest.mark.parametrize("row", sorted(UNREASONED_AFTER_REPLY))
def test_with_thinking_on_the_chat_template_adds_the_closed_channel_to_that_last_turn_alone(row):
    """The same turn followed by its reply and a generation prompt, or by a user turn, sits in history and renders as
    the hub's, so a served prompt holds no empty block."""
    hub = stock_template(GEMMA4_26B_A4B, revision=HUB_REVISION)
    ours = CHAT_TEMPLATE.read_text()
    kwargs = {"bos_token": "<bos>", "tools": TOOLS, "enable_thinking": True}
    messages = UNREASONED_AFTER_REPLY[row]
    trained = render_template(ours, messages, **kwargs)
    assert trained.count(CLOSED_CHANNEL) == 1
    assert trained.replace(CLOSED_CHANNEL, "") == render_template(hub, messages, **kwargs)
    # A prompt that completions follow renders that turn as the history it becomes.
    assert render_template(ours, messages, turns_follow=True, **kwargs) == render_template(hub, messages, **kwargs)
    history = [*messages, SECOND_REPLY if messages[-1].get("tool_calls") else _user("Ok.")]
    served = render_template(ours, history, add_generation_prompt=True, **kwargs)
    assert served == render_template(hub, history, add_generation_prompt=True, **kwargs)


def _gemma4_tokenizer(template_path=CHAT_TEMPLATE):
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B, revision=HUB_REVISION)
    tokenizer.chat_template = template_path.read_text()
    return tokenizer


@pytest.mark.parametrize(
    "shape", ["single", "system", "multi-turn", "tool-round", "tool-round-in-history", "text-beside-call"]
)
def test_a_text_training_row_starts_with_each_turns_generation_prompt_ids(shape):
    """Through the SFT row path on the real tokenizer, in ids as the trainer reads them: the one row of the whole
    conversation starts with every one of its turns' generation prompts."""
    tokenizer = _gemma4_tokenizer()
    eos_token_ids = resolve_cached_eos_token_ids(GEMMA4_26B_A4B, tokenizer)
    messages, extra = _conversation(shape, reasoning=False)
    row = {"messages": messages, "tools": extra.get("tools")}
    tools = {"tools_field": "tools"} if extra else {}
    ids = tokenize_training_row(row, tokenizer, eos_token_ids, conversation_field="messages", **tools)["input_ids"]
    prompts = [render_generation_prompt(tokenizer, messages[:k], **extra) for k in _assistant_turns(messages)]
    for prompt in prompts:
        prompt_ids = tokenize_rendered(tokenizer, prompt, for_generation=True)["input_ids"]
        assert ids[: len(prompt_ids)] == prompt_ids, prompt[-60:]
    assert prompts[0].endswith(MODEL_TURN + CLOSED_CHANNEL)


def test_a_preference_pairs_replies_open_with_the_closed_channel():
    """A pair's completions are the full render minus the prompt's, so each opens the turn the generation prompt
    opens."""
    tokenizer = _gemma4_tokenizer()
    pair = render_preference_row(
        {"prompt": [_user("hi")], "chosen": [_reply("ok", False)], "rejected": [_reply("no", False)]}, tokenizer
    )
    generation = render_generation_prompt(tokenizer, [_user("hi")])
    for side in ("chosen", "rejected"):
        assert (pair["prompt"] + pair[side]).startswith(generation), side


# A pair whose prompt ends in a call after a tool reply, carrying no reasoning, and whose replies open with its reply.
PROMPT_ENDING_IN_A_CALL = UNREASONED_AFTER_REPLY["call"]
PAIR_REPLIES = {
    "chosen": [SECOND_REPLY, _reply("Sunny in Paris, rainy in Rome.", False)],
    "rejected": [SECOND_REPLY, _reply("No idea.", False)],
}


def _split_pair(tokenizer, variables: dict, prompt: list[dict], replies: dict) -> tuple[str, list[str]]:
    """The pair's prompt and reply texts as the preference pipeline renders them, which passes no switch; a switch
    goes to the split it calls."""
    if not variables:
        row = render_preference_row(
            copy.deepcopy({"prompt": prompt, **replies, "tools": TOOLS}), tokenizer, tools_field="tools"
        )
        return row["prompt"], [row["chosen"], row["rejected"]]
    render = functools.partial(render_chat_template, tokenizer, tools=TOOLS, **variables)
    return render_prompt_completions(render, prompt, list(replies.items()))


@pytest.mark.parametrize("switch", SWITCHES)
@pytest.mark.parametrize("path", TEMPLATES, ids=lambda path: path.name)
def test_a_preference_prompt_ending_in_an_unreasoned_call_after_a_reply_renders_it_as_history(path, switch):
    """The call, which a training row ending on it opens with the closed channel under thinking on, renders in the
    split prompt as the history it is once the replies follow: the prompt is the start of the one a server sends after
    the call's reply, and each answer follows that one."""
    tokenizer = _gemma4_tokenizer(path)
    variables, _ = _mode(path.read_text(), switch)
    prompt_text, replies = _split_pair(tokenizer, variables, PROMPT_ENDING_IN_A_CALL, PAIR_REPLIES)
    served = render_generation_prompt(tokenizer, [*PROMPT_ENDING_IN_A_CALL, SECOND_REPLY], tools=TOOLS, **variables)
    assert served.startswith(prompt_text)
    for reply in replies:
        assert (prompt_text + reply).startswith(served)


@pytest.mark.parametrize("switch", SWITCHES)
@pytest.mark.parametrize("path", TEMPLATES, ids=lambda path: path.name)
def test_trls_kto_tokenization_keeps_a_prompt_ending_in_an_unreasoned_call_after_a_reply_whole(path, switch):
    """As TRL's KTO preparation tokenizes a row, with no ``turns_follow``: the prompt with its generation prompt, the
    whole row without, and the completion from where the two part. The call renders as history in both, so the prompt
    keeps it and no completion trains it."""
    tokenizer = _gemma4_tokenizer(path)
    variables, _ = _mode(path.read_text(), switch)
    prompt_ids = trl_tokenize(
        tokenizer, PROMPT_ENDING_IN_A_CALL, add_generation_prompt=True, tools=TOOLS, **variables
    )["input_ids"]
    for side, completion in PAIR_REPLIES.items():
        full_ids = trl_tokenize(tokenizer, PROMPT_ENDING_IN_A_CALL + completion, tools=TOOLS, **variables)["input_ids"]
        parted = common_prefix_length(prompt_ids, full_ids)
        assert parted == len(prompt_ids), f"{side}: the completion takes {tokenizer.decode(prompt_ids[parted:])!r}"


def test_an_image_row_renders_after_its_generation_prompt():
    processor = load_cached_processor(GEMMA4_26B_A4B, revision=HUB_REVISION)
    processor.chat_template = CHAT_TEMPLATE.read_text()
    tokenizer = processor.tokenizer
    messages, _ = _conversation("image", reasoning=False)
    eos_token_ids = resolve_cached_eos_token_ids(GEMMA4_26B_A4B, tokenizer)
    text = render_vlm_training_text(processor, tokenizer, messages, eos_token_ids)
    prompt = render_vlm_text(processor, messages[:-1], add_generation_prompt=True)
    assert "<|image|>" in prompt
    assert prompt.endswith(MODEL_TURN + CLOSED_CHANNEL)
    assert text.startswith(prompt)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
