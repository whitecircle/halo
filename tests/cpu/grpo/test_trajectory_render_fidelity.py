#!/usr/bin/env python
"""The env-GRPO trajectory row is one serving-template render, and the loss mask marks exactly the spans the policy
generated. Real tokenizers on purpose: templates are not prefix-monotone, with ``google/gemma-3-4b-it`` the control."""

import json
import os
import types
from dataclasses import replace

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from halo.environments.episodes.episode_keys import EPISODE_INVALID_REASON_KEY
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.grpo.environmental.step_batch import BatchBuildFence
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer as Trainer
from halo.trainers.grpo.environmental.trajectory_tokenize import rollout_template_kwargs
from tests.common.env_grpo_batch import engine_view_env
from tests.common.models import GEMMA3_4B_IT, GEMMA4_26B_A4B, GPT_OSS_20B_OPENAI, QWEN3_0_6B
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import try_cached_tokenizer

# Distinctive, non-overlapping markers so a decode-based assertion names exactly one message.
TOOL_CALL = [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": '{"a":"ARGSAAA"}'}}]


def _tool_convo():
    """Every tool-using env's shape; strictly alternating templates (Gemma) reject it."""
    return [
        Message.user("Add 21 and 21 with the calculator. USERAAA"),
        Message.assistant("", thinking="THINKAAA", tool_calls=TOOL_CALL),
        Message.tool("TOOLAAA", tool_call_id="c1", name="calc"),
        Message.assistant("The answer is ANSWERAAA.", thinking="THINKBBB"),
    ]


def _chat_convo():
    """No tools, so every template renders it. The turn-1 terminator is the one harmony rewrites."""
    return [
        Message.user("Who are you? USERAAA"),
        Message.assistant("I am REPLYAAA.", thinking="THINKAAA"),
        Message.user("Now add 21 and 21. USERBBB"),
        Message.assistant("It is REPLYBBB.", thinking="THINKBBB"),
    ]


def _whitespace_convo():
    """Assistant content opening with newlines, so the template's trailing newline and the policy's first characters
    compete for one BPE token, where a span boundary is easiest to misplace."""
    return [
        Message.user("Print blank lines then a word. USERAAA"),
        Message.assistant("\n\nREPLYAAA", thinking="THINKAAA"),
        Message.user("Again please. USERBBB"),
        Message.assistant("\n\nREPLYBBB", thinking="THINKBBB"),
    ]


def _truncated_convo():
    """Ends on an env observation the policy never answers (the ``max_turns`` cap)."""
    return [
        Message.system("You are a calculator agent. SYSAAA"),
        Message.user("Add twice. USERAAA"),
        Message.assistant("", thinking="THINKAAA", tool_calls=TOOL_CALL),
        Message.tool("TOOLAAA", tool_call_id="c1", name="calc"),
        Message.assistant("", thinking="THINKBBB", tool_calls=TOOL_CALL),
        Message.tool("TOOLBBB", tool_call_id="c1", name="calc"),
    ]


CONVOS = {
    "tool": _tool_convo,
    "chat": _chat_convo,
    "whitespace": _whitespace_convo,
    "truncated": _truncated_convo,
}

# (first, last) token of every trained span, hand-checked against the full render; absent pairs are
# shapes the template rejects, kept honest by test_every_renderable_case_has_expected_boundaries.
EXPECTED_SPAN_BOUNDARIES = {
    (QWEN3_0_6B, "tool"): (("<think>", "\n"), ("<think>", "\n")),
    (QWEN3_0_6B, "chat"): (("I", "\n"), ("<think>", "\n")),
    (QWEN3_0_6B, "whitespace"): (("\n\n\n", "\n"), ("<think>", "\n")),
    (QWEN3_0_6B, "truncated"): (("<think>", "\n"), ("<think>", "\n")),
    # harmony: the mid-episode terminator is <|call|> / <|end|>, and <|return|> only ends the episode.
    (GPT_OSS_20B_OPENAI, "tool"): ((" to", "<|call|>"), ("<|channel|>", "<|return|>")),
    (GPT_OSS_20B_OPENAI, "chat"): (("<|channel|>", "<|end|>"), ("<|channel|>", "<|return|>")),
    (GPT_OSS_20B_OPENAI, "whitespace"): (("<|channel|>", "<|end|>"), ("<|channel|>", "<|return|>")),
    (GPT_OSS_20B_OPENAI, "truncated"): (("<|channel|>", "<|call|>"), ("<|channel|>", "<|call|>")),
    # Monotone control: its header absorbs the leading newlines, the opposite of Qwen3 on this convo.
    (GEMMA3_4B_IT, "chat"): (("I", "\n"), ("It", "\n")),
    (GEMMA3_4B_IT, "whitespace"): (("RE", "\n"), ("RE", "\n")),
}
CASES = sorted(EXPECTED_SPAN_BOUNDARIES)
MODELS = sorted({model for model, _ in CASES})

# Markers owned by env-injected messages: training on them is gradient on text the environment wrote.
INJECTED_MARKERS = ("USERAAA", "USERBBB", "TOOLAAA", "TOOLBBB", "SYSAAA")


def _stub(tok):
    """Real render and limit methods bound, so tokenization takes the real chat-template path."""
    stub = types.SimpleNamespace(
        processing_class=tok,
        _tokenizer=tok,
        _tools_schema=None,
        _batch_errors=BatchBuildFence(),
        async_config=types.SimpleNamespace(rollout_chat_template_kwargs={}, max_train_row_tokens=None),
        _rollout_env=engine_view_env(),
        _carry_reasoning=False,
        _rows_over_cap=0,
        _warned_once=set(),
        # Named in the fall-back warning, whose remedy differs per engine.
        _rollout_backend="vllm",
        _rollout_routing_replay=False,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        # gpt-oss ships model_max_length as the unset sentinel; _context_limit then reads the config.
        model=types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=131072)),
    )
    stub._masked_trajectory_tensors = types.MethodType(Trainer._masked_trajectory_tensors, stub)
    stub._invalidate_unrenderable_episode = types.MethodType(Trainer._invalidate_unrenderable_episode, stub)
    stub._render_messages_to_ids = types.MethodType(Trainer._render_messages_to_ids, stub)
    stub._context_limit = types.MethodType(Trainer._context_limit, stub)
    stub._tokenize_trajectory = types.MethodType(Trainer._tokenize_trajectory, stub)
    stub._tokenize_trajectory_turns = types.MethodType(Trainer._tokenize_trajectory_turns, stub)
    for name in ("_template_kwargs", "_admit_row", "_sampled_turn_row"):
        setattr(stub, name, types.MethodType(getattr(Trainer, name), stub))
    return stub


def _load(model):
    """Tokenizer stub, or ``None`` when the tokenizer is not in the local cache."""
    tokenizer = try_cached_tokenizer(model)
    return None if tokenizer is None else _stub(tokenizer)


def _case(model, convo_name):
    """Tokenizer stub + messages + authoritative render, skipping only when the tokenizer is absent."""
    stub = _load(model)
    if stub is None:
        pytest.skip(f"{model} tokenizer unavailable")
    messages = CONVOS[convo_name]()
    return stub, messages, _render(stub, messages)


def _render(stub, messages, add_generation_prompt=False):
    return stub._render_messages_to_ids(messages, add_generation_prompt, {}, include_thinking=True)


def _renders(stub, messages):
    """The render, or ``None`` when the template rejects the conversation shape."""
    try:
        return _render(stub, messages)
    except Exception:
        return None


def _row(stub, messages):
    _result, row = _row_with_result(stub, messages)
    return row


def _row_with_result(stub, messages):
    result = RolloutResult(prompt="task", trajectory=_trajectory(messages))
    prompt_ids, completion_ids, loss_mask = stub._tokenize_trajectory(result)
    return result, (prompt_ids.tolist(), completion_ids.tolist(), loss_mask.tolist())


def _assert_dropped_not_guessed(stub, result, row, caplog, *needles):
    """No guessed render is trained (one fully masked row), the episode leaves the group baseline, the cause is logged
    by name, and nothing is recorded as the batch error that fails every rank."""
    _prompt, completion, mask = row
    assert stub._batch_errors.reason is None, "a data-local template failure must not fail the run"
    assert result.trajectory.episode_invalid
    assert sum(mask) == 0, "an unlocatable trajectory must not contribute gradient"
    assert len(completion) == 1
    dropped = [r.message for r in caplog.records if "Dropping an episode" in r.message]
    assert dropped, "the drop was not logged"
    for needle in needles:
        assert needle in dropped[-1], f"{needle!r} missing from: {dropped[-1]}"


def _trajectory(messages):
    traj = Trajectory()
    for m in messages:
        traj.add_message(m)
    return traj


def _prefix_delta_row(stub, messages):
    """Row built by concatenating cumulative-prefix render deltas, which a non-monotone template invalidates."""
    first = next(i for i, m in enumerate(messages) if m.role == "assistant")
    prompt = stub._render_messages_to_ids(messages[:first], True, {})
    completion: list[int] = []
    previous = prompt
    for idx in range(first, len(messages)):
        next_is_assistant = idx + 1 < len(messages) and messages[idx + 1].role == "assistant"
        current = stub._render_messages_to_ids(messages[: idx + 1], next_is_assistant, {})
        completion.extend(current[len(previous) :])
        previous = current
    return prompt, completion


def _mask_spans(mask):
    """Contiguous ``[start, end)`` runs of ones."""
    spans = []
    start = None
    for i, value in enumerate([*mask, 0]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            spans.append((start, i))
            start = None
    return spans


def _content_bounds(stub, messages, index):
    """``[start, end)`` of message ``index``'s content in the render, or ``None`` if it has none. Independent of the
    code under test: render twice with that content replaced and take the common prefix and suffix."""
    if not messages[index].content:
        return None
    full = _render(stub, messages)
    perturbed = list(messages)
    perturbed[index] = replace(messages[index], content="ZQXPERTURBEDZQX content of a deliberately different length")
    other = _render(stub, perturbed)
    head = 0
    while head < min(len(full), len(other)) and full[head] == other[head]:
        head += 1
    tail = 0
    while tail < min(len(full), len(other)) - head and full[-1 - tail] == other[-1 - tail]:
        tail += 1
    return head, len(full) - tail


@pytest.mark.parametrize(("model", "convo_name"), CASES)
def test_trained_row_is_exactly_the_authoritative_render(model, convo_name):
    """The row-level half of the contract; where the mask falls is for the boundary and content oracles below."""
    stub, messages, full = _case(model, convo_name)
    prompt, completion, mask = _row(stub, messages)

    assert prompt + completion == full, "the trained row is not the serving-template render"
    assert len(mask) == len(completion)
    assert stub._batch_errors.reason is None, stub._batch_errors.reason


@pytest.mark.parametrize(("model", "convo_name"), CASES)
def test_trained_span_boundaries_match_the_expected_tokens(model, convo_name):
    """A span shifted by one token fails here; an assertion slicing the array the mask indexes cannot detect that."""
    stub, messages, _ = _case(model, convo_name)
    _, completion, mask = _row(stub, messages)
    spans = _mask_spans(mask)
    expected = EXPECTED_SPAN_BOUNDARIES[model, convo_name]

    assert len(spans) == len(expected), f"expected {len(expected)} trained spans, got {len(spans)}"
    for turn, ((start, end), (head, tail)) in enumerate(zip(spans, expected, strict=True)):
        assert stub._tokenizer.decode([completion[start]]) == head, f"turn {turn} starts on the wrong token"
        assert stub._tokenizer.decode([completion[end - 1]]) == tail, f"turn {turn} ends on the wrong token"


@pytest.mark.parametrize(("model", "convo_name"), CASES)
def test_each_span_covers_its_own_content_and_no_neighbour_content(model, convo_name):
    """Bounds come from :func:`_content_bounds`, with no dependence on the spans under test."""
    stub, messages, full = _case(model, convo_name)
    prompt, completion, mask = _row(stub, messages)
    offset = len(prompt)
    assistant_indices = [i for i, m in enumerate(messages) if m.role == "assistant"]
    spans = dict(zip(assistant_indices, _mask_spans(mask), strict=True))
    bounds = {idx: _content_bounds(stub, messages, idx) for idx in range(len(messages))}

    assert len(full) == offset + len(completion)
    for idx, (start, end) in spans.items():
        own = bounds[idx]
        if own is not None:
            assert start + offset <= own[0] and own[1] <= end + offset, (
                f"turn {idx}'s span [{start + offset}, {end + offset}) does not cover its content {own}"
            )
        for other, message in enumerate(messages):
            if other == idx or message.role == "assistant" or bounds[other] is None:
                continue
            other_start, other_end = bounds[other]
            assert end + offset <= other_start or other_end <= start + offset, (
                f"turn {idx}'s span overlaps message {other}'s content [{other_start}, {other_end})"
            )


@pytest.mark.parametrize(("model", "convo_name"), CASES)
def test_environment_injected_text_is_never_trained(model, convo_name):
    """Env/tool/user text stays visible to attention and carries no loss."""
    stub, messages, _ = _case(model, convo_name)
    _, completion, mask = _row(stub, messages)
    tok = stub._tokenizer

    trained = tok.decode([t for t, m in zip(completion, mask, strict=True) if m])
    row = tok.decode(completion)
    # Both loops below assert only inside a guard, and the ``truncated`` case, with no assistant content, fires
    # neither. Training nothing at all would otherwise pass.
    assert trained.strip(), "nothing in this trajectory is trained"
    for marker in INJECTED_MARKERS:
        if marker in row:
            assert marker not in trained, f"injected marker {marker} is trained"
    for message in messages:
        if message.role == "assistant" and message.content.strip():
            assert message.content.strip() in trained, f"assistant text not trained: {message.content!r}"


@pytest.mark.parametrize(("model", "convo_name"), CASES)
def test_final_turn_span_ends_where_the_render_ends(model, convo_name):
    """The render's last token is the episode's stop token; a trajectory ending on an observation must not train it."""
    stub, messages, full = _case(model, convo_name)
    prompt, _completion, mask = _row(stub, messages)
    last_end = _mask_spans(mask)[-1][1] + len(prompt)

    if messages[-1].role == "assistant":
        assert last_end == len(full), "the final turn's span stops before the end of the render"
    else:
        assert last_end < len(full), "a trailing observation must not be trained"


def test_mid_episode_turns_never_train_the_end_of_episode_terminator():
    """Rendering a turn alone yields the end-of-episode form (harmony's ``<|return|>``); training it mid-episode
    teaches the policy to stop after its first tool call."""
    rewritten = []
    loaded = False
    for model, convo_name in CASES:
        stub = _load(model)
        if stub is None:
            continue
        loaded = True
        messages = CONVOS[convo_name]()
        prompt, completion, mask = _row(stub, messages)
        full = _render(stub, messages)
        assistant_indices = [i for i, m in enumerate(messages) if m.role == "assistant"]
        for idx, (start, end) in list(zip(assistant_indices, _mask_spans(mask), strict=True))[:-1]:
            solo = _renders(stub, messages[: idx + 1])
            if solo is None or solo[-1] == full[len(prompt) + end - 1]:
                continue
            rewritten.append((model, convo_name, idx))
            assert solo[-1] not in completion[start:end], (
                f"{model}/{convo_name} turn {idx} trains {stub._tokenizer.decode([solo[-1]])!r}, the "
                f"terminator its template uses only at the end of an episode"
            )
    if not loaded:
        pytest.skip("no tokenizer in the matrix is cached")
    assert rewritten, "no fixture exercises a template that rewrites an earlier turn's terminator"


def test_every_renderable_case_has_expected_boundaries():
    """A case cannot quietly drop out of the boundary oracle."""
    missing = []
    loaded = False
    for model in MODELS:
        stub = _load(model)
        if stub is None:
            continue
        loaded = True
        for convo_name in CONVOS:
            renderable = _renders(stub, CONVOS[convo_name]()) is not None
            if renderable and (model, convo_name) not in EXPECTED_SPAN_BOUNDARIES:
                missing.append((model, convo_name))
    if not loaded:
        pytest.skip("no tokenizer in the matrix is cached")
    assert not missing, f"renderable cases without expected span boundaries: {missing}"


def test_fixtures_exercise_non_monotone_and_monotone_templates():
    """The assertions above bite only when a template rewrites earlier turns, so the matrix must hold both kinds."""
    non_monotone, monotone = [], []
    for model, convo_name in CASES:
        stub = _load(model)
        if stub is None:
            continue
        messages = CONVOS[convo_name]()
        full = _renders(stub, messages)
        if full is None:
            continue
        prompt, completion = _prefix_delta_row(stub, messages)
        (monotone if prompt + completion == full else non_monotone).append((model, convo_name))

    if not non_monotone and not monotone:
        pytest.skip("no tokenizer in the matrix is cached")
    assert len(non_monotone) >= 2, f"fixtures no longer exercise non-monotone templates: {monotone}"
    assert monotone, f"fixtures lost the monotone control: {non_monotone}"


def test_sampled_token_path_bypasses_re_rendering():
    stub, messages, _ = _case(QWEN3_0_6B, "tool")
    sampled = {1: [101, 102, 103], 3: [201, 202]}
    for idx, ids in sampled.items():
        messages[idx].token_ids = ids
        messages[idx].prompt_token_ids = [900 + idx, 901 + idx]

    rows = stub._tokenize_trajectory_turns(RolloutResult(prompt="task", trajectory=_trajectory(messages)))

    assert [row.completion_ids.tolist() for row in rows] == [sampled[1], sampled[3]]
    assert [row.prompt_ids.tolist() for row in rows] == [[901, 902], [903, 904]]
    assert stub._batch_errors.reason is None


def test_sampled_token_path_falls_back_to_the_identical_render_row():
    stub, messages, full = _case(GPT_OSS_20B_OPENAI, "tool")
    result = RolloutResult(prompt="task", trajectory=_trajectory(messages))

    rows = stub._tokenize_trajectory_turns(result)
    prompt, completion, mask = _row(stub, messages)

    assert len(rows) == 1, "no sampled ids → one re-tokenized row, not one row per turn"
    assert rows[0].prompt_ids.tolist() == prompt
    assert rows[0].completion_ids.tolist() == completion
    assert rows[0].loss_mask.tolist() == mask
    assert prompt + completion == full


def test_unlocatable_turn_span_is_reported_not_guessed(caplog):
    """The episode drops with a fully masked row, named in the warning, and the run goes on."""
    stub, messages, _ = _case(QWEN3_0_6B, "tool")
    real_render = stub._render_messages_to_ids

    def _unanchorable(msgs, add_generation_prompt, template_kwargs, include_thinking=True, **kwargs):
        ids = real_render(msgs, add_generation_prompt, template_kwargs, include_thinking, **kwargs)
        # Full render untouched; every probe render gets a token prepended, so nothing anchors.
        return ids if len(msgs) == len(messages) and not add_generation_prompt else [0, *ids]

    stub._render_messages_to_ids = _unanchorable
    with caplog.at_level("WARNING"):
        result, row = _row_with_result(stub, messages)

    _assert_dropped_not_guessed(stub, result, row, caplog, QWEN3_0_6B)


def test_consecutive_assistant_turns_are_reported_not_guessed(caplog):
    """Two assistant messages in a row leave the second turn's context unanchorable on a template that rewrites an
    assistant-final prefix. A header's token length is not turn-invariant, since BPE merges its last token with the
    turn's first content token differently per turn, so it is not carried over from another turn."""
    stub = _load(GPT_OSS_20B_OPENAI)
    if stub is None:
        pytest.skip("gpt-oss tokenizer unavailable")
    messages = [
        Message.user("Say it in two messages. USERAAA"),
        Message.assistant("First REPLYAAA.", thinking="THINKAAA"),
        Message.assistant("Second REPLYBBB.", thinking="THINKBBB"),
    ]

    with caplog.at_level("WARNING"):
        result, row = _row_with_result(stub, messages)

    _assert_dropped_not_guessed(stub, result, row, caplog, "unknowable")


def test_template_render_failure_is_reported_not_raised(caplog):
    """A raw exception on one rank leaves its peers in the batch collectives until the NCCL watchdog fires, and a batch
    error recorded for one malformed trajectory takes every rank down mid-run."""
    stub, messages, _ = _case(QWEN3_0_6B, "chat")

    def _explode(*_args, **_kwargs):
        raise TypeError("Can only get item pairs from a mapping")

    stub._render_messages_to_ids = _explode
    with caplog.at_level("WARNING"):
        result, row = _row_with_result(stub, messages)

    _assert_dropped_not_guessed(stub, result, row, caplog, "cannot render this trajectory")


def test_every_render_path_restates_the_level_the_episode_ran_under():
    """A render that drops the level states a prompt the policy never saw, so every later log-prob is scored against
    it; the level is all the template states."""
    stub, messages, _ = _case(QWEN3_0_6B, "chat")
    render, seen = stub._render_messages_to_ids, []

    def _recording(msgs, add_generation_prompt, template_kwargs, include_thinking=True, **kwargs):
        seen.append(dict(template_kwargs))
        return render(msgs, add_generation_prompt, template_kwargs, include_thinking, **kwargs)

    stub._render_messages_to_ids = _recording
    expected = rollout_template_kwargs({}, "high")
    assert expected == {"reasoning_effort": "high"}
    # The per-turn path re-renders a turn's prompt only where the engine returned sampled ids without it.
    for tokenize, sampled in ((stub._tokenize_trajectory, False), (stub._tokenize_trajectory_turns, True)):
        seen.clear()
        trajectory = _trajectory(
            [replace(m, token_ids=[1, 2, 3]) if sampled and m.role == "assistant" else m for m in messages]
        )
        trajectory.reasoning_effort = "high"
        tokenize(RolloutResult(prompt="task", trajectory=trajectory))
        assert seen and all(kwargs == expected for kwargs in seen), (tokenize.__name__, seen)


GEMMA4_TEMPLATES = sorted((REPO_ROOT / "jinja-templates" / "gemma4").glob("*.jinja"))
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def _weather_call(call_id, city):
    return [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": "get_weather", "arguments": json.dumps({"city": city})},
        }
    ]


@pytest.mark.parametrize("path", GEMMA4_TEMPLATES, ids=lambda path: path.name)
def test_a_gemma4_call_between_tool_replies_without_reasoning_trains_with_its_episode(path):
    """With thinking on, both Gemma 4 templates open a render's last call after a tool reply with the closed thought
    channel and render it as history where a later turn follows. The span locator's prefix ending on that call's reply
    has to render it as the whole trajectory does, or the answer after it is unanchored and the episode drops."""
    stub = _load(GEMMA4_26B_A4B)
    if stub is None:
        pytest.skip(f"{GEMMA4_26B_A4B} tokenizer unavailable")
    stub._tokenizer.chat_template = path.read_text()
    stub.async_config.rollout_chat_template_kwargs = {"enable_thinking": True}
    stub._tools_schema = [WEATHER_TOOL]
    messages = [
        Message.user("Weather in Paris, then in Rome? USERAAA"),
        Message.assistant("", tool_calls=_weather_call("c1", "Paris")),
        Message.tool("TOOLAAA", tool_call_id="c1", name="get_weather"),
        Message.assistant("", tool_calls=_weather_call("c2", "Rome")),
        Message.tool("TOOLBBB", tool_call_id="c2", name="get_weather"),
        Message.assistant("Sunny, then rainy. ANSWERAAA"),
    ]

    result, (prompt, completion, mask) = _row_with_result(stub, messages)

    assert not result.trajectory.episode_invalid, result.trajectory.info.get(EPISODE_INVALID_REASON_KEY)
    assert prompt + completion == stub._render_messages_to_ids(messages, False, {"enable_thinking": True})
    assert len(_mask_spans(mask)) == 3
    trained = stub._tokenizer.decode([token for token, kept in zip(completion, mask, strict=True) if kept])
    assert "ANSWERAAA" in trained
    for marker in ("USERAAA", "TOOLAAA", "TOOLBBB"):
        assert marker not in trained, f"injected marker {marker} is trained"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
