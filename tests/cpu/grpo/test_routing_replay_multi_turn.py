#!/usr/bin/env python
"""``routing_replay='rollout'`` (R3) over multi-turn episodes: each assistant turn's row replays the routing the engine
returned for that turn's own request. Every expert id the scripted engine returns encodes its turn, position, decoder
layer and slot, so a row holding another turn's mask, a shifted position or another layer reads back the wrong code."""

import asyncio
import dataclasses
import json
import types
from typing import NamedTuple

import numpy as np
import pytest
import torch

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.rollouts.engine_wire import turn_from_chat_completion
from halo.environments.rollouts.episode_loop import RolloutResult, play_episode
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from halo.trainers.grpo.environmental.routing_replay import RoutingReplayInjector
from halo.trainers.grpo.environmental.step_batch import ROUTING_ROWS_KEY
from halo.trainers.grpo.rounds.row_order import permute_rows
from tests.common.env_grpo_batch import batch_host, build, engine_view_env
from tests.common.routing import BareEPLayer, npy_routing_payload
from tests.common.world_metrics import flushed_metrics

# The engine's rows are per decoder layer; the EP layers are two of the four.
ENGINE_LAYERS, EP_LAYER_INDICES, TOP_K = 4, (1, 3), 2
# Room for every position and turn the scripts below cover, so each code names one (turn, position, layer, slot).
POSITIONS, TURNS = 64, 8
EXPERTS = TURNS * POSITIONS * ENGINE_LAYERS * TOP_K
# The pick a router makes where nothing is replayed; no code takes it.
NATURAL = -7
# A gradient step's rows, so the round pads to a multiple of it with inert rows.
ROWS_PER_STEP = 4


class _Turn(NamedTuple):
    """One scripted request: ``prompt`` tokens the engine prefilled, ``completion`` it sampled, ``routed`` rows of routed
    experts it returned (``None``: the reply carried none), and whether the reply carried the prompt ids."""

    kind: str
    prompt: int
    completion: int
    routed: int | None
    prompt_ids: bool = True


# A turn the engine cut ('length'), a call, an empty turn, a call whose last sampled token the engine left unrouted, and
# the answer; the environment nudges after the cut and after the empty turn.
_EPISODE_A = (
    _Turn("cut", 5, 4, 9),
    _Turn("call", 11, 3, 14),
    _Turn("empty", 16, 0, 16),
    _Turn("call", 19, 6, 24),
    _Turn("answer", 28, 2, 30),
)
# A call, a call whose reply carried no routing, and an answer whose reply carried no prompt ids: the trainer renders
# that prompt itself, so it never holds the engine's 40 tokens.
_EPISODE_B = (
    _Turn("call", 4, 7, 11),
    _Turn("call", 13, 2, None),
    _Turn("answer", 40, 3, 43, prompt_ids=False),
)
_SCRIPTED = (*_EPISODE_A, *_EPISODE_B)
# The turn each row of the round trains, by script index: the empty turn sampled nothing, so it has no row, and one
# inert row pads the seven to the step.
_ROUND_ROWS = (0, 1, 3, 4, 5, 6, 7, None)
_FINISH = {"cut": "length", "call": "tool_calls", "empty": "stop", "answer": "stop"}
_TEXT = {"cut": "a fragment", "call": "", "empty": "", "answer": "4"}


def _code(turn: int, position: int, layer: int, slot: int) -> int:
    return ((turn * POSITIONS + position) * ENGINE_LAYERS + layer) * TOP_K + slot


def _engine_routing(turn: int, tokens: int) -> np.ndarray:
    """The ``[tokens, ENGINE_LAYERS, TOP_K]`` routed experts the engine returns for ``turn``'s request."""
    return np.array(
        [[[_code(turn, t, layer, s) for s in range(TOP_K)] for layer in range(ENGINE_LAYERS)] for t in range(tokens)],
        dtype=np.int32,
    )


def _replayed(turn: int, positions: range) -> torch.Tensor:
    """The EP layers' share of ``turn``'s routing at ``positions``: ``[len(positions), EP layers, TOP_K]`` int16."""
    return torch.tensor(
        [[[_code(turn, t, layer, s) for s in range(TOP_K)] for layer in EP_LAYER_INDICES] for t in positions],
        dtype=torch.int16,
    )


def _sampled_ids(turn: int, count: int) -> list[int]:
    return [1000 * (turn + 1) + t for t in range(count)]


def _reply(turn_id: int, turn: _Turn) -> dict:
    """vLLM's chat-completions body for the request, the routing on its choice."""
    message = {"content": _TEXT[turn.kind]}
    if turn.kind == "call":
        arguments = json.dumps({"text": f"turn {turn_id}"})
        message["tool_calls"] = [
            {"id": f"c{turn_id}", "type": "function", "function": {"name": "echo", "arguments": arguments}}
        ]
    sampled = [{"token": f"token_id:{i}", "logprob": -0.5} for i in _sampled_ids(turn_id, turn.completion)]
    choice = {"message": message, "finish_reason": _FINISH[turn.kind], "logprobs": {"content": sampled}}
    if turn.routed is not None:
        choice["routed_experts"] = npy_routing_payload(_engine_routing(turn_id, turn.routed))
    body = {"choices": [choice], "usage": {"prompt_tokens": turn.prompt, "completion_tokens": turn.completion}}
    if turn.prompt_ids:
        body["prompt_token_ids"] = [500 + t for t in range(turn.prompt)]
    return body


def _played(turns: tuple[_Turn, ...], first_turn: int, reward: float) -> RolloutResult:
    """``turns`` played through the episode loop on a native tool-use environment, each request answered by its reply
    in the scripted engine's wire form."""
    replies = [_reply(first_turn + i, turn) for i, turn in enumerate(turns)]
    rollout = AsyncRolloutConfig(train_on_sampled_tokens=True, routing_replay="rollout").get_rollout_config()

    async def request(_observation, config, _effort):
        return turn_from_chat_completion(replies.pop(0), config)

    tools = NativeToolRegistry().register(
        NativeTool(
            name="echo", description="d", parameters=[ToolParameter("text", "string", "t")], handler=lambda text: text
        )
    )
    env = NativeToolUseEnvironment(tool_registry=tools, max_turns=len(turns) + 1)
    effort = EpisodeEffort(level=None, thinking_cap=None, max_tokens=1000)
    played = asyncio.run(
        play_episode(env, "q", {"answer": "4"}, effort, request, rollout, log_prefix="", keep_lost=lambda _exc: False)
    )
    assert not replies, f"the episode ended with {len(replies)} scripted turn(s) unplayed"
    return RolloutResult(prompt="q", trajectory=played.trajectory, total_reward=reward)


def _step_episodes() -> list[RolloutResult]:
    """One GRPO group: the episode with the cut turn earns less, so its negative-only row trains."""
    return [_played(_EPISODE_A, 0, reward=0.0), _played(_EPISODE_B, len(_EPISODE_A), reward=1.0)]


def _render(msgs, _add_generation_prompt, _template_kwargs, *_args, **_kwargs) -> list[int]:
    """The trainer's render of a prompt the engine sent no ids for: one token per message and the generation prompt."""
    return [7] * (len(msgs) + 1)


def _host(**rollout_fields):
    """The trainer's real per-turn tokenizer, batch build and loss-forward arming, its EP layers bare at the engine's
    decoder layers 1 and 3, under ``rollout_fields`` of the run's rollout config; returns the host and those layers."""
    host = batch_host([], torch.zeros(1, 1), training=True)
    del host._tokenize_step_rows
    host.async_config = dataclasses.replace(
        host.async_config, train_on_sampled_tokens=True, routing_replay="rollout", **rollout_fields
    )
    host.args.steps_per_generation = host.args.gradient_accumulation_steps = ROWS_PER_STEP
    layers = [BareEPLayer(top_k=TOP_K, num_experts=EXPERTS) for _ in EP_LAYER_INDICES]
    host._routing_injector = RoutingReplayInjector(
        layers, engine_layers=ENGINE_LAYERS, layer_indices=list(EP_LAYER_INDICES)
    )
    host._rollout_routing_replay, host._replay_row_spans = True, False
    host._rollout_env, host._rollout_backend = engine_view_env(), "vllm"
    host._tokenizer = types.SimpleNamespace(name_or_path="scripted", model_max_length=4096)
    host._render_messages_to_ids = _render
    host._warned_once, host._rows_over_cap = set(), 0
    return host, layers


def test_each_turn_row_holds_the_routing_its_own_request_returned():
    host, _ = _host()
    per_episode = host._tokenize_step_rows(_step_episodes())
    row_turns = [turn for turn in _ROUND_ROWS if turn is not None]
    rows = [row for episode_rows in per_episode for row in episode_rows]
    assert [len(episode_rows) for episode_rows in per_episode] == [4, 3]
    assert [row.completion_ids.tolist() for row in rows] == [
        _sampled_ids(turn, _SCRIPTED[turn].completion) for turn in row_turns
    ]
    assert [row.negative_only for row in rows] == [True, False, False, False, False, False, False]
    for row, turn_id in zip(rows, row_turns, strict=True):
        turn = _SCRIPTED[turn_id]
        if turn.routed is None:
            assert row.turn_routing is None, f"turn {turn_id} holds a routing its reply never carried"
            continue
        mask, engine_prompt = row.turn_routing
        assert engine_prompt == turn.prompt, f"turn {turn_id} is anchored on {engine_prompt} prompt tokens"
        assert torch.equal(mask, _replayed(turn_id, range(turn.routed))), f"turn {turn_id}'s row holds another mask"
    assert host._batch_errors.reason is None, host._batch_errors.reason


def _expected_round(prompt_width: int, completion_width: int) -> torch.Tensor:
    """``[rows, prompt_width + completion_width, EP layers, TOP_K]``: each row's request routing over its prompt,
    left-padded to the round's prompt width, and its completion; a prompt the trainer rendered itself keeps natural
    routing (-1), as does every position the engine left unrouted."""
    out = torch.full(
        (len(_ROUND_ROWS), prompt_width + completion_width, len(EP_LAYER_INDICES), TOP_K), -1, dtype=torch.int16
    )
    for row, turn_id in enumerate(_ROUND_ROWS):
        turn = _SCRIPTED[turn_id] if turn_id is not None else None
        if turn is None or turn.routed is None:
            continue
        covered = min(turn.routed - turn.prompt, turn.completion)
        if turn.prompt_ids:
            out[row, prompt_width - turn.prompt : prompt_width + covered] = _replayed(
                turn_id, range(turn.prompt + covered)
            )
        else:
            out[row, prompt_width : prompt_width + covered] = _replayed(
                turn_id, range(turn.prompt, turn.prompt + covered)
            )
    return out


def test_the_round_lays_each_turn_routing_over_its_own_row():
    host, _ = _host()
    batch = build(host, _step_episodes())
    assert batch[ROUTING_ROWS_KEY].tolist() == list(range(len(_ROUND_ROWS)))
    masks = host._rollout_routing.pad_rows(batch[ROUTING_ROWS_KEY].tolist(), torch.device("cpu"))
    expected = _expected_round(batch["prompt_ids"].size(1), batch["completion_ids"].size(1))
    wrong = [row for row in range(len(_ROUND_ROWS)) if not torch.equal(masks[row], expected[row])]
    assert not wrong, f"rows {wrong} (turns {[_ROUND_ROWS[row] for row in wrong]}) lay another routing"
    metrics = flushed_metrics(host)
    # Six routed rows: five whose routing spans the request, one short of its last token, one of them anchored on
    # the engine's prompt count rather than the trainer's render.
    assert metrics["routing/rollout_full_frac"] == [pytest.approx(5 / 6)]
    assert metrics["routing/rollout_engine_omits_last_frac"] == [pytest.approx(1 / 6)]
    assert metrics["routing/rollout_prompt_len_mismatch_frac"] == [pytest.approx(1 / 6)]
    assert metrics["routing/rollout_unresolved_frac"] == [0.0]


# TRL's shuffle of the round, which carries the routing row ids with the rows.
_SHUFFLE = torch.tensor([6, 2, 7, 0, 5, 3, 1, 4])


def test_a_shuffled_round_replays_each_turn_routing_in_its_rows_gradient_forward():
    host, layers = _host()
    batch = build(host, _step_episodes())
    real_rows = [row for row, turn in enumerate(_ROUND_ROWS) if turn is not None]
    assert batch["completion_mask"][real_rows].any(dim=1).all(), "every turn's completion should train this step"
    expected = _expected_round(batch["prompt_ids"].size(1), batch["completion_ids"].size(1))
    rows = len(_ROUND_ROWS)
    shuffled = permute_rows(batch, _SHUFFLE)
    for start in range(0, rows, ROWS_PER_STEP):
        step = slice(start, start + ROWS_PER_STEP)
        micro = {
            key: value[step] if isinstance(value, torch.Tensor) and value.ndim and len(value) == rows else value
            for key, value in shuffled.items()
        }
        host._arm_loss_forward_replay(micro)
        attended = torch.cat([micro["prompt_mask"], micro["completion_mask"]], dim=1).bool()
        want = expected[_SHUFFLE[step]].long()
        want = torch.where(attended[:, :, None, None] & (want >= 0), want, NATURAL)
        for index, layer in enumerate(layers):
            natural = torch.full((attended.numel(), TOP_K), NATURAL, dtype=torch.long)
            picked = layer._apply_routing_replay(natural).view(*attended.shape, TOP_K)
            wrong = [
                _SHUFFLE[step][r].item() for r in range(len(picked)) if not torch.equal(picked[r], want[r, :, index])
            ]
            assert not wrong, f"EP layer {index} replays another routing on round rows {wrong}"
        host._routing_injector.disarm()


# A turn of reasoning cut at the run's 16-token cap, which the next request's template dropped, so the earlier row is
# the longer one: 21 tokens against a 20-token row cap.
_MAX_TOKENS, _ROW_CAP = 16, 20
_EPISODE_C = (_Turn("cut", 5, _MAX_TOKENS, 21), _Turn("call", 8, 3, 11), _Turn("answer", 14, 2, 16))


def test_an_earlier_turn_over_the_row_cap_leaves_the_later_turns_their_own_routing():
    """Rows are never truncated: a row over ``max_train_row_tokens`` leaves the batch whole."""
    host, _ = _host(rollout_max_tokens=_MAX_TOKENS, max_train_row_tokens=_ROW_CAP)
    [rows] = host._tokenize_step_rows([_played(_EPISODE_C, 0, reward=0.0)])
    assert [row.completion_ids.tolist() for row in rows] == [_sampled_ids(1, 3), _sampled_ids(2, 2)]
    for row, turn_id in zip(rows, (1, 2), strict=True):
        mask, engine_prompt = row.turn_routing
        assert engine_prompt == _EPISODE_C[turn_id].prompt
        assert torch.equal(mask, _replayed(turn_id, range(_EPISODE_C[turn_id].routed))), f"turn {turn_id}"
    assert flushed_metrics(host)["sampling/rows_over_cap_frac"] == [pytest.approx(1 / 3)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
