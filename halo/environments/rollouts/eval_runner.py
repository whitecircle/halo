"""Standalone evaluation: the training rollout's episode loop over ``{"prompt", "context", "group"}`` examples
against an OpenAI-compatible endpoint (vLLM or OpenRouter), the records it persists, and the report."""

import asyncio
import hashlib
import itertools
import json
import logging
import math
import os
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import replace
from functools import partial
from typing import Any

import httpx
from openai import NOT_GIVEN, APIStatusError, APITimeoutError, AsyncOpenAI

from halo.env import env_str
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import ANSWER_KEY, CONTEXT_KEY, EPISODE_INVALID_REASON_KEY, solve_verdict
from halo.environments.episodes.messages import Message, Trajectory, task_prompt
from halo.environments.episodes.reasoning_effort import (
    EpisodeEffort,
    bind_episode_effort,
    efforts_by_level,
    stable_reasoning_effort,
)
from halo.environments.episodes.turn_recovery import EMPTY_TURNS_KEY
from halo.environments.rollout_config import RANDOM_REASONING_EFFORT, VALID_REASONING_EFFORTS, RolloutConfig
from halo.environments.rollouts.engine_wire import (
    capture_request_fields,
    generation_control_fields,
    turn_from_chat_completion,
    with_cut_call_as_written,
)
from halo.environments.rollouts.episode_loop import (
    TurnGeneration,
    describe_exception,
    generate_turn,
    is_context_overflow,
    is_engine_fault,
    play_episode,
)
from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY
from halo.inference.openai_client import chat_completion
from halo.inference.response import FINISH_REASON_LENGTH
from halo.rewards.samples import CUT_TOOL_CALLS_KEY

logger = logging.getLogger(__name__)

# Recorded beside a persisted turn's render: reasoning cap, reasoning sampled, and calls a cut turn never ran.
_SERIALIZED_TURN_FIELDS = ("thinking_cap", "reasoning_tokens", CUT_TOOL_CALLS_KEY)
# Sample-record key of an episode the driver lost past every retry, which carries no verdict, and its private stamp.
GENERATION_ERROR_KEY = "generation_error"
_DRIVER_FAULT_KEY = "_driver_fault"
EVAL_STATS_KEY = "_eval_stats"


def _serialized_message(message: Message, include_reasoning: bool) -> dict[str, Any]:
    record = message.to_dict(include_thinking=include_reasoning)
    record.update({name: value for name in _SERIALIZED_TURN_FIELDS if (value := getattr(message, name)) is not None})
    return record


def serialize_trajectory(traj: Trajectory, include_reasoning: bool = False) -> dict[str, Any]:
    """Every message, each turn's reasoning only under ``include_reasoning``, and ``info`` without the row payload and
    the private ``_``-prefixed grading stamps."""
    info = {k: v for k, v in traj.info.items() if not k.startswith("_") and k != CONTEXT_KEY}
    info["eval_stats"] = traj.info.get(EVAL_STATS_KEY)
    return {
        "messages": [_serialized_message(m, include_reasoning) for m in traj.messages],
        "total_reward": traj.total_reward,
        "done": traj.done,
        "truncated": traj.truncated,
        # Per episode: a ``random`` setting draws per episode, so the meta line cannot say which level ran.
        "reasoning_effort": traj.reasoning_effort,
        "info": info,
    }


def trajectory_path(directory: str, *parts: str) -> str:
    """``<directory>/<part>__<part>__….jsonl``, each part slugified, so a model × dataset × language matrix lands as
    distinct, self-describing files."""
    name = "__".join(re.sub(r"[^A-Za-z0-9._-]+", "-", str(p)).strip("-") or "x" for p in parts if p)
    return os.path.join(directory, f"{name}.jsonl")


def write_trajectories_jsonl(path: str, meta: dict[str, Any], results: list[dict[str, Any]]) -> int:
    """A ``{"type": "meta"}`` line, then one ``{"type": "episode"}`` line per sample (``collect_trajectories=True``);
    returns the episode count."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    count = 0
    with open(path, "w") as fh:
        fh.write(json.dumps({"type": "meta", **meta}, default=str) + "\n")
        for index, r in enumerate(results):
            for i, s in enumerate(r.get("samples", [])):
                rec: dict[str, Any] = {
                    "type": "episode",
                    "index": index,
                    "id": r.get("id"),
                    "group": r.get("group"),
                    "sample_index": i,
                    "reward": s.get("reward"),
                    "success": s.get("success"),
                    GENERATION_ERROR_KEY: s.get(GENERATION_ERROR_KEY),
                    "stats": s.get("stats"),
                }
                traj = s.get("trajectory")
                if traj is not None:
                    rec.update(traj)
                fh.write(json.dumps(rec, default=str) + "\n")
                count += 1
    return count


def reject_answerless_examples(env: EnvironmentBase, examples: list[dict[str, Any]], source: str) -> None:
    """The trainer's ``requires_answer`` dataset gate for the eval, before any episode runs."""
    if env.requires_answer and any(ANSWER_KEY not in example["context"] for example in examples):
        raise ValueError(
            f"{type(env).__name__} grades each episode against an expected answer (requires_answer), but "
            f"{source} carries none."
        )


def _is_terminal_for_eval(exc: BaseException) -> bool:
    """Everything but an engine fault, the one failure the OpenAI client's own transport retries cannot tell from a
    client error."""
    return not (isinstance(exc, APIStatusError) and is_engine_fault(exc.status_code, exc.message))


async def _detokenize(client: AsyncOpenAI, rollout: RolloutConfig, ids: list[int]) -> str:
    """At the server root the client's ``/v1`` base sits under."""
    root = client.base_url.path.rstrip("/").removesuffix("/v1")
    reply = await client.post(
        str(client.base_url.copy_with(path=f"{root}/detokenize")),
        cast_to=httpx.Response,
        body={"model": rollout.model_name, "tokens": ids},
        options={"timeout": rollout.request_timeout},
    )
    return reply.json()["prompt"]


def _written_body_fields(
    rollout: RolloutConfig, level: str | None, messages: list[dict[str, Any]], tools: list[dict] | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The body fields an eval request writes itself: those the SDK takes as keywords, and those sent in its
    ``extra_body``. ``NOT_GIVEN`` leaves a field out of the body."""
    keywords = {
        "model": rollout.model_name or NOT_GIVEN,
        "messages": messages,
        "max_tokens": rollout.max_tokens,
        "temperature": rollout.temperature,
        "top_p": rollout.top_p,
        "tools": NOT_GIVEN if tools is None else tools,
    }
    return keywords, {**capture_request_fields(rollout), **generation_control_fields(rollout, level)}


def _bind_eval_effort(
    env: EnvironmentBase, prompt: str | list[dict[str, Any]], context: dict[str, Any], rollout: RolloutConfig
) -> tuple[dict[str, Any], EpisodeEffort]:
    """Bound as the training rollout binds it; a ``random`` level is drawn from the problem, so every checkpoint scores
    a problem at the same level. Only a missing or null cell is drawn: any other reaches the binding's check."""
    if env.reasoning_effort == RANDOM_REASONING_EFFORT and (context or {}).get("reasoning_effort") is None:
        context = {**(context or {}), "reasoning_effort": stable_reasoning_effort(prompt)}
    effort = bind_episode_effort(
        context,
        env,
        max_tokens=rollout.max_tokens,
        max_thinking_tokens=rollout.max_thinking_tokens,
        max_episode_tokens=rollout.max_episode_tokens,
        max_answer_tokens=rollout.max_answer_tokens,
    )
    if effort.level is not None:
        context = {**(context or {}), "reasoning_effort": effort.level}
    return context, effort


def resolve_eval_extra_body(env: EnvironmentBase, rollout: RolloutConfig) -> dict[str, Any]:
    """``HALO_EVAL_EXTRA_BODY``, the fields laid over every eval request's body for an endpoint's own options
    (OpenRouter's ``provider`` routing). Raises on anything but a JSON object, and on a field a turn's request writes
    itself, top-level or nested: the SDK lays ``extra_body`` over the whole body, so the overlay would replace it."""
    raw = env_str("HALO_EVAL_EXTRA_BODY") or "{}"
    try:
        body = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"HALO_EVAL_EXTRA_BODY is not JSON ({e}): set it to a JSON object of endpoint options."
        ) from e
    if not isinstance(body, dict):
        raise ValueError(f"HALO_EVAL_EXTRA_BODY must be a JSON object of endpoint options, got {type(body).__name__}.")
    # A turn's request under the episode's caps, which carry the reasoning cap a run derives from its answer room; at
    # a level, since a request writes reasoning_effort only under one.
    _, effort = _bind_eval_effort(env, "", {"reasoning_effort": VALID_REASONING_EFFORTS[0]}, rollout)
    turn = replace(rollout, **effort.turn_caps(0))
    keywords, nested = _written_body_fields(turn, effort.level, [], None)
    overlap = sorted(body.keys() & (keywords.keys() | nested.keys()))
    if overlap:
        raise ValueError(
            f"HALO_EVAL_EXTRA_BODY sets {overlap}, which every eval request writes itself, so the overlay would "
            "replace them. Drop them from HALO_EVAL_EXTRA_BODY and set them through the training config or the "
            "eval's flags."
        )
    return body


async def _chat_turn(
    client: AsyncOpenAI,
    messages: list[dict[str, Any]],
    tools: list[dict] | None,
    rollout: RolloutConfig,
    effort: EpisodeEffort,
    extra_body: dict[str, Any],
) -> TurnGeneration:
    """Read back by the training rollout's own parser, a call cut at the cap decoded as the policy wrote it."""
    keywords, nested = _written_body_fields(rollout, effort.level, messages, tools)
    completion = await chat_completion(
        client, **keywords, timeout=rollout.request_timeout, extra_body={**nested, **extra_body}
    )
    gen = turn_from_chat_completion(completion.model_dump(), rollout)
    return await with_cut_call_as_written(gen, rollout, partial(_detokenize, client, rollout), "eval episode")


async def _request_turn(
    client: AsyncOpenAI,
    env: EnvironmentBase,
    extra_body: dict[str, Any],
    messages: list[dict[str, Any]],
    rollout: RolloutConfig,
    effort: EpisodeEffort,
) -> TurnGeneration:
    """The tools are read per turn, after the reset: an MCP environment learns its tools only when the first reset
    connects to the server."""
    try:
        return await generate_turn(
            partial(_chat_turn, client, messages, env.get_tools_schema() or None, rollout, effort, extra_body),
            rollout,
            retry_on=(APIStatusError,),
            giveup=_is_terminal_for_eval,
            log_prefix="eval episode",
        )
    except Exception:
        # Unlogged, an early end yields an all-zero eval indistinguishable from a bad endpoint.
        logger.warning("generation failed, ending episode early", exc_info=True)
        raise


def resolve_request_seed(run_seed: int, row: int, sample: int, request: int) -> int:
    """The ``seed`` request ``request`` of sample ``sample`` of the eval's ``row``-th example sends under ``--seed``: the
    first 31 bits of a SHA-256 over the four, the same in every process, Python build and platform (``hash`` salts a
    string per process and ties an int tuple's value to the interpreter build) and inside every endpoint's seed range."""
    digest = hashlib.sha256(f"{run_seed}:{row}:{sample}:{request}".encode()).digest()
    return int.from_bytes(digest[:4], "big") >> 1


async def run_episode(
    env: EnvironmentBase,
    prompt: str | list[dict[str, Any]],
    context: dict[str, Any],
    client: AsyncOpenAI,
    *,
    rollout: RolloutConfig,
    extra_body: dict[str, Any],
    seeds: Iterator[int] | None = None,
) -> Trajectory:
    """``extra_body`` is laid over every request's body (:func:`resolve_eval_extra_body`), and each request takes the
    next of ``seeds`` as its ``seed`` where given. A generation lost past the retries closes the episode on what it
    earned, stamped :data:`_DRIVER_FAULT_KEY` unless the request itself caused it."""
    context, effort = _bind_eval_effort(env, prompt, context, rollout)

    async def request_turn(
        messages: list[dict[str, Any]], turn: RolloutConfig, turn_effort: EpisodeEffort
    ) -> TurnGeneration:
        # One seed per request: engines key their noise on seed and position, so a seed shared by an episode's turns
        # would repeat noise wherever two turns sample the same positions.
        body = extra_body if seeds is None else {**extra_body, "seed": next(seeds)}
        return await _request_turn(client, env, body, messages, turn, turn_effort)

    played = await play_episode(
        env,
        prompt,
        context,
        effort,
        request_turn,
        rollout,
        log_prefix="eval episode",
        keep_lost=lambda exc: True,
    )
    traj, lost = played.trajectory, played.lost_turn
    # A request the episode's own length broke (the served context, ``request_timeout`` on every client retry)
    # is graded on what it earned; any other failure is the driver's, and the sample carries no verdict.
    request_fault = isinstance(lost, APITimeoutError) or (
        isinstance(lost, APIStatusError) and is_context_overflow(lost.status_code, lost.message)
    )
    if lost is not None and not request_fault:
        # Stamped after the close: the environment drops the private info keys when it finalizes.
        traj.info[_DRIVER_FAULT_KEY] = describe_exception(lost)
    traj.info[EVAL_STATS_KEY] = {
        "generations": len(played.turns),
        "tool_calls": traj.info.get(TOTAL_TOOL_CALLS_KEY, 0),
        "completion_tokens": played.generated,
        "length_capped": any(turn.finish_reason == FINISH_REASON_LENGTH for turn in played.turns),
        "empty_turns": traj.info.get(EMPTY_TURNS_KEY, 0),
    }
    return traj


def _solved(env: EnvironmentBase, traj: Trajectory, reward: float, success_threshold: float) -> bool:
    """The environment's :func:`solve_verdict` where it reports one, else the threshold, since a shaped total mixes in
    prices a solve does not depend on."""
    verdict = solve_verdict(env.rollout_metrics(traj))
    return reward >= success_threshold if verdict is None else verdict


def _sample_record(env: EnvironmentBase, traj: Trajectory, success_threshold: float) -> dict[str, Any]:
    reward = traj.total_reward
    stats = traj.info.get(EVAL_STATS_KEY) or {}
    if _DRIVER_FAULT_KEY in traj.info:
        # Stopped on the driver's fault: no verdict, so the sample leaves the scores, counted apart.
        return {"reward": None, "success": None, "stats": stats, GENERATION_ERROR_KEY: traj.info[_DRIVER_FAULT_KEY]}
    if traj.episode_invalid:
        # A grade with no signal (a grader outage) scores zero, `error` telling it from a genuine miss.
        reason = str(traj.info.get(EPISODE_INVALID_REASON_KEY, "episode invalid"))
        return {"reward": 0.0, "success": False, "stats": stats, "error": reason}
    return {"reward": reward, "success": _solved(env, traj, reward, success_threshold), "stats": stats}


async def collect_results(
    env: EnvironmentBase,
    examples: list[dict[str, Any]],
    client: AsyncOpenAI,
    *,
    rollout: RolloutConfig,
    num_samples: int = 1,
    success_threshold: float = 1.0,
    max_workers: int = 32,
    collect_trajectories: bool = False,
    include_reasoning: bool = False,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """One ``{"group", "id", "samples"}`` result per example. The trainer's turn-cap gate (:func:`efforts_by_level`)
    runs first, so a bad level refuses the run up front, and a ``seed`` in ``HALO_EVAL_EXTRA_BODY`` raises when
    ``num_samples > 1`` or beside ``seed``, which seeds each request by :func:`resolve_request_seed`."""
    efforts_by_level(
        env,
        max_tokens=rollout.max_tokens,
        max_thinking_tokens=rollout.max_thinking_tokens,
        max_episode_tokens=rollout.max_episode_tokens,
        max_answer_tokens=rollout.max_answer_tokens,
    )
    extra_body = resolve_eval_extra_body(env, rollout)
    if seed is not None and "seed" in extra_body:
        raise ValueError(
            "HALO_EVAL_EXTRA_BODY sets seed and --seed is given, so a request would have two seeds. Drop seed from "
            "HALO_EVAL_EXTRA_BODY: --seed derives one per row, sample and request."
        )
    if num_samples > 1 and "seed" in extra_body:
        # Every sample of a row sends the same first request, so one seed makes them one draw.
        raise ValueError(
            f"HALO_EVAL_EXTRA_BODY sets seed, which every request of all {num_samples} samples of a row would send, "
            "so they would come back alike and success@k would measure one sample. Drop seed for --num_samples > 1."
        )
    tasks = [task_prompt(example["prompt"]) for example in examples]
    semaphore = asyncio.Semaphore(max_workers)

    async def sample(row: int, index: int, example: dict[str, Any], task: Any) -> dict[str, Any]:
        seeds = None if seed is None else (resolve_request_seed(seed, row, index, n) for n in itertools.count())
        # Isolated: an escaping exception would cancel the sibling tasks in the gather.
        try:
            async with semaphore:
                traj = await run_episode(
                    env, task, example["context"], client, rollout=rollout, extra_body=extra_body, seeds=seeds
                )
            rec = _sample_record(env, traj, success_threshold)
            if collect_trajectories:
                rec["trajectory"] = serialize_trajectory(traj, include_reasoning)
            return rec
        except Exception as e:  # one bad episode must not sink the batch
            reason = describe_exception(e)
            logger.warning(f"Eval episode failed (id={example.get('id')}): {reason}")
            return {"reward": 0.0, "success": False, "stats": {}, "error": reason}

    async def one(row: int, example: dict[str, Any], task: Any) -> dict[str, Any]:
        samples = await asyncio.gather(*[sample(row, index, example, task) for index in range(num_samples)])
        return {"group": example.get("group"), "id": example.get("id"), "samples": samples}

    return await asyncio.gather(
        *[one(row, example, task) for row, (example, task) in enumerate(zip(examples, tasks, strict=True))]
    )


def _mean_or_nan(values: Iterable[float]) -> float:
    """NaN when a bucket has nothing left to average (every sample a generation error)."""
    values = list(values)
    return statistics.mean(values) if values else math.nan


def summarize(rows: list[dict[str, Any]], num_samples: int) -> dict[str, float]:
    """A generation-error sample leaves every score, each read over the rows with a scored sample left, so
    ``success@1`` never exceeds ``success@k``; with none left a score is NaN."""
    if not rows:
        # Raise with the actual cause; the bare StatisticsError from mean([]) does not name it.
        raise ValueError("summarize() got no results — the eval produced zero episodes (empty dataset or all failed)")
    scored = [[s for s in r["samples"] if GENERATION_ERROR_KEY not in s] for r in rows]
    graded = [samples for samples in scored if samples]
    out = {
        "n": len(rows),
        "mean_reward": _mean_or_nan(statistics.mean(s["reward"] for s in samples) for samples in graded),
        "success@1": _mean_or_nan(float(samples[0]["success"]) for samples in graded),
        # Samples scored 0 with no signal (an invalid grade, a run that raised): kept in the means, counted apart.
        "invalid": sum(1 for r in rows for s in r["samples"] if "error" in s),
        "generation_errors": sum(len(r["samples"]) - len(samples) for r, samples in zip(rows, scored, strict=True)),
    }
    if num_samples > 1:
        out[f"success@{num_samples}"] = _mean_or_nan(float(any(s["success"] for s in samples)) for samples in graded)
    return out


def report(results: list[dict[str, Any]], *, num_samples: int, title: str, group_label: str | None = None) -> None:
    """Emitted as one ``logger.info`` record."""
    k = num_samples
    lines = [f"{title} ({len(results)} examples × {k} samples)"]

    overall = summarize(results, k)
    line = f"overall: n={overall['n']}  mean_reward={overall['mean_reward']:.3f}  success@1={overall['success@1']:.3f}"
    if k > 1:
        line += f"  success@{k}={overall[f'success@{k}']:.3f}"
    lines.append(f"{line}  invalid={overall['invalid']}  generation_errors={overall['generation_errors']}")

    stats = [s["stats"] for r in results for s in r["samples"] if s.get("stats")]
    if stats:
        episodes = len(stats)
        used_tools = sum(1 for st in stats if st.get("tool_calls", 0) > 0)
        capped = sum(1 for st in stats if st.get("length_capped"))
        empty = sum(1 for st in stats if st.get("empty_turns"))
        lines.append(
            f"trajectory: mean_turns={statistics.mean(st.get('generations', 0) for st in stats):.2f}  "
            f"used_tools={100 * used_tools / episodes:.0f}%  "
            f"mean_tool_calls={statistics.mean(st.get('tool_calls', 0) for st in stats):.2f}  "
            f"mean_completion_tokens={int(statistics.mean(st.get('completion_tokens', 0) for st in stats))}  "
            f"length_capped={100 * capped / episodes:.0f}%  "
            f"empty_turns={100 * empty / episodes:.0f}%"
        )

    if group_label and any(r.get("group") is not None for r in results):
        buckets: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for r in results:
            buckets[r.get("group")].append(r)
        lines.append(f"\nby {group_label}:")
        for key in sorted(buckets, key=lambda x: (x is None, x)):
            s = summarize(buckets[key], k)
            extra = f"  success@{k}={s[f'success@{k}']:.3f}" if k > 1 else ""
            lines.append(
                f"  {str(key):>12}: n={s['n']:4d}  mean_reward={s['mean_reward']:.3f}  "
                f"success@1={s['success@1']:.3f}{extra}"
            )
    logger.info("\n%s", "\n".join(lines))
