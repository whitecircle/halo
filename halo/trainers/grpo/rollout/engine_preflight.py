"""COLLECTIVE preflights of each rollout server: its context window, its launch flags, and whether its log-probs are the
reference the IS ratio divides by. Rank 0 waits for every server, as group formation would, so a loading one cannot pass
unread; its refusal raises everywhere, while a server that is up and then cannot answer a probe only warns, except the
chat-template probe of a run with thinking off. Rank 0 probes the servers concurrently and the verdict reaches the peers
over the c10d store, so a slow startup is never bounded by the NCCL watchdog."""

import logging
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from typing import Any, NamedTuple, TypeVar

import numpy as np
import requests
from urllib3.util.retry import Retry

from halo.env import env_positive_int
from halo.environments.rollout_config import SAMPLER_FILTERS_OFF, RolloutConfig
from halo.environments.rollouts.engine_wire import build_payload, capture_generation_tokens, turn_from_chat_completion
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.fp8_rollout import RolloutWeightPrecision
from halo.runtime.consensus import refusal_text, store_run_on_rank0_raising_everywhere
from halo.weight_sync.adapter_versions import ADAPTER_NAME_PREFIX
from halo.weight_sync.clients.base import RUNTIME_ADAPTER_ROUTES_FACT, ServerFlags, WeightSyncClientBase
from halo.weight_sync.clients.server_calls import map_concurrently
from halo.weight_sync.group_eligibility import find_fleet_disagreement, find_unread_server
from halo.weight_sync.registry import resolve_weight_sync_client

logger = logging.getLogger(__name__)

# Retries a refused connection or a 5xx, never a read past its timeout: every rank waits on rank 0's probes.
_PROBE_RETRY = Retry(
    total=3,
    connect=3,
    read=0,
    status=3,
    status_forcelist=[500, 502, 503],
    backoff_factor=1,
    allowed_methods=["POST", "GET"],
)
_PROBE_TIMEOUT_S = 60.0
# Servers probed at once: a thread per server is HTTP only, but 64 simultaneous /server_info reads are a herd.
_PREFLIGHT_PARALLELISM = env_positive_int("HALO_PREFLIGHT_PARALLELISM", 16)
_T = TypeVar("_T")

# A timed generation long enough that prefill and the HTTP round trip stay a small share of it, and the fewest tokens
# a reply may carry for its rate to count.
_RATE_PROBE_TOKENS = 64
_RATE_PROBE_MIN_TOKENS = 32
# One idle sequence decodes faster than the same sequence amid a rollout round, so a turn needing over this share of
# its deadline at the idle rate is warned about, and one needing over this multiple of it is refused outright.
_DEADLINE_WARN_SHARE = 0.5
_DEADLINE_REFUSE_MULTIPLE = 2.0

# The drafter overwrite moves every position by 8-22 nats. Batch-shape bf16 noise stays under ~0.5 nats where the
# model is sure of the token but reaches several nats at low-probability ones (Gemma 4 on vLLM, SGLang and the
# trainer alike), so the gap is judged over the positions the whole sequence scores above the confidence floor.
_PROMPT_LOGPROB_TOLERANCE_NATS = 2.0
_PROMPT_LOGPROB_CONFIDENT = -1.0
# Any servable model all but predicts a counting sequence, while garbage prompt log-probs average 12-22
# nats: the bound catches a whole sequence that itself prefilled as a graph (a raised capture range).
_PROMPT_LOGPROB_PROBE_MAX_MEAN_NLL = 4.0
# Slack on a candidate set's probability mass and on the sampled token's log-prob read twice (float32 arrays, JSON).
_CANDIDATE_MASS_TOLERANCE = 1e-3

_PER_TOKEN_RATIO_REMEDY = (
    "take the ratio per token: on online GRPO a token_* vllm_importance_sampling_mode with a loss_type other than "
    "vespo; on the environmental arm, whose correction is per token already, drop isr_geo_band_min/max and "
    "isr_opsm_delta"
)


class AdapterRequirements(NamedTuple):
    """What serving the policy as an adapter asks of a server: the largest rank and the module names its adapters hold,
    and how many versions it keeps loaded at once."""

    rank: int
    modules: tuple[str, ...]
    live_versions: int


class ServerRequirements(NamedTuple):
    """What a run needs of its servers' launch flags. ``reasoning_consumers`` names the knobs reading a reasoning
    parser."""

    is_moe: bool
    sends_tools: bool = False
    captures_routing: bool = False
    reasoning_consumers: tuple[str, ...] = ()
    sampled_token_ids: bool = False
    weight_precision: RolloutWeightPrecision = "bf16"
    candidate_logprobs: int = 0
    """Candidate log-probs per generated token the run reads (score centering's ``K``); 0 = none."""
    pushes_base: bool = True
    """``False`` for an adapter-synced policy over a base no push may carry: the served weights are never written, so
    their format and MoE runner do not matter."""
    model_types: tuple[str, ...] = ()
    """The trained model's ``model_type`` spellings, which pick the toolkit image its family is served from."""
    patches: frozenset[str] = frozenset()
    """Image patches the served model's updates need (``WeightSyncClientBase.REQUIRED_PATCHES``)."""
    llama_4_scale_start: int | None = None
    """The first position the trained tower's llama-4 query scale moves
    (:func:`~halo.models.moe.family_specs.llama_4_query_scale_start`); ``None`` for a tower with none."""
    composite_served: bool = False
    """The trained tower is one the engine serves only inside its composite
    (:func:`~halo.trainers.grpo.rollout.weight_push.is_composite_served`), whose push a server takes on one rank
    alone."""


def _no_tool_parser(client_cls: type[WeightSyncClientBase]) -> str:
    return (
        f"it serves no tool parser and the environment sends tools, so calls stay text, each turn reads as a final "
        f"answer and every episode scores alike with no error. Serve with {client_cls.TOOL_PARSER_FLAG}."
    )


def _quantization_refusals(flags: ServerFlags, needs: ServerRequirements) -> list[str]:
    """The server's weight format against the run's ``rollout_weight_precision``; an unreported format passes a bf16
    run and refuses an fp8 one. Only the quantization method is read: the block size and activation scheme come from
    the served checkpoint's config, which the block-FP8 export tool writes and the first-push parity probe holds to
    account."""
    if needs.weight_precision == "fp8_block":
        if flags.quantization == "fp8":
            return []
        if flags.quantization is None:
            return [
                "rollout_weight_precision is fp8_block and the server reports no weight format: SGLang reports only a "
                "--quantization launch flag, or the format of a checkpoint whose config this host reads at the "
                "server's model_path (or in its own hub cache). Launch it with --quantization fp8 on the checkpoint "
                "written by the block-FP8 export tool (scripts/before_training/export_block_fp8.py)."
            ]
        return [
            f"rollout_weight_precision is fp8_block and the server serves {flags.quantization or 'bf16'}, so the "
            f"pushed fp8 weights and scales would land in tensors of another format, or be dropped, behind a 200. "
            f"Serve the checkpoint written by the block-FP8 export tool (scripts/before_training/export_block_fp8.py)."
        ]
    if flags.quantization:
        return [
            f"its weights are quantized ({flags.quantization}), while every push writes bf16 checkpoint-layout "
            f"tensors in place, which a quantized loader stores transformed, so each update would land wrong behind a "
            f"200. Serve the bf16 checkpoint, or set rollout_weight_precision: fp8_block with a block-FP8 checkpoint."
        ]
    return []


def _llama_4_scale_refusal(
    client_cls: type[WeightSyncClientBase], flags: ServerFlags | None, needs: ServerRequirements, window: int | None
) -> str | None:
    """A server that may scale the tower's llama-4 queries from another position than the trainer does, or not at all,
    scores every token from the first position where the two part differently, so its window (``max_model_len`` of
    its model card, ``None`` where it reports none) must end there."""
    start = needs.llama_4_scale_start
    if start is None:
        return None
    fixed = client_cls.FIXED_LLAMA_4_SCALE_START
    if fixed is not None and fixed != start:
        parts = min(start, fixed)
        why = (
            f"{client_cls.ENGINE_RELEASE} scales this tower's queries from position {fixed} whatever its config "
            f"holds, as it reads no original_max_position_embeddings off rope_parameters, while the trainer scales "
            f"them from position {start}"
        )
        remedy = f"Serve with {client_cls.CONTEXT_WINDOW_FLAG} {parts}."
    elif flags is not None and flags.scales_llama_4_queries is False:
        parts = start
        why = (
            f"its launch does not name --config-format mistral, and /server_info reports the launch flag, not the "
            f"route --config-format auto took: {client_cls.ENGINE_RELEASE} applies the llama-4 query scale off a "
            f"params.json and none off a config.json, while the trainer scales every query from position {start}"
        )
        remedy = (
            f"Serve with {client_cls.CONTEXT_WINDOW_FLAG} {start}, or with --config-format mistral on a checkpoint "
            f"that ships the release's params.json, which applies the scale."
        )
    else:
        return None
    if window is not None and window <= parts:
        return None
    reach = f"its window of {window} reaches it" if window else "it reports no window, so nothing shows it stops short"
    return f"{why}, so every token from position {parts} on is scored off-policy with no error, and {reach}. {remedy}"


def _server_flag_refusals(
    client_cls: type[WeightSyncClientBase], flags: ServerFlags, needs: ServerRequirements
) -> list[str]:
    """Each flag a run needs and a server reports wrong; a field the reply does not carry reads as unread."""
    refusals = []
    image = client_cls.image_for(needs.model_types)
    if not flags.toolkit_image:
        refusals.append(
            f"it does not report the toolkit's image, so updates would land wrong with no error. "
            f"{client_cls.image_remedy(needs.model_types)}"
        )
    elif image is not None and flags.engine_build != image.build:
        refusals.append(
            f"it is the toolkit image of engine build {flags.engine_build!r}, and this model is served from "
            f"{image.tag} (engine build {image.build!r}) alone. {client_cls.image_remedy(needs.model_types)}"
        )
    for patch in sorted(needs.patches - flags.patches):
        effect = client_cls.MISSING_PATCH_EFFECTS.get(
            patch,
            "without it a push is acknowledged and part of the model keeps serving launch weights. "
            f"{client_cls.IMAGE_REMEDY}",
        )
        refusals.append(f"its image lacks the {patch} patch, which the served model's updates need: {effect}")
    if needs.pushes_base:
        refusals.extend(_quantization_refusals(flags, needs))
    if needs.composite_served:
        sizes = [(fact, int(flags.extras.get(fact) or 1)) for fact in client_cls.MODEL_RANK_FACTS]
        if split := [f"{fact} {size}" for fact, size in sizes if size > 1]:
            refusals.append(
                f"it places the model on more than one rank ({', '.join(split)}), and every push of a text tower it "
                f"serves inside the composite ({', '.join(needs.model_types)}) has gone to a server of one rank, so "
                f"nothing shows the spelled names reach each rank's slice or copy of the model. Serve it at tensor, "
                f"pipeline and data-parallel size 1."
            )
    if needs.pushes_base and needs.is_moe and flags.moe_backend not in (None, "triton"):
        refusals.append(
            f"its MoE backend is {flags.moe_backend!r}, which repacks expert weights, so every push would corrupt "
            f"them behind a 200. Serve with {client_cls.MOE_BACKEND_FLAG}."
        )
    if needs.sends_tools and flags.tool_call_parser == "":
        refusals.append(_no_tool_parser(client_cls))
    if needs.sends_tools and flags.strict_tool_calling:
        refusals.append(
            "VLLM_ENFORCE_STRICT_TOOL_CALLING is on, so a parser with a default strict level samples tool-bearing "
            "requests under a grammar the trainer's log-probs never see. Set it to 0, as the image does."
        )
    if needs.captures_routing and flags.captures_routing is False:
        refusals.append(
            "routing_replay: rollout needs the routed experts, which it does not capture. Serve with "
            "--enable-return-routed-experts."
        )
    if needs.captures_routing and flags.torch_compile:
        refusals.append("routing_replay: rollout under --enable-torch-compile returns corrupt rows. Turn it off.")
    attention_dp = int(flags.extras.get("attn_dp_size") or 1)
    a2a_backend = flags.extras.get("moe_a2a_backend")
    # These backends read a rank's routes back from the rows its capture wrote: none routes the batch gathered across
    # ranks, and the DeepEP capture is read from row 0. A reply that names no backend reads as unread.
    if needs.captures_routing and attention_dp > 1 and a2a_backend not in (None, "none", "deepep", "deepep_v2"):
        refusals.append(
            f"routing_replay: rollout with attention data parallelism (attn_dp_size {attention_dp}) and "
            f"--moe-a2a-backend {a2a_backend}: under that backend each attention-DP rank routes only its own tokens and "
            f"captures them from row 0, while {client_cls.ENGINE_RELEASE} reads a rank's routes at its offset in the "
            f"batch gathered across ranks, so every rank above 0 returns other tokens' routes and the replay trains on "
            f"expert choices the engine never made, with no error. Serve with --moe-a2a-backend none, the default, "
            f"or --attn-dp-size 1, or set routing_replay: recompute or none."
        )
    if flags.queued_request_cap is not None:
        refusals.append(
            f"it caps its waiting queue at {flags.queued_request_cap} (--max-queued-requests), and a weight push "
            f"re-queues every running request, which the engine aborts with a 503 once the queue is full. Serve "
            f"without the cap."
        )
    if flags.disaggregation_mode not in (None, "null"):
        refusals.append(
            f"it runs disaggregated as {flags.disaggregation_mode}, which the weight sync does not cover: a pause "
            f"keeps a prefill server's chunked request live, and the cache flush after the update then fails. Serve "
            f"without --disaggregation-mode."
        )
    if needs.reasoning_consumers and flags.reasoning_parser == "":
        refusals.append(
            f"it has no reasoning parser and the run reads reasoning ({', '.join(needs.reasoning_consumers)}): a "
            f"reasoning cap would answer 400 on every rollout, the price charge nothing and the floor score every "
            f"episode as maximal under-use. Serve with {client_cls.REASONING_PARSER_FLAG}, or turn them off."
        )
    return refusals


def _adapter_refusals(
    client_cls: type[WeightSyncClientBase], flags: ServerFlags, needs: AdapterRequirements, foreign: list[str]
) -> list[str]:
    """Each launch fact that would make a server serve the adapter wrong or not at all, under the engine's own flag
    names; an unreported one reads as unread. ``foreign`` are the adapters it lists under names outside
    ``ADAPTER_NAME_PREFIX``, which the first sync leaves loaded and a load past the limit would unload."""
    facts = flags.extras
    refusals = []
    if not facts.get("enable_lora"):
        refusals.append("it was launched without --enable-lora, so it can load no adapter.")
    if (rank := facts.get("max_lora_rank")) is not None and int(rank) < needs.rank:
        refusals.append(f"its --max-lora-rank is {rank}, below the run's lora_r {needs.rank}.")
    served = facts.get("lora_target_modules")
    if served is not None and "all" not in served and (missing := sorted(set(needs.modules) - set(served))):
        refusals.append(
            f"its --lora-target-modules {sorted(served)} omit {missing}, which the engine would drop from the adapter "
            f"without a trace."
        )
    loaded = facts.get("max_loaded_loras")
    short = loaded is not None and int(loaded) < needs.live_versions
    if short:
        refusals.append(
            f"its {client_cls.ADAPTER_LOADED_LIMIT_FLAG} is {loaded}, below the {needs.live_versions} versions the run "
            f"keeps live, so a load would evict one a round still runs under."
        )
    per_batch = facts.get("max_loras_per_batch")
    if per_batch is not None and int(per_batch) < 2:
        refusals.append(
            f"its {client_cls.ADAPTER_BATCH_LIMIT_FLAG} is {per_batch}, so rounds on two versions could not share a "
            f"batch."
        )
    if facts.get("speculative_algorithm"):
        refusals.append("it serves with speculative decoding, whose draft runs without the adapter.")
    if int(facts.get("dp_size") or 1) != 1:
        refusals.append("it runs data-parallel replicas, which cannot load an adapter at runtime.")
    remedy = f" {client_cls.ADAPTER_FLAGS_REMEDY}, or set rollout_adapter_sync: false."
    refusals = [refusal + remedy for refusal in refusals]
    if loaded is not None and not short and foreign and int(loaded) - len(foreign) < needs.live_versions:
        refusals.append(
            f"it holds {len(foreign)} adapter(s) this toolkit did not load ({', '.join(sorted(foreign))}), which leave "
            f"fewer than the {needs.live_versions} versions the run keeps live under its "
            f"{client_cls.ADAPTER_LOADED_LIMIT_FLAG} {loaded}, so a load would evict one of them or a version a round "
            f"still runs under. Unload them ({client_cls.ADAPTER_UNLOAD_ROUTE}), raise "
            f"{client_cls.ADAPTER_LOADED_LIMIT_FLAG}, or set rollout_adapter_sync: false."
        )
    if facts.get(RUNTIME_ADAPTER_ROUTES_FACT) is False:
        refusals.append(
            "it runs without VLLM_ALLOW_RUNTIME_LORA_UPDATING=True, so it registered no adapter load or unload route "
            "and every load would answer 404. Set the variable in the server's environment, or set "
            "rollout_adapter_sync: false."
        )
    return refusals


def _verify_adapter_servers_on_rank0(
    client_cls: type[WeightSyncClientBase], urls: list[str], needs: AdapterRequirements
) -> None:
    readings = _probe_servers(client_cls, urls, client_cls.read_server_flags, None, "read the launch flags of")
    # Elsewhere the limit sizes a cache the engine refills, so the adapters it lists take no slot.
    listed = (
        _probe_servers(client_cls, urls, client_cls.loaded_adapters, (), "read the adapters of")
        if client_cls.ADAPTER_LIMIT_UNLOADS_LISTED
        else [()] * len(urls)
    )
    for url, flags, names in zip(urls, readings, listed, strict=True):
        if flags is None:
            continue
        foreign = [name for name in names if not name.startswith(ADAPTER_NAME_PREFIX)]
        if refusals := _adapter_refusals(client_cls, flags, needs, foreign):
            raise ValueError(f"Rollout server {url} cannot serve the policy as an adapter: " + " ".join(refusals))
        logger.info(f"Rollout server {url} serves adapters: {dict(flags.extras)}")


def _engine_prompt_ids(
    client: WeightSyncClientBase, rollout: RolloutConfig, messages: list[dict], efforts: list
) -> list[list[int] | None]:
    """The prompt ids the server renders for ``messages`` under each effort's level, one 1-token turn each."""
    prompts = []
    for effort in efforts:
        payload = build_payload(messages, rollout, effort.level if effort else None)
        reply = client.request(
            "POST", "/v1/chat/completions", retry=True, timeout=_PROBE_TIMEOUT_S, json=payload
        ).json()
        prompts.append(capture_generation_tokens(reply["choices"][0], reply, rollout.backend)[2])
    return prompts


def _verify_server_chat_template_on_rank0(
    client_cls: type[WeightSyncClientBase],
    urls: list[str],
    trainer_prompt_ids: Callable[[Any], list[int]],
    messages: list[dict],
    efforts: list,
    rollout: RolloutConfig,
) -> None:
    unchecked = (
        "and the run samples without reasoning, so a server template that ignores enable_thinking, and opens the "
        "reasoning block the trainer's render closes, would pass unchecked."
    )
    try:
        trainer = [trainer_prompt_ids(effort) for effort in efforts]
    except Exception as e:  # a template's own raise, on a contract the run may never draw
        logger.warning(f"Could not render the trainer's prompt for the chat-template probe, so it is skipped: {e}")
        return
    probe = partial(_engine_prompt_ids, rollout=rollout, messages=messages, efforts=efforts)
    engines = _probe_servers(client_cls, urls, probe, None, "read the prompt ids of")
    # Thinking off, a difference at any contract refuses; on, it only warns, so the first contract stands for all.
    compared = range(len(efforts)) if not rollout.thinking else range(1)
    for url, engine in zip(urls, engines, strict=True):
        if engine is None:
            if not rollout.thinking:
                raise ValueError(
                    f"Rollout server {url} did not answer the chat-template probe (the warning before this names "
                    f"why), {unchecked} Start the trainer once the server answers a chat completion within "
                    f"{_PROBE_TIMEOUT_S:g}s, or set rollout_thinking: true."
                )
            continue
        if None in engine:
            if not rollout.thinking:
                raise ValueError(
                    f"Rollout server {url} returned no prompt ids for the chat-template probe, {unchecked} Serve the "
                    f"toolkit's image with the file chat_template: pins ({client_cls.CHAT_TEMPLATE_FLAG}), or set "
                    f"rollout_thinking: true."
                )
            continue
        if trainer[0] != trainer[-1] and engine[0] == engine[-1]:
            raise ValueError(
                f"Rollout server {url} renders the same prompt whatever the episode's reasoning effort and budget, and "
                f"the trainer's chat template does not: the server's template ignores the level, so the reasoning "
                f"terms would charge for a contract the model never read. Serve the file chat_template: pins "
                f"({client_cls.CHAT_TEMPLATE_FLAG})."
            )
        if (contract := next((i for i in compared if engine[i] != trainer[i]), None)) is None:
            continue
        served, rendered = engine[contract], trainer[contract]
        shared = min(len(served), len(rendered))
        at = next((i for i in range(shared) if served[i] != rendered[i]), shared)
        level = efforts[contract].level if efforts[contract] else None
        differs = (
            f"Rollout server {url} renders this prompt differently from the trainer at reasoning_effort {level}, "
            f"first at token {at} of {len(served)}/{len(rendered)}."
        )
        if not rollout.thinking:
            raise ValueError(
                f"{differs} The run samples without reasoning and the request carries the switch, so no derived "
                f"toggle explains it: the server's template differs, and one that ignores enable_thinking opens "
                f"the reasoning block the trainer's render closes. Serve the file chat_template: pins "
                f"({client_cls.CHAT_TEMPLATE_FLAG})."
            )
        logger.warning(
            f"{differs} Rows train on the engine's ids, so this is harmless where the engine only derives a "
            f"thinking toggle, and a re-rendered path scores a prompt never generated where the templates differ: "
            f"check {client_cls.CHAT_TEMPLATE_FLAG} against chat_template:."
        )


def _verify_server_flags_on_rank0(
    client_cls: type[WeightSyncClientBase], urls: list[str], needs: ServerRequirements
) -> None:
    readings = _across_servers(partial(_read_server_facts, client_cls, needs=needs), urls)
    for url, (flags, accepted, sampled, candidates, window) in zip(urls, readings, strict=True):
        refusals = [] if flags is None else _server_flag_refusals(client_cls, flags, needs)
        if (scale := _llama_4_scale_refusal(client_cls, flags, needs, window)) is not None:
            refusals.append(scale)
        if accepted is False:
            refusals.append(_no_tool_parser(client_cls))
        if sampled is False:
            refusals.append(
                "train_on_sampled_tokens needs the ids a turn sampled, and its logprobs carry no token_id: "
                "entries, so every turn would train on a re-tokenized render. Serve with "
                "--return-tokens-as-token-ids, or set train_on_sampled_tokens: false."
            )
        if candidates is False:
            refusals.append(
                f"score_centering_top_k={needs.candidate_logprobs} needs {needs.candidate_logprobs} candidate "
                f"log-probs per generated token, and a one-token probe did not get them back (refused, malformed, or "
                f"not the sampled token's distribution). {client_cls.IMAGE_REMEDY}"
            )
        if refusals:
            raise ValueError(f"Rollout server {url} cannot serve this run: " + " ".join(refusals))
        logger.info(
            f"Rollout server {url}: launch flags {'unread, the server did not answer' if flags is None else flags}"
        )


def _verify_group_servers_on_rank0(client_cls: type[WeightSyncClientBase], urls: list[str]) -> None:
    """One group broadcasts one set of tensors to every server, so servers that disagree on the model or on a launch
    flag (dtype, quantization, MoE backend, parsers) would each load or serve it differently behind a 200. A flag a
    server does not report is not compared."""
    models = _probe_servers(client_cls, urls, client_cls.served_model_id, None, "read the served model of")
    launch_flags = _probe_servers(client_cls, urls, client_cls.read_server_flags, None, "read the launch flags of")
    if (unread := find_unread_server(urls, models, launch_flags)) is not None:
        raise ValueError(
            f"Rollout server {unread} did not answer for its served model and launch flags, and "
            f"rollout_sync_topology: single_group cannot tell whether it loads what the group broadcasts. "
            f"Start every server before the trainer, or set rollout_sync_topology: per_server."
        )
    if (disagreement := find_fleet_disagreement(urls, models, launch_flags)) is not None:
        what, found = disagreement
        raise ValueError(
            f"Rollout servers disagree on their {what} ({found}), but rollout_sync_topology: single_group "
            f"broadcasts one set of tensors to all of them. Serve one {what}, or set "
            f"rollout_sync_topology: per_server."
        )


def _probe_top_logprobs(
    client: WeightSyncClientBase, model_id: str, temperature: float, top_p: float, filters: Mapping[str, int | float]
) -> list[float] | None:
    """The descending top logprobs of one 1-token completion, ``None`` when unreadable."""
    body = {
        "model": model_id,
        "prompt": "The capital of France is",
        "max_tokens": 1,
        "temperature": temperature,
        "top_p": top_p,
        **filters,
        "logprobs": 2,
        "seed": 0,
    }
    try:
        resp = client.request("POST", "/v1/completions", retry=True, timeout=_PROBE_TIMEOUT_S, json=body)
        top = resp.json()["choices"][0]["logprobs"]["top_logprobs"][0]
        values = sorted((float(v) for v in top.values() if v is not None), reverse=True)
    except (requests.exceptions.RequestException, KeyError, IndexError, TypeError, ValueError) as e:
        logger.warning(f"Sampler-logprob probe against {client.base_url} failed (T={temperature}, top_p={top_p}): {e}")
        return None
    return values


def probe_sampler_logprob_semantics(
    client: WeightSyncClientBase, *, top_k: int, min_p: float, repetition_penalty: float
) -> tuple[bool | None, bool | None]:
    """``None`` where the probe could not tell. Prefill logits are the same under every sampler, so temperature 2
    halves the top-1/top-2 gap only if applied before the logprobs, and top-p 0.5 lifts the top logprob only if
    renormalized."""
    try:
        model_id = client.served_model_id()
    except Exception as e:
        logger.warning(f"Sampler-logprob probe: could not resolve the model served at {client.base_url}: {e}")
        return None, None
    filters = {"top_k": top_k, "min_p": min_p, "repetition_penalty": repetition_penalty}
    base = _probe_top_logprobs(client, model_id, 1.0, 1.0, filters)
    hot = _probe_top_logprobs(client, model_id, 2.0, 1.0, filters)
    nucleus = _probe_top_logprobs(client, model_id, 1.0, 0.5, filters)
    if base is None or len(base) < 2:
        return None, None
    temperature_applied = None
    base_gap = base[0] - base[1]
    if hot is not None and len(hot) >= 2 and base_gap > 0:
        # Processed logprobs halve the gap at temperature 2; raw ones leave it whole.
        temperature_applied = (hot[0] - hot[1]) / base_gap < 0.75
    # A renormalization lifts the top logprob by -log(nucleus mass).
    nucleus_renormalized = None if nucleus is None else nucleus[0] - base[0] > 1e-3
    return temperature_applied, nucleus_renormalized


def _probe_server(
    client_cls: type[WeightSyncClientBase],
    url: str,
    probe: Callable[[WeightSyncClientBase], Any],
    default: Any,
    failure: str,
) -> Any:
    """``probe`` over a fresh client for ``url``, else ``default`` with a warning."""
    client = None
    try:
        client = client_cls(base_url=url, retry_policy=_PROBE_RETRY)
        return probe(client)
    except Exception as e:
        logger.warning(f"Could not {failure} {url}: {e}")
        return default
    finally:
        if client is not None:
            client.close_http_session()


def _across_servers(per_server: Callable[[str], _T], urls: list[str]) -> list[_T]:
    """``per_server(url)`` for every url concurrently, in url order; the first url's failure raises once all finish."""
    return map_concurrently(per_server, urls, max_workers=_PREFLIGHT_PARALLELISM)


def _probe_servers(
    client_cls: type[WeightSyncClientBase],
    urls: list[str],
    probe: Callable[[WeightSyncClientBase], Any],
    default: Any,
    failure: str,
) -> list[Any]:
    """:func:`_probe_server` over every url concurrently, in url order."""
    return _across_servers(lambda url: _probe_server(client_cls, url, probe, default, failure), urls)


def _probe_candidate_logprobs(client: WeightSyncClientBase, k: int) -> bool:
    """Whether a one-token greedy turn returns ``k`` candidates, as the rollout requests them: a distribution (its mass
    at most 1) holding the sampled token at its own log-prob. A 400 is the server refusing ``k``."""
    config = RolloutConfig(
        backend=client.BACKEND_KEY,
        temperature=0.0,
        top_p=1.0,
        max_tokens=1,
        capture_token_ids=True,
        capture_candidate_logprobs=k,
        model_name=client.served_model_id(),
    )
    payload = build_payload([{"role": "user", "content": "ping"}], config)
    reply = client.request(
        "POST", "/v1/chat/completions", retry=True, timeout=_PROBE_TIMEOUT_S, check=False, json=payload
    )
    if reply.status_code == 400:
        return False
    reply.raise_for_status()
    turn = turn_from_chat_completion(reply.json(), config)
    if turn.candidates is None or not turn.token_ids or turn.token_logprobs is None:
        return False
    ids, logps = turn.candidates.ids[0], turn.candidates.logps[0]
    at_sampled = ids == turn.token_ids[0]
    return bool(
        np.exp(logps).sum() <= 1.0 + _CANDIDATE_MASS_TOLERANCE
        and at_sampled.any()
        and abs(float(logps[at_sampled][0]) - turn.token_logprobs[0]) <= _CANDIDATE_MASS_TOLERANCE
    )


def _read_server_facts(
    client_cls: type[WeightSyncClientBase], url: str, needs: ServerRequirements
) -> tuple[ServerFlags | None, bool | None, bool | None, bool | None, int | None]:
    """The launch flags of ``url`` and, where the run needs them, whether it accepts a tool-bearing request, reports
    the ids it sampled and returns the candidate log-probs, and its window; ``None`` for a probe that did not answer."""
    flags = _probe_server(client_cls, url, client_cls.read_server_flags, None, "read the launch flags of")
    accepted = sampled = candidates = window = None
    if needs.llama_4_scale_start is not None:
        window = _probe_server(client_cls, url, client_cls.served_max_model_len, None, "read max_model_len from")
    if needs.sends_tools:
        accepted = _probe_server(
            client_cls, url, client_cls.accepts_tool_requests, None, "probe a tool-bearing request on"
        )
    if needs.sampled_token_ids:
        sampled = _probe_server(
            client_cls, url, client_cls.reports_sampled_token_ids, None, "probe the sampled-token ids of"
        )
    if needs.candidate_logprobs:
        candidates = _probe_server(
            client_cls,
            url,
            partial(_probe_candidate_logprobs, k=needs.candidate_logprobs),
            None,
            "probe the candidate log-probs of",
        )
    return flags, accepted, sampled, candidates, window


def _verify_context_window_on_rank0(
    client_cls: type[WeightSyncClientBase],
    urls: list[str],
    single_turn_tokens: int,
    full_trajectory_tokens: int | None,
) -> None:
    windows = _probe_servers(client_cls, urls, client_cls.served_max_model_len, None, "read max_model_len from")
    for url, mml in zip(urls, windows, strict=True):
        if mml is None:
            continue
        logger.info(f"Rollout server {url}: max_model_len={mml}")
        if single_turn_tokens > mml:
            raise ValueError(
                f"Rollout server {url} context window ({mml}) is smaller than one rollout turn "
                f"({single_turn_tokens} = max_prompt_length + per-turn generation). Lower "
                f"rollout_max_tokens/max_completion_length or serve a longer-context model."
            )
        if full_trajectory_tokens and full_trajectory_tokens > mml:
            logger.warning(
                f"Rollout server {url} context window ({mml}) < worst-case trajectory budget "
                f"({full_trajectory_tokens} = max_prompt_length + what an episode may generate: the smaller of "
                f"max_turns × rollout_max_tokens and rollout_max_episode_tokens). A long multi-turn rollout that "
                f"grows past {mml} tokens can OOM the training forward before the fail-on-overflow check — set "
                f"rollout_max_episode_tokens, or lower max_turns or rollout_max_tokens, so the worst case fits."
            )


def probe_generation_rate(client: WeightSyncClientBase) -> float | None:
    """Tokens per second of one idle sequence, the better of two timed completions (the first may warm a kernel);
    ``None`` when neither returned enough tokens to time."""
    body = {
        "model": client.served_model_id(),
        "prompt": "1 2 3 4 5 6 7 8 9 10 11 12",
        "max_tokens": _RATE_PROBE_TOKENS,
        "temperature": 0.0,
        "ignore_eos": True,
    }
    rates = []
    for _ in range(2):
        start = time.perf_counter()
        reply = client.request("POST", "/v1/completions", retry=False, timeout=_PROBE_TIMEOUT_S, json=body).json()
        elapsed = time.perf_counter() - start
        tokens = reply["usage"]["completion_tokens"]
        if tokens >= _RATE_PROBE_MIN_TOKENS:
            rates.append(tokens / elapsed)
    return max(rates, default=None)


def _verify_turn_deadline_on_rank0(
    client_cls: type[WeightSyncClientBase], urls: list[str], max_tokens: int, request_timeout: float
) -> None:
    for url in urls:
        rate = _probe_server(client_cls, url, probe_generation_rate, None, "time a generation on")
        if rate is None:
            continue
        needed = max_tokens / rate
        logger.info(
            f"Rollout server {url}: {rate:.0f} tokens/s on one idle sequence, so a {max_tokens}-token turn takes "
            f"~{needed:.0f}s of the {request_timeout:g}s request_timeout"
        )
        advice = (
            f"A turn that runs to rollout_max_tokens={max_tokens} needs ~{needed:.0f}s at the {rate:.0f} tokens/s "
            f"one idle sequence decodes on {url}, against request_timeout={request_timeout:g}s, and a sequence amid a "
            f"rollout round decodes slower. A timed-out episode trains as a masked row, so the batch keeps only the "
            f"episodes that finished fast. Set request_timeout to at least {math.ceil(2 * needed)} (and episode_timeout "
            f"to hold (1 + max_retries) of them), or lower rollout_max_tokens."
        )
        if needed > _DEADLINE_REFUSE_MULTIPLE * request_timeout:
            raise ValueError(f"Even an idle rollout server cannot finish a full turn inside its deadline. {advice}")
        if needed > _DEADLINE_WARN_SHARE * request_timeout:
            logger.warning(advice)


def _verify_probed_sampler(
    url: str, temperature: float, cuts: list[str], temperature_applied: bool | None, nucleus_renormalized: bool | None
) -> None:
    """``cuts`` are the sampler cuts a sequence-summing consumer reads, empty where none does."""
    if temperature != 1.0:
        if temperature_applied is None:
            logger.warning(
                f"Rollout server {url}: could not verify that its logprobs carry the sampling temperature "
                f"({temperature}); the IS ratio is biased if they are raw pre-temperature values (vLLM's default)."
            )
        elif not temperature_applied:
            raise ValueError(
                f"Rollout server {url} reports RAW (pre-temperature) logprobs while the sampling temperature is "
                f"{temperature}: the IS ratio would divide the trainer's temperature-{temperature} log-probs "
                f"by temperature-1 ones, biasing every token weight. Serve vLLM with "
                f"`--logprobs-mode processed_logprobs` (the compose recipe sets it), or leave "
                f"SGLANG_RETURN_ORIGINAL_LOGPROB unset on SGLang, or sample at temperature 1.0."
            )
    if not cuts:
        return
    if nucleus_renormalized is None:
        logger.warning(
            f"Rollout server {url}: could not verify whether its logprobs are renormalized over the "
            f"sampler's cut; with {', '.join(cuts)} a renormalized reference biases every "
            f"sequence-summed log-ratio (geometric band, OPSM, sequence-level IS)."
        )
    elif nucleus_renormalized:
        raise ValueError(
            f"Rollout server {url} reports logprobs renormalized over the sampler's cut while "
            f"{', '.join(cuts)} and the per-token log-ratios are summed over each sequence: every "
            f"uncertain position is lifted by the mass the cut kept, so the trajectory geometric band and "
            f"OPSM's per-trajectory mean log-ratio read the sum as drift and a sequence-level vLLM IS ratio "
            f"collapses toward 0 (sequence_mask only zeroes ratios ABOVE the cap, so the run stalls "
            f"silently). Sample with every cut off — top_p: 1.0, top_k: 0, min_p: 0.0 (rollout_top_p: 1.0, "
            f"rollout_top_k: -1, rollout_min_p: 0.0 on the environmental arm) — or {_PER_TOKEN_RATIO_REMEDY}."
        )


def _verify_sampler_logprob_reference_on_rank0(
    client_cls: type[WeightSyncClientBase],
    urls: list[str],
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    repetition_penalty: float,
    sequence_ratio_active: bool,
) -> None:
    if sequence_ratio_active and repetition_penalty != 1.0:
        raise ValueError(
            f"repetition_penalty={repetition_penalty} while the per-token log-ratios are summed over each "
            f"sequence: both engines' sampling logprobs carry the penalty and the trainer's recomputed ones do "
            f"not, so every penalized position reads as drift in the trajectory geometric band and OPSM, and a "
            f"sequence-level vLLM IS ratio collapses. Sample with repetition_penalty: 1.0 "
            f"(rollout_repetition_penalty: 1.0 on the environmental arm), or {_PER_TOKEN_RATIO_REMEDY}."
        )
    # A renormalizing cut biases only a consumer that sums the per-token log-ratios over a sequence.
    cuts = [
        f"{name}={value}"
        for name, value, on in (
            ("top_p", top_p, top_p < 1.0),
            ("top_k", top_k, top_k > 0),
            ("min_p", min_p, min_p > 0),
        )
        if on and sequence_ratio_active
    ]
    if temperature == 1.0 and not cuts:
        return
    # Each probe request moves one knob from the identity sampler, so every other filter goes out off.
    probe = partial(probe_sampler_logprob_semantics, **SAMPLER_FILTERS_OFF)
    readings = _probe_servers(client_cls, urls, probe, (None, None), "probe the sampler-logprob semantics of")
    for url, semantics in zip(urls, readings, strict=True):
        _verify_probed_sampler(url, temperature, cuts, *semantics)


def _probe_prompt_logprobs(client: WeightSyncClientBase, token_ids: list[int]) -> tuple[float, float, int]:
    """``(mean NLL, gap, length)``: the largest per-position gap to a prefix scored alone, over the positions the whole
    scores above :data:`_PROMPT_LOGPROB_CONFIDENT` (infinite for a non-finite log-prob)."""
    anchor, rest = token_ids[:1], token_ids[1:]
    score = partial(client.score_completion_logprobs, anchor, timeout=_PROBE_TIMEOUT_S)
    whole = score(rest)
    divergences = []
    # Each prefix prefills as a captured graph. One without a confident position adds no gap, so a whole that scores
    # none (itself garbage under a raised capture range) is left to the mean-NLL bound.
    for length in (8, 64, 128, 256, 448):
        pairs = list(zip(score(rest[: length - 1]), whole[: length - 1], strict=True))
        gaps = [abs(a - b) for a, b in pairs if b > _PROMPT_LOGPROB_CONFIDENT]
        finite = all(math.isfinite(a) and math.isfinite(b) for a, b in pairs)
        divergences.append((max(gaps, default=0.0) if finite else math.inf, length))
    gap, length = max(divergences)
    return -sum(whole) / len(whole), gap, length


def counting_probe_token_ids(tokenizer) -> list[int]:
    """A counting sequence cut past vLLM's CUDA-graph capture range (512 tokens), so a server prefills it eagerly."""
    counting = " ".join(str(n) for n in range(2048))
    return resolve_tokenizer(tokenizer)(counting)["input_ids"][:1100]


def _verify_engine_prompt_logprobs_on_rank0(
    client_cls: type[WeightSyncClientBase], urls: list[str], tokenizer
) -> None:
    token_ids = counting_probe_token_ids(tokenizer)
    probe = partial(_probe_prompt_logprobs, token_ids=token_ids)
    results = _probe_servers(client_cls, urls, probe, None, "probe the prompt log-probs of")
    for url, result in zip(urls, results, strict=True):
        if result is None:
            continue
        mean_nll, gap, length = result
        # Negated so a NaN mean, for which every comparison is False, is refused too.
        if not (mean_nll <= _PROMPT_LOGPROB_PROBE_MAX_MEAN_NLL and gap <= _PROMPT_LOGPROB_TOLERANCE_NATS):
            raise ValueError(
                f"Rollout server {url} returns prompt log-probs that do not follow from the tokens: a "
                f"{len(token_ids)}-token counting probe scored whole averages {mean_nll:.2f} nats per token (bound "
                f"{_PROMPT_LOGPROB_PROBE_MAX_MEAN_NLL}), and its first {length} tokens scored alone differ from the "
                f"same positions, where the whole scores above {_PROMPT_LOGPROB_CONFIDENT} log-prob, by up to "
                f"{gap:.2f} nats (tolerance {_PROMPT_LOGPROB_TOLERANCE_NATS}), so "
                f"isr_engine_reference would compare the sampling log-probs against garbage. The known cause is "
                f"vLLM's V1 model runner with speculative decoding (MTP): the drafter's CUDA graph overwrites the "
                f"hidden states the prompt log-probs are read from whenever the prefill runs as a graph "
                f"(vllm-project/vllm#53488). Serve vLLM from an image Dockerfile.vllm builds, whose build asserts "
                f"Model Runner V2 is the engine's runner, turn speculative decoding off, or set "
                f"isr_engine_reference: false."
            )
        logger.info(
            f"Rollout server {url}: prompt log-probs follow from the tokens (probe mean NLL {mean_nll:.3f}, "
            f"largest prefix gap {gap:.3f} nats at confident positions)"
        )


def _wait_then_check(
    check: Callable[..., None],
    client_cls: type[WeightSyncClientBase],
    urls: list[str],
    connection_timeout: float,
    *args,
) -> None:
    def wait_for(url: str) -> None:
        # Building the client polls its liveness route, raising ConnectionError past the deadline. A server held by a
        # dead trainer's pause still answers it, and each probe would wait out its timeout and pass unread.
        client = client_cls(base_url=url, connection_timeout=connection_timeout, retry_policy=_PROBE_RETRY)
        try:
            client.probe_generation()
        finally:
            client.close_http_session()

    _across_servers(wait_for, urls)
    check(client_cls, urls, *args)


def _on_rank0(check: Callable[..., None], backend: str, urls: list[str], connection_timeout: float, *args) -> None:
    """COLLECTIVE over the c10d store, as rank 0 may wait on loading servers for longer than the NCCL watchdog allows.
    The backend is resolved on every rank, since a rank-0-only raise there would strand the peers in the verdict."""
    client_cls = resolve_weight_sync_client(backend)
    step = partial(_wait_then_check, check, client_cls, urls, connection_timeout, *args)
    store_run_on_rank0_raising_everywhere(f"preflight/{check.__name__}", step, refusal_text, ValueError)


def verify_context_window(
    urls: list[str],
    single_turn_tokens: int,
    full_trajectory_tokens: int | None = None,
    *,
    backend: str,
    connection_timeout: float,
) -> None:
    """COLLECTIVE. Refuses a window that cannot hold ``single_turn_tokens``; a ``full_trajectory_tokens`` worst case
    past it only warns."""
    _on_rank0(
        _verify_context_window_on_rank0, backend, urls, connection_timeout, single_turn_tokens, full_trajectory_tokens
    )


def verify_turn_deadline(
    urls: list[str], max_tokens: int, request_timeout: float, *, backend: str, connection_timeout: float
) -> None:
    """COLLECTIVE. Times a short generation on each server and refuses a ``max_tokens`` turn that could not finish
    inside ``request_timeout`` even at that idle rate; warns where a loaded server would miss it."""
    _on_rank0(_verify_turn_deadline_on_rank0, backend, urls, connection_timeout, max_tokens, request_timeout)


def verify_adapter_servers(
    urls: list[str], needs: AdapterRequirements, *, backend: str, connection_timeout: float
) -> None:
    """COLLECTIVE. Refuses a server whose launch flags cannot hold the adapters the run loads."""
    _on_rank0(_verify_adapter_servers_on_rank0, backend, urls, connection_timeout, needs)


def verify_server_flags(
    urls: list[str], needs: ServerRequirements, *, backend: str, connection_timeout: float
) -> None:
    """COLLECTIVE. Refuses a server off the toolkit's image or launched with a flag the run's sync or log-probs need,
    each silently wrong otherwise."""
    _on_rank0(_verify_server_flags_on_rank0, backend, urls, connection_timeout, needs)


def verify_group_servers(urls: list[str], *, backend: str, connection_timeout: float) -> None:
    """COLLECTIVE. Refuses servers of one weight-sync group that serve different models or MoE backends."""
    _on_rank0(_verify_group_servers_on_rank0, backend, urls, connection_timeout)


def verify_server_chat_template(
    urls: list[str],
    trainer_prompt_ids: Callable[[Any], list[int]],
    messages: list[dict],
    efforts: list,
    rollout: RolloutConfig,
    *,
    connection_timeout: float,
) -> None:
    """COLLECTIVE. Refuses a server whose chat template ignores the level the run draws, which rows on the engine's
    prompt ids would never show. With thinking off it also refuses a server whose render differs at any contract, that
    does not answer the probe, or whose reply carries no prompt ids; with it on, a differing first render only warns
    and an unanswered probe is skipped. A trainer template that cannot render the probe warns and skips it either way.
    ``messages`` carry no tools, as a client-side schema render drifts on correct setups, and with thinking on an engine
    derives toggles the trainer's render lacks. ``efforts`` are the two contracts compared, ``None`` for no level."""
    probe_config = replace(
        rollout, capture_token_ids=True, capture_routed_experts=False, max_tokens=1, max_thinking_tokens=None
    )
    _on_rank0(
        _verify_server_chat_template_on_rank0,
        rollout.backend,
        urls,
        connection_timeout,
        trainer_prompt_ids,
        messages,
        efforts,
        probe_config,
    )


def verify_sampler_logprob_reference(
    urls: list[str],
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    repetition_penalty: float,
    sequence_ratio_active: bool,
    backend: str,
    connection_timeout: float,
) -> None:
    """COLLECTIVE. Raw logprobs tilt every weight to π^T / π^1 while the ratio reads ≈ 1. A reference renormalized over
    a sampler cut lifts every uncertain position, which a sequence-summing consumer reads as drift; so does a
    ``repetition_penalty`` other than 1."""
    _on_rank0(
        _verify_sampler_logprob_reference_on_rank0,
        backend,
        urls,
        connection_timeout,
        temperature,
        top_p,
        top_k,
        min_p,
        repetition_penalty,
        sequence_ratio_active,
    )


def verify_engine_prompt_logprobs(urls: list[str], tokenizer, *, backend: str, connection_timeout: float) -> None:
    """COLLECTIVE. Scores a counting sequence that prefills eagerly, then prefixes at captured-graph lengths, and
    compares the shared positions the whole scores confidently."""
    _on_rank0(_verify_engine_prompt_logprobs_on_rank0, backend, urls, connection_timeout, tokenizer)
