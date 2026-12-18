"""Generation and retry configuration for rollout collection, and the tokenizer and chat-template checks it rests on.
Free of Ray and rollout-engine imports: ``AsyncRolloutConfig`` builds one and the actors receive it pickled."""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from jinja2 import TemplateError

from halo.env import DEFAULT_NCCL_TIMEOUT_MINUTES
from halo.environments.episodes.messages import REASONING_KEYS

logger = logging.getLogger(__name__)

# The rollout engines a run selects between; a weight-sync client's ``BACKEND_KEY`` carries the same values.
RolloutBackend = Literal["vllm", "sglang"]
VLLM_BACKEND, SGLANG_BACKEND = get_args(RolloutBackend)

# The sampling filters' off values by RolloutConfig field, sent on every request: both engines fill an omitted
# one from the model's generation_config.json. -1 is the top_k off value both accept (SGLang refuses 0).
SAMPLER_FILTERS_OFF = {"top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}
# The sampler whose reported log-probs are the raw model distribution's: every filter off, temperature and top-p 1.
IDENTITY_SAMPLER = {"temperature": 1.0, "top_p": 1.0, **SAMPLER_FILTERS_OFF}

ReasoningEffortChoice = Literal["low", "medium", "high", "random"]
RANDOM_REASONING_EFFORT = "random"
VALID_REASONING_EFFORTS = tuple(level for level in get_args(ReasoningEffortChoice) if level != RANDOM_REASONING_EFFORT)
# The chat-template variable that closes the reasoning block (rollout_thinking: false writes it as False).
ENABLE_THINKING = "enable_thinking"
# The chat-template variable that renders no reasoning block on a turn carrying none, where the template reads it.
PRESERVE_THINKING = "preserve_thinking"
# Example end strings of the families' reasoning parsers, for the knob's help and its refusal.
REASONING_END_TOKEN_EXAMPLES = (
    "Qwen3.x '</think>', Gemma 4 '<channel|>', Inkling 2 '<|end_message|>', "
    "gpt-oss '<|end|><|start|>assistant<|channel|>final<|message|>'"
)


@dataclass
class RolloutConfig:
    """Its defaults are the ones ``AsyncRolloutConfig``, the validated YAML surface, reads for the fields it mirrors;
    fields that config derives default to their off state."""

    backend: RolloutBackend = VLLM_BACKEND
    """Rollout engine; SGLang drops unknown request keys, so the payload builder gates the vLLM-only fields on it."""
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = SAMPLER_FILTERS_OFF["top_k"]
    min_p: float = SAMPLER_FILTERS_OFF["min_p"]
    repetition_penalty: float = SAMPLER_FILTERS_OFF["repetition_penalty"]
    max_tokens: int = 32768
    """Max tokens per single-turn generation."""
    max_episode_tokens: int | None = None
    """The most tokens one episode may sample over all its turns; None = only the per-turn caps and max_turns."""
    max_thinking_tokens: int | None = None
    """Per-turn reasoning-token cap (vLLM ``thinking_token_budget``), the same at every effort level; None =
    ``max_tokens`` less ``max_answer_tokens`` caps it where that is set, else nothing does."""
    max_answer_tokens: int | None = None
    """The most a turn may generate past its reasoning cap; None = ``max_tokens`` alone bounds the turn."""
    reasoning_end_token_id: int | None = None
    """The id closing reasoning, resolved from ``rollout_reasoning_end_token`` by the caller owning the tokenizer:
    the per-turn reasoning count ``episode/thinking_cap_turns`` reads ends at it. None = no count."""
    capture_token_ids: bool = False
    """Capture the sampled token ids and the engine's rendered prompt ids, so training uses what the server rendered
    and the model emitted. Off in a hand-built config; ``get_rollout_config`` derives it from
    ``train_on_sampled_tokens``."""
    capture_candidate_logprobs: int = 0
    """Candidate log-probs requested per generated token (score centering's ``K``) on SGLang; 0 = none. Needs
    ``capture_token_ids``, which the candidates align with."""
    capture_routed_experts: bool = False
    """Capture the engine's per-token MoE routing (the raw ``routed_experts`` payload) for R3 routing replay; needs
    ``--enable-return-routed-experts`` and the triton MoE backend the weight sync also needs."""
    stop_token_ids: list[int] | None = None
    """Token ids that end a turn: the model's tool-call terminator, without which a non-eos terminator lets the model
    play the whole episode in one turn."""
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    """Chat-template variables sent with every request; never the per-episode effort level."""
    model_name: str | None = None
    """Model name for /v1/chat/completions; the server's loaded model when omitted."""
    request_timeout: float = 120.0
    """HTTP timeout per request in seconds of engine-serving time: a weight-sync pause is credited back."""
    episode_timeout: float = DEFAULT_NCCL_TIMEOUT_MINUTES * 60 * 2 / 3
    """Deadline for one episode in seconds of engine-serving time. Two thirds of the default NCCL watchdog, so a
    straggler episode is cancelled before its peers' per-step collective aborts."""
    max_retries: int = 3
    """Max retry attempts for a transient engine failure."""
    retry_base_wait: float = 1.0
    """Base wait time in seconds for exponential backoff."""

    @property
    def thinking(self) -> bool:
        """Whether the policy opens a reasoning block: off where the run's template variables close it."""
        return self.chat_template_kwargs.get(ENABLE_THINKING) is not False


def verify_template_closes_thinking(tokenizer, template_kwargs: Mapping[str, Any]) -> None:
    """The chat-template check of ``rollout_thinking: false``. Raises when the template renders the same generation
    prompt with ``enable_thinking`` false and true: it ignores the switch, so whether the policy reasons is the
    template's fixed choice. A template that opens the block anyway gets reasoning written into the visible message on
    vLLM, whose parser then reads the turn as content."""
    messages = [{"role": "user", "content": "Probe."}]

    def generation_prompt(enable_thinking: bool) -> str:
        kwargs = {**template_kwargs, ENABLE_THINKING: enable_thinking}
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)

    if generation_prompt(False) == generation_prompt(True):
        raise ValueError(
            "rollout_thinking: false needs a chat template that closes the reasoning block on enable_thinking: false, "
            "and this one renders the same generation prompt either way. Set chat_template: to one that reads the "
            "switch (such as jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja) and serve the same file, or set "
            "rollout_thinking: true."
        )


def verify_template_carries_reasoning(tokenizer, template_kwargs: Mapping[str, Any]) -> None:
    """The chat-template check of ``carry_reasoning``. Raises when the template drops the reasoning of the last
    assistant turn of a tool loop, the one the environment carries into the next turn's prompt: the carry would reach
    neither the engine nor the trainer's renders."""
    reasoning = "Carried probe reasoning."
    call = {"id": "probe", "type": "function", "function": {"name": "probe", "arguments": {}}}
    messages = [
        {"role": "user", "content": "Probe."},
        {"role": "assistant", "content": "", "tool_calls": [call], **dict.fromkeys(REASONING_KEYS, reasoning)},
        {"role": "tool", "content": "Probe.", "tool_call_id": "probe"},
    ]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template_kwargs)
    if reasoning not in rendered:
        raise ValueError(
            "carry_reasoning: true carries the last turn's reasoning into the next prompt, but the chat template drops "
            "the reasoning of a tool-calling turn, so nothing would be carried. Set chat_template: to one that renders "
            "it (the family's jinja-templates/<family>/*-reasoning-effort.jinja) and serve the same file, or set "
            "carry_reasoning: false."
        )


def verify_template_reads_preserve_thinking(tokenizer, template_kwargs: Mapping[str, Any]) -> None:
    """The chat-template check of a run setting ``preserve_thinking``. Raises when the template renders alike with and
    without it a tool loop holding each turn the setting can act on (one carrying reasoning and one carrying none,
    before the last user turn and after it): the setting changes nothing, so the history the run meant to change
    stays as the template renders it."""

    def turn(index: int, **reasoning) -> list[dict]:
        call = {"id": f"probe{index}", "type": "function", "function": {"name": "probe", "arguments": {}}}
        return [
            {"role": "assistant", "content": "Probe.", "tool_calls": [call], **reasoning},
            {"role": "tool", "content": "Probe.", "tool_call_id": f"probe{index}"},
        ]

    carried = dict.fromkeys(REASONING_KEYS, "Probe reasoning.")
    messages = [
        {"role": "system", "content": "Probe."},
        {"role": "user", "content": "Probe."},
        *turn(0, **carried),
        *turn(1),
        {"role": "user", "content": "Probe."},
        *turn(2, **carried),
        *turn(3),
    ]
    unset = {key: value for key, value in template_kwargs.items() if key != PRESERVE_THINKING}

    def render(kwargs: Mapping[str, Any]) -> str:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)

    if render(template_kwargs) == render(unset):
        raise ValueError(
            f"rollout_chat_template_kwargs sets {PRESERVE_THINKING}: {template_kwargs[PRESERVE_THINKING]!r}, which the "
            f"chat template renders alike with and without, so it changes nothing. Drop it, or set chat_template: to a "
            f"template that reads it (the family's jinja-templates/<family>/*-reasoning-effort.jinja) and serve the "
            f"same file."
        )


def verify_template_states_effort(
    tokenizer, template_kwargs: Mapping[str, Any], levels: Sequence[str | None], row_levels: Sequence[str] = ()
) -> None:
    """The chat-template check of the reasoning effort levels a run's episodes bind: ``levels`` the environment draws,
    ``row_levels`` the dataset's rows set. Raises when the template refuses one, naming ``rollout_thinking: false``
    where the template takes the level with thinking on, and when it renders the same generation prompt at two of them,
    since the policy would never learn which of their contracts (budgets, prices) its episode runs under."""
    messages = [{"role": "system", "content": "Probe."}, {"role": "user", "content": "Probe."}]
    bound = tuple(dict.fromkeys((*levels, *row_levels)))

    def generation_prompt(level: str | None, kwargs: Mapping[str, Any]) -> str:
        effort = {} if level is None else {"reasoning_effort": level}
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **{**kwargs, **effort}
        )

    def takes_with_thinking_on(level: str | None) -> bool:
        try:
            generation_prompt(level, {key: value for key, value in template_kwargs.items() if key != ENABLE_THINKING})
        except TemplateError:
            return False
        return True

    prompts = set()
    for level in bound:
        try:
            prompts.add(generation_prompt(level, template_kwargs))
        except TemplateError as exc:
            if template_kwargs.get(ENABLE_THINKING) is False and takes_with_thinking_on(level):
                raise ValueError(
                    f"the chat template takes reasoning_effort={level!r} with thinking on and refuses it with "
                    f"enable_thinking: false, which rollout_thinking: false sends, so every episode at that level "
                    f"would fail. Leave the environment's reasoning_effort unset and the dataset's reasoning_effort "
                    f"cells null, or set rollout_thinking: true."
                ) from exc
            remedy = (
                "a level this run's episodes draw, so every episode drawing it would fail. Set the environment's "
                "reasoning_effort to a level the template takes"
                if level in levels
                else "a level the dataset's reasoning_effort cells set, so every episode of those rows would fail. Set "
                "those cells to a level the template takes"
            )
            raise ValueError(
                f"the chat template refuses reasoning_effort={level!r}, {remedy}, or set chat_template: to one that "
                f"takes every level."
            ) from exc
    if len(prompts) < len(bound):
        from_rows = not set(bound) <= set(levels)
        raise ValueError(
            f"{'the environment and the rows set' if from_rows else 'the environment draws'} reasoning_effort among "
            f"{list(bound)}, but the chat template renders the same generation prompt at two of them, so the policy is "
            f"never told which level's contract its episode runs under. Set chat_template: to a template that states "
            f"the level (a jinja-templates/<family>/*-reasoning-effort.jinja file) with force_chat_template: true and "
            f"serve the same file, or set reasoning_effort to one level"
            + (" and the dataset's reasoning_effort cells to that level or null." if from_rows else ".")
        )


def resolve_rollout_stop_token_ids(tokenizer, names: list[str]) -> list[int] | None:
    """Every name must resolve, since a dropped terminator runs the turn past the call it ends."""
    if not names:
        return None
    unk = getattr(tokenizer, "unk_token_id", None)
    ids = {name: tokenizer.convert_tokens_to_ids(name) for name in names}
    unresolved = [name for name, tid in ids.items() if tid is None or tid == unk]
    if unresolved:
        raise ValueError(
            f"rollout_stop_tokens {unresolved} are not tokens of "
            f"{getattr(tokenizer, 'name_or_path', 'the tokenizer')!r}, so no turn would stop where the config "
            "says. Check the spellings against its special tokens, or drop them."
        )
    return list(ids.values())


def resolve_reasoning_end_ids(tokenizer, marker: str) -> tuple[int, ...]:
    """Encoded without special tokens, as vLLM forces its parser's end string; an encoding holding none of the
    tokenizer's added tokens is a marker this model does not write, and raises."""
    ids = tuple(tokenizer.encode(marker, add_special_tokens=False))
    if not set(ids) & set(tokenizer.added_tokens_decoder):
        raise ValueError(
            f"rollout_reasoning_end_token {marker!r} is not a reasoning marker of this tokenizer: it encodes to "
            f"{list(ids)}, none of them one of its added tokens. Name the end string the server's reasoning "
            f"parser forces ({REASONING_END_TOKEN_EXAMPLES})."
        )
    return ids


def find_reasoning_end_ids(
    tokenizer, marker: str, *, logger: logging.Logger | None = logger
) -> tuple[int, ...] | None:
    """``None`` for a marker this tokenizer does not write, warned unless ``logger`` is ``None``; a turn's reasoning
    then goes uncounted."""
    try:
        return resolve_reasoning_end_ids(tokenizer, marker)
    except ValueError as e:
        if logger is not None:
            logger.warning("%s A turn's reasoning goes uncounted.", e)
        return None


def resolve_reasoning_end_token_id(reasoning_end_ids: tuple[int, ...] | None) -> int | None:
    """``None`` without the ids or for a marker of several tokens (gpt-oss's final-channel opener)."""
    return reasoning_end_ids[0] if reasoning_end_ids is not None and len(reasoning_end_ids) == 1 else None
