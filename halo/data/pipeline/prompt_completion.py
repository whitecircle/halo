"""One prompt and its completions, rendered and tokenized the same way wherever a trainer stores them as text."""

import os
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from transformers import PreTrainedTokenizerBase

from halo.data.chat_render import lacks_emitted_bos
from halo.data.turn_markers import lacks_terminator
from halo.models.introspection.context_window import is_bounded_length


def _unsplittable_completion(
    prompt_messages: list[dict[str, Any]], field: str, prompt_text: str, full_text: str
) -> ValueError:
    """The refusal of a completion whose full render ``full_text`` does not start with ``prompt_text``: the text where
    the two renders part, and the cause where the prompt ends in an assistant turn."""
    parted = len(os.path.commonprefix([prompt_text, full_text]))
    start, end = max(0, parted - 40), parted + 60
    message = (
        f"The chat template's render of the prompt and its '{field}' messages does not start with its render of the "
        f"prompt alone, so the '{field}' text cannot be split off. Where the two part, the prompt alone renders "
        f"{prompt_text[start:end]!r} and the whole conversation {full_text[start:end]!r}."
    )
    if prompt_messages and prompt_messages[-1].get("role") == "assistant":
        # A template may open only the last assistant turn with an empty reasoning block, as its generation prompt
        # opened that turn.
        return ValueError(
            f"{message} The prompt ends in an assistant turn, which the template renders one way as the "
            f"conversation's last turn and another with the '{field}' messages after it, even under the turns_follow "
            "variable the prompt's render sets. Pin a chat_template that renders that turn as history under "
            "turns_follow, or end the prompt at the user or tool turn before that assistant turn and open every "
            "completion with it."
        )
    return ValueError(
        f"{message} Pin a chat_template that renders the prompt's turns alike with and without turns after them."
    )


def render_prompt_completions(
    render: Callable[..., str],
    prompt_messages: list[dict[str, Any]],
    completions: Iterable[tuple[str, list[dict[str, Any]]]],
) -> tuple[str, list[str]]:
    """``render(prompt_messages, turns_follow=True)``, and each completion as ``render(prompt + completion)`` minus that
    prefix; raises where a full render does not start with the prompt's. ``turns_follow`` tells a template that turns
    follow the prompt, so it can render the prompt's last turn as the history it is in the full render. A completion
    never renders alone: strict templates (Qwen3.5) refuse assistant-only lists, and a BOS-emitting template would put a
    BOS mid-sequence."""
    prompt_text = render(prompt_messages, turns_follow=True)
    completion_texts = []
    for field, messages in completions:
        full_text = render(prompt_messages + messages)
        if not full_text.startswith(prompt_text):
            raise _unsplittable_completion(prompt_messages, field, prompt_text, full_text)
        completion_texts.append(full_text[len(prompt_text) :])
    return prompt_text, completion_texts


def _split_jointly(
    prompt: str, completions: Sequence[str], tokenizer: PreTrainedTokenizerBase
) -> tuple[list[int], int, list[list[int]]]:
    """Each ``prompt + completion`` tokenized whole and split at one prompt length, one token earlier when a token
    merged across the boundary, so a pair conditions on one prompt. Returns prompt ids, moved count, completion ids."""
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = [tokenizer(prompt + text, add_special_tokens=False)["input_ids"] for text in completions]
    split = len(prompt_ids)
    if any(ids[:split] != prompt_ids for ids in full_ids):
        split -= 1  # a non-merging side still matches the prompt up to here
    return prompt_ids[:split], len(prompt_ids) - split, [ids[split:] for ids in full_ids]


def _close_completions(
    completion_ids: list[list[int]],
    tokenizer: PreTrainedTokenizerBase,
    eos_token_ids: frozenset[int],
    max_completion_length: int | None,
) -> list[list[int]]:
    """EOS closes a terminator-less completion before the cut: an EOS where the text went on would teach a stop."""
    eos = [tokenizer.eos_token_id]
    closed = [ids + eos if lacks_terminator(ids, tokenizer, eos_token_ids) else ids for ids in completion_ids]
    if not is_bounded_length(max_completion_length):
        return closed
    return [ids[:max_completion_length] for ids in closed]


def tokenize_prompt_completions(
    prompt: str,
    completions: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    truncation_mode: str,
    joint_boundary: bool,
    eos_token_ids: frozenset[int],
) -> tuple[list[int], list[list[int]]]:
    """Token ids under the two budgets (unset or non-positive = no cap). ``joint_boundary`` splits at one prompt
    length; otherwise each completion tokenizes alone, as a stored rollout was sampled. BOS goes where the
    post-processor would emit one, before the prompt is cut by ``truncation_mode``."""
    if joint_boundary:
        prompt_ids, _, completion_ids = _split_jointly(prompt, completions, tokenizer)
        completion_ids = _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length)
    else:
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        completion_ids = tokenize_completions_alone(
            completions, tokenizer, max_completion_length=max_completion_length, eos_token_ids=eos_token_ids
        )

    if lacks_emitted_bos(prompt_ids, tokenizer):
        prompt_ids = [tokenizer.bos_token_id] + prompt_ids
    if is_bounded_length(max_prompt_length):
        keep_start = truncation_mode == "keep_start"
        prompt_ids = prompt_ids[:max_prompt_length] if keep_start else prompt_ids[-max_prompt_length:]
    return prompt_ids, completion_ids


def tokenize_completions_alone(
    completions: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_completion_length: int | None,
    eos_token_ids: frozenset[int],
) -> list[list[int]]:
    """Each completion tokenized on its own, as a stored rollout was sampled, then closed and cut to the budget."""
    # Tokenizer-side, so truncation_side holds, and only under a real cap: HF cuts `max_length=None` at its max.
    completion_cap = max_completion_length if is_bounded_length(max_completion_length) else None
    completion_ids = [
        tokenizer(text, truncation=completion_cap is not None, max_length=completion_cap, add_special_tokens=False)[
            "input_ids"
        ]
        for text in completions
    ]
    return _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length)


def tokenize_completions_jointly(
    prompt: str,
    completions: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_completion_length: int | None,
    eos_token_ids: frozenset[int],
) -> tuple[list[list[int]], int]:
    """For a prompt tokenized elsewhere (a VLM processor expands images at collation): the completion ids and how many
    of the prompt's last tokens moved into them, which that prompt must end without or the sequence repeats them."""
    _, overlap, completion_ids = _split_jointly(prompt, completions, tokenizer)
    return _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length), overlap
