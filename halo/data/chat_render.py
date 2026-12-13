"""Chat-template rendering and the tokenization of rendered text, with probe-based special-token ownership."""

import json
import logging
import os
import unicodedata
import weakref
from dataclasses import dataclass
from typing import Any

from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase, ProcessorMixin
from transformers.utils.chat_template_utils import _get_template_variables

from halo.data.conversation import (
    chat_template_kwargs,
    fold_system_into_conversation,
    has_wire_form_arguments,
    parse_tool_call_arguments,
    reject_image_content,
    resolve_row_tools,
)
from halo.data.turn_markers import lacks_terminator
from halo.log import warn_once
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Weak: a dropped tokenizer must not be kept alive.
_tokenizer_specials_cache: "weakref.WeakKeyDictionary[Any, _TokenizerSpecials]" = weakref.WeakKeyDictionary()
# Each probe's result beside the text of the template it was probed on, as a run sets its template on a loaded
# tokenizer.
_wire_form_support_cache: "weakref.WeakKeyDictionary[Any, tuple[str, dict[bool, bool]]]" = weakref.WeakKeyDictionary()
_string_content_cache: "weakref.WeakKeyDictionary[Any, tuple[str, dict[str, bool]]]" = weakref.WeakKeyDictionary()
_turn_closer_cache: "weakref.WeakKeyDictionary[Any, tuple[str, dict[tuple, int | None]]]" = weakref.WeakKeyDictionary()
# The chat templates already warned about, by text.
_warned_generation_prompt_gaps: set[str] = set()


def _strip_leading_bos(text: str, tokenizer: PreTrainedTokenizer) -> str:
    if tokenizer.bos_token and text.startswith(tokenizer.bos_token):
        return text[len(tokenizer.bos_token) :]
    return text


@dataclass(frozen=True)
class _TokenizerSpecials:
    """What ``add_special_tokens=True`` adds around plain text; ``trailing_special_text`` decodes
    ``trailing_special_ids``."""

    adds_leading_bos: bool
    trailing_special_ids: tuple[int, ...]
    trailing_special_text: str = ""


def probe_tokenizer_specials(tokenizer: PreTrainedTokenizer) -> _TokenizerSpecials:
    """Probed once per tokenizer on the empty string: a leading ``bos_token_id`` means the post-processor owns BOS, the
    rest is the suffix. ``tokenizer.bos_token`` alone misleads: gpt-oss/Bailing name a BOS their post-processor never
    emits, and Zaya's appends ``<|im_end|>`` instead of prepending one."""
    cached = _tokenizer_specials_cache.get(tokenizer)
    if cached is not None:
        return cached
    ids = list(tokenizer("", add_special_tokens=True)["input_ids"])
    bos_id = getattr(tokenizer, "bos_token_id", None)
    adds_leading_bos = bool(ids) and bos_id is not None and ids[0] == bos_id
    trailing = tuple(ids[1:] if adds_leading_bos else ids)
    specials = _TokenizerSpecials(
        adds_leading_bos=adds_leading_bos,
        trailing_special_ids=trailing,
        trailing_special_text=tokenizer.decode(list(trailing)) if trailing else "",
    )
    _tokenizer_specials_cache[tokenizer] = specials
    return specials


def lacks_emitted_bos(ids: list[int], tokenizer: PreTrainedTokenizer) -> bool:
    """Whether ``ids`` lack the BOS the post-processor emits; prepending a nominal BOS it never emits would train on a
    token the policy never sees."""
    bos_id = tokenizer.bos_token_id
    return (
        bos_id is not None and probe_tokenizer_specials(tokenizer).adds_leading_bos and (not ids or ids[0] != bos_id)
    )


def _render_terminator_survived(encoded: Any, tokenizer: PreTrainedTokenizer, specials: _TokenizerSpecials) -> bool:
    """Whether the render's own terminator sits just before the appended copy, at most whitespace apart, which makes
    that copy a duplicate. Length cannot decide it: a render filling ``max_length`` measures the same as a cut one."""
    ids = encoded["input_ids"]
    n = len(specials.trailing_special_ids)
    end = len(ids) - n
    while end >= n:
        if tuple(ids[end - n : end]) == specials.trailing_special_ids:
            return True
        if tokenizer.decode(ids[end - 1 : end]).strip():
            return False  # a content token sits here, so the render's terminator did not survive
        end -= 1  # template whitespace between the terminator and the appended copy
    return False


def _strip_trailing_special_ids(encoded: Any, trailing_special_ids: tuple[int, ...]) -> None:
    """In place, on every list column as long as ``input_ids``."""
    ids = encoded["input_ids"]
    n_trailing = len(trailing_special_ids)
    orig_len = len(ids)
    if orig_len < n_trailing or tuple(ids[-n_trailing:]) != trailing_special_ids:
        return  # truncation already cut the suffix
    keep = orig_len - n_trailing
    for key in list(encoded.keys()):
        value = encoded[key]
        if isinstance(value, list) and len(value) == orig_len:
            encoded[key] = value[:keep]


def _template_probe_results(cache: weakref.WeakKeyDictionary, owner: Any) -> dict:
    """``owner``'s probe results in ``cache`` under its current chat template, emptied when the template changed."""
    template = str(getattr(owner, "chat_template", None))
    cached = cache.get(owner)
    if cached is None or cached[0] != template:
        cached = cache[owner] = (template, {})
    return cached[1]


def _render_probe(
    template_owner: Any, conversation: list[dict[str, Any]], *, with_tools: bool, add_generation_prompt: bool = False
) -> str | None:
    """``conversation`` as the chat template of ``template_owner`` writes it, declaring the probe tool under
    ``with_tools`` and followed by the generation prompt under ``add_generation_prompt``; ``None`` where the template
    raises."""
    tool = {
        "type": "function",
        "function": {
            "name": "probe",
            "description": "Probe.",
            "parameters": {
                "type": "object",
                "properties": {"value": {"type": "string", "description": "Probe."}},
                "required": ["value"],
            },
        },
    }
    try:
        return template_owner.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **({"tools": [tool]} if with_tools else {}),
        )
    except Exception as exc:  # a template's own raise on a turn it does not render
        logger.debug(f"Chat-template probe render failed: {exc}")
        return None


def _probe_tool_round(arguments: Any) -> list[dict[str, Any]]:
    """An assistant turn calling the probe tool once with ``arguments``, then the tool's reply."""
    call = {"type": "function", "id": "call_0", "function": {"name": "probe", "arguments": arguments}}
    return [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_0", "content": "r"},
    ]


def render_tool_round_probe(
    template_owner: Any, arguments: Any, *, with_tools: bool, answer: str | None = "a"
) -> str | None:
    """The chat template's text for a user turn, one tool call carrying ``arguments``, its reply and the assistant's
    ``answer`` (no turn after the reply under ``None``), declaring the tool under ``with_tools``; ``None`` where it
    raises. ``template_owner`` is the tokenizer or processor whose template renders the rows."""
    conversation = [{"role": "user", "content": "q"}, *_probe_tool_round(arguments)]
    if answer is not None:
        conversation.append({"role": "assistant", "content": answer})
    return _render_probe(template_owner, conversation, with_tools=with_tools)


def render_reasoning_probe(template_owner: Any) -> str | None:
    """The chat template's text for a user turn and one reply carrying its reasoning (``reasoning_content``) beside its
    answer; ``None`` where it raises. ``template_owner`` is the tokenizer or processor whose template renders the
    rows."""
    conversation = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "t"}]
    return _render_probe(template_owner, conversation, with_tools=False)


def find_generation_prompt_gap(template_owner: Any) -> tuple[str, str] | None:
    """Where a reply the chat template of ``template_owner`` renders for training parts from the generation prompt it
    writes before that reply, for a user turn and a plain reply under the template's own defaults: the prompt's text and
    the reply's from that point. ``None`` where the reply's render starts with the prompt, or either render raises."""
    question = [{"role": "user", "content": "q"}]
    prompt = _render_probe(template_owner, question, with_tools=False, add_generation_prompt=True)
    replied = _render_probe(template_owner, [*question, {"role": "assistant", "content": "a"}], with_tools=False)
    if not isinstance(prompt, str) or not isinstance(replied, str) or replied.startswith(prompt):
        return None
    parted = len(os.path.commonprefix([prompt, replied]))
    return prompt[parted:], replied[parted:]


def warn_if_reply_misses_generation_prompt(template_owner: Any) -> None:
    """Warn, once per chat template and on global rank 0, where a reply the template renders for training does not
    start with the generation prompt it writes before one (:func:`find_generation_prompt_gap`): each trained reply
    then follows a prefix the served model never answers after. ``template_owner`` is the tokenizer or processor whose
    template renders the training rows."""
    gap = find_generation_prompt_gap(template_owner)
    if gap is not None and is_global_main_process():
        warn_once(
            logger,
            _warned_generation_prompt_gaps,
            str(getattr(template_owner, "chat_template", None)),
            "The chat template's generation prompt opens a reply with %r, but a reply it renders for training opens "
            "with %r, so every trained reply follows a prefix the model never answers after when served under the "
            "same template variables. Pin a chat_template whose rendered reply starts with its generation prompt, with "
            "force_chat_template: true over a shipped one (for Gemma 4 26B-A4B and 31B, "
            "jinja-templates/gemma4/gemma4-chat.jinja), "
            "or, where the rendered reply is the form the template takes under another value of a switch such as "
            "enable_thinking, serve the trained model under that value.",
            *gap,
        )


def supports_wire_form_arguments(tokenizer: PreTrainedTokenizer, *, with_tools: bool) -> bool:
    """Whether the chat template writes a tool call whose ``arguments`` is JSON text (the OpenAI wire form) as that
    text, or as it writes the mapping. False where it renders the mapping and raises on the text, as a template writing
    one block per argument does (Qwen3.5/3.6, Gemma 4, GLM), or re-encodes the text as a JSON string, as one applying
    ``tojson`` to it does; false too where it raises on both probes, which then tell nothing (Mistral v0.3's checks a
    call id's length): such a template takes the mapping a serving engine hands it. Probed once per tokenizer, template
    and ``with_tools``: a tokenizer holding named templates renders a conversation that declares tools with its
    ``tool_use`` one."""
    verdicts = _template_probe_results(_wire_form_support_cache, tokenizer)
    if with_tools not in verdicts:
        arguments = {"value": "1"}
        # Compact, so a template writing the text as stored is told from one writing the mapping.
        wire = json.dumps(arguments, separators=(",", ":"))
        as_text = render_tool_round_probe(tokenizer, wire, with_tools=with_tools)
        as_mapping = render_tool_round_probe(tokenizer, arguments, with_tools=with_tools)
        verdicts[with_tools] = as_text is not None and (as_mapping is None or as_text == as_mapping or wire in as_text)
    return verdicts[with_tools]


def _writes_probe_texts(template_owner: Any, conversation: list[dict[str, Any]], texts: tuple[str, ...]) -> bool:
    """Whether the chat template renders ``conversation`` with every one of ``texts`` in it."""
    rendered = _render_probe(template_owner, conversation, with_tools=False)
    return rendered is not None and all(text in rendered for text in texts)


def supports_string_content(template_owner: Any) -> bool:
    """Whether the chat template of ``template_owner`` writes a message's string content. False only where it writes
    a text part's text and not the same text as a string, as a template looping over the content with no string branch
    does (LLaVA's); one writing neither tells nothing and takes the content as given. Probed once per template."""
    verdicts = _template_probe_results(_string_content_cache, template_owner)
    if "string" not in verdicts:
        texts = ("Which shape is this?", "A probe shape.")
        as_string = [{"role": role, "content": text} for role, text in zip(("user", "assistant"), texts, strict=True)]
        as_parts = [{**message, "content": [{"type": "text", "text": message["content"]}]} for message in as_string]
        verdicts["string"] = _writes_probe_texts(template_owner, as_string, texts) or not _writes_probe_texts(
            template_owner, as_parts, texts
        )
    return verdicts["string"]


def resolve_template_conversation(tokenizer: PreTrainedTokenizer, conversation: Any, *, with_tools: bool) -> Any:
    """``conversation`` as the tokenizer's chat template takes it: wire-form tool-call arguments parsed into mappings
    where the template does not write the text as stored, which raises on arguments that are not a JSON object. A
    template that writes the text keeps the row's own spelling. ``with_tools`` is whether the render declares tools."""
    if not has_wire_form_arguments(conversation) or supports_wire_form_arguments(tokenizer, with_tools=with_tools):
        return conversation
    return parse_tool_call_arguments(conversation)


def _uses_template_variable(template_owner: Any, name: str) -> bool:
    """Whether the chat template of ``template_owner`` reads the variable ``name``, any one of its templates where it
    holds several."""
    template = getattr(template_owner, "chat_template", None)
    templates = template.values() if isinstance(template, dict) else [template]
    return any(name in _get_template_variables(text) for text in templates)


def render_chat_template(
    tokenizer: PreTrainedTokenizer,
    conversation: Any,
    *,
    add_generation_prompt: bool = False,
    turns_follow: bool = False,
    **template_kwargs,
) -> str:
    """The chat template's text for ``conversation`` under ``template_kwargs``, its tool calls' arguments as the
    template takes them (:func:`resolve_template_conversation`). ``turns_follow``, set where turns follow the
    conversation as completions follow a split prompt, reaches only a template that reads it: a processor logs every
    variable its template does not read as a stray processor kwarg. Raises ``ValueError`` naming ``chat_template``
    where neither ``tokenizer`` nor, for a processor, its tokenizer holds a template and none is passed."""
    if turns_follow and _uses_template_variable(tokenizer, "turns_follow"):
        template_kwargs["turns_follow"] = True
    conversation = resolve_template_conversation(
        tokenizer, conversation, with_tools=template_kwargs.get("tools") is not None
    )
    try:
        return tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=add_generation_prompt, **template_kwargs
        )
    except ValueError as exc:
        # A tokenizer with a render of its own (mistral-common's) holds no jinja template and raises its own errors.
        renders_itself = getattr(type(tokenizer), "apply_chat_template", None) not in (
            PreTrainedTokenizerBase.apply_chat_template,
            ProcessorMixin.apply_chat_template,
        )
        text_tokenizer = resolve_tokenizer(tokenizer)
        holds_template = any(getattr(owner, "chat_template", "") is not None for owner in (tokenizer, text_tokenizer))
        if renders_itself or holds_template or template_kwargs.get("chat_template") is not None:
            raise
        source = getattr(text_tokenizer, "name_or_path", "") or "The checkpoint"
        raise ValueError(
            f"{source} ships no chat template and chat_template is unset, so the run cannot render a conversation. "
            f"Set chat_template to a .jinja file or a template string (for a base model, the template its chat "
            f"release ships), or, for SFT on raw text, which needs no template, prepare the dataset with "
            f"prepare_dataset.py --mode text and set train_on_completions_only: false."
        ) from exc


def render_conversation(
    tokenizer: PreTrainedTokenizer,
    conversation: list[dict[str, Any]],
    row: dict[str, Any],
    *,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """Chat-template one text conversation; ``conversation`` comes apart from ``row`` because the SDPG collator builds
    its own. BOS stays as rendered: :func:`tokenize_rendered` owns the specials, and gemma-4's template emits a BOS its
    post-processor does not add."""
    reject_image_content(conversation, f"conversation_field '{conversation_field}'")
    conversation = fold_system_into_conversation(conversation, system_prompt, model_supports_system_role)
    return render_chat_template(
        tokenizer,
        conversation,
        add_generation_prompt=add_generation_prompt,
        **chat_template_kwargs(row, interleaved_thinking, tools_field, reasoning_effort_field),
    )


def render_generation_prompt(
    tokenizer: PreTrainedTokenizer,
    messages: list[dict[str, Any]],
    *,
    max_prompt_length: int | None = None,
    **template_kwargs,
) -> str | None:
    """A GRPO generation prompt, or ``None`` past ``max_prompt_length``: cutting it would remove the question the
    verifier grades. The rendered BOS is stripped only where the post-processor prepends its own."""
    reject_image_content(messages, "generation prompt")
    text = render_chat_template(tokenizer, messages, add_generation_prompt=True, **template_kwargs)
    if probe_tokenizer_specials(tokenizer).adds_leading_bos:
        text = _strip_leading_bos(text, tokenizer)
    if max_prompt_length is not None:
        # The row's own generation-prompt tokenization, so the specials it owns are counted exactly.
        tokenized = tokenize_rendered(tokenizer, text, for_generation=True, truncation=False, padding=False)
        if len(tokenized["input_ids"]) > max_prompt_length:
            return None
    return text


def _shift_offsets_past_bos(encoded: Any, bos_length: int) -> None:
    """In place: the prepended BOS takes the ``bos_length`` characters of rendered BOS text the tokenizer did not read,
    every later span moves past them."""
    offsets = encoded["offset_mapping"]
    encoded["offset_mapping"] = [(0, bos_length)] + [
        (start + bos_length, end + bos_length) for start, end in offsets[1:]
    ]


def tokenize_rendered(tokenizer: PreTrainedTokenizer, text: str, *, for_generation: bool = False, **tokenizer_kwargs):
    """Tokenize so each special appears once: a post-processor prepending BOS gets the text with its rendered BOS
    stripped, any other keeps the text verbatim and adds specials only when it appends a suffix (Zaya's EOS).
    ``for_generation`` strips the appended suffix so a prompt never ends on a terminator; a training row drops it only
    as a duplicate of a render terminator that survived truncation. An ``offset_mapping`` indexes ``text`` itself, the
    stripped BOS text spanned by the prepended BOS."""
    specials = probe_tokenizer_specials(tokenizer)
    if specials.adds_leading_bos:
        read_text = _strip_leading_bos(text, tokenizer)
        encoded = tokenizer(read_text, add_special_tokens=True, **tokenizer_kwargs)
        if "offset_mapping" in encoded and len(read_text) < len(text):
            _shift_offsets_past_bos(encoded, len(text) - len(read_text))
    else:
        add_special_tokens = bool(specials.trailing_special_ids)
        encoded = tokenizer(text, add_special_tokens=add_special_tokens, **tokenizer_kwargs)
    render_terminated = (
        bool(specials.trailing_special_ids)
        and text.rstrip().endswith(specials.trailing_special_text)
        and _render_terminator_survived(encoded, tokenizer, specials)
    )
    if specials.trailing_special_ids and (for_generation or render_terminated):
        _strip_trailing_special_ids(encoded, specials.trailing_special_ids)
    return encoded


def has_open_final_assistant_turn(
    input_ids, conversation: list[dict[str, Any]], tokenizer: PreTrainedTokenizer, eos_token_ids: frozenset[int]
) -> bool:
    """Whether a training row ends on an assistant turn its template leaves without a terminator. A template that ends
    a turn only at the next role marker (GLM's native ones) closes no last turn, whose span would then never end and
    train no stop. ``eos_token_ids`` are the model's terminators."""
    return (
        bool(input_ids)
        and bool(conversation)
        and conversation[-1].get("role") == "assistant"
        and lacks_terminator(input_ids, tokenizer, eos_token_ids)
    )


def _probe_turn_closer(
    template_owner: Any,
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    calls_tool: bool,
    with_tools: bool,
) -> int | None:
    """The token the chat template writes right after an assistant turn that calls a tool (``calls_tool``) or answers,
    once a tool reply or a user turn follows it, where that token is one of ``eos_token_ids``; ``None`` where a render
    raises, the turn renders otherwise once followed, or the template writes another token first."""
    user, answer = {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}
    turn, follow_up = _probe_tool_round({"value": "1"}) if calls_tool else (answer, user)
    closed = _render_probe(template_owner, [user, turn], with_tools=with_tools)
    continued = _render_probe(template_owner, [user, turn, follow_up], with_tools=with_tools)
    if closed is None or continued is None:
        return None
    closed_ids = tokenizer(closed, add_special_tokens=False)["input_ids"]
    continued_ids = tokenizer(continued, add_special_tokens=False)["input_ids"]
    end = len(closed_ids)
    if len(continued_ids) <= end or continued_ids[:end] != closed_ids:
        return None
    return continued_ids[end] if continued_ids[end] in eos_token_ids else None


def resolve_final_turn_closer(
    tokenizer: PreTrainedTokenizer,
    message: dict[str, Any],
    eos_token_ids: frozenset[int],
    *,
    with_tools: bool,
    template_owner: Any = None,
) -> int:
    """The token closing a training row's last assistant turn ``message`` where the template leaves it open: the one
    the chat template of ``template_owner`` (the tokenizer by default; a VLM run's processor) writes after such a turn,
    a tool call or an answer, when the conversation goes on (GLM's ``<|observation|>`` after a call, ``<|user|>`` after
    an answer), where that token is one of ``eos_token_ids``; else the tokenizer's eos. Probed once per template,
    terminator set, kind of turn and ``with_tools``, whether the row declares tools."""
    owner = tokenizer if template_owner is None else template_owner
    closers = _template_probe_results(_turn_closer_cache, owner)
    calls_tool = bool(message.get("tool_calls"))
    key = (frozenset(eos_token_ids), calls_tool, with_tools)
    if key not in closers:
        closers[key] = _probe_turn_closer(owner, tokenizer, key[0], calls_tool=calls_tool, with_tools=with_tools)
    return tokenizer.eos_token_id if closers[key] is None else closers[key]


def resolve_final_turn_closers(
    tokenizer: PreTrainedTokenizer, eos_token_ids: frozenset[int], *, template_owner: Any = None
) -> dict[str, int]:
    """:func:`resolve_final_turn_closer` for each kind of last turn, keyed ``answer`` or ``call``, suffixed
    ``_with_tools`` where the row declares tools: what the training renders close an open last turn with, which a chat
    bake records and a run is checked against."""
    turns = {"answer": {"role": "assistant", "content": "a"}, "call": _probe_tool_round({"value": "1"})[0]}
    return {
        f"{kind}_with_tools" if with_tools else kind: resolve_final_turn_closer(
            tokenizer, turn, eos_token_ids, with_tools=with_tools, template_owner=template_owner
        )
        for kind, turn in turns.items()
        for with_tools in (False, True)
    }


def close_final_assistant_turn(
    encoded,
    conversation: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    with_tools: bool,
) -> int | None:
    """Append the closing token :func:`resolve_final_turn_closer` names, in place, to a training row
    :func:`has_open_final_assistant_turn` finds open, and return it; ``None`` for a row left as it was. ``with_tools``
    is whether the row declares tools."""
    input_ids = encoded["input_ids"]
    if not has_open_final_assistant_turn(input_ids, conversation, tokenizer, eos_token_ids):
        return None
    closer = resolve_final_turn_closer(tokenizer, conversation[-1], eos_token_ids, with_tools=with_tools)
    width = len(input_ids)
    for name, column in encoded.items():
        if isinstance(column, list) and len(column) == width:
            column.append(closer if name == "input_ids" else column[-1])
    return closer


def tokenize_training_conversation(
    tokenizer: PreTrainedTokenizer,
    conversation: list[dict[str, Any]],
    row: dict[str, Any],
    eos_token_ids: frozenset[int],
    *,
    return_offsets_mapping: bool = False,
    unicode_form: str | None = None,
    **render_kwargs,
) -> tuple[Any, str]:
    """``conversation`` rendered by :func:`render_conversation` under ``render_kwargs`` and tokenized as an untruncated
    training row, the last assistant turn closed where the template leaves it open (:func:`close_final_assistant_turn`),
    and the text its ids spell: the render, normalized to ``unicode_form`` when given, then the closer's decoded text,
    which its ``offset_mapping`` span covers. ``eos_token_ids`` are the model's terminators."""
    text = render_conversation(tokenizer, conversation, row, **render_kwargs)
    if unicode_form is not None:
        text = unicodedata.normalize(unicode_form, text)
    offsets = {"return_offsets_mapping": True} if return_offsets_mapping else {}
    encoded = tokenize_rendered(tokenizer, text, truncation=False, padding=False, **offsets)
    with_tools = resolve_row_tools(row, render_kwargs.get("tools_field")) is not None
    closer = close_final_assistant_turn(encoded, conversation, tokenizer, eos_token_ids, with_tools=with_tools)
    if closer is not None:
        closer_text = tokenizer.decode([closer])
        if return_offsets_mapping:
            encoded["offset_mapping"][-1] = (len(text), len(text) + len(closer_text))
        text += closer_text
    return encoded, text
