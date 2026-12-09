"""Preparation of preference corpora (DPO, SMPO, reward, KTO): row normalization, chat-template maps, SMPO's
tokenizers, and the column types TRL's reward, KTO and DPO maps write under."""

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

from datasets import Dataset, Features, IterableDataset, Json, LargeList, List, Sequence, Value
from datasets import Image as ImageFeature
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase, ProcessorMixin
from trl.data_utils import _unpair_row, extract_prompt

from halo.data.chat_render import render_chat_template
from halo.data.conversation import (
    as_conversation,
    chat_template_kwargs,
    reject_image_content,
    resolve_conversation_feature,
)
from halo.data.pipeline.column_retyping import (
    find_agreed_feature,
    is_castable_to,
    is_json_exact,
    is_null_feature,
    retype_columns,
)
from halo.data.pipeline.coordinated_map import DATASET_NUM_PROC, coordinated_filter, coordinated_map
from halo.data.pipeline.map_cache_key import keyed_by_fingerprint
from halo.data.pipeline.prompt_completion import (
    render_prompt_completions,
    tokenize_completions_jointly,
    tokenize_prompt_completions,
)
from halo.data.pipeline.rejected_rows import is_content_bearing, report_rejected_rows
from halo.data.pipeline.text_rows import prepare_generative_row
from halo.data.pipeline.vlm_rows import normalize_vlm_conversation
from halo.data.vlm_detection import VLM_RAW_IMAGE_COLUMNS
from halo.data.vlm_render import (
    ConversationImage,
    encode_conversation_images,
    extract_conversation_images,
    render_vlm_text,
)
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.runtime.consensus import agree_probe_across_ranks, reject_across_ranks

VLM_PREFERENCE_COLUMNS = ("chosen_text", "rejected_text", "images")

# TRL's optional per-pair margin, carried through the map unchanged (its collator reads this name).
MARGIN_COLUMN = "margin"

# How many of a VLM SMPO row's last prompt tokens its completions start with; the collator drops them from the prompt.
PROMPT_OVERLAP_COLUMN = "prompt_overlap"

# The two columns a pair's replies sit in, the only ones the empty-reply filter reads.
_REPLY_SIDES = ("chosen", "rejected")

# A content chunk holding a reply's reasoning (Mistral renders it as ``[THINK]``). Like ``reasoning_content``, it is no
# answer.
_THINKING_CHUNK_TYPE = "thinking"

# Pinned: a writer batch or map shard of text-only rows would infer ``images`` as ``List(null)``, refusing image rows.
VLM_SMPO_FEATURES = Features(
    {
        "prompt_text": Value("string"),
        PROMPT_OVERLAP_COLUMN: Value("int64"),
        "images": Sequence(ImageFeature()),
        "chosen_input_ids": Sequence(Value("int64")),
        "rejected_input_ids": Sequence(Value("int64")),
    }
)


def _shared_message_prefix_len(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x.get("role") != y.get("role") or x.get("content") != y.get("content"):
            break
        n += 1
    return n


def is_empty_reply(message: Mapping[str, Any]) -> bool:
    """An assistant turn with no tool call and no content (:func:`is_content_bearing`): ``None``, empty or blank, as a
    string or as text chunks. A turn holding only reasoning, as ``reasoning_content`` or as ``thinking`` chunks, is
    empty too, since its answer is."""
    content = message.get("content")
    if isinstance(content, list):
        content = [
            chunk
            for chunk in content
            if not (isinstance(chunk, Mapping) and chunk.get("type") == _THINKING_CHUNK_TYPE)
        ]
    return not message.get("tool_calls") and not is_content_bearing(content)


def _ends_on_an_empty_reply(side: Any) -> bool:
    last = side[-1] if isinstance(side, list) and side else None
    return isinstance(last, Mapping) and last.get("role") == "assistant" and is_empty_reply(last)


def _has_a_reply_on_each(*sides: Any) -> bool:
    """False when a side's reply, its last assistant turn, is empty (:func:`is_empty_reply`). Against a real reply an
    empty one teaches when to end the turn, not which reply is better, and a template that checks content (Mistral's)
    refuses to render it. A side that does not end on an assistant turn passes, for
    :func:`normalize_preference_row` to refuse by name."""
    return not any(_ends_on_an_empty_reply(side) for side in sides)


def drop_empty_reply_pairs(dataset: Dataset, split_name: str, num_proc: int | None = DATASET_NUM_PROC) -> Dataset:
    """COLLECTIVE: the pairs whose chosen and rejected replies are not empty (:func:`is_empty_reply`), with the count
    line, before any template sees them. It reads the two reply columns alone, so no image is decoded. A split the
    filter empties raises on every rank."""
    columns = [field for field in _REPLY_SIDES if field in (dataset.column_names or ())]
    if not columns:
        return dataset
    before = len(dataset)
    dataset = coordinated_filter(
        dataset,
        _has_a_reply_on_each,
        desc=f"Dropping {split_name} preference pairs with an empty reply",
        num_proc=num_proc,
        input_columns=columns,
    )
    # A per-rank fact on a presharded corpus, agreed so the raise lands on every rank at once.
    if agree_probe_across_ranks(
        before > 0 and len(dataset) == 0, f"the {split_name} split", "split emptied by the empty-reply filter"
    ):
        raise ValueError(
            f"The {split_name} split has no pair left on at least one data-parallel rank: each one has an empty or "
            f"blank chosen or rejected reply. Check the dataset's chosen and rejected columns."
        )
    report_rejected_rows(before, len(dataset), f"the {split_name} split (an empty or blank chosen or rejected reply)")
    return dataset


def drop_empty_reply_pairs_from_splits(ds, num_proc: int | None) -> tuple[Dataset, Dataset | None]:
    """COLLECTIVE: ``(train, test)`` through :func:`drop_empty_reply_pairs`, ``test`` ``None`` where ``ds`` has none."""
    test = ds.get("test")
    return (
        drop_empty_reply_pairs(ds["train"], "train", num_proc),
        None if test is None else drop_empty_reply_pairs(test, "test", num_proc),
    )


def normalize_preference_row(row: dict[str, Any]) -> dict[str, Any]:
    """``prompt`` a message list, ``chosen``/``rejected`` continuation-only lists. A string prompt becomes a user turn,
    a repeated prompt prefix is stripped, and a missing prompt (Skywork-Reward style) is the shared leading span; a
    continuation that is empty or does not end on an assistant turn raises as a mis-mapped dataset."""
    chosen, rejected = row["chosen"], row["rejected"]
    prompt = as_conversation(row.get("prompt"))

    if not prompt:
        prompt = list(chosen[: _shared_message_prefix_len(chosen, rejected)])
        if not prompt:
            raise ValueError(
                "Preference row has no 'prompt' and chosen/rejected share no leading messages to extract one from."
            )

    for field in ("chosen", "rejected"):
        completion = row[field]
        # A completion that repeats every prompt turn is a full conversation, so strip the prefix.
        if _shared_message_prefix_len(completion, prompt) == len(prompt):
            completion = completion[len(prompt) :]
        if not completion or completion[-1].get("role") != "assistant":
            raise ValueError(
                f"Preference row '{field}' is not an assistant continuation after prompt normalization: "
                f"roles={[m.get('role') for m in row[field]]}"
            )
        row[field] = completion
    row["prompt"] = prompt
    return row


def _contract_pair(*sides: Any, columns: tuple[str, ...]) -> dict[str, Any]:
    """The pair whose ``columns`` hold ``sides``, as :func:`normalize_preference_row` shapes it; a pair in TRL's text
    form, its replies strings, as stored."""
    stored = dict(zip(columns, sides, strict=True))
    if isinstance(stored["chosen"], str):
        return stored
    pair = normalize_preference_row(stored)
    return {column: pair[column] for column in ("prompt", *_REPLY_SIDES)}


def _is_changed_by_shaping(*sides: Any, columns: tuple[str, ...]) -> bool:
    """Whether :func:`_contract_pair` changes the pair whose ``columns`` hold ``sides``."""
    stored = dict(zip(columns, sides, strict=True))
    shaped = _contract_pair(*sides, columns=columns)
    return any(stored.get(column) != value for column, value in shaped.items())


def normalize_preference_split(
    dataset: Dataset | IterableDataset, split_name: str, num_proc: int | None
) -> Dataset | IterableDataset:
    """COLLECTIVE: ``dataset``'s message pairs as :func:`normalize_preference_row` shapes them, every other column and
    pairs in TRL's text form as stored; an iterable split, a split no rank holds message-list replies in, or one that
    shaping leaves unchanged on every rank, as it is. It writes ``prompt`` at ``chosen``'s type where the split holds
    no typed prompt column, else at the type :func:`resolve_conversation_feature` gives that column, or at the one
    :func:`find_agreed_feature` finds for it and ``chosen`` where ``chosen``'s messages do not fit it: ``datasets``
    would type a column a map writes from each worker's rows."""
    if not isinstance(dataset, Dataset):
        return dataset
    messages = isinstance(dataset.features.get("chosen"), (List, LargeList))
    # A pre-sharded corpus holds message pairs on some ranks' shards only, and the filter and the map are collectives:
    # a rank holding text pairs runs both, finding nothing to change.
    if not agree_probe_across_ranks(messages, f"the {split_name} pairs", "message pairs to shape"):
        return dataset
    keyed = keyed_by_fingerprint(dataset)
    columns = tuple(column for column in ("prompt", *_REPLY_SIDES) if column in dataset.column_names)
    # A map writes a new file holding every column, the images too; this filter writes only row indices.
    changed = coordinated_filter(
        keyed,
        _is_changed_by_shaping,
        desc=f"Finding the {split_name} preference pairs to shape as a prompt and its continuations",
        num_proc=num_proc,
        input_columns=list(columns),
        fn_kwargs={"columns": columns},
    )
    if not agree_probe_across_ranks(len(changed) > 0, f"the {split_name} pairs", "pairs to shape"):
        return dataset
    features = dataset.features
    if messages:
        chosen = features["chosen"]
        prompt = features.get("prompt")
        if prompt is None or is_null_feature(prompt):
            prompt = chosen
        else:
            prompt = resolve_conversation_feature(prompt)
            # A row whose prompt is missing takes chosen's lead turns.
            if not is_castable_to(chosen, prompt):
                prompt = find_agreed_feature([prompt, chosen]) or prompt
        features = Features({**features, "prompt": prompt})
    return coordinated_map(
        keyed,
        _contract_pair,
        desc=f"Shaping the {split_name} preference pairs as a prompt and its continuations",
        num_proc=num_proc,
        input_columns=list(columns),
        fn_kwargs={"columns": columns},
        features=features,
    )


def split_vlm_preference_row(
    features: dict[str, Any], subject: str
) -> tuple[list[dict[str, Any]], list[ConversationImage], dict[str, list[dict[str, Any]]]]:
    """Raw row to prompt history, images and completions. Images may sit only in the prompt, the one region both sides
    render identically; ``subject`` names the route in that refusal."""
    row = normalize_preference_row({key: features[key] for key in ("prompt", "chosen", "rejected") if key in features})

    images = next((features[column] for column in VLM_RAW_IMAGE_COLUMNS if features.get(column) is not None), None)
    prompt_history, prompt_images = extract_conversation_images(normalize_vlm_conversation(row["prompt"], images))

    completions = {}
    for field in ("chosen", "rejected"):
        completion_history, completion_images = extract_conversation_images(row[field])
        if completion_images:
            raise ValueError(
                f"{subject} carries images inside the '{field}' completion — completions must be "
                f"text-only (images belong in the prompt, which both sides share)."
            )
        completions[field] = completion_history
    return prompt_history, prompt_images, completions


def vlm_preference_features(dataset: Dataset) -> Features:
    """Pinned like :func:`vlm_map_features` (an all-text shard infers ``images`` as ``List(null)``); the ``Image``
    sequence also hands back PIL objects. ``margin`` is declared exactly when the dataset carries it."""
    chosen, rejected, images = VLM_PREFERENCE_COLUMNS
    features = {chosen: Value("string"), rejected: Value("string"), images: Sequence(ImageFeature())}
    if MARGIN_COLUMN in dataset.column_names:
        features[MARGIN_COLUMN] = Value("float32")
    return Features(features)


def render_vlm_preference_row(features: dict[str, Any], processing_class: ProcessorMixin) -> dict[str, Any]:
    """Each side chat-templated whole; the images stored as :func:`encode_conversation_images` gives them, the collator
    expanding them."""
    prompt_history, images, completions = split_vlm_preference_row(features, "VLM preference row")
    rendered = {
        f"{field}_text": render_vlm_text(processing_class, prompt_history + history)
        for field, history in completions.items()
    }
    return {**rendered, "images": encode_conversation_images(images)}


def tokenize_preference_row(
    features: dict[str, str],
    processing_class: PreTrainedTokenizerBase,
    *,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    truncation_mode: str,
    eos_token_ids: frozenset[int] = frozenset(),
) -> dict[str, list[int]]:
    """Tokenized jointly, so a token merged across the boundary splits the same way on both sides."""
    prompt_ids, (chosen_ids, rejected_ids) = tokenize_prompt_completions(
        features["prompt"],
        (features["chosen"], features["rejected"]),
        processing_class,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        truncation_mode=truncation_mode,
        joint_boundary=True,
        eos_token_ids=eos_token_ids,
    )
    return {"prompt_input_ids": prompt_ids, "chosen_input_ids": chosen_ids, "rejected_input_ids": rejected_ids}


def tokenize_vlm_preference_row(
    features: dict[str, Any],
    processing_class: ProcessorMixin,
    *,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    truncation_mode: str,
    eos_token_ids: frozenset[int] = frozenset(),
) -> dict[str, Any]:
    """Completions split off by the text pipeline's prefix strip and tokenized as :func:`tokenize_preference_row` does;
    the prompt stays text plus its images (:func:`encode_conversation_images`) for the collator, which refuses an
    over-length one, so ``max_prompt_length`` and ``truncation_mode`` bound nothing here."""
    prompt_history, images, completions = split_vlm_preference_row(features, "VLM SMPO row")
    prompt_text, completion_texts = render_prompt_completions(
        partial(render_vlm_text, processing_class), prompt_history, completions.items()
    )
    (chosen_ids, rejected_ids), prompt_overlap = tokenize_completions_jointly(
        prompt_text,
        completion_texts,
        resolve_tokenizer(processing_class),
        max_completion_length=max_completion_length,
        eos_token_ids=eos_token_ids,
    )
    return {
        "prompt_text": prompt_text,
        PROMPT_OVERLAP_COLUMN: prompt_overlap,
        "images": encode_conversation_images(images),
        "chosen_input_ids": chosen_ids,
        "rejected_input_ids": rejected_ids,
    }


def render_preference_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> dict[str, str]:
    row = normalize_preference_row(row)

    # DPO's run-intent dispatch reads image columns only, so an embedded-image row reaches here undetected.
    for field in ("prompt", "chosen", "rejected"):
        reject_image_content(row[field], f"preference field '{field}'")

    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    row["prompt"], (row["chosen"], row["rejected"]) = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [(field, row[field]) for field in ("chosen", "rejected")],
    )
    return row


def prepare_preference_datasets(
    train_dataset,
    eval_dataset,
    tokenizer: PreTrainedTokenizer,
    num_proc: int = DATASET_NUM_PROC,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
):
    process_fn = partial(
        render_preference_row,
        tokenizer=tokenizer,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )
    train_dataset = coordinated_map(
        train_dataset, process_fn, desc="Applying chat template to train dataset", num_proc=num_proc
    )
    eval_dataset = coordinated_map(
        eval_dataset, process_fn, desc="Applying chat template to eval dataset", num_proc=num_proc
    )
    return train_dataset, eval_dataset


def _normalized_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """The pair's replies as continuations and its prompt tokenized for generation. Normalized first: the raw test split
    still carries hub shapes :func:`prepare_generative_row` cannot template."""
    # On a copy: a key set on the map's own row is written as a column, and ``datasets`` would type the ``prompt``
    # messages from each worker's first rows.
    pair = normalize_preference_row(dict(row))
    tokenized = prepare_generative_row(
        pair,
        tokenizer=tokenizer,
        max_length=max_length,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )
    return {"chosen": pair["chosen"], "rejected": pair["rejected"], **tokenized}


def prepare_generative_dataset(
    dataset,
    tokenizer: PreTrainedTokenizer,
    max_prompt_length: int,
    num_proc: int = DATASET_NUM_PROC,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
):
    return coordinated_map(
        dataset,
        partial(
            _normalized_generative_row,
            tokenizer=tokenizer,
            max_length=max_prompt_length,
            tools_field=tools_field,
            reasoning_effort_field=reasoning_effort_field,
        ),
        num_proc=num_proc,
        desc="Preparing dataset for generation",
    )


def _map_across_ranks(
    dataset: Dataset, local: bool, split_name: str, work: str, run_map: Callable[[], Dataset]
) -> Dataset:
    """COLLECTIVE: ``run_map()`` where this rank's split has ``work``; ``dataset`` rewritten unchanged, in step with
    the maps of the ranks that have, where only other ranks' splits do; else ``dataset`` as it is. A pre-sharded corpus
    holds ``work`` on some ranks' shards only, and the map is a collective."""
    if not agree_probe_across_ranks(local, f"the {split_name} pairs", work):
        return dataset
    if local:
        return run_map()
    return retype_columns(
        dataset, {}, f"Rewriting the {split_name} split unchanged, in step with the ranks with {work}"
    )


def retype_reward_replies(dataset: Dataset | IterableDataset, split_name: str) -> Dataset | IterableDataset:
    """COLLECTIVE: ``dataset`` with each reply column ``List(Json)`` where the prompt's messages do not fit its type
    and JSON text holds its values exactly, across ranks as :func:`_map_across_ranks` maps; an iterable split as it is.
    A split TRL has prepared, holding ``chosen_ids`` and ``rejected_ids``, retypes nothing. TRL's reward tokenize map
    writes prompt plus reply into the reply column, which ``datasets`` types as the reply's feature where every value
    fits it, else from each worker's rows."""
    if not isinstance(dataset, Dataset):
        return dataset
    features, targets = dataset.features, {}
    prompt = features.get("prompt")
    if not {"chosen_ids", "rejected_ids"} <= set(dataset.column_names):
        for side in _REPLY_SIDES:
            reply = features.get(side)
            lists = isinstance(prompt, (List, LargeList)) and isinstance(reply, (List, LargeList))
            if lists and not is_castable_to(prompt, reply) and is_json_exact(reply):
                targets[side] = List(Json())
    return _map_across_ranks(
        dataset,
        bool(targets),
        split_name,
        "reply columns to retype",
        lambda: retype_columns(
            dataset, targets, f"Typing {list(targets)} of the {split_name} pairs to hold their prompts"
        ),
    )


def _extracted_pair(chosen: Any, rejected: Any) -> dict[str, Any]:
    """TRL's ``extract_prompt`` of one pair: the start both replies share as ``prompt``. Raises on a message pair that
    shares no leading message, whose empty prompt TRL's preparation fails on with no word of the cause."""
    pair = extract_prompt({"chosen": chosen, "rejected": rejected})
    if pair["prompt"] == []:
        raise ValueError(
            "A chosen/rejected pair with no prompt column shares no leading message, so TRL's extract_prompt leaves "
            "it an empty prompt, which TRL's preparation cannot tokenize. extract_prompt compares whole messages, and "
            "replies stored under types whose keys differ share none: each message read under the wider type carries "
            "the keys the other lacks, as None. Store a prompt column, or both replies with the same keys."
        )
    return pair


def extract_preference_prompts(
    dataset: Dataset | IterableDataset, split_name: str, num_proc: int | None
) -> Dataset | IterableDataset:
    """COLLECTIVE: ``dataset``'s message pairs with no prompt column split as TRL's ``extract_prompt`` splits them, the
    messages both replies start with written to ``prompt`` at ``chosen``'s type, which holds every one of them:
    ``datasets`` would type a column a map writes from each worker's rows. Any other split as
    :func:`_map_across_ranks` leaves it, an iterable one as it is. Raises where a pair shares no leading message."""
    if not isinstance(dataset, Dataset):
        return dataset
    features = dataset.features
    pairs = "prompt" not in features and all(
        isinstance(features.get(side), (List, LargeList)) for side in _REPLY_SIDES
    )
    return _map_across_ranks(
        dataset,
        pairs,
        split_name,
        "prompts to extract",
        lambda: coordinated_map(
            keyed_by_fingerprint(dataset),
            _extracted_pair,
            desc=f"Extracting the {split_name} preference prompts",
            num_proc=num_proc,
            input_columns=list(_REPLY_SIDES),
            features=Features({**features, "prompt": features["chosen"]}),
        ),
    )


def _unpaired_rows(batch: dict[str, list]) -> dict[str, list]:
    """TRL's KTO preparation of a batch of pairs: where the rows carry no prompt, the start chosen and rejected share
    becomes it (:func:`_extracted_pair`); then the batch's desirable rows followed by its undesirable ones."""
    if "prompt" not in batch:
        pairs = [_extracted_pair(*sides) for sides in zip(batch["chosen"], batch["rejected"], strict=True)]
        batch = {**batch, **{key: [pair[key] for pair in pairs] for key in ("chosen", "rejected", "prompt")}}
    return _unpair_row(batch)


def _find_completion_feature(chosen: Any, rejected: Any) -> Any | None:
    """The one feature a ``completion`` column holds both replies under exactly, or None: the one
    :func:`find_agreed_feature` finds, ``large_string`` for text beside ``large_string`` text, else ``List(Json)`` for
    message lists of two types that JSON text holds exactly."""
    agreed = find_agreed_feature([chosen, rejected])
    if agreed is not None:
        return agreed
    if all(isinstance(side, Value) and side.dtype in ("string", "large_string") for side in (chosen, rejected)):
        return Value("large_string")
    lists = all(isinstance(side, (List, LargeList)) for side in (chosen, rejected))
    if lists and is_json_exact(chosen) and is_json_exact(rejected):
        return List(Json())
    return None


def _holds_reply_pairs(dataset: Dataset) -> bool:
    return set(_REPLY_SIDES) <= set(dataset.column_names)


def reject_unpairable_replies(dataset: Dataset, split_name: str) -> None:
    """COLLECTIVE: raises on every rank where a rank's ``chosen``/``rejected`` replies have no type one completion
    column holds both under exactly (:func:`_find_completion_feature`)."""
    reason = None
    if _holds_reply_pairs(dataset):
        chosen, rejected = (dataset.features[side] for side in _REPLY_SIDES)
        if _find_completion_feature(chosen, rejected) is None:
            reason = (
                f"KTO unpairs each chosen/rejected pair into one completion column, and no type holds both replies "
                f"exactly: chosen is {chosen} and rejected is {rejected}. Message lists of two types are written as "
                "JSON text, which would change a float, bytes or date field they hold, and replies that are not both "
                "message lists must both be text or share one type. Store both replies under one type, or that field "
                "as text."
            )
    reject_across_ranks(reason, f"Unpairing the {split_name} preference pairs for KTO", ValueError)


def _unpaired_split(dataset: Dataset, split_name: str, num_proc: int | None) -> Dataset:
    """COLLECTIVE: the map of :func:`unpair_preference_split` over a split holding pairs."""
    chosen, rejected = (dataset.features[side] for side in _REPLY_SIDES)
    extras = {name: feature for name, feature in dataset.features.items() if name not in ("prompt", *_REPLY_SIDES)}
    prompt = dataset.features.get("prompt", chosen)
    completion = _find_completion_feature(chosen, rejected)
    features = Features({"prompt": prompt, "completion": completion, "label": Value("bool"), **extras})
    return coordinated_map(
        keyed_by_fingerprint(dataset),
        _unpaired_rows,
        desc=f"Unpairing the {split_name} preference pairs for KTO",
        num_proc=num_proc,
        cache_key_extras={"num_proc": num_proc},
        batched=True,
        remove_columns=dataset.column_names,
        features=features,
    )


def unpair_preference_split(
    dataset: Dataset | IterableDataset, split_name: str, num_proc: int | None
) -> Dataset | IterableDataset:
    """COLLECTIVE: ``dataset``'s chosen/rejected pairs as TRL's KTO preparation unpairs them, the prompt at the prompt
    column's feature (chosen's where it is extracted) and the completion at :func:`_find_completion_feature`'s; any
    other split as :func:`_map_across_ranks` leaves it, an iterable one as it is. Raises as
    :func:`reject_unpairable_replies` does, or where a message pair with no prompt column shares no leading message.
    Each worker unpairs its shard batch by batch, so the order, whose neighboring rows the KL completions pair, is TRL's
    at the worker count this rank maps with: ``num_proc``, or its ``1/LOCAL_WORLD_SIZE`` share on a pre-sharded
    corpus's rank other than the load rank."""
    if not isinstance(dataset, Dataset):
        return dataset
    reject_unpairable_replies(dataset, split_name)
    return _map_across_ranks(
        dataset,
        _holds_reply_pairs(dataset),
        split_name,
        "pairs to unpair",
        lambda: _unpaired_split(dataset, split_name, num_proc),
    )
