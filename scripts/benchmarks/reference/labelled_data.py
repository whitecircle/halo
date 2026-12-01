"""The canonical data of the classification, embedding and self-distillation reference rows: the first source rows, in
file order (classification alternates over the classes), that the method's script trains whole, written raw for the
script to render and tokenize itself, and ``canonical.jsonl``, the token ids the script's own encoder gives each of
them. ``data.py`` dispatches here per length and records the sha256 each writer returns."""

from __future__ import annotations

import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.configs.distillation import SelfDistillScriptArguments  # noqa: E402
from halo.data.collators.self_distill import (  # noqa: E402
    SelfDistillTextCollator,
    encode_self_distill_row,
    format_field_names,
)
from halo.data.pipeline.text_rows import text_render_kwargs  # noqa: E402
from halo.model_loading.model_preparation import find_generation_config, resolve_build_config  # noqa: E402
from halo.trainers.embedding.preloaded_transformer import PreloadedTransformer  # noqa: E402
from scripts.benchmarks.reference import canonical  # noqa: E402
from scripts.training.classification import NO_LABEL_SENTINEL, tokenize_classification_row  # noqa: E402

# sentence-transformers' collator reads these as a score or class, not as text; the embedding rows are text pairs.
EMBEDDING_LABEL_COLUMNS = frozenset({"label", "labels", "score", "scores"})


def interleave_classes(labels: Sequence) -> list[int]:
    """Source row indices alternating over the classes in sorted order, each class's rows in file order, until one
    class runs out; rows with no label or the no-label sentinel left out. Sources such as MAGE store each class in
    one block, so the first rows in file order would hold one class only."""
    by_class = defaultdict(list)
    for index, label in enumerate(labels):
        if isinstance(label, list):
            raise NotImplementedError("labelled_data.py builds single-label classification rows only")
        if label is not None and str(label) != NO_LABEL_SENTINEL:
            by_class[str(label)].append(index)
    if len(by_class) < 2:
        raise ValueError(
            f"the source holds the classes {sorted(by_class)}, and the classification script refuses fewer than two"
        )
    return [index for group in zip(*(by_class[label] for label in sorted(by_class)), strict=False) for index in group]


def select_classification_rows(source, text_column: str, encode: Callable[[Mapping], list[int]], count: int):
    """The first ``count`` rows of :func:`interleave_classes`'s order with the canonical ``input_ids`` and ``labels``,
    the class's index among the sorted classes of the rows taken, as the script numbers them."""
    interleaved = source.select_columns([text_column, "label"]).select(interleave_classes(source["label"]))
    rows = canonical.select_rows(
        interleaved, [text_column, "label"], lambda record: [{"input_ids": encode(record)}], count
    )
    class_ids = {label: index for index, label in enumerate(sorted({str(row["source"]["label"]) for row in rows}))}
    for row in rows:
        row["sequences"][0]["labels"] = class_ids[str(row["source"]["label"])]
    return rows


def write_classification_length(
    row: Mapping, run_config: Mapping, seq: int, directory: Path, data_parallel_size: int, count: int
) -> str:
    """``count`` single-label rows as the classification script tokenizes them (one user turn through the chat
    template, cut at ``seq``); returns the sha256."""
    canonical.reject_template_columns(row, run_config)
    tokenizer, _ = canonical.load_row_tokenizer(row, run_config, seq)
    if not (text_field := run_config.get("text_field")):
        raise NotImplementedError(f"{row['id']}: labelled_data.py builds classification rows from a text_field column")

    def encode(record: Mapping) -> list[int]:
        tokenized = tokenize_classification_row(
            {text_field: record[text_field]},
            tokenizer=tokenizer,
            max_length=seq,
            label_to_id={},
            is_multi_label=False,
            text_field=text_field,
        )
        return tokenized["input_ids"]

    source = canonical.load_source(row["dataset"])
    rows = select_classification_rows(source, text_field, encode, count)
    features = source.select_columns([text_field, "label"]).features
    return canonical.publish_selected_rows(row, seq, directory, data_parallel_size, rows, features)


def build_pair_encoder(tokenizer, seq: int, columns: Iterable[str]) -> Callable[[Mapping], list[dict] | None]:
    """The embedding script's tokenization of one row: each text column through :class:`PreloadedTransformer`'s
    ``preprocess`` at ``max_seq_length`` ``seq``, as sentence-transformers' collator calls it per column, keyed
    ``<column>_input_ids``. None for a row with an empty text or one that repeats a text of an earlier row: the
    pre-sharded loader applies no ``no_duplicates`` sampler, and a repeat in a batch is a false in-batch negative."""
    module = SimpleNamespace(tokenizer=tokenizer, max_seq_length=seq, do_lower_case=False)
    columns = list(columns)
    seen: set[str] = set()

    def encode(record: Mapping) -> list[dict] | None:
        texts = [str(record[column]).strip() for column in columns]
        if not all(texts) or seen.intersection(texts) or len(set(texts)) < len(texts):
            return None
        seen.update(texts)
        batch = {}
        for column in columns:
            tokenized = PreloadedTransformer.preprocess(module, [record[column]])
            batch[f"{column}_input_ids"] = tokenized["input_ids"]
            batch[f"{column}_attention_mask"] = tokenized["attention_mask"]
        return canonical.split_collated(batch)

    return encode


def write_embedding_length(
    row: Mapping, run_config: Mapping, seq: int, directory: Path, data_parallel_size: int, count: int
) -> str:
    """``count`` text pairs (or tuples) as the embedding script tokenizes them, each text cut at ``seq``; returns the
    sha256. The source's column order is kept: the loss reads the first column as the anchor."""
    tokenizer, _ = canonical.load_row_tokenizer(row, run_config, seq, renders_template=False)
    source = canonical.load_source(row["dataset"])
    if labelled := sorted(EMBEDDING_LABEL_COLUMNS.intersection(source.column_names)):
        raise NotImplementedError(
            f"{row['id']}: labelled_data.py builds text-only embedding rows; the source has {labelled}"
        )
    columns = source.column_names
    rows = canonical.select_rows(source, columns, build_pair_encoder(tokenizer, seq, columns), count)
    return canonical.publish_selected_rows(row, seq, directory, data_parallel_size, rows, source.features)


def build_self_distill_collator(run_config: Mapping, tokenizer, model_path: str) -> SelfDistillTextCollator:
    """The script's text collator from the row config, with no length limit: :func:`write_self_distill_length` leaves
    out a row over ``seq`` instead of raising on it, as the script would."""
    names = {field.name for field in fields(SelfDistillScriptArguments)}
    args = SelfDistillScriptArguments(**{key: value for key, value in run_config.items() if key in names})
    trust_remote_code = bool(run_config.get("trust_remote_code"))
    return SelfDistillTextCollator(
        tokenizer=tokenizer,
        max_length=sys.maxsize,
        hint_template=args.sdpg_hint_template if args.sdpg_beta_base > 0 else None,
        answer_field=args.sdpg_answer_field,
        solution_field=args.privileged_solution_field,
        confidence_field=args.confidence_field,
        confidence_power=args.confidence_power,
        response_prompt_template=args.assistant_message_template if args.train_on_completions_only else None,
        train_on_completions_only=args.train_on_completions_only,
        model_config=resolve_build_config(model_path, revision=None, trust_remote_code=trust_remote_code),
        generation_config=find_generation_config(model_path),
        **text_render_kwargs(args),
    )


def build_self_distill_encoder(
    collator: SelfDistillTextCollator, seq: int, min_trained: int = canonical.MIN_TRAINED_LABELS
) -> Callable[[Mapping], list[dict] | None]:
    """The script's encoding of one row (student and hinted teacher branch), or None for a row the script would refuse
    (a branch over ``seq``), one whose teacher runs without a hint (a blank answer column), or one with fewer than
    ``min_trained`` trained labels."""

    def encode(record: Mapping) -> list[dict] | None:
        encoded = encode_self_distill_row(dict(record), collator)
        if max(len(ids) for key, ids in encoded.items() if key.endswith("input_ids")) > seq:
            return None
        if collator.builds_teacher_branch and encoded["teacher_input_ids"] == encoded["input_ids"]:
            return None
        if sum(label != canonical.IGNORED_LABEL for label in encoded["labels"]) < min_trained:
            return None
        return [encoded]

    return encode


def write_self_distill_length(
    row: Mapping, run_config: Mapping, seq: int, directory: Path, data_parallel_size: int, count: int
) -> str:
    """``count`` conversations as the self-distillation script encodes them in preprocessing: student ``input_ids`` and
    ``labels``, and the hinted teacher branch's ``teacher_input_ids`` and ``teacher_labels``; returns the sha256."""
    canonical.reject_template_columns(row, run_config)
    if run_config.get("confidence_field"):
        raise NotImplementedError(f"{row['id']}: labelled_data.py builds no row with confidence_field set")
    tokenizer, model_path = canonical.load_row_tokenizer(row, run_config, seq)
    collator = build_self_distill_collator(run_config, tokenizer, model_path)
    source = canonical.load_source(row["dataset"])
    slots = format_field_names(collator.hint_template) if collator.builds_teacher_branch else set()
    columns = [collator.conversation_field, *(getattr(collator, f"{slot}_field") for slot in sorted(slots))]
    rows = canonical.select_rows(source, columns, build_self_distill_encoder(collator, seq), count)
    features = source.select_columns(columns).features
    return canonical.publish_selected_rows(row, seq, directory, data_parallel_size, rows, features)
