"""The columns a run declares for rendering."""

from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext

from datasets import Dataset, DatasetDict

from halo.data.pipeline.coordinated_map import coordinated_filter
from halo.data.pipeline.map_cache_key import carry_cache_key, stamp_cache_key
from halo.data.sources.paths import TRAIN_TEST_SPLITS, eval_split_name
from halo.data.vlm_detection import VLM_RAW_IMAGE_COLUMNS
from halo.runtime.consensus import barrier_on_exit


def _rendered_splits(dataset: DatasetDict) -> list[str]:
    """``train`` and its held-out split, a lone ``validation`` included."""
    return [split for split in ("train", eval_split_name(dataset)) if split in dataset]


def missing_render_column_splits(dataset: DatasetDict, column: str) -> list[str]:
    """An extra split a source carries is never rendered, so its schema is no contract."""
    return sorted(split for split in _rendered_splits(dataset) if column not in dataset[split].column_names)


def has_render_column(dataset: DatasetDict, column: str) -> bool:
    """Whether any rendered split carries ``column``."""
    return any(column in dataset[split].column_names for split in _rendered_splits(dataset))


def resolve_declared_render_columns(
    conversation_knob: str, conversation_field: str | None, template_columns: Mapping[str, str | None]
) -> dict[str, str]:
    """The column each declared knob names, keyed by the knob; ``conversation_field`` is None when undeclared."""
    return {
        knob: column for knob, column in ((conversation_knob, conversation_field), *template_columns.items()) if column
    }


def reject_missing_render_column(dataset: DatasetDict, path: str, knob: str, column: str) -> None:
    """Refuse a declared render column a raw dataset lacks: a typo otherwise surfaces as a map worker's bare
    ``KeyError`` after the model load, or, for an optional template column, not at all."""
    missing = missing_render_column_splits(dataset, column)
    if not missing:
        return
    available = sorted(set().union(*(dataset[split].column_names for split in _rendered_splits(dataset))))
    remedy = (
        "An input_ids column marks rows that are already tokenized. Only SFT trains on those, from a dataset "
        "prepare_dataset.py wrote, given as one path (dataset: <path>) and not in a list. If the rows are raw, point "
        f"{knob} at an existing column."
        if "input_ids" in available
        else f"Point {knob} at an existing column."
    )
    raise ValueError(
        f"{knob}='{column}' names a column the dataset {path} does not carry (missing from split(s) "
        f"{missing}; available columns: {available}). {remedy}"
    )


def render_column_checks_across_ranks(path: str, *, sharded: bool) -> AbstractContextManager[None]:
    """COLLECTIVE when ``sharded``: a refusal raised inside raises on every rank. A sharded rank checks only its own
    shards, so one refusing alone would strand its peers in their next collective."""
    return barrier_on_exit(f"The render-column check of dataset {path}") if sharded else nullcontext()


def filter_empty_conversations(dataset: Dataset, conversation_field: str, split_name: str) -> Dataset:
    """A no-op when the field is absent; ``split_name`` keeps the train and test filter caches apart."""
    if conversation_field not in dataset.column_names:
        return dataset

    def has_valid_conversation(example):
        return example[conversation_field] is not None and len(example[conversation_field]) > 0

    # Unstamped, the cache name reads the file paths and row count, which an in-place re-save keeps.
    stamp_cache_key(dataset, dataset._fingerprint)
    # num_proc=None avoids spawning processes during the distributed loading phase.
    return coordinated_filter(
        dataset,
        has_valid_conversation,
        desc=f"filtering empty {conversation_field} ({split_name})",
        num_proc=None,
    )


def _alias_render_column(
    dataset: DatasetDict, knob: str, field: str | None, target: str, accepted: tuple[str, ...], path: str
) -> DatasetDict:
    """Rename the column ``knob`` declares onto ``target``, the spelling a trainer hard-codes; a name already
    ``accepted`` stays, and a split carrying ``target`` beside it is refused."""
    if not field:
        return dataset
    reject_missing_render_column(dataset, path, knob, field)
    if field in accepted:
        return dataset
    occupied = sorted(name for name, split in dataset.items() if target in split.column_names)
    if occupied:
        raise ValueError(
            f"{knob}='{field}' has to be renamed to '{target}' (the column the trainer reads), but "
            f"split(s) {occupied} already carry one. Point {knob} at '{target}', or drop the other column."
        )
    return DatasetDict(
        {
            name: carry_cache_key(split, split.rename_column(field, target), f"rename:{field}->{target}")
            if field in split.column_names
            else split
            for name, split in dataset.items()
        }
    )


def alias_images_column(dataset: DatasetDict, images_field: str | None, path: str) -> DatasetDict:
    """Rename a declared image column to ``images``: TRL's preference trainers route on an ``image``/``images``
    key and prune every other column, while :func:`~halo.data.vlm_detection.is_vlm_run_across_ranks` reads
    ``images_field``."""
    return _alias_render_column(
        dataset, "images_field", images_field, VLM_RAW_IMAGE_COLUMNS[0], VLM_RAW_IMAGE_COLUMNS, path
    )


def alias_tools_column(dataset: DatasetDict, tools_field: str | None, path: str) -> DatasetDict:
    """Rename a declared tools column to ``tools``, the one column TRL's ``RewardTrainer`` hands its chat
    template, so tools stored elsewhere do not render toolless in silence."""
    return _alias_render_column(dataset, "tools_field", tools_field, "tools", ("tools",), path)


def drop_empty_conversation_rows(dataset: DatasetDict, conversation_field: str | None) -> None:
    """COLLECTIVE: drop rows with an empty conversation, in place; a split without the column keeps every row."""
    if conversation_field is None:
        return
    for split in TRAIN_TEST_SPLITS:
        if split in dataset:
            dataset[split] = filter_empty_conversations(dataset[split], conversation_field, split_name=split)
