"""Multi-dataset corpora: per-entry ratios and subsets, one schema over every entry, and train/test concatenation."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from datasets import Dataset, DatasetDict, Value, concatenate_datasets

from halo.data.audio_storage import cast_audio_to_storage
from halo.data.pipeline.column_retyping import find_agreed_feature, is_null_feature, retype_columns
from halo.data.render_columns import (
    drop_empty_conversation_rows,
    has_render_column,
    missing_render_column_splits,
    reject_missing_render_column,
    resolve_declared_render_columns,
)
from halo.data.sources.paths import TRAIN_TEST_SPLITS, reject_partial_splits
from halo.data.vlm_detection import VLM_MEDIA_COLUMNS
from halo.log import info_logger
from halo.runtime.ranks import is_global_main_process

logger = info_logger(__name__)

_PLACEHOLDER_TEST_ROWS = 100

# Columns whose silent loss changes what a run trains on: the supported row formats' fields and a prepared row.
_ESSENTIAL_COLUMNS = (
    "conversation",
    "prompt",
    "target",
    "chosen",
    "rejected",
    "completion",
    "completions",
    "rewards",
    "label",
    "input_ids",
    "attention_mask",
    "labels",
    *VLM_MEDIA_COLUMNS,
)


def resolve_dataset_ratios(path: str | list, dataset_ratio: float | list | None) -> float | list:
    """One ratio per entry of a list ``path`` (a single float applies to each), ``1`` when unset."""
    if dataset_ratio is None:
        return [1] * len(path) if isinstance(path, list) else 1
    if isinstance(path, list) and isinstance(dataset_ratio, (int, float)):
        dataset_ratio = [float(dataset_ratio)] * len(path)
    if isinstance(path, list) and not isinstance(dataset_ratio, list):
        raise ValueError(
            "You should pass dataset_ratio for all of your datasets (list of floats), "
            "or a single float to apply to each dataset."
        )
    if not isinstance(path, list) and isinstance(dataset_ratio, list):
        raise ValueError("You should pass datasets for all of your dataset ratios.")
    if isinstance(path, list) and len(path) != len(dataset_ratio):
        raise ValueError(
            f"You have set {len(path)} datasets and {len(dataset_ratio)} dataset ratios, but it should be equal."
        )
    return dataset_ratio


def placeholder_test_split(train_ds: Dataset, path: str) -> DatasetDict:
    """For a source shipping no test split: its first ``_PLACEHOLDER_TEST_ROWS`` rows."""
    if is_global_main_process():
        logger.warning(f"Dataset {path} has no test split, using first {_PLACEHOLDER_TEST_ROWS} samples as test")
    return DatasetDict({"train": train_ds, "test": train_ds.select(range(min(_PLACEHOLDER_TEST_ROWS, len(train_ds))))})


def _subset_split(dataset: Dataset, dataset_ratio: float | None, seed: int) -> Dataset:
    """Seeded for cross-rank reproducibility."""
    if dataset_ratio is None or abs(dataset_ratio - 1) <= 0.001:
        return dataset

    indices = np.random.default_rng(seed).choice(len(dataset), int(dataset_ratio * len(dataset)), replace=False)
    return dataset.select(indices)


def subset_dataset_dict(dataset: DatasetDict, dataset_ratio: float | None, seed: int) -> DatasetDict:
    """Test draws with ``seed + 1``."""
    dataset["train"] = _subset_split(dataset["train"], dataset_ratio, seed)
    if "test" in dataset:
        dataset["test"] = _subset_split(dataset["test"], dataset_ratio, seed + 1)
    return dataset


def _reject_template_column_nowhere(paths: list, datasets: list, knob: str, column: str) -> None:
    """Refuse an optional template column no rendered split of any entry carries (a typo); warn about the splits
    lacking it, whose rows the concatenation null-fills, as in a mixed corpus."""
    absent = {
        entry_path: splits
        for entry_path, ds_dict in zip(paths, datasets, strict=True)
        if (splits := missing_render_column_splits(ds_dict, column))
    }
    if not absent:
        return
    if not any(has_render_column(ds_dict, column) for ds_dict in datasets):
        raise ValueError(
            f"{knob}='{column}' names a column NONE of the {len(paths)} configured "
            f"dataset(s) carry ({list(absent)}) — every row would render as if {knob} were unset. Point {knob} "
            f"at an existing column in the YAML, or drop it."
        )
    if is_global_main_process():
        logger.warning(
            f"{knob}='{column}' is absent from {absent} (dataset: split(s)); rows from those splits render as if "
            f"{knob} were unset. Intentional for a mixed corpus — check the column name if it is not."
        )


def _agree_column_types(paths: list[str], datasets: list[DatasetDict], declared_columns: Mapping[str, str]) -> None:
    """COLLECTIVE: in place, each column every train and test split holds, and each declared one, at the one feature
    :func:`find_agreed_feature` finds over the splits holding it, the splits typing it otherwise rewritten. A column
    with no such feature stays as each split types it, for the pin to refuse or the intersection to drop. So does a
    column whose splits differ only where one holds nothing but nulls, which the pin fills."""
    splits = {
        (entry, name): entry_ds[name]
        for entry, entry_ds in enumerate(datasets)
        for name in TRAIN_TEST_SPLITS
        if name in entry_ds
    }
    shared = set.intersection(*(set(split.column_names) for split in splits.values()))
    first = next(iter(splits.values()))
    targets: dict[tuple[int, str], dict[str, Any]] = {}
    for column in dict.fromkeys([*(c for c in first.column_names if c in shared), *declared_columns.values()]):
        held = {key: split.features[column] for key, split in splits.items() if column in split.column_names}
        if len({str(feature) for feature in held.values() if not is_null_feature(feature)}) < 2:
            continue
        agreed = find_agreed_feature(list(held.values()))
        if agreed is None:
            continue
        for key, feature in held.items():
            if str(feature) != str(agreed):
                targets.setdefault(key, {})[column] = agreed
    for (entry, name), split_targets in targets.items():
        desc = f"Typing {list(split_targets)} of {paths[entry]} ({name}) as the other datasets do"
        datasets[entry][name] = retype_columns(datasets[entry][name], split_targets, desc)


def _find_common_columns(datasets):
    """Columns every dataset carries with one feature type, in the first's order. A list: the order becomes the
    concatenation's column order, which maps keying on ``column_names`` read; a set's is hash-randomized per rank."""
    common_columns = list(datasets[0].column_names)
    feature_types = {col: str(datasets[0].features[col]) for col in common_columns}
    for ds in datasets[1:]:
        for col in list(common_columns):
            if col not in ds.column_names:
                common_columns.remove(col)
                continue
            if str(ds.features[col]) != feature_types[col]:
                common_columns.remove(col)
                if is_global_main_process():
                    logger.warning(
                        f"Removing column '{col}' due to schema mismatch: {feature_types[col]} vs {str(ds.features[col])}"
                    )
    return common_columns


def _null_column(dataset: Dataset, column: str, feature) -> Dataset:
    """``dataset`` with ``column`` all null at ``feature``, in place of any it holds."""
    if column in dataset.column_names:
        dataset = dataset.remove_columns(column)
    # Cast from Arrow's null type: Arrow builds no array of a ``Json`` feature from Python None values.
    return dataset.add_column(column, [None] * len(dataset)).cast_column(column, feature)


def _pin_declared_columns(
    datasets: list[Dataset], sources: list[str], declared_columns: Mapping[str, str]
) -> list[Dataset]:
    """Null-fill each declared render column, keyed by its knob, into the datasets lacking it or holding only nulls
    (Arrow's ``null`` type), at the type the others carry, so the schema intersection keeps it. Raises on a column the
    datasets type differently, which no fill bridges, naming the ``sources`` of each type."""
    untyped = str(Value("null"))
    for knob, column in declared_columns.items():
        features, holders = {}, {}
        for dataset, source in zip(datasets, sources, strict=True):
            if column in dataset.column_names:
                key = str(dataset.features[column])
                features[key] = dataset.features[column]
                holders.setdefault(key, set()).add(source)
        if not features:
            continue
        typed = sorted(key for key in features if key != untyped)
        if len(typed) > 1:
            held = "; ".join(f"{key} in {sorted(holders[key])}" for key in typed)
            raise ValueError(
                f"{knob}='{column}' is a type mismatch across the configured datasets ({held}), and no one type holds "
                f"every dataset's values: the concatenation would drop the column from every row. Store it with one "
                f"type in every dataset: one shape (a string or a list) and one type per field everywhere, and a "
                f"float, bytes or date field as text where another dataset's dicts differ in keys."
            )
        target = typed[0] if typed else untyped
        datasets = [
            ds if str(ds.features.get(column)) == target else _null_column(ds, column, features[target])
            for ds in datasets
        ]
    return datasets


def _normalize_dataset_schema(datasets):
    if not datasets:
        return []
    common_columns = _find_common_columns(datasets)
    if not common_columns:
        raise ValueError("No common columns found across datasets! Cannot concatenate.")

    # Only essential columns some dataset actually had: a column no dataset carries was never lost.
    present_somewhere = set().union(*(ds.column_names for ds in datasets))
    lost_essentials = sorted(
        {col for col in _ESSENTIAL_COLUMNS if col in present_somewhere and col not in common_columns}
    )
    if lost_essentials and is_global_main_process():
        logger.warning(
            f"Essential column(s) {lost_essentials} are dropped from the concatenation: present in "
            f"some datasets but absent from others or schema-mismatched across them."
        )

    removed_columns = set(datasets[0].column_names) - set(common_columns)
    if removed_columns and is_global_main_process():
        logger.info(f"Removing columns with incompatible schemas: {', '.join(removed_columns)}")

    return [ds.select_columns(common_columns) for ds in datasets]


def _concatenate_entries(
    paths: list[str],
    subsets: list[DatasetDict],
    declared_columns: Mapping[str, str],
    *,
    placeholder_test: bool = True,
) -> DatasetDict:
    """The test split comes only from entries shipping one, else a placeholder when ``placeholder_test`` is set."""
    train_datasets = [d["train"] for d in subsets]
    test_datasets = [d["test"] for d in subsets if "test" in d]
    train_only_entries = [p for p, d in zip(paths, subsets, strict=True) if "test" not in d]
    if train_only_entries and test_datasets and is_global_main_process():
        logger.warning(
            f"Dataset(s) {train_only_entries} ship no test split: they contribute training rows "
            f"only, and the corpus test split comes from the entries that ship one. Set test_size "
            f"to carve a held-out split from every entry instead."
        )

    if is_global_main_process():
        logger.info("Normalizing dataset schemas before concatenation...")
    # One intersection over both sides: the shared row processor cannot map two split schemas.
    num_train = len(train_datasets)
    sources = [
        *(f"{path} (train)" for path in paths),
        *(f"{path} (test)" for path, d in zip(paths, subsets, strict=True) if "test" in d),
    ]
    normalized = _normalize_dataset_schema(
        _pin_declared_columns(train_datasets + test_datasets, sources, declared_columns)
    )
    train_datasets, test_datasets = normalized[:num_train], normalized[num_train:]

    if is_global_main_process():
        logger.info(f"Concatenating {len(train_datasets)} training datasets")
    ds = DatasetDict({"train": concatenate_datasets(train_datasets)})
    if test_datasets:
        if is_global_main_process():
            logger.info(f"Concatenating {len(test_datasets)} test datasets")
        ds["test"] = concatenate_datasets(test_datasets)
    elif placeholder_test:
        ds["test"] = placeholder_test_split(ds["train"], ", ".join(paths))["test"]
    return ds


def build_corpus(
    paths: list[str],
    loaded: list[tuple[DatasetDict, bool]],
    ratios: list[float],
    seed: int,
    *,
    conversation_field: str,
    conversation_declared: bool,
    conversation_knob: str,
    template_columns: Mapping[str, str | None],
    placeholder_test: bool = True,
) -> DatasetDict:
    """One train/test ``DatasetDict``. Each entry is checked and filtered on its own, so a refusal names the offending
    dataset; the entries agree on each shared column's type, and declared render columns are pinned through the
    concatenation. ``template_columns`` maps each optional template knob to the column it names.
    ``placeholder_test=False`` leaves a corpus that shipped no test split train-only."""
    declared_render_columns = resolve_declared_render_columns(
        conversation_knob, conversation_field if conversation_declared else None, template_columns
    )
    conversation_column = declared_render_columns.get(conversation_knob)
    # Before the empty-conversation filter, which reads every column of a row.
    loaded = [(cast_audio_to_storage(entry_ds), entry_sharded) for entry_ds, entry_sharded in loaded]
    # A SHARDED entry missing a split is a per-rank shard-index fault, not a source that ships only train.
    for entry_path, (entry_ds, entry_sharded) in zip(paths, loaded, strict=True):
        if entry_sharded:
            reject_partial_splits(entry_ds, entry_path)
        if conversation_column:
            reject_missing_render_column(entry_ds, entry_path, conversation_knob, conversation_column)
        drop_empty_conversation_rows(entry_ds, conversation_field)
    datasets = [entry_ds for entry_ds, _ in loaded]
    for knob, column in template_columns.items():
        if column:
            _reject_template_column_nowhere(paths, datasets, knob, column)
    # Before the subsets, whose selections a retyping map's cache name would not tell apart.
    _agree_column_types(paths, datasets, declared_render_columns)

    subsets = [
        subset_dataset_dict(entry_ds, ratio, seed + i)
        for i, (entry_ds, ratio) in enumerate(zip(datasets, ratios, strict=True))
    ]
    return _concatenate_entries(paths, subsets, declared_render_columns, placeholder_test=placeholder_test)
