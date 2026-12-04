"""Multi-dataset corpora: per-entry ratios and subsets, one schema over every entry, and train/test concatenation."""

import json
from collections.abc import Mapping
from functools import partial
from typing import Any

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetDict, Features, Json, LargeList, List, Value, concatenate_datasets
from datasets.utils.json import ujson_loads

from halo.data.pipeline.coordinated_map import coordinated_map
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR, stamp_cache_key
from halo.data.render_columns import (
    drop_empty_conversation_rows,
    has_render_column,
    missing_render_column_splits,
    reject_missing_render_column,
    resolve_declared_render_columns,
)
from halo.data.sources.paths import TRAIN_TEST_SPLITS, reject_partial_splits
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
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
    *VLM_IMAGE_COLUMNS,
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


def _holds_json(feature: Any) -> bool:
    """Whether every value of ``feature`` reads back as itself from its JSON text: no float, which ``datasets`` reads
    from that text off in its last digit (``0.3`` reads back ``0.30000000000000004``), and no binary, date, image or
    class label inside."""
    if isinstance(feature, Json):
        return True
    if isinstance(feature, Value):
        return feature.dtype in {"null", "bool", "string", "large_string"} or pa.types.is_integer(feature.pa_type)
    if isinstance(feature, (List, LargeList)):
        return _holds_json(feature.feature)
    return isinstance(feature, dict) and all(_holds_json(field) for field in feature.values())


def _is_null_feature(feature: Any) -> bool:
    return isinstance(feature, Value) and feature.dtype == "null"


def _agreed_feature(features: list[Any]) -> Any | None:
    """The one feature every value of ``features`` reads back under as itself, or None where no feature does. A null
    feature takes the others' type, a ``Json`` node takes any value at its place, and dicts that differ in keys become
    ``Json``, as the JSON loader types them within one file."""
    typed = [feature for feature in features if not _is_null_feature(feature)]
    if not typed:
        return features[0]
    first = typed[0]
    if all(feature == first for feature in typed):
        return first
    dicts = all(isinstance(feature, dict) for feature in typed)
    if any(isinstance(feature, Json) for feature in typed) or (dicts and len({frozenset(f) for f in typed}) > 1):
        return Json() if all(_holds_json(feature) for feature in typed) else None
    if dicts:
        fields = {name: _agreed_feature([feature[name] for feature in typed]) for name in first}
        return None if any(field is None for field in fields.values()) else fields
    if isinstance(first, List) and all(isinstance(f, List) and f.length == first.length for f in typed):
        item = _agreed_feature([feature.feature for feature in typed])
        return None if item is None else List(item, length=first.length)
    return None


def _stored_json_text(value: Any, feature: Any) -> str:
    """The JSON text of ``value``, as Arrow stores it under ``feature``, each ``Json`` node's stored text kept as it
    is: ``datasets`` reads a float from JSON text off in its last digit, so text written from the value it read can
    read back another (``5e-6`` reads back ``4.9999999999999996e-06``, which written out reads back
    ``4.999999999999999e-06``)."""
    if value is None:
        return "null"
    if isinstance(feature, Json):
        try:
            ujson_loads(value)
        except ValueError as err:
            # Written on, it would make the map's writer store every text of the batch as a str.
            raise ValueError(
                f"A Json field stores text that is not JSON ({value[:80]!r}), which no read of its row decodes: a "
                "cast to Json checks only a column's first five texts. Save the dataset again with that column "
                "built from parsed values."
            ) from err
        return value
    if isinstance(feature, (List, LargeList)):
        return f"[{','.join(_stored_json_text(item, feature.feature) for item in value)}]"
    if isinstance(feature, dict):
        fields = (f"{json.dumps(name)}:{_stored_json_text(value[name], field)}" for name, field in feature.items())
        return f"{{{','.join(fields)}}}"
    return json.dumps(value)


def _retyped_value(value: Any, feature: Any, target: Any) -> Any:
    """``value``, as Arrow stores it under ``feature``, as ``target`` stores it: JSON text at each ``Json`` node of
    ``target``, which ``datasets`` stores as it is, so a str of JSON text a string field held reads back as the str."""
    if value is None:
        return None
    if isinstance(target, Json):
        return _stored_json_text(value, feature)
    if isinstance(target, (List, LargeList)):
        return [_retyped_value(item, feature.feature, target.feature) for item in value]
    if isinstance(target, dict):
        return {name: _retyped_value(value[name], feature[name], field) for name, field in target.items()}
    return value


def _retyped_columns(batch: pa.Table, sources: Features, targets: Mapping[str, Any]) -> pa.Table:
    """``batch`` with each column of ``targets`` as :func:`_retyped_value` writes it, which the map's writer casts to
    the target feature; the other columns stay as Arrow stores them."""
    for name, target in targets.items():
        values = [_retyped_value(value, sources[name], target) for value in batch[name].to_pylist()]
        batch = batch.set_column(batch.schema.get_field_index(name), name, pa.array(values))
    return batch


def _retyped_split(split: Dataset, targets: Mapping[str, Any], source: str) -> Dataset:
    """COLLECTIVE: ``split`` with each column of ``targets`` rewritten under the feature it maps to, every value
    reading back as it did. The map reads Arrow's storage, so a ``Json`` value keeps its stored text."""
    if getattr(split, CACHE_KEY_ATTR, None) is None:
        # Unstamped, the cache name reads the file paths and row count, which an in-place re-save keeps.
        stamp_cache_key(split, split._fingerprint)
    retyped = coordinated_map(
        split.with_format("arrow"),
        partial(_retyped_columns, sources=split.features, targets=targets),
        desc=f"Typing {list(targets)} of {source} as the other datasets do",
        num_proc=None,
        cache_key_extras={name: str(feature) for name, feature in targets.items()},
        batched=True,
        features=Features({**split.features, **targets}),
    )
    form = split.format
    return retyped.with_format(form["type"], form["columns"], form["output_all_columns"], **form["format_kwargs"])


def _agree_column_types(paths: list[str], datasets: list[DatasetDict], declared_columns: Mapping[str, str]) -> None:
    """COLLECTIVE: in place, each column every train and test split holds, and each declared one, at the one feature
    :func:`_agreed_feature` finds over the splits holding it, the splits typing it otherwise rewritten. A column with
    no such feature stays as each split types it, for the pin to refuse or the intersection to drop. So does a column
    whose splits differ only where one holds nothing but nulls, which the pin fills."""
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
        if len({str(feature) for feature in held.values() if not _is_null_feature(feature)}) < 2:
            continue
        agreed = _agreed_feature(list(held.values()))
        if agreed is None:
            continue
        for key, feature in held.items():
            if str(feature) != str(agreed):
                targets.setdefault(key, {})[column] = agreed
    for (entry, name), split_targets in targets.items():
        datasets[entry][name] = _retyped_split(datasets[entry][name], split_targets, f"{paths[entry]} ({name})")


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
    paths: list[str], subsets: list[DatasetDict], declared_columns: Mapping[str, str]
) -> DatasetDict:
    """The test split comes only from entries shipping one, else a placeholder."""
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
    else:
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
) -> DatasetDict:
    """One train/test ``DatasetDict``. Each entry is checked and filtered on its own, so a refusal names the offending
    dataset; the entries agree on each shared column's type, and declared render columns are pinned through the
    concatenation. ``template_columns`` maps each optional template knob to the column it names."""
    declared_render_columns = resolve_declared_render_columns(
        conversation_knob, conversation_field if conversation_declared else None, template_columns
    )
    conversation_column = declared_render_columns.get(conversation_knob)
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
    return _concatenate_entries(paths, subsets, declared_render_columns)
