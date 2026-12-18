"""Which ``datasets`` feature holds which values, and the coordinated map that rewrites a column under another feature
with every value reading back as it did."""

import json
from collections.abc import Mapping
from functools import partial
from typing import Any

import pyarrow as pa
from datasets import Dataset, Features, Json, LargeList, List, Value
from datasets.utils.json import ujson_loads

from halo.data.pipeline.coordinated_map import coordinated_map
from halo.data.pipeline.map_cache_key import keyed_by_fingerprint


def is_null_feature(feature: Any) -> bool:
    return isinstance(feature, Value) and feature.dtype == "null"


def is_json_exact(feature: Any) -> bool:
    """Whether every value of ``feature`` reads back as itself from its JSON text: no float, which ``datasets`` reads
    from that text off in its last digit (``0.3`` reads back ``0.30000000000000004``), and no binary, date, image or
    class label inside."""
    if isinstance(feature, Json):
        return True
    if isinstance(feature, Value):
        return feature.dtype in {"null", "bool", "string", "large_string"} or pa.types.is_integer(feature.pa_type)
    if isinstance(feature, (List, LargeList)):
        return is_json_exact(feature.feature)
    return isinstance(feature, dict) and all(is_json_exact(field) for field in feature.values())


def find_agreed_feature(features: list[Any]) -> Any | None:
    """The one feature every value of ``features`` reads back under as itself, or None where no feature does. A null
    feature takes the others' type, a ``Json`` node takes any value at its place, and dicts that differ in keys become
    ``Json``, as the JSON loader types them within one file."""
    typed = [feature for feature in features if not is_null_feature(feature)]
    if not typed:
        return features[0]
    first = typed[0]
    if all(feature == first for feature in typed):
        return first
    dicts = all(isinstance(feature, dict) for feature in typed)
    if any(isinstance(feature, Json) for feature in typed) or (dicts and len({frozenset(f) for f in typed}) > 1):
        return Json() if all(is_json_exact(feature) for feature in typed) else None
    if dicts:
        fields = {name: find_agreed_feature([feature[name] for feature in typed]) for name in first}
        return None if any(field is None for field in fields.values()) else fields
    if isinstance(first, List) and all(isinstance(f, List) and f.length == first.length for f in typed):
        item = find_agreed_feature([feature.feature for feature in typed])
        return None if item is None else List(item, length=first.length)
    return None


def is_castable_to(feature: Any, target: Any) -> bool:
    """Whether a ``datasets`` writer typing a column ``target`` takes every value read under ``feature``: a ``Json``
    node takes any value, a null feature holds only None, and a dict whose fields ``target`` holds all of reads back
    with ``target``'s other fields None."""
    if isinstance(target, Json) or is_null_feature(feature):
        return True
    if isinstance(feature, (List, LargeList)):
        return isinstance(target, (List, LargeList)) and is_castable_to(feature.feature, target.feature)
    if isinstance(feature, dict):
        return isinstance(target, dict) and all(
            name in target and is_castable_to(field, target[name]) for name, field in feature.items()
        )
    return feature == target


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


def retype_columns(split: Dataset, targets: Mapping[str, Any], desc: str) -> Dataset:
    """COLLECTIVE: ``split`` with each column of ``targets`` rewritten under the feature it maps to, every value
    reading back as it did. The map reads Arrow's storage, so a ``Json`` value keeps its stored text."""
    retyped = coordinated_map(
        keyed_by_fingerprint(split).with_format("arrow"),
        partial(_retyped_columns, sources=split.features, targets=targets),
        desc=desc,
        num_proc=None,
        cache_key_extras={name: str(feature) for name, feature in targets.items()},
        batched=True,
        features=Features({**split.features, **targets}),
    )
    form = split.format
    return retyped.with_format(form["type"], form["columns"], form["output_all_columns"], **form["format_kwargs"])
