"""How a coordinated map writes a column whose feature holds a ``Json`` leaf, which takes any value: ``datasets``
stores a str over ``List(Json)`` as its characters, a dict as its keys, a str of JSON text as the value it parses to.
A value shaped as the feature down to its ``Json`` leaves, returned or only read, stays with each such str encoded
once more, under an input column's feature or the one ``features=`` pins; any other value over an unpinned input
column goes under a temporary column, which takes the type ``datasets`` infers and the column's name after."""

import functools
import inspect
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import pyarrow.compute as pc
from datasets import Dataset, DatasetDict, Features
from datasets.formatting.formatting import LazyDict
from datasets.utils.json import get_json_field_paths_from_feature, ujson_dumps, ujson_loads

_TEMPORARY_PREFIX = "__halo_retyped__"
# The rows a row map's writer takes at once. None passed to ``map`` writes at this or a smaller cap, never above it.
_MAP_WRITER_BATCH_SIZE = inspect.signature(Dataset.map).parameters["writer_batch_size"].default


def _json_paths(features: Features) -> dict[str, list[list]]:
    """Each column whose feature holds a ``Json`` leaf, with the paths ``datasets`` encodes its leaves along: a field
    name steps into a mapping, ``0`` into every item of a list."""
    paths = {name: get_json_field_paths_from_feature(feature) for name, feature in features.items()}
    return {name: column_paths for name, column_paths in paths.items() if column_paths}


def has_json_leaves(features: Features) -> bool:
    return bool(_json_paths(features))


def has_json_columns(dataset: Dataset | DatasetDict) -> bool:
    splits = dataset.values() if isinstance(dataset, DatasetDict) else [dataset]
    return any(has_json_leaves(split.features) for split in splits)


def _combined(verdicts: Iterable[bool | None]) -> bool | None:
    """False if any verdict is, else True if any is, else None. Stops at the first False."""
    fits = None
    for verdict in verdicts:
        if verdict is False:
            return False
        fits = fits or verdict
    return fits


def _fits(value: Any, path: list) -> bool | None:
    """Whether ``value``'s containers along ``path`` are the ones it names, a list at ``0`` and a mapping at a field.
    None where no container along it holds a value (None, an empty list, a list of None), which either shape takes."""
    if value is None:
        return None
    if not path:
        return True
    step, *rest = path
    if step == 0:
        return isinstance(value, (list, tuple)) and _combined(_fits(item, rest) for item in value)
    return isinstance(value, Mapping) and _fits(value.get(step), rest) is not False


def _escaped(value: Any, path: list) -> Any:
    """``value`` with each str at ``path``'s end that parses as JSON encoded once more: ``datasets`` stores such a str
    as the JSON it already is. Walks ``path`` as ``datasets``' own encoding does."""
    if value is None:
        return None
    if path:
        step, *rest = path
        if step == 0:
            return [_escaped(item, rest) for item in value]
        return {**value, step: _escaped(value.get(step), rest)}
    if not isinstance(value, str):
        return value
    try:
        ujson_loads(value)
    except Exception:  # the parser raises several types, and datasets' own check catches them all
        return value
    return ujson_dumps(value)


def _escaped_at_leaves(value: Any, paths: list[list]) -> Any:
    for path in paths:
        value = _escaped(value, path)
    return value


def _escaped_where_fitting(value: Any, paths: list[list]) -> Any:
    """``value`` escaped at its ``Json`` leaves where its containers are the ones ``paths`` name; any other value as
    it is, for the writer to refuse."""
    return _escaped_at_leaves(value, paths) if _combined(_fits(value, path) for path in paths) else value


def _escape_read_column(inputs: Any, name: str, paths: list[list], batched: bool) -> None:
    """Escapes column ``name`` in the row or batch the function took, where it read the column: ``datasets`` writes
    a column the function read and did not return from the value it read, not from the stored one."""
    if not isinstance(inputs, LazyDict) or name not in inputs.data or name in inputs.keys_to_format:
        return
    value = inputs.data[name]
    if not batched:
        inputs.data[name] = _escaped_where_fitting(value, paths)
    elif isinstance(value, list):
        inputs.data[name] = [_escaped_where_fitting(item, paths) for item in value]


class _LeftOut:
    """An error's example of the input value a row that leaves a column out keeps."""

    def __repr__(self) -> str:
        return "a row that leaves the column out"


_LEFT_OUT = _LeftOut()


def _has_input_value(inputs: Any, name: str) -> bool:
    """Whether the input a row or batch that leaves ``name`` out keeps holds a value there; assumed so where the
    function took columns, not the row."""
    if not isinstance(inputs, LazyDict):
        return True
    column = inputs.pa_table.column(name)
    return column.null_count < len(column)


def _preview(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 80 else f"{text[:77]}..."


def _mixed_shapes_error(operation: str, name: str, feature: Any, kept: Any, moved: Any) -> TypeError:
    return TypeError(
        f"{operation} returned column {name!r} both in the shape its feature {feature} stores, such as "
        f"{_preview(kept)}, and in another shape, such as {_preview(moved)}. A column takes one type, and that feature "
        f"would store the other shape as its characters or keys; a row that leaves the column out keeps the input's "
        f"value. Return one shape for {name!r} in every row and split, or write the other values under a new column."
    )


def _late_shape_error(operation: str, name: str, feature: Any, moved: Any, row: int) -> TypeError:
    return TypeError(
        f"{operation} returned column {name!r} in a shape its feature {feature} does not store, such as "
        f"{_preview(moved)}, only from a worker's row {row} on. datasets fixes the type of the column holding that "
        f"shape at the first rows a worker writes, where {name!r} held only None or empty lists, so no later value "
        f"fits it. Return that shape from the first row on, or pass features= with every column's type."
    )


class _JsonColumnTyping:
    """One map worker's placement of the ``Json``-bearing input columns its function returns: a value that fits the
    column's feature stays under it, any other goes under the column's temporary name, None in the slot it leaves.
    Every row carries both, since ``datasets`` writes the columns of a batch's first row. The writer fixes a temporary
    column's type at its first write, so a worker raises at the row that mixes shapes, a row that leaves a column out
    counting as the feature's shape, and at another shape first returned after that write."""

    def __init__(
        self,
        features: Features,
        paths: dict[str, list[list]],
        remove_columns: tuple[str, ...],
        batched: bool,
        writer_batch_size: int,
        operation: str,
    ):
        self._features = features
        self._paths = paths
        self._remove_columns = remove_columns
        self._batched = batched
        # The rows after which the writer has typed every column: a batched map writes each batch as it comes.
        self._typed_after = 1 if batched else writer_batch_size
        self._operation = operation
        self._rows = 0
        self._first_kept: dict[str, Any] = {}
        self._first_moved: dict[str, Any] = {}

    def place(self, output: Any, inputs: Any) -> Any:
        """``output`` with each ``Json``-bearing input column beside its temporary column. ``inputs`` is what the
        function took first: the row or batch, unless it took columns."""
        if not isinstance(output, Mapping) or (self._batched and not output):
            return output  # a table is written by its own types, and an empty batch has no row count
        lazy = isinstance(output, LazyDict)
        if not lazy:
            output = dict(output)  # the function's own dict stays as it returned it
        rows = self._rows_in(output)
        nones = [None] * rows if self._batched else None
        for name, paths in self._paths.items():
            temporary = _TEMPORARY_PREFIX + name
            returned = name in output and not (lazy and name in output.keys_to_format)
            if name in self._remove_columns and (lazy or not returned):
                continue  # datasets drops it
            if not returned:  # datasets writes the input's value, which has the feature's shape
                if _has_input_value(inputs, name):
                    self._record(name, _LEFT_OUT, kept=True)
                _escape_read_column(inputs, name, paths, self._batched)
                output[temporary] = nones
            elif not self._batched:
                output[name], output[temporary] = self._split(name, paths, output[name])
            elif isinstance(output[name], list):
                pairs = [self._split(name, paths, value) for value in output[name]]
                output[name] = [kept for kept, _ in pairs]
                output[temporary] = [moved for _, moved in pairs]
            else:  # an array, which datasets casts whole
                output[temporary] = nones
        self._rows += rows
        return output

    def _rows_in(self, output: Mapping) -> int:
        """1 for a row, the row count of a batch."""
        if not self._batched:
            return 1
        return output.pa_table.num_rows if isinstance(output, LazyDict) else len(next(iter(output.values())))

    def _split(self, name: str, paths: list[list], value: Any) -> tuple[Any, Any]:
        """``(kept, moved)``: ``value`` in the slot its shape belongs to and None in the other, or in both when no
        container in it holds a value."""
        fits = _combined(_fits(value, path) for path in paths)
        if fits is None:
            return value, value
        self._record(name, value, kept=fits)
        if not fits:
            return None, value
        return _escaped_at_leaves(value, paths), None

    def _record(self, name: str, value: Any, *, kept: bool) -> None:
        """Notes the shape ``value`` takes. Raises once ``name`` has taken both, or where the other shape first shows
        after the writer typed the temporary column from rows that held none."""
        seen = name in self._first_kept or name in self._first_moved
        if not kept and not seen and self._rows >= self._typed_after:
            raise _late_shape_error(self._operation, name, self._features[name], value, self._rows)
        (self._first_kept if kept else self._first_moved).setdefault(name, value)
        if name in self._first_kept and name in self._first_moved:
            raise _mixed_shapes_error(
                self._operation, name, self._features[name], self._first_kept[name], self._first_moved[name]
            )


def _call_typed(fn: Callable, column_typing: _JsonColumnTyping, /, *args, **kwargs) -> Any:
    return column_typing.place(fn(*args, **kwargs), args[0] if args else None)


async def _await_typed(fn: Callable, column_typing: _JsonColumnTyping, /, *args, **kwargs) -> Any:
    return column_typing.place(await fn(*args, **kwargs), args[0] if args else None)


def build_typed_map_fn(
    fn: Callable,
    features: Features,
    remove_columns: str | list[str] | None,
    *,
    batched: bool,
    writer_batch_size: int | None,
    operation: str,
) -> Callable:
    """``fn`` for a ``map`` over rows of ``features``, each ``Json``-bearing input column it returns placed for
    :func:`merge_retyped_columns` and each it only reads escaped; ``fn`` itself when ``features`` holds no ``Json``
    leaf. A coroutine function stays one: ``datasets`` picks its async path off the callable."""
    paths = _json_paths(features)
    if not paths:
        return fn
    removed = (remove_columns,) if isinstance(remove_columns, str) else tuple(remove_columns or ())
    column_typing = _JsonColumnTyping(
        features, paths, removed, batched, writer_batch_size or _MAP_WRITER_BATCH_SIZE, operation
    )
    return functools.partial(_await_typed if inspect.iscoroutinefunction(fn) else _call_typed, fn, column_typing)


def _escape_pinned(output: Any, inputs: Any, paths: dict[str, list[list]], batched: bool) -> Any:
    """``output`` with each value it returns for a column of ``paths`` as :func:`_escaped_where_fitting` leaves it,
    and each such column the function only read escaped in ``inputs``, the row or batch it took."""
    if not isinstance(output, Mapping):
        return output  # a table is written by its own types
    lazy = isinstance(output, LazyDict)
    if not lazy:
        output = dict(output)  # the function's own dict stays as it returned it
    for name, column_paths in paths.items():
        if lazy and name in output.keys_to_format:
            continue  # datasets writes the input's stored value
        if name not in output:
            _escape_read_column(inputs, name, column_paths, batched)
        elif not batched:
            output[name] = _escaped_where_fitting(output[name], column_paths)
        elif isinstance(output[name], list):  # an array is cast whole
            output[name] = [_escaped_where_fitting(value, column_paths) for value in output[name]]
    return output


def _call_pinned(fn: Callable, paths: dict[str, list[list]], batched: bool, /, *args, **kwargs) -> Any:
    return _escape_pinned(fn(*args, **kwargs), args[0] if args else None, paths, batched)


async def _await_pinned(fn: Callable, paths: dict[str, list[list]], batched: bool, /, *args, **kwargs) -> Any:
    return _escape_pinned(await fn(*args, **kwargs), args[0] if args else None, paths, batched)


def build_pinned_map_fn(fn: Callable, features: Features, *, batched: bool) -> Callable:
    """``fn`` for a ``map`` given ``features``, each str of JSON text it returns or reads at a ``Json`` leaf of them
    encoded once more, so it reads back as that str; ``fn`` itself when ``features`` holds no ``Json`` leaf. A
    coroutine function stays one: ``datasets`` picks its async path off the callable."""
    paths = _json_paths(features)
    if not paths:
        return fn
    return functools.partial(_await_pinned if inspect.iscoroutinefunction(fn) else _call_pinned, fn, paths, batched)


def _value_only_in(splits: list[Dataset], column: str, other: str) -> tuple[Any, Any] | None:
    """``column``'s feature and its first value in a row where ``other`` holds None, or None where no row has one."""
    for split in splits:
        if column in split.column_names and other in split.column_names:
            only = pc.and_(pc.is_valid(split.data.column(column)), pc.is_null(split.data.column(other)))
            row = pc.index(only, True).as_py()
            if row >= 0:
                return split.features[column], split[row][column]
    return None


def _merged_split(split: Dataset, retyped: set[str]) -> Dataset:
    """``split`` without its temporary columns, each of a retyped column that holds a value in that column's place."""
    temporaries = [name for name in split.column_names if name.startswith(_TEMPORARY_PREFIX)]
    if not temporaries:
        return split
    order = [name for name in split.column_names if name not in temporaries]
    renames = {
        temporary: name
        for temporary in temporaries
        if (name := temporary.removeprefix(_TEMPORARY_PREFIX)) in retyped
        and split.data.column(temporary).null_count < split.num_rows
    }
    split = split.remove_columns([*renames.values(), *(name for name in temporaries if name not in renames)])
    return split.rename_columns(renames).select_columns(order) if renames else split


def merge_retyped_columns(mapped: Dataset | DatasetDict, operation: str) -> Dataset | DatasetDict:
    """``mapped`` with each temporary column that holds a value in its input column's place, the others dropped.
    Raises where a column holds a value of each shape, in one split or across splits: what workers or splits that each
    saw one shape leave."""
    splits = list(mapped.values()) if isinstance(mapped, DatasetDict) else [mapped]
    retyped = set()
    for temporary in dict.fromkeys(
        name for split in splits for name in split.column_names if name.startswith(_TEMPORARY_PREFIX)
    ):
        name = temporary.removeprefix(_TEMPORARY_PREFIX)
        moved = _value_only_in(splits, temporary, name)
        if moved is None:
            continue
        kept = _value_only_in(splits, name, temporary)
        if kept is not None:
            raise _mixed_shapes_error(operation, name, *kept, moved[1])
        retyped.add(name)
    if isinstance(mapped, Dataset):
        return _merged_split(mapped, retyped)
    return DatasetDict({name: _merged_split(split, retyped) for name, split in mapped.items()})
