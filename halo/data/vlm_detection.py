"""VLM media column spellings, dataset evidence, and cross-rank verdicts and refusals."""

import re

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Json, Value
from datasets import Image as ImageFeature
from datasets.utils.json import get_json_field_paths_from_feature

from halo.data.conversation import (
    IMAGE_PART_PAYLOAD_KEY,
    IMAGE_PART_SOURCE_KEYS,
    IMAGE_PART_TYPE,
    conversation_carries_images,
    reject_unsupported_media_parts,
)
from halo.models.introspection.modality import is_vlm_model
from halo.runtime.consensus import agree_probe_across_ranks, reject_across_ranks

# The raw spellings a dataset ships images in, ``images`` first: TRL's vision probe reads the same pair.
VLM_RAW_IMAGE_COLUMNS = ("images", "image")

# Plus ``pixel_values``, what a preprocessed ``--is_vlm`` artifact stores its images as.
VLM_IMAGE_COLUMNS = (*VLM_RAW_IMAGE_COLUMNS, "pixel_values")

# The column of WAV clips a row's bare audio parts read by order; only the raw VLM map and its collator consume it.
VLM_AUDIO_COLUMN = "audios"

VLM_MEDIA_COLUMNS = (*VLM_IMAGE_COLUMNS, VLM_AUDIO_COLUMN)

# The forward input each medium reaches its tower through.
IMAGE_INPUT = "pixel_values"
AUDIO_INPUT = "input_features"

# The ``Json`` leaves :func:`conversation_carries_images` reads through, as ``get_json_field_paths_from_feature`` spells
# a path (``0`` steps into list items): the conversation, a message, a message's content, a content part.
_CONVERSATION_JSON_PATHS = frozenset({(), (0,), (0, "content"), (0, "content", 0)})

# A content part's ``type`` as a ``Json`` leaf, whose text is the bare string.
_PART_TYPE_JSON_PATH = (0, "content", 0, "type")

# The whitespace JSON allows between tokens.
_JSON_SPACE = "[ \\t\\n\\r]*"

# An unpaired high-surrogate escape, which ``datasets.Json``'s decoder (pandas' ujson) drops from a string.
_LONE_HIGH_SURROGATE = "\\\\u(?i:d[89ab][0-9a-f]{2})"


def _splits(dataset) -> list:
    return list(dataset.values()) if isinstance(dataset, dict) else [dataset]


def _column_names(dataset) -> set[str]:
    if dataset is None:
        return set()
    return {column for split in _splits(dataset) for column in split.column_names}


def carried_image_columns(dataset) -> set[str]:
    return _column_names(dataset) & set(VLM_IMAGE_COLUMNS)


def carried_audio_columns(dataset) -> set[str]:
    return _column_names(dataset) & {VLM_AUDIO_COLUMN}


def carried_media_columns(dataset) -> set[str]:
    return _column_names(dataset) & set(VLM_MEDIA_COLUMNS)


def _audio_column_refusal(dataset, method: str) -> str | None:
    carried = sorted(carried_audio_columns(dataset))
    if not carried:
        return None
    return (
        f"{method} does not feed audio clips to the processor, but the dataset carries {carried}. The clips would be "
        f"dropped or their placeholders would train as text. Drop the audios column, or train these rows with SFT or "
        f"distillation on the raw VLM path."
    )


def reject_audio_columns(dataset, method: str) -> None:
    """Refuse an audios column where no processor consumes it, before a map can prune it or drop its row."""
    reason = _audio_column_refusal(dataset, method)
    if reason is not None:
        raise ValueError(reason)


def reject_audio_columns_across_ranks(dataset, method: str) -> None:
    """COLLECTIVE: refuse an audios column on every rank before a method with no audio input prepares its data."""
    reject_across_ranks(_audio_column_refusal(dataset, method), f"{method} audio columns", ValueError)


def reject_image_columns(dataset, method: str) -> None:
    """Fail loud when a method with no vision path gets image columns: it prunes to the columns it names, so images
    drop silently and the run trains on text alone at full cost."""
    carried = sorted(carried_image_columns(dataset))
    if not carried:
        return
    raise ValueError(
        f"{method} is text-only, but the dataset carries the image column(s) {carried}. They would "
        f"be pruned before the first batch and the run would train on the text alone. Drop the "
        f"column(s), or train this data with a method that has a vision path (SFT, distillation, "
        f"DPO, SMPO)."
    )


def reject_preprocessed_pixel_columns(dataset, method: str) -> None:
    """Fail loud on a ``pixel_values`` column for a method whose map expands raw images itself: the map reads only the
    raw image columns and the prompt's image parts, so the run would train on the text alone."""
    carried = sorted(carried_image_columns(dataset) - set(VLM_RAW_IMAGE_COLUMNS))
    if not carried:
        return
    raise ValueError(
        f"{method} expands raw images in its own map, from the {list(VLM_RAW_IMAGE_COLUMNS)} columns or the prompt's "
        f"image parts, but the dataset carries the preprocessed column(s) {carried}. The map would skip them and the "
        f"run would train on the text alone. Train from the raw dataset, with its images in one of those columns."
    )


def _list_element_feature(feature):
    """``List``/``LargeList``/``Sequence`` or the ``[inner]`` shorthand; ``None`` when not list-shaped."""
    if isinstance(feature, (list, tuple)):
        return feature[0] if len(feature) == 1 else None
    return getattr(feature, "feature", None)


def _struct_fields(feature) -> dict | None:
    return feature if isinstance(feature, dict) else None


def _feature_carries_image(feature) -> bool:
    if isinstance(feature, ImageFeature):
        return True
    fields = _struct_fields(feature)
    if fields is not None:
        return any(_feature_carries_image(field) for field in fields.values())
    element = _list_element_feature(feature)
    return element is not None and _feature_carries_image(element)


def _content_part_fields(column_feature) -> dict | None:
    """The struct fields of a parts-form conversation column's content parts; ``None`` for any other shape."""
    messages = _struct_fields(_list_element_feature(column_feature))
    if messages is None or "content" not in messages:
        return None
    return _struct_fields(_list_element_feature(messages["content"]))


def _conversation_schema_declares_images(column_feature) -> bool:
    """A parts-form conversation column can hold image parts. Row-independent: Arrow unions the parts struct."""
    parts = _content_part_fields(column_feature)
    if parts is None:
        return False
    if IMAGE_PART_PAYLOAD_KEY in parts or not parts.keys().isdisjoint(IMAGE_PART_SOURCE_KEYS):
        return True
    return any(_feature_carries_image(field) for field in parts.values())


def _is_text_type(arrow_type: pa.DataType) -> bool:
    return (
        pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type) or pa.types.is_string_view(arrow_type)
    )


def _json_leaf_paths(column_feature) -> set[tuple]:
    return {tuple(path) for path in get_json_field_paths_from_feature(column_feature)}


def _is_decided_by_rows(column_feature) -> bool:
    """Whether rows, not the type, settle if the column holds an image part: JSON text where
    :func:`conversation_carries_images` reads (a string column, or a ``Json`` leaf in place of the conversation, a
    message, its content or a part), or a parts struct whose ``type`` can name an image no source field fills."""
    if isinstance(column_feature, Value):
        return _is_text_type(column_feature.pa_type)
    if "type" in (_content_part_fields(column_feature) or {}):
        return True
    return not _json_leaf_paths(column_feature).isdisjoint(_CONVERSATION_JSON_PATHS)


def _json_char_pattern(char: str) -> str:
    """``char`` inside a JSON string as ``datasets.Json`` decodes one: itself or its ``\\u`` escape (a surrogate pair
    past U+FFFF), after an optional unpaired high-surrogate escape."""
    units = char.encode("utf-16-be")
    escape = "".join(f"\\\\u(?i:{units[index : index + 2].hex()})" for index in range(0, len(units), 2))
    return f"(?:{_LONE_HIGH_SURROGATE})?(?:{re.escape(char)}|{escape})"


def _json_string_pattern(text: str) -> str:
    return '"' + "".join(_json_char_pattern(char) for char in text) + f'(?:{_LONE_HIGH_SURROGATE})?"'


def _image_member_pattern() -> str:
    return _json_string_pattern("type") + _JSON_SPACE + ":" + _JSON_SPACE + _json_string_pattern(IMAGE_PART_TYPE)


def _nested_json_pattern(column_feature) -> str:
    """A ``Json`` leaf inside the conversation: a message, content or part holding the image member, or, where the
    column has that leaf, a part's ``type`` alone. The second branch is asked for only there, as it slows the scan."""
    member = _image_member_pattern()
    if _PART_TYPE_JSON_PATH not in _json_leaf_paths(column_feature):
        return member
    return f"{member}|^{_JSON_SPACE}{_json_string_pattern(IMAGE_PART_TYPE)}{_JSON_SPACE}$"


def _without_string_views(arrow_type: pa.DataType) -> pa.DataType:
    """``arrow_type`` with a large string for every string view, under any depth of lists and structs."""
    if pa.types.is_string_view(arrow_type):
        return pa.large_string()
    if pa.types.is_struct(arrow_type):
        return pa.struct([field.with_type(_without_string_views(field.type)) for field in arrow_type])
    if not (
        pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type) or pa.types.is_fixed_size_list(arrow_type)
    ):
        return arrow_type
    values = arrow_type.value_field.with_type(_without_string_views(arrow_type.value_type))
    if pa.types.is_fixed_size_list(arrow_type):
        return pa.list_(values, arrow_type.list_size)
    return pa.large_list(values) if pa.types.is_large_list(arrow_type) else pa.list_(values)


def _plain_storage(array: pa.Array) -> pa.Array:
    """``array`` under any extension type, its string views cast to large strings at any depth: no regex, filter or
    take kernel reads a view."""
    if isinstance(array, pa.ExtensionArray):
        array = array.storage
    plain_type = _without_string_views(array.type)
    return array if plain_type == array.type else array.cast(plain_type)


def _regex_matches(array: pa.Array, pattern: str) -> np.ndarray:
    return pc.match_substring_regex(_plain_storage(array), pattern).fill_null(False).to_numpy(zero_copy_only=False)


def _leaf_matches(array: pa.Array, json_pattern: str) -> np.ndarray:
    """Per item of ``array``, whether a leaf under it can name an image part: ``Json`` text matching
    ``json_pattern``, or a typed string equal to the part type, as a parts struct's ``type`` holds it. A null never
    does."""
    if isinstance(array.type, pa.JsonType):
        return _regex_matches(array, json_pattern)
    array = _plain_storage(array)
    if _is_text_type(array.type):
        return pc.equal(array, IMAGE_PART_TYPE).fill_null(False).to_numpy(zero_copy_only=False)
    matches = np.zeros(len(array), dtype=bool)
    if pa.types.is_list(array.type) or pa.types.is_large_list(array.type) or pa.types.is_fixed_size_list(array.type):
        # The spanned values as stored, nulls masked after: list_flatten past null entries can ask for an empty child
        # array, which Arrow cannot build for a struct holding a Json leaf.
        if pa.types.is_fixed_size_list(array.type):
            offsets = np.arange(array.offset, array.offset + len(array) + 1) * array.type.list_size
        else:
            offsets = array.offsets.to_numpy()
        items = _leaf_matches(array.values.slice(offsets[0], offsets[-1] - offsets[0]), json_pattern)
        matches[np.repeat(np.arange(len(array)), np.diff(offsets))[items]] = True
        matches &= array.is_valid().to_numpy(zero_copy_only=False)
    elif pa.types.is_struct(array.type):
        for field in array.flatten():
            matches |= _leaf_matches(field, json_pattern)
    return matches


def _candidate_rows(array: pa.Array, column_feature) -> np.ndarray:
    """Per row of ``array``, whether its stored value can hold an image part: a superset of the rows
    :func:`conversation_carries_images` holds for, cheap to compute over the whole column. Conversation text opens a
    list and holds the image part's ``type`` member, or, in a ``Json`` column, is a string opening a list, which
    :func:`~halo.data.conversation.resolve_json_value` parses a second time."""
    if not isinstance(column_feature, (Json, Value)):
        return _leaf_matches(array, _nested_json_pattern(column_feature))
    array = _plain_storage(array)
    # One ``^\[.*member`` pattern picks the same rows at about half the speed: the member opens with a quote, which the
    # list opening cannot hold. Searching only the rows that open a list keeps prose near an anchored pattern's cost.
    opens_list = _regex_matches(array, f"^{_JSON_SPACE}\\[")
    rows = np.zeros(len(array), dtype=bool)
    rows[opens_list] = _regex_matches(array.filter(opens_list), _image_member_pattern())
    if isinstance(column_feature, Json):
        escaped_space = f"(?:[ \\t\\n\\r]|\\\\[tnr]|\\\\u(?i:00(?:20|09|0a|0d))|{_LONE_HIGH_SURROGATE})*"
        rows |= _regex_matches(array, f'^{_JSON_SPACE}"{escaped_space}{_json_char_pattern("[")}')
    return rows


def _shown_rows(split: Dataset) -> np.ndarray | None:
    """A mask over the stored rows marking those ``split`` shows, ``None`` where it shows them all: ``select``,
    ``filter`` and ``shuffle`` keep the whole table behind an indices mapping."""
    if split._indices is None:
        return None
    shown = np.zeros(split.data.num_rows, dtype=bool)
    for chunk in split._indices.column(0).chunks:
        shown[chunk.to_numpy()] = True
    return shown


def _rows_carry_images(split: Dataset, column: str) -> bool:
    """Whether a row ``split`` shows holds an image part in ``column``, stopping at the first: Arrow kernels over the
    stored values mark the rows that can, and :func:`conversation_carries_images` decides each of them."""
    feature = split.features[column]
    shown = _shown_rows(split)
    stored = split.data.column(column)
    starts = np.cumsum([0, *(len(chunk) for chunk in stored.chunks)])[:-1]
    for start, chunk in zip(starts, stored.chunks, strict=True):
        rows = np.arange(len(chunk)) if shown is None else np.flatnonzero(shown[start : start + len(chunk)])
        if not len(rows):
            continue
        view = chunk if len(rows) == len(chunk) else _plain_storage(chunk).take(rows)
        candidates = rows[_candidate_rows(view, feature)]
        for row in candidates:
            cell = split.features.decode_example({column: chunk[int(row)].as_py()})[column]
            if conversation_carries_images(cell):
                return True
    return False


def _column_embeds_images(split, column: str) -> bool:
    """By Arrow schema, or, where the type leaves it open, by every row the split shows."""
    feature = (getattr(split, "features", None) or {}).get(column)
    if _conversation_schema_declares_images(feature):
        return True
    return _is_decided_by_rows(feature) and _rows_carry_images(split, column)


def _declares_images_locally(dataset, conversation_field: str | None) -> bool:
    """An image column, or image parts embedded in the conversation, on the local slice; ``None`` declares none."""
    if dataset is None:
        return False
    if carried_image_columns(dataset):
        return True
    return any(
        _column_embeds_images(split, conversation_field)
        for split in _splits(dataset)
        if conversation_field in split.column_names
    )


def _declares_media_locally(dataset, conversation_field: str | None) -> bool:
    """An image or audio column, or image parts embedded in the conversation, on the local slice; ``None`` declares
    none."""
    return bool(carried_audio_columns(dataset)) or _declares_images_locally(dataset, conversation_field)


def dataset_image_evidence(dataset) -> str | None:
    """The declaration making ``dataset`` media data locally, or ``None``, probing every column for a consumer that
    never learns the conversation field."""
    if dataset is None:
        return None
    columns = carried_media_columns(dataset)
    if columns:
        return f"the media column(s) {sorted(columns)}"
    for split in _splits(dataset):
        for column in split.column_names or ():
            if _column_embeds_images(split, column):
                return f"image parts embedded in the {column!r} column"
    return None


def resolve_media_inputs_across_ranks(args, dataset) -> frozenset[str]:
    """COLLECTIVE: the forward inputs the run's raw data reaches its towers through, :data:`IMAGE_INPUT` for image data
    and :data:`AUDIO_INPUT` for an audios column. Each is agreed, as a presharded load answers per rank."""
    local = {
        IMAGE_INPUT: bool(getattr(args, "images_field", None))
        or _declares_images_locally(dataset, getattr(args, "conversation_field", None)),
        AUDIO_INPUT: bool(carried_audio_columns(dataset)),
    }
    return frozenset(
        name
        for name, carried in local.items()
        if agree_probe_across_ranks(carried, "the loaded dataset", f"resolve_media_inputs_across_ranks({name})")
    )


def dataset_declares_images_across_ranks(dataset, conversation_field: str | None = None) -> bool:
    """COLLECTIVE: whether a loaded dataset carries image or audio data for the VLM path. A sharded load answers per
    rank while the two arms run different coordinated operations, so the verdict is agreed on every call."""
    local = _declares_media_locally(dataset, conversation_field)
    return agree_probe_across_ranks(local, "the loaded dataset", "dataset_declares_images_across_ranks")


def reject_unsupported_media_across_ranks(
    dataset, columns: tuple[str, ...], method: str, *, reject_row=reject_unsupported_media_parts
) -> None:
    """COLLECTIVE, for rows TRL renders itself, so no renderer of ours refuses them row by row. A presharded corpus
    answers per rank, so the refusal is agreed. A text run passes ``reject_image_content``, which refuses image parts
    too."""
    reason = None
    try:
        for split in _splits(dataset):
            for column in columns:
                if column in split.column_names:
                    for conversation in split[column]:
                        reject_row(conversation, f"{method} column {column!r}")
    except ValueError as refused:
        reason = str(refused)
    reject_across_ranks(reason, f"{method} media parts", ValueError)


def reject_audio_unsupported_checkpoint_across_ranks(dataset, model_name_or_path: str, config) -> None:
    """COLLECTIVE: refuse audio rows unless the checkpoint's ``audio_config`` projects raw waveform frames straight
    into the language model. An audio encoder's ``input_features`` path is not one the audio row path covers."""
    reason = None
    audio_config = getattr(config, "audio_config", None)
    if config is not None and carried_audio_columns(dataset):
        if audio_config is None:
            reason = (
                f"The dataset carries an audios column, but {model_name_or_path!r} has audio_config=None, so its "
                f"model forward cannot consume audio even if its processor ships a feature extractor. Drop the audios "
                f"column, or train a checkpoint whose audio_config projects raw frames into the language model, as "
                f"Gemma 4 12B's does."
            )
        elif getattr(audio_config, "num_hidden_layers", 0):
            reason = (
                f"The dataset carries an audios column, but {model_name_or_path!r} routes its clips through a "
                f"{audio_config.num_hidden_layers}-layer audio encoder ({type(audio_config).__name__}). Audio rows "
                f"train only where audio_config projects raw waveform frames straight into the language model, as "
                f"Gemma 4 12B's does. Drop the audios column, or train Gemma 4 12B."
            )
    reject_across_ranks(reason, f"{model_name_or_path} audio support", ValueError)


def is_vlm_run_across_ranks(
    args,
    model_name_or_path: str,
    dataset=None,
    *,
    config=None,
    vlm_checkpoint: bool | None = None,
) -> bool:
    """COLLECTIVE: a multimodal checkpoint plus image or audio data on any rank. A natively multimodal family (Gemma
    4, Qwen3.5/3.6) is a VLM by config while its text-only recipes are text runs, so the run must also name an
    ``images_field`` or carry image or audio data. One of ``config`` or ``vlm_checkpoint`` is required."""
    if vlm_checkpoint is None:
        if config is None:
            raise ValueError(
                f"is_vlm_run_across_ranks({model_name_or_path!r}) needs the checkpoint's config or its "
                f"probe_checkpoint verdict (vlm_checkpoint)."
            )
        vlm_checkpoint = is_vlm_model(model_name_or_path, config)
    reject_audio_unsupported_checkpoint_across_ranks(dataset, model_name_or_path, config)
    local = vlm_checkpoint and bool(
        getattr(args, "images_field", None)
        or _declares_media_locally(dataset, getattr(args, "conversation_field", None))
    )
    return agree_probe_across_ranks(local, model_name_or_path, "is_vlm_run_across_ranks")
