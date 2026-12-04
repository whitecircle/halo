"""VLM media column spellings, dataset evidence, and cross-rank verdicts and refusals."""

from datasets import Image as ImageFeature

from halo.data.conversation import (
    IMAGE_PART_PAYLOAD_KEY,
    IMAGE_PART_SOURCE_KEYS,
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


def _conversation_schema_declares_images(column_feature) -> bool:
    """A parts-form conversation column can hold image parts. Row-independent: Arrow unions the parts struct."""
    messages = _struct_fields(_list_element_feature(column_feature))
    if messages is None or "content" not in messages:
        return False
    parts = _struct_fields(_list_element_feature(messages["content"]))
    if parts is None:
        return False
    if IMAGE_PART_PAYLOAD_KEY in parts or not parts.keys().isdisjoint(IMAGE_PART_SOURCE_KEYS):
        return True
    return any(_feature_carries_image(field) for field in parts.values())


def _column_embeds_images(split, column: str) -> bool:
    """By Arrow schema, else by its first row."""
    features = getattr(split, "features", None) or {}
    if _conversation_schema_declares_images(features.get(column)):
        return True
    return len(split) > 0 and conversation_carries_images(split[0][column])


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
    """COLLECTIVE: refuse audio rows when the checkpoint whose forward receives them declares no audio tower."""
    reason = None
    if config is not None and carried_audio_columns(dataset) and getattr(config, "audio_config", None) is None:
        reason = (
            f"The dataset carries an audios column, but {model_name_or_path!r} has audio_config=None, so its model "
            f"forward cannot consume audio even if its processor ships a feature extractor. Drop the audios column, "
            f"or train a checkpoint whose config declares an audio tower."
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
    """A multimodal checkpoint plus image or audio data, agreed across ranks once. A natively multimodal family (Gemma
    4, Qwen3.5/3.6) is a VLM by config while its text-only recipes are text runs, so the run must also name an
    ``images_field`` or carry media data. One of ``config`` or ``vlm_checkpoint`` is required."""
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
