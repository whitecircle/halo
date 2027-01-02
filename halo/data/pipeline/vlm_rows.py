"""VLM row processors: hub-shape normalization, the placeholder history, images and audio clips, and the raw-VLM
training map."""

import hashlib
import json
from collections.abc import Callable
from typing import Any

import datasets
from datasets.features import Json
from datasets.utils.file_utils import xopen

from halo.data.audio_storage import cast_audio_to_storage
from halo.data.chat_render import warn_if_reply_misses_generation_prompt
from halo.data.conversation import (
    IMAGE_PART_PAYLOAD_KEY,
    IMAGE_PART_TYPE,
    is_image_placeholder,
    resolve_json_value,
    resolve_row_reasoning_effort,
    template_column_kwargs,
)
from halo.data.pipeline.coordinated_map import coordinated_filter, coordinated_map, share_from_load_rank
from halo.data.pipeline.rejected_rows import dataset_total_size, report_rejected_rows
from halo.data.render_columns import reject_missing_render_column
from halo.data.turn_markers import reject_missing_response_marker
from halo.data.vlm_detection import VLM_AUDIO_COLUMN, VLM_RAW_IMAGE_COLUMNS
from halo.data.vlm_render import (
    MESSAGE_FIELDS_KEY,
    ConversationImage,
    encode_conversation_images,
    extract_conversation_images,
    render_vlm_training_text,
    resolve_audio_clip_limits,
    validate_wav_clip,
    vlm_row_template_kwargs,
)
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort
from halo.runtime.consensus import agree_probe_across_ranks, store_join_recorded_failure
from halo.runtime.filesystem import is_fs_load_rank

# A row's history to the longest conversation its collator renders from it, for the over-length filter.
_MeasuredHistory = Callable[[list[dict[str, Any]], dict[str, Any]], list[dict[str, Any]]]


def normalize_vlm_conversation(conversation: list[dict[str, Any]], images: Any = None) -> list[dict[str, Any]]:
    """A hub conversation's messages, every key a message carries kept, also from HuggingFaceM4's ``{"user",
    "assistant"}`` pairs (FineVision, the_cauldron, Docmatix); top-level ``images`` fill placeholders, else lead the
    first user text."""
    messages: list[dict[str, Any]] = []
    for turn in conversation:
        if "role" in turn:
            content = turn.get("content")
            if isinstance(content, list):  # copy part dicts so image fill-in never mutates the source row
                content = [dict(part) for part in content]
            messages.append({**turn, "content": content})
        elif "user" in turn:
            messages.append({"role": "user", "content": turn["user"]})
            if turn.get("assistant") is not None:
                messages.append({"role": "assistant", "content": turn["assistant"]})
        else:
            raise ValueError(f"Unrecognized conversation turn shape: {sorted(turn)}")

    if images is None:
        return messages
    image_list = images if isinstance(images, (list, tuple)) else [images]
    if not image_list:
        return messages

    # Placeholders pair with the images column by order (TRL): fill in place, never inject on top.
    placeholders = [
        part
        for message in messages
        if isinstance(message["content"], list)
        for part in message["content"]
        if is_image_placeholder(part)
    ]
    if placeholders:
        if len(placeholders) != len(image_list):
            raise ValueError(
                f"Conversation carries {len(placeholders)} image placeholders but the images column "
                f"holds {len(image_list)} images — counts must match to pair them by order."
            )
        for part, img in zip(placeholders, image_list, strict=True):
            part[IMAGE_PART_PAYLOAD_KEY] = img
        return messages

    first_user = next((m for m in messages if m["role"] == "user"), None)
    if first_user is None:
        raise ValueError("images_field set but the conversation has no user turn to attach images to")
    image_parts = [{"type": IMAGE_PART_TYPE, IMAGE_PART_PAYLOAD_KEY: img} for img in image_list]
    content = first_user["content"]
    text_parts = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
    first_user["content"] = image_parts + text_parts
    return messages


def build_vlm_history(
    raw_conversation: Any,
    images: Any = None,
    *,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    audio_count: int = 0,
) -> tuple[list[dict[str, Any]], list[ConversationImage]]:
    """The history and images :func:`extract_conversation_images` makes of the conversation, its placeholders filled
    from ``images`` (:func:`normalize_vlm_conversation`). An empty conversation passes through; ``None`` or a non-JSON
    string raises as a malformed column. ``audio_count`` is the row's audio clips, which its bare audio parts pair
    with by order."""
    conversation = resolve_json_value(raw_conversation)
    if conversation is None or isinstance(conversation, str):
        raise ValueError(
            f"The conversation column holds {conversation!r}, which is no message list and no JSON text of one. Store "
            f"each row's conversation as a list of role/content messages, or as the JSON text of such a list."
        )

    return extract_conversation_images(
        normalize_vlm_conversation(conversation, images),
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        audio_count=audio_count,
    )


def _audio_clips(clips):
    """The clips of a row, including a singleton storage dict or WAV payload."""
    return (clips,) if isinstance(clips, (bytes, dict)) else clips or ()


def _audio_clip_bytes(clip) -> bytes:
    """One clip from a binary column or a hub ``Audio(decode=False)`` storage dict, never torchcodec-decoded."""
    if isinstance(clip, bytes):
        return clip
    if not isinstance(clip, dict):
        raise ValueError(f"An audios item holds {type(clip).__name__}, not WAV bytes or an Audio storage dict.")
    if clip.get("bytes") is not None:
        return clip["bytes"]
    if clip.get("path") is None:
        raise ValueError(
            "An audios item carries neither bytes nor a path; store each clip as WAV bytes or a WAV path."
        )
    with xopen(clip["path"], "rb") as handle:
        return handle.read()


def _audio_path_digest(split: datasets.Dataset) -> str | None:
    """Hash each external clip once per split. Inline bytes are already in the dataset identity."""
    feature = split.features.get(VLM_AUDIO_COLUMN)
    if isinstance(feature, (datasets.List, datasets.LargeList)):
        feature = feature.feature
    if feature is None or isinstance(feature, datasets.Value) or (isinstance(feature, dict) and "path" not in feature):
        return None

    digest = hashlib.sha256()
    seen = set()
    for clips in split[VLM_AUDIO_COLUMN]:
        for clip in _audio_clips(clips):
            if not isinstance(clip, dict) or clip.get("bytes") is not None:
                continue
            path = clip.get("path")
            if path is None or path in seen:
                continue
            with xopen(path, "rb") as handle:
                digest.update(hashlib.sha256(path.encode()).digest())
                digest.update(hashlib.file_digest(handle, "sha256").digest())
            seen.add(path)
    return digest.hexdigest() if seen else None


def _audio_path_digests(ds: datasets.DatasetDict, *, dataset_presharded: bool) -> dict[str, str | None]:
    """COLLECTIVE: each split's :func:`_audio_path_digest`, taken by the load rank for its input scope, whose ranks hold
    the same rows, or by every rank for its own rows of a presharded load. A failure raises on every rank."""
    digests, failure = {}, None
    if dataset_presharded or is_fs_load_rank():
        try:
            digests = {name: _audio_path_digest(split) for name, split in ds.items()}
        except BaseException as error:
            failure = error
    store_join_recorded_failure("vlm_audio_paths", failure, "Hashing path-backed WAV clips")
    return digests if dataset_presharded else share_from_load_rank(digests, "the WAV clip digests")


def build_vlm_row_processor(
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    images_field: str | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Images extracted and stored by :func:`encode_conversation_images`, the conversation reshaped into history, and
    the WAV clips validated and retained. No tokenizer: the render runs later in ``VLMDataCollator``, so output and
    cache key are tokenizer-independent."""

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        audios = [_audio_clip_bytes(clip) for clip in _audio_clips(row.get(VLM_AUDIO_COLUMN))]
        for clip in audios:
            validate_wav_clip(clip)
        history, images = build_vlm_history(
            row[conversation_field],
            row.get(images_field) if images_field else None,
            system_prompt=system_prompt,
            model_supports_system_role=model_supports_system_role,
            audio_count=len(audios),
        )

        # JSON keeps the column str|None; native list-of-dicts risks Arrow schema drift across rows.
        tools_json = None
        if tools_field and tools_field in row and row[tools_field] is not None:
            raw = row[tools_field]
            tools_json = raw if isinstance(raw, str) else json.dumps(raw)

        return {
            "history": history,
            "images": encode_conversation_images(images),
            VLM_AUDIO_COLUMN: audios,
            "tools_json": tools_json,
            "reasoning_effort": resolve_row_reasoning_effort(row, reasoning_effort_field),
        }

    return process_row


def vlm_map_features() -> datasets.Features:
    """Pinned because inference per shard or writer batch disagrees on a mixed dataset (string ``content`` infers
    ``string``, image parts ``Json``, no images ``List(null)``, no tools or level ``null``), failing a
    multiprocess map's shard alignment or a later batch's cast. A message's other keys ride as JSON text
    (:data:`~halo.data.vlm_render.MESSAGE_FIELDS_KEY`), as the struct drops any key it does not name."""
    return datasets.Features(
        {
            "history": [
                {"role": datasets.Value("string"), "content": Json(), MESSAGE_FIELDS_KEY: datasets.Value("string")}
            ],
            "images": datasets.Sequence(datasets.Image()),
            VLM_AUDIO_COLUMN: datasets.Sequence(datasets.Value("binary")),
            "tools_json": datasets.Value("string"),
            "reasoning_effort": datasets.Value("string"),
        }
    )


# The columns a mapped VLM dataset carries into collation: the map's output plus a preprocessed artifact's.
_VLM_SIGNATURE_COLUMNS = ("input_ids", "labels", "attention_mask", *vlm_map_features())


def _filter_vlm_over_length(
    ds,
    processor,
    tokenizer,
    max_length: int,
    num_proc: int,
    measured_history: _MeasuredHistory | None,
    eos_token_ids: frozenset[int],
    omit_message_keys: tuple[str, ...] = (),
):
    """COLLECTIVE: drop rows whose rendered text alone exceeds ``max_length``; vision tokens stay uncounted, the
    collator being the exact backstop. Raises on an audio clip at another rate than the processor reads or too long
    for its audio placeholders, and on every rank where any rank's rows were all dropped, since a presharded corpus
    counts per rank."""
    # The cache's processor signature sees the chat template and tokenizer, not the audio settings.
    audio_limits = resolve_audio_clip_limits(processor, required=False)

    def fits(row) -> bool:
        if row[VLM_AUDIO_COLUMN]:
            sampling_rate, max_samples = audio_limits or resolve_audio_clip_limits(processor)
            for clip in row[VLM_AUDIO_COLUMN]:
                validate_wav_clip(clip, sampling_rate=sampling_rate, max_samples=max_samples)
        # The collator's own render, template variables and the closed last turn included, so the filter measures the
        # sequence it collates.
        history = row["history"] if measured_history is None else measured_history(row["history"], row)
        text = render_vlm_training_text(
            processor,
            tokenizer,
            history,
            eos_token_ids,
            omit_message_keys=omit_message_keys,
            **vlm_row_template_kwargs(row),
        )
        return len(tokenizer(text, add_special_tokens=False)["input_ids"]) <= max_length

    before = dataset_total_size(ds)
    ds = coordinated_filter(
        ds,
        fits,
        desc="Dropping over-length VLM rows",
        num_proc=num_proc,
    )
    after = dataset_total_size(ds)
    if agree_probe_across_ranks(after == 0, "the VLM dataset", "every row over max_length"):
        raise ValueError(
            f"All {before} rows exceed max_length={max_length} by text alone on at least one "
            f"data-parallel rank — raise the budget."
        )
    report_rejected_rows(before, after, f"VLM over-length filtering (text tokens alone over max_length={max_length})")
    return ds


def prepare_vlm_dataset(
    ds,
    args,
    processor,
    tokenizer,
    max_length: int,
    num_proc: int,
    *,
    eos_token_ids: frozenset[int],
    keep: tuple[str, ...] = (),
    desc: str = "Processing VLM dataset",
    measured_history: _MeasuredHistory | None = None,
    dataset_presharded: bool = False,
    omit_message_keys: tuple[str, ...] = (),
):
    """Map every split, dropping columns outside the collator signature but ``keep``, then over-length rows, measured
    as the collator closes them against ``eos_token_ids``, the model's terminators. ``measured_history`` must be a
    module-level function or a partial of one, for the filter's cache key. ``dataset_presharded`` says each
    data-parallel rank holds other rows."""
    # Before the map: the collator is built after it, so a missing marker would cost the whole tokenization.
    reject_missing_response_marker(args.assistant_message_template, args.train_on_completions_only, "VLM training")
    if args.interleaved_thinking:
        raise ValueError(
            "interleaved_thinking is text-only: no supported VLM family's chat template renders a "
            "clear_thinking kwarg, so on the VLM path the flag would silently do nothing."
        )
    # The processor's own template renders these rows, which may not be the one its tokenizer was probed on.
    reject_unrendered_reasoning_effort(processor, args.reasoning_effort_field)
    warn_if_reply_misses_generation_prompt(processor)
    # Here, not per script: every consumer would otherwise train text-only on a mistyped column in silence.
    if args.images_field:
        reject_missing_render_column(ds, str(args.dataset), "images_field", args.images_field)
    cache_key_extras = {
        "conversation_field": args.conversation_field,
        "system_prompt": args.system_prompt,
        "model_supports_system_role": args.model_supports_system_role,
        **template_column_kwargs(args),
        # The run dispatch takes such a column as image data without images_field, so the map has to read it too.
        "images_field": args.images_field
        or next((column for column in VLM_RAW_IMAGE_COLUMNS if column in ds["train"].column_names), None),
    }
    process_row = build_vlm_row_processor(**cache_key_extras)
    ds = cast_audio_to_storage(ds)
    audio_digests = _audio_path_digests(ds, dataset_presharded=dataset_presharded)

    mapped = {}
    for name, split in ds.items():
        # Sorted: the list feeds the cache key, and set order is hash-randomized per process.
        dropped = sorted(set(split.column_names) - set(_VLM_SIGNATURE_COLUMNS) - set(keep))
        # Split by split: the pinned schema names every output column, and splits may type a passed-through one apart.
        passed = {column: split.features[column] for column in split.column_names if column not in dropped}
        mapped[name] = coordinated_map(
            datasets.DatasetDict({name: split}),
            process_row,
            num_proc=num_proc,
            remove_columns=dropped,
            desc=desc,
            cache_key_extras={**cache_key_extras, "audio_path_digest": audio_digests[name]},
            features=datasets.Features({**passed, **vlm_map_features()}),
            decode_images=False,
        )[name]
    return _filter_vlm_over_length(
        datasets.DatasetDict(mapped),
        processor,
        tokenizer,
        max_length,
        num_proc,
        measured_history,
        eos_token_ids,
        omit_message_keys=omit_message_keys,
    )
