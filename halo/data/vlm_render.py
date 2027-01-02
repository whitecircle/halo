"""VLM render primitives: the chat render, the processor call and its pass over a batch's distinct images, the
over-length refusal, image and audio decoding, image storage and the placeholder token ids, shared by every VLM path so
a runtime batch and an offline bake tokenize alike."""

import base64
import dataclasses
import io
import json
import wave
from typing import Any, NamedTuple, get_type_hints

import numpy as np
import torch
from datasets import Features, Sequence, Value
from datasets import Image as ImageFeature
from datasets.utils.file_utils import is_local_path, xopen
from PIL import ExifTags, Image

from halo.data.chat_render import (
    has_open_final_assistant_turn,
    render_chat_template,
    resolve_final_turn_closer,
    supports_string_content,
)
from halo.data.conversation import (
    AUDIO_PART_TYPE,
    IMAGE_PART_PAYLOAD_KEY,
    IMAGE_PART_SOURCE_KEYS,
    IMAGE_PART_TYPE,
    fold_system_into_conversation,
    reject_unsupported_media_parts,
)

# The per-image patch grid a processor emits beside ``pixel_values``: Qwen's (temporal, height, width), Nemotron's
# (height, width).
VLM_GRID_COLUMNS = ("image_grid_thw", "image_grid_hw")
# A preprocessed VLM dataset's schema, pinned on the bake (an all-None batch infers null columns).
VLM_OUTPUT_FEATURES = Features(
    {
        "input_ids": Sequence(Value("int64")),
        "attention_mask": Sequence(Value("int64")),
        "labels": Sequence(Value("int64")),
        "pixel_values": Value("binary"),
        "pixel_values_shape": Sequence(Value("int64")),
        **dict.fromkeys(VLM_GRID_COLUMNS, Sequence(Sequence(Value("int64")))),
    }
)

# Per-token processor tensors (M-RoPE): padded and swapped with ``input_ids``, never row-major concatenated.
SEQUENCE_ALIGNED_VISION_KEYS = frozenset({"mm_token_type_ids", "token_type_ids"})
# A batch's distinct images, processed once each beside the row-order inputs, their positions per image slot and the
# number of images each distinct list holds.
UNIQUE_IMAGES_KEY = "unique_images"
IMAGE_SLOTS_KEY = "image_slots"
IMAGE_LIST_SIZES_KEY = "image_list_sizes"
# The history message key holding, as JSON text, every key the message carries beside its role and content (tool calls,
# reasoning, a tool reply's call id and name): the mapped schema pins one struct for every message, which would drop a
# key it does not name, and JSON text keeps a call's arguments exact.
MESSAGE_FIELDS_KEY = "fields_json"
# An image column's read with no mode: the file's own mode, turned by its orientation tag. The VLM row schemas store
# their images under such a column, so a map reading through it sees what collation reads back.
_IMAGE_FEATURE = ImageFeature()
# The turn the image column's read gives each orientation value, as Pillow's ``ImageOps.exif_transpose`` maps them.
_ORIENTATION_TRANSPOSES = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


class ConversationImage(NamedTuple):
    """An image a conversation carries: its pixels, and the ``Image`` column value of the encoded file they decode from,
    ``None`` where they came decoded, were converted or were read past metadata the column's read fails on."""

    pixels: Image.Image
    source: dict[str, Any] | None


def vlm_row_template_kwargs(row: dict[str, Any]) -> dict[str, Any]:
    """The template variables a mapped VLM row carries, each only when it has one."""
    template_kwargs = {}
    tools = json.loads(row["tools_json"]) if row.get("tools_json") else None
    # ``is None``, not truthiness: a row declaring ``tools: []`` renders under ``tools is defined``.
    if tools is not None:
        template_kwargs["tools"] = tools
    if row.get("reasoning_effort") is not None:
        template_kwargs["reasoning_effort"] = row["reasoning_effort"]
    return template_kwargs


def decode_message_fields(message: dict[str, Any], *, omit_keys: tuple[str, ...] = ()) -> dict[str, Any]:
    """The message with the keys :func:`_encode_message_fields` folded restored; a mapped row's null slot drops.
    ``omit_keys`` drops keys before the message reaches a chat template, so a dataset field can be read for labels
    without changing the rendered text."""
    fields = message.get(MESSAGE_FIELDS_KEY)
    restored = {key: value for key, value in message.items() if key != MESSAGE_FIELDS_KEY}
    if fields:
        restored = {**restored, **json.loads(fields)}
    if omit_keys:
        return {key: value for key, value in restored.items() if key not in omit_keys}
    return restored


def _as_text_part(message: dict[str, Any]) -> dict[str, Any]:
    """The message with a non-empty string content as one text part. An empty or absent one stays, as a template
    testing the content would read an empty part as content."""
    content = message.get("content")
    return (
        {**message, "content": [{"type": "text", "text": content}]}
        if isinstance(content, str) and content
        else message
    )


def render_vlm_text(
    processor, history: list[dict[str, Any]], *, omit_message_keys: tuple[str, ...] = (), **template_kwargs
) -> str:
    """Every VLM path renders here, so an artifact, a runtime batch and a preference pair tokenize alike: each message
    whole again, its content as the row holds it, a string as a text part only under a template that writes no string
    (:func:`~halo.data.chat_render.supports_string_content`), and its tool calls' arguments as the processor's
    template takes them (:func:`render_chat_template`). ``omit_message_keys`` keeps dataset-only message keys out of
    the template's input."""
    messages = [decode_message_fields(message, omit_keys=omit_message_keys) for message in history]
    if not supports_string_content(processor):
        messages = [_as_text_part(message) for message in messages]
    return render_chat_template(processor, messages, **template_kwargs)


def render_vlm_training_text(
    processor,
    tokenizer,
    history: list[dict[str, Any]],
    eos_token_ids: frozenset[int],
    *,
    omit_message_keys: tuple[str, ...] = (),
    **template_kwargs,
) -> str:
    """A training row's render, its closing token (:func:`~halo.data.chat_render.resolve_final_turn_closer`, probed on
    the processor's template) appended where the row ends on an assistant turn the template leaves open
    (:func:`~halo.data.chat_render.has_open_final_assistant_turn`). The text takes it, not the ids: a processor
    tokenizes and pads in one call, so only there does the token reach every per-token column it builds."""
    text = render_vlm_text(processor, history, omit_message_keys=omit_message_keys, **template_kwargs)
    # The verdict the processor's ids would give: expanding a placeholder changes no token after it.
    input_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if has_open_final_assistant_turn(input_ids, history, tokenizer, eos_token_ids):
        closer = resolve_final_turn_closer(
            tokenizer,
            decode_message_fields(history[-1], omit_keys=omit_message_keys),
            eos_token_ids,
            with_tools=template_kwargs.get("tools") is not None,
            template_owner=processor,
        )
        text += tokenizer.convert_ids_to_tokens(closer)
    return text


def apply_image_pixel_bounds(processor, min_pixels: int | None, max_pixels: int | None) -> None:
    """On the loaded processor, so every collator and the exported processor config read one geometry. A smart-resize
    image processor keeps them as ``size``'s edges; anything else would ignore them in silence."""
    if min_pixels is None and max_pixels is None:
        return
    image_processor = getattr(processor, "image_processor", None)
    declared = get_type_hints(image_processor.valid_kwargs) if hasattr(image_processor, "valid_kwargs") else {}
    size = getattr(image_processor, "size", None)
    if not ({"min_pixels", "max_pixels"} <= declared.keys() and getattr(size, "longest_edge", None)):
        raise ValueError(
            f"min_pixels/max_pixels bound a smart-resize image processor's pixel count, and "
            f"{type(image_processor).__name__} resizes no such way, so it would ignore them. Drop them for this model."
        )
    image_processor.size = dataclasses.replace(
        size,
        shortest_edge=size.shortest_edge if min_pixels is None else min_pixels,
        longest_edge=size.longest_edge if max_pixels is None else max_pixels,
    )


def validate_wav_clip(data: bytes, *, sampling_rate: int | None = None, max_samples: int | None = None) -> bytes:
    """Return a complete mono PCM16 WAV clip's raw frames, checking any supplied processor rate and length limits."""
    try:
        with wave.open(io.BytesIO(data)) as clip:
            channels, width, rate = clip.getnchannels(), clip.getsampwidth(), clip.getframerate()
            declared = clip.getnframes()
            frames = clip.readframes(declared)
    except (wave.Error, EOFError) as exc:
        raise ValueError(
            f"An audio clip is not a PCM WAV file ({exc}). Store each clip as mono 16-bit PCM WAV bytes."
        ) from exc
    if (channels, width) != (1, 2) or not frames:
        raise ValueError(
            f"An audio clip holds {len(frames) // max(channels * width, 1)} frames of {channels} channel(s) at "
            f"{8 * width} bits, while the processor's feature extractor reads mono 16-bit PCM as it comes. Re-encode "
            f"the clips to mono 16-bit PCM WAV."
        )
    if len(frames) != declared * channels * width:
        raise ValueError(
            f"An audio clip's header declares {declared} frames, but its data holds {len(frames) // (channels * width)}, "
            f"so the file is truncated and would train against its full transcript. Re-export the clip as a complete "
            f"mono 16-bit PCM WAV file."
        )
    if sampling_rate is not None and rate != sampling_rate:
        raise ValueError(
            f"An audio clip is sampled at {rate} Hz, while the processor's feature extractor reads {sampling_rate} Hz "
            f"and does not resample. Re-encode the clips to mono 16-bit PCM WAV at {sampling_rate} Hz."
        )
    if max_samples is not None and declared > max_samples:
        raise ValueError(
            f"An audio clip holds {declared} samples, over the processor's {max_samples}-sample limit "
            f"({max_samples / rate:g} s). The processor would run past its audio_seq_length or truncate the "
            f"clip against the full transcript. Split or shorten the clip to at most {max_samples} samples."
        )
    return frames


def resolve_audio_clip_limits(processor, *, required: bool = True) -> tuple[int, int] | None:
    """``(sampling_rate, max_samples)``: the rate ``processor``'s feature extractor reads, and the most samples one
    clip's audio placeholders hold. If settings are missing, raises unless ``required=False``, then returns None."""
    sampling_rate = getattr(getattr(processor, "feature_extractor", None), "sampling_rate", None)
    audio_seq_length = getattr(processor, "audio_seq_length", None)
    audio_ms_per_token = getattr(processor, "audio_ms_per_token", None)
    if not required and None in (sampling_rate, audio_seq_length, audio_ms_per_token):
        return None
    if sampling_rate is None:
        raise ValueError(
            f"The data carries audio clips, but {type(processor).__name__} has no feature extractor with a "
            f"sampling_rate to read them with. Train audio rows on a checkpoint whose processor takes audio, or "
            f"drop the audios column."
        )
    if audio_seq_length is None or audio_ms_per_token is None:
        raise ValueError(
            f"{type(processor).__name__} exposes no audio_seq_length and audio_ms_per_token, so Halo cannot "
            f"refuse a clip too long for its audio placeholders. Train audio on Gemma 4 12B, or drop the audios "
            f"column."
        )
    return sampling_rate, int(audio_seq_length * audio_ms_per_token * sampling_rate / 1000)


def decode_audio(data: bytes, sampling_rate: int, max_samples: int | None = None) -> np.ndarray:
    """Validate the clip against the processor limits and return mono PCM16 as float32 samples in [-1, 1)."""
    frames = validate_wav_clip(data, sampling_rate=sampling_rate, max_samples=max_samples)
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768


def run_vlm_processor(processor, texts, row_images, *, row_audios=(), **overrides):
    """``add_special_tokens=False``, as the render carries them. ``row_images`` holds one image list per text: Gemma
    3/4 read a flat list as one text's images and refuse a batch. ``row_audios`` holds one list of WAV clips per
    text, decoded at the feature extractor's rate and passed flat in batch order, the order the processor expands
    audio placeholders in. A ``StopIteration`` (placeholder vs image count mismatch) re-raises as ``ValueError``,
    since one leaked from a collator ends the dataloader silently."""
    kwargs = {"text": texts, "return_tensors": "pt", "add_special_tokens": False, **overrides}
    if any(row_images):
        kwargs["images"] = [list(images) for images in row_images]
    if any(row_audios):
        sampling_rate, max_samples = resolve_audio_clip_limits(processor)
        kwargs["audio"] = [decode_audio(clip, sampling_rate, max_samples) for clips in row_audios for clip in clips]
    try:
        return processor(**kwargs)
    except StopIteration as exc:
        raise ValueError(
            "Processor raised StopIteration — the text's image placeholder count does not match the provided images."
        ) from exc


def process_unique_images(
    processor, texts: list[str], row_images: list[list], row_keys: list[str]
) -> dict[str, torch.Tensor] | None:
    """The processor's image tensors over each distinct image list of the batch once, rows of one key holding the same
    list, under :data:`IMAGE_SLOTS_KEY` each row's images in order as their positions among the distinct images, and
    under :data:`IMAGE_LIST_SIZES_KEY` each distinct list's image count. ``None`` where no two rows hold the same list.
    A row's text only carries its placeholders to the processor."""
    first_slot: dict[str, int] = {}
    distinct: list[int] = []
    distinct_images = 0
    slots: list[int] = []
    for row, (images, key) in enumerate(zip(row_images, row_keys, strict=True)):
        if not images:
            continue
        if key not in first_slot:
            first_slot[key] = distinct_images
            distinct.append(row)
            distinct_images += len(images)
        slots.extend(range(first_slot[key], first_slot[key] + len(images)))
    if len(distinct) == sum(bool(images) for images in row_images):
        return None
    encoded = run_vlm_processor(
        processor, [texts[row] for row in distinct], [row_images[row] for row in distinct], padding=True
    )
    images = {
        key: value
        for key, value in encoded.items()
        if key not in ("input_ids", "attention_mask") and key not in SEQUENCE_ALIGNED_VISION_KEYS
    }
    return {
        **images,
        IMAGE_SLOTS_KEY: torch.tensor(slots),
        IMAGE_LIST_SIZES_KEY: torch.tensor([len(row_images[row]) for row in distinct]),
    }


def split_unique_images(vision_inputs: dict[str, Any]) -> tuple[dict[str, torch.Tensor] | None, dict[str, Any]]:
    """``vision_inputs``' distinct images under :data:`UNIQUE_IMAGES_KEY`, if any, and the model's inputs without
    them."""
    rest = {key: value for key, value in vision_inputs.items() if key != UNIQUE_IMAGES_KEY}
    return vision_inputs.get(UNIQUE_IMAGES_KEY), rest


def reject_over_length_vlm_batch(encoded, max_length: int | None, subject: str) -> None:
    """The only point that sees the length once image placeholders expand; ``None`` disables."""
    if max_length is None:
        return
    attention_mask = encoded.get("attention_mask")
    longest = int(attention_mask.sum(dim=-1).max()) if attention_mask is not None else encoded["input_ids"].shape[-1]
    if longest <= max_length:
        return
    raise ValueError(
        f"VLM {subject} contains a {longest}-token sequence, {longest - max_length} tokens over "
        f"max_length={max_length}, and image expansion happens at collation so a text-only pre-filter "
        f"could not see it. VLM sequences cannot be truncated at collation (cutting expanded image "
        f"placeholder tokens desyncs them from pixel_values and their grid), and a runtime batch cannot "
        f"drop rows without desyncing DP ranks. Raise max_length, pre-filter over-length rows (e.g. via "
        f"dataset preprocessing), or use smaller images."
    )


def _upright(image: Image.Image) -> Image.Image:
    """``image`` turned by the orientation Pillow reads from it, its metadata left unwritten; as read where Pillow
    cannot read one."""
    try:
        orientation = image.getexif().get(ExifTags.Base.Orientation)
    except Exception:  # metadata that does not parse holds no orientation to turn by
        return image
    transpose = _ORIENTATION_TRANSPOSES.get(orientation)
    return image if transpose is None else image.transpose(transpose)


def _decode_stored(source: dict[str, Any]) -> ConversationImage:
    """``source`` read as an image column reads it. That read fails on metadata Pillow cannot read, or cannot write back
    after turning the image, and would fail again at collation, so such a file's pixels are read as stored, turned by
    their orientation where Pillow reads one, and kept as pixels; pixels that do not decode, or a missing file, raise
    in that read too."""
    try:
        return ConversationImage(_IMAGE_FEATURE.decode_example(source), source)
    except Exception:  # Pillow's metadata errors take many types; the plain read below judges the pixels
        image = Image.open(io.BytesIO(source["bytes"]) if source["bytes"] is not None else source["path"])
        image.load()
        return ConversationImage(_upright(image), None)


def _decode_image_file(path: str) -> ConversationImage:
    """The file's image in RGB, its bytes kept as the source unless the conversion changed the pixels."""
    with open(path, "rb") as file:
        image = _decode_stored({"bytes": file.read(), "path": None})
    return image if image.pixels.mode == "RGB" else ConversationImage(image.pixels.convert("RGB"), None)


def _decode_column_value(value: dict[str, Any]) -> ConversationImage:
    """An ``Image`` column's ``{"bytes", "path"}``: its bytes where present, the only part of such a value the column
    reads; else the file at its path, a local one kept as that reference, a remote one fetched here and stored."""
    if value.get("bytes") is not None:
        return _decode_stored({"bytes": value["bytes"], "path": None})
    path = value.get("path")
    if path is None:
        raise ValueError(
            f"An image given as a dict needs the encoded file under 'bytes' or its location under 'path', the keys an "
            f"Image column stores, and this one sets neither (its keys: {sorted(value)}). Give the image as such a "
            f"dict, a data URI, a file path or raw bytes."
        )
    if is_local_path(path):
        return _decode_stored({"bytes": None, "path": path})
    # Fetched once here and stored, so collation fetches nothing.
    with xopen(path, "rb") as file:
        return _decode_stored({"bytes": file.read(), "path": None})


def decode_image(image_data) -> ConversationImage:
    """A data URI, a file path (read in RGB), raw bytes, an ``Image`` column's ``{"bytes", "path"}`` or a PIL image. A
    PIL image opened from a file is read from that file and kept as its reference, as an image column stores one; any
    other is taken as decoded."""
    if isinstance(image_data, Image.Image):
        if getattr(image_data, "filename", ""):
            return _decode_column_value({"bytes": None, "path": image_data.filename})
        return ConversationImage(image_data, None)
    if isinstance(image_data, str):
        if image_data.startswith("data:image"):
            return _decode_stored({"bytes": base64.b64decode(image_data.split(",")[1]), "path": None})
        return _decode_image_file(image_data)
    if isinstance(image_data, bytes):
        return _decode_stored({"bytes": image_data, "path": None})
    if isinstance(image_data, dict):
        return _decode_column_value(image_data)
    raise ValueError(f"Unsupported image format: {type(image_data)}")


def _decode_chat_format_source(key: str, source: str) -> ConversationImage:
    """The transformers chat format's ``path``, ``base64`` and ``url``. An ``http(s)`` link in ``url`` is refused, not
    downloaded; only an ``Image`` value naming a remote file is fetched, as the column's own read fetches it."""
    if key == "base64":
        return decode_image(source if source.startswith("data:image") else base64.b64decode(source))
    if key == "url" and source.startswith(("http://", "https://")):
        raise ValueError(
            f"An image part points at the remote URL {source!r} in 'url', which the map does not download. Download the "
            f"images and point 'path' at them, or embed them in '{IMAGE_PART_PAYLOAD_KEY}' or 'base64'."
        )
    return decode_image(source.removeprefix("file://"))


def decode_image_part(part: dict[str, Any]) -> ConversationImage:
    """Presence, not truthiness, so an empty payload reaches the decoder and raises. By now the images column has filled
    every placeholder, so a part with no source has no pixels anywhere."""
    if part.get(IMAGE_PART_PAYLOAD_KEY) is not None:
        return decode_image(part[IMAGE_PART_PAYLOAD_KEY])
    for key in IMAGE_PART_SOURCE_KEYS:
        if part.get(key) is not None:
            return _decode_chat_format_source(key, part[key])
    raise ValueError(
        f"An image part carries no source ('{IMAGE_PART_PAYLOAD_KEY}' or one of {list(IMAGE_PART_SOURCE_KEYS)}) and no "
        f"images column filled it, so its placeholder would train with no pixels. Name the column with images_field."
    )


def resolve_media_token_ids(tokenizer, processor=None) -> set:
    """Image/video/audio placeholder token ids, and the audio span's open and close markers, to mask out of labels,
    unioned over every source: a missed one raises nothing, its tokens just train as text. A processor that looks up a
    token its tokenizer lacks holds the unknown token's id, which no placeholder is."""
    media_token_ids = set()
    unknown_token_id = getattr(tokenizer, "unk_token_id", None)

    for obj in (processor, getattr(processor, "tokenizer", None), tokenizer):
        for attr in (
            "image_token_id",
            "video_token_id",
            "audio_token_id",
            "boi_token_id",
            "eoi_token_id",
            "boa_token_id",
            "eoa_token_id",
            "eoa_token_index",
        ):
            token_id = getattr(obj, attr, None)
            if token_id is not None and token_id != unknown_token_id:
                media_token_ids.add(token_id)

    vocab = tokenizer.get_vocab()
    common_image_tokens = [
        "<image>",
        "<img>",
        "</img>",
        "<|image|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<image_soft_token>",
    ]
    for token in common_image_tokens:
        if token in vocab:
            media_token_ids.add(vocab[token])

    for obj in (processor, getattr(processor, "tokenizer", None), tokenizer):
        for attr in ("image_token", "audio_token", "boi_token", "eoi_token", "boa_token", "eoa_token"):
            token = getattr(obj, attr, None)
            if isinstance(token, str) and token in vocab:
                media_token_ids.add(vocab[token])

    return media_token_ids


def _encode_message_fields(message: dict[str, Any]) -> dict[str, str]:
    """A null key is Arrow's padding of one a sibling message carries, so it is no field of this message."""
    fields = {key: value for key, value in message.items() if key not in ("role", "content") and value is not None}
    if not fields:
        return {}
    try:
        return {MESSAGE_FIELDS_KEY: json.dumps(fields)}
    except TypeError as exc:
        raise ValueError(
            f"A '{message.get('role')}' message carries {sorted(fields)} beside its role and content, which the VLM "
            f"row map hands the chat template as JSON, and one holds a value JSON cannot write ({exc}). Store that "
            f"value as JSON text or drop the key from the conversation column."
        ) from exc


def _audio_placeholder(part: dict[str, Any]) -> dict[str, str]:
    """Arrow pads the keys a sibling part carries with ``None``, so any other value is an inline source."""
    inline = sorted(key for key, value in part.items() if key != "type" and value is not None)
    if inline:
        raise ValueError(
            f"An '{AUDIO_PART_TYPE}' part carries {inline}, while audio reaches the processor only from the row's "
            f"audios column, so the inline source would be dropped. Leave the part bare and put the clip in that column."
        )
    return {"type": AUDIO_PART_TYPE}


def extract_conversation_images(
    conversation: list[dict[str, Any]],
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    *,
    audio_count: int = 0,
) -> tuple[list[dict[str, Any]], list[ConversationImage]]:
    """The conversation with each image replaced by a bare placeholder, and its images, each decoded here so a broken one
    raises in the map. Each message keeps its content as given and every key it carries, those beside its role and
    content under :data:`MESSAGE_FIELDS_KEY`. ``audio_count`` is the number of clips the row's audios column holds for
    its bare audio parts to pair with by order; at 0 an audio part is refused."""
    admitted = frozenset({AUDIO_PART_TYPE}) if audio_count else frozenset()
    reject_unsupported_media_parts(conversation, "This row", admitted=admitted)
    # Without a system role the prompt is folded into the first turn, not emitted as one the template drops.
    conversation = fold_system_into_conversation(
        conversation, system_prompt, model_supports_system_role, demote_existing_system=False
    )

    history = []
    images = []
    audio_parts = 0

    for msg in conversation:
        role = msg["role"]
        content = msg.get("content")
        fields = _encode_message_fields(msg)

        if content is None or isinstance(content, str):
            # As the text path hands it over: a template may write a string apart from the same text as a part
            # (Ministral 3's tool reply, Gemma 4's system turn).
            history.append({"role": role, "content": content, **fields})
        elif isinstance(content, list):
            new_content = []
            for item in content:
                if item.get("type") == IMAGE_PART_TYPE:
                    images.append(decode_image_part(item))
                    new_content.append({"type": IMAGE_PART_TYPE})  # processor expects this placeholder
                elif item.get("type") == AUDIO_PART_TYPE:
                    audio_parts += 1
                    new_content.append(_audio_placeholder(item))
                else:
                    # Arrow pads a text part with a null image key, which templates test for (Qwen-VL).
                    new_content.append({key: value for key, value in item.items() if value is not None})

            history.append({"role": role, "content": new_content, **fields})
        else:
            raise ValueError(f"Unsupported message content type {type(content).__name__} for role '{role}'")

    if audio_parts != audio_count:
        raise ValueError(
            f"Conversation carries {audio_parts} '{AUDIO_PART_TYPE}' parts but the audios column holds {audio_count} "
            f"clips; counts must match to pair them by order."
        )
    return history, images


def _lossless_file(pixels: Image.Image) -> dict[str, Any]:
    """PNG for every mode it holds whole, a palette's transparency included, else TIFF. Neither writes an orientation:
    Pillow writes an EXIF block only when handed one, and the save is of a copy, since TIFF's writer copies a TIFF
    file's own tags, its XMP among them, by which that file's load already turned the pixels."""
    buffer = io.BytesIO()
    pixels.copy().save(buffer, format="PNG" if pixels.mode in {"1", "L", "LA", "P", "RGB", "RGBA"} else "TIFF")
    return {"bytes": buffer.getvalue(), "path": None}


def encode_conversation_images(images: list[ConversationImage]) -> list[dict[str, Any]]:
    """The ``Image`` column values storing exactly these pixels: each image's source file, else a lossless file of its
    pixels. The column's own encode would save a decoded image in its source's format, a JPEG or WebP at that encoder's
    lossy default, and a palette image with no format as TIFF, which drops the palette's transparency."""
    return [image.source if image.source is not None else _lossless_file(image.pixels) for image in images]
