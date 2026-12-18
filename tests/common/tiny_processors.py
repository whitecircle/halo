"""A local processor for a tiny composite: the family's own processor and image processor, at the tiny tower's geometry,
over a word-level tokenizer. A row built on one needs no released processor in the cache."""

import io
import wave
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from transformers import (
    FeatureExtractionMixin,
    Gemma4UnifiedAudioFeatureExtractor,
    Gemma4UnifiedImageProcessor,
    Gemma4UnifiedProcessor,
    Gemma4UnifiedVideoProcessor,
    MiniMaxM3VLImageProcessor,
    MiniMaxM3VLProcessor,
    MiniMaxM3VLVideoProcessor,
    MuseGlimmerImageProcessor,
    MuseGlimmerProcessor,
    MuseGlimmerVideoProcessor,
    NemotronH_Omni_Reasoning_V3ImageProcessor,
    NemotronH_Omni_Reasoning_V3Processor,
    NemotronH_Omni_Reasoning_V3VideoProcessor,
    ProcessorMixin,
    Qwen2VLImageProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from tests.common.tiny_models import word_level_tokenizer

_WORDS = "user assistant Describe the image . A square of noise".split()
_IMAGE_SIDE = 56


@dataclass(frozen=True)
class _Recipe:
    processor: type[ProcessorMixin]
    image_processor: Callable[[], object]
    # The markers the processor reads off the tokenizer, each one token, and the prompt's media placeholder.
    tokens: tuple[str, ...]
    placeholder: str
    # The processor's other required members.
    members: dict[str, Callable[[], object]]


_QWEN_VL = _Recipe(
    Qwen3VLProcessor,
    lambda: Qwen2VLImageProcessor(patch_size=16, merge_size=2, min_pixels=64**2, max_pixels=64**2),
    ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"),
    "<|vision_start|><|image_pad|><|vision_end|>",
    {"video_processor": Qwen3VLVideoProcessor},
)
_RECIPES = {
    "gemma4_unified": _Recipe(
        Gemma4UnifiedProcessor,
        Gemma4UnifiedImageProcessor,
        ("<|image|>", "<|video|>", "<boi>", "<eoi>", "<|audio|>", "<|audio>", "<audio|>"),
        "<|audio|>",
        {
            "feature_extractor": Gemma4UnifiedAudioFeatureExtractor,
            "video_processor": Gemma4UnifiedVideoProcessor,
        },
    ),
    "minimax_m3_vl": _Recipe(
        MiniMaxM3VLProcessor,
        lambda: MiniMaxM3VLImageProcessor(min_pixels=_IMAGE_SIDE**2, max_pixels=_IMAGE_SIDE**2),
        (
            MiniMaxM3VLProcessor.IMAGE_TOKEN,
            MiniMaxM3VLProcessor.VIDEO_TOKEN,
            MiniMaxM3VLProcessor.VISION_START_TOKEN,
            MiniMaxM3VLProcessor.VISION_END_TOKEN,
        ),
        MiniMaxM3VLProcessor.IMAGE_TOKEN,
        {"video_processor": MiniMaxM3VLVideoProcessor},
    ),
    "muse_glimmer": _Recipe(
        MuseGlimmerProcessor,
        MuseGlimmerImageProcessor,
        (
            "<|patch|>",
            "<|image_start|>",
            "<|image_end|>",
            "<|video|>",
            "<|vid_start|>",
            "<|vid_end|>",
            "<|vid_frame_separator|>",
        ),
        "<|patch|>",
        {"video_processor": MuseGlimmerVideoProcessor},
    ),
    "nemotron_h_omni": _Recipe(
        NemotronH_Omni_Reasoning_V3Processor,
        lambda: NemotronH_Omni_Reasoning_V3ImageProcessor(min_num_patches=16, max_num_patches=16),
        ("<image>", "<video>", "<so_embedding>", "<img>", "</img>"),
        "<image>",
        {"video_processor": NemotronH_Omni_Reasoning_V3VideoProcessor, "feature_extractor": FeatureExtractionMixin},
    ),
    "qwen3_5_moe": _QWEN_VL,
    # Qwen3.8-Flash-Next and Qwen4 build transformers' Qwen3VLProcessor at Qwen3.5's patch and merge sizes.
    "qwen4_exp": _QWEN_VL,
    "qwen4_moe": _QWEN_VL,
}
# Existing consumers sweep image rows; the unified entry has no tiny vision tower.
TINY_PROCESSOR_MODEL_TYPES = tuple(sorted(name for name in _RECIPES if name != "gemma4_unified"))


def tiny_processor(model_type: str) -> ProcessorMixin:
    recipe = _RECIPES[model_type]
    tokenizer = word_level_tokenizer(_WORDS)
    tokenizer.add_special_tokens({"additional_special_tokens": list(recipe.tokens)})
    if model_type == "gemma4_unified":
        for name, token in zip(("image", "video", "boi", "eoi", "audio", "boa", "eoa"), recipe.tokens, strict=True):
            setattr(tokenizer, f"{name}_token", token)
        tokenizer.image_token_id = tokenizer.convert_tokens_to_ids(tokenizer.image_token)
        tokenizer.audio_token_id = tokenizer.convert_tokens_to_ids(tokenizer.audio_token)
    template = (
        "{% for m in messages %}{{ m['role'] }} {% for p in m['content'] %}"
        "{% if p['type'] in ('image', 'audio') %}"
        f"{recipe.placeholder}"
        "{% else %}{{ p['text'] }} {% endif %}{% endfor %}<eos> {% endfor %}"
    )
    members = {name: build() for name, build in recipe.members.items()}
    return recipe.processor(
        image_processor=recipe.image_processor(), tokenizer=tokenizer, chat_template=template, **members
    )


def tiny_image_batch(processor: ProcessorMixin) -> dict[str, torch.Tensor]:
    """One image-bearing conversation over ``processor``, its labels masked at the image placeholders."""
    image = Image.fromarray((np.random.RandomState(0).rand(_IMAGE_SIDE, _IMAGE_SIDE, 3) * 255).astype("uint8"))
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the image ."}]},
        {"role": "assistant", "content": [{"type": "text", "text": "A square of noise ."}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False)
    batch = processor(text=[text], images=[image], return_tensors="pt")
    labels = batch["input_ids"].clone()
    labels[labels == processor.image_token_id] = -100
    return {key: value for key, value in batch.items() if torch.is_tensor(value)} | {"labels": labels}


def tiny_audio_conversation(clips: int = 1) -> list[dict]:
    return [
        {
            "role": "user",
            "content": [*({"type": "audio"} for _ in range(clips)), {"type": "text", "text": "Describe the audio ."}],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "A square of noise ."}]},
    ]


def _wav(samples: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(16_000)
        clip.writeframes((np.arange(samples) - samples // 2).astype("<i2").tobytes())
    return buffer.getvalue()


def tiny_audio_row(*samples: int) -> dict:
    """One raw VLM row holding a WAV clip of each length in ``samples``, by default one of 2,000 samples, which
    expands to four unified audio tokens."""
    samples = samples or (2000,)
    return {"history": tiny_audio_conversation(len(samples)), "images": [], "audios": [_wav(n) for n in samples]}
