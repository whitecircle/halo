"""Qwen4's processor files as the release ships them, at the root of a tiny checkpoint: a remote processor and tokenizer
named over in-library image and video processors, and a word-level tokenizer with the vision markers and a Jinja
template in ``tokenizer-compat/``."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from transformers import PreTrainedTokenizerFast

from halo.models.upstream.qwen4_processor import RELEASE_TOKENIZER_SUBFOLDER
from tests.common.tiny_models import word_level_tokenizer

VISION_TOKENS = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>")
COMPAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }} {% for p in m['content'] %}{% if p['type'] == 'image' %}"
    "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ p['text'] }} {% endif %}{% endfor %}<eos> {% endfor %}"
)
ASSISTANT_MARKER = "<|im_start|>assistant"
TEXT_CONVERSATION = [
    {"role": "system", "content": "Describe the image ."},
    {"role": "user", "content": "the square ?"},
    {"role": "assistant", "content": "Four ."},
]
# The release's minimum and maximum pixel counts.
MIN_PIXELS, MAX_PIXELS = 65536, 16777216
_WORDS = ("user", "assistant", "system", "Describe", "the", "image", "A", "square", "of", "noise", ".", "Four", "?")
_REMOTE_PROCESSOR = {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}
_GEOMETRY = {
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [0.5] * 3,
    "image_std": [0.5] * 3,
}
_RELEASE_FILES = {
    "processor_config.json": {"processor_class": "Qwen4VLProcessor", "auto_map": _REMOTE_PROCESSOR},
    "preprocessor_config.json": {
        "size": {"longest_edge": MAX_PIXELS, "shortest_edge": MIN_PIXELS},
        **_GEOMETRY,
        "processor_class": "Qwen4VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "auto_map": _REMOTE_PROCESSOR,
    },
    "video_preprocessor_config.json": {
        "size": {"longest_edge": 25165824, "shortest_edge": 4096},
        **_GEOMETRY,
        "processor_class": "Qwen4VLProcessor",
        "video_processor_type": "Qwen3VLVideoProcessor",
        "auto_map": _REMOTE_PROCESSOR,
    },
    "tokenizer_config.json": {
        "tokenizer_class": "Qwen4Tokenizer",
        "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
    },
}


def compat_tokenizer() -> PreTrainedTokenizerFast:
    tokenizer = word_level_tokenizer(_WORDS)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_start|>", *VISION_TOKENS]})
    tokenizer.chat_template = COMPAT_TEMPLATE
    return tokenizer


def write_release_processor_files(directory: Path) -> None:
    for name, content in _RELEASE_FILES.items():
        (directory / name).write_text(json.dumps(content))
    compat_tokenizer().save_pretrained(directory / RELEASE_TOKENIZER_SUBFOLDER)


def noise_image(side: int, seed: int = 0) -> Image.Image:
    return Image.fromarray((np.random.RandomState(seed).rand(side, side, 3) * 255).astype("uint8"))


def image_conversation(side: int = 64) -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": noise_image(side)},
                {"type": "text", "text": "Describe the image ."},
            ],
        },
        {"role": "assistant", "content": "A square of noise ."},
    ]
