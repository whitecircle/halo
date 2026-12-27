"""Mapped image rows over a tiny processor whose images keep their size, so rows differ in length and in grid."""

import io

import numpy as np
from datasets import Dataset
from PIL import Image

from halo.data.pipeline.vlm_rows import build_vlm_row_processor, vlm_map_features
from halo.data.vlm_render import apply_image_pixel_bounds
from tests.common.tiny_processors import tiny_processor

IMAGE_ROW_MARKER = "assistant"


def sized_image_processor(padding_side: str = "right"):
    """The tiny Qwen3-VL processor: one token per 32 x 32 pixels of an image."""
    processor = tiny_processor("qwen3_5_moe")
    processor.tokenizer.padding_side = padding_side
    apply_image_pixel_bounds(processor, 32**2, 256**2)
    return processor


def png_bytes(seed: int, width: int = 64, height: int = 64) -> bytes:
    pixels = np.random.RandomState(seed).randint(0, 256, (height, width, 3), dtype="uint8")
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def image_rows(*rows: tuple[str, str, tuple[dict, ...]]) -> Dataset:
    """The row map's output for ``(question, answer, images)``, each image an ``Image`` column value."""
    process = build_vlm_row_processor("messages", images_field="images")
    return Dataset.from_list(
        [
            process(
                {
                    "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
                    "images": list(images),
                }
            )
            for question, answer, images in rows
        ],
        features=vlm_map_features(),
    )


def stored(data: bytes) -> dict:
    return {"bytes": data, "path": None}
