"""The identity of mapped image rows: a digest per row of what the collator hands the processor, and one of the
processor that expands it."""

import hashlib
import json
from collections.abc import Iterator
from typing import Any

import numpy as np
from datasets import Dataset
from datasets.utils.file_utils import xopen

from halo.data.pipeline.coordinated_map import with_undecoded_images
from halo.data.vlm_detection import VLM_AUDIO_COLUMN
from halo.data.vlm_render import render_vlm_training_text, vlm_row_template_kwargs

IMAGE_ROWS_DIGEST = "image_rows"
PROCESSOR_DIGEST = "processor"


def _stored_image_digest(image: dict[str, Any]) -> bytes:
    """SHA-256 of an ``Image`` column value's encoded file, read from its path where the row holds only that."""
    if image["bytes"] is not None:
        return hashlib.sha256(image["bytes"]).digest()
    with xopen(image["path"], "rb") as handle:
        return hashlib.file_digest(handle, "sha256").digest()


class VLMRowDigests:
    """Digests rows as ``VLMDataCollator`` renders them, before the processor expands an image, so no image is decoded.
    An image counts by its encoded file: the same pixels encoded again are another row."""

    CHANGED_SETTINGS = (
        "processor setting such as min_pixels or max_pixels, or date where the chat template writes today's into a "
        "row without a system message (set system_prompt to avoid it)"
    )
    # Rows per Arrow batch. An array's int32 offsets end at 2 GiB, so a batch holds up to 268 MB of images a row.
    BATCH_ROWS = 8

    def __init__(
        self, processor, tokenizer, eos_token_ids: frozenset[int], *, omit_message_keys: tuple[str, ...] = ()
    ):
        self.processor = processor
        self.tokenizer = tokenizer
        self.eos_token_ids = eos_token_ids
        self.omit_message_keys = omit_message_keys

    def row_digests(self, rows: Dataset) -> Iterator[bytes]:
        """One SHA-256 per row, over its token ids and its images in order. Raises on a row with audio, which the
        digest does not cover."""
        for row in with_undecoded_images(rows):
            if row.get(VLM_AUDIO_COLUMN):
                raise ValueError("A row carries audio clips, and the digest of an image row does not cover them.")
            text = render_vlm_training_text(
                self.processor,
                self.tokenizer,
                row["history"],
                self.eos_token_ids,
                omit_message_keys=self.omit_message_keys,
                **vlm_row_template_kwargs(row),
            )
            input_ids = np.asarray(self.tokenizer(text, add_special_tokens=False)["input_ids"], dtype=np.int64)
            digest = hashlib.sha256(len(input_ids).to_bytes(8, "little") + input_ids.tobytes())
            for image in row["images"] or ():
                digest.update(_stored_image_digest(image))
            yield digest.digest()

    def split_digests(self, rows: Dataset) -> dict[str, str]:
        """``rows`` in order, and the processor's settings beside the media tokens it took from its tokenizer, which it
        writes around an image after the row's token ids are read. ``to_dict`` leaves those tokens out."""
        split = hashlib.sha256()
        for digest in self.row_digests(rows):
            split.update(digest)
        media_tokens = {
            name: value
            for name, value in vars(self.processor).items()
            if name.endswith(("_token", "_token_id", "_token_ids"))
        }
        settings = json.dumps([self.processor.to_dict(), media_tokens], sort_keys=True, default=str)
        return {
            IMAGE_ROWS_DIGEST: split.hexdigest(),
            PROCESSOR_DIGEST: hashlib.sha256(settings.encode()).hexdigest(),
        }
