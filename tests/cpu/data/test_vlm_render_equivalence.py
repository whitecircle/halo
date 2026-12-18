#!/usr/bin/env python3
"""Offline-baked VLM tokenization equals what the runtime VLM path renders for the same row, over one Arrow dataset:
any image row gives every text part a null ``image`` key. Image rows have no baked form, since every VLM
processor emits ``mm_token_type_ids``, so they must reach the schema refusal."""

import base64
import io

import numpy as np
import pytest
from datasets import Dataset, Features, Value
from PIL import Image

from halo.data.collators.vlm import VLMDataCollator
from halo.data.pipeline.map_column_types import build_pinned_map_fn
from halo.data.pipeline.vlm_rows import _VLM_SIGNATURE_COLUMNS, build_vlm_row_processor, vlm_map_features
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_vlm_dataset
from halo.data.turn_markers import resolve_eos_token_ids
from tests.common.models import PINNED_REVISIONS, QWEN2_5_VL_3B, QWEN3_VL_2B
from tests.common.tokenizers import load_cached_processor

# Processor-only snapshots are enough (no weights are loaded), at their pinned revisions. Two template
# dialects, so a divergence only one of them expresses cannot pass unnoticed.
PROCESSORS = [(name, PINNED_REVISIONS[name]) for name in (QWEN2_5_VL_3B, QWEN3_VL_2B)]

MAX_LENGTH = 8192

# A conversation column whose content parts declare the image key every part of a mixed dataset carries after the Arrow
# round-trip, null on text parts.
_UNIONED_CONVERSATION_FEATURES = Features(
    {
        "conversation": [
            {
                "role": Value("string"),
                "content": [{"type": Value("string"), "text": Value("string"), "image": Value("string")}],
            }
        ]
    }
)


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """Fresh coordinated-op cache per test: a stale cache hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _image(seed: int, height: int = 100, width: int = 140) -> Image.Image:
    return Image.fromarray(np.random.RandomState(seed).randint(0, 255, (height, width, 3), dtype=np.uint8))


def _data_uri(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image;base64," + base64.b64encode(buf.getvalue()).decode()


def _string_content_dataset() -> Dataset:
    return Dataset.from_list(
        [
            {
                "conversation": [
                    {"role": "user", "content": "What is 2 + 2?"},
                    {"role": "assistant", "content": "2 + 2 equals 4."},
                ]
            }
        ]
    )


def _parts_content_dataset() -> Dataset:
    return Dataset.from_list(
        [
            {
                "conversation": [
                    {"role": "user", "content": [{"type": "text", "text": "What is 2 + 2?"}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "2 + 2 equals 4."}]},
                ]
            }
        ]
    )


def _arrow_unioned_text_dataset() -> Dataset:
    """Text rows carrying the null ``image`` key Arrow gives every part of a mixed split."""
    return Dataset.from_list(
        [
            {
                "conversation": [
                    {"role": "user", "content": [{"type": "text", "text": "What is 2 + 2?", "image": None}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "2 + 2 equals 4.", "image": None}]},
                ]
            }
        ],
        features=_UNIONED_CONVERSATION_FEATURES,
    )


TEXT_DATASETS = {
    "arrow_unioned_parts": _arrow_unioned_text_dataset,
    "parts_content": _parts_content_dataset,
    "string_content": _string_content_dataset,
}


def _embedded_image_dataset() -> Dataset:
    return Dataset.from_list(
        [
            {
                "conversation": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": _data_uri(_image(0))},
                            {"type": "text", "text": "What is it?"},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": "A noise patch."}]},
                ]
            }
        ]
    )


def _multi_image_dataset() -> Dataset:
    return Dataset.from_list(
        [
            {
                "conversation": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": _data_uri(_image(1))},
                            {"type": "image", "image": _data_uri(_image(2, 224, 224))},
                            {"type": "text", "text": "Compare them."},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": "Both are noise."}]},
                ]
            }
        ]
    )


def _images_column_dataset() -> Dataset:
    """The hub VLM shape: images live in their own column, not in the message content."""
    return Dataset.from_list(
        [
            {
                "conversation": [
                    {"role": "user", "content": "Describe the picture."},
                    {"role": "assistant", "content": "Noise."},
                ],
                "images": [_image(3)],
            }
        ]
    )


IMAGE_DATASETS = {
    "embedded_image": (_embedded_image_dataset, None),
    "images_column": (_images_column_dataset, "images"),
    "multi_image": (_multi_image_dataset, None),
}


def _preprocessing_config(images_field: str | None) -> PreprocessingConfig:
    return PreprocessingConfig(
        model_name_or_path="local/processor",
        max_length=MAX_LENGTH,
        conversation_field="conversation",
        images_field=images_field,
        is_vlm=True,
        num_proc=1,
    )


def _bake(processor, dataset: Dataset, images_field: str | None) -> Dataset:
    """The offline bake of this dataset, told the terminators the runtime collator below resolves: its
    ``local/processor`` names no model config to read them from."""
    eos_token_ids = resolve_eos_token_ids(processor.tokenizer)
    return tokenize_vlm_dataset(
        dataset, processor, _preprocessing_config(images_field), "train", eos_token_ids=eos_token_ids
    )


def _runtime_batch(processor, dataset: Dataset, images_field: str | None) -> dict:
    """The batch an untouched runtime VLM SFT run builds from this dataset's single row."""
    process = build_vlm_row_processor(conversation_field="conversation", images_field=images_field)
    mapped = dataset.map(
        build_pinned_map_fn(process, vlm_map_features(), batched=False),
        remove_columns=sorted(set(dataset.column_names) - set(_VLM_SIGNATURE_COLUMNS)),
        features=vlm_map_features(),
        load_from_cache_file=False,
    )
    collator = VLMDataCollator(processor, processor.tokenizer, MAX_LENGTH, train_on_completions_only=False)
    return collator([mapped[0]])


@pytest.mark.parametrize("model_name,revision", PROCESSORS)
@pytest.mark.parametrize("case", sorted(TEXT_DATASETS))
def test_offline_bake_matches_runtime_render(model_name, revision, case):
    """A mismatch means a preprocessed dataset trains on another tokenization than its config renders, silently."""
    processor = load_cached_processor(model_name, revision=revision)
    dataset = TEXT_DATASETS[case]()

    baked = _bake(processor, dataset, None)
    assert len(baked) == 1, f"{model_name} / {case}: the offline bake DROPPED the row — nothing was compared"
    batch = _runtime_batch(processor, dataset, None)

    runtime_ids = batch["input_ids"][0].tolist()
    assert baked[0]["input_ids"] == runtime_ids, (
        f"{model_name} / {case}: offline baked {len(baked[0]['input_ids'])} ids, runtime rendered {len(runtime_ids)}"
    )
    assert baked[0]["labels"] == batch["labels"][0].tolist(), f"{model_name} / {case}: baked labels diverge"
    assert baked[0]["pixel_values"] is None, f"{model_name} / {case}: a text row baked pixels"
    assert "pixel_values" not in batch, f"{model_name} / {case}: a text row collated pixels"


@pytest.mark.parametrize("model_name,revision", PROCESSORS)
@pytest.mark.parametrize("case", sorted(IMAGE_DATASETS))
def test_image_rows_reach_the_schema_capability_refusal(model_name, revision, case):
    """An extractor keying on an ``image`` key's presence trips over Arrow's null key and aborts the map with an
    ``AttributeError`` before the refusal."""
    processor = load_cached_processor(model_name, revision=revision)
    build_dataset, images_field = IMAGE_DATASETS[case]

    with pytest.raises(NotImplementedError, match="the preprocessed VLM schema cannot store"):
        _bake(processor, build_dataset(), images_field)


@pytest.mark.parametrize("model_name,revision", PROCESSORS)
@pytest.mark.parametrize("case", sorted(IMAGE_DATASETS))
def test_image_rows_render_and_collate_at_runtime(model_name, revision, case):
    """The shapes the artifact cannot store are what the runtime carries; the expanded placeholders pair the text
    with ``pixel_values``."""
    processor = load_cached_processor(model_name, revision=revision)
    build_dataset, images_field = IMAGE_DATASETS[case]

    batch = _runtime_batch(processor, build_dataset(), images_field)

    expected_images = 2 if case == "multi_image" else 1
    assert batch["image_grid_thw"].shape[0] == expected_images, f"{model_name} / {case}: image count diverges"
    # image_grid_thw counts patches; merge_size**2 of them collapse into one placeholder token.
    merge_size = processor.image_processor.merge_size
    expected_pads = int(batch["image_grid_thw"].prod(dim=-1).sum()) // merge_size**2
    image_token_id = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    assert int((batch["input_ids"] == image_token_id).sum()) == expected_pads, (
        f"{model_name} / {case}: expanded image placeholders do not match the image grid"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
