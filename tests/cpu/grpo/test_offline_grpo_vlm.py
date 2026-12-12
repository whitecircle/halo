#!/usr/bin/env python
"""Offline GRPO on image data, off the model forward: the script's image-run dispatch and refusals, the tokenize map
that expands each group's prompt once, the collator that expands it again beside its pixels, the reference identity
that tells two images apart, and the construction refusal of a batch the per-row path would cut."""

import base64
import io
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from accelerate import PartialState
from datasets import Dataset, DatasetDict, List
from datasets import Image as ImageFeature
from PIL import ExifTags, Image, TiffTags
from tokenizers.processors import TemplateProcessing
from transformers import Qwen3Config

import scripts.training.grpo.offline as offline_script
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.collators.offline_grpo import (
    IMAGE_DIGEST_COLUMN,
    PROMPT_TEXT_COLUMN,
    VISION_INPUTS_KEY,
    OfflineGRPOVLMDataCollatorWithPadding,
)
from halo.data.vlm_detection import IMAGE_INPUT
from halo.data.vlm_render import apply_image_pixel_bounds
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints import data_setup
from halo.entrypoints.model_setup import PolicyLoad
from halo.trainers.grpo.offline.group_rows import OFFLINE_GRPO_VLM_FEATURES, _image_digest
from halo.trainers.grpo.offline.offline_rules import reject_image_batches_cut_per_row
from halo.trainers.grpo.offline.reference import OfflineGRPOReferenceMixin, _token_row_keys
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.reference_logps import token_digest
from tests.common.exif_blocks import ORIENTATION_6, exif_block
from tests.common.offline_grpo_vlm import (
    IMAGE_TOKENS,
    REPLIES,
    VLM_PROCESSOR,
    image_group,
    noise_image,
    qwen3_vl_policy,
    vlm_rows,
)
from tests.common.prefix_lm import tiny_paligemma_config, tiny_paligemma_processor
from tests.common.tiny_models import TINY_MINISTRAL3_VLM_FAMILY, TINY_QWEN3_VL_FAMILY, tiny_family_model
from tests.common.tiny_processors import tiny_processor

PartialState(cpu=True)

# The map's writer batch: a split whose first one holds no image infers a null images column there.
_MAP_BATCH = 32


@pytest.fixture(autouse=True)
def _datasets_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _without_images_column(group: dict) -> dict:
    del group["images"]
    return group


def _path_part_group(tmp_path) -> dict:
    """An image as a path part inside the prompt, with no images column."""
    path = tmp_path / "image.png"
    noise_image(0).save(path)
    group = _without_images_column(image_group())
    group["prompt"][0]["content"].insert(0, {"type": "image", "path": str(path)})
    return group


@pytest.mark.parametrize("shape", ["images_column", "prompt_path_parts"])
def test_a_split_whose_first_writer_batch_holds_no_image_maps(tmp_path, shape):
    """The map pins its features: inferred from a first writer batch of text groups, the images column would be typed
    null, and a later group's image would not cast to it."""
    processor = tiny_processor(VLM_PROCESSOR)
    if shape == "images_column":
        groups = [image_group() for _ in range(_MAP_BATCH)] + [image_group(noise_image(0))]
    else:
        groups = [_without_images_column(image_group()) for _ in range(_MAP_BATCH)] + [_path_part_group(tmp_path)]
    rows = vlm_rows(processor, groups)
    assert len(rows) == 2 * (_MAP_BATCH + 1)
    assert rows[0]["images"] == []
    assert [image.size for image in rows[-1]["images"]] == [(56, 56)]
    image_tokens = rows[-1]["prompt_input_ids"].count(processor.image_token_id)
    assert image_tokens == IMAGE_TOKENS
    assert rows[0][IMAGE_DIGEST_COLUMN] != rows[-1][IMAGE_DIGEST_COLUMN]


def test_a_changed_pixel_bound_maps_the_split_again():
    """The map stores the ids its processor expanded, so a cache reused across a new max_pixels would keep the old
    image token count, and the collator would refuse every image row at the step."""
    processor = tiny_processor(VLM_PROCESSOR)
    groups = [image_group(noise_image(0))]
    assert vlm_rows(processor, groups)[0]["prompt_input_ids"].count(processor.image_token_id) == IMAGE_TOKENS
    apply_image_pixel_bounds(processor, None, 32 * 32)
    assert vlm_rows(processor, groups)[0]["prompt_input_ids"].count(processor.image_token_id) == 1


def test_every_completion_of_a_group_keeps_its_images():
    rows = vlm_rows(tiny_processor(VLM_PROCESSOR), [image_group(noise_image(0))])
    assert len(rows) == len(REPLIES)
    assert len({row[IMAGE_DIGEST_COLUMN] for row in rows}) == 1
    assert all(len(row["images"]) == 1 for row in rows)
    assert rows["group_size"] == [len(REPLIES)] * len(REPLIES)


def _jpeg(seed: int = 0, exif: bytes | None = None) -> bytes:
    """A noise image as a quality-95 JPEG; given ``exif``, carrying that block beside a JFIF density."""
    buffer = io.BytesIO()
    noise_image(seed).save(buffer, format="JPEG", quality=95, **({"exif": exif, "dpi": (72, 72)} if exif else {}))
    return buffer.getvalue()


def _jpeg_groups(raws: list[bytes], form: str) -> Dataset:
    """One group carrying ``raws``, in order, in an images column or as data URIs inside its prompt."""
    group = _without_images_column(image_group())
    if form == "data_uri_part":
        parts = [
            {"type": "image", "image": "data:image/jpeg;base64," + base64.b64encode(raw).decode()} for raw in raws
        ]
        group["prompt"][0]["content"][:0] = parts
        return Dataset.from_list([group])
    group["prompt"][0]["content"][:0] = [{"type": "image"} for _ in raws]
    group["images"] = [{"bytes": raw, "path": None} for raw in raws]
    return Dataset.from_list([group]).cast_column("images", List(ImageFeature()))


@pytest.mark.parametrize("form", ["images_column", "data_uri_part"])
def test_the_map_stores_each_image_as_its_source_file(form):
    """The image column would save a decoded JPEG again at quality 75, so the collator, the forward and the reference
    identity would read other pixels than the source's."""
    raw = _jpeg()

    rows = vlm_rows(tiny_processor(VLM_PROCESSOR), _jpeg_groups([raw], form))

    assert rows.with_format("arrow")["images"].to_pylist() == [[{"bytes": raw, "path": None}]] * len(REPLIES)
    assert rows[0][IMAGE_DIGEST_COLUMN] == _image_digest(rows[0]["images"])


@pytest.mark.parametrize("form", ["images_column", "data_uri_part"])
def test_a_group_with_two_images_stores_expands_and_hashes_both(form):
    """Without the later image's tokens the collator's id check would refuse the row, and without its pixels in the
    digest two groups that differ only there would share a reference entry."""
    raws = [_jpeg(seed=0), _jpeg(seed=1)]
    processor = tiny_processor(VLM_PROCESSOR)

    rows = vlm_rows(processor, _jpeg_groups(raws, form))

    assert rows.with_format("arrow")["images"].to_pylist()[0] == [{"bytes": raw, "path": None} for raw in raws]
    assert rows[0]["prompt_input_ids"].count(processor.image_token_id) == 2 * IMAGE_TOKENS
    assert rows[0][IMAGE_DIGEST_COLUMN] == _image_digest(rows[0]["images"])


def test_the_stored_images_column_is_read_with_no_mode():
    """The map reads each image as an image column with no mode does; a mode on the stored column would hand the
    collator other pixels than the map expanded."""
    assert OFFLINE_GRPO_VLM_FEATURES["images"].feature == ImageFeature()


# EXIF blocks the image column's read raises on, each with the turn the map gives the pixels: a TIFF header that does
# not parse, from which Pillow reads no orientation, and orientation 6 beside a Make typed as a rational, which Pillow
# reads but cannot write back after the turn.
_FAILING_EXIF = {
    "unparsable_header": (b"Exif\x00\x00\x01\x02not a TIFF header", None),
    "rational_make": (
        exif_block([ORIENTATION_6, (ExifTags.Base.Make, TiffTags.RATIONAL, 1, struct.pack("<LL", 1, 2))]),
        Image.Transpose.ROTATE_270,
    ),
}


@pytest.mark.parametrize("exif", list(_FAILING_EXIF))
@pytest.mark.parametrize("form", ["images_column", "data_uri_part"])
def test_a_group_whose_image_metadata_fails_the_column_read_maps(form, exif):
    """The image column's read of such a file raises, at collation as in the map, so the map stores the pixels it reads
    losslessly, turned upright where Pillow reads an orientation."""
    block, turn = _FAILING_EXIF[exif]
    raw = _jpeg(exif=block)
    read = Image.open(io.BytesIO(raw))
    read.load()
    if turn is not None:
        read = read.transpose(turn)

    rows = vlm_rows(tiny_processor(VLM_PROCESSOR), _jpeg_groups([raw], form))

    stored = rows.with_format("arrow")["images"].to_pylist()[0][0]
    assert Image.open(io.BytesIO(stored["bytes"])).format == "PNG"
    assert (rows[0]["images"][0].size, rows[0]["images"][0].tobytes()) == (read.size, read.tobytes())
    assert rows[0][IMAGE_DIGEST_COLUMN] == _image_digest([read])


def test_a_group_over_the_budget_once_its_image_expands_is_dropped():
    """The text tokens alone fit; the expanded placeholders do not, and no cut runs through them."""
    processor = tiny_processor(VLM_PROCESSOR)
    text_prompt = len(vlm_rows(processor, [image_group()])[0]["prompt_input_ids"])
    rows = vlm_rows(processor, [image_group(), image_group(noise_image(0))], max_prompt_length=text_prompt)
    assert set(rows["group_id"]) == {0}
    with pytest.raises(ValueError, match="Every training group was dropped"):
        vlm_rows(processor, [image_group(noise_image(0))], max_prompt_length=text_prompt)


def test_a_completion_carrying_an_image_is_refused(tmp_path):
    path = tmp_path / "image.png"
    noise_image(1).save(path)
    group = image_group(noise_image(0))
    group["completions"][0][0]["content"].insert(0, {"type": "image", "path": str(path)})
    with pytest.raises(ValueError, match="a completion carries an image"):
        vlm_rows(tiny_processor(VLM_PROCESSOR), [group])


def _collator(processor, **kwargs) -> OfflineGRPOVLMDataCollatorWithPadding:
    return OfflineGRPOVLMDataCollatorWithPadding(
        pad_token_id=processor.tokenizer.pad_token_id, processor=processor, **kwargs
    )


def _bos_processor():
    """A processor whose tokenizer emits a BOS that the render, run without special tokens, leaves out."""
    processor = tiny_processor(VLM_PROCESSOR)
    tokenizer = processor.tokenizer
    tokenizer.add_special_tokens({"bos_token": "<bos>"})
    tokenizer.backend_tokenizer.post_processor = TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", tokenizer.bos_token_id)]
    )
    return processor


@pytest.mark.parametrize("bos", [False, True], ids=["no_bos", "bos_prepended"])
def test_the_collator_expands_the_stored_prompts_beside_their_pixels(bos):
    """Per-token types cover the joined row, one at each image placeholder, a prepended BOS included; the grid and
    patches follow the image."""
    processor = _bos_processor() if bos else tiny_processor(VLM_PROCESSOR)
    rows = vlm_rows(processor, [image_group(noise_image(0)), image_group()])
    assert (rows[0]["prompt_input_ids"][0] == processor.tokenizer.bos_token_id) == bos
    batch = _collator(processor)([rows[0], rows[2]])
    input_ids, _, _, vision_inputs = OfflineGRPOTrainer._joined_rows(batch)
    assert vision_inputs is batch[VISION_INPUTS_KEY]
    assert torch.equal(vision_inputs["mm_token_type_ids"].bool(), input_ids == processor.image_token_id)
    assert vision_inputs["image_grid_thw"].tolist() == [[1, 4, 4]]
    assert vision_inputs["pixel_values"].size(0) == 16


def test_the_collator_refuses_a_prompt_that_no_longer_expands_to_the_stored_ids():
    processor = tiny_processor(VLM_PROCESSOR)
    row = dict(vlm_rows(processor, [image_group(noise_image(0))])[0])
    row[PROMPT_TEXT_COLUMN] = row[PROMPT_TEXT_COLUMN].replace("Describe", "Describe the")
    with pytest.raises(ValueError, match="no longer match"):
        _collator(processor)([row])


def _reference_digests(dataset: Dataset) -> dict[str, str]:
    return OfflineGRPOReferenceMixin.__new__(OfflineGRPOReferenceMixin)._reference_input_digests(dataset, "train")


def test_the_same_tokens_beside_another_image_take_another_reference_identity():
    processor = tiny_processor(VLM_PROCESSOR)
    first, second = (vlm_rows(processor, [image_group(noise_image(seed))]) for seed in (0, 1))
    for column in ("prompt_input_ids", "completion_input_ids"):
        assert first[column] == second[column]
    assert _reference_digests(first) != _reference_digests(second)
    assert set(_token_row_keys(first)).isdisjoint(_token_row_keys(second))


def _palette_image(palette: list[int]) -> Image.Image:
    indexes = np.random.RandomState(0).randint(0, len(palette) // 3, 56 * 56).astype("uint8")
    image = Image.frombytes("P", (56, 56), indexes.tobytes())
    image.putpalette(palette)
    return image


def test_palette_images_over_the_same_indexes_take_another_reference_identity():
    """A palette image's pixel bytes are its indexes, so the digest has to read the palette too."""
    processor = tiny_processor(VLM_PROCESSOR)
    colors = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]
    first, second = (vlm_rows(processor, [image_group(_palette_image(palette))]) for palette in (colors, colors[::-1]))
    assert first["images"][0][0].mode == "P"
    assert _reference_digests(first) != _reference_digests(second)


def test_a_text_runs_reference_identity_is_its_token_digests():
    rows = Dataset.from_dict({"prompt_input_ids": [[1, 2]], "completion_input_ids": [[3]]})
    assert _reference_digests(rows) == {column: token_digest(rows, column) for column in rows.column_names}


def _batch_sizes(train: int, evaluation: int = 1, eval_strategy: str = "no") -> SimpleNamespace:
    return SimpleNamespace(
        per_device_train_batch_size=train,
        per_device_eval_batch_size=evaluation,
        eval_strategy=eval_strategy,
        eval_on_start=False,
    )


def test_an_image_batch_the_per_row_path_would_cut_is_refused_under_fa4():
    config = tiny_family_model(TINY_QWEN3_VL_FAMILY).config
    with pytest.raises(ValueError, match="use_chunked_grpo_logprobs: false"):
        reject_image_batches_cut_per_row(_batch_sizes(2), config, "flash_attention_4")
    with pytest.raises(ValueError, match="batch of 2 rows"):
        reject_image_batches_cut_per_row(_batch_sizes(1, 2, eval_strategy="steps"), config, "flash_attention_4")
    reject_image_batches_cut_per_row(_batch_sizes(1, 2), config, "flash_attention_4")


def test_an_image_batch_the_batched_path_scores_whole_is_kept():
    reject_image_batches_cut_per_row(_batch_sizes(4), tiny_family_model(TINY_QWEN3_VL_FAMILY).config, "sdpa")


def test_a_family_reading_row_positions_is_offered_one_row_batches_alone():
    """Its chunked path is forced, so turning it off is no remedy."""
    config = tiny_family_model(TINY_MINISTRAL3_VLM_FAMILY).config
    with pytest.raises(ValueError, match="raise gradient_accumulation_steps\\.") as refused:
        reject_image_batches_cut_per_row(_batch_sizes(2), config, "sdpa")
    assert "use_chunked_grpo_logprobs: false" not in str(refused.value)


class _TrainerReached(Exception):
    """Raised by the stand-in trainer with the keyword arguments the script built it with."""


def _run_script(
    monkeypatch,
    tmp_path,
    splits: DatasetDict,
    *,
    checkpoint_config,
    policy: PolicyLoad | None = None,
    parallelism_config=None,
    kl_beta: float = 0.0,
    vlm_checkpoint: bool = True,
    **script_fields,
) -> dict:
    """The script from its parsed config to the trainer's construction, past a stand-in load of ``policy``."""
    args = OfflineGRPOScriptArguments(dataset="org/offline", **script_fields)
    config = OfflineGRPOConfig(output_dir=str(tmp_path), kl_beta=kl_beta, use_cpu=True, bf16=False, report_to="none")
    model_config = ModelArguments(model_name_or_path="local-policy")
    built = {}

    class Trainer(OfflineGRPOTrainer):
        def __init__(self, **kwargs):
            built.update(kwargs)
            raise _TrainerReached

    def load_policy(*_args, **kwargs):
        assert kwargs["vlm_run"]
        if policy is None:
            raise AssertionError("the model load ran")
        return policy

    dist_args = SimpleNamespace(init_from_scratch=False)
    monkeypatch.setattr(offline_script, "parse_script_args", lambda *_: (args, config, model_config, dist_args))
    monkeypatch.setattr(
        offline_script,
        "init_training_script",
        lambda *a, **k: SimpleNamespace(
            parallelism_config=parallelism_config or ParallelismConfig(), resume_checkpoint=None
        ),
    )
    monkeypatch.setattr(offline_script, "load_script_datasets", lambda *a, **k: (splits, False))
    for module in (data_setup, offline_script):
        monkeypatch.setattr(module, "probe_checkpoint", lambda *a, **k: (checkpoint_config, vlm_checkpoint))
    monkeypatch.setattr(offline_script, "default_padded_attn_implementation", lambda *a, **k: "sdpa")
    monkeypatch.setattr(offline_script, "load_policy_model", load_policy)
    monkeypatch.setattr(offline_script, "configure_balancing_and_build_callbacks", lambda *a, **k: [])
    monkeypatch.setattr(offline_script, "OfflineGRPOTrainer", Trainer)
    with pytest.raises(_TrainerReached):
        offline_script.main()
    return built


def _qwen3_vl_policy() -> PolicyLoad:
    processor = tiny_processor(VLM_PROCESSOR)
    return PolicyLoad(qwen3_vl_policy(processor), processor, processor.tokenizer, is_vlm=True)


def _prompt_image_splits(tmp_path) -> DatasetDict:
    split = Dataset.from_list([_path_part_group(tmp_path)])
    return DatasetDict(train=split, test=split)


def test_images_inside_the_prompt_make_an_image_run_whose_processor_takes_the_run_options(monkeypatch, tmp_path):
    policy = _qwen3_vl_policy()
    template = policy.processing_class.chat_template.replace("<eos> ", "<eos> . ")
    built = _run_script(
        monkeypatch,
        tmp_path,
        _prompt_image_splits(tmp_path),
        checkpoint_config=policy.model.config,
        policy=policy,
        min_pixels=32 * 32,
        chat_template=template,
        generate_eval_examples=False,
    )
    assert built["is_vlm"]
    processor = built["processing_class"]
    assert processor is policy.processing_class
    assert processor.chat_template == template
    assert processor.image_processor.size.shortest_edge == 32 * 32
    # The raw rows reach the trainer, which renders them through the processor.
    assert built["train_dataset"].column_names == ["prompt", "completions", "rewards"]


def test_an_image_run_training_its_tower_refuses_a_batch_holding_no_image(monkeypatch, tmp_path):
    """No images_field names the images here, so only the loaded rows tell the refusal which tower input to require."""
    policy = _qwen3_vl_policy()
    built = _run_script(
        monkeypatch,
        tmp_path,
        _prompt_image_splits(tmp_path),
        checkpoint_config=policy.model.config,
        policy=policy,
        generate_eval_examples=False,
    )
    refusal = data_setup._find_batch_refusal(built["model"])
    assert refusal is not None
    assert refusal.keywords["carried"] == {IMAGE_INPUT}


def _image_column_splits() -> DatasetDict:
    split = Dataset.from_list([image_group(noise_image(0))])
    return DatasetDict(train=split, test=split)


def test_an_image_run_on_a_prefix_lm_is_refused_before_the_model_load(monkeypatch, tmp_path):
    """Its zero token types over each completion would put the completion in the bidirectional prefix."""
    with pytest.raises(ValueError, match="Offline GRPO on image data cannot train"):
        _run_script(
            monkeypatch,
            tmp_path,
            _image_column_splits(),
            checkpoint_config=tiny_paligemma_config(tiny_paligemma_processor()),
        )


def test_image_data_on_a_text_checkpoint_is_refused_before_the_model_load(monkeypatch, tmp_path):
    """Its text path would drop the image column and train on the prompt text alone."""
    with pytest.raises(ValueError, match="is a text checkpoint, but this run declares media data"):
        _run_script(
            monkeypatch, tmp_path, _image_column_splits(), checkpoint_config=Qwen3Config(), vlm_checkpoint=False
        )


@pytest.mark.parametrize(
    ("axis", "message"), [("is_cp_mode", "context parallelism"), ("is_pp_mode", "pipeline parallelism")]
)
def test_an_image_run_under_cp_or_pp_is_refused_before_the_model_load(monkeypatch, tmp_path, axis, message):
    parallelism = SimpleNamespace(is_cp_mode=False, is_pp_mode=False)
    setattr(parallelism, axis, True)
    with pytest.raises(ValueError, match=f"does not support {message}"):
        _run_script(
            monkeypatch,
            tmp_path,
            _image_column_splits(),
            checkpoint_config=_qwen3_vl_policy().model.config,
            parallelism_config=parallelism,
        )


def test_an_image_run_refuses_generation_examples(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="generate_eval_examples"):
        _run_script(
            monkeypatch,
            tmp_path,
            _image_column_splits(),
            checkpoint_config=_qwen3_vl_policy().model.config,
            generate_eval_examples=True,
        )


@pytest.mark.parametrize("field", ["tools_field", "reasoning_effort_field"])
def test_an_image_run_refuses_a_template_column(monkeypatch, tmp_path, field):
    """The image map templates the prompt with no template column, so the column would be dropped in silence."""
    with pytest.raises(ValueError, match=field):
        _run_script(
            monkeypatch,
            tmp_path,
            _image_column_splits(),
            checkpoint_config=_qwen3_vl_policy().model.config,
            generate_eval_examples=False,
            **{field: "column"},
        )


def test_a_pixel_values_column_is_refused_before_the_model_load(monkeypatch, tmp_path):
    """It makes an image run, but the map reads only the raw image columns, so the run would train on the text."""
    split = Dataset.from_list([{**image_group(), "pixel_values": [[0.0]]}])
    with pytest.raises(ValueError, match="preprocessed column\\(s\\) \\['pixel_values'\\]"):
        _run_script(
            monkeypatch,
            tmp_path,
            DatasetDict(train=split, test=split),
            checkpoint_config=_qwen3_vl_policy().model.config,
            generate_eval_examples=False,
        )


def test_an_image_batch_the_per_row_path_would_cut_is_refused_before_the_model_load(monkeypatch, tmp_path):
    """Ministral 3's attention reads row positions, so its chunked path forwards each of the default 8 rows alone."""
    with pytest.raises(ValueError, match="batch of 8 rows one row at a time on mistral3"):
        _run_script(
            monkeypatch,
            tmp_path,
            _image_column_splits(),
            checkpoint_config=tiny_family_model(TINY_MINISTRAL3_VLM_FAMILY).config,
            generate_eval_examples=False,
        )


class _ReferenceLoadReached(Exception):
    pass


def test_an_image_runs_frozen_reference_loads_as_the_multimodal_class(monkeypatch, tmp_path):
    """The base native expert LoRA scores live takes the same pixels as the policy, so it must load with its tower."""
    loaded = {}

    def load_reference(*_args, is_vlm, **_kwargs):
        loaded["is_vlm"] = is_vlm
        raise _ReferenceLoadReached

    monkeypatch.setattr(OfflineGRPOTrainer, "requires_ref_model", classmethod(lambda cls, *args: True))
    monkeypatch.setattr(offline_script, "load_frozen_reference_model", load_reference)
    with pytest.raises(_ReferenceLoadReached):
        _run_script(
            monkeypatch,
            tmp_path,
            _image_column_splits(),
            checkpoint_config=_qwen3_vl_policy().model.config,
            policy=_qwen3_vl_policy(),
            kl_beta=0.1,
            generate_eval_examples=False,
        )
    assert loaded == {"is_vlm": True}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
