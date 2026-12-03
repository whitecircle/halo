#!/usr/bin/env python
"""Offline GRPO on image data, off the model forward: the script's image-run dispatch and refusals, the tokenize map
that expands each group's prompt once, the collator that expands it again beside its pixels, the reference identity
that tells two images apart, and the construction refusal of a batch the per-row path would cut."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from accelerate import PartialState
from datasets import Dataset, DatasetDict
from PIL import Image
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
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints import data_setup
from halo.entrypoints.model_setup import PolicyLoad
from halo.trainers.grpo.offline.offline_rules import reject_image_batches_cut_per_row
from halo.trainers.grpo.offline.reference import OfflineGRPOReferenceMixin, _token_row_keys
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.reference_logps import token_digest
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


def test_a_split_whose_first_writer_batch_holds_no_image_maps():
    processor = tiny_processor(VLM_PROCESSOR)
    rows = vlm_rows(processor, [image_group() for _ in range(_MAP_BATCH)] + [image_group(noise_image(0))])
    assert len(rows) == 2 * (_MAP_BATCH + 1)
    assert rows[0]["images"] == []
    assert [image.size for image in rows[-1]["images"]] == [(56, 56)]
    image_tokens = rows[-1]["prompt_input_ids"].count(processor.image_token_id)
    assert image_tokens == IMAGE_TOKENS
    assert rows[0][IMAGE_DIGEST_COLUMN] != rows[-1][IMAGE_DIGEST_COLUMN]


def test_every_completion_of_a_group_keeps_its_images():
    rows = vlm_rows(tiny_processor(VLM_PROCESSOR), [image_group(noise_image(0))])
    assert len(rows) == len(REPLIES)
    assert len({row[IMAGE_DIGEST_COLUMN] for row in rows}) == 1
    assert all(len(row["images"]) == 1 for row in rows)
    assert rows["group_size"] == [len(REPLIES)] * len(REPLIES)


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


def _policy(family, attn: str):
    torch.manual_seed(0)
    model = tiny_family_model(family)
    for config in (model.config, model.config.get_text_config()):
        config._attn_implementation = attn
    return model


def _batch_sizes(train: int, evaluation: int = 1, eval_strategy: str = "no") -> SimpleNamespace:
    return SimpleNamespace(
        per_device_train_batch_size=train,
        per_device_eval_batch_size=evaluation,
        eval_strategy=eval_strategy,
        eval_on_start=False,
    )


def test_an_image_batch_the_per_row_path_would_cut_is_refused_under_fa4():
    model = _policy(TINY_QWEN3_VL_FAMILY, "flash_attention_4")
    with pytest.raises(ValueError, match="use_chunked_grpo_logprobs: false"):
        reject_image_batches_cut_per_row(_batch_sizes(2), model)
    with pytest.raises(ValueError, match="batch of 2 rows"):
        reject_image_batches_cut_per_row(_batch_sizes(1, 2, eval_strategy="steps"), model)
    reject_image_batches_cut_per_row(_batch_sizes(1, 2), model)


def test_an_image_batch_the_batched_path_scores_whole_is_kept():
    reject_image_batches_cut_per_row(_batch_sizes(4), _policy(TINY_QWEN3_VL_FAMILY, "sdpa"))


def test_a_family_reading_row_positions_is_offered_one_row_batches_alone():
    """Its chunked path is forced, so turning it off is no remedy."""
    with pytest.raises(ValueError, match="raise gradient_accumulation_steps\\.") as refused:
        reject_image_batches_cut_per_row(_batch_sizes(2), _policy(TINY_MINISTRAL3_VLM_FAMILY, "sdpa"))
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

    monkeypatch.setattr(offline_script, "parse_script_args", lambda *_: (args, config, model_config, None))
    monkeypatch.setattr(
        offline_script,
        "init_training_script",
        lambda *a, **k: SimpleNamespace(
            parallelism_config=parallelism_config or ParallelismConfig(), resume_checkpoint=None
        ),
    )
    monkeypatch.setattr(offline_script, "load_script_datasets", lambda *a, **k: (splits, False))
    monkeypatch.setattr(data_setup, "probe_checkpoint", lambda *a, **k: (checkpoint_config, vlm_checkpoint))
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
    """Images as path parts inside the prompt, with no images column."""
    path = tmp_path / "image.png"
    noise_image(0).save(path)
    group = image_group()
    group["prompt"][0]["content"].insert(0, {"type": "image", "path": str(path)})
    del group["images"]
    split = Dataset.from_list([group])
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
    with pytest.raises(ValueError, match="is a text checkpoint, but this run declares image data"):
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
