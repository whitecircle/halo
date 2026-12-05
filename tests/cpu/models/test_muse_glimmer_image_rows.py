#!/usr/bin/env python
"""Muse Glimmer image rows on the raw VLM path an SFT run builds: the pinned template, the tiny processor and the
collator ``prepare_raw_vlm_split`` returns feed the tiny composite, prepared as a run prepares it. Each image holds as
many placeholders as the tower gives it, the forward and its gradients are stock transformers', the tower trains from
image rows alone, the labels mask the placeholders, and a row too long for its images raises rather than being cut."""

import copy
import itertools

import numpy as np
import pytest
import torch
import yaml
from datasets import Dataset, DatasetDict, Sequence
from datasets import Image as HFImage
from peft import get_peft_model
from PIL import Image
from trl import SFTConfig

from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.entrypoints.data_setup import apply_vision_options, prepare_raw_vlm_split
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches
from halo.model_loading.parallel.peft_setup import build_peft_config
from halo.models.introspection.module_tree import media_module_names
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model
from tests.common.tiny_processors import tiny_processor

FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]
TEMPLATE = (REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja").read_text()
LORA_RECIPE = REPO_ROOT / "examples" / "sft" / "muse_glimmer" / "muse-glimmer-30b-ultrachat-lora.yaml"
MARKER = "<|start|>assistant"
# The template's own markers, which a word-level tokenizer would split.
TEMPLATE_TOKENS = ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>"]
MEDIA_MODULES = ["model.vision_tower", "model.vision_adapter", "model.vision_projection"]
# (width, height) per image: one at the tower's 56-pixel window, then a second of another shape beside it.
ROWS = {
    "one": ([{"type": "image"}, {"type": "text", "text": "Describe the image ."}], "A square of noise .", [(56, 56)]),
    "two": (
        [{"type": "image"}, {"type": "text", "text": "Describe"}, {"type": "image"}],
        "A square .",
        [(56, 56), (112, 84)],
    ),
    "text": ([{"type": "text", "text": "Describe the image ."}], "noise .", []),
}
# Merged patches per image of "one" then "two": a 4x4 patch grid merges to 4, a 6x8 one to 12.
MERGED = [4, 4, 12]


def _noise(seed: int, width: int, height: int) -> Image.Image:
    return Image.fromarray((np.random.RandomState(seed).rand(height, width, 3) * 255).astype("uint8"))


def _split(names) -> Dataset:
    rows = []
    for index, name in enumerate(names):
        user, reply, sizes = ROWS[name]
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": [{"type": "text", "text": reply}]},
                ],
                "images": [_noise(10 * index + part, *size) for part, size in enumerate(sizes)],
            }
        )
    return Dataset.from_list(rows).cast_column("images", Sequence(HFImage()))


@pytest.fixture(scope="module")
def processor():
    processor = tiny_processor("muse_glimmer")
    processor.chat_template = TEMPLATE
    tokenizer = processor.tokenizer
    tokenizer.add_tokens(TEMPLATE_TOKENS, special_tokens=True)
    tokenizer.bos_token, tokenizer.eos_token = "<|begin_of_text|>", "<|eot|>"
    return processor


@pytest.fixture(scope="module")
def stock(processor):
    """The tiny composite as stock transformers builds it, in fp32, its placeholder ids the processor's."""
    torch.manual_seed(0)
    model = tiny_family_model(FAMILY, processor.tokenizer)
    model.config.image_token_id = processor.image_token_id
    model.config.video_token_id = processor.video_token_id
    return model.float()


def _collated(processor, stock, tmp_path, names, *, completions_only=False, max_length=512, with_images=True):
    """``(mapped train split, collator)`` from the factory an SFT run calls, over the rows ``names``; without images,
    every image part stays and the images column is emptied."""
    args = SFTScriptArguments(
        dataset=["tiny/muse-glimmer-images"],
        conversation_field="messages",
        images_field="images",
        train_on_completions_only=completions_only,
        assistant_message_template=MARKER if completions_only else None,
    )
    config = SFTConfig(
        output_dir=str(tmp_path), max_length=max_length, use_cpu=True, bf16=False, report_to="none", dataset_num_proc=1
    )
    split = _split(names)
    if not with_images:
        split = split.map(lambda row: {"images": []})
    train, _, collator = prepare_raw_vlm_split(
        DatasetDict({"train": split, "test": split}),
        args,
        config,
        processor,
        processor.tokenizer,
        stock.config,
        None,
        desc=f"muse glimmer image rows {names} {completions_only} {max_length} {with_images}",
    )
    return train, collator


def _prepared(stock, *, use_reentrant: bool = True):
    """A copy of ``stock`` taken through the load's family patches and finalization, checkpointed as a run sets it."""
    model = copy.deepcopy(stock)
    assert apply_family_patches(model.config, "sdpa") == "sdpa"
    finalize_loaded_model(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    return model.train()


def _placeholder_runs(processor, input_ids: torch.Tensor) -> list[int]:
    """Per image in batch order, the ``<|patch|>`` count between its boundary tokens; raises on any other token there."""
    runs = []
    for row in input_ids.tolist():
        starts = [i for i, token in enumerate(row) if token == processor.image_start_token_id]
        ends = [i for i, token in enumerate(row) if token == processor.image_end_token_id]
        assert len(starts) == len(ends)
        for start, end in zip(starts, ends, strict=True):
            assert set(row[start + 1 : end]) == {processor.image_token_id}
            runs.append(end - start - 1)
    return runs


def _row_losses(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Each row's mean next-token loss over its trained labels."""
    per_token = torch.nn.functional.cross_entropy(
        logits[:, :-1].transpose(1, 2), labels[:, 1:], ignore_index=LABEL_IGNORE_INDEX, reduction="none"
    )
    return per_token.sum(-1) / (labels[:, 1:] != LABEL_IGNORE_INDEX).sum(-1)


def _media_grads(model) -> dict[str, torch.Tensor | None]:
    return {name: param.grad for name, param in model.named_parameters() if ".vision_" in name}


def test_each_image_holds_the_placeholders_its_tower_features_fill(processor, stock, tmp_path):
    train, collator = _collated(processor, stock, tmp_path, ["one", "two"])
    batch = collator([train[0], train[1]])
    grid = batch["image_grid_thw"]
    assert grid.tolist() == [[1, 4, 4], [1, 4, 4], [1, 6, 8]]
    assert batch["pixel_values"].shape[0] == int(grid.prod(-1).sum())
    # Each image through the tower and projector alone, as many features as the processor wrote placeholders.
    bounds = [0, *grid.prod(-1).cumsum(0).tolist()]
    with torch.no_grad():
        alone = [
            stock.model.get_image_features(batch["pixel_values"][lo:hi], grid[i : i + 1]).pooler_output[0]
            for i, (lo, hi) in enumerate(itertools.pairwise(bounds))
        ]
        together = stock.model.get_image_features(batch["pixel_values"], grid).pooler_output
    assert [features.shape[0] for features in alone] == MERGED == _placeholder_runs(processor, batch["input_ids"])
    # The tower keeps the images apart: batched, each image's features are its own.
    for one, joint in zip(alone, together, strict=True):
        torch.testing.assert_close(joint, one, atol=1e-5, rtol=1e-5)
    assert (batch["labels"][batch["input_ids"] == processor.image_token_id] == LABEL_IGNORE_INDEX).all()


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "non_reentrant"])
def test_a_prepared_model_trains_the_stock_function_on_image_rows(processor, stock, tmp_path, use_reentrant):
    """Same logits, loss and every gradient as the stock forward with no checkpointing, on a batch of three images."""
    train, collator = _collated(processor, stock, tmp_path, ["one", "two"])
    batch = collator([train[0], train[1]])
    prepared, reference = _prepared(stock, use_reentrant=use_reentrant), copy.deepcopy(stock).train()
    ours, theirs = prepared(**batch, use_cache=False), reference(**batch, use_cache=False)
    torch.testing.assert_close(ours.logits, theirs.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ours.loss, theirs.loss, atol=1e-6, rtol=1e-6)
    ours.loss.backward()
    theirs.loss.backward()
    expected = dict(reference.named_parameters())
    for name, param in prepared.named_parameters():
        assert param.grad is not None, name
        torch.testing.assert_close(param.grad, expected[name].grad, atol=1e-5, rtol=1e-4, msg=name)

    # The last image is the second row's: new pixels there move that row's loss alone.
    moved = dict(batch, pixel_values=batch["pixel_values"].clone())
    moved["pixel_values"][-int(batch["image_grid_thw"][-1].prod()) :] *= -1
    with torch.no_grad():
        before = _row_losses(prepared(**batch, use_cache=False).logits, batch["labels"])
        after = _row_losses(prepared(**moved, use_cache=False).logits, batch["labels"])
    torch.testing.assert_close(before[0], after[0], atol=1e-6, rtol=1e-6)
    assert abs(before[1] - after[1]) > 1e-3


def test_a_row_whose_image_is_gone_while_its_placeholders_stay_is_refused(processor, stock, tmp_path):
    """At the row map, before any batch; and a batch short of one image's pixels raises in the composite's forward."""
    with pytest.raises(ValueError, match="An image part carries no source"):
        _collated(processor, stock, tmp_path, ["one"], with_images=False)
    train, collator = _collated(processor, stock, tmp_path, ["one", "two"])
    batch = collator([train[0], train[1]])
    short = dict(
        batch,
        pixel_values=batch["pixel_values"][: -int(batch["image_grid_thw"][-1].prod())],
        image_grid_thw=batch["image_grid_thw"][:-1],
    )
    with pytest.raises(ValueError, match="Image features and image tokens do not match"):
        _prepared(stock)(**short, use_cache=False)


def test_a_full_fine_tune_trains_the_tower_and_projector_from_image_rows_alone(processor, stock, tmp_path):
    train, collator = _collated(processor, stock, tmp_path, ["one", "text"])
    model = _prepared(stock)
    args = SFTScriptArguments(dataset=["tiny/muse-glimmer-images"], train_on_completions_only=False)
    apply_vision_options(args, model, ModelArguments(model_name_or_path="tiny"), processor, is_vlm=True)
    assert media_module_names(model) == MEDIA_MODULES
    model(**collator([train[1]]), use_cache=False).loss.backward()
    assert all(grad is None for grad in _media_grads(model).values())
    assert model.get_input_embeddings().weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    model(**collator([train[0]]), use_cache=False).loss.backward()
    for module in MEDIA_MODULES:
        grads = [param.grad for param in model.get_submodule(module).parameters()]
        assert all(grad is not None for grad in grads) and sum(grad.abs().sum() for grad in grads) > 0, module


def test_the_lora_recipe_leaves_the_tower_and_projector_untouched_on_image_rows(processor, stock, tmp_path):
    train, collator = _collated(processor, stock, tmp_path, ["two"])
    targets = yaml.safe_load(LORA_RECIPE.read_text())["lora_target_modules"]
    run = ModelArguments(model_name_or_path="tiny", use_peft=True, lora_r=2, lora_alpha=4, lora_target_modules=targets)
    model = _prepared(stock)
    model = get_peft_model(model, build_peft_config(model, run))
    adapted = {name for name, param in model.named_parameters() if param.requires_grad}
    assert adapted and all(".lora_" in name and ".language_model.layers." in name for name in adapted)
    model(**collator([train[0]]), use_cache=False).loss.backward()
    assert all(grad is None for grad in _media_grads(model).values())
    lora_b = [param.grad for name, param in model.named_parameters() if ".lora_B." in name]
    assert len(lora_b) == 7 * stock.config.text_config.num_hidden_layers
    assert all(grad is not None and grad.abs().sum() > 0 for grad in lora_b)


def test_freeze_vision_tower_freezes_the_tower_and_the_projector(processor, stock, tmp_path):
    """The two projector linears are named ``vision_*``, so the freeze takes them with the tower; pixels still steer."""
    train, collator = _collated(processor, stock, tmp_path, ["one"])
    model = _prepared(stock)
    args = SFTScriptArguments(
        dataset=["tiny/muse-glimmer-images"], train_on_completions_only=False, freeze_vision_tower=True
    )
    apply_vision_options(args, model, ModelArguments(model_name_or_path="tiny"), processor, is_vlm=True)
    frozen = {name for name, param in model.named_parameters() if not param.requires_grad}
    assert frozen == {name for name, _ in model.named_parameters() if name.startswith(tuple(MEDIA_MODULES))}
    batch = collator([train[0]])
    loss = model(**batch, use_cache=False).loss
    loss.backward()
    assert all(grad is None for grad in _media_grads(model).values())
    assert model.get_input_embeddings().weight.grad.abs().sum() > 0
    with torch.no_grad():
        assert model(**dict(batch, pixel_values=-batch["pixel_values"]), use_cache=False).loss != loss


def test_a_mixed_batch_gives_each_row_its_loss_alone(processor, stock, tmp_path):
    """An image row beside a text row: each row's loss is the row's alone, and the text row adds nothing to the tower's
    gradient."""
    train, collator = _collated(processor, stock, tmp_path, ["two", "text"])
    model = _prepared(stock)
    mixed = collator([train[0], train[1]])
    losses = _row_losses(model(**mixed, use_cache=False).logits, mixed["labels"])
    losses.sum().backward()
    mixed_media = {name: grad.clone() for name, grad in _media_grads(model).items()}
    model.zero_grad(set_to_none=True)
    alone = [collator([row]) for row in (train[0], train[1])]
    image_loss, text_loss = (
        _row_losses(model(**batch, use_cache=False).logits, batch["labels"])[0] for batch in alone
    )
    torch.testing.assert_close(losses, torch.stack([image_loss, text_loss]), atol=1e-5, rtol=1e-5)
    image_loss.backward()
    for name, grad in _media_grads(model).items():
        torch.testing.assert_close(mixed_media[name], grad, atol=1e-6, rtol=1e-4, msg=name)


@pytest.mark.parametrize("completions_only", [False, True], ids=["whole_row", "completions_only"])
def test_the_labels_train_the_boundary_tokens_only_where_a_whole_row_trains(
    processor, stock, tmp_path, completions_only
):
    train, collator = _collated(processor, stock, tmp_path, ["two"], completions_only=completions_only)
    batch = collator([train[0]])
    ids, labels = batch["input_ids"][0].tolist(), batch["labels"][0].tolist()
    tokens = processor.tokenizer.convert_ids_to_tokens(ids)
    trained = [token for token, label in zip(tokens, labels, strict=True) if label != LABEL_IGNORE_INDEX]
    assert all(label in (token_id, LABEL_IGNORE_INDEX) for token_id, label in zip(ids, labels, strict=True))
    assert "<|patch|>" not in trained
    if completions_only:
        reply = len(tokens) - 1 - tokens[::-1].index("<|start|>")
        assert tokens[reply + 1] == "assistant" and trained == tokens[reply:] and tokens[-1] == "<|eot|>"
    else:
        assert trained == [token for token in tokens if token != "<|patch|>"]
        assert trained.count("<|image_start|>") == trained.count("<|image_end|>") == 2


def test_a_row_cut_inside_an_image_raises_at_collation(processor, stock, tmp_path):
    """The over-length filter counts the text alone, so a row whose images expand it past ``max_length`` survives it,
    and the collator refuses the batch rather than cutting it inside the second image's placeholders."""
    train, collator = _collated(processor, stock, tmp_path, ["two"])
    full = collator([train[0]])["input_ids"][0]
    # Each image's one <|patch|> expands to its merged patches between two boundary tokens.
    text_length = len(full) - sum(merged + 1 for merged in MERGED[1:])
    patches = (full == processor.image_token_id).nonzero().flatten().tolist()
    assert patches[MERGED[1]] < text_length < patches[-1]
    train, collator = _collated(processor, stock, tmp_path, ["two"], max_length=text_length)
    assert len(train) == 1
    with pytest.raises(ValueError, match=f"{len(full)}-token sequence, {len(full) - text_length} tokens over"):
        collator([train[0]])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
