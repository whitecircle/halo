#!/usr/bin/env python
"""Qwen4 image rows on the raw VLM path an SFT run builds: the release's processor files through the processor Halo
registers, the collator ``prepare_raw_vlm_split`` returns, and the tiny composite through the policy loader. Each image
holds as many placeholders as the tower gives it, the forward and its gradients are transformers' own, the tower trains
from image rows alone, the labels mask the placeholders, and the PLE n-gram history reads the placeholder ids as the
stock forward does. A frozen composite teacher or separate self-distillation reference scores the image rows as the
composite student does."""

import itertools
import shutil
from pathlib import Path

import pytest
import torch
import yaml
from datasets import Dataset, DatasetDict, Sequence
from datasets import Image as HFImage
from peft import get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen3VLProcessor, Qwen4MoeVisionModel
from trl import SFTConfig

from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.entrypoints.data_setup import apply_vision_options, prepare_raw_vlm_split
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.parallel.peft_setup import build_peft_config
from halo.models.families.qwen4_exp.ngram_table import HostNGramTable
from halo.models.introspection.module_tree import media_module_names
from halo.models.upstream.qwen4_processor import RELEASE_TOKENIZER_SUBFOLDER
from tests.common.composite_rows import noise_picture, row_losses
from tests.common.entry_scripts import logged_steps, method_scripts
from tests.common.mtp_heads import run_entry
from tests.common.qwen4_exp import packed_markers, packed_positions, transformers_forwards
from tests.common.qwen4_moe import FROZEN_COPY_RUN_FIELDS, FROZEN_COPY_RUNS, load_tiny_release_policy
from tests.common.qwen4_moe_processor import ASSISTANT_MARKER, compat_tokenizer, write_release_processor_files
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

FAMILY = TINY_MOE_VLM_FAMILIES["qwen4_moe"]
LORA_RECIPE = REPO_ROOT / "examples" / "sft" / "qwen4" / "qwen4-35b-a3b-ep8-lora.yaml"
MEDIA_MODULES = ["model.visual"]
# (width, height) per image. The release's 65,536-pixel minimum keeps a 256-pixel square at a 16 x 16 patch grid;
# the second image of "two" is wider.
ROWS = {
    "one": (
        [{"type": "image"}, {"type": "text", "text": "Describe the image ."}],
        "A square of noise .",
        [(256, 256)],
    ),
    "two": (
        [{"type": "image"}, {"type": "text", "text": "Describe"}, {"type": "image"}],
        "A square .",
        [(256, 256), (320, 256)],
    ),
    "text": ([{"type": "text", "text": "Describe the image ."}], "noise .", []),
}
# Merged patches per image of "one" then "two": 16 x 16 patches merge 2 x 2 to 64, 16 x 20 to 80.
MERGED = [64, 64, 80]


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
                "images": [noise_picture(10 * index + part, *size) for part, size in enumerate(sizes)],
            }
        )
    return Dataset.from_list(rows).cast_column("images", Sequence(HFImage()))


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> Path:
    """A tiny composite in fp32 at the compat tokenizer's vocabulary, its placeholder ids the tokenizer's, beside the
    release's processor files."""
    directory = tmp_path_factory.mktemp("qwen4_image_rows")
    tokenizer = compat_tokenizer()
    torch.manual_seed(0)
    model = tiny_family_model(FAMILY, tokenizer)
    for field, token in (
        ("image_token_id", "<|image_pad|>"),
        ("video_token_id", "<|video_pad|>"),
        ("vision_start_token_id", "<|vision_start|>"),
        ("vision_end_token_id", "<|vision_end|>"),
    ):
        setattr(model.config, field, tokenizer.convert_tokens_to_ids(token))
    model.save_pretrained(directory)
    write_release_processor_files(directory)
    return directory


@pytest.fixture(scope="module")
def processor(release) -> Qwen3VLProcessor:
    return AutoProcessor.from_pretrained(release)


def _policy(release, *, gradient_checkpointing: bool = True):
    """The composite as a run loads it, in training mode, reentrant-checkpointed as the recipes run it."""
    model, _ = load_tiny_release_policy(release, torch.float32, text_only_model=False, attn_implementation="sdpa")
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    return model.train()


def _collated(processor, model, tmp_path, names, *, completions_only=False, max_length=1024):
    args = SFTScriptArguments(
        dataset=["tiny/qwen4-images"],
        conversation_field="messages",
        images_field="images",
        train_on_completions_only=completions_only,
        assistant_message_template=ASSISTANT_MARKER if completions_only else None,
    )
    config = SFTConfig(
        output_dir=str(tmp_path), max_length=max_length, use_cpu=True, bf16=False, report_to="none", dataset_num_proc=1
    )
    split = _split(names)
    train, _, collator = prepare_raw_vlm_split(
        DatasetDict({"train": split, "test": split}),
        args,
        config,
        processor,
        processor.tokenizer,
        model.config,
        None,
        desc=f"qwen4 image rows {names} {completions_only} {max_length}",
    )
    return train, collator


def _media_grads(model) -> dict[str, torch.Tensor | None]:
    return {name: param.grad for name, param in model.named_parameters() if ".visual." in name}


def _placeholder_runs(processor, input_ids: torch.Tensor) -> list[int]:
    """Per image in batch order, the ``<|image_pad|>`` count between its boundary tokens."""
    start, end = processor.vision_start_token_id, processor.vision_end_token_id
    runs = []
    for row in input_ids.tolist():
        starts = [i for i, token in enumerate(row) if token == start]
        ends = [i for i, token in enumerate(row) if token == end]
        assert len(starts) == len(ends)
        for lo, hi in zip(starts, ends, strict=True):
            assert set(row[lo + 1 : hi]) == {processor.image_token_id}
            runs.append(hi - lo - 1)
    return runs


def test_the_policy_load_takes_the_composite_with_its_host_table(release, processor):
    model = _policy(release, gradient_checkpointing=False)
    assert type(model).__name__ == "Qwen4MoeForConditionalGeneration"
    assert isinstance(model.model.visual, Qwen4MoeVisionModel)
    assert media_module_names(model) == MEDIA_MODULES
    assert sum(isinstance(module, HostNGramTable) for module in model.modules()) == 1
    assert type(processor) is Qwen3VLProcessor
    assert processor.image_token_id == model.config.image_token_id


def test_each_image_holds_the_placeholders_its_tower_features_fill(release, processor, tmp_path):
    model = _policy(release, gradient_checkpointing=False)
    train, collator = _collated(processor, model, tmp_path, ["one", "two"])
    batch = collator([train[0], train[1]])
    grid = batch["image_grid_thw"]
    assert grid.tolist() == [[1, 16, 16], [1, 16, 16], [1, 16, 20]]
    assert batch["pixel_values"].shape[0] == int(grid.prod(-1).sum())
    bounds = [0, *grid.prod(-1).cumsum(0).tolist()]
    with torch.no_grad():
        alone = [
            model.model.get_image_features(batch["pixel_values"][lo:hi], grid[i : i + 1]).pooler_output[0]
            for i, (lo, hi) in enumerate(itertools.pairwise(bounds))
        ]
        together = model.model.get_image_features(batch["pixel_values"], grid).pooler_output
    assert [features.shape[0] for features in alone] == MERGED == _placeholder_runs(processor, batch["input_ids"])
    for one, joint in zip(alone, together, strict=True):
        torch.testing.assert_close(joint, one, atol=1e-5, rtol=1e-5)
    assert (batch["labels"][batch["input_ids"] == processor.image_token_id] == LABEL_IGNORE_INDEX).all()
    assert batch["mm_token_type_ids"].sum() == sum(MERGED)


def _stock(release):
    """The composite as stock transformers builds it from the release: its n-gram table an ``nn.Embedding``."""
    model = AutoModelForImageTextToText.from_pretrained(release, dtype=torch.float32, attn_implementation="sdpa")
    assert not any(isinstance(module, HostNGramTable) for module in model.modules())
    return model.train()


def test_a_prepared_model_trains_transformers_function_on_image_rows(release, processor, tmp_path):
    """Halo's policy, its host table and document forwards under reentrant checkpointing, against stock transformers
    with no checkpointing, on a batch of three images: the same logits, loss and every gradient but the table's, which
    Halo trains frozen."""
    prepared = _policy(release)
    train, collator = _collated(processor, prepared, tmp_path, ["one", "two"])
    batch = collator([train[0], train[1]])
    ours = prepared(**batch, use_cache=False)
    ours.loss.backward()
    with transformers_forwards():
        reference = _stock(release)
        theirs = reference(**batch, use_cache=False)
        theirs.loss.backward()
    real = batch["attention_mask"].bool()
    torch.testing.assert_close(ours.logits[real], theirs.logits[real], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ours.loss, theirs.loss, atol=1e-6, rtol=1e-6)
    expected = {name: param.grad for name, param in reference.named_parameters() if param.grad is not None}
    held = {name: param.grad for name, param in prepared.named_parameters() if param.grad is not None}
    (table,) = (name for name, _ in reference.named_parameters() if name.endswith(".ngram_embedding.weight"))
    assert set(expected) - set(held) == {table}
    for name, grad in held.items():
        torch.testing.assert_close(grad, expected[name], atol=1e-5, rtol=1e-4, msg=name)
    assert all(grad is not None and grad.abs().sum() > 0 for grad in _media_grads(prepared).values())

    moved = dict(batch, pixel_values=batch["pixel_values"].clone())
    moved["pixel_values"][-int(batch["image_grid_thw"][-1].prod()) :] *= -1
    with torch.no_grad():
        before = row_losses(prepared(**batch, use_cache=False).logits, batch["labels"])
        after = row_losses(prepared(**moved, use_cache=False).logits, batch["labels"])
    torch.testing.assert_close(before[0], after[0], atol=1e-6, rtol=1e-6)
    assert abs(before[1] - after[1]) > 1e-4


def test_the_ple_ngram_history_reads_the_placeholder_ids(release, processor, tmp_path):
    """The stock composite hands its text tower the raw ids for the PLE, placeholders included; Halo's host table
    hashes the same ids, so an image row's PLE output follows its placeholder ids and not the pixels."""
    model = _policy(release, gradient_checkpointing=False)
    train, collator = _collated(processor, model, tmp_path, ["one"])
    batch = collator([train[0]])
    ple_layer = next(layer.ple for layer in model.model.language_model.layers if layer.ple is not None)
    seen = []
    handle = ple_layer.ple_embedding.register_forward_hook(lambda _m, args, out: seen.append((args[0], out)))
    with torch.no_grad():
        model(**batch, use_cache=False)
        model(**dict(batch, pixel_values=-batch["pixel_values"]), use_cache=False)
    handle.remove()
    (ids, first), (_, second) = seen
    assert torch.equal(ids, batch["input_ids"])
    torch.testing.assert_close(first, second, atol=0, rtol=0)


def test_a_full_fine_tune_trains_the_tower_from_image_rows_alone(release, processor, tmp_path):
    model = _policy(release)
    train, collator = _collated(processor, model, tmp_path, ["one", "text"])
    args = SFTScriptArguments(dataset=["tiny/qwen4-images"], train_on_completions_only=False)
    apply_vision_options(args, model, ModelArguments(model_name_or_path="tiny"), processor, is_vlm=True, dataset=train)
    model(**collator([train[1]]), use_cache=False).loss.backward()
    assert all(grad is None for grad in _media_grads(model).values())
    assert model.get_input_embeddings().weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    model(**collator([train[0]]), use_cache=False).loss.backward()
    grads = [param.grad for param in model.get_submodule(MEDIA_MODULES[0]).parameters()]
    assert all(grad is not None for grad in grads) and sum(grad.abs().sum() for grad in grads) > 0


def test_the_lora_recipe_leaves_the_tower_untouched_on_image_rows(release, processor, tmp_path):
    model = _policy(release)
    train, collator = _collated(processor, model, tmp_path, ["two"])
    targets = yaml.safe_load(LORA_RECIPE.read_text())["lora_target_modules"]
    run = ModelArguments(model_name_or_path="tiny", use_peft=True, lora_r=2, lora_alpha=4, lora_target_modules=targets)
    model = get_peft_model(model, build_peft_config(model, run))
    adapted = {name for name, param in model.named_parameters() if param.requires_grad}
    assert adapted and all(".language_model." in name for name in adapted), sorted(adapted)[:5]
    model(**collator([train[0]]), use_cache=False).loss.backward()
    assert all(grad is None for grad in _media_grads(model).values())
    lora_b = [param.grad for name, param in model.named_parameters() if ".lora_B." in name]
    assert lora_b and all(grad is not None and grad.abs().sum() > 0 for grad in lora_b)


def test_freeze_vision_tower_freezes_the_tower_and_its_merger(release, processor, tmp_path):
    model = _policy(release)
    train, collator = _collated(processor, model, tmp_path, ["one"])
    args = SFTScriptArguments(dataset=["tiny/qwen4-images"], train_on_completions_only=False, freeze_vision_tower=True)
    apply_vision_options(args, model, ModelArguments(model_name_or_path="tiny"), processor, is_vlm=True, dataset=train)
    frozen = {name for name, param in model.named_parameters() if not param.requires_grad}
    assert frozen == {name for name, _ in model.named_parameters() if name.startswith(tuple(MEDIA_MODULES))}
    assert any(".merger." in name for name in frozen)
    batch = collator([train[0]])
    loss = model(**batch, use_cache=False).loss
    loss.backward()
    assert all(grad is None for grad in _media_grads(model).values())
    with torch.no_grad():
        assert model(**dict(batch, pixel_values=-batch["pixel_values"]), use_cache=False).loss != loss


def test_a_mixed_batch_gives_each_row_its_loss_alone(release, processor, tmp_path):
    model = _policy(release)
    train, collator = _collated(processor, model, tmp_path, ["two", "text"])
    mixed = collator([train[0], train[1]])
    losses = row_losses(model(**mixed, use_cache=False).logits, mixed["labels"])
    losses.sum().backward()
    mixed_media = {name: grad.clone() for name, grad in _media_grads(model).items()}
    model.zero_grad(set_to_none=True)
    alone = [collator([row]) for row in (train[0], train[1])]
    image_loss, text_loss = (row_losses(model(**batch, use_cache=False).logits, batch["labels"])[0] for batch in alone)
    torch.testing.assert_close(losses, torch.stack([image_loss, text_loss]), atol=1e-5, rtol=1e-5)
    image_loss.backward()
    for name, grad in _media_grads(model).items():
        torch.testing.assert_close(mixed_media[name], grad, atol=1e-6, rtol=1e-4, msg=name)


def test_tower_adapters_train_behind_the_frozen_patch_embedding(release, processor, tmp_path):
    """Adapters on the vision blocks alone, under reentrant checkpointing: each block's checkpoint must still pass a
    gradient although the patch embedding before it is frozen."""
    model = _policy(release)
    train, collator = _collated(processor, model, tmp_path, ["one"])
    targets = [
        f"model.visual.blocks.{index}.{leaf}"
        for index in range(len(model.model.visual.blocks))
        for leaf in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")
    ]
    run = ModelArguments(model_name_or_path="tiny", use_peft=True, lora_r=2, lora_alpha=4, lora_target_modules=targets)
    model = get_peft_model(model, build_peft_config(model, run))
    model(**collator([train[0]]), use_cache=False).loss.backward()
    lora_b = {name: param.grad for name, param in model.named_parameters() if ".lora_B." in name}
    assert len(lora_b) == len(targets)
    assert all(grad is not None and grad.abs().sum() > 0 for grad in lora_b.values()), sorted(lora_b)


def test_packed_text_rows_through_the_composite_keep_each_document_to_itself(release, processor):
    """A text run on the composite policy packs as the text tower does: the segment markers reach its tower."""
    model = _policy(release, gradient_checkpointing=False).eval()
    documents = [9, 30, 21]
    positions = packed_positions([documents])
    words = torch.tensor([i for token, i in processor.tokenizer.get_vocab().items() if not token.startswith("<")])
    ids = words[torch.randint(len(words), (1, sum(documents)), generator=torch.Generator().manual_seed(2))]
    with torch.no_grad():
        packed = model(input_ids=ids, position_ids=positions, **packed_markers(model.config, positions)).logits
        start = 0
        for length in documents:
            alone = model(input_ids=ids[:, start : start + length]).logits
            torch.testing.assert_close(packed[:, start : start + length], alone, atol=1e-5, rtol=1e-5)
            start += length


@pytest.mark.parametrize("completions_only", [False, True], ids=["whole_row", "completions_only"])
def test_the_labels_mask_every_vision_token(release, processor, tmp_path, completions_only):
    model = _policy(release, gradient_checkpointing=False)
    train, collator = _collated(processor, model, tmp_path, ["two"], completions_only=completions_only)
    batch = collator([train[0]])
    ids, labels = batch["input_ids"][0].tolist(), batch["labels"][0].tolist()
    tokens = processor.tokenizer.convert_ids_to_tokens(ids)
    trained = [token for token, label in zip(tokens, labels, strict=True) if label != LABEL_IGNORE_INDEX]
    assert not {"<|image_pad|>", "<|vision_start|>", "<|vision_end|>"} & set(trained)
    assert trained


# The fields naming the frozen copy and its tokenizer, for each run of FROZEN_COPY_RUNS whose frozen Qwen4 composite
# scores the composite student's image rows.
_FROZEN_COPY_FIELDS = {
    "qwen4_teacher_qwen4_student": ("teacher_model", "teacher_tokenizer_subfolder"),
    "self_distill_reference": ("reference_model_name_or_path", "reference_tokenizer_subfolder"),
}


@pytest.mark.parametrize("name", sorted(_FROZEN_COPY_FIELDS))
def test_image_rows_into_a_frozen_qwen4_step_from_a_zero_divergence(release, tmp_path, name):
    """The frozen copy, a separate checkpoint of the student's weights, scores each image row from its own tower."""
    run = FROZEN_COPY_RUNS[name]
    path_field, tokenizer_field = _FROZEN_COPY_FIELDS[name]
    rows = _split(["one", "two", "text", "one", "two", "text", "one", "two", "one", "two"])
    if run.rows != "messages":
        rows = rows.rename_column("messages", run.rows)
    DatasetDict({"train": rows.select(range(8)), "test": rows.select(range(8, 10))}).save_to_disk(tmp_path / "rows")
    config = {
        **FROZEN_COPY_RUN_FIELDS,
        **run.fields,
        path_field: str(shutil.copytree(release, tmp_path / "frozen")),
        tokenizer_field: RELEASE_TOKENIZER_SUBFOLDER,
        "max_steps": 2,
        "save_steps": 2,
        "bf16": False,
        "use_cpu": True,
        "use_grouped_gemm": False,
        "text_only_model": False,
        "model_name_or_path": str(release),
        "dataset": str(tmp_path / "rows"),
        "images_field": "images",
        "output_dir": str(tmp_path / "run"),
        "max_length": 512,
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    done = run_entry(tmp_path / "config.yaml", script=str(method_scripts()[run.method].relative_to(REPO_ROOT)))
    assert done.returncode == 0, (done.stderr + done.stdout)[-3000:]
    first = logged_steps(tmp_path / "run" / "checkpoint-2")[0]
    assert all(first[metric] == 0.0 for metric in run.zero_metrics), first


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
