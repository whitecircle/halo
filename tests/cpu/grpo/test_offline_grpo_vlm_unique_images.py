#!/usr/bin/env python
"""Offline GRPO encodes each distinct image of a micro-batch once: the collator processes the batch's distinct image
lists once beside its rows, and the hooks on the multimodal model encode them and take them in slot order. The loss and
every gradient, the tower's included, stay those of the forward over every row's pixels, with gradient checkpointing on
and off; a family whose image features hold no entry per image keeps encoding every row's images."""

import logging
from dataclasses import replace
from itertools import accumulate

import pytest
import torch
from accelerate import PartialState
from datasets import Dataset
from peft import LoraConfig
from transformers import TrainerCallback
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures

from halo.data.collators.offline_grpo import VISION_INPUTS_KEY, OfflineGRPOVLMDataCollatorWithPadding
from halo.data.vlm_render import IMAGE_LIST_SIZES_KEY, IMAGE_SLOTS_KEY, UNIQUE_IMAGES_KEY
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.image_encodes import _image_count, _in_slot_order
from tests.common.offline_grpo import offline_grpo_config
from tests.common.offline_grpo_vlm import REPLIES, VLM_PROCESSOR, image_group, noise_image, qwen3_vl_policy, vlm_rows
from tests.common.tiny_processors import tiny_processor

PartialState(cpu=True)

_A, _B = noise_image(0), noise_image(1)
_LORA = LoraConfig(
    r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM", init_lora_weights=False
)
_LOG = "halo.trainers.image_encodes"
# Of a tower gradient's largest entry: one image's gradient summed from its two slots against two encodes' gradients
# summed in the tower, the same fp32 terms in another order (6.6e-7 measured). An image's slot dropped from the sum
# halves its gradient.
_TOWER_GRADIENT_TOLERANCE = 1e-5


@pytest.fixture(autouse=True)
def _datasets_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _two_image_group(first, second) -> dict:
    return {
        "prompt": [
            {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "Describe ."}]}
        ],
        "completions": [[{"role": "assistant", "content": [{"type": "text", "text": reply}]}] for reply in REPLIES],
        "rewards": [1.0, 0.0],
        "images": [first, second],
    }


def _per_image(pixel_values: torch.Tensor, grid: torch.Tensor) -> list[torch.Tensor]:
    return list(torch.split(pixel_values, grid.prod(dim=-1).tolist()))


def test_the_collator_processes_each_distinct_image_list_once():
    """Rows of one group share its digest; a two-image row, a text row and rows apart in the batch keep their slots.
    Each slot's pixels and grid are those the batch's own processor call gave that row's image."""
    processor = tiny_processor(VLM_PROCESSOR)
    rows = vlm_rows(processor, [image_group(_A), image_group(_B), _two_image_group(_B, _A), image_group(None)])
    # Rows 2k and 2k+1 are group k's: A, (B, A), A, text, B, B.
    batch_rows = [rows[0], rows[4], rows[1], rows[6], rows[2], rows[3]]
    collator = OfflineGRPOVLMDataCollatorWithPadding(
        pad_token_id=processor.tokenizer.pad_token_id, processor=processor, encode_unique_images=True
    )
    vision = collator(batch_rows)[VISION_INPUTS_KEY]
    unique = vision[UNIQUE_IMAGES_KEY]
    slots = unique[IMAGE_SLOTS_KEY].tolist()
    assert slots == [0, 1, 2, 0, 3, 3]
    assert unique[IMAGE_LIST_SIZES_KEY].tolist() == [1, 2, 1]
    every_row = _per_image(vision["pixel_values"], vision["image_grid_thw"])
    distinct = _per_image(unique["pixel_values"], unique["image_grid_thw"])
    assert len(distinct) == 4 and len(every_row) == len(slots)
    for slot, distinct_image in enumerate(slots):
        assert torch.equal(every_row[slot], distinct[distinct_image]), slot
        assert torch.equal(vision["image_grid_thw"][slot], unique["image_grid_thw"][distinct_image]), slot
    assert not torch.equal(distinct[0], distinct[1]), "the two images process alike; a slot swap would not show"

    without = replace(collator, encode_unique_images=False)(batch_rows)[VISION_INPUTS_KEY]
    assert without.keys() == vision.keys() - {UNIQUE_IMAGES_KEY}
    for key, value in without.items():
        assert torch.equal(value, vision[key]), key
    assert UNIQUE_IMAGES_KEY not in collator([rows[0], rows[2], rows[6]])[VISION_INPUTS_KEY], "nothing repeats"


def _trainer(tmp_path, model, processor, groups, *, peft_config, kl_beta, gradient_checkpointing, steps=1, **fields):
    args = offline_grpo_config(
        str(tmp_path / "out"),
        steps=steps,
        save_steps=steps,
        seed=0,
        kl_beta=kl_beta,
        sequence_length=64,
        evaluate=False,
        save=False,
        gradient_checkpointing=gradient_checkpointing,
        use_cpu=True,
        bf16=False,
        dataset_num_proc=1,
        group_contiguous_batches=True,
        **fields,
    )
    return OfflineGRPOTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(groups),
        processing_class=processor,
        peft_config=peft_config,
        parallelism_config=ParallelismConfig(),
        moe_balancing="none",
        resume_checkpoint=None,
        is_vlm=True,
    )


def _count_encoded_images(model) -> list[int]:
    """The images of each tower forward, read off the patch grid it takes."""
    images = []
    model.model.visual.register_forward_pre_hook(
        lambda _m, _a, kwargs: images.append(kwargs["grid_thw"].size(0)), with_kwargs=True
    )
    return images


class _KeepGradients(TrainerCallback):
    def __init__(self):
        self.grads: list[dict[str, torch.Tensor]] = []

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        self.grads.append(
            {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
        )


_RUNS = {
    "full_fine_tune": {"peft_config": None, "kl_beta": 0.0},
    "lora_live_reference": {"peft_config": _LORA, "kl_beta": 0.1},
}


def _two_steps(tmp_path, *, unique: bool, run: str, gradient_checkpointing: bool, chunked: bool):
    """Two train() steps over two image groups, one group a micro-batch: the first learns the layout of the family's
    features, the second encodes its distinct image once. The second step's loss, its gradients, and the images each
    tower forward encoded."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    images = _count_encoded_images(model)
    groups = [image_group(image, rewards=(1.0, -float(seed))) for seed, image in enumerate((_A, _B))]
    trainer = _trainer(
        tmp_path,
        model,
        processor,
        groups,
        gradient_checkpointing=gradient_checkpointing,
        steps=2,
        use_chunked_grpo_logprobs=chunked,
        **_RUNS[run],
    )
    assert trainer._image_encodes is not None and trainer.data_collator.encode_unique_images
    trainer.data_collator.encode_unique_images = unique
    losses = []
    trainer.compute_loss = lambda *a, compute=trainer.compute_loss, **k: losses.append(compute(*a, **k)) or losses[-1]
    gradients = _KeepGradients()
    trainer.add_callback(gradients)
    trainer.train()
    checkpointed = {layer.gradient_checkpointing for layer in model.model.visual.blocks}
    assert checkpointed == {gradient_checkpointing}, "train() did not set gradient checkpointing as asked"
    assert len(losses) == 2 and len(gradients.grads) == 2
    return losses[1].detach(), gradients.grads[1], images


@pytest.mark.parametrize("chunked", [False, True], ids=["full", "chunked"])
@pytest.mark.parametrize("gradient_checkpointing", [False, True], ids=["no_gc", "gc"])
@pytest.mark.parametrize("run", list(_RUNS))
def test_distinct_images_encoded_once_train_as_every_rows_pixels(tmp_path, run, gradient_checkpointing, chunked):
    """A micro-batch of one group's two rows encodes its image once from the second step on, and its loss and every
    gradient equal the forward over both rows' pixels: bitwise past the tower, and the tower's on a full fine-tune
    within the order its two slots' gradients sum in."""
    loss, grads, images = _two_steps(
        tmp_path / "unique", unique=True, run=run, gradient_checkpointing=gradient_checkpointing, chunked=chunked
    )
    loss_again, grads_again, images_again = _two_steps(
        tmp_path / "again", unique=False, run=run, gradient_checkpointing=gradient_checkpointing, chunked=chunked
    )
    # The live reference reads the policy pass's features, so only the policy encodes.
    assert images == [2, 1], images
    assert images_again == [2, 2], images_again
    assert torch.isfinite(loss) and torch.equal(loss, loss_again)
    assert grads and grads.keys() == grads_again.keys()
    tower = [name for name in grads if ".visual." in name]
    assert bool(tower) is (run == "full_fine_tune"), "the tower trains on a full fine-tune only"
    assert all(grads[name].abs().sum() > 0 for name in tower), "a tower parameter took no gradient"
    for name, grad in grads.items():
        if name in tower:
            error = float((grad - grads_again[name]).abs().max() / grads_again[name].abs().max())
            assert error <= _TOWER_GRADIENT_TOLERANCE, (name, error)
        else:
            assert torch.equal(grad, grads_again[name]), name


def test_group_contiguous_batches_reach_the_loader(tmp_path):
    """Each training micro-batch of two rows holds one group, which the row shuffle would split."""
    processor = tiny_processor(VLM_PROCESSOR)
    groups = [image_group(noise_image(seed), rewards=(1.0, -float(seed))) for seed in range(6)]
    trainer = _trainer(
        tmp_path,
        qwen3_vl_policy(processor),
        processor,
        groups,
        peft_config=_LORA,
        kl_beta=0.0,
        gradient_checkpointing=False,
    )
    batches = [batch["group_id"].tolist() for batch in trainer.get_train_dataloader()]
    assert len(batches) == len(groups) and all(len(set(ids)) == 1 for ids in batches), batches
    trainer.args.group_contiguous_batches = False
    batches = [batch["group_id"].tolist() for batch in trainer.get_train_dataloader()]
    assert any(len(set(ids)) > 1 for ids in batches), "the row shuffle kept every group together; vacuous"


def _interleaved_batch(trainer, processor) -> dict:
    """Two groups' rows interleaved, so a slot read from the other image changes every row's score."""
    rows = vlm_rows(processor, [image_group(_A), image_group(_B)])
    return trainer._prepare_inputs(trainer.data_collator([rows[0], rows[2], rows[1], rows[3]]))


def _scores(trainer, batch) -> list[torch.Tensor]:
    """The policy's and the adapters-off reference's log-probs over ``batch``, the first forward learning the
    layout."""
    ids, mask, keep, vision_inputs = trainer._joined_rows(batch)
    scored = []
    for _ in range(2):
        with torch.no_grad():
            policy = trainer._get_per_token_logps(trainer.model, ids, mask, keep, vision_inputs)
            with trainer._reference_policy() as reference:
                scored.append((policy, trainer._get_per_token_logps(reference, ids, mask, keep, vision_inputs)))
    return [*scored[1]]


def test_each_slot_takes_its_own_images_features(tmp_path):
    """Rows of two groups interleaved: each takes its own image's features, the policy and the reference alike, and
    zeroing the distinct images' pixels moves every row."""
    processor = tiny_processor(VLM_PROCESSOR)
    trainer = _trainer(
        tmp_path,
        qwen3_vl_policy(processor),
        processor,
        [image_group(_A)],
        peft_config=_LORA,
        kl_beta=0.1,
        gradient_checkpointing=False,
    )
    trainer._image_encodes._reuses = False
    batch = _interleaved_batch(trainer, processor)
    assert batch[VISION_INPUTS_KEY][UNIQUE_IMAGES_KEY][IMAGE_SLOTS_KEY].tolist() == [0, 1, 0, 1]
    images = _count_encoded_images(trainer.model.get_base_model())
    unique = _scores(trainer, batch)
    assert images == [4, 2, 2, 2], "the first forward learns the layout, the next ones encode each image once"
    encodes, trainer._image_encodes = trainer._image_encodes, None
    every_row = _scores(trainer, batch)
    for got, want in zip(unique, every_row, strict=True):
        assert torch.equal(got, want)
    trainer._image_encodes = encodes
    distinct = batch[VISION_INPUTS_KEY][UNIQUE_IMAGES_KEY]
    blind = batch | {
        VISION_INPUTS_KEY: batch[VISION_INPUTS_KEY]
        | {UNIQUE_IMAGES_KEY: distinct | {"pixel_values": torch.zeros_like(distinct["pixel_values"])}}
    }
    for got, want in zip(_scores(trainer, blind), every_row, strict=True):
        assert ((got - want).abs().amax(dim=1) > 1e-3).all(), "a row did not move when the distinct images changed"


def _packed_image_outputs(_module, _args, output):
    """A family returning its images' features as one tensor over every image token, no entry per image."""
    features = output.image_outputs
    output.image_outputs = type(features)(pooler_output=torch.cat(features.pooler_output))
    return output


def test_features_with_no_entry_per_image_keep_every_rows_encode(tmp_path, caplog):
    """The first forward given distinct images reads the family's layout: one it cannot index turns the distinct
    encode off, with one log line, and every forward after it encodes every row's images."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    hidden_state_backbone(model).register_forward_hook(_packed_image_outputs, prepend=True)
    trainer = _trainer(
        tmp_path, model, processor, [image_group(_A)], peft_config=_LORA, kl_beta=0.0, gradient_checkpointing=False
    )
    batch = _interleaved_batch(trainer, processor)
    images = _count_encoded_images(model)
    with caplog.at_level(logging.INFO, logger=_LOG), torch.no_grad():
        for _ in range(3):
            trainer.compute_loss(trainer.model, batch)
    assert images == [4, 4, 4]
    assert caplog.text.count("hold no entry per image") == 1, caplog.text


def _rows_of(rows: dict[str, list[int]]):
    """Wraps ``get_image_features`` to return one entry per row, as Idefics3's does, a text-only row's empty:
    ``rows["batch"]`` holds the image count of each row of the batch's forward, ``rows["distinct"]`` of each distinct
    list. An empty ``rows`` keeps the entry per image."""

    def merged(entries, sizes):
        starts = [0, *accumulate(sizes)]
        return type(entries)(
            torch.cat(entries[start : start + size]) if size else entries[0][:0]
            for start, size in zip(starts, sizes, strict=False)
        )

    def wrap(encode):
        def per_row_features(pixel_values, image_grid_thw=None, **kwargs):
            features = encode(pixel_values, image_grid_thw, **kwargs)
            if rows:
                sizes = rows["batch"] if len(image_grid_thw) == sum(rows["batch"]) else rows["distinct"]
                features.pooler_output = merged(features.pooler_output, sizes)
                features.deepstack_features = [merged(layer, sizes) for layer in features.deepstack_features]
            return features

        return per_row_features

    return wrap


@pytest.mark.parametrize("layout", ["per_image", "per_row"])
def test_a_longer_list_probes_again_after_single_image_lists(tmp_path, caplog, layout):
    """Lists of one image each show an entry per row and per image alike, so the first batch repeating a two-image
    list probes again. An entry per image goes on encoding each distinct image once; an entry per row turns the
    distinct encode off with one log line, and the collator stops building the distinct images."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    backbone = hidden_state_backbone(model)
    per_row = {}
    backbone.get_image_features = _rows_of(per_row)(backbone.get_image_features)
    trainer = _trainer(
        tmp_path, model, processor, [image_group(_A)], peft_config=_LORA, kl_beta=0.0, gradient_checkpointing=False
    )
    single = _interleaved_batch(trainer, processor)
    rows = vlm_rows(processor, [_two_image_group(_A, _B), _two_image_group(_B, _A)])
    two = trainer._prepare_inputs(trainer.data_collator([rows[0], rows[2], rows[1], rows[3]]))
    images = _count_encoded_images(model)
    with caplog.at_level(logging.INFO, logger=_LOG), torch.no_grad():
        for _ in range(2):
            trainer.compute_loss(trainer.model, single)
        if layout == "per_row":
            per_row.update(batch=[2, 2, 2, 2], distinct=[2, 2])
        for _ in range(2):
            trainer.compute_loss(trainer.model, two)
    if layout == "per_image":
        assert images == [4, 2, 8, 4], images
        assert "hold no entry per image" not in caplog.text
        assert trainer.data_collator.encode_unique_images
    else:
        assert images == [4, 2, 8, 8], images
        assert caplog.text.count("hold no entry per image") == 1, caplog.text
        assert not trainer.data_collator.encode_unique_images
        assert UNIQUE_IMAGES_KEY not in trainer.data_collator([rows[0], rows[2]])[VISION_INPUTS_KEY]


@pytest.mark.parametrize("layout", ["per_image", "per_row"])
def test_as_many_rows_as_images_probes_again(tmp_path, caplog, layout):
    """Two rows repeating a two-image list beside two text-only rows: an entry per row, the text-only rows' empty,
    counts as many entries as an entry per image, so the batch settles nothing and a batch with fewer rows than images
    decides."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    backbone = hidden_state_backbone(model)
    per_row = {"batch": [2, 2, 0, 0], "distinct": [2]} if layout == "per_row" else {}
    backbone.get_image_features = _rows_of(per_row)(backbone.get_image_features)
    trainer = _trainer(
        tmp_path, model, processor, [image_group(_A)], peft_config=_LORA, kl_beta=0.0, gradient_checkpointing=False
    )
    mixed = trainer._prepare_inputs(
        trainer.data_collator(list(vlm_rows(processor, [_two_image_group(_A, _B), image_group()])))
    )
    assert mixed[VISION_INPUTS_KEY][UNIQUE_IMAGES_KEY][IMAGE_SLOTS_KEY].numel() == mixed["prompt_input_ids"].size(0)
    rows = vlm_rows(processor, [_two_image_group(_A, _B), _two_image_group(_B, _A)])
    two = trainer._prepare_inputs(trainer.data_collator([rows[0], rows[2], rows[1], rows[3]]))
    images = _count_encoded_images(model)
    with caplog.at_level(logging.INFO, logger=_LOG), torch.no_grad():
        for _ in range(2):
            trainer.compute_loss(trainer.model, mixed)
        if layout == "per_row":
            per_row.update(batch=[2, 2, 2, 2], distinct=[2, 2])
        for _ in range(2):
            trainer.compute_loss(trainer.model, two)
    if layout == "per_image":
        assert images == [4, 4, 8, 4], images
        assert trainer.data_collator.encode_unique_images
    else:
        assert images == [4, 4, 8, 8], images
        assert caplog.text.count("hold no entry per image") == 1, caplog.text
        assert not trainer.data_collator.encode_unique_images


class _Raise(Exception):
    pass


def test_a_forward_that_raised_leaves_nothing_to_the_next(tmp_path):
    """A forward that raised after its features were handed over skips the hook that reads them back; the next
    forward, over a batch repeating nothing, must not read them."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    trainer = _trainer(
        tmp_path, model, processor, [image_group(_A)], peft_config=_LORA, kl_beta=0.0, gradient_checkpointing=False
    )
    batch = _interleaved_batch(trainer, processor)
    rows = vlm_rows(processor, [image_group(_A), image_group(_B)])
    nothing_repeats = trainer._prepare_inputs(trainer.data_collator([rows[0], rows[2]]))
    assert UNIQUE_IMAGES_KEY not in nothing_repeats[VISION_INPUTS_KEY]
    raises = [False]

    def fail(*_):
        if raises[0]:
            raise _Raise

    hidden_state_backbone(model).language_model.register_forward_pre_hook(fail)
    with torch.no_grad():
        trainer.compute_loss(trainer.model, batch)
        raises[0] = True
        with pytest.raises(_Raise):
            trainer.compute_loss(trainer.model, batch)
        raises[0] = False
        trainer.compute_loss(trainer.model, nothing_repeats)


def test_dropout_in_the_image_path_encodes_every_row_while_training(tmp_path):
    """Each row draws its own dropout over its own images; one encode shared across rows would share one draw. In eval
    mode the distinct encode resumes."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    for block in model.model.visual.blocks:
        assert isinstance(block.attn.attention_dropout, float), "Qwen3-VL's vision attention renamed its dropout rate"
        block.attn.attention_dropout = 0.5
    trainer = _trainer(
        tmp_path, model, processor, [image_group(_A)], peft_config=_LORA, kl_beta=0.0, gradient_checkpointing=False
    )
    batch = _interleaved_batch(trainer, processor)
    images = _count_encoded_images(model)
    with torch.no_grad():
        trainer.model.train()
        for _ in range(2):
            trainer.compute_loss(trainer.model, batch)
        trainer.model.eval()
        trainer.compute_loss(trainer.model, batch)
    assert images == [4, 4, 2], images


def test_the_encoder_takes_only_the_inputs_it_names(tmp_path):
    """The distinct images' encode hands ``get_image_features`` only the inputs its signature names: the slots stay
    out of the keywords it passes on to the tower."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    backbone = hidden_state_backbone(model)
    encode, keywords = backbone.get_image_features, []

    def recorded(pixel_values, image_grid_thw=None, **kwargs):
        keywords.append(set(kwargs))
        return encode(pixel_values, image_grid_thw, **kwargs)

    backbone.get_image_features = recorded
    trainer = _trainer(
        tmp_path, model, processor, [image_group(_A)], peft_config=_LORA, kl_beta=0.0, gradient_checkpointing=False
    )
    batch = _interleaved_batch(trainer, processor)
    images = _count_encoded_images(model)
    with torch.no_grad():
        for _ in range(2):
            trainer.compute_loss(trainer.model, batch)
    assert images == [4, 2], "the second forward did not encode the distinct images"
    assert keywords[-1] == {"return_dict"}, keywords


def test_distinct_images_no_forward_reads_are_refused(tmp_path):
    """Distinct images armed for a block whose forwards never reach the hooked model would leave the batch's images
    unencoded by design; the block raises instead."""
    processor = tiny_processor(VLM_PROCESSOR)
    trainer = _trainer(
        tmp_path,
        qwen3_vl_policy(processor),
        processor,
        [image_group(_A)],
        peft_config=_LORA,
        kl_beta=0.0,
        gradient_checkpointing=False,
    )
    unique = _interleaved_batch(trainer, processor)[VISION_INPUTS_KEY][UNIQUE_IMAGES_KEY]
    with pytest.raises(RuntimeError, match="reached no forward over its pixel_values"):
        with trainer._image_encodes.encoding(unique):
            pass


@pytest.mark.parametrize(
    "pooler",
    [
        (torch.arange(6.0).view(2, 3), torch.arange(6.0, 12.0).view(2, 3)),
        [torch.arange(6.0).view(2, 3), torch.arange(6.0, 12.0).view(2, 3)],
        torch.arange(12.0).view(2, 2, 3),
    ],
    ids=["tuple", "list", "stacked"],
)
def test_features_take_slot_order_in_each_per_image_layout(pooler):
    """Qwen's tuple and deepstack layers, LFM2-VL's list and Gemma 3's tensor stacked over images; a layer of another
    length, or one tensor over every image token, has no entry per image."""
    deepstack = [tuple(entry + 100 for entry in pooler), tuple(entry + 200 for entry in pooler)]
    features = BaseModelOutputWithDeepstackFeatures(
        pooler_output=pooler, last_hidden_state=torch.zeros(5, 3), deepstack_features=deepstack
    )
    assert _image_count(features) == 2
    ordered = _in_slot_order(features, [1, 0, 0])
    assert type(ordered.pooler_output) is type(pooler)
    for slot, image in enumerate([1, 0, 0]):
        assert torch.equal(ordered.pooler_output[slot], pooler[image])
        for layer, source in zip(ordered.deepstack_features, deepstack, strict=True):
            assert torch.equal(layer[slot], source[image])
    assert ordered.last_hidden_state is None, "a field read in the distinct images' order would mislead the forward"
    features.deepstack_features = [deepstack[0][:1]]
    assert _image_count(features) is None
    packed = BaseModelOutputWithPooling(pooler_output=torch.cat(list(pooler)).flatten())
    assert _image_count(packed) == 12, "one tensor over every image token counts its tokens, which no slot count meets"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
