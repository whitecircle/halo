#!/usr/bin/env python
"""OfflineGRPOTrainer's adapters-off reference takes the policy pass's image features instead of encoding the images
again: reference log-probs, loss and gradients stay bitwise those of a second encode, and the tower runs once per
policy pass. A tower that dropout, an adapter or a saved module changes between the passes encodes twice, and so does
a backbone that returns no features; a run with no live adapters-off reference, or a backbone that takes no features,
installs nothing."""

import inspect
import logging
from collections import Counter

import pytest
import torch
from accelerate import PartialState
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import (
    Apertus1p5Config,
    Apertus1p5ForConditionalGeneration,
    Idefics2Config,
    Idefics2ForConditionalGeneration,
    Idefics3Config,
    Idefics3ForConditionalGeneration,
    TrainerCallback,
)
from transformers.models.idefics2.modeling_idefics2 import Idefics2PerceiverAttention

from halo.data.collators.offline_grpo import VISION_INPUTS_KEY
from halo.data.vlm_render import UNIQUE_IMAGES_KEY
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.introspection.module_tree import hidden_state_backbone, media_module_names
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.image_encodes import build_image_encodes
from tests.common.offline_grpo import offline_grpo_config
from tests.common.offline_grpo_vlm import VLM_PROCESSOR, image_group, noise_image, qwen3_vl_policy, vlm_rows
from tests.common.tiny_models import TINY_MINISTRAL3_VLM_FAMILY, TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.common.tiny_processors import tiny_processor

PartialState(cpu=True)

_IMAGE_GROUPS = [image_group(noise_image(seed), rewards=(1.0, -float(seed))) for seed in range(2)]
_TEXT_GROUP = image_group(None)
_LORA = LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
_LOG = "halo.trainers.image_encodes"


@pytest.fixture(autouse=True)
def _datasets_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _trainer(
    tmp_path,
    model,
    processor,
    *,
    peft_config=_LORA,
    chunked=False,
    gradient_checkpointing=False,
    kl_beta=0.1,
    is_vlm=True,
    train_groups=_IMAGE_GROUPS,
    eval_groups=None,
    disable_dropout=True,
    ref_model=None,
    parallelism_config=None,
):
    args = offline_grpo_config(
        str(tmp_path / "out"),
        steps=1,
        save_steps=1,
        seed=0,
        kl_beta=kl_beta,
        sequence_length=64,
        evaluate=False,
        save=False,
        use_chunked_grpo_logprobs=chunked,
        gradient_checkpointing=gradient_checkpointing,
        use_cpu=True,
        bf16=False,
        dataset_num_proc=1,
        disable_dropout=disable_dropout,
    )
    return OfflineGRPOTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(train_groups),
        eval_dataset=Dataset.from_list(eval_groups) if eval_groups else None,
        processing_class=processor if is_vlm else processor.tokenizer,
        peft_config=peft_config,
        ref_model=ref_model,
        parallelism_config=parallelism_config or ParallelismConfig(),
        moe_balancing="none",
        resume_checkpoint=None,
        is_vlm=is_vlm,
    )


def _perturb(model, marker: str) -> None:
    """Moves every parameter named with ``marker`` off its init, so the adapters-off reference differs from the policy
    there; a zero-initialized LoRA B would leave the two equal."""
    generator = torch.Generator().manual_seed(1)
    params = sorted((name, param) for name, param in model.named_parameters() if marker in name)
    assert params, f"no parameter is named with {marker}"
    with torch.no_grad():
        for _, param in params:
            param.add_(torch.randn(param.shape, generator=generator) * 0.1)


def _count_tower_children(model) -> Counter:
    """Calls of each child module of each vision block, keyed ``<block>.<child>``."""
    calls = Counter()
    for index, block in enumerate(model.model.visual.blocks):
        for name, child in block.named_children():
            child.register_forward_hook(lambda *_, key=f"{index}.{name}": calls.update([key]))
    return calls


def _record_encodes(model) -> list[torch.Tensor]:
    encodes = []
    model.model.visual.register_forward_hook(lambda _m, _a, output: encodes.append(output.pooler_output.detach()))
    return encodes


def _counted_encodes(trainer) -> list[int]:
    encodes = []
    trainer.model.get_submodule(media_module_names(trainer.model)[0]).register_forward_hook(
        lambda *_: encodes.append(1)
    )
    return encodes


def _count_encoded_images(model) -> list[int]:
    """The images of each tower forward, read off the patch grid it takes."""
    images = []
    model.model.visual.register_forward_pre_hook(
        lambda _m, _a, kwargs: images.append(kwargs["grid_thw"].size(0)), with_kwargs=True
    )
    return images


def _holds_pixels(vision_inputs: dict) -> bool:
    return vision_inputs.get("pixel_values") is not None


class _Spy:
    """Each compute_loss call's tower-child counts and image flag, and each scoring call's log-probs, in order."""

    def __init__(self, trainer, calls: Counter):
        self.losses: list[tuple[Counter, bool]] = []
        self.logps: list[torch.Tensor] = []
        compute_loss, score = trainer.compute_loss, trainer._get_per_token_logps

        def spied_compute_loss(model, inputs, *args, **kwargs):
            calls.clear()
            loss = compute_loss(model, inputs, *args, **kwargs)
            self.losses.append((Counter(calls), _holds_pixels(inputs.get(VISION_INPUTS_KEY, {}))))
            return loss

        def spied_score(*args):
            logps = score(*args)
            self.logps.append(logps.detach().clone())
            return logps

        trainer.compute_loss = spied_compute_loss
        trainer._get_per_token_logps = spied_score


class _KeepGradients(TrainerCallback):
    def __init__(self):
        self.grads: dict[str, torch.Tensor] = {}

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        self.grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}


def _image_batch(trainer) -> dict:
    batch = next(batch for batch in trainer.get_train_dataloader() if _holds_pixels(batch.get(VISION_INPUTS_KEY, {})))
    return trainer._prepare_inputs(batch)


def _zero_pixels(inputs: dict) -> dict:
    zeroed = inputs | {"pixel_values": torch.zeros_like(inputs["pixel_values"])}
    if UNIQUE_IMAGES_KEY in inputs:
        zeroed[UNIQUE_IMAGES_KEY] = _zero_pixels(inputs[UNIQUE_IMAGES_KEY])
    return zeroed


def _with_zero_pixels(batch: dict) -> dict:
    """The batch's pixels zeroed, the distinct images' with them."""
    return batch | {VISION_INPUTS_KEY: _zero_pixels(batch[VISION_INPUTS_KEY])}


def _one_step(tmp_path, *, reuse: bool, chunked: bool, gradient_checkpointing: bool):
    """One train() step with LoRA B moved off zero: its compute_loss's tower-child counts, the policy and reference
    log-probs, the loss, every gradient the optimizer would apply, and a compute_loss over the same batch with its
    pixels zeroed."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    calls = _count_tower_children(model)
    trainer = _trainer(tmp_path, model, processor, chunked=chunked, gradient_checkpointing=gradient_checkpointing)
    assert trainer._image_encodes._reuses, "a LoRA image run with kl_beta installs the reuse"
    trainer._image_encodes._reuses = reuse
    _perturb(trainer.model, "lora_B")
    spy = _Spy(trainer, calls)
    gradients = _KeepGradients()
    trainer.add_callback(gradients)
    result = trainer.train()
    checkpointed = {layer.gradient_checkpointing for layer in model.model.language_model.layers}
    assert checkpointed == {gradient_checkpointing}, "train() did not set gradient checkpointing as asked"
    ((counts, image),) = spy.losses
    assert image, "the step's batch held no image"
    policy, reference = spy.logps
    spy.logps.clear()
    batch = _image_batch(trainer)
    with torch.no_grad():
        trainer.compute_loss(trainer.model, batch)
        trainer.compute_loss(trainer.model, _with_zero_pixels(batch))
    _, seen, _, blind = spy.logps
    return counts, policy, reference, result.training_loss, gradients.grads, seen, blind


@pytest.mark.parametrize("gradient_checkpointing", [False, True], ids=["no_gc", "gc"])
@pytest.mark.parametrize("chunked", [False, True], ids=["full", "chunked"])
def test_the_reference_reads_the_policy_features_bitwise_and_encodes_once(tmp_path, chunked, gradient_checkpointing):
    """The reference scored with the adapters off reads the policy pass's image features: its log-probs, the loss and
    every gradient equal a run that encodes the images again, while each tower child runs once per step instead of
    twice. A replay that handed the wrong features, or none, moves the reference by whole nats: zeroing the pixels
    moves it."""
    reused = _one_step(tmp_path / "reuse", reuse=True, chunked=chunked, gradient_checkpointing=gradient_checkpointing)
    again = _one_step(tmp_path / "again", reuse=False, chunked=chunked, gradient_checkpointing=gradient_checkpointing)
    counts, policy, reference, loss, grads, seen, blind = reused
    counts_again, policy_again, reference_again, loss_again, grads_again, _, _ = again

    assert counts and set(counts.values()) == {1}, f"reuse: each tower child runs once per step, got {counts}"
    assert counts_again.keys() == counts.keys() and set(counts_again.values()) == {2}, counts_again
    assert not torch.equal(reference, policy), "the adapters-off reference equals the policy; the check is vacuous"
    assert torch.equal(policy, policy_again)
    assert torch.equal(reference, reference_again)
    assert torch.isfinite(torch.tensor(loss)) and loss == loss_again
    assert grads and grads.keys() == grads_again.keys()
    assert any(grad.abs().sum() > 0 for grad in grads.values()), "no gradient reached a parameter"
    for name, grad in grads.items():
        assert torch.equal(grad, grads_again[name]), name
    assert (seen - blind).abs().max() > 1e-3, "the reference did not move when its pixels were zeroed"


def test_evaluate_encodes_each_image_batch_once(tmp_path):
    """Evaluation scores the reference beside each policy forward too; the reuse cuts its tower runs per image batch
    from two to one and leaves the eval loss bitwise unchanged."""
    results = {}
    for reuse in (True, False):
        processor = tiny_processor(VLM_PROCESSOR)
        model = qwen3_vl_policy(processor)
        calls = _count_tower_children(model)
        trainer = _trainer(
            tmp_path / str(reuse), model, processor, eval_groups=[*_IMAGE_GROUPS, _TEXT_GROUP, *_IMAGE_GROUPS]
        )
        assert trainer._image_encodes._reuses
        trainer._image_encodes._reuses = reuse
        _perturb(trainer.model, "lora_B")
        spy = _Spy(trainer, calls)
        metrics = trainer.evaluate()
        results[reuse] = (spy.losses, metrics["eval_loss"])
    for reuse, runs in ((True, 1), (False, 2)):
        losses, _ = results[reuse]
        assert any(image for _, image in losses) and not all(image for _, image in losses), losses
        for counts, image in losses:
            assert set(counts.values()) == ({runs} if image else set()), (reuse, counts, image)
    assert torch.isfinite(torch.tensor(results[True][1])) and results[True][1] == results[False][1]


def _attention_rate(model) -> None:
    for block in model.model.visual.blocks:
        assert isinstance(block.attn.attention_dropout, float), "Qwen3-VL's vision attention renamed its dropout rate"
        block.attn.attention_dropout = 0.5


def _dropout_layer(model) -> None:
    for block in model.model.visual.blocks:
        block.mlp = nn.Sequential(block.mlp, nn.Dropout(0.5))


@pytest.mark.parametrize(
    ("add_dropout", "disable_dropout"),
    [(_attention_rate, True), (_dropout_layer, False)],
    ids=["attention_rate", "dropout_layer"],
)
def test_dropout_in_the_tower_keeps_the_second_encode_while_training(tmp_path, add_dropout, disable_dropout):
    """With dropout live, the policy's encode is one random draw; the reference must take its own. In eval mode
    dropout is off and the reuse holds. disable_dropout zeroes every dropout layer but leaves an attention module's
    float rate, so the layer case runs with it off."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    add_dropout(model)
    calls = _count_tower_children(model)
    encodes = _record_encodes(model)
    trainer = _trainer(tmp_path, model, processor, disable_dropout=disable_dropout)
    assert trainer._image_encodes._reuses
    spy = _Spy(trainer, calls)
    batch = _image_batch(trainer)

    trainer.model.train()
    trainer.compute_loss(trainer.model, batch)
    ((counts, _),) = spy.losses
    assert counts and set(counts.values()) == {2}, counts
    policy_encode, reference_encode = encodes
    assert not torch.equal(policy_encode, reference_encode), "the dropout rate drew nothing; the check is vacuous"

    trainer.model.eval()
    with torch.no_grad():
        trainer.compute_loss(trainer.model, batch)
    counts = spy.losses[-1][0]
    assert counts and set(counts.values()) == {1}, counts


@pytest.mark.parametrize(
    ("peft_config", "marker", "adapted"),
    [
        (
            LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj", "qkv"], task_type="CAUSAL_LM"),
            "lora_B",
            "visual.blocks.0.attn.qkv",
        ),
        (
            LoraConfig(
                r=2,
                lora_alpha=4,
                target_modules=["q_proj", "v_proj"],
                modules_to_save=["merger"],
                task_type="CAUSAL_LM",
            ),
            "modules_to_save",
            "visual.merger",
        ),
    ],
    ids=["tower_lora", "saved_projector"],
)
def test_an_adapted_tower_keeps_the_second_encode(tmp_path, caplog, peft_config, marker, adapted):
    """Disabling the adapters changes the tower, so the policy's features are not the reference's: the trainer keeps
    the reference's own encode, and the reference equals a forward with the adapters off."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    calls = _count_tower_children(model)
    encodes = _record_encodes(model)
    with caplog.at_level(logging.INFO, logger=_LOG):
        trainer = _trainer(tmp_path, model, processor, peft_config=peft_config)
    assert not trainer._image_encodes._reuses
    assert f"an adapter sits on base_model.model.model.{adapted}" in caplog.text
    _perturb(trainer.model, marker)
    batch = _image_batch(trainer)
    ids, mask, keep, vision_inputs = trainer._joined_rows(batch)
    with torch.no_grad(), trainer._reference_policy() as reference_policy:
        expected = trainer._get_per_token_logps(reference_policy, ids, mask, keep, vision_inputs)
    encodes.clear()
    spy = _Spy(trainer, calls)

    trainer.compute_loss(trainer.model, batch)
    ((counts, _),) = spy.losses
    assert counts and set(counts.values()) == {2}, counts
    policy_encode, reference_encode = encodes
    assert not torch.equal(policy_encode, reference_encode), "the adapters leave the tower unchanged; vacuous"
    _, reference = spy.logps
    assert torch.equal(reference, expected)


def test_a_text_run_installs_nothing(tmp_path):
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    backbone = model.model
    hooks = len(backbone._forward_pre_hooks), len(backbone._forward_hooks)
    groups = [{"prompt": "Describe the image .", "completions": ["A square of noise .", "noise ."], "rewards": [1, 0]}]
    trainer = _trainer(tmp_path, model, processor, is_vlm=False, train_groups=groups)
    assert trainer._image_encodes is None
    assert (len(backbone._forward_pre_hooks), len(backbone._forward_hooks)) == hooks


@pytest.mark.parametrize(("peft", "kl_beta"), [(False, 0.1), (True, 0.0)], ids=["full_fine_tune_sweep", "kl_beta_0"])
def test_a_run_without_a_live_adapters_off_reference_keeps_no_features(tmp_path, caplog, peft, kl_beta):
    """A full fine-tune sweeps its reference at construction and kl_beta 0 scores none, so no pass reads the policy's
    features; the distinct images are still encoded once."""
    processor = tiny_processor(VLM_PROCESSOR)
    with caplog.at_level(logging.INFO, logger=_LOG):
        trainer = _trainer(
            tmp_path, qwen3_vl_policy(processor), processor, peft_config=_LORA if peft else None, kl_beta=kl_beta
        )
    assert not trainer._image_encodes._reuses
    assert "distinct images once" in caplog.text and "The reference" not in caplog.text, caplog.text


def _repeated_image_batch(trainer, processor) -> dict:
    """Both rows of one image group, so the batch holds its image twice."""
    rows = vlm_rows(processor, [_IMAGE_GROUPS[0]])
    return trainer._prepare_inputs(trainer.data_collator([rows[0], rows[1]]))


def test_a_native_expert_lora_run_encodes_its_reference_from_pixels(tmp_path, monkeypatch):
    """Native expert LoRA scores its reference on a separately loaded base, whose backbone the policy's hooks never
    see: the reference keeps the batch's pixel_values while the policy encodes the distinct images once."""
    # The distributed setup refuses expert_lora on a model with no expert layer; the reference is chosen before it.
    monkeypatch.setattr(OfflineGRPOTrainer, "_configure_distributed_modes", lambda self: None)
    processor = tiny_processor(VLM_PROCESSOR)
    reference = qwen3_vl_policy(processor).eval()
    reference_images = _count_encoded_images(reference)
    trainer = _trainer(
        tmp_path,
        qwen3_vl_policy(processor),
        processor,
        peft_config=None,
        ref_model=reference,
        parallelism_config=ParallelismConfig(expert_lora=ExpertLoraSpec(r=2, alpha=4)),
    )
    assert trainer.ref_model is not None and not trainer._precompute_reference, "not the live-base reference mode"
    assert not trainer._image_encodes._reuses
    policy_images = _count_encoded_images(trainer.model)
    batch = _repeated_image_batch(trainer, processor)
    for _ in range(2):
        trainer.compute_loss(trainer.model, batch)
    # The first image forward encodes every row's images, to learn the layout the distinct images take.
    assert policy_images == [2, 1], "the policy encodes each distinct image once"
    assert reference_images == [2, 2]


def _recorded_policy_pass(tmp_path):
    processor = tiny_processor(VLM_PROCESSOR)
    trainer = _trainer(tmp_path, qwen3_vl_policy(processor), processor)
    features = trainer._image_encodes
    assert features._reuses
    ids, mask, keep, vision_inputs = trainer._joined_rows(_image_batch(trainer))
    with features.recording():
        trainer._get_per_token_logps(trainer.model, ids, mask, keep, vision_inputs)
    return trainer, features, (ids, mask, keep, vision_inputs)


def test_each_reference_forward_takes_the_features_of_its_own_policy_forward(tmp_path):
    """A pass of several image forwards keeps one entry per forward, handed over in order: each reference forward
    scores as one that encodes its own images again."""
    processor = tiny_processor(VLM_PROCESSOR)
    trainer = _trainer(tmp_path, qwen3_vl_policy(processor), processor)
    _perturb(trainer.model, "lora_B")
    features = trainer._image_encodes
    batches = [trainer._joined_rows(trainer._prepare_inputs(batch)) for batch in trainer.get_train_dataloader()]
    assert len(batches) == 2 and all(_holds_pixels(rows[3]) for rows in batches)
    with torch.no_grad():
        expected_policy = [trainer._get_per_token_logps(trainer.model, *rows) for rows in batches]
        with trainer._reference_policy() as reference:
            expected = [trainer._get_per_token_logps(reference, *rows) for rows in batches]
    assert not torch.equal(expected[0], expected[1]), "the two batches score alike; an order swap would not show"
    with features.recording():
        policy = [trainer._get_per_token_logps(trainer.model, *rows) for rows in batches]
    with torch.no_grad(), trainer._reference_policy() as reference, features.replaying():
        replayed = [trainer._get_per_token_logps(reference, *rows) for rows in batches]
    for logps, want in zip(policy + replayed, expected_policy + expected, strict=True):
        assert torch.equal(logps, want)


def test_a_reference_forward_over_other_pixels_is_refused(tmp_path):
    """The features are handed over by order; pixels of another shape mean the passes split the batch differently,
    and the reference would read another image's features."""
    trainer, features, (ids, mask, keep, vision_inputs) = _recorded_policy_pass(tmp_path)
    other = vision_inputs | {"pixel_values": vision_inputs["pixel_values"][:-1]}
    with (
        pytest.raises(RuntimeError, match="the two passes split the batch differently"),
        torch.no_grad(),
        trainer._reference_policy() as reference,
        features.replaying(),
    ):
        trainer._get_per_token_logps(reference, ids, mask, keep, other)


def _without_image_outputs(_module, _args, output):
    return type(output)(**{key: value for key, value in output.items() if key != "image_outputs"})


def _new_pixel_tensor(_module, args, kwargs):
    """What FSDP2's mixed-precision pre-forward does: a cast that hands the backbone a new tensor at every call."""
    if kwargs.get("pixel_values") is None:
        return None
    return args, {**kwargs, "pixel_values": kwargs["pixel_values"].clone()}


def test_pixels_cast_to_a_new_tensor_at_each_forward_still_take_the_policys_features(tmp_path):
    """FSDP2 casts the inputs before the backbone's own hooks run, so the reference's pixels are never the tensor the
    policy pass saw; the reference still reads the policy's features and scores as a second encode would."""
    trainer, features, (ids, mask, keep, vision_inputs) = _recorded_policy_pass(tmp_path)
    backbone = hidden_state_backbone(trainer.model)
    with torch.no_grad(), trainer._reference_policy() as reference:
        expected = trainer._get_per_token_logps(reference, ids, mask, keep, vision_inputs)
    with features.recording():
        trainer._get_per_token_logps(trainer.model, ids, mask, keep, vision_inputs)
    backbone.register_forward_pre_hook(_new_pixel_tensor, with_kwargs=True, prepend=True)
    encodes = _counted_encodes(trainer)
    with torch.no_grad(), trainer._reference_policy() as reference, features.replaying():
        replayed = trainer._get_per_token_logps(reference, ids, mask, keep, vision_inputs)
    assert encodes == [], "the reference encoded the images again"
    assert torch.equal(replayed, expected)


def test_a_backbone_that_does_not_return_the_handed_features_is_refused(tmp_path):
    """A forward that takes mm_encoder_outputs but does not read them would score the placeholders as text, with no
    pixels and no features; the returned image_outputs show whether it read the ones handed in."""
    trainer, features, (ids, mask, keep, vision_inputs) = _recorded_policy_pass(tmp_path)
    hidden_state_backbone(trainer.model).register_forward_hook(_without_image_outputs, prepend=True)
    with (
        pytest.raises(RuntimeError, match="did not return them as image_outputs"),
        torch.no_grad(),
        trainer._reference_policy() as reference,
        features.replaying(),
    ):
        trainer._get_per_token_logps(reference, ids, mask, keep, vision_inputs)


def test_input_ids_by_position_still_take_the_policys_features(tmp_path):
    """LLaVA-NeXT's and Granite 4 Vision's roots pass every argument before pixel_values by position and the pixels by
    keyword; the reference still reads the policy's features and scores as a second encode would."""
    trainer, features, (ids, mask, _, vision_inputs) = _recorded_policy_pass(tmp_path)
    backbone = hidden_state_backbone(trainer.model)
    before_pixels = list(inspect.signature(backbone.forward).parameters).index("pixel_values")
    positional = [ids, mask, *[None] * (before_pixels - 2)]
    with torch.no_grad(), trainer._reference_policy():
        expected = backbone(*positional, **vision_inputs).last_hidden_state
    encodes = _counted_encodes(trainer)
    with torch.no_grad(), trainer._reference_policy(), features.replaying():
        replayed = backbone(*positional, **vision_inputs).last_hidden_state
    assert encodes == [], "the reference encoded the images again"
    assert torch.equal(replayed, expected)


def test_pixels_by_position_are_refused_while_replaying(tmp_path):
    """The features replace pixel_values as a keyword; pixels passed by position would reach the forward beside them."""
    trainer, features, (_, _, _, vision_inputs) = _recorded_policy_pass(tmp_path)
    backbone = hidden_state_backbone(trainer.model)
    before_pixels = list(inspect.signature(backbone.forward).parameters).index("pixel_values")
    with (
        pytest.raises(RuntimeError, match="took its pixel_values by position"),
        torch.no_grad(),
        trainer._reference_policy(),
        features.replaying(),
    ):
        backbone(*[None] * before_pixels, vision_inputs["pixel_values"])


def test_features_no_reference_forward_read_are_refused(tmp_path):
    """Kept features left unread mean the reference forwarded fewer image batches than the policy. The next pass starts
    clean."""
    _, features, _ = _recorded_policy_pass(tmp_path)
    with pytest.raises(
        RuntimeError, match=r"kept the image features of 1 forward\(s\) that no reference forward read"
    ):
        with features.replaying():
            pass
    with features.replaying():
        pass


def test_a_backbone_that_returns_no_image_outputs_keeps_the_second_encode(tmp_path, caplog):
    """Chameleon's, Emu3's and Granite 4 Vision's backbones take mm_encoder_outputs but return no image_outputs: the
    first image forward turns the reuse off with one log line, and every later step encodes twice."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    hidden_state_backbone(model).register_forward_hook(_without_image_outputs, prepend=True)
    calls = _count_tower_children(model)
    trainer = _trainer(tmp_path, model, processor)
    assert trainer._image_encodes._reuses
    spy = _Spy(trainer, calls)
    with caplog.at_level(logging.INFO, logger=_LOG):
        trainer.train()
        with torch.no_grad():
            trainer.compute_loss(trainer.model, _image_batch(trainer))
    assert [image for _, image in spy.losses] == [True, True]
    for counts, _ in spy.losses:
        assert counts and set(counts.values()) == {2}, counts
    assert caplog.text.count("returns no image_outputs") == 1, caplog.text


@pytest.mark.parametrize(
    ("family", "tower"), [(TINY_MINISTRAL3_VLM_FAMILY, "Pixtral"), (TINY_MOE_VLM_FAMILIES["lfm2_vl"], "SigLIP 2")]
)
def test_q_and_v_targets_reach_a_pixtral_or_siglip_tower_by_suffix(caplog, family, tower):
    """Pixtral's and SigLIP's attention name their projections q_proj and v_proj, so those targets adapt the tower too
    and the reference with the adapters off encodes other features. Targets kept on the language model install."""
    torch.manual_seed(0)
    adapted = get_peft_model(tiny_family_model(family), _LORA)
    with caplog.at_level(logging.INFO, logger=_LOG):
        assert not build_image_encodes(adapted, reference_reads_policy=True)._reuses, tower
    assert "an adapter sits on" in caplog.text and "vision_tower" in caplog.text, caplog.text
    language_only = LoraConfig(r=2, lora_alpha=4, target_modules=r".*language_model.*\.(q_proj|v_proj)")
    language_adapted = get_peft_model(tiny_family_model(family), language_only)
    assert build_image_encodes(language_adapted, reference_reads_policy=True)._reuses, tower


def _tiny_idefics(version: int) -> nn.Module:
    torch.manual_seed(0)
    text = {"vocab_size": 128, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2}
    text |= {"num_attention_heads": 4, "num_key_value_heads": 2}
    vision = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4}
    vision |= {"image_size": 28, "patch_size": 14}
    if version == 2:
        perceiver = {"hidden_size": 32, "resampler_n_latents": 4, "resampler_depth": 1, "resampler_n_heads": 2}
        perceiver |= {"resampler_head_dim": 8, "num_key_value_heads": 1}
        config = Idefics2Config(
            vision_config=vision, text_config={"model_type": "mistral", **text}, perceiver_config=perceiver
        )
        return Idefics2ForConditionalGeneration(config)
    config = Idefics3Config(vision_config=vision, text_config={"model_type": "llama", **text}, scale_factor=2)
    return Idefics3ForConditionalGeneration(config)


@pytest.mark.parametrize("version", [2, 3])
def test_a_saved_connector_keeps_the_second_encode(caplog, version):
    """Idefics2's and Idefics3's projector is their connector, which no tower or projector name spells. Saved beside
    adapters kept on the language model, it changes with the adapters off, so the reference encodes again; the same
    adapters with a saved head take the policy's features."""
    language_only = r".*text_model.*\.(q_proj|v_proj)"
    saved = LoraConfig(r=2, lora_alpha=4, target_modules=language_only, modules_to_save=["connector"])
    with caplog.at_level(logging.INFO, logger=_LOG):
        encodes = build_image_encodes(get_peft_model(_tiny_idefics(version), saved), reference_reads_policy=True)
    assert not encodes._reuses
    assert "an adapter sits on base_model.model.model.connector," in caplog.text, caplog.text
    head = LoraConfig(r=2, lora_alpha=4, target_modules=language_only, modules_to_save=["lm_head"])
    assert build_image_encodes(get_peft_model(_tiny_idefics(version), head), reference_reads_policy=True)._reuses


def test_a_backbone_naming_no_language_model_keeps_the_second_encode(caplog):
    """Where get_decoder() answers the multimodal model itself, nothing tells the image path from the text path, so
    the reference encodes again."""
    adapted = get_peft_model(_tiny_idefics(3), LoraConfig(r=2, lora_alpha=4, target_modules=r".*text_model.*\.q_proj"))
    backbone = hidden_state_backbone(adapted)
    backbone.get_decoder = lambda: backbone
    with caplog.at_level(logging.INFO, logger=_LOG):
        assert not build_image_encodes(adapted, reference_reads_policy=True)._reuses
    assert "names no language model apart from itself" in caplog.text, caplog.text


def test_mlp_targets_reach_idefics2s_connector(caplog):
    """Idefics2's connector projects through gate_proj, up_proj and down_proj, so MLP targets adapt it too."""
    mlp = LoraConfig(r=2, lora_alpha=4, target_modules=["gate_proj", "up_proj", "down_proj"])
    with caplog.at_level(logging.INFO, logger=_LOG):
        assert not build_image_encodes(get_peft_model(_tiny_idefics(2), mlp), reference_reads_policy=True)._reuses
    assert "an adapter sits on base_model.model.model.connector.modality_projection" in caplog.text, caplog.text


def test_dropout_in_a_connector_keeps_the_second_encode_while_training():
    """The dropout check reads the whole image path, not only the tower: Idefics2's connector drawing dropout in a
    training pass makes the reference encode again."""
    model = _tiny_idefics(2)
    model.config.image_token_id = model.model.image_token_id = 5
    for module in model.modules():
        if isinstance(module, Idefics2PerceiverAttention):
            module.attention_dropout = 0.5
    adapted = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=r".*text_model.*\.(q_proj|v_proj)"))
    encodes = build_image_encodes(adapted, reference_reads_policy=True)
    assert encodes._reuses
    calls = []
    adapted.base_model.model.model.connector.register_forward_hook(lambda *_: calls.append(1))
    ids = torch.tensor([[6] + [5] * model.config.perceiver_config.resampler_n_latents + [8, 9]])
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": torch.randn(1, 1, 3, 28, 28)}
    adapted.train()
    with encodes.recording():
        adapted(**inputs)
    with torch.no_grad(), adapted.disable_adapter(), encodes.replaying():
        adapted(**inputs)
    assert len(calls) == 2, "the reference read features the connector's dropout drew"


def _tiny_apertus() -> nn.Module:
    text = {"vocab_size": 128, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2}
    text |= {"num_attention_heads": 4, "num_key_value_heads": 2}
    audio = {"model_type": "wavtokenizer_encoder", "codebook_size": 32}
    config = Apertus1p5Config(
        text_config=text,
        vision_config={"codebook_size": 32},
        audio_config=audio,
        image_token_id=5,
        audio_token_id=6,
        image_token_offset=32,
        audio_token_offset=64,
    )
    with torch.device("meta"):
        return Apertus1p5ForConditionalGeneration(config)


_LANGUAGE_MODEL = r".*language_model.*\.(q_proj|v_proj)"


@pytest.mark.parametrize(
    "peft_config",
    [
        LoraConfig(r=2, lora_alpha=4, target_modules=r".*language_model.*\.(q_proj|v_proj|embed_tokens)"),
        LoraConfig(r=2, lora_alpha=4, target_modules=_LANGUAGE_MODEL, modules_to_save=["embed_tokens"]),
        LoraConfig(r=2, lora_alpha=4, target_modules=_LANGUAGE_MODEL, trainable_token_indices={"embed_tokens": [5]}),
    ],
    ids=["lora", "saved", "trainable_tokens"],
)
def test_adapted_input_embeddings_keep_the_second_encode(caplog, peft_config):
    """Apertus 1.5 embeds its image tokens with the language model's embed_tokens, so an adapter there changes the
    image features with the adapters off and the reference encodes again; adapters on the rest of the language model
    take the policy's features."""
    with caplog.at_level(logging.INFO, logger=_LOG):
        encodes = build_image_encodes(get_peft_model(_tiny_apertus(), peft_config), reference_reads_policy=True)
    assert not encodes._reuses
    assert "an adapter sits on base_model.model.model.language_model.embed_tokens," in caplog.text, caplog.text
    language_only = LoraConfig(r=2, lora_alpha=4, target_modules=_LANGUAGE_MODEL)
    assert build_image_encodes(get_peft_model(_tiny_apertus(), language_only), reference_reads_policy=True)._reuses


def test_a_backbone_that_takes_no_features_installs_nothing(tmp_path, caplog):
    """Nemotron omni embeds its images at the root, so its backbone has no mm_encoder_outputs to take."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["nemotron_h_omni"])
    with caplog.at_level(logging.INFO, logger=_LOG):
        trainer = _trainer(tmp_path, model, tiny_processor("nemotron_h_omni"))
    assert trainer._image_encodes is None
    assert "takes no mm_encoder_outputs" in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
