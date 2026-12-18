#!/usr/bin/env python
"""OfflineGRPOTrainer on raw image groups, built as the script builds it: every forward over an image row holds that
row's pixels, or features for them (the batch's distinct images encoded once, or the policy pass's for the reference),
whether the policy's, the run-start reference sweep's, the reference scored live with the adapters off, or
evaluation's; and its constructor refuses what an image run cannot train."""

from types import SimpleNamespace

import pytest
import torch
from accelerate import PartialState
from datasets import Dataset
from peft import LoraConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.offline_grpo import offline_grpo_config
from tests.common.offline_grpo_vlm import VLM_PROCESSOR, image_group, noise_image, qwen3_vl_policy
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.common.tiny_processors import tiny_processor

PartialState(cpu=True)

# Two image groups for each text group, so most batches hold an image and one may not.
_GROUPS = [image_group(noise_image(seed), rewards=(1.0, -float(seed))) for seed in range(4)] + [image_group(None)]
_LORA = LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")


@pytest.fixture(autouse=True)
def _datasets_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _record_image_forwards(model, image_token_id: int) -> list[str | None]:
    """For each forward of the multimodal backbone over a batch holding an image placeholder, what its forward got
    for the image: ``"pixels"``, ``"features"`` (encoded once per distinct image, or the policy pass's read by the
    reference) or ``None``. A forward hook
    sees the keywords after every pre-hook, the trainer's swap included. Both log-prob paths reach the backbone: the
    full one through the root's forward, the chunked one directly."""
    forwards = []

    def record(_module, args, kwargs, _output):
        input_ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
        if bool((input_ids == image_token_id).any()):
            features = (kwargs.get("mm_encoder_outputs") or {}).get("image")
            forwards.append(
                "pixels" if kwargs.get("pixel_values") is not None else "features" if features is not None else None
            )

    model.model.register_forward_hook(record, with_kwargs=True)
    return forwards


def _args(tmp_path, *, chunked: bool, **fields):
    return offline_grpo_config(
        str(tmp_path),
        steps=1,
        save_steps=1,
        seed=0,
        kl_beta=0.1,
        sequence_length=64,
        save=False,
        use_chunked_grpo_logprobs=chunked,
        gradient_checkpointing=False,
        use_cpu=True,
        bf16=False,
        dataset_num_proc=1,
        **fields,
    )


@pytest.mark.parametrize(
    ("peft", "chunked"),
    [(False, False), (False, True), (True, False), (True, True)],
    ids=["run_start_sweep-full", "run_start_sweep-chunked", "adapters_off-full", "adapters_off-chunked"],
)
def test_every_forward_over_an_image_row_holds_its_pixels(tmp_path, peft, chunked):
    """A full fine-tune sweeps its run-start reference at construction; an adapter run scores it live with the
    adapters off beside each policy forward, from the policy pass's image features. Evaluation's batches hold a group's
    rows together, so they take their distinct images encoded once. A forward that drops the pixels reads the
    placeholders as text."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    forwards = _record_image_forwards(model, processor.image_token_id)
    trainer = OfflineGRPOTrainer(
        model=model,
        args=_args(tmp_path, chunked=chunked),
        train_dataset=Dataset.from_list(_GROUPS),
        eval_dataset=Dataset.from_list(_GROUPS),
        processing_class=processor,
        peft_config=_LORA if peft else None,
        parallelism_config=ParallelismConfig(),
        moe_balancing="none",
        resume_checkpoint=None,
        is_vlm=True,
    )
    swept = len(forwards)
    assert (swept > 0) is not peft, "a full fine-tune sweeps its reference at construction, an adapter run does not"
    result = trainer.train()
    trained = len(forwards)
    metrics = trainer.evaluate()
    assert torch.isfinite(torch.tensor(result.training_loss)) and torch.isfinite(torch.tensor(metrics["eval_loss"]))
    assert trained > swept and len(forwards) > trained, "training or evaluation forwarded no image row"
    assert None not in forwards, f"{forwards.count(None)} of {len(forwards)} image forwards got no pixels"
    assert "features" in forwards, "no forward took its distinct images encoded once"


def _construct(
    tmp_path, model, processing_class, *, parallelism_config=None, chunked=False, batch_size=1, ref_model=None
):
    return OfflineGRPOTrainer(
        model=model,
        ref_model=ref_model,
        args=_args(tmp_path, chunked=chunked, per_device_train_batch_size=batch_size, per_device_eval_batch_size=1),
        train_dataset=Dataset.from_list(_GROUPS),
        processing_class=processing_class,
        parallelism_config=parallelism_config or ParallelismConfig(),
        is_vlm=True,
    )


def test_an_image_run_needs_the_processor(tmp_path):
    processor = tiny_processor(VLM_PROCESSOR)
    with pytest.raises(ValueError, match="needs the checkpoint's processor"):
        _construct(tmp_path, qwen3_vl_policy(processor), processor.tokenizer)


@pytest.mark.parametrize(
    ("axis", "message"), [("is_cp_mode", "context parallelism"), ("is_pp_mode", "pipeline parallelism")]
)
def test_the_trainer_refuses_an_image_run_under_cp_or_pp(tmp_path, axis, message):
    """Built from Python, past the script's own refusal."""
    processor = tiny_processor(VLM_PROCESSOR)
    parallelism = SimpleNamespace(is_cp_mode=False, is_pp_mode=False, expert_lora=None)
    setattr(parallelism, axis, True)
    with pytest.raises(ValueError, match=f"does not support {message}"):
        _construct(tmp_path, qwen3_vl_policy(processor), processor, parallelism_config=parallelism)


def test_the_trainer_refuses_an_image_batch_its_chunked_path_would_cut(tmp_path):
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor, attn="flash_attention_4")
    with pytest.raises(ValueError, match="pixels cannot be cut"):
        _construct(tmp_path, model, processor, chunked=True, batch_size=2)


def test_the_trainer_refuses_an_image_batch_its_reference_would_cut(tmp_path):
    """The policy scores the batch whole; the reference, on another backend, would score it one row at a time."""
    processor = tiny_processor(VLM_PROCESSOR)
    policy = qwen3_vl_policy(processor)
    reference = qwen3_vl_policy(processor, attn="flash_attention_4").eval()
    with pytest.raises(ValueError, match="pixels cannot be cut"):
        _construct(tmp_path, policy, processor, chunked=True, batch_size=2, ref_model=reference)


def test_the_trainer_refuses_chunked_log_probs_on_a_backbone_that_takes_no_pixels(tmp_path):
    """Nemotron omni embeds its images at the root, so the chunked path's backbone forward would never see them."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["nemotron_h_omni"])
    with pytest.raises(ValueError, match="use_chunked_grpo_logprobs: false"):
        _construct(tmp_path, model, tiny_processor("nemotron_h_omni"), chunked=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
