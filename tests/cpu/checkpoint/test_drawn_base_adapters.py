#!/usr/bin/env python
"""Adapters over weights ``load_distributed_model`` drew (``init_from_scratch``) are refused at every adapter save and
at trainer construction, since the adapter would name the pretrained checkpoint as its base. A model read from a
checkpoint, one built by hand, and the draw with its adapters folded in pass."""

import os

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM
from trl import SFTConfig

from halo.checkpoint.adapters import read_adapter_config
from halo.checkpoint.format import ADAPTER_CONFIG_FILE, RESUME_ADAPTER_DIR
from halo.checkpoint.parallel.adapters import (
    reject_adapters_over_drawn_weights,
    save_expert_lora_adapters,
    save_peft_adapters,
    save_resume_adapter,
)
from halo.checkpoint.weights_source import LOADED_WEIGHTS_FROM_ATTR, has_drawn_weights
from halo.distributed.expert_parallel.moe_layer.expert_lora import EXPERT_LORA_RANK_MULTIPLE
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.model_loading.parallel.loader import load_distributed_model
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.adapters import randomize_adapters
from tests.common.checkpoint_io import save_context
from tests.common.cp_model import unpatched_cp_wrapper
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model, word_level_tokenizer

WORDS = ("hello", "world")
_REFUSED = (
    r"Adapters over weights load_distributed_model drew \(init_from_scratch\) have no base checkpoint.*"
    r"adapter_config.json would name '[^']*pretrained'.*build_keyed_model.*without init_from_scratch.*"
    r"merge_and_unload\(\).*full weights"
)
_ATTENTION_TARGETS = ["q_proj", "v_proj"]
_EXPERT_SPEC = ExpertLoraSpec(r=EXPERT_LORA_RANK_MULTIPLE, alpha=2 * EXPERT_LORA_RANK_MULTIPLE)


@pytest.fixture
def pretrained(tmp_path) -> str:
    """The checkpoint a from-scratch run takes its config and tokenizer from."""
    path = str(tmp_path / "pretrained")
    torch.manual_seed(1)
    Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).save_pretrained(path)
    word_level_tokenizer(WORDS).save_pretrained(path)
    return path


def _drawn(pretrained: str) -> torch.nn.Module:
    model, _ = load_distributed_model(
        pretrained,
        make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=False),
        torch.float32,
        trust_remote_code=False,
        attn_implementation="eager",
        init_from_scratch=True,
        init_seed=0,
    )
    return model


def _with_lora(model: torch.nn.Module) -> PeftModel:
    peft_model = get_peft_model(
        model, LoraConfig(r=8, lora_alpha=16, target_modules=_ATTENTION_TARGETS, task_type="CAUSAL_LM")
    )
    randomize_adapters(peft_model, std=0.3, lora_b_only=True)
    return peft_model


def _expert_model(source: str | None, *, cp: bool) -> torch.nn.Module:
    """A tiny MoE with native expert adapters, stamped as ``load_distributed_model`` stamps a model it drew (``None``)
    or read from ``source``; the stamp sits on the CP wrapper where the CP loaders return one."""
    model = apply_ep_layers(
        tiny_family_model(TINY_MOE_FAMILIES["qwen3_moe"]), single_process_ep_config(expert_lora=_EXPERT_SPEC)
    )
    model.config._name_or_path = "halo-test/pretrained"
    if cp:
        model = unpatched_cp_wrapper(model)
    setattr(model, LOADED_WEIGHTS_FROM_ATTR, source)
    return model


def _expert_context(model):
    config = make_parallelism_config(world_size=1, gpus_per_node=1, expert_lora=_EXPERT_SPEC)
    return save_context(model, config, has_ep_layers=True, has_expert_lora=True)


def test_the_loader_marks_a_draw_and_nothing_else(pretrained):
    assert has_drawn_weights(_drawn(pretrained))
    read = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG))
    assert not has_drawn_weights(read), "an unstamped model, built by hand or by from_pretrained, read no draw"
    setattr(read, LOADED_WEIGHTS_FROM_ATTR, pretrained)
    assert not has_drawn_weights(read)


@pytest.mark.parametrize("saver", [save_peft_adapters, save_resume_adapter], ids=["export", "resume-adapter"])
def test_a_peft_save_over_a_draw_is_refused_before_anything_is_written(pretrained, tmp_path, saver):
    output_dir = tmp_path / "adapter"

    with pytest.raises(ValueError, match=_REFUSED):
        saver(save_context(_with_lora(_drawn(pretrained))), str(output_dir))
    assert not output_dir.exists()


@pytest.mark.parametrize("cp", [False, True], ids=["plain", "cp-wrapped"])
@pytest.mark.parametrize("peft", [False, True], ids=["expert-only", "mixed"])
def test_an_expert_adapter_save_over_a_draw_is_refused(tmp_path, cp, peft):
    model = _expert_model(None, cp=cp)
    if peft:
        model = get_peft_model(model, LoraConfig(r=EXPERT_LORA_RANK_MULTIPLE, target_modules=_ATTENTION_TARGETS))
    ctx = _expert_context(model)
    saver = save_peft_adapters if peft else save_expert_lora_adapters

    with pytest.raises(ValueError, match="have no base checkpoint.*would name 'halo-test/pretrained'"):
        saver(ctx, str(tmp_path / "adapter"))
    with pytest.raises(ValueError, match="have no base checkpoint"):
        save_resume_adapter(ctx, str(tmp_path / "checkpoint"))
    assert not (tmp_path / "adapter").exists()
    assert not (tmp_path / "checkpoint" / RESUME_ADAPTER_DIR).exists()


def test_adapters_over_a_read_checkpoint_save_and_name_it(tmp_path, pretrained):
    """The negative control of the refusals above: one stamp apart, each save writes and names its base."""
    model = AutoModelForCausalLM.from_pretrained(pretrained, dtype=torch.float32)
    setattr(model, LOADED_WEIGHTS_FROM_ATTR, pretrained)
    save_peft_adapters(save_context(_with_lora(model)), str(tmp_path / "attention"))
    assert read_adapter_config(str(tmp_path / "attention"))["base_model_name_or_path"] == pretrained

    save_expert_lora_adapters(
        _expert_context(_expert_model("halo-test/pretrained", cp=True)), str(tmp_path / "experts")
    )
    assert read_adapter_config(str(tmp_path / "experts"))["base_model_name_or_path"] == "halo-test/pretrained"


def test_adapters_on_an_unstamped_model_save(tmp_path):
    """A model no loader stamped, whose ``_name_or_path`` is empty, is not taken for a draw."""
    save_peft_adapters(save_context(_with_lora(Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)))), str(tmp_path))
    assert os.path.isfile(tmp_path / ADAPTER_CONFIG_FILE)


def test_the_folded_draw_passes_and_saves_as_the_trained_policy(pretrained, tmp_path):
    """The refusal's remedy for adapters already trained over a draw: the folded model holds no adapter, so the gate
    lets it through, and its full-weight save reproduces the trained policy."""
    policy = _with_lora(_drawn(pretrained))
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    with torch.no_grad():
        trained = policy.eval()(input_ids=ids).logits
    folded = policy.merge_and_unload()
    assert has_drawn_weights(folded), "premise: the fold keeps the loader's stamp"

    reject_adapters_over_drawn_weights(folded)
    folded.save_pretrained(tmp_path / "full")
    with torch.no_grad():
        reread = AutoModelForCausalLM.from_pretrained(tmp_path / "full", dtype=torch.float32).eval()(input_ids=ids)
    torch.testing.assert_close(reread.logits, trained, rtol=0, atol=1e-5)


def _trainer(model, tokenizer, output_dir: str, **kwargs) -> DistributedSFTTrainer:
    ids = tokenizer("hello world hello world")["input_ids"]
    args = SFTConfig(
        output_dir=output_dir,
        use_cpu=True,
        bf16=False,
        max_length=len(ids),
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=1,
        report_to="none",
    )
    return DistributedSFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": [ids] * 2, "labels": [ids] * 2}),
        processing_class=tokenizer,
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
        moe_balancing="none",
        **kwargs,
    )


@pytest.mark.parametrize("attach", ["caller", "trainer"], ids=["peft-model-handed-in", "peft-config-handed-in"])
def test_a_trainer_over_adapters_on_a_draw_refuses_before_any_step(pretrained, tmp_path, attach):
    model = _drawn(pretrained)
    lora = LoraConfig(r=8, lora_alpha=16, target_modules=_ATTENTION_TARGETS, task_type="CAUSAL_LM")
    if attach == "caller":
        model, kwargs = get_peft_model(model, lora), {}
    else:
        kwargs = {"peft_config": lora}

    with pytest.raises(ValueError, match=_REFUSED):
        _trainer(model, word_level_tokenizer(WORDS), str(tmp_path / "run"), **kwargs)


def test_a_trainer_over_the_draw_without_adapters_trains_and_saves(pretrained, tmp_path):
    """A full fine-tune of the draw, the refusal's first remedy, still builds, trains and checkpoints."""
    trainer = _trainer(_drawn(pretrained), word_level_tokenizer(WORDS), str(tmp_path / "run"))
    trainer.train()
    assert (tmp_path / "run" / "checkpoint-1" / "trainer_state.json").is_file()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
