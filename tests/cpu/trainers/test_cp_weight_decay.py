#!/usr/bin/env python
"""Which parameters ``weight_decay`` reaches under the CP wrapper. HF's decay rule names a parameter by its module path
and an optimizer looks it up by its ``named_parameters()`` name. ``UlyssesModel`` drops levels from the second alone,
and a name the lookup misses lands in the no-decay group without a word."""

from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig
from torch import nn
from transformers import Trainer

from halo.distributed.context_parallel.model_rules import SUPPORTED_ATTN_IMPLEMENTATIONS
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.model_loading.parallel.peft_setup import apply_cp_adapter_trainability, build_peft_model
from halo.models.introspection.unwrapping import plain_adapter_key
from halo.optimizers.param_groups import decay_groups
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.cp_model import one_rank_cp
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MOE_FAMILIES, tiny_family_model

_FAMILIES = {"dense": TINY_DENSE_FAMILY, "moe": TINY_MOE_FAMILIES["qwen3_moe"]}


def _model(kind: str, *, cp: bool, lora: bool = False, ep: bool = False) -> nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(_FAMILIES[kind])
    if ep:
        apply_ep_layers(model, single_process_ep_config())
        assert list(named_ep_layers(model)), "premise: the MoE blocks are EP layers"
    if cp:
        # The Ulysses validator reads a flash label; no attention kernel runs here.
        model.config._attn_implementation = SUPPORTED_ATTN_IMPLEMENTATIONS[0]
        model = one_rank_cp(model)
    if lora:
        config = LoraConfig(target_modules=["q_proj", "v_proj"], modules_to_save=["lm_head"])
        model, _ = build_peft_model(model, config, SimpleNamespace(gradient_checkpointing=False, bf16=False))
        if cp:
            apply_cp_adapter_trainability(model)
    return model


def _split(model: nn.Module, decay_names: list[str]) -> tuple[set[str], set[str]]:
    """The plain names in the decay and the no-decay group an optimizer builder would get."""
    decay, no_decay = decay_groups(model.named_parameters(), decay_names, 0.1, keep_empty=True)
    return {plain_adapter_key(n) for n in decay["param_names"]}, {
        plain_adapter_key(n) for n in no_decay["param_names"]
    }


def _trainer_split(model: nn.Module) -> tuple[set[str], set[str]]:
    trainer = object.__new__(DistributedSFTTrainer)
    return _split(model, trainer.get_decay_parameter_names(model))


@pytest.mark.parametrize(
    ("kind", "options"),
    [
        ("dense", {}),
        ("dense", {"lora": True}),
        ("moe", {}),
        ("moe", {"ep": True}),
        ("moe", {"lora": True}),
    ],
    ids=["dense", "dense_lora", "moe", "moe_ep", "moe_lora"],
)
def test_cp_decays_the_parameters_the_plain_model_decays(kind, options):
    plain = _model(kind, cp=False, **options)
    expected = _split(plain, Trainer.get_decay_parameter_names(None, plain))
    assert expected[0], "premise: the plain model decays some parameter"
    if not options.get("lora"):
        assert expected[1], "premise: the plain model exempts its norms"

    assert _trainer_split(plain) == expected
    assert _trainer_split(_model(kind, cp=True, **options)) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
