#!/usr/bin/env python
"""The tiny Qwen4 family the GPU rows build (``qwen4_moe_text``, ``qwen4_moe``) runs transformers' Qwen4 classes at every
width the release sets against its hidden size, with decays that forget within a token as rarely as the release's do:
at random init most heads do, which leaves their decay gates' gradients to rounding."""

import math
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration, Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedDeltaNet

from tests.common.qwen4_moe_release import load_record
from tests.common.tiny_models import (
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    TINY_QWEN4_MOE_TEXT_CONFIG,
    tiny_family_model,
)

# Each width the release sets against another of its sizes.
_RELEASE_WIDTHS = {
    "linear keys over hidden": lambda c: c.linear_num_key_heads * c.linear_key_head_dim / c.hidden_size,
    "linear values over hidden": lambda c: c.linear_num_value_heads * c.linear_value_head_dim / c.hidden_size,
    "value heads per key head": lambda c: c.linear_num_value_heads / c.linear_num_key_heads,
    "attention queries over hidden": lambda c: c.num_attention_heads * c.head_dim / c.hidden_size,
    "expert FFN over hidden": lambda c: c.moe_intermediate_size / c.hidden_size,
    "shared expert FFN over hidden": lambda c: c.shared_expert_intermediate_size / c.hidden_size,
    "hyper-connection low rank over hidden": lambda c: c.hc_lowrank / c.hidden_size,
    "PLE embedding over hidden": lambda c: c.ple_embed_dim / c.hidden_size,
    "indexer head over attention head": lambda c: c.indexer_head_dim / c.head_dim,
}
# A head forgets within a token when its decay at a zero gate input, -exp(A_log) * softplus(dt_bias), falls under
# ln(1/100). 2.6% of the release's 960 heads do (snapshot 849378c8) and 78% at random init; the bar sits between.
_FORGETTING_HEADS_MAX_FRACTION = 0.1
# The seeds the Qwen4 GPU rows build the family at.
_ROW_SEEDS = (0, 42, 1234)


def _forgetting_fraction(model) -> float:
    layers = [m for m in model.modules() if isinstance(m, Qwen4MoeTextGatedDeltaNet)]
    assert layers, "premise: the model holds GatedDeltaNet layers"
    decays = torch.cat([-m.A_log.detach().exp() * torch.nn.functional.softplus(m.dt_bias.detach()) for m in layers])
    return (decays < -math.log(100)).float().mean().item()


@pytest.mark.parametrize(
    ("family", "model_class"),
    [
        (TINY_MOE_FAMILIES["qwen4_moe_text"], Qwen4MoeForCausalLM),
        (TINY_MOE_VLM_FAMILIES["qwen4_moe"], Qwen4MoeForConditionalGeneration),
    ],
    ids=["text", "composite"],
)
def test_the_tiny_family_builds_transformers_qwen4_classes(family, model_class):
    assert type(tiny_family_model(family)) is model_class


def test_the_tiny_family_keeps_every_width_of_the_release():
    """Flash-Next's tiny towers, or the record's sizes alone, run GatedDeltaNet at other key and value widths."""
    release = SimpleNamespace(**load_record()["release"]["parsed_config"]["text_config"])
    tiny = tiny_family_model(TINY_MOE_FAMILIES["qwen4_moe_text"]).config
    widths = {name: (width(tiny), width(release)) for name, width in _RELEASE_WIDTHS.items()}
    assert all(ours == released for ours, released in widths.values()), widths


@pytest.mark.parametrize("seed", _ROW_SEEDS)
@pytest.mark.parametrize(
    "family", [TINY_MOE_FAMILIES["qwen4_moe_text"], TINY_MOE_VLM_FAMILIES["qwen4_moe"]], ids=["text", "composite"]
)
def test_the_tiny_familys_heads_forget_within_a_token_as_rarely_as_the_releases(family, seed):
    torch.manual_seed(seed)
    assert _forgetting_fraction(tiny_family_model(family)) <= _FORGETTING_HEADS_MAX_FRACTION


def test_random_init_leaves_most_heads_forgetting_within_a_token():
    """Anti-vacuity: the same config at transformers' own init."""
    torch.manual_seed(0)
    assert _forgetting_fraction(Qwen4MoeForCausalLM(Qwen4MoeTextConfig(**TINY_QWEN4_MOE_TEXT_CONFIG))) > 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
