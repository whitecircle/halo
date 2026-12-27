#!/usr/bin/env python
"""A LoRA target pattern written for the hub's module paths misses the attention a Ulysses wrapper holds one
``original_attention`` level down, so PEFT would adapt the MLP alone: the check refuses it, and a target that takes the
level or a name list adapts the modules it adapts without context parallelism."""

import pytest
from peft import LoraConfig

from halo.models.introspection.unwrapping import plain_module_name, strip_cp_attention_level
from halo.models.peft_targets import lora_target_paths, reject_lora_targets_hidden_by_cp
from tests.common.cp_model import one_rank_cp, tiny_cp_qwen3

HUB_PATTERN = r".*layers\.\d+\.(self_attn\.(q_proj|v_proj)|mlp\.down_proj)"
LEVEL_PATTERN = r".*layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|v_proj)|mlp\.down_proj)"


def _cp_model():
    """The model as the CP loader hands it to PEFT; ``cp_size=1`` still wraps the attention."""
    return one_rank_cp(tiny_cp_qwen3())


def test_a_pattern_for_the_hub_paths_is_refused_under_cp():
    config = LoraConfig(target_modules=HUB_PATTERN)
    model = _cp_model()
    with pytest.raises(ValueError, match=r"4 module\(s\).*one 'original_attention' level down"):
        reject_lora_targets_hidden_by_cp(model, config)
    # What PEFT would adapt past the check: the MLP alone.
    assert {path.rsplit(".", 1)[-1] for path in lora_target_paths(model, config)} == {"down_proj"}
    reject_lora_targets_hidden_by_cp(tiny_cp_qwen3(), config)


@pytest.mark.parametrize("targets", [LEVEL_PATTERN, ["q_proj", "v_proj", "down_proj"]], ids=["pattern", "names"])
def test_a_target_taking_the_level_adapts_what_it_adapts_without_cp(targets):
    config = LoraConfig(target_modules=targets)
    model = _cp_model()
    reject_lora_targets_hidden_by_cp(model, config)
    under_cp = {strip_cp_attention_level(plain_module_name(path)) for path in lora_target_paths(model, config)}
    assert under_cp == lora_target_paths(tiny_cp_qwen3(), config)
    assert any(".self_attn." in path for path in under_cp)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
