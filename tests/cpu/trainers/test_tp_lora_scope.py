"""Native TP LoRA is admitted only for dense, unquantized SFT with one TP replica."""

from types import SimpleNamespace

import pytest
import torch.nn as nn

from halo.trainers.distillation.self_distillation import DistributedSelfDistillationTrainer
from halo.trainers.parallelism.adapter_rules import validate_tp_lora_scope
from halo.trainers.sft import DistributedSFTTrainer


def _model(*, experts=0):
    model = nn.Module()
    model.q_proj = nn.Linear(8, 8)
    model.config = SimpleNamespace(num_experts=experts)
    return model


def _config(**overrides):
    values = {
        "data_parallel_size": 1,
        "ep_size": 1,
        "is_expert_tp_mode": False,
        "is_cp_mode": False,
        "is_pp_mode": False,
    }
    return SimpleNamespace(**(values | overrides))


def test_dense_sft_pure_tp_scope_is_admitted():
    validate_tp_lora_scope(_model(), _config(), supports_tp_lora=True)


@pytest.mark.parametrize(
    "axis",
    [
        {"data_parallel_size": 2},
        {"ep_size": 2},
        {"is_expert_tp_mode": True},
        {"is_cp_mode": True},
        {"is_pp_mode": True},
    ],
)
def test_other_parallel_axes_are_refused(axis):
    with pytest.raises(ValueError, match="dense SFT, DP=1"):
        validate_tp_lora_scope(_model(), _config(**axis), supports_tp_lora=True)


def test_other_trainers_and_moe_are_refused():
    for model, supports_tp_lora in ((_model(), False), (_model(experts=4), True)):
        with pytest.raises(ValueError, match="dense SFT, DP=1"):
            validate_tp_lora_scope(model, _config(), supports_tp_lora=supports_tp_lora)


def test_self_distillation_does_not_inherit_sft_tp_lora_admission():
    assert DistributedSFTTrainer.SUPPORTS_TP_LORA
    assert not DistributedSelfDistillationTrainer.SUPPORTS_TP_LORA


def test_model_id_and_quantized_base_are_refused():
    with pytest.raises(ValueError, match="preloaded"):
        validate_tp_lora_scope("some/model", _config(), supports_tp_lora=True)
    model = _model()
    model.is_loaded_in_4bit = True
    with pytest.raises(ValueError, match="floating-point"):
        validate_tp_lora_scope(model, _config(), supports_tp_lora=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
