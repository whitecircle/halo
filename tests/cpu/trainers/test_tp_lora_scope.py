"""Native TP LoRA is admitted only for dense, unquantized SFT with one TP replica."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

from halo.trainers.distillation.self_distillation import DistributedSelfDistillationTrainer
from halo.trainers.parallelism.adapter_rules import reject_tp_lora_scope
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.parallelism import make_parallelism_config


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
    reject_tp_lora_scope(_model(), _config(), supports_tp_lora=True)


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
        reject_tp_lora_scope(_model(), _config(**axis), supports_tp_lora=True)


def test_other_trainers_and_moe_are_refused():
    for model, supports_tp_lora in ((_model(), False), (_model(experts=4), True)):
        with pytest.raises(ValueError, match="dense SFT, DP=1"):
            reject_tp_lora_scope(model, _config(), supports_tp_lora=supports_tp_lora)


def test_self_distillation_does_not_inherit_sft_tp_lora_admission():
    assert DistributedSFTTrainer.SUPPORTS_TP_LORA
    assert not DistributedSelfDistillationTrainer.SUPPORTS_TP_LORA


@pytest.mark.parametrize("prewrapped", [False, True], ids=["peft_config", "peft_model"])
def test_sft_subclasses_must_declare_tp_lora_support(prewrapped):
    class UndeclaredSFT(DistributedSFTTrainer):
        pass

    class OptedInSFT(DistributedSFTTrainer):
        SUPPORTS_TP_LORA = True

    def init_trl(self, model, **kwargs):
        self.model = model
        self.args = SimpleNamespace(optim="adamw_torch")

    model = nn.Module()
    model.q_proj = nn.Linear(8, 8)
    adapter = LoraConfig(r=4, target_modules=["q_proj"])
    with patch("halo.distributed.parallelism_config.validate_nvlink_domain_against_fabric"):
        config = make_parallelism_config(world_size=2, gpus_per_node=2, tp_size=2)
    kwargs = {"model": get_peft_model(model, adapter)} if prewrapped else {"model": model, "peft_config": adapter}
    with (
        patch.object(SFTTrainer, "__init__", init_trl),
        patch("halo.trainers.distributed_trainer.agree_rank_uniform_env"),
    ):
        with pytest.raises(ValueError, match="LoRA/PEFT adapters are not supported with Tensor Parallelism"):
            UndeclaredSFT(parallelism_config=config, **kwargs)
        # Both trainers that opt in reach the mesh check on the same unsharded model.
        for trainer in (DistributedSFTTrainer, OptedInSFT):
            with pytest.raises(ValueError, match="named one-dimensional"):
                trainer(parallelism_config=config, **kwargs)


def test_model_id_and_quantized_base_are_refused():
    with pytest.raises(ValueError, match="preloaded"):
        reject_tp_lora_scope("some/model", _config(), supports_tp_lora=True)
    model = _model()
    model.is_loaded_in_4bit = True
    with pytest.raises(ValueError, match="floating-point"):
        reject_tp_lora_scope(model, _config(), supports_tp_lora=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
