#!/usr/bin/env python
"""The MoK GPU rows' verdict on which EP layers ran MoK and in which recipe: each check trips on the run it exists for,
DeepEP layers, a layer no forward reached and forwards in the other recipe, and a recorder a later install replaced
records nothing, on one gloo rank."""

import datetime

import pytest
import torch
import torch.nn as nn
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

from halo.distributed.expert_parallel import mok
from halo.distributed.expert_parallel.families.qwen3 import EPQwen3MoELayer
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.gloo import run_gloo_ranks
from tests.common.mok_runs import MOK_MXFP8, MOK_TINY_OVERRIDES, MoKLaunches

_TOKENS = 8


def _layers(backend: str) -> nn.ModuleDict:
    def layer() -> nn.Module:
        block = Qwen3MoeSparseMoeBlock(Qwen3MoeConfig(**MOK_TINY_OVERRIDES, num_experts=4))
        return stubbed_rank_ep_layer(
            EPQwen3MoELayer, block, 1, 1, 0, grouped=True, moe_backend=backend, mok_token_capacity=512
        )

    return nn.ModuleDict({"first": layer(), "second": layer()})


def _forward(*layers: nn.Module) -> None:
    for layer in layers:
        layer._dispatch_compute_combine(
            torch.zeros(_TOKENS, layer.hidden_dim),
            torch.zeros(_TOKENS, 2, dtype=torch.long),
            torch.zeros(_TOKENS, 2),
            torch.float32,
        )


def _judged_on_rank(rank: int) -> None:
    torch.cuda.is_available = lambda: False  # require_mok refuses a visible GPU that is not SM103
    mok._mok = object
    mok._MoKFn.apply = lambda x, *args: x
    replaced = MoKLaunches().install()
    launches = MoKLaunches().install().install()

    def verdicts(model: nn.Module, mxfp8: bool, recorder: MoKLaunches = launches) -> tuple[bool, ...]:
        return tuple(recorder.checks(model, mxfp8=mxfp8, device=torch.device("cpu")).values())

    model = _layers("mok")
    _forward(*model.values())
    assert verdicts(model, mxfp8=False, recorder=replaced) == (True, False, False), "a replaced recorder"
    assert verdicts(model, mxfp8=False) == (True, True, True)
    _forward(model["first"])
    assert verdicts(model, mxfp8=False) == (True, False, False), "a layer no forward reached"
    _forward(*model.values())
    assert verdicts(model, mxfp8=True) == (True, True, False), "bf16 forwards judged as MXFP8"
    for layer in model.values():
        assert layer.set_lowp_compute(MOK_MXFP8, weight_cacheable=True)
    _forward(*model.values())
    assert verdicts(model, mxfp8=True) == (True, True, True)
    assert verdicts(_layers("deepep"), mxfp8=False) == (False, False, False), "DeepEP layers"
    assert verdicts(nn.Linear(2, 2), mxfp8=False) == (False, False, False), "a model with no EP layer"


def test_each_mok_launch_check_trips_on_the_run_it_exists_for():
    run_gloo_ranks(_judged_on_rank, 1, pg_timeout=datetime.timedelta(seconds=60))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
