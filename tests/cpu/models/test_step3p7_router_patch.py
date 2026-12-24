"""Step-3.7's router patch: bitwise the upstream router on an fp32 weight, and the same fp32 routing where the run dtype
cast the weight to bf16 or autocast is on, on the router and through the EP layer."""

import importlib.util

import pytest
import torch
import torch.nn as nn
from transformers.models.step3p7.modeling_step3p7 import Step3p7TopKRouter

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families.step3p7 import _router_forward
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def _upstream_router_forward():
    """The router forward transformers ships, off a second execution of its module: the patch replaces the imported
    class's forward process-wide, so an earlier test in the session may have installed it."""
    spec = importlib.util.find_spec(Step3p7TopKRouter.__module__)
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    return pristine.Step3p7TopKRouter.forward


UPSTREAM_ROUTER_FORWARD = _upstream_router_forward()


@pytest.fixture
def config(monkeypatch):
    # Restores the class's forward on teardown, so the patch does not outlive the test.
    monkeypatch.setattr(Step3p7TopKRouter, "forward", UPSTREAM_ROUTER_FORWARD)
    return tiny_family_model(TINY_MOE_FAMILIES["step3p7"]).config


def _router(config, dtype: torch.dtype) -> Step3p7TopKRouter:
    """A router whose weight holds bf16 values, stored at ``dtype``."""
    torch.manual_seed(0)
    router = Step3p7TopKRouter(config.text_config)
    nn.init.normal_(router.weight, std=0.2)
    nn.init.normal_(router.e_score_correction_bias, std=0.3)
    router.weight.data = router.weight.data.to(torch.bfloat16).to(dtype)
    return router


def _hidden(config) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.randn((3, 64, config.text_config.hidden_size), generator=generator).to(torch.bfloat16)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32_weight", "bf16_weight"])
@pytest.mark.parametrize("autocast", [False, True], ids=["plain", "autocast"])
def test_every_load_routes_as_the_upstream_router_does_in_fp32(config, dtype, autocast):
    hidden = _hidden(config)
    expected = UPSTREAM_ROUTER_FORWARD(_router(config, torch.float32), hidden)
    assert not torch.equal(UPSTREAM_ROUTER_FORWARD(_router(config, torch.bfloat16), hidden)[0].float(), expected[0])
    apply_family_patches(config, None)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        actual = _router(config, dtype)(hidden)
    for got, want in zip(actual, expected, strict=True):
        assert got.dtype == want.dtype and torch.equal(got, want)


def test_the_ep_layer_routes_on_the_upstream_router_s_fp32_logits(config):
    model = tiny_family_model(TINY_MOE_FAMILIES["step3p7"])
    apply_family_patches(config, None)
    apply_ep_layers(model, make_parallelism_config(world_size=1, gpus_per_node=1).ep_config())
    _, layer = named_ep_layers(model)[0]
    layer.gate = _router(config, torch.bfloat16)
    hidden = _hidden(config).flatten(0, 1)
    expected = UPSTREAM_ROUTER_FORWARD(_router(config, torch.float32), hidden)[0]
    assert torch.equal(layer._router_logits(hidden), expected)


def test_the_gradient_reaches_a_bf16_weight_in_its_own_dtype(config):
    apply_family_patches(config, None)
    router = _router(config, torch.bfloat16)
    router(_hidden(config))[1].square().sum().backward()
    assert router.weight.grad.dtype == torch.bfloat16 and router.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("level", ["composite", "text"])
def test_a_load_of_either_config_level_installs_the_patch_once(config, level):
    built = config if level == "composite" else config.text_config
    for _ in range(2):
        apply_family_patches(built, None)
        assert Step3p7TopKRouter.forward is _router_forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
