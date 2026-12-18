#!/usr/bin/env python
"""The lazy loaders' size check counts what the load leaves on the device: over every tiny MoE family stored as
releases store (fp32 pins), at EP1, at EP2 rank 1 and with fp32 masters, the planned bytes equal the bytes the planned
and fused tensors hold right after ``load_planned_weights``, a few bytes over at most (a router bias declared fp32 and
stored bf16). Under, the check could pass a load that cannot fit; far over, it could refuse one that fits. A pinned
buffer and an fp32 master are held to the loader on a module of their own."""

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import AutoConfig

import halo.model_loading.parallel.ep as ep_lazy_loader
from halo.distributed.expert_parallel.config import EPConfig
from halo.model_loading.lazy_safetensors import materialization
from halo.model_loading.parallel.expert_fuser import ExpertFuser
from halo.models.moe.config_fields import require_expert_count
from halo.models.moe.family_specs import QWEN4_EXP
from tests.common.parallelism import stubbed_rank_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, build_tiny_family_checkpoint

# The lazy planner refuses a tiny save's n-gram table concat on the Qwen3.8-Flash-Next classes, Qwen4's copy included,
# before the check runs.
_UNPLANNABLE = frozenset(QWEN4_EXP.model_types)
_ROSTER = {
    name: family for name, family in {**TINY_MOE_FAMILIES, **TINY_MOE_VLM_FAMILIES}.items() if name not in _UNPLANNABLE
}
# Router biases the modeling declares fp32 and a release stores in bf16 (LFM-2's, Zaya's): 16 to 32 bytes on a tiny model.
_OVERCOUNT_BYTES = 64
# (EP size, EP rank, fp32 masters for the non-EP parameters)
_MODES = {"ep1": (1, 0, False), "ep2-rank1": (2, 1, False), "ep1-fp32-masters": (1, 0, True)}


@pytest.fixture(scope="module", params=sorted(_ROSTER))
def checkpoint(request, tmp_path_factory):
    family = _ROSTER[request.param]
    path = tmp_path_factory.mktemp(request.param) / "checkpoint"
    build_tiny_family_checkpoint(family, str(path), seed=0, fp32_pins=True, overrides=dict(family.text_overrides))
    return family, str(path)


def _bytes_at(model, key: str) -> int:
    owner, _, attr = key.rpartition(".")
    tensor = getattr(model.get_submodule(owner), attr)
    return tensor.numel() * tensor.element_size()


@pytest.mark.parametrize("mode", sorted(_MODES))
def test_the_planned_bytes_are_what_the_load_leaves_on_the_device(checkpoint, mode, monkeypatch):
    """Held: every tensor a plan reads and every tensor the per-expert fuser builds, each read off the load itself."""
    family, path = checkpoint
    ep_size, rank, masters = _MODES[mode]
    seen: dict = {"fused": set()}
    count = materialization.planned_device_bytes

    def spy(model, plans, dtype, keep_fp32, fused=()):
        seen["planned_keys"] = {plan.model_key for plan in plans if plan.action != materialization.WeightAction.IGNORE}
        seen["planned"] = count(model, plans, dtype, keep_fp32, fused)
        return seen["planned"]

    fuse = ExpertFuser.execute

    def recorded_fuse(self, *args, **kwargs):
        fused_keys = fuse(self, *args, **kwargs)
        seen["fused"] |= fused_keys
        return fused_keys

    load = ep_lazy_loader.load_planned_weights

    def measured_load(base, plans, **kwargs):
        result = load(base, plans, **kwargs)
        seen["held"] = sum(_bytes_at(base.model, key) for key in seen["planned_keys"] | seen["fused"])
        return result

    monkeypatch.setattr(materialization, "planned_device_bytes", spy)
    monkeypatch.setattr(materialization, "device_total_bytes", lambda device: 2**62)
    monkeypatch.setattr(ExpertFuser, "execute", recorded_fuse)
    monkeypatch.setattr(ep_lazy_loader, "load_planned_weights", measured_load)
    monkeypatch.setattr(ep_lazy_loader, "apply_ep_layers", lambda model, *a, **k: model)
    config = AutoConfig.from_pretrained(path, trust_remote_code=family.trust_remote_code)
    if ep_size == 1:
        ep_config = EPConfig(ep_size=1, stage_world_size=1, nvlink_domain_size=1, experts_fsdp_managed=True)
    else:
        ep_config = stubbed_rank_ep_config(ep_size, ep_size, rank, require_expert_count(config))
    ep_lazy_loader.load_ep_model_lazy(
        path,
        ep_config,
        config,
        dtype=torch.bfloat16,
        trust_remote_code=family.trust_remote_code,
        model_class=family.load_class,
        keep_fp32_params=masters,
    )
    assert seen["held"] > 0
    assert 0 <= seen["planned"] - seen["held"] <= _OVERCOUNT_BYTES, seen["planned"] - seen["held"]


class _PinnedBias(nn.Module):
    """A router weight and a bias its class pins to fp32, both held in bf16 on the shell."""

    _keep_in_fp32_modules = ["router_bias"]

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
        self.register_buffer("router_bias", torch.zeros(8, dtype=torch.bfloat16))


@pytest.mark.parametrize("masters", [frozenset(), frozenset({"weight"})], ids=["run-dtype", "fp32-master"])
def test_a_pinned_buffer_and_a_master_count_at_the_fp32_the_loader_gives_them(tmp_path, masters):
    """No tiny family's shell holds a pinned buffer below fp32, so the rule is held here to the loader itself."""
    save_file(
        {"weight": torch.randn(4, 4), "router_bias": torch.randn(8).to(torch.bfloat16)},
        str(tmp_path / "w.safetensors"),
    )
    model = _PinnedBias()
    plans = [
        materialization.WeightPlan(materialization.WeightAction.REPLICATE, "w.safetensors", key, key)
        for key in ("weight", "router_bias")
    ]
    planned = materialization.planned_device_bytes(model, plans, torch.bfloat16, masters)
    weight_map = {key: "w.safetensors" for key in ("weight", "router_bias")}
    loader = materialization.SafetensorsWeightLoader(str(tmp_path), weight_map)
    loader.load_into_model(model, plans, dtype=torch.bfloat16, keep_fp32=masters)
    assert model.router_bias.dtype == torch.float32, "premise: the loader pins the buffer"
    assert planned == sum(tensor.numel() * tensor.element_size() for tensor in (model.weight, model.router_bias))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
