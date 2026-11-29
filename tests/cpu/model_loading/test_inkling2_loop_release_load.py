#!/usr/bin/env python
"""Inkling-2-Mini's release loads through ``from_pretrained``, which dequantizes its NVFP4/MXFP8 experts to bf16 and
keeps the release's ``quantization_config``. The fp32-master reread must read those experts as transformers decodes
them, at fp32 rather than rounded, and a save of the bf16 model must not claim to be quantized."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.distributed.expert_parallel.config import EPConfig
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.parallel.fp32_masters import fp32_master_param_keys, restore_fp32_master_parameters
from halo.model_loading.parallel.lazy_plan import LAZY_QUANTIZED, lazy_load_blocker
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, write_tiny_inkling2_release

LAYERS = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"]
_RELEASE_KEY = "model.llm.layers.{layer}.mlp.experts.{proj}"
_LIVE_KEY = "model.language_model.layers.{layer}.mlp.experts.{proj}"
# release projection -> (live parameter, whether the entry interleaves it)
_PROJECTIONS = {"w13_weight": ("gate_up_proj", True), "w2_weight": ("down_proj", False)}
_SUFFIXES = ("", "_scale", "_amax", "_outer_scale_denominator")


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> str:
    root = tmp_path_factory.mktemp("inkling2_loop_release")
    write_tiny_inkling2_release(str(root / "release"), str(root / "reference"), loop=True)
    return str(root / "release")


def _load(release: str) -> Inkling2LoopForConditionalGeneration:
    return Inkling2LoopForConditionalGeneration.from_pretrained(release, dtype=torch.bfloat16)


def _ep_config(**options) -> EPConfig:
    return EPConfig(1, stage_world_size=1, nvlink_domain_size=1, experts_fsdp_managed=False, **options)


def _upstream_fp32_experts(release: str) -> dict[str, torch.Tensor]:
    """transformers' own op on the release tensors at fp32 (it decodes at fp32, then casts to the dtype of the
    parameter it is handed, here a stand-in's), followed by the entry's ``Interleave``: what an fp32 master holds."""
    fp32_target = SimpleNamespace(get_parameter=lambda _name: torch.empty(0, dtype=torch.float32))
    with safe_open(os.path.join(release, "model.safetensors"), framework="pt") as handle:
        stored = {key: handle.get_tensor(key) for key in handle.keys()}  # noqa: SIM118 - not a mapping
    expected = {}
    for layer in range(LAYERS):
        for proj, (target, interleaved) in _PROJECTIONS.items():
            key = _RELEASE_KEY.format(layer=layer, proj=proj)
            sources = [f"{proj}{suffix}" for suffix in _SUFFIXES]
            inputs = {
                source: stored[f"{key}{suffix}"]
                for source, suffix in zip(sources, _SUFFIXES, strict=True)
                if f"{key}{suffix}" in stored
            }
            (decoded,) = Inkling2LoopDequantizeExperts().convert(inputs, sources, [target], model=fp32_target).values()
            if interleaved:
                (decoded,) = Interleave(dim=1).convert({target: decoded}, [target], [target]).values()
            expected[_LIVE_KEY.format(layer=layer, proj=target)] = decoded
    return expected


def test_the_release_loads_its_experts_dequantized_and_still_claims_quantization(release):
    """The premise: an eager load records transformers' dequantize, and the config keeps ``modelopt``."""
    model = _load(release)
    assert model.config.quantization_config["quant_method"] == "modelopt"
    assert model.get_parameter(_LIVE_KEY.format(layer=0, proj="gate_up_proj")).dtype == torch.bfloat16


@pytest.mark.parametrize(
    "masters",
    [
        pytest.param({"keep_non_ep": True}, id="fp32_non_ep_params_at_ep1"),
        pytest.param({"keep_non_ep": False, "ep_config": _ep_config(fp32_router=True)}, id="fp32_router"),
        pytest.param({"keep_non_ep": True, "ep_config": _ep_config(fp32_router=True)}, id="fp32_non_ep_and_router"),
    ],
)
def test_fp32_masters_reread_minis_release(release, masters):
    """Every configured master is restored from the release (``strict``), and the experts among them hold transformers'
    fp32 decode, which ``from_pretrained`` rounded to bf16."""
    model = _load(release)
    loaded = {key: value.detach().clone() for key, value in model.state_dict().items()}
    selected = fp32_master_param_keys(model, masters.get("ep_config"), keep_non_ep=masters["keep_non_ep"])
    assert selected

    restore_fp32_master_parameters(
        model, release, masters.get("ep_config"), keep_non_ep=masters["keep_non_ep"], strict=True
    )

    state = model.state_dict()
    for key in selected:
        assert state[key].dtype == torch.float32, key
        assert torch.equal(state[key].to(torch.bfloat16), loaded[key].to(torch.bfloat16)), key
    expected = _upstream_fp32_experts(release)
    expert_masters = sorted(set(expected) & selected)
    assert bool(expert_masters) == ("ep_config" not in masters)
    for key in expert_masters:
        assert torch.equal(state[key], expected[key]), key


def test_a_bf16_save_of_the_release_no_longer_claims_quantization(release, tmp_path):
    model = _load(release)
    finalize_loaded_model(model)
    assert getattr(model.config, "quantization_config", None) is None

    model.save_pretrained(tmp_path)

    with open(tmp_path / "config.json") as handle:
        assert "quantization_config" not in json.load(handle)
    assert lazy_load_blocker(release) == LAZY_QUANTIZED
    assert lazy_load_blocker(str(tmp_path)) is None


def test_a_quantization_config_the_load_did_not_dequantize_stays(release):
    """Only the recorded Mini dequantize drops it: a model loaded without that conversion keeps its config's claim."""
    model = _load(release)
    model._weight_conversions = [
        entry
        for entry in model._weight_conversions
        if not any(isinstance(op, Inkling2LoopDequantizeExperts) for op in getattr(entry, "operations", ()))
    ]
    finalize_loaded_model(model)
    assert model.config.quantization_config["quant_method"] == "modelopt"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
