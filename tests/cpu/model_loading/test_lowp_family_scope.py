"""What low precision quantizes on every tiny family: the dense conversion takes the MLP and shared-expert projections
and nothing else, whether EP layers wrap the experts or not; a dense-only scope with nothing in it is refused; and a
run whose experts no EP layer wraps is refused before the load instead of training them in bf16."""

import json
import logging
import os
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from transformers import AutoConfig

import halo.distributed.expert_parallel.config as ep_config_module
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.expert_parallel.parallelize import apply_ep_layers, ep_claimed_blocks
from halo.kernels.lowp.linear import LowPrecisionLinear
from halo.kernels.lowp.spec import MLP_PROJECTIONS, LowpSpec
from halo.model_loading.parallel import lowp_compute
from halo.model_loading.parallel.load_rules import reject_ep_without_family, reject_unsupported_load
from halo.model_loading.parallel.lowp_compute import apply_lowp_compute
from halo.models.introspection.module_tree import find_module_path
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.family_specs import (
    INKLING2,
    experts_container_attrs,
    find_moe_family_spec_for_config,
    wraps_experts,
)
from tests.common.inkling2 import quantize_release_bank
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.tiny_models import (
    TINY_BAILING_LING3_MLA_FAMILY,
    TINY_BAILING_RING_FAMILY,
    TINY_DENSE_FAMILIES,
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    TINY_UNWRAPPED_MOE_FAMILY,
    tiny_family_model,
)

MOE_FAMILIES = {**TINY_MOE_FAMILIES, **TINY_MOE_VLM_FAMILIES}
ALL_FAMILIES = {**MOE_FAMILIES, **TINY_DENSE_FAMILIES}
# nvfp4's 16-wide block divides every tiny projection's contraction.
FP4 = LowpSpec(precision="fp4")
DENSE_ONLY = LowpSpec(precision="fp4", apply_moe_experts=False)
# Inkling-Small's shared experts are a batched FFN over raw 3-D weights, which the dense conversion cannot reach.
RAW_WEIGHT_SHARED_EXPERTS = frozenset({"inkling_text", "inkling_mm_model"})
LOWP_LOGGER = lowp_compute.__name__
ZERO_MODULES = "converted zero modules"
UNMATCHED_MLP_WARNING = "Extend MLP_PROJECTIONS"
# Remote-code configs whose class declares no model_type: transformers' own save_pretrained writes none.
UNTYPED_SAVE_FAMILIES = {
    "bailing_moe": TINY_MOE_FAMILIES["bailing_moe"],
    "bailing_ring": TINY_BAILING_RING_FAMILY,
    "bailing_ling3": TINY_BAILING_LING3_MLA_FAMILY,
}


def _built(family: str, *, ep_layers: bool) -> nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(ALL_FAMILIES[family]).to(torch.bfloat16)
    if ep_layers:
        with patch.object(ep_config_module, "supports_grouped_mm", return_value=True):
            apply_ep_layers(model, single_process_ep_config(use_grouped_gemm=True))
    return model


def _text_backbone(model: nn.Module) -> str:
    decoder = model.get_decoder()
    return "" if decoder is model else f"{find_module_path(model, decoder)}."


def _in_expert_bank(path: str) -> bool:
    segments = path.split(".")
    return any(
        segment in experts_container_attrs() and following.isdigit()
        for segment, following in zip(segments, segments[1:], strict=False)
    )


def _mlp_projections(model: nn.Module) -> set[str]:
    """Every ``gate_proj``/``up_proj``/``down_proj`` linear of the text backbone whose owner is a feed-forward block,
    which transformers names ``*MLP``, outside a per-expert bank: the dense MLPs and the shared experts."""
    prefix = _text_backbone(model)
    modules = dict(model.named_modules())
    return {
        name
        for name, module in modules.items()
        if isinstance(module, nn.Linear)
        and name.startswith(prefix)
        and name.rpartition(".")[2] in MLP_PROJECTIONS
        and type(modules[name.rpartition(".")[0]]).__name__.endswith("MLP")
        and not _in_expert_bank(name)
    }


def _converted(model: nn.Module) -> set[str]:
    return {name for name, module in model.named_modules() if isinstance(module, LowPrecisionLinear)}


def _stock_moe_linears(model: nn.Module) -> set[str]:
    """The ``nn.Linear`` children of every MoE block no EP layer wraps, quoted as the unmatched-MLP warning lists them:
    a router and expert projections, never a dense MLP named another way."""
    return {
        f"'{child_name}'"
        for module in model.modules()
        if any(isinstance(getattr(module, attr, None), nn.Module) for attr in experts_container_attrs())
        for child_name, child in module.named_children()
        if isinstance(child, nn.Linear)
    }


def _raw_weight_warnings(caplog) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == LOWP_LOGGER
        and record.levelno == logging.WARNING
        and "is not an nn.Linear" in record.getMessage()
    ]


@pytest.mark.parametrize("family", sorted(ALL_FAMILIES))
def test_the_dense_conversion_takes_mlp_and_shared_expert_projections_only(family, caplog):
    """With EP layers on every MoE family, at the default scope: an attention gate, a router projection or a message
    gate named like an MLP projection stays bf16, as the docs and the export assume."""
    model = _built(family, ep_layers=family in MOE_FAMILIES)
    expected = _mlp_projections(model)
    assert expected or family in MOE_FAMILIES, f"{family}: a dense family must hold MLP projections"

    with caplog.at_level(logging.WARNING, logger=LOWP_LOGGER):
        summary = apply_lowp_compute(model, FP4, expert_weight_cacheable=True)

    assert _converted(model) == expected, (
        f"{family}: converted outside the MLPs {sorted(_converted(model) - expected)[:4]}, "
        f"missed {sorted(expected - _converted(model))[:4]}"
    )
    assert summary["dense_linears"] == len(expected)
    assert bool(_raw_weight_warnings(caplog)) == (family in RAW_WEIGHT_SHARED_EXPERTS), _raw_weight_warnings(caplog)


@pytest.mark.parametrize("family", sorted(MOE_FAMILIES))
def test_without_ep_layers_the_dense_scope_leaves_every_expert_out(family, caplog):
    """A per-expert ``nn.Linear`` bank (Bailing's) is no dense MLP, whatever ``lowp_apply_moe_experts`` says. A family
    with nothing outside its experts refuses the scope instead of training in bf16, naming the scope as the cause and
    both ways out at once. The unmatched-MLP warning never names a stock MoE block's router or expert linears; LFM-2's
    dense ``w1``/``w2``/``w3`` are what it is for."""
    model = _built(family, ep_layers=False)
    assert not any(isinstance(module, EPMoELayerBase) for module in model.modules())
    expected = _mlp_projections(model)
    with caplog.at_level(logging.WARNING, logger=LOWP_LOGGER):
        if not expected:
            with pytest.raises(
                RuntimeError,
                match=rf"{ZERO_MODULES} — lowp_apply_moe_experts is false .* set lowp_precision: bf16, or "
                rf"lowp_apply_moe_experts: true with use_grouped_gemm: true under torchrun",
            ):
                apply_lowp_compute(model, DENSE_ONLY, expert_weight_cacheable=True)
        else:
            apply_lowp_compute(model, DENSE_ONLY, expert_weight_cacheable=True)
            assert _converted(model) == expected
            assert not any(_in_expert_bank(name) for name in _converted(model))
    unmatched = "\n".join(
        record.getMessage() for record in caplog.records if UNMATCHED_MLP_WARNING in record.getMessage()
    )
    assert not [name for name in _stock_moe_linears(model) if name in unmatched], unmatched


@pytest.mark.parametrize("lowp", [DENSE_ONLY, FP4], ids=["dense_only", "default"])
def test_a_moe_with_no_family_spec_is_told_only_bf16_is_left(lowp):
    """No EP layer exists for Mixtral's experts, so grouped GEMM or the expert scope is no way out."""
    model = tiny_family_model(TINY_UNWRAPPED_MOE_FAMILY).to(torch.bfloat16)
    assert find_moe_family_spec_for_config(model.config) is None, "premise: no family spec claims it"
    with pytest.raises(
        RuntimeError, match=rf"{ZERO_MODULES}.*no Halo family spec gives this MoE: set lowp_precision: bf16"
    ) as raised:
        apply_lowp_compute(model, lowp, expert_weight_cacheable=True)
    assert "use_grouped_gemm" not in str(raised.value)


def _frozen_bank_inkling2() -> nn.Module:
    """Tiny Inkling 2 with every expert container holding the release's packed MXFP8 slots, as the frozen loader fills
    them, under EP layers that adopt them as frozen banks."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"]).to(torch.bfloat16)
    for _path, block in ep_claimed_blocks(model):
        for slot in INKLING2.frozen_expert_slots:
            _bank, stored = quantize_release_bank(getattr(block.experts, slot.weight).data, "mxfp8")
            del block.experts._parameters[slot.weight]
            block.experts.register_buffer(slot.weight, stored[""])
            block.experts.register_buffer(slot.scale, stored["_scale"])
    with patch.object(ep_config_module, "supports_grouped_mm", return_value=True):
        apply_ep_layers(model, single_process_ep_config(use_grouped_gemm=True))
    return model


def test_a_dense_only_scope_on_frozen_inkling2_banks_is_refused():
    """``frozen_quantized_experts`` admits only ``lowp_apply_moe_experts: false``, and Inkling 2 has no MLP outside its
    experts: the scope holds nothing, so the load refuses it rather than fake-quantizing the attention output gates."""
    model = _frozen_bank_inkling2()
    layers = [module for module in model.modules() if isinstance(module, EPMoELayerBase)]
    assert layers and all(layer.has_frozen_banks for layer in layers), "premise: every expert bank is frozen"

    with pytest.raises(
        RuntimeError, match=rf"{ZERO_MODULES} — lowp_apply_moe_experts is false .* lowp_precision: bf16"
    ):
        apply_lowp_compute(model, DENSE_ONLY, expert_weight_cacheable=True)
    assert not _converted(model)


def _reject_load(model_config, *, use_grouped_gemm: bool, lowp: LowpSpec) -> None:
    pc = make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=use_grouped_gemm, lowp=lowp)
    reject_unsupported_load(
        pc,
        model_config,
        torch.bfloat16,
        quantization_config=None,
        init_from_scratch=False,
        wraps_experts=wraps_experts(model_config, ep_layers_requested=pc.needs_ep_layers),
    )


@pytest.mark.parametrize("family", sorted(MOE_FAMILIES))
def test_lowp_on_experts_no_ep_layer_wraps_is_refused_before_the_load(family):
    config = tiny_family_model(MOE_FAMILIES[family]).config
    assert has_routed_experts(config), f"premise: {family} routes experts"

    with pytest.raises(ValueError, match=r"use_grouped_gemm: true .* or lowp_apply_moe_experts: false"):
        _reject_load(config, use_grouped_gemm=False, lowp=FP4)
    _reject_load(config, use_grouped_gemm=False, lowp=DENSE_ONLY)
    _reject_load(config, use_grouped_gemm=True, lowp=FP4)


def test_a_moe_with_no_family_spec_is_refused_lowp_on_its_experts_under_any_layout():
    """No EP layer exists for it (Mixtral), so turning grouped GEMM on is no remedy."""
    config = tiny_family_model(TINY_UNWRAPPED_MOE_FAMILY).config
    for use_grouped_gemm in (False, True):
        with pytest.raises(
            ValueError, match="no Halo family spec gives 'mixtral' one.* Set lowp_precision: bf16"
        ) as raised:
            _reject_load(config, use_grouped_gemm=use_grouped_gemm, lowp=FP4)
        assert "use_grouped_gemm: true" not in str(raised.value)
    _reject_load(config, use_grouped_gemm=False, lowp=DENSE_ONLY)


@pytest.mark.parametrize("family", sorted(UNTYPED_SAVE_FAMILIES))
def test_a_config_json_naming_no_model_type_is_told_how_to_restore_it(family, tmp_path):
    """transformers' save_pretrained of these remote-code models writes no model_type, so no family spec claims the
    save. The refusal says so, never quoting an empty type, and its remedy restores the family."""
    torch.manual_seed(0)
    model = tiny_family_model(UNTYPED_SAVE_FAMILIES[family])
    path = str(tmp_path / family)
    model.save_pretrained(path)
    saved = AutoConfig.from_pretrained(path, trust_remote_code=True)
    assert not saved.model_type, "premise: the save names no model_type"
    with pytest.raises(ValueError, match="config.json names no model_type.*write that release's model_type") as raised:
        _reject_load(saved, use_grouped_gemm=True, lowp=FP4)
    assert "''" not in str(raised.value)
    ep2 = make_parallelism_config(world_size=2, gpus_per_node=2, ep_size=2)
    with pytest.raises(ValueError, match="config.json names no model_type.*write that release's model_type") as raised:
        reject_ep_without_family(ep2, saved, wraps_experts=wraps_experts(saved, ep_layers_requested=True))
    assert "''" not in str(raised.value)

    with open(os.path.join(path, "config.json")) as handle:
        payload = json.load(handle)
    with open(os.path.join(path, "config.json"), "w") as handle:
        json.dump({**payload, "model_type": model.config.model_type}, handle)
    restored = AutoConfig.from_pretrained(path, trust_remote_code=True)
    _reject_load(restored, use_grouped_gemm=True, lowp=FP4)
    reject_ep_without_family(ep2, restored, wraps_experts=wraps_experts(restored, ep_layers_requested=True))


@pytest.mark.parametrize("family", sorted(TINY_DENSE_FAMILIES))
def test_a_dense_model_takes_lowp_without_ep_layers(family):
    _reject_load(tiny_family_model(TINY_DENSE_FAMILIES[family]).config, use_grouped_gemm=False, lowp=FP4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
