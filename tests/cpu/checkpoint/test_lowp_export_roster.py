#!/usr/bin/env python
"""``quantize_to_lowp`` writes exactly the weights the QAT forward computed with, on every family of the tiny roster
and under each lowp scope. A tiny model is converted as training converts it (EP layers on the grouped GEMM where a
family spec gives one, ``apply_lowp_compute``), and every weight its forward quantizes is replaced by that
quantization: the export of the unconverted model's save, the checkpoint a run hands the export, must quantize exactly
the tensors that replacement changed, and decode, through readers written from the format definitions, to the save of
the result. A scope the conversion refuses must be refused by the export too, and a family whose experts no export
reproduces is refused, never written in bf16 under a claim of parity."""

import json
import os
from unittest.mock import patch

import pytest
import torch

import halo.distributed.expert_parallel.config as ep_config_module
from halo.checkpoint.parallel.ep import save_ep_gathered_checkpoint
from halo.checkpoint.parallel.save import save_tp_checkpoint
from halo.checkpoint.tools.lowp_export import quantize_checkpoint
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.lowp.linear import DENSE_CONTRACTION_AXIS, LowPrecisionLinear
from halo.kernels.lowp.quantization import fake_quant
from halo.kernels.lowp.spec import LOWP_RECIPES, LowpSpec
from halo.model_loading.parallel.lowp_compute import apply_lowp_compute
from tests.common.block_scaled_decoding import decode_block_scaled_export
from tests.common.checkpoint_io import safetensors_state_dict, save_context
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import (
    TINY_DENSE_FAMILIES,
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    TINY_SLIDING_DENSE_FAMILIES,
    TINY_UNWRAPPED_COMPOSITE_FAMILIES,
    TINY_UNWRAPPED_MOE_FAMILY,
    TinyFamily,
    save_tiny_hub_checkpoint,
)

# nvfp4's 16-wide blocks divide every tiny family's contraction widths.
_PRECISION = "fp4"
_FORMAT = LOWP_RECIPES[_PRECISION].quant_format
_MOE_FAMILIES = {**TINY_MOE_FAMILIES, **TINY_MOE_VLM_FAMILIES}
# MoEs no family spec claims: no EP layer wraps their experts, so only their dense scope trains low precision.
_UNWRAPPED_MOE_FAMILIES = {
    "mixtral": TINY_UNWRAPPED_MOE_FAMILY,
    "minimax_m3_vl": TINY_UNWRAPPED_COMPOSITE_FAMILIES["minimax_m3_vl"],
}
FAMILIES: dict[str, TinyFamily] = {
    **_MOE_FAMILIES,
    **_UNWRAPPED_MOE_FAMILIES,
    **TINY_DENSE_FAMILIES,
    **TINY_SLIDING_DENSE_FAMILIES,
}
_SCOPES = {
    "dense+moe": {},
    "dense-only": {"apply_moe_experts": False},
    "moe-only": {"apply_dense_mlp": False},
    "keep-ends": {"keep_first_blocks": 1, "keep_last_blocks": 1},
}
# The families whose hub expert spelling no export reproduces, with the refusal it gives while the experts are in scope:
# a bank under an undeclared fused name, or experts no family spec spelling matches.
_NO_EXPERT_EXPORT = {
    "inkling_text": "its name is not a fused expert key",
    "inkling_mm_model": "no expert weight is in the low-precision scope",
    "inkling2_text": "no expert weight is in the low-precision scope",
    "inkling2_loop_text": "no expert weight is in the low-precision scope",
    "inkling2": "no expert weight is in the low-precision scope",
    "inkling2_loop": "no expert weight is in the low-precision scope",
    "step3p7": "its name is not a fused expert key",
    **dict.fromkeys(_UNWRAPPED_MOE_FAMILIES, "under no Halo MoE family spec"),
}


def _built(name: str, family: TinyFamily, hub_dir: str) -> torch.nn.Module:
    """``family``'s model as a run holds it before the lowp conversion: EP layers on the grouped GEMM for a MoE."""
    model = family.load_class.from_pretrained(
        hub_dir, dtype=torch.bfloat16, trust_remote_code=family.trust_remote_code
    )
    if name in _MOE_FAMILIES:
        with patch.object(ep_config_module, "supports_grouped_mm", return_value=True):
            apply_ep_layers(model, single_process_ep_config(use_grouped_gemm=True))
    return model


def _save(model: torch.nn.Module, out_dir: str) -> None:
    """The save a run writes: the EP-gathered one where EP layers exist."""
    has_ep_layers = any(isinstance(module, EPMoELayerBase) for module in model.modules())
    (save_ep_gathered_checkpoint if has_ep_layers else save_tp_checkpoint)(save_context(model), out_dir)


def _quantize_as_the_forward_does(model: torch.nn.Module) -> None:
    """Replace every weight the converted forward quantizes by its quantization, from the bf16 copy it computes on."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, LowPrecisionLinear):
                module.weight.copy_(fake_quant(module.weight, _FORMAT, axis=DENSE_CONTRACTION_AXIS))
            if not isinstance(module, EPMoELayerBase) or module._lowp is None or not module._use_grouped_mm:
                continue
            adapters = {adapter for adapter, _ in module.expert_lora_named_params()}
            for param_name, param in module.expert_named_params():
                if param.ndim == 3 and param_name not in adapters:
                    # expert_gemm hands grouped_mm [E, K, N] banks: the contraction is axis 1.
                    param.copy_(fake_quant(param, _FORMAT, axis=1))


def _trained_save(name: str, family: TinyFamily, hub_dir: str, out_dir: str, scope: dict) -> bool:
    """Write to ``out_dir`` the save of ``family``'s converted model with every weight its forward quantizes replaced
    by that quantization; False when the conversion refuses ``scope``."""
    model = _built(name, family, hub_dir)
    try:
        apply_lowp_compute(model, LowpSpec(precision=_PRECISION, **scope), expert_weight_cacheable=True)
    except RuntimeError as refusal:
        assert "converted zero modules" in str(refusal), refusal
        return False
    _quantize_as_the_forward_does(model)
    _save(model, out_dir)
    return True


@pytest.mark.parametrize(
    ("name", "scope_name"),
    [pytest.param(name, scope_name, id=f"{name}-{scope_name}") for name in FAMILIES for scope_name in _SCOPES],
)
def test_the_export_decodes_to_the_weights_the_qat_forward_used(name, scope_name, tmp_path):
    family, scope = FAMILIES[name], _SCOPES[scope_name]
    hub_dir, source_dir = str(tmp_path / "hub"), str(tmp_path / "source")
    trained_dir, export_dir = str(tmp_path / "trained"), str(tmp_path / "export")
    save_tiny_hub_checkpoint(family, hub_dir)
    _save(_built(name, family, hub_dir), source_dir)

    def export():
        quantize_checkpoint(source_dir, export_dir, _FORMAT, trust_remote_code=family.trust_remote_code, **scope)

    trains = _trained_save(name, family, hub_dir, trained_dir, scope)
    # A scope training refuses selects nothing to block-scale; a family with no expert export may say so first.
    refusals = [_NO_EXPERT_EXPORT.get(name) if scope.get("apply_moe_experts", True) else None]
    refusals += [] if trains else ["block-scaled under this scope"]
    if any(refusals):
        with pytest.raises(ValueError, match="|".join(cause for cause in refusals if cause)):
            export()
        return
    export()
    exported, trained = decode_block_scaled_export(export_dir), safetensors_state_dict(trained_dir)
    source = safetensors_state_dict(source_dir)
    with open(os.path.join(export_dir, "quantization_config.json")) as f:
        export_quantized = set(json.load(f)["quantized_weights"])
    forward_quantized = {key for key in trained if not torch.equal(trained[key], source[key])}
    assert export_quantized == forward_quantized, (
        f"only the export quantizes {sorted(export_quantized - forward_quantized)[:4]}, only the forward "
        f"{sorted(forward_quantized - export_quantized)[:4]}"
    )
    assert set(exported) == set(trained), (
        f"only exported {sorted(set(exported) - set(trained))[:4]}, only trained {sorted(set(trained) - set(exported))[:4]}"
    )
    differing = sorted(key for key in trained if not torch.equal(exported[key].float(), trained[key].float()))
    assert differing == [], f"the export serves other weights than training used for {differing[:6]}"


def test_deepseek_v4_shared_experts_export_as_they_trained(tmp_path):
    """Its gathered save spells the shared experts ``ffn.shared_experts.w1/w2/w3``, which load into ``gate_proj`` /
    ``down_proj`` / ``up_proj`` modules the conversion retypes: the export quantizes them, exactly as the forward did."""
    family = FAMILIES["deepseek_v4"]
    hub_dir, source_dir, trained_dir = str(tmp_path / "hub"), str(tmp_path / "source"), str(tmp_path / "trained")
    save_tiny_hub_checkpoint(family, hub_dir)
    _save(_built("deepseek_v4", family, hub_dir), source_dir)
    assert _trained_save("deepseek_v4", family, hub_dir, trained_dir, {})
    quantize_checkpoint(source_dir, str(tmp_path / "export"), _FORMAT)

    exported, trained = decode_block_scaled_export(str(tmp_path / "export")), safetensors_state_dict(trained_dir)
    shared = sorted(key for key in trained if ".shared_experts.w" in key)
    assert shared and all(key.endswith((".w1.weight", ".w2.weight", ".w3.weight")) for key in shared), shared
    differing = [key for key in shared if not torch.equal(exported[key].float(), trained[key].float())]
    assert differing == [], f"shared-expert weights exported other than they trained: {differing[:4]}"
    source = safetensors_state_dict(source_dir)
    assert all(not torch.equal(source[key], trained[key]) for key in shared), "premise: training quantized them"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
