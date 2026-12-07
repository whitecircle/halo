#!/usr/bin/env python
"""The streaming merge over a static-FP8 Mistral Small 4 release (``tests/common/static_fp8.py``), the base the
cookbook's LoRA recipe trains over. It decodes the base as the bf16 converter (``convert_mistral4_bf16.py``) does before
the fold, so an adapter merged over the release writes what the same adapter merged over the converter's bf16 copy
writes, bit for bit: the same keys and tensors, no scale or activation-scale sidecar, the same ``config.json`` with no
``quantization_config``, and a stock load of it builds no quantizer. A release whose scale is missing is refused before
any write. Only a static-FP8 base of a family the lazy loaders decode takes the decode: another family's release is read
as stored, and so is a bf16 base of the family."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import Mistral3ForConditionalGeneration

from halo.checkpoint.tools import adapter_stream_merge
from halo.checkpoint.tools.adapter_stream_merge import merge_adapter_streaming
from halo.checkpoint.tools.fp8_dequant import run_dequant_conversion, static_fp8_rules
from halo.kernels.lowp.static_fp8 import is_static_fp8_sidecar
from tests.common.checkpoint_io import safetensors_state_dict
from tests.common.static_fp8 import write_static_fp8
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES

# Attention projections the release stores in fp8, the ones the cookbook's LoRA recipe adapts.
TARGETS = ["q_a_proj", "kv_b_proj", "o_proj"]


@pytest.fixture(scope="module")
def bases(tmp_path_factory) -> tuple[Path, Path]:
    """(the release, the converter's bf16 copy of it)."""
    root = tmp_path_factory.mktemp("static_fp8_merge")
    release, converted = root / "release", root / "converted"
    torch.manual_seed(0)
    TINY_MOE_VLM_FAMILIES["mistral3"].build({}).to(torch.bfloat16).save_pretrained(release)
    assert write_static_fp8(release)
    run_dequant_conversion(str(release), str(converted), tool="convert_mistral4_bf16", rules=static_fp8_rules)
    return release, converted


@pytest.fixture(scope="module")
def adapter(bases, tmp_path_factory) -> Path:
    """A LoRA adapter on the fp8 attention projections, off zero, trained over the converted copy's weights."""
    _, converted = bases
    torch.manual_seed(1)
    model = Mistral3ForConditionalGeneration.from_pretrained(converted, dtype=torch.bfloat16)
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=TARGETS)).to(torch.bfloat16)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_" in name:
                param.normal_(std=0.05)
    out = tmp_path_factory.mktemp("adapter") / "adapter"
    peft_model.save_pretrained(out)
    return out


def _adapter_over(adapter: Path, base: Path, directory: Path) -> Path:
    """``adapter`` with ``base`` as its ``base_model_name_or_path``, as a run over that base saves it."""
    shutil.copytree(adapter, directory)
    config_file = directory / "adapter_config.json"
    config = json.loads(config_file.read_text())
    config["base_model_name_or_path"] = str(base)
    config_file.write_text(json.dumps(config))
    return directory


@pytest.fixture(scope="module")
def merged(bases, adapter, tmp_path_factory) -> tuple[Path, Path]:
    """(the merge over the release, the merge over the converted copy)."""
    release, converted = bases
    root = tmp_path_factory.mktemp("merged")
    outputs = []
    for name, base in (("release", release), ("converted", converted)):
        merge_adapter_streaming(str(_adapter_over(adapter, base, root / f"adapter_{name}")), str(root / name))
        outputs.append(root / name)
    return outputs[0], outputs[1]


def test_the_merge_over_the_release_equals_the_merge_over_its_bf16_copy(bases, merged):
    over_release, over_converted = (safetensors_state_dict(path) for path in merged)
    assert set(over_release) == set(over_converted)
    differing = [key for key in over_release if not torch.equal(over_release[key], over_converted[key])]
    assert not differing, differing[:4]
    assert {tensor.dtype for tensor in over_release.values() if tensor.is_floating_point()} == {torch.bfloat16}
    # The adapter moved the projections it targets, so the equality covers folded tensors, not only passed-through ones.
    base = safetensors_state_dict(bases[1])
    moved = [key for key in over_release if not torch.equal(over_release[key], base[key])]
    assert moved and all(any(target in key for target in TARGETS) for key in moved)
    assert any("experts" in key for key in over_release), "the decoded expert banks are written"


def test_the_merge_writes_no_sidecar_and_no_quantization_config(merged):
    over_release, over_converted = merged
    assert not [key for key in safetensors_state_dict(over_release) if is_static_fp8_sidecar(key)]
    config = json.loads((over_release / "config.json").read_text())
    assert "quantization_config" not in config
    assert config == json.loads((over_converted / "config.json").read_text())


def test_a_stock_load_of_the_merge_builds_no_quantizer(merged):
    model = Mistral3ForConditionalGeneration.from_pretrained(merged[0], dtype=torch.bfloat16)
    assert getattr(model, "hf_quantizer", None) is None


def test_a_release_with_a_missing_scale_is_refused_before_any_write(bases, adapter, tmp_path):
    release, _ = bases
    broken = tmp_path / "broken"
    shutil.copytree(release, broken)
    for weights_file in sorted(broken.glob("*.safetensors")):
        state = load_file(weights_file)
        for key in [k for k in sorted(state) if k.endswith("self_attn.o_proj.weight_scale_inv")][:1]:
            del state[key]
        save_file(state, weights_file, metadata={"format": "pt"})
    index = broken / "model.safetensors.index.json"
    if index.exists():
        index.unlink()
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match="has no co-located"):
        merge_adapter_streaming(str(_adapter_over(adapter, broken, tmp_path / "adapter")), str(output))
    assert not output.exists()


def test_a_static_fp8_base_of_a_family_the_lazy_loaders_do_not_decode_is_not_decoded(
    bases, adapter, tmp_path, monkeypatch
):
    """Without ``lazy_decodes_static_fp8`` on the family's spec the merge reads the base as stored, so the adapter's
    fp8 projections are packed tensors it refuses to fold into."""
    release, _ = bases
    spec = adapter_stream_merge.find_moe_family_spec("mistral3")
    monkeypatch.setattr(
        adapter_stream_merge,
        "find_moe_family_spec",
        lambda model_type: replace(spec, lazy_decodes_static_fp8=False) if model_type == "mistral3" else None,
    )
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match="stores packed"):
        merge_adapter_streaming(str(_adapter_over(adapter, release, tmp_path / "adapter")), str(output))
    assert not output.exists()


def test_a_bf16_base_of_the_family_streams_as_stored(bases, adapter, tmp_path):
    """A base of the family with no ``quantization_config`` takes no decode, so an F32 tensor it stores stays F32."""
    _, converted = bases
    base = tmp_path / "base"
    shutil.copytree(converted, base)
    norm = None
    for weights_file in sorted(base.glob("*.safetensors")):
        state = load_file(weights_file)
        norm = norm or next((key for key in sorted(state) if key.endswith("post_attention_layernorm.weight")), None)
        if norm in state:
            state[norm] = state[norm].float()
            save_file(state, weights_file, metadata={"format": "pt"})
    assert norm is not None
    output = tmp_path / "merged"
    merge_adapter_streaming(str(_adapter_over(adapter, base, tmp_path / "adapter")), str(output))
    assert safetensors_state_dict(output)[norm].dtype == torch.float32


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
