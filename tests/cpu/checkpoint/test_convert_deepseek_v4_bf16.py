#!/usr/bin/env python
"""``convert_deepseek_v4_bf16.py`` dequantizes block-fp8 exactly, keeps the router's fp32 selection bias and exports the
layout training reads, past 5.20's ``update_tp_plan`` rewrite and the quantizer-rewritten revert."""

from __future__ import annotations

import json
import math
import os
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import DeepseekV4Config, DeepseekV4ForCausalLM

from halo.model_loading.quantization_routes import reject_uneven_fp8_blocks
from scripts.before_training.convert_deepseek_v4_bf16 import main
from tests.common.models import TINY_DSV4_CONFIG
from tests.common.tiny_models import fill_release_scale_bias, randomize_tid2eid, word_level_tokenizer

_BLOCK = (128, 128)
_FP8_MAX = 448.0
_BIAS_SUFFIX = ".ffn.gate.bias"
_HUB_QUANT_CONFIG = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "weight_block_size": [128, 128],
}


def _quantized_key(key: str) -> bool:
    """Projections and experts, never the router, norms or embeddings."""
    return key.endswith(".weight") and "layers." in key and "norm" not in key and ".gate." not in key


def _block_quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``scale_inv[i, j]`` multiplies block ``[i, j]`` on dequant (the DeepSeek-V3/V4 convention)."""
    rows, cols = weight.shape
    grid_rows, grid_cols = math.ceil(rows / _BLOCK[0]), math.ceil(cols / _BLOCK[1])
    padded = torch.zeros(grid_rows * _BLOCK[0], grid_cols * _BLOCK[1])
    padded[:rows, :cols] = weight.float()
    amax = padded.view(grid_rows, _BLOCK[0], grid_cols, _BLOCK[1]).abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale = amax / _FP8_MAX
    expanded = scale.repeat_interleave(_BLOCK[0], 0)[:rows].repeat_interleave(_BLOCK[1], 1)[:, :cols]
    return (weight.float() / expanded).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn), scale.contiguous()


def _reference_dequant(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Independent per-block loop, the oracle."""
    rows, cols = weight.shape
    out = torch.empty(rows, cols, dtype=torch.float32)
    for i in range(scale.shape[0]):
        for j in range(scale.shape[1]):
            row_slice = slice(i * _BLOCK[0], min((i + 1) * _BLOCK[0], rows))
            col_slice = slice(j * _BLOCK[1], min((j + 1) * _BLOCK[1], cols))
            out[row_slice, col_slice] = weight[row_slice, col_slice].float() * scale[i, j]
    return out.to(torch.bfloat16)


def _write_fp8_checkpoint(path) -> tuple[str, dict[str, torch.Tensor], dict]:
    """Returns the source dir, the dequant oracle by hub name, and the pristine config dict."""
    torch.manual_seed(0)
    model = DeepseekV4ForCausalLM(DeepseekV4Config(**TINY_DSV4_CONFIG)).to(torch.bfloat16)
    randomize_tid2eid(model)
    # The release's router bias is fp32, apart from its bf16 weights.
    fill_release_scale_bias(model)
    model.save_pretrained(path)
    word_level_tokenizer(("hello",)).save_pretrained(path)
    with open(os.path.join(path, "config.json")) as f:
        pristine = json.load(f)

    hub = load_file(os.path.join(path, "model.safetensors"))
    tensors, oracle = {}, {}
    for key, value in hub.items():
        if _quantized_key(key) and value.dim() == 2:
            quantized, scale = _block_quantize(value)
            tensors[key], tensors[key + "_scale_inv"] = quantized, scale
            oracle[key] = _reference_dequant(quantized, scale)
        else:
            tensors[key] = value
    assert len(oracle) > 8, "fixture quantized too little to be a test of the dequant path"
    save_file(tensors, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump({**pristine, "quantization_config": _HUB_QUANT_CONFIG}, f, indent=2)
    return str(path), oracle, pristine


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    root = tmp_path_factory.mktemp("dsv4_convert")
    source, oracle, pristine = _write_fp8_checkpoint(root / "src")
    output = str(root / "out")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(sys, "argv", ["convert_deepseek_v4_bf16.py", "--model_id", source, "--output_dir", output])
    try:
        main()
    finally:
        monkeypatch.undo()
    return output, oracle, pristine


def test_quantized_weights_match_the_blockwise_oracle(converted):
    """Must reproduce the reference product bit for bit."""
    output, oracle, _ = converted
    tensors = load_file(os.path.join(output, "model.safetensors"))
    missing = sorted(set(oracle) - set(tensors))
    assert not missing, f"quantized weights absent from the export: {missing[:5]}"
    for key, want in oracle.items():
        assert tensors[key].dtype == torch.bfloat16, key
        assert torch.equal(tensors[key], want), f"{key} diverges from the block-wise oracle"


def test_the_export_is_bf16_but_the_selection_bias_with_no_scale_sidecars(converted):
    output, _, _ = converted
    tensors = load_file(os.path.join(output, "model.safetensors"))
    assert not any(key.endswith("_scale_inv") for key in tensors), sorted(tensors)[:5]
    floats = {key: tensor.dtype for key, tensor in tensors.items() if tensor.is_floating_point()}
    assert {dtype for key, dtype in floats.items() if not key.endswith(_BIAS_SUFFIX)} == {torch.bfloat16}


def test_the_selection_bias_survives_bit_for_bit(converted):
    """Rounded to bf16 it merges experts the release tells apart, and the router selects others."""
    output, _, _ = converted
    source = load_file(os.path.join(os.path.dirname(output), "src", "model.safetensors"))
    tensors = load_file(os.path.join(output, "model.safetensors"))
    biases = {key: tensor for key, tensor in source.items() if key.endswith(_BIAS_SUFFIX)}
    assert biases, "premise: the source stores the routers' bias"
    for key, want in biases.items():
        assert tensors[key].dtype == want.dtype == torch.float32, key
        assert torch.equal(tensors[key], want), key


def test_config_loses_the_quantization_scheme_and_nothing_else_leaks(converted):
    """The workaround blanks instance-level parallel plans for the load; the exported config is pristine."""
    output, _, pristine = converted
    with open(os.path.join(output, "config.json")) as f:
        exported = json.load(f)
    assert "quantization_config" not in exported
    assert not {key for key in exported if key.endswith("_plan")}, sorted(exported)
    assert exported["model_type"] == "deepseek_v4"
    assert set(pristine) - {"quantization_config"} <= set(exported)
    assert os.path.isfile(os.path.join(output, "tokenizer.json"))


def test_an_uneven_fp8_block_grid_is_refused_before_the_load(tmp_path):
    """transformers' dequantizer splits into equal pieces, so a 192-row (2, 1) grid gets scale[0] on rows 0-95
    instead of 0-127."""
    weight, scale = _block_quantize(torch.randn(192, 128))
    assert tuple(scale.shape) == (2, 1)
    save_file(
        {"w": weight, "w_scale_inv": scale}, os.path.join(tmp_path, "model.safetensors"), metadata={"format": "pt"}
    )
    with pytest.raises(ValueError, match="neither one block nor a multiple"):
        reject_uneven_fp8_blocks(str(tmp_path), _BLOCK)


def test_the_converter_refuses_an_uneven_fp8_block_grid_before_any_write(tmp_path, monkeypatch):
    """The refusal rides on the dequantize=True load the converter runs, which reads every fp8 header first."""
    source, _, _ = _write_fp8_checkpoint(tmp_path / "src")
    weights = os.path.join(source, "model.safetensors")
    weight, scale = _block_quantize(torch.randn(192, 128))
    save_file(
        {**load_file(weights), "model.uneven.weight": weight, "model.uneven.weight_scale_inv": scale},
        weights,
        metadata={"format": "pt"},
    )
    output = str(tmp_path / "out")
    monkeypatch.setattr(sys, "argv", ["convert_deepseek_v4_bf16.py", "--model_id", source, "--output_dir", output])
    with pytest.raises(ValueError, match="dimension 192 is neither one block nor a multiple"):
        main()
    assert not os.path.exists(output)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
