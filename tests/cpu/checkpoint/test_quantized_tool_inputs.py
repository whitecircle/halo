"""The checkpoint tools refuse a quantized input before they write: ``convert_to_bf16`` saved a ModelOpt release's codes
cast by value, and on a GPU host a fine-grained FP8 release's ``FP8Linear`` weights, as a finished conversion; a merge
averaged codes and scales apart and kept the source's ``quantization_config``."""

from __future__ import annotations

import os

import pytest
import torch

from halo.checkpoint.tools.bf16_conversion import convert_to_bf16
from halo.checkpoint.tools.lowp_export import quantize_checkpoint
from halo.checkpoint.tools.model_merge import merge_models
from tests.common.quantized_checkpoints import (
    FINEGRAINED_FP8_CONFIG,
    MODELOPT_FP8_CONFIG,
    finegrained_fp8,
    modelopt_fp8,
    requantize_checkpoint,
    write_tiny_qwen3,
)


def _pair(tmp_path) -> tuple[str, str]:
    """Two tiny Qwen3 checkpoints of one architecture, different weights."""
    first, second = str(tmp_path / "bf16_a"), str(tmp_path / "bf16_b")
    write_tiny_qwen3(first)
    write_tiny_qwen3(second, initializer_range=0.05)
    return first, second


def test_convert_to_bf16_refuses_a_modelopt_fp8_input(tmp_path):
    first, _ = _pair(tmp_path)
    source = requantize_checkpoint(first, str(tmp_path / "modelopt_fp8"), MODELOPT_FP8_CONFIG, modelopt_fp8)
    output = tmp_path / "converted"
    with pytest.raises(ValueError, match="no ModelOpt quantizer"):
        convert_to_bf16(source, str(output), "causal_lm", device_map="cpu", verify=True)
    assert not output.exists()


def test_convert_to_bf16_refuses_fine_grained_fp8_on_a_gpu_host(tmp_path, monkeypatch):
    """transformers keeps FP8Linear on an SM 8.9+ host, and the conversion wrote its float8 weights and scales."""
    first, _ = _pair(tmp_path)
    source = requantize_checkpoint(first, str(tmp_path / "fp8"), FINEGRAINED_FP8_CONFIG, finegrained_fp8)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args, **_kwargs: (9, 0))
    output = tmp_path / "converted"
    with pytest.raises(ValueError, match=r'"dequantize": true.*convert_glm5_bf16\.py'):
        convert_to_bf16(source, str(output), "causal_lm")
    assert not output.exists()


def _fp8_pair(tmp_path) -> list[str]:
    return [
        requantize_checkpoint(source, f"{source}_fp8", FINEGRAINED_FP8_CONFIG, finegrained_fp8)
        for source in _pair(tmp_path)
    ]


def _export_pair(tmp_path) -> list[str]:
    exports = []
    for source in _pair(tmp_path):
        quantize_checkpoint(source, f"{source}_mxfp8", "mxfp8")
        exports.append(f"{source}_mxfp8")
    return exports


@pytest.mark.parametrize("quantized_pair", [_fp8_pair, _export_pair], ids=["fine_grained_fp8", "mxfp8_export"])
def test_merge_models_refuses_quantized_inputs(tmp_path, quantized_pair):
    first, second = quantized_pair(tmp_path)
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match="averages each stored tensor as a value"):
        merge_models([f"{first}:0.5", f"{second}:0.5"], str(output), "linear", verbose=False)
    assert not output.exists()


def test_merge_models_refuses_a_quantized_base(tmp_path):
    first, second = _pair(tmp_path)
    base = requantize_checkpoint(first, str(tmp_path / "base_fp8"), FINEGRAINED_FP8_CONFIG, finegrained_fp8)
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match=rf"{os.path.basename(base)}: .*averages each stored tensor as a value"):
        merge_models([first, second], str(output), "task_arithmetic", base_model=base, verbose=False)
    assert not output.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
