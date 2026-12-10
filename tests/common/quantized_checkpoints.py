"""Tiny quantized checkpoints in the layouts releases ship, each rewritten from a bf16 checkpoint so a load can be scored
against the weights it should hold: NVIDIA ModelOpt per-tensor FP8 and NVFP4, and transformers' fine-grained FP8
(Qwen's and GLM's ``-FP8`` releases, 128x128 ``weight_scale_inv``)."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.kernels.lowp.block_fp8 import quantize_block_fp8
from halo.kernels.lowp.quantization import E4M3_MAX, quantize_nvfp4
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.tiny_models import word_level_tokenizer

LINEAR_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MODELOPT_FP8_CONFIG = {"quant_method": "modelopt", "quant_algo": "FP8", "producer": {"name": "modelopt"}}
MODELOPT_NVFP4_CONFIG = {"quant_method": "modelopt", "quant_algo": "NVFP4", "producer": {"name": "modelopt"}}
FINEGRAINED_FP8_CONFIG = {
    "quant_method": "fp8",
    "fmt": "e4m3",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
}
# An older ModelOpt export's manifest, written beside a config.json that declares no quantization_config.
MODELOPT_MANIFEST = {"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "FP8"}}


def is_linear_weight(key: str) -> bool:
    return key.endswith(".weight") and key.rsplit(".", 2)[-2] in LINEAR_PROJECTIONS


def write_tiny_qwen3(path: str, **overrides) -> dict[str, torch.Tensor]:
    """A bf16 tiny Qwen3 with a word-level tokenizer at ``path``; returns its state dict, the reference."""
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**{**TINY_QWEN3_CONFIG, **overrides})).to(torch.bfloat16)
    model.save_pretrained(path)
    word_level_tokenizer(("hello", "world")).save_pretrained(path)
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def modelopt_fp8(key: str, weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """ModelOpt per-tensor FP8: e4m3 codes, a scalar ``weight_scale`` and a static ``input_scale``."""
    scale = weight.float().abs().amax() / E4M3_MAX
    stem = key.removesuffix(".weight")
    return {
        key: (weight.float() / scale).to(torch.float8_e4m3fn),
        f"{stem}.weight_scale": scale.reshape(()),
        f"{stem}.input_scale": torch.tensor(0.05),
    }


def modelopt_nvfp4(key: str, weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """ModelOpt NVFP4: packed nibbles, e4m3 block scales, the fp32 global scale and a static ``input_scale``."""
    quantized = quantize_nvfp4(weight, axis=-1)
    stem = key.removesuffix(".weight")
    return {
        key: quantized.data,
        f"{stem}.weight_scale": quantized.scales,
        f"{stem}.weight_scale_2": quantized.global_scale.reshape(()).float(),
        f"{stem}.input_scale": torch.tensor(0.05),
    }


def finegrained_fp8(key: str, weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """transformers' fine-grained FP8: e4m3 codes and one ``weight_scale_inv`` per 128x128 block."""
    quantized, scale_inv = quantize_block_fp8(weight)
    return {key: quantized, f"{key}_scale_inv": scale_inv}


def requantize_checkpoint(
    source: str,
    destination: str,
    quantization_config: dict | None,
    transform: Callable[[str, torch.Tensor], dict[str, torch.Tensor]],
    predicate: Callable[[str], bool] = is_linear_weight,
) -> str:
    """``source`` copied to ``destination`` with every tensor ``predicate`` accepts replaced by ``transform``'s, and
    ``quantization_config`` declared in its config.json (none for ``None``)."""
    shutil.copytree(source, destination)
    weights = os.path.join(destination, "model.safetensors")
    rewritten = {}
    for key, tensor in load_file(weights).items():
        rewritten.update(transform(key, tensor) if predicate(key) else {key: tensor})
    save_file(rewritten, weights, metadata={"format": "pt"})
    if quantization_config is not None:
        config_path = os.path.join(destination, "config.json")
        with open(config_path) as handle:
            config = json.load(handle)
        config["quantization_config"] = quantization_config
        with open(config_path, "w") as handle:
            json.dump(config, handle, indent=2)
    return destination
