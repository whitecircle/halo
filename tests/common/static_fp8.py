"""Static-FP8 Mistral Small 4 checkpoints in the ``mistralai/Mistral-Small-4-119B-2603`` layout, written from a bf16
save, for the lazy-decode tests: the release's key spelling, float8_e4m3fn weights with bf16 ``_scale_inv`` sidecars
(a scalar per matrix, ``[E, 1, 1]`` per bank), bf16 activation scales and the release's ``quantization_config``."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from halo.kernels.lowp.quantization import E4M3_MAX

# As mistralai/Mistral-Small-4-119B-2603 declares it.
STATIC_FP8_QUANTIZATION_CONFIG = {
    "activation_scheme": "static",
    "dequantize": False,
    "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head"],
    "quant_method": "fp8",
    "weight_block_size": None,
}
# The linears the release stores in fp8: attention, the shared expert, and the routed experts' fused banks.
_QUANTIZED_LINEAR = re.compile(
    r"\.(?:self_attn\.(?:q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)"
    r"|shared_experts\.(?:gate_proj|up_proj|down_proj))\.weight$"
)
_QUANTIZED_BANK = re.compile(r"\.mlp\.experts\.(?:gate_up_proj|down_proj)$")
# transformers' composite save spelling → the release's.
_RELEASE_PREFIXES = (
    ("model.language_model.", "language_model.model."),
    ("model.vision_tower.", "vision_tower."),
    ("model.multi_modal_projector.", "multi_modal_projector."),
    ("lm_head.", "language_model.lm_head."),
)
_INDEX = "model.safetensors.index.json"


def release_key(key: str) -> str:
    for saved, release in _RELEASE_PREFIXES:
        if key.startswith(saved):
            return release + key[len(saved) :]
    return key


def quantize_static_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(fp8 values, bf16 scale)`` with ``values * scale ≈ weight``: one scale per matrix, ``[E, 1, 1]`` per bank."""
    w = weight.float()
    dims = tuple(range(1, w.dim())) if w.dim() == 3 else tuple(range(w.dim()))
    scale = (w.abs().amax(dim=dims, keepdim=w.dim() == 3).clamp_min(1e-12) / E4M3_MAX).to(torch.bfloat16)
    values = (w / scale.float()).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return values, scale


def write_static_fp8(path: str | os.PathLike, *, drop: str | None = None) -> list[str]:
    """Rewrite a bf16 Mistral 3/4 composite save in place in the release layout; returns the fp8 keys. ``drop`` names an
    fp8 key whose ``_scale_inv`` is left out, a release with a missing scale."""
    path = Path(path)
    index_file = path / _INDEX
    index = json.loads(index_file.read_text()) if index_file.exists() else None
    quantized, weight_map = [], {}
    for weights_file in sorted(path.glob("*.safetensors")):
        state = {release_key(key): value for key, value in load_file(weights_file).items()}
        out = {}
        for key, value in state.items():
            if not (_QUANTIZED_LINEAR.search(key) or (_QUANTIZED_BANK.search(key) and value.dim() == 3)):
                out[key] = value
                continue
            values, scale = quantize_static_fp8(value)
            out[key] = values
            if key != drop:
                out[f"{key}_scale_inv"] = scale
            bank = value.dim() == 3
            activation = f"{key}_activation_scale" if bank else f"{key.removesuffix('.weight')}.activation_scale"
            out[activation] = torch.ones(value.shape[0] if bank else (), dtype=torch.bfloat16)
            quantized.append(key)
        save_file(out, weights_file, metadata={"format": "pt"})
        weight_map |= dict.fromkeys(out, weights_file.name)
    if index is not None:
        index["weight_map"] = weight_map
        index_file.write_text(json.dumps(index, indent=2))
    config = json.loads((path / "config.json").read_text())
    if config.get("model_type") != "mistral3":
        raise ValueError(
            f"{path}: the static-FP8 release is Mistral 3/4's composite, not {config.get('model_type')!r}"
        )
    config["quantization_config"] = STATIC_FP8_QUANTIZATION_CONFIG
    (path / "config.json").write_text(json.dumps(config, indent=2))
    return quantized
