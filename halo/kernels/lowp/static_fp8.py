"""Static FP8 as Mistral's 3 and 4 releases store it: float8_e4m3fn values with one fp32 ``<name>_scale_inv`` per 2-D
matrix and one per expert for a fused 3-D bank ``[E, ...]``, beside activation scales the fp8 forward reads. The one
decode the bf16 converter and the lazy loaders both run, so the two agree bit for bit."""

import math
import re

import torch

from halo.kernels.lowp.block_fp8 import SCALE_SUFFIX

# A release's activation scales, a bank's ``<key>_activation_scale`` and a matrix's ``<module>.activation_scale``, for
# the fp8 forward alone: they feed no bf16 weight.
_ACTIVATION_SCALE_SUFFIXES = ("_activation_scale", ".activation_scale")
# The sidecars beside a quantized weight, matched exactly: its dequant scale and the static activation scales.
STATIC_FP8_SIDECAR_SUFFIXES = (SCALE_SUFFIX, *_ACTIVATION_SCALE_SUFFIXES)
STATIC_FP8_ACTIVATION_SCALE_PATTERN = f"(?:{'|'.join(map(re.escape, _ACTIVATION_SCALE_SUFFIXES))})$"


def is_static_fp8_sidecar(name: str) -> bool:
    return name.endswith(STATIC_FP8_SIDECAR_SUFFIXES)


def is_static_fp8_quantization(quantization: dict | None) -> bool:
    """Whether a ``quantization_config`` declares static FP8 as Mistral's releases do: ``quant_method: fp8`` in e4m3
    with no block grid. The lazy gate and the streaming LoRA merge add the family's ``lazy_decodes_static_fp8``."""
    quantization = quantization or {}
    return (
        quantization.get("quant_method") == "fp8"
        and quantization.get("weight_block_size") is None
        and quantization.get("fmt", "e4m3") == "e4m3"
    )


def static_fp8_scale_fits(weight_shape: tuple[int, ...], scale_shape: tuple[int, ...]) -> bool:
    """One scalar per matrix, or one scale per expert for a 3-D bank ``[E, ...]``."""
    if math.prod(scale_shape) == 1:
        return True
    squeezed = tuple(dim for dim in scale_shape if dim != 1)
    return len(weight_shape) == 3 and squeezed == (weight_shape[0],)


def dequantize_static_fp8(weight: torch.Tensor, scale: torch.Tensor, name: str) -> torch.Tensor:
    """``weight`` times its scale in fp32, rounded once to bf16: one scalar for a matrix, one per expert for a bank.
    A bank decodes one expert at a time into its bf16 output, so the fp32 product never spans the bank: a load that
    holds every expert of a bank on a rank (pure expert TP) would otherwise peak at two fp32 copies of it."""
    scale = scale.squeeze().float()
    if weight.dim() == 3 and (scale.numel() == 1 or (scale.dim() == 1 and scale.shape[0] == weight.shape[0])):
        per_expert = scale.expand(weight.shape[0]) if scale.numel() == 1 else scale
        out = torch.empty(weight.shape, dtype=torch.bfloat16, device=weight.device)
        for expert in range(weight.shape[0]):
            out[expert] = (weight[expert].float() * per_expert[expert]).to(torch.bfloat16)
        return out
    if scale.numel() == 1:
        return (weight.float() * scale).to(torch.bfloat16)
    raise ValueError(
        f"Unsupported FP8 scale layout for {name}: weight={tuple(weight.shape)}, scale={tuple(scale.shape)}"
    )
