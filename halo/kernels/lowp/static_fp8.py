"""Static FP8 as Mistral's 3 and 4 releases store it: float8_e4m3fn values with one fp32 ``<name>_scale_inv`` per 2-D
matrix and one per expert for a fused 3-D bank ``[E, ...]``, beside activation scales the fp8 forward reads. The one
decode the bf16 converter and the lazy loaders both run, so the two agree bit for bit."""

import math

import torch

from halo.kernels.lowp.block_fp8 import SCALE_SUFFIX

# The sidecars beside a quantized weight, matched exactly: its dequant scale and the static activation scales.
STATIC_FP8_SIDECAR_SUFFIXES = (SCALE_SUFFIX, "_activation_scale", ".activation_scale")
# A release's activation scale, for the fp8 forward alone: it feeds no bf16 weight.
STATIC_FP8_ACTIVATION_SCALE_PATTERN = r"[._]activation_scale$"


def is_static_fp8_sidecar(name: str) -> bool:
    return name.endswith(STATIC_FP8_SIDECAR_SUFFIXES)


def static_fp8_scale_fits(weight_shape: tuple[int, ...], scale_shape: tuple[int, ...]) -> bool:
    """One scalar per matrix, or one scale per expert for a 3-D bank ``[E, ...]``."""
    if math.prod(scale_shape) == 1:
        return True
    squeezed = tuple(dim for dim in scale_shape if dim != 1)
    return len(weight_shape) == 3 and squeezed == (weight_shape[0],)


def dequantize_static_fp8(weight: torch.Tensor, scale: torch.Tensor, name: str) -> torch.Tensor:
    """``weight`` times its scale in fp32, rounded once to bf16: one scalar for a matrix, one per expert for a bank."""
    scale = scale.squeeze().float()
    if scale.numel() == 1:
        return (weight.float() * scale).to(torch.bfloat16)
    if scale.dim() == 1 and weight.dim() == 3 and scale.shape[0] == weight.shape[0]:
        return (weight.float() * scale.view(-1, 1, 1)).to(torch.bfloat16)
    raise ValueError(
        f"Unsupported FP8 scale layout for {name}: weight={tuple(weight.shape)}, scale={tuple(scale.shape)}"
    )
