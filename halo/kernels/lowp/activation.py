"""The activation operand of the simulated low-precision GEMMs: the weight's own block format (``match``), none
(``bf16``), or the cast native DeepGEMM gives its activations (``fp8``): e4m3 with one power-of-two scale per 1x128
block along the contraction, as ``deep_gemm.utils.per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=128)`` computes it.
Both GEMMs contract over the activation's last axis."""

from __future__ import annotations

import torch

from halo.kernels.lowp.deepgemm_cast_triton import REFERENCE_AMAX_FLOOR
from halo.kernels.lowp.quantization import E4M3_MAX, fake_quant
from halo.kernels.lowp.spec import FP8_ACTIVATION_QUANT, ActivationQuant

FP8_ACTIVATION_BLOCK = 128
_EXPONENT_BITS = 0x7F800000
_MANTISSA_BITS = 0x007FFFFF
_EXPONENT_ONE = 1 << 23


def fp8_activation_scale(amax: torch.Tensor) -> torch.Tensor:
    """``2^ceil(log2(max(amax, 1e-4) / 448))`` per fp32 block amax, from the exponent bits of the rounded quotient as
    DeepGEMM's cast builds it: one power of two up unless the quotient is a power of two already."""
    # DeepGEMM's floor on a block's amax: a near-zero block scales as one whose amax is REFERENCE_AMAX_FLOOR (1e-4).
    # The mxfp8 core floors at the smallest fp32 normal instead, so it cannot stand in for this cast.
    bits = (amax.float().clamp(min=REFERENCE_AMAX_FLOOR) / E4M3_MAX).view(torch.int32)
    exponent = bits & _EXPONENT_BITS
    exponent = torch.where((bits & _MANTISSA_BITS) != 0, exponent + _EXPONENT_ONE, exponent)
    return exponent.view(torch.float32)


def _fp8_activation_round_trip(x: torch.Tensor) -> torch.Tensor:
    blocks = x.float().unflatten(-1, (-1, FP8_ACTIVATION_BLOCK))
    scale = fp8_activation_scale(blocks.abs().amax(dim=-1, keepdim=True))
    # The reciprocal of a power of two is exact, so the multiply is the reference's divide. No element passes 448.
    elements = (blocks * (1.0 / scale)).to(torch.float8_e4m3fn)
    return (elements.float() * scale).flatten(-2).to(x.dtype)


class _FakeQuantFp8Activation(torch.autograd.Function):
    """Straight-through estimator: forward cast and decode, identity backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return _fp8_activation_round_trip(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


def fake_quant_activation(x: torch.Tensor, activation_quant: ActivationQuant | None) -> torch.Tensor:
    """``x`` fake-quantized along its last axis to ``activation_quant``, or ``x`` itself for None (bf16). The last axis
    must split into the format's blocks, 128 for the fp8 cast, which the conversion checks at load."""
    if activation_quant is None:
        return x
    if activation_quant == FP8_ACTIVATION_QUANT:
        return _FakeQuantFp8Activation.apply(x)
    return fake_quant(x, activation_quant, axis=-1)
