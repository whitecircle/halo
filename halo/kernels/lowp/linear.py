"""Low-precision ``nn.Linear`` for dense MLPs: a bf16/fp32 master, block-scaled fake-quant operands and a
straight-through gradient. Simulated only (no native kernel for dense linears) and slower than bf16."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from halo.kernels.fp32_matmul import to_autocast_dtype
from halo.kernels.lowp.activation import fake_quant_activation
from halo.kernels.lowp.quantization import fake_quant
from halo.kernels.lowp.spec import ActivationQuant, QuantFormat

# The ``in_features`` of an ``[out, in]`` weight; an export blocks 2-D weights on this axis too, or loses QAT parity.
DENSE_CONTRACTION_AXIS = -1


def _fake_quant_contraction_axis(t: torch.Tensor, quantize: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """Shard-local for a DTensor, as a TP placement leaves the axis whole or splits it on block boundaries: the MX
    formats quantize a shard bit-identically, and nvfp4, whose global scale is the shard's, while each block keeps the
    bound :func:`~halo.kernels.lowp.quantization.nvfp4_global_scale` states. It skips DTensor dispatch, which has no
    rule for fp4's ``bucketize``."""
    if isinstance(t, DTensor):
        return DTensor.from_local(quantize(t.to_local()), t.device_mesh, t.placements, run_check=False)
    return quantize(t)


def lowp_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    quant_format: QuantFormat,
    activation_quant: ActivationQuant | Literal["match"] | None = "match",
) -> torch.Tensor:
    """Fake-quantized every call, as a dense FSDP2 weight's ``_version`` does not track the sharded update. Under
    autocast the weight is quantized from its autocast-dtype copy, the copy FSDP2's ``param_dtype`` and the expert GEMMs
    quantize, so ``quantize_to_lowp`` reproduces every path from one compute dtype. ``activation_quant`` is the input's
    format: the weight's under ``"match"``, none under None (weight-only)."""
    (weight,) = to_autocast_dtype(weight)
    if activation_quant == "match":
        activation_quant = quant_format
    if activation_quant is not None:
        x = _fake_quant_contraction_axis(x, partial(fake_quant_activation, activation_quant=activation_quant))
    weight = _fake_quant_contraction_axis(weight, partial(fake_quant, fmt=quant_format, axis=DENSE_CONTRACTION_AXIS))
    return F.linear(x, weight, bias)


class LowPrecisionLinear(nn.Linear):
    """:meth:`convert_` is the only way to make one, so a direct construction has no ``quant_format`` and raises."""

    quant_format: QuantFormat
    activation_quant: ActivationQuant | None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return lowp_linear(
            x, self.weight, self.bias, quant_format=self.quant_format, activation_quant=self.activation_quant
        )

    @classmethod
    def convert_(
        cls,
        linear: nn.Linear,
        quant_format: QuantFormat,
        activation_quant: ActivationQuant | Literal["match"] | None = "match",
    ) -> LowPrecisionLinear:
        """Retype ``linear`` in place, keeping the DTensor params and hooks TP attached to the module object. An
        instance-level ``forward`` (transformers' TP transforms) would shadow the class one, so it is rejected."""
        if (instance_forward := vars(linear).get("forward")) is not None:
            raise TypeError(
                f"{type(linear).__name__} carries an instance-level forward "
                f"({getattr(instance_forward, '__qualname__', instance_forward)!r}) that shadows the class "
                f"forward: retyping it to {cls.__name__} would leave that wrapper calling the captured "
                f"nn.Linear.forward and the module computing in bf16. Strip the wrapper, retype, then "
                f"re-install it around the retyped module."
            )
        linear.__class__ = cls
        linear.quant_format = quant_format
        linear.activation_quant = quant_format if activation_quant == "match" else activation_quant
        return linear
