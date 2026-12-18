"""``expert_gemm`` on the simulated path quantizes both operands of every precision along the contraction, the
activation on its last axis and the ``[E, K, N]`` weight on axis 1, cached or not. A weight-only, activation-only,
wrong-axis or wrong-format quantization lands inside the GPU row's error bands, so this pins the operands bit for
bit."""

import pytest
import torch
import torch.nn as nn

from halo.kernels.expert_gemm import expert_gemm
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.lowp.quantization import fake_quant
from halo.kernels.lowp.spec import LowpSpec

# Each precision's format, and the other format a swapped recipe would apply, written out rather than read off
# LOWP_RECIPES, which this pins.
FORMATS = {"fp8": "mxfp8", "fp4": "nvfp4", "mxfp4": "mxfp4"}
SWAPPED_FORMATS = {"fp8": "mxfp4", "fp4": "mxfp4", "mxfp4": "nvfp4"}
E, K, N = 4, 64, 96  # K and N split into every block size, so a weight blocked along N runs too.
ROWS_PER_EXPERT = (3, 5, 0, 8)


def _operands() -> tuple[torch.Tensor, nn.Parameter, torch.Tensor]:
    """Each weight column at its own magnitude: e4m3 rounds a block's normal elements alike under any power-of-two
    scale, so only blocks spanning far more than its normal range tell an N-blocked mxfp8 weight from a K-blocked
    one."""
    torch.manual_seed(0)
    x = torch.randn(sum(ROWS_PER_EXPERT), K, dtype=torch.bfloat16)
    column_scale = 0.05 * 2.0 ** -(torch.arange(N) % 24).float()
    w = nn.Parameter((torch.randn(E, K, N) * column_scale).to(torch.bfloat16))
    offs = torch.tensor(ROWS_PER_EXPERT, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    return x, w, offs


@pytest.mark.parametrize("weight_cacheable", [True, False], ids=["cached", "uncached"])
@pytest.mark.parametrize("precision", sorted(FORMATS))
def test_expert_gemm_quantizes_both_operands_along_the_contraction(precision, weight_cacheable):
    x, w, offs = _operands()
    fmt = FORMATS[precision]
    qx, qw = fake_quant(x, fmt, axis=-1), fake_quant(w, fmt, axis=1)

    out = expert_gemm(x, w, offs=offs, lowp=LowpSpec(precision=precision), weight_cacheable=weight_cacheable)

    assert torch.equal(out, grouped_mm(qx, qw, offs=offs)), f"{precision}: not the fake-quantized operands' product"
    wrong = {
        "weight only": grouped_mm(x, qw, offs=offs),
        "activation only": grouped_mm(qx, w.detach(), offs=offs),
        "weight blocked along N": grouped_mm(qx, fake_quant(w, fmt, axis=2), offs=offs),
        f"{SWAPPED_FORMATS[precision]} operands": grouped_mm(
            fake_quant(x, SWAPPED_FORMATS[precision], axis=-1),
            fake_quant(w, SWAPPED_FORMATS[precision], axis=1),
            offs=offs,
        ),
    }
    for label, product in wrong.items():
        assert not torch.equal(out, product), f"{precision}: the output equals the {label} product"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
