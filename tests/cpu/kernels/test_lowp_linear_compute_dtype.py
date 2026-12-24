"""``LowPrecisionLinear`` quantizes its weight from the compute-dtype copy under autocast, as the expert GEMMs and
FSDP2's ``param_dtype`` do, so one export dtype reproduces every path of an fp32-master run."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.lowp.linear import LowPrecisionLinear
from halo.kernels.lowp.quantization import fake_quant
from halo.kernels.lowp.spec import QuantFormat


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4", "nvfp4"])
def test_an_fp32_weight_under_autocast_is_quantized_from_its_bf16_copy(fmt: QuantFormat):
    torch.manual_seed(0)
    linear = LowPrecisionLinear.convert_(nn.Linear(256, 128, bias=False), fmt, fmt)
    master = linear.weight.detach()
    x = torch.randn(4, 256)
    assert not torch.equal(fake_quant(master, fmt), fake_quant(master.to(torch.bfloat16), fmt).float()), (
        "premise: the fp32 master and its bf16 copy quantize to different weights"
    )

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = linear(x)
        expected = F.linear(fake_quant(x, fmt), fake_quant(master.to(torch.bfloat16), fmt))
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_without_autocast_the_weight_is_quantized_at_its_own_dtype():
    """A run that computes in fp32 (bf16: false) quantizes the master itself."""
    torch.manual_seed(0)
    linear = LowPrecisionLinear.convert_(nn.Linear(256, 128, bias=False), "mxfp8", "mxfp8")
    x = torch.randn(4, 256)
    expected = F.linear(fake_quant(x, "mxfp8"), fake_quant(linear.weight.detach(), "mxfp8"))
    torch.testing.assert_close(linear(x), expected, rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
