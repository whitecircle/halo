"""``lowp_activation_precision``: the activation operand of the simulated GEMMs takes its own format. ``bf16`` leaves it
unquantized (W4A16), ``fp8`` casts it as native DeepGEMM does (e4m3, a power-of-two scale per 1x128 block, the block
amax floored at 1e-4), and ``match`` is the weight's format, bit for bit what the GEMMs computed before the field."""

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig

from halo.distributed.tensor_parallel import local_linears
from halo.kernels.expert_gemm import expert_gemm
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.lowp.activation import FP8_ACTIVATION_BLOCK, fake_quant_activation, fp8_activation_scale
from halo.kernels.lowp.deepgemm_cast_triton import REFERENCE_AMAX_FLOOR
from halo.kernels.lowp.linear import LowPrecisionLinear, lowp_linear
from halo.kernels.lowp.quantization import fake_quant
from halo.kernels.lowp.spec import FP8_ACTIVATION_QUANT, LOWP_RECIPES, LowpSpec
from halo.model_loading.parallel.lowp_compute import apply_lowp_compute

FORMATS = {"fp8": "mxfp8", "fp4": "nvfp4", "mxfp4": "mxfp4"}
FP4_PRECISIONS = ("fp4", "mxfp4")
E, K, N = 4, 256, 96  # K splits into the 128 fp8 activation blocks and every weight block.
ROWS_PER_EXPERT = (3, 5, 0, 8)


def _fp8_cast(x: torch.Tensor) -> torch.Tensor:
    """The cast written from its definition: scale ``2^ceil(log2(max(amax, 1e-4) / 448))`` per 1x128 block."""
    blocks = x.float().unflatten(-1, (-1, FP8_ACTIVATION_BLOCK))
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).flatten(-2).to(x.dtype)


def _operands():
    torch.manual_seed(0)
    x = torch.randn(sum(ROWS_PER_EXPERT), K, dtype=torch.bfloat16)
    # Blocks far apart in magnitude, one below the 1e-4 floor and one all zero.
    x[:, :128] *= 1e-3
    x[0, 128:] *= 1e-7
    x[1, :128] = 0
    w = nn.Parameter((torch.randn(E, K, N) * 0.05).to(torch.bfloat16))
    offs = torch.tensor(ROWS_PER_EXPERT, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    return x, w, offs


# ---------------------------------------------------------------------------------------------------------- the spec


@pytest.mark.parametrize("precision", sorted(FORMATS))
def test_the_activation_format_of_each_mode(precision):
    fmt = FORMATS[precision]
    assert LowpSpec(precision=precision).activation_quant == fmt
    assert LowpSpec(precision=precision, activation_precision="bf16").activation_quant is None
    if precision != "fp8":
        assert LowpSpec(precision=precision, activation_precision="fp8").activation_quant == FP8_ACTIVATION_QUANT
    assert LowpSpec(activation_precision="bf16").activation_quant is None, "bf16 runs quantize nothing"


def test_fp8_activations_beside_fp8_weights_are_refused():
    with pytest.raises(ValueError, match=r"lowp_activation_precision='fp8' beside lowp_precision='fp8'"):
        LowpSpec(precision="fp8", activation_precision="fp8").validate()


def test_bf16_activations_under_the_native_backend_are_refused():
    spec = LowpSpec(precision="mxfp4", backend="native", activation_precision="bf16", apply_dense_mlp=False)
    with pytest.raises(ValueError, match=r"lowp_backend='native' casts the expert activations inside its kernels"):
        spec.validate()
    LowpSpec(precision="mxfp4", backend="native", activation_precision="fp8", apply_dense_mlp=False).validate()


def test_an_unknown_activation_precision_is_refused():
    with pytest.raises(ValueError, match=r"lowp_activation_precision must be one of"):
        LowpSpec(precision="fp4", activation_precision="fp4").validate()


def test_the_field_counts_as_a_tuning_option():
    """A non-default value under lowp_precision bf16 is warned about, and refused by a trainer without lowp."""
    assert LowpSpec(activation_precision="bf16").non_default_shape_fields() == ["lowp_activation_precision"]


# ----------------------------------------------------------------------------------------------------- the fp8 cast


@pytest.mark.parametrize(
    ("amax", "scale"),
    [(448.0, 1.0), (449.0, 2.0), (224.0, 0.5), (448.0 * 2**-3, 2**-3), (0.0, 2.0**-22), (1e-9, 2.0**-22)],
)
def test_the_fp8_scale_rounds_up_to_a_power_of_two_over_the_floor(amax, scale):
    """1e-4 / 448 lies between 2^-23 and 2^-22, so every block under the floor takes 2^-22."""
    assert fp8_activation_scale(torch.tensor([amax])).item() == scale


def test_the_fp8_cast_decodes_each_block_at_its_scale():
    x, _, _ = _operands()
    got = fake_quant_activation(x, FP8_ACTIVATION_QUANT)
    assert torch.equal(got, _fp8_cast(x))
    assert got.dtype == x.dtype
    scale = fp8_activation_scale(x.float().unflatten(-1, (-1, 128)).abs().amax(-1))
    assert torch.all(torch.log2(scale) == torch.round(torch.log2(scale))), "every scale is a power of two"


def test_the_fp8_cast_is_not_the_mxfp8_cast():
    """mxfp8 blocks by 32 and floors at the smallest fp32 normal, so it would train other activations."""
    x, _, _ = _operands()
    assert not torch.equal(fake_quant_activation(x, FP8_ACTIVATION_QUANT), fake_quant(x, "mxfp8", axis=-1))


def test_the_fp8_cast_passes_the_gradient_straight_through():
    x = torch.randn(4, K, requires_grad=True)
    fake_quant_activation(x, FP8_ACTIVATION_QUANT).mul(torch.arange(K)).sum().backward()
    assert torch.equal(x.grad, torch.arange(K, dtype=x.dtype).expand(4, K))


# --------------------------------------------------------------------------------------------------------- the GEMMs


@pytest.mark.parametrize("weight_cacheable", [True, False], ids=["cached", "uncached"])
@pytest.mark.parametrize("precision", sorted(FORMATS))
def test_the_expert_gemm_takes_each_activation_mode(precision, weight_cacheable):
    x, w, offs = _operands()
    fmt = FORMATS[precision]
    qw = fake_quant(w, fmt, axis=1)

    def run(mode):
        spec = LowpSpec(precision=precision, activation_precision=mode)
        return expert_gemm(x, w, offs=offs, lowp=spec, weight_cacheable=weight_cacheable)

    match, weight_only = run("match"), run("bf16")
    assert torch.equal(match, grouped_mm(fake_quant(x, fmt, axis=-1), qw, offs=offs)), "match moved"
    assert torch.equal(weight_only, grouped_mm(x, qw, offs=offs)), "bf16 quantized the activation"
    assert not torch.equal(weight_only, match)
    if precision in FP4_PRECISIONS:
        w4a8 = run("fp8")
        assert torch.equal(w4a8, grouped_mm(_fp8_cast(x), qw, offs=offs))
        assert not torch.equal(w4a8, match) and not torch.equal(w4a8, weight_only)


@pytest.mark.parametrize("precision", sorted(FORMATS))
def test_the_dense_linear_takes_each_activation_mode(precision):
    x, _, _ = _operands()
    fmt = FORMATS[precision]
    torch.manual_seed(1)
    weight = (torch.randn(N, K) * 0.05).to(torch.bfloat16)
    qw = fake_quant(weight, fmt, axis=-1)
    assert torch.equal(
        lowp_linear(x, weight, quant_format=fmt, activation_quant=fmt), F.linear(fake_quant(x, fmt, axis=-1), qw)
    )
    assert torch.equal(lowp_linear(x, weight, quant_format=fmt, activation_quant=None), F.linear(x, qw))
    if precision in FP4_PRECISIONS:
        got = lowp_linear(x, weight, quant_format=fmt, activation_quant=FP8_ACTIVATION_QUANT)
        assert torch.equal(got, F.linear(_fp8_cast(x), qw))


def test_the_tp_local_matmul_keeps_the_activation_mode():
    """Each rank's local shard computes with the mode the module was converted to, not the weight's format."""
    linear = LowPrecisionLinear.convert_(nn.Linear(K, N, bias=False).to(torch.bfloat16), "nvfp4", None)
    matmul = local_linears._local_matmul(linear, "mlp.down_proj")
    assert matmul.keywords == {"quant_format": "nvfp4", "activation_quant": None}
    x, _, _ = _operands()
    assert torch.equal(matmul(x, linear.weight), F.linear(x, fake_quant(linear.weight, "nvfp4", axis=-1)))


# -------------------------------------------------------------------------------------------------- the conversion


class _MLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.gate_proj = nn.Linear(width, width, bias=False)
        self.up_proj = nn.Linear(width, width, bias=False)
        self.down_proj = nn.Linear(width, width, bias=False)


class _Layer(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.mlp = _MLP(width)


class _Model(nn.Module):
    config = PretrainedConfig()

    def __init__(self, width: int):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(width)])


@pytest.mark.parametrize(("mode", "expected"), [("match", "nvfp4"), ("bf16", None), ("fp8", FP8_ACTIVATION_QUANT)])
def test_the_conversion_gives_each_dense_projection_the_mode(mode, expected):
    model = _Model(K)
    apply_lowp_compute(model, LowpSpec(precision="fp4", activation_precision=mode), expert_weight_cacheable=True)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        linear = getattr(model.layers[0].mlp, proj)
        assert isinstance(linear, LowPrecisionLinear)
        assert (linear.quant_format, linear.activation_quant) == ("nvfp4", expected)


def test_fp8_activations_need_a_contraction_of_128_blocks():
    """64 splits into nvfp4's 16 blocks, not the fp8 cast's 128, so the run stops at config time."""
    with pytest.raises(ValueError, match=r"lowp_activation_precision='fp8' cannot run .* contracts over 64"):
        apply_lowp_compute(
            _Model(64), LowpSpec(precision="fp4", activation_precision="fp8"), expert_weight_cacheable=True
        )
    for mode in ("match", "bf16"):
        apply_lowp_compute(
            _Model(64), LowpSpec(precision="fp4", activation_precision=mode), expert_weight_cacheable=True
        )


def test_every_recipe_format_has_a_mode():
    assert {LowpSpec(precision=p).activation_quant for p in LOWP_RECIPES} == set(FORMATS.values())
    assert math.isclose(REFERENCE_AMAX_FLOOR, 1e-4), "the cast's floor is DeepGEMM's 1e-4"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
