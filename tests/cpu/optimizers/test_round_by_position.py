#!/usr/bin/env python
"""A merge rounds to bf16 by position: unbiased, alike for one name and value wherever it runs, and exact on a value
bf16 holds."""

import pytest
import torch

from halo.optimizers.stochastic_rounding import _POSITION_TILE, round_by_position

_STEP = 2**-7  # bf16's step in [1, 2)


def _round(values: torch.Tensor, name: str = "layers.0.q_proj.weight") -> torch.Tensor:
    return round_by_position(values, torch.bfloat16, name)


@pytest.mark.parametrize("fraction", [0.01, 0.3, 0.5, 0.9])
@pytest.mark.parametrize("sign", [1, -1])
def test_a_value_between_two_steps_rounds_to_it_on_average(fraction, sign):
    values = torch.full((1 << 20,), sign * (1 + fraction * _STEP))
    rounded = _round(values).float()
    assert set(rounded.unique().tolist()) == {sign * 1.0, sign * (1 + _STEP)}
    up = (rounded.abs() > 1).float().mean().item()
    assert abs(up - fraction) < 5 * (fraction * (1 - fraction) / values.numel()) ** 0.5


def test_a_value_bf16_holds_is_kept():
    """So a push of untrained adapters serves the frozen base bit for bit."""
    every = torch.arange(1 << 16, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    rounded = _round(every.float())
    number = ~every.isnan()
    assert torch.equal(rounded[number].view(torch.uint16), every[number].view(torch.uint16))
    assert rounded[~number].isnan().all()


@pytest.mark.parametrize("bits", [0x7FFFFFFF, 0x7FC00000, -1, -0x400000], ids=lambda bits: f"{bits & 0xFFFFFFFF:#x}")
def test_a_nan_stays_a_nan(bits):
    """A GPU's NaN sets every mantissa bit, where noise added to it carries into the sign and serves -0.0."""
    assert _round(torch.full((4096,), bits, dtype=torch.int32).view(torch.float32)).isnan().all()


def test_neighbours_tiles_and_names_draw_their_own_noise():
    values = torch.full((3 * _POSITION_TILE,), 1 + 0.5 * _STEP)
    up = (_round(values) > 1).float() - 0.5
    other = (_round(values, "layers.1.q_proj.weight") > 1).float() - 0.5
    pairs = {"names": (up, other)} | {f"lag {k}": (up[:-k], up[k:]) for k in (1, 2, 512, 4096, _POSITION_TILE)}
    # Four times the mean product of two coin flips: its deviation is 1 / sqrt(count).
    correlated = {k: c for k, (a, b) in pairs.items() if abs(c := 4 * float((a * b).mean())) > 5 / a.numel() ** 0.5}
    assert not correlated


def test_the_rounding_of_a_released_merge_is_pinned():
    """Another draw is as unbiased, but a served policy and an export merged by two releases would then differ."""
    values = torch.full((_POSITION_TILE + 16,), 1 + 0.5 * _STEP)
    up = (_round(values) > 1).int()
    assert "".join(map(str, up[:32].tolist())) == "11100011001110011100111110011000"
    assert "".join(map(str, up[-16:].tolist())) == "1111010110000111"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_another_dtype_takes_the_nearest_value(dtype):
    values = torch.linspace(-3, 3, 4097)
    assert torch.equal(round_by_position(values, dtype, "weight"), values.to(dtype))


def test_a_tensor_already_rounded_is_refused():
    with pytest.raises(TypeError, match="rounds an fp32 tensor"):
        _round(torch.ones(4, dtype=torch.bfloat16))


def test_a_view_with_strides_rounds_as_its_copy():
    values = torch.randn(1024, 1536).t()
    assert values.numel() > _POSITION_TILE, "premise: more than one tile"
    assert torch.equal(_round(values), _round(values.contiguous()))


@pytest.mark.parametrize("shape", [(0, 4), (4, 0), (3,), (2, _POSITION_TILE + 8)])
def test_any_row_length_rounds(shape):
    """A row past the tile size is one tile of its own."""
    values = 1 + torch.rand(shape) * _STEP
    rounded = _round(values)
    assert rounded.shape == values.shape and (rounded.float() - values).abs().lt(_STEP).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
