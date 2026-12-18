"""halo/kernels/lowp/calibration.py: the per-group input statistics, and the static nvfp4 input scale derived from
them, which must quantize an input as the simulated forward quantizes it under its own."""

import pytest
import torch

from halo.kernels.lowp import quantization
from halo.kernels.lowp.calibration import InputStatistics, stored_input_global_scale
from halo.kernels.lowp.quantization import E2M1_MAX, E4M3_MAX, FORMAT_BLOCK_SIZE, nvfp4_global_scale


def _offs(lengths: list[int]) -> torch.Tensor:
    return torch.tensor(lengths, dtype=torch.int32).cumsum(0).to(torch.int32)


def _per_group(x: torch.Tensor, lengths: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    amax, start = [], 0
    for length in lengths:
        amax.append(x[start : start + length].abs().max() if length else x.new_zeros(()))
        start += length
    return torch.stack(amax).float(), torch.tensor(lengths, dtype=torch.int64)


def test_grouped_statistics_are_each_groups_own():
    """An empty group in the middle and at the end, so a row cannot land in its neighbour's group."""
    torch.manual_seed(0)
    lengths = [3, 0, 5, 1, 0]
    x = torch.randn(sum(lengths), 32, dtype=torch.bfloat16)
    statistics = InputStatistics(len(lengths))
    statistics.observe(x, _offs(lengths))
    amax, rows = statistics.totals(torch.device("cpu"))
    want_amax, want_rows = _per_group(x, lengths)
    assert torch.equal(amax, want_amax)
    assert torch.equal(rows, want_rows)
    assert amax.dtype == torch.float32 and rows.dtype == torch.int64


def test_statistics_accumulate_by_max_and_sum():
    """Group 1 is in both calls and larger in the first, so a second call must not replace what the first left."""
    torch.manual_seed(1)
    first_lengths, second_lengths = [2, 4, 0], [0, 1, 3]
    first = 8 * torch.randn(6, 16, dtype=torch.bfloat16)
    second = torch.randn(4, 16, dtype=torch.bfloat16)
    statistics = InputStatistics(3)
    statistics.observe(first, _offs(first_lengths))
    statistics.observe(second, _offs(second_lengths))
    amax, rows = statistics.totals(torch.device("cpu"))
    first_amax, first_rows = _per_group(first, first_lengths)
    second_amax, second_rows = _per_group(second, second_lengths)
    assert first_amax[1] > second_amax[1]
    assert torch.equal(amax, torch.maximum(first_amax, second_amax))
    assert torch.equal(rows, first_rows + second_rows)


def test_a_dense_input_is_one_group_of_every_position():
    torch.manual_seed(2)
    x = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    statistics = InputStatistics(1)
    statistics.observe(x)
    amax, rows = statistics.totals(torch.device("cpu"))
    assert amax.tolist() == [x.abs().max().float().item()]
    assert rows.tolist() == [10]


def test_statistics_of_nothing_are_zeros():
    amax, rows = InputStatistics(4).totals(torch.device("cpu"))
    assert amax.tolist() == [0.0] * 4 and rows.tolist() == [0] * 4


@pytest.mark.parametrize("lengths", ([3, 2], [2, 2, 2, 1]), ids=("ends_short_of_the_rows", "one_group_too_many"))
def test_group_ends_that_do_not_cover_the_rows_raise(lengths):
    statistics = InputStatistics(3)
    with pytest.raises(ValueError, match="group ends"):
        statistics.observe(torch.ones(7, 16), _offs(lengths))


def test_the_stored_scale_is_the_reciprocal_of_the_quantizers_global_scale():
    amax = torch.tensor([0.37, 5.0, 41.0, 2688.0, 1e-3])
    stored = stored_input_global_scale("site", amax, torch.ones(5, dtype=torch.int64))
    assert torch.equal(stored, nvfp4_global_scale(amax).reciprocal())
    assert torch.equal(torch.log2(stored), torch.log2(stored).round()), "a stored scale must be a power of two"
    assert stored.dtype == torch.float32


def test_an_unreached_group_takes_the_largest_measured_scale():
    """Expert 1 received nothing and expert 3 only zeros: both read the scale of the layer's largest abs-max, which is
    also what an engine with one scale per layer uses; neither reads a placeholder."""
    amax = torch.tensor([3.0, 0.0, 700.0, 0.0])
    rows = torch.tensor([4, 0, 9, 2])
    stored = stored_input_global_scale("layer.down_proj", amax, rows)
    layer_scale = nvfp4_global_scale(torch.tensor(700.0)).reciprocal()
    assert stored[1] == layer_scale and stored[3] == layer_scale
    assert stored[0] == nvfp4_global_scale(torch.tensor(3.0)).reciprocal()
    assert stored[0] != stored[1], "the fill must not flatten the measured groups"
    assert not (stored == 1.0).any()


def test_a_site_nothing_reached_is_refused():
    with pytest.raises(ValueError, match="No calibration row reached 'layer.gate_proj'"):
        stored_input_global_scale("layer.gate_proj", torch.zeros(4), torch.zeros(4, dtype=torch.int64))


@pytest.mark.parametrize("bad", (float("inf"), float("nan")))
def test_a_non_finite_input_is_refused(bad):
    with pytest.raises(ValueError, match="non-finite input"):
        stored_input_global_scale("site", torch.tensor([1.0, bad]), torch.ones(2, dtype=torch.int64))


def test_an_abs_max_too_small_for_a_stored_scale_is_refused():
    """Its reciprocal overflows fp32, so no finite scale stands for it."""
    with pytest.raises(ValueError, match="overflows fp32"):
        stored_input_global_scale("site", torch.tensor([1e-37, 4.0]), torch.ones(2, dtype=torch.int64))


def _static_round_trip(x: torch.Tensor, stored_scale: torch.Tensor) -> torch.Tensor:
    """nvfp4 with a fixed global scale, as an engine quantizes an input under a calibrated ``input_global_scale``: the
    block scale is the block's abs-max over that global scale, in e4m3, and the codes are e2m1."""
    global_scale = stored_scale.reciprocal()
    blocks, *_ = quantization._as_blocks(x, -1, FORMAT_BLOCK_SIZE["nvfp4"])
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = (amax / E2M1_MAX / global_scale).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn).float()
    codes = quantization._e2m1_codes(blocks, scale * global_scale)
    magnitude = torch.tensor(quantization._E2M1_LEVELS)[(codes & 7).long()]
    values = torch.where((codes >> 3).bool(), -magnitude, magnitude)
    return (values * scale * global_scale).reshape(x.shape)


def _simulated_round_trip(x: torch.Tensor) -> torch.Tensor:
    return quantization._block_round_trip(x, "nvfp4", -1).float()


def _calibrated(amax: torch.Tensor) -> torch.Tensor:
    return stored_input_global_scale("site", amax.reshape(1), torch.ones(1, dtype=torch.int64))


@pytest.mark.parametrize("headroom", (1.0, 1.3, 2.0, 5.5, 64.0))
def test_static_and_simulated_scales_quantize_an_input_alike(headroom):
    """The simulated forward scales an input by its own abs-max, the engine by the calibrated one. Both global scales
    are powers of two, under which the e4m3 block scale rounds the same, so an input within the calibrated range
    quantizes bit for bit alike. A scale that is not a power of two rounds the block scales elsewhere."""
    torch.manual_seed(3)
    x = torch.randn(64, 256, dtype=torch.bfloat16).float()
    stored = _calibrated(x.abs().max() * headroom)
    assert torch.equal(_static_round_trip(x, stored), _simulated_round_trip(x))


def test_an_input_past_the_calibrated_range_clips():
    """The first exception: a token larger than anything calibration saw saturates its block scale at e4m3's max."""
    torch.manual_seed(4)
    x = torch.randn(64, 256, dtype=torch.bfloat16).float()
    stored = _calibrated(x.abs().max())
    larger = 8 * x
    static = _static_round_trip(larger, stored)
    assert not torch.equal(static, _simulated_round_trip(larger))
    assert static.abs().max() < larger.abs().max() / 2


def test_a_block_far_below_the_calibrated_range_loses_its_scale():
    """The second exception: under a much larger calibrated abs-max a block's scale falls below e4m3's normals and
    rounds, here all the way to zero."""
    torch.manual_seed(5)
    x = torch.randn(64, 256, dtype=torch.bfloat16).float()
    stored = _calibrated(x.abs().max() * 2.0**20)
    static = _static_round_trip(x, stored)
    assert not torch.equal(static, _simulated_round_trip(x))
    assert not static.any()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
