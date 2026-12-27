"""halo/kernels/lowp/gptq.py: the Hessian accumulator and GPTQ's rounding. A diagonal Hessian spreads no error, so
GPTQ must give the format's own round-to-nearest bit for bit, nvfp4's gate and up under their shared global scale as
the export writes them; a correlated one must lower the layer-output error round-to-nearest leaves."""

import pytest
import torch

from halo.checkpoint.tools.lowp_export import _share_global_scale
from halo.kernels.lowp.gptq import GPTQ_FORMATS, GptqCodes, HessianAccumulator, gptq_round
from halo.kernels.lowp.quantization import (
    E2M1_LEVELS,
    E2M1_MAX,
    E4M3_MAX,
    FORMAT_BLOCK_SIZE,
    BlockScaledTensor,
    dequantize,
    e2m1_round,
    e8m0_scale,
    nvfp4_global_scale,
    quantize_mxfp4,
    quantize_nvfp4,
)

EXPERTS, HALF, COLUMNS = 3, 16, 256


def _weight(rows: int = 2 * HALF, seed: int = 0) -> torch.Tensor:
    """bf16 values in fp32, up three times gate so the pair's own nvfp4 global scales differ, and a few outliers so
    blocks have scales of their own."""
    torch.manual_seed(seed)
    weight = torch.randn(EXPERTS, rows, COLUMNS) * 0.05
    weight[:, HALF:] *= 3
    weight[:, ::7, ::31] *= 20
    return weight.bfloat16().float()


def _correlated_inputs(tokens: int = 512, seed: int = 1) -> torch.Tensor:
    torch.manual_seed(seed)
    mix = torch.randn(COLUMNS, COLUMNS) / COLUMNS**0.5 + torch.eye(COLUMNS)
    return torch.randn(EXPERTS, tokens, COLUMNS) @ mix


def _round_to_nearest(fmt: str, weight: torch.Tensor, partitions: tuple[int, ...]) -> list[list[BlockScaledTensor]]:
    """Each entry's partitions as the export writes them: the format's quantizer, and nvfp4's gate and up stepped to
    the larger of their global scales (``_share_global_scale``)."""
    out = []
    for entry in weight:
        parts, start = [], 0
        for rows in partitions:
            parts.append((quantize_mxfp4 if fmt == "mxfp4" else quantize_nvfp4)(entry[start : start + rows], axis=-1))
            start += rows
        if fmt == "nvfp4":
            shared = max((nvfp4_global_scale(entry[s : s + n].abs().amax()) for s, n in _spans(partitions)), key=float)
            parts = [_share_global_scale(part, shared)[0] for part in parts]
        out.append(parts)
    return out


def _spans(partitions):
    start = 0
    for rows in partitions:
        yield start, rows
        start += rows


def _partition(result: GptqCodes, entry: int, rows: slice) -> BlockScaledTensor:
    """Rows ``rows`` of batch entry ``entry`` as the format's quantizer returns a ``[rows, C]`` weight blocked along its
    last axis: codes packed two per byte, low nibble first."""
    code = result.codes[entry, rows]
    fmt = "mxfp4" if result.global_scale is None else "nvfp4"
    return BlockScaledTensor(
        (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8),
        result.scales[entry, rows],
        FORMAT_BLOCK_SIZE[fmt],
        axis=1,
        packed=True,
        pow2_scale=fmt == "mxfp4",
        global_scale=None if result.global_scale is None else result.global_scale[entry],
    )


def _same(a: BlockScaledTensor, b: BlockScaledTensor) -> bool:
    global_same = (a.global_scale is None) == (b.global_scale is None) and (
        a.global_scale is None or torch.equal(a.global_scale.float(), b.global_scale.float())
    )
    return (
        torch.equal(a.data, b.data)
        and torch.equal(a.scales.view(torch.uint8), b.scales.view(torch.uint8))
        and (a.block_size, a.axis, a.packed, a.pow2_scale) == (b.block_size, b.axis, b.packed, b.pow2_scale)
        and global_same
    )


@pytest.mark.parametrize("fmt", GPTQ_FORMATS)
def test_a_diagonal_hessian_rounds_to_nearest_bit_for_bit(fmt):
    weight = _weight()
    hessian = torch.diag_embed(torch.rand(EXPERTS, COLUMNS) + 0.5)
    partitions = (HALF, HALF)
    result = gptq_round(weight, hessian, fmt, partitions)
    nearest = _round_to_nearest(fmt, weight, partitions)
    for entry in range(EXPERTS):
        for part, (start, rows) in enumerate(_spans(partitions)):
            assert _same(_partition(result, entry, slice(start, start + rows)), nearest[entry][part]), (entry, part)


@pytest.mark.parametrize("fmt", GPTQ_FORMATS)
def test_the_clip_count_is_the_saturated_elements(fmt):
    """Under a diagonal Hessian the saturations are round-to-nearest's own: none for mxfp4, whose power-of-two scale
    rounds up, and the blocks whose e4m3 scale rounded down for nvfp4."""
    weight = _weight()
    hessian = torch.diag_embed(torch.ones(EXPERTS, COLUMNS))
    result = gptq_round(weight, hessian, fmt)
    block = FORMAT_BLOCK_SIZE[fmt]
    want = 0
    for entry in range(EXPERTS):
        q = (quantize_mxfp4 if fmt == "mxfp4" else quantize_nvfp4)(weight[entry], axis=-1)
        divisor = torch.exp2(q.scales.float() - 127) if fmt == "mxfp4" else q.scales.float() * q.global_scale
        want += int((weight[entry].abs() / divisor.repeat_interleave(block, -1) > E2M1_MAX).sum())
    assert result.clips == want
    assert (want == 0) == (fmt == "mxfp4")


@pytest.mark.parametrize("fmt", GPTQ_FORMATS)
def test_a_correlated_hessian_lowers_the_layer_output_error(fmt):
    weight = _weight()
    inputs = _correlated_inputs()
    hessian = inputs.transpose(1, 2) @ inputs
    partitions = (HALF, HALF)
    result = gptq_round(weight, hessian, fmt, partitions)
    nearest = _round_to_nearest(fmt, weight, partitions)
    for entry in range(EXPERTS):
        gptq = torch.cat(
            [dequantize(_partition(result, entry, slice(s, s + n))) for s, n in _spans(partitions)]
        ).float()
        rtn = torch.cat([dequantize(part) for part in nearest[entry]]).float()
        reference = inputs[entry] @ weight[entry].T
        gptq_error = (inputs[entry] @ gptq.T - reference).square().sum()
        rtn_error = (inputs[entry] @ rtn.T - reference).square().sum()
        assert gptq_error < 0.9 * rtn_error, (entry, gptq_error.item(), rtn_error.item())


@pytest.mark.parametrize("fmt", GPTQ_FORMATS)
def test_the_lazy_batch_does_not_change_the_codes(fmt):
    """Deferring the update of later columns is exact arithmetic reordered; fp32 rounding may flip a code at a tie."""
    weight = _weight()
    inputs = _correlated_inputs()
    hessian = inputs.transpose(1, 2) @ inputs
    wide = gptq_round(weight, hessian, fmt, lazy_columns=COLUMNS)
    narrow = gptq_round(weight, hessian, fmt, lazy_columns=FORMAT_BLOCK_SIZE["mxfp4"])
    assert (wide.codes == narrow.codes).float().mean() > 0.999
    assert (wide.scales.view(torch.uint8) == narrow.scales.view(torch.uint8)).float().mean() > 0.999


def _reference_gptq(weight, hessian, fmt, partitions, damping=0.01):
    """GPTQ one column at a time in fp64, written apart from ``gptq_round``: 1% of the mean diagonal added, each block's
    scale from the weights as updated when the block starts, nvfp4 rounded under each partition's own global scale and
    stored under the pair's larger one. Returns the codes."""
    work = weight.double().clone()
    batch, rows, columns = work.shape
    block = FORMAT_BLOCK_SIZE[fmt]
    levels = torch.tensor(E2M1_LEVELS, dtype=torch.float64)
    codes = torch.empty(work.shape, dtype=torch.uint8)
    own = shared = None
    if fmt == "nvfp4":
        own = torch.cat(
            [
                nvfp4_global_scale(weight[:, s : s + n].abs().amax(dim=(1, 2)))[:, None].expand(-1, n)
                for s, n in _spans(partitions)
            ],
            dim=1,
        ).double()
        shared = own.amax(dim=1, keepdim=True).expand_as(own)
    for entry in range(batch):
        h = hessian[entry].double().clone()
        h += damping * h.diagonal().mean() * torch.eye(columns, dtype=torch.float64)
        upper = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
        w = work[entry]
        for column in range(columns):
            if column % block == 0:
                amax = w[:, column : column + block].abs().amax(-1).float()
                if fmt == "mxfp4":
                    exponent, _ = e8m0_scale(amax, E2M1_MAX)
                    code_div = served_div = torch.exp2(exponent).double()
                else:
                    o, sh = own[entry].float(), shared[entry].float()
                    scale = (amax / E2M1_MAX / o).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn).float()
                    stepped = torch.where(o == sh, scale, (scale * (o / sh)).to(torch.float8_e4m3fn).float())
                    code_div, served_div = (scale * o).double(), (stepped * sh).double()
            code = e2m1_round((w[:, column] / code_div).float())
            served = levels[(code & 7).long()] * (1 - 2 * ((code >> 3) & 1).double()) * served_div
            codes[entry, :, column] = code
            error = (w[:, column] - served) / upper[column, column]
            w[:, column:] -= error[:, None] * upper[column, column:][None, :]
    return codes


@pytest.mark.parametrize("fmt", GPTQ_FORMATS)
def test_the_codes_are_an_fp64_one_column_gptqs(fmt):
    """Pins the damping and where each block's scale comes from, which the round-to-nearest and error tests do not:
    damping 0.1 agrees on about 64% of the codes, scales from the original weights on 69% to 94%."""
    weight = _weight()
    inputs = _correlated_inputs()
    hessian = inputs.transpose(1, 2) @ inputs
    partitions = (HALF, HALF)
    got = gptq_round(weight, hessian, fmt, partitions).codes
    want = _reference_gptq(weight, hessian, fmt, partitions)
    assert (got == want).float().mean() > 0.999


def test_the_accumulator_sums_each_groups_rows():
    torch.manual_seed(0)
    counts = (3, 0, 5)
    rows = torch.randn(sum(counts), 32, dtype=torch.bfloat16)
    offs = torch.tensor(counts).cumsum(0).to(torch.int32)
    accumulator = HessianAccumulator(3, 32)
    accumulator.observe(rows, offs)
    accumulator.observe(rows, offs)
    start = 0
    for group, count in enumerate(counts):
        block = rows[start : start + count].float()
        assert torch.allclose(accumulator.hessians[group], 2 * block.T @ block, rtol=1e-6, atol=1e-6), group
        start += count
    assert accumulator.tokens.tolist() == [6, 0, 10]
    dense = HessianAccumulator(1, 32)
    dense.observe(rows.reshape(2, 4, 32))
    assert torch.allclose(dense.hessians[0], rows.float().T @ rows.float(), rtol=1e-6, atol=1e-6)
    assert dense.tokens.tolist() == [8] and dense.nbytes() == 32 * 32 * 4


def test_the_accumulator_refuses_ends_that_do_not_cover_the_rows():
    accumulator = HessianAccumulator(2, 8)
    with pytest.raises(ValueError, match="must count one group each"):
        accumulator.observe(torch.randn(5, 8), torch.tensor([2, 4], dtype=torch.int32))
    with pytest.raises(ValueError, match="must count one group each"):
        accumulator.observe(torch.randn(4, 8), torch.tensor([4], dtype=torch.int32))
    with pytest.raises(ValueError, match="over 8 columns"):
        accumulator.observe(torch.randn(4, 16), torch.tensor([2, 4], dtype=torch.int32))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        ({"fmt": "mxfp8"}, "GPTQ rounds"),
        ({"partitions": (HALF, HALF + 1)}, "do not add up"),
        ({"lazy_columns": 24}, "multiples of the block"),
        ({"hessian": torch.full((EXPERTS, COLUMNS, COLUMNS), float("nan"))}, "not positive definite"),
        ({"weight": torch.full((EXPERTS, 2 * HALF, COLUMNS), float("inf"))}, "non-finite weight"),
        ({"hessian": torch.eye(COLUMNS)[None]}, "takes a"),
    ),
)
def test_what_gptq_cannot_round_is_refused(kwargs, message):
    given = {"weight": _weight(), "hessian": torch.diag_embed(torch.ones(EXPERTS, COLUMNS)), "fmt": "nvfp4"}
    given.update(kwargs)
    with pytest.raises(ValueError, match=message):
        gptq_round(given.pop("weight"), given.pop("hessian"), given.pop("fmt"), **given)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
