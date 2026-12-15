"""GPTQ rounding (arXiv:2210.17323) for the block-scaled fp4 formats: the Hessian ``sum x^T x`` of a projection's
inputs per group, and codes chosen column by column along the contraction axis, each column's rounding error spread
over the columns after it. Blocks, scales and codes follow :mod:`halo.kernels.lowp.quantization`, so a diagonal
Hessian, which spreads nothing, gives round-to-nearest bit for bit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import torch

from halo.kernels.lowp.quantization import (
    E2M1_LEVELS,
    E2M1_MAX,
    E4M3_MAX,
    FORMAT_BLOCK_SIZE,
    BlockScaledTensor,
    e2m1_codes,
    e2m1_round,
    e8m0_scale,
    nvfp4_global_scale,
)

GptqFormat = Literal["mxfp4", "nvfp4"]
GPTQ_FORMATS: tuple[GptqFormat, ...] = get_args(GptqFormat)
# Added to the Hessian's diagonal, as a fraction of its mean, before the Cholesky; raised tenfold while it fails.
GPTQ_DAMPING = 0.01
_DAMPING_ATTEMPTS = 6
# Columns rounded between two updates of the rest of the weight ("lazy batch"); a multiple of every block size, so
# a block starts inside the batch that rounds it.
GPTQ_LAZY_COLUMNS = 128


class HessianAccumulator:
    """Running ``sum x^T x`` (fp32) and token count of one projection's inputs, per group: a local expert of a grouped
    GEMM, or the single group of a dense linear. Allocated on the device of the first input."""

    def __init__(self, groups: int, columns: int):
        self.groups, self.columns = groups, columns
        self.hessians: torch.Tensor | None = None
        self.tokens = torch.zeros(groups, dtype=torch.int64)

    @torch.no_grad()
    def observe(self, x: torch.Tensor, offs: torch.Tensor | None = None) -> None:
        """Fold ``x`` in, its last axis the contraction. ``offs`` are the int32 group ends of rows sorted by group, one
        per group; without them every row belongs to the one group."""
        rows = x.detach().reshape(-1, x.shape[-1])
        if rows.shape[1] != self.columns:
            raise ValueError(f"HessianAccumulator over {self.columns} columns was handed rows of {rows.shape[1]}.")
        if self.hessians is None:
            self.hessians = torch.zeros(self.groups, self.columns, self.columns, dtype=torch.float32, device=x.device)
        if offs is None:
            ends = [rows.shape[0]]
        else:
            ends = offs.tolist()
            if len(ends) != self.groups or (rows.shape[0] and ends[-1] != rows.shape[0]):
                raise ValueError(
                    f"HessianAccumulator over {self.groups} groups was handed {len(ends)} group ends closing at row "
                    f"{ends[-1] if ends else 0} for {rows.shape[0]} rows: the ends must count one group each and "
                    f"cover every row."
                )
        start = 0
        for group, end in enumerate(ends):
            if end > start:
                block = rows[start:end].float()
                self.hessians[group].addmm_(block.T, block)
                self.tokens[group] += end - start
            start = end

    def nbytes(self) -> int:
        return self.groups * self.columns * self.columns * 4


@dataclass(frozen=True)
class GptqCodes:
    """GPTQ's rounding of a ``[B, R, C]`` weight, C the contraction axis: unpacked e2m1 ``codes`` (``sign << 3 |
    level``), one ``scales`` entry per block of C as the format stores it (an e8m0 biased exponent for mxfp4, the
    served e4m3 scale for nvfp4), nvfp4's per-entry ``global_scale`` multiplier ``[B]`` (None for mxfp4), and the
    elements whose rounding saturated at e2m1's largest magnitude."""

    codes: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor | None
    clips: int

    def partition(self, entry: int, rows: slice) -> BlockScaledTensor:
        """Rows ``rows`` of batch entry ``entry`` as the :class:`BlockScaledTensor` the format's quantizer returns for a
        ``[rows, C]`` weight blocked along its last axis: codes packed two per byte, low nibble first."""
        code = self.codes[entry, rows]
        packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
        global_scale = None if self.global_scale is None else self.global_scale[entry].reshape(()).clone()
        fmt = "mxfp4" if global_scale is None else "nvfp4"
        return BlockScaledTensor(
            packed.contiguous(),
            self.scales[entry, rows].contiguous(),
            FORMAT_BLOCK_SIZE[fmt],
            axis=1,
            packed=True,
            pow2_scale=fmt == "mxfp4",
            global_scale=global_scale,
        )


def _code_values(codes: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    return levels[(codes & 7).long()] * (1 - 2 * ((codes >> 3) & 1).float())


class _BlockGrid:
    """One block column's scales, as the format's quantizer derives them from the block's abs-max: the codes'
    ``code_div`` and stored ``scale``, and the ``served_div`` the stored scale decodes with. nvfp4 takes each row's own
    global scale for the codes, then re-expresses the scale under the shared one, as the export does for a merged
    layer's partitions."""

    def __init__(
        self, fmt: str, amax: torch.Tensor, own: torch.Tensor | None, shared: torch.Tensor | None, levels: torch.Tensor
    ):
        self.levels = levels
        if fmt == "mxfp4":
            exponent, self.scale = e8m0_scale(amax, E2M1_MAX)
            self.down = torch.exp2(-exponent)
            self.served_div = torch.exp2(exponent)
            self.code_div = None
            return
        scale = (amax / E2M1_MAX / own.masked_fill(own == 0, 1.0)).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
        self.code_div = scale.float() * own
        stepped = (scale.float() * (own / shared)).to(torch.float8_e4m3fn)
        self.scale = torch.where(own == shared, scale.float(), stepped.float()).to(torch.float8_e4m3fn)
        self.served_div = self.scale.float() * shared
        self.down = None

    def round(self, column: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(codes, served values, saturated mask)`` of one column."""
        if self.down is not None:
            scaled = column * self.down
            codes = e2m1_round(scaled)
        else:
            divisor = self.code_div.masked_fill(self.code_div == 0, 1.0)
            scaled = column / divisor
            codes = e2m1_codes(column, self.code_div)
        return codes, _code_values(codes, self.levels) * self.served_div, scaled.abs() > E2M1_MAX


def _global_scales(weight: torch.Tensor, partitions: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """``(own, shared)`` nvfp4 global scales per row ``[B, R]``: each partition's own, from its abs-max as
    :func:`nvfp4_global_scale` gives a tensor of its own, and the largest of a batch entry's partitions."""
    own = torch.empty(weight.shape[:2], dtype=torch.float32, device=weight.device)
    start = 0
    for rows in partitions:
        own[:, start : start + rows] = nvfp4_global_scale(weight[:, start : start + rows].abs().amax(dim=(1, 2)))[
            :, None
        ]
        start += rows
    return own, own.amax(dim=1, keepdim=True).expand_as(own)


def _inverse_cholesky(hessian: torch.Tensor, damping: float) -> torch.Tensor:
    """The upper Cholesky factor of each damped ``H^-1`` ``[B, C, C]``. An input column no row reached (zero
    diagonal) is regularized to 1, so its weights round to nearest and pass no error on; reference GPTQ zeroes them."""
    hessian = hessian.clone()
    diagonal = torch.diagonal(hessian, dim1=1, dim2=2)
    diagonal[diagonal == 0] = 1.0
    for attempt in range(_DAMPING_ATTEMPTS):
        damped = hessian.clone()
        damped_diagonal = torch.diagonal(damped, dim1=1, dim2=2)
        damped_diagonal += (damping * 10**attempt * damped_diagonal.mean(-1))[:, None]
        lower, info = torch.linalg.cholesky_ex(damped)
        if not info.any():
            return torch.linalg.cholesky(torch.cholesky_inverse(lower), upper=True)
    raise ValueError(
        f"A Hessian is not positive definite under any damping up to {damping * 10 ** (_DAMPING_ATTEMPTS - 1):g} of its "
        f"mean diagonal: its inputs hold non-finite values."
    )


@torch.no_grad()
def gptq_round(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    fmt: str,
    partitions: tuple[int, ...] | None = None,
    *,
    damping: float = GPTQ_DAMPING,
    lazy_columns: int = GPTQ_LAZY_COLUMNS,
) -> GptqCodes:
    """GPTQ's codes for ``weight`` ``[B, R, C]`` under ``hessian`` ``[B, C, C]``, both on one device, columns in order.
    Each block's scale comes from the weights as updated when GPTQ reaches the block's first column. ``partitions`` are
    the row counts of the separate tensors ``R`` stacks (a GLU's gate and up): nvfp4 takes each one's own global scale,
    from its original weights, and writes the block scales under the largest of them, as the compressed-tensors export
    writes a merged layer. The weight is rounded at fp32; pass the compute-dtype copy the export would quantize."""
    if fmt not in GPTQ_FORMATS:
        raise ValueError(f"GPTQ rounds {', '.join(GPTQ_FORMATS)}, not {fmt!r}.")
    batch, rows, columns = weight.shape
    block = FORMAT_BLOCK_SIZE[fmt]
    if columns % block or lazy_columns % block:
        raise ValueError(
            f"GPTQ blocks the {columns}-column contraction axis by {block} in lazy batches of {lazy_columns}: both must "
            f"be multiples of the block."
        )
    if hessian.shape != (batch, columns, columns):
        raise ValueError(f"A [{batch}, {rows}, {columns}] weight takes a [{batch}, {columns}, {columns}] Hessian.")
    partitions = partitions or (rows,)
    if sum(partitions) != rows:
        raise ValueError(f"Partitions {partitions} do not add up to the weight's {rows} rows.")
    work = weight.float().clone()
    if not torch.isfinite(work).all():
        raise ValueError("GPTQ was handed a non-finite weight; the checkpoint holds inf/NaN.")
    own, shared = _global_scales(work, partitions) if fmt == "nvfp4" else (None, None)
    upper = _inverse_cholesky(hessian.float(), damping)
    codes = torch.empty(work.shape, dtype=torch.uint8, device=work.device)
    scale_dtype = torch.uint8 if fmt == "mxfp4" else torch.float8_e4m3fn
    scales = torch.empty(batch, rows, columns // block, dtype=scale_dtype, device=work.device)
    clips = torch.zeros((), dtype=torch.int64, device=work.device)
    grid = None
    levels = torch.tensor(E2M1_LEVELS, dtype=torch.float32, device=work.device)
    for start in range(0, columns, lazy_columns):
        end = min(start + lazy_columns, columns)
        pending = work[:, :, start:end].clone()
        errors = torch.empty_like(pending)
        factor = upper[:, start:end, start:end]
        for offset in range(end - start):
            column = start + offset
            if column % block == 0:
                amax = pending[:, :, offset : offset + block].abs().amax(-1)
                grid = _BlockGrid(fmt, amax, own, shared, levels)
                scales[:, :, column // block] = grid.scale
            code, served, saturated = grid.round(pending[:, :, offset])
            codes[:, :, column] = code
            clips += saturated.sum()
            error = (pending[:, :, offset] - served) / factor[:, offset, offset][:, None]
            pending[:, :, offset:] -= error[:, :, None] * factor[:, offset, offset:][:, None, :]
            errors[:, :, offset] = error
        if end < columns:
            work[:, :, end:] -= torch.bmm(errors, upper[:, start:end, end:])
    global_scale = None if shared is None else shared[:, 0].contiguous()
    return GptqCodes(codes, scales, global_scale, int(clips))
