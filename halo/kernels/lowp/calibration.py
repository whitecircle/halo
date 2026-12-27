"""Calibration statistics for nvfp4's static input scale: the abs-max and row count of what a quantized GEMM received,
per expert, and the global scale an engine's W4A4 loads for it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from halo.kernels.lowp.quantization import nvfp4_global_scale

if TYPE_CHECKING:
    from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase


def expert_projection_attrs(layer: EPMoELayerBase) -> list[str]:
    """The ``weight_attr`` of each grouped projection ``layer`` computes, which ``set_expert_input_observer`` hands an
    observer: its 3-D expert weights, in the order its family declares them, which every rank lists alike, whatever
    tokens it receives. A bias is 2-D."""
    adapters = {name for name, _ in layer.expert_lora_named_params()}
    return [name for name, param in layer.expert_named_params() if param.ndim == 3 and name not in adapters]


class InputStatistics:
    """Running abs-max and row count of one projection's inputs, per group: a local expert of a grouped GEMM, or the
    single group of a dense linear. Kept on the device of the first input."""

    def __init__(self, groups: int):
        self.groups = groups
        self.amax: torch.Tensor | None = None
        self.rows: torch.Tensor | None = None

    @torch.no_grad()
    def observe(self, x: torch.Tensor, offs: torch.Tensor | None = None) -> None:
        """Fold ``x`` in, its last axis the contraction. ``offs`` are the int32 group ends of rows sorted by group, one
        per group; without them every row belongs to the one group."""
        row_amax = x.detach().abs().amax(dim=-1).reshape(-1).float()
        if self.amax is None:
            self.amax = torch.zeros(self.groups, dtype=torch.float32, device=row_amax.device)
            self.rows = torch.zeros(self.groups, dtype=torch.int64, device=row_amax.device)
        if offs is None:
            group = torch.zeros(row_amax.numel(), dtype=torch.int64, device=row_amax.device)
        else:
            if offs.numel() != self.groups or (row_amax.numel() and int(offs[-1]) != row_amax.numel()):
                raise ValueError(
                    f"InputStatistics over {self.groups} groups was handed {offs.numel()} group ends closing at row "
                    f"{int(offs[-1]) if offs.numel() else 0} for {row_amax.numel()} rows: the ends must count one "
                    f"group each and cover every row."
                )
            # Row t belongs to the first group whose end lies past it.
            group = torch.bucketize(torch.arange(row_amax.numel(), device=offs.device), offs.long(), right=True)
        self.amax.scatter_reduce_(0, group, row_amax, "amax", include_self=True)
        self.rows += torch.bincount(group, minlength=self.groups)

    def totals(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """``(amax, rows)`` on ``device``; zeros for a projection that received nothing."""
        if self.amax is None:
            return (
                torch.zeros(self.groups, dtype=torch.float32, device=device),
                torch.zeros(self.groups, dtype=torch.int64, device=device),
            )
        return self.amax.to(device), self.rows.to(device)


def measured_groups(amax: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Which groups have an input range to scale by: a row reached them and not every input was zero."""
    return (rows > 0) & (amax > 0)


def stored_input_global_scale(name: str, amax: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """The ``input_global_scale`` of each group of ``name``, as compressed-tensors stores nvfp4's: the reciprocal of
    :func:`nvfp4_global_scale` of the group's calibrated abs-max, a power of two like a weight's, so an input no larger
    than the calibrated one quantizes under it as the simulated forward quantizes it under its own. A group no row
    reached, or whose rows were all zero, takes the scale of the largest abs-max among ``name``'s groups, the one value
    an engine with a single scale per layer reads; a placeholder would stand for an input range nothing measured.
    Computed on the CPU whatever device observed, so every layout writes the same values."""
    amax, rows = amax.detach().float().cpu(), rows.detach().cpu()
    if not torch.isfinite(amax).all():
        raise ValueError(
            f"{name!r} received a non-finite input during calibration (abs-max {amax.max().item()}), so no static "
            f"scale stands for it. The checkpoint or the rows produce inf/NaN activations in bf16."
        )
    measured = measured_groups(amax, rows)
    if not measured.any():
        raise ValueError(
            f"No calibration row reached {name!r} with a nonzero input ({int(rows.sum())} rows over {amax.numel()} "
            f"groups), so it has no input range to scale by. Calibrate on more rows, or on rows that route there."
        )
    layer_amax = amax[measured].max()
    stored = nvfp4_global_scale(torch.where(measured, amax, layer_amax)).reciprocal()
    if not torch.isfinite(stored).all():
        raise ValueError(
            f"{name!r}'s calibrated input abs-max ({amax[measured].min().item():.3e} at its smallest) is below the "
            f"range an nvfp4 global scale can store: its reciprocal overflows fp32."
        )
    return stored
