"""Leaf write. Their ``KD_LoRA_Tree`` picks the branch. This module writes the leaf.

``residual`` is merge(user) − merge(parent), then the energy gate. ``editor`` and
``gd`` are refused until a locked residual compare has been run.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from halo_pers.wsp.residual import energy_gate, export_residual_lora

RESIDUAL = "residual"
EDITOR = "editor"
GD = "gd"


@dataclass(frozen=True)
class LeafContext:
    branch_path: tuple[str, ...]
    parent_adapters: tuple[str, ...]
    task_batch: Any
    base_model: str
    method: str = RESIDUAL
    user_adapter: str | None = None
    work_dir: str | None = None
    rank: int = 8
    gate_rank: int = 16
    min_kept: float = 0.70


@dataclass(frozen=True)
class AdapterPatch:
    delta_lora: str | None
    energy: dict[str, Any] | None
    method: str
    gate: dict[str, Any]
    accepted: bool


ResidualWriter = Callable[[LeafContext], dict[str, Any]]


def residual_writer(ctx: LeafContext) -> dict[str, Any]:
    """Parent is the adapter on the picked branch. User is the leaf being written."""
    if not ctx.parent_adapters:
        raise ValueError("residual update_leaf needs a parent adapter on the chosen branch")
    if ctx.user_adapter is None or ctx.work_dir is None:
        raise ValueError("residual update_leaf needs user_adapter and work_dir")
    payload = export_residual_lora(
        base_model=ctx.base_model,
        shared_adapter=ctx.parent_adapters[-1],
        user_adapter=ctx.user_adapter,
        work_dir=ctx.work_dir,
        rank=ctx.rank,
        min_kept_at=ctx.min_kept,
        gate_rank=ctx.gate_rank,
    )
    energy = {
        "kept_weighted_at": payload.get("kept_weighted_at") or {},
        "kept_weighted": payload.get("kept_weighted"),
        "delta_norm": payload.get("delta_norm"),
        "verdict": payload.get("verdict"),
    }
    return {"delta_lora": payload.get("adapter_out"), "energy": energy, "gate": payload.get("gate")}


def update_leaf(ctx: LeafContext, writer: ResidualWriter | None = None) -> AdapterPatch:
    """Write one leaf. Returns the patch and whether the energy gate accepted it."""
    if ctx.method in (EDITOR, GD):
        raise NotImplementedError(
            f"update_leaf method {ctx.method!r} waits on a locked residual compare; "
            f"the method that runs is {RESIDUAL!r}"
        )
    if ctx.method != RESIDUAL:
        raise ValueError(f"unknown update_leaf method {ctx.method!r}")
    raw = (writer or residual_writer)(ctx)
    energy = raw.get("energy")
    gate = raw.get("gate")
    if gate is None:
        gate = energy_gate(energy or {}, rank=ctx.gate_rank, min_kept=ctx.min_kept)
    return AdapterPatch(
        delta_lora=raw.get("delta_lora"),
        energy=energy,
        method=RESIDUAL,
        gate=gate,
        accepted=gate.get("ok") is True,
    )
