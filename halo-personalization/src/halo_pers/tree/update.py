"""Leaf write. Their ``KD_LoRA_Tree`` picks the branch. This module writes the leaf.

``residual`` is merge(user) − merge(parent), then the energy gate.
``gd`` continues LoRA SFT from the parent (TreeLoRA ``train_one_task`` style).
``editor`` is refused until a locked GD baseline exists.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from halo_pers.tree.gd import train_gd_leaf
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
    train_data: str | None = None
    max_steps: int = 320
    lr: float = 1e-4
    seed: int = 31


@dataclass(frozen=True)
class AdapterPatch:
    delta_lora: str | None
    energy: dict[str, Any] | None
    method: str
    gate: dict[str, Any]
    accepted: bool


LeafWriter = Callable[[LeafContext], dict[str, Any]]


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


def gd_writer(ctx: LeafContext) -> dict[str, Any]:
    """Train a GD leaf from the parent adapter on ``train_data`` (or ``task_batch`` path)."""
    if not ctx.parent_adapters:
        raise ValueError("gd update_leaf needs a parent adapter on the chosen branch")
    if ctx.work_dir is None:
        raise ValueError("gd update_leaf needs work_dir")
    data = ctx.train_data
    if data is None and isinstance(ctx.task_batch, (str, Path)):
        data = str(ctx.task_batch)
    if data is None:
        raise ValueError("gd update_leaf needs train_data or a path task_batch")
    out = Path(ctx.work_dir) / "gd_leaf"
    leaf = train_gd_leaf(
        base_model=ctx.base_model,
        parent_adapter=ctx.parent_adapters[-1],
        train_data=data,
        out_dir=out,
        max_steps=ctx.max_steps,
        lr=ctx.lr,
        seed=ctx.seed,
    )
    # GD leaves are accepted by construction; residual energy is optional elsewhere.
    gate = {"ok": True, "rank": None, "min_kept": None, "kept": None, "reason": "gd_trained"}
    return {"delta_lora": str(leaf), "energy": None, "gate": gate}


def update_leaf(ctx: LeafContext, writer: LeafWriter | None = None) -> AdapterPatch:
    """Write one leaf. Residual uses the energy gate; GD accepts the trained adapter."""
    if ctx.method == EDITOR:
        raise NotImplementedError(
            f"update_leaf method {EDITOR!r} waits on a locked GD baseline; "
            f"supported methods are {RESIDUAL!r} and {GD!r}"
        )
    if ctx.method == GD:
        raw = (writer or gd_writer)(ctx)
        gate = raw.get("gate") or {"ok": True, "reason": "gd_trained"}
        return AdapterPatch(
            delta_lora=raw.get("delta_lora"),
            energy=raw.get("energy"),
            method=GD,
            gate=gate,
            accepted=gate.get("ok") is True,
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
