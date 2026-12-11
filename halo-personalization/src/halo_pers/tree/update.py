"""Leaf write. Their ``KD_LoRA_Tree`` picks the branch. This module writes the leaf.

``residual`` is merge(user) − merge(parent), then the energy gate.
``gd`` continues LoRA SFT from the parent (TreeLoRA ``train_one_task`` style).
``editor`` runs the small HF LoRA hypernetwork (same AdapterPatch slot).
``theta`` runs Weight Space Labs Theta on a seed LoRA (same slot): ``latent_edit``
optimizes Theta latents on the preference loss, ``roundtrip`` decodes the seed and
polishes it with SFT.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from halo_pers.tree.editor import export_editor_lora, load_editor_checkpoint
from halo_pers.tree.gd import GD_LR, GD_MAX_STEPS, GD_SEED, train_gd_leaf
from halo_pers.tree.theta_edit import (
    DEFAULT_EDIT_LR,
    DEFAULT_PRESCALE,
    THETA_LATENT_EDIT,
    THETA_LATENT_EDIT_GD_MATCHED,
    THETA_LATENT_RECIPES,
    export_theta_latent_edit,
)
from halo_pers.tree.theta_lora import (
    DEFAULT_PREFERRED_LR,
    DEFAULT_PREFERRED_PASSES,
    DEFAULT_PREFERRED_STEPS,
    DEFAULT_REFINE_STEPS,
    export_theta_lora,
)
from halo_pers.wsp.residual import energy_gate, export_residual_lora

RESIDUAL = "residual"
EDITOR = "editor"
THETA = "theta"
GD = "gd"
THETA_ROUNDTRIP = "roundtrip"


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
    max_steps: int = GD_MAX_STEPS
    lr: float = GD_LR
    seed: int = GD_SEED
    user: str | None = None
    editor_rule_type: str | None = None
    editor_description: str | None = None
    editor_repo: str | None = None
    editor_ckpt: str | None = None
    theta_repo: str | None = None
    theta_embed_model: str | None = None
    theta_description: str | None = None
    theta_device: str = "cuda"
    theta_recipe: str = THETA_LATENT_EDIT
    theta_prescale: float = DEFAULT_PRESCALE
    theta_edit_lr: float = DEFAULT_EDIT_LR
    theta_condition_on_description: bool = True
    theta_refine_steps: int = DEFAULT_REFINE_STEPS
    theta_preferred_steps: int = DEFAULT_PREFERRED_STEPS
    theta_preferred_passes: int = DEFAULT_PREFERRED_PASSES
    theta_preferred_lr: float = DEFAULT_PREFERRED_LR
    theta_merged_shared: str | None = None
    theta_train_data: str | None = None
    theta_train_on_completions_only: bool = False
    theta_gd_leaf_config: bool = False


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


def editor_writer(ctx: LeafContext) -> dict[str, Any]:
    """Predict a ΔA/ΔB leaf with the small HF LoRA hypernetwork."""
    if ctx.work_dir is None:
        raise ValueError("editor update_leaf needs work_dir")
    kwargs: dict[str, Any] = {
        "work_dir": ctx.work_dir,
        "base_model": ctx.base_model,
        "user": ctx.user,
        "rule_type": ctx.editor_rule_type,
        "description": ctx.editor_description,
    }
    if ctx.editor_repo:
        kwargs["editor_repo"] = ctx.editor_repo
    if ctx.editor_ckpt:
        # Local fine-tuned checkpoint path (state_dict+config), not a Hub repo file.
        kwargs["editor"] = load_editor_checkpoint(ctx.editor_ckpt)
    payload = export_editor_lora(**kwargs)
    return {
        "delta_lora": payload.get("adapter_out"),
        "energy": payload.get("energy"),
        "gate": payload.get("gate"),
    }


def theta_writer(ctx: LeafContext) -> dict[str, Any]:
    """Write a Theta leaf from a seed LoRA with the ``theta_recipe`` the context names."""
    if ctx.work_dir is None:
        raise ValueError("theta update_leaf needs work_dir")
    if ctx.user_adapter is None:
        raise ValueError("theta update_leaf needs user_adapter (seed LoRA dir)")
    train_data = ctx.theta_train_data or ctx.train_data
    if train_data is None and isinstance(ctx.task_batch, (str, Path)):
        train_data = str(ctx.task_batch)
    kwargs: dict[str, Any] = {
        "work_dir": ctx.work_dir,
        "seed_adapter": ctx.user_adapter,
        "base_model": ctx.base_model,
        "user": ctx.user,
        "device": ctx.theta_device,
    }
    if ctx.theta_repo:
        kwargs["theta_repo"] = ctx.theta_repo
    if ctx.theta_embed_model:
        kwargs["embed_model"] = ctx.theta_embed_model
    if ctx.theta_merged_shared:
        kwargs["merged_shared"] = ctx.theta_merged_shared
    if train_data:
        kwargs["train_data"] = train_data
    matched = ctx.theta_recipe == THETA_LATENT_EDIT_GD_MATCHED
    if ctx.theta_recipe in THETA_LATENT_RECIPES:
        payload = export_theta_latent_edit(
            **kwargs,
            prescale=ctx.theta_prescale,
            steps=ctx.theta_preferred_steps,
            lr=ctx.theta_edit_lr,
            seed=ctx.seed,
            train_on_completions_only=ctx.theta_train_on_completions_only or matched,
            gd_leaf_config=ctx.theta_gd_leaf_config or matched,
        )
    elif ctx.theta_recipe == THETA_ROUNDTRIP:
        payload = export_theta_lora(
            **kwargs,
            description=ctx.theta_description,
            condition_on_description=ctx.theta_condition_on_description,
            refine_steps=ctx.theta_refine_steps,
            preferred_steps=ctx.theta_preferred_steps,
            preferred_passes=ctx.theta_preferred_passes,
            preferred_lr=ctx.theta_preferred_lr,
        )
    else:
        known = (*THETA_LATENT_RECIPES, THETA_ROUNDTRIP)
        expected = ", ".join(repr(name) for name in known)
        raise ValueError(f"unknown theta_recipe {ctx.theta_recipe!r}; expected {expected}")
    return {
        "delta_lora": payload.get("adapter_out"),
        "energy": payload.get("energy"),
        "gate": payload.get("gate"),
    }


def _accepted_patch(method: str, raw: dict[str, Any], *, default_reason: str) -> AdapterPatch:
    gate = raw.get("gate") or {"ok": True, "reason": default_reason}
    return AdapterPatch(
        delta_lora=raw.get("delta_lora"),
        energy=raw.get("energy"),
        method=method,
        gate=gate,
        accepted=gate.get("ok") is True,
    )


def update_leaf(ctx: LeafContext, writer: LeafWriter | None = None) -> AdapterPatch:
    """Write one leaf. Residual uses the energy gate; GD/editor/theta accept their adapters."""
    if ctx.method == EDITOR:
        return _accepted_patch(EDITOR, (writer or editor_writer)(ctx), default_reason="editor_inferred")
    if ctx.method == THETA:
        return _accepted_patch(THETA, (writer or theta_writer)(ctx), default_reason="theta_decoded")
    if ctx.method == GD:
        return _accepted_patch(GD, (writer or gd_writer)(ctx), default_reason="gd_trained")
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
