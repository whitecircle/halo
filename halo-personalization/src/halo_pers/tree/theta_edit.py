"""Theta latent edit: Adam on Theta latents against the GD leaf's preference SFT loss.

Weight Space Labs' editing recipe: ``w = seed + (dec(z) − dec(z0)) / K`` with
``z0 = enc(K · seed)``, so the seed is never round-tripped and step 0 is exact.
``K`` lifts LoRA factors (std ~0.006) to the weight scale Theta was trained on.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from halo_pers.tree.editor import DEFAULT_BASE_MODEL
from halo_pers.tree.gd import (
    GD_LORA_ALPHA,
    GD_LORA_DROPOUT,
    GD_LR,
    GD_MAX_LENGTH,
    GD_MAX_STEPS,
    GD_SEED,
    GD_WARMUP_STEPS,
)
from halo_pers.tree.sft_edit import edit_energy_bands, optimize_edit, seed_similarity
from halo_pers.tree.theta_lora import (
    DEFAULT_LAPE_EMBED_MODEL,
    DEFAULT_REFINE_STEPS,
    DEFAULT_THETA_REPO,
    AdapterWeightModule,
    build_lape,
    load_adapter_config,
    load_adapter_state,
    pack_state_for_theta,
    packing_report,
    refine_latents,
    unpack_state_from_theta,
    write_theta_adapter,
)

THETA_LATENT_EDIT = "latent_edit"
# Same latent parameterization as ``latent_edit`` with GD leaf SFT loss and PEFT hyperparams.
THETA_LATENT_EDIT_GD_MATCHED = "latent_edit_gd_matched"
THETA_LATENT_RECIPES = (THETA_LATENT_EDIT, THETA_LATENT_EDIT_GD_MATCHED)
DEFAULT_PRESCALE = 10.0
# ``LATENT_LR`` in WSL's train.ipynb for theta-200M.
DEFAULT_EDIT_LR = 0.03
DEFAULT_EDIT_STEPS = GD_MAX_STEPS


class ThetaLatentDecoder:
    """Frozen Theta as a differentiable map ``z → dec(z) / K`` in PEFT layout, with ``z0 = enc(K · seed)``."""

    def __init__(
        self,
        pipeline: Any,
        seed_state: dict[str, torch.Tensor],
        *,
        lape: dict[str, torch.Tensor],
        prescale: float,
        batch_size: int,
    ):
        if prescale <= 0:
            raise ValueError(f"prescale must be positive, got {prescale}")
        self.pipeline = pipeline
        self.prescale = prescale
        self.batch_size = batch_size
        self.lape = lape
        self.packed, self.transposed = pack_state_for_theta({k: v.float() * prescale for k, v in seed_state.items()})
        missing = sorted(set(self.packed) - set(lape))
        if missing:
            raise ValueError(f"LAPE missing packed keys {missing[:3]}; build it with build_lape on the packed seed")
        pipeline.model.requires_grad_(False)
        self.windows = pipeline.prepare_state(self.packed, lape)
        self.positions = torch.stack([w.pos for w in self.windows])
        self.signals = {name: torch.stack([w.signals[name] for w in self.windows]) for name in self.windows[0].signals}
        encoded = pipeline.encode(AdapterWeightModule(self.packed), lape=lape, batch_size=batch_size)
        self.z0 = torch.stack(encoded.latents).float().clone()
        with torch.no_grad():
            self.base = self.decode(self.z0)

    def decode(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """``dec(z) / K`` unpacked to PEFT shapes; differentiable in ``z``."""
        from theta.windowing import Window, to_state_dict  # noqa: PLC0415

        tokens = self.pipeline.model.decode(z, self.positions, signals=self.signals, batch_size=z.shape[0])
        packed = to_state_dict(
            [Window(t, w.mask, w.pos) for t, w in zip(tokens, self.windows, strict=True)],
            self.packed,
            self.pipeline.tokenizer,
        )
        return {k: v / self.prescale for k, v in unpack_state_from_theta(packed, self.transposed).items()}

    def delta(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """``(dec(z) − dec(z0)) / K``; exactly zero at ``z0`` on a deterministic decode."""
        decoded = self.decode(z)
        return {k: decoded[k] - self.base[k] for k in decoded}

    def reconstruction(self, refine_steps: int) -> dict[str, torch.Tensor]:
        """``dec(enc(K · seed)) / K`` after ``refine_steps`` recon-MSE latent refine steps."""
        from theta import EncodedModel  # noqa: PLC0415

        if refine_steps <= 0:
            return {k: v.detach().clone() for k, v in self.base.items()}
        encoded = EncodedModel(latents=list(self.z0.unbind(0)), state_dict=self.packed)
        refined = refine_latents(
            self.pipeline,
            encoded,
            lape=self.lape,
            description=None,
            steps=refine_steps,
            windows_per_batch=self.batch_size,
        )
        device = next(self.pipeline.model.parameters()).device
        with torch.no_grad():
            return self.decode(torch.stack(refined.latents).to(device))


def latent_shell_report(z: torch.Tensor) -> dict[str, float]:
    """Token L2 against ``sqrt(dim)``, the shell a unit-RMS code sits on."""
    flat = z.detach().float().reshape(-1, z.shape[-1])
    norms = flat.norm(dim=-1)
    radius = float(flat.shape[-1]) ** 0.5
    rel = (norms - radius).abs() / radius
    return {
        "radius": radius,
        "norm_mean": float(norms.mean()),
        "norm_max": float(norms.max()),
        "norm_min": float(norms.min()),
        "max_rel_dev": float(rel.max()),
        "frac_off_shell": float((rel > 0.01).float().mean()),
    }


def _shell_pair(z0: torch.Tensor, z: torch.Tensor) -> dict[str, Any]:
    start = latent_shell_report(z0)
    end = latent_shell_report(z)
    return {
        "z0": start,
        "z": end,
        "left_shell": end["max_rel_dev"] > start["max_rel_dev"] + 0.02
        or end["frac_off_shell"] > start["frac_off_shell"] + 0.01,
    }


def export_theta_latent_edit(
    *,
    work_dir: Path | str,
    seed_adapter: Path | str,
    merged_shared: Path | str | None = None,
    train_data: Path | str | None = None,
    user: str | None = None,
    base_model: str = DEFAULT_BASE_MODEL,
    theta_repo: str = DEFAULT_THETA_REPO,
    embed_model: str = DEFAULT_LAPE_EMBED_MODEL,
    prescale: float = DEFAULT_PRESCALE,
    steps: int = DEFAULT_EDIT_STEPS,
    lr: float = DEFAULT_EDIT_LR,
    seed: int = GD_SEED,
    device: str = "cuda",
    batch_size: int = 16,
    train_on_completions_only: bool = False,
    gd_leaf_config: bool = False,
    loss_kind: str = "sft",
    kl_beta: float = 0.0,
    train_meta: Path | str | None = None,
) -> dict[str, Any]:
    """Write ``seed + (dec(z) − dec(z0)) / K`` after ``steps`` latent-edit steps as a PEFT leaf.

    Unconditional decode (no description). Also records the prescaled reconstruction
    ``dec(enc(K · seed)) / K`` with 0 and ``DEFAULT_REFINE_STEPS`` refine steps, and
    whether the written adapter equals the seed (it must at ``steps == 0``).
    ``loss_kind="dpo"`` steps ``z`` on the labeled letter pair and skips the refine loop.
    """
    from theta import WeightSpacePipeline  # noqa: PLC0415

    if steps > 0 and (merged_shared is None or train_data is None):
        raise ValueError("export_theta_latent_edit with steps > 0 needs merged_shared= and train_data=")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Theta latent edit requires CUDA (no local GPU); run on Modal")

    seed_dir = Path(seed_adapter)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = work / "theta_leaf"
    seed_state = load_adapter_state(seed_dir)
    adapter_config = load_adapter_config(seed_dir)
    if base_model:
        adapter_config = {**adapter_config, "base_model_name_or_path": base_model}
    if gd_leaf_config:
        adapter_config = {**adapter_config, "lora_alpha": GD_LORA_ALPHA, "lora_dropout": GD_LORA_DROPOUT}
    if loss_kind == "dpo":
        adapter_config = {**adapter_config, "lora_dropout": 0.0}

    packed, transposed = pack_state_for_theta(seed_state)
    lape = build_lape(packed, embed_model=embed_model)
    pipeline = WeightSpacePipeline.from_pretrained(theta_repo).to(device)
    decoder = ThetaLatentDecoder(pipeline, seed_state, lape=lape, prescale=prescale, batch_size=batch_size)
    refine_steps = (0,) if loss_kind == "dpo" else (0, DEFAULT_REFINE_STEPS)
    reconstruction = {
        f"refine_{n}": seed_similarity(seed_state, decoder.reconstruction(n), adapter_config) for n in refine_steps
    }

    z, loss_log = decoder.z0, []
    if steps > 0:
        assert merged_shared is not None and train_data is not None
        z = torch.nn.Parameter(decoder.z0.clone().to(device))
        loss_log = optimize_edit(
            [z],
            lambda: decoder.delta(z),
            seed_state,
            adapter_config=adapter_config,
            seed_adapter=seed_dir,
            merged_shared=merged_shared,
            train_data=train_data,
            steps=steps,
            lr=lr,
            seed=seed,
            device=device,
            train_on_completions_only=train_on_completions_only,
            log_extra=lambda: {"z_shift_rel": float((z - decoder.z0.to(device)).norm() / decoder.z0.norm())},
            loss_kind=loss_kind,
            kl_beta=kl_beta,
            train_meta=train_meta,
            user=user,
        )
        z = z.detach()
    shell = _shell_pair(decoder.z0, z) if loss_kind == "dpo" else None
    with torch.no_grad():
        delta = decoder.delta(z)
    edited = {k: (seed_state[k].float() + delta[k].cpu()).to(seed_state[k].dtype) for k in seed_state}
    pipeline.model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    write_theta_adapter(edited, out_dir=out, adapter_config=adapter_config, overwrite=True)
    similarity = seed_similarity(seed_state, edited, adapter_config)
    max_abs_diff = max(float((edited[k].float() - seed_state[k].float()).abs().max()) for k in seed_state)
    equals_seed = all(torch.equal(edited[k], seed_state[k]) for k in seed_state)
    energy = {
        "delta_norm": similarity["product_norm"],
        "factor_norm": similarity["factor_norm"],
        "verdict": "theta",
        "kept_weighted": None,
        "kept_weighted_at": {},
        "rel_frobenius_vs_seed": similarity["factor_rel_frobenius"],
        "cosine_vs_seed": similarity["factor_cosine"],
        "product_cosine_vs_seed": similarity["product_cosine"],
    }
    if loss_kind == "dpo":
        recipe = "latent_edit_dpo"
    elif train_on_completions_only or gd_leaf_config:
        recipe = THETA_LATENT_EDIT_GD_MATCHED
    else:
        recipe = THETA_LATENT_EDIT
    payload = {
        "kind": "theta",
        "method": "theta",
        "recipe": recipe,
        "train_on_completions_only": train_on_completions_only,
        "gd_leaf_config": gd_leaf_config,
        "base_model": base_model,
        "theta_repo": theta_repo,
        "embed_model": embed_model,
        "description": None,
        "prescale": prescale,
        "steps": steps,
        "lr": lr,
        "warmup_steps": GD_WARMUP_STEPS,
        "max_length": GD_MAX_LENGTH,
        "gd_lr_reference": GD_LR,
        "seed": seed,
        "user": user,
        "seed_adapter": str(seed_dir),
        "merged_shared": str(merged_shared) if merged_shared else None,
        "train_data": str(train_data) if train_data else None,
        "adapter_out": str(out),
        "packing": packing_report(seed_state, packed, transposed),
        "n_windows": int(decoder.z0.shape[0]),
        "reconstruction": reconstruction,
        "similarity_vs_seed": similarity,
        "equals_seed": equals_seed,
        "max_abs_diff_vs_seed": max_abs_diff,
        "loss_log": loss_log,
        "energy": energy,
        "gate": {"ok": True, "rank": adapter_config.get("r"), "reason": "theta_latent_edit"},
        "delta_norm": similarity["product_norm"],
        "factor_norm": similarity["factor_norm"],
        "n_tensors": len(edited),
    }
    if loss_kind == "dpo":
        payload["loss_kind"] = loss_kind
        payload["kl_beta"] = kl_beta
        payload["edit_energy"] = edit_energy_bands(seed_state, edited, adapter_config)
        payload["shell"] = shell
    (work / "theta_meta.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def probe_theta_dpo(
    *,
    seed_adapter: Path | str,
    merged_shared: Path | str,
    train_data: Path | str,
    train_meta: Path | str,
    user: str,
    rates: Sequence[float],
    steps: int,
    base_model: str = DEFAULT_BASE_MODEL,
    theta_repo: str = DEFAULT_THETA_REPO,
    embed_model: str = DEFAULT_LAPE_EMBED_MODEL,
    prescale: float = DEFAULT_PRESCALE,
    seed: int = GD_SEED,
    device: str = "cuda",
    batch_size: int = 16,
    kl_beta: float = 0.0,
) -> list[dict[str, Any]]:
    """Ten-step DPO probes on one loaded decoder. Each rate starts again at ``z0``.

    The holdout is not read. A non-finite loss stops that rate and the next rate still runs.
    """
    from theta import WeightSpacePipeline  # noqa: PLC0415

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Theta latent edit requires CUDA (no local GPU); run on Modal")
    if steps <= 0:
        raise ValueError(f"probe_theta_dpo needs steps > 0, got {steps}")
    seed_dir = Path(seed_adapter)
    seed_state = load_adapter_state(seed_dir)
    adapter_config = {**load_adapter_config(seed_dir), "base_model_name_or_path": base_model, "lora_dropout": 0.0}
    packed, _transposed = pack_state_for_theta(seed_state)
    lape = build_lape(packed, embed_model=embed_model)
    pipeline = WeightSpacePipeline.from_pretrained(theta_repo).to(device)
    decoder = ThetaLatentDecoder(pipeline, seed_state, lape=lape, prescale=prescale, batch_size=batch_size)
    shell_z0 = latent_shell_report(decoder.z0)
    results: list[dict[str, Any]] = []
    try:
        for rate in rates:
            z = torch.nn.Parameter(decoder.z0.clone().to(device))
            loss_log = optimize_edit(
                [z],
                lambda z=z: decoder.delta(z),
                seed_state,
                adapter_config=adapter_config,
                seed_adapter=seed_dir,
                merged_shared=merged_shared,
                train_data=train_data,
                steps=steps,
                lr=rate,
                seed=seed,
                device=device,
                log_extra=lambda z=z: {
                    "z_shift_rel": float((z - decoder.z0.to(device)).norm() / decoder.z0.norm())
                },
                loss_kind="dpo",
                kl_beta=kl_beta,
                train_meta=train_meta,
                user=user,
            )
            end = latent_shell_report(z.detach())
            results.append(
                {
                    "lr": rate,
                    "loss_log": loss_log,
                    "shell": {
                        "z0": shell_z0,
                        "z": end,
                        "left_shell": end["max_rel_dev"] > shell_z0["max_rel_dev"] + 0.02
                        or end["frac_off_shell"] > shell_z0["frac_off_shell"] + 0.01,
                    },
                }
            )
            del z
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        pipeline.model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results
