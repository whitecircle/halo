"""Theta latent edit: Adam on Theta latents against the GD leaf's preference SFT loss.

Weight Space Labs' editing recipe: ``w = seed + (dec(z) − dec(z0)) / K`` with
``z0 = enc(K · seed)``, so the seed is never round-tripped and step 0 is exact.
``K`` lifts LoRA factors (std ~0.006) to the weight scale Theta was trained on.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from halo_pers.tree.editor import DEFAULT_BASE_MODEL, frobenius_norm_state, lora_delta_norm, lora_products
from halo_pers.tree.gd import GD_LR, GD_MAX_LENGTH, GD_MAX_STEPS, GD_SEED, GD_WARMUP_STEPS, sft_texts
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
    relative_frobenius_error,
    state_cosine,
    unpack_state_from_theta,
    write_theta_adapter,
)

THETA_LATENT_EDIT = "latent_edit"
DEFAULT_PRESCALE = 10.0
# ``LATENT_LR`` in WSL's train.ipynb for theta-200M.
DEFAULT_EDIT_LR = 0.03
DEFAULT_EDIT_STEPS = GD_MAX_STEPS


def seed_similarity(
    seed: dict[str, torch.Tensor],
    candidate: dict[str, torch.Tensor],
    adapter_config: dict[str, Any],
) -> dict[str, float]:
    """Factor-space and product-space (ΔW = B·A) agreement of ``candidate`` with ``seed``."""
    seed_dw = lora_products(seed, adapter_config)
    cand_dw = lora_products(candidate, adapter_config)
    per_module = [state_cosine({k: seed_dw[k]}, {k: cand_dw[k]}) for k in seed_dw]
    seed_norm = frobenius_norm_state(seed_dw)
    cand_norm = frobenius_norm_state(cand_dw)
    return {
        "factor_cosine": state_cosine(seed, candidate),
        "factor_rel_frobenius": relative_frobenius_error(seed, candidate),
        "factor_norm": frobenius_norm_state(candidate),
        "seed_factor_norm": frobenius_norm_state(seed),
        "product_cosine": state_cosine(seed_dw, cand_dw),
        "product_cosine_mean_module": sum(per_module) / len(per_module),
        "product_rel_frobenius": relative_frobenius_error(seed_dw, cand_dw),
        "product_norm": cand_norm,
        "seed_product_norm": seed_norm,
        "product_norm_ratio": cand_norm / seed_norm if seed_norm > 0 else 0.0,
    }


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


def _peft_param_name(adapter_key: str) -> str:
    for part in (".lora_A.", ".lora_B."):
        if part in adapter_key:
            return adapter_key.replace(part, f"{part}default.")
    raise ValueError(f"not a LoRA factor key: {adapter_key!r}")


def optimize_latents(
    decoder: ThetaLatentDecoder,
    seed_state: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
    seed_adapter: Path | str,
    merged_shared: Path | str,
    train_data: Path | str,
    steps: int,
    lr: float,
    seed: int,
    device: str,
) -> tuple[torch.Tensor, list[dict[str, float]]]:
    """Adam on ``z`` against the GD leaf's SFT loss (batch 1, warmup + cosine, same texts and length).

    The LM sees ``seed + (dec(z) − dec(z0)) / K`` in place of its LoRA factors; Theta
    and the LM stay frozen. The log holds one row per step, with the product ‖ΔW‖ of the
    adapter that step trained.
    """
    from peft import PeftModel  # noqa: PLC0415
    from torch.func import functional_call  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup  # noqa: PLC0415

    if steps <= 0:
        raise ValueError(f"optimize_latents needs steps > 0, got {steps}")
    tokenizer = AutoTokenizer.from_pretrained(str(merged_shared), trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        str(merged_shared), torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base, str(seed_adapter))
    model.requires_grad_(False)
    model.eval()
    names = {key: _peft_param_name(key) for key in seed_state}
    live = dict(model.named_parameters())
    absent = sorted(n for n in names.values() if n not in live)
    if absent:
        raise RuntimeError(f"PEFT model has no parameters {absent[:3]}; seed adapter keys do not match the LM")
    seed_dev = {key: tensor.float().to(device) for key, tensor in seed_state.items()}

    examples = [
        tokenizer(text, truncation=True, max_length=GD_MAX_LENGTH, return_tensors="pt").input_ids
        for text in sft_texts(train_data, tokenizer)
    ]
    generator = torch.Generator().manual_seed(seed)
    order: list[int] = []
    z = torch.nn.Parameter(decoder.z0.clone().to(device))
    optimizer = torch.optim.Adam([z], lr=lr)
    schedule = get_cosine_schedule_with_warmup(optimizer, GD_WARMUP_STEPS, steps)
    log: list[dict[str, float]] = []
    for step in range(steps):
        if not order:
            order = torch.randperm(len(examples), generator=generator).tolist()
        ids = examples[order.pop()].to(device)
        delta = decoder.delta(z)
        weights = {names[k]: seed_dev[k] + delta[k].to(device) for k in seed_dev}
        loss = functional_call(model, weights, args=(), kwargs={"input_ids": ids, "labels": ids}).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            log.append(
                {
                    "step": step,
                    "loss": float(loss),
                    "lr": schedule.get_last_lr()[0],
                    "product_norm": lora_delta_norm(weights, adapter_config),
                    "delta_factor_norm": frobenius_norm_state(delta),
                    "z_shift_rel": float((z - decoder.z0.to(device)).norm() / decoder.z0.norm()),
                }
            )
    del model, base
    return z.detach(), log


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
) -> dict[str, Any]:
    """Write ``seed + (dec(z) − dec(z0)) / K`` after ``steps`` latent-edit steps as a PEFT leaf.

    Unconditional decode (no description). Also records the prescaled reconstruction
    ``dec(enc(K · seed)) / K`` with 0 and ``DEFAULT_REFINE_STEPS`` refine steps, and
    whether the written adapter equals the seed (it must at ``steps == 0``).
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

    packed, transposed = pack_state_for_theta(seed_state)
    lape = build_lape(packed, embed_model=embed_model)
    pipeline = WeightSpacePipeline.from_pretrained(theta_repo).to(device)
    decoder = ThetaLatentDecoder(pipeline, seed_state, lape=lape, prescale=prescale, batch_size=batch_size)
    reconstruction = {
        f"refine_{n}": seed_similarity(seed_state, decoder.reconstruction(n), adapter_config)
        for n in (0, DEFAULT_REFINE_STEPS)
    }

    z, loss_log = decoder.z0, []
    if steps > 0:
        assert merged_shared is not None and train_data is not None
        z, loss_log = optimize_latents(
            decoder,
            seed_state,
            adapter_config=adapter_config,
            seed_adapter=seed_dir,
            merged_shared=merged_shared,
            train_data=train_data,
            steps=steps,
            lr=lr,
            seed=seed,
            device=device,
        )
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
    payload = {
        "kind": "theta",
        "method": "theta",
        "recipe": THETA_LATENT_EDIT,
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
    (work / "theta_meta.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload
