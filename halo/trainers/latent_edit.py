"""Theta latent edit and the round-trip that decodes a seed LoRA and polishes it."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from halo.checkpoint.tools.delta_lora import load_adapter_config, load_adapter_state, write_theta_adapter
from halo.data.pipeline.preference_pairs import validate_dpo_beta
from halo.models.latent_adapter import (
    DEFAULT_LAPE_EMBED_MODEL,
    DEFAULT_THETA_REPO,
    AdapterWeightModule,
    ThetaLatentDecoder,
    build_lape,
    embed_texts,
    latent_shell_report,
    match_tensor_scales,
    pack_state_for_theta,
    packing_report,
    relative_frobenius_error,
    state_cosine,
    unpack_state_from_theta,
)
from halo.models.lora_factors import DEFAULT_BASE_MODEL, USER_RULES, frobenius_norm_state, lora_delta_norm
from halo.trainers.lora_edit import (
    GD_LORA_ALPHA,
    GD_LORA_DROPOUT,
    GD_LR,
    GD_MAX_LENGTH,
    GD_MAX_STEPS,
    GD_SEED,
    GD_WARMUP_STEPS,
    edit_energy_bands,
    optimize_edit,
    seed_similarity,
    train_gd_leaf,
)

DEFAULT_REFINE_STEPS = 50

DEFAULT_REFINE_LR = 0.05

DEFAULT_PREFERRED_STEPS = GD_MAX_STEPS

DEFAULT_PREFERRED_PASSES = 4

DEFAULT_PREFERRED_LR = GD_LR

DEFAULT_PREFERRED_SEED = GD_SEED


def _release_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode_decode_state(
    pipeline: Any,
    state: dict[str, torch.Tensor],
    *,
    lape: dict[str, torch.Tensor],
    description: torch.Tensor | None,
    transposed: dict[str, bool],
    shape_reference: dict[str, torch.Tensor],
    scale_reference: dict[str, torch.Tensor] | None = None,
    batch_size: int,
    refine_steps: int = 0,
    refine_lr: float = DEFAULT_REFINE_LR,
) -> dict[str, torch.Tensor]:
    """Pack → encode → optional recon refine → decode → unpack → scale-match.

    ``lape`` must match the packed layout (same keys/shapes as ``pack_state_for_theta``).
    ``transposed`` is the flag map from that pack of the seed / current PEFT state.
    Scale-match uses ``scale_reference`` when set (preference-polished norms on
    feedback passes); otherwise ``shape_reference``.
    """
    packed_state, flags = pack_state_for_theta(state)
    if flags != transposed:
        # Feedback passes must keep the seed's transpose map so LAPE keys/shapes stay valid.
        packed_state = {}
        for key, tensor in state.items():
            flip = bool(transposed.get(key))
            packed_state[key] = tensor.transpose(0, 1).contiguous() if flip else tensor.contiguous()
    module = AdapterWeightModule(packed_state)
    encoded = pipeline.encode(module, lape=lape, batch_size=batch_size)
    if refine_steps > 0:
        encoded = refine_latents(
            pipeline,
            encoded,
            lape=lape,
            description=description,
            steps=refine_steps,
            lr=refine_lr,
            windows_per_batch=batch_size,
        )
    decoded = pipeline.decode(encoded, lape=lape, description=description, batch_size=batch_size)
    decoded_packed = {k: v.detach().cpu().contiguous() for k, v in decoded.state_dict.items()}
    decoded_state = unpack_state_from_theta(decoded_packed, transposed)
    for key, tensor in decoded_state.items():
        ref = shape_reference[key]
        if tuple(tensor.shape) != tuple(ref.shape):
            raise RuntimeError(f"decoded shape mismatch for {key}: got {tuple(tensor.shape)} want {tuple(ref.shape)}")
    scale_src = scale_reference if scale_reference is not None else shape_reference
    scaled = match_tensor_scales(scale_src, decoded_state)
    return {key: scaled[key].to(dtype=shape_reference[key].dtype) for key in scaled}


def preferred_multipass_through_theta(
    *,
    pipeline: Any,
    initial_state: dict[str, torch.Tensor],
    adapter_config: dict[str, Any],
    work_dir: Path,
    merged_shared: Path | str,
    train_data: Path | str,
    lape: dict[str, torch.Tensor],
    description: torch.Tensor | None,
    transposed: dict[str, bool],
    seed_state: dict[str, torch.Tensor],
    preferred_steps: int,
    preferred_passes: int,
    preferred_lr: float,
    preferred_seed: int,
    batch_size: int,
    device: str,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Preference SFT on the decoded residual, re-encoded through Theta between passes.

    Total SFT steps match the GD leaf budget. Each non-final pass projects the
    polished adapter back through the frozen hypernet (encode/decode).
    """
    if preferred_steps <= 0:
        raise ValueError("preferred_multipass_through_theta needs preferred_steps > 0")
    if preferred_passes <= 0:
        raise ValueError("preferred_multipass_through_theta needs preferred_passes > 0")

    steps_base, rem = divmod(preferred_steps, preferred_passes)
    if steps_base <= 0 and rem <= 0:
        raise ValueError("preferred_steps too small for the requested pass count")

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    current = work / "theta_init"
    write_theta_adapter(initial_state, out_dir=current, adapter_config=adapter_config, overwrite=True)

    pass_logs: list[dict[str, Any]] = []
    for pass_i in range(preferred_passes):
        n_steps = steps_base + (rem if pass_i == preferred_passes - 1 else 0)
        if n_steps <= 0:
            continue
        # Free Theta activations before loading the LM + residual for SFT.
        pipeline.model.to("cpu")
        _release_cuda()
        polished = train_gd_leaf(
            base_model=str(merged_shared),
            parent_adapter=current,
            train_data=train_data,
            out_dir=work / f"pref_gd_pass_{pass_i}",
            max_steps=n_steps,
            lr=preferred_lr,
            seed=preferred_seed + pass_i,
        )
        polished_state = load_adapter_state(polished)
        rel_vs_seed = relative_frobenius_error(seed_state, polished_state)
        cos_vs_seed = state_cosine(seed_state, polished_state)
        entry = {
            "pass": pass_i,
            "sft_steps": n_steps,
            "adapter": str(polished),
            "rel_frobenius_vs_seed": rel_vs_seed,
            "cosine_vs_seed": cos_vs_seed,
            "hypernet_feedback": pass_i < preferred_passes - 1,
        }
        if pass_i < preferred_passes - 1:
            pipeline.model.to(device)
            _release_cuda()
            # No recon refine on feedback passes: preference GD already moved weights.
            roundtripped = encode_decode_state(
                pipeline,
                polished_state,
                lape=lape,
                description=description,
                transposed=transposed,
                shape_reference=seed_state,
                scale_reference=polished_state,
                batch_size=batch_size,
                refine_steps=0,
            )
            current = work / f"theta_feedback_{pass_i}"
            write_theta_adapter(roundtripped, out_dir=current, adapter_config=adapter_config, overwrite=True)
            entry["feedback_adapter"] = str(current)
            entry["rel_frobenius_after_feedback"] = relative_frobenius_error(seed_state, roundtripped)
            entry["cosine_after_feedback"] = state_cosine(seed_state, roundtripped)
        else:
            current = polished
        pass_logs.append(entry)

    final_state = load_adapter_state(current)
    meta = {
        "preferred_steps": preferred_steps,
        "preferred_passes": preferred_passes,
        "preferred_lr": preferred_lr,
        "merged_shared": str(merged_shared),
        "train_data": str(train_data),
        "final_adapter": str(current),
        "passes": pass_logs,
    }
    return final_state, meta


def refine_latents(
    pipeline: Any,
    encoded: Any,
    *,
    lape: dict[str, torch.Tensor],
    description: torch.Tensor | None,
    steps: int,
    lr: float = DEFAULT_REFINE_LR,
    windows_per_batch: int = 8,
) -> Any:
    """Adam-refine encoder latents toward the packed seed tokens (Theta frozen)."""
    from theta import EncodedModel  # noqa: PLC0415

    if steps <= 0:
        return encoded

    device = next(pipeline.model.parameters()).device
    windows = pipeline.prepare_state(encoded.state_dict, lape, description)
    refined: list[torch.Tensor] = []
    pipeline.model.requires_grad_(False)

    for start in range(0, len(windows), windows_per_batch):
        batch = windows[start : start + windows_per_batch]
        # batch_decode returns CPU weights; keep targets on CPU (WSL refine notebook).
        tokens = torch.stack([window.tokens for window in batch]).float()
        mask = torch.stack([window.mask for window in batch])
        positions = torch.stack([window.pos for window in batch])
        signals = {name: torch.stack([window.signals[name] for window in batch]) for name in batch[0].signals}
        z = (
            torch.stack([latent.float() for latent in encoded.latents[start : start + windows_per_batch]])
            .to(device)
            .requires_grad_()
        )
        optimizer = torch.optim.Adam([z], lr=lr)
        for _ in range(steps):
            decoded = pipeline.model.decode(z, positions, signals=signals)
            denom = ((tokens**2) * mask).sum((1, 2)).clamp_min(1e-8)
            errors = ((decoded - tokens) ** 2 * mask).sum((1, 2)) / denom
            loss = errors.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        refined.extend(z.detach().cpu().unbind(0))

    return EncodedModel(latents=refined, state_dict=encoded.state_dict)


def export_theta_lora(
    *,
    work_dir: Path | str,
    seed_adapter: Path | str,
    user: str | None = None,
    description: str | None = None,
    base_model: str = DEFAULT_BASE_MODEL,
    theta_repo: str = DEFAULT_THETA_REPO,
    embed_model: str = DEFAULT_LAPE_EMBED_MODEL,
    device: str = "cuda",
    batch_size: int = 8,
    condition_on_description: bool = True,
    refine_steps: int = DEFAULT_REFINE_STEPS,
    refine_lr: float = DEFAULT_REFINE_LR,
    preferred_steps: int = DEFAULT_PREFERRED_STEPS,
    preferred_passes: int = DEFAULT_PREFERRED_PASSES,
    preferred_lr: float = DEFAULT_PREFERRED_LR,
    preferred_seed: int = DEFAULT_PREFERRED_SEED,
    merged_shared: Path | str | None = None,
    train_data: Path | str | None = None,
) -> dict[str, Any]:
    """Encode seed LoRA with Theta-200M and decode back to a PEFT leaf.

    Packs skinny ``lora_B`` for dense tokens, builds LAPE on the packed shapes,
    optionally Adam-refines latents (recon MSE), then unpacks to PEFT layout.
    When ``preferred_steps > 0``, refines the decoded residual against the GD
    leaf preference SFT objective (~320 steps) with multi-pass Theta re-encode
    feedback. Description conditioning defaults on for the clean full-stack path
    (preference text via LAPE AdaLN); set ``condition_on_description=False`` for
    an unconditional roundtrip of a seed that already carries the preference.
    """
    from theta import WeightSpacePipeline  # noqa: PLC0415

    if user is not None:
        if user not in USER_RULES:
            raise ValueError(f"unknown user {user!r}; expected one of {sorted(USER_RULES)}")
        description = description or USER_RULES[user]["description"]
    if description is None and condition_on_description:
        raise ValueError("export_theta_lora needs user= or description= when conditioning")
    if description is None and user is None:
        # Identity roundtrip still needs a stable work label in meta.
        description = ""
    if preferred_steps > 0 and (merged_shared is None or train_data is None):
        raise ValueError("export_theta_lora preferred polish needs merged_shared= and train_data=")
    if preferred_steps > 0:
        assert merged_shared is not None and train_data is not None

    seed = Path(seed_adapter)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = work / "theta_leaf"

    seed_state = load_adapter_state(seed)
    adapter_config = load_adapter_config(seed)
    if base_model:
        adapter_config = {**adapter_config, "base_model_name_or_path": base_model}

    packed_state, transposed = pack_state_for_theta(seed_state)
    pack_meta = packing_report(seed_state, packed_state, transposed)
    lape = build_lape(packed_state, embed_model=embed_model)
    desc_vec = None
    if condition_on_description:
        desc_vec = embed_texts([description], model_id=embed_model)[0]

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Theta spike requires CUDA (no local GPU); run on Modal")

    pipeline = WeightSpacePipeline.from_pretrained(theta_repo).to(device)
    module = AdapterWeightModule(packed_state)
    encoded = pipeline.encode(module, lape=lape, batch_size=batch_size)
    if refine_steps > 0:
        encoded = refine_latents(
            pipeline,
            encoded,
            lape=lape,
            description=desc_vec,
            steps=refine_steps,
            lr=refine_lr,
            windows_per_batch=batch_size,
        )
    decoded = pipeline.decode(encoded, lape=lape, description=desc_vec, batch_size=batch_size)
    decoded_packed = {k: v.detach().cpu().contiguous() for k, v in decoded.state_dict.items()}
    decoded_state = unpack_state_from_theta(decoded_packed, transposed)

    for key, tensor in decoded_state.items():
        ref = seed_state[key]
        if tuple(tensor.shape) != tuple(ref.shape):
            raise RuntimeError(f"decoded shape mismatch for {key}: got {tuple(tensor.shape)} want {tuple(ref.shape)}")

    rel_raw = relative_frobenius_error(seed_state, decoded_state)
    cos_raw = state_cosine(seed_state, decoded_state)
    scaled = match_tensor_scales(seed_state, decoded_state)
    typed: dict[str, torch.Tensor] = {key: scaled[key].to(dtype=seed_state[key].dtype) for key in scaled}

    preferred_meta: dict[str, Any] | None = None
    if preferred_steps > 0:
        typed, preferred_meta = preferred_multipass_through_theta(
            pipeline=pipeline,
            initial_state=typed,
            adapter_config=adapter_config,
            work_dir=work / "preferred",
            merged_shared=merged_shared,
            train_data=train_data,
            lape=lape,
            description=desc_vec,
            transposed=transposed,
            seed_state=seed_state,
            preferred_steps=preferred_steps,
            preferred_passes=preferred_passes,
            preferred_lr=preferred_lr,
            preferred_seed=preferred_seed,
            batch_size=batch_size,
            device=device,
        )

    write_theta_adapter(typed, out_dir=out, adapter_config=adapter_config, overwrite=True)
    rel_err = relative_frobenius_error(seed_state, typed)
    cos_err = state_cosine(seed_state, typed)
    delta_norm = lora_delta_norm(typed, adapter_config)
    factor_norm = frobenius_norm_state(typed)
    energy = {
        "delta_norm": delta_norm,
        "factor_norm": factor_norm,
        "verdict": "theta",
        "kept_weighted": None,
        "kept_weighted_at": {},
        "rel_frobenius_vs_seed": rel_err,
        "cosine_vs_seed": cos_err,
    }
    gate = {
        "ok": True,
        "rank": adapter_config.get("r"),
        "min_kept": None,
        "kept": None,
        "reason": "theta_preferred" if preferred_steps > 0 else "theta_decoded",
    }
    payload = {
        "kind": "theta",
        "method": "theta",
        "base_model": base_model,
        "theta_repo": theta_repo,
        "embed_model": embed_model,
        "lape_note": "LAPE strings use packed shapes.",
        "condition_on_description": condition_on_description,
        "refine_steps": refine_steps,
        "preferred_steps": preferred_steps,
        "preferred_passes": preferred_passes,
        "preferred_lr": preferred_lr,
        "preferred": preferred_meta,
        "packing": pack_meta,
        "seed_adapter": str(seed),
        "merged_shared": str(merged_shared) if merged_shared else None,
        "train_data": str(train_data) if train_data else None,
        "user": user,
        "description": description,
        "adapter_out": str(out),
        "n_tensors": len(typed),
        "n_params": int(sum(t.numel() for t in typed.values())),
        "rel_frobenius_vs_seed": rel_err,
        "rel_frobenius_vs_seed_raw": rel_raw,
        "cosine_vs_seed": cos_err,
        "cosine_vs_seed_raw": cos_raw,
        "scale_matched": True,
        "energy": energy,
        "gate": gate,
        "delta_norm": delta_norm,
        "factor_norm": factor_norm,
        "broke": (
            "Prior spike fed PEFT lora_B (out, r=8) straight into Theta wide-row packing: "
            "~3% token density, ~18x more tokens than packed layout, rel_frobenius_vs_seed "
            "~0.96-0.99. Fixed by transpose-before-encode; LAPE now uses packed shapes and "
            f"{embed_model}; decode defaults unconditional + latent refine + per-tensor "
            "Frobenius scale match to the seed. Preferred-loss GD (leaf YAML ~320 steps) then "
            "polishes the decoded residual on preference SFT with multi-pass Theta re-encode."
        ),
    }
    (work / "theta_meta.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


THETA_LATENT_EDIT = "latent_edit"

THETA_LATENT_EDIT_GD_MATCHED = "latent_edit_gd_matched"

THETA_LATENT_RECIPES = (THETA_LATENT_EDIT, THETA_LATENT_EDIT_GD_MATCHED)

DEFAULT_PRESCALE = 10.0

DEFAULT_EDIT_LR = 0.03

DEFAULT_EDIT_STEPS = GD_MAX_STEPS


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
    beta: float = 1.0,
    kl_beta: float = 0.0,
    train_meta: Path | str | None = None,
) -> dict[str, Any]:
    """Write ``seed + (dec(z) − dec(z0)) / K`` after ``steps`` latent-edit steps as a PEFT leaf.

    Unconditional decode (no description). Also records the prescaled reconstruction
    ``dec(enc(K · seed)) / K`` with 0 and ``DEFAULT_REFINE_STEPS`` refine steps, and
    whether the written adapter equals the seed (it must at ``steps == 0``).
    ``loss_kind="dpo"`` steps ``z`` on the labeled letter pair and skips the refine loop.
    """
    if loss_kind == "dpo":
        validate_dpo_beta(beta)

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
        f"refine_{n}": seed_similarity(seed_state, reconstruct_decoder(decoder, n), adapter_config)
        for n in refine_steps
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
            beta=beta,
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
        payload["beta"] = beta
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
    beta: float = 1.0,
    kl_beta: float = 0.0,
) -> list[dict[str, Any]]:
    """Ten-step DPO probes on one loaded decoder. Each rate starts again at ``z0``.

    The holdout is not read. A non-finite loss stops that rate and the next rate still runs.
    """
    validate_dpo_beta(beta)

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
                log_extra=lambda z=z: {"z_shift_rel": float((z - decoder.z0.to(device)).norm() / decoder.z0.norm())},
                loss_kind="dpo",
                beta=beta,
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


def reconstruct_decoder(decoder: ThetaLatentDecoder, refine_steps: int) -> dict[str, torch.Tensor]:
    """``dec(enc(K · seed)) / K`` after ``refine_steps`` recon-MSE latent refine steps."""
    from theta import EncodedModel  # noqa: PLC0415

    if refine_steps <= 0:
        return {key: value.detach().clone() for key, value in decoder.base.items()}
    encoded = EncodedModel(latents=list(decoder.z0.unbind(0)), state_dict=decoder.packed)
    refined = refine_latents(
        decoder.pipeline,
        encoded,
        lape=decoder.lape,
        description=None,
        steps=refine_steps,
        windows_per_batch=decoder.batch_size,
    )
    device = next(decoder.pipeline.model.parameters()).device
    with torch.no_grad():
        return decoder.decode(torch.stack(refined.latents).to(device))


THETA_ROUNDTRIP = "roundtrip"


def export_latent_recipe(
    *,
    work_dir: str,
    seed_adapter: str,
    base_model: str,
    user: str | None = None,
    device: str = "cuda",
    recipe: str = THETA_LATENT_EDIT,
    prescale: float = DEFAULT_PRESCALE,
    edit_lr: float = DEFAULT_EDIT_LR,
    seed: int = GD_SEED,
    preferred_steps: int = DEFAULT_PREFERRED_STEPS,
    preferred_passes: int = DEFAULT_PREFERRED_PASSES,
    preferred_lr: float = DEFAULT_PREFERRED_LR,
    refine_steps: int = DEFAULT_REFINE_STEPS,
    condition_on_description: bool = True,
    description: str | None = None,
    theta_repo: str | None = None,
    embed_model: str | None = None,
    merged_shared: str | None = None,
    train_data: str | None = None,
    train_on_completions_only: bool = False,
    gd_leaf_config: bool = False,
) -> dict[str, Any]:
    """Run one latent recipe and return the adapter path with its gate."""
    kwargs: dict[str, Any] = {
        "work_dir": work_dir,
        "seed_adapter": seed_adapter,
        "base_model": base_model,
        "user": user,
        "device": device,
    }
    if theta_repo:
        kwargs["theta_repo"] = theta_repo
    if embed_model:
        kwargs["embed_model"] = embed_model
    if merged_shared:
        kwargs["merged_shared"] = merged_shared
    if train_data:
        kwargs["train_data"] = train_data
    matched = recipe == THETA_LATENT_EDIT_GD_MATCHED
    if recipe in THETA_LATENT_RECIPES:
        payload = export_theta_latent_edit(
            **kwargs,
            prescale=prescale,
            steps=preferred_steps,
            lr=edit_lr,
            seed=seed,
            train_on_completions_only=train_on_completions_only or matched,
            gd_leaf_config=gd_leaf_config or matched,
        )
    elif recipe == THETA_ROUNDTRIP:
        payload = export_theta_lora(
            **kwargs,
            description=description,
            condition_on_description=condition_on_description,
            refine_steps=refine_steps,
            preferred_steps=preferred_steps,
            preferred_passes=preferred_passes,
            preferred_lr=preferred_lr,
        )
    else:
        known = (*THETA_LATENT_RECIPES, THETA_ROUNDTRIP)
        expected = ", ".join(repr(name) for name in known)
        raise ValueError(f"unknown theta_recipe {recipe!r}; expected {expected}")
    gate = payload.get("gate") or {"ok": True, "reason": "theta_decoded"}
    return {
        "delta_lora": payload.get("adapter_out"),
        "energy": payload.get("energy"),
        "gate": gate,
        "accepted": gate.get("ok") is True,
        "method": "theta",
    }
