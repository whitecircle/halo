"""Adapter edits trained on the GD leaf's SFT texts: one loop for any parameterization of ΔA/ΔB.

The LM sees ``seed + delta()`` in place of its LoRA factors, in eval mode with loss on
every token. ``export_factor_edit`` trains the factors directly, the weight-space control
for the Theta latent edit.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from halo_pers.tree.editor import DEFAULT_BASE_MODEL, frobenius_norm_state, lora_delta_norm, lora_products
from halo_pers.tree.gd import (
    GD_MAX_LENGTH,
    GD_MAX_STEPS,
    GD_SEED,
    GD_WARMUP_STEPS,
    completion_label_ids,
    sft_texts,
)
from halo_pers.tree.theta_lora import (
    load_adapter_config,
    load_adapter_state,
    relative_frobenius_error,
    state_cosine,
    write_theta_adapter,
)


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


def peft_param_name(adapter_key: str) -> str:
    """Saved adapter key → the live ``PeftModel`` parameter name (``.lora_A.`` → ``.lora_A.default.``)."""
    for part in (".lora_A.", ".lora_B."):
        if part in adapter_key:
            return adapter_key.replace(part, f"{part}default.")
    raise ValueError(f"not a LoRA factor key: {adapter_key!r}")


def optimize_edit(
    params: Sequence[torch.nn.Parameter],
    delta: Callable[[], dict[str, torch.Tensor]],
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
    train_on_completions_only: bool = False,
    log_extra: Callable[[], dict[str, float]] | None = None,
) -> list[dict[str, float]]:
    """Adam on ``params`` against the GD leaf's SFT texts (batch 1, warmup + cosine, same length).

    ``delta()`` maps ``params`` to per-key factor offsets from the seed; the LM and the
    seed stay frozen. With ``train_on_completions_only``, labels match Halo's
    ``train_on_completions_only`` + ``assistant_message_template`` (completion tokens only).
    Returns one log row per step, with the product ‖ΔW‖ of the adapter that step trained.
    """
    from peft import PeftModel  # noqa: PLC0415
    from torch.func import functional_call  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup  # noqa: PLC0415

    if steps <= 0:
        raise ValueError(f"optimize_edit needs steps > 0, got {steps}")
    tokenizer = AutoTokenizer.from_pretrained(str(merged_shared), trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        str(merged_shared), torch_dtype=torch.bfloat16, device_map={"": device}, trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base, str(seed_adapter))
    model.requires_grad_(False)
    model.eval()
    names = {key: peft_param_name(key) for key in seed_state}
    live = dict(model.named_parameters())
    absent = sorted(n for n in names.values() if n not in live)
    if absent:
        raise RuntimeError(f"PEFT model has no parameters {absent[:3]}; seed adapter keys do not match the LM")
    seed_dev = {key: tensor.float().to(device) for key, tensor in seed_state.items()}

    rows: list[tuple[torch.Tensor, torch.Tensor]] = []
    for text in sft_texts(train_data, tokenizer):
        if train_on_completions_only:
            input_ids, labels = completion_label_ids(tokenizer, text, max_length=GD_MAX_LENGTH)
            rows.append((input_ids.unsqueeze(0), labels.unsqueeze(0)))
        else:
            ids = tokenizer(text, truncation=True, max_length=GD_MAX_LENGTH, return_tensors="pt").input_ids
            rows.append((ids, ids))
    generator = torch.Generator().manual_seed(seed)
    order: list[int] = []
    optimizer = torch.optim.Adam(params, lr=lr)
    schedule = get_cosine_schedule_with_warmup(optimizer, GD_WARMUP_STEPS, steps)
    log: list[dict[str, float]] = []
    for step in range(steps):
        if not order:
            order = torch.randperm(len(rows), generator=generator).tolist()
        row_idx = order.pop()
        ids, labels = rows[row_idx]
        ids = ids.to(device)
        labels = labels.to(device)
        offsets = delta()
        weights = {names[k]: seed_dev[k] + offsets[k].to(device) for k in seed_dev}
        loss = functional_call(model, weights, args=(), kwargs={"input_ids": ids, "labels": labels}).loss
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
                    "delta_factor_norm": frobenius_norm_state(offsets),
                    **(log_extra() if log_extra else {}),
                }
            )
    del model, base
    return log


def export_factor_edit(
    *,
    work_dir: Path | str,
    seed_adapter: Path | str,
    merged_shared: Path | str,
    train_data: Path | str,
    user: str | None = None,
    base_model: str = DEFAULT_BASE_MODEL,
    steps: int = GD_MAX_STEPS,
    lr: float,
    seed: int = GD_SEED,
    device: str = "cuda",
) -> dict[str, Any]:
    """Write ``seed + Δ`` after ``steps`` of :func:`optimize_edit` on the factors themselves as a PEFT leaf."""
    seed_dir = Path(seed_adapter)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = work / "factor_leaf"
    seed_state = load_adapter_state(seed_dir)
    adapter_config = {**load_adapter_config(seed_dir), "base_model_name_or_path": base_model}
    offsets = {
        k: torch.nn.Parameter(torch.zeros_like(v, dtype=torch.float32, device=device)) for k, v in seed_state.items()
    }
    loss_log = optimize_edit(
        list(offsets.values()),
        lambda: offsets,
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
    edited = {k: (seed_state[k].float() + offsets[k].detach().cpu()).to(seed_state[k].dtype) for k in seed_state}
    write_theta_adapter(edited, out_dir=out, adapter_config=adapter_config, overwrite=True)
    similarity = seed_similarity(seed_state, edited, adapter_config)
    payload = {
        "kind": "factor_edit",
        "base_model": base_model,
        "steps": steps,
        "lr": lr,
        "warmup_steps": GD_WARMUP_STEPS,
        "max_length": GD_MAX_LENGTH,
        "seed": seed,
        "user": user,
        "seed_adapter": str(seed_dir),
        "merged_shared": str(merged_shared),
        "train_data": str(train_data),
        "adapter_out": str(out),
        "similarity_vs_seed": similarity,
        "delta_norm": similarity["product_norm"],
        "loss_log": loss_log,
    }
    (work / "factor_meta.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload
