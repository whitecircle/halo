"""Adapter edits trained by Adam on a frozen seed: SFT texts, or one DPO pair per row.

The LM sees ``seed + delta()`` in place of its LoRA factors, in eval mode.
``export_factor_edit`` trains the factors. A Theta edit passes the decoded latent offset.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.func import functional_call

from halo_pers.tree.editor import DEFAULT_BASE_MODEL, frobenius_norm_state, lora_delta_norm, lora_products
from halo_pers.tree.gd import (
    GD_MAX_LENGTH,
    GD_MAX_STEPS,
    GD_SEED,
    GD_WARMUP_STEPS,
    completion_label_ids,
    sft_texts,
)
from halo_pers.preference_pairs import aligned_preference_rows
from halo_pers.tree.theta_lora import (
    load_adapter_config,
    load_adapter_state,
    relative_frobenius_error,
    state_cosine,
    write_theta_adapter,
)

_ENERGY_BANDS = ((0, 8), (9, 17), (18, 27))
_LABEL_IGNORE = -100
_STEP0_OFFSET_ATOL = 1e-4
_STEP0_LOGP_ATOL = 1e-3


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


def dpo_pair_loss(
    chosen_logps: torch.Tensor,
    rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    *,
    kl_beta: float,
) -> torch.Tensor:
    """Sigmoid DPO on summed completion log-probs. Same gap as :func:`halo_pers.preference_pairs.dpo_loss_value`.

    ``kl_beta`` scales the frozen reference gap subtracted from the policy gap. At 0 the
    reference stays out of the loss. Token KL to that reference is logged beside the loss.
    """
    if kl_beta < 0:
        raise ValueError(f"kl_beta must be >= 0, got {kl_beta}")
    policy_gap = chosen_logps - rejected_logps
    reference_gap = ref_chosen_logps - ref_rejected_logps
    return -torch.nn.functional.logsigmoid(policy_gap - kl_beta * reference_gap)


def _layer_index(product_key: str) -> int:
    marker = ".layers."
    if marker not in product_key:
        raise ValueError(f"LoRA product key {product_key!r} has no layer index")
    start = product_key.index(marker) + len(marker)
    end = product_key.index(".", start)
    return int(product_key[start:end])


def edit_energy_bands(
    seed: dict[str, torch.Tensor],
    edited: dict[str, torch.Tensor],
    adapter_config: dict[str, Any],
) -> dict[str, Any]:
    """Squared-Frobenius share of ``ΔW_edited − ΔW_seed`` in layers 0–8, 9–17, and 18–27.

    ``ΔW`` is ``scaling · B @ A``. The three shares sum to 1. A layer outside the bands raises.
    """
    seed_w = lora_products(seed, adapter_config)
    edit_w = lora_products(edited, adapter_config)
    per_layer: dict[int, float] = {}
    for key, seed_dw in seed_w.items():
        delta = edit_w[key].float() - seed_dw.float()
        layer = _layer_index(key)
        per_layer[layer] = per_layer.get(layer, 0.0) + float(delta.pow(2).sum())
    total = sum(per_layer.values())
    covered = {layer for lo, hi in _ENERGY_BANDS for layer in range(lo, hi + 1)}
    unknown = sorted(set(per_layer) - covered)
    if unknown:
        raise ValueError(f"edit energy has layers {unknown[:4]} outside bands 0-8, 9-17, and 18-27")
    shares: dict[str, float] = {}
    for lo, hi in _ENERGY_BANDS:
        band = sum(value for layer, value in per_layer.items() if lo <= layer <= hi)
        shares[f"{lo}-{hi}"] = (band / total) if total else 0.0
    return {
        "total": total,
        "norm": math.sqrt(total),
        "share": shares,
        "per_layer": {str(layer): (value / total if total else 0.0) for layer, value in sorted(per_layer.items())},
    }


def _zero_dropout(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0


def _completion_logprob(
    model: torch.nn.Module,
    weights: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of next-token log-probs on completion positions, and the completion-token count.

    Position ``t`` of the logits scores label ``t + 1``. Ignored labels contribute nothing.
    """
    device = next(iter(weights.values())).device
    input_ids = input_ids.to(device)
    labels = labels.to(device)
    logits = functional_call(model, weights, args=(), kwargs={"input_ids": input_ids}).logits
    shift_labels = labels[:, 1:]
    mask = shift_labels != _LABEL_IGNORE
    log_probs = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
    token_logps = log_probs.gather(-1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (token_logps * mask).sum(), mask.sum()


def _chat_text(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )


def _dpo_rows(
    train_data: Path | str,
    train_meta: Path | str,
    user: str,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in aligned_preference_rows(train_data, train_meta, user):
        pair: dict[str, Any] = {"id": record["id"]}
        for side in ("chosen", "rejected"):
            text = _chat_text(tokenizer, record[f"{side}_messages"])
            input_ids, labels = completion_label_ids(tokenizer, text, max_length=GD_MAX_LENGTH)
            if int((labels != _LABEL_IGNORE).sum()) <= 0:
                raise RuntimeError(
                    f"pair {record['id']} {side} completion is empty after the length cap; "
                    "raise the length cap or shorten the prompt"
                )
            pair[f"{side}_ids"] = input_ids.unsqueeze(0)
            pair[f"{side}_labels"] = labels.unsqueeze(0)
        rows.append(pair)
    if not rows:
        raise ValueError(f"dpo training for {user} has no pairs")
    return rows


def peft_param_name(adapter_key: str) -> str:
    """Saved adapter key → the live ``PeftModel`` parameter name (``.lora_A.`` → ``.lora_A.default.``)."""
    for part in (".lora_A.", ".lora_B."):
        if part in adapter_key:
            return adapter_key.replace(part, f"{part}default.")
    raise ValueError(f"not a LoRA factor key: {adapter_key!r}")


def _require_seed_start(delta: Callable[[], dict[str, torch.Tensor]]) -> None:
    """The first offset has to be the zero edit. Dropout is not involved; this is the weights."""
    with torch.no_grad():
        offsets = delta()
        max_abs = max(float(tensor.detach().abs().max()) for tensor in offsets.values())
    if max_abs > _STEP0_OFFSET_ATOL:
        raise RuntimeError(
            f"step-0 factor offset max abs is {max_abs:.3e}; the edit does not start at the seed. "
            "Start the latent at z0 or the factor offsets at zero."
        )


def _cache_reference(
    model: torch.nn.Module,
    seed_weights: dict[str, torch.Tensor],
    row: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        chosen, _ = _completion_logprob(model, seed_weights, row["chosen_ids"], row["chosen_labels"])
        rejected, _ = _completion_logprob(model, seed_weights, row["rejected_ids"], row["rejected_labels"])
        chosen_again, _ = _completion_logprob(model, seed_weights, row["chosen_ids"], row["chosen_labels"])
    drift = float((chosen - chosen_again).abs())
    if drift > _STEP0_LOGP_ATOL:
        raise RuntimeError(
            f"step-0 policy log-probs differ from a second seed forward by {drift:.3e}; "
            "dropout is still on. Turn it off and keep the reference forward on the seed adapter."
        )
    return chosen.detach(), rejected.detach()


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
    loss_kind: str = "sft",
    kl_beta: float = 0.0,
    train_meta: Path | str | None = None,
    user: str | None = None,
) -> list[dict[str, float]]:
    """Adam on ``params`` (weight decay 0, warmup + cosine, batch 1, the GD leaf length).

    ``delta()`` maps ``params`` to per-key factor offsets from the seed; the LM and the
    seed stay frozen. ``sft`` is the GD leaf loss. ``dpo`` is one labeled pair per row,
    completion tokens only, reference log-probs cached from the seed adapter.
    ``kl_beta`` 0 leaves that reference out of the loss and still logs token KL to it.
    Returns one log row per step, with the product ‖ΔW‖ of the adapter that step trained.
    """
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup  # noqa: PLC0415

    if steps <= 0:
        raise ValueError(f"optimize_edit needs steps > 0, got {steps}")
    if loss_kind not in ("sft", "dpo"):
        raise ValueError(f"loss_kind must be 'sft' or 'dpo', got {loss_kind!r}")
    if loss_kind == "dpo" and train_on_completions_only:
        raise ValueError("dpo already scores completion tokens; train_on_completions_only is the SFT mask")
    if loss_kind == "dpo" and (train_meta is None or user is None):
        raise ValueError("dpo needs train_meta= and user= so the rejected letter stays the labeled one")
    tokenizer = AutoTokenizer.from_pretrained(str(merged_shared), trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        str(merged_shared), torch_dtype=torch.bfloat16, device_map={"": device}, trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base, str(seed_adapter))
    model.requires_grad_(False)
    model.eval()
    if loss_kind == "dpo":
        _zero_dropout(model)
    names = {key: peft_param_name(key) for key in seed_state}
    live = dict(model.named_parameters())
    absent = sorted(n for n in names.values() if n not in live)
    if absent:
        raise RuntimeError(f"PEFT model has no parameters {absent[:3]}; seed adapter keys do not match the LM")
    seed_dev = {key: tensor.float().to(device) for key, tensor in seed_state.items()}
    seed_weights = {names[key]: seed_dev[key] for key in seed_dev}

    rows: list[Any]
    if loss_kind == "dpo":
        assert train_meta is not None and user is not None
        rows = _dpo_rows(train_data, train_meta, user, tokenizer)
        _require_seed_start(delta)
    else:
        rows = []
        for text in sft_texts(train_data, tokenizer):
            if train_on_completions_only:
                input_ids, labels = completion_label_ids(tokenizer, text, max_length=GD_MAX_LENGTH)
                rows.append((input_ids.unsqueeze(0), labels.unsqueeze(0)))
            else:
                ids = tokenizer(text, truncation=True, max_length=GD_MAX_LENGTH, return_tensors="pt").input_ids
                rows.append((ids, ids))
    generator = torch.Generator().manual_seed(seed)
    order: list[int] = []
    ref_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=0)
    schedule = get_cosine_schedule_with_warmup(optimizer, GD_WARMUP_STEPS, steps)
    log: list[dict[str, float]] = []
    for step in range(steps):
        if not order:
            order = torch.randperm(len(rows), generator=generator).tolist()
        row_idx = order.pop()
        offsets = delta()
        weights = {names[k]: seed_dev[k] + offsets[k].to(device) for k in seed_dev}
        dpo_stats: dict[str, torch.Tensor] = {}
        if loss_kind == "dpo":
            if row_idx not in ref_cache:
                ref_cache[row_idx] = _cache_reference(model, seed_weights, rows[row_idx])
            ref_chosen, ref_rejected = ref_cache[row_idx]
            row = rows[row_idx]
            chosen_logp, chosen_n = _completion_logprob(model, weights, row["chosen_ids"], row["chosen_labels"])
            rejected_logp, rejected_n = _completion_logprob(
                model, weights, row["rejected_ids"], row["rejected_labels"]
            )
            loss = dpo_pair_loss(
                chosen_logp, rejected_logp, ref_chosen, ref_rejected, kl_beta=kl_beta
            )
            token_count = (chosen_n + rejected_n).clamp(min=1)
            dpo_stats = {
                "token_kl": ((chosen_logp - ref_chosen) + (rejected_logp - ref_rejected)) / token_count,
                "seq_kl_chosen": chosen_logp - ref_chosen,
                "seq_kl_rejected": rejected_logp - ref_rejected,
                "reference_gap": (chosen_logp - ref_chosen) - (rejected_logp - ref_rejected),
            }
            if not math.isfinite(float(loss.detach())):
                with torch.no_grad():
                    log.append(
                        {
                            "step": step,
                            "loss": float(loss.detach()),
                            "lr": schedule.get_last_lr()[0],
                            "product_norm": lora_delta_norm(weights, adapter_config),
                            "delta_factor_norm": frobenius_norm_state(offsets),
                            **{key: float(value) for key, value in dpo_stats.items()},
                            **(log_extra() if log_extra else {}),
                        }
                    )
                break
        else:
            ids, labels = rows[row_idx]
            ids = ids.to(device)
            labels = labels.to(device)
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
                    **{key: float(value) for key, value in dpo_stats.items()},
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
    loss_kind: str = "sft",
    kl_beta: float = 0.0,
    train_meta: Path | str | None = None,
) -> dict[str, Any]:
    """Write ``seed + Δ`` after ``steps`` of :func:`optimize_edit` on the factors themselves as a PEFT leaf."""
    seed_dir = Path(seed_adapter)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = work / "factor_leaf"
    seed_state = load_adapter_state(seed_dir)
    adapter_config = {**load_adapter_config(seed_dir), "base_model_name_or_path": base_model}
    if loss_kind == "dpo":
        adapter_config = {**adapter_config, "lora_dropout": 0.0}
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
        loss_kind=loss_kind,
        kl_beta=kl_beta,
        train_meta=train_meta,
        user=user,
    )
    edited = {k: (seed_state[k].float() + offsets[k].detach().cpu()).to(seed_state[k].dtype) for k in seed_state}
    write_theta_adapter(edited, out_dir=out, adapter_config=adapter_config, overwrite=True)
    similarity = seed_similarity(seed_state, edited, adapter_config)
    payload = {
        "kind": "factor_edit_dpo" if loss_kind == "dpo" else "factor_edit",
        "loss_kind": loss_kind,
        "kl_beta": kl_beta,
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
    if loss_kind == "dpo":
        payload["edit_energy"] = edit_energy_bands(seed_state, edited, adapter_config)
    (work / "factor_meta.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload
