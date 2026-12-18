"""Adam on a seed LoRA's factors, a short continued SFT polish, and hypernetwork training."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from huggingface_hub import hf_hub_download
from peft import PeftModel
from torch.func import functional_call
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from halo.checkpoint.tools.delta_lora import load_adapter_config, load_adapter_state, write_theta_adapter
from halo.data.completion_spans import PADDED_SPAN_POLICY, build_training_labels
from halo.data.pipeline.preference_pairs import aligned_preference_rows
from halo.models.latent_adapter import relative_frobenius_error, state_cosine
from halo.models.lora_factors import (
    DEFAULT_BASE_MODEL,
    DEFAULT_EDITOR_FILE,
    DEFAULT_EDITOR_REPO,
    DEFAULT_EMBED_MODEL,
    DEFAULT_HUB_TRAIN_STEPS,
    DEFAULT_LEAF_PATCH_STEPS,
    HUB_MODULE_IDS,
    LEAF_PATCH_KIND,
    MODULE_IDS,
    RULE_TYPE_IDS,
    USER_RULES,
    EditorNet,
    LeafPatchHypernetwork,
    RuleLoRAHypernetwork,
    default_leaf_patch_config,
    embed_rule_text,
    extract_attn_targets,
    extract_lora_targets,
    frobenius_norm_state,
    lora_delta_norm,
    lora_products,
    predict_lora_state,
    write_editor_adapter,
)

GD_MAX_STEPS = 320

GD_WARMUP_STEPS = 8

GD_MAX_LENGTH = 512

GD_LR = 1e-4

GD_SEED = 31

GD_LORA_ALPHA = 16

GD_LORA_DROPOUT = 0.05

GD_ASSISTANT_TEMPLATE = "<|im_start|>assistant\n"


def completion_label_ids(
    tokenizer: Any,
    text: str,
    *,
    max_length: int = GD_MAX_LENGTH,
    assistant_template: str = GD_ASSISTANT_TEMPLATE,
) -> tuple[Any, Any]:
    """``input_ids`` and ``labels`` with Halo ``PADDED_SPAN_POLICY`` completion-only masking."""
    enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
    input_ids_batch = enc.input_ids
    labels_batch = build_training_labels(
        input_ids_batch,
        tokenizer,
        assistant_template,
        train_on_completions_only=True,
        span_policy=PADDED_SPAN_POLICY,
    )
    return input_ids_batch[0], labels_batch[0]


def sft_texts(train_data: Path | str, tokenizer: Any) -> list[str]:
    """Chat-templated training texts, one per JSONL row, as the GD leaf trains on them."""
    texts = []
    for line in Path(train_data).read_text().splitlines():
        if not line.strip():
            continue
        texts.append(
            tokenizer.apply_chat_template(
                json.loads(line)["messages"],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        )
    return texts


def train_gd_leaf(
    *,
    base_model: str,
    parent_adapter: Path | str,
    train_data: Path | str,
    out_dir: Path | str,
    max_steps: int = GD_MAX_STEPS,
    warmup_steps: int = GD_WARMUP_STEPS,
    max_length: int = GD_MAX_LENGTH,
    lr: float = GD_LR,
    seed: int = GD_SEED,
) -> Path:
    """Continue PEFT LoRA from ``parent_adapter`` on ``train_data``; save under ``out_dir``."""
    parent = Path(parent_adapter)
    out = Path(out_dir)
    if out.exists() and (out / "adapter_config.json").is_file():
        return out
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = Dataset.from_list([{"text": text} for text in sft_texts(train_data, tokenizer)])

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, str(parent), is_trainable=True)
    model.train()

    work = out / "_train"
    config = SFTConfig(
        output_dir=str(work),
        max_steps=max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        logging_steps=max(1, max_steps // 40),
        logging_first_step=True,
        save_strategy="steps",
        save_steps=max_steps,
        save_total_limit=1,
        save_only_model=True,
        report_to=[],
        seed=seed,
        bf16=True,
        max_length=max_length,
        dataset_text_field="text",
        packing=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(out))
    return out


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
    """Sigmoid DPO on summed completion log-probs. Same gap as :func:`halo.data.pipeline.preference_pairs.dpo_loss_value`.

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
            loss = dpo_pair_loss(chosen_logp, rejected_logp, ref_chosen, ref_rejected, kl_beta=kl_beta)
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


def _editor_from_ckpt(
    ckpt: Any,
    *,
    device: str | torch.device,
    path: str | Path,
) -> EditorNet:
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or "config" not in ckpt:
        raise ValueError(f"editor checkpoint missing state_dict/config: {path}")
    cfg = dict(ckpt["config"])
    model: EditorNet = LeafPatchHypernetwork(cfg) if cfg.get("kind") == LEAF_PATCH_KIND else RuleLoRAHypernetwork(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model


def load_editor(
    *,
    repo_id: str = DEFAULT_EDITOR_REPO,
    filename: str = DEFAULT_EDITOR_FILE,
    device: str | torch.device = "cpu",
) -> RuleLoRAHypernetwork:
    """Download and load the broadfield Qwen3-0.6B LoRA hypernetwork."""
    path = hf_hub_download(repo_id, filename)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = _editor_from_ckpt(ckpt, device=device, path=path)
    if not isinstance(model, RuleLoRAHypernetwork):
        raise TypeError(f"Hub editor expected RuleLoRAHypernetwork, got {type(model).__name__}")
    return model


def load_editor_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> EditorNet:
    """Load a local editor checkpoint (``state_dict`` + ``config``)."""
    ckpt_path = Path(path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return _editor_from_ckpt(ckpt, device=device, path=ckpt_path)


def export_editor_lora(
    *,
    work_dir: Path | str,
    user: str | None = None,
    rule_type: str | None = None,
    rule_weight: float | None = None,
    description: str | None = None,
    base_model: str = DEFAULT_BASE_MODEL,
    editor_repo: str = DEFAULT_EDITOR_REPO,
    editor_file: str = DEFAULT_EDITOR_FILE,
    embed_model: str = DEFAULT_EMBED_MODEL,
    editor: EditorNet | None = None,
    embedding: torch.Tensor | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Infer one editor leaf adapter from a user id or explicit rule text."""
    if user is not None:
        if user not in USER_RULES:
            raise ValueError(f"unknown user {user!r}; expected one of {sorted(USER_RULES)}")
        rule = USER_RULES[user]
        rule_type = rule_type or rule["rule_type"]
        rule_weight = float(rule_weight if rule_weight is not None else rule["weight"])
        description = description or rule["description"]
    if rule_type is None or description is None:
        raise ValueError("export_editor_lora needs user= or rule_type+description")
    if rule_weight is None:
        rule_weight = 0.9

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = work / "editor_leaf"
    model = editor or load_editor(repo_id=editor_repo, filename=editor_file, device=device)
    emb = embedding if embedding is not None else embed_rule_text([description], model_id=embed_model)[0]
    state = predict_lora_state(
        model,
        embedding=emb,
        rule_type=rule_type,
        weight=rule_weight,
        device=device,
    )
    rank = int(model.config["lora_rank"])
    editor_kind = model.config.get("kind") or "hub_rule_lora"
    target_modules = list(MODULE_IDS if editor_kind == LEAF_PATCH_KIND else HUB_MODULE_IDS)
    adapter_dir = write_editor_adapter(
        state,
        out_dir=out,
        base_model=base_model,
        rank=rank,
        target_modules=target_modules,
    )
    adapter_config = json.loads((adapter_dir / "adapter_config.json").read_text())
    delta_norm = lora_delta_norm(state, adapter_config)
    factor_norm = frobenius_norm_state(state)
    energy = {
        "delta_norm": delta_norm,
        "factor_norm": factor_norm,
        "verdict": "editor",
        "kept_weighted": None,
        "kept_weighted_at": {},
    }
    gate = {
        "ok": True,
        "rank": rank,
        "min_kept": None,
        "kept": None,
        "reason": "editor_inferred",
    }
    # Leaf-patch ckpts are local; do not claim the Hub try-1 repo as their source.
    hub_repo = None if editor_kind == LEAF_PATCH_KIND else editor_repo
    hub_file = None if editor_kind == LEAF_PATCH_KIND else editor_file
    payload = {
        "kind": "editor",
        "method": "editor",
        "editor_kind": editor_kind,
        "base_model": base_model,
        "editor_repo": hub_repo,
        "editor_file": hub_file,
        "embed_model": embed_model,
        "user": user,
        "rule_type": rule_type,
        "rule_weight": rule_weight,
        "description": description,
        "adapter_out": str(out),
        "rank": rank,
        "target_modules": target_modules,
        "energy": energy,
        "gate": gate,
        "delta_norm": delta_norm,
        "factor_norm": factor_norm,
        "n_tensors": len(state),
    }
    (work / "editor_meta.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def train_editor(
    *,
    target_adapter: Path | str,
    description: str,
    rule_type: str = "Persona",
    rule_weight: float = 0.9,
    out_ckpt: Path | str,
    steps: int = DEFAULT_HUB_TRAIN_STEPS,
    lr: float = 1e-3,
    editor_repo: str = DEFAULT_EDITOR_REPO,
    editor_file: str = DEFAULT_EDITOR_FILE,
    embed_model: str = DEFAULT_EMBED_MODEL,
    device: str = "cpu",
) -> dict[str, Any]:
    """Light regression of Hub hypernet tiles onto a target PEFT adapter (k/v exact)."""
    target = Path(target_adapter)
    model = load_editor(repo_id=editor_repo, filename=editor_file, device=device)
    model.train()
    emb = embed_rule_text([description], model_id=embed_model)[0].to(device)
    type_id = torch.tensor([RULE_TYPE_IDS[rule_type]], device=device)
    w = torch.tensor([float(rule_weight)], dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    # Average k/v targets across layers (Hub hypernet is layer-shared; attn-only).
    rank = int(model.config["lora_rank"])
    attn = extract_attn_targets(target, rank=rank)
    targets: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for module in ("k_proj", "v_proj"):
        layer_map = attn.get(module) or {}
        if not layer_map:
            continue
        layers = sorted(int(k) for k in layer_map)
        a_mean = torch.stack([layer_map[str(layer)][0] for layer in layers]).mean(0).to(device)
        b_mean = torch.stack([layer_map[str(layer)][1] for layer in layers]).mean(0).to(device)
        targets[module] = (a_mean, b_mean)

    if not targets:
        raise ValueError(f"no k_proj/v_proj tensors found in {target}")

    losses: list[float] = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = emb.new_zeros(())
        for module, (a_t, b_t) in targets.items():
            mid = HUB_MODULE_IDS[module]
            a_p, b_p = model(emb.unsqueeze(0), type_id, torch.tensor([mid], device=device), w)
            loss = loss + ((a_p[0] - a_t) ** 2).mean() + ((b_p[0] - b_t) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))

    out = Path(out_ckpt)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": model.config}, out)
    model.eval()
    return {
        "out_ckpt": str(out),
        "steps": steps,
        "final_loss": losses[-1] if losses else None,
        "loss_curve": losses[:: max(1, len(losses) // 16)],
        "modules": sorted(targets),
        "description": description,
        "rule_type": rule_type,
        "editor_kind": "hub_rule_lora",
    }


def train_leaf_patch_editor(
    *,
    examples: list[dict[str, Any]],
    out_ckpt: Path | str,
    steps: int = DEFAULT_LEAF_PATCH_STEPS,
    lr: float = 1e-3,
    rank: int = 8,
    embed_model: str = DEFAULT_EMBED_MODEL,
    device: str = "cpu",
    seed: int = 0,
) -> dict[str, Any]:
    """Joint MSE distill of ``LeafPatchHypernetwork`` onto residual/GD attn+MLP adapters.

    Each example needs ``target_adapter``, ``description`` (or ``descriptions``),
    ``rule_type``, and ``rule_weight``. Targets cover all seven MODULE_IDS.
    """
    if not examples:
        raise ValueError("train_leaf_patch_editor needs at least one example")

    model = LeafPatchHypernetwork(default_leaf_patch_config(rank=rank))
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)

    packed: list[dict[str, Any]] = []
    all_texts: list[str] = []
    text_index: list[tuple[int, int]] = []
    for ex_i, ex in enumerate(examples):
        texts = list(ex.get("descriptions") or [ex["description"]])
        for t_i, text in enumerate(texts):
            text_index.append((ex_i, t_i))
            all_texts.append(str(text))
        packed.append(
            {
                "rule_type": ex.get("rule_type") or "Persona",
                "rule_weight": float(ex.get("rule_weight") if ex.get("rule_weight") is not None else 0.9),
                "targets": extract_lora_targets(ex["target_adapter"], rank=rank, modules=MODULE_IDS),
                "target_adapter": str(ex["target_adapter"]),
            }
        )

    embeds = embed_rule_text(all_texts, model_id=embed_model)
    emb_by_ex_text = dict(zip(text_index, embeds, strict=True))

    losses: list[float] = []
    for _ in range(steps):
        pick = int(torch.randint(0, len(text_index), (1,), generator=rng).item())
        ex_i, t_i = text_index[pick]
        ex = packed[ex_i]
        emb = emb_by_ex_text[(ex_i, t_i)].to(device)
        type_id = torch.tensor([RULE_TYPE_IDS[ex["rule_type"]]], device=device)
        w = torch.tensor([ex["rule_weight"]], dtype=torch.float32, device=device)
        opt.zero_grad(set_to_none=True)
        loss = emb.new_zeros(())
        n_terms = 0
        for module, layer_map in ex["targets"].items():
            if not layer_map:
                continue
            layers = sorted(int(k) for k in layer_map)
            layer_ids = torch.tensor(layers, device=device)
            n = len(layers)
            emb_b = emb.unsqueeze(0).expand(n, -1)
            type_b = type_id.expand(n)
            w_b = w.expand(n)
            a_p, b_p = model.forward_module(emb_b, type_b, layer_ids, module, w_b)
            a_t = torch.stack([layer_map[str(layer)][0] for layer in layers]).to(device)
            b_t = torch.stack([layer_map[str(layer)][1] for layer in layers]).to(device)
            loss = loss + ((a_p - a_t) ** 2).mean() + ((b_p - b_t) ** 2).mean()
            n_terms += 1
        if n_terms == 0:
            raise ValueError("no attn+MLP targets available for leaf-patch train step")
        loss = loss / n_terms
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))

    out = Path(out_ckpt)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": model.config}, out)
    model.eval()
    return {
        "out_ckpt": str(out),
        "steps": steps,
        "final_loss": losses[-1] if losses else None,
        "loss_curve": losses[:: max(1, len(losses) // 16)],
        "rank": rank,
        "n_layers": int(model.config["num_layers"]),
        "n_modules": len(MODULE_IDS),
        "modules": sorted(MODULE_IDS),
        "n_examples": len(examples),
        "n_text_rows": len(all_texts),
        "targets": [p["target_adapter"] for p in packed],
        "editor_kind": LEAF_PATCH_KIND,
    }
