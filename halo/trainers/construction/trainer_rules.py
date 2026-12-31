"""Trainer construction refusals, pure reject_* functions over explicit inputs."""

from __future__ import annotations

import torch.nn as nn
from transformers.trainer_utils import SaveStrategy

from halo.config_validation import differs_from_default
from halo.data.collators.collator_rules import reject_multi_document_rows
from halo.data.collators.packing import DataCollatorWithFlattening, DataCollatorWithPacking
from halo.data.collators.tree_packing import DataCollatorWithTreePacking
from halo.distributed.context_parallel.config import CPConfigError
from halo.distributed.context_parallel.families import ULYSSES_GATED_DELTA_MAP
from halo.kernels.lowp.spec import LowpSpec
from halo.model_loading.dtype import has_packed_quantized_params
from halo.model_loading.parallel.lowp_compute import lowp_computing_modules, lowp_converted_modules
from halo.models.attention.gpt_oss_sinks import has_live_attention_sinks
from halo.models.attention.selection import effective_attn_implementation
from halo.models.external_tables import named_external_tables
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.modality import config_declares_multimodality
from halo.models.introspection.unwrapping import find_peft_model
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.family_specs import wraps_experts
from halo.models.mtp.head import find_mtp_head
from halo.models.peft_adapters import has_adapter_layers
from halo.optimizers.registry import NAMED_OPTIMIZER_BUILDERS, STOCK_ADAMW_OPTIMIZERS, optim_name

# FSDP2 shaping knobs only the trainer's own wrap implements; each one's unrequested value is its ParallelismConfig
# default.
FSDP_SHAPING_KNOBS = ("use_hsdp", "fsdp_reshard_after_forward", "fsdp_reshard_after_backward", "fsdp_defer_grad_sync")
INERT_AUX_LOSS_DETAIL = (
    "{trainer} computes its loss from the model's outputs (no ``labels`` forward), so the HuggingFace router aux "
    "loss is never added: expert load is left unbalanced and the run still materializes a [B*S, num_experts] "
    "router-logit tensor per MoE layer per forward."
)


def reject_unreachable_mtp_term(
    model,
    *,
    trainer: str,
    labelled_forward: bool,
    is_cp_mode: bool,
    pops_labels: bool,
    rows_per_forward: int,
    eval_rows_per_forward: int,
) -> None:
    """A head's term needs the model's forward to see the labels; elsewhere the head runs and pays for its layer and
    nothing trains it. A remote-code head (Ling-3.0's ``mtp_loss_scaling_factor``) also flattens rows before its shift,
    so past one row per forward each row's last position trains on the next row's token, and with no training check of
    its own it adds that term to ``eval_loss`` too."""
    factor = get_config_field(getattr(model, "config", None), "mtp_loss_scaling_factor") or 0
    head = find_mtp_head(model)
    if head is None and factor <= 0:
        return
    named = f"{type(head).__name__}" if head is not None else f"mtp_loss_scaling_factor={factor}"
    if head is not None and not any(param.requires_grad for param in head.parameters()):
        raise ValueError(
            f"freeze_layers_patterns or unfreeze_layers_patterns froze every parameter of {named}, so its term trains "
            "no head. Leave the head out of the patterns, or remove mtp_loss_weight."
        )
    if not labelled_forward:
        raise ValueError(
            f"{trainer} computes its loss from the model's outputs with no labels forward, so the MTP term of "
            f"{named} is never added. Train the head with the SFT script, or remove it from the model."
        )
    if is_cp_mode:
        raise ValueError(
            f"Context parallelism calls the model with labels=None, so the MTP term of {named} is never added. Train "
            "the head without context_parallel_size, or remove it from the model."
        )
    if pops_labels:
        raise ValueError(
            f"A label smoother or compute_loss_func takes the labels before the model call, so the MTP term of {named} "
            "is never added. Remove it, or train without the head."
        )
    if head is None:
        for field, rows in (
            ("per_device_train_batch_size", rows_per_forward),
            ("per_device_eval_batch_size", eval_rows_per_forward),
        ):
            if rows > 1:
                raise ValueError(
                    f"mtp_loss_scaling_factor={factor} with {field}={rows}: the release's remote head flattens rows "
                    f"before it shifts, so the last position of each row scores the next row's token, in training and "
                    f"in eval_loss alike. Set {field}: 1."
                )


def reject_cp_trainer_args(
    training_args,
    compute_metrics=None,
    preprocess_logits_for_metrics=None,
) -> None:
    """Raises ``CPConfigError`` on settings that re-derive the loss or a metric from ``(logits, labels)`` outside the
    CP wrapper, pairing this rank's logit chunk with full-length labels."""
    if getattr(training_args, "label_smoothing_factor", 0.0):
        raise CPConfigError(
            "label_smoothing_factor > 0 is not supported with Context Parallelism: the Trainer pops "
            "`labels` before the model call and smooths the loss itself, so the CP wrapper returns "
            "no loss and the smoother compares FULL-length labels against this rank's "
            "sequence-chunk logits. Set label_smoothing_factor=0, or train without CP."
        )

    if getattr(training_args, "loss_type", None) == "dft":
        raise CPConfigError(
            "loss_type='dft' is not supported with Context Parallelism: TRL implements it either by "
            "installing a compute_loss_func (the Trainer then pops `labels`, leaving the CP wrapper "
            "with no loss and the func with full-length labels) or, under Liger, by a "
            "`use_token_scaling` forward flag the CP wrapper's own loss ignores. Use "
            "loss_type='nll', or train without CP."
        )

    # Not gated on eval_strategy: a direct evaluate()/predict() can still reach the misaligned metric path.
    if compute_metrics is not None or preprocess_logits_for_metrics is not None:
        raise CPConfigError(
            "Evaluation under Context Parallelism is loss-only: compute_metrics / "
            "preprocess_logits_for_metrics receive this rank's sequence-chunk logits gathered "
            "against the full-length labels, so the two are misaligned. Drop them (eval_loss still "
            "reports), or evaluate from a saved checkpoint without CP."
        )


def reject_hybrid_cp_training(model, training_args, config, *, supported: bool, peft_config=None) -> None:
    """Refuse hybrid CP outside dense, unpacked, adapter-free CP2 SFT; existing attention-only CP is unchanged."""
    if not config.is_cp_mode or not isinstance(model, nn.Module):
        return
    model_config = model.config
    if not any(
        type(module).__name__ in ULYSSES_GATED_DELTA_MAP or type(module) in ULYSSES_GATED_DELTA_MAP.values()
        for module in model.modules()
    ):
        return
    if not supported:
        raise CPConfigError(
            "Hybrid GatedDeltaNet CP is supported by SFT only. Use the SFT trainer, or disable context_parallel_size."
        )
    if config_declares_multimodality(model_config):
        raise CPConfigError(
            "Hybrid CP supports text-only models. Load the text tower with text_only_model: true, or disable context_parallel_size."
        )
    if config.cp_size != 2 or has_routed_experts(model_config):
        raise CPConfigError(
            "Hybrid CP supports dense models at context_parallel_size: 2 only. Train other hybrid configurations without CP."
        )
    if (
        peft_config is not None
        or find_peft_model(model) is not None
        or has_adapter_layers(model)
        or config.expert_lora
        or has_packed_quantized_params(model)
    ):
        raise CPConfigError(
            "Hybrid CP supports full fine-tuning only. Disable PEFT/expert LoRA, or train adapters without CP."
        )
    if any(getattr(training_args, name, False) for name in ("packing", "padding_free")):
        raise CPConfigError("Hybrid CP has no document-boundary exchange. Disable packing and padding_free.")


def reject_conflicting_optimizer_choice(bf16_optimizer: bool, training_args) -> None:
    """The bf16 path would silently discard a toolkit-named ``optim``."""
    requested_optim = optim_name(training_args.optim if training_args is not None else None)
    if bf16_optimizer and requested_optim in NAMED_OPTIMIZER_BUILDERS:
        raise ValueError(
            f"bf16_optimizer=True and optim={requested_optim!r} both select an optimizer, and "
            f"the bf16 path wins — {requested_optim} would be silently discarded with nothing "
            f"in the log to say so. Pick one: drop bf16_optimizer to run {requested_optim}, or "
            f"drop optim to run AdamWBF16."
        )


def optimizer_params_in_model(optimizer, model) -> list:
    """The parameters of ``model`` that ``optimizer`` steps; empty without an optimizer."""
    if optimizer is None:
        return []
    in_model = {id(param) for param in model.parameters()}
    return [param for group in optimizer.param_groups for param in group["params"] if id(param) in in_model]


def reject_optimizer_over_replaced_params(optimizer_params, model) -> None:
    """``optimizer_params`` are the model's parameters a passed optimizer held before the mode setup. The FSDP2 wrap and
    the dtype cast of DTensor LoRA factors put new parameter objects in the model, and the optimizer would step the old
    ones with no error."""
    live = {id(param) for param in model.parameters()}
    replaced = sum(id(param) not in live for param in optimizer_params)
    if replaced:
        raise ValueError(
            f"The optimizer passed in optimizers= was built before the trainer set the model up, and the setup replaced "
            f"{replaced} of the {len(optimizer_params)} model parameters it holds, so its steps would not train them. "
            f"Let the trainer build the optimizer: set args.optim. With an optim of transformers' own, and without "
            f"expert parallelism, tensor-parallel LoRA or fp32_non_ep_params, a trainer that takes "
            f"optimizer_cls_and_kwargs builds that class under bf16_optimizer=False."
        )


def reject_stock_adamw_on_mixed_params(optim: str, config, model_config) -> None:
    """``aten._fused_adamw_`` raises 'mixed torch.Tensor and DTensor' at the first step where plain expert tensors meet
    FSDP2 DTensors. Read off the config so every PP stage agrees; ep1 experts FSDP2 shards, and a MoE family with no EP
    layer class, are uniformly DTensor."""
    if optim not in STOCK_ADAMW_OPTIMIZERS:
        return  # named/per-parameter optimizers carry their own gates
    if not (
        config.ep_group_size > 1
        or (
            wraps_experts(model_config, ep_layers_requested=config.needs_ep_layers) and not config.experts_fsdp_managed
        )
    ):
        return
    raise ValueError(
        f"optim={optim!r} cannot mix the plain-tensor expert FFN params (EP rank-local experts, "
        f"or the grouped-GEMM gate_proj_gmm/up_proj_gmm split at expert_parallel_size=1) with the "
        f"FSDP2 DTensor non-expert params: aten._fused_adamw_ raises 'mixed torch.Tensor and DTensor' "
        f"at the first step. Use AdamWBF16 (bf16=true, the production default, or "
        f"bf16_optimizer=true — its per-parameter path is DTensor-aware), or "
        f"fp32_non_ep_params=true for fp32 masters on the non-expert params only (experts stay "
        f"bf16). The stock AdamW runs where the parameters are uniform (dense models, and "
        f"expert_parallel_size=1 MoE without expert TP at the default fsdp_shard_ep1_experts), over "
        f"the parameters at the run's dtype: bf16 masters under bf16=true, not fp32."
    )


def reject_trainer_router_aux_loss_coef(training_args) -> None:
    """The balancing mode owns the term."""
    if training_args.router_aux_loss_coef is not None:
        raise ValueError(
            f"router_aux_loss_coef={training_args.router_aux_loss_coef} is set on the trainer config, but the "
            "router aux loss is owned by moe_balancing and the model config's own router_aux_loss_coef "
            "(model_init_kwargs). Unset it here."
        )


def reject_ep_layers_under_accelerate(ep_layers) -> None:
    if ep_layers:
        raise ValueError(
            "The model carries EP layers but this is an "
            "'accelerate launch' run: the EP layers require the mixin-managed FSDP2 path "
            "(torchrun). Launch with torchrun, or load the model with "
            "use_grouped_gemm=false to train it under accelerate."
        )


def reject_sync_ref_model_on_sharded_policy(training_args, *, sharded: bool) -> None:
    if sharded and getattr(training_args, "sync_ref_model", False):
        raise ValueError(
            "sync_ref_model is not supported under FSDP2/EP/TP: TRL's SyncRefModelCallback "
            "assumes an unwrapped policy. Disable sync_ref_model (use PEFT with ref_model=None, "
            "or precompute_ref_log_probs where available)."
        )


def reject_fsdp_knobs_under_qlora(config) -> None:
    """QLoRA skips FSDP2 (``fully_shard`` cannot wrap bnb's ``Params4bit``), so a multi-node ``use_hsdp`` would run a
    flat replicated all-reduce."""
    set_knobs = [name for name in FSDP_SHAPING_KNOBS if differs_from_default(config, name)]
    if set_knobs:
        raise ValueError(
            f"{', '.join(set_knobs)} cannot take effect under QLoRA: quantized 4-bit base "
            f"weights skip FSDP2 entirely (fully_shard cannot wrap bnb Params4bit), so the run "
            f"would silently use plain replicated gradient sync instead of the sharding the "
            f"config names. Remove the flag(s), or use plain LoRA / full fine-tuning."
        )


def reject_cp_packed_collator(collator, *, is_cp_mode: bool) -> None:
    """Ulysses drops ``attention_mask`` and calls flash-attn with no ``cu_seqlens``, so packed documents attend across
    each other. The collator factory applies the same rule; the two roots cover the completion-only variants."""
    if is_cp_mode and isinstance(collator, DataCollatorWithPacking | DataCollatorWithFlattening):
        raise ValueError(
            f"{type(collator).__name__} is incompatible with context parallelism: the Ulysses "
            f"path has no per-document boundaries, so packed sequences attend across each other. "
            f"Use a padding collator (padding_free/packing off) under CP."
        )


def reject_multi_document_collator(collator, model_config) -> None:
    """A packing collator that keeps its rows is a pipeline stage's; a tree row's plan has its own rules."""
    if isinstance(collator, DataCollatorWithTreePacking) or not isinstance(
        collator, DataCollatorWithPacking | DataCollatorWithFlattening
    ):
        return
    packing = isinstance(collator, DataCollatorWithPacking)
    reject_multi_document_rows(
        model_config,
        "packing" if packing else "padding_free",
        attn_impl=effective_attn_implementation(model_config),
        allow_cross_document_linear_attention=collator.allow_cross_document_linear_attention,
        keeps_packed_rows=packing and not collator.flatten_to_single_row,
        varlen_rows=True,
    )


def reject_reference_sinks_mismatch(model, ref_model, alternatives: str) -> None:
    """Attention sinks that differ from the policy's compute different log-probs for identical tokens, which biases the
    KL under every sharding."""
    if model is None or has_live_attention_sinks(model) == has_live_attention_sinks(ref_model):
        return
    policy_sinks, reference_sinks = (
        "live" if has_live_attention_sinks(side) else "not live" for side in (model, ref_model)
    )
    raise ValueError(
        f"The reference model and the policy disagree on attention sinks (policy: {policy_sinks}, "
        f"reference: {reference_sinks}), so they compute different log-probs for identical tokens and "
        "the KL term is biased on every token. Load the reference through load_frozen_reference_model "
        "with the policy's reset_sinks, as the training scripts do; a reference TRL builds itself keeps "
        f"the pretrained sinks live. Or hold none: {alternatives}"
    )


def _named(names: list[str]) -> str:
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


def verify_lowp_conversion(model, lowp: LowpSpec) -> None:
    """The model computes in low precision exactly when ``lowp`` is enabled. The loader keeps that in both directions
    (``apply_lowp_compute`` returns early when lowp is off and raises when it converts nothing), so a model that breaks
    it was built outside the loader: it would train unquantized, or fake-quantized under a config that says bf16. It
    counts as the loader does, so an EP layer on the per-expert loop path, which carries the format and never applies
    it, computes in bf16."""
    computing = lowp_computing_modules(model)
    if lowp.enabled and not computing:
        loop_path = lowp_converted_modules(model)
        if loop_path:
            raise ValueError(
                f"lowp_precision={lowp.precision!r}, but the model's only low-precision modules are "
                f"{len(loop_path)} EP layer(s) ({_named(loop_path)}) on the per-expert loop path, which never applies "
                f"the format, so it would train unquantized. Load the model with use_grouped_gemm: true, as the "
                f"loader requires under lowp."
            )
        raise ValueError(
            f"lowp_precision={lowp.precision!r}, but the model holds no low-precision module, so it would train "
            f"unquantized. A trainer applies no lowp to the model it is handed, nor to a model id it loads. Load the "
            f"model with load_distributed_model under this parallelism_config, as the training scripts do, and pass it."
        )
    if not lowp.enabled and computing:
        raise ValueError(
            f"The model holds {len(computing)} low-precision module(s) ({_named(computing)}), but "
            f"lowp_precision={lowp.precision!r}, so it would train fake-quantized under a config that says it does "
            f"not. Set lowp_precision to the precision it was converted to, or load it without one."
        )


def reject_inert_aux_loss_balancing(trainer_name: str, moe_balancing: str) -> None:
    """For a trainer whose loss never adds the router aux term, on a model whose forward would compute one."""
    if moe_balancing == "aux_loss":
        raise ValueError(
            f"moe_balancing='aux_loss' balances nothing on this trainer. "
            f"{INERT_AUX_LOSS_DETAIL.format(trainer=trainer_name)} Use "
            f"moe_balancing='bias_update' (aux-loss-free DeepSeek-V3 bias update, on families "
            f"whose EP layers support it) or moe_balancing='none'."
        )


def reject_unreloadable_best_model(training_args, config, model) -> None:
    """Decidable once PEFT is applied. Under EP/CP base weights load only at construction; FSDP2 over TP stacks a 2-D
    placement ``distribute_tensor`` does not invert for packed projections."""
    if not training_args.load_best_model_at_end:
        return
    # merge_expert_lora_on_save folds the adapter into a full base checkpoint, which the loader refuses.
    adapter_only = find_peft_model(model) is not None or config.expert_lora is not None
    if adapter_only and not config.merge_expert_lora_on_save:
        return
    is_moe = has_routed_experts(getattr(model, "config", None))
    if config.cp_size > 1 or (is_moe and config.needs_ep_layers):
        raise ValueError(
            "load_best_model_at_end is unsupported for this shape as a full fine-tune: under "
            "EP/CP base weights only load at construction, so the end-of-run best-model reload "
            "would be refused after the whole run, and the export would otherwise carry the "
            "LAST weights. Drop load_best_model_at_end and export the best checkpoint directly."
        )
    if config.tp_size > 1 and config.data_parallel_size > 1:
        raise ValueError(
            "load_best_model_at_end is unsupported under TP+DP as a full fine-tune: the best-model "
            "reload distributes each checkpoint tensor into the live DTensor placements, and FSDP2 "
            "over TP stacks a strided dp shard on the tp shard — a 2-D placement distribute_tensor "
            "does not invert for packed projections (right shape, wrong rows), so the end-of-run "
            "reload is refused. Drop load_best_model_at_end and export the best checkpoint "
            "directly, or run pure TP (tensor_parallel_size == world size), where the reload is "
            "supported."
        )


def reject_unusable_full_state_save_steps(training_args, full_state_save_steps: int | None) -> None:
    """Rotation keeps the newest ``save_total_limit`` checkpoints, one of them the best-model checkpoint when the run
    tracks one, so a limit below the saves per interval would delete the only full state before the next one."""
    if full_state_save_steps is None:
        return
    if not training_args.save_only_model or training_args.save_strategy != SaveStrategy.STEPS:
        raise ValueError(
            f"full_state_save_steps={full_state_save_steps} needs save_only_model: true and save_strategy: steps "
            f"(got save_only_model: {training_args.save_only_model}, save_strategy: "
            f"{SaveStrategy(training_args.save_strategy).value}). Without save_only_model every checkpoint is "
            f"already a full state, and only a steps strategy saves on a fixed interval. Set both, or remove "
            f"full_state_save_steps."
        )
    save_steps = training_args.save_steps
    if full_state_save_steps < 1 or save_steps < 1 or full_state_save_steps % save_steps:
        raise ValueError(
            f"full_state_save_steps={full_state_save_steps} is not a positive multiple of save_steps={save_steps}, "
            f"so no save would land on a full-state step. Set it to a multiple of a whole-number save_steps."
        )
    limit = training_args.save_total_limit
    tracks_best = training_args.metric_for_best_model is not None
    needed = full_state_save_steps // save_steps + tracks_best
    if limit is not None and 0 < limit < needed:
        raise ValueError(
            f"save_total_limit={limit} would rotate away the only full state before the next one is saved: "
            f"full_state_save_steps={full_state_save_steps} is {full_state_save_steps // save_steps} save(s) of "
            f"save_steps={save_steps} apart"
            f"{', and rotation keeps the best-model checkpoint in one more slot' if tracks_best else ''}. Set "
            f"save_total_limit to at least {needed}, or lower full_state_save_steps."
        )


def reject_unsaveable_external_tables(model, *, accelerate_manages_fsdp: bool) -> None:
    """Under accelerate-managed FSDP the base Trainer saves through ``save_pretrained``, which holds no table, so the
    run would end with no checkpoint that loads. A PEFT run saves adapters alone, which need no table."""
    if not accelerate_manages_fsdp or find_peft_model(model) is not None:
        return
    tables = [name for name, _ in named_external_tables(model)]
    if tables:
        raise ValueError(
            f"{type(model).__name__} holds external tables ({', '.join(tables[:2])}), which no state dict carries, "
            f"and under accelerate-managed FSDP every save of it goes through transformers' save_pretrained: no "
            f"checkpoint of this run would load. Launch with torchrun (FSDP2, or one process), whose gathered save "
            f"writes the tables, or train adapters (use_peft: true)."
        )


def reject_ep_gradient_checkpointing(ep_layers) -> None:
    unsupported = sorted(
        {type(module).__name__ for module in ep_layers if not module.FAMILY.supports_gradient_checkpointing}
    )
    if unsupported:
        raise ValueError(
            f"gradient_checkpointing=True is not supported with Expert Parallelism for "
            f"{', '.join(unsupported)}: the family declares supports_gradient_checkpointing=False; its page under "
            f"agent-docs/models/ gives the mechanism. Disable gradient_checkpointing for this model."
        )


def reject_batch_rebalance_on_dp_sharded_loader(training_args) -> None:
    """HF's ``batch_rebalance`` sampler shards batches over every process, not over data-parallel replicas."""
    if training_args.train_sampling_strategy != "batch_rebalance":
        return
    raise ValueError(
        "train_sampling_strategy='batch_rebalance' shards batches across every process, while this "
        "run's loader shards across data-parallel replicas (TP/CP/ETP/PP, or a pre-sharded "
        "dataset): ranks sharing a batch would draw different rows. Use 'random', 'sequential' "
        "or 'group_by_length'."
    )


def reject_dispatch_batches(dispatch_batches: bool | None, data_parallel_size: int, world_size: int) -> None:
    """accelerate's dispatching loader slices rank 0's batches by global rank."""
    if not dispatch_batches or data_parallel_size == world_size:
        return
    raise ValueError(
        f"accelerator_config.dispatch_batches: true slices rank 0's batches by global rank, but "
        f"this loader is sharded {data_parallel_size} ways over {world_size} ranks "
        f"(TP/CP/ETP siblings and pipeline peers share a data-parallel shard; a pre-sharded "
        f"dataset is each rank's own), so ranks would get the wrong rows. Set "
        f"accelerator_config.dispatch_batches: false."
    )
