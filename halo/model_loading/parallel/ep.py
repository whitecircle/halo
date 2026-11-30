"""Expert-parallel loads: each rank streams only its expert slice from safetensors, or, where the lazy path
cannot read the checkpoint, loads the whole model through ``from_pretrained`` and patches its MoE layers. A random init
draws only the rank's slice the same way, or the whole model where the lazy path is off."""

from __future__ import annotations

import logging
from collections import Counter
from functools import partial

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from halo.checkpoint.reading import has_whole_model_weight_file
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.dtype import resolve_load_dtype
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.lazy_safetensors.materialization import WeightAction, WeightPlan, stranded_on_meta
from halo.model_loading.lazy_safetensors.meta_shell import build_config_meta_shell, instantiate_on_meta
from halo.model_loading.parallel.expert_fuser import ExpertFuser
from halo.model_loading.parallel.frozen_experts import apply_frozen_bank_slots
from halo.model_loading.parallel.lazy_load import load_planned_weights
from halo.model_loading.parallel.lazy_plan import (
    FUSED_EXPERT_KEY_PATTERN,
    LAZY_NESTED_EXPERT_KEYS,
    ExpertKeyLayout,
    LazyLoadPlan,
    agree_lazy_load,
    lazy_load_blocker,
    lazy_load_prologue,
)
from halo.model_loading.parallel.model_source import ModelSource, reject_ep_sharded_checkpoint
from halo.model_loading.parallel.sharded_init import (
    build_random_init_plan,
    draw_planned_weights_,
    random_init_blocker,
)
from halo.model_loading.parallel.whole_model import (
    cast_loaded_parameters,
    load_whole_model,
    move_model_to_local_device,
)
from halo.models.moe.config_fields import require_expert_count
from halo.runtime.filesystem import fs_aware_main_first
from halo.runtime.load_coordination import joined_node_load, timed_global_load
from halo.runtime.ranks import get_global_rank, is_global_main_process

logger = logging.getLogger(__name__)


def _check_fused_experts_mapped(base: LazyLoadPlan) -> None:
    """Fail loud when a fused checkpoint's expert weights all missed the model's namespace; a silently empty expert
    plan would train fresh experts on real attention."""
    if base.expert_layout != ExpertKeyLayout.FUSED or any(p.action is WeightAction.EXPERT_SHARD for p in base.plans):
        return
    sample = next((key for key in base.weight_map if FUSED_EXPERT_KEY_PATTERN.search(key)), None)
    if sample is not None:
        raise RuntimeError(
            "The checkpoint contains fused expert weights, but none map to the instantiated model. "
            f"Example unmapped checkpoint key: {sample!r}. Check the checkpoint-to-model namespace mapping."
        )


def _meta_shell(
    model_name_or_path: str,
    model_class,
    config,
    *,
    dtype,
    trust_remote_code: bool,
    frozen_quantized_experts: bool,
    **model_kwargs,
) -> nn.Module:
    """The meta shell the lazy plan targets; frozen experts trade their bf16 weights for the release's packed slots.
    That shell is built from the config alone: a meta ``from_pretrained`` checks the packed release tensors against the
    bf16 expert shapes and refuses them."""
    shell = instantiate_on_meta(
        model_name_or_path,
        model_class,
        config,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        config_only=frozen_quantized_experts,
        **model_kwargs,
    )
    if frozen_quantized_experts:
        apply_frozen_bank_slots(shell, model_name_or_path)
    return shell


def load_ep_model_lazy(
    model_name_or_path: str,
    ep_config: EPConfig,
    config,
    dtype=None,
    trust_remote_code: bool = True,
    model_class=None,
    keep_fp32_params: bool = False,
    preserve_checkpoint_precision: bool = False,
    frozen_quantized_experts: bool = False,
    **model_kwargs,
) -> nn.Module:
    """COLLECTIVE: stream a MoE from safetensors, each rank reading only its expert slice or fusing only its experts,
    then EP-patch. ``preserve_checkpoint_precision`` (a resume) requires every fp32 master restored;
    ``frozen_quantized_experts`` keeps the release's packed experts as frozen banks."""
    model_class = model_class or AutoModelForCausalLM
    rank = get_global_rank()
    logger.info(f"[Rank {rank}] EP lazy loader: {model_name_or_path}")

    base = lazy_load_prologue(
        model_name_or_path,
        config,
        ep_config,
        dtype=dtype,
        meta_init_phase="ep_lazy_meta_init",
        build_meta_shell=lambda _incomplete: _meta_shell(
            model_name_or_path,
            model_class,
            config,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            frozen_quantized_experts=frozen_quantized_experts,
            **model_kwargs,
        ),
    )
    # Before the absent-module sweep, which would otherwise re-initialize the whole model first.
    _check_fused_experts_mapped(base)

    def report(plans: list[WeightPlan], fused_keys: set[str]) -> None:
        if fused_keys:
            logger.info(f"[Rank {rank}] Fused {len(fused_keys)} expert parameters from individual keys")
        counts = Counter(plan.action for plan in plans)
        logger.info(
            f"[Rank {rank}] Loading: {counts[WeightAction.EXPERT_SHARD]} expert-sharded, "
            f"{counts[WeightAction.REPLICATE]} replicated, {counts[WeightAction.IGNORE]} ignored, "
            f"{len(fused_keys)} fused"
        )

    weights_already_sharded = load_planned_weights(
        base,
        base.plans,
        model_path=model_name_or_path,
        ep_config=ep_config,
        keep_fp32_params=keep_fp32_params,
        preserve_checkpoint_precision=preserve_checkpoint_precision,
        what=f"EP lazy load from {model_name_or_path}",
        label=f"EP lazy load (rank {rank})",
        report=report,
        fuser=(
            ExpertFuser(ep_config.expert_start_idx, ep_config.expert_end_idx)
            if base.expert_layout == ExpertKeyLayout.PER_EXPERT
            else None
        ),
    )

    logger.info(f"[Rank {rank}] Applying EP patching...")
    # Derived: a checkpoint whose expert keys match no pattern is planned REPLICATE, and asserting sharded
    # there would give every rank global experts 0..E_local-1.
    model = apply_ep_layers(base.model, ep_config, weights_already_sharded=weights_already_sharded)
    finalize_loaded_model(model, weights_dir=model_name_or_path)
    logger.info(f"[Rank {rank}] EP lazy loading complete")
    return model


def _load_ep_model_huggingface(
    source: ModelSource,
    pc: ParallelismConfig,
    ep_config: EPConfig,
    model_class,
    from_pretrained_kwargs: dict,
    *,
    preserve_checkpoint_precision: bool,
) -> nn.Module:
    """COLLECTIVE: the whole model through ``from_pretrained``, a node's ranks at a time, EP-patched before it moves to
    the device. Conversion results are anonymous CPU tensors, not mmap views, so a converted family stages its whole
    expert set per rank."""
    kwargs = dict(from_pretrained_kwargs)
    config = kwargs["config"]
    num_experts = require_expert_count(config)
    if is_global_main_process():
        if source.random_init_seed is None:
            logger.info(f"[Rank 0] Loading model for EP: {source.name}")
        logger.info(f"[Rank 0] Model has {num_experts} experts")
        logger.info("[Rank 0] Waiting for the per-node model load throttle...")
    if ep_config.num_experts is None:
        ep_config.finalize_expert_assignment(num_experts)
    kwargs["dtype"] = resolve_load_dtype(kwargs.get("dtype"), config)
    model = load_whole_model(
        model_class,
        source,
        pc,
        load_phase="EP model load",
        ep_config=ep_config,
        preserve_checkpoint_precision=preserve_checkpoint_precision,
        before_move=partial(apply_ep_layers, ep_config=ep_config),
        **kwargs,
    )
    if is_global_main_process():
        logger.info("[Rank 0] Model loaded successfully")
    return model


def load_ep_model_random_init(
    source: ModelSource,
    pc: ParallelismConfig,
    ep_config: EPConfig,
    model_class,
    from_pretrained_kwargs: dict,
) -> nn.Module:
    """COLLECTIVE: a keyed random init in which each rank draws only what it keeps, its slice of every expert bank and
    the rest of the model, on CPU, then EP-patches it and moves it to its device. The values are the whole-model
    draw's, so the job starts where ``ep_lazy_loading: false`` or ep1 would."""
    rank = get_global_rank()
    kwargs = from_pretrained_kwargs
    config = kwargs["config"]
    dtype = resolve_load_dtype(kwargs.get("dtype"), config)
    if ep_config.num_experts is None:
        ep_config.finalize_expert_assignment(require_expert_count(config))
    # A store rendezvous: remote code resolves once per filesystem. Some constructors draw on CPU before the shell takes
    # their tensors, and the global generator is left as it was, as build_keyed_model leaves it.
    with fs_aware_main_first("ep_random_init_meta"), torch.random.fork_rng(devices=[]):
        shell = build_config_meta_shell(
            model_class or AutoModelForCausalLM,
            config,
            dtype,
            trust_remote_code=kwargs.get("trust_remote_code", True),
            revision=kwargs.get("revision"),
            attn_implementation=kwargs.get("attn_implementation"),
        )
    base = build_random_init_plan(shell, ep_config, dtype)
    counts = Counter(plan.action for plan in base.plans)
    logger.info(
        f"[Rank {rank}] Keyed random init of experts [{ep_config.expert_start_idx}, {ep_config.expert_end_idx}): "
        f"{counts[WeightAction.EXPERT_SHARD]} expert-sharded, {counts[WeightAction.REPLICATE]} whole, "
        f"{counts[WeightAction.IGNORE]} other ranks'"
    )
    # Node-throttled as load_whole_model's draw is: a rank holds its CPU copy until the move, so a node's ranks draw a
    # batch at a time. The region is collective-free, and its exit raises a rank's failure on every rank.
    with joined_node_load(f"Keyed random init of {type(shell).__name__}", pc.max_concurrent_loading):
        weights_already_sharded = draw_planned_weights_(
            shell, base.plans, seed=source.random_init_seed, what=type(shell).__name__
        )
        # The cast the whole-model draw takes, so both routes hold the same values at the same dtypes.
        cast_loaded_parameters(shell, dtype, keep_fp32=pc.fp32_non_ep_params, ep_wrapped=True)
        model = apply_ep_layers(shell, ep_config, weights_already_sharded=weights_already_sharded)
        stranded = stranded_on_meta(model, f"EP random init (rank {rank})")
        if stranded is not None:
            raise RuntimeError(stranded)
        model = move_model_to_local_device(model)
    finalize_loaded_model(model, weights_dir=None)
    logger.info(f"[Rank {rank}] EP random init complete")
    return model


def load_ep_model(
    source: ModelSource,
    pc: ParallelismConfig,
    model_class,
    from_pretrained_kwargs: dict,
    *,
    preserve_checkpoint_precision: bool,
) -> nn.Module:
    """COLLECTIVE: a MoE distributed by EP, streamed lazily where allowed and readable, else through
    ``from_pretrained``. ``preserve_checkpoint_precision`` marks a full-finetune resume and makes fp32-master coverage
    strict. A random init draws each rank's slice under the same rule, else the whole model."""
    # First: ep_config() builds the EP groups on every rank, which no per-rank filesystem probe may precede.
    ep_config = pc.ep_config()
    main = is_global_main_process()
    if source.random_init_seed is not None:
        blocker = None if pc.ep_lazy_loading else "ep_lazy_loading_off"
        blocker = blocker or random_init_blocker(from_pretrained_kwargs["config"])
        if blocker is None:
            if main:
                logger.info("[Rank 0] init_from_scratch: keyed random init of each rank's slice, then the EP patch")
            return timed_global_load(
                "EP",
                "random_init_sharded",
                lambda: load_ep_model_random_init(source, pc, ep_config, model_class, from_pretrained_kwargs),
            )
        # Every rank draws the whole model on CPU, and apply_ep_layers keeps its experts.
        if main:
            logger.info(f"[Rank 0] init_from_scratch: keyed random init of the whole model (reason={blocker})")
        method = f"random_init_whole_model_{blocker}"
    elif not pc.ep_lazy_loading:
        reject_ep_sharded_checkpoint(source)
        if main:
            logger.info(
                "[Rank 0] EP lazy loading disabled — using HuggingFace from_pretrained + EP patch "
                "(higher CPU RAM than lazy safetensors path)"
            )
        method = "huggingface_ep_lazy_disabled"
    elif agree_lazy_load(source, frozen_quantized_experts=pc.frozen_quantized_experts):
        if main:
            logger.info(f"[Rank 0] Using lazy safetensors loader from {source.local_dir}")
        return timed_global_load(
            "EP",
            "lazy_safetensors",
            lambda: load_ep_model_lazy(
                source.local_dir,
                ep_config,
                model_class=model_class,
                keep_fp32_params=pc.fp32_non_ep_params,
                preserve_checkpoint_precision=preserve_checkpoint_precision,
                frozen_quantized_experts=pc.frozen_quantized_experts,
                **from_pretrained_kwargs,
            ),
        )
    else:
        # A declared blocker is the checkpoint's property (from_pretrained is its route); missing safetensors is an
        # environment problem costing every rank the full checkpoint in RAM.
        if not has_whole_model_weight_file(source.local_dir, safetensors_only=True):
            fallback_reason, log = "no_safetensors", logger.warning
        else:
            blocker = lazy_load_blocker(source.local_dir, frozen_quantized_experts=pc.frozen_quantized_experts)
            fallback_reason, log = blocker or LAZY_NESTED_EXPERT_KEYS, logger.info
        if pc.frozen_quantized_experts:
            raise ValueError(
                f"frozen_quantized_experts needs the lazy safetensors loader, which {source.local_dir} cannot take "
                f"({fallback_reason})."
            )
        if main:
            log(f"[Rank 0] Using HuggingFace from_pretrained + EP patch (reason={fallback_reason})")
        method = f"huggingface_ep_fallback_{fallback_reason}"
    return timed_global_load(
        "EP",
        method,
        lambda: _load_ep_model_huggingface(
            source,
            pc,
            ep_config,
            model_class,
            from_pretrained_kwargs,
            preserve_checkpoint_precision=preserve_checkpoint_precision,
        ),
    )
