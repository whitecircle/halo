"""The refusals a load runs before it reads a weight, since ``ParallelismConfig`` is model-blind and these faults
otherwise surface minutes and several collectives into a job."""

from __future__ import annotations

import copy

import torch

from halo.distributed.context_parallel.model_rules import reject_unsupported_ulysses_model
from halo.distributed.expert_parallel.deepep.capacity import (
    ep_dispatch_capacity,
    reject_oversized_dispatch,
)
from halo.distributed.expert_parallel.mok import require_mok
from halo.distributed.parallelism_config import ParallelismConfig
from halo.distributed.parallelism_rules import reject_custom_parallelism_under_accelerate
from halo.distributed.tensor_parallel.parallelize_attention import (
    reject_unshardable_tp_model,
    validate_tp_head_divisibility,
)
from halo.env import is_accelerate_launch
from halo.kernels.lowp.spec import LowpSpec
from halo.model_loading.lazy_safetensors.meta_shell import MetaShellBuildError, instantiate_on_meta
from halo.model_loading.parallel.frozen_experts import reject_frozen_expert_lora, reject_frozen_experts_family
from halo.model_loading.parallel.model_source import ModelSource
from halo.model_loading.parallel.tp import uses_attention_only_tp
from halo.model_loading.quantization_routes import reject_undecodable_quantization
from halo.models.attention.gpt_oss_sinks import SinksPolicy, reject_trainable_sinks_without_sinks, uses_gpt_oss_sinks
from halo.models.external_tables import EXTERNAL_TABLES_STAMP
from halo.models.introspection.config_access import text_config
from halo.models.introspection.context_window import context_window_from_config
from halo.models.introspection.model_classes import is_remote_code_class
from halo.models.moe.config_fields import (
    has_routed_experts,
    resolve_expert_count,
    resolve_expert_ffn_width,
)
from halo.models.moe.family_specs import MOE_FAMILY_SPECS, find_moe_family_spec_for_config
from halo.runtime.ranks import has_process_group

# A config.json transformers' own save wrote for a remote-code class that declares no model_type carries none.
_UNTYPED_CONFIG_REMEDY = (
    "If it was saved from a family Halo supports, write that release's model_type into its config.json (Halo's own "
    "saves write it)"
)


def _untyped_config_cause(model_config) -> str:
    return f"this {type(model_config).__name__}'s config.json names no model_type, so no Halo family spec claims it"


def _divisors_up_to(value: int, ceiling: int) -> list[int]:
    """Divisors of ``value`` in ``2..ceiling``, the sizes a rejection may suggest; 1 means no expert
    parallelism, which is no answer to "pick a working ep_size"."""
    return [d for d in range(2, min(value, ceiling) + 1) if value % d == 0]


def _reject_undispatchable_token_budget(pc: ParallelismConfig, model_config) -> None:
    """Refuse a per-rank token budget the first MoE dispatch would refuse, sized off
    ``ep_rows_per_device × max_length``. ``max_length: null`` resolves against ``config.json``, the largest budget a
    run can declare, so it cannot switch the gate off."""
    if pc.ep_size <= 1 or pc.ep_rows_per_device <= 0:
        return
    max_length = pc.ep_declared_max_length or context_window_from_config(model_config)
    if not max_length:
        # max_length: null on a config that states no window leaves nothing to judge against.
        return
    # The rows are one forward's, so one microbatch's under PP. CP never meets a cross-domain group, so it divides
    # nothing here.
    tokens_per_rank = pc.ep_rows_per_device * max_length
    capacity = ep_dispatch_capacity(tokens_per_rank)
    try:
        reject_oversized_dispatch(capacity, spans_domains=pc.requires_rdma)
    except ValueError as exc:
        length_note = "" if pc.ep_declared_max_length else " (no length cap → the model's context window)"
        rows_lever = "raise pipeline_microbatches" if pc.pp_size > 1 else "lower per_device_train_batch_size"
        raise ValueError(
            f"Either {rows_lever} or lower the row-length cap (max_length, or "
            f"max_prompt_length + max_completion_length where those two bound a row) — or "
            f"raise HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK. This run's "
            f"declared token budget cannot be dispatched: {pc.ep_rows_per_device} row(s)/forward × "
            f"{max_length} tokens/row{length_note} gives {tokens_per_rank} tokens/rank, "
            f"sized to a {capacity}-token DeepEP arena on an EP group of {pc.ep_group_size} rank(s) (ep_scope={pc.ep_scope}, nvlink_domain_size="
            f"{pc.nvlink_domain_size}, cross-domain — Gin/RDMA). "
            f"{exc}"
        ) from exc


def reject_unsupported_run(pc: ParallelismConfig, dtype: torch.dtype) -> None:
    """Refuse EP/CP/TP/PP under ``accelerate launch`` (the trainer's own axis set, reached first so the
    message can name the launcher), a run dtype other than bf16 under ``moe_backend: mok``, and fp32 training under
    Expert Parallelism."""
    reject_custom_parallelism_under_accelerate(pc)
    if pc.moe_backend == "mok" and dtype != torch.bfloat16:
        raise ValueError(
            f"moe_backend='mok' cannot run a {dtype} run: MoK's kernels compute the routed experts in bf16 or MXFP8 "
            f"whatever the run's dtype, so the experts would train at another precision than the rest of the model. "
            f"Train in bf16."
        )
    # DeepEP's dispatch buffer is sized for 2-byte tokens, so fp32 trips a raw C++ assert naming neither fp32 nor the
    # config. Keyed on ep_size, as pure ETP folds into has_ep_group but never reaches the transport.
    if dtype == torch.float32 and pc.ep_size > 1:
        raise ValueError(
            f"fp32 training is not supported under Expert Parallelism "
            f"(expert_parallel_size={pc.ep_size}): DeepEP's dispatch buffer is sized "
            f"for 2-byte tokens and asserts on 4-byte ones. Train in bf16 (the toolkit default) — "
            f"for fp32 master weights without fp32 compute use fp32_non_ep_params / fp32_experts, "
            f"which keep the dispatched activations bf16 (except Gemma 4, whose norms re-emit fp32 "
            f"activations into the dispatch — it is refused separately)."
        )


def reject_unsupported_model(
    pc: ParallelismConfig, model_config, *, sinks_policy: SinksPolicy, wraps_experts: bool
) -> None:
    """Refuse what this model's ``config.json`` cannot take under ``pc``, before the process groups."""
    reject_trainable_sinks_without_sinks(model_config, sinks_policy)
    # Read only by the EP layers; a model with none trains at the run dtype whatever these say.
    if (pc.ep_fp32_router or pc.ep_fp32_experts) and not wraps_experts:
        raise ValueError(
            "fp32_router and fp32_experts are read by the EP layers, and this run builds none: the model has no "
            "routed experts with an EP layer, or expert_parallel_size and expert_tensor_parallel_size are both 1 "
            "with use_grouped_gemm off. Remove them, or use fp32_non_ep_params for FP32 masters on the rest of the "
            "model."
        )
    if pc.frozen_quantized_experts:
        reject_frozen_experts_family(model_config)
        reject_frozen_expert_lora(model_config, pc.expert_lora)
    else:
        # The lazy EP loader, which decodes a static-FP8 release, reads the model under an EP group outside PP with
        # ep_lazy_loading on. A release its gate turns away falls to the whole-model load, which refuses it in
        # from_pretrained_verified. A run without an EP group or with ep_lazy_loading off loads it whole, and PP is
        # outside this route, so those stop here.
        reject_undecodable_quantization(
            None, config=model_config, lazy_ep_load=pc.has_ep_group and not pc.is_pp_mode and pc.ep_lazy_loading
        )
    if pc.ep_size > 1:
        num_experts = resolve_expert_count(model_config)
        if num_experts and num_experts % pc.ep_size != 0:
            raise ValueError(
                f"expert_parallel_size={pc.ep_size} does not divide this model's {num_experts} "
                f"routed experts: DeepEP dispatch maps tokens to ranks by a uniform expert-to-rank "
                f"division, so an uneven assignment would route tokens to the wrong experts or "
                f"drop them. expert_parallel_size values dividing {num_experts} that fit this job: "
                f"{', '.join(str(e) for e in _divisors_up_to(num_experts, pc.stage_world_size))} "
                f"(the topology gates narrow this further — a single-domain job takes 2 or the "
                f"domain width)."
            )
    spec = find_moe_family_spec_for_config(model_config)
    if pc.expert_tp_size > 1 and spec is not None and spec.expert_tp_refusal is not None:
        raise ValueError(
            f"expert_tensor_parallel_size={pc.expert_tp_size} cannot train {model_config.model_type!r}: expert TP sums "
            f"the partial outputs of an expert's shards after the combine, and {spec.expert_tp_refusal}. Set "
            f"expert_tensor_parallel_size: 1 and shard the experts with expert_parallel_size."
        )
    if pc.expert_tp_size > 1:
        width = resolve_expert_ffn_width(model_config)
        if width and width % pc.expert_tp_size != 0:
            raise ValueError(
                f"expert_tensor_parallel_size={pc.expert_tp_size} does not divide this model's "
                f"expert FFN width ({width}): expert-TP shards that dimension, so the shards would "
                f"be ragged. Use an expert_tensor_parallel_size dividing {width}."
            )
    if pc.fp32_non_ep_params and pc.experts_fsdp_managed and has_routed_experts(model_config):
        # At config time and rank-symmetric, as under PP a stage may hold no MoE layer: a per-rank walk would raise on
        # MoE stages while dense stages hang in the wrap.
        remedy = (
            "drop fp32_non_ep_params (fsdp_shard_ep1_experts=false is refused under PP/TP/CP)"
            if pc.pp_size > 1 or pc.tp_size > 1 or pc.cp_size > 1
            else "set fsdp_shard_ep1_experts: false (see agent-docs/models/bailing.md#ling-30) or drop fp32_non_ep_params"
        )
        raise ValueError(
            f"fp32_non_ep_params=True cannot combine with fsdp_shard_ep1_experts=True at "
            f"expert_parallel_size=1 on a MoE model: dense params go fp32 while the "
            f"FSDP-managed experts stay bf16 in the same shard group, and FSDP2 asserts "
            f"'uniform original parameter dtype' at the first forward. Remedy: {remedy}."
        )
    # Dense TP goes through HF's tp_plan="auto", which validates no head count of its own, so
    # without this it fails on the first forward's reshape, after the full load.
    validate_tp_head_divisibility(text_config(model_config), pc.tp_size)
    _reject_undispatchable_token_budget(pc, model_config)

    # Under accelerate MULTI_GPU the wrapped experts would silently hijack accelerate's DDP management, and under
    # accelerate FSDP they are unvalidated against the plugin's wrapping.
    if wraps_experts and is_accelerate_launch() and not (pc.has_ep_group or pc.is_cp_mode or pc.is_tp_mode):
        raise ValueError(
            "Grouped GEMM for MoE experts (use_grouped_gemm=True, the default on "
            "SM90+ hardware) swaps in custom EP layers that require "
            "'torchrun', not 'accelerate launch'. Two ways forward:\n"
            "\n"
            "  1. Launch with torchrun (keeps the grouped-GEMM speedup, no EP needed):\n"
            "       torchrun --nproc_per_node=<N> \\\n"
            "           <training script> <config>\n"
            "\n"
            "  2. Train this MoE under 'accelerate launch' without grouped GEMM:\n"
            "       set `use_grouped_gemm: false` in the YAML (or pass --use_grouped_gemm=false)\n"
            "\n"
            "See agent-docs/optimization/grouped-gemm.md (Standalone grouped GEMM mode)."
        )
    if pc.is_cp_mode and uses_gpt_oss_sinks(model_config) and sinks_policy.live:
        raise ValueError(
            f"GptOss under Context Parallelism requires reset_sinks: true (requested policy: {sinks_policy}): "
            "the Ulysses attention kernels never receive the sink column, so live sinks would give a wrong "
            "softmax normalization in every layer."
        )
    # Declared on the family spec (``supports_fp32_non_ep_params``); else DeepEP's C++ assert fires at first dispatch.
    if pc.fp32_non_ep_params and pc.ep_size > 1 and spec is not None and not spec.supports_fp32_non_ep_params:
        family = "/".join(spec.model_types)
        raise ValueError(
            f"fp32_non_ep_params=True is not supported for {family} under Expert Parallelism "
            f"(expert_parallel_size={pc.ep_size}): the combination is unvalidated for this family "
            f"and documented to fail at the first dispatch (see its model page). Train it "
            f"experts-distributed in plain bf16 — AdamWBF16's stochastic rounding is the supported "
            f"precision floor there."
        )


def reject_mok_backend(pc: ParallelismConfig, model_config, *, wraps_experts: bool) -> None:
    """Refuse ``moe_backend: mok`` before the checkpoint loads, at any EP size: on a model whose experts it would not
    run, where its package is absent, and in a process with no process group."""
    if pc.moe_backend != "mok":
        return
    if not wraps_experts:
        raise ValueError(
            f"moe_backend='mok' runs the routed experts of a MoE block Halo wraps, and "
            f"{model_config.model_type!r} has none, so the setting would be ignored. Remove moe_backend."
        )
    if not find_moe_family_spec_for_config(model_config).supports_mok:
        supported = sorted(s.model_types[0] for s in MOE_FAMILY_SPECS if s.supports_mok)
        raise ValueError(
            f"moe_backend='mok' cannot compute {model_config.model_type!r}'s experts: its family does not "
            f"declare supports_mok ({', '.join(supported)} do). Use moe_backend='deepep'."
        )
    require_mok()
    if not has_process_group():
        raise ValueError(
            "moe_backend='mok' builds its workspace on a process group, which a plain python launch does not "
            "initialize. Launch it under torchrun --nproc_per_node=1."
        )


def reject_ep_without_family(pc: ParallelismConfig, model_config, *, wraps_experts: bool) -> None:
    """Refuse an EP group on a model no EP layer wraps, before ``pc.ep_config()`` builds its process groups. Past here
    only ``apply_ep_layers`` notices, after the load and with a message written for a family with no layer."""
    if not pc.has_ep_group:
        return
    axes = f"expert_parallel_size={pc.ep_size}, expert_tensor_parallel_size={pc.expert_tp_size}"
    model_type = model_config.model_type
    if not wraps_experts:
        if has_routed_experts(model_config) and not model_type:
            raise ValueError(
                f"Expert Parallelism ({axes}) needs a family EP layer, and {_untyped_config_cause(model_config)}, "
                f"so its stock experts would stay replicated. {_UNTYPED_CONFIG_REMEDY}; else set both sizes to 1."
            )
        if has_routed_experts(model_config):
            raise ValueError(
                f"Expert Parallelism ({axes}) needs a family EP layer, and {model_type!r} is a MoE with no Halo family "
                f"spec, so its stock experts would stay replicated. Set both sizes to 1, or add the family "
                f"(agent-docs/models/adding-a-model.md)."
            )
        raise ValueError(
            f"Expert Parallelism ({axes}) needs routed experts, and {model_type or type(model_config).__name__!r} is "
            f"a dense model. Set both sizes to 1; a dense model scales with data, tensor or context parallelism."
        )
    spec = find_moe_family_spec_for_config(model_config)
    if spec.ep_layer_needs_remote_code and not is_remote_code_class(type(model_config)):
        raise ValueError(
            f"Expert Parallelism ({axes}) on {model_type!r} needs the release's own modeling file: "
            f"{spec.ep_layer_needs_remote_code}. Set trust_remote_code: true and pin model_revision, or set both "
            f"sizes to 1."
        )


def reject_remote_composite(model_config) -> None:
    """Refuse training the composite a family's remote file defines, after a text-only load narrowed its config: that
    route builds transformers' text class whatever the flag says."""
    spec = find_moe_family_spec_for_config(model_config)
    if spec is None or spec.remote_composite_refusal is None or not is_remote_code_class(type(model_config)):
        return
    raise ValueError(
        f"trust_remote_code loaded {model_config.model_type!r} through the release's own modeling file, which cannot "
        f"train here: {spec.remote_composite_refusal}. Set trust_remote_code: false to load transformers' classes, "
        f"which read the same checkpoint, or text_only_model: true."
    )


def _reject_lowp_experts_without_ep_layers(lowp: LowpSpec, model_config, *, wraps_experts: bool) -> None:
    """Refuse ``lowp_apply_moe_experts`` on a MoE no EP layer wraps, as only an EP layer quantizes routed experts: they
    would train in bf16 under a low ``lowp_precision`` with nothing to tell."""
    if not (lowp.apply_moe_experts and has_routed_experts(model_config)) or wraps_experts:
        return
    dense_alone = "lowp_apply_moe_experts: false to take low precision on the dense MLP and shared-expert projections"
    model_type = model_config.model_type
    if find_moe_family_spec_for_config(model_config) is not None:
        cause = (
            f"with expert_parallel_size and expert_tensor_parallel_size both 1 and use_grouped_gemm: false, this run "
            f"builds none for {model_type!r}"
        )
        remedy = f"Set use_grouped_gemm: true (under torchrun) to quantize the experts, or {dense_alone} alone"
    elif model_type:
        cause = f"no Halo family spec gives {model_type!r} one"
        remedy = f"Set lowp_precision: bf16, or {dense_alone} where the model holds them outside its experts"
    else:
        cause = f"{_untyped_config_cause(model_config)} and none gives it one"
        remedy = f"{_UNTYPED_CONFIG_REMEDY}; else set lowp_precision: bf16"
    raise ValueError(
        f"lowp_apply_moe_experts runs lowp_precision={lowp.precision!r} inside the EP layers that wrap a MoE's routed "
        f"experts, and {cause}: the experts would train in bf16. {remedy}."
    )


def reject_unsupported_load(
    pc: ParallelismConfig,
    model_config,
    dtype: torch.dtype,
    *,
    quantization_config,
    init_from_scratch: bool,
    wraps_experts: bool,
) -> None:
    """Refuse a QLoRA, from-scratch or low-precision load ``pc``, ``model_config`` and ``dtype`` cannot take, before any
    weight read."""
    if quantization_config is not None and (pc.has_ep_group or pc.is_tp_mode or pc.is_pp_mode or wraps_experts):
        # Also gated on MoE: a dense QLoRA run routing to DDP (or to CP, which keeps Params4bit) must pass.
        raise ValueError(
            "Quantized loading (QLoRA / bitsandbytes) is not supported with EP / TP / PP "
            "or grouped-GEMM MoE loaders: they materialize plain de-quantized weights, so "
            "bitsandbytes Params4bit are lost and PEFT's 4-bit adapter dispatch fails (PP "
            "rejects PEFT outright). For QLoRA use plain data parallelism (on a MoE model with "
            "`use_grouped_gemm: false`, under torchrun and accelerate launch alike) or CP on a "
            "dense model, which preserves quantization. Under EP/TP use plain LoRA (no "
            "quantization)."
        )
    if init_from_scratch:
        # Every layout draws: a route holding the whole model draws it, a sharded one (lazy EP, ETP, a PP stage) only
        # its part, and dense TP shards the whole draw (agent-docs/training-methods/pretraining.md).
        if quantization_config is not None:
            raise ValueError("init_from_scratch is incompatible with quantization (QLoRA loads pretrained weights).")
        if pc.frozen_quantized_experts:
            # The random-init route builds bf16 experts and never reaches the lazy loader that installs frozen banks.
            raise ValueError(
                "init_from_scratch is incompatible with frozen_quantized_experts: the experts would be random bf16 "
                "weights, not the release's packed NVFP4/MXFP8 banks the adapters are meant to train over. Drop one."
            )
    if pc.lowp.enabled:
        if quantization_config is not None:
            raise ValueError(
                "lowp_precision (low-precision compute) is incompatible with a quantization_config "
                "(QLoRA/bitsandbytes): the weights are already quantized and not plain nn.Linear. "
                "Use one or the other."
            )
        if dtype == torch.float16:
            raise ValueError(
                "lowp_precision requires bf16/fp32 master weights, but dtype=float16. "
                "Set bf16 (the toolkit default) — low precision affects only the GEMM operands."
            )
        _reject_lowp_experts_without_ep_layers(pc.lowp, model_config, wraps_experts=wraps_experts)
    if init_from_scratch and pc.is_cp_mode and uses_gpt_oss_sinks(model_config):
        # Reached only with reset_sinks: true: reject_unsupported_model refuses live sinks under CP.
        raise ValueError(
            "init_from_scratch draws GptOss's attention sinks at random and trains them, so reset_sinks cannot "
            "neutralize them, and the Ulysses attention kernels under Context Parallelism never receive the sink "
            "column. Train a from-scratch GptOss without CP, or from a checkpoint with reset_sinks: true."
        )


def reject_random_init_tables(model_config, *, init_from_scratch: bool) -> None:
    """Refuse a random-weight build of a model whose config builds an external table: the table is frozen and comes
    only from a checkpoint, so its attach would pair a pretrained table with random weights."""
    if init_from_scratch and getattr(model_config, EXTERNAL_TABLES_STAMP, False):
        raise ValueError(
            f"init_from_scratch builds {getattr(model_config, 'model_type', 'this model')} with random weights, but "
            f"its external tables are frozen and come only from the checkpoint its config names, so the run would "
            f"train random weights against a pretrained table. Train from the checkpoint: drop init_from_scratch."
        )


def reject_unsupported_structure(
    pc: ParallelismConfig,
    source: ModelSource,
    model_class,
    model_config,
    attn_implementation: str,
    dtype: torch.dtype,
    *,
    trust_remote_code: bool,
) -> None:
    """Refuse a module tree CP or selective TP cannot run, on a meta shell before any weight read. Config-only, so
    every rank reaches the same verdict."""
    attention_only_tp = uses_attention_only_tp(pc, model_config)
    if not (pc.is_cp_mode or attention_only_tp):
        return
    # On a copy: the build writes its dtype and attention onto the config it is handed. Built with the run's
    # attention, since remote code may pick its attention class by it (Bailing's per-backend classes).
    try:
        shell = instantiate_on_meta(
            source.local_dir,
            model_class,
            copy.deepcopy(model_config),
            dtype,
            trust_remote_code=trust_remote_code,
            config_only=True,
            attn_implementation=attn_implementation,
            revision=source.revision,
        )
    except MetaShellBuildError as e:
        mode = "Context Parallelism" if pc.is_cp_mode else "Attention-only tensor parallelism"
        raise RuntimeError(
            f"{e} {mode} checks the module tree on this shell before any weight is read, so the architecture "
            f"cannot run under {mode}."
        ) from e
    if pc.is_cp_mode:
        reject_unsupported_ulysses_model(shell, pc.cp_size)
    if attention_only_tp:
        reject_unshardable_tp_model(shell, pc.tp_size)
