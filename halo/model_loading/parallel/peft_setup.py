"""PEFT for a loaded model: the expert-LoRA target peel, the adapter config and the adapter build."""

from __future__ import annotations

import contextlib
import copy
import warnings
from typing import TYPE_CHECKING

import torch
from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
from peft.tuners.tuners_utils import BaseTunerLayer, set_requires_grad
from peft.utils.constants import INCLUDE_LINEAR_LAYERS_SHORTHAND
from peft.utils.transformers_weight_conversion import convert_peft_config_for_transformers
from torch.distributed.tensor import DTensor
from transformers import PreTrainedModel
from transformers.conversion_mapping import get_model_conversion_mapping
from trl import get_peft_config
from trl.trainer.utils import disable_dropout_in_model

from halo.distributed.expert_parallel.moe_layer.expert_lora import model_has_expert_lora
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.log import KEY_PREVIEW_COUNT
from halo.model_loading.dtype import is_kbit_quantized
from halo.model_loading.parallel.freeze_patterns import freeze_parameters_by_patterns, unfreeze_modules_by_patterns
from halo.model_loading.parallel.model_source import fetch_checkpoint_config
from halo.models.attention.gpt_oss_sinks import SinksPolicy, stamped_sinks_policy
from halo.models.introspection.param_roles import EMBEDDING_HEAD_MARKERS, is_normalization_module
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.expert_lora_spec import ExpertLoraSpec, expert_target_projections
from halo.models.peft_adapters import adapted_tied_embeddings
from halo.models.peft_targets import lora_target_paths, reject_lora_targets_hidden_by_cp
from halo.runtime.consensus import reject_across_ranks, reject_divergent_settings

if TYPE_CHECKING:
    # Annotation only: the entry scripts' argument layer sits beside this package.
    from halo.configs.script_arguments import ModelArguments

_WEIGHT_IN_A_CHILD = "hold their weight in a child module"

# The forward-probe verdict cache key: a class can be grouped at one width and plain at another.
_ProbeKey = tuple[type, int, int]


def split_expert_lora_targets(model_config: ModelArguments) -> ExpertLoraSpec | None:
    """Peel expert entries out of ``lora_target_modules`` (in place) into an :class:`ExpertLoraSpec`, as stock PEFT
    cannot wrap grouped expert tensors. COLLECTIVE-EQUIVALENT; runs before ``load_distributed_model``."""
    if not model_config.use_peft:
        return None
    targets = model_config.lora_target_modules
    # A bare string is PEFT's own spelling: a sentinel or regex peels nothing, one naming an expert projection peels as
    # the one-entry list does.
    if isinstance(targets, str):
        targets = [targets] if expert_target_projections(targets) else []
    elif not isinstance(targets, (list, tuple, set)):
        targets = []
    if not targets:
        return None

    # Dense gate/up/down_proj are plain nn.Linear stock PEFT wraps; peeling them drops the MLP adapters.
    config = fetch_checkpoint_config(model_config, tag="expert_lora_probe")
    if not has_routed_experts(config):
        return None

    projections: set[str] = set()
    remaining: list[str] = []
    for target in targets:
        logical = expert_target_projections(target)
        if logical:
            projections |= logical
        else:
            remaining.append(target)

    if not projections:
        return None

    # The peeled projections become an ExpertLoraSpec, which carries only r/alpha/dropout/use_rslora:
    # any other LoraConfig knob would apply to the attention half alone.
    if getattr(model_config, "use_dora", False):
        raise ValueError(
            f"use_dora=True cannot be combined with expert projections {sorted(projections)} in "
            "lora_target_modules: DoRA's magnitude decomposition is not implemented for the native "
            "grouped expert adapters, so it would apply to the attention adapters only. Drop use_dora, "
            "or drop the expert projections and LoRA the attention modules alone."
        )
    # The peel is name-based, not module-based: on a hybrid MoE the same names also spell plain
    # nn.Linear MLPs (dense prefix layers, shared experts) that neither half then adapts.
    warnings.warn(
        f"Expert projections {sorted(projections)} peeled from lora_target_modules to native EP "
        f"grouped-LoRA; {remaining or 'no'} target(s) left for PEFT. Plain nn.Linear MLPs sharing "
        f"those names (dense prefix layers, shared experts) are adapted by NEITHER half — name them "
        f"under their own module paths if you need them.",
        stacklevel=2,
    )
    model_config.lora_target_modules = remaining
    return ExpertLoraSpec(
        r=model_config.lora_r,
        alpha=model_config.lora_alpha,
        dropout=model_config.lora_dropout or 0.0,
        projections=frozenset(projections),
        use_rslora=bool(getattr(model_config, "use_rslora", False)),
    )


def wraps_in_peft_model(model_config: ModelArguments) -> bool:
    """Whether stock PEFT has targets left after the peel. ``None`` means architecture defaults, ``[]`` expert-only
    LoRA; conflating them would full-finetune a ``use_peft`` run."""
    targets = model_config.lora_target_modules
    return model_config.use_peft and (targets is None or bool(targets))


def _inherits_its_layer_forward(cls: type) -> bool:
    """Whether ``cls`` runs the ``forward`` of a concrete ``torch.nn`` layer rather than its own."""
    forward = cls.forward
    return any(
        base.__module__.startswith("torch.nn.modules.") and vars(base).get("forward") is forward
        for base in cls.__mro__
    )


def _computes_its_layers_affine_map(linear: torch.nn.Linear, verdicts: dict[_ProbeKey, bool]) -> bool:
    """Whether the layer maps ``(1, in_features)`` to ``(1, out_features)``, measured once per class and geometry, as
    nothing in a class tells a quantized kernel from a block-diagonal grouped projection. A device fault is no answer
    about the layer."""
    key = (type(linear), linear.in_features, linear.out_features)
    if (verdict := verdicts.get(key)) is None:
        probe = torch.zeros(1, linear.in_features, device=linear.weight.device, dtype=linear.weight.dtype)
        try:
            with torch.no_grad():
                verdict = linear(probe).shape[-1] == linear.out_features
        except (torch.OutOfMemoryError, torch.AcceleratorError):
            raise
        except Exception:
            verdict = False
        verdicts[key] = verdict
    return verdict


def _is_probeable_linear(module: torch.nn.Module) -> bool:
    """Whether a forward probe is meaningful and free of side effects: a float ``nn.Linear`` weight of at least 2 bytes
    (fp8 has no CPU kernel), neither meta nor a ``DTensor`` (the probe would become a collective)."""
    weight = getattr(module, "weight", None)
    return (
        isinstance(module, torch.nn.Linear)
        and isinstance(weight, torch.Tensor)
        and not weight.is_meta
        and weight.dtype.is_floating_point
        and weight.dtype.itemsize >= 2
        and not isinstance(weight.data, DTensor)
    )


def _unadaptable_reason(module: torch.nn.Module, verdicts: dict[_ProbeKey, bool]) -> str | None:
    """Why stock LoRA cannot adapt this module, or ``None``: PEFT decomposes the module's own weight and adds to its
    output, missing a wrapper holding its weight in a child and a layer computing something other than its affine
    map."""
    base = module.get_base_layer() if isinstance(module, BaseTunerLayer) else module
    if not any(True for _ in base.parameters(recurse=False)):
        return _WEIGHT_IN_A_CHILD if any(True for _ in base.parameters()) else None
    if _inherits_its_layer_forward(type(base)) or not _is_probeable_linear(base):
        return None
    if _computes_its_layers_affine_map(base, verdicts):
        return None
    return "compute something other than their layer's affine map"


def _weight_child(module: torch.nn.Module) -> str | None:
    """The child a wrapper keeps its weight in: ``linear`` (Inkling 2's projection modules),
    else the only child holding a weight. A container of several projections (``mlp``, ``self_attn``) names none."""
    holders = [name for name, child in module.named_modules() if name and any(True for _ in child.parameters(False))]
    if "linear" in holders:
        return "linear"
    return holders[0] if len(holders) == 1 else None


def _excluded_detail(model: torch.nn.Module, excluded: dict[str, list[str]]) -> str:
    """One counted clause per reason, with an example path and its class, and for a wrapper the child to name."""
    clauses = []
    for reason, names in excluded.items():
        example = model.get_submodule(names[0])
        clause = f"{len(names)} {reason} (e.g. {names[0]}, a {type(example).__name__}"
        if reason == _WEIGHT_IN_A_CHILD and (child := _weight_child(example)):
            clause += f", whose weight is in its child {child}: target {names[0].rpartition('.')[2]}.{child}"
        clauses.append(clause + ")")
    return "; ".join(clauses)


def _exclude_unadaptable_lora_targets(model: torch.nn.Module, peft_config, matched: set[str]) -> None:
    """COLLECTIVE: exclude, by full path, the target matches (``matched``) PEFT cannot adapt. Rejection and exclusions
    are agreed across ranks, as a rank adapting a different parameter set would surface only as a hang."""
    preset = peft_config.exclude_modules
    if isinstance(preset, str):
        raise ValueError(
            f"exclude_modules={preset!r} is a regex; the scan adds module paths to the list form. Spell the "
            f"exclusion as a list of module names."
        )
    excluded: dict[str, list[str]] = {}
    verdicts: dict[_ProbeKey, bool] = {}
    adaptable = 0
    for name, module in model.named_modules():
        if name not in matched:
            continue
        if reason := _unadaptable_reason(module, verdicts):
            excluded.setdefault(reason, []).append(name)
        else:
            adaptable += 1

    reason = None
    if excluded and not adaptable:
        total = sum(len(names) for names in excluded.values())
        consequence = (
            "The native expert adapters would train alone, with no attention adapter at all"
            if model_has_expert_lora(model)
            else "The run would train nothing"
        )
        reason = (
            f"lora_target_modules={peft_config.target_modules} matched {total} module(s) and PEFT can "
            f"adapt none of them — {_excluded_detail(model, excluded)}. {consequence}. Name the projections "
            f"of the backbone you mean to adapt, or use 'all-linear'."
        )
    reject_across_ranks(reason, "lora_target_modules", ValueError)
    found = sorted(name for names in excluded.values() for name in names)
    reject_divergent_settings(
        {"lora_exclude_modules": tuple(found)},
        "The LoRA exclusion list",
        "The module tree and lora_target_modules are the same on every rank, so a differing list means "
        "the forward probe faulted on one rank.",
    )
    if not excluded:
        return
    total = len(found)
    warnings.warn(
        f"Excluded {total} of {total + adaptable} lora_target_modules matches from PEFT injection — "
        f"{_excluded_detail(model, excluded)}. No stock LoRA adapter fits those; the other {adaptable} "
        f"module(s) are adapted.",
        stacklevel=2,
    )
    peft_config.exclude_modules = sorted(set(preset or ()) | set(found))


def _peft_rewrite_additions(model: torch.nn.Module, peft_config, matched: set[str]) -> tuple[list[str], list[str]]:
    """What PEFT's wrap would add to ``peft_config`` for the transformers v5 layout of a fused-expert MoE: the
    ``target_parameters`` (fused experts, router weights) and the module paths beyond ``matched`` its rewritten
    targets match. Runs PEFT's own rewrite on a copy."""
    rewritten = copy.deepcopy(peft_config)
    convert_peft_config_for_transformers(rewritten, model, get_model_conversion_mapping(model))
    added = sorted(set(rewritten.target_parameters or ()) - set(peft_config.target_parameters or ()))
    if rewritten.target_modules == peft_config.target_modules:
        return added, []
    return added, sorted(lora_target_paths(model, rewritten) - matched)


def resolve_lora_target_modules(model: torch.nn.Module, peft_config, matched: set[str]) -> str | set[str]:
    """The ``target_modules`` to hand PEFT: as written, or, where PEFT's rewrite for a fused-expert MoE would change
    what they adapt, the paths they match (``matched``), so the wrap adapts what the target names and nothing else;
    ``exclude_modules`` applies to the paths as to any target. Raises when the target then names no module, or when
    PEFT would rewrite the paths too. Rank-local, and alike on every rank: it reads only the module tree."""
    try:
        kept = _peft_rewrite_additions(model, peft_config, matched) == ([], [])
    except ValueError:
        # PEFT refuses one projection of a fused pair named without the other; the paths name modules alone.
        kept = False
    if kept:
        return peft_config.target_modules
    if not matched:
        raise ValueError(
            f"lora_target_modules={peft_config.target_modules!r} matches no module of this "
            f"{model.config.model_type} model: transformers v5 holds its experts as fused parameters, which PEFT would "
            f"adapt as target_parameters in the target's place. Name a module to adapt (an attention projection). "
            f"To train the experts, list their projections by name (gate_proj, up_proj, down_proj) on EP layers "
            f"(use_grouped_gemm, the default), where they train as the native grouped expert adapters, or, without EP "
            f"layers, list the fused tensors in lora_target_parameters."
        )
    resolved = copy.deepcopy(peft_config)
    resolved.target_modules = matched
    added, widened = _peft_rewrite_additions(model, resolved, matched)
    if not added and not widened:
        return matched
    adds = [f"{len(added)} target_parameters (e.g. {added[:KEY_PREVIEW_COUNT]})"] if added else []
    adds += [f"{len(widened)} modules the target does not match (e.g. {widened[0]})"] if widened else []
    raise ValueError(
        f"PEFT rewrites lora_target_modules={peft_config.target_modules!r} for the transformers v5 layout of this "
        f"{model.config.model_type} model, and spelled as the {len(matched)} module paths it matches it would still "
        f"adapt {' and '.join(adds)}, which the target as written does not name: PEFT turns a match on the router or "
        f"the fused experts into target_parameters. Leave those modules out of lora_target_modules: train the router "
        f"through lora_modules_to_save, and the experts by naming their projections (gate_proj/up_proj/down_proj), "
        f"which train as the native grouped expert adapters."
    )


def build_peft_config(model: torch.nn.Module, model_config: ModelArguments) -> object | None:
    """COLLECTIVE: the run's ``LoraConfig``, with the name matches PEFT cannot adapt excluded and a target PEFT would
    rewrite resolved to the module paths it matches. Raises on a target the CP attention wrapper's level hides."""
    targets = model_config.lora_target_modules
    # PEFT reads its sentinel only as a bare string, case-insensitively, while a one-entry list stays a
    # list: ModelArguments keeps one from the YAML or the command line, and the expert peel can leave one.
    if isinstance(targets, (list, tuple, set)) and [str(t).lower() for t in targets] == [
        INCLUDE_LINEAR_LAYERS_SHORTHAND
    ]:
        model_config.lora_target_modules = INCLUDE_LINEAR_LAYERS_SHORTHAND
    peft_config = get_peft_config(model_config)
    if peft_config is not None and getattr(peft_config, "target_modules", None):
        reject_lora_targets_hidden_by_cp(model, peft_config)
        matched = lora_target_paths(model, peft_config)
        _exclude_unadaptable_lora_targets(model, peft_config, matched)
        peft_config.target_modules = resolve_lora_target_modules(model, peft_config, matched)
    return peft_config


def apply_expert_lora_trainability(model: torch.nn.Module) -> None:
    """Mark every native grouped expert adapter trainable. Rank-local and idempotent. PEFT's wrap freezes every
    parameter outside its own tuner layers, these included, so it runs again after the wrap."""
    for _path, layer in named_ep_layers(model):
        for _name, adapter in layer.expert_lora_named_params():
            adapter.requires_grad_(True)


def configure_adapter_training(
    args,
    model: PreTrainedModel,
    model_config: ModelArguments,
    expected_task_type: str = "CAUSAL_LM",
) -> object | None:
    """COLLECTIVE: set which parameters train and return the PEFT config, if any. No adapters: the freeze/unfreeze
    patterns or a full fine-tune. Any adapter: a frozen base with native expert adapters trainable."""
    # lora_target_parameters makes PEFT wrap the module holding the parameter, here the EP layer, outside the EP
    # validators and gradient sync. Without EP layers stock PEFT handles the experts.
    if getattr(model_config, "lora_target_parameters", None) and named_ep_layers(model):
        raise ValueError(
            f"lora_target_parameters={list(model_config.lora_target_parameters)} is not supported under "
            "Expert Parallelism: PEFT would wrap the EP layer itself and replace it in its parent, putting "
            "the adapters outside the EP gradient sync and outside the EP validators. Name the expert "
            "projections in lora_target_modules instead (gate_proj/up_proj/down_proj/gate_up_proj/experts) "
            "— they route to native grouped LoRA, which is EP-sharded and synced with the experts."
        )
    expert_lora_active = model_has_expert_lora(model)
    attention_peft = wraps_in_peft_model(model_config)

    if not attention_peft and not expert_lora_active:
        if model_config.use_peft:
            raise ValueError(
                "use_peft: true but no adapter would be created — the base model stays fully trainable "
                "and the run would full-finetune at the LoRA learning rate. lora_target_modules is empty "
                "(after the expert peel, if any), so there is nothing for PEFT to wrap and no EP layer "
                "built native grouped adapters. Name the modules to adapt (attention projections and/or "
                "expert projections: gate_proj/up_proj/down_proj/gate_up_proj/experts), or set "
                "use_peft: false for a deliberate full fine-tune."
            )
        if args.unfreeze_layers_patterns:
            unfreeze_modules_by_patterns(model, args.unfreeze_layers_patterns)
        if args.freeze_layers_patterns:
            freeze_parameters_by_patterns(model, args.freeze_layers_patterns)
        return None

    set_patterns = [
        name for name in ("unfreeze_layers_patterns", "freeze_layers_patterns") if getattr(args, name, None)
    ]
    if set_patterns:
        raise ValueError(
            f"{' and '.join(set_patterns)} cannot combine with adapters: an adapter run freezes every base "
            "parameter and trains only the adapters, so the patterns would select nothing. Drop the "
            "patterns, or drop the adapters (use_peft: false, no expert LoRA targets) for a partial "
            "fine-tune."
        )
    if stamped_sinks_policy(model) is SinksPolicy.TRAINABLE:
        raise ValueError(
            "train_sinks: true needs full fine-tuning: an adapter run freezes every base parameter, and "
            "the adapter artifact has no slot for the sinks, so they would train nowhere. Keep the sinks "
            "live and frozen instead (reset_sinks: false without train_sinks), or drop the adapters."
        )
    for p in model.parameters():
        p.requires_grad = False
    # PEFT re-enables its own adapters at the wrap.
    apply_expert_lora_trainability(model)

    if not attention_peft:
        # Expert-LoRA only: no PeftModel exists, and ignoring modules_to_save would silently leave router/head frozen.
        if model_config.lora_modules_to_save:
            raise ValueError(
                f"lora_modules_to_save={list(model_config.lora_modules_to_save)} cannot be honoured by an "
                "expert-only LoRA run: lora_target_modules names expert projections exclusively, so the "
                "model is never PEFT-wrapped and those modules would stay frozen. Add at least one "
                "attention target (they route to stock PEFT, which owns modules_to_save), or drop "
                "lora_modules_to_save. Either way merge_expert_lora_on_save still produces a merged "
                "servable checkpoint — it folds the attention half of a mixed run too."
            )
        return None

    if model_config.lora_task_type != expected_task_type:
        warnings.warn(
            f"You are using a `task_type` that is different than `{expected_task_type}` for PEFT. "
            f"This will lead to silent bugs. Make sure to pass --lora_task_type {expected_task_type}.",
            stacklevel=2,
        )

    return build_peft_config(model, model_config)


def _active_adapter_params(layer: BaseTunerLayer, adapter: str) -> list[torch.nn.Parameter]:
    """Every parameter ``adapter`` holds in ``layer`` (``lora_A``/``lora_B``/``lora_embedding_*``/
    ``lora_magnitude_vector`` and the other tuners' ``adapter_layer_names``)."""
    params: list[torch.nn.Parameter] = []
    for container_name in layer.adapter_layer_names:
        container = getattr(layer, container_name)
        if adapter not in container:
            continue
        held = container[adapter]
        params.extend([held] if isinstance(held, torch.nn.Parameter) else held.parameters())
    return params


def _training_adapters(peft_model: PeftModel) -> set[str]:
    return {name for name, config in peft_model.peft_config.items() if not config.inference_mode}


def apply_cp_adapter_trainability(peft_model: PeftModel) -> None:
    """Mark trainable what PEFT's wrap means to train, through PEFT's ``set_requires_grad``: the tensors every active
    adapter that trains holds in a tuner layer, a ``modules_to_save`` copy or a trainable-token delta, less the weights
    its variant keeps frozen. Rank-local and idempotent. PEFT keeps trainable only the parameters whose
    ``named_parameters()`` name lies under a tuner layer's ``named_modules()`` name, which ``UlyssesModel``'s hub names
    never do (huggingface/peft#4181)."""
    set_requires_grad(peft_model, sorted(_training_adapters(peft_model).intersection(peft_model.active_adapters)))


def verify_adapters_trainable(peft_model: PeftModel) -> None:
    """Raise when a tuner layer holds no trainable parameter for an adapter meant to train (an active adapter whose
    config is not ``inference_mode``). Rank-local, not a collective: every rank builds the same wrap.

    PEFT keeps trainable only the parameters whose ``named_parameters()`` name lies under a tuner layer's
    ``named_modules()`` name, so a wrapper that yields other names than its modules leaves every adapter frozen."""
    trains = _training_adapters(peft_model)
    frozen = []
    for name, module in peft_model.named_modules():
        if not isinstance(module, BaseTunerLayer):
            continue
        params = [
            p
            for adapter in module.active_adapters
            if adapter in trains
            for p in _active_adapter_params(module, adapter)
        ]
        if params and not any(p.requires_grad for p in params):
            frozen.append(name)
    if frozen:
        raise RuntimeError(
            f"{len(frozen)} adapter layers hold no trainable parameter after the PEFT wrap (e.g. {frozen[0]}): the run "
            f"would train nothing. PEFT keeps trainable only the parameters whose `named_parameters()` name lies "
            f"under a tuner layer's `named_modules()` name, so a wrapper model that yields other names leaves every "
            f"adapter frozen (huggingface/peft#4181); trainer construction marks them trainable again only under "
            f"UlyssesModel. Hand the trainer a model whose adapters train, or wrap no renaming model around the "
            f"PeftModel."
        )


def _peft_module_casting_to_bf16(model):
    for name, module in model.named_modules():
        if isinstance(module, BaseTunerLayer):
            module.to(torch.bfloat16)
        elif is_normalization_module(module):
            # Class-derived: norms at a path without "norm" stay fp32; a non-norm under a "norm" parent is not upcast.
            module.to(torch.float32)
        elif any(marker in name for marker in EMBEDDING_HEAD_MARKERS):  # noqa: SIM102  keep guard separate from the weight-dtype check
            if hasattr(module, "weight") and module.weight.dtype == torch.float32:
                module.to(torch.bfloat16)


def _reject_merging_adapted_tied_embeddings(model: PeftModel) -> None:
    adapted = adapted_tied_embeddings(model)
    if adapted:
        raise ValueError(
            f"The PeftModel passed with a new peft_config holds an adapter on the {' and '.join(adapted.values())} "
            f"({', '.join(adapted)}) of a tied embedding pair (tie_word_embeddings), which training computed with "
            f"different weights, and merge_and_unload would fold it into the one tensor both halves share. Merge the "
            f"held adapter with merge_peft_adapters.py (in memory), which writes the pair untied, and train from that "
            f"checkpoint, or pass no peft_config to keep training the held adapter."
        )


def build_peft_model(model, peft_config, args, *, merge_existing: bool = True):
    """Wrap ``model`` with ``peft_config``; returns ``(model, casted_to_bf16)``. ``merge_existing=False`` returns a
    ``PeftModel`` unchanged; otherwise its adapter is merged first, and one splitting a tied embedding pair raises. The
    k-bit prep freezes every parameter, so it must precede ``get_peft_model``."""
    if isinstance(model, PeftModel):
        if not merge_existing:
            return model, False
        _reject_merging_adapted_tied_embeddings(model)
        model = model.merge_and_unload()

    if is_kbit_quantized(model):
        prepare_kwargs = {"use_gradient_checkpointing": args.gradient_checkpointing}
        gc_kwargs = getattr(args, "gradient_checkpointing_kwargs", None)
        if gc_kwargs is not None:
            prepare_kwargs["activation_checkpointing_kwargs"] = gc_kwargs
        model = prepare_model_for_kbit_training(model, **prepare_kwargs)

    model = get_peft_model(model, peft_config)

    casted = bool(getattr(args, "bf16", False) and getattr(model, "is_loaded_in_4bit", False))
    if casted:
        _peft_module_casting_to_bf16(model)
    return model, casted


def prepare_policy_model(model, peft_config, args, *, disable_dropout: bool, merge_existing: bool = True):
    """A policy wrapped by ``peft_config`` when given, dropout disabled on request; returns
    ``(model, casted_to_bf16)``. ``gradient_checkpointing_enable`` installs the input-grad hook frozen embeddings need,
    not this."""
    casted = False
    if peft_config is not None:
        model, casted = build_peft_model(model, peft_config, args, merge_existing=merge_existing)
    if disable_dropout:
        disable_dropout_in_model(model)
    return model, casted


def peft_bf16_autocast(casted_to_bf16: bool, device: torch.device) -> contextlib.AbstractContextManager:
    """bf16 autocast around a bf16-cast PEFT forward, inert otherwise: the cast leaves adapter modules
    bf16 while activations stay fp32. bf16 is explicit because torch's CUDA autocast defaults to fp16."""
    if not casted_to_bf16:
        return contextlib.nullcontext()
    return torch.autocast(device.type, dtype=torch.bfloat16)
