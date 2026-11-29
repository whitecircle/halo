"""The keyed random init on the lazy EP and PP loaders (issue #146). A rank plans the config-built meta shell with the
planner a checkpoint load uses, gives storage only to the tensors it keeps (its slice of each fused expert bank, its
experts of a per-expert one, its pipeline stage's layers) and draws those as the whole-model draw does
(:mod:`halo.model_loading.parallel.keyed_init`). No rank builds the whole model, and every layout starts from the same
weights. See agent-docs/training-methods/pretraining.md."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.log import KEY_PREVIEW_COUNT
from halo.model_loading.lazy_safetensors.materialization import (
    WeightAction,
    WeightPlan,
    assign_tensor_to_model,
    materialize_empty_like,
)
from halo.model_loading.parallel.keyed_init import draw_from_scratch_
from halo.model_loading.parallel.lazy_plan import (
    LAZY_FAMILY_UNVERIFIED,
    ExpertKeyLayout,
    LazyLoadPlan,
    WeightPlanner,
    nested_expert_keys,
)
from halo.models.moe.family_specs import find_moe_family_spec_for_config

# What every key of a random init is planned from: there is no shard file to read.
RANDOM_INIT_SOURCE = "<keyed random init>"


def random_init_blocker(config) -> str | None:
    """Why a random init cannot draw each rank's part of the model: a family whose lazy load was never checked
    against ``from_pretrained``, so neither is the EP patch of a bank already sliced. EP then draws the whole model on
    every rank, and PP refuses it as it refuses that family's checkpoint."""
    spec = find_moe_family_spec_for_config(config)
    return LAZY_FAMILY_UNVERIFIED if spec is not None and not spec.supports_lazy_loading else None


def random_init_plan(shell: nn.Module, ep_config: EPConfig | None, dtype: torch.dtype) -> LazyLoadPlan:
    """The plan a checkpoint load makes, over the shell's own keys: this rank's slice of each fused expert bank
    (``EXPERT_SHARD``), its own experts of a per-expert bank, and every other tensor whole. ``ep_config`` must have its
    experts assigned; ``None`` shards nothing."""
    keys = list(shell.state_dict().keys())
    nested = nested_expert_keys(keys)
    if nested:
        raise RuntimeError(
            f"init_from_scratch: {type(shell).__name__} nests its expert index under an extra module "
            f"({nested[:KEY_PREVIEW_COUNT]}), which the EP planner cannot shard. Set ep_lazy_loading: false to draw "
            f"the whole model on every rank."
        )
    weight_map = dict.fromkeys(keys, RANDOM_INIT_SOURCE)
    model_keys = set(keys)
    return LazyLoadPlan(
        model=shell,
        plans=WeightPlanner(ep_config).build(weight_map, {}, model_keys),
        weight_map=weight_map,
        shard_files=[],
        missing_shard_files=[],
        # The shell's own keys: a per-expert bank holds modules, not checkpoint keys to fuse.
        expert_layout=ExpertKeyLayout.FUSED,
        disk_to_model={},
        model_keys=model_keys,
        dtype=dtype,
    )


def draw_planned_weights(
    model: nn.Module,
    plans: list[WeightPlan],
    *,
    seed: int,
    what: str,
    name_in_model: Callable[[str], str] | None = None,
) -> bool:
    """Give each planned parameter of ``model`` CPU storage at its planned shape (its rows of the expert axis where the
    plan shards it), re-tie, then draw it keyed on its name in the unsplit model (``name_in_model``). A parameter
    planned ``IGNORE`` (another rank's expert) stays on meta. Returns whether any tensor holds a slice of its experts,
    as a checkpoint load reports it to the EP patch."""
    by_key = {plan.model_key: plan for plan in plans}
    sliced: dict[str, range] = {}
    for name, param in list(model.named_parameters()):
        plan = by_key.get(name)
        if plan is None or plan.action is WeightAction.IGNORE:
            continue
        if plan.action is WeightAction.EXPERT_SHARD:
            if plan.shard_dim != 0:
                raise RuntimeError(f"init_from_scratch: {name} is planned sharded on dim {plan.shard_dim}, not 0.")
            shape = (plan.shard_end - plan.shard_start, *param.shape[1:])
            assign_tensor_to_model(model, name, torch.empty(shape, dtype=param.dtype))
            sliced[name] = range(plan.shard_start, plan.shard_end)
        else:
            materialize_empty_like(model, name, "cpu", None)
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    # The whole build leaves the global CPU generator as it was, as build_keyed_model does.
    with torch.random.fork_rng(devices=[]):
        draw_from_scratch_(model, seed, what=what, sliced=sliced, name_in_model=name_in_model)
    return bool(sliced)


def stranded_on_meta(model: nn.Module, context: str) -> str | None:
    """Why a parameter or buffer of a loaded ``model`` is still on meta, or ``None``."""
    stranded = sorted(name for name, tensor in model.state_dict().items() if tensor is not None and tensor.is_meta)
    if not stranded:
        return None
    return (
        f"{context}: {len(stranded)} tensor(s) were never drawn and remain on the meta device. First few: "
        f"{stranded[:KEY_PREVIEW_COUNT]}."
    )
