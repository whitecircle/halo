"""The keyed random init on the sharded loaders: a rank that keeps part of the model draws that part, and
it equals the same part of the whole-model draw.
- each EP rank of ep2 and ep4 holds its slice of every expert bank and the rest of the model as the whole draw holds
  them, for every MoE family, and the ranks' slices concatenate to the whole draw,
- each PP stage of pp2 and of pp2 x ep2 holds its layers as the whole draw does, keyed on their unsplit names,
- another rank's experts stay on meta and are never drawn,
- a plan that slices a tensor outside every bank the EP layer claims is refused.
Tiny models on CPU, one process: the planner and the draw read only the rank's expert range and stage."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.distributed.pipeline_parallel.model_rules import reject_unsupported_pp_structure
from halo.model_loading.lazy_safetensors.materialization import WeightAction, WeightPlan
from halo.model_loading.lazy_safetensors.meta_shell import build_config_meta_shell
from halo.model_loading.parallel.keyed_init import build_keyed_model
from halo.model_loading.parallel.pp import _plan_stage
from halo.model_loading.parallel.sharded_init import build_random_init_plan, draw_planned_weights_
from halo.models.moe.config_fields import require_expert_count
from tests.common.tiny_models import TINY_MOE_FAMILIES

SEED = 1234
PP_SIZE = 2


def _config(name: str):
    return TINY_MOE_FAMILIES[name].build({}).config


def _state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Parameters and every buffer, as DeepSeek-V4's ``tid2eid`` table is a buffer the draw writes."""
    return {**dict(model.named_buffers()), **model.state_dict()}


def _whole(name: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    family = TINY_MOE_FAMILIES[name]
    model = build_keyed_model(
        family.load_class, _config(name), dtype, seed=SEED, trust_remote_code=family.trust_remote_code
    )
    return _state(model)


def _shell(name: str, dtype: torch.dtype) -> nn.Module:
    family = TINY_MOE_FAMILIES[name]
    return build_config_meta_shell(family.load_class, _config(name), dtype, trust_remote_code=family.trust_remote_code)


def _ep_rank(name: str, ep_rank: int, ep_size: int) -> SimpleNamespace:
    """The three fields the planner reads off an ``EPConfig``: the rank's expert range and the count."""
    num_experts = require_expert_count(_config(name))
    if num_experts % ep_size:
        pytest.skip(f"{num_experts} experts do not split over ep{ep_size}")
    per_rank = num_experts // ep_size
    return SimpleNamespace(
        expert_start_idx=ep_rank * per_rank, expert_end_idx=(ep_rank + 1) * per_rank, num_experts=num_experts
    )


def _held_as_drawn(
    state: dict[str, torch.Tensor], plans: list[WeightPlan], whole: dict[str, torch.Tensor], model_key=lambda k: k
) -> tuple[list[str], int]:
    """The tensors of one rank's ``state`` that differ from their part of the ``whole`` draw, and how many tensors it
    left on meta, each of which must be planned another rank's."""
    by_key = {plan.model_key: plan for plan in plans}
    differ, on_meta = [], 0
    for key, tensor in state.items():
        plan = by_key.get(key)
        if tensor.is_meta:
            assert plan is not None and plan.action is WeightAction.IGNORE, f"{key} left on meta, planned {plan}"
            on_meta += 1
            continue
        expected = whole[model_key(key)]
        if plan is not None and plan.action is WeightAction.EXPERT_SHARD:
            expected = expected[plan.shard_start : plan.shard_end]
        if tensor.shape != expected.shape or not torch.equal(tensor, expected):
            differ.append(key)
    return differ, on_meta


@pytest.mark.parametrize("ep_size", [2, 4], ids=["ep2", "ep4"])
@pytest.mark.parametrize("name", sorted(TINY_MOE_FAMILIES))
def test_each_ep_rank_draws_its_slice_of_the_whole_draw(name, ep_size):
    """What a lazy EP rank holds after the draw, against the whole-model draw ep1 and ``ep_lazy_loading: false`` make,
    and the ranks' slices of each bank concatenated against the whole bank."""
    whole = _whole(name, torch.float32)
    slices: dict[str, list[torch.Tensor]] = {}
    held_apart = 0
    for ep_rank in range(ep_size):
        shell = _shell(name, torch.float32)
        plans = build_random_init_plan(shell, _ep_rank(name, ep_rank, ep_size), torch.float32).plans
        draw_planned_weights_(shell, plans, seed=SEED, what=name)
        state = _state(shell)
        differ, on_meta = _held_as_drawn(state, plans, whole)
        assert not differ, f"ep rank {ep_rank}: {differ[:8]}"
        held_apart += on_meta
        for plan in plans:
            if plan.action is WeightAction.EXPERT_SHARD:
                slices.setdefault(plan.model_key, []).append(state[plan.model_key])
    # Anti-vacuity: every family's experts are split, as fused slices or as per-expert modules left to their rank.
    assert slices or held_apart, f"{name}: no rank held less than the whole model"
    torn = [key for key, parts in slices.items() if not torch.equal(torch.cat(parts), whole[key])]
    assert not torn, torn


def test_an_ep_rank_draws_its_slice_in_bf16_as_the_whole_draw():
    """At the run dtype a GPU row trains in, whose generator steps differ from fp32's."""
    whole = _whole("qwen3_moe", torch.bfloat16)
    shell = _shell("qwen3_moe", torch.bfloat16)
    plans = build_random_init_plan(shell, _ep_rank("qwen3_moe", 1, 2), torch.bfloat16).plans
    draw_planned_weights_(shell, plans, seed=SEED, what="qwen3_moe")
    differ, _ = _held_as_drawn(_state(shell), plans, whole)
    assert not differ, differ[:8]


@pytest.mark.parametrize("ep_size", [1, 2], ids=["pp2", "pp2_ep2"])
@pytest.mark.parametrize("name", sorted(TINY_MOE_FAMILIES))
def test_each_pp_stage_draws_its_layers_as_the_whole_draw(name, ep_size):
    """Each stage's layers are re-based to 0 and drawn under their names in the unsplit model, so stage 1's layer 0 is
    the whole draw's layer ``lo``. Together the stages hold every layer."""
    try:
        reject_unsupported_pp_structure(_shell(name, torch.float32))
    except (ValueError, RuntimeError, NotImplementedError) as e:
        pytest.skip(f"PP refuses {name}: {e}")
    whole = _whole(name, torch.float32)
    covered: set[str] = set()
    for pp_rank in range(PP_SIZE):
        for ep_rank in range(ep_size):
            ep = _ep_rank(name, ep_rank, ep_size) if ep_size > 1 else None
            base = build_random_init_plan(_shell(name, torch.float32), ep, torch.float32)
            try:
                plans, _dropped, _fusion, _partition, stage_filter = _plan_stage(
                    base, "<random init>", pp_rank, PP_SIZE, None, None
                )
            except ValueError as e:
                # The partition gate, the same for a checkpoint: the tiny config's layer pattern cannot split here.
                pytest.skip(f"PP refuses this split of {name}: {e}")
            draw_planned_weights_(base.model, plans, seed=SEED, what=name, name_in_model=stage_filter.model_key)
            differ, _ = _held_as_drawn(_state(base.model), plans, whole, stage_filter.model_key)
            assert not differ, f"stage {pp_rank}, ep rank {ep_rank}: {differ[:8]}"
            covered |= {stage_filter.model_key(key) for key in _state(base.model)}
    assert set(whole) <= covered, sorted(set(whole) - covered)[:8]


def test_a_slice_outside_every_claimed_bank_is_refused():
    """A plan that slices a tensor the draw does not treat as a bank would draw its experts from one stream."""
    shell = _shell("qwen3_moe", torch.float32)
    plans = build_random_init_plan(shell, None, torch.float32).plans
    head = next(plan for plan in plans if plan.model_key == "lm_head.weight")
    rows = shell.get_parameter("lm_head.weight").shape[0]
    plans[plans.index(head)] = replace(
        head, action=WeightAction.EXPERT_SHARD, shard_dim=0, shard_start=0, shard_end=rows // 2
    )
    with pytest.raises(RuntimeError, match="no EP layer claims it as a fused expert bank"):
        draw_planned_weights_(shell, plans, seed=SEED, what="qwen3_moe")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
