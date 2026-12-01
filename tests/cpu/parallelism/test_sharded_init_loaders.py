"""The keyed random init through the sharded loaders themselves, against the routes that draw the whole model:
- every rank of lazy EP (ep2) and EP x ETP (ep2 x etp2), through ``load_ep_model``, holds what the same rank holds under
  ``ep_lazy_loading: false``, bit for bit and at the same dtypes, for every MoE family, on gloo ranks,
- each PP stage of pp2, through ``load_pp_stage_model``, holds its layers as the whole-model draw holds them under
  their unsplit names, in one process,
- dense TP on two gloo ranks: every sharded tensor's full value equals the whole-model draw, tied and untied,
- the sharded EP and PP routes leave the global CPU generator as they found it,
- a rank that raises in the sharded EP draw raises on every rank, and a plan that leaves a module on meta, whole or in
  part, is refused by name on every rank.
The tests in tests/cpu/model_loading/test_sharded_init.py call the planner and the draw directly. These call the
loaders, so the routing, the EP patch, the cast and the gates run as a job runs them."""

from __future__ import annotations

import copy
import datetime
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor
from transformers import Qwen3Config, Qwen3ForCausalLM

import halo.model_loading.parallel.ep as ep_loading
import halo.model_loading.parallel.pp as pp_loading
import halo.model_loading.parallel.tp as tp_loading
import halo.model_loading.parallel.whole_model as whole_model
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.mesh import build_dp_tp_mesh
from halo.distributed.pipeline_parallel.model_rules import reject_unsupported_pp_structure
from halo.model_loading.lazy_safetensors.materialization import WeightAction
from halo.model_loading.lazy_safetensors.meta_shell import build_config_meta_shell
from halo.model_loading.parallel.keyed_init import build_keyed_model
from halo.model_loading.parallel.model_source import ModelSource
from halo.model_loading.parallel.pp import _plan_stage
from halo.model_loading.parallel.sharded_init import build_random_init_plan, random_init_blocker
from halo.models.moe.config_fields import require_expert_count
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_MOE_FAMILIES

SEED = 1234
DTYPE = torch.bfloat16
PG_TIMEOUT = datetime.timedelta(seconds=120)
# A rank's failure must reach its peers through the store join, well inside this: a peer left in a collective would
# wait it out and raise a timeout instead of the failure.
FAILURE_PG_TIMEOUT = datetime.timedelta(seconds=60)
INJECTED = "injected draw failure on rank 1"


def _config(name: str):
    return TINY_MOE_FAMILIES[name].build({}).config


def _state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Parameters and every buffer, each as the tensor a rank holds (a DTensor's local shard)."""
    return {**dict(model.named_buffers()), **model.state_dict()}


def _differ(got: dict[str, torch.Tensor], want: dict[str, torch.Tensor]) -> list[str]:
    """Keys whose shape, dtype or bits differ, each with both sides' shape and dtype, and keys only one side holds."""
    differ = [f"{key} (only {'loaded' if key in got else 'expected'})" for key in sorted(set(got) ^ set(want))]
    for key in sorted(set(got) & set(want)):
        a, b = got[key], want[key]
        if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b):
            differ.append(f"{key} ({tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype})")
    return differ


# ---------------------------------------------------------------------------------------------------------------- EP


# One EPConfig per layout and rank, its groups built once: a gloo group holds threads, and a config per load would run
# a rank out of them. Each load takes a copy, which the loader assigns its family's experts.
_ep_configs: dict[tuple[int, int], EPConfig] = {}


def _ep_pc(ep_size: int, expert_tp_size: int, *, lazy: bool, fp32_non_ep: bool) -> SimpleNamespace:
    world = ep_size * expert_tp_size
    if (ep_size, expert_tp_size) not in _ep_configs:
        _ep_configs[ep_size, expert_tp_size] = EPConfig(
            ep_size=ep_size,
            stage_world_size=world,
            nvlink_domain_size=world,
            expert_tp_size=expert_tp_size,
            experts_fsdp_managed=False,
            use_grouped_gemm=False,
        )
    ep_config = copy.copy(_ep_configs[ep_size, expert_tp_size])
    return SimpleNamespace(
        ep_size=ep_size,
        tp_size=1,
        data_parallel_size=1,
        ep_lazy_loading=lazy,
        max_concurrent_loading=1,
        fp32_non_ep_params=fp32_non_ep,
        ep_config=lambda: ep_config,
    )


def _ep_load(
    name: str, ep_size: int, expert_tp_size: int, *, lazy: bool, fp32_non_ep: bool = False
) -> tuple[nn.Module, bool]:
    """The loaded model, and whether the load moved the global CPU generator (the config is built first, since a
    tiny family builds its config by building the model)."""
    family = TINY_MOE_FAMILIES[name]
    kwargs = {"config": _config(name), "dtype": DTYPE, "trust_remote_code": family.trust_remote_code}
    pc = _ep_pc(ep_size, expert_tp_size, lazy=lazy, fp32_non_ep=fp32_non_ep)
    before = torch.random.get_rng_state()
    model = ep_loading.load_ep_model(
        ModelSource(name, None, "<keyed random init>", random_init_seed=SEED),
        pc,
        family.load_class,
        kwargs,
        preserve_checkpoint_precision=False,
    )
    return model, not torch.equal(before, torch.random.get_rng_state())


def _ep_rank(
    rank: int, families: list[str], ep_size: int, expert_tp_size: int, fp32_variants: tuple[bool, ...]
) -> None:
    """Each family through the sharded route and the ``ep_lazy_loading: false`` route on this rank, which must hold
    the same tensors. A family the lazy path refuses takes the whole route both times, and is skipped."""
    sharded_calls: list[str] = []
    real_sharded = ep_loading.load_ep_model_random_init
    failures, checked = [], []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(
            ep_loading,
            "load_ep_model_random_init",
            lambda *a, **k: sharded_calls.append("sharded") or real_sharded(*a, **k),
        )
        for name in families:
            if require_expert_count(_config(name)) % ep_size or random_init_blocker(_config(name)) is not None:
                continue
            for fp32_non_ep in fp32_variants:
                sharded, moved = _ep_load(name, ep_size, expert_tp_size, lazy=True, fp32_non_ep=fp32_non_ep)
                if moved:
                    failures.append(f"{name}: the sharded route moved the global CPU generator")
                whole, _ = _ep_load(name, ep_size, expert_tp_size, lazy=False, fp32_non_ep=fp32_non_ep)
                differ = _differ(_state(sharded), _state(whole))
                if differ:
                    failures.append(f"{name} (fp32_non_ep_params={fp32_non_ep}): {differ[:6]}")
            checked.append(name)
    assert not failures, f"rank {rank}: {failures}"
    # Anti-vacuity: the sharded route ran for every family checked, and most families were checked.
    assert len(sharded_calls) == len(fp32_variants) * len(checked), (sharded_calls, checked)
    assert len(checked) >= len(families) // 2, f"rank {rank}: only {checked} took the sharded route"


@pytest.mark.parametrize(
    ("ep_size", "expert_tp_size", "fp32_variants"),
    [(2, 1, (False, True)), (2, 2, (False,))],
    ids=["ep2", "ep2_etp2"],
)
def test_each_rank_of_the_sharded_ep_draw_holds_what_the_whole_draw_leaves_it(ep_size, expert_tp_size, fp32_variants):
    """``fp32_non_ep_params: true`` keeps the non-expert tensors in fp32 and casts the EP blocks, a second cast path,
    checked at ep2."""
    run_gloo_ranks(
        _ep_rank,
        ep_size * expert_tp_size,
        sorted(TINY_MOE_FAMILIES),
        ep_size,
        expert_tp_size,
        fp32_variants,
        pg_timeout=PG_TIMEOUT,
    )


def _expect_raised_on_every_rank(rank: int, load, match: str) -> None:
    """``load`` must raise on this rank with ``match`` in its message, whichever rank failed."""
    with pytest.raises(RuntimeError) as raised:
        load()
    assert match in str(raised.value), f"rank {rank}: {type(raised.value).__name__}: {raised.value}"


def _ignore_on_rank_1(keys: tuple[str, ...]):
    """A plan builder that plans ``keys`` another rank's on rank 1, as a planner bug would."""
    real = ep_loading.build_random_init_plan

    def build(shell, ep_config, dtype):
        plan = real(shell, ep_config, dtype)
        if torch.distributed.get_rank() == 1:
            plan.plans[:] = [replace(p, action=WeightAction.IGNORE) if p.model_key in keys else p for p in plan.plans]
        return plan

    return build


def _failing_rank(rank: int) -> None:
    load = lambda: _ep_load("qwen3_moe", 2, 1, lazy=True)  # noqa: E731
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        real_draw = ep_loading.draw_planned_weights_

        def draw(*args, **kwargs):
            if rank == 1:
                raise RuntimeError(INJECTED)
            return real_draw(*args, **kwargs)

        mp.setattr(ep_loading, "draw_planned_weights_", draw)
        _expect_raised_on_every_rank(rank, load, INJECTED)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(ep_loading, "build_random_init_plan", _ignore_on_rank_1(("lm_head.weight",)))
        _expect_raised_on_every_rank(rank, load, "remain on the meta device")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(ep_loading, "build_random_init_plan", _ignore_on_rank_1(("model.layers.0.mlp.experts.down_proj",)))
        _expect_raised_on_every_rank(rank, load, "beside drawn parameters")


def test_a_rank_that_fails_in_the_sharded_ep_draw_fails_every_rank():
    """A raise in the draw, a module the plan left on meta and one it left on meta in part: each raises on both ranks
    with its own reason, through the node load's join, where a peer left waiting would time out instead."""
    run_gloo_ranks(_failing_rank, 2, pg_timeout=FAILURE_PG_TIMEOUT)


# ---------------------------------------------------------------------------------------------------------------- PP


def _pp_stage(name: str, pp_rank: int, model_dir: str) -> tuple[nn.Module, bool]:
    """The stage, and whether its load moved the global CPU generator."""
    family = TINY_MOE_FAMILIES[name]
    pc = SimpleNamespace(pp_rank=pp_rank, pp_size=2, pp_split=None, fp32_non_ep_params=False, ep_config=lambda: None)
    kwargs = {"config": _config(name), "dtype": DTYPE, "trust_remote_code": family.trust_remote_code}
    before = torch.random.get_rng_state()
    model = pp_loading.load_pp_stage_model(
        ModelSource(name, None, model_dir, random_init_seed=SEED),
        pc,
        family.load_class,
        kwargs,
        preserve_checkpoint_precision=False,
        wraps_experts=False,
    )
    return model, not torch.equal(before, torch.random.get_rng_state())


def _random_init_base(name: str):
    """The unsplit model's random-init plan, which the stage planner cuts."""
    family = TINY_MOE_FAMILIES[name]
    shell = build_config_meta_shell(
        family.load_class, _config(name), DTYPE, trust_remote_code=family.trust_remote_code
    )
    return build_random_init_plan(shell, None, DTYPE)


@pytest.mark.parametrize("name", sorted(TINY_MOE_FAMILIES))
def test_each_pp_stage_loader_holds_its_layers_as_the_whole_draw(name, tmp_path, monkeypatch):
    """Stage 1's layer 0 is the whole draw's layer ``lo``: a stage keyed on its re-based names would draw stage 0's
    values there."""
    family = TINY_MOE_FAMILIES[name]
    shell = build_config_meta_shell(
        family.load_class, _config(name), DTYPE, trust_remote_code=family.trust_remote_code
    )
    try:
        reject_unsupported_pp_structure(shell)
    except ValueError as e:  # every refusal of the structure gate; any other error is a failure
        pytest.skip(f"PP refuses {name}: {e}")
    if random_init_blocker(_config(name)) is not None:
        pytest.skip(f"PP refuses a random init of {name}, as it refuses its checkpoint")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _config(name).save_pretrained(tmp_path)
    # The whole load at the same run dtype, with its cast and finalize, which every stage must reproduce.
    whole_load = whole_model.load_whole_model(
        family.load_class,
        ModelSource(name, None, str(tmp_path), random_init_seed=SEED),
        SimpleNamespace(max_concurrent_loading=1, fp32_non_ep_params=False),
        load_phase="Model load",
        ep_config=None,
        config=_config(name),
        dtype=DTYPE,
        trust_remote_code=family.trust_remote_code,
    )
    whole = _state(whole_load)
    covered: set[str] = set()
    for pp_rank in range(2):
        base = _random_init_base(name)
        try:
            # The stage's key → its key in the unsplit model, as the planner re-bases a stage.
            model_key = _plan_stage(base, "<keyed random init>", pp_rank, 2, None, None)[4].model_key
        except ValueError as e:  # a split the family's partition rules refuse; a plan that fails to build fails above
            pytest.skip(f"PP refuses this split of {name}: {e}")
        model, moved = _pp_stage(name, pp_rank, str(tmp_path))
        assert not moved, f"stage {pp_rank} moved the global CPU generator"
        stage = _state(model)
        expected = {key: whole[model_key(key)] for key in stage}
        differ = _differ(stage, expected)
        assert not differ, f"stage {pp_rank}: {differ[:8]}"
        covered |= {model_key(key) for key in model.state_dict()}
    # Every parameter and persistent buffer of the unsplit model sits on one stage or another.
    missing = sorted(set(whole_load.state_dict()) - covered)
    assert not missing, missing[:8]


# ---------------------------------------------------------------------------------------------------------- dense TP

TP_SIZE = 2


def _tp_config(tied: bool) -> Qwen3Config:
    return Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=tied,
    )


def _tp_rank(rank: int, tied: bool) -> None:
    pc = SimpleNamespace(tp_size=TP_SIZE, data_parallel_size=1, max_concurrent_loading=1, fp32_non_ep_params=False)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(
            tp_loading,
            "build_dp_tp_mesh",
            lambda tp_size, dp_size: build_dp_tp_mesh(tp_size, dp_size, device_type="cpu"),
        )
        model = tp_loading.load_tp_model(
            ModelSource("qwen3", None, "<keyed random init>", random_init_seed=SEED),
            pc,
            Qwen3ForCausalLM,
            {"config": _tp_config(tied), "dtype": DTYPE},
            preserve_checkpoint_precision=False,
        )
    whole = build_keyed_model(Qwen3ForCausalLM, _tp_config(tied), DTYPE, seed=SEED, trust_remote_code=False)
    full = {
        key: value.full_tensor() if isinstance(value, DTensor) else value for key, value in model.state_dict().items()
    }
    sharded = [key for key, value in model.state_dict().items() if isinstance(value, DTensor)]
    assert sharded, f"rank {rank}: the TP load sharded nothing"
    differ = _differ(full, copy.copy(whole.state_dict()))
    assert not differ, f"rank {rank}: {differ[:8]}"


@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
def test_dense_tp_shards_the_whole_draw(tied):
    """Each rank draws the whole model with the run's seed: a rank-dependent draw would give each shard another
    model's values, which only the gathered tensors show."""
    run_gloo_ranks(_tp_rank, TP_SIZE, tied, pg_timeout=PG_TIMEOUT)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
