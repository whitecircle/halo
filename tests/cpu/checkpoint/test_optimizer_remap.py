#!/usr/bin/env python
"""A resume under another world size, HSDP, TP, CP, EP or expert-TP layout rebuilds every rank's optimizer state from the
old shards, on gloo ranks. The oracle is the layout's own sharding: each weight encodes its global indices, an expert's
ahead of the split into EP ranks, and each saved moment is a function of its weight, so a restored one must equal that
function of whatever slice of the weight the live rank holds."""

from __future__ import annotations

import dataclasses
import datetime
import json
import logging
import os
import re
import shutil
import time
import zlib
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torch.distributed.tensor.placement_types import _StridedShard
from transformers import get_linear_schedule_with_warmup

import halo.checkpoint.parallel.optimizer as optimizer_store
import halo.distributed.expert_parallel.config as ep_config_module
from halo.checkpoint.format import OPTIMIZER_META_FILE, optimizer_shard_filename
from halo.checkpoint.parallel.optimizer import OptimizerShardStore
from halo.checkpoint.parallel.optimizer_remap import (
    _dtensor_slice,
    read_remapped_state,
    shard_placement,
    trainable_slices,
)
from halo.checkpoint.parallel.sidecars import save_lr_scheduler
from halo.distributed.context_parallel.config import CPConfig
from halo.distributed.context_parallel.model_rules import SUPPORTED_ATTN_IMPLEMENTATIONS
from halo.distributed.context_parallel.ulysses_model import UlyssesModel
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.distributed.tensor_parallel.parallelize_attention import shard_sinks_param
from halo.model_loading.parallel.peft_setup import apply_cp_adapter_trainability
from halo.models.introspection.unwrapping import plain_adapter_key, unwrap_toolkit_wrappers
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.muon import _advance_steps_and_collect_grads
from halo.runtime.dtensor import to_local
from tests.common.checkpoint_io import shard_store_context
from tests.common.distributed import apply_hf_tensor_parallelism, fake_process_group_mesh
from tests.common.gloo import run_gloo_ranks
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model

PG_TIMEOUT = datetime.timedelta(seconds=120)
HEADS = 4


@dataclasses.dataclass(frozen=True)
class Layout:
    dp: int = 1
    tp: int = 1
    cp: int = 1
    domains: int = 1  # Above one: HSDP, a replica per NVLink domain.
    ep: int = 1
    etp: int = 1

    @property
    def world(self) -> int:
        return self.dp * self.tp

    @property
    def spreads_experts(self) -> bool:
        return self.ep * self.etp > 1

    @property
    def name(self) -> str:
        return "-".join(f"{key}{value}" for key, value in dataclasses.asdict(self).items() if value > 1)


DP2, DP3, DP4 = Layout(dp=2), Layout(dp=3), Layout(dp=4)
TP2, DP2_TP2, DP3_TP2 = Layout(tp=2), Layout(dp=2, tp=2), Layout(dp=3, tp=2)
HSDP, DP4_CP2, DP4_CP4 = Layout(dp=4, domains=2), Layout(dp=4, cp=2), Layout(dp=4, cp=4)
CHANGES = [
    (DP4, DP2),
    (DP2, DP4),
    (DP4, DP3),  # No dim divides by three, so FSDP2 cuts short and uneven last chunks.
    (TP2, DP2),
    (DP2, TP2),
    (HSDP, DP2),
    (DP4, HSDP),
    (DP4, DP4_CP2),
    (DP4_CP2, DP2),
    (DP4_CP2, DP4_CP4),
    (DP3_TP2, DP2_TP2),
    (DP2_TP2, DP3),
]
EP2, EP4, EP2_ETP2 = Layout(dp=2, ep=2), Layout(dp=4, ep=4), Layout(dp=4, ep=2, etp=2)
ETP2, EP2_TWICE, EP2_CP2 = Layout(dp=2, etp=2), Layout(dp=4, ep=2), Layout(dp=2, ep=2, cp=2)
CHANGES += [
    (EP2, EP4),
    (EP4, EP2),
    (EP2_ETP2, EP4),  # Expert TP off fuses the halves of every GLU bank, and on splits them.
    (EP4, EP2_ETP2),
    (EP2_ETP2, ETP2),
    (EP2_TWICE, EP4),  # Two EP groups are replicas, and only the first one's shards hold the experts.
    (EP4, EP2_TWICE),
    (EP2, DP2),  # Without an EP group FSDP2 shards the experts.
    (DP4, EP2),
    (EP2, EP2_CP2),
]
# What sets "split_glu_whole" apart from "split_glu": FSDP2 leaves its experts whole on every rank, and one replica alone
# writes them. The config refuses it under TP and CP.
CONFIGS = {"split_glu_whole": {"fsdp_shard_ep1_experts": False}}
# One per way of storing a bank: a fused GLU, a split one, GPT-OSS's interleaved one with biases, and no gate at all.
MOE_FAMILIES = {
    "split_glu": "qwen3_moe",
    "split_glu_whole": "qwen3_moe",
    "fused_glu": "qwen3_5_moe_text",
    "expert_lora": "qwen3_5_moe_text",
    "interleaved_glu": "gpt_oss",
    "interleaved_loop": "gpt_oss",
    "gateless": "nemotron_h",
}
OPTIMIZERS = ("AdamW", "AdamWBF16")
LR, WARMUP, SAVED_STEPS, TOTAL_STEPS = 1e-3, 2, 5, 20


def _config(layout: Layout, **overrides):
    return make_parallelism_config(
        world_size=layout.world,
        gpus_per_node=layout.world // layout.domains,
        rank=dist.get_rank(),
        tp_size=layout.tp,
        cp_size=layout.cp,
        use_hsdp=layout.domains > 1,
        ep_size=layout.ep,
        expert_tp_size=layout.etp,
        **overrides,
    )


def _name_code(name: str) -> int:
    """A number of the parameter's own, the same whether CP wraps it or not."""
    return zlib.crc32(plain_adapter_key(name).encode()) % 997


def _step_code(name: str) -> int:
    """The same for every spelling of a GLU's two input projections, which one layout fuses and another splits."""
    return _name_code(re.sub(r"(gate_up|gate|up)_proj(_gmm)?", "glu_proj", plain_adapter_key(name)))


def _encode_indices(named_params, first: int = 0) -> None:
    """Every weight from its global index, the tensor starting at element ``first``, in values bf16 holds exactly: a
    moment read from another index differs."""
    for name, param in named_params:
        code = ((first + torch.arange(param.numel())) * 7 + _name_code(name)) % 251
        param.data.copy_(code.view_as(param))


def _split_experts(model: nn.Module, kind: str, layout: Layout) -> list[nn.Parameter]:
    """COLLECTIVE. The EP layers of ``layout``; returns the parameters FSDP2 leaves alone."""
    managed = not layout.spreads_experts and kind != "split_glu_whole"
    config = EPConfig(
        ep_size=layout.ep,
        expert_tp_size=layout.etp,
        stage_world_size=layout.world,
        nvlink_domain_size=layout.world,
        experts_fsdp_managed=managed,
        expert_lora=ExpertLoraSpec(r=8, alpha=8) if kind == "expert_lora" else None,
    )
    with pytest.MonkeyPatch.context() as patch:
        # GPT-OSS stores its banks de-interleaved for the grouped GEMM alone, which a CPU never runs.
        patch.setattr(ep_config_module, "supports_grouped_mm", lambda: kind != "interleaved_loop")
        apply_ep_layers(model, config)
    layers = named_ep_layers(model)
    for path, layer in layers:
        for attr, adapter in layer.expert_lora_named_params():
            _encode_indices([(f"{path}.{attr}", adapter)], first=layer.expert_start * adapter[0].numel())
    return [] if managed else [param for _, layer in layers for param in layer.parameters()]


def _trainable(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [(name, param) for name, param in model.named_parameters() if param.requires_grad]


def _never_stepped(name: str, optimizer: torch.optim.Optimizer) -> bool:
    """The parameters these tests leave without a gradient, one of them shaped like others that have state, and any
    under an optimizer that keeps no state."""
    return isinstance(optimizer, torch.optim.SGD) or (
        name.endswith(("sinks", "input_layernorm.weight")) and isinstance(optimizer, torch.optim.AdamW)
    )


def _build(kind: str, layout: Layout, dtype: torch.dtype, **overrides) -> nn.Module:
    """COLLECTIVE. The same weights in every layout, sharded by production's own TP and FSDP2 code."""
    torch.manual_seed(0)
    ignored: list[nn.Parameter] = []
    overrides = {"num_hidden_layers": 1, "num_key_value_heads": HEADS, **overrides}  # As many as the largest CP size.
    if kind in MOE_FAMILIES:
        model = tiny_family_model(TINY_MOE_FAMILIES[MOE_FAMILIES[kind]], overrides=overrides).to(dtype)
        _encode_indices(model.named_parameters())
        ignored = _split_experts(model, kind, layout)
    else:
        overrides = {"vocab_size": 97, "tie_word_embeddings": False, **overrides}
        model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], overrides=overrides)
        # GPT-OSS's per-head sinks, the one parameter TP slices by hand rather than as a DTensor.
        model.model.layers[0].self_attn.sinks = nn.Parameter(torch.randn(HEADS))
    if layout.cp > 1:
        model.config._attn_implementation = SUPPORTED_ATTN_IMPLEMENTATIONS[0]
        cp_config = CPConfig(
            layout.cp, stage_world_size=layout.world, stage_base_rank=0, nvlink_domain_size=layout.world
        )
        model = UlyssesModel(model, cp_config)
    if kind == "lora":
        model = get_peft_model(model, LoraConfig(r=4, target_modules=["q_proj", "v_proj"]))
        if layout.cp > 1:
            apply_cp_adapter_trainability(model)
    if kind not in MOE_FAMILIES:
        model.to(dtype)
        _encode_indices(model.named_parameters())
    if layout.tp > 1:
        names = ("dp", "tp") if layout.dp > 1 else ("tp",)
        shape = (layout.dp, layout.tp) if layout.dp > 1 else (layout.tp,)
        mesh = init_device_mesh("cpu", shape, mesh_dim_names=names)
        apply_hf_tensor_parallelism(model, mesh["tp"])
        model._device_mesh = mesh
        shard_sinks_param(model, model.model.layers[0].self_attn, "model.layers.0.self_attn", mesh["tp"])
        dp_mesh = mesh["dp"] if layout.dp > 1 else None
    elif layout.domains > 1:
        shape = (layout.domains, layout.dp // layout.domains)
        dp_mesh = init_device_mesh("cpu", shape, mesh_dim_names=("dp_replicate", "dp_shard"))
    else:
        dp_mesh = init_device_mesh("cpu", (layout.dp,), mesh_dim_names=("dp",))
    if dp_mesh is not None:
        policy = mixed_precision_policy(dtype, fp32_reduce=False, cast_forward_inputs=False)
        apply_fsdp2_per_layer(model, dp_mesh, policy, False, IdentityParamSet(ignored))
    return model


def _optimizer(name: str, model: nn.Module, *, groups: int = 1) -> torch.optim.Optimizer:
    named = _trainable(model)
    split = [named[index::groups] for index in range(groups)]
    if name == "AdamWBF16":
        return AdamWBF16([{"params": part} for part in split], lr=LR, use_triton=False)
    if name == "SGD":
        return torch.optim.SGD([param for _, param in named], lr=LR)
    return torch.optim.AdamW([{"params": [param for _, param in part]} for part in split], lr=LR, foreach=False)


def _schedule(optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.LambdaLR:
    return get_linear_schedule_with_warmup(optimizer, WARMUP, TOTAL_STEPS)


def _wrong_schedule(model: nn.Module, optimizer: torch.optim.Optimizer, scheduler) -> list[str]:
    """COLLECTIVE. The restored learning rates, and the ones a real step moves them to."""
    wrong = []
    for done in (SAVED_STEPS, SAVED_STEPS + 1):
        expected = LR * (TOTAL_STEPS - done) / (TOTAL_STEPS - WARMUP)
        rates = [group["lr"] for group in optimizer.param_groups]
        if rates != pytest.approx([expected] * len(rates)):
            wrong.append(f"learning rates {rates} after {done} steps, not {expected}")
        for name, param in _trainable(model):
            param.grad = None if _never_stepped(name, optimizer) else torch.ones_like(param)
        optimizer.step()
        scheduler.step()
    return wrong


def _moments(weight: torch.Tensor) -> dict[str, torch.Tensor]:
    return {"exp_avg": weight * 2, "exp_avg_sq": weight * weight + 1}


def _fill(model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    for name, param in _trainable(model):
        if _never_stepped(name, optimizer):
            continue
        step = _step_code(name)
        step = step if isinstance(optimizer, AdamWBF16) else torch.tensor(float(step))
        optimizer.state[param] = {"step": step, **_moments(param.detach().clone())}


def _wrong_state(model: nn.Module, optimizer: torch.optim.Optimizer) -> list[str]:
    wrong = []
    for name, param in _trainable(model):
        if _never_stepped(name, optimizer):
            continue
        state = optimizer.state[param]
        if int(state["step"]) != _step_code(name):
            wrong.append(f"{name}: step {state['step']}")
        for key, expected in _moments(param.detach()).items():
            value = state[key]
            if isinstance(value, DTensor) != isinstance(param.data, DTensor):
                wrong.append(f"{name}.{key}: {type(value).__name__} for a {type(param.data).__name__}")
            elif isinstance(value, DTensor) and value.placements != param.placements:
                wrong.append(f"{name}.{key}: placed {value.placements}, its parameter {param.placements}")
            elif value.dtype != param.dtype or not torch.equal(to_local(value), to_local(expected)):
                wrong.append(f"{name}.{key}: other values")
    return wrong


def _dtype(optimizer: str) -> torch.dtype:
    return torch.bfloat16 if optimizer == "AdamWBF16" else torch.float32


def _cases(*layouts: Layout) -> list[tuple[str, str]]:
    with_cp = any(layout.cp > 1 for layout in layouts)
    if any(layout.spreads_experts for layout in layouts):
        kinds = ("split_glu",) if with_cp else ("split_glu", "fused_glu", "interleaved_glu", "gateless")
        # The config refuses adapters on expert-TP slices, and CP this family's linear attention.
        kinds += () if with_cp or any(layout.etp > 1 for layout in layouts) else ("expert_lora",)
        return [(kind, optimizer) for kind in kinds for optimizer in OPTIMIZERS]
    kinds = ("dense",)
    # The attention-only toy has no TP plan for the MoE family's experts.
    if all(layout.tp == 1 for layout in layouts):
        kinds += ("split_glu",) if with_cp else ("split_glu", "split_glu_whole")
    # PEFT wraps outside CP, which adds a level of its own to every name.
    kinds += ("lora",) if with_cp else ()
    return [(kind, optimizer) for kind in kinds for optimizer in OPTIMIZERS]


def _save_worker(rank: int, root: str, saved: Layout, cases: list[tuple[str, str]]) -> None:
    for kind, name in cases:
        model = _build(kind, saved, _dtype(name))
        optimizer = _optimizer(name, model)
        _fill(model, optimizer)
        directory = os.path.join(root, f"{kind}-{name}")
        os.makedirs(directory, exist_ok=True)
        config = _config(saved, **CONFIGS.get(kind, {}))
        OptimizerShardStore(shard_store_context(model, optimizer, config)).save(directory)
        scheduler = _schedule(optimizer)
        for _ in range(SAVED_STEPS):
            scheduler.step()
        save_lr_scheduler(scheduler, directory)


def _write_record(root: str, rank: int, record: dict | list) -> None:
    Path(root, f"record.{rank}").write_text(json.dumps(record))


def _read_records(root: str, world: int) -> list[dict | list]:
    return [json.loads(Path(root, f"record.{rank}").read_text()) for rank in range(world)]


def _load_worker(
    rank: int, root: str, live: Layout, cases: list[tuple[str, str]], saved_as: str | None = None
) -> None:
    """``saved_as``: the kind of the checkpoint, where it is not the live one."""
    record = {}
    for kind, name in cases:
        model = _build(kind, live, _dtype(name))
        # Two groups for the save's one: they belong to this run, the moments go by name, and both take the schedule.
        optimizer = _optimizer(name, model, groups=2)
        scheduler = _schedule(optimizer)
        directory = os.path.join(root, f"{saved_as or kind}-{name}")
        config = _config(live, **CONFIGS.get(kind, {}))
        OptimizerShardStore(shard_store_context(model, optimizer, config, lr_scheduler=scheduler)).load(directory)
        wrong = _wrong_state(model, optimizer) if optimizer.state else ["warm-restarted"]
        placements = torch.load(os.path.join(directory, OPTIMIZER_META_FILE), weights_only=False)["placements"]
        inner = unwrap_toolkit_wrappers(model)
        restored = set(read_remapped_state(directory, placements, inner, optimizer)["state"])
        expected = {param for param, _ in _trainable(inner) if not _never_stepped(param, optimizer)}
        if restored != expected:
            wrong.append(f"read state for other parameters: {sorted(restored ^ expected)}")
        wrong += _wrong_schedule(model, optimizer, scheduler)
        record[f"{kind}-{name}"] = wrong
    _write_record(root, rank, record)


@pytest.mark.parametrize("saved, live", CHANGES, ids=lambda layout: layout.name)
def test_a_changed_layout_restores_every_moment_bit_for_bit(saved, live, tmp_path):
    cases = _cases(saved, live)
    run_gloo_ranks(_save_worker, saved.world, str(tmp_path), saved, cases, pg_timeout=PG_TIMEOUT)
    run_gloo_ranks(_load_worker, live.world, str(tmp_path), live, cases, pg_timeout=PG_TIMEOUT)
    for rank, record in enumerate(_read_records(str(tmp_path), live.world)):
        assert record == {f"{kind}-{name}": [] for kind, name in cases}, f"rank {rank}"


def _edit_meta(directory: Path, edit) -> None:
    meta = torch.load(directory / OPTIMIZER_META_FILE, weights_only=False)
    edit(meta)
    torch.save(meta, directory / OPTIMIZER_META_FILE)


def _truncate(directory: Path) -> None:
    shard = directory / optimizer_shard_filename(3)
    shard.write_bytes(shard.read_bytes()[:1000])


def _double_a_moment(directory: Path) -> None:
    """The slice the table names, then rows it does not."""
    path = directory / optimizer_shard_filename(3)
    shard = torch.load(path, weights_only=False)
    state = next(state for name, state in shard["state"].items() if "q_proj.weight" in name)
    moment = to_local(state["exp_avg"])
    state["exp_avg"] = torch.cat([moment, moment])
    torch.save(shard, path)


def _lose_a_state(directory: Path) -> None:
    path = directory / optimizer_shard_filename(3)
    shard = torch.load(path, weights_only=False)
    del shard["state"][next(name for name in shard["state"] if "q_proj.weight" in name)]
    torch.save(shard, path)


def _lose_a_moment(directory: Path) -> None:
    """From one of the two shards a resuming rank reads, so the other still fills its half."""
    path = directory / optimizer_shard_filename(3)
    shard = torch.load(path, weights_only=False)
    del next(state for name, state in shard["state"].items() if "q_proj.weight" in name)["exp_avg"]
    torch.save(shard, path)


def _hide_a_slice(meta: dict) -> None:
    held = meta["placements"]["ranks"][1]
    held[next(index for index, name in enumerate(meta["placements"]["shapes"]) if "q_proj" in name)] = None


# What spoils a DP4 checkpoint a DP2 run resumes, then the words that name the cause. The state is there and fits, so
# losing it raises unless the run opted in.
FAILURES = {
    "missing": (lambda d: (d / optimizer_shard_filename(3)).unlink(), "copy every node's optimizer_shard_"),
    "truncated": (_truncate, "Unreadable optimizer shard"),
    "resized": (_double_a_moment, "not what it recorded"),
    "lost": (_lose_a_state, "though it recorded some"),
    "lost_moment": (_lose_a_moment, "the saved shards hold 'exp_avg' for"),
    "gap": (lambda d: _edit_meta(d, _hide_a_slice), "the saved shards cover"),
}
# A change no remap spans: the warm restart of a run without the remap, whose warning now says why.
GATES = {
    "older_meta": (lambda d: _edit_meta(d, lambda meta: meta.pop("placements")), "places no shards"),
    "grouped_gemm": (
        lambda d: _edit_meta(d, lambda m: m["fingerprint"].update(use_grouped_gemm=False)),
        "use_grouped_gemm changed",
    ),
    "optimizer": (
        lambda d: _edit_meta(d, lambda m: m["fingerprint"].update(optimizer_class="Muon")),
        "optimizer_class changed",
    ),
    "global_shape": (
        lambda d: _edit_meta(d, lambda m: m["placements"]["shapes"].update({"lm_head.weight": (96, 32)})),
        "another global shape",
    ),
    "new_parameter": (
        lambda d: _edit_meta(d, lambda m: m["placements"]["shapes"].update({"lm_head.weight": None})),
        "lm_head.weight",
    ),
    "frozen_parameter": (
        lambda d: _edit_meta(d, lambda m: m["placements"]["shapes"].update({"since_frozen.weight": (4, 4)})),
        "since_frozen.weight",
    ),
    "malformed_table": (lambda d: _edit_meta(d, lambda m: m.update(placements={})), "KeyError"),
    # Rank 1 has frozen a parameter, so the table fits rank 0 alone, whose own verdict must not stand.
    "one_rank_refuses": (lambda d: None, "trained by only one"),
}
# Nodes that kept another run's checkpoint under the same step: rank 1 reads this one, and either could be remapped.
PEER_SAVES = {
    "peer_fingerprint": lambda meta: meta["fingerprint"].update(world_size=8),
    "peer_table": lambda meta: meta["placements"]["ranks"].reverse(),
}
GATES |= dict.fromkeys(PEER_SAVES, (lambda d: None, "different saves"))


def _halo_messages() -> list[str]:
    """What Halo logs from here on, in a worker process of its own."""
    messages: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda entry: messages.append(entry.getMessage())
    logging.getLogger("halo").addHandler(handler)
    return messages


def _spoiled_worker(rank: int, root: str) -> None:
    record = {}
    model = _build("dense", DP2, torch.float32)
    messages = _halo_messages()
    for name in (*FAILURES, *GATES):
        for opted_in in (False, True):
            messages.clear()
            model.lm_head.weight.requires_grad_((name, rank) != ("one_rank_refuses", 1))
            optimizer = _optimizer("AdamW", model)
            context = shard_store_context(model, optimizer, _config(DP2), allow_optimizer_warm_restart=opted_in)
            directory = f"{name}-rank1" if name in PEER_SAVES and rank == 1 else name
            try:
                OptimizerShardStore(context).load(os.path.join(root, directory))
                raised = None
            except RuntimeError as error:
                raised = str(error)
            record[f"{name}-{opted_in}"] = [raised, len(optimizer.state), "\n".join(messages)]
    _write_record(root, rank, record)


@pytest.fixture(scope="module")
def spoiled(tmp_path_factory):
    root = tmp_path_factory.mktemp("spoiled")
    run_gloo_ranks(_save_worker, DP4.world, str(root), DP4, [("dense", "AdamW")], pg_timeout=PG_TIMEOUT)
    for name, (spoil, _) in {**FAILURES, **GATES}.items():
        shutil.copytree(root / "dense-AdamW", root / name)
        spoil(root / name)
    for name, edit in PEER_SAVES.items():
        shutil.copytree(root / "dense-AdamW", root / f"{name}-rank1")
        _edit_meta(root / f"{name}-rank1", edit)
    run_gloo_ranks(_spoiled_worker, DP2.world, str(root), pg_timeout=PG_TIMEOUT)
    return _read_records(str(root), DP2.world)


@pytest.mark.parametrize("name", FAILURES)
def test_a_remap_failing_partway_raises_on_every_rank_unless_opted_in(name, spoiled):
    for record in spoiled:
        raised, _, _ = record[f"{name}-False"]
        assert raised is not None and FAILURES[name][1] in raised and "allow_optimizer_warm_restart" in raised, raised
        raised, states, _ = record[f"{name}-True"]
        assert (raised, states) == (None, 0), "an opted-in warm restart keeps no part of the state"
    assert "Warm restart (allow_optimizer_warm_restart)" in spoiled[0][f"{name}-True"][2]


@pytest.mark.parametrize("name", GATES)
def test_a_change_no_remap_spans_keeps_the_warm_restart(name, spoiled):
    for record in spoiled:
        raised, states, _ = record[f"{name}-False"]
        assert (raised, states) == (None, 0)
    warned = spoiled[0][f"{name}-False"][2]
    assert "Warm restart" in warned and GATES[name][1] in warned, warned


def _delete_one_domain(root: Path) -> None:
    for rank in (0, 1):
        (root / "dense-AdamW" / optimizer_shard_filename(rank)).unlink()


def test_a_replica_on_this_nodes_disk_stands_in_for_one_that_is_not(tmp_path):
    """A non-shared filesystem under HSDP: the other domain's shards never reach this node, and hold the same slices."""
    cases = [("dense", "AdamW")]
    run_gloo_ranks(_save_worker, HSDP.world, str(tmp_path), HSDP, cases, pg_timeout=PG_TIMEOUT)
    _delete_one_domain(tmp_path)
    run_gloo_ranks(_load_worker, DP2.world, str(tmp_path), DP2, cases, pg_timeout=PG_TIMEOUT)
    assert _read_records(str(tmp_path), DP2.world) == [{"dense-AdamW": []}] * DP2.world


def _stateless_worker(rank: int, root: str) -> None:
    model = _build("dense", DP2, torch.float32)
    optimizer = _optimizer("SGD", model)
    OptimizerShardStore(shard_store_context(model, optimizer, _config(DP2))).load(os.path.join(root, "dense-SGD"))
    _write_record(root, rank, [len(group["params"]) for group in optimizer.param_groups] + [len(optimizer.state)])


def test_an_optimizer_without_state_resumes_on_another_layout(tmp_path):
    """SGD without momentum saves param groups alone, so no parameter leads the read to a shard."""
    cases = [("dense", "SGD")]
    run_gloo_ranks(_save_worker, DP4.world, str(tmp_path), DP4, cases, pg_timeout=PG_TIMEOUT)
    run_gloo_ranks(_stateless_worker, DP2.world, str(tmp_path), pg_timeout=PG_TIMEOUT)
    placements = torch.load(tmp_path / "dense-SGD" / OPTIMIZER_META_FILE, weights_only=False)["placements"]
    assert _read_records(str(tmp_path), DP2.world) == [[len(placements["shapes"]), 0]] * DP2.world


def test_experts_fsdp2_shards_resume_left_whole(tmp_path):
    """``fsdp_shard_ep1_experts`` off moves who holds the experts, as another EP scope does."""
    run_gloo_ranks(_save_worker, DP2.world, str(tmp_path), DP2, [("split_glu", "AdamW")], pg_timeout=PG_TIMEOUT)
    _edit_meta(tmp_path / "split_glu-AdamW", lambda meta: meta["fingerprint"].update(ep_scope="global"))
    cases = [("split_glu_whole", "AdamW")]
    run_gloo_ranks(_load_worker, DP2.world, str(tmp_path), DP2, cases, "split_glu", pg_timeout=PG_TIMEOUT)
    assert _read_records(str(tmp_path), DP2.world) == [{"split_glu_whole-AdamW": []}] * DP2.world


def test_a_replica_that_left_its_experts_to_another_is_no_holder(tmp_path):
    """Read as one, its shard would pass for experts no token has reached, and their moments for zeros."""
    cases = [("split_glu", "AdamW")]
    run_gloo_ranks(_save_worker, EP2_TWICE.world, str(tmp_path), EP2_TWICE, cases, pg_timeout=PG_TIMEOUT)
    placements = torch.load(tmp_path / "split_glu-AdamW" / OPTIMIZER_META_FILE, weights_only=False)["placements"]
    held = dict(zip(placements["shapes"], zip(*placements["ranks"], strict=True), strict=True))
    moe_layer = {name for name in held if ".mlp." in name}
    assert {name.rpartition(".mlp.")[2] for name in moe_layer} == {"gate.weight", "gate_proj", "up_proj", "down_proj"}
    for name, ranks in held.items():
        holders = [rank for rank, theirs in enumerate(ranks) if theirs is not None]
        assert holders == ([0, 1] if name in moe_layer else [0, 1, 2, 3]), name
    assert not moe_layer & {name for idle in placements["idle"] for name in idle}


def _uneven_worker(rank: int, root: str) -> None:
    model = _build("split_glu", EP2, torch.float32)
    optimizer = _optimizer("AdamW", model)
    _fill(model, optimizer)
    ((_, layer),) = named_ep_layers(model)
    optimizer.state[layer.up_proj]["step"] = torch.tensor(7.0 - 4 * rank)
    if rank == 1:
        del optimizer.state[layer.gate_proj]
    OptimizerShardStore(shard_store_context(model, optimizer, _config(EP2))).save(root)


def _uneven_read_worker(rank: int, root: str, live: Layout) -> None:
    model = _build("split_glu_whole", live, torch.float32)
    placements = torch.load(os.path.join(root, OPTIMIZER_META_FILE), weights_only=False)["placements"]
    state = read_remapped_state(root, placements, model, _optimizer("AdamW", model))["state"]
    ((path, layer),) = named_ep_layers(model)
    wrong = []
    reached = torch.arange(layer.expert_start, layer.expert_end) < layer.num_experts // 2
    if (gate := state.get(f"{path}.gate_proj")) is None:
        wrong += ["no state for experts that have some"] if reached.any() else []
    else:
        for key, expected in _moments(layer.gate_proj.detach()).items():
            if not torch.equal(gate[key], expected * reached[:, None, None]):
                wrong.append(f"gate_proj.{key}")
    if (step := int(state[f"{path}.up_proj"]["step"])) != (7 if reached.any() else 3):
        wrong.append(f"up_proj counts {step} steps")
    _write_record(root, rank, wrong)


@pytest.mark.parametrize("live", [DP2, EP4], ids=lambda layout: layout.name)
def test_experts_no_token_reached_have_zero_moments(live, tmp_path):
    """Stock AdamW skips a parameter without a gradient, so each rank's bank counts its own steps and one may hold no
    state. A bank that joins two takes the higher count, as it would have stepped whenever either did."""
    run_gloo_ranks(_uneven_worker, EP2.world, str(tmp_path), pg_timeout=PG_TIMEOUT)
    run_gloo_ranks(_uneven_read_worker, live.world, str(tmp_path), live, pg_timeout=PG_TIMEOUT)
    assert _read_records(str(tmp_path), live.world) == [[]] * live.world


def _muon_worker(rank: int, root: str) -> None:
    """State as Muon makes it: a step for every parameter, momentum for the ones with a gradient."""
    model = _build("split_glu", EP2, torch.float32)
    optimizer = _optimizer("AdamW", model)  # Carries the state alone, as Muon's own step needs a GPU.
    ((_, layer),) = named_ep_layers(model)
    names, params = zip(*_trainable(model), strict=True)
    for param in params:
        param.grad = torch.ones_like(param)
    if rank == 1:
        layer.gate_proj.grad = None
    _advance_steps_and_collect_grads(optimizer.state, params, names)
    for param in params:
        if "momentum" in optimizer.state[param]:
            optimizer.state[param]["momentum"] = param.detach() * 2
    OptimizerShardStore(shard_store_context(model, optimizer, _config(EP2))).save(root)


def _muon_read_worker(rank: int, root: str, live: Layout) -> None:
    model = _build("split_glu_whole", live, torch.float32)
    placements = torch.load(os.path.join(root, OPTIMIZER_META_FILE), weights_only=False)["placements"]
    state = read_remapped_state(root, placements, model, _optimizer("AdamW", model))["state"]
    ((path, layer),) = named_ep_layers(model)
    wrong = []
    reached = torch.arange(layer.expert_start, layer.expert_end) < layer.num_experts // 2
    gate = state[f"{path}.gate_proj"]
    if int(gate["step"]) != 1:
        wrong.append(f"gate_proj counts {gate['step']} steps")
    if ("momentum" in gate) != bool(reached.any()):
        wrong.append(f"gate_proj holds {sorted(gate)}")
    elif reached.any() and not torch.equal(gate["momentum"], layer.gate_proj.detach() * 2 * reached[:, None, None]):
        wrong.append("gate_proj.momentum")
    if not torch.equal(state[f"{path}.up_proj"]["momentum"], layer.up_proj.detach() * 2):
        wrong.append("up_proj.momentum")
    _write_record(root, rank, wrong)


@pytest.mark.parametrize("live", [DP2, EP4], ids=lambda layout: layout.name)
def test_experts_muon_counted_without_momentum_have_zero_momentum(live, tmp_path):
    """Muon counts a step for a parameter without a gradient and gives it no momentum, which is no lost moment."""
    run_gloo_ranks(_muon_worker, EP2.world, str(tmp_path), pg_timeout=PG_TIMEOUT)
    placements = torch.load(tmp_path / OPTIMIZER_META_FILE, weights_only=False)["placements"]
    assert [[name.rpartition(".")[2] for name in idle] for idle in placements["idle"]] == [[], ["gate_proj"]]
    run_gloo_ranks(_muon_read_worker, live.world, str(tmp_path), live, pg_timeout=PG_TIMEOUT)
    assert _read_records(str(tmp_path), live.world) == [[]] * live.world


def _refused_worker(rank: int, root: str) -> None:
    model = _build("interleaved_loop", EP2_ETP2, torch.float32)
    optimizer = _optimizer("AdamW", model)
    messages = _halo_messages()
    directory = os.path.join(root, "interleaved_loop-AdamW")
    OptimizerShardStore(shard_store_context(model, optimizer, _config(EP2_ETP2))).load(directory)
    _write_record(root, rank, [len(optimizer.state), "\n".join(messages)])


def test_a_bank_another_layout_interleaves_keeps_the_warm_restart(tmp_path):
    """GPT-OSS without the grouped GEMM stores ``[g0, u0, g1, u1, ...]``, which expert TP splits."""
    cases = [("interleaved_loop", "AdamW")]
    run_gloo_ranks(_save_worker, EP4.world, str(tmp_path), EP4, cases, pg_timeout=PG_TIMEOUT)
    run_gloo_ranks(_refused_worker, EP2_ETP2.world, str(tmp_path), pg_timeout=PG_TIMEOUT)
    records = _read_records(str(tmp_path), EP2_ETP2.world)
    assert [states for states, _ in records] == [0] * EP2_ETP2.world
    assert "trained by only one" in records[0][1] and "gate_up_proj" in records[0][1], records[0][1]


def _throttled_worker(rank: int, root: str) -> None:
    model = _build("dense", DP2, torch.float32)
    config = _config(DP2, max_concurrent_loading=1)
    lock = os.path.join(root, "reading")

    def alone(*args):
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
        time.sleep(0.5)
        os.unlink(lock)
        return read_remapped_state(*args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(optimizer_store, "read_remapped_state", alone)
        optimizer = _optimizer("AdamW", model)
        OptimizerShardStore(shard_store_context(model, optimizer, config)).load(os.path.join(root, "dense-AdamW"))
    _write_record(root, rank, _wrong_state(model, optimizer))


def test_a_node_reads_as_many_remaps_at_once_as_it_loads(tmp_path):
    """``max_concurrent_loading: 1``: a second rank reading meanwhile finds the first one's lock and fails the resume."""
    run_gloo_ranks(_save_worker, DP4.world, str(tmp_path), DP4, [("dense", "AdamW")], pg_timeout=PG_TIMEOUT)
    run_gloo_ranks(_throttled_worker, DP2.world, str(tmp_path), pg_timeout=PG_TIMEOUT)
    assert _read_records(str(tmp_path), DP2.world) == [[]] * DP2.world


UNPLACED = {"pp": {"pp_size": 2}, "packed": {}}


def _table_worker(rank: int, root: str) -> None:
    model = nn.Linear(4, 3, bias=False)
    model.layer_range = (0, 1)  # What a PP save reads off its stage.
    optimizer = _optimizer("AdamW", model)
    _fill(model, optimizer)
    messages = _halo_messages()
    warned = {}
    for name, sizes in {"placed": {}, **UNPLACED}.items():
        messages.clear()
        if name == "packed":
            # As FlashAdamW packs its moments: no slice of the parameter describes them.
            state = optimizer.state[model.weight]
            state["exp_avg"] = state["exp_avg"].flatten()
        directory = os.path.join(root, name)
        os.makedirs(directory)
        config = make_parallelism_config(world_size=4, gpus_per_node=2, **sizes)
        OptimizerShardStore(shard_store_context(model, optimizer, config)).save(directory)
        warned[name] = [message for message in messages if "resumes only under the saving layout" in message]
    _write_record(root, rank, warned)


def test_shards_no_table_can_place_are_saved_without_one(tmp_path):
    """A PP stage's local names mean nothing under the global names a table records. Packed state warns, since a run
    without PP would expect the remap."""
    run_gloo_ranks(_table_worker, 1, str(tmp_path), pg_timeout=PG_TIMEOUT)
    metas = {name: torch.load(tmp_path / name / OPTIMIZER_META_FILE) for name in ("placed", *UNPLACED)}
    assert [name for name, meta in metas.items() if "placements" in meta] == ["placed"]
    assert (tmp_path / "packed" / optimizer_shard_filename(0)).exists()
    (warned,) = _read_records(str(tmp_path), 1)
    assert [name for name, messages in warned.items() if messages] == ["packed"]
    assert "'exp_avg' of 'weight' is not shaped like its parameter" in warned["packed"][0]


def _one_unplaced_worker(rank: int, root: str) -> None:
    model = nn.Linear(4, 3, bias=False)
    optimizer = _optimizer("AdamW", model)
    _fill(model, optimizer)
    if rank == 1:
        state = optimizer.state[model.weight]
        state["exp_avg"] = state["exp_avg"].flatten()
    messages = _halo_messages()
    OptimizerShardStore(shard_store_context(model, optimizer, _config(DP2))).save(root)
    _write_record(root, rank, messages)


def test_a_shard_one_rank_cannot_place_is_reported_by_rank_0(tmp_path):
    """The table goes for every rank, and the peer's own refusal is in no log."""
    run_gloo_ranks(_one_unplaced_worker, DP2.world, str(tmp_path), pg_timeout=PG_TIMEOUT)
    assert "placements" not in torch.load(tmp_path / OPTIMIZER_META_FILE)
    warned = [
        [message for message in messages if "resumes only under the saving layout" in message]
        for messages in _read_records(str(tmp_path), DP2.world)
    ]
    assert [len(messages) for messages in warned] == [1, 0] and "another rank could not place" in warned[0][0]


@pytest.mark.parametrize(
    "placement",
    [Shard(0), Shard(1), _StridedShard(0, split_factor=2), _StridedShard(1, split_factor=4)],
    ids=["colwise", "rowwise", "packed_colwise", "packed_rowwise"],
)
def test_a_slice_indexes_the_rows_torch_placed(placement):
    """A packed style takes a block out of every fused projection, so its slice has gaps."""
    full = torch.arange(16 * 32).reshape(16, 32)
    for rank in range(4):
        with fake_process_group_mesh(rank, 4) as mesh:
            placed = distribute_tensor(full, mesh, [placement], src_data_rank=None)
            rows, columns = _dtensor_slice(placed, [((0, 16),), ((0, 32),)])
            index = [torch.cat([torch.arange(*run) for run in runs]) for runs in (rows, columns)]
            assert torch.equal(full[index[0]][:, index[1]], placed.to_local()), rank


def test_state_not_shaped_like_its_parameter_is_not_placed():
    """FlashAdamW packs its moments, and no slice of the parameter describes them."""
    model = nn.Linear(4, 3, bias=False)
    osd = {"state": {"weight": {"exp_avg": torch.zeros(12)}}, "param_groups": [{"params": ["weight"]}]}
    with pytest.raises(ValueError, match="not shaped like its parameter"):
        shard_placement(model, osd)
    osd["state"]["weight"]["exp_avg"] = torch.zeros(3, 4)
    assert shard_placement(model, osd)["held"] == {"weight": trainable_slices(model)["weight"].held}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
