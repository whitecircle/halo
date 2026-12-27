#!/usr/bin/env python
"""A resume under another world size, HSDP, TP or CP layout rebuilds every rank's optimizer state from the old shards, on
gloo ranks. The oracle is the layout's own sharding: each weight encodes its global indices and each saved moment is a
function of its weight, so a restored one must equal that function of whatever slice of the weight the live rank holds."""

from __future__ import annotations

import dataclasses
import datetime
import json
import logging
import os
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
from halo.optimizers.adamw_bf16 import AdamWBF16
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

    @property
    def world(self) -> int:
        return self.dp * self.tp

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
# What sets "ep1_whole" apart from "ep1": FSDP2 leaves its experts whole on every rank, and one replica alone writes
# them. The config refuses it under TP and CP.
CONFIGS = {"ep1_whole": {"fsdp_shard_ep1_experts": False}}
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
        **overrides,
    )


def _name_code(name: str) -> int:
    """A number of the parameter's own, the same whether CP wraps it or not."""
    return zlib.crc32(plain_adapter_key(name).encode()) % 997


def _encode_indices(model: nn.Module) -> None:
    """Every weight from its global index, in values bf16 holds exactly: a moment read from another index differs."""
    for name, param in model.named_parameters():
        code = (torch.arange(param.numel()) * 7 + _name_code(name)) % 251
        param.data.copy_(code.view_as(param))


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
    if kind.startswith("ep1"):
        model = tiny_family_model(TINY_MOE_FAMILIES["qwen3_moe"], overrides=overrides)
        config = EPConfig(
            ep_size=1,
            stage_world_size=layout.world,
            nvlink_domain_size=layout.world,
            use_grouped_gemm=False,
            experts_fsdp_managed=kind == "ep1",
        )
        apply_ep_layers(model, config)
        if kind == "ep1_whole":
            ignored = [param for _, layer in named_ep_layers(model) for param in layer.parameters()]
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
    model.to(dtype)
    _encode_indices(model)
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
        step = _name_code(name)
        step = step if isinstance(optimizer, AdamWBF16) else torch.tensor(float(step))
        optimizer.state[param] = {"step": step, **_moments(param.detach().clone())}


def _wrong_state(model: nn.Module, optimizer: torch.optim.Optimizer) -> list[str]:
    wrong = []
    for name, param in _trainable(model):
        if _never_stepped(name, optimizer):
            continue
        state = optimizer.state[param]
        if int(state["step"]) != _name_code(name):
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
    kinds = ("dense",)
    # The attention-only toy has no TP plan for the MoE family's experts.
    if all(layout.tp == 1 for layout in layouts):
        kinds += ("ep1",) if with_cp else ("ep1", "ep1_whole")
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


def _load_worker(rank: int, root: str, live: Layout, cases: list[tuple[str, str]]) -> None:
    record = {}
    for kind, name in cases:
        model = _build(kind, live, _dtype(name))
        # Two groups for the save's one: they belong to this run, the moments go by name, and both take the schedule.
        optimizer = _optimizer(name, model, groups=2)
        scheduler = _schedule(optimizer)
        directory = os.path.join(root, f"{kind}-{name}")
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


def _hide_a_slice(meta: dict) -> None:
    held = meta["placements"]["ranks"][1]
    held[next(index for index, name in enumerate(meta["placements"]["shapes"]) if "q_proj" in name)] = None


# What spoils a DP4 checkpoint a DP2 run resumes, then the words that name the cause. The state is there and fits, so
# losing it raises unless the run opted in.
FAILURES = {
    "missing": (lambda d: (d / optimizer_shard_filename(3)).unlink(), "copy every node's optimizer_shard_"),
    "truncated": (_truncate, "Unreadable optimizer shard"),
    "resized": (_double_a_moment, "not what it recorded"),
    "gap": (lambda d: _edit_meta(d, _hide_a_slice), "the saved shards cover"),
}
# A change no remap spans: the warm restart of a run without the remap, whose warning now says why.
GATES = {
    "older_meta": (lambda d: _edit_meta(d, lambda meta: meta.pop("placements")), "places no shards"),
    "expert_parallel": (lambda d: _edit_meta(d, lambda m: m["fingerprint"].update(ep_size=4)), "ep_size changed"),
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
    "into_expert_parallel": (lambda d: None, "this run uses EP, ETP or PP"),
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
            config = _config(DP2, **({"ep_size": 2} if name == "into_expert_parallel" else {}))
            context = shard_store_context(model, optimizer, config, allow_optimizer_warm_restart=opted_in)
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


UNPLACED = {"ep": {"ep_size": 2}, "etp": {"expert_tp_size": 2}, "pp": {"pp_size": 2}, "packed": {}}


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
    """EP, ETP and PP experts and stage-local names mean nothing under the global names a table records. Packed state
    warns, since a run without those modes would expect the remap."""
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
    assert shard_placement(model, osd)["held"] == [trainable_slices(model)["weight"][1]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
