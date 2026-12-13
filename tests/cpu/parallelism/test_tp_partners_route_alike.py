#!/usr/bin/env python
"""Attention-TP partners route alike when their own copies of a MoE block's input differ: two gloo ranks load a tiny
MoE through the TP loaders (HF blocks and EP layers under pure TP, EP layers under EP+TP), and the second partner adds
noise to every decoder layer's input. Every MoE block must route on the first partner's copy in the training forward,
its reentrant recompute and a no-grad pass, with one broadcast per block and pass and none in the backward, issued in
the same order on both partners. On four ranks as two DP replicas of a TP pair, each on its own batch, every broadcast
runs on the rank's TP group: partners route on their group's first copy, and each replica on its own batch. A MoE
config whose layers all build dense MLPs loads and trains with no agreement, and MoE blocks the EP roster does not
claim are refused."""

import contextlib
import datetime
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoConfig

import halo.model_loading.parallel.tp as tp_loading
import halo.model_loading.parallel.whole_model as whole_model
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import ep_claimed_blocks, install_moe_input_agreement, is_moe_block
from halo.distributed.mesh import build_dp_tp_mesh, dp_group, tp_group
from halo.model_loading.parallel.model_source import ModelSource
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.moe.config_fields import has_routed_experts
from tests.common.collective_log import CollectiveLog
from tests.common.distributed import group_max_abs_diff
from tests.common.ep_stubs import gloo_ep_dispatch
from tests.common.gloo import run_gloo_ranks
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import (
    TINY_MOE_FAMILIES,
    TINY_UNWRAPPED_COMPOSITE_FAMILIES,
    TINY_UNWRAPPED_MOE_FAMILY,
    build_tiny_family_checkpoint,
    tiny_family_model,
)

SEED = 7
TOKENS = 16
TP_SIZE = 2
# Replicas of the TP pair in the group case: a (dp, tp) mesh whose TP groups are its rows, [0, 1] and [2, 3].
DP_SIZE = 2
FAMILY = "qwen3_moe"
# The share of a decoder input's standard deviation the second partner adds to it: enough to move some router picks.
PARTNER_NOISE = 0.05
# (loader, the MoE blocks it leaves): pure TP keeps HF's blocks without grouped GEMM and wraps EP layers with it, and
# EP+TP dispatches each partner's own copy of the tokens through EP layers.
MODES = ("tp_hf_blocks", "tp_ep_layers", "ep_tp")
CHECKS = (
    "partner_streams_differ",
    "partners_pick_alike_in_every_pass",
    "every_pass_agrees_each_block_input_once",
    "no_backward_issues_a_broadcast",
    "partners_issue_the_same_collectives",
    "the_load_agrees_each_block_once_and_a_second_install_adds_none",
)
# The TP-capable families whose config keeps its expert count while every layer builds a dense MLP.
ALL_DENSE_LAYOUTS = {
    "qwen3_moe": {"num_hidden_layers": 2, "decoder_sparse_step": 4},
    "glm4_moe_lite": {"mlp_layer_types": ["dense", "dense"]},
    "lfm2_moe": {"num_dense_layers": 4},
    "mistral4": {"first_k_dense_replace": 4},
    "cohere2_moe": {"mlp_layer_types": ["dense", "dense"], "prefix_dense_intermediate_size": 128},
}
DENSE_LAYOUT_CHECKS = (
    "the_config_declares_routed_experts",
    "the_model_holds_no_moe_block",
    "no_module_holds_an_agreement_hook",
    "no_pass_issues_a_broadcast",
    "the_loss_is_finite",
)
REPLICA_CHECKS = (
    "partners_feed_their_blocks_apart",
    "replicas_feed_their_blocks_apart",
    "partners_route_alike",
    "the_tp_lead_routes_on_its_own_copy",
    "every_broadcast_runs_on_the_ranks_tp_group",
)


def _ep_config(mode: str, world_size: int) -> EPConfig:
    if mode != "ep_tp":
        return single_process_ep_config(experts_fsdp_managed=False)
    return EPConfig(
        ep_size=TP_SIZE,
        stage_world_size=world_size,
        nvlink_domain_size=world_size,
        experts_fsdp_managed=False,
        use_grouped_gemm=False,
    )


def _load(checkpoint: str, mode: str, dp_size: int = 1, family: str = FAMILY):
    """COLLECTIVE: the tiny model as ``mode``'s TP loader builds it, at ``dp_size`` replicas of the TP group."""
    kwargs = {"config": AutoConfig.from_pretrained(checkpoint), "dtype": torch.float32, "trust_remote_code": False}
    source, load_class = ModelSource(checkpoint, None, checkpoint), TINY_MOE_FAMILIES[family].load_class
    ep_config = _ep_config(mode, TP_SIZE * dp_size)
    pc = SimpleNamespace(
        ep_size=ep_config.ep_size,
        tp_size=TP_SIZE,
        data_parallel_size=dp_size,
        ep_lazy_loading=False,
        max_concurrent_loading=1,
        fp32_non_ep_params=False,
        ep_config=lambda: ep_config,
    )
    if mode == "ep_tp":
        return tp_loading.load_ep_tp_model(source, pc, load_class, kwargs, preserve_checkpoint_precision=False)
    return tp_loading.load_tp_moe_model(
        source, pc, load_class, kwargs, preserve_checkpoint_precision=False, wraps_experts=mode == "tp_ep_layers"
    )


@contextlib.contextmanager
def _on_cpu():
    """The TP loaders and forwards on gloo ranks: no CUDA device, the mesh on CPU, DeepEP's transport on gloo."""
    with pytest.MonkeyPatch.context() as mp, gloo_ep_dispatch():
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(whole_model, "move_model_to_local_device", lambda model: model)
        mp.setattr(tp_loading, "build_dp_tp_mesh", lambda tp_size, dp_size: build_dp_tp_mesh(tp_size, dp_size, "cpu"))
        yield


def _partner_noise(index: int, adds: bool):
    """A decoder pre-hook adding, on a partner other than its TP group's first, the same seeded noise to the layer's
    input at every call."""
    noise: dict[int, torch.Tensor] = {}

    def add_noise(module, args, kwargs):
        if not adds:
            return None
        hidden = args[0] if args else kwargs["hidden_states"]
        if index not in noise:
            draw = torch.randn(hidden.shape, generator=torch.Generator().manual_seed(SEED + index))
            noise[index] = PARTNER_NOISE * hidden.detach().std() * draw.to(hidden)
        if args:
            return (hidden + noise[index], *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": hidden + noise[index]}

    return add_noise


def _agreement_hooks(blocks: list[torch.nn.Module]) -> int:
    """The input-agreement pre-hooks ``blocks`` hold."""
    return sum(hasattr(hook, "agreed_group") for block in blocks for hook in block._forward_pre_hooks.values())


def _worker(rank: int, output_dir: str, checkpoint: str, mode: str) -> None:
    with _on_cpu():
        model = _load(checkpoint, mode).train()
        layers = [layer for _, layer in named_ep_layers(model)]
        blocks = layers or [block for _, block in ep_claimed_blocks(model)]
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
        for index, decoder in enumerate(model.model.layers):
            decoder.register_forward_pre_hook(_partner_noise(index, rank != 0), with_kwargs=True)
        picks: dict[int, list[torch.Tensor]] = {index: [] for index in range(len(blocks))}
        if layers:
            for layer in layers:
                layer._capture_routing, layer._captured_routing_chunks = True, []
        else:
            for index, block in enumerate(blocks):
                block.gate.register_forward_hook(
                    lambda m, args, out, index=index: picks[index].append(out[-1].detach().sort(dim=-1).values)
                )
        ids = torch.randint(0, model.config.vocab_size, (1, TOKENS), generator=torch.Generator().manual_seed(SEED))
        with CollectiveLog() as log:
            log.stage = "train"
            logits = model(input_ids=ids).logits.float()
            F.cross_entropy(logits[0, :-1], ids[0, 1:]).backward()
            log.stage = "eval"
            with torch.no_grad():
                model.eval()(input_ids=ids)
        # After the passes, so they ran on the model as its loader left it.
        hooks = _agreement_hooks(blocks)
        install_moe_input_agreement(model, tp_group(model._device_mesh))
        rehooked = _agreement_hooks(blocks)
    if layers:
        picks = {
            index: [chunk.long().sort(dim=-1).values for chunk in layer._captured_routing_chunks]
            for index, layer in enumerate(layers)
        }
    broadcasts = Counter(event[4] for event in log.events if event[0] == "broadcast")
    events = [list(map(str, event)) for event in log.events]
    gathered = [None] * TP_SIZE
    dist.all_gather_object(gathered, events)
    result = {
        "partner_streams_differ": group_max_abs_diff(logits.detach()) > 0.0,
        "partners_pick_alike_in_every_pass": all(
            len(chunks) == 3 and all(group_max_abs_diff(chunk) == 0.0 for chunk in chunks) for chunks in picks.values()
        ),
        "every_pass_agrees_each_block_input_once": dict(broadcasts)
        == dict.fromkeys(("train", "recompute", "eval"), len(blocks)),
        "no_backward_issues_a_broadcast": not any(
            event[0] == "broadcast" and event[4] == "backward" for event in log.events
        ),
        "partners_issue_the_same_collectives": all(other == events for other in gathered),
        "the_load_agrees_each_block_once_and_a_second_install_adds_none": hooks == rehooked == len(blocks),
    }
    Path(output_dir, f"rank{rank}.json").write_text(json.dumps(result))


def _dense_layout_worker(rank: int, output_dir: str, checkpoint: str, mode: str, family: str) -> None:
    with _on_cpu():
        model = _load(checkpoint, mode, family=family).train()
        ids = torch.randint(0, model.config.vocab_size, (1, TOKENS), generator=torch.Generator().manual_seed(SEED))
        with CollectiveLog() as log:
            logits = model(input_ids=ids).logits.float()
            loss = F.cross_entropy(logits[0, :-1], ids[0, 1:])
            loss.backward()
    result = {
        "the_config_declares_routed_experts": has_routed_experts(model.config),
        "the_model_holds_no_moe_block": not any(is_moe_block(module) for module in model.modules()),
        "no_module_holds_an_agreement_hook": _agreement_hooks(list(model.modules())) == 0,
        "no_pass_issues_a_broadcast": not any(event[0] == "broadcast" for event in log.events),
        "the_loss_is_finite": bool(torch.isfinite(loss)),
    }
    Path(output_dir, f"rank{rank}.json").write_text(json.dumps(result))


def _keep_hidden_states(kept: list[torch.Tensor]):
    """A block pre-hook keeping a copy of the hidden states the block is called with."""

    def keep(module, args, kwargs):
        kept.append((args[0] if args else kwargs["hidden_states"]).detach().clone())

    return keep


def _replica_worker(rank: int, output_dir: str, checkpoint: str, mode: str) -> None:
    with _on_cpu():
        model = _load(checkpoint, mode, DP_SIZE).eval()
        blocks = [layer for _, layer in named_ep_layers(model)] or [block for _, block in ep_claimed_blocks(model)]
        partners, replicas = tp_group(model._device_mesh), dp_group(model._device_mesh)
        tp_ranks = tuple(dist.get_process_group_ranks(partners))
        is_lead = rank == tp_ranks[0]
        for index, decoder in enumerate(model.model.layers):
            decoder.register_forward_pre_hook(_partner_noise(index, not is_lead), with_kwargs=True)
        own: list[torch.Tensor] = []
        agreed: list[torch.Tensor] = []
        for block in blocks:
            # Around the loader's agreement hook: the rank's own copy before it, the copy the block routes on after.
            block.register_forward_pre_hook(_keep_hidden_states(own), with_kwargs=True, prepend=True)
            block.register_forward_pre_hook(_keep_hidden_states(agreed), with_kwargs=True)
        # Each replica's own batch, which its TP partners share.
        seed = SEED + tp_ranks[0]
        ids = torch.randint(0, model.config.vocab_size, (1, TOKENS), generator=torch.Generator().manual_seed(seed))
        with CollectiveLog() as log, torch.no_grad():
            model(input_ids=ids)
    result = {
        "partners_feed_their_blocks_apart": all(group_max_abs_diff(hidden, partners) > 0.0 for hidden in own),
        "replicas_feed_their_blocks_apart": all(group_max_abs_diff(hidden, replicas) > 0.0 for hidden in own),
        "partners_route_alike": all(group_max_abs_diff(hidden, partners) == 0.0 for hidden in agreed),
        "the_tp_lead_routes_on_its_own_copy": len(agreed) == len(own) == len(blocks)
        and (not is_lead or all(torch.equal(a, o) for a, o in zip(agreed, own, strict=True))),
        "every_broadcast_runs_on_the_ranks_tp_group": [event[1] for event in log.events if event[0] == "broadcast"]
        == [tp_ranks] * len(blocks),
    }
    Path(output_dir, f"rank{rank}.json").write_text(json.dumps(result))


def _results(
    tmp_path: Path, worker, world_size: int, *args, family: str = FAMILY, overrides: dict | None = None
) -> list[dict]:
    """``worker``'s verdicts on ``world_size`` gloo ranks loading ``family``'s tiny checkpoint, its config moved by
    ``overrides``; ``args`` follow the checkpoint into the worker."""
    checkpoint = str(tmp_path / "checkpoint")
    build_tiny_family_checkpoint(TINY_MOE_FAMILIES[family], checkpoint, overrides=overrides)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    run_gloo_ranks(worker, world_size, str(output_dir), checkpoint, *args, pg_timeout=datetime.timedelta(seconds=120))
    return [json.loads(Path(output_dir, f"rank{rank}.json").read_text()) for rank in range(world_size)]


@pytest.mark.parametrize("mode", MODES)
def test_tp_partners_route_one_input_whatever_their_own_copies_round_to(tmp_path, mode):
    for rank, result in enumerate(_results(tmp_path, _worker, TP_SIZE, mode)):
        assert result == dict.fromkeys(CHECKS, True), f"{mode} rank {rank}: {result}"


@pytest.mark.parametrize("mode", MODES)
def test_dp_replicas_of_a_tp_pair_each_agree_within_their_pair_alone(tmp_path, mode):
    """Agreeing over the world instead would route a replica on another replica's batch."""
    results = _results(tmp_path, _replica_worker, TP_SIZE * DP_SIZE, mode)
    assert results == [dict.fromkeys(REPLICA_CHECKS, True)] * len(results), f"{mode}, by rank: {results}"


@pytest.mark.parametrize("mode", ("tp_hf_blocks", "tp_ep_layers"))
@pytest.mark.parametrize("family", sorted(ALL_DENSE_LAYOUTS))
def test_a_moe_config_building_only_dense_mlps_trains_under_tp_with_no_agreement(tmp_path, family, mode):
    """Its routed-expert count still sends it to the MoE TP loader, and nothing in it routes."""
    results = _results(
        tmp_path, _dense_layout_worker, TP_SIZE, mode, family, family=family, overrides=ALL_DENSE_LAYOUTS[family]
    )
    assert results == [dict.fromkeys(DENSE_LAYOUT_CHECKS, True)] * TP_SIZE, f"{family} {mode}, by rank: {results}"


@pytest.mark.parametrize(
    ("family", "first_block"),
    [
        (TINY_UNWRAPPED_MOE_FAMILY, "model.layers.0.mlp (MixtralSparseMoeBlock)"),
        (
            TINY_UNWRAPPED_COMPOSITE_FAMILIES["minimax_m3_vl"],
            "model.language_model.layers.1.mlp (MiniMaxM3VLSparseMoeBlock)",
        ),
    ],
    ids=("mixtral", "minimax_m3_vl"),
)
def test_moe_blocks_the_roster_does_not_claim_are_refused(family, first_block):
    model = tiny_family_model(family)
    with pytest.raises(
        ValueError, match=rf"holds MoE blocks the EP roster does not claim \(first: {re.escape(first_block)};"
    ):
        install_moe_input_agreement(model, None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
