#!/usr/bin/env python
"""Expert-TP partners route alike when their own copies of an EP layer's inputs differ: gloo ranks under pure expert TP,
expert TP x DP and EP x expert TP (DeepEP's transport on gloo) feed a layer inputs that differ on every partner but the
group's first, by a nudge that flips one token's pick there alone. Every partner must route on its group's first rank's
copy, return the same bits and match the unsharded block on that copy in output, input gradient and router gradient,
and issue the same collectives in the same order through a reentrant checkpoint's forward, recompute and backward and a
no-grad pass. Gemma 4's router sits beside its EP layer: live, and as PEFT's modules_to_save copy. At pure EP nothing
is agreed, Gemma 4's router included, and a declared router its parent lacks fails the wrap."""

import copy
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import GptOssConfig, Qwen3MoeConfig, Qwen4MoeTextConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextSparseMoeBlock

from halo.distributed.expert_parallel.families.roster import MOE_LAYER_MAP
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.gradient_checkpointing import active_recompute_scope, enable_scoped_gradient_checkpointing
from tests.common.distributed import group_max_abs_diff
from tests.common.ep_stubs import gloo_ep_dispatch
from tests.common.gloo import run_gloo_ranks
from tests.common.models import TINY_GPTOSS_CONFIG, TINY_QWEN3_MOE_CONFIG
from tests.common.routing_ties import init_at_release_router_scale, nudge_nearest_tie
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_QWEN4_MOE_TEXT_CONFIG, tiny_family_model

SEED = 7
TOKENS = 16
# Of each tensor's largest magnitude: fp32 reassociation of partial down-projections and the router's softmax (measured
# up to 7e-7). A token given shares of two experts misses by about 0.3 of its output.
TOLERANCE = 1e-5
# World size and ParallelismConfig fields. Groups: etp [0,1]; etp_dp [0,1] [2,3]; ep_etp [0,2] [1,3] beside the
# dispatch groups [0,1] [2,3].
LAYOUTS = {
    "etp": (2, {"expert_tp_size": 2}),
    "etp_dp": (4, {"expert_tp_size": 2}),
    "ep_etp": (4, {"ep_size": 2, "expert_tp_size": 2}),
}
BLOCKS = {
    "qwen3_moe": (lambda: Qwen3MoeSparseMoeBlock(Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG)), "gate"),
    "qwen4_moe": (lambda: Qwen4MoeTextSparseMoeBlock(Qwen4MoeTextConfig(**TINY_QWEN4_MOE_TEXT_CONFIG)), "gate"),
    "gpt_oss": (lambda: GptOssMLP(GptOssConfig(**TINY_GPTOSS_CONFIG)), "router"),
}
CALLS = ("autograd", "no_grad", "keyword")
CALL_CHECKS = (
    "partners_pick_alike",
    "partners_return_the_same_bits",
    "output_matches_the_block_on_the_lead_input",
    "caller_input_untouched",
)
GRAD_CHECKS = (
    "input_grad_matches_the_block_on_the_lead_input",
    "partners_hold_one_router_grad",
    "world_mean_router_grad_matches_the_blocks_on_the_lead_inputs",
)
GEMMA4_CHECKS = (
    "partner_routers_pick_alike",
    "partner_routers_weigh_alike",
    "each_layer_agrees_its_router_input_and_its_experts_hidden_states_once",
)
PEFT_CHECKS = (
    "partner_routers_pick_alike",
    "router_is_a_modules_to_save_copy",
    "router_copy_trains",
    "partner_router_copy_grads_alike",
)
# Tensors each decoder layer agrees, per family: Gemma 4's router input, then its experts' hidden states, whose picks
# and weights come from that router.
AGREED_PER_LAYER = {"qwen4_moe_text": 1, "gemma4_text": 2}
# (family, layout, reentrant): the reentrant checkpoint every EP mode runs, and the non-reentrant one of a pipeline stage,
# which composes with pure expert TP only.
ORDER_CASES = (
    ("qwen4_moe_text", "etp", True),
    ("qwen4_moe_text", "etp_dp", True),
    ("qwen4_moe_text", "ep_etp", True),
    ("qwen4_moe_text", "etp", False),
    ("gemma4_text", "etp", True),
    ("gemma4_text", "ep_etp", True),
)
ORDER_CHECKS = (
    "partners_issue_the_same_collectives",
    "every_rank_issues_the_same_collectives_by_group_kind",
    "every_pass_agrees_each_layer_input",
    "no_backward_issues_an_agreement",
    "partner_streams_differ",
    "partners_pick_alike_in_every_pass",
    "the_recompute_picks_as_the_forward_did",
)
# The share of a decoder input's standard deviation each partner but the group's first adds to it.
PARTNER_NOISE = 0.05
_COLLECTIVES = ("broadcast", "all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor", "barrier")


def _ep_config(layout: str):
    return ParallelismConfig(**LAYOUTS[layout][1], use_grouped_gemm=False).ep_config()


def _lead(group) -> int:
    return dist.get_process_group_ranks(group)[0]


def _gathered(tensor: torch.Tensor, group=None) -> list[torch.Tensor]:
    """COLLECTIVE over ``group``."""
    copies = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
    dist.all_gather(copies, tensor.contiguous(), group=group)
    return copies


def _leads(lead: int) -> list[int]:
    """COLLECTIVE: every expert-TP group's first rank, from each rank's own ``lead``."""
    return sorted({int(other) for other in _gathered(torch.tensor([lead]))})


def _close(got: torch.Tensor | None, expected: torch.Tensor) -> bool:
    return (
        got is not None
        and got.shape == expected.shape
        and bool((got - expected).abs().max() <= TOLERANCE * expected.abs().max())
    )


def _block_output(out) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out


def _group_tokens(router: nn.Module, lead: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The tokens of the expert-TP group ``lead`` heads, drawn from its seed, and the nudge its other partners add: the
    least that flips the nearest-tie token's pick on ``router``."""
    x = torch.randn(TOKENS, router.weight.shape[1], generator=torch.Generator().manual_seed(SEED + lead))
    return x, nudge_nearest_tie(router, x, SEED)[1]


def _probe(lead: int, hidden: int) -> torch.Tensor:
    return torch.randn(1, TOKENS, hidden, generator=torch.Generator().manual_seed(SEED + 100 + lead))


def _stock_grads(stock: nn.Module, router_attr: str, lead: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The unsharded block's output, input gradient and router gradient on ``lead``'s tokens and probe."""
    block = copy.deepcopy(stock)
    x, _ = _group_tokens(getattr(block, router_attr), lead)
    leaf = x[None].clone().requires_grad_()
    out = _block_output(block(leaf))
    (out * _probe(lead, x.shape[-1])).sum().backward()
    return out.detach(), leaf.grad, getattr(block, router_attr).weight.grad


def _rank_generator(rank: int) -> torch.Generator:
    return torch.Generator().manual_seed(SEED + 1000 + rank)


def _issuer() -> str:
    """The two innermost frames of the caller outside torch, by qualified name: which halo function issued it."""
    frame, names = sys._getframe(1), []
    while frame is not None and len(names) < 2:
        path = frame.f_code.co_filename
        if "/torch/" not in path and not path.endswith(__file__.rsplit("/", 1)[-1]):
            names.append(frame.f_code.co_qualname)
        frame = frame.f_back
    return ">".join(reversed(names))


class _CollectiveLog:
    """Each collective this rank issues, as ``(op, group ranks, shape, dtype, pass, issuer)``; ``pass`` is the stage
    the worker names (``train`` / ``eval``), or ``recompute`` / ``backward`` inside a backward."""

    def __init__(self):
        self.stage = "setup"
        self.events: list[tuple] = []
        self._originals = {name: getattr(dist, name) for name in _COLLECTIVES}

    def __enter__(self):
        for name, original in self._originals.items():
            setattr(dist, name, self._recorded(name, original))
        return self

    def __exit__(self, *exc_info):
        for name, original in self._originals.items():
            setattr(dist, name, original)
        return False

    def _recorded(self, name, original):
        def recorded(*args, **kwargs):
            group = kwargs.get("group")
            tensor = next((arg for arg in args if isinstance(arg, torch.Tensor)), None)
            self.events.append(
                (
                    name,
                    tuple(dist.get_process_group_ranks(group)) if group is not None else "world",
                    tuple(tensor.shape) if tensor is not None else (),
                    str(tensor.dtype) if tensor is not None else "",
                    self._pass(),
                    _issuer(),
                )
            )
            return original(*args, **kwargs)

        return recorded

    def _pass(self) -> str:
        if torch._C._current_graph_task_id() == -1:
            return self.stage
        scope = active_recompute_scope()
        return "recompute" if scope is not None and scope.is_recompute else "backward"


def _partner_noise(index: int, noise: dict[int, torch.Tensor], adds: bool):
    """A decoder pre-hook adding, on a partner that is not its group's first, the same seeded noise to the layer's
    hidden states at every call: the forward, the recompute and the eval pass."""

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


def _block_worker(rank: int, output_dir: str, layout: str) -> None:
    results = {}
    with gloo_ep_dispatch():
        for family, (build, router_attr) in BLOCKS.items():
            torch.manual_seed(SEED)
            stock = build()
            init_at_release_router_scale(stock, SEED)
            container = nn.Module()
            container.mlp = copy.deepcopy(stock)
            apply_ep_layers(container, _ep_config(layout))
            (_, layer), *_ = named_ep_layers(container)
            group = layer.expert_tp_group
            lead = _lead(group)
            x, delta = _group_tokens(getattr(stock, router_attr), lead)
            own = x if rank == lead else x + delta
            expected, expected_input_grad, _ = _stock_grads(stock, router_attr, lead)
            router_grads = [_stock_grads(stock, router_attr, other)[2] for other in _leads(lead)]
            result = {}
            for call in CALLS:
                layer._capture_routing, layer._captured_routing_chunks = True, []
                leaf = own[None].clone().requires_grad_(call == "autograd")
                sent = leaf.detach().clone()
                with torch.no_grad() if call == "no_grad" else torch.enable_grad():
                    out = _block_output(layer(hidden_states=leaf) if call == "keyword" else layer(leaf))
                if call == "autograd":
                    (out * _probe(lead, x.shape[-1])).sum().backward()
                    # The layer's own hook averages the router grad over the world, or at several EP groups the
                    # trainer's sweep does: averaged here once more, either way it is the blocks' mean.
                    router_grad = getattr(layer, router_attr).weight.grad
                    world_mean = router_grad.clone()
                    dist.all_reduce(world_mean)
                    result["input_grad_matches_the_block_on_the_lead_input"] = _close(leaf.grad, expected_input_grad)
                    result["partners_hold_one_router_grad"] = group_max_abs_diff(router_grad, group) == 0.0
                    result["world_mean_router_grad_matches_the_blocks_on_the_lead_inputs"] = _close(
                        world_mean / dist.get_world_size(), torch.stack(router_grads).mean(0)
                    )
                picks = torch.cat(layer._captured_routing_chunks).long().sort(dim=-1).values
                result[call] = {
                    "partners_pick_alike": group_max_abs_diff(picks, group) == 0.0,
                    "partners_return_the_same_bits": group_max_abs_diff(out.detach(), group) == 0.0,
                    "output_matches_the_block_on_the_lead_input": _close(out.detach(), expected),
                    "caller_input_untouched": torch.equal(leaf.detach(), sent),
                }
            layer._capture_routing = False
            results[family] = result
    Path(output_dir, f"rank{rank}.json").write_text(json.dumps(results))


def _gemma4_model(rank: int) -> tuple[nn.Module, torch.Tensor]:
    """A tiny Gemma 4 under expert TP 2 and its ids; rank 1 adds to the residual layer 0's router reads the least nudge
    that flips that router's nearest-tie pick."""
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"]).float()
    ids = torch.randint(0, model.config.vocab_size, (1, TOKENS), generator=torch.Generator().manual_seed(SEED))
    decoder = model.model.layers[0]
    seen: dict[str, torch.Tensor] = {}
    capture = decoder.router.register_forward_pre_hook(lambda m, args: seen.__setitem__("x", args[0].detach().clone()))
    with torch.no_grad():
        model(input_ids=ids)
    capture.remove()
    _, delta = nudge_nearest_tie(decoder.router, seen["x"], SEED)
    apply_ep_layers(model, _ep_config("etp"))
    if rank == 1:
        # The router reads the residual after attention; nudged there, ahead of anything the EP wrap installs.
        decoder.post_attention_layernorm.register_forward_hook(lambda m, args, out: out + delta.view_as(out))
    return model, ids


def _gemma4_worker(rank: int, output_dir: str) -> None:
    model, ids = _gemma4_model(rank)
    decoders = model.model.layers
    for decoder in decoders:
        # A second install of an installed agreement adds none.
        decoder.experts.install_sibling_router_agreement(decoder, decoder.experts.expert_tp_group)
    routed: list[tuple[torch.Tensor, torch.Tensor]] = []
    decoders[0].router.register_forward_hook(lambda m, args, out: routed.append((out[1], out[2])))
    with _CollectiveLog() as log, torch.no_grad():
        log.stage = "eval"
        model.eval()(input_ids=ids)
    agreements = sum(event[5].endswith("AgreeAcrossGroup.forward") for event in log.events)
    (weights, picks), *_ = routed
    result = {
        "partner_routers_pick_alike": group_max_abs_diff(picks) == 0.0,
        # The experts take these as their router returns them, so they must already hold the same bits.
        "partner_routers_weigh_alike": group_max_abs_diff(weights) == 0.0,
        "each_layer_agrees_its_router_input_and_its_experts_hidden_states_once": agreements
        == len(decoders) * AGREED_PER_LAYER["gemma4_text"],
    }
    Path(output_dir, f"rank{rank}.json").write_text(json.dumps(result))


def _gemma4_peft_worker(rank: int, output_dir: str) -> None:
    model, ids = _gemma4_model(rank)
    peft_model = get_peft_model(model, LoraConfig(r=4, target_modules=["q_proj"], modules_to_save=["router"]))
    wrapper = peft_model.base_model.model.model.layers[0].router
    trained = wrapper.modules_to_save["default"]
    picked: list[torch.Tensor] = []
    trained.register_forward_hook(lambda m, args, out: picked.append(out[-1].sort(dim=-1).values))
    loss = F.cross_entropy(peft_model.train()(input_ids=ids).logits[0, :-1].float(), ids[0, 1:])
    loss.backward()
    grads = [param.grad for param in trained.parameters()]
    result = {
        "partner_routers_pick_alike": group_max_abs_diff(picked[0]) == 0.0,
        "router_is_a_modules_to_save_copy": trained is not wrapper.original_module,
        "router_copy_trains": all(grad is not None and bool(grad.abs().sum() > 0) for grad in grads),
        "partner_router_copy_grads_alike": all(grad is not None and group_max_abs_diff(grad) == 0.0 for grad in grads),
    }
    Path(output_dir, f"rank{rank}.json").write_text(json.dumps(result))


def _gemma4_experts_worker(rank: int, output_dir: str, call: str) -> None:
    """Gemma 4's EP layer agrees its hidden states, positional or by keyword, and takes the picks and weights its
    hooked router computed from an agreed input as they are: one broadcast a call."""
    torch.manual_seed(SEED)
    decoder = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"]).float().model.layers[0]
    stock = decoder.experts
    container = nn.Module()
    container.router, container.experts = copy.deepcopy(decoder.router), copy.deepcopy(stock)
    apply_ep_layers(container, _ep_config("etp"))
    generator = torch.Generator().manual_seed(SEED + 1)
    hidden = torch.randn(TOKENS, decoder.router.proj.in_features, generator=generator)
    with torch.no_grad():
        _, weights, picks = container.router(hidden)
        expected = stock(hidden, picks, weights)
    if rank == 1:
        hidden = hidden + 1e-2 * torch.randn(hidden.shape, generator=generator)
    with _CollectiveLog() as log, torch.no_grad():
        if call == "keyword":
            out = container.experts(hidden_states=hidden, top_k_index=picks, top_k_weights=weights)
        else:
            out = container.experts(hidden, picks, weights)
    result = {
        "partners_return_the_same_bits": group_max_abs_diff(out) == 0.0,
        "output_matches_the_experts_on_rank_0_arguments": _close(out, expected),
        "one_broadcast_of_the_hidden_states": [event[:3] for event in log.events if event[0] == "broadcast"]
        == [("broadcast", (0, 1), tuple(hidden.shape))],
    }
    Path(output_dir, f"rank{rank}.json").write_text(json.dumps(result))


def _pure_ep_worker(rank: int, output_dir: str) -> None:
    """At expert_tp_size 1 every EP rank routes its own tokens: no agreement may run, nor broadcast another's."""
    torch.manual_seed(SEED)
    build, router_attr = BLOCKS["qwen3_moe"]
    stock = build()
    init_at_release_router_scale(stock, SEED)
    container = nn.Module()
    container.mlp = copy.deepcopy(stock)
    with gloo_ep_dispatch():
        apply_ep_layers(container, ParallelismConfig(ep_size=2, use_grouped_gemm=False).ep_config())
        x = torch.randn(1, TOKENS, getattr(stock, router_attr).weight.shape[1], generator=_rank_generator(rank))
        with _CollectiveLog() as log, torch.no_grad():
            out = _block_output(container.mlp(x))
        with torch.no_grad():
            expected = _block_output(stock(x))
    result = {
        "no_broadcast": all(event[0] != "broadcast" for event in log.events),
        "output_matches_the_block_on_its_own_input": _close(out, expected),
    }
    Path(output_dir, f"rank{rank}.json").write_text(json.dumps(result))


def _gemma4_pure_ep_worker(rank: int, output_dir: str) -> None:
    """At expert_tp_size 1 Gemma 4's sibling router reads its own rank's tokens: no hook, no broadcast."""
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"]).float().eval()
    ids = torch.randint(0, model.config.vocab_size, (1, TOKENS), generator=_rank_generator(rank))
    with gloo_ep_dispatch():
        apply_ep_layers(model, ParallelismConfig(ep_size=2, use_grouped_gemm=False).ep_config())
        with _CollectiveLog() as log, torch.no_grad():
            model(input_ids=ids)
    hooked = [decoder.router._forward_pre_hooks for decoder in model.model.layers if decoder.router._forward_pre_hooks]
    result = {"no_router_hook": not hooked, "no_broadcast": all(event[0] != "broadcast" for event in log.events)}
    Path(output_dir, f"rank{rank}.json").write_text(json.dumps(result))


def _missing_sibling_router_worker(rank: int, output_dir: str) -> None:
    """A declared sibling router the parent does not hold fails the wrap under expert TP."""
    torch.manual_seed(SEED)
    container = nn.Module()
    container.experts = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"]).float().model.layers[0].experts
    try:
        apply_ep_layers(container, _ep_config("etp"))
        raised = ""
    except AttributeError as error:
        raised = str(error)
    Path(output_dir, f"rank{rank}.json").write_text(json.dumps({"raised": "_SIBLING_ROUTER_ATTR" in raised}))


def _order_worker(rank: int, output_dir: str, family: str, layout: str, reentrant: bool) -> None:
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES[family]).float().train()
    with gloo_ep_dispatch():
        apply_ep_layers(model, _ep_config(layout))
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        layers = [layer for _, layer in named_ep_layers(model)]
        group = layers[0].expert_tp_group
        lead = _lead(group)
        # A partner of another dispatch group issues its dispatch on that group; every rank's own groups by kind.
        dispatch = {}
        if layers[0].ep_size > 1:
            dispatch[tuple(dist.get_process_group_ranks(layers[0].dispatcher.dispatch_group))] = "dispatch"
        kinds = dispatch | {tuple(dist.get_process_group_ranks(group)): "expert_tp"}
        noise: dict[int, torch.Tensor] = {}
        outputs: list[torch.Tensor] = []
        for index, decoder in enumerate(model.model.layers):
            decoder.register_forward_pre_hook(_partner_noise(index, noise, rank != lead), with_kwargs=True)
            decoder.register_forward_hook(lambda m, args, out: outputs.append(_block_output(out).detach()))
        ids = torch.randint(0, model.config.vocab_size, (1, TOKENS), generator=torch.Generator().manual_seed(lead))
        for layer in layers:
            layer._capture_routing, layer._captured_routing_chunks = True, []
        with _CollectiveLog() as log:
            log.stage = "train"
            logits = model(input_ids=ids).logits.float()
            F.cross_entropy(logits[0, :-1], ids[0, 1:]).backward()
            log.stage = "eval"
            with torch.no_grad():
                model.eval()(input_ids=ids)
    # Per layer: the training forward, its recompute, the eval forward.
    picks = [[chunk.long().sort(dim=-1).values for chunk in layer._captured_routing_chunks] for layer in layers]
    agreements = Counter(event[4] for event in log.events if event[5].endswith("AgreeAcrossGroup.forward"))
    expected = len(layers) * AGREED_PER_LAYER[family]
    result = {
        "events": [[op, str(dispatch.get(ranks, ranks)), *map(str, rest)] for op, ranks, *rest in log.events],
        "by_kind": [[op, str(kinds.get(ranks, ranks)), *map(str, rest)] for op, ranks, *rest in log.events],
        "expert_tp_group": list(dist.get_process_group_ranks(group)),
        "every_pass_agrees_each_layer_input": dict(agreements)
        == {"train": expected, "recompute": expected, "eval": expected},
        "no_backward_issues_an_agreement": not any("AgreeAcrossGroup.backward" in event[5] for event in log.events),
        "partner_streams_differ": not all(group_max_abs_diff(output, group) == 0.0 for output in outputs),
        "partners_pick_alike_in_every_pass": all(
            len(chunks) == 3 and all(group_max_abs_diff(chunk, group) == 0.0 for chunk in chunks) for chunks in picks
        ),
        "the_recompute_picks_as_the_forward_did": all(torch.equal(chunks[0], chunks[1]) for chunks in picks),
    }
    Path(output_dir, f"rank{rank}.json").write_text(json.dumps(result))


def _results(tmp_path: Path, worker, world: int, *args) -> list[dict]:
    run_gloo_ranks(worker, world, str(tmp_path), *args)
    return [json.loads(Path(tmp_path, f"rank{rank}.json").read_text()) for rank in range(world)]


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_partners_route_one_input_whatever_their_own_copies_round_to(tmp_path, layout):
    expected = {call: dict.fromkeys(CALL_CHECKS, True) for call in CALLS} | dict.fromkeys(GRAD_CHECKS, True)
    for rank, results in enumerate(_results(tmp_path, _block_worker, LAYOUTS[layout][0], layout)):
        for family, result in results.items():
            assert result == expected, f"{layout} {family} rank {rank}: {result}"


@pytest.mark.parametrize("call", ["positional", "keyword"])
def test_gemma4_experts_agree_their_hidden_states_alone(tmp_path, call):
    for rank, result in enumerate(_results(tmp_path, _gemma4_experts_worker, 2, call)):
        assert result == {
            "partners_return_the_same_bits": True,
            "output_matches_the_experts_on_rank_0_arguments": True,
            "one_broadcast_of_the_hidden_states": True,
        }, f"{call} rank {rank}: {result}"


def test_partners_of_an_external_router_route_one_input(tmp_path):
    for rank, result in enumerate(_results(tmp_path, _gemma4_worker, 2)):
        assert result == dict.fromkeys(GEMMA4_CHECKS, True), f"gemma4 rank {rank}: {result}"


def test_peft_modules_to_save_copy_of_an_external_router_routes_one_input_and_trains(tmp_path):
    for rank, result in enumerate(_results(tmp_path, _gemma4_peft_worker, 2)):
        assert result == dict.fromkeys(PEFT_CHECKS, True), f"gemma4 rank {rank}: {result}"


def test_pure_ep_ranks_route_their_own_tokens(tmp_path):
    for rank, result in enumerate(_results(tmp_path, _pure_ep_worker, 2)):
        assert result == {"no_broadcast": True, "output_matches_the_block_on_its_own_input": True}, f"rank {rank}"


def test_pure_ep_leaves_an_external_router_unhooked(tmp_path):
    for rank, result in enumerate(_results(tmp_path, _gemma4_pure_ep_worker, 2)):
        assert result == {"no_router_hook": True, "no_broadcast": True}, f"gemma4 rank {rank}: {result}"


def test_a_missing_external_router_fails_the_wrap(tmp_path):
    for rank, result in enumerate(_results(tmp_path, _missing_sibling_router_worker, 2)):
        assert result == {"raised": True}, f"rank {rank}"


@pytest.mark.parametrize(
    ("family", "layout", "reentrant"),
    ORDER_CASES,
    ids=[
        f"{family}-{layout}-{'reentrant' if reentrant else 'non_reentrant'}"
        for family, layout, reentrant in ORDER_CASES
    ],
)
def test_every_pass_issues_one_collective_order_on_every_partner(tmp_path, family, layout, reentrant):
    results = _results(tmp_path, _order_worker, LAYOUTS[layout][0], family, layout, reentrant)
    for rank, result in enumerate(results):
        partners = [other for other in results if other["expert_tp_group"] == result["expert_tp_group"]]
        checks = {name: result[name] for name in ORDER_CHECKS if name in result}
        checks["partners_issue_the_same_collectives"] = all(other["events"] == result["events"] for other in partners)
        checks["every_rank_issues_the_same_collectives_by_group_kind"] = all(
            other["by_kind"] == result["by_kind"] for other in results
        )
        assert checks == dict.fromkeys(ORDER_CHECKS, True), f"{family} {layout} {reentrant=} rank {rank}: {checks}"


def test_every_external_router_is_declared_for_agreement():
    external = [cls for cls in set(MOE_LAYER_MAP.values()) if cls._ROUTER_ATTR is None]
    assert external, "premise: the roster holds a family whose router sits outside its EP layer"
    undeclared = sorted(cls.__name__ for cls in external if cls._SIBLING_ROUTER_ATTR is None)
    assert not undeclared, f"EP layers with an external router and no _SIBLING_ROUTER_ATTR: {undeclared}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
