#!/usr/bin/env python
"""Expert-TP partners route alike on GPU when their own copies of the routing input differ: each EP layer of a stock
MoE block gets, on every partner but each expert-TP group's first, its input nudged on the token nearest a routing tie
by the least that flips that partner's own pick. The partners must route that token alike, return the same bits, give
it the unsharded block's output on the group's first rank's input, and hand back one input and router gradient, the
nudged token's close to the block's. ``etp`` runs pure expert TP on 2 GPUs, ``ep_etp`` EP2 x ETP2 on 4 through
DeepEP's dispatch and combine, forward and backward.

    torchrun --nproc_per_node=2 tests/gpu/parallelism/test_etp_partners_route_alike.py --layout etp
    torchrun --nproc_per_node=4 tests/gpu/parallelism/test_etp_partners_route_alike.py --layout ep_etp
"""

import argparse
import copy

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers import GptOssConfig, Qwen3MoeConfig, Qwen4MoeTextConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextSparseMoeBlock

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from tests.common.harness import gpu_test_main
from tests.common.models import TINY_GPTOSS_CONFIG, TINY_QWEN3_MOE_CONFIG
from tests.common.rank_log import log_all
from tests.common.routing_ties import init_at_release_router_scale, nudge_nearest_tie, topk_picks
from tests.common.tiny_models import TINY_QWEN4_MOE_TEXT_CONFIG

SEED = 7
TOKENS = 64
LAYOUTS = {"etp": (2, {"expert_tp_size": 2}), "ep_etp": (4, {"ep_size": 2, "expert_tp_size": 2})}
BLOCKS = {
    "qwen3_moe": (lambda: Qwen3MoeSparseMoeBlock(Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG)), "gate"),
    "qwen4_moe": (lambda: Qwen4MoeTextSparseMoeBlock(Qwen4MoeTextConfig(**TINY_QWEN4_MOE_TEXT_CONFIG)), "gate"),
    "gpt_oss": (lambda: GptOssMLP(GptOssConfig(**TINY_GPTOSS_CONFIG)), "router"),
}
# Of the nudged token's output (or input-gradient row) norm: a bf16 expert-TP layer against the bf16 unsharded block on
# one input, two partial down-projections summed. A token given shares of two experts misses by about 0.3.
TOKEN_ERROR_MAX = 0.05
# The same for the nudged token's input-gradient row, which takes a bf16 backward through both halves on top.
TOKEN_GRAD_ERROR_MAX = 0.1

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--layout", choices=sorted(LAYOUTS), required=True)
ARGS = parser.parse_args()


def _partners_alike(tensor: torch.Tensor, group, size: int) -> bool:
    """COLLECTIVE over ``group``."""
    copies = [torch.empty_like(tensor) for _ in range(size)]
    dist.all_gather(copies, tensor.contiguous(), group=group)
    return all(torch.equal(copies[0], other) for other in copies[1:])


def _row_error(got: torch.Tensor, expected: torch.Tensor, token: int) -> float:
    return float((got[token].float() - expected[token].float()).norm() / expected[token].float().norm())


@gpu_test_main(exact_world_size=LAYOUTS[ARGS.layout][0], prefix="etp_partners_route_alike")
def run(ctx):
    torch.cuda.set_device(ctx.device)
    _, fields = LAYOUTS[ARGS.layout]
    checks, metrics = {}, {}
    for family, (build, router_attr) in BLOCKS.items():
        torch.manual_seed(SEED)
        stock = build()
        init_at_release_router_scale(stock, SEED)
        stock = stock.to(ctx.device, torch.bfloat16)
        container = nn.Module()
        container.mlp = copy.deepcopy(stock)
        apply_ep_layers(container, ParallelismConfig(**fields).ep_config())
        (_, layer), *_ = named_ep_layers(container)
        group, size = layer.expert_tp_group, layer.expert_tp_size
        lead = dist.get_process_group_ranks(group)[0]
        router = getattr(stock, router_attr)
        # Each expert-TP group reads its own tokens; its partners hold one copy, nudged on all but the first.
        generator = torch.Generator().manual_seed(SEED + lead)
        x = torch.randn(TOKENS, router.weight.shape[1], generator=generator).to(ctx.device, torch.bfloat16)
        probe = torch.randn(1, *x.shape, generator=generator).to(ctx.device, torch.bfloat16)
        token, delta = nudge_nearest_tie(router, x, SEED)
        own = x if ctx.rank == lead else x + delta

        layer._capture_routing = True
        leaf = own[None].clone().requires_grad_()
        sent = leaf.detach().clone()
        out = layer(leaf)
        out = out[0] if isinstance(out, tuple) else out
        (out * probe).sum().backward()
        picks = torch.cat(layer._captured_routing_chunks).long().sort(dim=-1).values
        layer._capture_routing, layer._captured_routing_chunks = False, []

        reference = x[None].clone().requires_grad_()
        expected = stock(reference)
        expected = expected[0] if isinstance(expected, tuple) else expected
        (expected * probe).sum().backward()
        output_error = _row_error(out.detach()[0], expected.detach()[0], token)
        grad_error = _row_error(leaf.grad[0], reference.grad[0], token)

        checks[f"{family}_one_partner_alone_routes_the_nudged_token_elsewhere"] = not torch.equal(
            topk_picks(router, x + delta)[token], topk_picks(router, x)[token]
        )
        checks[f"{family}_partners_pick_alike"] = _partners_alike(picks, group, size)
        checks[f"{family}_partners_return_the_same_bits"] = _partners_alike(out.detach(), group, size)
        checks[f"{family}_partners_hold_one_input_grad"] = _partners_alike(leaf.grad, group, size)
        checks[f"{family}_partners_hold_one_router_grad"] = _partners_alike(
            getattr(layer, router_attr).weight.grad, group, size
        )
        checks[f"{family}_nudged_token_gets_one_routing"] = output_error <= TOKEN_ERROR_MAX
        checks[f"{family}_nudged_token_input_grad_matches_the_block"] = grad_error <= TOKEN_GRAD_ERROR_MAX
        checks[f"{family}_caller_input_untouched"] = torch.equal(leaf.detach(), sent)
        metrics[f"{family}_nudged_token_rel_error"] = output_error
        metrics[f"{family}_nudged_token_input_grad_rel_error"] = grad_error
        log_all(
            f"  {family}: token {token}, output {output_error:.3e} (bar {TOKEN_ERROR_MAX}), input grad {grad_error:.3e} "
            f"(bar {TOKEN_GRAD_ERROR_MAX})"
        )
        layer.dispatcher.destroy()
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
