#!/usr/bin/env python
"""Halo's torch gated chunk backward against fla's Triton kernel and an fp32 recurrence, at Qwen3.5's GatedDeltaNet
shapes on a packed row.

Where fla refuses its Triton kernel (SM90 under Triton 3.4.0 to 3.7.0, fla #640), the op must train through the torch
backward and match the recurrence. Elsewhere the torch backward, forced, must match fla's kernel and the recurrence.
"""

import os
import sys

import torch
import torch.nn.functional as F
from fla.ops.common import chunk_o
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule

from halo.kernels import gated_delta_backward
from halo.kernels.fla_launch import apply_fla_launch_options
from halo.kernels.gated_delta_backward import (
    TorchGatedBackwardBackend,
    chunk_bwd_dqkwg_torch,
    uses_torch_gated_backward,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, max_abs_rel_err, worst_relative_l2
from tests.common.rank_log import log

SEED = 1234
# Qwen3.5-9B's GatedDeltaNet: 16 query/key heads for 32 value heads, head dim 128.
HEADS, VALUE_HEADS, HEAD_DIM = 16, 32, 128
# One packed row of four documents, the layout the padding-free collators emit.
CU_SEQLENS = (0, 896, 2048, 3584, 4096)
OP_INPUTS = ("q", "k", "v", "beta", "g")
GRADS = tuple(f"d{name}" for name in OP_INPUTS)
# fla's restricted Blackwell op scores above 0.9999 against this recurrence (test_fla_blackwell_autotune).
TOL_GRAD_COS = 0.9999
TOL_GRAD_REL = 2e-2
TOL_KERNEL_MAXREL = 2e-2


def _inputs(device) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    total = CU_SEQLENS[-1]
    rand = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    a_log = torch.empty(VALUE_HEADS).uniform_(0.01, 16, generator=gen).log()
    leaves = {
        "q": rand(1, total, HEADS, HEAD_DIM).to(torch.bfloat16),
        "k": rand(1, total, HEADS, HEAD_DIM).to(torch.bfloat16),
        "v": rand(1, total, VALUE_HEADS, HEAD_DIM).to(torch.bfloat16),
        "beta": rand(1, total, VALUE_HEADS).sigmoid().to(torch.bfloat16),
        "g": -a_log.exp() * F.softplus(rand(1, total, VALUE_HEADS) + 1.0),
        "do": rand(1, total, VALUE_HEADS, HEAD_DIM),
    }
    return {name: tensor.to(device) for name, tensor in leaves.items()}


def _fresh(leaves, dtype=None) -> dict[str, torch.Tensor]:
    return {name: leaves[name].detach().to(dtype or leaves[name].dtype).clone().requires_grad_() for name in OP_INPUTS}


def _run(leaves) -> dict[str, torch.Tensor]:
    inputs = _fresh(leaves)
    cu_seqlens = torch.tensor(CU_SEQLENS, device=leaves["q"].device, dtype=torch.long)
    o, _ = chunk_gated_delta_rule(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        g=inputs["g"],
        beta=inputs["beta"],
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )
    (o.float() * leaves["do"]).sum().backward()
    return {"o": o.detach(), **{f"d{name}": inputs[name].grad for name in OP_INPUTS}}


def _reference(leaves) -> dict[str, torch.Tensor]:
    """fla's naive recurrence in fp32, one document at a time from a zero state, query/key heads repeated per group."""
    inputs = _fresh(leaves, torch.float32)
    group = VALUE_HEADS // HEADS
    q, k = (F.normalize(inputs[name], dim=-1, eps=1e-6).repeat_interleave(group, dim=2) for name in ("q", "k"))
    outputs = [
        naive_recurrent_gated_delta_rule(
            q[:, s:e], k[:, s:e], inputs["v"][:, s:e], inputs["beta"][:, s:e], inputs["g"][:, s:e]
        )[0]
        for s, e in zip(CU_SEQLENS[:-1], CU_SEQLENS[1:], strict=True)
    ]
    o = torch.cat(outputs, dim=1)
    (o * leaves["do"]).sum().backward()
    return {"o": o.detach(), **{f"d{name}": inputs[name].grad for name in OP_INPUTS}}


def _check_op_against_recurrence(leaves, reference) -> None:
    """The op's gradients through the torch backward alone, in direction and in size: fla's TileLang backend, where
    one is installed, would take the call first."""
    calls = []
    kernel = TorchGatedBackwardBackend.chunk_bwd_dqkwg
    counted = lambda *args, **kwargs: calls.append(1) or kernel(*args, **kwargs)  # noqa: E731
    TorchGatedBackwardBackend.chunk_bwd_dqkwg = staticmethod(counted)
    os.environ["FLA_TILELANG"] = "0"
    result = _run(leaves)
    assert calls, "fla dispatched the gated chunk backward elsewhere: the torch backward never ran"
    worst = min(cos_sim(result[name], reference[name], label=name) for name in GRADS)
    error, name = worst_relative_l2({name: result[name] for name in GRADS}, {name: reference[name] for name in GRADS})
    log(f"  torch backward: worst gradient cosine vs recurrence {worst:.6f}, worst relative L2 {error:.2e} ({name})")
    assert worst > TOL_GRAD_COS, f"worst gradient cosine {worst:.6f} under {TOL_GRAD_COS}"
    assert error < TOL_GRAD_REL, f"{name} is {error:.2e} from the recurrence in relative L2, over {TOL_GRAD_REL:.0e}"


def _kernel_call(device) -> dict[str, torch.Tensor]:
    """A ``chunk_bwd_dqkwg`` call at the op's shapes: bf16 q/k/v/do/w/dv, fp32 log2 gates, bf16 states."""
    gen = torch.Generator(device="cpu").manual_seed(SEED + 1)
    total, chunks = (
        CU_SEQLENS[-1],
        sum(-(-(e - s) // 64) for s, e in zip(CU_SEQLENS[:-1], CU_SEQLENS[1:], strict=True)),
    )
    rand = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    lengths = [e - s for s, e in zip(CU_SEQLENS[:-1], CU_SEQLENS[1:], strict=True)]
    gates = torch.cat(
        [-F.softplus(rand(1, n, VALUE_HEADS)).view(1, -1, 64, VALUE_HEADS).cumsum(2).flatten(1, 2) for n in lengths], 1
    )
    call = {
        "q": F.normalize(rand(1, total, HEADS, HEAD_DIM), dim=-1),
        "k": F.normalize(rand(1, total, HEADS, HEAD_DIM), dim=-1),
        "v": rand(1, total, VALUE_HEADS, HEAD_DIM),
        "do": rand(1, total, VALUE_HEADS, HEAD_DIM),
        "w": rand(1, total, VALUE_HEADS, HEAD_DIM),
        "dv": rand(1, total, VALUE_HEADS, HEAD_DIM),
        "h": rand(1, chunks, VALUE_HEADS, HEAD_DIM, HEAD_DIM) * 0.1,
        "dh": rand(1, chunks, VALUE_HEADS, HEAD_DIM, HEAD_DIM) * 0.1,
    }
    call = {name: tensor.to(device, torch.bfloat16) for name, tensor in call.items()}
    call["g"] = (gates / torch.log(torch.tensor(2.0))).to(device)
    call["cu_seqlens"] = torch.tensor(CU_SEQLENS, device=device, dtype=torch.long)
    # fla's Triton kernel compiles only with the scale passed; the layers pass their own.
    call["scale"] = HEAD_DIM**-0.5
    return call


def _check_against_kernel(device) -> None:
    call = _kernel_call(device)
    expected = chunk_o.chunk_bwd_dqkwg(**call)
    got = chunk_bwd_dqkwg_torch(**call)
    for name, want, have in zip(("dq", "dk", "dw", "dg"), expected, got, strict=True):
        error = max_abs_rel_err(have.float(), want.float())
        log(f"  {name}: max-rel vs fla's Triton kernel {error:.2e}")
        assert error < TOL_KERNEL_MAXREL, f"{name} max-rel {error:.2e} vs fla's kernel exceeds {TOL_KERNEL_MAXREL:.0e}"


def _check_autocast_is_ignored(device) -> None:
    """fla's backward restores the forward's autocast, under which a matmul of fp32 operands returns bf16."""
    call = _kernel_call(device)
    expected = chunk_bwd_dqkwg_torch(**call)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        got = chunk_bwd_dqkwg_torch(**call)
    for name, want, have in zip(("dq", "dk", "dw", "dg"), expected, got, strict=True):
        assert have.dtype == want.dtype, f"{name} came back {have.dtype} under autocast, {want.dtype} without"
        assert torch.equal(have, want), f"{name} differs under bf16 autocast"


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="test_gated_delta_torch_backward")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    apply_fla_launch_options()
    leaves = _inputs(ctx.device)
    reference = _reference(leaves)
    log("\n--- torch backward under bf16 autocast ---")
    record_check(checks, "torch_backward_ignores_autocast", lambda: _check_autocast_is_ignored(ctx.device))
    if uses_torch_gated_backward():
        log("\n--- fla refuses its Triton kernel here: the op trains through the torch backward ---")
        record_check(checks, "refused_op_matches_recurrence", lambda: _check_op_against_recurrence(leaves, reference))
        return {"checks": checks}
    log("\n--- torch backward vs fla's Triton kernel ---")
    record_check(checks, "torch_backward_matches_kernel", lambda: _check_against_kernel(ctx.device))
    log("\n--- forced torch backward through the op ---")
    gated_delta_backward.uses_torch_gated_backward = lambda: True
    record_check(checks, "forced_op_matches_recurrence", lambda: _check_op_against_recurrence(leaves, reference))
    return {"checks": checks}


if __name__ == "__main__":
    if not torch.cuda.is_available():
        log("SKIP: needs a CUDA device")
        sys.exit(0)
    run()
