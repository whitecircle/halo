"""The torch gated chunk backward Halo registers with fla for the calls fla refuses on SM90 under Triton 3.4.0 to 3.7.0:
when fla selects it, that its dispatch reaches it instead of the refusing kernel, and that its gradients are those of
the chunk forward and of the token-by-token gated delta rule."""

import inspect
import logging
import math
import types

import pytest
import torch
import torch.nn.functional as F
import triton
from fla import backends as fla_backends
from fla.ops.common import chunk_o
from fla.ops.common.backends.tilelang import CommonTileLangBackend

from halo.kernels import gated_delta_backward
from halo.kernels.fla_launch import apply_fla_launch_options
from halo.kernels.gated_delta_backward import (
    TorchGatedBackwardBackend,
    chunk_bwd_dqkwg_torch,
    uses_torch_gated_backward,
)
from halo.model_loading import finalization
from halo.models.attention.layout import declares_linear_layer_groups
from tests.common.tiny_models import (
    TINY_BAILING_LING3_MLA_FAMILY,
    TINY_BAILING_RING_FAMILY,
    TINY_MOE_FAMILIES,
    tiny_family_model,
)

# fla's own flags for its #640 check, as on an H100 under the images' Triton 3.6.
HOPPER_TRITON_3_6 = {"IS_NVIDIA_HOPPER": True, "TRITON_ABOVE_3_4_0": True, "TRITON_ABOVE_3_7_1": False}


def _set_fla_flags(monkeypatch, **flags) -> None:
    for name, value in flags.items():
        monkeypatch.setattr(chunk_o, name, value)


@pytest.mark.parametrize(
    ("hopper", "above_3_4_0", "above_3_7_1", "refused"),
    [
        (True, True, False, True),
        (True, False, False, False),
        (True, True, True, False),
        (False, True, False, False),
    ],
)
def test_follows_flas_own_check(monkeypatch, hopper, above_3_4_0, above_3_7_1, refused):
    _set_fla_flags(
        monkeypatch, IS_NVIDIA_HOPPER=hopper, TRITON_ABOVE_3_4_0=above_3_4_0, TRITON_ABOVE_3_7_1=above_3_7_1
    )
    assert uses_torch_gated_backward() is refused


def _reference_grads(inputs: dict, chunk_size: int, scale: float, state_v_first: bool, segments) -> dict:
    """Autograd of the chunk forward the kernel differentiates, one chunk and value head at a time in natural-log
    gates: the output, the next state and the ``u - w @ h`` value term, weighted by ``do``, ``dh`` and ``dv``."""
    leaves = {name: inputs[name].detach().clone().requires_grad_() for name in ("q", "k", "w", "g")}
    q, k, w, g = (leaves[name] for name in ("q", "k", "w", "g"))
    group = inputs["v"].shape[2] // q.shape[2]
    loss = q.new_zeros(())
    chunk = 0
    for row, start, end in segments:
        for first in range(start, end, chunk_size):
            last = min(first + chunk_size, end)
            span = slice(first, last)
            for head in range(inputs["v"].shape[2]):
                state = inputs["h"].reshape(-1, *inputs["h"].shape[2:])[chunk, head]
                state_grad = inputs["dh"].reshape(-1, *inputs["dh"].shape[2:])[chunk, head]
                if state_v_first:
                    state, state_grad = state.T, state_grad.T
                q_c, k_c = q[row, span, head // group], k[row, span, head // group]
                v_c, g_c = inputs["v"][row, span, head], g[row, span, head]
                decay = torch.exp(g_c[:, None] - g_c[None, :]).tril()
                output = scale * (q_c * g_c.exp()[:, None]) @ state + scale * ((q_c @ k_c.T) * decay) @ v_c
                next_state = g_c[-1].exp() * state + (k_c * torch.exp(g_c[-1] - g_c)[:, None]).T @ v_c
                loss = loss + (inputs["do"][row, span, head] * output).sum() + (state_grad * next_state).sum()
                loss = loss - (inputs["dv"][row, span, head] * (w[row, span, head] @ state)).sum()
            chunk += 1
    loss.backward()
    return {name: leaves[name].grad for name in leaves}


def _inputs(batch, length, heads, value_heads, chunks, key_dim=8, value_dim=4, state_v_first=False, seed=0) -> dict:
    gen = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64)  # noqa: E731
    state_shape = (value_dim, key_dim) if state_v_first else (key_dim, value_dim)
    return {
        "q": rand(batch, length, heads, key_dim),
        "k": rand(batch, length, heads, key_dim),
        "v": rand(batch, length, value_heads, value_dim),
        "w": rand(batch, length, value_heads, key_dim),
        "dv": rand(batch, length, value_heads, value_dim),
        "do": rand(batch, length, value_heads, value_dim),
        # Chunk-local cumulative log-decay, as fla hands the kernel: falling within each chunk.
        "g": -torch.rand(batch, length, value_heads, generator=gen, dtype=torch.float64).cumsum(1) * 0.3,
        "h": rand(batch, chunks, value_heads, *state_shape),
        "dh": rand(batch, chunks, value_heads, *state_shape),
    }


def _assert_matches(inputs, chunk_size, scale, state_v_first, segments, **layout):
    reference = _reference_grads(inputs, chunk_size, scale, state_v_first, segments)
    dq, dk, dw, dg = chunk_bwd_dqkwg_torch(
        q=inputs["q"],
        k=inputs["k"],
        v=inputs["v"],
        do=inputs["do"],
        h=inputs["h"],
        dh=inputs["dh"],
        w=inputs["w"],
        g=inputs["g"] / math.log(2),  # the kernel reads log2 gates
        dv=inputs["dv"],
        scale=scale,
        state_v_first=state_v_first,
        chunk_size=chunk_size,
        **layout,
    )
    for name, got in (("q", dq), ("k", dk), ("w", dw), ("g", dg)):
        torch.testing.assert_close(got, reference[name], rtol=1e-9, atol=1e-9, msg=lambda m, n=name: f"d{n}: {m}")


@pytest.mark.parametrize("state_v_first", [False, True])
def test_dense_rows_with_a_partial_last_chunk(state_v_first):
    inputs = _inputs(batch=2, length=37, heads=2, value_heads=2, chunks=3, state_v_first=state_v_first)
    _assert_matches(inputs, 16, 0.7, state_v_first, segments=[(0, 0, 37), (1, 0, 37)])


def test_grouped_value_heads_sum_back_to_query_heads():
    inputs = _inputs(batch=1, length=32, heads=1, value_heads=3, chunks=2, seed=1)
    _assert_matches(inputs, 16, 0.5, False, segments=[(0, 0, 32)])


@pytest.mark.parametrize("pass_chunk_indices", [False, True])
def test_packed_segments_restart_their_chunks(pass_chunk_indices):
    bounds = [0, 5, 21, 40]
    inputs = _inputs(batch=1, length=40, heads=2, value_heads=4, chunks=6, seed=2)
    layout = {"cu_seqlens": torch.tensor(bounds)}
    if pass_chunk_indices:
        layout["chunk_indices"] = torch.tensor([[0, 0], [1, 0], [1, 1], [2, 0], [2, 1], [2, 2]])
    segments = [(0, start, end) for start, end in zip(bounds[:-1], bounds[1:], strict=True)]
    _assert_matches(inputs, 8, 0.9, False, segments, **layout)


def test_a_slice_boundary_changes_nothing(monkeypatch):
    inputs = _inputs(batch=1, length=50, heads=1, value_heads=2, chunks=7, seed=3)
    monkeypatch.setattr(gated_delta_backward, "_CHUNKS_PER_SLICE", 2)
    _assert_matches(inputs, 8, 1.0, False, segments=[(0, 0, 50)])


def test_the_autocast_flas_backward_restores_changes_nothing():
    """Under bf16 autocast a matmul of fp32 operands returns bf16, and a sum of bf16 ones fp32."""
    inputs = _inputs(batch=1, length=40, heads=1, value_heads=2, chunks=3, seed=5)
    call = {name: inputs[name].bfloat16() for name in ("q", "k", "v", "do", "h", "dh", "w", "dv")}
    call.update(g=inputs["g"].float() / math.log(2), scale=1.0, chunk_size=16)
    expected = chunk_bwd_dqkwg_torch(**call)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = chunk_bwd_dqkwg_torch(**call)
    for name, want, have in zip(("dq", "dk", "dw", "dg"), expected, got, strict=True):
        assert have.dtype == want.dtype, f"{name} came back {have.dtype} under autocast, {want.dtype} without"
        assert torch.equal(have, want), f"{name} differs under autocast"


def test_strong_decay_beside_padding_rows_stays_finite_in_fp32():
    """Gates down to about -290 in log2 overflow fp32's exp2 between a padding row and a real one."""
    inputs = _inputs(batch=1, length=40, heads=1, value_heads=2, chunks=3, seed=4)
    inputs["g"] = inputs["g"] * 40
    reference = _reference_grads(inputs, 16, 1.0, False, segments=[(0, 0, 40)])
    single = {name: tensor.float() for name, tensor in inputs.items()}
    dq, dk, dw, dg = chunk_bwd_dqkwg_torch(
        **{name: single[name] for name in ("q", "k", "v", "do", "h", "dh", "w", "dv")},
        g=single["g"] / math.log(2),
        scale=1.0,
        chunk_size=16,
    )
    for name, got in (("q", dq), ("k", dk), ("w", dw), ("g", dg)):
        assert torch.isfinite(got).all(), f"d{name} holds a non-finite value"
        torch.testing.assert_close(got.double(), reference[name], rtol=1e-4, atol=1e-4)


def test_ungated_calls_are_refused():
    inputs = _inputs(batch=1, length=8, heads=1, value_heads=1, chunks=1)
    with pytest.raises(ValueError, match="per-token gate"):
        chunk_bwd_dqkwg_torch(inputs["q"], inputs["k"], inputs["v"], inputs["do"], inputs["h"], inputs["dh"])


def _registry_backends() -> dict:
    return fla_backends._get_operation_registry("common")._backends


def _dispatch_call() -> dict:
    inputs = {name: t.float() for name, t in _inputs(batch=1, length=64, heads=2, value_heads=2, chunks=1).items()}
    return {name: inputs[name] for name in ("q", "k", "v", "do", "h", "dh", "w", "g", "dv")}


def test_fla_dispatch_runs_the_torch_backward_where_its_kernel_refuses(monkeypatch):
    apply_fla_launch_options()
    apply_fla_launch_options()
    assert isinstance(_registry_backends()["halo_torch"], TorchGatedBackwardBackend)
    call = _dispatch_call()
    _set_fla_flags(monkeypatch, **HOPPER_TRITON_3_6)
    with pytest.raises(RuntimeError, match="#640"):
        inspect.unwrap(chunk_o.chunk_bwd_dqkwg)(**call)
    got = chunk_o.chunk_bwd_dqkwg(**call)
    for value, expected in zip(got, chunk_bwd_dqkwg_torch(**call), strict=True):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("flags", "drop", "extra", "accepted"),
    [
        (HOPPER_TRITON_3_6, (), {}, True),
        (HOPPER_TRITON_3_6, ("g",), {}, False),
        (HOPPER_TRITON_3_6, (), {"g_gamma": torch.zeros(2)}, False),
        ({**HOPPER_TRITON_3_6, "TRITON_ABOVE_3_7_1": True}, (), {}, False),
        ({**HOPPER_TRITON_3_6, "IS_NVIDIA_HOPPER": False}, (), {}, False),
    ],
    ids=["refused_gated_call", "no_gate", "with_g_gamma", "triton_3_7_1", "not_hopper"],
)
def test_the_verifier_takes_only_gated_calls_fla_refuses(monkeypatch, flags, drop, extra, accepted):
    _set_fla_flags(monkeypatch, **flags)
    call = {name: value for name, value in _dispatch_call().items() if name not in drop} | extra
    verdict, reason = TorchGatedBackwardBackend().chunk_bwd_dqkwg_verifier(**call)
    assert verdict is accepted and (reason is None) is accepted


def test_fla_tries_its_tilelang_backend_first():
    apply_fla_launch_options()
    order = [backend.backend_type for backend in fla_backends._get_operation_registry("common")._get_sorted_backends()]
    assert TorchGatedBackwardBackend.priority > CommonTileLangBackend.priority
    assert order.index(CommonTileLangBackend.backend_type) < order.index("halo_torch")


def _gated_delta_model() -> torch.nn.Module:
    model = torch.nn.Linear(2, 2)
    model.config = types.SimpleNamespace(
        layer_types=["linear_attention", "full_attention"], linear_num_key_heads=16, linear_num_value_heads=32
    )
    return model


@pytest.mark.parametrize(
    ("refused", "gated_delta", "main", "warns"),
    [(True, True, True, True), (True, True, False, False), (False, True, True, False), (True, False, True, False)],
    ids=["refused_main_rank", "other_rank", "not_refused", "no_gated_delta_layers"],
)
def test_load_names_the_torch_backward_once_per_run_on_rank_0(monkeypatch, caplog, refused, gated_delta, main, warns):
    monkeypatch.setattr(finalization, "is_global_main_process", lambda: main)
    monkeypatch.setattr(finalization, "uses_torch_gated_backward", lambda: refused)
    monkeypatch.setattr(finalization, "_warned_torch_gated_backward", set())
    monkeypatch.setattr(fla_backends, "_DISPATCH_DISABLED", False)
    model = _gated_delta_model() if gated_delta else torch.nn.Linear(2, 2)
    with caplog.at_level(logging.WARNING, logger=finalization.__name__):
        finalization._warn_on_torch_gated_backward(model)
        finalization._warn_on_torch_gated_backward(model)
    warned = [record.getMessage() for record in caplog.records]
    assert len(warned) == (1 if warns else 0)
    if warns:
        assert "fla #640" in warned[0] and "3.7.1" in warned[0] and triton.__version__ in warned[0]
        assert "runs that kernel in torch" in warned[0] and "FLA_DISABLE_BACKEND_DISPATCH" not in warned[0]


def test_load_says_the_backward_will_raise_when_flas_dispatch_is_disabled(monkeypatch, caplog):
    monkeypatch.setattr(finalization, "is_global_main_process", lambda: True)
    monkeypatch.setattr(finalization, "uses_torch_gated_backward", lambda: True)
    monkeypatch.setattr(finalization, "_warned_torch_gated_backward", set())
    monkeypatch.setattr(fla_backends, "_DISPATCH_DISABLED", True)
    with caplog.at_level(logging.WARNING, logger=finalization.__name__):
        finalization._warn_on_torch_gated_backward(_gated_delta_model())
    (warned,) = [record.getMessage() for record in caplog.records]
    assert "FLA_DISABLE_BACKEND_DISPATCH=1 bypasses" in warned and "raises: unset it" in warned
    assert "runs that kernel in torch" not in warned


@pytest.mark.parametrize(
    ("family", "overrides", "groups", "main", "hopper", "warns"),
    [
        (TINY_BAILING_RING_FAMILY, {}, True, True, True, True),
        (TINY_BAILING_RING_FAMILY, {}, True, False, True, False),
        (TINY_BAILING_RING_FAMILY, {}, True, True, False, False),
        (TINY_BAILING_LING3_MLA_FAMILY, {"layer_group_size": 2}, True, True, True, False),
        (TINY_MOE_FAMILIES["bailing_moe"], {}, False, True, True, False),
    ],
    ids=["ring_main_rank", "ring_other_rank", "ring_not_hopper", "ling3_kda_layers", "ling2_softmax_attention"],
)
def test_load_names_the_torch_backward_for_rings_lightning_attention(
    monkeypatch, caplog, family, overrides, groups, main, hopper, warns
):
    """Ring's config declares no layer types. Ling 3.0's KDA layers (``layer_group_size: 2``) sit in the same layer
    groups, and their backward never calls the kernel."""
    model = tiny_family_model(family, overrides=overrides)
    assert declares_linear_layer_groups(model.config) is groups
    monkeypatch.setattr(finalization, "is_global_main_process", lambda: main)
    monkeypatch.setattr(finalization, "_warned_torch_gated_backward", set())
    monkeypatch.setattr(fla_backends, "_DISPATCH_DISABLED", False)
    _set_fla_flags(monkeypatch, **{**HOPPER_TRITON_3_6, "IS_NVIDIA_HOPPER": hopper})
    with caplog.at_level(logging.WARNING, logger=finalization.__name__):
        finalization._warn_on_torch_gated_backward(model)
        finalization._warn_on_torch_gated_backward(model)
    warned = [record.getMessage() for record in caplog.records if record.name == finalization.__name__]
    assert len(warned) == (1 if warns else 0)
    if warns:
        assert "fla #640" in warned[0] and "runs that kernel in torch" in warned[0]


def _rounded_call(seed: int) -> dict:
    """fp32 queries and outputs beside bf16 values and fp32 states, so the kernel's two bf16 roundings show in ``dq``."""
    gen = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    return {
        "q": rand(1, 32, 2, 16),
        "k": rand(1, 32, 2, 16).bfloat16(),
        "v": rand(1, 32, 2, 16).bfloat16(),
        "do": rand(1, 32, 2, 16).bfloat16(),
        "h": rand(1, 2, 2, 16, 16),
        "dh": rand(1, 2, 2, 16, 16),
        "g": -torch.rand(1, 32, 2, generator=gen).cumsum(1) * 0.1,
        "chunk_size": 16,
        "scale": 0.25,
    }


def _rel(got: torch.Tensor, expected: torch.Tensor) -> float:
    return ((got.double() - expected).norm() / expected.norm()).item()


@pytest.mark.parametrize("rounded", [True, False], ids=["rounded_state", "control"])
def test_states_are_rounded_to_the_gradient_dtype_before_their_matmul(rounded):
    """With a zero key, ``dq`` is ``do @ h^T`` alone: against the state rounded to ``do``'s bf16, and as a control
    the unrounded state, which must miss."""
    call = _rounded_call(5)
    call["k"] = torch.zeros_like(call["k"])
    states = call["h"][0, torch.arange(32) // 16]
    states = (states.bfloat16() if rounded else states).double()
    expected = torch.einsum("thv,thkv->thk", call["do"][0].double(), states)
    expected = expected * torch.exp2(call["g"][0].double())[..., None] * call["scale"]
    error = _rel(chunk_bwd_dqkwg_torch(**call)[0][0], expected)
    assert error < 1e-5 if rounded else error > 1e-4


@pytest.mark.parametrize("rounded", [True, False], ids=["rounded_scores", "control"])
def test_intra_chunk_scores_are_rounded_to_the_key_dtype(rounded):
    """With zero states, ``dq`` is the masked, decayed, scaled ``do @ v^T`` times ``k``: against those scores rounded to
    ``k``'s bf16, and as a control unrounded, which must miss."""
    call = _rounded_call(6)
    call["h"], call["dh"] = torch.zeros_like(call["h"]), torch.zeros_like(call["dh"])
    do, v, k = (call[name][0].double().transpose(0, 1) for name in ("do", "v", "k"))
    g = call["g"][0].double().T
    chunk = torch.arange(32) // 16
    mask = (chunk[:, None] == chunk[None, :]) & torch.ones(32, 32, dtype=torch.bool).tril()
    scores = torch.where(mask, (do @ v.transpose(-1, -2)) * torch.exp2(g[:, :, None] - g[:, None, :]), 0)
    scores = scores * call["scale"]
    scores = scores.bfloat16().double() if rounded else scores
    expected = (scores @ k).transpose(0, 1)
    error = _rel(chunk_bwd_dqkwg_torch(**call)[0][0], expected)
    assert error < 1e-5 if rounded else error > 1e-4


def _recurrence(q, k, v, beta, g, scale, segments, simple):
    """The published rule, token by token from a zero state per segment: ``S_t = a_t (I - b_t k_t k_t^T) S_{t-1} +
    b_t k_t v_t^T`` (simple GLA: ``a_t S_{t-1} + k_t v_t^T``), ``o_t = scale * S_t^T q_t``, ``a_t = exp(g_t)``."""
    group = v.shape[2] // q.shape[2]
    out = q.new_zeros(*v.shape)
    for row, start, end in segments:
        state = q.new_zeros(v.shape[2], q.shape[-1], v.shape[-1])
        for t in range(start, end):
            q_t, k_t = (x[row, t].repeat_interleave(group, 0) for x in (q, k))
            state = state * g[row, t].exp()[:, None, None]
            update = v[row, t]
            if not simple:
                update = beta[row, t][:, None] * (update - torch.einsum("hk,hkv->hv", k_t, state))
            state = state + k_t[:, :, None] * update[:, None, :]
            out[row, t] = torch.einsum("hk,hkv->hv", q_t * scale, state)
    return out


def _chunk_core(q, k, w, u, gates, setup):
    """fla's chunk form on chunk-local gates, with each chunk's entry state, next state and ``u - w @ S`` kept."""
    group = u.shape[2] // q.shape[2]
    out, chunks = q.new_zeros(*u.shape), []
    for row, start, end in setup["segments"]:
        state = q.new_zeros(u.shape[2], q.shape[-1], u.shape[-1])
        for first in range(start, end, setup["chunk_size"]):
            span = slice(first, min(first + setup["chunk_size"], end))
            q_c, k_c = (x[row, span].repeat_interleave(group, 1).transpose(0, 1) for x in (q, k))
            g_c = gates[row, span].T
            value = u[row, span].transpose(0, 1)
            if w is not None:
                value = value - w[row, span].transpose(0, 1) @ state
            decay = torch.exp(g_c[:, :, None] - g_c[:, None, :]).tril()
            scores = (q_c @ k_c.transpose(-1, -2)) * decay
            out[row, span] = (setup["scale"] * ((q_c * g_c.exp()[..., None]) @ state + scores @ value)).transpose(0, 1)
            following = g_c[:, -1].exp()[:, None, None] * state
            following = following + (k_c * (g_c[:, -1:] - g_c).exp()[..., None]).transpose(-1, -2) @ value
            chunks.append({"state": state, "next": following, "value": value, "row": row, "span": span})
            state = following
    return out, chunks


class _ChunkCore(torch.autograd.Function):
    """The chunk form whose backward takes ``dh`` and ``dv`` from autograd of its recompute and hands ``q``, ``k``,
    ``w`` and the gates to ``chunk_bwd_dqkwg_torch`` in fla's conventions: log2 gates, ``h[c]`` the state entering
    chunk ``c``, ``dh[c]`` the gradient of the state leaving it."""

    @staticmethod
    def forward(ctx, q, k, w, u, gates, setup):
        ctx.save_for_backward(q, k, w, u, gates)
        ctx.setup = setup
        return _chunk_core(q, k, w, u, gates, setup)[0]

    @staticmethod
    def backward(ctx, grad_out):
        setup = ctx.setup
        with torch.enable_grad():
            leaves = [None if t is None else t.detach().requires_grad_() for t in ctx.saved_tensors]
            out, chunks = _chunk_core(*leaves, setup)
            nodes = [c["next"] for c in chunks] + [c["value"] for c in chunks]
            grads = torch.autograd.grad((out * grad_out).sum(), nodes, allow_unused=True)
        q, k, w, u, gates = ctx.saved_tensors
        value, d_value = torch.zeros_like(u), torch.zeros_like(u)
        for chunk, grad in zip(chunks, grads[len(chunks) :], strict=True):
            value[chunk["row"], chunk["span"]] = chunk["value"].detach().transpose(0, 1)
            d_value[chunk["row"], chunk["span"]] = grad.transpose(0, 1)
        states = torch.stack([c["state"].detach() for c in chunks])
        state_grads = torch.stack(
            [
                torch.zeros_like(c["state"]) if grad is None else grad
                for c, grad in zip(chunks, grads[: len(chunks)], strict=True)
            ]
        )
        if setup["state_v_first"]:
            states, state_grads = states.transpose(-1, -2), state_grads.transpose(-1, -2)
        rows = 1 if setup["cu_seqlens"] is not None else q.shape[0]
        dq, dk, dw, dg = chunk_bwd_dqkwg_torch(
            q=q,
            k=k,
            v=value,
            do=grad_out,
            h=states.view(rows, -1, *states.shape[1:]),
            dh=state_grads.view(rows, -1, *states.shape[1:]),
            w=w,
            g=gates / math.log(2),
            dv=None if w is None else d_value,
            scale=setup["scale"],
            state_v_first=setup["state_v_first"],
            cu_seqlens=setup["cu_seqlens"],
            chunk_size=setup["chunk_size"],
        )
        return dq, dk, dw, d_value, dg, None


def _wy(k, v, beta, gates, spans, group):
    """fla's WY form per chunk: ``w = A (K e^G)``, ``u = A V``, ``A = (I + tril(diag(b) K K^T e^{G_i - G_j}, -1))^-1
    diag(b)``."""
    w, u = k.new_zeros(*k.shape[:2], v.shape[2], k.shape[-1]), torch.zeros_like(v)
    for row, span in spans:
        k_c = k[row, span].repeat_interleave(group, 1).transpose(0, 1)
        beta_c, g_c = beta[row, span].T, gates[row, span].T
        length = k_c.shape[1]
        strict = torch.ones(length, length, dtype=torch.bool).tril(-1)
        decay = torch.exp(torch.where(strict, g_c[:, :, None] - g_c[:, None, :], -math.inf))
        lower = beta_c[:, :, None] * (k_c @ k_c.transpose(-1, -2)) * decay
        a = torch.linalg.solve_triangular(
            torch.eye(length, dtype=k.dtype) + lower, torch.diag_embed(beta_c), upper=False
        )
        w[row, span] = (a @ (k_c * g_c.exp()[..., None])).transpose(0, 1)
        u[row, span] = (a @ v[row, span].transpose(0, 1)).transpose(0, 1)
    return w, u


def _chunked(q, k, v, beta, g, setup, simple):
    spans = [
        (row, slice(first, min(first + setup["chunk_size"], end)))
        for row, start, end in setup["segments"]
        for first in range(start, end, setup["chunk_size"])
    ]
    gates = torch.zeros_like(g)
    for row, span in spans:
        gates[row, span] = g[row, span].cumsum(0)
    if simple:
        return _ChunkCore.apply(q, k, None, v, gates, setup)
    w, u = _wy(k, v, beta, gates, spans, v.shape[2] // q.shape[2])
    return _ChunkCore.apply(q, k, w, u, gates, setup)


@pytest.mark.parametrize(
    ("batch", "length", "heads", "value_heads", "bounds", "state_v_first", "simple"),
    [
        (2, 75, 1, 2, None, False, False),
        (1, 140, 2, 4, (0, 5, 5, 70, 71, 140), True, False),
        (1, 100, 2, 2, (0, 40, 100), False, True),
    ],
    ids=["gated_dense_partial_chunk_grouped", "gated_packed_empty_segment_v_first", "simple_gla_packed"],
)
def test_gradients_match_the_token_by_token_rule(batch, length, heads, value_heads, bounds, state_v_first, simple):
    """Pins fla's conventions the chunk-form tests assume, through WY and the chunk core to autograd of the rule."""
    gen = torch.Generator().manual_seed(length + value_heads)
    rand = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64)  # noqa: E731
    leaves = {
        "q": F.normalize(rand(batch, length, heads, 16), dim=-1),
        "k": F.normalize(rand(batch, length, heads, 16), dim=-1),
        "v": rand(batch, length, value_heads, 8),
        "beta": torch.rand(batch, length, value_heads, generator=gen, dtype=torch.float64),
        "g": -F.softplus(rand(batch, length, value_heads)),
    }
    grad_out = rand(batch, length, value_heads, 8)
    segments = (
        [(row, 0, length) for row in range(batch)]
        if bounds is None
        else [(0, start, end) for start, end in zip(bounds[:-1], bounds[1:], strict=True)]
    )
    setup = {
        "scale": 16**-0.5,
        "segments": segments,
        "chunk_size": 32,
        "state_v_first": state_v_first,
        "cu_seqlens": None if bounds is None else torch.tensor(bounds),
    }

    def gradients(forward) -> dict:
        inputs = {name: tensor.clone().requires_grad_() for name, tensor in leaves.items()}
        (forward(**inputs) * grad_out).sum().backward()
        return {name: tensor.grad for name, tensor in inputs.items() if tensor.grad is not None}

    reference = gradients(lambda q, k, v, beta, g: _recurrence(q, k, v, beta, g, setup["scale"], segments, simple))
    got = gradients(lambda q, k, v, beta, g: _chunked(q, k, v, beta, g, setup, simple))
    assert set(got) == set(reference)
    for name, expected in reference.items():
        torch.testing.assert_close(got[name], expected, rtol=1e-10, atol=1e-10, msg=lambda m, n=name: f"d{n}: {m}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
