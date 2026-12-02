"""The gated chunk backward of fla's delta rule (``chunk_bwd_dqkwg`` with a per-token gate) in torch, registered as an
fla backend for exactly the calls fla refuses to run on its Triton kernel: SM90 under a Triton in [3.4.0, 3.7.1), whose
Hopper codegen corrupts the kernel's ``dk`` and ``dg`` (fla #640). fla's TileLang backend, where it accepts the call,
runs first; anywhere else fla's Triton kernel runs."""

import torch
from fla.backends import BaseBackend, register
from fla.ops.common import chunk_o as fla_chunk_o
from fla.ops.common.backends.tilelang import CommonTileLangBackend

# Chunks per slice: bounds the fp32 transients (per value head, two [K, V] states and four [BT, K|V] tiles a chunk).
_CHUNKS_PER_SLICE = 64


def uses_torch_gated_backward() -> bool:
    """Whether fla refuses its Triton kernel for a gated ``chunk_bwd_dqkwg`` in this process, read off the flags its own
    check reads: fla evaluates them once at import, on device 0."""
    return fla_chunk_o.IS_NVIDIA_HOPPER and fla_chunk_o.TRITON_ABOVE_3_4_0 and not fla_chunk_o.TRITON_ABOVE_3_7_1


def _chunk_layout(
    batch: int,
    length: int,
    chunk_size: int,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(token index into the flattened ``[B * T]`` rows, validity), each ``[chunks, BT]``, chunks in fla's state
    order: row-major over (batch, chunk), or ``chunk_indices`` order over the ``cu_seqlens`` segments."""
    offsets = torch.arange(chunk_size, device=device)
    if cu_seqlens is None:
        starts = torch.arange(0, length, chunk_size, device=device)
        rows = torch.arange(batch, device=device)[:, None] * length + starts[None, :]
        ends = (rows - starts[None, :] + length).flatten()
        starts = rows.flatten()
    else:
        if chunk_indices is None:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            counts = (lengths + chunk_size - 1) // chunk_size
            segments = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
            first = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
            chunk_indices = torch.stack((segments, torch.arange(len(segments), device=device) - first), dim=1)
        segment, chunk = chunk_indices[:, 0].long(), chunk_indices[:, 1].long()
        starts = cu_seqlens[segment].long() + chunk * chunk_size
        ends = cu_seqlens[segment + 1].long()
    index = starts[:, None] + offsets[None, :]
    valid = index < ends[:, None]
    return index.clamp(max=batch * length - 1), valid


def chunk_bwd_dqkwg_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """fla's gated ``chunk_bwd_kernel_dqkwg`` in torch: returns ``(dq, dk, dw, dg)`` as fla's ``chunk_bwd_dqkwg`` does,
    with the kernel's casts (``h`` to the input dtype in its matmuls, the intra-chunk score gradient to ``k``'s dtype)
    and fp32 accumulation (the input's precision when wider), with autocast off as in the kernel. Raises without ``g``
    or with ``g_gamma``, which the verifier leaves to fla."""
    if g is None or g_gamma is not None:
        raise ValueError("chunk_bwd_dqkwg_torch implements the per-token gate only: g set, g_gamma None")
    batch, length, heads, key_dim = k.shape
    value_heads = v.shape[2]
    group = value_heads // heads
    scale = key_dim**-0.5 if scale is None else scale
    index, valid = _chunk_layout(batch, length, chunk_size, cu_seqlens, chunk_indices, q.device)
    states = h.reshape(-1, value_heads, *h.shape[-2:])
    state_grads = dh.reshape(-1, value_heads, *dh.shape[-2:])

    dq = q.new_zeros(batch * length, value_heads, key_dim)
    dk = k.new_zeros(batch * length, value_heads, key_dim)
    dw = None if w is None else w.new_zeros(batch * length, value_heads, key_dim)
    dg = torch.zeros(batch * length, value_heads, dtype=torch.promote_types(g.dtype, torch.float32), device=g.device)
    flat = {
        "q": q.reshape(batch * length, heads, key_dim),
        "k": k.reshape(batch * length, heads, key_dim),
        "v": v.reshape(batch * length, value_heads, -1),
        "do": do.reshape(batch * length, value_heads, -1),
        "g": g.reshape(batch * length, value_heads),
    }
    if dv is not None:
        flat["dv"] = dv.reshape(batch * length, value_heads, -1)

    # fla's backward restores the forward's autocast, which would round every matmul below to its dtype.
    with torch.autocast(q.device.type, enabled=False):
        for start in range(0, index.shape[0], _CHUNKS_PER_SLICE):
            rows, mask = index[start : start + _CHUNKS_PER_SLICE], valid[start : start + _CHUNKS_PER_SLICE]
            result = _chunk_bwd_slice(
                flat,
                states[start : start + _CHUNKS_PER_SLICE],
                state_grads[start : start + _CHUNKS_PER_SLICE],
                rows,
                mask,
                group,
                scale,
                state_v_first,
                torch.promote_types(q.dtype, torch.float32),
            )
            targets = rows[mask]
            dq[targets] = result["dq"][mask].to(dq.dtype)
            dk[targets] = result["dk"][mask].to(dk.dtype)
            dg[targets] = result["dg"][mask]
            if dw is not None:
                dw[targets] = result["dw"][mask].to(dw.dtype)

        dq = dq.view(batch, length, value_heads, key_dim)
        dk = dk.view(batch, length, value_heads, key_dim)
        if group != 1:
            dq = dq.view(batch, length, heads, group, key_dim).sum(3)
            dk = dk.view(batch, length, heads, group, key_dim).sum(3)
    return dq, dk, None if dw is None else dw.view_as(w), dg.view_as(g)


def _chunk_bwd_slice(flat, states, state_grads, rows, mask, group, scale, state_v_first, compute) -> dict:
    """One slice of chunks, computed ``[chunks, HV, BT, ...]`` in ``compute`` (fp32 or wider) and returned
    ``[chunks, BT, HV, ...]``; rows past a chunk's end are zero."""

    def gather(name: str, repeat: int = 1, cast: torch.dtype | None = None) -> torch.Tensor:
        tiles = flat[name][rows]
        tiles = tiles.masked_fill(~mask.view(*mask.shape, *([1] * (tiles.dim() - 2))), 0)
        if cast is not None:
            tiles = tiles.to(cast)
        return tiles.repeat_interleave(repeat, dim=2).transpose(1, 2).to(compute)

    def transposed_state(state: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """``[chunks, HV, V, K]`` rounded to ``dtype``, as the kernel casts a state before each matmul."""
        return (state if state_v_first else state.transpose(-1, -2)).to(dtype).to(compute)

    q, k = gather("q", group), gather("k", group)
    v, do, g = gather("v"), gather("do"), gather("g")
    value_dtype, k_dtype = flat["v"].dtype, flat["k"].dtype
    last = (mask.sum(1) - 1).view(-1, 1, 1).expand(-1, g.shape[1], 1)
    g_last = g.gather(2, last)

    dg_last = (states.to(compute) * state_grads.to(compute)).sum((-2, -1)) * torch.exp2(g_last.squeeze(2))
    dq = do @ transposed_state(states, flat["do"].dtype) * torch.exp2(g)[..., None] * scale
    dk = v @ transposed_state(state_grads, value_dtype) * torch.exp2(g_last - g)[..., None]
    dg_last = dg_last + (dk * k).sum((-2, -1))

    causal = torch.ones(mask.shape[1], mask.shape[1], dtype=torch.bool, device=mask.device).tril()
    # Validity too: a padding row's zeroed gate against a strongly decayed one overflows exp2.
    scores_mask = causal & mask[:, None, :, None] & mask[:, None, None, :]
    scores = do @ v.transpose(-1, -2)
    scores = torch.where(scores_mask, scores * torch.exp2(g[..., :, None] - g[..., None, :]), 0) * scale
    scores = scores.to(k_dtype).to(compute)
    dq = dq + scores @ k
    dk = dk + scores.transpose(-1, -2) @ q

    dg = ((dq * q).sum(-1) - (dk * k).sum(-1)).scatter_add(2, last, dg_last[..., None])
    result = {"dq": dq.transpose(1, 2), "dk": dk.transpose(1, 2), "dg": dg.transpose(1, 2)}
    if "dv" in flat:
        dv = gather("dv", cast=value_dtype)
        result["dw"] = -(dv @ transposed_state(states, value_dtype)).transpose(1, 2)
    return result


class TorchGatedBackwardBackend(BaseBackend):
    """fla backend for ``chunk_bwd_dqkwg``: the torch implementation, after fla's TileLang backend in priority."""

    backend_type = "halo_torch"
    priority = CommonTileLangBackend.priority + 1

    def chunk_bwd_dqkwg_verifier(self, q, k, v, do, h, dh, w=None, g=None, g_gamma=None, **kwargs):
        """Accepts the gated calls fla refuses, by fla's flags (device 0); a call with ``g_gamma`` too stays fla's."""
        if g is None or g_gamma is not None:
            return False, "the torch backward covers the per-token gate only"
        if not uses_torch_gated_backward():
            return False, "fla runs its Triton kernel on this device and Triton release"
        return True, None

    chunk_bwd_dqkwg = staticmethod(chunk_bwd_dqkwg_torch)


def register_torch_gated_backward() -> None:
    """Idempotent: fla's ``common`` registry keys a backend by its type."""
    register("common")(TorchGatedBackwardBackend)
