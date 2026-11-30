"""Stand-ins for attention kernel tests: a decoder attention module for a test calling an attention function directly,
as ``sdpa_flex_sliding`` hands FlexAttention only the call a module declares, so a bare ``nn.Module`` would send every
call to SDPA; and FA4's module, recording what its JIT cache would compile."""

from __future__ import annotations

import os
import sys
import types
from functools import partial
from typing import NamedTuple

import torch
from transformers import modeling_flash_attention_utils as flash_utils

from halo.models.attention.backend_setup import FA4_BWD_PACK_GQA_ENV


def causal_attention(
    heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 64,
    scaling: float | None = 1.0,
    sliding_window: int | None = None,
) -> torch.nn.Module:
    """A causal attention module declaring heads, width, ``scaling`` and ``sliding_window`` (None on a full layer)."""
    module = torch.nn.Module()
    module.is_causal = True
    module.num_heads = heads
    module.num_key_value_groups = heads // kv_heads
    module.head_dim = head_dim
    module.scaling = scaling
    module.sliding_window = sliding_window
    return module


# The transformers module globals the flash path caches the bound kernel and its kwarg map in.
_FLASH_CACHE_GLOBALS = (
    "_loaded_implementation",
    "_flash_fn",
    "_flash_varlen_fn",
    "_flash_with_kvcache_fn",
    "_pad_fn",
    "_unpad_fn",
    "_process_flash_kwargs_fn",
    "_process_with_kvcache_kwargs_fn",
)


class KernelKey(NamedTuple):
    """The call arguments FA4's compile key reads, for a forward kernel or the backward one."""

    dtype: torch.dtype
    qk_dim: int
    v_dim: int
    head_ratio: int
    causal: bool
    window: bool
    varlen: bool
    sink: bool
    softcap: bool
    lse: bool  # FA4's forward allocates the log-sum-exp only when its inputs require grad
    backward: bool
    deterministic: bool  # read by the backward's key alone
    # Read by the backward's key alone: a backward that packs the query heads of each KV head keys on the KV head count
    # (FA4's preprocess), one that does not on 0; the preprocess on whether the LSE took a gradient; the kernel on
    # whether the longest row fits one 128-row tile.
    packed_kv_heads: int
    dlse: bool
    single_block: bool


# The stub packs a backward of this many query rows or more, a shape the warm-up's rows stay below; FA4's heuristic
# weighs batch, heads, lengths and SM count.
PACKED_ROWS = 2048


class _RecordedBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, lse, record):
        ctx.record = record
        ctx.set_materialize_grads(False)
        return q * 1.0, lse.clone()

    @staticmethod
    def backward(ctx, grad, grad_lse):
        ctx.record(dlse=grad_lse is not None)
        return grad, None, None, None, None


class CompileCountingCute(types.ModuleType):
    """Compiles once per key, as FA4's JIT cache does, and raises on a varlen call with a softcap once recorded."""

    def __init__(self):
        super().__init__("flash_attn.cute")
        self.compiled: set[tuple] = set()
        self.calls: list[tuple] = []

        def flash_attn_func(
            q,
            k,
            v,
            softmax_scale=None,
            causal=False,
            window_size=(None, None),
            learnable_sink=None,
            softcap=0.0,
            deterministic=False,
            return_lse=False,
        ):
            return self._run(
                q,
                k,
                v,
                causal,
                window_size,
                learnable_sink,
                softcap,
                varlen=False,
                deterministic=deterministic,
                return_lse=return_lse,
                max_rows=q.shape[-3],
            )

        def flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            max_seqlen_q=None,
            max_seqlen_k=None,
            softmax_scale=None,
            causal=False,
            window_size=(None, None),
            learnable_sink=None,
            softcap=0.0,
            deterministic=False,
            return_lse=False,
        ):
            varlen = cu_seqlens_q is not None
            return self._run(
                q,
                k,
                v,
                causal,
                window_size,
                learnable_sink,
                softcap,
                varlen=varlen,
                deterministic=deterministic,
                return_lse=return_lse,
                max_rows=max_seqlen_q if varlen else q.shape[-3],
            )

        self.flash_attn_func = flash_attn_func
        self.flash_attn_varlen_func = flash_attn_varlen_func

    def _run(
        self, q, k, v, causal, window_size, learnable_sink, softcap, *, varlen, deterministic, return_lse, max_rows
    ):
        grad = any(t is not None and t.requires_grad for t in (q, k, v, learnable_sink))
        key = KernelKey(
            q.dtype,
            q.shape[-1],
            v.shape[-1],
            q.shape[-2] // k.shape[-2],
            causal,
            window_size[0] is not None and window_size[0] >= 0,  # FA4 reads (-1, -1) as no window
            varlen,
            learnable_sink is not None,
            bool(softcap),
            lse=grad or return_lse,
            backward=False,
            deterministic=False,
            packed_kv_heads=0,
            dlse=False,
            single_block=False,
        )
        self.calls.append(key)
        if varlen and softcap:
            raise AssertionError("an FA4 varlen call with a softcap, which stays off those kernels")
        self.compiled.add(key)
        # [heads, tokens] beside a varlen output, [batch, heads, seq] beside a dense one.
        lse = torch.zeros(q.shape[-2::-1] if varlen else (q.shape[0], q.shape[2], q.shape[1]))
        if not grad:
            return (q * 1.0, lse) if return_lse else q * 1.0
        # A 128-row query tile holding whole groups, no sink, and not the head_dim-256 backward, which never packs.
        packable = key.head_ratio > 1 and 128 % key.head_ratio == 0 and not key.sink and key.qk_dim != 256
        # FA4 specializes on one block only for a host-int bound.
        single_block = not torch.is_tensor(max_rows) and max_rows <= 128
        backward_key = key._replace(backward=True, deterministic=deterministic, single_block=single_block)
        rows = q.shape[:-2].numel() if packable else 0
        record = partial(self._dispatch_backward, backward_key, rows, k.shape[-2])
        out, lse = _RecordedBackward.apply(q, k, v, lse, record)
        return (out, lse) if return_lse else out

    def _dispatch_backward(self, key: KernelKey, packable_rows: int, kv_heads: int, *, dlse: bool) -> None:
        """FA4 reads its packing override at each backward call."""
        override = os.environ.get(FA4_BWD_PACK_GQA_ENV)
        packed = packable_rows >= PACKED_ROWS if override in (None, "", "auto") else override == "1"
        key = key._replace(packed_kv_heads=kv_heads if packable_rows and packed else 0, dlse=dlse)
        self.calls.append(key)
        self.compiled.add(key)


def install_compile_counting_cute(monkeypatch) -> CompileCountingCute:
    """In place of ``flash_attn.cute``, with transformers' cached kernel dropped for the test."""
    fake = CompileCountingCute()
    monkeypatch.setitem(sys.modules, "flash_attn.cute", fake)
    # ``import flash_attn.cute as cute`` reads the package attribute first, which an earlier real import has set.
    if "flash_attn" in sys.modules:
        monkeypatch.setattr(sys.modules["flash_attn"], "cute", fake, raising=False)
    monkeypatch.delenv(FA4_BWD_PACK_GQA_ENV, raising=False)
    for name in _FLASH_CACHE_GLOBALS:
        monkeypatch.setattr(flash_utils, name, getattr(flash_utils, name))
    flash_utils._loaded_implementation = None
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    return fake
