#!/usr/bin/env python
"""Byte-budgeted ``chunk_mem_const`` sizing for Halo's two Liger FLCE call sites: post-rounding chunk bounds
within Halo's 512 MiB logits budget, fp32 parity with ``logit_chunk_rows``, and caller override preservation."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from halo.kernels.logprobs import LOGIT_CHUNK_ELEMENTS, logit_chunk_rows
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import (
    build_lce_forward,
    fused_head_ce_sum,
    resolve_flce_chunk_mem_const,
)
from halo.models.head_transform import HeadTransform

BUDGET_BYTES = LOGIT_CHUNK_ELEMENTS * torch.float32.itemsize


def _liger_chunk_rows(tokens: int, hidden_size: int, vocab_size: int, chunk_mem_const: int) -> int:
    """Exact integer mirror of ``liger_kernel.ops.fused_linear_cross_entropy`` chunk sizing."""
    inc_factor = (vocab_size + chunk_mem_const * hidden_size - 1) // (chunk_mem_const * hidden_size)
    raw = (tokens + inc_factor - 1) // inc_factor
    pow2 = 1 if raw <= 1 else 1 << (raw - 1).bit_length()
    return min(pow2, tokens)


@pytest.mark.parametrize(
    ("hidden_size", "vocab_size", "tokens", "c1_chunks", "want_c", "want_rows", "want_chunks"),
    [
        pytest.param(2048, 262272, 16384, 128, 4, 512, 32, id="zaya-16k"),
        pytest.param(2048, 262272, 4096, 128, 18, 512, 8, id="zaya-4k"),
        pytest.param(2048, 154880, 4096, 64, 25, 1024, 4, id="glm4-flash-4k"),
        pytest.param(2688, 131072, 16384, 32, 6, 2048, 8, id="nemotron-h-16k"),
        pytest.param(2688, 131072, 4096, 32, 48, 2048, 2, id="nemotron-h-4k"),
    ],
)
def test_bf16_chunk_budget_matches_expected_halo_shapes(
    hidden_size: int,
    vocab_size: int,
    tokens: int,
    c1_chunks: int,
    want_c: int,
    want_rows: int,
    want_chunks: int,
):
    c1_rows = _liger_chunk_rows(tokens, hidden_size, vocab_size, 1)
    assert (tokens + c1_rows - 1) // c1_rows == c1_chunks

    c_val = resolve_flce_chunk_mem_const(tokens, hidden_size, vocab_size, torch.bfloat16)
    rows = _liger_chunk_rows(tokens, hidden_size, vocab_size, c_val)
    assert c_val == want_c
    assert rows == want_rows
    assert (tokens + rows - 1) // rows == want_chunks
    assert rows * vocab_size * torch.bfloat16.itemsize <= BUDGET_BYTES
    # Next integer chunk_mem_const exceeds the 512 MiB cap after Liger's power-of-two rounding.
    next_rows = _liger_chunk_rows(tokens, hidden_size, vocab_size, c_val + 1)
    assert next_rows * vocab_size * torch.bfloat16.itemsize > BUDGET_BYTES


def test_fp32_row_cap_matches_logit_chunk_rows_and_respects_budget_across_shapes():
    for hidden_size, vocab_size in ((2048, 262272), (2048, 154880), (2688, 131072), (64, 64)):
        for dtype in (torch.bfloat16, torch.float32):
            max_rows = BUDGET_BYTES // (vocab_size * dtype.itemsize)
            if dtype is torch.float32:
                assert max_rows == logit_chunk_rows(vocab_size)
            for tokens in (1, 128, 511, 512, 1000, 1023, 1024, 3000, 8192, 16384, 32768):
                c_val = resolve_flce_chunk_mem_const(tokens, hidden_size, vocab_size, dtype)
                rows = _liger_chunk_rows(tokens, hidden_size, vocab_size, c_val)
                c1_rows = _liger_chunk_rows(tokens, hidden_size, vocab_size, 1)
                assert c_val >= 1
                if tokens <= max_rows:
                    assert rows == tokens
                elif c1_rows > max_rows:
                    assert c_val == 1
                else:
                    assert 1 <= rows <= max_rows
                    assert rows * vocab_size * dtype.itemsize <= BUDGET_BYTES
                    next_rows = _liger_chunk_rows(tokens, hidden_size, vocab_size, c_val + 1)
                    assert next_rows * vocab_size * dtype.itemsize > BUDGET_BYTES


def test_non_positive_and_infeasible_shapes_fall_back_to_one():
    assert resolve_flce_chunk_mem_const(0, 2048, 262272, torch.bfloat16) == 1
    assert resolve_flce_chunk_mem_const(512, 0, 262272, torch.bfloat16) == 1
    assert resolve_flce_chunk_mem_const(512, 2048, 0, torch.bfloat16) == 1
    # Even C = 1 exceeds 512 MiB at 65,536 tokens in fp32 for Zaya; helper returns 1 cleanly.
    assert resolve_flce_chunk_mem_const(65536, 2048, 262272, torch.float32) == 1
    # Even a single row exceeds 512 MiB when vocab_size * dtype.itemsize > BUDGET_BYTES.
    assert resolve_flce_chunk_mem_const(1, 2048, BUDGET_BYTES, torch.bfloat16) == 1
    assert resolve_flce_chunk_mem_const(16, 2048, BUDGET_BYTES, torch.bfloat16) == 1


def test_lce_forward_sizes_chunk_mem_const_and_preserves_caller_override(monkeypatch):
    seen_backbone_kwargs: list[dict] = []
    seen_loss_c: list[int] = []
    seen_unfused_loss_kwargs: list[dict] = []

    class _Backbone(nn.Module):
        def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, **kwargs):
            seen_backbone_kwargs.append(dict(kwargs))
            bsz, seq = input_ids.shape
            hidden = torch.zeros(bsz, seq, 16, dtype=torch.bfloat16)
            return types.SimpleNamespace(
                last_hidden_state=hidden,
                past_key_values=None,
                hidden_states=None,
                attentions=None,
            )

    class _CausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(output_router_logits=False)
            self.model = _Backbone()
            self.lm_head = nn.Linear(16, 4096, bias=False, dtype=torch.bfloat16)

        def loss_function(self, *, logits, labels, shift_labels, vocab_size, **kwargs):
            seen_unfused_loss_kwargs.append(dict(kwargs))
            return torch.zeros((), dtype=torch.float32)

        forward = build_lce_forward()

    def _fake_causal_loss(*, hidden_states, lm_head_weight, labels, shift_labels, hidden_size, **kwargs):
        seen_loss_c.append(kwargs["chunk_mem_const"])
        return (torch.zeros((), dtype=torch.float32), None, torch.ones((), dtype=torch.float32), None)

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _fake_causal_loss)
    monkeypatch.setattr(
        cross_entropy,
        "resolve_head_transform_spec",
        lambda _cls: types.SimpleNamespace(transform=lambda _cfg: HeadTransform()),
    )

    model = _CausalLM().train()
    input_ids = torch.zeros(2, 64, dtype=torch.long)
    labels = torch.zeros(2, 64, dtype=torch.long)

    model(input_ids=input_ids, labels=labels)
    model(input_ids=input_ids, labels=labels, chunk_mem_const=7)
    model(input_ids=input_ids, labels=labels, skip_logits=False, chunk_mem_const=7)

    expected = resolve_flce_chunk_mem_const(128, 16, 4096, torch.bfloat16)
    assert seen_loss_c == [expected, 7]
    assert all("chunk_mem_const" not in kw for kw in seen_backbone_kwargs)
    assert seen_unfused_loss_kwargs == [{}]


def test_fused_head_ce_sum_sizes_chunk_mem_const_promotes_bias_dtype_and_preserves_override(monkeypatch):
    seen_c: list[int] = []

    def _fake_flce(hidden, weight, targets, bias, **kwargs):
        seen_c.append(kwargs["chunk_mem_const"])
        return types.SimpleNamespace(loss=torch.zeros((), dtype=torch.float32), predicted_tokens=targets)

    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", _fake_flce)

    # Use meta tensors to test real high-V/H geometry without allocating multi-GB weights.
    head = nn.Linear(2048, 262272, bias=False, device="meta", dtype=torch.bfloat16)
    hidden = torch.empty(16384, 2048, device="meta", dtype=torch.bfloat16)
    targets = torch.empty(16384, device="meta", dtype=torch.long)

    fused_head_ce_sum(head, HeadTransform(), hidden, targets)
    fused_head_ce_sum(head, HeadTransform(), hidden, targets, chunk_mem_const=9)

    # fp32 bias on bf16 hidden states promotes chunk logits to fp32 -> halves the row budget (C=4 -> C=2).
    biased_head = nn.Linear(2048, 262272, bias=True, device="meta", dtype=torch.bfloat16)
    biased_head.bias = nn.Parameter(torch.empty(262272, device="meta", dtype=torch.float32))
    fused_head_ce_sum(biased_head, HeadTransform(), hidden, targets)

    # Vocabulary cut sizes chunk_mem_const from kept_rows (131,072), not head.out_features (262,272).
    fused_head_ce_sum(head, HeadTransform(vocab_size=131072), hidden, targets)

    expected_truncated = resolve_flce_chunk_mem_const(16384, 2048, 131072, torch.bfloat16)
    assert expected_truncated != 4
    assert seen_c == [4, 9, 2, expected_truncated]


def test_cuda_autocast_sizes_chunk_for_effective_logit_dtype(monkeypatch):
    seen_c: list[int] = []

    def _fake_flce(hidden, weight, targets, bias, **kwargs):
        seen_c.append(kwargs["chunk_mem_const"])
        return types.SimpleNamespace(loss=torch.zeros((), dtype=torch.float32), predicted_tokens=targets)

    class _OnGpu(torch.Tensor):
        is_cuda = True

    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", _fake_flce)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type="cuda": device_type == "cuda")
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda _device_type="cuda": torch.bfloat16)

    head = nn.Linear(2048, 262272, bias=False, device="meta", dtype=torch.float32)
    biased_head = nn.Linear(2048, 262272, bias=True, device="meta", dtype=torch.float32)
    targets = torch.empty(16384, device="meta", dtype=torch.long)

    # fp32 hidden on CUDA under bf16 autocast projects to bf16 logits (C = 4), unless an fp32 bias promotes it (C = 2).
    fp32_gpu_hidden = torch.empty(16384, 2048, device="meta", dtype=torch.float32).as_subclass(_OnGpu)
    fused_head_ce_sum(head, HeadTransform(), fp32_gpu_hidden, targets)
    fused_head_ce_sum(biased_head, HeadTransform(), fp32_gpu_hidden, targets)

    # PyTorch CUDA autocast does not downcast fp64 matmuls, so fp64 stays on its 8-byte budget (C = 1).
    fp64_head = nn.Linear(2048, 262272, bias=False, device="meta", dtype=torch.float64)
    fp64_gpu_hidden = torch.empty(16384, 2048, device="meta", dtype=torch.float64).as_subclass(_OnGpu)
    fused_head_ce_sum(fp64_head, HeadTransform(), fp64_gpu_hidden, targets)

    assert seen_c == [4, 2, 1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
