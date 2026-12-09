"""Document boundaries of a ``qwen4_exp`` training row (``seq_idx``) and the per-layer embedding computed within them,
so each packed document computes what it would alone. Uncached rows only."""

import math

import torch
import torch.nn.functional as F
import transformers.models.qwen4_exp.modeling_qwen4_exp as qwen4_exp_modeling
from torch import nn

from halo.models.segment_markers import document_boundaries, document_starts


def reject_unmarked_documents(position_ids: torch.Tensor | None, seq_idx: torch.Tensor | None) -> None:
    """The QSA indexer, the PLE n-gram history and its conv read documents from ``seq_idx`` alone."""
    if position_ids is None and seq_idx is None:
        return
    reference = seq_idx if seq_idx is not None else position_ids
    batch, length = reference.shape
    restarts = torch.zeros(batch, length, dtype=torch.bool, device=reference.device)
    if position_ids is not None:
        restarts[:, 1:] = position_ids[:, 1:] == 0
    if seq_idx is None:
        if bool(restarts.any()):
            raise ValueError(
                "A qwen4_exp row whose position_ids restart at 0 (a packed row) arrived without seq_idx: its QSA "
                "indexer, PLE n-gram history and PLE conv would read across the documents. The packing collators "
                "emit seq_idx for this family (segment_markers_for); pass it with every packed row."
            )
        return
    starts = document_boundaries(seq_idx, batch, length, reference.device)
    starts[:, :1] = False
    if not torch.equal(starts, restarts):
        raise ValueError(
            "seq_idx marks different documents than the position_ids restarts of the same row: build it with "
            "segment_marker_kwargs from the row's own position_ids."
        )


def document_ngram_ids(embedding: nn.Module, token_ids: torch.Tensor, seq_idx: torch.Tensor | None) -> torch.Tensor:
    """The ``[batch, length, ngram_heads]`` hashed table rows of ``token_ids``, the history reset at every eos and at
    every ``seq_idx`` document start, which may mark only the last tokens."""
    token_ids = token_ids.long()
    shifted = [
        embedding._shift_right_ignore_eos(token_ids, shift, seq_idx=seq_idx) for shift in range(embedding.ngram_size)
    ]
    multipliers = embedding.layer_multipliers
    blocks = []
    for ngram in range(2, embedding.ngram_size + 1):
        heads = slice((ngram - 2) * embedding.heads_per_ngram, (ngram - 1) * embedding.heads_per_ngram)
        mixed = shifted[0] * multipliers[0]
        for position in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[position] * multipliers[position])
        ngram_ids = torch.remainder(mixed.unsqueeze(-1), embedding.ngram_heads_vocab_sizes[heads].view(1, 1, -1))
        blocks.append(ngram_ids + embedding.ngram_heads_offsets[heads].view(1, 1, -1))
    return torch.cat(blocks, dim=-1)


def document_short_conv(conv: nn.Module, hidden_states: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
    """``silu`` of the PLE conv, every tap reaching before its document start reading zero. One multiply-add per tap,
    accumulated in fp32, over a view of the left-padded states keeps the backward to one padded copy and off cuDNN."""
    if (
        not isinstance(conv, nn.Conv1d)
        or conv.bias is not None
        or conv.stride != (1,)
        or conv.padding != (0,)
        or not conv.in_channels == conv.out_channels == conv.groups
    ):
        raise TypeError(
            f"The document-aware PLE conv reads the weights of an unbiased, stride-1, unpadded depthwise nn.Conv1d "
            f"directly, got {conv!r}; an adapter on the PLE conv1d would be bypassed. Leave it out of "
            f"lora_target_modules."
        )
    length = hidden_states.shape[1]
    kernel, dilation = conv.kernel_size[0], conv.dilation[0]
    reach = (kernel - 1) * dilation
    padded = F.pad(hidden_states, (0, 0, reach, 0))
    offsets = torch.arange(length, device=hidden_states.device) - starts
    weight = conv.weight[:, 0, :]
    out = None
    for tap in range(kernel):
        lag = reach - tap * dilation
        term = padded[:, reach - lag : reach - lag + length] * weight[:, tap]
        if lag:
            term = term * (offsets >= lag).unsqueeze(-1).to(term.dtype)
        out = term.float() if out is None else out + term.float()
    return F.silu(out.to(hidden_states.dtype))


def ple_gate_logits(key_normed: torch.Tensor, query_normed: torch.Tensor, hidden_size: int) -> torch.Tensor:
    """Each hyper-connection stream's key-query logit, ``[..., hc_count, 1]``, whose signed square root gates the PLE
    value. That root's slope, 0.5/sqrt|logit|, is unbounded at zero: a logit within bf16 rounding of zero weighs its
    pair's gradient by a factor bf16 cannot resolve."""
    return (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(hidden_size)


def ple_gate(logits: torch.Tensor) -> torch.Tensor:
    """The signed square root of :func:`ple_gate_logits` that gates the PLE value."""
    return logits.abs().clamp_min(1e-6).sqrt() * logits.sign()


def document_ple_forward(
    ple: nn.Module,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    seq_idx: torch.Tensor | None,
    conv_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """``Qwen4ExpTextPLELayer.forward`` for an uncached row, its conv kept inside each document: on CUDA transformers'
    own conv raises on a packed row, as causal-conv1d takes no dilation."""
    batch, length = input_ids.shape
    starts = document_starts(seq_idx, batch, length, input_ids.device)
    embeddings = ple.ple_embedding(input_ids, None, seq_idx=seq_idx)
    streams = (ple.hc_count, ple.hidden_size)
    key_normed = ple.norm_key(ple.key_proj(embeddings)).unflatten(-1, streams)
    value = ple.value_proj(embeddings)
    query_normed = ple.norm_query(hidden_states).unflatten(-1, streams)
    gate = ple_gate(ple_gate_logits(key_normed, query_normed, ple.hidden_size))
    gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
    gated_value_normed = ple.norm_conv(gated_value.flatten(-2))
    gated_value = gated_value.flatten(-2)
    if conv_mask is not None:
        gated_value = qwen4_exp_modeling.apply_mask_to_padding_states(gated_value, conv_mask)
        gated_value_normed = qwen4_exp_modeling.apply_mask_to_padding_states(gated_value_normed, conv_mask)
    return gated_value + document_short_conv(ple.conv1d, gated_value_normed, starts)
