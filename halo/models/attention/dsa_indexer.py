"""GLM-5 Next's DSA key selection on a padded batch, scored a bounded number of one row's queries at a time. Upstream
scores every query against every key group in one call: at the release's sizes three ``[B, S, heads, S / pool]``
tensors of 96 bytes a squared token outside autocast (an SFT step runs none), 48 under bf16 autocast, and past one row
a 128-byte broadcast copy of the group keys, which pass the rest of the step's memory near 32k tokens."""

import torch
import torch.nn.functional as F
from transformers.models.glm5_next import modeling_glm5_next

from halo.models.attention import tree_sparse
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

_stock_forward = modeling_glm5_next.Glm5NextTextIndexer.forward


@torch.no_grad()
def select_keys_in_query_chunks(
    indexer, hidden_states: torch.Tensor, q_resid: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """The stock indexer's ``[B, S, index_topk (+ index_kpool - 1)]`` int32 key rows (``-1`` pads) of a forward with
    no cache, through the same projections, groups, selection and tail. ``attention_mask`` holds the right-aligned
    ``[B, S + 1]`` cumulative valid-token counts the model passes the indexer."""
    batch_size, seq_len, _ = hidden_states.shape
    group_size = indexer.index_kpool
    query = indexer.wq_b(q_resid).view(batch_size, seq_len, indexer.n_heads, indexer.head_dim)
    key = indexer.k_norm(indexer.wk(hidden_states))
    gates = F.linear(hidden_states, indexer.index_kpool_compress_gate)
    groups, _ = modeling_glm5_next.prepare_compression_groups(
        torch.cat((key, gates), dim=-1), attention_mask, group_size=group_size
    )
    group_keys, group_gates = groups.split(indexer.head_dim, dim=-1)
    pooling = (group_gates.float() + indexer.index_kpool_compress_ape.float()).softmax(dim=2)
    group_keys = (pooling.to(group_keys.dtype) * group_keys).sum(dim=2)
    group_keys = group_keys.transpose(-1, -2).float().unsqueeze(1)
    weights = indexer.weights_proj(hidden_states.to(indexer.weights_proj.weight.dtype)).float() * indexer.n_heads**-0.5

    # One row a call: rows scored together broadcast the group keys to a [rows, queries, head_dim, groups] copy,
    # head_dim / heads times the scores.
    chunk = max(1, tree_sparse.INDEXER_SCORES_PER_CALL // (indexer.n_heads * group_keys.shape[-1]))
    rows = []
    for row in range(batch_size):
        # A one-row batch dim keeps upstream's per-query products: a squeezed one folds into a single wide matmul.
        one = slice(row, row + 1)
        row_keys = []
        for start in range(0, seq_len, chunk):
            stop = min(start + chunk, seq_len)
            scores = torch.matmul(query[one, start:stop].float(), group_keys[one]).mul_(indexer.softmax_scale).relu_()
            scores = torch.matmul(weights[one, start:stop].unsqueeze(-2), scores).squeeze(-2)
            # The selection reads the counts right-aligned to its queries: cut them at the chunk's last one.
            counts = attention_mask[one, : attention_mask.shape[-1] - seq_len + stop]
            keys = modeling_glm5_next.select_compression_indices(
                scores, counts, indexer.index_topk, group_size, include_tail=indexer.index_kpool_always_select_tail
            )
            row_keys.append(keys)
        rows.append(torch.cat(row_keys, dim=1))
    return torch.cat(rows)


@takes_legacy_cache_names
def _forward(indexer, hidden_states, q_resid, attention_mask, cache=None, **kwargs):
    """A cache holds keys of earlier calls, and a packed row's one-dimensional counts start each document at a jump
    that a chunk of queries past it would not see: upstream's forward keeps both."""
    if cache is not None or attention_mask.ndim != 2:
        return _stock_forward(indexer, hidden_states, q_resid, attention_mask, cache, **kwargs)
    return select_keys_in_query_chunks(indexer, hidden_states, q_resid, attention_mask)


def patch_glm5_next_indexer() -> None:
    """Idempotent."""
    verify_upstream_parameters(
        _stock_forward, ("self", "hidden_states", "q_resid", "attention_mask", "cache", "kwargs"), "_forward"
    )
    patch_layer_forward(modeling_glm5_next.Glm5NextTextIndexer, _forward)
