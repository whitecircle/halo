"""DeepSeek-V4's top-k and hash routers in fp32, as the release computes them and vLLM serves them. transformers 5.26
computes the logits in the weight's dtype, which the run dtype casts to bf16."""

import torch
import torch.nn as nn
from transformers.models.deepseek_v4 import modeling_deepseek_v4

from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.router_precision import fp32_router_logits
from halo.models.upstream.upstream_guard import verify_upstream_parameters


def _combine_weights(router: nn.Module, scores: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    weights = scores.gather(1, indices)
    return weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * router.routed_scaling_factor


def _topk_router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream forward on fp32 logits."""
    logits = fp32_router_logits(self, hidden_states.reshape(-1, self.hidden_dim))
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    return logits, _combine_weights(self, scores, indices), indices


def _hash_router_forward(
    self, hidden_states: torch.Tensor, input_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream forward on fp32 logits, which weigh the experts the table fixes."""
    logits = fp32_router_logits(self, hidden_states.reshape(-1, self.hidden_dim))
    indices = self.tid2eid[input_ids.reshape(-1)].long()
    return logits, _combine_weights(self, self.score_fn(logits), indices), indices


def apply_deepseek_v4_patches() -> None:
    """Idempotent."""
    for router, forward, parameters in (
        (modeling_deepseek_v4.DeepseekV4TopKRouter, _topk_router_forward, ("self", "hidden_states")),
        (modeling_deepseek_v4.DeepseekV4HashRouter, _hash_router_forward, ("self", "hidden_states", "input_ids")),
    ):
        if router.forward is forward:
            continue
        verify_upstream_parameters(router.forward, parameters, forward.__name__)
        patch_layer_forward(router, forward)
