"""Mistral 4's router scoring in fp32, as the EP layer, vLLM and SGLang score. transformers 5.26 takes the softmax in the
dtype of the logits, bf16 in training, where scores tie and the top-k picks other experts."""

import torch
import torch.nn.functional as F
from transformers.models.mistral4 import modeling_mistral4

from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream forward with the logits upcast after the matmul, which the engines run in bf16 too."""
    router_logits = F.linear(hidden_states.view(-1, self.hidden_dim), self.weight)
    scores = router_logits.float().softmax(-1)
    grouped = scores.view(-1, self.num_group, self.num_experts // self.num_group)
    group_scores = grouped.topk(2, dim=-1)[0].sum(dim=-1)
    group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1).bool()
    selection = grouped.masked_fill(~group_mask.unsqueeze(-1), 0.0).view(-1, self.num_experts)
    indices = torch.topk(selection, k=self.top_k, dim=-1, sorted=False)[1]
    weights = scores.gather(1, indices)
    if self.norm_topk_prob:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return router_logits, weights * self.routed_scaling_factor, indices


def apply_mistral4_patches() -> None:
    """Idempotent."""
    router = modeling_mistral4.Mistral4TopkRouter
    if router.forward is _router_forward:
        return
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    patch_layer_forward(router, _router_forward)
