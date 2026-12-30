"""DeepSeek-V4's top-k and hash routers in fp32, as the release computes them and vLLM serves them. transformers 5.26
computes the logits in the weight's dtype, which the run dtype casts to bf16."""

import torch
from transformers.models.deepseek_v4 import modeling_deepseek_v4

from halo.models.router_precision import biased_topk_router_forward, fp32_router_logits, topk_weights
from halo.models.upstream.upstream_guard import patch_upstream_forward


def _hash_router_forward(
    self, hidden_states: torch.Tensor, input_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream forward on fp32 logits, which weigh the experts the table fixes."""
    logits = fp32_router_logits(self, hidden_states.reshape(-1, self.hidden_dim))
    indices = self.tid2eid[input_ids.reshape(-1)].long()
    return logits, topk_weights(self, self.score_fn(logits), indices), indices


def apply_deepseek_v4_patches() -> None:
    """Idempotent."""
    patch_upstream_forward(modeling_deepseek_v4.DeepseekV4TopKRouter, biased_topk_router_forward)
    patch_upstream_forward(modeling_deepseek_v4.DeepseekV4HashRouter, _hash_router_forward)
