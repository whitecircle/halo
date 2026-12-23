"""Step-3.7's router in fp32, as the release asks (``need_fp32_gate``) and vLLM serves it. transformers 5.26 computes the
logits in the weight's dtype, which the run dtype casts to bf16 (huggingface/transformers#51521 fixes it upstream)."""

import torch
import torch.nn.functional as F
from transformers.models.step3p7 import modeling_step3p7

from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream forward with the input and the weight upcast at use, autocast off so it keeps that dtype."""
    with torch.autocast(hidden_states.device.type, enabled=False):
        router_logits = F.linear(hidden_states.float().reshape(-1, self.hidden_dim), self.weight.float())
    scores = F.sigmoid(router_logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    return router_logits, weights / weights.sum(dim=-1, keepdim=True), indices


def apply_step3p7_patches() -> None:
    """Idempotent."""
    router = modeling_step3p7.Step3p7TopKRouter
    if router.forward is _router_forward:
        return
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    patch_layer_forward(router, _router_forward)
