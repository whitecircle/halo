"""LFM-2's router scoring in fp32, as the EP layer, vLLM and SGLang score. transformers 5.26 takes the sigmoid in the
dtype of the logits, bf16 in training, where scores tie and the top-k picks other experts, and does not pin the bias the
release stores in fp32, which a gathered save then rounds."""

import torch
import torch.nn.functional as F
from transformers.models.lfm2_moe import modeling_lfm2_moe

from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.moe.family_specs import LFM2
from halo.models.router_precision import ensure_selection_bias_pinned
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# At import, so a load that applies no family patch, as the offline tools' do, reads the pin too.
ensure_selection_bias_pinned(modeling_lfm2_moe.Lfm2MoePreTrainedModel, LFM2)


def _router_forward(
    self, hidden_states: torch.Tensor, expert_bias: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream forward with the logits upcast after the matmul, which the engines run in bf16 too."""
    router_logits = F.linear(hidden_states, self.weight)
    scores = router_logits.float().sigmoid()
    selection = scores + expert_bias if self.use_expert_bias else scores
    indices = torch.topk(selection, k=self.top_k, dim=-1).indices
    weights = scores.gather(-1, indices)
    if self.norm_topk_prob:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)
    return router_logits, weights * self.routed_scaling_factor, indices


def apply_lfm2_patches() -> None:
    """Idempotent."""
    router = modeling_lfm2_moe.Lfm2MoeTopKRouter
    if router.forward is _router_forward:
        return
    verify_upstream_parameters(router.forward, ("self", "hidden_states", "expert_bias"), "_router_forward")
    patch_layer_forward(router, _router_forward)
