"""Step-3.7's router in fp32, as the release asks (``need_fp32_gate``) and vLLM serves it. transformers 5.26 computes the
logits in the weight's dtype, which the run dtype casts to bf16 (huggingface/transformers#51521 fixes it upstream), and
does not pin the bias the release stores in fp32."""

import torch
import torch.nn.functional as F
from transformers.models.step3p7 import modeling_step3p7

from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.moe.family_specs import STEP3P7
from halo.models.router_precision import ensure_selection_bias_pinned, fp32_router_logits
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# At import, so a load that applies no family patch, as the offline tools' do, reads the pin too.
ensure_selection_bias_pinned(modeling_step3p7.Step3p7PreTrainedModel, STEP3P7)


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream forward on fp32 logits."""
    router_logits = fp32_router_logits(self, hidden_states.reshape(-1, self.hidden_dim))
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
