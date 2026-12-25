"""What keeps a MoE router choosing experts as its release does in a model cast to bf16: fp32 logits off a bf16 weight,
autocast kept off a router that upcasts by itself, and the selection bias pinned to fp32."""

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.moe.family_specs import MoEFamilySpec
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_AUTOCAST_OFF_MARKER = "_halo_autocast_off"


def fp32_router_logits(router: nn.Module, flat: torch.Tensor) -> torch.Tensor:
    """fp32 logits for ``[tokens, hidden]``, whatever the weight's dtype: the input and the weight are upcast at use and
    autocast is off, so the product keeps that dtype."""
    with torch.autocast(flat.device.type, enabled=False):
        return F.linear(flat.float(), router.weight.float())


def topk_weights(router: nn.Module, scores: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """The selected experts' scores, normalized to ``router``'s scaling factor."""
    weights = scores.gather(1, indices)
    return weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * router.routed_scaling_factor


def biased_topk_router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """transformers' forward of a top-k router with a selection bias, on fp32 logits."""
    logits = fp32_router_logits(self, hidden_states.reshape(-1, self.hidden_dim))
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    return logits, topk_weights(self, scores, indices), indices


def install_autocast_off(router: type) -> None:
    """Run ``router``'s upstream forward with autocast off, which would take the matmul it upcasts, and the scores, to
    bf16. Idempotent. Only for a router that upcasts: with autocast off, one that multiplies in the weight's dtype gets
    an input and a weight of two dtypes in a QLoRA forward."""
    upstream = router.forward
    if hasattr(upstream, _AUTOCAST_OFF_MARKER):
        return
    verify_upstream_parameters(upstream, ("self", "hidden_states"), install_autocast_off.__name__)

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor):
        with torch.autocast(hidden_states.device.type, enabled=False):
            return upstream(self, hidden_states)

    setattr(forward, _AUTOCAST_OFF_MARKER, True)
    patch_layer_forward(router, forward)


def ensure_selection_bias_pinned(base: type, family: MoEFamilySpec) -> None:
    """Pin ``family``'s stored selection bias to fp32 on its transformers ``base`` class, where transformers' loader,
    Halo's lazy one and every save read it. A bias rounded to bf16 merges experts the release tells apart."""
    pins = base._keep_in_fp32_modules_strict or ()
    base._keep_in_fp32_modules_strict = list(dict.fromkeys((*pins, *family.balancing_slot.attrs)))
