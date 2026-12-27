"""EP layer for Muse Spark: sigmoid-routed experts on a latent, each expert's output normalized before its routing
weight."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.models.moe.family_specs import MUSE_SPARK
from halo.models.router_precision import fp32_router_logits


class EPMuseSparkMoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """EP layer for ``MuseSparkMoE``. ``MuseSparkTopkRouter`` scales its fp32 logits by ``output_multiplier``, selects
    top-k on ``sigmoid`` plus ``e_score_correction_bias`` and renormalizes the unbiased scores: the group-limited template
    at one group. Routing reads the hidden state; ``pre_expert_proj`` and ``pre_expert_norm`` take it to the latent the
    wire and the experts run at, and ``post_expert_proj`` takes the combine back. ``experts.post_expert_norm``, one weight
    shared by every expert, normalizes each (token, expert) output before its routing weight. It keeps its hub path under
    an ``experts`` container of its own, which holds nothing else. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the NVFP4 release's layout."""

    HF_MODULE_NAMES = ("MuseSparkMoE",)
    FAMILY = MUSE_SPARK

    # The router module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")
    # ``MuseSparkTopkRouter.norm_topk_prob_eps``.
    _TOPK_WEIGHT_NORM_EPS = 1e-15

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent ``down_proj [E, H_moe, M]`` writes, whose width a packed bank (``[E, H_moe, M/2]``) keeps; the
        router's input width is the hidden state's, which never reaches the wire."""
        return cls._require_fused_experts(experts).down_proj.shape[1]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.pre_expert_proj = original_layer.pre_expert_proj
        self.pre_expert_norm = original_layer.pre_expert_norm
        self.post_expert_proj = original_layer.post_expert_proj
        self.experts = nn.ModuleDict({"post_expert_norm": experts.post_expert_norm})

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 and scaled, as the upstream router; the weight is upcast too, since a loader may have cast it to the
        run dtype."""
        # ``_router_input`` unshards a router in its own FSDP2 group, which a checkpoint recompute can reach resharded.
        return fp32_router_logits(self.gate, self._router_input(flat)) * self.gate.output_multiplier

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return self.experts.post_expert_norm(super()._glu_ffn(x, proj))

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        latent = self.pre_expert_norm(self.pre_expert_proj(flat))
        return self.post_expert_proj(super()._dispatch_compute_combine(latent, experts, weights, input_dtype))

    def _compute_experts(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """The expert outputs plus a zero reading a trainable ``post_expert_norm``: a rank whose experts received no
        token still takes its gradient, and fires its DP-average hook between the combine's backward and the
        dispatch's, as a rank that received tokens does. A term past the combine would run first in that rank's
        backward, so its all-reduce would wait on peers still inside DeepEP's combine."""
        output = super()._compute_experts(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        weight = self.experts.post_expert_norm.weight
        if not (weight.requires_grad and torch.is_grad_enabled()):
            return output
        return output + (weight.sum() * 0).to(output.dtype)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [
                ("pre_expert_proj", self.pre_expert_proj),
                ("pre_expert_norm", self.pre_expert_norm),
                ("post_expert_proj", self.post_expert_proj),
                ("experts", self.experts),
            ]
        )
