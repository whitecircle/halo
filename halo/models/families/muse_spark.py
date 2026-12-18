"""Muse Spark's residual gates at the precision the release computes them: transformers keeps each gate in fp32 and mixes
the residual stream in fp32, while the toolkit stores the gate at the run dtype (FSDP2 takes one dtype per shard group),
which holds the release's bf16-stored values exactly."""

import torch
from transformers.models.muse_spark import modeling_muse_spark

from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The forward transformers ships, before apply_muse_spark_patches replaces it.
UPSTREAM_RESIDUAL_GATE_FORWARD = modeling_muse_spark.MuseSparkResidualGate.forward


def _residual_gate_forward(self, residual: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """The upstream forward with the gate upcast at use, so alpha, beta and the mix run in fp32 as on its fp32 gate."""
    w = self.gate.float() / self.temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=self.eps))
    return (alpha * residual + beta * hidden_states).to(residual.dtype)


def apply_muse_spark_patches() -> None:
    """Idempotent."""
    gate = modeling_muse_spark.MuseSparkResidualGate
    if gate.forward is _residual_gate_forward:
        return
    verify_upstream_parameters(gate.forward, ("self", "residual", "hidden_states"), "_residual_gate_forward")
    patch_layer_forward(gate, _residual_gate_forward)
