"""``is_dense_mlp_projection``: low precision takes a ``gate_proj``/``up_proj``/``down_proj`` by its owner, so the
attention gates, router projections and per-expert linears that share those names stay out of the dense scope."""

import pytest

from halo.kernels.lowp.spec import is_dense_mlp_projection
from halo.models.moe.family_specs import shared_expert_attrs

# Each family's spelling, live or as its checkpoint stores it.
DENSE_PROJECTIONS = (
    "model.layers.0.mlp.gate_proj",
    "model.language_model.layers.3.mlp.down_proj",
    "model.layers.0.feed_forward.up_proj",
    "model.layers.0.ffn.down_proj",
    "backbone.layers.2.mixer.up_proj",  # Nemotron-H's feed-forward block
    "model.layers.1.mlp.shared_experts.gate_proj",
    "model.layers.1.mlp.shared_expert.down_proj",
    "model.layers.1.mixer.shared_experts.down_proj",
)
NOT_DENSE_PROJECTIONS = (
    "model.language_model.layers.0.self_attn.gate_proj",  # Muse Spark, Muse Glimmer
    "model.layers.0.self_attn.o_proj.gate_proj",  # Inkling 2
    "model.layers.2.q_message_gate.down_proj",  # Inkling-2-Mini
    "model.layers.2.mlp_message_gate.down_proj",
    "model.layers.1.self_attn.compressor.gate_proj",  # DeepSeek-V4
    "model.layers.1.self_attn.compressor.indexer.gate_proj",
    "model.layers.0.mlp.gate.down_proj",  # ZAYA's router
    "model.layers.0.mlp.experts.3.gate_proj",  # one expert of a per-expert bank (Bailing without EP layers)
    "model.layers.0.mlp.routed_experts.3.up_proj",
    "model.layers.1.moe.gate_proj",  # Step-3.7's stored 3-D bank
    "model.layers.0.mlp.gate_up_proj",
    "model.layers.0.mlp.w1",
    "gate_proj",
)


@pytest.mark.parametrize("path", DENSE_PROJECTIONS)
def test_a_feed_forward_or_shared_expert_projection_is_dense(path):
    assert is_dense_mlp_projection(path, shared_expert_attrs())


@pytest.mark.parametrize("path", NOT_DENSE_PROJECTIONS)
def test_a_projection_of_any_other_owner_is_not(path):
    assert not is_dense_mlp_projection(path, shared_expert_attrs())


def test_a_shared_expert_counts_only_under_a_declared_spelling():
    assert not is_dense_mlp_projection("model.layers.1.mlp.shared_experts.gate_proj", ())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
