#!/usr/bin/env python
"""Ulysses CP's model gate on a wrapped attention class: a flash label, a resolvable head count on each side, head
counts ``cp_size`` divides."""

from types import SimpleNamespace

import pytest
import torch
from transformers import DeepseekV4Config, DeepseekV4ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from halo.distributed.context_parallel.config import CPConfigError
from halo.distributed.context_parallel.model_rules import (
    SUPPORTED_ATTN_IMPLEMENTATIONS,
    reject_unsupported_ulysses_model,
)
from tests.common.models import TINY_DSV4_CONFIG

Q_HEADS, KV_HEADS = 4, 2


def _qwen3(attn_label: str = SUPPORTED_ATTN_IMPLEMENTATIONS[0]) -> Qwen3ForCausalLM:
    """Built eager, as transformers refuses a flash tree on CPU; no attention kernel is called here."""
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=Q_HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=8,
        max_position_embeddings=32,
        attn_implementation="eager",
    )
    model = Qwen3ForCausalLM(config)
    model.config._attn_implementation = attn_label
    return model


def _without_q_heads() -> Qwen3ForCausalLM:
    """The strict config class refuses ``None``, so a stand-in."""
    model = _qwen3()
    model.config = SimpleNamespace(model_type="qwen3", _attn_implementation=SUPPORTED_ATTN_IMPLEMENTATIONS[0])
    return model


def _without_kv_heads() -> Qwen3ForCausalLM:
    """The wrapper reads KV heads off the attention module's config."""
    model = _qwen3()
    model.model.layers[0].self_attn.config = SimpleNamespace()
    return model


@pytest.mark.parametrize("label", SUPPORTED_ATTN_IMPLEMENTATIONS)
def test_every_flash_label_with_dividing_head_counts_passes(label):
    reject_unsupported_ulysses_model(_qwen3(label), cp_size=KV_HEADS)


@pytest.mark.parametrize(
    ("model", "cp_size", "match"),
    [
        (lambda: _qwen3("eager"), 2, r"Ulysses CP requires Flash Attention. Got attn_implementation='eager'"),
        (lambda: _qwen3("sdpa"), 2, r"Ulysses CP requires Flash Attention. Got attn_implementation='sdpa'"),
        # A hub kernel label names a kernel the CP attention never loads.
        (
            lambda: _qwen3("kernels-community/flash-attn2"),
            2,
            r"Ulysses CP requires Flash Attention. Got attn_implementation='kernels-community/flash-attn2'",
        ),
        (_without_q_heads, 2, r"Model config must have num_attention_heads for Ulysses CP"),
        (_without_kv_heads, 2, r"Cannot resolve the KV head count for Qwen3Attention under Ulysses CP"),
        (_qwen3, 3, r"^Q heads \(4\) must be divisible by context_parallel_size \(3\)"),
        (_qwen3, 4, r"^KV heads \(2\) must be divisible by context_parallel_size \(4\)"),
    ],
    ids=[
        "eager",
        "sdpa",
        "hub-kernel-label",
        "no-q-heads",
        "no-kv-heads",
        "q-heads-indivisible",
        "kv-heads-indivisible",
    ],
)
def test_each_refusal_names_its_mechanism(model, cp_size, match):
    with pytest.raises(CPConfigError, match=match):
        reject_unsupported_ulysses_model(model(), cp_size)


@pytest.mark.parametrize(
    "layer_types",
    [
        ["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"],
        ["sliding_attention", "heavily_compressed_attention"],
    ],
    ids=["csa-and-hca", "hca-only"],
)
def test_a_deepseek_v4_compressor_is_refused_for_its_window_pooling(layer_types):
    """Every compressed layer holds one compressor, the CSA indexer below it; without one in the roster an HCA-only
    model reaches the attention gate, whose message names no sequence-axis layer."""
    config = DeepseekV4Config(
        **{
            **TINY_DSV4_CONFIG,
            "num_hidden_layers": len(layer_types),
            "layer_types": layer_types,
            "mlp_layer_types": ["moe"] * len(layer_types),
        }
    )
    model = DeepseekV4ForCausalLM(config)
    model.config._attn_implementation = SUPPORTED_ATTN_IMPLEMENTATIONS[0]
    with pytest.raises(CPConfigError, match=r"instantiates 'DeepseekV4Compressor': this DeepSeek-V4 compressor"):
        reject_unsupported_ulysses_model(model, cp_size=1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
