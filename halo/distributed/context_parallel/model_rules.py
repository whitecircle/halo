"""Which sequence layers, attention backends and head geometries Ulysses CP can run."""

from __future__ import annotations

import logging

import torch.nn as nn

from halo.distributed.context_parallel.config import CPConfigError
from halo.distributed.context_parallel.families import ULYSSES_ATTENTION_MAP, ULYSSES_GATED_DELTA_MAP
from halo.models.attention.layout import LINEAR_ATTENTION_LAYER_TYPE, has_linear_attention_layers
from halo.models.attention.selection import VARLEN_ATTN_IMPLEMENTATIONS, effective_attn_implementation
from halo.models.introspection.config_access import get_config_field, text_config
from halo.models.introspection.modality import config_declares_multimodality
from halo.models.moe.config_fields import has_routed_experts

logger = logging.getLogger(__name__)

SUPPORTED_ATTN_IMPLEMENTATIONS = VARLEN_ATTN_IMPLEMENTATIONS


def _sequence_axis_detail(mechanism: str, remedy: str) -> str:
    return (
        f"{mechanism} over the sequence axis, which the Ulysses CP path does not halo-exchange across "
        f"ranks — a CP shard severs it at every chunk boundary. {remedy}"
    )


_GATED_DELTANET_DETAIL = _sequence_axis_detail(
    "these layers run a Conv1d and a recurrent gated-delta-rule scan",
    "Workarounds: train at a sequence length that fits a single rank without CP, or set "
    '``layer_types=["full_attention"] * num_hidden_layers`` (only viable for custom from-scratch '
    "training — pretrained Qwen3.5/3.6 checkpoints have GatedDeltaNet weights that would be discarded).",
)
_DEEPSEEK_V4_DETAIL = _sequence_axis_detail(
    "this DeepSeek-V4 compressor/indexer pools non-overlapping token windows",
    "DeepSeek-V4 does not support CP — use EP (and expert LoRA) instead.",
)
_LINEAR_ATTENTION_DETAIL = _sequence_axis_detail(
    "a ``linear_attention`` layer runs a causal convolution and a recurrent scan",
    "Train the family without Context Parallelism, and shard the experts with EP instead.",
)
_UNSUPPORTED_SEQUENCE_AXIS_LAYERS: dict[str, str] = {
    "ZayaCCAProjection": _sequence_axis_detail(
        "Zaya's CCA projection convolves, and shifts its delayed-value stream one position,",
        "Train Zaya without Context Parallelism (agent-docs/models/zaya.md).",
    ),
    "Qwen3_5MoeGatedDeltaNet": _GATED_DELTANET_DETAIL,
    "DeepseekV4CSACompressor": _DEEPSEEK_V4_DETAIL,
    "DeepseekV4HCACompressor": _DEEPSEEK_V4_DETAIL,
    "DeepseekV4Indexer": _DEEPSEEK_V4_DETAIL,
    "InklingShortConvolution": _sequence_axis_detail(
        "this depthwise causal Conv1d runs (Inkling applies it to the projected K/V inside attention and "
        "around each decoder sublayer)",
        "Inkling also positions via an additive relative-logits bias that flash_attn_func cannot take, so "
        "no Ulysses wrapper is possible. Inkling does not support CP — use EP (optionally + ETP) instead.",
    ),
    **dict.fromkeys(
        (
            "Inkling2ShortConvolution",
            "Inkling2DynamicShortConvolution",
            "Inkling2LoopShortConvolution",
            "Inkling2LoopDynamicShortConvolution",
        ),
        _sequence_axis_detail(
            "this depthwise causal Conv1d runs (Inkling 2 applies it to the projected K/V inside attention and "
            "after each decoder sublayer)",
            "Inkling 2 also adds a relative-logits bias and a sink to every attention call, which flash_attn_func "
            "cannot take, so no Ulysses wrapper is possible. Inkling 2 does not support CP — use EP.",
        ),
    ),
    "BailingMoeV2LinearAttention": _sequence_axis_detail(
        "``Ring-mini-linear-2.0`` runs Lightning Attention-2 (an ``fla`` gated-linear recurrence) in most of its layers",
        "Its file also names the remaining full-attention classes exactly as Ling 2.0 does, so without "
        "this rejection CP would wrap those few and leave the recurrent ones scanning each rank's chunk "
        "in isolation. Use CP on ``inclusionAI/Ling-mini-2.0`` (softmax GQA throughout), or train this "
        "checkpoint with EP instead.",
    ),
    "Glm5NextTextLinearAttention": _sequence_axis_detail(
        "GLM-5's KDA linear attention runs a causal Conv1d (kernel 4) and a recurrent delta-rule scan",
        "GLM-5 (glm5_next) does not support CP — train at a sequence length that fits a single rank, and "
        "shard the experts with EP instead.",
    ),
}


def reject_unsupported_ulysses_model(model: nn.Module, cp_size: int) -> None:
    """Raise :class:`CPConfigError` unless every sequence-state layer has a CP implementation, attention has a wrapper
    and flash label where required, and head counts divide ``cp_size``."""
    config = model.config
    model_type = getattr(config, "model_type", "unknown")
    effective_config = text_config(config)

    # Before the supported-attention scan, so a linear-attention model gets the precise message.
    hybrid_layers = 0
    for module in model.modules():
        class_name = module.__class__.__name__
        hybrid_wrapper = ULYSSES_GATED_DELTA_MAP.get(class_name)
        if hybrid_wrapper is not None:
            # The distributed loader calls this before a trainer exists, so its hybrid refusals cannot rely on the
            # SFT trainer rule.
            if config_declares_multimodality(config):
                raise CPConfigError(
                    "Hybrid CP supports text-only models. Load the text tower with text_only_model: true, or disable context_parallel_size."
                )
            if has_routed_experts(config):
                raise CPConfigError("Hybrid CP supports dense models only. Train MoE hybrids without CP.")
            hybrid_wrapper.reject_unsupported_geometry(module, cp_size)
            hybrid_layers += 1
        detail = _UNSUPPORTED_SEQUENCE_AXIS_LAYERS.get(class_name)
        if detail is not None:
            raise CPConfigError(f"Ulysses CP cannot run on a model that instantiates {class_name!r}: {detail}")

    # The config-only signal, for modules not instantiated yet (meta-init).
    if has_linear_attention_layers(config):
        layer_types = get_config_field(config, "layer_types")
        num_linear = sum(layer_type == LINEAR_ATTENTION_LAYER_TYPE for layer_type in layer_types)
        if hybrid_layers != num_linear:
            raise CPConfigError(
                f"Ulysses CP cannot run on {model_type!r} because {num_linear} of {len(layer_types)} "
                f"layers are ``linear_attention``: {_LINEAR_ATTENTION_DETAIL}"
            )

    attention_module = next((m for m in model.modules() if m.__class__.__name__ in ULYSSES_ATTENTION_MAP), None)
    if attention_module is None:
        raise CPConfigError(
            f"Ulysses CP only supports specific attention architectures. "
            f"Supported: {tuple(ULYSSES_ATTENTION_MAP)}. "
            f"Model type '{model_type}' does not appear to use a supported attention module. "
            f"Set context_parallel_size: 1, or add a Ulysses wrapper for its attention "
            f"(agent-docs/parallelism/context-parallelism.md)."
        )
    attention_class = attention_module.__class__.__name__
    wrapper_cls = ULYSSES_ATTENTION_MAP[attention_class]

    # A composite (VLM) wrapper records the backend on the text sub-config and only sometimes mirrors
    # it up, so reading the top level alone would misreport a model that is running flash attention.
    attn_impl = effective_attn_implementation(config)
    if wrapper_cls.REQUIRES_FLASH_ATTN_LABEL and attn_impl not in SUPPORTED_ATTN_IMPLEMENTATIONS:
        raise CPConfigError(
            f"Ulysses CP requires Flash Attention. "
            f"Got attn_implementation='{attn_impl}', expected one of {SUPPORTED_ATTN_IMPLEMENTATIONS}. "
            f"Set attn_implementation to 'flash_attention_2'/'flash_attention_3' (Hopper) or "
            f"'flash_attention_4' (Blackwell), or leave it as the auto-detected default."
        )

    num_q_heads = getattr(effective_config, "num_attention_heads", None)
    if num_q_heads is None:
        raise CPConfigError(
            "Model config must have num_attention_heads for Ulysses CP. "
            "For VLM models, check text_config.num_attention_heads."
        )

    # Asked of the wrapper against the unpatched module: MLA's K/V come out of ``kv_b_proj``, not
    # ``num_key_value_heads``.
    try:
        num_kv_heads = wrapper_cls._resolve_num_kv_heads(attention_module)
    except AttributeError as e:
        raise CPConfigError(
            f"Cannot resolve the KV head count for {attention_class} under Ulysses CP: {e}. "
            f"For VLM models, check text_config.num_key_value_heads."
        ) from e

    for label, num_heads in (("Q", num_q_heads), ("KV", num_kv_heads)):
        if num_heads % cp_size != 0:
            raise CPConfigError(
                f"{label} heads ({num_heads}) must be divisible by context_parallel_size ({cp_size}). Choose a "
                f"context_parallel_size that divides {num_heads} evenly."
            )

    logger.info(
        f"✓ Model validated for Ulysses CP: "
        f"attn={attn_impl}, class={attention_class}, "
        f"Q_heads={num_q_heads}→{num_q_heads // cp_size}, "
        f"KV_heads={num_kv_heads}→{num_kv_heads // cp_size}"
    )
