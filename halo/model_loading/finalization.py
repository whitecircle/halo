"""The post-load finalization every load path runs once weights sit on their final device."""

import logging
from collections.abc import Callable

import torch.nn as nn
import triton
from fla import backends as fla_backends

from halo.kernels.fla_launch import apply_fla_launch_options, warm_fla_l2norm
from halo.kernels.gated_delta_backward import uses_torch_gated_backward
from halo.log import warn_once
from halo.model_loading.buffer_repair import apply_buffer_repairs, is_lightning_attention
from halo.model_loading.external_tables import attach_external_tables
from halo.model_loading.lazy_safetensors.conversion import dequantizes_loop_experts
from halo.models.attention.layout import has_gated_delta_net_layers
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers, embedding_module
from halo.models.kernel_warmups import warm_registered_kernels
from halo.models.moe.family_specs import MODELOPT_QUANT_METHOD
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_warned_idle_tails: set[str] = set()
_warned_torch_gated_backward: set[str] = set()


def _retie_shared_weights(model: nn.Module) -> None:
    """Re-tie unless the load produced two real, distinct tied tensors: loaders leave the shadow on meta until tying,
    while transformers 5 honours a distinct head even under ``tie_word_embeddings`` and ``tie_weights()`` would
    overwrite it."""
    if not hasattr(model, "tie_weights"):
        return
    out_w = getattr(embedding_module(model, "output"), "weight", None)
    in_w = getattr(embedding_module(model, "input"), "weight", None)
    if (
        out_w is not None
        and in_w is not None
        and out_w is not in_w
        and out_w.device.type != "meta"
        and in_w.device.type != "meta"
    ):
        return
    model.tie_weights()


def _warn_on_idle_mtp_tail(model: nn.Module) -> None:
    """A remote-code release (Ling-3.0-flash) builds its MTP tail as live decoder layers and defaults the loss weight to
    0: every forward pays for them, no gradient reaches them, and every save re-exports them untrained."""
    text = text_config(getattr(model, "config", None))
    if getattr(text, "mtp_loss_scaling_factor", None) != 0:
        return
    backbone = backbone_with_layers(model)
    layers = decoder_layers(backbone) if backbone is not None else ()
    idle = sum(p.numel() for layer in layers[text.num_hidden_layers :] for p in layer.parameters())
    if idle and is_global_main_process():
        warn_once(
            logger,
            _warned_idle_tails,
            type(model).__name__,
            f"{type(model).__name__} built its MTP tail ({idle} parameters) with mtp_loss_scaling_factor: 0: each "
            "forward runs it, nothing trains it, and every save exports it untrained. Drop it with model_init_kwargs: "
            "{num_nextn_predict_layers: 0}, or train it with a non-zero mtp_loss_scaling_factor.",
        )


def _has_gated_chunk_backward_layers(model: nn.Module) -> bool:
    """Whether ``model`` holds layers whose backward runs fla's gated ``chunk_bwd_dqkwg``: GatedDeltaNet layers, read
    off the config, and Ring's Lightning-Attention-2 layers, found by module because Ling 3.0 declares the same layer
    groups and its KDA backward never calls that kernel."""
    return has_gated_delta_net_layers(getattr(model, "config", None)) or any(
        map(is_lightning_attention, model.modules())
    )


def _warn_on_torch_gated_backward(model: nn.Module) -> None:
    """fla refuses its Triton gated chunk backward on SM90 under Triton 3.4.0 to 3.7.0, which miscompile it there, so
    a model whose linear-attention layers call it trains that kernel in torch: slower, and worth naming once per run.
    With fla's dispatch disabled at its import the torch kernel cannot run, and the warning says the backward will
    raise."""
    if not uses_torch_gated_backward() or not _has_gated_chunk_backward_layers(model):
        return
    if is_global_main_process():
        outcome = (
            "FLA_DISABLE_BACKEND_DISPATCH=1 bypasses the torch kernel Halo registers in its place, so the first "
            "backward of a linear-attention layer raises: unset it to train."
            if fla_backends._DISPATCH_DISABLED
            else "the linear-attention layers' backward runs that kernel in torch, unless fla's TileLang backend "
            "accepts the call."
        )
        warn_once(
            logger,
            _warned_torch_gated_backward,
            "torch_gated_backward",
            f"Triton {triton.__version__} miscompiles fla's gated chunk backward (chunk_bwd_kernel_dqkwg) "
            f"on SM90 (fla #640), so fla refuses it: {outcome} An image with Triton >= 3.7.1 restores the fused kernel.",
        )


def get_quant_method(quantization_config) -> str | None:
    """The ``quant_method`` a config's ``quantization_config`` names, as a ``config.json`` dict or a transformers
    quantization config."""
    if isinstance(quantization_config, dict):
        return quantization_config.get("quant_method")
    return getattr(quantization_config, "quant_method", None)


def drop_dequantized_quantization_config(model: nn.Module) -> None:
    """transformers dequantizes Inkling-2-Mini's NVFP4/MXFP8 experts to bf16 inside ``from_pretrained`` and keeps the
    release's ``quantization_config`` (``modelopt``) on the config, which every save writes out again: a bf16
    checkpoint that claims to be quantized, which the lazy loaders then read whole on every rank. Dropped where the
    load recorded that dequantize and the config still makes the release's claim, as the native MXFP4 path drops it.
    A quantization the load applied itself (bitsandbytes over a bf16 save, which records the same dequantize) is kept."""
    conversions = getattr(model, "_weight_conversions", None) or ()
    config = getattr(model, "config", None)
    claim = getattr(config, "quantization_config", None)
    # Inkling-2-Mini's release declares ModelOpt's quantization, whose experts transformers dequantizes on load.
    if get_quant_method(claim) == MODELOPT_QUANT_METHOD and any(map(dequantizes_loop_experts, conversions)):
        del config.quantization_config


def finalize_loaded_model(
    model: nn.Module, weights_dir: str | None = None, checkpoint_name: Callable[[str], str] | None = None
) -> None:
    """Post-load repair every load path must run. transformers 5 re-materializes non-persistent buffers as
    ``torch.empty_like``, and a remote-code ``_init_weights`` without ``super()`` never repairs them: a zero inv_freq
    degenerates RoPE to NoPE at a plausible loss. Also sets FLA launch options (naming a torch gated backward on rank
    0), attaches external tables and warms the kernels the model's family registered and the q/k norm of its
    gated-delta-rule layers (rank-local, unfenced). A config claiming experts the load dequantized loses its
    ``quantization_config``."""
    apply_buffer_repairs(model)
    drop_dequantized_quantization_config(model)
    _retie_shared_weights(model)
    _warn_on_idle_mtp_tail(model)
    apply_fla_launch_options()
    _warn_on_torch_gated_backward(model)
    attach_external_tables(model, weights_dir, checkpoint_name)
    warm_registered_kernels(model)
    warm_fla_l2norm(model)
