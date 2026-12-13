"""Install each family's ``EP*MoELayer`` over the HuggingFace MoE blocks the EP family roster claims, and the input
agreement that makes tensor-parallel partners route alike on every MoE block."""

import logging

import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.capacity import register_forward_generation_hook
from halo.distributed.expert_parallel.families.roster import MOE_LAYER_MAP
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, install_input_agreement, named_ep_layers
from halo.models.moe.family_specs import experts_container_attrs
from halo.runtime.ranks import is_global_main_process
from halo.subclass_registry import swap_registered_modules

logger = logging.getLogger(__name__)


def ep_claimed_blocks(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """``(path, block)`` for every MoE block :func:`apply_ep_layers` wraps, on a model not yet wrapped."""
    return [(path, module) for path, module in model.named_modules() if type(module).__name__ in MOE_LAYER_MAP]


def is_moe_block(module: nn.Module) -> bool:
    """Whether ``module`` holds routed experts: an EP layer, or a stock block holding its experts at a spelling a family
    spec declares, whether or not the EP roster claims its class."""
    return isinstance(module, EPMoELayerBase) or any(
        isinstance(getattr(module, attr, None), nn.Module) for attr in experts_container_attrs()
    )


def _parent(model: nn.Module, path: str) -> nn.Module:
    return model.get_submodule(path.rpartition(".")[0])


def apply_ep_layers(model: nn.Module, ep_config: EPConfig, weights_already_sharded: bool = False) -> nn.Module:
    """Replace every claimed MoE block of ``model`` with its family's EP layer, in place. ``weights_already_sharded``:
    the expert tensors already hold this rank's range (the lazy loader), so each layer adopts them."""
    expert_tp_info = f", expert_tp_size={ep_config.expert_tp_size}" if ep_config.expert_tp_size > 1 else ""
    logger.info(f"Patching model for EP with DeepEP (ep_size={ep_config.ep_size}{expert_tp_info})")

    def build(path: str, block: nn.Module, layer_cls: type[EPMoELayerBase]) -> nn.Module:
        # recurse=True: only Gemma4 registers the expert tensors on the mapped class. Elsewhere they hang off a child
        # module, so a shallow scan would pass the quantized checkpoints this rejects. An fp8 tensor is a float to
        # is_floating_point() and holds unscaled values all the same (an FP8 release from_pretrained left as is).
        non_float = [
            n for n, p in block.named_parameters(recurse=True) if not p.is_floating_point() or p.element_size() == 1
        ]
        if non_float:
            raise ValueError(
                f"Expert Parallelism requires floating-point expert weights, but MoE layer '{path}' has non-float "
                f"or fp8 expert tensor(s) {non_float}: the whole-model load kept a natively quantized model's packed "
                f"experts (gpt-oss's MXFP4, where transformers' MXFP4 kernels are installed, or an FP8 release). Of "
                f"the layouts that reach this refusal, only the lazy EP loader decodes gpt-oss's MXFP4 release and "
                f"Mistral Small 4's static-FP8 release to bf16 as it reads them: an EP group (expert_parallel_size or "
                f"expert_tensor_parallel_size above 1) with ep_lazy_loading: true (the default). Every other layout "
                f"(ep_lazy_loading: false, use_grouped_gemm with no EP group, context parallelism without one, TP-only "
                f"MoE) loads the model whole and needs a BF16 checkpoint (e.g. 'unsloth/gpt-oss-20b-BF16' or a local "
                f"BF16 export)."
            )
        # Detect once, off the first matched block; a set ``num_experts`` means already finalized.
        if ep_config.num_experts is None:
            ep_config.finalize_expert_assignment(layer_cls.detect_num_experts(block))
        if is_global_main_process():
            logger.info(f"Patched {path} ({type(block).__name__}) -> {layer_cls.__name__}")
        layer = layer_cls(block, ep_config, weights_already_sharded=weights_already_sharded)
        if layer.expert_tp_size > 1:
            layer.install_sibling_router_agreement(_parent(model, path), layer.expert_tp_group)
        return layer

    # No descent into a wrapped block: Gemma4 registers the expert tensors on the mapped class
    # itself, so walking a match's subtree would re-match what was just wrapped.
    patched = len(swap_registered_modules(model, MOE_LAYER_MAP, build, descend_into_match=False))

    if patched == 0:
        if ep_config.ep_group_size > 1:
            # Unwrapped experts stay replicated and un-synced while the run reports a DP size that
            # assumes they are sharded.
            raise ValueError(
                f"Expert Parallelism requested (expert_parallel_size={ep_config.ep_size}, "
                f"expert_tensor_parallel_size={ep_config.expert_tp_size}) but NO MoE layer was "
                f"patched — none of the model's modules match a registered EP layer. "
                f"Supported HF MoE classes: {sorted(MOE_LAYER_MAP)}. Add an EP layer for "
                f"this family (see agent-docs/models/adding-a-model.md) or run without expert "
                f"parallelism."
            )
        # ep_group_size == 1 wraps only for grouped GEMM; unwrapped keeps stock HF expert compute.
        logger.warning(f"No MoE layers found. Supported: {sorted(MOE_LAYER_MAP)}")
    else:
        # Registered here so every EP-patch entry point gets it. Idempotent.
        register_forward_generation_hook(model)
        logger.info(f"Patched {patched} MoE layers for EP with DeepEP")

    return model


def install_moe_input_agreement(model: nn.Module, group) -> None:
    """Hook every MoE block of ``model``, an EP layer or the HF block one would wrap, and any router an EP layer names
    beside it, so the ranks of ``group`` route on its first rank's copy of each block's input: attention-TP partners
    share a batch and each run, or dispatch, their own copy of every block. Idempotent. A model holding no MoE block
    (a MoE config whose layers all build dense MLPs) routes nothing and takes no hook; raises on a model holding MoE
    blocks, none of them claimed."""
    blocks = [*named_ep_layers(model), *ep_claimed_blocks(model)]
    if not blocks:
        unclaimed = (
            f"{path} ({type(block).__name__})" for path, block in model.named_modules() if is_moe_block(block)
        )
        if (first := next(unclaimed, None)) is not None:
            raise ValueError(
                f"{type(model).__name__} holds MoE blocks the EP roster does not claim (first: {first}; "
                f"claimed classes: {sorted(MOE_LAYER_MAP)}), so its tensor-parallel partners would route on their own "
                f"copies of each MoE input. Register the family's EP layer, or run it without tensor parallelism."
            )
        return
    for path, block in blocks:
        install_input_agreement(block, group)
        if isinstance(block, EPMoELayerBase):
            block.install_sibling_router_agreement(_parent(model, path), group)
