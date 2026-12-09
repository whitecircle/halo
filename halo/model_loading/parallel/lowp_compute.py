"""Apply a :class:`~halo.kernels.lowp.spec.LowpSpec` after EP patching, before FSDP2 wrapping: EP expert compute and
the dense MLP and shared-expert projections go low precision; attention, routers, gates, embeddings, ``lm_head``, norms
and the kept end blocks stay bf16."""

from __future__ import annotations

import logging

import torch.nn as nn
from transformers.distributed.parallel_utils import ALL_PARALLEL_STYLES, _get_parameter_plan

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.mesh import model_tp_mesh
from halo.distributed.tensor_parallel.local_linears import LINEAR_TP_STYLES, install_local_forward
from halo.kernels.lowp.activation import FP8_ACTIVATION_BLOCK
from halo.kernels.lowp.deepgemm import verify_deepgemm, verify_finite_mxfp4_weights
from halo.kernels.lowp.linear import LowPrecisionLinear
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE
from halo.kernels.lowp.spec import (
    FP8_ACTIVATION_QUANT,
    LOWP_RECIPES,
    MLP_CONTAINERS,
    MLP_PROJECTIONS,
    ActivationQuant,
    LowpSpec,
    QuantFormat,
    is_dense_mlp_projection,
    kept_block_indices,
)
from halo.models.introspection.module_tree import decoder_layer_index, text_backbone_prefix
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.family_specs import experts_container_attrs, find_moe_family_spec_for_config, shared_expert_attrs
from halo.runtime.dtensor import to_local

logger = logging.getLogger(__name__)


def _outside_backbone(name: str, backbone_prefix: str | None) -> bool:
    """Whether module ``name`` lies outside the text backbone: a vision tower or projector naming its projections like
    the text MLP stays bf16, as the export's tower fence assumes."""
    return backbone_prefix is not None and not name.startswith(f"{backbone_prefix}.")


def _holds_routed_experts(module: nn.Module) -> bool:
    """Whether ``module`` is a MoE block, an EP layer or a stock one holding its experts at a spelling a family spec
    declares: its linears are a router and expert projections, never a dense MLP named another way."""
    return isinstance(module, EPMoELayerBase) or any(
        isinstance(getattr(module, attr, None), nn.Module) for attr in experts_container_attrs()
    )


def _warn_if_dense_mlp_unmatched(model: nn.Module, precision: str, backbone_prefix: str | None) -> None:
    """Warn when the text backbone names its MLP projections other than :data:`MLP_PROJECTIONS`; quiet for an
    all-MoE model, whose dense-MLP count is legitimately zero."""
    linears = {
        child_name
        for name, module in model.named_modules()
        if not _holds_routed_experts(module)
        and not _outside_backbone(name, backbone_prefix)
        and name.rsplit(".", 1)[-1] in MLP_CONTAINERS
        for child_name, child in module.named_children()
        if isinstance(child, nn.Linear)
    }
    if linears and not linears & set(MLP_PROJECTIONS):
        logger.warning(
            "lowp_precision=%s with lowp_apply_dense_mlp=true converted NO dense MLP linear: this "
            "model's MLP projections are named %s, not %s — dense low precision will NOT apply. "
            "Extend MLP_PROJECTIONS for this family.",
            precision,
            sorted(linears),
            list(MLP_PROJECTIONS),
        )


def _verify_block_aligned(
    subject: str, contraction: int, precision: str, quant_format: QuantFormat, *, split_by: str | None, opt_out: str
) -> None:
    """Raise unless ``contraction`` splits into ``quant_format`` blocks, as a misaligned axis would fail the first
    forward. ``split_by`` names the parallel size sharding the axis, ``opt_out`` the flag keeping the module bf16."""
    block = FORMAT_BLOCK_SIZE[quant_format]
    if contraction % block == 0:
        return
    fitting = sorted(p for p, r in LOWP_RECIPES.items() if contraction % FORMAT_BLOCK_SIZE[r.quant_format] == 0)
    lower_split = (
        f"lower {split_by} (it shards this axis) so each rank's shard is a multiple of {block}, " if split_by else ""
    )
    raise ValueError(
        f"lowp_precision={precision!r} cannot run {subject}: it contracts over {contraction}, which {quant_format} "
        f"does not split into blocks of {block}. To run it, {lower_split}use a lowp_precision whose block divides "
        f"{contraction} ({fitting or 'none'}), or set {opt_out}: false."
    )


def _verify_fp8_activations_aligned(subject: str, contraction: int, *, split_by: str | None, opt_out: str) -> None:
    """Raise unless ``contraction`` splits into the fp8 activation cast's 1x128 blocks: the weight's own blocks may
    divide an axis this one does not."""
    if contraction % FP8_ACTIVATION_BLOCK == 0:
        return
    lower_split = (
        f"lower {split_by} (it shards this axis) so each rank's shard is a multiple of {FP8_ACTIVATION_BLOCK}, "
        if split_by
        else ""
    )
    raise ValueError(
        f"lowp_activation_precision='fp8' cannot run {subject}: it contracts over {contraction}, which the fp8 "
        f"activation cast does not split into 1x{FP8_ACTIVATION_BLOCK} blocks. To run it, {lower_split}set "
        f"lowp_activation_precision to 'match' or 'bf16', or set {opt_out}: false."
    )


def _verify_block_aligned_experts(
    name: str, layer: EPMoELayerBase, precision: str, quant_format: QuantFormat, *, fp8_activations: bool
) -> None:
    """Check every grouped-GEMM expert weight; stored ``[E, K, N]``, contraction on dim 1; LoRA and biases exempt."""
    adapters = {adapter for adapter, _ in layer.expert_lora_named_params()}
    for weight_name, weight in layer.expert_named_params():
        if weight_name in adapters or weight.ndim != 3:
            continue
        etp_sharded = layer.expert_tp_size > 1 and layer.EXPERT_TP_SHARD_DIMS.get(weight_name) == 1
        subject = f"{name} expert weight {weight_name} {tuple(weight.shape)}"
        split_by = "expert_tensor_parallel_size" if etp_sharded else None
        _verify_block_aligned(
            subject, weight.shape[1], precision, quant_format, split_by=split_by, opt_out="lowp_apply_moe_experts"
        )
        if fp8_activations:
            _verify_fp8_activations_aligned(
                subject, weight.shape[1], split_by=split_by, opt_out="lowp_apply_moe_experts"
            )


def _verify_block_aligned_dense(
    name: str, linear: nn.Linear, precision: str, quant_format: QuantFormat, *, fp8_activations: bool
) -> None:
    """Check one dense projection. Its contraction is the weight's last axis as this rank holds it: whole under
    colwise TP, sharded under rowwise, where the fake-quant blocks the local shard."""
    contraction = to_local(linear.weight).shape[-1]
    subject = f"{name} {tuple(linear.weight.shape)}"
    split_by = "tensor_parallel_size" if contraction != linear.weight.shape[-1] else None
    _verify_block_aligned(
        subject, contraction, precision, quant_format, split_by=split_by, opt_out="lowp_apply_dense_mlp"
    )
    if fp8_activations:
        _verify_fp8_activations_aligned(subject, contraction, split_by=split_by, opt_out="lowp_apply_dense_mlp")


def _convert_dense_linear(
    linear: nn.Linear,
    name: str,
    quant_format: QuantFormat,
    activation_quant: ActivationQuant | None,
    tp_plan: dict,
    tp_mesh,
) -> None:
    """Retype one dense projection in place. TP installs its transforms as an instance ``forward`` a class retype
    cannot reach, so strip it, retype, and re-install the local-shard forward."""
    if "forward" not in vars(linear):
        LowPrecisionLinear.convert_(linear, quant_format, activation_quant)
        return
    style_name = _get_parameter_plan(name, tp_plan, is_weight=False) if tp_plan else None
    if style_name is None or tp_mesh is None:
        raise RuntimeError(
            f"{name} carries an instance-level forward this conversion cannot re-install: it is not a "
            f"TP-plan style on a model with a TP mesh (plan style {style_name!r}, TP mesh "
            f"{'present' if tp_mesh is not None else 'absent'}). Retyping under it would leave the module "
            f"computing in bf16 while lowp_precision reports it converted."
        )
    del linear.forward
    LowPrecisionLinear.convert_(linear, quant_format, activation_quant)
    if style_name in LINEAR_TP_STYLES:
        install_local_forward(linear, style_name, name=name)
    else:
        ALL_PARALLEL_STYLES[style_name].install_forward(linear, tp_mesh)


def _convert_dense_mlps(
    model: nn.Module,
    precision: str,
    quant_format: QuantFormat,
    activation_quant: ActivationQuant | None,
    kept: set[int],
    backbone_prefix: str | None,
) -> int:
    """Retype the dense MLP and shared-expert projections of the text backbone outside the ``kept`` blocks and return
    how many. An EP layer's own children are its router and expert banks, so only its shared expert is reached."""
    tp_plan = getattr(model, "_tp_plan", None) or {}
    tp_mesh = model_tp_mesh(model)
    shared = shared_expert_attrs()
    converted = 0
    raw_weights: list[str] = []
    for name, module in model.named_modules():
        if (
            isinstance(module, EPMoELayerBase)
            or _outside_backbone(name, backbone_prefix)
            or decoder_layer_index(name, backbone_prefix) in kept
        ):
            continue
        for proj in MLP_PROJECTIONS:
            path = f"{name}.{proj}" if name else proj
            child = getattr(module, proj, None)
            if child is None or isinstance(child, LowPrecisionLinear) or not is_dense_mlp_projection(path, shared):
                continue
            if not isinstance(child, nn.Linear):
                raw_weights.append(path)
                continue
            _verify_block_aligned_dense(
                path, child, precision, quant_format, fp8_activations=activation_quant == FP8_ACTIVATION_QUANT
            )
            _convert_dense_linear(child, path, quant_format, activation_quant, tp_plan, tp_mesh)
            converted += 1
    if raw_weights:
        logger.warning(
            "lowp_precision=%s leaves %d MLP projection(s) in bf16: each is not an nn.Linear (a raw weight or "
            "another module), so the dense conversion cannot retype it (first: %s).",
            precision,
            len(raw_weights),
            ", ".join(raw_weights[:3]),
        )
    return converted


def lowp_converted_modules(model: nn.Module) -> list[str]:
    """Names of the modules :func:`apply_lowp_compute` converted: retyped dense projections and EP layers carrying a
    quantization format, loop-path layers included, as they carry it too."""
    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, LowPrecisionLinear) or (isinstance(module, EPMoELayerBase) and module._lowp is not None)
    ]


def lowp_computing_modules(model: nn.Module) -> list[str]:
    """The :func:`lowp_converted_modules` whose forward applies the format, as :func:`apply_lowp_compute` counts them:
    an EP layer on the per-expert loop path carries the format but computes its experts unquantized."""
    modules = dict(model.named_modules())
    return [
        name
        for name in lowp_converted_modules(model)
        if not (isinstance(modules[name], EPMoELayerBase) and not modules[name]._use_grouped_mm)
    ]


def apply_lowp_compute(model: nn.Module, lowp: LowpSpec, *, expert_weight_cacheable: bool) -> dict:
    """Enable ``lowp`` on ``model`` in place and return ``{precision, moe_layers, dense_linears,
    kept_blocks}``. ``expert_weight_cacheable`` is False when FSDP2 manages the experts: it pins the
    unsharded param's version counter, so a per-step quantization cache would serve step-0 weights forever."""
    lowp.validate()
    if not lowp.enabled:
        return {"precision": "bf16", "moe_layers": 0, "dense_linears": 0, "kept_blocks": []}
    precision, quant_format = lowp.precision, LOWP_RECIPES[lowp.precision].quant_format
    # The native kernels cast their activations themselves, padding K to the 128 tile.
    fp8_activations = lowp.activation_quant == FP8_ACTIVATION_QUANT and not lowp.native
    if lowp.native:
        verify_deepgemm()

    backbone_prefix = text_backbone_prefix(model)
    block_indices = {
        idx for name, _ in model.named_modules() if (idx := decoder_layer_index(name, backbone_prefix)) is not None
    }
    n_blocks = max(block_indices) + 1 if block_indices else 0
    kept = kept_block_indices(n_blocks, lowp.keep_first_blocks, lowp.keep_last_blocks)

    moe_count = loop_path_layers = 0
    grouped: list[tuple[str, EPMoELayerBase]] = []
    if lowp.apply_moe_experts:
        for name, module in model.named_modules():
            if isinstance(module, EPMoELayerBase) and decoder_layer_index(name, backbone_prefix) not in kept:
                moe_count += 1
                if module.set_lowp_compute(lowp, weight_cacheable=expert_weight_cacheable):
                    _verify_block_aligned_experts(
                        name, module, precision, quant_format, fp8_activations=fp8_activations
                    )
                    grouped.append((name, module))
                else:
                    loop_path_layers += 1
        if loop_path_layers:
            logger.warning(
                "lowp_precision=%s requested but %d/%d MoE layers run the per-expert LOOP path "
                "(grouped GEMM disabled) — low precision will NOT apply to those experts. Set "
                "use_grouped_gemm=true to enable low-precision expert compute.",
                precision,
                loop_path_layers,
                moe_count,
            )

    dense_count = 0
    if lowp.apply_dense_mlp:
        dense_count = _convert_dense_mlps(model, precision, quant_format, lowp.activation_quant, kept, backbone_prefix)
        if dense_count == 0:
            _warn_if_dense_mlp_unmatched(model, precision, backbone_prefix)

    # Loop-path layers carry the format but never honor it, so they count as converted nowhere.
    if moe_count == loop_path_layers and dense_count == 0:
        ep_layers = [name for name, module in model.named_modules() if isinstance(module, EPMoELayerBase)]
        config = getattr(model, "config", None)
        stock_moe = not ep_layers and config is not None and has_routed_experts(config)
        expert_remedy = "For MoE experts, EP layers with the grouped-GEMM path are required (use_grouped_gemm: true)."
        if stock_moe and find_moe_family_spec_for_config(config) is None:
            expert_remedy = (
                "Its routed experts take low precision only inside an EP layer, which no Halo family spec gives this "
                "MoE: set lowp_precision: bf16."
            )
        if kept and not block_indices - kept:
            cause = (
                f"lowp_keep_first_blocks/lowp_keep_last_blocks exclude every one of the {n_blocks} blocks — "
                f"nothing is left to quantize"
            )
            remedy = expert_remedy
        elif loop_path_layers:
            cause = (
                f"all {loop_path_layers} matched MoE layer(s) run the per-expert LOOP path, which "
                f"cannot honor low precision, and no dense MLP nn.Linear matched"
            )
            remedy = expert_remedy
        elif lowp.apply_moe_experts and ep_layers:
            cause = (
                f"lowp_keep_first_blocks/lowp_keep_last_blocks keep all {len(ep_layers)} EP MoE layer(s) in bf16, and "
                f"no dense MLP nn.Linear matched in the blocks left"
            )
            remedy = "Narrow the keep window so a MoE block is left to quantize."
        elif not lowp.apply_moe_experts and (ep_layers or stock_moe):
            cause = (
                "lowp_apply_moe_experts is false and no dense MLP or shared-expert nn.Linear matched; attention, "
                "routers and gates stay bf16 by design"
            )
            if ep_layers:
                remedy = (
                    "Nothing outside the routed experts and the kept blocks takes low precision here: set "
                    "lowp_precision: bf16, or lowp_apply_moe_experts: true where the experts can take it (not under "
                    "frozen_quantized_experts)."
                )
            elif find_moe_family_spec_for_config(config) is not None:
                remedy = (
                    "Nothing outside the routed experts and the kept blocks takes low precision here: set "
                    "lowp_precision: bf16, or lowp_apply_moe_experts: true with use_grouped_gemm: true under "
                    "torchrun, whose EP layers quantize the experts."
                )
            else:
                remedy = expert_remedy
        else:
            cause = "no EP MoE layer and no dense MLP nn.Linear matched"
            remedy = expert_remedy
        raise RuntimeError(
            f"lowp_precision={precision!r} converted zero modules — {cause} "
            f"(apply_dense_mlp={lowp.apply_dense_mlp}, apply_moe_experts={lowp.apply_moe_experts}). "
            f"The run would silently train in bf16. {remedy}"
        )

    if lowp.native and quant_format == "mxfp4":
        # The MXFP4 weight cast flags a NaN or inf weight on the device, and this is its one host read per forward of
        # the last converted layer, which a checkpointed backward runs again. It hooks that layer, not the model: a
        # PEFT wrapper calls the model's ``forward`` past its hooks.
        def verify(*_hook_args) -> None:
            verify_finite_mxfp4_weights(
                (f"{name}.{param_name}", param)
                for name, layer in grouped
                for param_name, param in layer.expert_named_params()
            )

        if (installed := getattr(model, "_lowp_finite_weight_hook", None)) is not None:
            installed.remove()
        model._lowp_finite_weight_hook = grouped[-1][1].register_forward_hook(verify)

    logger.info(
        "Mixed-precision compute enabled: precision=%s backend=%s backward=%s activations=%s | MoE layers=%d, dense MLP "
        "linears=%d, blocks kept in bf16=%s (master weights remain bf16/fp32)",
        precision,
        lowp.backend,
        lowp.backward_precision,
        lowp.activation_precision,
        moe_count,
        dense_count,
        sorted(kept),
    )
    return {"precision": precision, "moe_layers": moe_count, "dense_linears": dense_count, "kept_blocks": sorted(kept)}
