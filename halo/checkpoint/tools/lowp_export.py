"""Quantize a bf16/fp32 checkpoint to a block-scaled low-precision checkpoint (mxfp8 / mxfp4 / nvfp4), scoped to
exactly the weights the QAT forward quantized and from the compute-dtype copy it quantized, with its ``block_scaled``
manifest or, for a serving engine, in the compressed-tensors layout."""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import groupby
from operator import itemgetter
from typing import Literal, get_args

import torch
from huggingface_hub.errors import StrictDataclassError

from halo.checkpoint.atomic import save_safetensors_file
from halo.checkpoint.config_export import write_config_json
from halo.checkpoint.format import (
    LOWP_TRAINING_FILE,
    MERGED_ADAPTER_CONFIG_DIR,
    RESUME_ADAPTER_DIR,
    SAFETENSORS_METADATA,
    SAFETENSORS_WEIGHTS_FILE,
    TRAINING_ARGS_FILE,
)
from halo.checkpoint.hub_layout import CheckpointNamespace
from halo.checkpoint.lowp_record import MOE_BACKEND_KEY, recorded_lowp
from halo.checkpoint.reading import (
    SAFETENSORS_FLOAT_DTYPES,
    SAFETENSORS_FLOAT_TORCH_DTYPES,
    checkpoint_shard_files,
    detect_model_types,
    iter_checkpoint_shard_entries,
    read_checkpoint_config,
)
from halo.checkpoint.tools.compressed_tensors_layout import (
    BLOCK_SCALED,
    CALIBRATED_INPUT_FORMATS,
    COMPRESSED_TENSORS,
    COMPRESSED_TENSORS_FORMAT,
    DEFAULT_EXPORT_FORMAT,
    ExportFormat,
    compressed_tensors_config,
    compressed_tensors_targets,
    reject_ambiguous_targets,
)
from halo.checkpoint.tools.lowp_calibration import INPUT_GLOBAL_SCALE_KEY, calibrated_input_scales
from halo.checkpoint.tools.lowp_gptq import GptqWeights, read_gptq_weights
from halo.checkpoint.tools.offline_export import (
    copy_checkpoint_aux_files,
    reject_in_place_conversion,
    reject_quantized_source,
)
from halo.checkpoint.writing import remove_stale_checkpoint_files, write_merged_index
from halo.kernels.lowp.gptq import GPTQ_FORMATS
from halo.kernels.lowp.linear import DENSE_CONTRACTION_AXIS
from halo.kernels.lowp.quantization import (
    FORMAT_BLOCK_SIZE,
    QUANTIZERS,
    BlockScaledTensor,
    dequantize,
    nvfp4_global_scale,
)
from halo.kernels.lowp.spec import (
    LOWP_RECIPES,
    MLP_PROJECTIONS,
    LowpSpec,
    is_dense_mlp_projection,
    kept_block_indices,
)
from halo.model_loading.checkpoint_keys import build_key_plan
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.lazy_safetensors.meta_shell import MetaShellBuildError, instantiate_on_meta
from halo.model_loading.model_preparation import resolve_auto_model_class, resolve_build_config
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import decoder_layer_index, decoder_layer_stack_prefix, text_backbone_prefix
from halo.models.moe.expert_layout import HF_FUSED_EXPERT_KEYS, ExpertLayoutKind
from halo.models.moe.family_specs import (
    MoEFamilySpec,
    experts_container_attrs,
    find_moe_family_spec_for_config,
    per_expert_layouts,
    shared_expert_attrs,
)
from halo.models.mtp.spec import stored_tail_keys, unbuilt_tail_keys

logger = logging.getLogger(__name__)

# Derived from the dense MLP projections the trainer converts and the expert-FFN names the family specs declare; a
# hand-written pattern would quantize weights the QAT forward left in bf16 (any `fc1`/`fc2` or bare `mlp` match).
_QUANTIZABLE_WEIGHT_NAMES = tuple(
    dict.fromkeys(
        (*MLP_PROJECTIONS, *HF_FUSED_EXPERT_KEYS, *(key for layout in per_expert_layouts() for key in layout))
    )
)
DEFAULT_INCLUDE = rf"\b({'|'.join(_QUANTIZABLE_WEIGHT_NAMES)})\b"
# Second fence: a VLM's vision tower and projector can name projections like the text MLP (Qwen-VL's ViT blocks), but
# the trainer converts the text backbone only.
DEFAULT_EXCLUDE = (
    r"(norm|layernorm|embed|lm_head|\.bias$|rotary|router|gate\.weight$"
    r"|vision_tower|vision_model|visual|multi_modal_projector)"
)
# Round-trip dequant relerr --verify accepts: the format's own error (mxfp8 ~0.02-0.05, nvfp4 ~0.08-0.15) with
# headroom. A wrong contraction axis stays inside it, as a block-scaled round trip is accurate on any axis.
_VERIFY_RELERR_TOL = {"mxfp8": 0.08, "nvfp4": 0.25, "mxfp4": 0.35}
# Per-expert un-fused hub layout (``...experts.3.gate_proj.weight``), told from a dense MLP projection by this segment.
_PER_EXPERT_SEGMENT = re.compile(rf"\b({'|'.join(experts_container_attrs())})\.\d+\.")
# (gate, up, down) spellings whose gate and up an engine loads as one merged layer: the dense MLP's and each per-expert
# layout's.
_MERGED_PAIRS = tuple(dict.fromkeys((MLP_PROJECTIONS, *per_expert_layouts())))
# How an export picks each weight's codes: round-to-nearest, as the QAT forward does, or a GPTQ pass's.
Rounding = Literal["rtn", "gptq"]
ROUNDINGS: tuple[Rounding, ...] = get_args(Rounding)
_QUANTIZED_SOURCE_REMEDY = (
    "Export from the bf16 or fp32 checkpoint the training run saved, never from a quantized release or an earlier "
    "export."
)


@dataclass(frozen=True)
class _ModelView:
    """The model a checkpoint trained as, built from its config without weights: the live names each stored key loads
    into, the block count the training conversion's keep window is measured against, its text tower's ``model_type``
    (empty where a remote-code class declares none), that type's MoE family spec, and the stored keys of an MTP head the
    class drops at load."""

    live_names: Mapping[str, tuple[str, ...]]
    block_count: int
    model_type: str
    family: MoEFamilySpec | None
    mtp_tail: frozenset[str] = frozenset()


def _resolve_model_view(input_dir: str, *, trust_remote_code: bool) -> _ModelView:
    """``input_dir``'s :class:`_ModelView`, planned as ``from_pretrained`` renames its keys onto the class its config
    builds on the meta device. Raises where the config does not build, since the export then cannot know which module
    a stored weight trained as."""
    stored_config = read_checkpoint_config(input_dir, missing_ok=True)
    if stored_config is None:
        raise ValueError(
            f"{input_dir} has no config.json. The export builds the model from it, without weights, to read which "
            f"module each stored weight trains as; export a complete checkpoint directory."
        )
    try:
        config = resolve_build_config(input_dir, revision=None, trust_remote_code=trust_remote_code)
        shell = instantiate_on_meta(
            input_dir, resolve_auto_model_class(config), config, trust_remote_code=trust_remote_code, config_only=True
        )
    except (ValueError, TypeError, OSError, StrictDataclassError, MetaShellBuildError) as e:
        remedy = (
            "Pass --trust_remote_code for a remote-code family you trust."
            if "auto_map" in stored_config and not trust_remote_code
            else "Export the config.json the training run saved beside its weights."
        )
        raise ValueError(
            f"{e} The export builds {input_dir}'s model from its config.json without weights, to read which module "
            f"each stored weight trains as and how many blocks the keep window counts. {remedy}"
        ) from e
    namespace = CheckpointNamespace.of(shell)
    keys = [name for _shard, _reader, name in iter_checkpoint_shard_entries(input_dir)]
    plan = build_key_plan(keys, shell.state_dict(), namespace.conversions, namespace.base_model_prefix)
    live_names = {key: (target,) for key, target in plan.renamed_by_key.items()}
    for group in plan.groups:
        live_names.update((key, group.targets) for key, _pattern in group.parts)
    prefix = text_backbone_prefix(shell)
    blocks = {idx for name, _ in shell.named_modules() if (idx := decoder_layer_index(name, prefix)) is not None}
    model_type = getattr(text_config(config), "model_type", None) or getattr(config, "model_type", None) or ""
    load_ignores = getattr(type(shell), "_keys_to_ignore_on_load_unexpected", None) or ()
    mtp_tail = frozenset({*stored_tail_keys(keys, load_ignores), *unbuilt_tail_keys(keys, config, shell.state_dict())})
    return _ModelView(
        live_names, max(blocks) + 1 if blocks else 0, model_type, find_moe_family_spec_for_config(config), mtp_tail
    )


def _is_dense_projection(live_name: str) -> bool:
    """Whether ``live_name`` is the weight of a module ``apply_lowp_compute`` retypes under ``lowp_apply_dense_mlp``,
    by the same rule on the same live name."""
    module, _, param = live_name.rpartition(".")
    return param == "weight" and is_dense_mlp_projection(module, shared_expert_attrs())


def _is_expert_weight(name: str, ndim: int) -> bool:
    """Whether ``name`` is an EP expert FFN weight, fused 3-D or one expert of an un-fused layout; the seam
    ``--lowp_apply_moe_experts`` turns on."""
    if ndim == 3 and name.endswith(HF_FUSED_EXPERT_KEYS):
        return True
    return _PER_EXPERT_SEGMENT.search(name) is not None


def _should_quantize(
    name: str,
    tensor: torch.Tensor,
    include: re.Pattern,
    exclude: re.Pattern,
    *,
    live_names: tuple[str, ...],
    kept_blocks: frozenset[int] = frozenset(),
    apply_dense_mlp: bool = LowpSpec.apply_dense_mlp,
    apply_moe_experts: bool = LowpSpec.apply_moe_experts,
) -> bool:
    """Whether the stored tensor ``name`` matches --include and not --exclude, is a ``*.weight`` matrix or a fused 3-D
    expert, and falls in the run's low-precision scope: an expert weight by its hub spelling, a dense projection, 2-D
    only, by the ``live_names`` the model loads it into. The scope arguments default to training's."""
    if include.search(name) is None or exclude.search(name) is not None or tensor.dim() < 2:
        return False
    if not (name.endswith(".weight") or (tensor.dim() == 3 and name.endswith(HF_FUSED_EXPERT_KEYS))):
        return False
    if decoder_layer_index(name) in kept_blocks:
        return False
    if _is_expert_weight(name, tensor.dim()):
        return apply_moe_experts
    return apply_dense_mlp and tensor.dim() == 2 and any(_is_dense_projection(live) for live in live_names)


def _reject_unexportable_experts(
    input_dir: str,
    include: re.Pattern,
    exclude: re.Pattern,
    *,
    kept_blocks: frozenset[int],
    apply_moe_experts: bool,
    view: _ModelView,
) -> None:
    """Refuse an expert bank the scope would ship in bf16 while claiming QAT parity: a 3-D bank outside the kept blocks
    under a name not declared as fused (Step-3.7's ``moe.gate_proj``), or a MoE checkpoint whose experts match the
    roster nowhere (Inkling's ``w13_weight``), in any block; and experts of a model type no family spec claims, which
    no EP layer quantized in training. Headers only, ahead of the output directory."""
    if not apply_moe_experts:
        return
    expert_matches = 0
    for _shard, reader, name in iter_checkpoint_shard_entries(input_dir):
        if include.search(name) is None or exclude.search(name) is not None:
            continue
        header = reader.get_slice(name)
        ndim = len(header.get_shape())
        if header.get_dtype() not in SAFETENSORS_FLOAT_DTYPES:
            continue
        if ndim == 3 and not name.endswith(HF_FUSED_EXPERT_KEYS) and decoder_layer_index(name) not in kept_blocks:
            raise ValueError(
                f"{name!r} is a 3-D floating expert tensor in the low-precision scope, but its name is not a "
                f"fused expert key ({', '.join(HF_FUSED_EXPERT_KEYS)}), so "
                f"it would be copied through unquantized beside its quantized siblings — an export that "
                f"does not reproduce the QAT forward. Add the family's hub fused-expert keys to "
                f"HF_FUSED_EXPERT_KEYS, or pass --exclude to leave this bank out."
            )
        expert_matches += _is_expert_weight(name, ndim)
    if view.family is None and view.model_type and expert_matches:
        raise ValueError(
            f"{input_dir} stores experts, and its model_type {view.model_type!r} is under no Halo MoE family spec, so "
            f"no EP layer quantized them in training: lowp_apply_moe_experts is refused on such a model and its "
            f"experts trained in bf16. Export with --no-lowp_apply_moe_experts."
        )
    if view.family is not None and expert_matches == 0:
        raise ValueError(
            f"{input_dir} is a MoE checkpoint (model_type {detect_model_types(input_dir)}), but no expert "
            f"weight is in the low-precision scope: its expert spelling is none the family specs "
            f"declare, so every expert would be copied through in bf16 under a quantization_config "
            f"that claims QAT parity. Declare the family's hub expert keys on its MoE family spec, or "
            f"export with --no-lowp_apply_moe_experts if training left the experts in bf16."
        )


def _resolve_kept_blocks(
    input_dir: str, include: re.Pattern, exclude: re.Pattern, block_count: int, keep_first: int, keep_last: int
) -> frozenset[int]:
    """The blocks ``lowp_keep_*`` hold in bf16, over the ``block_count`` the training conversion measures the window
    against. Raises when the selected keys number blocks under several roots, or past that count (a stored MTP head
    training never ran): the window would hold back another block than training kept."""
    if not (keep_first or keep_last):
        return frozenset()
    roots: set[str] = set()
    past: list[str] = []
    for _shard, _reader, name in iter_checkpoint_shard_entries(input_dir):
        if include.search(name) is None or exclude.search(name) is not None:
            continue
        idx = decoder_layer_index(name)
        if idx is None:
            continue
        roots.add(decoder_layer_stack_prefix(name))
        if idx >= block_count:
            past.append(name)
    if len(roots) > 1:
        raise ValueError(
            f"--lowp_keep_first_blocks / --lowp_keep_last_blocks need one block numbering, but the "
            f"selected weights span {len(roots)}: {sorted(roots)}. Narrow --include/--exclude to the "
            f"text backbone, or export without a keep window."
        )
    if past:
        raise ValueError(
            f"--lowp_keep_first_blocks / --lowp_keep_last_blocks count the {block_count} blocks the model's config "
            f"builds, as training did, but {len(past)} selected weight(s) sit at or past block {block_count} (first "
            f"few: {past[:4]}), a stored head the training forward never ran. Pass --exclude to leave them out, or "
            f"export without a keep window."
        )
    return frozenset(kept_block_indices(block_count, keep_first, keep_last))


def _stored_global_scale(name: str, weight: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """The ``weight_global_scale`` compressed-tensors stores for nvfp4, shape ``[1]``: the reciprocal of the
    power-of-two multiplier, so exact. An all-zero weight stores 1.0, since an ``inf`` would reach vLLM's max over a
    fused layer's partition scales and zero every partition."""
    stored = global_scale.reciprocal().reshape(1).cpu()
    if not torch.isposinf(stored).any():
        return stored
    if weight.any():
        raise ValueError(
            f"{name!r} has a nonzero max |w| of {weight.float().abs().max().item():.3e}, below the range an "
            f"nvfp4 global scale can store (its reciprocal overflows fp32). Pass --exclude to keep it in "
            f"high precision."
        )
    return torch.ones(1, dtype=stored.dtype)


def _contraction_axis(name: str, tensor: torch.Tensor, fused_expert_axis: int | None, input_dir: str) -> int:
    """The family's fused-expert axis for a 3-D bank, else the QAT forward's; a 3-D bank no spec claims raises."""
    if tensor.dim() != 3:
        return DENSE_CONTRACTION_AXIS
    if fused_expert_axis is None:
        raise ValueError(
            f"{name!r} is a fused 3-D expert tensor, but this checkpoint's model_type "
            f"{detect_model_types(input_dir) or ['<missing>']} matches no MoE family spec, so its "
            f"contraction axis is unknown. Block-scaling the wrong axis corrupts every "
            f"dequantized expert. Declare the family's MoEFamilySpec (model_types and "
            f"fused_contraction_axis), or pass --exclude to skip "
            f"these weights."
        )
    return fused_expert_axis


def _quantized_tensors(
    name: str, tensor: torch.Tensor, quantized: BlockScaledTensor, export_format: ExportFormat
) -> dict[str, torch.Tensor]:
    """The entries ``name`` is written as in ``export_format``'s layout: data, block scales and, for nvfp4, global scale.
    Halo's own ``block_scaled`` layout adds the shape and names every data tensor ``weight_packed``; compressed-tensors
    has no shape entry, and keeps unpacked e4m3 data (mxfp8) under ``weight``, which its engines' mxfp8 schemes
    register."""
    base = name[: -len(".weight")] if name.endswith(".weight") else name
    compressed_tensors = export_format == COMPRESSED_TENSORS
    data_key = "weight" if compressed_tensors and not quantized.packed else "weight_packed"
    entries = {
        f"{base}.{data_key}": quantized.data.cpu().contiguous(),
        f"{base}.weight_scale": quantized.scales.cpu().contiguous(),
    }
    if not compressed_tensors:
        entries[f"{base}.weight_shape"] = torch.tensor(list(tensor.shape), dtype=torch.int64)
    if quantized.global_scale is not None:
        entries[f"{base}.weight_global_scale"] = _stored_global_scale(name, tensor, quantized.global_scale)
    return entries


def _dequantized_weight(name: str, tensor: torch.Tensor, quantized: BlockScaledTensor) -> torch.Tensor:
    """``quantized`` read back at ``tensor``'s dtype. A block-scaled value is a code times its scales, at most six
    significant bits, so the cast is exact at bf16 and wider; a value outside a narrower dtype's range (fp16's)
    raises."""
    served = dequantize(quantized)
    cast = served.to(tensor.dtype)
    if not torch.equal(cast.to(served.dtype), served):
        raise ValueError(
            f"{name!r} is stored as {tensor.dtype}, which cannot hold its dequantized values exactly, so --dequantized "
            f"would write weights the export does not serve. Convert the checkpoint to bf16 or fp32 first."
        )
    return cast.cpu().contiguous()


def _round_trip_relerr(name: str, tensor: torch.Tensor, quantized: BlockScaledTensor) -> float:
    """The relative error of ``quantized`` dequantized against ``tensor``; a non-finite one raises."""
    rel = (
        (dequantize(quantized).float().cpu() - tensor.float()).norm() / tensor.float().norm().clamp_min(1e-9)
    ).item()
    # max(x, nan) returns x, so a non-finite weight would read as a clean round-trip.
    if not math.isfinite(rel):
        raise ValueError(
            f"{name!r} round-trips to a non-finite value (relerr={rel}); the source weight "
            f"contains inf/NaN (max |w| = {tensor.float().abs().max().item()}). Fix the "
            f"checkpoint — quantizing it produces a corrupt export."
        )
    return rel


@dataclass(frozen=True)
class _ExportPlan:
    """What one export block-scales: the name filters, the kept blocks, the live names each stored key loads into, the
    family whose fused experts set their contraction axis, and the dtype the QAT forward quantized from (``None`` until
    :func:`_resolve_compute_dtype` settles it)."""

    fmt: str
    include: re.Pattern
    exclude: re.Pattern
    kept_blocks: frozenset[int]
    apply_dense_mlp: bool
    apply_moe_experts: bool
    family: MoEFamilySpec | None
    input_dir: str
    live_names: Mapping[str, tuple[str, ...]]
    compute_dtype: torch.dtype | None
    export_format: ExportFormat = BLOCK_SCALED
    # nvfp4 under compressed-tensors: each merged-layer partition's shared global scale (``_merged_global_scales``).
    merged_global_scales: dict[str, torch.Tensor] = field(default_factory=dict)
    # Write each selected weight back dequantized under its own name: the weights the export serves, loadable as a
    # plain checkpoint.
    dequantized: bool = False
    # nvfp4 under compressed-tensors with a calibration directory: each quantized module's static input scale.
    input_global_scales: dict[str, torch.Tensor] = field(default_factory=dict)
    # --rounding gptq: the codes a GPTQ pass rounded, in place of round-to-nearest for each module they cover.
    gptq: GptqWeights | None = None

    @property
    def fused_expert_axis(self) -> int | None:
        return self.family.fused_contraction_axis if self.family is not None else None


@dataclass
class _ExportTally:
    """What the shards written so far hold: block-scaled weights and axes, tensors left as they were, the worst
    round-trip error and the output index."""

    quantized: list[str] = field(default_factory=list)
    weight_axes: dict[str, int] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    copied: int = 0
    max_relerr: float = 0.0
    worst_relerr_name: str | None = None
    rescaled: int = 0
    # --rounding gptq: weights written from GPTQ's codes, and those left to round-to-nearest (starved experts, a stored
    # MTP head).
    gptq_rounded: int = 0
    gptq_nearest: int = 0
    weight_map: dict[str, str] = field(default_factory=dict)
    total_size: int = 0


def _plan_selects(name: str, tensor: torch.Tensor, plan: _ExportPlan) -> bool:
    return _should_quantize(
        name,
        tensor,
        plan.include,
        plan.exclude,
        live_names=plan.live_names[name],
        kept_blocks=plan.kept_blocks,
        apply_dense_mlp=plan.apply_dense_mlp,
        apply_moe_experts=plan.apply_moe_experts,
    )


def _recorded_compute_dtype(input_dir: str, *, trust_remote_code: bool) -> torch.dtype | None:
    """The compute dtype the run's own arguments record, or ``None``: the ``training_args.bin`` the base Trainer save
    writes beside the weights, read only under ``trust_remote_code``, as loading a pickle runs code it names. Halo's own
    savers, which take every save with EP layers, FSDP2, TP, CP, PP or an MTP head, write none. Raises when the file
    does not unpickle."""
    path = os.path.join(input_dir, TRAINING_ARGS_FILE)
    if not (trust_remote_code and os.path.isfile(path)):
        return None
    try:
        args = torch.load(path, weights_only=False)
    # Whatever the rebuild raises (a class that no longer imports, a member or an argument it no longer takes, a damaged
    # file), the flag is the remedy.
    except Exception as unread:
        raise ValueError(
            f"{path} records the run's precision flags but does not unpickle ({type(unread).__name__}: {unread}): its "
            f"arguments class changed since the run, or the file is damaged. Pass the run's precision flag instead: "
            f"--bf16 or --no-bf16."
        ) from unread
    return resolve_training_dtype(args)


def _resolve_compute_dtype(plan: _ExportPlan) -> torch.dtype:
    """The dtype the QAT forward quantized from: the run's, as its flags or its ``training_args.bin`` give it, else
    bf16, which raises for a selected weight stored in fp32. Such a master is quantized from its bf16 copy under
    ``bf16: true`` (``fp32_experts``, ``fp32_non_ep_params``) and as it is under ``bf16: false``. Headers only."""
    if plan.compute_dtype is not None:
        return plan.compute_dtype
    for _shard, reader, name in iter_checkpoint_shard_entries(plan.input_dir):
        header = reader.get_slice(name)
        if header.get_dtype() == "F32" and _plan_selects(name, torch.empty(header.get_shape(), device="meta"), plan):
            raise ValueError(
                f"{name!r} is stored in float32, and a run quantizes an fp32 master from its bf16 copy under bf16: "
                f"true and as it is under bf16: false, while {plan.input_dir} records neither: it holds no "
                f"{TRAINING_ARGS_FILE} this export reads (only the base Trainer save writes one, which Halo's own savers "
                f"replace under EP layers, FSDP2, TP, CP, PP or an MTP head, and it is read only under "
                f"--trust_remote_code). Pass the run's precision flag: --bf16 or --no-bf16."
            )
    return torch.bfloat16


def _reject_unexportable_tensors(plan: _ExportPlan) -> None:
    """Refuse a selected tensor the export cannot quantize as the QAT forward did: one stored as integer codes, one
    narrower than the compute dtype the forward quantized (a bf16 save of a run that computed in fp32), and a stored
    key the load splits into several modules, which the forward quantized one by one. Headers only, ahead of the
    output directory."""
    for _shard, reader, name in iter_checkpoint_shard_entries(plan.input_dir):
        header = reader.get_slice(name)
        meta = torch.empty(header.get_shape(), device="meta")
        if not _plan_selects(name, meta, plan):
            continue
        dtype = header.get_dtype()
        if dtype not in SAFETENSORS_FLOAT_DTYPES:
            raise ValueError(
                f"{name!r} is in the low-precision scope but stored as {dtype}, which holds codes of another format, "
                f"not values to quantize. {_QUANTIZED_SOURCE_REMEDY}"
            )
        stored = SAFETENSORS_FLOAT_TORCH_DTYPES[dtype]
        if torch.promote_types(stored, plan.compute_dtype) != stored:
            raise ValueError(
                f"{name!r} is stored in {stored}, which does not hold the {plan.compute_dtype} copy the QAT forward "
                f"quantized: the save rounded away bits that copy kept (save_model writes bf16), so no export "
                f"reproduces the forward. Export the checkpoint-N the run wrote at its master dtype, or pass the run's "
                f"own precision flags (--bf16 or --no-bf16)."
            )
        live = plan.live_names[name]
        if not _is_expert_weight(name, meta.dim()) and len(live) > 1:
            raise ValueError(
                f"{name!r} loads into {list(live)}, which the QAT forward quantized one by one, while the export would "
                f"block-scale the stored tensor whole, under one nvfp4 global scale. Pass --exclude to keep it in "
                f"high precision."
            )


def _reject_inconsistent_fused_axes(plan: _ExportPlan) -> None:
    """Refuse a family whose declared ``fused_contraction_axis`` is not the one its fused GLU banks contract on. Read on
    that axis, a layer's ``gate_up_proj`` must take the width its ``down_proj`` returns and return twice the width
    ``down_proj`` takes, which a swapped axis breaks even for a square ``down_proj``; --verify cannot see the axis, as
    a block-scaled round trip is accurate on any axis. Headers only."""
    axis = plan.fused_expert_axis
    if axis is None:
        return
    banks: dict[str, dict[str, tuple[int, ...]]] = {}
    for _shard, reader, name in iter_checkpoint_shard_entries(plan.input_dir):
        owner, _, projection = name.rpartition(".")
        shape = tuple(reader.get_slice(name).get_shape())
        selected = len(shape) == 3 and _plan_selects(name, torch.empty(shape, device="meta"), plan)
        if projection in ("gate_up_proj", "down_proj") and selected:
            banks.setdefault(owner, {})[projection] = shape
    returned_axis = 3 - axis % 3
    for owner, pair in banks.items():
        if len(pair) != 2:
            continue
        gate_up, down = pair["gate_up_proj"], pair["down_proj"]
        if down[returned_axis] == gate_up[axis] and gate_up[returned_axis] == 2 * down[axis]:
            continue
        raise ValueError(
            f"{owner}: on the family's fused_contraction_axis {axis}, gate_up_proj {list(gate_up)} takes "
            f"{gate_up[axis]} and returns {gate_up[returned_axis]}, and down_proj {list(down)} takes {down[axis]} and "
            f"returns {down[returned_axis]}, but a GLU expert's down_proj returns the width gate_up_proj takes and "
            f"takes half the width it returns. The axis is not the one these banks contract on, and block-scaling "
            f"another axis corrupts every dequantized expert while --verify still passes. Correct the family's "
            f"MoEFamilySpec.fused_contraction_axis."
        )


def _reject_empty_export(plan: _ExportPlan) -> None:
    """Refuse an export that block-scales nothing, whose config would still claim ``block_scaled``, which the engines
    refuse. Headers only, ahead of the output directory."""
    block = FORMAT_BLOCK_SIZE[plan.fmt]
    for _shard, reader, name in iter_checkpoint_shard_entries(plan.input_dir):
        header = torch.empty(reader.get_slice(name).get_shape(), device="meta")
        if not _plan_selects(name, header, plan):
            continue
        axis = _contraction_axis(name, header, plan.fused_expert_axis, plan.input_dir)
        if header.shape[axis] % block == 0:
            return
    raise ValueError(
        f"No weight of {plan.input_dir} is block-scaled under this scope: --include {plan.include.pattern!r}, "
        f"--exclude {plan.exclude.pattern!r}, dense MLP {plan.apply_dense_mlp}, MoE experts {plan.apply_moe_experts}, "
        f"block size {block}. The output would be the input under a {plan.fmt} quantization_config. Widen the scope."
    )


def _fused_layer_siblings(module: str) -> tuple[str, ...]:
    """The modules an engine loads into one layer with ``module``, itself included: a dense MLP's gate and up, or all
    three projections of one expert (vLLM's MoE methods take one scheme for w13 and w2). A dense ``down_proj`` and any
    other module stand alone."""
    owner, _, projection = module.rpartition(".")
    for gate, up, down in _MERGED_PAIRS:
        if projection not in (gate, up, down):
            continue
        if _PER_EXPERT_SEGMENT.search(f"{module}.") is not None:
            return tuple(f"{owner}.{part}" for part in (gate, up, down))
        if projection in (gate, up):
            return (f"{owner}.{gate}", f"{owner}.{up}")
    return (module,)


def _reject_partial_fused_layers(quantized: list[str], modules: list[str]) -> None:
    """Refuse a selection that quantizes part of a layer an engine fuses (``--include`` naming only ``gate_proj``, or
    ``--exclude`` taking one expert's ``down_proj``): the rest would stay in high precision under a scheme the engine
    applies to the whole layer, so the export would not load."""
    quantized_set, present = set(quantized), set(modules)
    left_out = sorted(
        {
            sibling
            for module in quantized
            for sibling in _fused_layer_siblings(module)
            if sibling in present and sibling not in quantized_set
        }
    )
    if left_out:
        raise ValueError(
            f"This selection quantizes part of a fused layer and leaves {len(left_out)} of its modules in high precision "
            f"(first few: {left_out[:4]}). vLLM takes one scheme per fused layer, a dense MLP's gate with "
            f"its up and all three projections of an expert, so the export would not load. Widen --include or narrow "
            f"--exclude to whole layers, or export with --export_format {BLOCK_SCALED}."
        )


def _fused_bank_refusal(name: str, ndim: int, family: MoEFamilySpec | None) -> str:
    """Why a compressed-tensors export cannot write the fused bank ``name``, with the way out ``family`` has."""
    reason = (
        f"{name!r} is a fused {ndim}-D expert bank, which no compressed-tensors loader reads quantized: vLLM's "
        f"compressed-tensors MoE method loads one ``<experts>.<i>.<proj>`` Linear per expert."
    )
    if family is not None and family.expert_layout.per_expert_keys is not None:
        return (
            f"{reason} Un-fuse the checkpoint with scripts/after_training/unfuse_moe_experts.py first, or export "
            f"with --export_format {BLOCK_SCALED}."
        )
    release = (
        " vLLM serves this family quantized only from its release's own MXFP4 layout (``<proj>_blocks`` / "
        "``<proj>_scales``), which this export does not write."
        if family is not None and family.lazy_decodes_mxfp4
        else ""
    )
    return (
        f"{reason} This family's hub checkpoint stores its experts fused, so there is no per-expert spelling to "
        f"un-fuse to (unfuse_moe_experts.py refuses it) and no compressed-tensors export of its experts loads."
        f"{release} Serve the bf16 checkpoint, or export with --export_format {BLOCK_SCALED} for Halo's own reader, "
        f"which no engine loads."
    )


def _engine_loadable_modules(plan: _ExportPlan) -> tuple[list[str], list[str]]:
    """``(modules this export quantizes, every module holding a 2-D-or-wider ``*.weight``)`` for a compressed-tensors
    export, refusing what its engines cannot load quantized: a fused 3-D expert bank, where they read one Linear per
    expert, a gateless expert, whose missing gate their MoE method cannot give one scheme, and a selected weight left
    in high precision or a fused layer selected in part, where they take one scheme per fused layer. Headers only,
    ahead of the output directory."""
    block = FORMAT_BLOCK_SIZE[plan.fmt]
    gateless = plan.family is not None and plan.family.expert_layout.kind is ExpertLayoutKind.SEPARATE_MLP
    quantized: list[str] = []
    modules: list[str] = []
    for _shard, reader, name in iter_checkpoint_shard_entries(plan.input_dir):
        header = torch.empty(reader.get_slice(name).get_shape(), device="meta")
        if name.endswith(".weight") and header.dim() >= 2:
            modules.append(name[: -len(".weight")])
        if not _plan_selects(name, header, plan):
            continue
        if header.dim() != 2:
            raise ValueError(_fused_bank_refusal(name, header.dim(), plan.family))
        if gateless and _is_expert_weight(name, header.dim()):
            raise ValueError(
                f"{name!r} is an expert of a gateless MoE (up and down projections, no gate). vLLM's compressed-tensors "
                f"MoE method reads one scheme off expert 0's gate, up and down projections, looks the gate up under "
                f"the name None and raises 'All MoE projections need to have same quantization scheme', so this export "
                f"would not load. Export with --export_format {BLOCK_SCALED} for Halo's own reader, or serve the bf16 "
                f"checkpoint; --no-lowp_apply_moe_experts loads, and reproduces the run only if it left its experts "
                f"in bf16."
            )
        if header.shape[DENSE_CONTRACTION_AXIS] % block != 0:
            raise ValueError(
                f"{name!r} is in the low-precision scope, but its contraction axis "
                f"({header.shape[DENSE_CONTRACTION_AXIS]}) is not divisible by the {plan.fmt} block size {block}, so "
                f"it would stay in high precision beside quantized siblings. Engines take one scheme per fused layer "
                f"(gate with up, every projection of an expert bank), so the export would not load. Pass --exclude to "
                f"leave its whole layer out, or export with --export_format {BLOCK_SCALED}."
            )
        quantized.append(name[: -len(".weight")])
    _reject_partial_fused_layers(quantized, modules)
    return quantized, modules


def _loaded_module_names(plan: _ExportPlan, modules: list[str]) -> dict[str, str]:
    """``{stored module: the module its weight loads into}``, the names a calibration pass gives its sites. A family's
    key conversion may rename a module (DeepSeek-V4 stores ``ffn.shared_experts.w1`` and loads
    ``mlp.shared_experts.gate_proj``) or load an expert's projection into its layer's bank."""
    return {
        module: targets[0].removesuffix(".weight")
        for module in modules
        if (targets := plan.live_names.get(f"{module}.weight", ()))
    }


def _left_out_modules(plan: _ExportPlan) -> list[str]:
    """The modules whose weight the ``lowp_*`` scope covers and ``--include`` / ``--exclude`` keep in high precision:
    training quantized them, and the export leaves them out. Headers only."""
    scope_only = replace(plan, include=re.compile(DEFAULT_INCLUDE), exclude=re.compile(DEFAULT_EXCLUDE))
    left_out = []
    for _shard, reader, name in iter_checkpoint_shard_entries(plan.input_dir):
        header = torch.empty(reader.get_slice(name).get_shape(), device="meta")
        if _plan_selects(name, header, scope_only) and not _plan_selects(name, header, plan):
            left_out.append(name.removesuffix(".weight"))
    return left_out


def _merged_layer_key(name: str) -> str | None:
    """The merged layer an engine loads ``name`` into, for the projections vLLM fuses: a dense MLP's ``gate_proj`` and
    ``up_proj`` (``gate_up_proj``) and an expert's first two per-expert keys (``w13``). None for any other weight."""
    for gate, up, _down in _MERGED_PAIRS:
        for part in (gate, up):
            suffix = f".{part}.weight"
            if name.endswith(suffix):
                return f"{name[: -len(suffix)]}.{gate}+{up}"
    return None


def _on_export_device(t: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    """The ``compute_dtype`` copy the QAT forward quantized, widened to fp32 on the device the export quantizes on, so
    the pre-pass computes a global scale the way the write does."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return t.to(device).to(compute_dtype).float()


def _quantize(t: torch.Tensor, fmt: str, axis: int, compute_dtype: torch.dtype) -> BlockScaledTensor:
    return QUANTIZERS[fmt](_on_export_device(t, compute_dtype), axis=axis)


def _share_global_scale(q: BlockScaledTensor, shared: torch.Tensor) -> tuple[BlockScaledTensor, int]:
    """``(q under shared, how many of its e4m3 block scales round)``: ``shared`` is a power of two at least ``q``'s own
    global scale, so the block scales step down by the ratio and the codes stay. That is exact while every stepped-down
    scale is an e4m3 value, and a scale that falls below e4m3's smallest normal (2^-6) rounds to a subnormal, which moves
    its block's served weights by at most half a subnormal step times the e2m1 max."""
    shared = shared.to(q.global_scale.device)
    if torch.equal(q.global_scale, shared):
        return q, 0
    want = q.scales.float() * (q.global_scale / shared)
    scales = want.to(torch.float8_e4m3fn)
    rounded = int((scales.float() != want).sum())
    return BlockScaledTensor(
        q.data, scales.contiguous(), q.block_size, q.axis, q.packed, q.pow2_scale, global_scale=shared
    ), rounded


def _merged_global_scales(plan: _ExportPlan) -> dict[str, torch.Tensor]:
    """Under compressed-tensors, the nvfp4 global scale each merged-layer partition is written with: the largest of its
    partitions'. vLLM decodes a merged layer under one global scale (a dense layer the largest stored divisor, a MoE
    expert its first partition's), so partitions written with their own scales, as the QAT forward quantized them,
    would decode off by a power of two. Selects from headers and reads only the selected partitions. Each partition the
    shared scale steps down is quantized here too: where a stepped-down block scale falls below e4m3's normals it
    rounds, and the largest change that makes to a served weight is logged, relative to the merged layer's largest
    weight. Past the ``--verify`` tolerance it raises, before the output exists."""
    if plan.fmt != "nvfp4" or plan.export_format != COMPRESSED_TENSORS:
        return {}
    block = FORMAT_BLOCK_SIZE[plan.fmt]
    amaxes: dict[str, dict[str, torch.Tensor]] = {}
    for _shard, reader, name in iter_checkpoint_shard_entries(plan.input_dir):
        key = _merged_layer_key(name)
        if key is None:
            continue
        header = torch.empty(reader.get_slice(name).get_shape(), device="meta")
        if not _plan_selects(name, header, plan) or header.dim() != 2 or header.shape[DENSE_CONTRACTION_AXIS] % block:
            continue
        amaxes.setdefault(key, {})[name] = _on_export_device(reader.get_tensor(name), plan.compute_dtype).abs().amax()
    shared: dict[str, torch.Tensor] = {}
    layer_amax: dict[str, float] = {}
    stepped_down: set[str] = set()
    for members in amaxes.values():
        scales = {name: nvfp4_global_scale(amax).cpu() for name, amax in members.items()}
        top = max(scales.values(), key=lambda scale: scale.item())
        top_amax = max(amax.item() for amax in members.values())
        for name, own in scales.items():
            shared[name], layer_amax[name] = top, top_amax
            if not torch.equal(own, top):
                stepped_down.add(name)
    rounded, worst_change, worst_relative, worst_name = 0, 0.0, 0.0, None
    for _shard, reader, name in iter_checkpoint_shard_entries(plan.input_dir):
        # A partition GPTQ covers is written from its codes: the shared scale is planned, and no codes are rounded here.
        if name not in stepped_down or (plan.gptq is not None and name.removesuffix(".weight") in plan.gptq.entries):
            continue
        own = _quantize(reader.get_tensor(name), plan.fmt, DENSE_CONTRACTION_AXIS, plan.compute_dtype)
        served, n_rounded = _share_global_scale(own, shared[name])
        if not n_rounded:
            continue
        rounded += 1
        change = (dequantize(served).float() - dequantize(own).float()).abs().max().item()
        if change / layer_amax[name] >= worst_relative:
            worst_change, worst_relative, worst_name = change, change / layer_amax[name], name
    logger.info(
        f"{len(stepped_down)} nvfp4 partitions written under their merged layer's larger global scale; {rounded} of "
        f"them round some e4m3 block scales"
        + (
            f", the largest served-weight change {worst_change:.3e} ({worst_relative:.3e} of the layer's largest "
            f"weight) in {worst_name!r}."
            if rounded
            else "."
        )
    )
    if worst_relative > _VERIFY_RELERR_TOL[plan.fmt]:
        raise ValueError(
            f"{worst_name!r}: vLLM decodes its merged layer under one nvfp4 global scale, and re-expressing this "
            f"partition under the shared one moves a served weight by {worst_change:.3e}, {worst_relative:.3e} of the "
            f"layer's largest weight, past the {plan.fmt} --verify tolerance {_VERIFY_RELERR_TOL[plan.fmt]}. Export it "
            f"with --export_format {BLOCK_SCALED}, or pass --exclude to keep the pair in high precision."
        )
    return shared


def _export_shard(entries, plan: _ExportPlan, tally: _ExportTally, *, verify: bool) -> dict[str, torch.Tensor]:
    """One input shard's tensors as written: every weight the plan selects block-scaled, the rest unchanged."""
    block = FORMAT_BLOCK_SIZE[plan.fmt]
    out_tensors: dict[str, torch.Tensor] = {}
    for _shard, reader, name in entries:
        t = reader.get_tensor(name)
        if not _plan_selects(name, t, plan):
            out_tensors[name] = t
            tally.copied += 1
            continue
        axis = _contraction_axis(name, t, plan.fused_expert_axis, plan.input_dir)
        if t.shape[axis] % block != 0:
            out_tensors[name] = t  # contraction axis not block-divisible; leave high precision
            tally.skipped.append(name)
            continue
        module = name.removesuffix(".weight")
        rounded = plan.gptq is not None and module in plan.gptq.entries
        if rounded:
            q = plan.gptq.tensor(module)
            tally.gptq_rounded += 1
        else:
            q = _quantize(t, plan.fmt, axis, plan.compute_dtype)
            tally.gptq_nearest += plan.gptq is not None
        if name in plan.merged_global_scales:
            shared = plan.merged_global_scales[name]
            tally.rescaled += not torch.equal(q.global_scale.cpu(), shared)
            q, _ = _share_global_scale(q, shared)
        if plan.dequantized:
            out_tensors[name] = _dequantized_weight(name, t, q)
        else:
            out_tensors.update(_quantized_tensors(name, t, q, plan.export_format))
            if module in plan.input_global_scales:
                out_tensors[f"{module}.{INPUT_GLOBAL_SCALE_KEY}"] = plan.input_global_scales[module]
        tally.quantized.append(name)
        tally.weight_axes[name] = axis
        if verify:
            rel = _round_trip_relerr(name, t.to(plan.compute_dtype), q)
            if rel > tally.max_relerr:
                tally.max_relerr, tally.worst_relerr_name = rel, name
    return out_tensors


def _log_export(tally: _ExportTally, fmt: str, *, verify: bool, mtp_head: int) -> None:
    """``mtp_head`` of the weights ``--rounding gptq`` rounded to nearest are a stored MTP head's."""
    block = FORMAT_BLOCK_SIZE[fmt]
    logger.info(
        f"quantized {len(tally.quantized)} weights to {fmt}; copied {tally.copied} tensors unchanged; "
        f"skipped {len(tally.skipped)} (contraction axis not divisible by {block})."
    )
    if tally.gptq_rounded or tally.gptq_nearest:
        logger.info(
            f"  {tally.gptq_rounded} weights written from GPTQ's codes; {tally.gptq_nearest} rounded to nearest "
            f"({tally.gptq_nearest - mtp_head} of experts the calibration pass saw too few tokens for, {mtp_head} of a "
            f"stored MTP head, which has no codes)."
        )
    if tally.rescaled:
        logger.info(
            f"  {tally.rescaled} nvfp4 weights written under their merged layer's shared global scale (the block "
            f"scales that round, and the largest change they make, are logged before the write)."
        )
    if tally.skipped:
        logger.info(
            f"  left high-precision (not block-divisible): {tally.skipped[:8]}{' …' if len(tally.skipped) > 8 else ''}"
        )
    if verify:
        logger.info(
            f"round-trip dequant max relerr = {tally.max_relerr:.4f} (tolerance {_VERIFY_RELERR_TOL[fmt]}) — "
            f"OK (inherent format error)"
        )


def _is_merged_adapter_checkpoint(input_dir: str) -> bool:
    """Whether ``input_dir`` is a LoRA adapter merged into its base, by the adapter config or resume adapter a merge
    keeps beside the weights."""
    return any(
        os.path.isdir(os.path.join(input_dir, entry)) for entry in (MERGED_ADAPTER_CONFIG_DIR, RESUME_ADAPTER_DIR)
    )


def _lowp_precision(fmt: str) -> str:
    """The ``lowp_precision`` whose QAT forward quantizes to ``fmt``."""
    for precision, recipe in LOWP_RECIPES.items():
        if recipe.quant_format == fmt:
            return precision
    raise ValueError(f"unknown format {fmt!r} (expected one of {sorted(QUANTIZERS)})")


def _write_manifest(
    input_dir: str,
    output_dir: str,
    fmt: str,
    block: int,
    names: list[str],
    weight_axes: dict[str, int],
    scope: dict,
    export_format: ExportFormat,
    targets: list[str] | None = None,
    *,
    lowp_precision: str,
    compute_dtype: torch.dtype,
    merged_adapter: bool,
    input_scales: dict | None = None,
    rounding: dict | None = None,
) -> None:
    """Copy every non-weight file and write a ``quantization_config.json`` describing the block-scaled scheme. Under
    compressed-tensors, ``config.json`` carries the config its loaders read over ``targets`` instead, and the manifest
    stays in the sidecar for Halo's tools and a re-export. ``input_scales``, the provenance of calibrated input
    scales, declares the activations quantized under them (W4A4) and is recorded in the manifest. ``rounding``, the
    provenance of GPTQ codes, is recorded too, and the note says the weights are not the QAT forward's."""
    compressed_tensors = export_format == COMPRESSED_TENSORS
    if compressed_tensors and not targets:
        raise RuntimeError("a compressed-tensors export needs the targets naming its quantized modules")
    copy_checkpoint_aux_files(input_dir, output_dir)
    compute = str(compute_dtype).removeprefix("torch.")
    note = (
        f"Trained with mixed-precision QAT (lowp_precision: {lowp_precision}, i.e. {fmt}); each quantized weight is "
        f"the {fmt} quantization of the master's {compute} copy, the one the QAT forward quantized. Dequantize via "
        "halo.kernels.lowp.quantization.dequantize, whose nvfp4 global scale is the reciprocal of the stored "
        "weight_global_scale."
    )
    if rounding is not None:
        note = (
            f"Rounded to {fmt} by GPTQ from the master's {compute} copy: the codes and block scales minimize each "
            f"layer's output error over the calibration rows in rounding.dir, so they differ from the round-to-nearest "
            f"weights a QAT forward (lowp_precision: {lowp_precision}) quantized, and an export of a QAT run does not "
            f"reproduce its forward. A module whose experts received fewer than rounding.min_tokens calibration tokens "
            "is rounded to nearest, and so is a stored MTP head (rounding.mtp_head_modules), which has no codes. "
            "Dequantize via halo.kernels.lowp.quantization.dequantize, whose nvfp4 global scale "
            "is the reciprocal of the stored weight_global_scale."
        )
    activation_precision = scope["activation_precision"]
    if activation_precision is None:
        note += (
            " The source records no lowp_activation_precision (it predates the record, or did not train in low "
            "precision), so which activation operand the weights were trained against is unknown."
        )
    else:
        note += f" Activation operand of the source's QAT forward: lowp_activation_precision {activation_precision!r}."
    if merged_adapter:
        note += (
            " The source merged a LoRA adapter into its base: training computed Q(W)x + BAx with the adapter in bf16, "
            "and these weights are Q(W + BA), so part of a small adapter delta is rounded away. Quantizing the base and "
            "serving the adapter beside it reproduces training."
        )
    manifest = {
        "quant_method": BLOCK_SCALED,
        "format": fmt,
        "weight_dtype": "float8_e4m3fn" if fmt == "mxfp8" else "uint8_packed_e2m1",
        "scale_dtype": "uint8_e8m0" if fmt in ("mxfp8", "mxfp4") else "float8_e4m3fn",
        "block_size": block,
        "contraction_axis": DENSE_CONTRACTION_AXIS,
        # 3-D fused experts differ by family, so a loader reads the axis per weight, falling back to contraction_axis.
        "weight_axes": weight_axes,
        "layout": (
            f"{COMPRESSED_TENSORS} {COMPRESSED_TENSORS_FORMAT[fmt]} "
            f"({'weight' if fmt == 'mxfp8' else 'weight_packed'} / weight_scale)"
            if compressed_tensors
            else "block-scaled (weight_packed / weight_scale / weight_shape)"
        ),
        # nvfp4 is two-level: the e4m3 block scale is relative to a per-tensor fp32 global scale.
        "global_scale_key_suffix": ".weight_global_scale" if fmt == "nvfp4" else None,
        # Not derivable from the weights; a re-export or a comparison against the run needs these ``lowp_*`` values.
        "scope": scope,
        "compute_dtype": compute,
        "merged_adapter": merged_adapter,
        "quantized_weights": names,
        # The calibration pass the static input scales came from (W4A4), or None for weight-only.
        "input_scales": input_scales,
        # How the codes were chosen: round-to-nearest, or GPTQ with the pass it read.
        "rounding": rounding or {"method": "rtn"},
        "note": note,
    }
    with open(os.path.join(output_dir, "quantization_config.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    # The stamp flips the toolkit's native-quantized detection (EP lazy loading routes such checkpoints to
    # from_pretrained, whose coverage gate refuses the missing *.weight keys). vLLM and SGLang refuse the unknown
    # ``block_scaled`` method; plain transformers only warns and random-initializes every quantized weight. A raw
    # format name would select a method reading a different on-disk layout. Under compressed-tensors the stamp is the
    # config vLLM loads.
    config = read_checkpoint_config(output_dir, missing_ok=True)
    if config is not None:
        config["quantization_config"] = (
            compressed_tensors_config(fmt, targets, static_input_scales=input_scales is not None)
            if compressed_tensors
            else manifest
        )
        write_config_json(output_dir, config)


def _reject_scope_off_record(record: dict | None, input_dir: str, **scope: bool | int) -> None:
    """Refuse, before any write, ``lowp_*`` scope flags other than the run recorded beside its weights: the export
    would quantize other layers than its QAT forward did, under a manifest that says it reproduces it. A source with no
    record (a bf16 run, or a save from before the record) takes the flags as given."""
    if record is None:
        return
    off = {name: value for name, value in scope.items() if record[f"lowp_{name}"] != value}
    if not off:
        return
    flags = []
    for name in off:
        recorded = record[f"lowp_{name}"]
        if isinstance(recorded, bool):
            flags.append(f"--{'' if recorded else 'no-'}lowp_{name}")
        else:
            flags.append(f"--lowp_{name} {recorded}")
    given = ", ".join(f"lowp_{name}={value!r}" for name, value in off.items())
    raise ValueError(
        f"{input_dir} trained under the lowp_* scope its {LOWP_TRAINING_FILE} records, and this export asks for "
        f"{given}, so it would quantize other layers than the QAT forward did. Pass {' '.join(flags)}."
    )


def _reject_uncalibratable_export(fmt: str, export_format: ExportFormat, dequantized: bool) -> None:
    """Refuse a calibration directory where no engine reads an input scale. Ahead of any read."""
    if fmt not in CALIBRATED_INPUT_FORMATS:
        raise ValueError(
            f"--calibration gives nvfp4 its static input scales, and {fmt} scales each activation block at run time, so "
            f"it has none to write. Export {fmt} without --calibration."
        )
    if export_format != COMPRESSED_TENSORS:
        raise ValueError(
            f"--calibration writes the input scales an engine's W4A4 loads, under --export_format {COMPRESSED_TENSORS}. "
            f"No engine reads them from Halo's own {export_format} layout."
        )
    if dequantized:
        raise ValueError(
            "--dequantized writes the served weights as a plain checkpoint, scored with bf16 activations, so it carries "
            "no input scale. Drop --calibration to write it."
        )


def _reject_unroundable_export(fmt: str, rounding: str, gptq_dir: str | None) -> None:
    """Refuse a ``--rounding`` the export cannot honor. Ahead of any read."""
    if rounding not in ROUNDINGS:
        raise ValueError(f"unknown rounding {rounding!r} (expected one of {list(ROUNDINGS)})")
    if rounding == "gptq" and gptq_dir is None:
        raise ValueError(
            "--rounding gptq reads the codes a calibration pass rounded: pass --gptq_calibration, a directory "
            "calibrate_lowp.py wrote with calibration_gptq_format."
        )
    if rounding != "gptq" and gptq_dir is not None:
        raise ValueError("--gptq_calibration names GPTQ codes, which only --rounding gptq writes.")
    if rounding == "gptq" and fmt not in GPTQ_FORMATS:
        raise ValueError(f"--rounding gptq rounds {', '.join(GPTQ_FORMATS)}; {fmt} rounds to nearest.")


def _reject_unshared_pair_scales(
    fmt: str, export_format: ExportFormat, modules: list[str], left_out: Sequence[str] = ()
) -> None:
    """Refuse nvfp4 GPTQ codes outside compressed-tensors where the export writes either half of a gate and up pair,
    the other selected too or ``left_out`` by ``--include`` / ``--exclude``: the pass rounds a pair under the larger of
    their global scales, as compressed-tensors writes a merged layer, and Halo's own layout gives each its own. A pair
    left out whole writes no codes. A gateless family (up and down only) shares no scale, and exports its codes in
    Halo's own layout (compressed-tensors refuses its experts). Headers only, ahead of the codes."""
    if fmt != "nvfp4" or export_format == COMPRESSED_TENSORS:
        return
    selected = set(modules)
    halves: dict[str, list[str]] = {}
    for module in [*modules, *left_out]:
        if (key := _merged_layer_key(f"{module}.weight")) is not None:
            halves.setdefault(key, []).append(module)
    pair = next((sorted(found) for found in halves.values() if len(found) > 1 and selected.intersection(found)), None)
    if pair is not None:
        raise ValueError(
            f"--rounding gptq rounds an nvfp4 gate and up ({pair[0]!r} with {pair[1]!r}) under the larger of their "
            f"global scales, as the {COMPRESSED_TENSORS} export writes a merged layer, and Halo's own {export_format} "
            f"layout gives each its own: the stepped-down block scales would lose precision that layout keeps. Export "
            f"nvfp4 GPTQ with --export_format {COMPRESSED_TENSORS}, or mxfp4 in either layout."
        )


def _verify_gptq_sources(plan: _ExportPlan) -> None:
    """Refuse, before any write, GPTQ codes rounded from other weights than the checkpoint's compute-dtype copies (each
    partition's sha256), and an nvfp4 pair the pass wrote under another global scale than the export's merged layer
    takes. Reads every weight the codes cover once; a changed weight is named ahead of the scale it moves."""
    other_scale = None
    for _shard, reader, name in iter_checkpoint_shard_entries(plan.input_dir):
        module = name.removesuffix(".weight")
        if module not in plan.gptq.entries:
            continue
        plan.gptq.verify(module, reader.get_tensor(name).to(plan.compute_dtype))
        shared = plan.merged_global_scales.get(name)
        rounded_under = plan.gptq.global_scale(module)
        if other_scale is None and shared is not None and not torch.equal(rounded_under, shared.float()):
            other_scale = (
                f"{name!r}: the GPTQ pass wrote its merged layer under the global scale {rounded_under.item():g}, and "
                f"this export's pair takes {shared.item():g}. The pass and the export grouped other partitions into one "
                f"layer."
            )
    if other_scale is not None:
        raise ValueError(other_scale)


def _selected_matrices(plan: _ExportPlan) -> list[str]:
    """The modules whose 2-D weight ``plan`` block-scales, from headers; a selected fused 3-D bank is refused, as a
    GPTQ pass writes per-expert rows."""
    block = FORMAT_BLOCK_SIZE[plan.fmt]
    modules = []
    for _shard, reader, name in iter_checkpoint_shard_entries(plan.input_dir):
        header = torch.empty(reader.get_slice(name).get_shape(), device="meta")
        if not _plan_selects(name, header, plan):
            continue
        if header.dim() != 2:
            raise ValueError(
                f"{name!r} is a fused {header.dim()}-D expert bank, and --rounding gptq writes one expert's rows at a "
                f"time. Un-fuse the checkpoint with scripts/after_training/unfuse_moe_experts.py first, or round to "
                f"nearest."
            )
        if header.shape[DENSE_CONTRACTION_AXIS] % block == 0:
            modules.append(name.removesuffix(".weight"))
    return modules


def _reject_uncalibrated_mtp_head(
    modules: list[str], mtp_tail: frozenset[str], calibration_dir: str, exclude: str
) -> None:
    """Refuse a calibrated export that quantizes a stored MTP head, ahead of reading the calibration directory: no pass
    observes the head, so it has no input scale to write. The way out depends on where the head is stored: under an
    ``mtp`` module (Qwen3.5, Qwen3-Next), or as decoder layers past the trunk (GLM-4 MoE Lite), which ``exclude``, the
    export's own, can be widened to leave out."""
    head = sorted(module for module in modules if f"{module}.weight" in mtp_tail)
    if not head:
        return
    layers = sorted(
        {
            layer
            for module in head
            if "mtp" not in module.split(".") and (layer := decoder_layer_index(module)) is not None
        }
    )
    if layers:
        widened = "|".join([exclude, *(f"layers\\.{layer}\\." for layer in layers)])
        remedy = (
            f"It is stored as decoder layer(s) {layers} past the trunk, which --exclude can leave in bf16 beside a "
            f"calibrated trunk: pass --exclude '{widened}'. Or export without --calibration: the weight-only export "
            f"quantizes the head with the trunk."
        )
    else:
        remedy = (
            "--exclude cannot leave a head under mtp.* out, since the compressed-tensors targets that name the trunk's "
            "projections match its modules too. Export without --calibration: the weight-only export quantizes the "
            "head with the trunk."
        )
    raise ValueError(
        f"The export would quantize the stored MTP head ({len(head)} module(s), e.g. {head[0]!r}), and no calibration "
        f"pass observes it: an fp4 run builds no head (mtp_loss_weight needs lowp_precision: bf16), and a forward "
        f"without one never runs its stored weights, so {calibration_dir} holds no input scale for it. {remedy}"
    )


def quantize_checkpoint(
    input_dir: str,
    output_dir: str,
    fmt: str,
    *,
    include: str = DEFAULT_INCLUDE,
    exclude: str = DEFAULT_EXCLUDE,
    apply_dense_mlp: bool = LowpSpec.apply_dense_mlp,
    apply_moe_experts: bool = LowpSpec.apply_moe_experts,
    keep_first_blocks: int = LowpSpec.keep_first_blocks,
    keep_last_blocks: int = LowpSpec.keep_last_blocks,
    compute_dtype: torch.dtype | None = None,
    trust_remote_code: bool = False,
    verify: bool = False,
    export_format: ExportFormat = DEFAULT_EXPORT_FORMAT,
    dequantized: bool = False,
    calibration_dir: str | None = None,
    rounding: str = "rtn",
    gptq_dir: str | None = None,
) -> None:
    """Write ``input_dir`` to ``output_dir`` with every weight the run's lowp scope quantized block-scaled to ``fmt``,
    from the ``compute_dtype`` copy the QAT forward quantized, and the rest copied unchanged. ``compute_dtype`` ``None``
    reads the run's from its ``training_args.bin``, else takes bf16 for a selection stored no wider. Raises before
    ``output_dir`` exists on a quantized source, a scope training refuses, a scope off the source's
    ``lowp_training.json``, a config that does not build, an fp32 selection whose compute dtype nothing gives, and any
    weight the export cannot quantize as the forward did.
    ``dequantized`` writes a plain checkpoint instead: every weight the export would block-scale, read back from its
    quantized form under its own name and stored dtype, beside the source's config. It holds the weights
    ``export_format`` serves, the merged layers' shared nvfp4 scales included, so a bf16 forward over it is the export
    served with bf16 activations. ``calibration_dir``, a directory ``calibrate_lowp.py`` wrote, gives an nvfp4
    compressed-tensors export each quantized module's static ``input_global_scale`` and declares its activations
    quantized (W4A4). ``rounding`` ``gptq`` writes each module from the codes the GPTQ pass ``gptq_dir`` rounded
    instead of rounding it to nearest. A module whose experts that pass saw too few tokens for, and a stored MTP head,
    which has no codes, round to nearest."""
    if export_format not in get_args(ExportFormat):
        raise ValueError(f"unknown export_format {export_format!r} (expected one of {list(get_args(ExportFormat))})")
    if calibration_dir is not None:
        _reject_uncalibratable_export(fmt, export_format, dequantized)
    _reject_unroundable_export(fmt, rounding, gptq_dir)
    if compute_dtype is None:
        compute_dtype = _recorded_compute_dtype(input_dir, trust_remote_code=trust_remote_code)
    if compute_dtype == torch.float16:
        raise ValueError(
            "compute_dtype float16: low-precision training refuses fp16 (dtype=float16), so no QAT forward quantized "
            "an fp16 copy. Pass the run's own precision flag: --bf16 or --no-bf16."
        )
    # The run's scope, refused where training refuses it: a negative keep window would keep nothing.
    lowp_precision = _lowp_precision(fmt)
    LowpSpec(
        precision=lowp_precision,
        apply_dense_mlp=apply_dense_mlp,
        apply_moe_experts=apply_moe_experts,
        keep_first_blocks=keep_first_blocks,
        keep_last_blocks=keep_last_blocks,
    ).validate()
    inc, exc = re.compile(include), re.compile(exclude)
    reject_in_place_conversion(input_dir, output_dir)
    # Index-driven: a co-located adapter_model.safetensors is never quantized into the rebuilt index, and a per-rank
    # input is rejected before the output exists, which the lazy walks below would do only after.
    checkpoint_shard_files(input_dir)
    reject_quantized_source(input_dir, remedy=_QUANTIZED_SOURCE_REMEDY)
    # Not a flag: the run wrote it beside its weights. Read before any write, so a malformed record stops the export
    # with the output untouched; a source without one leaves the mode unknown.
    record = recorded_lowp(input_dir)
    _reject_scope_off_record(
        record,
        input_dir,
        apply_dense_mlp=apply_dense_mlp,
        apply_moe_experts=apply_moe_experts,
        keep_first_blocks=keep_first_blocks,
        keep_last_blocks=keep_last_blocks,
    )
    activation_precision = None if record is None else record["lowp_activation_precision"]
    view = _resolve_model_view(input_dir, trust_remote_code=trust_remote_code)
    family = view.family
    kept_blocks = _resolve_kept_blocks(input_dir, inc, exc, view.block_count, keep_first_blocks, keep_last_blocks)
    plan = _ExportPlan(
        fmt,
        inc,
        exc,
        kept_blocks,
        apply_dense_mlp,
        apply_moe_experts,
        family,
        input_dir,
        view.live_names,
        compute_dtype,
        export_format,
        dequantized=dequantized,
    )
    plan = replace(plan, compute_dtype=_resolve_compute_dtype(plan))
    _reject_unexportable_tensors(plan)
    _reject_unexportable_experts(
        input_dir,
        inc,
        exc,
        kept_blocks=kept_blocks,
        apply_moe_experts=apply_moe_experts,
        view=view,
    )
    _reject_inconsistent_fused_axes(plan)
    _reject_empty_export(plan)
    targets = None
    if export_format == COMPRESSED_TENSORS:
        engine_modules, weight_modules = _engine_loadable_modules(plan)
        targets = compressed_tensors_targets(engine_modules)
        reject_ambiguous_targets(targets, engine_modules, weight_modules)
    merged_adapter = _is_merged_adapter_checkpoint(input_dir)
    if merged_adapter:
        logger.warning(
            f"{input_dir} merged a LoRA adapter into its base. Training computed the base in {fmt} and the adapter in "
            f"bf16 beside it, and this export quantizes the merged weight, which rounds away part of a small adapter "
            f"delta. To reproduce training, quantize the base the run loaded and serve the adapter beside it."
        )
    input_scales = None
    restated_scope = {
        "apply_dense_mlp": apply_dense_mlp,
        "apply_moe_experts": apply_moe_experts,
        "keep_first_blocks": keep_first_blocks,
        "keep_last_blocks": keep_last_blocks,
    }
    # Modules the scope covers and --include / --exclude keep in high precision, which a pass observed or rounded.
    left_out = _left_out_modules(plan) if calibration_dir is not None or gptq_dir is not None else []
    if calibration_dir is not None:
        _reject_uncalibrated_mtp_head(engine_modules, view.mtp_tail, calibration_dir, exclude)
        scales, input_scales = calibrated_input_scales(
            calibration_dir,
            engine_modules,
            fmt=fmt,
            scope=restated_scope,
            loaded_names=_loaded_module_names(plan, [*engine_modules, *left_out]),
            left_out=left_out,
        )
        plan = replace(plan, input_global_scales=scales)
    if gptq_dir is not None:
        rounded_modules = engine_modules if export_format == COMPRESSED_TENSORS else _selected_matrices(plan)
        _reject_unshared_pair_scales(fmt, export_format, rounded_modules, left_out)
        # A GPTQ pass refuses mtp_loss_weight, the one setting that builds an MTP head, so a stored head has no codes:
        # it keeps round-to-nearest, counted beside the starved experts.
        head = [module for module in rounded_modules if f"{module}.weight" in view.mtp_tail]
        trunk = [module for module in rounded_modules if module not in head]
        gptq = read_gptq_weights(
            gptq_dir,
            trunk,
            fmt=fmt,
            scope=restated_scope,
            compute_dtype=plan.compute_dtype,
            loaded_names=_loaded_module_names(plan, [*trunk, *left_out]),
            left_out=left_out,
        )
        if head:
            gptq.provenance["round_to_nearest_modules"] += len(head)
            gptq.provenance["mtp_head_modules"] = len(head)
            logger.info(
                f"--rounding gptq: the stored MTP head's {len(head)} module(s) (e.g. {head[0]!r}) keep round-to-nearest, "
                f"as a GPTQ pass builds no head."
            )
        plan = replace(plan, gptq=gptq)
    # After the header-only refusals, since it reads the merged partitions' data.
    plan = replace(plan, merged_global_scales=_merged_global_scales(plan))
    if plan.gptq is not None:
        _verify_gptq_sources(plan)
    tally = _ExportTally()
    os.makedirs(output_dir, exist_ok=True)
    # Grouping the walk's entries by shard carries the input's shard layout into the output, one file per input file.
    for shard, entries in groupby(iter_checkpoint_shard_entries(input_dir), key=itemgetter(0)):
        shard_name = os.path.basename(shard)
        out_tensors = _export_shard(entries, plan, tally, verify=verify)
        save_safetensors_file(out_tensors, os.path.join(output_dir, shard_name), metadata=SAFETENSORS_METADATA)
        for key, tensor in out_tensors.items():
            tally.weight_map[key] = shard_name
            tally.total_size += tensor.numel() * tensor.element_size()

    # Refused before the index and the config are written, so the rejected export cannot be loaded.
    if verify and tally.max_relerr > _VERIFY_RELERR_TOL[fmt]:
        raise ValueError(
            f"--verify: {tally.worst_relerr_name!r} round-trips with relerr {tally.max_relerr:.4f}, past the {fmt} "
            f"tolerance {_VERIFY_RELERR_TOL[fmt]}, the format's own error with headroom: its blocks pair outliers with "
            f"elements that round to zero. A run that trained in {fmt} quantized the same values, so a QAT export "
            f"still matches its forward; a checkpoint that never trained in {fmt} would serve another function. "
            f"{output_dir} was stopped before its index and config. Pass --exclude to keep the weight in high "
            f"precision, or drop --verify for a run that trained in {fmt}."
        )

    # Anything but a single model.safetensors needs an index so the renamed keys stay discoverable; keyed on the
    # emitted filenames, since a lone model-00001-of-00001 input would otherwise get neither.
    if set(tally.weight_map.values()) != {SAFETENSORS_WEIGHTS_FILE}:
        write_merged_index(output_dir, tally.weight_map, {"total_size": tally.total_size})
    else:
        remove_stale_checkpoint_files(output_dir, keep={SAFETENSORS_WEIGHTS_FILE})

    scope = {**restated_scope, "kept_blocks": sorted(kept_blocks)}
    # The record's numerics beside the restated scope: the activation operand, the lowp backend, and the expert backend,
    # which under native names whose kernel cast the activations (deepep: DeepGEMM's fp8 1x128, mok: MoK's MXFP8 1x32).
    # None where the source holds no record.
    scope["activation_precision"] = activation_precision
    scope["backend"] = None if record is None else record["lowp_backend"]
    scope[MOE_BACKEND_KEY] = None if record is None else record[MOE_BACKEND_KEY]
    block = FORMAT_BLOCK_SIZE[fmt]
    if dequantized:
        # No manifest and no stamp: the output is a plain checkpoint of the source's dtype and config. A manifest an
        # earlier export left in output_dir would describe blocks it no longer stores; the copy restores a source's own.
        stale_manifest = os.path.join(output_dir, "quantization_config.json")
        if os.path.exists(stale_manifest):
            os.remove(stale_manifest)
        copy_checkpoint_aux_files(input_dir, output_dir)
        logger.info(
            f"--dequantized: wrote the {len(tally.quantized)} weights below as the {export_format} {fmt} export "
            f"serves them, under their own names; {output_dir} loads as a plain checkpoint."
        )
    else:
        _write_manifest(
            input_dir,
            output_dir,
            fmt,
            block,
            tally.quantized,
            tally.weight_axes,
            scope,
            export_format,
            targets,
            lowp_precision=lowp_precision,
            compute_dtype=plan.compute_dtype,
            merged_adapter=merged_adapter,
            input_scales=input_scales,
            rounding=plan.gptq.provenance if plan.gptq is not None else None,
        )
    if input_scales is not None:
        logger.info(
            f"wrote the static input_global_scale of {len(plan.input_global_scales)} modules from "
            f"{input_scales['dir']} ({input_scales['rows']} rows, {input_scales['tokens']} tokens): the config "
            f"declares {fmt} activations quantized under them (W4A4)."
        )
    mtp_head = plan.gptq.provenance.get("mtp_head_modules", 0) if plan.gptq is not None else 0
    _log_export(tally, fmt, verify=verify, mtp_head=mtp_head)
