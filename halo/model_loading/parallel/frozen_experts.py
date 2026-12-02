"""``frozen_quantized_experts`` on the lazy EP load: before planning, each fused expert container on the meta shell
that the release stores packed trades its bf16 expert weights for buffers in the release's layout (the family spec's
``frozen_expert_slots``), so each rank streams its expert slice of the packed bytes and scales unchanged, a buffer
keeping its stored dtype. A container the release stores as floats keeps its parameters."""

from __future__ import annotations

import logging
import re

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers.conversion_mapping import get_checkpoint_conversion_mapping

from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.distributed.expert_parallel.families.roster import frozen_bank_families
from halo.model_loading.finalization import get_quant_method
from halo.model_loading.lazy_safetensors.conversion import dequantizes_loop_experts
from halo.model_loading.lazy_safetensors.conversion_selection import family_key_mapping
from halo.models.introspection.config_access import config_model_types
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.models.moe.family_specs import FrozenExpertSlot, MoEFamilySpec, find_moe_family_spec_for_config

logger = logging.getLogger(__name__)

_HEADER_FORMATS = {"U8": "nvfp4", "F8_E4M3": "mxfp8"}
_FLOAT_HEADERS = frozenset({"BF16", "F16", "F32"})
_SAFETENSORS_DTYPES = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32}


def supports_frozen_experts(spec: MoEFamilySpec | None) -> bool:
    """Whether ``spec``'s EP layer holds frozen banks, which the family's ``frozen_expert_slots`` lay out."""
    return spec in frozen_bank_families()


def reject_frozen_experts_family(config) -> None:
    """Refuse ``frozen_quantized_experts`` on a model whose family's EP layer holds no frozen banks."""
    if not supports_frozen_experts(find_moe_family_spec_for_config(config)):
        raise ValueError(
            f"frozen_quantized_experts keeps a release's NVFP4/MXFP8 expert layout, which is implemented for "
            f"{[spec.model_types[0] for spec in frozen_bank_families()]}; this checkpoint is "
            f"{getattr(config, 'model_type', None)!r}."
        )


def reject_frozen_expert_lora(config, expert_lora: ExpertLoraSpec | None) -> None:
    """Refuse expert LoRA targets over the frozen banks of a family that declares them without an export."""
    spec = find_moe_family_spec_for_config(config)
    if expert_lora is None or spec is None or spec.frozen_expert_lora_refusal is None:
        return
    raise ValueError(
        f"frozen_quantized_experts on {config.model_type!r} refuses expert LoRA targets (the "
        f"{', '.join(sorted(expert_lora.projections))} projections here): {spec.frozen_expert_lora_refusal}. Keep "
        f"lora_target_modules on the attention, or train expert adapters without frozen_quantized_experts."
    )


def reject_packed_release_without_frozen_experts(config) -> None:
    """Refuse, with ``frozen_quantized_experts`` off, a release whose experts only frozen banks hold: its family declares
    frozen slots for the quantization its ``quantization_config`` names, and no transformers conversion for its model
    types dequantizes them (Inkling-2-Mini's does, and loads as bf16)."""
    spec = find_moe_family_spec_for_config(config)
    method = get_quant_method(getattr(config, "quantization_config", None))
    if spec is None or method not in {slot.sidecars.quant_method for slot in spec.frozen_expert_slots}:
        return
    conversions = (
        entry
        for model_type in config_model_types(config)
        for entry in get_checkpoint_conversion_mapping(model_type) or ()
    )
    if any(map(dequantizes_loop_experts, conversions)):
        return
    raise ValueError(
        f"{config.model_type!r} declares quantization_config quant_method {method!r}: its routed experts are stored "
        f"packed, and no transformers conversion for this family dequantizes them, so a load without "
        f"frozen_quantized_experts reads packed codes into bf16 expert weights and either fails after the read or "
        f"loads wrong experts. Set frozen_quantized_experts: true, with expert_parallel_size >= 2 and use_peft: true "
        f"with a LoRA target outside the routed experts."
    )


class _HeaderReader:
    def __init__(self, model_path: str):
        self._weights = resolve_checkpoint_weights(model_path)
        self._handles: dict[str, object] = {}

    def __call__(self, key: str) -> tuple[str, tuple[int, ...]]:
        shard = self._weights.weight_map.get(key)
        if shard is None:
            raise ValueError(f"frozen_quantized_experts: the checkpoint has no {key!r}")
        handle = self._handles.get(shard)
        if handle is None:
            handle = self._handles[shard] = safe_open(self._weights.path(shard), framework="pt")
        view = handle.get_slice(key)
        return view.get_dtype(), tuple(view.get_shape())


def _meta_buffer(owner: nn.Module, name: str, header: tuple[str, tuple[int, ...]], key: str) -> None:
    dtype_name, shape = header
    dtype = _SAFETENSORS_DTYPES.get(dtype_name)
    if dtype is None:
        raise ValueError(f"frozen_quantized_experts: {key!r} is stored as {dtype_name}, which no slot holds")
    owner.register_buffer(name, torch.empty(shape, dtype=dtype, device="meta"))


def _swap_in_packed_slot(
    module: nn.Module, slot: FrozenExpertSlot, disk_key: str, weight_header: tuple[str, tuple[int, ...]], header
) -> None:
    """Swap ``slot``'s bf16 parameter on ``module`` for meta buffers of the packed weight and its sidecars."""
    sidecars = slot.sidecars
    del module._parameters[slot.weight]
    _meta_buffer(module, slot.weight, weight_header, disk_key)
    block_key = f"{disk_key}{sidecars.block_scale}"
    _meta_buffer(module, slot.scale, header(block_key), block_key)
    if _HEADER_FORMATS[weight_header[0]] != "nvfp4":
        return
    global_key = f"{disk_key}{sidecars.global_scale}"
    _meta_buffer(module, slot.global_scale, header(global_key), global_key)
    if sidecars.global_denominator is not None:
        denominator_key = f"{disk_key}{sidecars.global_denominator}"
        _meta_buffer(module, slot.global_denominator, header(denominator_key), denominator_key)


def apply_frozen_bank_slots(model: nn.Module, model_path: str) -> None:
    """Swap the bf16 weights of every fused expert container the release stores packed, on the meta ``model``, for
    release-layout buffers sized from the checkpoint's headers; a container already holding them is left alone, and
    one stored as floats keeps its parameters. Refuses a container whose projections mix packed and float tensors, and
    a checkpoint with no packed container, as there is nothing to keep frozen."""
    reject_frozen_experts_family(model.config)
    slots = find_moe_family_spec_for_config(model.config).frozen_expert_slots
    weights = resolve_checkpoint_weights(model_path)
    disk_to_model, _ = family_key_mapping(model, list(weights.weight_map))
    model_to_disk = {target: disk for disk, target in disk_to_model.items()}
    header = _HeaderReader(model_path)
    converted = held = 0
    float_keys: list[str] = []
    for name, module in model.named_modules():
        if all(slot.weight in module._buffers for slot in slots):
            held += 1
            continue
        if not all(isinstance(module._parameters.get(slot.weight), nn.Parameter) for slot in slots):
            continue
        disk_keys = []
        for slot in slots:
            disk_key = model_to_disk.get(f"{name}.{slot.weight}")
            if disk_key is None:
                raise ValueError(f"frozen_quantized_experts: no checkpoint key loads {name}.{slot.weight}")
            disk_keys.append(disk_key)
        headers = [header(disk_key) for disk_key in disk_keys]
        stored = [dtype for dtype, _shape in headers]
        if all(dtype in _FLOAT_HEADERS for dtype in stored):
            float_keys.append(disk_keys[0])
            continue
        if not all(dtype in _HEADER_FORMATS for dtype in stored):
            raise ValueError(
                f"frozen_quantized_experts: {name} stores {disk_keys} as {stored}. A frozen bank needs a layer's expert "
                f"projections all packed (NVFP4 or MXFP8), and a layer whose experts are all floats keeps them. "
                f"Export the checkpoint again with every layer's expert projections in one format."
            )
        for slot, disk_key, weight_header in zip(slots, disk_keys, headers, strict=True):
            _swap_in_packed_slot(module, slot, disk_key, weight_header, header)
        converted += 1
    if not converted and not held:
        if float_keys:
            raise ValueError(
                f"frozen_quantized_experts: every expert tensor is stored as a float (e.g. {float_keys[0]!r}), not a "
                f"packed NVFP4 or MXFP8 tensor. A bf16 checkpoint trains without frozen_quantized_experts."
            )
        raise ValueError("frozen_quantized_experts: the model has no fused expert container to keep frozen")
    unread = [rf"\.{re.escape(slot.hub_stem + suffix)}$" for slot in slots for suffix in slot.sidecars.unread]
    if unread:
        # The planner reads the shell's own list, so these sidecars load nowhere and report as unexpected nowhere.
        ignored = getattr(model, "_keys_to_ignore_on_load_unexpected", None) or ()
        model._keys_to_ignore_on_load_unexpected = list(dict.fromkeys([*ignored, *unread]))
    if converted:
        kept = f", {len(float_keys)} keep the release's float experts" if float_keys else ""
        logger.info(f"frozen_quantized_experts: {converted} expert containers keep the release's packed layout{kept}")
