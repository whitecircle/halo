"""Readers for the low-precision export written from the format definitions alone: OCP MX's e8m0 block exponent and
e2m1 / e4m3 elements, NVFP4's e4m3 block scale over a per-tensor divisor, and the two on-disk layouts. Nothing here
reads ``halo.kernels.lowp``, so a packing or scale bug the quantizer shares with its own ``dequantize`` still shows."""

import json
import os

import torch
from safetensors import safe_open

# The magnitudes a 3-bit e2m1 code indexes; bit 3 is the sign.
E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
# An e8m0 byte is a biased power-of-two exponent; this byte is NaN.
_E8M0_BIAS = 127
_E8M0_NAN = 0xFF


def e8m0_scales(scale: torch.Tensor) -> torch.Tensor:
    """``2^(byte - 127)`` per byte, NaN for ``0xFF``."""
    values = torch.exp2(scale.to(torch.int32).float() - _E8M0_BIAS)
    return values.masked_fill(scale == _E8M0_NAN, float("nan"))


def unpack_e2m1(packed: torch.Tensor, axis: int = -1) -> torch.Tensor:
    """Two e2m1 codes per byte along ``axis``, the even element in the low nibble."""
    moved = packed.movedim(axis, -1)
    codes = torch.stack([moved & 0x0F, moved >> 4], dim=-1).flatten(-2).long()
    values = E2M1_LEVELS[codes & 0x7] * torch.where((codes & 0x8).bool(), -1.0, 1.0)
    return values.movedim(-1, axis)


def _decode(values: torch.Tensor, scale: torch.Tensor, block: int, axis: int) -> torch.Tensor:
    return values * scale.repeat_interleave(block, dim=axis)


def read_safetensors_dir(directory: str) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for name in sorted(os.listdir(directory)):
        if name.endswith(".safetensors"):
            with safe_open(os.path.join(directory, name), framework="pt") as reader:
                tensors.update({key: reader.get_tensor(key) for key in reader.keys()})  # noqa: SIM118
    return tensors


def decode_block_scaled_export(out_dir: str) -> dict[str, torch.Tensor]:
    """Every tensor of a ``block_scaled`` export under its source name: each quantized weight decoded to fp32 on the
    axis and block its manifest records, the rest as stored."""
    raw = read_safetensors_dir(out_dir)
    with open(os.path.join(out_dir, "quantization_config.json")) as f:
        manifest = json.load(f)
    fmt, block = manifest["format"], manifest["block_size"]
    decoded = {}
    for name in manifest["quantized_weights"]:
        base = name[: -len(".weight")] if name.endswith(".weight") else name
        shape = tuple(raw.pop(f"{base}.weight_shape").tolist())
        axis = manifest["weight_axes"].get(name, manifest["contraction_axis"]) % len(shape)
        data, scale = raw.pop(f"{base}.weight_packed"), raw.pop(f"{base}.weight_scale")
        if fmt == "mxfp8":
            values, scale = data.float(), e8m0_scales(scale)
        elif fmt == "mxfp4":
            values, scale = unpack_e2m1(data, axis), e8m0_scales(scale)
        else:
            values, scale = unpack_e2m1(data, axis), scale.float() / raw.pop(f"{base}.weight_global_scale")
        weight = _decode(values, scale, block, axis)
        if tuple(weight.shape) != shape:
            raise AssertionError(f"{name} decodes to {tuple(weight.shape)}, but its manifest records {shape}")
        decoded[name] = weight
    leftover = sorted(key for key in raw if key.endswith(("weight_packed", "weight_scale", "weight_global_scale")))
    if leftover:
        raise AssertionError(f"quantized tensors no manifest entry names: {leftover[:4]}")
    return {**raw, **decoded}


def decode_compressed_tensors_export(out_dir: str) -> dict[str, torch.Tensor]:
    """Every tensor of a compressed-tensors export under its source name, each quantized module's weight decoded to
    fp32 by compressed-tensors' rules (MXFP8's ``weight x scale``, the packed formats' unpack, NVFP4's
    ``scale / global_scale``) at the group size its config declares, the rest as stored."""
    raw = read_safetensors_dir(out_dir)
    with open(os.path.join(out_dir, "config.json")) as f:
        (group,) = json.load(f)["quantization_config"]["config_groups"].values()
    compression, group_size = group["format"], group["weights"]["group_size"]
    decoded = {}
    for module in sorted(key[: -len(".weight_scale")] for key in raw if key.endswith(".weight_scale")):
        scale = raw.pop(f"{module}.weight_scale")
        if compression == "mxfp8-quantized":
            values, scale = raw.pop(f"{module}.weight").float(), e8m0_scales(scale)
        elif compression == "mxfp4-pack-quantized":
            values, scale = unpack_e2m1(raw.pop(f"{module}.weight_packed")), e8m0_scales(scale)
        else:
            values = unpack_e2m1(raw.pop(f"{module}.weight_packed"))
            scale = scale.float() / raw.pop(f"{module}.weight_global_scale")
        decoded[f"{module}.weight"] = _decode(values, scale, group_size, -1)
    return {**raw, **decoded}
