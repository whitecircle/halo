"""A tiny Muse Spark checkpoint in the layout of its NVFP4 release (ModelOpt's export): packed routed experts on the
middle layers and bf16 ones on the first and last, as the release keeps layers 0 and 61. The banks are quantized here
with ModelOpt's max-calibration arithmetic, so no release byte is used. Beside it, the same weights with every packed
bank decoded to bf16 by table lookup, which transformers loads as the reference."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.common.models import TINY_MUSE_SPARK_TEXT_CONFIG
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint

E4M3_MAX = 448.0
E2M1_MAX = 6.0
# e2m1 magnitudes by code 0..7; bit 3 of a code is the sign.
E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
NVFP4_GROUP = 16
TINY_MUSE_SPARK_LAYERS = TINY_MUSE_SPARK_TEXT_CONFIG["num_hidden_layers"]
# The release's split, scaled down: the first and last layers keep bf16 experts.
TINY_MUSE_SPARK_FLOAT_LAYERS = frozenset({0, TINY_MUSE_SPARK_LAYERS - 1})
TINY_MUSE_SPARK_PACKED_LAYERS = frozenset(range(TINY_MUSE_SPARK_LAYERS)) - TINY_MUSE_SPARK_FLOAT_LAYERS
EXPERTS_KEY = "model.language_model.layers.{layer}.mlp.experts.{proj}"
# Each projection's global-scale groups: gate_up's two halves, down's one.
PROJECTION_GROUPS = {"gate_up_proj": 2, "down_proj": 1}
# The up half is drawn wider than the gate half, so the two global scales of every expert sit far apart.
UP_HALF_GAIN = 2.5
# transformers pins these to fp32 as it pins the router; the release stores them in bf16, the router in fp32.
_RESIDUAL_GATE = "_residual_gate.gate"


class PackedBank(NamedTuple):
    """One projection as the release stores it: ``codes`` ``[E, N, K/2]`` (low nibble first), ``block_scales``
    ``[E, N, K/16]`` e4m3, ``global_scale`` ``[E, 2]`` or ``[E]`` fp32 (``weight_scale_2``), ``input_scale`` alike."""

    codes: torch.Tensor
    block_scales: torch.Tensor
    global_scale: torch.Tensor
    input_scale: torch.Tensor


def _round_e2m1(scaled: torch.Tensor) -> torch.Tensor:
    """uint8 codes of values already divided by their scale: the nearest e2m1 level, ties to the even code, saturating
    at 6, the sign kept for a value rounding to zero."""
    levels = torch.tensor(E2M1_LEVELS)
    distance = (scaled.abs().clamp(max=E2M1_MAX)[..., None] - levels).abs()
    nearest = distance == distance.min(dim=-1, keepdim=True).values
    code_parity = torch.arange(len(E2M1_LEVELS)) % 2
    magnitude = (nearest * (2 - code_parity)).argmax(dim=-1).to(torch.uint8)
    return magnitude | ((scaled < 0).to(torch.uint8) << 3)


def quantize_modelopt_nvfp4(weight: torch.Tensor, groups: int, generator: torch.Generator) -> PackedBank:
    """``weight`` ``[E, N, K]`` the way ModelOpt's max calibration stores it: a global scale ``amax / (448 * 6)`` per
    expert and row group, one e4m3 scale ``amax16 / (6 * global)`` per 16 elements along ``K`` (an all-zero block takes
    1.0), and each element rounded to e2m1 by its block's scale times the global."""
    w = weight.float()
    experts, rows, width = w.shape
    amax = w.reshape(experts, groups, -1).abs().amax(dim=-1)
    global_scale = amax / (E4M3_MAX * E2M1_MAX)
    per_row = global_scale.repeat_interleave(rows // groups, dim=1)[..., None]
    blocks = w.reshape(experts, rows, width // NVFP4_GROUP, NVFP4_GROUP)
    block_amax = blocks.abs().amax(dim=-1)
    raw = torch.where(block_amax == 0, 1.0, block_amax / (E2M1_MAX * per_row))
    block_scales = raw.clamp(2.0**-9, E4M3_MAX).to(torch.float8_e4m3fn)
    codes = _round_e2m1(blocks / (block_scales.float() * per_row)[..., None]).reshape(experts, rows, width)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    # A static activation scale per expert and group, which a weight-only dequantization never reads.
    input_scale = (torch.rand(experts, generator=generator) * 0.05 + 0.01)[:, None].expand(experts, groups)
    if groups == 1:
        return PackedBank(packed, block_scales, global_scale[:, 0].contiguous(), input_scale[:, 0].contiguous())
    return PackedBank(packed, block_scales, global_scale.contiguous(), input_scale.contiguous())


def decode_modelopt_nvfp4(bank: PackedBank) -> torch.Tensor:
    """bf16 ``[E, N, K]``: each code's e2m1 value times its block scale times the global of its row's group."""
    levels = torch.tensor(E2M1_LEVELS)
    codes = torch.stack([bank.codes & 0x0F, bank.codes >> 4], dim=-1).flatten(-2).long()
    values = levels[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    experts, rows, width = values.shape
    global_scale = bank.global_scale.reshape(experts, -1)
    per_row = global_scale[:, torch.arange(rows) // (rows // global_scale.shape[1])]
    scale = (bank.block_scales.float() * per_row[..., None]).repeat_interleave(NVFP4_GROUP, dim=-1)
    return (values * scale).to(torch.bfloat16)


def _widen_up_halves(model) -> None:
    with torch.no_grad():
        for layer in TINY_MUSE_SPARK_PACKED_LAYERS:
            gate_up = model.model.language_model.layers[layer].mlp.experts.gate_up_proj
            gate_up[:, gate_up.shape[1] // 2 :] *= UP_HALF_GAIN


def _read_shards(directory: str) -> tuple[dict[str, dict[str, torch.Tensor]], dict]:
    """Every ``*.safetensors`` file of ``directory`` by name, and its index's metadata: a model under the tiny shard
    size (a word-level vocab) saves one ``model.safetensors`` and no index."""
    shards: dict[str, dict[str, torch.Tensor]] = {}
    for path in sorted(Path(directory).glob("*.safetensors")):
        with safe_open(path, framework="pt") as handle:
            shards[path.name] = {key: handle.get_tensor(key) for key in handle.keys()}  # noqa: SIM118 - not a mapping
    index_path = Path(directory) / "model.safetensors.index.json"
    metadata = json.loads(index_path.read_text()).get("metadata", {}) if index_path.exists() else {}
    return shards, metadata


def _write_shards(directory: str, shards: dict[str, dict[str, torch.Tensor]], metadata: dict) -> None:
    os.makedirs(directory, exist_ok=True)
    for shard, tensors in shards.items():
        save_file(tensors, os.path.join(directory, shard), metadata={"format": "pt"})
    total_size = sum(
        tensor.numel() * tensor.element_size() for tensors in shards.values() for tensor in tensors.values()
    )
    index = {
        "metadata": {**metadata, "total_size": total_size},
        "weight_map": {key: shard for shard, tensors in shards.items() for key in sorted(tensors)},
    }
    with open(os.path.join(directory, "model.safetensors.index.json"), "w") as handle:
        json.dump(index, handle, indent=2)


def _quantization_config() -> dict:
    """The release's: ModelOpt NVFP4 at group 16, the bf16 layers, attention and head excluded."""
    excluded = [f"layers.{layer}." for layer in sorted(TINY_MUSE_SPARK_FLOAT_LAYERS)] + ["self_attn", "lm_head"]
    return {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": NVFP4_GROUP, "exclude_modules": excluded}


def write_tiny_muse_spark_release(release_dir: str, reference_dir: str, seed: int = 0, *, tokenizer=None) -> None:
    """``release_dir``: the release layout with an index (packed banks with their ``_weight_scale``, ``_weight_scale_2`` and
    ``_input_scale`` sidecars, the router in fp32, a modelopt ``quantization_config`` and ``hf_quant_config.json``).
    ``reference_dir``: the same weights with the packed banks decoded to bf16, loadable by ``from_pretrained``."""
    build_tiny_family_checkpoint(
        TINY_MOE_FAMILIES["muse_spark"], reference_dir, tokenizer, seed, fp32_pins=True, edit=_widen_up_halves
    )
    generator = torch.Generator().manual_seed(seed)
    release, metadata = _read_shards(reference_dir)
    for tensors in release.values():
        for key in [key for key in tensors if key.endswith(_RESIDUAL_GATE)]:
            tensors[key] = tensors[key].to(torch.bfloat16)
    reference = {shard: dict(tensors) for shard, tensors in release.items()}
    for shard, tensors in release.items():
        for layer in sorted(TINY_MUSE_SPARK_PACKED_LAYERS):
            for proj, groups in PROJECTION_GROUPS.items():
                key = EXPERTS_KEY.format(layer=layer, proj=proj)
                if key not in tensors:
                    continue
                bank = quantize_modelopt_nvfp4(tensors.pop(key), groups, generator)
                tensors[key] = bank.codes.contiguous()
                tensors[f"{key}_weight_scale"] = bank.block_scales.contiguous()
                tensors[f"{key}_weight_scale_2"] = bank.global_scale
                tensors[f"{key}_input_scale"] = bank.input_scale
                reference[shard][key] = decode_modelopt_nvfp4(bank)
    _write_shards(reference_dir, reference, metadata)
    _write_shards(release_dir, release, metadata)
    for name in os.listdir(reference_dir):
        if not name.endswith(".safetensors") and name not in ("model.safetensors.index.json", "config.json"):
            shutil.copy(os.path.join(reference_dir, name), os.path.join(release_dir, name))
    config = json.loads((Path(reference_dir) / "config.json").read_text())
    config["quantization_config"] = _quantization_config()
    (Path(release_dir) / "config.json").write_text(json.dumps(config, indent=2))
    quantization = {key: value for key, value in _quantization_config().items() if key != "quant_method"}
    hf_quant = {"quant_method": "modelopt", "quantization": quantization}
    (Path(release_dir) / "hf_quant_config.json").write_text(json.dumps(hf_quant, indent=2))
