"""Streaming fp8 to bf16 conversion of a released checkpoint, and the per-release :class:`DequantRules`: GLM-5's
block-wise grid and Mistral 3/4's static per-matrix scales."""

import logging
import math
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import torch
from safetensors import safe_open

from halo.checkpoint.config_export import write_config_json
from halo.checkpoint.format import DEFAULT_MAX_SHARD_SIZE
from halo.checkpoint.reading import (
    FP8_HEADER_DTYPE,
    SAFETENSORS_FLOAT_DTYPES,
    checkpoint_shard_files,
    header_nbytes,
    header_numel,
    iter_checkpoint_shards,
    read_checkpoint_config,
)
from halo.checkpoint.tools.offline_export import (
    copy_checkpoint_aux_files,
    preflight_resource_warning,
    reject_in_place_conversion,
    reject_source_without_fp8,
    resolve_checkpoint_source,
)
from halo.checkpoint.writing import StreamingShardWriter, cast_to_save_dtype
from halo.kernels.lowp.block_fp8 import SCALE_SUFFIX
from halo.kernels.lowp.static_fp8 import dequantize_static_fp8, is_static_fp8_sidecar, static_fp8_scale_fits

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DequantRules:
    """One fp8 release's rules: scale spelling and layouts, the dequantization, an unquantized tensor's size."""

    scale_suffix: str
    is_sidecar: Callable[[str], bool]
    validate_scale: Callable[[str, tuple[int, ...], tuple[int, ...]], None]
    convert: Callable[[str, torch.Tensor, torch.Tensor | None], torch.Tensor]
    passthrough_nbytes: Callable[[Any], int] = header_nbytes


def _dequantized_output_bytes(source: str, rules: DequantRules) -> int:
    """Validate every shard's headers before any write, so a fault fails here, not hours in; returns the bytes the
    dequantized tensors take."""
    scale_suffix = rules.scale_suffix
    output_bytes = 0
    for shard, reader in iter_checkpoint_shards(source):
        headers = {name: reader.get_slice(name) for name in reader.keys()}  # noqa: SIM118 - not a mapping
        for name in sorted(headers):
            if rules.is_sidecar(name):
                if name.endswith(scale_suffix) and name[: -len(scale_suffix)] not in headers:
                    raise ValueError(f"{name} has no co-located weight in {os.path.basename(shard)}")
                continue
            header = headers[name]
            if header.get_dtype() != FP8_HEADER_DTYPE:
                output_bytes += rules.passthrough_nbytes(header)
                continue
            scale = headers.get(f"{name}{scale_suffix}")
            if scale is None:
                raise ValueError(f"FP8 tensor {name} has no co-located {name}{scale_suffix}")
            rules.validate_scale(name, tuple(header.get_shape()), tuple(scale.get_shape()))
            output_bytes += header_numel(header) * torch.bfloat16.itemsize
    return output_bytes


def _preflight_dequant_shards(source: str, output_dir: str, *, tool: str, rules: DequantRules) -> int:
    output_bytes = _dequantized_output_bytes(source, rules)
    preflight_resource_warning(tool, output_dir, disk_bytes=output_bytes, ram_bytes=None)
    return output_bytes


def _iter_dequantized_tensors(input_shards: list[str], rules: DequantRules) -> Iterator[tuple[str, torch.Tensor]]:
    """``(name, tensor)`` for every weight of ``input_shards`` through ``rules.convert``, sidecars dropped, shard by shard
    in sorted key order, so reruns write identical files."""
    for index, shard_path in enumerate(input_shards, start=1):
        logger.info("Dequantizing input shard %d/%d: %s", index, len(input_shards), os.path.basename(shard_path))
        with safe_open(shard_path, framework="pt", device="cpu") as shard:
            keys = set(shard.keys())
            for name in sorted(keys):
                if rules.is_sidecar(name):
                    continue
                tensor = shard.get_tensor(name)
                scale_name = f"{name}{rules.scale_suffix}"
                scale = shard.get_tensor(scale_name) if scale_name in keys else None
                if scale is None and tensor.dtype == torch.float8_e4m3fn:
                    raise ValueError(f"FP8 tensor {name} has no co-located {scale_name}")
                yield name, rules.convert(name, tensor, scale)


def _stream_dequantized_checkpoint(
    input_shards: list[str], output_dir: str, *, rules: DequantRules, max_shard_size: str
) -> int:
    """Stream every weight through ``rules.convert`` into a new HF checkpoint."""
    os.makedirs(output_dir, exist_ok=False)
    with StreamingShardWriter(output_dir, max_shard_size, enabled=True) as writer:
        for name, tensor in _iter_dequantized_tensors(input_shards, rules):
            writer.add(name, tensor)
        return writer.close_as_hf_checkpoint()


def _drop_quantization_config(output_dir: str) -> None:
    """Drop the ``quantization_config`` a dequantized checkpoint's bf16 weights no longer answer to."""
    config = read_checkpoint_config(output_dir)
    config.pop("quantization_config", None)
    config["dtype"] = "bfloat16"
    write_config_json(output_dir, config)


def _copy_dequantized_assets(source: str, output_dir: str) -> None:
    """Carry the non-weight files across, then :func:`_drop_quantization_config`."""
    copy_checkpoint_aux_files(source, output_dir)
    _drop_quantization_config(output_dir)


@dataclass(frozen=True)
class DequantizedStream:
    """An fp8 release read as its bf16 conversion, for a tool that writes the tensors itself (the streaming LoRA merge
    folds an adapter into them). :meth:`open` validates every shard's headers first, as the converter's preflight does,
    so nothing is written from a release with a missing or misfit scale."""

    source: str
    rules: DequantRules
    output_bytes: int

    @classmethod
    def open(cls, source: str, rules: DequantRules) -> "DequantizedStream":
        return cls(source, rules, _dequantized_output_bytes(source, rules))

    def is_sidecar(self, name: str) -> bool:
        return self.rules.is_sidecar(name)

    def tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """The converter's stream: the same tensors, keys and order it writes."""
        return _iter_dequantized_tensors(checkpoint_shard_files(self.source), self.rules)

    def finish_config(self, output_dir: str) -> None:
        """The written ``config.json`` as the converter leaves it: no ``quantization_config``, dtype bfloat16."""
        _drop_quantization_config(output_dir)


def run_dequant_conversion(
    model_id: str,
    output_dir: str,
    *,
    tool: str,
    rules: Callable[[str], DequantRules],
    revision: str | None = None,
    max_shard_size: str = DEFAULT_MAX_SHARD_SIZE,
) -> None:
    """Stream an fp8 release into its bf16 checkpoint; ``rules`` is called with the resolved source."""
    source = resolve_checkpoint_source(model_id, revision)
    destination = os.path.abspath(output_dir)

    input_shards = checkpoint_shard_files(source)
    reject_in_place_conversion(source, destination)

    conversion = rules(source)
    reject_source_without_fp8(source, tool=tool)
    output_bytes = _preflight_dequant_shards(source, destination, tool=tool, rules=conversion)
    logger.info("Validated %d input shards; BF16 output will be %.1f GiB", len(input_shards), output_bytes / 1024**3)

    total_bytes = _stream_dequantized_checkpoint(
        input_shards, destination, rules=conversion, max_shard_size=max_shard_size
    )
    _copy_dequantized_assets(source, destination)
    logger.info("Conversion complete: %.2f GiB written to %s", total_bytes / 1024**3, destination)


def _read_block_shape(source: str) -> tuple[int, int]:
    """The fp8 block shape the checkpoint's own config declares; also the gate on the quant scheme."""
    quant = read_checkpoint_config(source).get("quantization_config")
    if quant is None:
        raise ValueError(
            f"{source}/config.json declares no quantization_config — the checkpoint is not the fp8 "
            f"release this tool dequantizes. An already-BF16 checkpoint trains directly; point "
            f"model_name_or_path at it instead."
        )
    block = quant.get("weight_block_size")
    if quant.get("quant_method") != "fp8" or quant.get("fmt", "e4m3") != "e4m3" or not block or len(block) != 2:
        raise ValueError(
            f"Unsupported quantization scheme {quant} in {source} — this tool implements fp8-e4m3 "
            f"block-wise dequantization only."
        )
    return int(block[0]), int(block[1])


def dequantize_block_fp8(
    weight: torch.Tensor, scale_inv: torch.Tensor, block_shape: tuple[int, int], name: str
) -> torch.Tensor:
    """One fp8 tensor times its per-block scale grid, in fp32, rounded once to bf16."""
    if weight.dim() != 2:
        raise ValueError(f"{name}: fp8 block dequantization expects a 2D weight, got {tuple(weight.shape)}")
    rows, cols = weight.shape
    block_rows, block_cols = block_shape
    grid = (math.ceil(rows / block_rows), math.ceil(cols / block_cols))
    if tuple(scale_inv.shape) != grid:
        raise ValueError(
            f"{name}: scale grid {tuple(scale_inv.shape)} does not match "
            f"ceil({rows}/{block_rows}) x ceil({cols}/{block_cols}) = {grid}"
        )
    # Expand then crop, so a tail block short of the block size still gets its own scale entry.
    scales = scale_inv.float().repeat_interleave(block_rows, dim=0)[:rows]
    scales = scales.repeat_interleave(block_cols, dim=1)[:, :cols]
    return (weight.float() * scales).to(torch.bfloat16)


def block_fp8_rules(source: str) -> DequantRules:
    """Block-wise fp8 with the grid the source's config declares; a 2-D weight's grid must be
    ``ceil(rows/block) x ceil(cols/block)``."""
    block_shape = _read_block_shape(source)
    logger.info("FP8 block grid from %s/config.json: %dx%d", source, *block_shape)

    def validate_scale(name: str, shape: tuple[int, ...], scale_shape: tuple[int, ...]) -> None:
        grid = tuple(math.ceil(dim / block) for dim, block in zip(shape, block_shape, strict=False))
        if len(shape) != 2 or scale_shape != grid:
            raise ValueError(
                f"{name}: weight {list(shape)} with scale grid {list(scale_shape)} does not fit blocks of "
                f"{block_shape} (expected grid {list(grid)})"
            )

    def convert(name: str, tensor: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
        return tensor if scale is None else dequantize_block_fp8(tensor, scale, block_shape, name)

    return DequantRules(
        scale_suffix=SCALE_SUFFIX,
        # Matched exactly: GLM-5 also stores real weights named ``hc_attn_scale`` / ``hc_ffn_scale``.
        is_sidecar=lambda name: name.endswith(SCALE_SUFFIX),
        validate_scale=validate_scale,
        convert=convert,
    )


def _convert_static_fp8(name: str, tensor: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    return cast_to_save_dtype(tensor) if scale is None else dequantize_static_fp8(tensor, scale, name)


def static_fp8_rules(_source: str) -> DequantRules:
    """Per-matrix or per-expert static scales; unquantized floats land as bf16, so the preflight sizes them so."""

    def validate_scale(name: str, shape: tuple[int, ...], scale_shape: tuple[int, ...]) -> None:
        if not static_fp8_scale_fits(shape, scale_shape):
            raise ValueError(f"Unsupported FP8 scale layout for {name}: weight={shape}, scale={scale_shape}")

    def passthrough_nbytes(header) -> int:
        if header.get_dtype() in SAFETENSORS_FLOAT_DTYPES:
            return header_numel(header) * torch.bfloat16.itemsize
        return header_nbytes(header)

    return DequantRules(
        scale_suffix=SCALE_SUFFIX,
        is_sidecar=is_static_fp8_sidecar,
        validate_scale=validate_scale,
        convert=_convert_static_fp8,
        passthrough_nbytes=passthrough_nbytes,
    )
