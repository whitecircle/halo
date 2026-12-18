"""FlexAttention tile sets by GPU: a kernel's tiles for compute capability 10.x, for a GPU with more than 99 KiB of
shared memory per block where they fit, and for one with exactly 99 KiB (compute capability 8.6, 8.9 and 12.x)."""

from __future__ import annotations

from typing import NamedTuple

import torch

# The shared memory per block of compute capability 8.6, 8.9 and 12.x, the least any tile set is sized for.
COMPACT_SHARED_MEMORY_BYTES = 99 * 1024


class FlexTiles(NamedTuple):
    """One kernel's ``kernel_options`` per GPU class, ``None`` for FlexAttention's defaults. ``above_compact_needs`` is
    the most shared memory per block ``above_compact`` needs on any GPU, from a cross-compile for each target; a GPU
    above 99 KiB that allows less takes ``compact``. ``None`` where ``above_compact`` fits each GPU above 99 KiB."""

    sm100: dict | None
    above_compact: dict | None
    compact: dict | None
    above_compact_needs: int | None = None


def resolve_flex_tiles(tiles: FlexTiles, *, kernel: str, remedy: str) -> dict | None:
    """The tiles of this process's GPU, ``None`` without CUDA. Never keyed on a length, which would be a guard the
    compiled kernel recompiles on. Raises ``RuntimeError`` naming ``kernel`` and ``remedy`` on a GPU with less than
    99 KiB of shared memory per block."""
    if not torch.cuda.is_available():
        return None
    if torch.cuda.get_device_capability()[0] == 10:
        return tiles.sm100
    shared_memory = torch.cuda.get_device_properties().shared_memory_per_block_optin
    if shared_memory < COMPACT_SHARED_MEMORY_BYTES:
        raise RuntimeError(
            f"{kernel}: this GPU allows {shared_memory} B of shared memory per block, under the "
            f"{COMPACT_SHARED_MEMORY_BYTES} B its smallest FlexAttention tiles are sized for. {remedy}"
        )
    needs = tiles.above_compact_needs
    if shared_memory > COMPACT_SHARED_MEMORY_BYTES and (needs is None or shared_memory >= needs):
        return tiles.above_compact
    return tiles.compact
