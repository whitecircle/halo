#!/usr/bin/env python
"""Rows of Muse Spark Open's NVFP4 release, decoded by ``FrozenExpertBank`` with the release's own per-half global
scale, against the same rows of the bf16 release. Opt-in (``HALO_TEST_MUSE_SPARK_NVFP4_READS=1``) and online only: it
reads about 70 KiB of the two public releases by HTTP range at their pinned revisions, and stores none of it."""

import json
import struct
import urllib.request

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub import constants as hub_constants
from huggingface_hub import hf_hub_url

from halo.env import env_flag
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from tests.common.models import (
    MUSE_SPARK_OPEN,
    MUSE_SPARK_OPEN_NVFP4,
    MUSE_SPARK_OPEN_NVFP4_REVISION,
    PINNED_REVISIONS,
)

pytestmark = pytest.mark.skipif(
    not env_flag("HALO_TEST_MUSE_SPARK_NVFP4_READS") or hub_constants.HF_HUB_OFFLINE,
    reason="reads the public releases from the Hub: set HALO_TEST_MUSE_SPARK_NVFP4_READS=1, online",
)

_LAYER = "model.language_model.layers.1.mlp.experts."
# The shards holding layer 1's experts at the pinned revisions.
_NVFP4_SHARDS = {
    "gate_up_proj": "model-00005-of-00127.safetensors",
    "gate_up_proj_weight_scale": "model-00006-of-00127.safetensors",
    "gate_up_proj_weight_scale_2": "model-00006-of-00127.safetensors",
    "down_proj": "model-00006-of-00127.safetensors",
    "down_proj_weight_scale": "model-00006-of-00127.safetensors",
    "down_proj_weight_scale_2": "model-00006-of-00127.safetensors",
}
_BF16_SHARD = "model-00002-of-00065.safetensors"
_ITEM_BYTES = {"U8": 1, "F8_E4M3": 1, "BF16": 2, "F32": 4}
_TORCH_DTYPES = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16, "F32": torch.float32}
# Within the decode's measured 0.092-0.098 per row (cosine 0.9952-0.9958) on these rows.
_REL_L2_MAX, _COSINE_MIN = 0.1, 0.995


class _Shard:
    """One safetensors file of a pinned Hub revision, read by byte range."""

    def __init__(self, repo: str, revision: str, filename: str):
        self._url = hf_hub_url(repo, filename, revision=revision)
        (length,) = struct.unpack("<Q", self._read(0, 8))
        self._data_start = 8 + length
        self._header = json.loads(self._read(8, length))

    def _read(self, start: int, size: int) -> bytes:
        request = urllib.request.Request(
            self._url, headers={"Range": f"bytes={start}-{start + size - 1}", "User-Agent": "halo-tests"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        assert len(data) == size, f"asked {size} bytes of {self._url}, got {len(data)}"
        return data

    def rows(self, tensor: str, first: int, count: int) -> torch.Tensor:
        """Rows ``[first, first + count)`` of ``tensor`` flattened to 2-D on its last axis."""
        meta = self._header[_LAYER + tensor]
        width = meta["shape"][-1]
        row_bytes = width * _ITEM_BYTES[meta["dtype"]]
        start = self._data_start + meta["data_offsets"][0] + first * row_bytes
        raw = bytearray(self._read(start, count * row_bytes))
        return torch.frombuffer(raw, dtype=_TORCH_DTYPES[meta["dtype"]]).reshape(count, width)


@pytest.fixture(scope="module")
def shards() -> dict[str, _Shard]:
    nvfp4 = {
        name: _Shard(MUSE_SPARK_OPEN_NVFP4, MUSE_SPARK_OPEN_NVFP4_REVISION, name)
        for name in set(_NVFP4_SHARDS.values())
    }
    bf16 = _Shard(MUSE_SPARK_OPEN, PINNED_REVISIONS[MUSE_SPARK_OPEN], _BF16_SHARD)
    return {"bf16": bf16, **{tensor: nvfp4[name] for tensor, name in _NVFP4_SHARDS.items()}}


def _row(shards, tensor: str, expert: int, row: int, rows_per_expert: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A packed row (codes and block scales) of ``tensor`` for ``expert``."""
    first = expert * rows_per_expert + row
    return shards[tensor].rows(tensor, first, 1), shards[f"{tensor}_weight_scale"].rows(
        f"{tensor}_weight_scale", first, 1
    )


def _gate_up_bank(shards, expert: int, global_scale: torch.Tensor) -> FrozenExpertBank:
    """The expert's first gate row and first up row as a two-row bank, so its ``[1, 2]`` global splits them in half."""
    rows = [_row(shards, "gate_up_proj", expert, row, 8192) for row in (0, 4096)]
    codes = torch.cat([codes for codes, _ in rows])[None]
    scales = torch.cat([scales for _, scales in rows])[None]
    return FrozenExpertBank("nvfp4", codes, scales, global_scale)


def _bf16_rows(shards, tensor: str, expert: int, rows: tuple[int, ...], rows_per_expert: int) -> torch.Tensor:
    return torch.cat([shards["bf16"].rows(tensor, expert * rows_per_expert + row, 1) for row in rows]).float()


def _rel_l2_and_cosine(decoded: torch.Tensor, reference: torch.Tensor) -> list[tuple[float, float]]:
    return [
        (((d - r).norm() / r.norm()).item(), F.cosine_similarity(d, r, dim=0).item())
        for d, r in zip(decoded.float(), reference, strict=True)
    ]


def test_the_banks_decode_the_nvfp4_release_to_the_bf16_releases_rows(shards):
    """Expert 0's first gate and up rows through its ``[E, 2]`` global, and the first down row of experts 0 and 137.
    Controls: the halves' scales swapped, and the high nibble read first."""
    gate_up_global = shards["gate_up_proj_weight_scale_2"].rows("gate_up_proj_weight_scale_2", 0, 1)
    assert gate_up_global[0, 0] != gate_up_global[0, 1], "premise: expert 0's gate and up halves scale apart"
    gate_up_reference = _bf16_rows(shards, "gate_up_proj", 0, (0, 4096), 8192)
    gate_up = _gate_up_bank(shards, 0, gate_up_global)
    results = _rel_l2_and_cosine(gate_up.dequantize_linear()[0], gate_up_reference)
    down_global = shards["down_proj_weight_scale_2"].rows("down_proj_weight_scale_2", 0, 1).reshape(-1)
    for expert in (0, 137):
        codes, scales = _row(shards, "down_proj", expert, 0, 4096)
        bank = FrozenExpertBank("nvfp4", codes[None], scales[None], down_global[expert : expert + 1])
        results += _rel_l2_and_cosine(bank.dequantize_linear()[0], _bf16_rows(shards, "down_proj", expert, (0,), 4096))
    assert all(rel < _REL_L2_MAX and cosine > _COSINE_MIN for rel, cosine in results), results

    swapped = FrozenExpertBank("nvfp4", gate_up.data, gate_up.scales, gate_up_global.flip(1))
    misread = _rel_l2_and_cosine(swapped.dequantize_linear()[0], gate_up_reference)
    assert all(rel > 0.14 for rel, _ in misread), f"the halves' scales swapped still decode: {misread}"
    high_first = FrozenExpertBank("nvfp4", (gate_up.data >> 4) | (gate_up.data << 4), gate_up.scales, gate_up_global)
    misread = _rel_l2_and_cosine(high_first.dequantize_linear()[0], gate_up_reference)
    assert all(rel > 1 for rel, _ in misread), f"the high nibble first still decodes: {misread}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
