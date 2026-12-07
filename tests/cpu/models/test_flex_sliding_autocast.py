#!/usr/bin/env python
"""Under autocast the flex-sliding path hands FlexAttention the autocast dtype, as autocast casts SDPA's inputs.
Uncast, fp32 q and k make a graph the warm-up never compiled and miss the tiles keyed on 16-bit inputs, which follow
the GPU's shared memory per block."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.models.attention import sdpa_flex_sliding

HEADS, KV_HEADS, SEQ = 4, 2, 200


def _inputs(dim: int, dtypes: tuple[torch.dtype, torch.dtype, torch.dtype], trainable: str = "qkv"):
    q_dtype, k_dtype, v_dtype = dtypes
    return (
        torch.randn(1, HEADS, SEQ, dim, dtype=q_dtype).requires_grad_("q" in trainable),
        torch.randn(1, KV_HEADS, SEQ, dim, dtype=k_dtype).requires_grad_("k" in trainable),
        torch.randn(1, KV_HEADS, SEQ, dim, dtype=v_dtype).requires_grad_("v" in trainable),
    )


def _sliding_call(query, key, value, autocast: bool) -> list[dict]:
    seen = []

    def compiled(q, k, v, *, kernel_options, **kwargs):
        seen.append(
            {
                "dtypes": (q.dtype, k.dtype, v.dtype),
                "requires_grad": (q.requires_grad, k.requires_grad, v.requires_grad),
                "kernel_options": kernel_options,
            }
        )
        return q.clone()

    with (
        patch.object(sdpa_flex_sliding, "_compiled_flex", compiled),
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast),
    ):
        sdpa_flex_sliding._block_sparse_attention(query, key, value, [None], scaling=1.0)
    return seen


@pytest.mark.parametrize("trainable", ["qkv", "q"])
def test_mixed_inputs_reach_the_kernel_in_the_autocast_dtype(trainable):
    """Still in the training graph: every input requires grad, a frozen one included."""
    query, key, value = _inputs(64, (torch.float32, torch.float32, torch.bfloat16), trainable)
    (call,) = _sliding_call(query, key, value, autocast=True)
    assert call["dtypes"] == (torch.bfloat16,) * 3, call["dtypes"]
    assert call["requires_grad"] == (True, True, True), call["requires_grad"]


def test_inputs_keep_their_dtype_outside_autocast():
    (call,) = _sliding_call(*_inputs(64, (torch.float32,) * 3), autocast=False)
    assert call["dtypes"] == (torch.float32,) * 3, call["dtypes"]


@contextmanager
def _gpu(capability: tuple[int, int], shared_memory: int):
    """This process's CUDA device: its compute capability and opt-in shared memory per block."""
    properties = SimpleNamespace(shared_memory_per_block_optin=shared_memory)
    with (
        patch.object(torch.cuda, "is_available", lambda: True),
        patch.object(torch.cuda, "get_device_capability", lambda device=None: capability),
        patch.object(torch.cuda, "get_device_properties", lambda device=None: properties),
    ):
        yield


def _tiles_on(capability: tuple[int, int], shared_memory: int, dim: int = 256):
    with _gpu(capability, shared_memory):
        (call,) = _sliding_call(*_inputs(dim, (torch.bfloat16,) * 3), autocast=False)
    return call["kernel_options"]


def test_cast_inputs_take_the_tuned_tiles():
    """Tiles follow the inputs the kernel receives: cast inputs at head dim 256 on SM100 take the tuned ones."""
    with _gpu((10, 0), 232_448):
        (call,) = _sliding_call(*_inputs(256, (torch.float32,) * 3), autocast=True)
    assert call["kernel_options"] is sdpa_flex_sliding._SM100_SLIDING_KERNEL_OPTIONS


@pytest.mark.parametrize(
    ("capability", "shared_memory", "tuned"),
    [((10, 0), 232_448, True), ((10, 3), 232_448, True), ((9, 0), 232_448, False), ((8, 0), 166_912, False)],
    ids=["sm100", "sm103", "sm90", "sm80"],
)
def test_gpus_with_room_keep_their_tiles(capability, shared_memory, tuned):
    """SM100 and SM103 keep the tuned tiles; Hopper and A100 keep FlexAttention's defaults."""
    expected = sdpa_flex_sliding._SM100_SLIDING_KERNEL_OPTIONS if tuned else None
    assert _tiles_on(capability, shared_memory) is expected


@pytest.mark.parametrize("capability", [(12, 0), (12, 1), (8, 9), (8, 6)], ids=["sm120", "sm121", "sm89", "sm86"])
def test_a_99_kib_gpu_takes_neither_the_sm100_tiles_nor_the_defaults(capability):
    """Both need more than 99 KiB a block at head dim 256 there; the compact tiles are sized to it."""
    options = _tiles_on(capability, 99 * 1024)
    assert options is not None, "FlexAttention's defaults do not fit 99 KiB at head dim 256"
    assert options is not sdpa_flex_sliding._SM100_SLIDING_KERNEL_OPTIONS, "SM100's tiles reached a 99 KiB GPU"
    assert options is sdpa_flex_sliding._COMPACT_SLIDING_KERNEL_OPTIONS


def test_other_widths_keep_the_defaults_on_a_99_kib_gpu():
    assert _tiles_on((12, 0), 99 * 1024, dim=128) is None


def test_a_gpu_under_99_kib_raises_naming_its_limit():
    with pytest.raises(RuntimeError, match=r"allows 65536 B .*HALO_FLEX_SLIDING=0"):
        _tiles_on((7, 5), 64 * 1024)


def test_the_sdpa_fallback_takes_the_calls_is_causal_over_the_modules():
    """A non-causal call on a causal module attends every key on the fallback too."""
    torch.manual_seed(0)
    module = torch.nn.Module()
    module.is_causal = True
    module.num_key_value_groups = 1
    query, key, value = (torch.randn(1, KV_HEADS, 16, 32) for _ in range(3))
    out, _ = sdpa_flex_sliding.flex_sliding_attention(module, query, key, value, None, scaling=0.25, is_causal=False)

    def sdpa(is_causal: bool) -> torch.Tensor:
        attended = torch.nn.functional.scaled_dot_product_attention(query, key, value, scale=0.25, is_causal=is_causal)
        return attended.transpose(1, 2)

    assert torch.allclose(out, sdpa(is_causal=False), atol=1e-6)
    assert not torch.allclose(out, sdpa(is_causal=True), atol=1e-3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
