"""Stochastic rounding to bf16. An optimizer's noise is a pure function of a parameter's step and name, so replicas
round alike and a resume rounds as the uninterrupted run did; an element's noise is keyed by its local-shard offset, so
it reproduces within one sharding layout only. A merge's noise (:func:`round_by_position`) is keyed by name and offset
in the whole tensor, so it reproduces on every layout."""

import functools
import hashlib

import torch
import triton
import triton.language as tl
from torch import Tensor

# Launch tile every SR kernel shares.
SR_BLOCK_SIZE = 1024
# Seeds stay inside int32, so a kernel's seed argument keeps one Triton type specialization.
_SR_SEED_MASK = (1 << 30) - 1
_MASK64 = (1 << 64) - 1
# What a merge's noise is drawn from, beside the name: another value of either rounds the same merge differently.
_POSITION_KEY = 0x4D45524745
_POSITION_TILE = 1 << 20  # elements, in whole rows


def _splitmix64(x: int) -> int:
    """SplitMix64's output function, so adjacent inputs map to unrelated outputs."""
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


@functools.cache
def sr_param_index(name: str) -> int:
    """Hashes the name, as ranks can hold different parameter lists (an expert-TP rank owns a bias its partners do not)
    and a replicated parameter must still round alike on every rank."""
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "little")


def require_param_names(param_groups: list[dict], optimizer: str) -> None:
    if any("param_names" not in group for group in param_groups):
        raise ValueError(
            f"{optimizer} keys its stochastic rounding by parameter name: build it from named parameters "
            f"(decay_groups, or (name, param) pairs)."
        )


def sr_seed_pair(key: int, step: int, index: int) -> tuple[int, int]:
    """Nothing is drawn, so the zero-LR step that materializes state before a restore consumes no later noise."""
    mixed = _splitmix64(_splitmix64(key ^ step) ^ index)
    return mixed & _SR_SEED_MASK, (mixed >> 32) & _SR_SEED_MASK


def stochastic_round_to_bf16(x_fp32: Tensor, seed: int) -> Tensor:
    """In place. Noise comes from ``seed``, as the default generator's CUDA state drifts per rank."""
    x_fp32 = x_fp32.contiguous()
    bits = x_fp32.view(torch.int32)
    gen = torch.Generator(device=bits.device)
    gen.manual_seed(seed)
    bits += torch.randint(0, 0x10000, bits.shape, dtype=bits.dtype, device=bits.device, generator=gen)
    bits &= 0xFFFF0000
    return x_fp32.to(torch.bfloat16)


def _position_noise(count: int, seeds: tuple[int, int], device: torch.device) -> Tensor:
    """16 random bits for each of ``count`` offsets: MurmurHash3's finalizer with a seed ahead of each multiply. In
    int32, whose multiply wraps alike on CPU and CUDA; its shift is arithmetic, hence the masks."""
    bits = torch.arange(count, dtype=torch.int32, device=device)
    bits ^= seeds[0]
    bits ^= (bits >> 16).bitwise_and_(0xFFFF)
    bits *= -2048144789  # 0x85EBCA6B
    bits ^= seeds[1]
    bits ^= (bits >> 13).bitwise_and_(0x7FFFF)
    bits *= -1028477387  # 0xC2B2AE35
    return bits.bitwise_right_shift_(16).bitwise_and_(0xFFFF)


def round_by_position(x_fp32: Tensor, dtype: torch.dtype, name: str) -> Tensor:
    """A whole fp32 tensor in ``dtype``, rounded stochastically where that is bf16: an update below half a bf16 step
    survives on average, where rounding to the nearest drops it. The same ``name`` and values round alike on every
    device, rank layout and call, and a value bf16 holds exactly is kept."""
    if x_fp32.dtype != torch.float32:
        raise TypeError(f"{name}: rounds an fp32 tensor, got {x_fp32.dtype}, which has lost what rounding would keep.")
    if dtype != torch.bfloat16:
        return x_fp32.to(dtype)
    rounded = torch.empty(x_fp32.shape, dtype=dtype, device=x_fp32.device)
    index = sr_param_index(name)
    rows = max(1, _POSITION_TILE * len(x_fp32) // max(x_fp32.numel(), 1))
    for tile, (values, out) in enumerate(zip(x_fp32.split(rows), rounded.split(rows), strict=True)):
        bits = _position_noise(values.numel(), sr_seed_pair(_POSITION_KEY, tile, index), values.device)
        bits = bits.view(values.shape)
        bits.masked_fill_(values.isnan(), 0)  # the sum would carry an all-ones NaN over into -0.0
        bits += values.view(torch.int32)
        bits &= 0xFFFF0000
        out.copy_(bits.view(torch.float32))
    return rounded


@triton.jit
def sr_round_to_bf16(x_fp32, noise_int32):
    """Add ``noise_int32`` (16 random bits) below the bf16 mantissa, then truncate (``-65536`` is ``0xFFFF0000``)."""
    return ((x_fp32.to(tl.int32, bitcast=True) + noise_int32) & -65536).to(tl.float32, bitcast=True).to(tl.bfloat16)
