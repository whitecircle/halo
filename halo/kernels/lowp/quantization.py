"""Block-scaled quantization for the low-precision GEMMs: elements plus one shared scale per contraction-axis block,
the straight-through fake-quant, and the per-step :class:`WeightVersionCache` the DeepGEMM backend shares."""

from __future__ import annotations

import functools
import logging
import weakref
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch._dynamo.exc import TorchDynamoException
from torch.optim.optimizer import register_optimizer_step_post_hook
from triton.runtime.jit import JITFunction

from halo.env import env_flag
from halo.kernels.lowp.fake_quant_triton import (
    fake_quant_triton,
    mxfp4_fake_quant_kernel,
    mxfp8_fake_quant_kernel,
    nvfp4_fake_quant_kernel,
)
from halo.kernels.lowp.spec import QuantFormat

logger = logging.getLogger(__name__)

E4M3_MAX = 448.0  # largest finite value of float8_e4m3fn
E2M1_MAX = 6.0  # largest magnitude of e2m1
_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # e2m1 magnitudes, codes 0..7
_E2M1_BOUNDARIES = tuple((a + b) / 2 for a, b in zip(_E2M1_LEVELS[:-1], _E2M1_LEVELS[1:], strict=True))
# Midpoints whose lower level has an odd mantissa code; hardware RNE resolves these ties up (0.75→1.0)
# while bucketize resolves every tie down, and exact ties are routine at bf16 over power-of-two scales.
_E2M1_TIES_UP = _E2M1_BOUNDARIES[1::2]
E8M0_BIAS = 127  # e8m0 stores (exponent + 127) as uint8
E8M0_NAN = 255  # OCP MX: biased exponent 0xFF is e8m0's only non-finite code, and means NaN
# Keeps log2/divide finite on an all-zero block. A floor above a tensor's real amax would rescale every block and
# quantize it to zeros, hence the smallest fp32 normal.
_AMAX_FLOOR = torch.finfo(torch.float32).tiny
# Tensor amax NVFP4's global scale normalizes to, so the largest block's e4m3 scale reaches E4M3_MAX.
_NVFP4_GLOBAL_SCALE_DIVISOR = E4M3_MAX * E2M1_MAX

# The oldest compute capability whose Triton backend lowers the fp8 type, which a kernel loading or rounding through
# e4m3 needs.
TRITON_FP8_MIN_CAPABILITY = (8, 9)
# Elements per shared scale; the checkpoint exporter sizes its contraction axis from this.
FORMAT_BLOCK_SIZE: dict[QuantFormat, int] = {"mxfp8": 32, "mxfp4": 32, "nvfp4": 16}
# e8m0 power-of-two block scales (MX) or e4m3 ones (NVFP4).
_POW2_SCALE: dict[QuantFormat, bool] = {"mxfp8": True, "mxfp4": True, "nvfp4": False}
# Largest element magnitude per format, which a block's amax scales to. The eager cores and the fused kernels read it.
_ELEMENT_MAX: dict[QuantFormat, float] = {"mxfp8": E4M3_MAX, "mxfp4": E2M1_MAX, "nvfp4": E2M1_MAX}
# Only power-of-two scales survive compile's reciprocal-multiply exactly; compiled NVFP4 would not match
# the eager checkpoint quantizer, so its weights take the fused kernel instead.
_COMPILABLE = tuple(fmt for fmt, pow2 in _POW2_SCALE.items() if pow2)


@dataclass(frozen=True)
class _FusedFakeQuant:
    """A fused Triton round trip, bit-identical to eager on CUDA: the kernel, the oldest compute capability whose
    Triton backend compiles it, and for a two-level format the largest block scale (NVFP4's ``E4M3_MAX``), which
    also marks the tensor abs-max pass it needs first."""

    kernel: JITFunction
    min_capability: tuple[int, int]
    scale_max: float | None = None


# One entry per format (test_lowp_spec.py holds the tables together). The mxfp8 and nvfp4 kernels round through
# Triton's fp8 type. The mxfp4 kernel stores through bf16, which PTX converts to from SM 8.0. Older GPUs keep the
# eager path.
_FUSED_FAKE_QUANT: dict[QuantFormat, _FusedFakeQuant] = {
    "mxfp8": _FusedFakeQuant(mxfp8_fake_quant_kernel, min_capability=TRITON_FP8_MIN_CAPABILITY),
    "mxfp4": _FusedFakeQuant(mxfp4_fake_quant_kernel, min_capability=(8, 0)),
    "nvfp4": _FusedFakeQuant(nvfp4_fake_quant_kernel, min_capability=TRITON_FP8_MIN_CAPABILITY, scale_max=E4M3_MAX),
}


def _fused_entry(t: torch.Tensor, fmt: QuantFormat, axis: int) -> _FusedFakeQuant | None:
    """The fused round trip for ``t`` when one applies: CUDA, real, ``axis`` divisible by the format's block size and a
    GPU new enough for the kernel. :func:`_fused_along` handles the axis's position and contiguity."""
    fused = _FUSED_FAKE_QUANT.get(fmt)
    if (
        fused is not None
        and t.is_cuda
        and not t.is_complex()  # Triton has no complex type
        and t.shape[axis] % FORMAT_BLOCK_SIZE[fmt] == 0
        and device_capability(t.device.index) >= fused.min_capability
    ):
        return fused
    return None


def _fused_round_trip(
    fused: _FusedFakeQuant, t: torch.Tensor, fmt: QuantFormat, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    return fake_quant_triton(
        fused.kernel,
        t,
        FORMAT_BLOCK_SIZE[fmt],
        _ELEMENT_MAX[fmt],
        _AMAX_FLOOR,
        scale_max=fused.scale_max,
        out_dtype=out_dtype,
    )


def _fused_along(
    t: torch.Tensor, fmt: QuantFormat, axis: int, out_dtype: torch.dtype | None = None
) -> torch.Tensor | None:
    """The fused round trip of ``t`` blocked along ``axis``, or None when no kernel applies. A contiguous tensor blocked
    along its last axis goes straight in. Any other layout, such as an ``[E, K, N]`` expert weight on axis 1, moves
    ``axis`` last into a contiguous copy, takes the kernel and moves back, one extra copy of ``t`` at peak."""
    fused = _fused_entry(t, fmt, axis)
    if fused is None:
        return None
    if axis % t.ndim == t.ndim - 1 and t.is_contiguous():
        return _fused_round_trip(fused, t, fmt, out_dtype)
    moved = t.movedim(axis, -1).contiguous()
    out = _fused_round_trip(fused, moved, fmt, out_dtype)
    del moved  # Peak: the moved copy and the kernel output, then the output and the restored layout.
    return out.movedim(-1, axis).contiguous()


_compiled_round_trip = None
_compile_failed = False
# Every live WeightVersionCache, whose cached weights an optimizer step advances once the hook is registered.
_version_caches: weakref.WeakSet[WeightVersionCache] = weakref.WeakSet()
_steps_advance_cached_weight_versions = False


@dataclass(frozen=True)
class BlockScaledTensor:
    """``data`` holds ``float8_e4m3fn`` elements, or two ``e2m1`` nibbles per byte when ``packed``; ``scales`` one
    entry per block along ``axis``, an ``e8m0`` biased exponent when ``pow2_scale`` (MX) and an ``e4m3`` value
    otherwise (NVFP4). An element is ``code x scales x global_scale``; ``global_scale`` is None for MX."""

    data: torch.Tensor
    scales: torch.Tensor
    block_size: int
    axis: int
    packed: bool
    pow2_scale: bool
    global_scale: torch.Tensor | None = None


@functools.cache
def _device_constant(values: tuple[float, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(values, device=device, dtype=dtype)


@functools.cache
def device_capability(device_index: int | None) -> tuple[int, int]:
    """The compute capability of CUDA device ``device_index`` (the current one for ``None``), cached, as
    ``fake_quant`` asks on every call."""
    return torch.cuda.get_device_capability(device_index)


def _constant_tensor(values: tuple[float, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Eager calls reuse one copy per device and dtype, as a fresh table on every activation quantize is a blocking
    host-to-device copy; a compiled graph bakes the literal in instead of tracing the cache."""
    if torch.compiler.is_compiling():
        return torch.tensor(values, device=device, dtype=dtype)
    return _device_constant(values, device, dtype)


def _move_axis_last(t: torch.Tensor, axis: int) -> tuple[torch.Tensor, int]:
    axis = axis % t.ndim
    if axis != t.ndim - 1:
        t = t.transpose(axis, -1).contiguous()
    return t, axis


def _restore_axis(t: torch.Tensor, axis: int, ndim: int) -> torch.Tensor:
    if axis != ndim - 1:
        t = t.transpose(axis, -1).contiguous()
    return t


def _e8m0_scale(amax: torch.Tensor, format_max: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(fp32 exponent, biased-exponent uint8)``. A NaN block takes the ``0xFF`` code, as a NaN exponent casts to
    ``uint8`` 0, a finite near-zero block."""
    scale_exp = torch.ceil(torch.log2(amax.clamp(min=_AMAX_FLOOR) / format_max)).clamp(-E8M0_BIAS, E8M0_BIAS)
    biased = (scale_exp + E8M0_BIAS).to(torch.uint8).masked_fill(amax.isnan(), E8M0_NAN)
    return scale_exp, biased


def _e8m0_to_float(scales: torch.Tensor) -> torch.Tensor:
    return torch.exp2(scales.float() - E8M0_BIAS).masked_fill(scales == E8M0_NAN, float("nan"))


def _e8m0_scale_down(blocks: torch.Tensor, scale_exp: torch.Tensor) -> torch.Tensor:
    """``blocks x 2^-scale_exp``, rounded once, as the fused MX kernels compute it, for every ``e8m0`` exponent.

    Never a divide by ``exp2(scale_exp)``: the exponent clamps to -127 for an all-zero or tiny block, and CUDA's
    ``exp2(-127)`` is one ulp below 2^-127 (``0x3FFFFF``, exact on CPU), a subnormal that a flush-to-zero graph (the
    compiled ``_round_trip`` on CUDA) turns into 0. ``exp2(-scale_exp)`` is an exact normal power of two up to exponent
    126. Only a block holding an inf reaches 127, where ``exp2(-127)`` has both faults again, so such a block is halved
    first and scaled by the normal 2^-126: halving a normal fp32 is exact, and a subnormal one gives 0 either way.
    Dequantizing still multiplies by the stored scale, so under a flushing graph a block with scale 2^-127 round-trips
    to 0."""
    inf_block = scale_exp == E8M0_BIAS
    return blocks * torch.where(inf_block, 0.5, 1.0) * torch.exp2(inf_block.float() - scale_exp)


def _mxfp8_core(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``blocks`` → (``e4m3`` data, ``e8m0`` biased-exponent scale ``[*, n_block, 1]`` uint8)."""
    format_max = _ELEMENT_MAX["mxfp8"]
    scale_exp, scales = _e8m0_scale(blocks.abs().amax(dim=-1, keepdim=True), format_max)
    data = _e8m0_scale_down(blocks, scale_exp).clamp(-format_max, format_max).to(torch.float8_e4m3fn)
    return data, scales


def _e2m1_round(scaled: torch.Tensor) -> torch.Tensor:
    """``uint8`` codes, ``sign << 3 | magnitude-level``, of block values already brought to ``e2m1``'s range."""
    sign = (scaled < 0).to(torch.uint8)
    mag = scaled.abs().clamp(max=E2M1_MAX)
    codes = torch.bucketize(mag, _constant_tensor(_E2M1_BOUNDARIES, scaled.device, mag.dtype)).to(torch.uint8)
    ties_up = torch.isin(mag, _constant_tensor(_E2M1_TIES_UP, scaled.device, mag.dtype))
    return (codes + ties_up.to(torch.uint8)) | (sign << 3)


def _e2m1_codes(blocks: torch.Tensor, divisor: torch.Tensor) -> torch.Tensor:
    """NVFP4's codes, ``blocks / divisor`` rounded, as its divisor is no power of two. Only an exactly-zero divisor is
    substituted, as an epsilon floor would corrupt every tensor whose real scales sit below it."""
    return _e2m1_round(blocks / divisor.masked_fill(divisor == 0, 1.0))


def _mxfp4_core(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
    """``blocks`` → (e2m1 code uint8, ``e8m0`` scale ``[*, n_block, 1]`` uint8, no global scale)."""
    scale_exp, scales = _e8m0_scale(blocks.abs().amax(dim=-1, keepdim=True), _ELEMENT_MAX["mxfp4"])
    return _e2m1_round(_e8m0_scale_down(blocks, scale_exp)), scales, None


def nvfp4_global_scale(amax: torch.Tensor) -> torch.Tensor:
    """The per-tensor fp32 global scale nvfp4 gives a tensor whose max ``|x|`` is ``amax``. It lifts that amax to
    ``E4M3_MAX``, as a single absolute scale zeroes any block whose amax is below ``E2M1_MAX x`` half e4m3's smallest
    subnormal (5.86e-3), where the residual-scaled ``down_proj`` init sits. Rounded up to a power of two, for one bit
    of the second level's ~4.6 decades, it keeps e4m3 rounding invariant while a block scale stays normal under the
    larger global scale, so a shard and the gathered tensor dequantize a block identically when its amax is at least
    2^-14.8 to 2^-13.8 of the tensor's. The export plans merged layers' shared scales with it, so it cannot drift from
    the quantizer."""
    return torch.exp2(torch.ceil(torch.log2(amax.clamp(min=_AMAX_FLOOR) / _NVFP4_GLOBAL_SCALE_DIVISOR)))


def _nvfp4_core(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``blocks`` → (e2m1 code uint8, ``e4m3`` scale, per-tensor fp32 global scale from :func:`nvfp4_global_scale`)."""
    tensor_amax = blocks.abs().amax() if blocks.numel() else blocks.new_zeros(())
    global_scale = nvfp4_global_scale(tensor_amax)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    # Under flushed denormals, a tiny or all-zero tensor flushes global_scale to 0; guard the divide against 0/0 = NaN
    # without altering unflushed arithmetic, where nvfp4_global_scale is strictly positive.
    global_divisor = global_scale.masked_fill(global_scale == 0, 1.0)
    # Redundant in exact arithmetic; keeps fp rounding from pushing the scale past e4m3's range (NaN).
    scale = (amax / _ELEMENT_MAX["nvfp4"] / global_divisor).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    code = _e2m1_codes(blocks, scale.float() * global_scale)
    return code, scale, global_scale


def _as_blocks(t: torch.Tensor, axis: int, block_size: int) -> tuple[torch.Tensor, int, tuple, int]:
    if t.shape[axis] % block_size != 0:
        raise ValueError(f"axis {axis} size {t.shape[axis]} not divisible by block_size {block_size}")
    work, axis = _move_axis_last(t.float(), axis)
    lead, k = work.shape[:-1], work.shape[-1]
    return work.reshape(*lead, k // block_size, block_size), axis, lead, k


def quantize_mxfp8(t: torch.Tensor, axis: int = -1) -> BlockScaledTensor:
    block_size = FORMAT_BLOCK_SIZE["mxfp8"]
    blocks, axis, lead, k = _as_blocks(t, axis, block_size)
    quant, scales = _mxfp8_core(blocks)
    data = _restore_axis(quant.reshape(*lead, k), axis, t.ndim)
    scales = _restore_axis(scales.squeeze(-1), axis, t.ndim)
    return BlockScaledTensor(
        data.contiguous(), scales.contiguous(), block_size, axis, packed=False, pow2_scale=_POW2_SCALE["mxfp8"]
    )


def _quantize_fp4(t: torch.Tensor, axis: int, block_size: int, core, pow2_scale: bool) -> BlockScaledTensor:
    blocks, axis, lead, k = _as_blocks(t, axis, block_size)
    code, scale, global_scale = core(blocks)
    code = code.reshape(*lead, k)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    data = _restore_axis(packed, axis, t.ndim)
    scales = _restore_axis(scale.squeeze(-1), axis, t.ndim)
    return BlockScaledTensor(
        data.contiguous(),
        scales.contiguous(),
        block_size,
        axis,
        packed=True,
        pow2_scale=pow2_scale,
        global_scale=global_scale,
    )


def quantize_mxfp4(t: torch.Tensor, axis: int = -1) -> BlockScaledTensor:
    return _quantize_fp4(t, axis, FORMAT_BLOCK_SIZE["mxfp4"], _mxfp4_core, pow2_scale=_POW2_SCALE["mxfp4"])


def quantize_nvfp4(t: torch.Tensor, axis: int = -1) -> BlockScaledTensor:
    return _quantize_fp4(t, axis, FORMAT_BLOCK_SIZE["nvfp4"], _nvfp4_core, pow2_scale=_POW2_SCALE["nvfp4"])


def dequantize(q: BlockScaledTensor) -> torch.Tensor:
    work, axis = _move_axis_last(q.data, q.axis)
    scales, _ = _move_axis_last(q.scales, q.axis)
    if q.packed:
        low = (work & 0x0F).to(torch.long)
        high = (work >> 4).to(torch.long)
        levels = _constant_tensor(_E2M1_LEVELS, q.data.device, torch.float32)
        mag = torch.stack([levels[low & 0x7], levels[high & 0x7]], dim=-1)
        sgn = torch.stack([1 - 2 * (low >> 3), 1 - 2 * (high >> 3)], dim=-1)
        elems = (mag * sgn).reshape(*work.shape[:-1], work.shape[-1] * 2)
    else:
        elems = work.float()
    scale_f = _e8m0_to_float(scales) if q.pow2_scale else scales.float()
    if q.global_scale is not None:
        scale_f = scale_f * q.global_scale
    lead, k = elems.shape[:-1], elems.shape[-1]
    out = (elems.reshape(*lead, k // q.block_size, q.block_size) * scale_f.unsqueeze(-1)).reshape(*lead, k)
    return _restore_axis(out, axis, q.data.ndim).to(torch.bfloat16)


QUANTIZERS: dict[QuantFormat, Callable[..., BlockScaledTensor]] = {
    "mxfp8": quantize_mxfp8,
    "mxfp4": quantize_mxfp4,
    "nvfp4": quantize_nvfp4,
}


def _block_round_trip(t: torch.Tensor, fmt: QuantFormat, axis: int) -> torch.Tensor:
    quantizer = QUANTIZERS.get(fmt)
    if quantizer is None:
        raise ValueError(f"unknown block-scaled format {fmt!r} (expected one of {sorted(QUANTIZERS)})")
    return dequantize(quantizer(t, axis=axis))


def _warn_compile_disabled(exc: Exception) -> None:
    logger.warning(
        "Low-precision quantization could not run compiled (%s: %s) — falling back to eager "
        "block-scale quantization for the rest of the run.",
        type(exc).__name__,
        exc,
    )


def _round_trip(t: torch.Tensor, fmt: QuantFormat, axis: int) -> torch.Tensor:
    """Compiled for the power-of-two-scale formats (fixed-shape weights). NVFP4 cannot compile bit-exact, so it takes
    :func:`_fused_along` on a GPU that runs its kernel, and eager otherwise."""
    global _compiled_round_trip, _compile_failed
    if fmt not in _COMPILABLE:
        # bf16 out, as eager's dequantize returns: an fp16 output would turn a value rounded past 65504 into inf.
        out = _fused_along(t, fmt, axis, out_dtype=torch.bfloat16)
        return _block_round_trip(t, fmt, axis) if out is None else out
    if _compile_failed:
        return _block_round_trip(t, fmt, axis)
    if _compiled_round_trip is None:
        try:
            _compiled_round_trip = torch.compile(_block_round_trip, dynamic=True)
        except Exception as exc:
            _compile_failed = True
            _warn_compile_disabled(exc)
            return _block_round_trip(t, fmt, axis)
    try:
        return _compiled_round_trip(t, fmt, axis)
    except TorchDynamoException as exc:
        # Only a compile failure disables compile; a caller's error or an OOM propagates.
        _compile_failed = True
        _warn_compile_disabled(exc)
        return _block_round_trip(t, fmt, axis)


class _FakeQuant(torch.autograd.Function):
    """Straight-through estimator: forward quantize→dequantize, identity backward to the master."""

    @staticmethod
    def forward(ctx, t: torch.Tensor, fmt: QuantFormat, axis: int) -> torch.Tensor:
        # The FSDP2-managed ep1 expert weights, quantized on axis 1 every forward, take the kernel here too.
        out = _fused_along(t, fmt, axis)
        if out is not None:
            return out
        # Eager, as activation shapes vary and a compiled form would recompile constantly.
        return _block_round_trip(t, fmt, axis).to(t.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None


def fake_quant(t: torch.Tensor, fmt: QuantFormat, axis: int = -1) -> torch.Tensor:
    """The axis must divide by the format's block size. EP expert weights use :func:`cached_fake_quant`."""
    return _FakeQuant.apply(t, fmt, axis)


def _advance_cached_weight_versions(optimizer: torch.optim.Optimizer, args, kwargs) -> None:
    # Live objects never share an ``id``, so a cached weight whose ``id`` the optimizer holds is that parameter.
    stepped = {id(param) for group in optimizer.param_groups for param in group["params"]}
    cached = {id(weight): weight for cache in _version_caches for weight in cache.weights() if id(weight) in stepped}
    if cached:
        torch.autograd.graph.increment_version(list(cached.values()))


def _ensure_steps_advance_cached_weight_versions() -> None:
    """Every optimizer step in the process advances the version counter of each cached weight it holds, whatever built
    the optimizer: torch's fused steps and the bitsandbytes and flashoptim kernels write without advancing it. A step
    that did advance it loses nothing to the second advance, as the weight is cast again once per step either way."""
    global _steps_advance_cached_weight_versions
    if not _steps_advance_cached_weight_versions:
        register_optimizer_step_post_hook(_advance_cached_weight_versions)
        _steps_advance_cached_weight_versions = True


class WeightVersionCache:
    """Keyed by tensor identity plus a caller fingerprint holding the weight's ``_version``, for values derived once
    per optimizer step: an optimizer step advances the ``_version`` of each of its weights the cache holds an entry
    for. A ``weakref`` finalizer evicts a collected weight's entry, so its reused ``id`` never serves a stale hit."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[weakref.ref, tuple, object]] = {}
        _version_caches.add(self)

    def get(self, weight: torch.Tensor, fingerprint: tuple) -> object | None:
        entry = self._entries.get(id(weight))
        if entry is None:
            return None
        ref, cached_fingerprint, value = entry
        if ref() is not weight or cached_fingerprint != fingerprint:
            return None
        return value

    def put(self, weight: torch.Tensor, fingerprint: tuple, value: object) -> None:
        # Ahead of the first entry, so no optimizer step leaves a cached weight's fingerprint unchanged.
        _ensure_steps_advance_cached_weight_versions()
        wid = id(weight)
        entries = self._entries
        ref = weakref.ref(weight, lambda _ref, wid=wid: entries.pop(wid, None))
        entries[wid] = (ref, fingerprint, value)

    def weights(self) -> list[torch.Tensor]:
        """The live weights the cache holds an entry for."""
        # Over a copy: a weight freed during the walk, by a collection or another thread, pops its entry from the dict.
        return [weight for ref, _, _ in list(self._entries.values()) if (weight := ref()) is not None]

    def __len__(self) -> int:
        return len(self._entries)


# Correct only for EP expert weights, plain 3D params whose `_version` tracks the optimizer step exactly, unlike a
# dense MLP's all-gathered FSDP2 view.
_weight_dequant_cache = WeightVersionCache()


class _CachedFakeQuant(torch.autograd.Function):
    """Cloned per call so the shared entry never meets autograd's one-grad_fn-per-tensor rule."""

    @staticmethod
    def forward(ctx, weight: torch.Tensor, cached_dequant: torch.Tensor) -> torch.Tensor:
        return cached_dequant.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def cached_fake_quant(weight: torch.Tensor, fmt: QuantFormat, axis: int = -1) -> torch.Tensor:
    """:func:`fake_quant` for an EP expert weight, quantized once per optimizer step (keyed on ``weight._version``).
    Only leaf params cache, as a fp32 master's ``weight.to(bf16)`` copy churns its ``id`` at ``_version`` 0."""
    if not weight.is_leaf or not env_flag("HALO_LOWP_WEIGHT_CACHE", default=True):
        return fake_quant(weight, fmt, axis)
    # ``weight`` must be the optimizer's own Parameter: the step hook finds the weights it advances by identity.
    fingerprint = (weight._version, fmt, axis)
    dequant = _weight_dequant_cache.get(weight, fingerprint)
    if dequant is None:
        with torch.no_grad():
            dequant = _round_trip(weight, fmt, axis).to(weight.dtype)
        _weight_dequant_cache.put(weight, fingerprint, dequant)
    return _CachedFakeQuant.apply(weight, dequant)
