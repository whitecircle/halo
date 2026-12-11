#!/usr/bin/env python
"""``lowp_activation_precision`` on CUDA, verifying that
- the ``fp8`` activation fake-quant decodes bit for bit what the native path's own cast (``cast_rows_to_fp8``, 1x128
  rows, UE8M0 scales, the 1e-4 floor) writes, and, where ``deep_gemm`` imports (on Blackwell it must), DeepGEMM's
  reference ``per_token_cast_to_fp8(use_ue8m0=True, gran_k=128)``, on random rows, all-zero and sub-floor blocks, powers of two,
  scale-boundary maxima, subnormals and bf16's largest values,
- the expert GEMM on CUDA, where the fused fake-quant kernels run, computes each mode's operands: ``match`` both in the
  weight's format, ``bf16`` the weight alone, ``fp8`` the weight and the 1x128 cast.

Run: torchrun --nproc_per_node=1 tests/gpu/kernels/test_lowp_activation_precision.py
"""

import torch

from halo.hardware import is_blackwell_gpu, supports_grouped_mm
from halo.kernels.expert_gemm import expert_gemm
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.lowp import deepgemm
from halo.kernels.lowp.activation import FP8_ACTIVATION_BLOCK, fake_quant_activation
from halo.kernels.lowp.deepgemm_cast_triton import cast_rows_to_fp8
from halo.kernels.lowp.quantization import fake_quant
from halo.kernels.lowp.spec import FP8_ACTIVATION_QUANT, LowpSpec
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
K = 2944  # 23 blocks of 128
FORMATS = {"fp8": "mxfp8", "fp4": "nvfp4", "mxfp4": "mxfp4"}


def _cases() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    random = torch.randn(257, K, device=DEV, dtype=torch.bfloat16)
    edges = torch.randn(8, K, device=DEV, dtype=torch.bfloat16)
    edges[0, :128] = 0  # an all-zero block takes the floor
    edges[1, 128:256] *= 1e-8  # under the 1e-4 floor
    edges[2, :128] = 448.0  # the scale exactly 1
    edges[3, :128] = 449.0  # one past it: scale 2
    edges[4, :128] = torch.finfo(torch.bfloat16).tiny / 4  # subnormals
    edges[5, :128] = torch.finfo(torch.bfloat16).max  # bf16's largest
    edges[6, :128] = 2.0 ** torch.arange(-64, 64, device=DEV, dtype=torch.float32).to(torch.bfloat16)
    edges[7] = -edges[7].abs()
    return {"random": random, "edges": edges, "large_rows": torch.randn(4096, K, device=DEV, dtype=torch.bfloat16)}


def _decoded(fp8: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (fp8.float() * scales.repeat_interleave(FP8_ACTIVATION_BLOCK, dim=1)[:, : fp8.shape[1]]).to(dtype)


def test_the_fp8_cast_is_the_native_cast():
    # The Blackwell image ships deep_gemm, so a Blackwell run without it is a broken wheel, not a skip.
    assert deepgemm.deepgemm_available() or not is_blackwell_gpu(), "deep_gemm does not import on this Blackwell GPU"
    for name, x in _cases().items():
        got = fake_quant_activation(x, FP8_ACTIVATION_QUANT)
        src = torch.arange(x.shape[0], device=DEV, dtype=torch.int32)
        native = _decoded(*cast_rows_to_fp8(x, src, K), x.dtype)
        assert torch.equal(got.view(torch.int16), native.view(torch.int16)), f"{name}: differs from cast_rows_to_fp8"
        if deepgemm.deepgemm_available():
            from deep_gemm import utils  # noqa: PLC0415 - absent from the Hopper image

            reference = _decoded(*utils.per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=FP8_ACTIVATION_BLOCK), x.dtype)
            assert torch.equal(got.view(torch.int16), reference.view(torch.int16)), f"{name}: differs from DeepGEMM"
    which = "cast_rows_to_fp8 and DeepGEMM" if deepgemm.deepgemm_available() else "cast_rows_to_fp8 (no deep_gemm)"
    print(f"  fp8 activation fake-quant bitwise {which} — OK")


def test_the_expert_gemm_modes_on_cuda():
    torch.manual_seed(1)
    rows = (40, 0, 77, 129)
    x = torch.randn(sum(rows), 256, device=DEV, dtype=torch.bfloat16)
    w = torch.nn.Parameter(torch.randn(len(rows), 256, 384, device=DEV, dtype=torch.bfloat16) * 0.05)
    offs = torch.tensor(rows, device=DEV, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    for precision, fmt in FORMATS.items():
        qw = fake_quant(w, fmt, axis=1)
        expected = {"match": fake_quant(x, fmt, axis=-1), "bf16": x}
        if precision != "fp8":
            expected["fp8"] = fake_quant_activation(x, FP8_ACTIVATION_QUANT)
        for mode, qx in expected.items():
            out = expert_gemm(x, w, offs=offs, lowp=LowpSpec(precision=precision, activation_precision=mode))
            assert torch.equal(out, grouped_mm(qx, qw, offs=offs)), f"{precision}/{mode}: wrong operands"
    print("  expert GEMM operands per mode on CUDA — OK")


@gpu_test_main(exact_world_size=1, prefix="lowp_activation_precision", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "fp8_cast_is_the_native_cast", test_the_fp8_cast_is_the_native_cast)
    if supports_grouped_mm():
        record_check(checks, "expert_gemm_modes_on_cuda", test_the_expert_gemm_modes_on_cuda)
    return {"checks": checks}


if __name__ == "__main__":
    run()
