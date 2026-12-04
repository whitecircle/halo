"""The fused NVFP4 bank dequant (``dequantize_bank_triton`` and its kernel) as Triton's interpreter runs it on CPU,
against the release arithmetic written out. Imported only by a process that set ``TRITON_INTERPRET=1`` before Triton
loaded."""

import torch
import triton
import triton.language as tl

from halo.kernels.lowp import dequant_triton

# e2m1 codes 0..15, low nibble first, bit 3 the sign.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
# (experts, rows, K, global-scale groups); 0 groups is a per-expert ``[E]`` global.
_CASES = ((3, 8, 256, 0), (3, 8, 256, 1), (3, 8, 256, 2), (2, 8, 512, 4))


@triton.jit
def _multiply(a, b):
    """``mul_rn`` without its inline PTX, which the interpreter cannot run; on normal fp32 values they agree."""
    return (a * b).to(tl.float32)


def _bank(experts: int, rows: int, k: int, groups: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 256, (experts, rows, k // 2), dtype=torch.uint8, generator=generator)
    scales = (torch.rand((experts, rows, k // 16), generator=generator) * 4 + 0.25).to(torch.float8_e4m3fn)
    shape = (experts, groups) if groups else (experts,)
    global_scale = torch.rand(shape, generator=generator) * 3e-3 + 1e-4
    return codes, scales, global_scale


def _truncated_reference(codes: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """The release arithmetic in fp32, rounded to bf16 by truncation as the interpreter's store rounds it: the bits of
    each element's code value times its block scale times the global of its row's group."""
    experts, rows = codes.shape[:2]
    values = torch.tensor(_E2M1)[torch.stack([codes & 15, codes >> 4], dim=-1).long().flatten(-2)]
    per_expert = global_scale.reshape(experts, -1)
    per_row = per_expert[:, torch.arange(rows) // (rows // per_expert.shape[1])]
    exact = values * (scales.float() * per_row[..., None]).repeat_interleave(16, dim=-1)
    return (exact.view(torch.int32) >> 16).to(torch.int16)


def interpreted_dequant_findings() -> list[str]:
    """Empty when the launcher and kernel decode every case, whole and from expert 1 on, to the written-out arithmetic,
    and a gate/up bank with its two globals swapped decodes to something else."""
    dequant_triton.mul_rn = _multiply
    # The launcher's CUDA gate, with the width rule it keeps.
    dequant_triton.supports_fused_dequant = (
        lambda data, in_features: in_features % dequant_triton.FUSED_DEQUANT_BLOCK == 0
    )
    findings = []
    for seed, (experts, rows, k, groups) in enumerate(_CASES):
        codes, scales, global_scale = _bank(experts, rows, k, groups, seed)
        for start in (0, 1):
            decoded = dequant_triton.dequantize_bank_triton(
                codes[start:], scales[start:], global_scale[start:], "nvfp4"
            )
            expected = _truncated_reference(codes[start:], scales[start:], global_scale[start:])
            differing = int((decoded.view(torch.int16) != expected).sum())
            if differing:
                findings.append(f"K={k} groups={groups} experts[{start}:]: {differing} elements differ")
        if groups == 2:
            swapped = _truncated_reference(codes, scales, global_scale.flip(1))
            decoded = dequant_triton.dequantize_bank_triton(codes, scales, global_scale, "nvfp4")
            if torch.equal(decoded.view(torch.int16), swapped):
                findings.append("control: a bank with its halves' globals swapped decodes alike")
    return findings
