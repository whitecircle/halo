#!/usr/bin/env python
"""A merge rounds alike on CUDA and on the host. The push rounds on the GPU and an export usually on the CPU, so another
draw on either would serve other weights than the merged checkpoint holds."""

import torch

from halo.optimizers.stochastic_rounding import _POSITION_TILE, round_by_position
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log

_COLUMNS = 1536


def run(ctx) -> dict:
    generator = torch.Generator().manual_seed(0)
    rows = 3 * _POSITION_TILE // _COLUMNS + 5
    values = torch.randn(rows, _COLUMNS, generator=generator)
    # Every exponent, both signs, infinities and NaN payloads.
    bits = torch.randint(-(2**31), 2**31 - 1, (rows, _COLUMNS), generator=generator, dtype=torch.int64)
    cases = {
        "weights": values,
        "any_bit_pattern": bits.to(torch.int32).view(torch.float32),
        "strided_view": values.t(),
        "row_longer_than_a_tile": values.flatten()[None],
    }
    checks = {}
    for case, x in cases.items():
        on_host = round_by_position(x, torch.bfloat16, case)
        on_cuda = round_by_position(x.to(ctx.device), torch.bfloat16, case).cpu()
        number = ~on_host.isnan()
        differing = int((on_cuda[number].view(torch.int16) != on_host[number].view(torch.int16)).sum())
        checks[f"{case}_rounds_alike"] = differing == 0 and torch.equal(on_cuda.isnan(), on_host.isnan())
        if not checks[f"{case}_rounds_alike"]:
            log(f"{case}: {differing} of {x.numel()} values differ between CUDA and the host")
    nearest = values.to(torch.bfloat16)
    checks["premise_the_noise_moves_values"] = not torch.equal(
        round_by_position(values.to(ctx.device), torch.bfloat16, "weights").cpu(), nearest
    )
    return {"checks": checks}


main = gpu_test_main(exact_world_size=1, prefix="round_by_position_cuda", partial_state=False)(run)

if __name__ == "__main__":
    main()
