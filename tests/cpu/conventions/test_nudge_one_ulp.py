#!/usr/bin/env python
"""``tests.common.numerics.nudge_one_ulp``, the one-ULP draw the GPU suites measure a model's own round-off spread
with: every element moves exactly one ULP, each direction is the seed's, and a seed repeats its draw."""

import pytest
import torch
from torch import nn

from tests.common.numerics import nudge_one_ulp


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 16), nn.Linear(16, 8))


def _values(model: nn.Module) -> list[torch.Tensor]:
    return [param.detach().clone() for param in model.parameters()]


@pytest.mark.parametrize("seed", [0, 5])
def test_every_element_moves_exactly_one_ulp(seed):
    model = _model()
    before = torch.cat([value.flatten() for value in _values(model)])
    nudge_one_ulp(model, seed)
    after = torch.cat([value.flatten() for value in _values(model)])
    up = torch.nextafter(before, torch.full_like(before, torch.inf))
    down = torch.nextafter(before, torch.full_like(before, -torch.inf))
    assert bool(((after == up) | (after == down)).all())
    assert 0.4 < float((after == up).float().mean()) < 0.6, "each direction is a fair draw, not fixed"


def test_a_seed_repeats_its_draw_and_another_seed_differs():
    first, again, other = _model(), _model(), _model()
    nudge_one_ulp(first, 3)
    nudge_one_ulp(again, 3)
    nudge_one_ulp(other, 4)
    assert all(torch.equal(a, b) for a, b in zip(_values(first), _values(again), strict=True))
    assert not all(torch.equal(a, b) for a, b in zip(_values(first), _values(other), strict=True))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
