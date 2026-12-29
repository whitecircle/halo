#!/usr/bin/env python
"""``expert_bank_cuts`` names, for every family, the part of each whole expert bank a rank's EP layer really holds. The
oracle is the layer's own construction: one model split over EP2 x ETP2 ranks and the same model with every expert."""

from __future__ import annotations

import pytest
import torch

import halo.distributed.expert_parallel.config as ep_config_module
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from tests.common.parallelism import stubbed_rank_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

WORLD, EP_SIZE = 4, 2


def _layers(family: str, *, world: int, ep_size: int, rank: int) -> list[tuple[str, EPMoELayerBase]]:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    # The experts are counted off the model, as the loader does.
    config = stubbed_rank_ep_config(world, ep_size, rank, ep_size)
    config.num_experts = None
    apply_ep_layers(model, config)
    return named_ep_layers(model)


@pytest.mark.parametrize("family", TINY_MOE_FAMILIES)
def test_each_rank_holds_the_part_it_names(family, monkeypatch):
    if TINY_MOE_FAMILIES[family].trust_remote_code:
        pytest.skip("its modeling file is on the hub")
    # The de-interleaved halves of GPT-OSS's banks, stored so for the grouped GEMM alone.
    monkeypatch.setattr(ep_config_module, "supports_grouped_mm", lambda: True)
    whole = {}
    for path, layer in _layers(family, world=1, ep_size=1, rank=0):
        for attr, bank in layer.expert_named_params():
            name, cuts = layer.expert_bank_cuts(attr)
            assert all(cut == (0, 1) for cut in cuts.values()), "one rank holds every bank whole"
            whole[path, name] = bank
    assert whole
    held: dict[tuple[str, str], int] = dict.fromkeys(whole, 0)
    for rank in range(WORLD):
        for path, layer in _layers(family, world=WORLD, ep_size=EP_SIZE, rank=rank):
            for attr, local in layer.expert_named_params():
                name, cuts = layer.expert_bank_cuts(attr)
                part = whole[path, name]
                for dim, (index, parts) in cuts.items():
                    part = part.chunk(parts, dim)[index]
                assert torch.equal(local, part), f"rank {rank}: {path}.{attr} is not that part of {name}"
                held[path, name] += local.numel()
    assert held == {key: bank.numel() for key, bank in whole.items()}, "the ranks' parts tile every bank"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
