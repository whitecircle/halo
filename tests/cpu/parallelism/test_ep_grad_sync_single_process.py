#!/usr/bin/env python
"""EP grad sync is a no-op on a single-process launch, which still builds EP layers at ``ep_size=1``.
Otherwise the first backward crashes with "Default process group has not been initialized"."""

from __future__ import annotations

import pytest
import torch

from halo.distributed.expert_parallel.families.lfm2 import EPLfm2MoELayer
from halo.distributed.expert_parallel.parallelize import ep_claimed_blocks
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def test_a_single_process_run_has_no_grad_sync_peers():
    assert not single_process_ep_config(experts_fsdp_managed=False).has_grad_sync_peers


def test_expert_sweep_not_armed_without_process_group():
    """The sweep's collectives have no group."""
    ep_config = single_process_ep_config(experts_fsdp_managed=False)
    assert not ep_config.runs_post_backward_sweep
    assert not ep_config.sweep_reduces_across_replicas


def test_first_backward_survives_single_process_launch():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["lfm2_moe"])
    _, block = ep_claimed_blocks(model)[0]
    layer = EPLfm2MoELayer(block, single_process_ep_config(model.config.num_experts, experts_fsdp_managed=False)).cpu()
    layer.train()

    out = layer(torch.randn(2, 3, model.config.hidden_size))
    out.sum().backward()  # A live collective raises "Default process group has not been initialized".

    assert layer.gate.weight.grad is not None, "router grad missing after backward"
    assert layer.gate_up_proj.grad is not None, "expert grad missing after backward"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
