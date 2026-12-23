#!/usr/bin/env python
"""Group rank math; complements ``test_parallelism_config.py``."""

import pytest

from tests.common.parallelism import create_config


def test_h2_ep_etp_dp_rank_concrete_values():
    """dp_rank = dispatch_ep_rank * num_ep_groups + ep_group_idx, with dispatch_ep_rank = ep_rank % ep_size."""
    expected = {0: 0, 1: 2, 2: 0, 3: 2, 4: 1, 5: 3, 6: 1, 7: 3}
    for r, want in expected.items():
        cfg = create_config(
            ep_size=2,
            expert_tp_size=2,
            world_size=8,
            gpus_per_node=8,
            rank=r,
            ep_scope="node",
        )
        assert cfg.get_data_parallel_rank() == want, (r, cfg.get_data_parallel_rank())


def _all_global_groups(ep_size, world_size, gpus_per_node):
    layout = create_config(
        ep_size=ep_size, world_size=world_size, gpus_per_node=gpus_per_node, ep_scope="global"
    ).ep_layout
    groups = {}
    for rank in range(world_size):
        group_idx = layout.rank_and_group(rank)[1]
        groups.setdefault(group_idx, layout.group_ranks(group_idx))
    return groups


def test_h3_cross_node_world32_partition_and_contiguity():
    """m=2, 4 EP groups; the existing tests only do 2 domains."""
    world, dom = 32, 8
    cfg0 = create_config(ep_size=8, world_size=world, gpus_per_node=dom, rank=0, ep_scope="global")
    assert cfg0.num_nvlink_domains == 4
    assert cfg0.num_ep_groups == 4

    groups = _all_global_groups(ep_size=8, world_size=world, gpus_per_node=dom)
    assert len(groups) == 4

    flat = [r for ranks in groups.values() for r in ranks]
    assert sorted(flat) == list(range(world))
    assert len(flat) == world

    m = 2
    for ranks in groups.values():
        assert len(ranks) == 8
        for blk in range(4):
            block = ranks[blk * m : (blk + 1) * m]
            assert block == list(range(block[0], block[0] + m)), ranks
            assert all(r // dom == blk for r in block), ranks

    assert groups[0] == [0, 1, 8, 9, 16, 17, 24, 25]
    assert groups[3] == [6, 7, 14, 15, 22, 23, 30, 31]


def test_h3_cross_node_world32_replica_round_trip():
    """For each rank, replicas are the same group-rank position across the 4 EP groups."""
    world, dom = 32, 8
    cfg = create_config(ep_size=8, world_size=world, gpus_per_node=dom, ep_scope="global")
    layout = cfg.ep_layout
    for src in (0, 5, 17, 30):
        ep_rank = layout.rank_and_group(src)[0]
        replicas = layout.replica_ranks(ep_rank)
        assert len(replicas) == cfg.num_ep_groups == 4, (src, replicas)
        assert src in replicas, (src, replicas)
        for r in replicas:
            assert layout.rank_and_group(r)[0] == ep_rank, (src, r, layout.rank_and_group(r), ep_rank)
        assert sorted(layout.rank_and_group(r)[1] for r in replicas) == [0, 1, 2, 3], src


def test_h4_multinode_dp_rank_is_global_no_parallelism():
    cfg = create_config(world_size=16, gpus_per_node=8, rank=11)
    assert cfg.get_data_parallel_rank() == 11  # Global DP rank, not the domain-local 3.


def test_h4_multinode_dp_rank_tp():
    cfg = create_config(tp_size=4, world_size=16, gpus_per_node=8, rank=13)
    assert cfg.data_parallel_size == 4
    assert cfg.get_data_parallel_rank() == 3  # Global, not domain-local (5 // 4 == 1).


def test_h6_data_parallel_size_derivation_matrix():
    """One place for dp_size = world / max(tp, cp, expert_tp); the same world makes the divisor the only moving
    part."""
    world, dom = 16, 8
    cases = [
        ({"ep_size": 8, "ep_scope": "node"}, world),
        ({"tp_size": 4}, world // 4),
        ({"cp_size": 4}, world // 4),
        ({"ep_size": 1, "expert_tp_size": 2}, world // 2),
        # Multi-domain multi-group EP+TP is rejected (cross-replica average vs (dp,tp) mesh).
        ({"ep_size": 16, "tp_size": 4, "ep_scope": "global"}, world // 4),
        ({"ep_size": 8, "cp_size": 8, "ep_scope": "node"}, world // 8),
        # The one supported EP+ETP cross-node shape: one ETP group per NVLink domain.
        ({"ep_size": 2, "expert_tp_size": 8, "ep_scope": "global"}, world // 8),
    ]
    for kw, expected in cases:
        cfg = create_config(world_size=world, gpus_per_node=dom, **kw)
        assert cfg.data_parallel_size == expected, (kw, cfg.data_parallel_size, expected)

    # A finer ETP split would stride ETP groups across NVLink domains, the rule EPConfig enforces at group
    # construction.
    with pytest.raises(ValueError, match="one ETP group per NVLink domain"):
        create_config(world_size=world, gpus_per_node=dom, ep_size=8, expert_tp_size=2, ep_scope="global")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
