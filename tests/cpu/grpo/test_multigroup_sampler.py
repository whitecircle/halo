"""TP/ETP/CP siblings share one DP slice and must iterate it identically, or they feed different sequences into one
sharded forward. Every shuffle seeds from ``random.Random(seed + epoch)``, never the unsynchronized global module."""

import random

import pytest

from halo.trainers.grpo.offline.group_sampler import MultiGroupSampler


def _group_ids(num_groups=24, group_size=5):
    return [g for g in range(num_groups) for _ in range(group_size)]


def test_global_random_state_does_not_perturb_order():
    """Shuffling with the global module desyncs ranks that made an unequal number of prior ``random.*`` calls."""
    gids = _group_ids()
    random.seed(0)
    a = MultiGroupSampler(gids, rank=0, world_size=2, shuffle=True, seed=42)
    order_a = list(a)

    random.seed(123)
    for _ in range(17):
        random.random()
    b = MultiGroupSampler(gids, rank=0, world_size=2, shuffle=True, seed=42)
    order_b = list(b)

    assert a.indices_sequence == b.indices_sequence
    assert order_a == order_b, "global random state leaked into the sampler order (divergence bug)"


def test_different_ranks_get_disjoint_slices():
    gids = _group_ids()
    r0 = MultiGroupSampler(gids, rank=0, world_size=2, shuffle=True, seed=42)
    r1 = MultiGroupSampler(gids, rank=1, world_size=2, shuffle=True, seed=42)
    s0, s1 = set(r0.indices_sequence), set(r1.indices_sequence)
    assert s0.isdisjoint(s1), "DP ranks overlap in their assigned indices"
    assert s0 | s1 == set(range(len(gids)))


def test_set_epoch_reshuffles_consistently():
    gids = _group_ids()
    a = MultiGroupSampler(gids, rank=0, world_size=2, shuffle=True, seed=42)
    b = MultiGroupSampler(gids, rank=0, world_size=2, shuffle=True, seed=42)

    epoch0 = list(a)
    a.set_epoch(1)
    b.set_epoch(1)
    epoch1_a = list(a)
    epoch1_b = list(b)

    assert epoch1_a == epoch1_b, "siblings diverged at epoch 1"
    assert epoch1_a != epoch0, "set_epoch did not change the iteration order"
    assert sorted(epoch1_a) == sorted(epoch0)


def test_no_shuffle_is_deterministic_and_seed_independent():
    """``shuffle=False`` is the eval path."""
    gids = _group_ids()
    a = MultiGroupSampler(gids, rank=0, world_size=2, shuffle=False, seed=1)
    b = MultiGroupSampler(gids, rank=0, world_size=2, shuffle=False, seed=999)
    assert list(a) == list(b) == a.indices_sequence


def _runs(order: list[int], gids: list[int]) -> list[list[int]]:
    """``order`` cut where its group changes."""
    runs: list[list[int]] = []
    for idx in order:
        if runs and gids[runs[-1][-1]] == gids[idx]:
            runs[-1].append(idx)
        else:
            runs.append([idx])
    return runs


@pytest.mark.parametrize("epoch", [None, 0, 3])
@pytest.mark.parametrize("rank", [0, 1])
def test_group_contiguous_shuffles_whole_groups_over_the_same_rows(rank, epoch):
    """Each rank holds the rows it holds row by row; each group's rows run together and in order, the groups shuffled
    alike on its siblings."""
    gids = _group_ids()
    samplers = [
        MultiGroupSampler(gids, rank=rank, world_size=2, shuffle=True, seed=42, group_contiguous=True)
        for _ in range(2)
    ]
    rows = MultiGroupSampler(gids, rank=rank, world_size=2, shuffle=True, seed=42)
    if epoch is not None:
        for sampler in (*samplers, rows):
            sampler.set_epoch(epoch)
    order, sibling = (list(sampler) if epoch is not None else sampler.indices_sequence for sampler in samplers)
    assert order == sibling
    assert sorted(order) == sorted(rows.indices_sequence)
    runs = _runs(order, gids)
    assert len({gids[run[0]] for run in runs}) == len(runs), "a group's rows were split apart"
    assert all(run == sorted(run) for run in runs)
    starts = [gids[run[0]] for run in runs]
    assert starts != sorted(starts), "the groups kept their dataset order"


def test_the_row_shuffle_keeps_its_order():
    """The default shuffles each rank's rows in the order its seed and epoch pin."""
    gids = _group_ids()
    sampler = MultiGroupSampler(gids, rank=1, world_size=2, shuffle=True, seed=42)
    rows = list(range(len(gids) // 2, len(gids)))
    random.Random(42).shuffle(rows)
    assert sampler.indices_sequence == rows
    sampler.set_epoch(2)
    random.Random(42 + 2 + 1).shuffle(rows)
    assert list(sampler) == rows


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
