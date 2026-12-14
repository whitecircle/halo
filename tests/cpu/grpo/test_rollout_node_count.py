#!/usr/bin/env python
"""What a rank's rollout manager is built from. A loopback rollout URL means another engine per node, so the count it is
refused on takes in both ways a run spans nodes: the launch, and a Ray cluster its actors spill over. A head on this host
alone must still pass."""

import types

import pytest

from halo.environments.rollouts.rollout_pool import RolloutPoolPlan
from halo.trainers.grpo.environmental import async_rollouts
from halo.trainers.grpo.environmental.async_rollouts import AsyncRolloutMixin


def _host(ray_address):
    return types.SimpleNamespace(async_config=types.SimpleNamespace(ray_address=ray_address))


def _count(monkeypatch, *, launch_nodes: int, cluster_nodes: list[bool] | None, ray_address) -> int:
    monkeypatch.setattr(async_rollouts, "get_num_nodes", lambda: launch_nodes)
    nodes = [{"Alive": alive} for alive in cluster_nodes or []]
    monkeypatch.setattr(async_rollouts, "ray", types.SimpleNamespace(nodes=lambda: nodes))
    return AsyncRolloutMixin._rollout_node_count(_host(ray_address))


@pytest.mark.parametrize(
    ("launch_nodes", "cluster_nodes", "ray_address", "expected"),
    [
        (1, None, None, 1),
        (2, None, None, 2),
        (1, [True], "ray://head:10001", 1),
        (1, [True, True, True], "ray://head:10001", 3),
        (1, [True, False, False], "ray://head:10001", 1),
        (2, [True], "ray://head:10001", 2),
    ],
    ids=[
        "one-node",
        "two-node-launch",
        "head-on-this-host",
        "shared-cluster",
        "dead-nodes-do-not-count",
        "launch-wins",
    ],
)
def test_the_node_count(monkeypatch, launch_nodes, cluster_nodes, ray_address, expected):
    assert (
        _count(monkeypatch, launch_nodes=launch_nodes, cluster_nodes=cluster_nodes, ray_address=ray_address)
        == expected
    )


class _Built(Exception):
    """Past the manager the component start needs actors and an event loop these tests do not."""


def _start_pool(monkeypatch, ray_address=None) -> tuple[dict, list]:
    """Run a rank's pool start up to its manager: the manager's arguments, and each address Ray was started or joined
    at."""
    captured, joined = {}, []

    def build(**kwargs):
        captured.update(kwargs)
        raise _Built

    monkeypatch.setattr(async_rollouts, "RolloutManager", build)
    monkeypatch.setattr(async_rollouts, "ensure_ray_initialized", joined.append)
    # A start that goes around ensure_ray_initialized fails here, before it reaches a real Ray.
    monkeypatch.setattr(
        async_rollouts,
        "ray",
        types.SimpleNamespace(
            is_initialized=lambda: False, init=lambda **kwargs: pytest.fail("the pool start called ray.init itself")
        ),
    )
    host = types.SimpleNamespace(
        _adapter_versions=None,
        _adapter_routes=None,
        async_config=types.SimpleNamespace(
            ray_address=ray_address,
            rollout_actor_budget=1,
            max_concurrent_rollouts=1,
            get_server_urls=lambda: ["http://10.0.0.1:8000"],
            get_rollout_config=lambda **kwargs: None,
        ),
        accelerator=types.SimpleNamespace(num_processes=8),
        parallelism_config=types.SimpleNamespace(get_data_parallel_rank=lambda: 5),
        _resolve_rollout_pool=lambda: RolloutPoolPlan(actors_per_rank=1, max_concurrent=1, warnings=()),
        _environment_spec="env",
        _env_config_dict={},
        _rollout_stop_token_ids=None,
        _reasoning_end_ids=None,
    )
    with pytest.raises(_Built):
        AsyncRolloutMixin._start_rollout_pool(host)
    return captured, joined


def test_each_rank_starts_its_round_robin_at_its_data_parallel_rank(monkeypatch):
    captured, _ = _start_pool(monkeypatch)
    assert captured["first_server"] == 5


@pytest.mark.parametrize("ray_address", [None, "ray://head:10001"], ids=["local", "shared-cluster"])
def test_the_pool_start_reaches_ray_through_the_start_that_turns_off_the_idle_prestart(monkeypatch, ray_address):
    """A bare ``ray.init`` with ``ray_address`` unset starts an instance that prestarts one idle worker per CPU it
    counts, and every rank starts one, which on a many-core host runs a container out of threads."""
    _, joined = _start_pool(monkeypatch, ray_address)
    assert joined == [ray_address]


@pytest.mark.parametrize(
    ("group_size", "local_world", "global_world", "ray_address", "workers", "actors"),
    [(1, 8, 8, None, 256, 32), (2, 8, 8, None, 256, 64), (8, 8, 16, None, 256, 256), (2, 8, 16, "ray://h:1", 256, 32)],
    ids=["no-group", "tp2", "etp8-one-leader", "shared-cluster-counts-leaders"],
)
def test_a_local_pool_is_split_over_the_leaders_of_the_node_alone(
    monkeypatch, group_size, local_world, global_world, ray_address, workers, actors
):
    monkeypatch.setattr(async_rollouts, "get_local_world_size", lambda: local_world)
    monkeypatch.setattr(async_rollouts, "get_global_world_size", lambda: global_world)
    host = types.SimpleNamespace(
        async_config=types.SimpleNamespace(
            ray_address=ray_address,
            rollout_actor_budget=workers,
            eval_rollout_batch_size=None,
            max_concurrent_rollouts=None,
        ),
        _get_tp_or_etp_group_size=lambda: group_size,
        _train_loader_batch_size=lambda: 8,
    )
    assert AsyncRolloutMixin._resolve_rollout_pool(host).actors_per_rank == actors


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
