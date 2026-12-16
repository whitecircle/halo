#!/usr/bin/env python
"""Each episode carries the weight version it started under and the one it returned under, counted by the manager from
the pushes the trainer reports."""

from __future__ import annotations

import asyncio
import collections
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from halo.environments.episodes.messages import Trajectory
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.environments.rollouts.ray_actors import RolloutManager


def _manager(max_concurrent: int = 4) -> RolloutManager:
    manager = RolloutManager(
        num_workers=1,
        env_type="native_math",
        env_config={},
        server_urls=["http://x"],
        rollout_config=RolloutConfig(episode_timeout=30.0),
        max_concurrent_rollouts=max_concurrent,
    )
    manager._started = True
    return manager


def _actor(manager: RolloutManager, held: set[str] = frozenset(), fail: set[str] = frozenset()):
    """An actor whose episodes for the prompts in ``held`` run until the push lands and the rest return at once, those
    in ``fail`` raising. Returns the push's event and each prompt's start event."""
    pushed = asyncio.Event()
    started = collections.defaultdict(asyncio.Event)

    def _remote(*, prompt, context, server_url, config):
        async def _episode():
            started[prompt].set()
            if prompt in held:
                await pushed.wait()
            if prompt in fail:
                raise RuntimeError("server gone")
            return RolloutResult(prompt=prompt, trajectory=Trajectory(done=True), terminated_naturally=True)

        return asyncio.ensure_future(_episode())

    manager._actors = [SimpleNamespace(run_episode=SimpleNamespace(remote=_remote))]
    return pushed, started


def _received(manager: RolloutManager, prompt: str) -> asyncio.Event:
    """Set once the manager has the episode for ``prompt`` back. Its versions are taken before the manager next yields,
    so a push that waits for this lands after them."""
    event = asyncio.Event()
    play = manager._play_leased

    async def _play(episode_prompt, ctx, config, adapter):
        result = await play(episode_prompt, ctx, config, adapter)
        if episode_prompt == prompt:
            event.set()
        return result

    manager._play_leased = _play
    return event


async def _push(manager: RolloutManager, pushed: asyncio.Event, after: asyncio.Event) -> None:
    """One push once ``after`` is set, then the held episodes go on."""
    await after.wait()
    manager.begin_engine_pause()
    manager.end_engine_pause(0.01)
    pushed.set()


def test_only_a_push_that_moved_weights_advances_the_version():
    async def scenario():
        manager = _manager()
        manager.begin_engine_pause()
        manager.end_engine_pause(0.0)
        assert manager.weight_version == 0, "a sync that pushed nothing"
        manager.begin_engine_pause()
        manager.end_engine_pause(1.5)
        assert manager.weight_version == 1

    asyncio.run(scenario())


def test_a_push_mid_episode_tags_the_episode_as_crossing_it():
    async def scenario():
        """The push lands once the short episode is back and before the long one ends."""
        manager = _manager()
        pushed, _ = _actor(manager, held={"long"})
        short_back = _received(manager, "short")
        results, _ = await asyncio.gather(
            manager.collect_rollouts(["long", "short"]), _push(manager, pushed, after=short_back)
        )
        versions = {r.prompt: (r.dispatch_weight_version, r.return_weight_version) for r in results}
        assert versions == {"long": (0, 1), "short": (0, 0)}

    asyncio.run(scenario())


def test_an_episode_queued_behind_the_cap_is_tagged_when_it_takes_its_slot():
    async def scenario():
        """One slot: the second episode starts after the push that lands while the first runs."""
        manager = _manager(max_concurrent=1)
        pushed, started = _actor(manager, held={"first"})
        results, _ = await asyncio.gather(
            manager.collect_rollouts(["first", "second"]), _push(manager, pushed, after=started["first"])
        )
        versions = {r.prompt: (r.dispatch_weight_version, r.return_weight_version) for r in results}
        assert versions == {"first": (0, 1), "second": (1, 1)}

    asyncio.run(scenario())


def test_an_episode_that_errors_is_tagged_too():
    async def scenario():
        manager = _manager()
        pushed, started = _actor(manager, held={"lost"}, fail={"lost"})
        (result,), _ = await asyncio.gather(
            manager.collect_rollouts(["lost"]), _push(manager, pushed, after=started["lost"])
        )
        assert result.error and (result.dispatch_weight_version, result.return_weight_version) == (0, 1)

    asyncio.run(scenario())


def test_an_adapter_episode_never_crosses_a_push():
    async def scenario():
        """It leases one adapter version for its whole length, so a push serves its turns nothing new."""
        manager = _manager()

        @contextmanager
        def _lease():
            yield "adapter-0"

        manager._adapter_versions = SimpleNamespace(lease=_lease)
        manager._adapter_model_name = lambda adapter: adapter
        pushed, started = _actor(manager, held={"long"})
        (result,), _ = await asyncio.gather(
            manager.collect_rollouts(["long"]), _push(manager, pushed, after=started["long"])
        )
        assert (result.dispatch_weight_version, result.return_weight_version) == (0, 0)
        assert manager.weight_version == 1

    asyncio.run(scenario())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
