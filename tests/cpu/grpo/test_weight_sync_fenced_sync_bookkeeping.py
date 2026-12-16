#!/usr/bin/env python
"""What the fenced weight sync does besides pushing: credit the pause to in-flight episodes, and release the
score-only clients' HTTP sessions at cleanup."""

import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.ray_actors import RolloutManager
from halo.trainers.grpo.environmental.async_rollouts import AsyncRolloutMixin

_SYNC_S = 0.05


class _Trainer(AsyncRolloutMixin):
    """The attributes the fenced sync reads, around a push that takes ``_SYNC_S`` (or declines, or fails)."""

    def __init__(self, manager, outcome):
        self._rollout_manager = manager
        self.accelerator = SimpleNamespace(is_main_process=True)
        self.state = SimpleNamespace(global_step=3)
        self.async_config = SimpleNamespace(rollout_backend="vllm")
        self._outcome = outcome
        self._weight_version = 0

    def _sync_weights_to_engine(self, force=False):
        if self._outcome == "fail":
            raise ConnectionError("server gone")
        time.sleep(_SYNC_S)
        return self._outcome == "pushed"


def _manager() -> RolloutManager:
    return RolloutManager(
        num_workers=1,
        env_type="native_math",
        env_config={},
        server_urls=["http://x"],
        rollout_config=RolloutConfig(),
        max_concurrent_rollouts=1,
    )


def _window_closed(manager: RolloutManager) -> bool:
    """A closed window stops accruing: the credit reads the same a moment later."""
    before = manager.paused_seconds
    time.sleep(0.01)
    return manager.paused_seconds == before


def test_a_push_credits_its_duration_and_closes_the_window():
    manager = _manager()
    trainer = _Trainer(manager, "pushed")
    assert trainer._sync_weights_to_engine_fenced() is True
    assert manager.paused_seconds >= _SYNC_S
    assert _window_closed(manager), "the window must close, or the credit grows forever"
    assert trainer._weight_version == manager.weight_version == 1, "a push advances both weight versions"


def test_a_declined_step_credits_nothing():
    manager = _manager()
    trainer = _Trainer(manager, "declined")
    assert trainer._sync_weights_to_engine_fenced() is False
    assert manager.paused_seconds == 0.0
    assert _window_closed(manager)
    assert trainer._weight_version == manager.weight_version == 0, "no weights moved"


def test_a_failed_push_closes_the_window_before_raising():
    manager = _manager()
    trainer = _Trainer(manager, "fail")
    with pytest.raises(RuntimeError, match="server gone"):
        trainer._sync_weights_to_engine_fenced()
    assert _window_closed(manager)
    assert manager.paused_seconds == 0.0, "a push that never landed paused no engine"
    assert trainer._weight_version == manager.weight_version == 0


def test_a_rank_without_a_manager_counts_the_pushes_too():
    """A TP/ETP follower runs no rollouts but logs the round's staleness against the same count."""
    trainer = _Trainer(None, "pushed")
    trainer._sync_weights_to_engine_fenced()
    trainer._sync_weights_to_engine_fenced()
    assert trainer._weight_version == 2


def test_cleanup_closes_the_score_only_clients_sessions():
    trainer = _Trainer(None, "pushed")
    trainer._weight_sync_client = None
    trainer._loop = None
    trainer._prefetch_thread = None
    clients = [Mock(), Mock()]
    trainer._engine_rescore_clients = list(clients)

    trainer._cleanup_async_components()

    assert all(client.close_http_session.call_count == 1 for client in clients)
    assert trainer._engine_rescore_clients is None


def test_cleanup_restarts_the_count_for_the_next_runs_manager():
    """A second train() builds a manager that counts from 0. A count carried over would add this run's pushes to every
    staleness the next run logs."""
    trainer = _Trainer(None, "pushed")
    trainer._sync_weights_to_engine_fenced()
    trainer._weight_sync_client = None
    trainer._loop = None
    trainer._prefetch_thread = None
    trainer._engine_rescore_clients = None

    trainer._cleanup_async_components()

    assert trainer._weight_version == _manager().weight_version == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
