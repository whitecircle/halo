#!/usr/bin/env python
"""``OfflineGRPOTrainer.log`` must always call ``WorldMetrics.flush`` on every rank in its stage group, even when a
rank recorded no batches, so an asymmetric rank cannot deadlock the collective."""

from __future__ import annotations

import datetime
from types import SimpleNamespace
from unittest import mock

import pytest
import torch.distributed as dist
from transformers import Trainer

from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.gloo import run_gloo_ranks

_PG_TIMEOUT = datetime.timedelta(seconds=10)


def _asymmetric_eval_log_worker(rank: int) -> None:
    host = object.__new__(OfflineGRPOTrainer)
    host.model = SimpleNamespace(training=False)
    host._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    host._pp_runner = None
    host._pp_stage_group = None
    host.min_log_prob = None
    logged: list[dict[str, float]] = []

    if rank == 0:
        host._sign_metrics["eval"].mean("positive/loss", 2.0, 4)

    with mock.patch.object(Trainer, "log", lambda self, logs, start_time=None: logged.append(logs)):
        host.log({"eval_loss": 0.5})

    assert len(logged) == 1
    assert logged[0]["eval_loss"] == pytest.approx(0.5)
    assert logged[0]["eval_positive/loss"] == pytest.approx(2.0)


def _pp_asymmetric_eval_log_worker(rank: int) -> None:
    # 2 pipeline stages x 2 DP replicas: stage 0 is [0, 1], stage 1 (last) is [2, 3]; chains are [0, 2] and [1, 3].
    stage_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    chain_groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
    stage, replica = rank // 2, rank % 2

    host = object.__new__(OfflineGRPOTrainer)
    host.model = SimpleNamespace(training=False)
    host._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    host._pp_runner = object()
    host._pp_stage_group = stage_groups[stage]
    host._pp_chain_group = chain_groups[replica]
    host.parallelism_config = SimpleNamespace(pp_chain_ranks=lambda: [replica, 2 + replica])
    host.min_log_prob = None
    logged: list[dict[str, float]] = []

    # Only one of the two last-stage replicas records; rank 3 (last stage) and ranks 0, 1 (first stage) record nothing.
    if rank == 2:
        host._sign_metrics["eval"].mean("positive/loss", 2.0, 4)

    with mock.patch.object(Trainer, "log", lambda self, logs, start_time=None: logged.append(logs)):
        host.log({"eval_loss": 0.5})

    assert len(logged) == 1
    assert logged[0]["eval_loss"] == pytest.approx(0.5)
    assert logged[0]["eval_positive/loss"] == pytest.approx(2.0)


def test_offline_grpo_log_flushes_without_deadlock_when_one_rank_recorded_nothing():
    run_gloo_ranks(_asymmetric_eval_log_worker, 2, pg_timeout=_PG_TIMEOUT)


def test_offline_grpo_pp_log_flushes_without_deadlock_when_one_last_stage_replica_recorded_nothing():
    run_gloo_ranks(_pp_asymmetric_eval_log_worker, 4, pg_timeout=_PG_TIMEOUT)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
