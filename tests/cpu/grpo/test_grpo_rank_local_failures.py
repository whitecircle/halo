#!/usr/bin/env python
"""A GRPO step that fails on one rank between two collectives must raise on every rank. A lone raise leaves the peers
at the collective until the watchdog. Run on a real 2-rank gloo group with Ray, the actors and the engine stubbed."""

import asyncio
import datetime
import os
import time
import types

import pytest
import torch.distributed as dist

import halo.trainers.grpo.environmental.async_rollouts as async_mod
from halo.trainers.grpo.environmental.async_rollouts import AsyncRolloutMixin
from halo.trainers.grpo.rollout.completions_logging import emit_completion_artifacts
from halo.trainers.parallelism.tp_leader import TPLeaderBroadcastMixin
from tests.common.gloo import run_gloo_ranks

WORLD_SIZE = 2
FAILING_RANK = 1
# A stuck peer surfaces as a failed assertion; generous for an 8-way xdist host.
PG_TIMEOUT = datetime.timedelta(seconds=90)
_PUSH_SECONDS = 0.05


class _Manager:
    """A rollout manager whose actor start fails where the scenario says, and records the pause credit."""

    max_concurrent = 4

    def __init__(self, fail_start: bool, fail_loopback: bool = False):
        self._fail_start = fail_start
        self._fail_loopback = fail_loopback
        self.credited: list[float] = []

    async def start(self):
        if self._fail_start:
            raise RuntimeError("no node can place the rollout actors")

    def reject_loopback_servers(self, num_nodes: int) -> None:
        if self._fail_loopback:
            raise ValueError("a loopback URL in a run spanning several nodes")

    def begin_engine_pause(self) -> None:
        pass

    def end_engine_pause(self, seconds: float) -> None:
        self.credited.append(seconds)


def _scorer_cls(fail: bool):
    class _Scorer:
        BACKEND_NAME = "vLLM"

        def __init__(self, base_url, connection_timeout):
            if fail:
                raise ConnectionError(f"rollout server {base_url} unreachable from this node")

        def close_http_session(self) -> None:
            pass

    return _Scorer


class _Host(AsyncRolloutMixin, TPLeaderBroadcastMixin):
    """The real component start and fenced sync over stubbed Ray, actors and engine."""

    def __init__(self, rank: int, fail_client: bool = False, tp_group: dist.ProcessGroup | None = None):
        self._fail_client = fail_client
        self._tp_group = tp_group
        self.accelerator = types.SimpleNamespace(is_main_process=rank == 0, num_processes=WORLD_SIZE)
        self.parallelism_config = types.SimpleNamespace(get_data_parallel_rank=lambda: rank)
        self.async_config = types.SimpleNamespace(
            ray_address=None,
            rollout_actor_budget=1,
            max_concurrent_rollouts=4,
            eval_rollout_batch_size=None,
            isr_engine_reference=True,
            rollout_backend="vllm",
            rollout_connection_timeout=1.0,
            get_server_urls=lambda: ["http://10.0.0.1:8000"],
            get_rollout_config=lambda **kwargs: None,
        )
        self.state = types.SimpleNamespace(global_step=5)
        self._environment_spec, self._env_config_dict = "env", {}
        self._rollout_env = types.SimpleNamespace(TOOLS_ARRIVE_ON_RESET=False)
        self._rollout_manager = None
        self._weight_version = 0
        self._engine_rescore_clients = None
        self._rollout_start_callback = None
        self._rollout_stop_token_ids = None
        self._reasoning_end_ids = None
        self._loop = None
        self.callbacks: list = []

    def _init_weight_sync_client(self):
        if self._fail_client and self.accelerator.is_main_process:
            raise ConnectionError("the NCCL group to the engine did not form")

    def _get_tp_or_etp_process_group(self) -> dist.ProcessGroup | None:
        return self._tp_group

    def _train_loader_batch_size(self) -> int:
        return 8

    def _get_tp_group_src_rank(self) -> int:
        return 0

    def add_callback(self, callback):
        self.callbacks.append(callback)


def _record(tmp_dir: str, rank: int, step) -> None:
    """Run ``step`` and write what it raised (or ``NO RAISE``): a rank that never returns writes nothing."""
    try:
        step()
        result = "NO RAISE"
    except Exception as e:
        result = f"{type(e).__name__}: {e}"
    with open(os.path.join(tmp_dir, f"result_{rank}.txt"), "w") as fh:
        fh.write(result)


def _start_worker(rank: int, tmp_dir: str, failure: str, failing_rank: int) -> None:
    failing = rank == failing_rank
    async_mod.ensure_ray_initialized = lambda address=None: None
    async_mod.RolloutManager = lambda **kwargs: _Manager(
        fail_start=failing and failure == "actors", fail_loopback=failing and failure == "loopback"
    )
    async_mod.resolve_weight_sync_client = lambda backend: _scorer_cls(failing and failure == "rescore_client")
    _record(tmp_dir, rank, _Host(rank, fail_client=failing and failure == "sync_client")._init_async_components)


def _tool_discovery_worker(rank: int, tmp_dir: str, fail_discovery: bool) -> None:
    async_mod.ensure_ray_initialized = lambda address=None: None
    async_mod.RolloutManager = lambda **kwargs: _Manager(fail_start=False)
    host = _Host(rank, tp_group=dist.group.WORLD)
    host.async_config.isr_engine_reference = False
    schema = [{"type": "function", "function": {"name": "tool"}}]
    discovery_loops = []
    attempted_broadcasts = []

    async def discover():
        discovery_loops.append(asyncio.get_running_loop())
        if fail_discovery:
            raise ConnectionError("MCP tool discovery failed")
        return schema

    def unexpected_broadcast(value):
        attempted_broadcasts.append(value)
        raise AssertionError("schema broadcast entered despite failed discovery")

    host._rollout_env = types.SimpleNamespace(TOOLS_ARRIVE_ON_RESET=True, discover_tools_schema=discover)
    if fail_discovery:
        host._broadcast_object_from_tp_leader = unexpected_broadcast

    try:
        _record(tmp_dir, rank, host._init_async_components)
        if rank == 0:
            assert host._loop is not None
            assert discovery_loops == [host._loop]
        else:
            assert host._loop is None
            assert discovery_loops == []
        assert attempted_broadcasts == []
        if not fail_discovery:
            assert host._tools_schema == schema
    finally:
        if host._loop is not None:
            host._loop.close()
            asyncio.set_event_loop(None)


def _sync_worker(rank: int, tmp_dir: str) -> None:
    host = _Host(rank)
    host._rollout_manager = _Manager(fail_start=False)

    def push(force=False):
        if rank == FAILING_RANK:
            raise RuntimeError("expert gather refused a DTensor on this rank")
        time.sleep(_PUSH_SECONDS)
        return True

    host._sync_weights_to_engine = push
    _record(tmp_dir, rank, host._sync_weights_to_engine_fenced)
    with open(os.path.join(tmp_dir, f"credit_{rank}.txt"), "w") as fh:
        fh.write(" ".join(str(seconds) for seconds in host._rollout_manager.credited))


def _completions_worker(rank: int, tmp_dir: str, rank_local: bool) -> None:
    # A file where the completions directory goes: the writer's makedirs fails, as on a read-only mount. Rank-local
    # parts are written by every rank, so only the failing rank's node is blocked.
    blocked = os.path.join(tmp_dir, f"blocked_{rank}")
    with open(blocked, "w"):
        pass
    unblocked = rank_local and rank != FAILING_RANK
    trainer = types.SimpleNamespace(
        RANK_LOCAL_COMPLETION_LOGS=rank_local,
        state=types.SimpleNamespace(global_step=7),
        args=types.SimpleNamespace(
            output_dir=os.path.join(tmp_dir, f"out_{rank}") if unblocked else os.path.join(blocked, "out"),
            # A wandb table is wanted, so the per-rank parts' path gathers its sample after the write.
            report_to=["wandb"],
        ),
        model=types.SimpleNamespace(training=True),
        num_completions_to_print=1,
        log_unique_prompts=False,
        _logs={
            "prompt": ["p"],
            "completion": ["c"],
            "rewards": {"environment_reward": [1.0]},
            "advantages": [0.5],
            "extra": {},
            "images": [],
        },
    )
    _record(tmp_dir, rank, lambda: emit_completion_artifacts(trainer, console=False, save=True))


def _results(tmp_path) -> dict[int, str]:
    results = {}
    for rank in range(WORLD_SIZE):
        path = tmp_path / f"result_{rank}.txt"
        results[rank] = path.read_text() if path.exists() else "NO RESULT (the rank never returned)"
    return results


def _assert_raised_everywhere(results: dict[int, str], cause: str, failing_rank: int) -> None:
    for rank, result in results.items():
        assert result != "NO RAISE", f"rank {rank} sailed past the failure: {results}"
        assert cause in result, f"rank {rank} was not told the real cause: {results}"
        assert f"rank {failing_rank}" in result, f"rank {rank} was not told which rank failed: {results}"


@pytest.mark.parametrize(
    ("failure", "cause", "failing_rank"),
    [
        ("rescore_client", "unreachable from this node", FAILING_RANK),
        ("actors", "no node can place the rollout actors", FAILING_RANK),
        ("loopback", "a loopback URL in a run spanning several nodes", FAILING_RANK),
        ("sync_client", "the NCCL group to the engine did not form", 0),
    ],
)
def test_a_rank_local_component_start_failure_raises_on_every_rank(tmp_path, failure, cause, failing_rank):
    """Rank 1 cannot reach the server its re-score client checks, or cannot place its actors, while rank 0
    starts cleanly and heads into the start verdict; or the main process's weight-sync client fails, which
    the formation's verdict right after it carries."""
    run_gloo_ranks(_start_worker, WORLD_SIZE, str(tmp_path), failure, failing_rank, pg_timeout=PG_TIMEOUT)
    _assert_raised_everywhere(_results(tmp_path), cause, failing_rank)


@pytest.mark.parametrize("fail_discovery", [False, True], ids=["broadcast", "fenced-failure"])
def test_tool_discovery_at_tp_startup(tmp_path, fail_discovery):
    """Only the leader discovers tools. Its schema reaches a loopless follower, or both ranks reject the failure."""
    run_gloo_ranks(_tool_discovery_worker, WORLD_SIZE, str(tmp_path), fail_discovery, pg_timeout=PG_TIMEOUT)
    if fail_discovery:
        _assert_raised_everywhere(_results(tmp_path), "MCP tool discovery failed", failing_rank=0)
    else:
        assert _results(tmp_path) == {0: "NO RAISE", 1: "NO RAISE"}


def test_the_rescore_clients_are_built_at_component_start(monkeypatch):
    """At start, under the start verdict: the batch build that reads them sits between collectives that could not
    report a server this rank cannot reach."""
    monkeypatch.setattr(async_mod, "ensure_ray_initialized", lambda address=None: None)
    monkeypatch.setattr(async_mod, "RolloutManager", lambda **kwargs: _Manager(fail_start=False))
    monkeypatch.setattr(async_mod, "resolve_weight_sync_client", lambda backend: _scorer_cls(False))
    host = _Host(0)
    host._init_async_components()
    assert len(host._engine_rescore_clients) == 1

    # A fresh host: a second init on the first returns before the start, its components already up.
    host = _Host(0)
    host.async_config.isr_engine_reference = False
    host._init_async_components()
    assert host._rollout_manager is not None, "the second start never ran"
    assert host._engine_rescore_clients is None, "a run without the re-score built its clients"


def test_a_non_main_rank_weight_sync_failure_raises_on_every_rank(tmp_path):
    """The gather inside the push runs on every rank, so a non-main rank can fail it alone while the main
    process heads for the barrier after the sync. The pause credit stays the main process's push
    duration, on every rank."""
    run_gloo_ranks(_sync_worker, WORLD_SIZE, str(tmp_path), pg_timeout=PG_TIMEOUT)
    _assert_raised_everywhere(_results(tmp_path), "expert gather refused a DTensor", FAILING_RANK)
    credits = [float((tmp_path / f"credit_{rank}.txt").read_text()) for rank in range(WORLD_SIZE)]
    assert credits[0] == credits[1] >= _PUSH_SECONDS, f"the ranks credited different pauses: {credits}"


@pytest.mark.parametrize(
    ("rank_local", "failing_rank"), [(False, 0), (True, FAILING_RANK)], ids=["world-record", "per-rank-parts"]
)
def test_a_completions_writer_failure_raises_on_every_rank(tmp_path, rank_local, failing_rank):
    """The world's record has one writer (rank 0, shared output filesystem); per-rank parts are written by every
    rank, here failing on one rank's node only, which must still join the sample gather that follows."""
    run_gloo_ranks(_completions_worker, WORLD_SIZE, str(tmp_path), rank_local, pg_timeout=PG_TIMEOUT)
    _assert_raised_everywhere(_results(tmp_path), "NotADirectoryError", failing_rank=failing_rank)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
