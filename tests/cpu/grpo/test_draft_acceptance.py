#!/usr/bin/env python
"""``rollout/spec_acceptance`` and ``rollout/spec_draft_tokens`` are the servers' own counters over one round: every
server and engine summed, what was drafted before the round left out, and nothing logged where no server drafts."""

from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from halo.trainers.grpo.environmental import async_rollouts
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer
from halo.trainers.grpo.rollout.draft_acceptance import DraftAcceptance
from halo.weight_sync.group import WeightSyncGroup
from halo.weight_sync.pool import WeightSyncPool
from tests.common.env_grpo_batch import batch_host, episode, row
from tests.common.fake_engines import FakeSGLangServer, FakeVLLMServer

ACCEPTANCE, DRAFT_TOKENS = "rollout/spec_acceptance", "rollout/spec_draft_tokens"
METRICS_ROUTE = "GET /metrics"


@pytest.fixture
def servers():
    pair = [FakeVLLMServer(), FakeVLLMServer()]
    yield pair
    for server in pair:
        server.close()


def _acceptance(*servers) -> DraftAcceptance:
    clients = [server.CLIENT_CLASS(base_url=server.url) for server in servers]
    return DraftAcceptance(lambda: clients)


def _round(acceptance: DraftAcceptance) -> dict[str, list[float]]:
    metrics = defaultdict(list)
    acceptance.log_round(metrics)
    return dict(metrics)


def test_a_round_sums_every_server_and_engine_and_leaves_out_what_came_before(servers):
    """The servers' rates are 0.9 over 100 drafts and 0.5 over 300, so their mean would read 0.7."""
    servers[0].draft_counts = [(500, 1000), (70, 100)]
    servers[1].draft_counts = [(10, 20)]
    acceptance = _acceptance(*servers)
    servers[0].draft_counts = [(545, 1050), (115, 150)]
    servers[1].draft_counts = [(160, 320)]
    assert _round(acceptance) == {ACCEPTANCE: [pytest.approx(240 / 400)], DRAFT_TOKENS: [400.0]}
    servers[1].draft_counts = [(162, 330)]
    assert _round(acceptance) == {ACCEPTANCE: [pytest.approx(0.2)], DRAFT_TOKENS: [10.0]}


def test_a_round_with_no_draft_logs_nothing(servers):
    servers[0].draft_counts = [(500, 1000)]
    acceptance = _acceptance(servers[0])
    assert _round(acceptance) == {}


def test_a_server_that_does_not_draft_logs_nothing_and_is_asked_once(servers):
    drafting, plain = servers
    drafting.draft_counts = [(0, 0)]
    acceptance = _acceptance(drafting, plain)
    drafting.draft_counts = [(8, 10)]
    assert _round(acceptance) == {ACCEPTANCE: [0.8], DRAFT_TOKENS: [10.0]}
    assert _round(_acceptance(plain)) == {}
    assert drafting.count(METRICS_ROUTE) == 2
    assert plain.count(METRICS_ROUTE) == 2, "once per DraftAcceptance, at its construction"


def test_an_engine_that_reports_no_counters_is_never_asked():
    server = FakeSGLangServer()
    try:
        assert _round(_acceptance(server)) == {}
        assert server.count(METRICS_ROUTE) == 0
    finally:
        server.close()


def test_a_restarted_server_counts_from_zero(servers):
    servers[0].draft_counts = [(500, 1000)]
    acceptance = _acceptance(servers[0])
    servers[0].draft_counts = [(30, 40)]
    assert _round(acceptance) == {ACCEPTANCE: [0.75], DRAFT_TOKENS: [40.0]}


def test_a_failed_read_is_warned_and_the_next_covers_both_rounds(servers, caplog):
    servers[0].draft_counts = servers[1].draft_counts = [(0, 0)]
    acceptance = _acceptance(*servers)
    servers[0].draft_counts = servers[1].draft_counts = [(6, 10)]
    servers[0].status["/metrics"] = 503
    assert _round(acceptance) == {ACCEPTANCE: [0.6], DRAFT_TOKENS: [10.0]}
    assert [r.levelname for r in caplog.records if servers[0].url in r.message] == ["WARNING"]
    del servers[0].status["/metrics"]
    servers[0].draft_counts = [(16, 20)]
    assert _round(acceptance) == {ACCEPTANCE: [0.8], DRAFT_TOKENS: [20.0]}


def test_a_single_group_pool_hands_out_one_client_per_server(servers):
    clients = [server.CLIENT_CLASS(base_url=server.url) for server in servers]
    pool = WeightSyncPool(
        [{"url": server.url} for server in servers],
        connection_timeout=0.0,
        client_cls=FakeVLLMServer.CLIENT_CLASS,
        base_group_port=0,
    )
    pool._clients = clients
    assert pool.server_clients == clients
    pool._clients = [WeightSyncGroup(clients, nodes=["a", "b"], group_port=0, group_host=None)]
    assert pool.server_clients == clients


def _env_trainer(*, is_main: bool, server: FakeVLLMServer) -> DistributedAsyncEnvironmentalGRPOTrainer:
    trainer = object.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    trainer._weight_sync_client = trainer._rollout_manager = trainer._loop = None
    trainer._prefetch_thread = trainer._engine_rescore_clients = None
    trainer.accelerator = SimpleNamespace(is_main_process=is_main, device=torch.device("cpu"))
    trainer.async_config = SimpleNamespace(
        rollout_backend="vllm",
        rollout_server_url=server.url,
        rollout_server_configs=None,
        rollout_connection_timeout=0.0,
        rollout_group_port=0,
        rollout_sync_topology="per_server",
    )
    return trainer


def test_only_the_main_process_reads_and_from_before_the_first_round(servers, monkeypatch):
    server = servers[0]
    server.draft_counts = [(500, 1000)]

    def connect(pool, device):
        pool._clients = [server.CLIENT_CLASS(base_url=server.url)]

    monkeypatch.setattr(async_rollouts.WeightSyncPool, "init_communicator", connect)
    peer = _env_trainer(is_main=False, server=server)
    peer._init_weight_sync_client()
    assert peer._draft_acceptance is None
    assert server.count(METRICS_ROUTE) == 0

    main = _env_trainer(is_main=True, server=server)
    main._init_weight_sync_client()
    server.draft_counts = [(509, 1010)]
    assert _round(main._draft_acceptance) == {ACCEPTANCE: [0.9], DRAFT_TOKENS: [10.0]}
    main._cleanup_async_components()
    assert main._draft_acceptance is None


@pytest.mark.parametrize("training", [True, False])
def test_an_environmental_round_is_read_once_every_rank_has_its_episodes(training):
    """The world reduction of the episode metrics is what every rank reaches only with its own round collected."""
    events = []
    host = batch_host([row([6]), row([7])], torch.full((2, 1), -1.0), training=training, is_correction=False)
    host.accelerator = SimpleNamespace(gather=lambda x: x, device=torch.device("cpu"), is_main_process=False)
    host.args.report_to = []
    host.eval_split_rows = lambda rows: rows
    host.state = SimpleNamespace(global_step=1)
    host._group_random_effort = False
    host._tokenizer = None
    host._broadcast_object_from_tp_leader = lambda results: results
    host._is_tp_follower = lambda: False
    host._prefetch_enabled = False
    host._log_rollout_metrics = lambda results, mode, reasoning_tokens: events.append("world reduction")
    host._loop = SimpleNamespace(run_until_complete=lambda results: results)
    host._rollout_manager = SimpleNamespace(collect_rollouts=lambda prompts, contexts: [episode(1.0), episode(0.0)])

    def log_round(metrics):
        events.append("read")
        metrics[ACCEPTANCE].append(0.8)

    host._draft_acceptance = SimpleNamespace(log_round=log_round)
    host._collect_and_score_rollouts([{"prompt": "task"}, {"prompt": "task"}])
    assert events == ["world reduction", "read"]
    assert host._metrics["train" if training else "eval"][ACCEPTANCE] == [0.8]
    assert ACCEPTANCE not in host._metrics["eval" if training else "train"]


@pytest.mark.parametrize("training", [True, False])
def test_online_grpo_logs_the_generation_it_just_ran(servers, monkeypatch, training):
    server = servers[0]
    server.draft_counts = [(500, 1000)]
    trainer = object.__new__(DistributedOnlineGRPOTrainer)
    trainer.vllm_generation = SimpleNamespace(vllm_client=server.CLIENT_CLASS(base_url=server.url))
    trainer.parallelism_config = SimpleNamespace(has_ep_group=False, is_tp_mode=False, is_expert_tp_mode=False)
    trainer.model = SimpleNamespace(training=training)
    trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    trainer._phase_timers = SimpleNamespace(span=lambda *args: nullcontext())
    trainer._broadcast_object_from_tp_leader = lambda result: result

    def generate(self, prompts):
        server.draft_counts = [(507, 1010)]
        return prompts

    parent = next(c for c in DistributedOnlineGRPOTrainer.__mro__[1:] if "_generate_single_turn" in vars(c))
    monkeypatch.setattr(parent, "_generate_single_turn", generate)
    trainer._install_weight_sync()
    assert trainer._generate_single_turn(["prompt"]) == ["prompt"]
    logged = trainer._metrics["train" if training else "eval"]
    assert dict(logged) == {ACCEPTANCE: [0.7], DRAFT_TOKENS: [10.0]}
    assert not trainer._metrics["eval" if training else "train"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
