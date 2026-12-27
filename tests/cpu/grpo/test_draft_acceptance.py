#!/usr/bin/env python
"""``rollout/spec_acceptance`` and ``rollout/spec_draft_tokens`` are the servers' own counters over one round: every
server and engine summed, what was drafted before the round left out, and nothing logged where no server drafts."""

import threading
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import requests
import torch

from halo.trainers.grpo import online
from halo.trainers.grpo.environmental import async_rollouts
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer
from halo.trainers.grpo.rollout.draft_acceptance import DraftAcceptance
from halo.weight_sync.clients.base import DraftCounts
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
    return DraftAcceptance([server.CLIENT_CLASS(base_url=server.url) for server in servers])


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


@pytest.mark.parametrize(
    "since_restart",
    [
        pytest.param((30, 40), id="drafted-less-than-before"),
        pytest.param((300, 1200), id="drafted-more-accepted-less"),
        pytest.param((1100, 1150), id="accepted-more-than-it-could-have-drafted"),
    ],
)
def test_a_restarted_server_counts_from_zero(servers, since_restart):
    servers[0].draft_counts = [(900, 1000)]
    acceptance = _acceptance(servers[0])
    servers[0].draft_counts = [since_restart]
    accepted, drafted = since_restart
    assert _round(acceptance) == {ACCEPTANCE: [pytest.approx(accepted / drafted)], DRAFT_TOKENS: [float(drafted)]}


def test_a_failed_read_is_warned_and_the_next_covers_both_rounds(servers, caplog):
    servers[0].draft_counts = servers[1].draft_counts = [(0, 0)]
    acceptance = _acceptance(*servers)
    servers[0].draft_counts = servers[1].draft_counts = [(6, 10)]
    servers[0].status["/metrics"] = 503
    assert _round(acceptance) == {ACCEPTANCE: [0.6], DRAFT_TOKENS: [10.0]}
    assert [r.levelname for r in caplog.records if servers[0].url in r.message] == ["WARNING"]
    assert servers[0].count(METRICS_ROUTE) == 2, "a failed read is not retried: once at construction, once this round"
    del servers[0].status["/metrics"]
    servers[0].draft_counts = [(16, 20)]
    assert _round(acceptance) == {ACCEPTANCE: [0.8], DRAFT_TOKENS: [20.0]}


def test_a_read_waits_ten_seconds_at_most(servers, monkeypatch):
    """A stuck server holds the main process that long while the other ranks wait."""
    waits = []
    send = requests.request

    def record(method, url, **kwargs):
        if url.endswith("/metrics"):
            waits.append(kwargs["timeout"])
        return send(method, url, **kwargs)

    monkeypatch.setattr(requests, "request", record)
    servers[0].draft_counts = [(0, 0)]
    _round(_acceptance(servers[0]))
    assert waits == [10, 10]


def test_a_first_reading_that_fails_leaves_the_next_to_set_the_baseline(servers):
    """The totals from before the run would otherwise be logged as the round's."""
    servers[0].draft_counts = [(500, 1000)]
    servers[0].status["/metrics"] = 503
    acceptance = _acceptance(servers[0])
    del servers[0].status["/metrics"]
    assert _round(acceptance) == {}
    servers[0].draft_counts = [(506, 1010)]
    assert _round(acceptance) == {ACCEPTANCE: [0.6], DRAFT_TOKENS: [10.0]}


def test_the_servers_are_read_together():
    """Each read returns only once both have started, so one after another would log nothing."""
    both_started = threading.Barrier(2)
    totals = {"http://a": DraftCounts(0.0, 0.0), "http://b": DraftCounts(0.0, 0.0)}

    def client(url: str) -> SimpleNamespace:
        def read_draft_counts() -> DraftCounts:
            both_started.wait(timeout=10)
            return totals[url]

        return SimpleNamespace(base_url=url, read_draft_counts=read_draft_counts)

    acceptance = DraftAcceptance([client(url) for url in totals])
    totals.update({"http://a": DraftCounts(3.0, 10.0), "http://b": DraftCounts(5.0, 10.0)})
    assert _round(acceptance) == {ACCEPTANCE: [0.4], DRAFT_TOKENS: [20.0]}


def _env_trainer(
    *servers: FakeVLLMServer, is_main: bool, pushes_base: bool
) -> DistributedAsyncEnvironmentalGRPOTrainer:
    trainer = object.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    trainer._weight_sync_client = trainer._rollout_manager = trainer._loop = None
    trainer._prefetch_thread = trainer._engine_rescore_clients = None
    trainer._pushes_base = pushes_base
    trainer.accelerator = SimpleNamespace(is_main_process=is_main, device=torch.device("cpu"))
    trainer.async_config = SimpleNamespace(
        rollout_backend="vllm",
        rollout_server_url=servers[0].url,
        rollout_server_configs=None,
        rollout_connection_timeout=0.0,
        rollout_group_port=0,
        rollout_sync_topology="per_server",
        get_server_urls=lambda: [server.url for server in servers],
    )
    return trainer


@pytest.mark.parametrize("pushes_base", [True, False], ids=["base-pushed", "adapter-only"])
def test_only_the_main_process_reads_and_from_before_the_first_round(servers, monkeypatch, pushes_base):
    servers[0].draft_counts = [(500, 1000)]
    servers[1].draft_counts = [(10, 20)]
    monkeypatch.setattr(async_rollouts.WeightSyncPool, "init_communicator", lambda pool, device: None)
    peer = _env_trainer(*servers, is_main=False, pushes_base=pushes_base)
    peer._init_weight_sync_client()
    assert peer._draft_acceptance is None
    assert [server.count(METRICS_ROUTE) for server in servers] == [0, 0]

    main = _env_trainer(*servers, is_main=True, pushes_base=pushes_base)
    main._init_weight_sync_client()
    servers[0].draft_counts = [(509, 1010)]
    servers[1].draft_counts = [(13, 50)]
    assert _round(main._draft_acceptance) == {ACCEPTANCE: [0.3], DRAFT_TOKENS: [40.0]}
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


def _online_trainer(server: FakeVLLMServer) -> DistributedOnlineGRPOTrainer:
    trainer = object.__new__(DistributedOnlineGRPOTrainer)
    trainer.vllm_generation = SimpleNamespace(vllm_client=server.CLIENT_CLASS(base_url=server.url))
    trainer.parallelism_config = SimpleNamespace(has_ep_group=False, is_tp_mode=False, is_expert_tp_mode=False)
    return trainer


def test_online_grpo_reads_on_the_main_process_alone(servers, monkeypatch):
    """TRL builds its client on that process alone, so no other rank has one to read."""
    for is_main in (False, True):
        monkeypatch.setattr(online, "is_global_main_process", lambda is_main=is_main: is_main)
        trainer = _online_trainer(servers[0])
        trainer._install_weight_sync()
        assert (trainer._draft_acceptance is not None) == is_main
        assert servers[0].count(METRICS_ROUTE) == int(is_main)


@pytest.mark.parametrize("training", [True, False])
def test_online_grpo_logs_the_generation_it_just_ran(servers, monkeypatch, training):
    server = servers[0]
    server.draft_counts = [(500, 1000)]
    trainer = _online_trainer(server)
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
