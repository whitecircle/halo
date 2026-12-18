#!/usr/bin/env python
"""An engine call that fails ends the trainer's push with the engine's reply and what to do, and leaves the server
paused only where the engine holds what no sync repairs. Each case runs the real clients of both engines behind the
pool, through the trainer's own push, against a fake control plane and a stand-in for the group's ring."""

from __future__ import annotations

import logging

import pytest
import requests
from torch import nn

from halo.trainers.grpo.rollout.weight_push import sync_weights_to_client
from halo.weight_sync import pool as pool_module
from halo.weight_sync.clients import base as client_base
from halo.weight_sync.clients import sglang as sglang_client
from halo.weight_sync.clients import vllm as vllm_client
from halo.weight_sync.clients.server_calls import AsyncCall
from halo.weight_sync.pool import WeightSyncPool
from tests.common.fake_engines import SGLANG_NO_SESSION, FakeEngineServer
from tests.common.weight_sync import run_bounded
from tests.common.weight_sync_ring import FakeRing, fake_servers, ring_client_class

_ENGINES = ["sglang", "vllm"]
_DECLARE = {"sglang": "/update_weights_from_distributed", "vllm": "/update_weights"}
_CLOSE = {"sglang": "/end_weight_update", "vllm": "/finish_weight_update"}
_RESUME = {"sglang": "/continue_generation", "vllm": "/resume"}
_TEARDOWN = {"sglang": "/destroy_weights_update_group", "vllm": "/shutdown_weight_transfer_engine"}
_BACKEND = {"sglang": "SGLang", "vllm": "vLLM"}
# What each engine answers a close with no session open.
_NO_SESSION = {
    "sglang": SGLANG_NO_SESSION,
    "vllm": "finish_weight_update called without a matching start_weight_update.",
}
# Each engine's answer to a chunk whose receive failed in NCCL, before its loader ran.
_RECEIVE_FAILED = {
    "sglang": "Failed to receive weights: NCCL error: invalid argument",
    "vllm": "NCCL error: invalid argument",
}
# SGLang 0.5.22's answer to a chunk its loader failed partway through.
_PARTIAL_LOAD = (
    "Failed to update parameter online: size mismatch. The full weights of the ModelRunner are partially updated. "
    "Please discard the whole weights."
)
# Far above every bound the tests set and far below the 600 s chunk deadline, so a call that waits for that deadline,
# or never returns, is observed rather than waited out.
_JOIN_TIMEOUT_S = 30.0
# Under the pool's chunk budget, the push's 8x8 weight and its bias ride one chunk; over it, two.
_TWO_CHUNK_BUDGET = 64


@pytest.fixture(autouse=True)
def short_bounds(monkeypatch):
    for module in (client_base, sglang_client, vllm_client):
        monkeypatch.setattr(module, "CLEANUP_TIMEOUT_S", 2)
    monkeypatch.setattr(client_base, "SERVER_ERROR_GRACE_S", 0.5)


@pytest.fixture(params=[1, 2], ids=["one-chunk", "two-chunks"])
def chunks(request, monkeypatch) -> int:
    """How many chunks a push sends: the tail alone, or a first chunk flushed mid-push ahead of the tail."""
    if request.param == 2:
        monkeypatch.setattr(pool_module, "WEIGHT_SYNC_CHUNK_BYTES", _TWO_CHUNK_BUDGET)
    return request.param


@pytest.fixture
def rig():
    """``build(engine, ring, worlds, topology)``: formed pool over fresh fake servers; all are released after."""
    built: list[tuple[WeightSyncPool, list[FakeEngineServer], FakeRing]] = []

    def build(engine: str, ring: FakeRing, worlds: tuple[int, ...] = (1,), topology: str = "per_server"):
        servers = fake_servers(engine, list(worlds))
        pool = WeightSyncPool(
            server_configs=[{"url": server.url} for server in servers],
            connection_timeout=5.0,
            client_cls=ring_client_class(engine, ring),
            base_group_port=0,
            topology=topology,
        )
        built.append((pool, servers, ring))
        pool.init_communicator("cpu")
        return pool, servers

    yield build
    for pool, servers, ring in built:
        ring.peers_ready.set()
        pool.close_communicator()
        for server in servers:
            server.close()


def _push(pool: WeightSyncPool) -> list[BaseException | None]:
    """One push through the trainer's entry on its only rank, bounded so a hang is an empty outcome."""
    policy = nn.Linear(8, 8)
    return run_bounded(lambda: sync_weights_to_client(policy, pool, is_main=True, is_tp_main=True), _JOIN_TIMEOUT_S)


def _refuse_chunk(server: FakeEngineServer, engine: str, reply: str) -> None:
    """Refuse every chunk with ``reply``. vLLM's failed chunk also ends its update session, so its close is refused."""
    server.refusals[_DECLARE[engine]] = (400, reply)
    if engine == "vllm":
        server.refusals[_CLOSE[engine]] = (400, _NO_SESSION[engine])


@pytest.mark.parametrize("engine", _ENGINES)
def test_a_push_declares_as_many_chunks_as_the_rig_sets(rig, engine, chunks):
    pool, (server,) = rig(engine, FakeRing())

    assert _push(pool) == [None]
    assert server.count(f"POST {_DECLARE[engine]}") == chunks


@pytest.mark.parametrize("engine", _ENGINES)
def test_a_chunk_refused_while_its_send_is_held_raises_with_the_reply_and_aborts_the_send(rig, engine, chunks):
    """NCCL creates an SGLang group's communicator inside the first broadcast and waits there for the engine's half,
    so a send waited on alone would never come back to read the engine's refusal. SGLang's failed receive loads
    nothing and its session open unloads nothing, so that server is resumed on its own weights; vLLM's open unloads
    the model and its failed chunk ends the session, so that server is left paused for a restart."""
    ring = FakeRing(ready=False, abortable=False)
    pool, (server,) = rig(engine, ring)
    _refuse_chunk(server, engine, _RECEIVE_FAILED[engine])

    outcome = _push(pool)

    assert outcome, "the push still waits on a held broadcast, with the engine's refusal unread"
    message = str(outcome[0])
    assert _RECEIVE_FAILED[engine] in message and "after the engine refused the chunk" in message, message
    assert "NCCL_CUMEM_ENABLE" not in message, "an engine that answered was blamed with the causes of a silent one"
    assert ring.aborted.is_set(), "the held broadcast's transport was left to the next sync"
    if engine == "sglang":
        assert not server.paused and server.count("POST /continue_generation") > 0, (
            "nothing landed, yet the server stays paused"
        )
    else:
        assert "no model, as the update's open unloaded it" in message and "RESTART the vLLM server" in message
        assert "not retried" in message and "reconnect retry failed" not in message, message
        assert server.paused and server.count("POST /start_weight_update") == 1, "a server with no model was replayed"


@pytest.mark.parametrize("engine", _ENGINES)
def test_a_send_held_with_no_answer_from_the_engine_ends_at_the_chunk_deadline_naming_the_causes(
    rig, engine, monkeypatch
):
    monkeypatch.setattr(client_base, "CHUNK_SYNC_TIMEOUT_S", 1.0)
    ring = FakeRing(ready=False, abortable=False)
    pool, (server,) = rig(engine, ring)
    server.hold.add(_DECLARE[engine])

    outcome = _push(pool)

    assert outcome, "the push outlived the chunk deadline"
    message = str(outcome[0])
    assert "after the 1s chunk deadline, with no answer from the engine" in message, message
    assert "NCCL_CUMEM_ENABLE=1" in message and "restart the server if it stays paused" in message, message


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize(
    ("error", "said"),
    [
        (requests.exceptions.ConnectionError("Connection aborted: RemoteDisconnected"), "call failed"),
        (requests.exceptions.ReadTimeout("Read timed out"), "with no answer from the engine"),
    ],
    ids=["dropped", "timed-out"],
)
def test_a_send_held_when_the_engine_call_ends_without_a_reply_says_how_it_ended(
    rig, engine, error, said, monkeypatch
):
    """A server that dies mid-receive ends the declare at once, long before the chunk deadline; the declare's own read
    timeout is the engine giving no answer."""
    ring = FakeRing(ready=False, abortable=False)
    pool, _ = rig(engine, ring)

    def ended_without_a_reply(self, chunk, final):
        def fail():
            raise error

        return AsyncCall(fail, name=_DECLARE[engine])

    monkeypatch.setattr(type(pool._clients[0]), "declare_chunk", ended_without_a_reply)

    outcome = _push(pool)

    assert outcome, "the push still waits on a held broadcast after the engine's call ended"
    message = str(outcome[0])
    assert said in message and str(error) in message, message
    if said == "call failed":
        assert f"the engine's {_DECLARE[engine]} call failed" in message, message
        assert "chunk deadline" not in message, "a call that failed at once was reported as the deadline passing"
    assert ring.aborted.is_set()


@pytest.mark.parametrize("engine", _ENGINES)
def test_a_send_still_held_at_the_deadline_after_the_engine_took_the_chunk_names_the_causes(rig, engine, monkeypatch):
    monkeypatch.setattr(client_base, "CHUNK_SYNC_TIMEOUT_S", 1.0)
    ring = FakeRing(ready=False, abortable=False)
    pool, (server,) = rig(engine, ring)

    outcome = _push(pool)

    assert outcome, "the push outlived the chunk deadline"
    message = str(outcome[0])
    assert "after the 1s chunk deadline, though the engine took the chunk" in message, message
    assert "NCCL_CUMEM_ENABLE=1" in message, message
    assert server.count(f"POST {_DECLARE[engine]}") >= 1


def test_a_first_chunk_sglang_loaded_partway_leaves_the_server_paused_and_is_not_replayed(rig, chunks):
    """SGLang's loader failing partway writes part of the chunk, so even the first chunk leaves neither policy."""
    pool, (server,) = rig("sglang", FakeRing())
    _refuse_chunk(server, "sglang", _PARTIAL_LOAD)

    outcome = _push(pool)

    assert outcome and outcome[0] is not None, "a partly loaded chunk let the push return"
    message = str(outcome[0])
    assert "not retried" in message and "left PAUSED" in message and "RESTART the SGLang server" in message, message
    assert server.paused and server.count("POST /continue_generation") == 0, "a partly written model was resumed"
    assert server.count("POST /begin_weight_update") == 1, "a partly written model was pushed again"


def test_a_first_chunk_vllm_refuses_leaves_its_unloaded_server_paused_and_says_so(rig, chunks):
    """vLLM's open unloads the model and a failed chunk ends its session, so the close is refused too: the server holds
    no model, and the raise must say so rather than replay into it and blame a dead trainer for the pause."""
    pool, (server,) = rig("vllm", FakeRing())
    _refuse_chunk(server, "vllm", _RECEIVE_FAILED["vllm"])

    outcome = _push(pool)

    assert outcome and outcome[0] is not None
    message = str(outcome[0])
    assert "no model, as the update's open unloaded it" in message and "RESTART the vLLM server" in message, message
    assert "A trainer died" not in message, message
    assert "not retried" in message and "reconnect retry failed" not in message, message
    assert server.paused and server.count("POST /resume") == 0
    assert server.count("POST /start_weight_update") == 1, "a server with no model was pushed again"


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("status", [400, 500])
def test_a_close_refused_after_the_chunks_landed_raises_with_the_reply_and_leaves_the_server_paused(
    rig, engine, status
):
    pool, (server,) = rig(engine, FakeRing())
    server.refusals[_CLOSE[engine]] = (status, _NO_SESSION[engine])

    outcome = _push(pool)

    assert outcome and outcome[0] is not None, "a refused close let the push return"
    message = str(outcome[0])
    assert _NO_SESSION[engine] in message and str(status) in message, message
    assert "never finished loading" in message and f"RESTART the {_BACKEND[engine]} server" in message, message
    assert "after 1 chunk(s)" in message, message
    assert server.paused and server.count(f"POST {_RESUME[engine]}") == 0, (
        "a server holding an unfinished load resumed"
    )
    server.refusals.clear()
    later = _push(pool)
    assert later and "never finished loading" in str(later[0]) and "RESTART" in str(later[0]), later


@pytest.mark.parametrize("engine", _ENGINES)
def test_a_resume_that_never_lands_after_a_good_push_is_not_reported_as_an_unfinished_load(rig, engine, monkeypatch):
    monkeypatch.setattr(client_base, "_RESUME_RETRY_BACKOFF_S", (0.0, 0.0, 0.0))
    pool, (server,) = rig(engine, FakeRing())
    server.refusals[_RESUME[engine]] = (500, "resume refused")

    outcome = _push(pool)

    assert outcome and outcome[0] is not None
    message = str(outcome[0])
    assert "stayed paused after a good weight push" in message, message
    assert "not retried: this sync had already reached the engine" in message, message
    assert "finished loading" not in message, "a fully loaded push was reported as an unfinished load"


@pytest.mark.parametrize("engine", _ENGINES)
def test_a_close_refused_by_one_server_of_a_group_names_every_paused_server_to_restart(rig, engine, caplog):
    pool, servers = rig(engine, FakeRing(), worlds=(1, 1), topology="single_group")
    servers[1].refusals[_CLOSE[engine]] = (400, _NO_SESSION[engine])

    with caplog.at_level(logging.ERROR, logger=client_base.__name__):
        outcome = _push(pool)

    assert outcome and outcome[0] is not None
    message = str(outcome[0])
    backend = _BACKEND[engine]
    assert _NO_SESSION[engine] in message and f"RESTART the {backend} servers: " in message, message
    assert all(server.url in message.partition("RESTART")[2] for server in servers), message
    assert all(server.paused for server in servers)
    held = {
        server.url: [
            r.getMessage() for r in caplog.records if r.getMessage().startswith(f"{backend} server {server.url}")
        ]
        for server in servers
    }
    assert any("never finished loading" in line for line in held[servers[1].url]), held
    assert any("loaded, in a group another server's failed close" in line for line in held[servers[0].url]), held
    assert all("after 1 chunk(s)" in line for lines in held.values() for line in lines), held


def test_a_join_reads_a_fresh_servers_400s_to_its_clean_up_as_nothing_to_clear(rig, caplog):
    """The clean-up ahead of a join destroys a group and closes a session an earlier trainer may have left, and a
    server holding neither answers both with a 400."""
    with caplog.at_level(logging.INFO, logger=sglang_client.__name__):
        _, (server,) = rig("sglang", FakeRing())

    assert server.count("POST /destroy_weights_update_group") == 1 and server.count("POST /end_weight_update") == 1
    assert server.groups, "the join never reached the engine"
    assert any("holds no weight-update group or update session" in r.getMessage() for r in caplog.records)


def test_a_join_names_the_group_and_session_it_cleared(caplog):
    (server,) = fake_servers("sglang", [1])
    stale = sglang_client.SGLangWeightSyncClient(base_url=server.url, connection_timeout=5.0)
    server.groups.add(stale.group_name)
    server.session_open = True
    pool = WeightSyncPool(
        server_configs=[{"url": server.url}],
        connection_timeout=5.0,
        client_cls=ring_client_class("sglang", FakeRing()),
        base_group_port=0,
        topology="per_server",
    )
    try:
        with caplog.at_level(logging.INFO, logger=sglang_client.__name__):
            pool.init_communicator("cpu")
    finally:
        pool.close_communicator()
        server.close()

    assert any(
        f"Cleared group {stale.group_name!r} and an open update session" in r.getMessage() for r in caplog.records
    ), [r.getMessage() for r in caplog.records]


@pytest.mark.parametrize(
    ("route", "status", "reply"),
    [
        ("/destroy_weights_update_group", 400, "Failed to destroy custom process group: NCCL error: unhandled system"),
        ("/end_weight_update", 500, "scheduler raised"),
    ],
    ids=["group-destroy", "session-close"],
)
def test_a_join_whose_clean_up_the_server_fails_is_refused_with_its_reply(route, status, reply):
    (server,) = fake_servers("sglang", [1])
    server.refusals[route] = (status, reply)
    pool = WeightSyncPool(
        server_configs=[{"url": server.url}],
        connection_timeout=5.0,
        client_cls=ring_client_class("sglang", FakeRing()),
        base_group_port=0,
        topology="per_server",
    )
    try:
        with pytest.raises(RuntimeError, match="restart the server") as failure:
            pool.init_communicator("cpu")
    finally:
        server.close()

    assert reply in str(failure.value) and f"HTTP {status}" in str(failure.value), failure.value
    assert server.count("POST /init_weights_update_group") == 0, "the server was asked to join after a failed clean-up"


@pytest.mark.parametrize("engine", _ENGINES)
def test_a_teardown_the_server_refuses_is_logged_with_its_reply_and_one_with_nothing_to_release_is_not(engine, caplog):
    (server,) = fake_servers(engine, [1])
    client = ring_client_class(engine, FakeRing())(base_url=server.url, connection_timeout=5.0)
    try:
        with caplog.at_level(logging.WARNING):
            client.destroy_remote_group()
        nothing_held = [r for r in caplog.records if r.levelno >= logging.WARNING and server.url in r.getMessage()]
        server.refusals[_TEARDOWN[engine]] = (500, "Cannot release a trainer connection during a weight update")
        with caplog.at_level(logging.WARNING):
            client.destroy_remote_group()
    finally:
        server.close()

    assert nothing_held == [], "releasing a group the server never held is reported as a failure"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("Cannot release a trainer connection" in w and "HTTP 500" in w for w in warnings), warnings


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
