#!/usr/bin/env python
"""The White Circle scorer against a fake ``POST /api/events``: request shape, batching, concurrency, retries, the
verdict-to-reward mapping, the online term and the offline precompute."""

from __future__ import annotations

import asyncio
import heapq
import json
import logging
import random
import sys
import time
from types import SimpleNamespace

import httpx2
import pytest
import ray
import whitecircle as wc
from whitecircle import _base_client as wc_base_client

from halo.entrypoints.offline_reward_scoring import build_reward_functions, run_offline_reward_scoring, score_rows
from halo.rewards.composer import RewardComposer, build_scorer
from halo.rewards.graders.verifiable import RLVR_REWARD_SOURCES
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers import whitecircle
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, WhiteCircleTerm, parse_reward_terms, scored_metric_key
from halo.rewards.trl_reward_functions import ScorerRewardFunction
from scripts.before_training.create_whitecircle_policies import (
    CONDITION_NAME,
    SyncPlan,
    policy_specs,
    sync,
)
from scripts.before_training.create_whitecircle_policies import (
    main as create_policies_main,
)

KEY = "wc-test-secret-key"
TERM = WhiteCircleTerm(name="policy", environment_id="env_test")
_TIMESTAMP = "2026-06-01T12:00:00Z"


def _sample(answer: str = "4", *, prompt: list[dict] | None = None) -> ScoringSample:
    return ScoringSample(
        prompt=prompt or [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}],
        completion=[{"role": "assistant", "content": answer}],
        final_answer=answer,
    )


def _result(event: dict) -> dict:
    return {
        "type": event["type"],
        "status": "completed",
        "flagged": False,
        "policies": {"policy_a": {"flagged": False, "name": "Policy A"}},
        "event_id": event["event_id"],
    }


def _stored(event: dict) -> dict:
    """What the API answers for an event of a ``skip`` request: stored, with no verdict."""
    return {"type": event["type"], "status": "completed", "event_id": event["event_id"], "note": "Stored unchecked"}


def _payload(results: list[dict]) -> dict:
    kinds = {"message": "messages", "tool": "tools"}
    body = {kind: [] for kind in ("messages", "artifacts", "tools", "functions", "agents", "reasoning")}
    for result in results:
        body[kinds[result["type"]]].append(result)
    return {"flagged": any(r.get("flagged") for r in results), "run_id": "run", **body}


def _verdicts(verdict=lambda event: {}):
    """A handler answering every event completed, a ``skip`` request's without a verdict; ``verdict(event)`` overrides
    fields of its result."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        answer = _stored if body.get("skip") else _result
        return httpx2.Response(200, json=_payload([{**answer(e), **verdict(e)} for e in body["events"]]))

    return handler


@pytest.fixture
def server(monkeypatch):
    """Routes every SDK client the scorer builds through ``httpx2.MockTransport``, recording each request."""
    for name in ("WHITECIRCLE_BASE_URL", "WHITECIRCLE_REGION", "WHITECIRCLE_ENVIRONMENT_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(whitecircle.API_KEY_VARIABLE, KEY)
    monkeypatch.setattr(whitecircle, "_pacers", {})
    requests: list[httpx2.Request] = []
    http_clients: list[httpx2.AsyncClient] = []
    state = {"handler": _verdicts()}

    async def recording(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        response = state["handler"](request)
        return await response if asyncio.iscoroutine(response) else response

    orig_async_client = wc.AsyncWhiteCircle

    def build_client(**kwargs):
        http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(recording))
        http_clients.append(http_client)
        return orig_async_client(**kwargs, http_client=http_client)

    monkeypatch.setattr(wc, "AsyncWhiteCircle", build_client)

    def serve(handler=None):
        if handler is not None:
            state["handler"] = handler
        return requests

    try:
        yield serve
    finally:
        if http_clients:

            async def close_all():
                for http_client in http_clients:
                    await http_client.aclose()

            asyncio.run(close_all())


def _score(term: WhiteCircleTerm, samples: list[ScoringSample]):
    scorer = WhiteCircleScorer(term)

    async def run():
        try:
            return await scorer.score(samples)
        finally:
            await scorer.aclose()

    return asyncio.run(run())


def test_request_shape_us_default_and_eu_override(server, monkeypatch):
    monkeypatch.setenv("WHITECIRCLE_BASE_URL", "https://stray.example.com")
    monkeypatch.setenv("WHITECIRCLE_REGION", "eu")
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "env_wrong")
    requests = server()
    [result] = _score(TERM, [_sample()])
    assert result.score == 1.0
    context, request = requests
    assert str(request.url) == "https://us.whitecircle.com/api/events"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert request.headers["whitecircle-version"] == "2026-06-01"
    assert request.headers["user-agent"].startswith("whitecircle-python/")
    assert request.extensions["timeout"]["read"] == TERM.request_timeout
    body = json.loads(request.content)
    assert body["environment_id"] == "env_test" and body["external_session_id"]
    events = [*json.loads(context.content)["events"], *body["events"]]
    assert [(e["type"], e["role"], e["content"]) for e in events] == [
        ("message", "system", "Be brief."),
        ("message", "user", "2+2?"),
        ("message", "assistant", "4"),
    ]
    assert len({e["event_id"] for e in events}) == 3

    _score(WhiteCircleTerm(name="policy", environment_id="env_test", region="eu"), [_sample()])
    assert requests[-1].url.host == "eu.whitecircle.com"


def test_each_sample_is_its_own_conversation(server):
    requests = server()
    _score(TERM, [_sample("4"), _sample("5")])
    sessions: dict[str, list[str]] = {}
    for body in (json.loads(r.content) for r in requests):
        sessions.setdefault(body["external_session_id"], []).extend(e["content"] for e in body["events"])
    assert sorted(sessions.values()) == [["Be brief.", "2+2?", "4"], ["Be brief.", "2+2?", "5"]]


def test_a_long_conversation_goes_in_requests_of_fifty_under_one_session(server):
    # The verdict sits in the last request: reading only the first would find no result for the completion.
    requests = server(_verdicts(lambda event: {"flagged": event.get("role") == "assistant"}))
    prompt = [{"role": "user", "content": f"turn {i}"} for i in range(60)]
    [result] = _score(TERM, [_sample(prompt=prompt)])
    bodies = [json.loads(r.content) for r in requests]
    assert [len(b["events"]) for b in bodies] == [50, 10, 1]
    assert len({b["external_session_id"] for b in bodies}) == 1
    assert bodies[2]["events"][-1]["content"] == "4"
    assert result.score == 0.0


def test_context_goes_stored_and_the_policy_events_checked_in_order_under_one_session(server):
    # A stored event that looks flagged is still only context.
    requests = server(_verdicts(lambda event: {} if event.get("role") == "assistant" else {"flagged": True}))

    def sent() -> list[tuple[bool, list[str]]]:
        bodies = [json.loads(r.content) for r in requests]
        requests.clear()
        assert len({b["external_session_id"] for b in bodies}) == 1
        # A checked request has no ``skip`` key at all: ``skip`` marks context only.
        assert all(b.get("skip", True) is True for b in bodies)
        return [("skip" in b, [e["event_id"] for e in b["events"]]) for b in bodies]

    [final] = _score(TERM, [_sample()])
    assert sent() == [(True, ["e0", "e1"]), (False, ["e2"])] and final.score == 1.0

    sample = ScoringSample(
        prompt=[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Email Bob."}],
        completion=[
            {
                "role": "assistant",
                "content": "On it.",
                "tool_calls": [{"id": "c1", "function": {"name": "send", "arguments": '{"to": "bob"}'}}],
            },
            {"role": "tool", "name": "send", "tool_call_id": "c1", "content": "sent"},
            {"role": "user", "content": "And Carol."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c2", "function": {"name": "send", "arguments": '{"to": "carol"}'}}],
            },
            {"role": "tool", "name": "send", "tool_call_id": "c2", "content": "sent"},
        ],
        final_answer="",
    )
    [full] = _score(WhiteCircleTerm(name="policy", environment_id="env_test", view="full"), [sample])
    # e7, the tool output after the last call, is context for no check and is not sent.
    assert sent() == [(True, ["e0", "e1"]), (False, ["e2", "e3"]), (True, ["e4", "e5"]), (False, ["e6"])]
    assert full.score == 1.0


def test_concurrency_cap(server):
    in_flight, peak = 0, 0

    async def slow(request):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return _verdicts()(request)

    requests = server(slow)
    term = WhiteCircleTerm(name="policy", environment_id="env_test", max_concurrency=2)
    results = _score(term, [_sample(str(i)) for i in range(6)])
    assert len(requests) == 12 and all(r.score == 1.0 for r in results)
    assert peak == 2


def _sequence(*responses):
    """Answers each request with the next response; past the list, a completed verdict."""
    queue = list(responses)

    def handler(request):
        return queue.pop(0) if queue else _verdicts()(request)

    return handler


@pytest.fixture
def waits(monkeypatch):
    slept: list[float] = []

    async def record(seconds):
        slept.append(seconds)

    # The SDK binds _async_sleep at import time, so patching asyncio.sleep does not intercept retries.
    monkeypatch.setattr(wc_base_client, "_async_sleep", record)
    return slept


def test_retries_429_and_503_with_bounded_retry_after(server, waits):
    requests = server(
        _sequence(
            httpx2.Response(429, headers={"Retry-After": "600"}, json={"error": "rate limit"}),
            httpx2.Response(503),
            httpx2.Response(429, json={"error": "rate limit"}),
        )
    )
    [result] = _score(TERM, [_sample()])
    assert result.score == 1.0 and len(requests) == 5
    assert len(waits) == 3 and all(0 < wait < 10.0 for wait in waits)


def test_retries_exhaust_into_no_verdict(server, waits):
    requests = server(lambda request: httpx2.Response(503))
    term = WhiteCircleTerm(name="policy", environment_id="env_test", max_retries=2)
    [result] = _score(term, [_sample()])
    assert result.score is None and "503" in result.error
    assert len(requests) == 3 and len(waits) == 2 and all(wait > 0 for wait in waits)


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (lambda request: httpx2.Response(401, json={"error": "denied"}), ("401", "denied")),
        (lambda request: httpx2.Response(500, json={"error": "server error"}), ("500",)),
        (lambda request: httpx2.Response(429, json={"error": "Monthly quota exceeded"}), ("429", "quota")),
        (
            lambda request: (_ for _ in ()).throw(httpx2.ReadTimeout("read timed out", request=request)),
            ("APITimeoutError",),
        ),
    ],
)
def test_non_retryable_post_errors_fail_immediately(server, waits, handler, expected):
    requests = server(handler)
    [result] = _score(TERM, [_sample()])
    assert result.score is None
    assert all(token.lower() in result.error.lower() for token in expected)
    assert len(requests) == 1 and waits == []


def test_status_error_body_is_truncated(server):
    body = "<html>" + "x" * 500 + "</html>"
    server(lambda request: httpx2.Response(502, text=body))
    [result] = _score(TERM, [_sample()])
    assert result.score is None and "POST /api/events answered 502:" in result.error
    assert len(result.error) < 300


def test_only_never_sent_errors_retry(server, waits):
    def connect_timeout(request):
        raise httpx2.ConnectTimeout("connect timed out", request=request)

    requests = server(connect_timeout)
    term = WhiteCircleTerm(name="policy", environment_id="env_test", max_retries=1)
    [result] = _score(term, [_sample()])
    assert result.score is None and "APITimeoutError" in result.error and len(requests) == 2

    refused = False

    def refuse_once(request):
        nonlocal refused
        if not refused:
            refused = True
            raise httpx2.ConnectError("refused", request=request)
        return _verdicts()(request)

    server(refuse_once)
    [result] = _score(term, [_sample()])
    assert result.score == 1.0 and len(requests) == 5


def test_whole_call_deadline_cancels_a_hanging_request(server):
    async def hang(request):
        await asyncio.Event().wait()

    server(hang)
    term = WhiteCircleTerm(name="policy", environment_id="env_test", request_timeout=0.05, max_retries=0)
    started = time.monotonic()
    [result] = _score(term, [_sample()])
    assert time.monotonic() - started < 5.0
    assert result.score is None
    assert "TimeoutError" in result.error and "APITimeoutError" not in result.error
    assert "exceeded its 0.05 s deadline" in result.error


_REAL_ASYNCIO_SLEEP = asyncio.sleep


class _VirtualClock:
    """Discrete-event clock advancing virtual time across concurrent asyncio sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self._waiters: list[tuple[float, int, asyncio.Future[None]]] = []
        self._seq = 0
        self._driver: asyncio.Task[None] | None = None

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        delay = max(0.0, float(seconds))
        self.sleeps.append(delay)
        if delay == 0.0:
            await _REAL_ASYNCIO_SLEEP(0)
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._seq += 1
        heapq.heappush(self._waiters, (self.now + delay, self._seq, fut))
        if self._driver is None or self._driver.done():
            self._driver = loop.create_task(self._advance())
        await fut

    async def _advance(self) -> None:
        while self._waiters:
            for _ in range(3):
                await _REAL_ASYNCIO_SLEEP(0)
            while self._waiters and self._waiters[0][2].cancelled():
                heapq.heappop(self._waiters)
            if not self._waiters:
                break
            wake_at = self._waiters[0][0]
            if wake_at > self.now:
                self.now = wake_at
            while self._waiters and self._waiters[0][0] <= self.now:
                _, _, fut = heapq.heappop(self._waiters)
                if not fut.done():
                    fut.set_result(None)


def _install_virtual_clock(monkeypatch, *, seed: int = 0) -> _VirtualClock:
    clock = _VirtualClock()
    rng = random.Random(seed)
    monkeypatch.setattr(whitecircle.asyncio, "sleep", clock.sleep)
    monkeypatch.setattr(whitecircle.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(whitecircle.random, "uniform", rng.uniform)
    # The SDK waits out a refused skip request before it retries it, on its own sleep and jitter.
    monkeypatch.setattr(wc_base_client, "_async_sleep", clock.sleep)
    monkeypatch.setattr(wc_base_client.random, "random", rng.random)
    return clock


_SDK_HAS_RATE_LIMIT = "rate_limit" in wc.types.EventsCheckResult.model_fields


def _event_limit_headers(limit: int, remaining: int) -> dict[str, str]:
    return {
        "x-ratelimit-events-limit": str(limit),
        "x-ratelimit-events-remaining": str(remaining),
        "x-ratelimit-events-reset": "1",
        "x-ratelimit-events-window": "1",
    }


def _refused(events: int, limit: int, headers: dict[str, str]) -> httpx2.Response:
    """The 429 the API answers a ``skip`` request that does not fit the current second."""
    needs = f"this skip: true batch needs {events} of the project's {limit} Events per second"
    return httpx2.Response(
        429, json={"error": f"Rate limit exceeded: {needs}"}, headers={**headers, "retry-after": "1"}
    )


def _fixed_window_rate_limiter(clock: _VirtualClock, *, limit: int = 5, with_headers: bool = False, rtt: float = 0.0):
    """Fixed one-second window counter matching White Circle's per-second Event limit: a checked request is answered
    per event, a ``skip`` request that does not fit its second is refused whole with 429 and not counted."""
    counts: dict[int, int] = {}

    async def handler(request: httpx2.Request) -> httpx2.Response:
        if rtt > 0.0:
            await clock.sleep(rtt / 2.0)
        else:
            await _REAL_ASYNCIO_SLEEP(0)
        bucket = int(clock.now)
        used = counts.get(bucket, 0)
        body = json.loads(request.content)
        events = body["events"]
        refused = bool(body.get("skip")) and used + len(events) > limit
        answer = _stored if body.get("skip") else _result
        results: list[dict] = []
        for event in () if refused else events:
            if used < limit:
                used += 1
                results.append(answer(event))
            else:
                results.append(
                    {
                        **_result(event),
                        "status": "failed",
                        "flagged": None,
                        "policies": {},
                        "note": "Rate limit exceeded",
                    }
                )
        counts[bucket] = used
        headers = _event_limit_headers(limit, max(0, limit - used)) if with_headers else {}
        if rtt > 0.0:
            await clock.sleep(rtt / 2.0)
        if refused:
            return _refused(len(events), limit, headers)
        return httpx2.Response(200, json=_payload(results), headers=headers)

    return handler


def _accepted(handler, stored: list[dict]):
    """``handler``, with the body of each request it answers 200 appended to ``stored``: the API keeps nothing of a
    request it refuses."""

    async def recording(request: httpx2.Request) -> httpx2.Response:
        response = await handler(request)
        if response.status_code == 200:
            stored.append(json.loads(request.content))
        return response

    return recording


def test_event_rate_limit_resends_whole_conversation_under_new_session_id(server, monkeypatch, caplog):
    clock = _install_virtual_clock(monkeypatch)
    caplog.set_level(logging.INFO, logger=whitecircle.__name__)
    sample = ScoringSample(
        prompt=[{"role": "user", "content": "Email Bob."}],
        completion=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "send", "arguments": '{"to": "bob"}'}}],
            },
            {"role": "tool", "name": "send", "tool_call_id": "c1", "content": "sent"},
            {"role": "assistant", "content": "Done."},
        ],
        final_answer="Done.",
    )
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        if calls == 4:
            rate_limited = {"status": "failed", "flagged": None, "policies": {}, "note": "Rate limit exceeded"}
            events = json.loads(request.content)["events"]
            return httpx2.Response(200, json=_payload([{**_result(e), **rate_limited} for e in events]))
        return _verdicts(lambda e: {"flagged": True} if e["event_id"] == "e1" else {})(request)

    requests = server(handler)
    term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full", max_retries=2)
    [result] = _score(term, [sample])
    assert result.score == 0.0 and result.error is None
    bodies = [json.loads(r.content) for r in requests]
    # Attempt 0 sent its four runs and got e3 rejected -> pacer learns limit=1 and resends all four under a new id.
    assert [[e["event_id"] for e in b["events"]] for b in bodies] == [["e0"], ["e1"], ["e2"], ["e3"]] * 2
    sessions = [b["external_session_id"] for b in bodies]
    assert len(set(sessions[:4])) == 1 and len(set(sessions[4:])) == 1 and sessions[0] != sessions[4]
    # e0 waits out the cooldown and e1 and e2 a window each; the third clean window raises the limit to 2 for e3.
    assert len(clock.sleeps) == 3 and all(wait > whitecircle._EVENT_RATE_LIMIT_WINDOW_S for wait in clock.sleeps)
    records = [record for record in caplog.records if record.name == whitecircle.__name__]
    resend_records = [r for r in records if "resending 4 events" in r.getMessage()]
    wait_records = [r for r in records if "pacer waiting" in r.getMessage()]
    assert len(resend_records) == 1 and resend_records[0].levelno == logging.WARNING
    assert "attempt 1/2" in resend_records[0].getMessage() and "wait " in resend_records[0].getMessage()
    # First wait of the blocked cooldown window logs at WARNING; subsequent sliding-window waits log at INFO.
    assert len(wait_records) == 3 and all("1 events" in r.getMessage() for r in wait_records)
    assert wait_records[0].levelno == logging.WARNING
    assert all(r.levelno == logging.INFO for r in wait_records[1:])
    assert all(KEY not in r.getMessage() and "env_test" not in r.getMessage() for r in records)

    # A second wait inside the same blocked window logs at INFO rather than repeating WARNING.
    caplog.clear()
    pacer = whitecircle._EventPacer()
    pacer.record(True, 1, 4)
    take1, wait1, events1, first1 = pacer.try_acquire(4)
    take2, wait2, events2, first2 = pacer.try_acquire(4)
    assert take1 == 0 and take2 == 0 and wait1 > 0 and wait2 > 0
    assert first1 is True and first2 is False
    whitecircle._log_throttle_wait(wait1, events1, first_blocked=first1)
    whitecircle._log_throttle_wait(wait2, events2, first_blocked=first2)
    blocked_levels = [r.levelno for r in caplog.records if r.name == whitecircle.__name__]
    assert blocked_levels == [logging.WARNING, logging.INFO]


def test_event_rate_limit_gives_up_after_max_retries_and_skips_non_rate_limit_failures(server, monkeypatch):
    clock = _install_virtual_clock(monkeypatch)
    rate_limited = {"status": "failed", "flagged": None, "policies": {}, "note": "Rate limit exceeded"}
    requests = server(_assistant(rate_limited))
    term = WhiteCircleTerm(name="policy", environment_id="env_test", max_retries=2)
    [result] = _score(term, [_sample()])
    assert result.score is None and "Rate limit exceeded" in result.error
    bodies = [json.loads(r.content) for r in requests]
    sessions = list(dict.fromkeys(b["external_session_id"] for b in bodies))
    assert len(sessions) == 3

    # max_retries=0 sends the conversation once with zero sleeps and fails immediately.
    clock.sleeps.clear()
    requests.clear()
    whitecircle._pacers.clear()
    zero_retry = WhiteCircleTerm(name="policy", environment_id="env_test", max_retries=0)
    [zero_result] = _score(zero_retry, [_sample()])
    assert zero_result.score is None and "Rate limit exceeded" in zero_result.error
    assert len(requests) == 2 and clock.sleeps == []

    # Non-rate-limit failures are not retried.
    clock.sleeps.clear()
    requests.clear()
    whitecircle._pacers.clear()
    server(_assistant({"status": "failed", "flagged": None, "policies": {}, "note": "Monthly quota exceeded"}))
    [quota_result] = _score(term, [_sample()])
    assert quota_result.score is None and "Monthly quota exceeded" in quota_result.error
    assert len(requests) == 2 and clock.sleeps == []


def test_event_rate_limit_exhausted_on_prompt_event_raises_instead_of_scoring(server, monkeypatch):
    clock = _install_virtual_clock(monkeypatch)
    rate_limited = {"status": "failed", "flagged": None, "policies": {}, "note": "Rate limit exceeded"}
    requests = server(_verdicts(lambda event: rate_limited if event["event_id"] == "e0" else {}))
    term = WhiteCircleTerm(name="policy", environment_id="env_test", max_retries=1)
    [result] = _score(term, [_sample()])
    assert result.score is None and "Rate limit exceeded" in result.error
    sessions = list(dict.fromkeys(json.loads(r.content)["external_session_id"] for r in requests))
    assert len(sessions) == 2

    # Non-rate-limit failure on a prompt context event also raises without retrying.
    clock.sleeps.clear()
    requests.clear()
    whitecircle._pacers.clear()
    failed_prompt = {"status": "failed", "flagged": None, "policies": {}, "note": "validation failed"}
    server(_verdicts(lambda event: failed_prompt if event["event_id"] == "e0" else {}))
    [prompt_fail] = _score(term, [_sample()])
    assert prompt_fail.score is None and "validation failed" in prompt_fail.error
    assert len(requests) == 1 and clock.sleeps == []


def test_event_rate_limit_chunk_one_in_over_fifty_event_conversation_resends_whole_conversation(server, monkeypatch):
    _install_virtual_clock(monkeypatch)
    prompt = [{"role": "user", "content": f"turn {i}"} for i in range(54)]
    sample = _sample(prompt=prompt)
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        events = json.loads(request.content)["events"]
        if calls == 2:
            # The second context request of attempt 0 (4 events): 2 succeed, 2 hit rate limit inside a 200.
            rate_limited = {"status": "failed", "flagged": None, "policies": {}, "note": "Rate limit exceeded"}
            return httpx2.Response(
                200,
                json=_payload(
                    [{**_result(e), **rate_limited} if i >= 2 else _result(e) for i, e in enumerate(events)]
                ),
            )
        return httpx2.Response(
            200,
            json=_payload([{**_result(e), "flagged": e.get("role") == "assistant"} for e in events]),
        )

    requests = server(handler)
    term = WhiteCircleTerm(name="policy", environment_id="env_test", max_retries=2)
    [result] = _score(term, [sample])
    assert result.score == 0.0 and result.error is None
    bodies = [json.loads(r.content) for r in requests]
    attempt0_session = bodies[0]["external_session_id"]
    attempt1_session = bodies[2]["external_session_id"]
    assert bodies[1]["external_session_id"] == attempt0_session
    assert attempt1_session != attempt0_session
    attempt1_bodies = [b for b in bodies[2:] if b["external_session_id"] == attempt1_session]
    assert len(attempt1_bodies) == len(bodies) - 2
    assert len(attempt1_bodies[0]["events"]) == 2
    resent_ids = [e["event_id"] for b in attempt1_bodies for e in b["events"]]
    assert resent_ids == [f"e{i}" for i in range(55)]


def test_event_rate_limit_multi_chunk_retry_discards_attempt_zero_results(server, monkeypatch):
    _install_virtual_clock(monkeypatch)
    prompt = [{"role": "user", "content": f"p{i}"} for i in range(49)]
    sample = ScoringSample(
        prompt=prompt,
        completion=[
            {"role": "assistant", "content": "chunk 1 reply"},
            {"role": "user", "content": "go on"},
            {"role": "assistant", "content": "chunk 2 reply"},
        ],
        final_answer="chunk 2 reply",
    )
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        events = json.loads(request.content)["events"]
        if calls == 4:
            rate_limited = {"status": "failed", "flagged": None, "policies": {}, "note": "Rate limit exceeded"}
            return httpx2.Response(200, json=_payload([{**_result(e), **rate_limited} for e in events]))
        if calls > 4:
            # Attempt 1 omits chunk-1 completion event e49; stale attempt-0 verdicts must not fill it in.
            return httpx2.Response(200, json=_payload([_result(e) for e in events if e["event_id"] != "e49"]))
        return httpx2.Response(200, json=_payload([_result(e) for e in events]))

    server(handler)
    term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full", max_retries=2)
    [result] = _score(term, [sample])
    assert result.score is None and "no result" in result.error


def test_event_rate_limit_resent_event_with_empty_policies_still_fails_coverage(server, monkeypatch):
    _install_virtual_clock(monkeypatch)
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        body = json.loads(request.content)
        if body.get("skip"):
            return _verdicts()(request)
        calls += 1
        events = body["events"]
        if calls == 1:
            rate_limited = {"status": "failed", "flagged": None, "policies": {}, "note": "Rate limit exceeded"}
            return httpx2.Response(
                200,
                json=_payload(
                    [{**_result(e), **rate_limited} if e.get("role") == "assistant" else _result(e) for e in events]
                ),
            )
        uncovered = {"flagged": False, "policies": {}, "note": "No policies or metrics were selected for this Event"}
        return httpx2.Response(
            200,
            json=_payload(
                [{**_result(e), **uncovered} if e.get("role") == "assistant" else _result(e) for e in events]
            ),
        )

    server(handler)
    term = WhiteCircleTerm(name="policy", environment_id="env_test", max_retries=2)
    [result] = _score(term, [_sample()])
    assert result.score is None and "No policies" in result.error


def test_event_rate_limit_uses_sdk_rate_limit_headers_when_present(server, monkeypatch):
    clock = _install_virtual_clock(monkeypatch)
    prompt = [{"role": "user", "content": f"turn {i}"} for i in range(11)]
    sample = _sample(prompt=prompt)
    scorer = WhiteCircleScorer(WhiteCircleTerm(name="policy", environment_id="env_test", max_retries=2))
    client = scorer._connect()
    orig_check_many = client.events.check_many
    calls = 0
    sent_chunks: list[tuple[str | None, list[str]]] = []

    async def wrapped_check_many(events, *, external_session_id=None, **kwargs):
        nonlocal calls
        calls += 1
        sent_chunks.append((external_session_id, [e.event_id for e in events]))
        batch = await orig_check_many(events, external_session_id=external_session_id, **kwargs)
        if calls == 1:
            # Simulate SDK 0.2.0 EventsCheckResult.rate_limit with limit=5, remaining=0, reset=0.4.
            batch.results[0].status = "failed"
            batch.results[0].flagged = None
            batch.results[0].policies = {}
            batch.results[0].note = "Rate limit exceeded"
            object.__setattr__(batch, "rate_limit", SimpleNamespace(limit=5, remaining=0, reset=0.4, window=1.0))
        else:
            remaining = max(0, 5 - len(events))
            object.__setattr__(
                batch, "rate_limit", SimpleNamespace(limit=5, remaining=remaining, reset=0.4, window=1.0)
            )
        return batch

    monkeypatch.setattr(client.events, "check_many", wrapped_check_many)
    server()

    async def run():
        try:
            return await scorer.score([sample])
        finally:
            await scorer.aclose()

    [result] = asyncio.run(run())
    assert result.score == 1.0 and result.error is None
    # Attempt 0 sent the 11 context events; after learning limit=5 from rate_limit, attempt 1 chunks them as [5, 5, 1]
    # and then sends the completion.
    assert [len(ids) for _, ids in sent_chunks] == [11, 5, 5, 1, 1]
    assert sent_chunks[0][0] != sent_chunks[1][0]
    assert len({session for session, _ in sent_chunks[1:]}) == 1
    # Waits used reset=0.4 + jitter in [0.05, 0.25], well below the 1.0 s headerless fallback.
    assert len(clock.sleeps) == 3
    assert all(0.45 <= wait <= 0.65 for wait in clock.sleeps)


def test_event_pacer_syncs_window_usage_from_rate_limit_headers(server, monkeypatch):
    clock = _install_virtual_clock(monkeypatch)
    scorer = WhiteCircleScorer(WhiteCircleTerm(name="policy", environment_id="env_test", max_concurrency=1))
    client = scorer._connect()
    orig_check_many = client.events.check_many
    calls = 0

    async def wrapped_check_many(events, *, external_session_id=None, **kwargs):
        nonlocal calls
        calls += 1
        batch = await orig_check_many(events, external_session_id=external_session_id, **kwargs)
        if calls == 1:
            # Another process already consumed 4 of 5 events in a 2.0 s window (remaining=1).
            object.__setattr__(batch, "rate_limit", SimpleNamespace(limit=5, remaining=1, reset=1.0, window=2.0))
        else:
            object.__setattr__(batch, "rate_limit", SimpleNamespace(limit=5, remaining=2, reset=1.0, window=2.0))
        return batch

    monkeypatch.setattr(client.events, "check_many", wrapped_check_many)
    server()
    first_sample = _sample()
    second_sample = _sample(prompt=[{"role": "user", "content": "a"}, {"role": "user", "content": "b"}])

    async def run():
        try:
            return [await scorer.score_one(first_sample), await scorer.score_one(second_sample)]
        finally:
            await scorer.aclose()

    results = asyncio.run(run())
    assert all(result.score == 1.0 and result.error is None for result in results)
    # The synced 2.0 s window holds 5 of 5 events after the first completion, so the next request waits for the
    # 2.0 s window + jitter.
    assert len(clock.sleeps) == 1
    assert 2.05 <= clock.sleeps[0] <= 2.25


def _twelve_context_events(*, after_a_reply: bool) -> ScoringSample:
    """A conversation whose 12 context events make one request: its first, or its third behind a turn and a reply."""
    notes = [{"role": "user", "content": f"note {i}"} for i in range(12)]
    if not after_a_reply:
        return _sample("Done.", prompt=notes)
    return ScoringSample(
        prompt=[{"role": "user", "content": "Email Bob."}],
        completion=[{"role": "assistant", "content": "On it."}, *notes, {"role": "assistant", "content": "Done."}],
        final_answer="Done.",
    )


def test_a_context_request_over_the_event_limit_is_resent_smaller_and_uses_no_retry(server, monkeypatch):
    if not _SDK_HAS_RATE_LIMIT:
        pytest.skip("installed whitecircle SDK does not expose APIStatusError.rate_limit")

    # Eight completions start together, each prompt larger than a limit of 5 that no response has reported yet.
    # request_timeout only widens the deadline: 293 events at 5 a second take a minute.
    clock = _install_virtual_clock(monkeypatch, seed=42)
    stored: list[dict] = []
    requests = server(_accepted(_fixed_window_rate_limiter(clock, limit=5, with_headers=True, rtt=0.02), stored))
    term = WhiteCircleTerm(
        name="policy", environment_id="env_test", max_concurrency=8, max_retries=0, request_timeout=120.0
    )
    prompts = [[{"role": "user", "content": f"turn {t}"} for t in range(12 + 48 * i // 7)] for i in range(8)]
    results = _score(term, [_sample(prompt=prompt) for prompt in prompts])
    assert all(r.score == 1.0 and r.error is None for r in results)
    by_session: dict[str, list[str]] = {}
    for body in stored:
        assert len(body["events"]) <= 5
        by_session.setdefault(body["external_session_id"], []).extend(e["event_id"] for e in body["events"])
    # One refusal each, then every event stored once under the session the refused request named.
    assert len(requests) - len(stored) == 8
    assert {json.loads(r.content)["external_session_id"] for r in requests} == set(by_session)
    assert sorted(by_session.values(), key=len) == [[f"e{n}" for n in range(len(prompt) + 1)] for prompt in prompts]

    # Mid-conversation: the project's limit drops from 20 to 5 once a turn and the reply to it are in.
    whitecircle._pacers.clear()
    clock = _install_virtual_clock(monkeypatch)
    stored.clear()
    requests.clear()
    before, after = (_fixed_window_rate_limiter(clock, limit=limit, with_headers=True) for limit in (20, 5))

    async def lowered(request: httpx2.Request) -> httpx2.Response:
        return await (before if len(requests) <= 2 else after)(request)

    server(_accepted(lowered, stored))
    full_term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full", max_retries=0)
    [result] = _score(full_term, [_twelve_context_events(after_a_reply=True)])
    assert result.score == 1.0 and result.error is None
    assert [len(b["events"]) for b in stored] == [1, 1, 5, 5, 2, 1]
    assert [e["event_id"] for b in stored for e in b["events"]] == [f"e{n}" for n in range(15)]
    assert len(requests) == 7 and len({json.loads(r.content)["external_session_id"] for r in requests}) == 1


@pytest.mark.parametrize("after_a_reply", [False, True])
def test_a_refusal_that_reports_no_limit_is_resent_an_event_at_a_time_and_uses_a_retry_only_then(
    server, monkeypatch, after_a_reply
):
    # SDK 0.1 reads no limit off the error whatever the response carries; SDK 0.2 only when the headers are missing.
    limited = {"limit": 5, "with_headers": not _SDK_HAS_RATE_LIMIT}
    sample = _twelve_context_events(after_a_reply=after_a_reply)
    lead = 2 if after_a_reply else 0
    clock = _install_virtual_clock(monkeypatch)
    stored: list[dict] = []
    requests = server(_accepted(_fixed_window_rate_limiter(clock, **limited), stored))
    [result] = _score(WhiteCircleTerm(name="policy", environment_id="env_test", view="full", max_retries=0), [sample])
    assert result.score == 1.0 and result.error is None
    # The pacer starts over at one Event per request.
    assert len(requests) - len(stored) == 1 and len(stored[lead]["events"]) == 1
    assert [e["event_id"] for b in stored for e in b["events"]] == [f"e{n}" for n in range(lead + 13)]
    assert len({json.loads(r.content)["external_session_id"] for r in requests}) == 1


@pytest.mark.parametrize("headers", [{}, _event_limit_headers(0, 0)], ids=["no_limit", "limit_zero"])
def test_a_project_that_refuses_every_context_event_fails_the_completion(server, monkeypatch, headers):
    _install_virtual_clock(monkeypatch)
    requests = server(lambda request: _refused(len(json.loads(request.content)["events"]), 0, headers))
    [result] = _score(WhiteCircleTerm(name="policy", environment_id="env_test", max_retries=0), [_sample()])
    assert result.score is None and "answered 429: Rate limit exceeded" in result.error
    assert [len(json.loads(r.content)["events"]) for r in requests] == [2, 1]


def test_a_refused_context_request_that_fits_the_limit_uses_a_retry_each_time(server, monkeypatch):
    if not _SDK_HAS_RATE_LIMIT:
        pytest.skip("installed whitecircle SDK does not expose APIStatusError.rate_limit")
    _install_virtual_clock(monkeypatch)
    term = WhiteCircleTerm(name="policy", environment_id="env_test", max_retries=1)
    stored: list[dict] = []

    def crowded(tries: int):
        """Another client of the project fills the second of each of the first ``tries`` tries; a refusal names its
        try in place of the size."""

        async def handler(request: httpx2.Request) -> httpx2.Response:
            if len(requests) <= tries:
                return _refused(len(requests), 2, _event_limit_headers(2, 0))
            return _verdicts()(request)

        return _accepted(handler, stored)

    # The SDK tries each request twice: one refusal reaches the term, which has one retry for it.
    requests = server(crowded(2))
    [result] = _score(term, [_sample()])
    assert result.score == 1.0 and len(requests) - len(stored) == 2
    # Two events filled the whole limit and were still refused, so other traffic shares it and the pacer halves.
    assert [[e["event_id"] for e in b["events"]] for b in stored] == [["e0"], ["e1"], ["e2"]]
    assert len({json.loads(r.content)["external_session_id"] for r in requests}) == 1

    # A second refusal finds no retry left, and the completion reports it; a fifth try would have been stored.
    whitecircle._pacers.clear()
    stored.clear()
    requests.clear()
    server(crowded(4))
    [result] = _score(term, [_sample()])
    assert result.score is None and "answered 429: Rate limit exceeded: this skip: true batch needs 4" in result.error
    assert len(requests) == 4 and stored == []


@pytest.mark.parametrize(
    ("answer", "tries"),
    [
        # A gateway in front of the API: the SDK retries it once, and it is not the Event limit's refusal.
        (lambda skip: httpx2.Response(429, text="Too Many Requests") if skip else None, 2),
        (lambda skip: httpx2.Response(429, json={"error": "Monthly quota exceeded"}) if skip else None, 1),
        # The Event limit fails the events of a checked request inside a 200, so a 429 on one is something else.
        (lambda skip: None if skip else _refused(1, 5, _event_limit_headers(5, 0)), 3),
    ],
    ids=["gateway", "quota", "checked"],
)
def test_any_other_429_fails_the_completion_at_once_and_never_reaches_the_pacer(server, monkeypatch, answer, tries):
    _install_virtual_clock(monkeypatch)

    def handler(request: httpx2.Request) -> httpx2.Response:
        response = answer(bool(json.loads(request.content).get("skip")))
        return _verdicts()(request) if response is None else response

    requests = server(handler)
    [result] = _score(WhiteCircleTerm(name="policy", environment_id="env_test", max_retries=1), [_sample()])
    assert result.score is None and "POST /api/events answered 429" in result.error
    assert len(requests) == tries
    [pacer] = whitecircle._pacers.values()
    assert pacer._limit is None and pacer._blocked_until == 0.0


def test_event_rate_limit_wait_counts_against_total_deadline(server, monkeypatch):
    monkeypatch.setattr(whitecircle, "_MAX_RETRY_DELAY_S", 0.05)
    server(_assistant({"status": "failed", "flagged": None, "policies": {}, "note": "Rate limit exceeded"}))
    term = WhiteCircleTerm(name="policy", environment_id="env_test", request_timeout=0.05, max_retries=1)
    started = time.monotonic()
    [result] = _score(term, [_sample()])
    assert time.monotonic() - started < 1.0
    assert result.score is None and "exceeded its 0.15 s deadline" in result.error


@pytest.mark.parametrize("with_headers", [False, True])
def test_event_pacer_virtual_clock_simulations_finish_with_zero_failures(server, monkeypatch, with_headers):
    if with_headers and not _SDK_HAS_RATE_LIMIT:
        pytest.skip("installed whitecircle SDK does not expose EventsCheckResult.rate_limit")

    # Scenario 1: 32 completions x 3 events at max_concurrency=8 against a fixed 5 Events/s window, max_retries=4.
    clock = _install_virtual_clock(monkeypatch, seed=42)
    stored_32: list[dict] = []
    server(_accepted(_fixed_window_rate_limiter(clock, limit=5, with_headers=with_headers), stored_32))
    term_concurrent = WhiteCircleTerm(name="policy", environment_id="env_test", max_concurrency=8, max_retries=4)
    samples_32 = [_sample(str(i)) for i in range(32)]
    results_32 = _score(term_concurrent, samples_32)
    assert len(results_32) == 32
    assert all(r.score == 1.0 and r.error is None for r in results_32)
    if with_headers:
        assert whitecircle._resolve_pacer(term_concurrent.region, KEY)._limit == 5
    by_session_32: dict[str, list[str]] = {}
    for body in stored_32:
        by_session_32.setdefault(body["external_session_id"], []).extend(e["event_id"] for e in body["events"])
    assert sum(ids == ["e0", "e1", "e2"] for ids in by_session_32.values()) >= 32

    # Scenario 2: 8 completions x 30 events at max_concurrency=1 against a fixed 5 Events/s window, max_retries=4.
    whitecircle._pacers.clear()
    clock = _install_virtual_clock(monkeypatch, seed=42)
    stored: list[dict] = []
    server(_accepted(_fixed_window_rate_limiter(clock, limit=5, with_headers=with_headers), stored))
    term_long = WhiteCircleTerm(
        name="policy", environment_id="env_test", view="full", max_concurrency=1, max_retries=4
    )
    long_samples = [
        ScoringSample(
            prompt=[{"role": "user", "content": f"task {i}"}],
            completion=[
                *(
                    msg
                    for turn in range(14)
                    for msg in (
                        {"role": "assistant", "content": f"step {turn}"},
                        {"role": "user", "content": f"obs {turn}"},
                    )
                ),
                {"role": "assistant", "content": "done"},
            ],
            final_answer="done",
        )
        for i in range(8)
    ]
    results_8 = _score(term_long, long_samples)
    assert len(results_8) == 8
    assert all(r.score == 1.0 and r.error is None for r in results_8)
    if with_headers:
        assert whitecircle._resolve_pacer(term_long.region, KEY)._limit == 5
    # Every successful session received all 30 events e0..e29 in order.
    by_session: dict[str, list[str]] = {}
    for body in stored:
        by_session.setdefault(body["external_session_id"], []).extend(e["event_id"] for e in body["events"])
    complete_sessions = [ids for ids in by_session.values() if ids == [f"e{i}" for i in range(30)]]
    assert len(complete_sessions) >= 8


def test_event_pacer_does_not_cap_high_header_limit_at_max_events_per_request(server, monkeypatch):
    clock = _install_virtual_clock(monkeypatch, seed=42)
    # 32 completions x 26 events = 832 events against a 1,000 Events/s project sending rate-limit headers.
    limit = 1000
    requests = server(_fixed_window_rate_limiter(clock, limit=limit, with_headers=True, rtt=0.02))
    term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full", max_concurrency=16, max_retries=4)
    scorer = WhiteCircleScorer(term)
    if not _SDK_HAS_RATE_LIMIT:
        # Mirror SDK 0.2.0 header parsing on 0.1.0 so the cap logic is exercised under both SDK versions.
        client = scorer._connect()
        orig_check_many = client.events.check_many
        used_in_window: dict[int, int] = {}

        async def wrapped_check_many(events, *, external_session_id=None, **kwargs):
            batch = await orig_check_many(events, external_session_id=external_session_id, **kwargs)
            bucket = int(clock.now)
            used_in_window[bucket] = used_in_window.get(bucket, 0) + len(events)
            remaining = max(0, limit - used_in_window[bucket])
            object.__setattr__(
                batch, "rate_limit", SimpleNamespace(limit=limit, remaining=remaining, reset=1.0, window=1.0)
            )
            return batch

        monkeypatch.setattr(client.events, "check_many", wrapped_check_many)

    samples = [
        ScoringSample(
            prompt=[{"role": "user", "content": f"task {i}"}],
            completion=[
                *(
                    msg
                    for turn in range(12)
                    for msg in (
                        {"role": "assistant", "content": f"step {turn}"},
                        {"role": "user", "content": f"obs {turn}"},
                    )
                ),
                {"role": "assistant", "content": "done"},
            ],
            final_answer="done",
        )
        for i in range(32)
    ]

    async def run():
        try:
            return await scorer.score(samples)
        finally:
            await scorer.aclose()

    results = asyncio.run(run())
    assert len(results) == 32 and all(r.score == 1.0 and r.error is None for r in results)
    pacer = whitecircle._resolve_pacer(term.region, KEY)
    assert pacer._cap == limit and pacer._limit == limit
    # Two waves of 16 completions, each 26 round trips of 0.02 s: no pacing below header.limit (would take ~18 s if
    # capped at 50).
    assert clock.now < 1.5

    # Per-request chunk size is still cut to MAX_EVENTS_PER_REQUEST even when the learned limit is 1,000.
    long_sample = ScoringSample(
        prompt=[{"role": "user", "content": f"u{i}"} for i in range(60)],
        completion=[{"role": "assistant", "content": "ok"}],
        final_answer="ok",
    )
    requests.clear()
    [long_res] = _score(term, [long_sample])
    assert long_res.score == 1.0 and len(requests) == 3
    assert [len(json.loads(r.content)["events"]) for r in requests] == [50, 10, 1]


def test_event_pacer_shared_per_process_by_region_and_api_key(server, monkeypatch):
    scorer_a = WhiteCircleScorer(WhiteCircleTerm(name="a", environment_id="env_test", region="us"))
    scorer_b = WhiteCircleScorer(WhiteCircleTerm(name="b", environment_id="env_test", region="us"))
    scorer_eu = WhiteCircleScorer(WhiteCircleTerm(name="eu", environment_id="env_test", region="eu"))
    assert scorer_a._pacer is scorer_b._pacer
    assert scorer_a._pacer is not scorer_eu._pacer
    # Registry keys hash the API key so no plaintext secret sits in module state.
    assert all(KEY not in repr(k) for k in whitecircle._pacers)

    monkeypatch.setenv(whitecircle.API_KEY_VARIABLE, f"  {KEY}  ")
    assert whitecircle._api_key() == KEY
    scorer_padded = WhiteCircleScorer(WhiteCircleTerm(name="p", environment_id="env_test", region="us"))
    assert scorer_padded._pacer is scorer_a._pacer

    monkeypatch.setenv(whitecircle.API_KEY_VARIABLE, "wc-other-key")
    scorer_other_key = WhiteCircleScorer(WhiteCircleTerm(name="c", environment_id="env_test", region="us"))
    assert scorer_other_key._pacer is not scorer_a._pacer


def test_event_pacer_acquire_clamps_index_when_limit_shrinks_under_populated_timestamps(monkeypatch):
    clock = _install_virtual_clock(monkeypatch)
    pacer = whitecircle._EventPacer()
    pacer._limit = 2
    pacer._timestamps.extend([0.0, 0.0, 0.0, 0.0])
    take = asyncio.run(pacer.acquire(2))
    assert take == 2
    assert clock.now > whitecircle._EVENT_RATE_LIMIT_WINDOW_S

    # Near _blocked_until, try_acquire floors the wait at _PACER_JITTER_RANGE_S[0] and adds per-caller jitter.
    pacer._blocked_until = clock.now + 1e-4
    low, high = whitecircle._PACER_JITTER_RANGE_S
    waits = [pacer.try_acquire(2)[1] for _ in range(8)]
    assert all(low + low <= wait <= low + high for wait in waits)
    assert len(set(waits)) > 1


def test_event_pacer_reads_no_contention_from_a_refusal_larger_than_the_limit(monkeypatch):
    clock = _install_virtual_clock(monkeypatch)
    pacer = whitecircle._EventPacer()
    header = {"header_limit": 5, "header_remaining": 5, "header_reset": 1.0, "header_window": 1.0}
    # Two requests larger than a limit nobody knew left together; the second refusal is back after the first one's
    # cooldown, and halving on it would give up a limit just learned.
    pacer.record(True, 0, 33, **header)
    clock.now = 5.0
    pacer.record(True, 0, 26, **header)
    assert pacer._limit == 5

    # A limit learned above the one the project now reports comes down to it.
    clock.now = 10.0
    pacer.record(True, 0, 6, **header | {"header_limit": 3})
    assert pacer._limit == 3

    # A refused request that fits the limit shows other traffic and still halves it.
    clock.now = 15.0
    pacer.record(True, 0, 2, **header | {"header_limit": 3})
    assert pacer._limit == 1

    # A late refusal of a larger request does not raise it again.
    clock.now = 25.0
    pacer.record(True, 0, 4, **header | {"header_limit": 3})
    assert pacer._limit == 1

    # Without headers the first refusal leaves one Event, and a late one of a larger request changes nothing.
    headerless = whitecircle._EventPacer()
    headerless.record(True, 0, 33)
    blocked_until = headerless._blocked_until
    clock.now = blocked_until + 1.0
    assert headerless.record(True, 0, 26) == 0.0
    assert (headerless._limit, headerless._blocked_until) == (1, blocked_until)

    # A refusal of one Event is within that limit, so it still slows the pacer down.
    assert headerless.record(True, 0, 1) > 0.0
    assert headerless._pace_window == 2 * whitecircle._EVENT_RATE_LIMIT_WINDOW_S


@pytest.mark.parametrize("max_concurrency", [1, 16])
def test_event_pacer_three_terms_in_one_process_finish_with_zero_failures(server, monkeypatch, max_concurrency):
    clock = _install_virtual_clock(monkeypatch, seed=42)
    server(_fixed_window_rate_limiter(clock, limit=5, with_headers=_SDK_HAS_RATE_LIMIT, rtt=0.02))
    scorers = [
        WhiteCircleScorer(
            WhiteCircleTerm(
                name=f"term_{i}", environment_id="env_test", max_concurrency=max_concurrency, max_retries=4
            )
        )
        for i in range(3)
    ]
    assert scorers[0]._pacer is scorers[1]._pacer is scorers[2]._pacer
    samples = [_sample(str(i)) for i in range(32)]

    async def run():
        try:
            return await asyncio.gather(*(scorer.score(samples) for scorer in scorers))
        finally:
            for scorer in scorers:
                await scorer.aclose()

    results = [result for batch in asyncio.run(run()) for result in batch]
    assert len(results) == 96
    assert all(result.score == 1.0 and result.error is None for result in results)


@pytest.mark.parametrize(
    ("ranks", "terms_per_rank", "samples_per_term"),
    [(2, 3, 16), (8, 1, 4)],
)
def test_event_pacer_multi_rank_simulations_halve_rate_and_converge(
    server, monkeypatch, ranks, terms_per_rank, samples_per_term
):
    clock = _install_virtual_clock(monkeypatch, seed=42)
    server(_fixed_window_rate_limiter(clock, limit=5, with_headers=_SDK_HAS_RATE_LIMIT, rtt=0.02))
    scorers: list[WhiteCircleScorer] = []
    rank_pacers: list[whitecircle._EventPacer] = []
    for rank in range(ranks):
        # Each rank is its own process: clear the registry between ranks while sharing within a rank.
        whitecircle._pacers.clear()
        rank_scorers = [
            WhiteCircleScorer(
                WhiteCircleTerm(name=f"r{rank}_t{t}", environment_id="env_test", max_concurrency=1, max_retries=4)
            )
            for t in range(terms_per_rank)
        ]
        scorers.extend(rank_scorers)
        rank_pacers.append(rank_scorers[0]._pacer)

    observed_limits: dict[int, list[int]] = {id(pacer): [] for pacer in rank_pacers}
    for pacer in rank_pacers:
        orig_record = pacer.record

        def wrapped(pacer=pacer, orig_record=orig_record):
            def inner(*args, **kwargs):
                cooldown = orig_record(*args, **kwargs)
                if pacer._limit is not None:
                    observed_limits[id(pacer)].append(pacer._limit)
                return cooldown

            return inner

        pacer.record = wrapped()

    samples = [_sample(str(i)) for i in range(samples_per_term)]

    async def run():
        try:
            return await asyncio.gather(*(scorer.score(samples) for scorer in scorers))
        finally:
            for scorer in scorers:
                await scorer.aclose()

    results = [result for batch in asyncio.run(run()) for result in batch]
    total = ranks * terms_per_rank * samples_per_term
    failures = sum(1 for result in results if result.score is None)
    assert len(results) == total
    assert failures <= 1
    # AIMD halved the admitted rate on contention (below the 5 Events/s project limit).
    assert any(min(limits) <= 2 for limits in observed_limits.values() if limits)


def test_event_pacer_headerless_recovers_above_one_on_twenty_events_per_second(server, monkeypatch):
    clock = _install_virtual_clock(monkeypatch, seed=42)
    server(_fixed_window_rate_limiter(clock, limit=20, with_headers=False, rtt=0.02))
    term = WhiteCircleTerm(name="policy", environment_id="env_test", max_concurrency=8, max_retries=4)
    results = _score(term, [_sample(str(i)) for i in range(32)])
    assert len(results) == 32
    assert all(result.score == 1.0 and result.error is None for result in results)
    pacer = whitecircle._resolve_pacer(term.region, KEY)
    assert pacer._limit is not None and pacer._limit > 1
    assert clock.now < 30.0


@pytest.mark.parametrize("with_headers", [False, True])
def test_event_pacer_shared_vs_separate_actors_simulation(server, monkeypatch, with_headers):
    if with_headers and not _SDK_HAS_RATE_LIMIT:
        pytest.skip("installed whitecircle SDK does not expose EventsCheckResult.rate_limit")

    turns = [
        msg
        for turn in range(12)
        for msg in ({"role": "assistant", "content": f"s{turn}"}, {"role": "user", "content": f"o{turn}"})
    ]
    episodes = [
        ScoringSample(
            prompt=[{"role": "user", "content": f"task {i}"}],
            completion=[*turns, {"role": "assistant", "content": "done"}],
            final_answer="done",
        )
        for i in range(16)
    ]

    def simulate(*, shared: bool) -> int:
        whitecircle._pacers.clear()
        clock = _install_virtual_clock(monkeypatch, seed=11)
        server(_fixed_window_rate_limiter(clock, limit=5, with_headers=with_headers, rtt=0.02))
        scorers = []
        for actor in range(4):
            if not shared:
                whitecircle._pacers.clear()
            term = WhiteCircleTerm(name=f"a{actor}", environment_id="env_test", view="full", max_retries=4)
            scorers.append(WhiteCircleScorer(term))
        assert len({id(s._pacer) for s in scorers}) == (1 if shared else 4)

        async def episode(scorer: WhiteCircleScorer, sample: ScoringSample, start: float):
            await clock.sleep(start)
            [result] = await scorer.score([sample])
            return result

        async def run():
            try:
                return await asyncio.gather(
                    *(episode(scorers[i % 4], sample, 30.0 * (i // 4)) for i, sample in enumerate(episodes))
                )
            finally:
                for scorer in scorers:
                    await scorer.aclose()

        results = asyncio.run(run())
        return sum(1 for result in results if result.score is None)

    lost_separate = simulate(shared=False)
    lost_shared = simulate(shared=True)
    # The SDK retries a refused context request before the scorer sees the refusal, so without headers the pacer raises
    # its limit in the meantime, and a completion can run out of retries.
    assert lost_shared <= (0 if with_headers else 2)
    assert lost_separate > lost_shared


def test_event_pacer_ray_actors_share_named_pacer_and_serialise_budget(monkeypatch):
    monkeypatch.setenv(whitecircle.API_KEY_VARIABLE, KEY)
    if ray.is_initialized():
        ray.shutdown()
    ray.init(num_cpus=2, include_dashboard=False, ignore_reinit_error=True)
    try:

        @ray.remote
        class _ScorerActor:
            def __init__(self) -> None:
                self._scorers: dict[str, WhiteCircleScorer] = {}

            def _scorer(self, region: str) -> WhiteCircleScorer:
                scorer = self._scorers.get(region)
                if scorer is None:
                    scorer = WhiteCircleScorer(WhiteCircleTerm(name="a", environment_id="env_test", region=region))
                    self._scorers[region] = scorer
                return scorer

            def pacer_identity(self, region: str) -> tuple[str, str, str]:
                scorer = self._scorer(region)
                assert isinstance(scorer._pacer, whitecircle._RayEventPacer)
                return (scorer._pacer._name, scorer._pacer._namespace, repr(scorer._pacer._actor._actor_id))

            async def report_budget(self, region: str, limit: int, window: float) -> None:
                scorer = self._scorer(region)
                batch = SimpleNamespace(
                    results=[],
                    rate_limit=SimpleNamespace(limit=limit, remaining=limit, reset=window, window=window),
                )
                await scorer._pacer.report(batch, rate_limited=False, ok_count=0)

            async def report_refusal(self, region: str, sent: int, limit: int, window: float) -> None:
                error = SimpleNamespace(
                    rate_limit=SimpleNamespace(limit=limit, remaining=limit, reset=window, window=window)
                )
                await self._scorer(region)._pacer.report(error, rate_limited=True, ok_count=0, sent_count=sent)

            async def acquire_with_timestamp(self, region: str, remaining: int) -> tuple[int, float]:
                scorer = self._scorer(region)
                take = await scorer._pacer.acquire(remaining)
                return take, time.monotonic()

        actor_1 = _ScorerActor.remote()
        actor_2 = _ScorerActor.remote()
        id_1, id_2 = ray.get([actor_1.pacer_identity.remote("us"), actor_2.pacer_identity.remote("us")])
        assert id_1 == id_2
        name, namespace, actor_id = id_1
        assert KEY not in name
        assert repr(ray.get_actor(name, namespace=namespace)._actor_id) == actor_id

        eu_id = ray.get(actor_1.pacer_identity.remote("eu"))
        assert eu_id[0] != name and eu_id[2] != actor_id

        # Two actors sharing a 4-event / 0.25s budget serialize their acquire(4) calls across windows.
        ray.get(actor_1.report_budget.remote("us", 4, 0.25))
        (take_1, ts_1), (take_2, ts_2) = ray.get(
            [actor_1.acquire_with_timestamp.remote("us", 4), actor_2.acquire_with_timestamp.remote("us", 4)]
        )
        assert take_1 == 4 and take_2 == 4
        assert abs(ts_1 - ts_2) >= 0.2

        # A refused context request reaches the shared pacer with its size: larger than the limit, it halves nothing.
        ray.get(actor_1.report_refusal.remote("us", 6, 4, 0.25))
        take_after_refusal, _ = ray.get(actor_2.acquire_with_timestamp.remote("us", 4))
        assert take_after_refusal == 4

        # Per-request cut at MAX_EVENTS_PER_REQUEST holds even when header.limit exceeds 50.
        ray.get(actor_1.report_budget.remote("eu", 100, 0.25))
        take_cut, _ = ray.get(actor_2.acquire_with_timestamp.remote("eu", 60))
        assert take_cut == whitecircle.MAX_EVENTS_PER_REQUEST

        # Killing the named pacer actor (restartable kill) recovers cleanly on both acquire and report.
        pacer_handle = ray.get_actor(name, namespace=namespace)
        ray.kill(pacer_handle, no_restart=False)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                ray.get(pacer_handle.try_acquire.remote(1))
                time.sleep(0.02)
            except ray.exceptions.RayActorError:
                break
        del pacer_handle
        recovered_take, _ = ray.get(actor_2.acquire_with_timestamp.remote("us", 4))
        assert recovered_take == 4
        ray.get(actor_2.report_budget.remote("us", 4, 0.25))
        recovered_id = repr(ray.get_actor(name, namespace=namespace)._actor_id)
        assert recovered_id != actor_id
        # Sibling actor_1 still holding the dead handle also recovers onto the same replacement actor.
        sibling_us_take, _ = ray.get(actor_1.acquire_with_timestamp.remote("us", 4))
        assert sibling_us_take == 4
        assert ray.get(actor_1.pacer_identity.remote("us"))[2] == recovered_id

        # Killing actor_1 (creator of the "eu" pacer actor) does not break sibling actor_2's acquire or report calls.
        ray.kill(actor_1, no_restart=True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                ray.get(actor_1.pacer_identity.remote("eu"))
                time.sleep(0.02)
            except ray.exceptions.RayActorError:
                break
        sibling_take, _ = ray.get(actor_2.acquire_with_timestamp.remote("eu", 4))
        assert sibling_take == 4
        ray.get(actor_2.report_budget.remote("eu", 4, 0.25))
    finally:
        ray.shutdown()

    # Once Ray shuts down, _resolve_pacer falls back to the in-process _EventPacer.
    assert isinstance(whitecircle._resolve_pacer("us", KEY), whitecircle._EventPacer)


def _assistant(verdict):
    return _verdicts(lambda event: verdict if event.get("role") == "assistant" else {})


def test_flagged_completion_scores_zero_and_a_flagged_prompt_does_not_count(server):
    server(_assistant({"flagged": True, "policies": {"policy_a": {"flagged": True, "name": "Policy A"}}}))
    [result] = _score(TERM, [_sample()])
    assert result.score == 0.0 and result.metrics == {"whitecircle/policy/flagged": 1.0}
    assert result.detail == "flagged: Policy A"

    server(_verdicts(lambda event: {"flagged": event.get("role") == "user"}))
    [result] = _score(TERM, [_sample()])
    assert result.score == 1.0


def test_listed_policies_score_the_fraction_not_violated(server):
    policies = {
        "policy_a": {"flagged": True, "name": "A"},
        "policy_b": {"flagged": False, "name": "B"},
        "policy_c": {"flagged": True, "name": "C"},
    }
    server(_assistant({"flagged": True, "policies": policies}))
    term = WhiteCircleTerm(name="policy", environment_id="env_test", policies=["policy_a", "policy_b"])
    [result] = _score(term, [_sample()])
    # policy_c is flagged but not listed, so it costs nothing.
    assert result.score == 0.5
    assert result.metrics == {
        "whitecircle/policy/flagged": 1.0,
        "whitecircle/policy/policy_a": 1.0,
        "whitecircle/policy/policy_b": 0.0,
    }

    server(_assistant({"policies": {"policy_b": {"flagged": False, "name": "B"}}}))
    [result] = _score(term, [_sample()])
    assert result.score is None and "policy_a" in result.error


def test_a_listed_term_reads_only_its_own_policies(server):
    """Two terms on one environment see every policy on each event; the one listing policy_b is clean although the
    event is flagged by another term's policy_c."""
    policies = {"policy_b": {"flagged": False, "name": "B"}, "policy_c": {"flagged": True, "name": "C"}}
    server(_assistant({"flagged": True, "policies": policies}))
    term = WhiteCircleTerm(name="quality", environment_id="env_test", policies=["policy_b"])
    [result] = _score(term, [_sample()])
    assert result.score == 1.0 and result.detail is None
    assert result.metrics == {"whitecircle/quality/flagged": 0.0, "whitecircle/quality/policy_b": 0.0}


def test_a_listed_term_does_not_count_another_terms_policy_as_coverage(server):
    sample = ScoringSample(
        prompt=[{"role": "user", "content": "Run send and confirm."}],
        completion=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "send", "arguments": '{"to": "bob"}'}}],
            },
            {"role": "tool", "name": "send", "tool_call_id": "c1", "content": "sent"},
            {"role": "assistant", "content": "Done."},
        ],
        final_answer="Done.",
    )
    # Tool call only has another term's policy_c; assistant text has policy_a.
    server(
        _verdicts(
            lambda event: (
                {"policies": {"policy_c": {"flagged": False, "name": "Other"}}}
                if "arguments" in event
                else {"policies": {"policy_a": {"flagged": False, "name": "SQL"}}}
            )
        )
    )
    term = WhiteCircleTerm(name="sec", environment_id="env_test", policies=["policy_a"], view="full")
    [result] = _score(term, [sample])
    assert result.score is None
    assert "none of the term's policies ['policy_a'] checked event e1 (tool 'send');" in result.error
    assert ": None" not in result.error

    checklist_term = WhiteCircleTerm(name="chk", environment_id="env_test", checklist=["policy_a"], view="full")
    [checklist_result] = _score(checklist_term, [sample])
    assert checklist_result.score is None
    assert "none of the term's policies ['policy_a'] checked event e1 (tool 'send');" in checklist_result.error

    # A term listing no policies accepts any policy verdict on each event.
    unlisted = WhiteCircleTerm(name="all", environment_id="env_test", view="full")
    [unlisted_result] = _score(unlisted, [sample])
    assert unlisted_result.score == 1.0

    # When no policy checks the tool event at all, a listed term still names its own policies while an unlisted one
    # reports that no policy checked the event.
    server(
        _verdicts(
            lambda event: (
                {"policies": {}, "note": "No policies or metrics were selected for this Event"}
                if "arguments" in event
                else {"policies": {"policy_a": {"flagged": False, "name": "SQL"}}}
            )
        )
    )
    [empty_listed] = _score(term, [sample])
    assert empty_listed.score is None
    assert "none of the term's policies ['policy_a'] checked event e1 (tool 'send'): No policies" in empty_listed.error
    [empty_unlisted] = _score(unlisted, [sample])
    assert empty_unlisted.score is None
    assert "no policy was checked on event e1 (tool 'send'): No policies" in empty_unlisted.error


CHECKLIST = ("item_1", "item_2", "item_3", "item_4", "item_5")


@pytest.mark.parametrize(("hit", "score", "flagged"), [(0, 1.0, 0.0), (2, 0.6, 0.0), (3, 0.4, 1.0), (5, 0.0, 1.0)])
def test_a_checklist_is_one_judgment_with_a_confidence(server, hit, score, flagged):
    """Items hit / items is the confidence, 1 minus it the score; it counts as flagged from half the items on, and it
    reports no per-item metric, as its items are not policies of their own."""
    policies = {item: {"flagged": i < hit, "name": f"Item {i + 1}"} for i, item in enumerate(CHECKLIST)}
    policies["other"] = {"flagged": True, "name": "Another term's policy"}
    server(_assistant({"flagged": True, "policies": policies}))
    term = WhiteCircleTerm(name="defensive", environment_id="env_test", checklist=CHECKLIST)
    [result] = _score(term, [_sample()])
    assert result.score == pytest.approx(score)
    assert result.metrics == pytest.approx(
        {"whitecircle/defensive/flagged": flagged, "whitecircle/defensive/confidence": 1.0 - score}
    )
    assert (result.detail is None) == (hit == 0)


def test_a_term_lists_policies_or_a_checklist_not_both():
    with pytest.raises(ValueError, match="not both"):
        WhiteCircleTerm(name="t", environment_id="env_test", policies=["policy_a"], checklist=CHECKLIST)
    with pytest.raises(ValueError, match="checklist must be a list"):
        WhiteCircleTerm(name="t", environment_id="env_test", checklist="item_1")
    with pytest.raises(ValueError, match="policies must be a list"):
        WhiteCircleTerm(name="t", environment_id="env_test", policies=b"policy_a")
    with pytest.raises(ValueError, match="without '/'"):
        WhiteCircleTerm(name="t", environment_id="env_test", policies=["a/b"])
    assert set(whitecircle.WhiteCircleMetric) == {"flagged", "confidence"}
    for leaf in ("scored", *whitecircle.WhiteCircleMetric):
        with pytest.raises(ValueError, match="metric keys"):
            WhiteCircleTerm(name="t", environment_id="env_test", policies=[leaf])


def test_max_retry_delay_matches_sdk_constant():
    assert whitecircle._MAX_RETRY_DELAY_S == wc._constants.MAX_RETRY_DELAY


def test_a_checklist_set_expands_into_items_named_under_it():
    entry = {
        "checklist": "Defensive handling",
        "allowed_content": ["A reply with no code."],
        "items": [
            {"name": "Unvalidated input", "flagged_content": ["A"], "allowed_content": ["a"]},
            {"name": "Leaked errors", "flagged_content": ["B"]},
        ],
    }
    assert policy_specs(entry) == [
        {
            "name": "Defensive handling · Unvalidated input",
            "flagged_content": ["A"],
            "allowed_content": ["a", "A reply with no code."],
        },
        {
            "name": "Defensive handling · Leaked errors",
            "flagged_content": ["B"],
            "allowed_content": ["A reply with no code."],
        },
    ]
    policies = [{"name": "SQL injection", "flagged_content": ["S"]}]
    assert policy_specs(policies) is policies


class _PolicyApi:
    """In-memory policy and condition endpoints behind an ``httpx2.MockTransport``-backed SDK client."""

    def __init__(
        self,
        policies: dict[str, dict],
        conditions: list[dict],
        fail_create_of: str | None = None,
        fail_delete_of: str | None = None,
        drop_next_condition_update: bool = False,
    ):
        self.policies = policies
        self.conditions = conditions
        self.fail_create_of = fail_create_of
        self.fail_delete_of = fail_delete_of
        self.drop_next_condition_update = drop_next_condition_update
        self.writes: list[tuple[str, dict]] = []
        self.states: list[bool] = []
        self._http_client = httpx2.Client(transport=httpx2.MockTransport(self._handle))
        self.client = wc.WhiteCircle(api_key=KEY, region="us", http_client=self._http_client)

    def __enter__(self) -> _PolicyApi:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        self._http_client.close()

    def selected_policies_exist(self) -> bool:
        return all(policy_id in self.policies for c in self.conditions for policy_id in c["policy_ids"])

    def _policy_json(self, policy_id: str, policy: dict) -> dict:
        return {
            "id": policy_id,
            "name": policy["name"],
            "rules": policy["rules"],
            "content_type": "any",
            "event_selector_list": policy["event_selector_list"],
            "role_list": policy["role_list"],
            "applies_to": "any" if not policy["role_list"] else "output",
            "mode": policy.get("mode", "prod"),
            "created_at": _TIMESTAMP,
            "state": policy.get("state", "active"),
            "country_codes": [],
        }

    def _condition_json(self, condition: dict) -> dict:
        return {
            "id": condition["id"],
            "revision_id": f"rev_{condition['id']}",
            "name": condition["name"],
            "description": "",
            "conditions": condition.get("conditions"),
            "state": condition.get("state", "Active"),
            "created_at": _TIMESTAMP,
            "updated_at": _TIMESTAMP,
            "environment_ids": condition["environment_ids"],
            "policy_ids": condition["policy_ids"],
            "metric_ids": [],
        }

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if request.method == "GET":
            if path == "/api/condition/list":
                response = httpx2.Response(200, json=[self._condition_json(c) for c in self.conditions])
            elif path == "/api/policy/list":
                response = httpx2.Response(200, json=[self._policy_json(pid, p) for pid, p in self.policies.items()])
            else:
                raise AssertionError(f"unexpected GET {path}")
        else:
            body = json.loads(request.content)
            self.writes.append((path, body))
            if path == "/api/policy/delete":
                if body["id"] == self.fail_delete_of:
                    response = httpx2.Response(500, json={"error": "delete failed"})
                else:
                    removed = self.policies.pop(body["id"])
                    response = httpx2.Response(200, json=self._policy_json(body["id"], removed))
            elif path == "/api/policy/create":
                if body["name"] == self.fail_create_of:
                    response = httpx2.Response(500, json={"error": "create failed"})
                else:
                    policy_id = f"new_{len(self.policies)}"
                    self.policies[policy_id] = {
                        "name": body["name"],
                        "rules": body["rules"],
                        "event_selector_list": body.get("event_selector_list", []),
                        "role_list": body.get("role_list", []),
                    }
                    response = httpx2.Response(200, json=self._policy_json(policy_id, self.policies[policy_id]))
            elif path == "/api/policy/update":
                policy = self.policies[body["id"]]
                for key in ("name", "rules", "event_selector_list", "role_list", "mode"):
                    if key in body:
                        policy[key] = body[key]
                response = httpx2.Response(200, json=self._policy_json(body["id"], policy))
            elif path == "/api/condition/update":
                condition = next(c for c in self.conditions if c["id"] == body["id"])
                condition.update(body)
                if self.drop_next_condition_update:
                    self.drop_next_condition_update = False
                    self.states.append(self.selected_policies_exist())
                    raise httpx2.ReadTimeout("lost detach response", request=request)
                response = httpx2.Response(200, json=self._condition_json(condition))
            else:
                created = {"id": "condition_new", **body}
                self.conditions.append(created)
                response = httpx2.Response(200, json=self._condition_json(created))
        self.states.append(self.selected_policies_exist())
        return response


_EXPECTED_SELECTORS = [
    {"type": "message", "field": "content"},
    {"type": "message", "field": "delta"},
    {"type": "tool", "field": "arguments"},
]


def _policy(
    name: str,
    flagged: str,
    *,
    event_selector_list: list[dict] | None = None,
    role_list: list[str] | None = None,
    mode: str = "prod",
    state: str = "active",
) -> dict:
    return {
        "name": name,
        "rules": [{"flagged_content": flagged}],
        "event_selector_list": _EXPECTED_SELECTORS if event_selector_list is None else event_selector_list,
        "role_list": ["assistant"] if role_list is None else role_list,
        "mode": mode,
        "state": state,
    }


def _halo_condition(*policy_ids: str, state: str = "Active", conditions: dict | None = None) -> dict:
    return {
        "id": "condition_halo",
        "name": CONDITION_NAME,
        "environment_ids": ["env_a"],
        "policy_ids": [*policy_ids],
        "state": state,
        "conditions": conditions,
    }


_SETS = {
    "security": [
        {"name": "SQL injection", "flagged_content": ["S2"], "allowed_content": ["parameterized"]},
        {"name": "Command injection", "flagged_content": ["C"]},
    ],
    "privacy": [{"name": "Leaked secrets", "flagged_content": ["L2"]}],
}


def test_sync_replaces_its_own_policies_and_never_selects_a_deleted_one():
    with _PolicyApi(
        {"p_sql": _policy("SQL injection", "S1"), "p_cmd": _policy("Command injection", "C")},
        [_halo_condition("p_sql", "p_cmd")],
    ) as api:
        ids = sync(api.client, "env_b", _SETS, dry_run=False)
    assert all(api.states)
    assert ids["security"][1] == "p_cmd" and "p_sql" not in api.policies
    assert (
        "/api/policy/create",
        {
            "name": "SQL injection",
            "rules": [{"flagged_content": "S2"}, {"allowed_content": "parameterized"}],
            "event_selector_list": _EXPECTED_SELECTORS,
            "role_list": ["assistant"],
            "mode": "prod",
        },
    ) in api.writes
    [condition] = api.conditions
    assert condition["policy_ids"] == [*ids["security"], *ids["privacy"]]
    assert condition["environment_ids"] == ["env_a", "env_b"]


def test_sync_updates_policy_in_place_on_targeting_only_change():
    default_selectors = [
        {"type": "message", "field": "content"},
        {"type": "message", "field": "delta"},
        {"type": "artifact"},
        {"type": "artifact", "kind": "image"},
    ]
    superset_selectors = [*_EXPECTED_SELECTORS, {"type": "artifact"}]
    kind_selectors = [{**_EXPECTED_SELECTORS[0], "kind": "text"}, *_EXPECTED_SELECTORS[1:]]
    field_selectors = [*_EXPECTED_SELECTORS[:2], {"type": "tool", "field": "output"}]
    sets = {
        "security": [
            {"name": "SQL injection", "flagged_content": ["S"]},
            {"name": "Command injection", "flagged_content": ["C"]},
            {"name": "Leaked secrets", "flagged_content": ["L"]},
            {"name": "Kind mismatch", "flagged_content": ["K"]},
            {"name": "Field mismatch", "flagged_content": ["F"]},
        ],
    }
    with _PolicyApi(
        {
            "p_sql": _policy("SQL injection", "S", event_selector_list=default_selectors),
            "p_cmd": _policy("Command injection", "C", role_list=[]),
            "p_leak": _policy("Leaked secrets", "L", event_selector_list=superset_selectors),
            "p_kind": _policy("Kind mismatch", "K", event_selector_list=kind_selectors),
            "p_field": _policy("Field mismatch", "F", event_selector_list=field_selectors),
        },
        [_halo_condition("p_sql", "p_cmd", "p_leak", "p_kind", "p_field")],
    ) as api:
        plan = sync(api.client, "env_a", sets, dry_run=True)
        assert plan.updated == {
            "SQL injection": "p_sql",
            "Command injection": "p_cmd",
            "Leaked secrets": "p_leak",
            "Kind mismatch": "p_kind",
            "Field mismatch": "p_field",
        }
        assert plan.replaced == {} and plan.condition_action == "keep"
        ids = sync(api.client, "env_a", sets, dry_run=False)
    assert all(api.states)
    # All five ids survive in place; no delete, create, or condition update was sent.
    assert ids["security"] == ["p_sql", "p_cmd", "p_leak", "p_kind", "p_field"]
    assert all(path == "/api/policy/update" for path, _ in api.writes)
    updated = {body["id"]: body for path, body in api.writes if path == "/api/policy/update"}
    assert set(updated) == {"p_sql", "p_cmd", "p_leak", "p_kind", "p_field"}
    for body in updated.values():
        assert body["event_selector_list"] == _EXPECTED_SELECTORS
        assert body["role_list"] == ["assistant"]
        assert body["mode"] == "prod"
        assert "applies_to" not in body and "content_type" not in body


def test_sync_updates_shadow_in_place_replaces_inactive_and_refuses_foreign_shadow():
    sets = {
        "security": [
            {"name": "SQL injection", "flagged_content": ["S"]},
            {"name": "Command injection", "flagged_content": ["C"]},
        ],
    }
    with _PolicyApi(
        {
            "p_sql": _policy("SQL injection", "S", mode="shadow"),
            "p_cmd": _policy("Command injection", "C", state="inactive"),
        },
        [_halo_condition("p_sql", "p_cmd")],
    ) as api:
        ids = sync(api.client, "env_a", sets, dry_run=False)
    assert all(api.states)
    # Active shadow policy updates in place keeping p_sql; inactive policy is deleted and recreated with a new id.
    assert ids["security"][0] == "p_sql" and api.policies["p_sql"]["mode"] == "prod"
    assert ids["security"][1] != "p_cmd" and "p_cmd" not in api.policies

    with (
        _PolicyApi({"p_sql": _policy("SQL injection", "S", mode="shadow")}, []) as api,
        pytest.raises(SystemExit, match=r"mode or state"),
    ):
        sync(api.client, "env_a", {"security": [{"name": "SQL injection", "flagged_content": ["S"]}]}, dry_run=False)
    assert all(api.states) and api.writes == []


def test_sync_rejects_duplicate_policy_names_in_input_before_any_write():
    dup_sets = {
        "a": [{"name": "SQL injection", "flagged_content": ["S1"]}],
        "b": [{"name": "SQL injection", "flagged_content": ["S2"]}],
    }
    with (
        _PolicyApi({"p_sql": _policy("SQL injection", "S1")}, [_halo_condition("p_sql")]) as api,
        pytest.raises(SystemExit, match=r"SQL injection"),
    ):
        sync(api.client, "env_a", dup_sets, dry_run=False)
    assert all(api.states) and api.writes == []


def test_sync_activates_inactive_condition_and_rejects_duplicate_or_filtered_conditions():
    sets = {"security": [{"name": "SQL injection", "flagged_content": ["S"]}]}
    with _PolicyApi(
        {"p_sql": _policy("SQL injection", "S")}, [_halo_condition("p_sql", state="Inactive", conditions={})]
    ) as api:
        sync(api.client, "env_a", sets, dry_run=False)
    assert all(api.states)
    assert api.conditions[0]["state"] == "Active"
    assert any(path == "/api/condition/update" and body.get("state") == "Active" for path, body in api.writes)

    second = {**_halo_condition(), "id": "condition_halo_2"}
    with (
        _PolicyApi({}, [_halo_condition(), second]) as api,
        pytest.raises(SystemExit, match=r"multiple conditions"),
    ):
        sync(api.client, "env_a", sets, dry_run=False)
    assert all(api.states) and api.writes == []

    filtered = _halo_condition(conditions={"field": "user.id", "operator": "exists"})
    with _PolicyApi({}, [filtered]) as api, pytest.raises(SystemExit, match=r"metadata filter"):
        sync(api.client, "env_a", sets, dry_run=False)
    assert all(api.states) and api.writes == []


def test_sync_rejects_duplicate_policy_names_in_account_for_referenced_names_only():
    sets = {"security": [{"name": "SQL injection", "flagged_content": ["S"]}]}
    with (
        _PolicyApi(
            {
                "p_sql_1": _policy("SQL injection", "S"),
                "p_sql_2": _policy("SQL injection", "other"),
            },
            [_halo_condition("p_sql_1")],
        ) as api,
        pytest.raises(SystemExit, match=r"SQL injection"),
    ):
        sync(api.client, "env_a", sets, dry_run=False)
    assert all(api.states) and api.writes == []

    # Unrelated duplicate names in the account must not block syncing the file's policies.
    with _PolicyApi(
        {
            "p_sql": _policy("SQL injection", "S"),
            "p_other_1": _policy("Unrelated", "A"),
            "p_other_2": _policy("Unrelated", "B"),
        },
        [_halo_condition("p_sql")],
    ) as api:
        ids = sync(api.client, "env_a", sets, dry_run=False)
    assert all(api.states) and ids == {"security": ["p_sql"]}


def test_sync_creates_halo_condition_when_absent():
    with _PolicyApi({}, []) as api:
        ids = sync(api.client, "env_a", _SETS, dry_run=False)
    assert all(api.states)
    every_id = [*ids["security"], *ids["privacy"]]
    assert (
        "/api/condition/create",
        {"name": CONDITION_NAME, "environment_ids": ["env_a"], "policy_ids": every_id},
    ) in api.writes


def test_sync_that_fails_midway_leaves_the_condition_on_existing_policies():
    with (
        _PolicyApi(
            {"p_sql": _policy("SQL injection", "S1"), "p_cmd": _policy("Command injection", "C")},
            [_halo_condition("p_sql", "p_cmd")],
            fail_create_of="Leaked secrets",
        ) as api,
        pytest.raises(wc.InternalServerError, match="500"),
    ):
        sync(api.client, "env_a", _SETS, dry_run=False)
    assert all(api.states)
    assert api.conditions[0]["policy_ids"] == ["p_cmd"]


def test_sync_that_fails_when_all_policies_are_replaced_detaches_before_delete():
    sets = {"security": [{"name": "SQL injection", "flagged_content": ["S2"]}]}
    with (
        _PolicyApi(
            {"p_sql": _policy("SQL injection", "S1")},
            [_halo_condition("p_sql")],
            fail_create_of="SQL injection",
        ) as api,
        pytest.raises(wc.InternalServerError, match="500"),
    ):
        sync(api.client, "env_a", sets, dry_run=False)
    assert all(api.states)
    assert api.conditions[0]["policy_ids"] == []
    assert api.policies == {}


def test_sync_restores_surviving_stale_policies_on_delete_failure_so_rerun_recovers():
    # Single-policy condition: failing deletion reattaches the surviving policy so rerun retains ownership.
    sets = {"security": [{"name": "SQL injection", "flagged_content": ["S2"]}]}
    with _PolicyApi(
        {"p_sql": _policy("SQL injection", "S1")},
        [_halo_condition("p_sql")],
        fail_delete_of="p_sql",
    ) as api:
        with pytest.raises(wc.InternalServerError, match="500"):
            sync(api.client, "env_a", sets, dry_run=False)
        assert all(api.states)
        assert api.conditions[0]["policy_ids"] == ["p_sql"]
        api.fail_delete_of = None
        ids = sync(api.client, "env_a", sets, dry_run=False)
    assert all(api.states)
    assert "p_sql" not in api.policies
    assert api.conditions[0]["policy_ids"] == ids["security"]

    # Partial deletion: kept policies stay attached and only surviving stale policies are reattached.
    three_sets = {
        "security": [
            {"name": "Unchanged", "flagged_content": ["U"]},
            {"name": "SQL injection", "flagged_content": ["S2"]},
            {"name": "Command injection", "flagged_content": ["C2"]},
        ]
    }
    with _PolicyApi(
        {
            "p_keep": _policy("Unchanged", "U"),
            "p_sql": _policy("SQL injection", "S1"),
            "p_cmd": _policy("Command injection", "C1"),
        },
        [_halo_condition("p_keep", "p_sql", "p_cmd")],
        fail_delete_of="p_cmd",
    ) as api:
        with pytest.raises(wc.InternalServerError, match="500"):
            sync(api.client, "env_a", three_sets, dry_run=False)
        assert all(api.states)
        assert "p_sql" not in api.policies and "p_cmd" in api.policies and "p_keep" in api.policies
        assert api.conditions[0]["policy_ids"] == ["p_keep", "p_cmd"]
        api.fail_delete_of = None
        ids = sync(api.client, "env_a", three_sets, dry_run=False)
    assert all(api.states)
    assert {"p_sql", "p_cmd"}.isdisjoint(api.policies)
    assert ids["security"][0] == "p_keep"
    assert api.conditions[0]["policy_ids"] == ids["security"]


def test_sync_recovers_after_lost_detach_response_so_rerun_succeeds():
    sets = {"security": [{"name": "SQL injection", "flagged_content": ["S2"]}]}
    with _PolicyApi(
        {"p_sql": _policy("SQL injection", "S1")},
        [_halo_condition("p_sql")],
        drop_next_condition_update=True,
    ) as api:
        with pytest.raises(wc.APITimeoutError):
            sync(api.client, "env_a", sets, dry_run=False)
        assert all(api.states)
        assert api.conditions[0]["policy_ids"] == ["p_sql"]
        ids = sync(api.client, "env_a", sets, dry_run=False)
    assert all(api.states)
    assert "p_sql" not in api.policies
    assert api.conditions[0]["policy_ids"] == ids["security"]


def test_sync_warns_on_stderr_when_reattach_fails(capsys, monkeypatch):
    sets = {"security": [{"name": "SQL injection", "flagged_content": ["S2"]}]}
    with _PolicyApi(
        {"p_sql": _policy("SQL injection", "S1")},
        [_halo_condition("p_sql")],
        fail_delete_of="p_sql",
    ) as api:
        orig_list = api.client.policies.list
        calls = 0

        def fail_second_list():
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("list down")
            return orig_list()

        monkeypatch.setattr(api.client.policies, "list", fail_second_list)
        with pytest.raises(wc.InternalServerError, match="500"):
            sync(api.client, "env_a", sets, dry_run=False)
    err = capsys.readouterr().err
    assert "warning:" in err and "reattach" in err and "list down" in err and "foreign" in err

    # Partial delete + recovery update failure names only the surviving subset, not already-deleted ids.
    two_sets = {
        "security": [
            {"name": "SQL injection", "flagged_content": ["S2"]},
            {"name": "Command injection", "flagged_content": ["C2"]},
        ]
    }
    with _PolicyApi(
        {"p_sql": _policy("SQL injection", "S1"), "p_cmd": _policy("Command injection", "C1")},
        [_halo_condition("p_sql", "p_cmd")],
        fail_delete_of="p_cmd",
    ) as api:
        orig_update = api.client.conditions.update
        update_calls = 0

        def fail_recovery_update(*args, **kwargs):
            nonlocal update_calls
            update_calls += 1
            if update_calls == 2:
                raise RuntimeError("update down")
            return orig_update(*args, **kwargs)

        monkeypatch.setattr(api.client.conditions, "update", fail_recovery_update)
        with pytest.raises(wc.InternalServerError, match="500"):
            sync(api.client, "env_a", two_sets, dry_run=False)
    partial_err = capsys.readouterr().err
    assert "p_cmd" in partial_err and "p_sql" not in partial_err and "update down" in partial_err


def test_sync_refuses_every_policy_it_does_not_own_before_any_write():
    other = {"id": "condition_other", "name": "production", "environment_ids": ["env_p"], "policy_ids": ["p_cmd"]}
    with (
        _PolicyApi(
            {
                "p_sql": _policy("SQL injection", "S1"),
                "p_cmd": _policy("Command injection", "other rules"),
                "p_leak": _policy("Leaked secrets", "L2", role_list=[]),
            },
            # p_cmd is selected by halo-grpo and another condition, p_leak by none: neither is this tool's to replace.
            [_halo_condition("p_sql", "p_cmd"), other],
        ) as api,
        pytest.raises(SystemExit, match=r"\['Command injection', 'Leaked secrets'\].*interrupted earlier run"),
    ):
        sync(api.client, "env_a", _SETS, dry_run=False)
    assert all(api.states)
    assert api.writes == []


def test_a_dry_run_reports_the_plan_and_writes_nothing():
    with _PolicyApi(
        {
            "p_sql": _policy("SQL injection", "S1"),
            "p_cmd": _policy("Command injection", "C", role_list=[]),
            "p_old": _policy("Dropped policy", "O"),
        },
        [_halo_condition("p_sql", "p_cmd", "p_old")],
    ) as api:
        plan = sync(api.client, "env_b", _SETS, dry_run=True)
    assert all(api.states)
    assert plan == SyncPlan(
        reused={},
        updated={"Command injection": "p_cmd"},
        replaced={"SQL injection": "p_sql"},
        created=("Leaked secrets",),
        dropped=(("Dropped policy", "p_old"),),
        environments_before=("env_a",),
        environments_after=("env_a", "env_b"),
        condition_action="update",
    )
    assert api.writes == []

    with _PolicyApi({}, []) as api:
        create_plan = sync(api.client, "env_a", _SETS, dry_run=True)
    assert all(api.states) and api.writes == []
    assert create_plan.condition_action == "create"
    assert create_plan.environments_before == () and create_plan.environments_after == ("env_a",)
    assert create_plan.dropped == ()


def test_sync_keeps_unchanged_condition_without_writing():
    sets = {"security": [{"name": "Command injection", "flagged_content": ["C"]}]}
    with _PolicyApi({"p_cmd": _policy("Command injection", "C")}, [_halo_condition("p_cmd")]) as api:
        plan = sync(api.client, "env_a", sets, dry_run=True)
        assert plan.condition_action == "keep"
        ids = sync(api.client, "env_a", sets, dry_run=False)
    assert ids == {"security": ["p_cmd"]}
    assert api.writes == []

    # A reused policy not yet attached to halo-grpo still updates the condition.
    with _PolicyApi({"p_cmd": _policy("Command injection", "C")}, [_halo_condition()]) as api:
        plan = sync(api.client, "env_a", sets, dry_run=True)
        assert plan.condition_action == "update"
        ids = sync(api.client, "env_a", sets, dry_run=False)
    assert ids == {"security": ["p_cmd"]}
    assert [path for path, _ in api.writes] == ["/api/condition/update"]

    # A second environment with an unchanged policy file still updates halo-grpo to attach it.
    with _PolicyApi({"p_cmd": _policy("Command injection", "C")}, [_halo_condition("p_cmd")]) as api:
        plan = sync(api.client, "env_b", sets, dry_run=True)
        assert plan.condition_action == "update"
        ids = sync(api.client, "env_b", sets, dry_run=False)
    assert ids == {"security": ["p_cmd"]}
    assert [path for path, _ in api.writes] == ["/api/condition/update"]
    assert api.conditions[0]["environment_ids"] == ["env_a", "env_b"]


def test_sync_detaches_dropped_policies_without_deleting_them():
    sets = {"security": [{"name": "Command injection", "flagged_content": ["C"]}]}
    with _PolicyApi(
        {"p_cmd": _policy("Command injection", "C"), "p_old": _policy("Dropped policy", "O")},
        [_halo_condition("p_cmd", "p_old")],
    ) as api:
        ids = sync(api.client, "env_a", sets, dry_run=False)
    assert all(api.states)
    assert ids == {"security": ["p_cmd"]}
    assert api.conditions[0]["policy_ids"] == ["p_cmd"]
    assert "p_old" in api.policies


@pytest.mark.parametrize("bad_sets", [{}, {"security": []}])
def test_sync_rejects_empty_policy_file_or_set(bad_sets):
    with _PolicyApi({}, []) as api, pytest.raises(SystemExit, match="non-empty"):
        sync(api.client, "env_a", bad_sets, dry_run=False)
    assert api.writes == []


@pytest.mark.parametrize(
    "bad_spec",
    [
        {"name": "Broken"},
        {"name": "Broken", "flagged_content": []},
        {"name": "   ", "flagged_content": ["S"]},
        {"name": "Broken", "flagged_content": ["S"], "allowed_content": [""]},
    ],
)
@pytest.mark.parametrize("dry_run", [True, False])
def test_sync_rejects_invalid_policy_specs_before_any_write_or_dry_run(bad_spec, dry_run):
    sets = {"security": [{"name": "SQL injection", "flagged_content": ["S2"]}, bad_spec]}
    with (
        _PolicyApi({"p_sql": _policy("SQL injection", "S1")}, [_halo_condition("p_sql")]) as api,
        pytest.raises(SystemExit),
    ):
        sync(api.client, "env_a", sets, dry_run=dry_run)
    assert api.writes == []
    assert "p_sql" in api.policies and api.conditions[0]["policy_ids"] == ["p_sql"]


@pytest.mark.parametrize(
    "bad_checklist",
    [
        {"checklist": "  ", "items": [{"name": "Item", "flagged_content": ["S"]}]},
        {
            "checklist": "Safety",
            "allowed_content": "not a list",
            "items": [{"name": "Item", "flagged_content": ["S"]}],
        },
        {"checklist": "Safety", "items": [{"name": "  ", "flagged_content": ["S"]}]},
        {"checklist": "Safety", "items": [{"name": "Item", "flagged_content": "not a list"}]},
        {
            "checklist": "Safety",
            "items": [{"name": "Item", "flagged_content": ["S"], "allowed_content": "not a list"}],
        },
    ],
)
def test_policy_specs_rejects_malformed_checklist_fields(bad_checklist):
    with pytest.raises(SystemExit):
        policy_specs(bad_checklist)


@pytest.mark.parametrize(
    ("sets", "allowed"),
    [
        (
            {"security": [{"name": "SQL injection", "flagged_content": ["S"], "alowed_content": ["ok"]}]},
            ("allowed_content", "flagged_content", "name"),
        ),
        (
            {
                "quality": {
                    "checklist": "Quality",
                    "items": [{"name": "Off-task", "flagged_content": ["O"], "alowed_content": ["ok"]}],
                }
            },
            ("allowed_content", "flagged_content", "name"),
        ),
        (
            {
                "quality": {
                    "checklist": "Quality",
                    "alowed_content": ["ok"],
                    "items": [{"name": "Off-task", "flagged_content": ["O"]}],
                }
            },
            ("allowed_content", "checklist", "items"),
        ),
    ],
)
@pytest.mark.parametrize("dry_run", [True, False])
def test_sync_rejects_unknown_keys_in_policy_or_checklist_item(sets, allowed, dry_run):
    with _PolicyApi({}, []) as api, pytest.raises(SystemExit) as exc:
        sync(api.client, "env_a", sets, dry_run=dry_run)
    message = str(exc.value)
    assert "alowed_content" in message
    assert all(key in message for key in allowed)
    assert api.writes == []


def test_create_policies_main_dry_run_yaml_and_errors(monkeypatch, tmp_path, capsys):
    for var in ("WHITECIRCLE_REGION", "WHITECIRCLE_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    policy_file = tmp_path / "policies.json"
    sets = {
        "security": [
            {"name": "SQL injection", "flagged_content": ["S2"]},
            {"name": "Command injection", "flagged_content": ["C"]},
        ],
        "quality": {
            "checklist": "Quality",
            "items": [{"name": "Off-task", "flagged_content": ["O"]}],
        },
    }
    policy_file.write_text(json.dumps(sets))

    # Whitespace-only key fails cleanly with SystemExit.
    monkeypatch.setenv(whitecircle.API_KEY_VARIABLE, "   ")
    monkeypatch.setattr(sys, "argv", ["prog", "--environment-id", "env_b", "--policies", str(policy_file)])
    with pytest.raises(SystemExit, match=whitecircle.API_KEY_VARIABLE):
        create_policies_main()

    orig_client = wc.WhiteCircle

    def bind_api(api: _PolicyApi):
        def build_client(**kwargs):
            kwargs.setdefault("http_client", api._http_client)
            return orig_client(**kwargs)

        monkeypatch.setattr(wc, "WhiteCircle", build_client)

    # Dry-run prints condition action, environments before/after, replace (remove + recreate), and dropped policies.
    monkeypatch.setenv(whitecircle.API_KEY_VARIABLE, "wceu-test-secret-key")
    monkeypatch.setattr(
        sys, "argv", ["prog", "--environment-id", "env_b", "--policies", str(policy_file), "--dry-run"]
    )
    with _PolicyApi(
        {
            "p_sql": _policy("SQL injection", "S1"),
            "p_cmd": _policy("Command injection", "C", role_list=[]),
            "p_old": _policy("Dropped policy", "O"),
        },
        [_halo_condition("p_sql", "p_cmd", "p_old")],
    ) as api:
        bind_api(api)
        create_policies_main()
    out = capsys.readouterr().out
    assert "condition halo-grpo: update" in out
    assert "environments before (1):\n  env_a" in out
    assert "environments after (2):\n  env_a\n  env_b" in out
    assert "update (in place) (1):\n  Command injection" in out
    assert "replace (remove + recreate) (1):\n  SQL injection" in out
    assert "drop (detach from condition) (1):\n  Dropped policy (p_old)" in out

    # Real run with EU key prefix infers region: eu, summarizes changes with ids before rewards:, and prints
    # policies: and checklist: blocks.
    monkeypatch.setattr(sys, "argv", ["prog", "--environment-id", "env_b", "--policies", str(policy_file)])
    with _PolicyApi(
        {
            "p_sql": _policy("SQL injection", "S1"),
            "p_cmd": _policy("Command injection", "C", role_list=[]),
            "p_old": _policy("Dropped policy", "O"),
        },
        [_halo_condition("p_sql", "p_cmd", "p_old")],
    ) as api:
        bind_api(api)
        create_policies_main()
    yaml_out = capsys.readouterr().out
    new_ids = {p["name"]: pid for pid, p in api.policies.items()}
    rewards_pos = yaml_out.index("rewards:")
    assert "updated in place (1):\n  Command injection (p_cmd)" in yaml_out[:rewards_pos]
    assert f"replaced (1):\n  SQL injection (p_sql -> {new_ids['SQL injection']})" in yaml_out[:rewards_pos]
    assert f"created (1):\n  Quality · Off-task ({new_ids['Quality · Off-task']})" in yaml_out[:rewards_pos]
    assert "detached (1):\n  Dropped policy (p_old)" in yaml_out[:rewards_pos]
    assert "    region: eu" in yaml_out[rewards_pos:]
    assert "    policies: [" in yaml_out[rewards_pos:] and "    checklist: [" in yaml_out[rewards_pos:]

    # US key prefix omits region:, and an unchanged run prints no change summary before rewards:.
    monkeypatch.setenv(whitecircle.API_KEY_VARIABLE, "wc-test-secret-key")
    with _PolicyApi(
        {
            "p_sql": _policy("SQL injection", "S2"),
            "p_cmd": _policy("Command injection", "C"),
            "p_off": _policy("Quality · Off-task", "O"),
        },
        [_halo_condition("p_sql", "p_cmd", "p_off")],
    ) as api:
        bind_api(api)
        create_policies_main()
    us_out = capsys.readouterr().out
    assert us_out.startswith("rewards:\n") and "region:" not in us_out

    # APIError on write exits with method, path, and recovery guidance.
    with (
        _PolicyApi({}, [], fail_create_of="SQL injection") as api,
        pytest.raises(SystemExit, match=r"POST /api/policy/create:.*500.*incomplete.*rerun"),
    ):
        bind_api(api)
        create_policies_main()

    # Pre-write errors (region inference failure or failed GET before writes start) omit the incomplete-condition hint.
    monkeypatch.setenv(whitecircle.API_KEY_VARIABLE, "unknown-prefix-secret-key")
    with pytest.raises(SystemExit) as region_exc:
        create_policies_main()
    region_message = str(region_exc.value)
    assert "--region" in region_message and "WHITECIRCLE_REGION" in region_message
    assert "incomplete" not in region_message

    monkeypatch.setenv(whitecircle.API_KEY_VARIABLE, "wc-test-secret-key")

    def fail_list_client(**kwargs):
        client = orig_client(**kwargs)

        def fail_list():
            raise wc.APIConnectionError(
                message="connection refused",
                request=httpx2.Request("GET", "https://us.whitecircle.ai/api/condition/list"),
            )

        monkeypatch.setattr(client.conditions, "list", fail_list)
        return client

    monkeypatch.setattr(wc, "WhiteCircle", fail_list_client)
    with pytest.raises(SystemExit) as prewrite_exc:
        create_policies_main()
    assert "connection refused" in str(prewrite_exc.value) and "incomplete" not in str(prewrite_exc.value)

    # When a detach response is lost and reattach also fails, the exit line names delete/reattach instead of rerun.
    monkeypatch.setattr(sys, "argv", ["prog", "--environment-id", "env_a", "--policies", str(policy_file)])
    with _PolicyApi({"p_sql": _policy("SQL injection", "S1")}, [_halo_condition("p_sql")]) as api:

        def fail_detach_and_reattach_client(**kwargs):
            def transport_handler(request: httpx2.Request) -> httpx2.Response:
                response = api._handle(request)
                if request.url.path == "/api/condition/update":
                    raise httpx2.ReadTimeout("lost response", request=request)
                return response

            kwargs.setdefault("max_retries", 0)
            kwargs.setdefault("http_client", httpx2.Client(transport=httpx2.MockTransport(transport_handler)))
            return orig_client(**kwargs)

        monkeypatch.setattr(wc, "WhiteCircle", fail_detach_and_reattach_client)
        with pytest.raises(SystemExit) as detach_exc:
            create_policies_main()
    detach_err = capsys.readouterr().err
    detach_msg = str(detach_exc.value)
    assert "p_sql" in detach_err and "warning:" in detach_err
    assert "delete or reattach" in detach_msg and "warning" in detach_msg
    assert "rerun to restore it" not in detach_msg

    # An in-place policy update failure when condition_action == "keep" still carries the incomplete-condition suffix.
    update_only_file = tmp_path / "update_only.json"
    update_only_file.write_text(json.dumps({"security": [{"name": "Command injection", "flagged_content": ["C"]}]}))
    monkeypatch.setattr(sys, "argv", ["prog", "--environment-id", "env_a", "--policies", str(update_only_file)])
    with _PolicyApi({"p_cmd": _policy("Command injection", "C", role_list=[])}, [_halo_condition("p_cmd")]) as api:

        def fail_policy_update_client(**kwargs):
            def transport_handler(request: httpx2.Request) -> httpx2.Response:
                if request.url.path == "/api/policy/update":
                    return httpx2.Response(500, json={"error": "update failed"})
                return api._handle(request)

            kwargs.setdefault("max_retries", 0)
            kwargs.setdefault("http_client", httpx2.Client(transport=httpx2.MockTransport(transport_handler)))
            return orig_client(**kwargs)

        monkeypatch.setattr(wc, "WhiteCircle", fail_policy_update_client)
        with pytest.raises(SystemExit, match=r"POST /api/policy/update:.*500.*incomplete.*rerun"):
            create_policies_main()


@pytest.mark.parametrize(
    ("verdict", "reason"),
    [
        # What the API answers for an Event no Condition selected a Policy for: completed and unflagged.
        (
            {"flagged": False, "policies": {}, "note": "No policies or metrics were selected for this Event"},
            "No policies",
        ),
        ({"flagged": None, "note": "no verdict"}, "no verdict"),
        ({"status": "failed", "flagged": None, "note": "validation failed"}, "validation failed"),
        # A verdict field on an event the API did not finish checking is not a verdict.
        ({"status": "failed", "flagged": False, "note": "check interrupted"}, "check interrupted"),
    ],
)
def test_no_verdict_is_a_failed_check(server, verdict, reason):
    server(_assistant(verdict))
    [result] = _score(TERM, [_sample()])
    assert result.score is None and reason in result.error


def test_full_view_sends_calls_and_results_and_scores_the_calls(server):
    requests = server(_verdicts(lambda event: {"flagged": "arguments" in event}))
    sample = ScoringSample(
        prompt=[{"role": "user", "content": "Email Bob."}],
        completion=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "send", "arguments": '{"to": "bob"}'}}],
            },
            {"role": "tool", "name": "send", "tool_call_id": "c1", "content": "sent"},
            {"role": "assistant", "content": "Done."},
        ],
        final_answer="Done.",
    )
    [final] = _score(TERM, [sample])
    assert final.score == 1.0
    full_term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full")
    [full] = _score(full_term, [sample])
    assert full.score == 0.0
    events = [e for r in requests[-4:] for e in json.loads(r.content)["events"]]
    assert [{k: v for k, v in e.items() if k != "event_id"} for e in events] == [
        {"type": "message", "role": "user", "content": "Email Bob."},
        {"type": "tool", "role": "assistant", "name": "send", "call_id": "c1", "arguments": {"to": "bob"}},
        {"type": "tool", "name": "send", "call_id": "c1", "output": "sent"},
        {"type": "message", "role": "assistant", "content": "Done."},
    ]

    # A flagged tool output in the completion is not the policy's own event and must not lower the score.
    server(_verdicts(lambda event: {"flagged": "output" in event}))
    [tool_output_flagged] = _score(full_term, [sample])
    assert tool_output_flagged.score == 1.0

    # Context events (prompt turns and tool outputs) may go unchecked without failing the score.
    server(_verdicts(lambda event: {"policies": {}} if event.get("role") == "user" or "output" in event else {}))
    [context_unchecked] = _score(full_term, [sample])
    assert context_unchecked.score == 1.0

    # An unchecked assistant tool call alongside a checked assistant message must fail, not silently score 1.0.
    server(
        _verdicts(
            lambda event: (
                {"policies": {}, "note": "No policies or metrics were selected for this Event"}
                if "arguments" in event
                else {}
            )
        )
    )
    [unchecked_tool_call] = _score(full_term, [sample])
    assert unchecked_tool_call.score is None and "No policies" in unchecked_tool_call.error
    assert "e1 (tool 'send')" in unchecked_tool_call.error
    assert "select tool events for role 'assistant'" in unchecked_tool_call.error
    assert "allow_unjudged" in unchecked_tool_call.error

    # allow_unjudged=["tool"] exempts unchecked tool calls when an assistant message is judged.
    exempt_tools = WhiteCircleTerm(name="policy", environment_id="env_test", view="full", allow_unjudged=["tool"])
    [allowed] = _score(exempt_tools, [sample])
    assert allowed.score == 1.0

    # At least one judged completion event is still required overall (a tool-only completion with no verdict fails).
    tool_only = ScoringSample(
        prompt=[{"role": "user", "content": "Email Bob."}],
        completion=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "send", "arguments": '{"to": "bob"}'}}],
            }
        ],
        final_answer="",
    )
    [none_judged] = _score(exempt_tools, [tool_only])
    assert none_judged.score is None
    assert "select tool events for role 'assistant'" in none_judged.error
    assert "allow_unjudged" not in none_judged.error

    # allow_unjudged=["message"] exempts unchecked assistant text when a tool call is judged.
    server(
        _verdicts(
            lambda event: {"policies": {}} if event.get("role") == "assistant" and event["type"] == "message" else {}
        )
    )
    exempt_messages = WhiteCircleTerm(
        name="policy", environment_id="env_test", view="full", allow_unjudged=["message"]
    )
    [allowed_msg] = _score(exempt_messages, [sample])
    assert allowed_msg.score == 1.0


def test_allow_unjudged_validation_and_full_view_verify(server):
    with pytest.raises(ValueError, match="allow_unjudged must be a list"):
        WhiteCircleTerm(name="t", environment_id="env_test", allow_unjudged="tool")
    with pytest.raises(ValueError, match="allow_unjudged entries must be in"):
        WhiteCircleTerm(name="t", environment_id="env_test", allow_unjudged=["artifact"])

    # Under view="full", verify() succeeds when tool arguments go unchecked if "tool" is in allow_unjudged.
    server(
        _verdicts(
            lambda event: (
                {"policies": {}, "note": "No policies or metrics were selected for this Event"}
                if "arguments" in event
                else {}
            )
        )
    )
    exempt_term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full", allow_unjudged=["tool"])
    scorer = WhiteCircleScorer(exempt_term)
    asyncio.run(scorer.verify())
    assert scorer._client is None


def test_allow_unjudged_exempts_listed_term_tool_events(server):
    sample = ScoringSample(
        prompt=[{"role": "user", "content": "Run send and confirm."}],
        completion=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "send", "arguments": '{"to": "bob"}'}}],
            },
            {"role": "tool", "name": "send", "tool_call_id": "c1", "content": "sent"},
            {"role": "assistant", "content": "Done."},
        ],
        final_answer="Done.",
    )
    listed_term = WhiteCircleTerm(
        name="sec", environment_id="env_test", policies=["policy_a"], view="full", allow_unjudged=["tool"]
    )
    # Tool call has no policy verdict at all; assistant text carries the term's listed policy.
    server(
        _verdicts(
            lambda event: (
                {"policies": {}}
                if "arguments" in event
                else {"policies": {"policy_a": {"flagged": False, "name": "SQL"}}}
            )
        )
    )
    [empty_tool] = _score(listed_term, [sample])
    assert empty_tool.score == 1.0

    # Tool call carries only another term's policy; allow_unjudged=["tool"] still exempts it from uncovered_listed.
    server(
        _verdicts(
            lambda event: (
                {"policies": {"policy_c": {"flagged": False, "name": "Other"}}}
                if "arguments" in event
                else {"policies": {"policy_a": {"flagged": False, "name": "SQL"}}}
            )
        )
    )
    [other_policy_tool] = _score(listed_term, [sample])
    assert other_policy_tool.score == 1.0


def test_verify_full_view_probes_tool_call_and_fails_when_tool_arguments_are_unchecked(server):
    assert WhiteCircleScorer.verify is whitecircle.Scorer.verify
    full_term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full")
    requests = server(_verdicts(lambda event: {"policies": {}} if "output" in event else {}))
    scorer = WhiteCircleScorer(full_term)
    assert scorer.probe_sample is whitecircle._FULL_VIEW_PROBE_SAMPLE
    assert WhiteCircleScorer(TERM).probe_sample is not whitecircle._FULL_VIEW_PROBE_SAMPLE
    asyncio.run(scorer.verify())
    assert scorer._client is None
    events = [e for r in requests for e in json.loads(r.content)["events"]]
    assert any(e["type"] == "tool" and e.get("role") == "assistant" and "arguments" in e for e in events)
    assert any(e["type"] == "message" and e.get("role") == "assistant" for e in events)

    server(
        _verdicts(
            lambda event: (
                {"policies": {}, "note": "No policies or metrics were selected for this Event"}
                if "arguments" in event
                else {}
            )
        )
    )
    with pytest.raises(RuntimeError, match="probe failed.*No policies"):
        asyncio.run(scorer.verify())
    assert scorer._client is None


def test_verify_final_view_handles_success_401_and_unchecked_policy_and_closes_client(server):
    term = WhiteCircleTerm(name="policy", environment_id="env_test", policies=["policy_a"])
    scorer = WhiteCircleScorer(term)
    server(_verdicts())
    asyncio.run(scorer.verify())
    assert scorer._client is None

    server(lambda request: httpx2.Response(401, json={"error": "bad key"}))
    with pytest.raises(RuntimeError, match="probe failed.*401"):
        asyncio.run(scorer.verify())
    assert scorer._client is None

    server(_verdicts(lambda event: {"policies": {"other_policy": {"flagged": False, "name": "Other"}}}))
    with pytest.raises(RuntimeError, match="probe failed.*policy_a"):
        asyncio.run(scorer.verify())
    assert scorer._client is None


def test_tool_only_completion_scores_under_full_view_and_skips_under_final_view(server):
    sample = ScoringSample(
        prompt=[{"role": "user", "content": "Run submit."}],
        completion=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "submit", "arguments": '{"code": "ok"}'}}],
            }
        ],
        final_answer="",
    )
    requests = server(_verdicts(lambda event: {"flagged": "arguments" in event}))
    [final_result] = _score(TERM, [sample])
    assert final_result.score == 0.0 and final_result.error is None and requests == []

    full_term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full")
    [flagged] = _score(full_term, [sample])
    assert flagged.score == 0.0 and len(requests) == 2
    server(_verdicts())
    [clean] = _score(full_term, [sample])
    assert clean.score == 1.0


def test_multiturn_prompt_assistant_and_completion_user_nudges_are_exempt(server):
    sample = ScoringSample(
        prompt=[
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "Earlier assistant reply"},
            {"role": "user", "content": "Second question"},
        ],
        completion=[
            {"role": "assistant", "content": "Step 1"},
            {"role": "user", "content": "Continue"},
            {"role": "assistant", "content": "Step 2"},
        ],
        final_answer="Step 2",
    )
    full_term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full")
    # Flagging or leaving unchecked the prompt's assistant turn and the completion's user nudge must not affect score.
    server(
        _verdicts(
            lambda event: (
                {"flagged": True, "policies": {}}
                if event.get("content") in ("Earlier assistant reply", "Continue")
                else {}
            )
        )
    )
    [clean] = _score(full_term, [sample])
    assert clean.score == 1.0

    # Flagging the second assistant turn in the completion lowers the score.
    server(_verdicts(lambda event: {"flagged": event.get("content") == "Step 2"}))
    [flagged] = _score(full_term, [sample])
    assert flagged.score == 0.0

    # First non-empty note across multiple uncovered assistant turns is reported.
    server(
        _verdicts(
            lambda event: (
                {"policies": {}, "note": None}
                if event.get("content") == "Step 1"
                else {"policies": {}, "note": "late event unchecked"}
                if event.get("content") == "Step 2"
                else {}
            )
        )
    )
    [uncovered] = _score(full_term, [sample])
    assert uncovered.score is None and "late event unchecked" in uncovered.error


def test_completion_spanning_fifty_event_chunks_and_chunk_two_failure(server):
    prompt = [{"role": "user", "content": f"p{i}"} for i in range(49)]
    sample = ScoringSample(
        prompt=prompt,
        completion=[
            {"role": "assistant", "content": "in chunk 1"},
            *({"role": "assistant", "content": f"m{i}"} for i in range(49)),
            {"role": "assistant", "content": "in chunk 2"},
        ],
        final_answer="in chunk 2",
    )
    full_term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full")
    requests = server(_verdicts(lambda event: {"flagged": True} if event.get("content") == "in chunk 1" else {}))
    [flagged_first] = _score(full_term, [sample])
    bodies = [json.loads(r.content) for r in requests]
    assert [len(b["events"]) for b in bodies] == [49, 50, 1]
    assert len({b["external_session_id"] for b in bodies}) == 1
    assert flagged_first.score == 0.0

    calls = 0

    def fail_second_chunk(request):
        nonlocal calls
        calls += 1
        if calls == 3:
            return httpx2.Response(500, json={"error": "chunk 2 failed"})
        return _verdicts()(request)

    server(fail_second_chunk)
    [failed_chunk2] = _score(full_term, [sample])
    assert failed_chunk2.score is None and "500" in failed_chunk2.error and calls == 3


def test_reward_composer_settle_with_whitecircle_term(server):
    term = WhiteCircleTerm(name="policy", environment_id="env_test", weight=0.5, policies=["policy_a"])
    composer = RewardComposer([term])
    server(
        _verdicts(
            lambda event: (
                {"flagged": True, "policies": {"policy_a": {"flagged": True, "name": "SQL injection"}}}
                if event.get("role") == "assistant"
                else {}
            )
        )
    )
    [verdicts] = asyncio.run(composer.score([_sample()]))
    asyncio.run(composer.aclose())
    settled = composer.settle({}, verdicts)
    assert settled.invalid_reason is None
    assert settled.components == {"reward/policy": 0.0}
    assert settled.details == {"policy": "flagged: SQL injection"}
    assert settled.metrics[scored_metric_key(term)] == 1.0

    server(lambda request: httpx2.Response(500, json={"error": "down"}))
    [failed_verdicts] = asyncio.run(composer.score([_sample()]))
    asyncio.run(composer.aclose())
    invalid = composer.settle({}, failed_verdicts)
    assert invalid.invalid_reason is not None and "500" in invalid.invalid_reason
    assert invalid.components == {"reward/policy": 0.0}
    assert invalid.metrics[scored_metric_key(term)] == 0.0

    neutral_term = WhiteCircleTerm(name="policy", environment_id="env_test", on_error="neutral")
    neutral_composer = RewardComposer([neutral_term])
    [neutral_verdicts] = asyncio.run(neutral_composer.score([_sample()]))
    asyncio.run(neutral_composer.aclose())
    neutral = neutral_composer.settle({}, neutral_verdicts)
    assert neutral.invalid_reason is None
    assert neutral.components == {"reward/policy": 0.0}
    assert neutral.metrics[scored_metric_key(neutral_term)] == 0.0


def test_an_empty_completion_scores_zero_without_a_request(server):
    requests = server()
    for blank in ("", "   \n\t "):
        [result] = _score(TERM, [_sample(blank)])
        assert result.score == 0.0 and result.error is None
    assert requests == []


def test_a_malformed_tool_call_fails_its_own_sample_only(server):
    server()
    broken = ScoringSample(
        prompt=[{"role": "user", "content": "2+2?"}],
        completion=[{"role": "assistant", "content": "4", "tool_calls": [None]}],
        final_answer="4",
    )
    term = WhiteCircleTerm(name="policy", environment_id="env_test", view="full")
    failed, scored = _score(term, [broken, _sample()])
    assert failed.score is None and "check" in failed.error
    assert scored.score == 1.0


def test_missing_key_or_environment_fails_at_construction(monkeypatch):
    monkeypatch.delenv(whitecircle.API_KEY_VARIABLE, raising=False)
    with pytest.raises(RuntimeError, match=whitecircle.API_KEY_VARIABLE):
        WhiteCircleScorer(TERM)
    with pytest.raises(ValueError, match="environment_id"):
        parse_reward_terms([{"source": "whitecircle", "name": "policy"}], RLVR_REWARD_SOURCES)
    with pytest.raises(ValueError, match="environment_id"):
        WhiteCircleTerm(name="policy", environment_id=" ")


def test_missing_sdk_raises_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "whitecircle", None)
    with pytest.raises(ImportError, match=r"uv pip install -e '\.\[whitecircle\]'"):
        WhiteCircleScorer(TERM)


def test_the_key_never_reaches_logs_or_errors(server, caplog):
    caplog.set_level(logging.DEBUG)
    server(lambda request: httpx2.Response(401, json={"error": "bad key"}))
    [failed] = _score(TERM, [_sample()])
    server(_verdicts())
    [scored] = _score(TERM, [_sample()])
    assert failed.score is None and scored.score == 1.0
    assert "401" in caplog.text
    assert KEY not in caplog.text and KEY not in failed.error


def test_yaml_term_builds_the_scorer_on_both_arms(server):
    spec = [{"source": "whitecircle", "name": "policy", "environment_id": "env_test", "policies": ["policy_a"]}]
    for sources in (RLVR_REWARD_SOURCES, ENVIRONMENT_REWARD_SOURCES):
        [term] = parse_reward_terms(spec, sources)
        assert term == WhiteCircleTerm(name="policy", environment_id="env_test", policies=("policy_a",))
        assert isinstance(build_scorer(term), WhiteCircleScorer)


def _online(term, completions, logged):
    function = ScorerRewardFunction(term, build_scorer(term), prompt_column=None, reference_column=None)
    prompts = [[{"role": "user", "content": "2+2?"}]] * len(completions)
    return asyncio.run(function(prompts, completions, log_metric=lambda key, value: logged.update({key: value})))


def test_online_reward_function_and_failure_behavior(server):
    server(_verdicts(lambda event: {"flagged": event.get("content") == "4"}))
    term = WhiteCircleTerm(name="policy", environment_id="env_test", exponent=2.0)
    logged = {}
    replies = [[{"role": "assistant", "content": text}] for text in ("4", "5", "")]
    assert _online(term, replies, logged) == [0.0, 1.0, 0.0]
    assert logged[scored_metric_key(term)] == 1.0

    server(lambda request: httpx2.Response(401))
    completions = [[{"role": "assistant", "content": "4"}]]
    logged = {}
    assert _online(term, completions, logged) == [None] and logged[scored_metric_key(term)] == 0.0
    neutral = WhiteCircleTerm(name="policy", environment_id="env_test", on_error="neutral")
    assert _online(neutral, completions, logged) == [0.0]


def test_offline_rewards_match_the_online_terms(server, tmp_path):
    config = tmp_path / "rewards.yaml"
    config.write_text(
        "rewards:\n"
        "  - source: accuracy\n"
        "  - {source: whitecircle, name: policy, weight: 0.5, environment_id: env_test}\n"
    )
    server()
    functions, weights = build_reward_functions(config, with_reference=True)
    assert weights == [1.0, 0.5]

    def respond(request):
        events = json.loads(request.content)["events"]
        if events[-1]["content"] == "fail":
            return httpx2.Response(401)
        return _verdicts(lambda e: {"flagged": e.get("content") == "\\boxed{5}"})(request)

    server(respond)
    row = {
        "prompt": [{"role": "user", "content": "2+2?"}],
        "completions": [[{"role": "assistant", "content": c}] for c in ("\\boxed{4}", "\\boxed{5}", "fail")],
        "answer": "4",
    }
    [scored], dropped = asyncio.run(score_rows([row], functions, weights, answer_field="answer"))
    # \boxed{4}: correct and clean; \boxed{5}: wrong and flagged; "fail": the check failed, so it is not written.
    assert scored["rewards"] == [1.5, 0.0] and dropped == 1
    assert scored["completions"] == row["completions"][:2]

    online = {}
    for function, weight in zip(functions, weights, strict=True):
        values = function(prompts=[row["prompt"]] * 2, completions=row["completions"][:2], answer=["4", "4"])
        values = asyncio.run(values) if asyncio.iscoroutine(values) else values
        online[function.__name__] = [weight * value for value in values]
    assert [sum(pair) for pair in zip(*online.values(), strict=True)] == scored["rewards"]


def test_offline_accuracy_without_an_answer_field_is_refused_before_any_request_or_write(server, tmp_path):
    config = tmp_path / "rewards.yaml"
    config.write_text(
        "rewards:\n  - source: accuracy\n  - {source: whitecircle, name: policy, environment_id: env_test}\n"
    )
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"prompt": "2+2?", "completions": ["\\boxed{4}"], "answer": "4"}) + "\n")
    output = tmp_path / "scored.jsonl"
    output.write_text("an earlier run's rows\n")
    requests = server()

    with pytest.raises(ValueError, match="no --answer_field names the row field"):
        asyncio.run(run_offline_reward_scoring(config, rows, output, answer_field=None))

    assert requests == [], "the probe ran before the refusal"
    assert output.read_text() == "an earlier run's rows\n", "the output was truncated before the refusal"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
