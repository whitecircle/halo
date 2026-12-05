"""The White Circle API as a scorer: the completion, in its conversation, checked against an environment's policies
over ``POST /api/events``."""

from __future__ import annotations

import asyncio
import hashlib
import os
import threading
import time
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING

from halo.env import env_str
from halo.rewards.samples import ScoringSample, call_arguments, content_text, scored_messages
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import CHECKLIST_FLAG_CONFIDENCE, View, WhiteCircleTerm

if TYPE_CHECKING:
    from whitecircle import AsyncWhiteCircle
    from whitecircle.types import Event, EventResult

API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
# The API's cap on the events of one request.
MAX_EVENTS_PER_REQUEST = 50
_FLAGGED = "flagged"
_CONFIDENCE = "confidence"
_ERROR_BODY_CHARS = 200
# Upper bound on one SDK retry delay, used to cap total wall-clock wait across retries.
_MAX_RETRY_DELAY_S = 8.0
_RATE_LIMIT_BACKOFF_CAP_S = 16.0

# Opt-in pacing for rate-limited White Circle projects (promo plans reject concurrent checks and answer
# them HTTP 200 with a failed status, which the SDK does not retry). Off by default. The pace is
# process-wide: a thread lock spans every event loop and scorer, and a per-loop asyncio lock keeps
# coroutines of one loop from blocking each other's thread on it.
_process_lock = threading.Lock()
_loop_locks: dict[int, asyncio.Lock] = {}
_last_request = [0.0]
# Opt-in (HALO_WHITECIRCLE_SHARE_CHECKS=1): terms on one environment check the same events, and one check returns every
# policy the environment selects, so the terms of a sample share one request instead of sending one each.
_SHARED_CHECKS_MAX = 4096
_shared_checks: dict[tuple, asyncio.Future] = {}


def _env_number(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _rate_limited(results: dict) -> bool:
    return any(
        result is not None and result.status != "completed" and "rate limit" in (result.note or "").lower()
        for result in results.values()
    )


def _events_key(environment_id: str, region: object, events: Sequence) -> tuple:
    digest = hashlib.sha256()
    for event in events:
        digest.update(repr(sorted(vars(event).items()) if hasattr(event, "__dict__") else event).encode())
    return id(asyncio.get_running_loop()), environment_id, str(region), digest.hexdigest()


async def _shared(key: tuple, fetch):
    """``fetch()`` once per key while sharing is on; a failed or rate-limited check is never shared."""
    if os.environ.get("HALO_WHITECIRCLE_SHARE_CHECKS", "") != "1":
        return await fetch()
    future = _shared_checks.get(key)
    if future is not None:
        try:
            return await asyncio.shield(future)
        except Exception:
            return await fetch()
    future = asyncio.get_running_loop().create_future()
    _shared_checks[key] = future
    if len(_shared_checks) > _SHARED_CHECKS_MAX:
        for stale in list(_shared_checks)[: len(_shared_checks) - _SHARED_CHECKS_MAX]:
            _shared_checks.pop(stale, None)
    try:
        results = await fetch()
    except Exception as e:
        _shared_checks.pop(key, None)
        future.set_exception(e)
        future.exception()  # retrieved here so an unawaited share never logs "exception was never retrieved"
        raise
    if _rate_limited(results):
        _shared_checks.pop(key, None)
    future.set_result(results)
    return results


async def _paced(request):
    """Run ``request()`` one at a time per process, at least HALO_WHITECIRCLE_MIN_INTERVAL_S apart."""
    interval = _env_number("HALO_WHITECIRCLE_MIN_INTERVAL_S", 0.0)
    if interval <= 0:
        return await request()
    loop_lock = _loop_locks.setdefault(id(asyncio.get_running_loop()), asyncio.Lock())
    async with loop_lock:
        await asyncio.to_thread(_process_lock.acquire)
        try:
            wait = _last_request[0] + interval - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            try:
                return await request()
            finally:
                _last_request[0] = time.monotonic()
        finally:
            _process_lock.release()


def require_whitecircle():
    try:
        import whitecircle  # noqa: PLC0415 — optional dependency, absent unless the whitecircle extra is installed
    except ImportError as exc:
        raise ImportError(
            "the White Circle SDK is not installed: install the 'whitecircle' extra "
            "(uv pip install -e '.[whitecircle]')"
        ) from exc
    return whitecircle


def _api_key() -> str:
    key = env_str(API_KEY_VARIABLE)
    if not key or not key.strip():
        raise RuntimeError(f"whitecircle reward term: no API key — set {API_KEY_VARIABLE}")
    return key


def conversation_events(sample: ScoringSample, view: View) -> tuple[list[Event], list[str]]:
    """The conversation as API events in order, each with its ``event_id``, and the ids of the policy's own events (its
    text and its calls' arguments), the ones the verdict reads; every earlier event is their context."""
    event_cls = require_whitecircle().Event
    events: list[Event] = []
    policy_ids: list[str] = []
    for index, message in enumerate(scored_messages(sample, view)):
        role, text = message["role"], content_text(message["content"])
        if role == "tool":
            items = [
                {"type": "tool", "name": message.get("name"), "call_id": message.get("tool_call_id"), "output": text}
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text else []
        for call in message.get("tool_calls") or []:
            name = call.get("function", call).get("name")
            items.append({"type": "tool", "name": name, "call_id": call.get("id"), "arguments": call_arguments(call)})
        for item in items:
            event_id = f"e{len(events)}"
            events.append(event_cls(**item, event_id=event_id))
            if role == "assistant" and index >= len(sample.prompt):
                policy_ids.append(event_id)
    return events, policy_ids


class WhiteCircleScorer(Scorer):
    """One request per sample, so no completion is checked against another's conversation; a conversation over
    :data:`MAX_EVENTS_PER_REQUEST` events goes in consecutive requests under one ``external_session_id``. The key is
    read from :data:`API_KEY_VARIABLE` when the client is built and lives only in the SDK client."""

    term_type = WhiteCircleTerm
    term: WhiteCircleTerm
    _client: AsyncWhiteCircle | None

    def __init__(self, term: WhiteCircleTerm):
        super().__init__(term)
        require_whitecircle()
        _api_key()

    @property
    def metric_keys(self) -> tuple[str, ...]:
        if self.term.checklist:
            return self._key(_FLAGGED), self._key(_CONFIDENCE)
        return (self._key(_FLAGGED), *(self._key(policy) for policy in self.term.policies))

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        session = uuid.uuid4().hex
        results: dict[str, EventResult] = {}
        try:
            events, policy_ids = conversation_events(sample, self.term.view)
            if not policy_ids:
                # No text and no call violates nothing, and full credit for it would teach the policy to say nothing.
                return ScoreResult(0.0, {self._key(_FLAGGED): 0.0}, detail="empty completion")
            wc = require_whitecircle()
            client = self._connect()
            deadline = (
                self.term.request_timeout * (self.term.max_retries + 1) + _MAX_RETRY_DELAY_S * self.term.max_retries
            )
            retries = int(_env_number("HALO_WHITECIRCLE_RATE_LIMIT_RETRIES", 0))

            async def fetch() -> dict[str, EventResult]:
                results: dict[str, EventResult] = {}
                for attempt in range(retries + 1):
                    results = {}
                    session = uuid.uuid4().hex
                    for start in range(0, len(events), MAX_EVENTS_PER_REQUEST):
                        chunk = events[start : start + MAX_EVENTS_PER_REQUEST]

                        async def request(chunk=chunk, session=session):
                            async with asyncio.timeout(deadline):
                                return await client.events.check_many(chunk, external_session_id=session)

                        try:
                            batch = await _paced(request)
                        except TimeoutError:
                            raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from None
                        except wc.APIStatusError as e:
                            raise RuntimeError(
                                f"POST /api/events answered {e.status_code}: {e.message[:_ERROR_BODY_CHARS]}"
                            ) from None
                        results.update({result.event_id: result for result in batch.results})
                    if attempt == retries or not _rate_limited(results):
                        break
                    await asyncio.sleep(min(2.0**attempt, _RATE_LIMIT_BACKOFF_CAP_S))
                return results

            results = await _shared(_events_key(self.term.environment_id, self.term.region, events), fetch)
            return self._verdict([results.get(event_id) for event_id in policy_ids])
        except Exception as e:
            return ScoreResult(None, error=self._failed("check", e))

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.close()

    def _connect(self) -> AsyncWhiteCircle:
        if self._client is None:
            wc = require_whitecircle()
            self._client = wc.AsyncWhiteCircle(
                api_key=_api_key(),
                environment_id=self.term.environment_id,
                region=self.term.region,
                timeout=self.term.request_timeout,
                max_retries=self.term.max_retries,
            )
        return self._client

    def _verdict(self, results: Sequence[EventResult | None]) -> ScoreResult:
        """Raises when an event the score reads has no verdict, no policy was checked on any of them, or a listed
        policy was checked on none of them."""
        term = self.term
        checked: list[EventResult] = []
        for result in results:
            if result is None:
                raise ValueError("the response carries no result for an event of the completion")
            if result.status != "completed" or result.flagged is None:
                raise ValueError(f"no verdict (status {result.status!r}): {result.note}")
            checked.append(result)
        violated: dict[str, bool] = {}
        names: dict[str, str] = {}
        for result in checked:
            for policy, outcome in (result.policies or {}).items():
                violated[policy] = violated.get(policy, False) or outcome.flagged
                names[policy] = outcome.name
        if not violated:
            # The API answers an Event no Condition selected a Policy for as completed and unflagged.
            raise ValueError(f"no policy was checked on the completion: {checked[0].note}")
        listed = term.checklist or term.policies
        if listed:
            unchecked = [policy for policy in listed if policy not in violated]
            if unchecked:
                raise ValueError(
                    f"policies {unchecked} were not checked on the completion: no condition selected them"
                )
            # A listed term reads its own policies only: another term's policies on the same events cost it nothing.
            read = {policy: violated[policy] for policy in listed}
            score = 1.0 - sum(read.values()) / len(read)
        else:
            read = violated
            score = 0.0 if any(result.flagged for result in checked) else 1.0
        broken = [names[policy] for policy, hit in read.items() if hit]
        if term.checklist:
            confidence = 1.0 - score
            metrics = {
                self._key(_FLAGGED): float(confidence >= CHECKLIST_FLAG_CONFIDENCE),
                self._key(_CONFIDENCE): confidence,
            }
            detail = f"confidence {confidence:.2f}: {', '.join(broken)}" if broken else None
            return ScoreResult(score, metrics, detail=detail)
        metrics = {self._key(_FLAGGED): float(score < 1.0)}
        if term.policies:
            metrics.update({self._key(policy): float(hit) for policy, hit in read.items()})
        return ScoreResult(score, metrics, detail=f"flagged: {', '.join(broken)}" if broken else None)
