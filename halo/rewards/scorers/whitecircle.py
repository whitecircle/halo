"""The White Circle API as a scorer: the completion, in its conversation, checked against an environment's policies
over ``POST /api/events``, its events paced under the process's one per-second budget."""

from __future__ import annotations

import asyncio
import random
import threading
import uuid
from collections import deque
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
# The API counts a project's events per wall-clock second, so a resend sooner than this meets the count that refused it.
_RATE_LIMIT_WINDOW_S = 1.0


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


def _is_rate_limited(result: EventResult | None) -> bool:
    """Refused under the project's per-second limit. The result carries no code for that, only its ``note`` ("Rate
    limit exceeded. Please reduce request frequency."), so a rewording upstream makes it a failure like any other."""
    return result is not None and result.status == "failed" and "rate limit" in (result.note or "").lower()


class EventPacer:
    """The process's one budget of events per second, shared by every White Circle scorer in it: the API limits a
    project's events, and every scorer of a process sends under the one key in :data:`API_KEY_VARIABLE`. It keeps
    loop time, ``time.monotonic`` on every standard loop, so the budget holds across the loops a process runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._configured = False
        self._events_per_second: float | None = None
        # (send time, events) of each admitted request, in admission order.
        self._sent: deque[tuple[float, int]] = deque()

    def configure(self, term: WhiteCircleTerm) -> None:
        """The first scorer of the process sets the budget, and one asking for another raises: two budgets under one
        key would add up past the project's limit."""
        with self._lock:
            if not self._configured:
                self._events_per_second, self._configured = term.events_per_second, True
            elif term.events_per_second != self._events_per_second:
                raise ValueError(
                    f"{term.owner}: events_per_second={term.events_per_second} differs from the "
                    f"{self._events_per_second} another whitecircle term of this process set. The terms share one "
                    "budget, so set the same events_per_second on every whitecircle term."
                )

    @property
    def request_size(self) -> int:
        """The most events one request carries: the API's cap, or what the budget admits at once."""
        if self._events_per_second is None:
            return MAX_EVENTS_PER_REQUEST
        return min(MAX_EVENTS_PER_REQUEST, self._capacity)

    async def admit(self, events: int) -> None:
        """Wait until ``events`` more fit the budget, in call order: at most ``events_per_second`` events in any
        window of one second, or below 1, at most one in any window of ``1 / events_per_second`` seconds."""
        if self._events_per_second is None:
            return
        now = asyncio.get_running_loop().time()
        with self._lock:
            send_at = self._reserve(now, events)
        if send_at > now:
            await asyncio.sleep(send_at - now)

    @property
    def _capacity(self) -> int:
        return max(1, int(self._events_per_second))

    @property
    def _window(self) -> float:
        return max(1.0, 1.0 / self._events_per_second)

    def _reserve(self, now: float, events: int) -> float:
        """Book ``events`` at the earliest time, no sooner than any earlier booking, at which the bookings of the
        window ending there hold at most the capacity."""
        window, capacity = self._window, self._capacity
        while self._sent and self._sent[0][0] <= now - window:
            self._sent.popleft()
        send_at = max(now, self._sent[-1][0]) if self._sent else now
        held = sum(count for _, count in self._sent) + events
        for sent_at, count in self._sent:
            if held <= capacity:
                break
            send_at = max(send_at, sent_at + window)
            held -= count
        self._sent.append((send_at, events))
        return send_at


event_pacer = EventPacer()


class WhiteCircleScorer(Scorer):
    """One conversation per sample, so no completion is checked against another's; it goes in consecutive requests of
    at most :attr:`EventPacer.request_size` events under one ``external_session_id``. The key is read from
    :data:`API_KEY_VARIABLE` when the client is built and lives only in the SDK client."""

    term_type = WhiteCircleTerm
    term: WhiteCircleTerm
    _client: AsyncWhiteCircle | None

    def __init__(self, term: WhiteCircleTerm):
        super().__init__(term)
        require_whitecircle()
        _api_key()
        self._pacer = event_pacer
        self._pacer.configure(term)

    @property
    def metric_keys(self) -> tuple[str, ...]:
        if self.term.checklist:
            return self._key(_FLAGGED), self._key(_CONFIDENCE)
        return (self._key(_FLAGGED), *(self._key(policy) for policy in self.term.policies))

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        try:
            events, policy_ids = conversation_events(sample, self.term.view)
            if not policy_ids:
                # No text and no call violates nothing, and full credit for it would teach the policy to say nothing.
                return ScoreResult(0.0, {self._key(_FLAGGED): 0.0}, detail="empty completion")
            results = await self._check(events, uuid.uuid4().hex)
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

    async def _check(self, events: Sequence[Event], session: str) -> dict[str, EventResult]:
        """Each event's result by id. The events a response refused under the project's per-second limit go again,
        after a backoff and ahead of the rest, so every event is judged once and in order; past ``max_retries``
        requests in a row that get none of their events through, raises."""
        wc = require_whitecircle()
        client = self._connect()
        term = self.term
        deadline = term.request_timeout * (term.max_retries + 1) + _MAX_RETRY_DELAY_S * term.max_retries
        results: dict[str, EventResult] = {}
        queue = list(events)
        stalls = 0
        while queue:
            request = queue[: self._pacer.request_size]
            await self._pacer.admit(len(request))
            try:
                async with asyncio.timeout(deadline):
                    batch = await client.events.check_many(request, external_session_id=session)
            except TimeoutError:
                raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from None
            except wc.APIStatusError as e:
                raise RuntimeError(
                    f"POST /api/events answered {e.status_code}: {e.message[:_ERROR_BODY_CHARS]}"
                ) from None
            answered = {result.event_id: result for result in batch.results}
            refused = [event for event in request if _is_rate_limited(answered.get(event.event_id))]
            results.update({event_id: result for event_id, result in answered.items() if not _is_rate_limited(result)})
            queue = refused + queue[len(request) :]
            stalls = stalls + 1 if len(refused) == len(request) else 0
            if not refused:
                continue
            if stalls > term.max_retries:
                raise RuntimeError(
                    f"the project's per-second event limit refused every event of {stalls} requests in a row "
                    f"({answered[refused[0].event_id].note!r}). Pace the scorer with events_per_second (the project's "
                    "limit over the processes that score), score fewer completions at once (max_concurrency), or "
                    "raise max_retries."
                )
            # The counting window, doubled from the second stall in a row on, and jittered so the episodes refused
            # together do not resend together.
            wait = min(_RATE_LIMIT_WINDOW_S * 2 ** max(stalls - 1, 0), _MAX_RETRY_DELAY_S)
            await asyncio.sleep(wait * random.uniform(1, 1.25))
        return results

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
