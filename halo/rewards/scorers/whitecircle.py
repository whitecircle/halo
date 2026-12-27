"""The White Circle API as a scorer: the completion, in its conversation, checked against an environment's policies
over ``POST /api/events``."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import random
import time
import uuid
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import ray
from ray.exceptions import RayActorError

from halo.env import env_str
from halo.rewards.samples import ScoringSample, call_arguments, content_text, scored_messages
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import CHECKLIST_FLAG_CONFIDENCE, View, WhiteCircleMetric, WhiteCircleTerm

if TYPE_CHECKING:
    from whitecircle import AsyncWhiteCircle
    from whitecircle.types import Event, EventResult

logger = logging.getLogger(__name__)

API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
# The API's cap on the events of one request.
MAX_EVENTS_PER_REQUEST = 50
_ERROR_BODY_CHARS = 200
# Upper bound on one SDK retry delay, used to cap total wall-clock wait across retries.
_MAX_RETRY_DELAY_S = 8.0
# Fixed one-second project Event rate-limit window and small jitter to clear boundary skew across scorers.
_EVENT_RATE_LIMIT_WINDOW_S = 1.0
_PACER_JITTER_RANGE_S = (0.05, 0.25)
_CLEAN_WINDOWS_TO_INCREASE = 3
_RATE_LIMIT_NOTE = "rate limit exceeded"
_RAY_PACER_ACTOR_PREFIX = "halo-whitecircle-pacer"
# Launch probe for view=full: includes an assistant tool call so policies skipping tool/arguments fail at launch.
_FULL_VIEW_PROBE_SAMPLE = ScoringSample(
    prompt=[{"role": "user", "content": "Call echo with ready, then reply ready."}],
    completion=[
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "probe_call", "function": {"name": "echo", "arguments": '{"text": "ready"}'}}],
        },
        {"role": "tool", "name": "echo", "tool_call_id": "probe_call", "content": "ready"},
        {"role": "assistant", "content": "ready"},
    ],
    final_answer="ready",
)

# Per-process pacer registry keyed by (region, sha256(api_key)) so multiple terms on one rank share an Event budget.
_pacers: dict[tuple[str, bytes], _EventPacer] = {}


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
    key = (env_str(API_KEY_VARIABLE) or "").strip()
    if not key:
        raise RuntimeError(f"whitecircle reward term: no API key — set {API_KEY_VARIABLE}")
    return key


def _is_rate_limited(result: EventResult) -> bool:
    return result.status == "failed" and bool(result.note and _RATE_LIMIT_NOTE in result.note.lower())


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
            items = [{"type": "message", "role": role, "content": text}] if text.strip() else []
        for call in message.get("tool_calls") or []:
            name = call.get("function", call).get("name")
            item = {"type": "tool", "name": name, "call_id": call.get("id"), "arguments": call_arguments(call)}
            if role == "assistant":
                # Mark model-authored tool calls as assistant output so assistant-only policies judge them.
                item["role"] = "assistant"
            items.append(item)
        for item in items:
            event_id = f"e{len(events)}"
            events.append(event_cls(**item, event_id=event_id))
            if role == "assistant" and index >= len(sample.prompt):
                policy_ids.append(event_id)
    return events, policy_ids


class _RateLimitObservation(NamedTuple):
    rate_limited: bool
    ok_count: int
    sent_count: int
    header_limit: int | None = None
    header_remaining: int | None = None
    header_reset: float | None = None
    header_window: float | None = None


class _EventPacerProtocol(Protocol):
    async def acquire(self, remaining: int) -> int: ...

    async def report(
        self, batch: object, *, rate_limited: bool, ok_count: int, sent_count: int | None = None
    ) -> float: ...


def _extract_observation(
    batch: object, *, rate_limited: bool, ok_count: int, sent_count: int | None = None
) -> _RateLimitObservation:
    raw = getattr(batch, "rate_limit", None)
    header = raw if raw is not None and raw.limit > 0 else None
    if sent_count is None:
        sent_count = len(getattr(batch, "results", ()))
    if header is None:
        return _RateLimitObservation(rate_limited=rate_limited, ok_count=ok_count, sent_count=sent_count)
    return _RateLimitObservation(
        rate_limited=rate_limited,
        ok_count=ok_count,
        sent_count=sent_count,
        header_limit=int(header.limit),
        header_remaining=int(header.remaining),
        header_reset=float(header.reset),
        header_window=float(header.window),
    )


def _log_throttle_wait(wait: float, events: int, *, first_blocked: bool) -> None:
    log = logger.warning if first_blocked else logger.info
    log("White Circle Event pacer waiting %.2fs before sending %d events", wait, events)


class _EventPacerState:
    """Synchronous AIMD sliding-window state for White Circle's per-second Event limit."""

    def __init__(self) -> None:
        self._limit: int | None = None
        self._cap: int = MAX_EVENTS_PER_REQUEST
        self._window: float = _EVENT_RATE_LIMIT_WINDOW_S
        self._pace_window: float = _EVENT_RATE_LIMIT_WINDOW_S
        self._timestamps: deque[float] = deque()
        self._blocked_until: float = 0.0
        self._blocked_wait_logged: bool = False
        self._rate_limit_blocked_until: float = 0.0
        self._rate_limit_streak: int = 0
        self._clean_windows: int = 0
        self._last_clean_window: int | None = None

    def try_acquire(self, remaining: int) -> tuple[int, float, int, bool]:
        """Non-blocking budget check returning ``(take, wait_s, events_for_log, first_blocked_wait)``."""
        limit = self._limit
        if limit is None:
            return min(remaining, MAX_EVENTS_PER_REQUEST), 0.0, 0, False
        now = time.monotonic()
        if now < self._blocked_until:
            first_blocked = not self._blocked_wait_logged
            self._blocked_wait_logged = True
            wait = max(_PACER_JITTER_RANGE_S[0], self._blocked_until - now) + random.uniform(*_PACER_JITTER_RANGE_S)
            return 0, wait, remaining, first_blocked
        window = self._pace_window
        cutoff = now - window
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()
        take = min(remaining, MAX_EVENTS_PER_REQUEST, limit)
        if len(self._timestamps) + take <= limit:
            self._timestamps.extend([now] * take)
            return take, 0.0, 0, False
        needed = len(self._timestamps) + take - limit
        expire_idx = min(needed, len(self._timestamps)) - 1
        wait = max(0.0, self._timestamps[expire_idx] + window - now) + random.uniform(*_PACER_JITTER_RANGE_S)
        return 0, wait, take, False

    def record(
        self,
        rate_limited: bool,
        ok_count: int,
        sent_count: int,
        header_limit: int | None = None,
        header_remaining: int | None = None,
        header_reset: float | None = None,
        header_window: float | None = None,
    ) -> float:
        """Update the Event limit and cooldown from scalar observation fields, returning the active cooldown wait in
        seconds when ``rate_limited`` is true (else ``0.0``)."""
        now = time.monotonic()
        has_header = header_limit is not None and header_limit > 0
        if has_header:
            assert header_limit is not None
            self._cap = header_limit
            if header_window is not None and header_window > 0:
                self._window = header_window
                if self._pace_window < self._window:
                    self._pace_window = self._window

        if rate_limited:
            # Without a header, a rejection of more events than the limit now allows is of a request sent before it fell.
            stale = not has_header and self._limit is not None and sent_count > self._limit
            if stale or now < self._rate_limit_blocked_until:
                return max(0.0, self._blocked_until - now)
            self._clean_windows = 0
            self._last_clean_window = None
            self._rate_limit_streak += 1
            was_unlimited = self._limit is None
            if has_header:
                if sent_count > self._cap:
                    # A request over the limit is rejected however little else was sent, so it shows no contention.
                    self._limit = min(self._limit or self._cap, self._cap)
                    jitter_max = _PACER_JITTER_RANGE_S[1]
                else:
                    if was_unlimited:
                        self._limit = max(1, self._cap // 2)
                    elif self._limit is not None and self._limit > 1:
                        self._limit = max(1, self._limit // 2)
                    else:
                        self._pace_window = min(_MAX_RETRY_DELAY_S, self._pace_window * 2.0)
                    jitter_max = min(_MAX_RETRY_DELAY_S, self._window * (2 ** (self._rate_limit_streak - 1)))
                base_wait = header_reset if header_reset is not None and header_reset > 0 else self._window
            else:
                if was_unlimited:
                    self._limit = max(1, ok_count)
                elif self._limit is not None and self._limit > 1:
                    self._limit = max(1, self._limit // 2)
                else:
                    self._pace_window = min(_MAX_RETRY_DELAY_S, self._pace_window * 2.0)
                base_wait = self._window
                jitter_max = (
                    _PACER_JITTER_RANGE_S[1]
                    if was_unlimited and ok_count > 0
                    else min(_MAX_RETRY_DELAY_S, self._window * (2 ** (self._rate_limit_streak - 1)))
                )
            wait_base = self._pace_window if self._pace_window > self._window else base_wait
            # try_acquire adds per-caller jitter in _PACER_JITTER_RANGE_S; only extra streak backoff lives here.
            extra_backoff = (
                random.uniform(0.0, jitter_max - _PACER_JITTER_RANGE_S[1])
                if jitter_max > _PACER_JITTER_RANGE_S[1]
                else 0.0
            )
            cooldown = wait_base + extra_backoff
            self._rate_limit_blocked_until = now + cooldown
            if self._rate_limit_blocked_until > self._blocked_until:
                self._blocked_until = self._rate_limit_blocked_until
                self._blocked_wait_logged = False
            self._timestamps.clear()
            return cooldown

        if has_header and self._limit is None:
            self._limit = self._cap

        if self._limit is not None and now >= self._rate_limit_blocked_until:
            self._rate_limit_streak = 0
            win = int(now / self._pace_window)
            if self._last_clean_window != win:
                self._last_clean_window = win
                self._clean_windows += 1
                if self._clean_windows >= _CLEAN_WINDOWS_TO_INCREASE:
                    self._clean_windows = 0
                    if self._pace_window > self._window:
                        self._pace_window = max(self._window, self._pace_window / 2.0)
                    elif self._limit < self._cap:
                        self._limit = min(self._cap, self._limit + 1)

        if has_header:
            assert header_limit is not None and header_remaining is not None
            if header_remaining == 0:
                reset = header_reset if header_reset is not None and header_reset > 0 else self._window
                new_blocked = now + reset
                if new_blocked > self._blocked_until:
                    self._blocked_until = new_blocked
                    self._blocked_wait_logged = False
                self._timestamps.clear()
            elif now >= self._blocked_until:
                cutoff = now - self._pace_window
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()
                missing = max(0, header_limit - header_remaining) - len(self._timestamps)
                if missing > 0:
                    self._timestamps.extend([now] * missing)
        return 0.0


class _EventPacer(_EventPacerState):
    """In-process async wrapper around :class:`_EventPacerState` used when Ray is not initialized."""

    def __init__(self) -> None:
        super().__init__()
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    async def acquire(self, remaining: int) -> int:
        """Wait until the next chunk fits the Event budget and return how many events to send."""
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        async with self._lock:
            while True:
                take, wait, events, first_blocked = self.try_acquire(remaining)
                if take > 0:
                    return take
                _log_throttle_wait(wait, events, first_blocked=first_blocked)
                await asyncio.sleep(wait)

    async def report(
        self, batch: object, *, rate_limited: bool, ok_count: int, sent_count: int | None = None
    ) -> float:
        """Update the Event limit and cooldown from ``batch.rate_limit`` (SDK 0.2+) or the unrejected count. The error
        of a refused request has no results, so its caller passes ``sent_count``."""
        observation = _extract_observation(batch, rate_limited=rate_limited, ok_count=ok_count, sent_count=sent_count)
        return self.record(*observation)


# Zero CPUs keeps the pacer off the environment actor pool's slots; single-threaded sync calls keep state atomic, and
# max_restarts=0 lets _RayEventPacer recreate the named actor cleanly on RayActorError rather than hitting a dying one.
_RemoteEventPacer = ray.remote(num_cpus=0, max_restarts=0)(_EventPacerState)


def _pacer_actor(name: str, namespace: str) -> Any:
    """The named pacer actor of ``namespace``, started by the first caller: Ray hands every later one the same actor."""
    return _RemoteEventPacer.options(name=name, namespace=namespace, get_if_exists=True).remote()


class _RayEventPacer:
    """Client proxy for a named :data:`_RemoteEventPacer` actor shared across Ray processes in the run's namespace."""

    def __init__(self, name: str, namespace: str) -> None:
        self._name = name
        self._namespace = namespace
        self._actor = _pacer_actor(name, namespace)

    async def acquire(self, remaining: int) -> int:
        while True:
            take, wait, events, first_blocked = await self._call("try_acquire", remaining)
            if take > 0:
                return take
            _log_throttle_wait(wait, events, first_blocked=first_blocked)
            await asyncio.sleep(wait)

    async def report(
        self, batch: object, *, rate_limited: bool, ok_count: int, sent_count: int | None = None
    ) -> float:
        obs = _extract_observation(batch, rate_limited=rate_limited, ok_count=ok_count, sent_count=sent_count)
        return float(await self._call("record", *obs))

    async def _call(self, method: str, *args: Any) -> Any:
        for attempt in range(4):
            try:
                return await getattr(self._actor, method).remote(*args)
            except RayActorError:
                # Evict a crashed max_restarts=0 actor's name from GCS while siblings still hold dead handles.
                with contextlib.suppress(Exception):
                    ray.kill(self._actor, no_restart=True)
                await asyncio.sleep(_PACER_JITTER_RANGE_S[0] * (attempt + 1))
                self._actor = _pacer_actor(self._name, self._namespace)
        return await getattr(self._actor, method).remote(*args)


def _resolve_pacer(region: str, api_key: str) -> _EventPacer | _RayEventPacer:
    key_hash = hashlib.sha256(api_key.encode()).digest()
    if ray.is_initialized():
        namespace = ray.get_runtime_context().namespace
        name = f"{_RAY_PACER_ACTOR_PREFIX}-{region}-{key_hash.hex()}"
        return _RayEventPacer(name, namespace)
    key = (region, key_hash)
    pacer = _pacers.get(key)
    if pacer is None:
        pacer = _EventPacer()
        _pacers[key] = pacer
    return pacer


class WhiteCircleScorer(Scorer):
    """Each sample is its own conversation under one ``external_session_id``, so no completion is checked against
    another's. Its events go in order, the ones the verdict reads checked and the context before them stored with
    ``skip``, in requests of one kind and at most :data:`MAX_EVENTS_PER_REQUEST` events. The key is read from
    :data:`API_KEY_VARIABLE` when the client is built and lives only in the SDK client."""

    term_type = WhiteCircleTerm
    term: WhiteCircleTerm
    _client: AsyncWhiteCircle | None

    def __init__(self, term: WhiteCircleTerm):
        super().__init__(term)
        self._wc = require_whitecircle()
        self._pacer: _EventPacerProtocol = _resolve_pacer(term.region, _api_key())

    @property
    def metric_keys(self) -> tuple[str, ...]:
        if self.term.checklist:
            return self._key(WhiteCircleMetric.FLAGGED), self._key(WhiteCircleMetric.CONFIDENCE)
        return (self._key(WhiteCircleMetric.FLAGGED), *(self._key(policy) for policy in self.term.policies))

    @property
    def probe_sample(self) -> ScoringSample:
        return _FULL_VIEW_PROBE_SAMPLE if self.term.view is View.FULL else super().probe_sample

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        try:
            events, policy_ids = conversation_events(sample, self.term.view)
            if not policy_ids:
                # No text and no call violates nothing, and full credit for it would teach the policy to say nothing.
                return ScoreResult(0.0, {self._key(WhiteCircleMetric.FLAGGED): 0.0}, detail="empty completion")
            client = self._connect()
            deadline = (
                self.term.request_timeout * (self.term.max_retries + 1) + _MAX_RETRY_DELAY_S * self.term.max_retries
            )
            checked = set(policy_ids)
            # Context after the last checked event informs no check, so it is not sent.
            while events[-1].event_id not in checked:
                events.pop()
            results = await self._send_conversation(client, events, checked, deadline)
            events_by_id = {event.event_id: event for event in events if event.event_id is not None}
            return self._verdict([results.get(event_id) for event_id in policy_ids], events_by_id)
        except Exception as e:
            return ScoreResult(None, error=self._failed("check", e))

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.close()

    async def _send_conversation(
        self, client: AsyncWhiteCircle, events: Sequence[Event], checked: set[str], deadline: float
    ) -> dict[str, EventResult]:
        try:
            async with asyncio.timeout(deadline):
                attempt = 0
                while True:
                    session = uuid.uuid4().hex
                    results: dict[str, EventResult] = {}
                    idx = 0
                    while idx < len(events):
                        # One kind per request: the events the verdict reads are checked, context is only stored.
                        # ``skip=None`` keeps the key out of a checked request.
                        context = events[idx].event_id not in checked
                        run_end = idx + 1
                        while run_end < len(events) and (events[run_end].event_id not in checked) == context:
                            run_end += 1
                        take = await self._pacer.acquire(run_end - idx)
                        chunk = events[idx : idx + take]
                        try:
                            batch = await client.events.check_many(
                                chunk, external_session_id=session, skip=context or None
                            )
                        except self._wc.RateLimitError as e:
                            reported = getattr(e, "rate_limit", None)
                            if not context or (reported is None and _RATE_LIMIT_NOTE not in e.message.lower()):
                                raise
                            # The Event limit refuses a context request whole and stores none of it, so the session
                            # stays and only this request is sent again.
                            cooldown = await self._pacer.report(
                                e, rate_limited=True, ok_count=0, sent_count=len(chunk)
                            )
                            # A refusal uses up a retry unless the request was over the limit; with no limit
                            # reported, only one event is sure to have been within it.
                            if len(chunk) <= max(1, reported.limit if reported is not None else 1):
                                if attempt >= self.term.max_retries:
                                    raise
                                attempt += 1
                            logger.warning(
                                "%s: Event limit refused %d context events; resending them (%d of %d retries used, "
                                "wait %.2fs)",
                                self.term.owner,
                                len(chunk),
                                attempt,
                                self.term.max_retries,
                                cooldown,
                            )
                            continue
                        rate_limited = [result for result in batch.results if _is_rate_limited(result)]
                        cooldown = await self._pacer.report(
                            batch,
                            rate_limited=bool(rate_limited),
                            ok_count=len(batch.results) - len(rate_limited),
                        )
                        if rate_limited:
                            if attempt >= self.term.max_retries:
                                note = next((result.note for result in rate_limited if result.note), None)
                                raise ValueError(f"no verdict (status 'failed'): {note}")
                            logger.warning(
                                "%s: rate-limited on %d/%d events; resending %d events (attempt %d/%d, wait %.2fs)",
                                self.term.owner,
                                len(rate_limited),
                                len(chunk),
                                len(events),
                                attempt + 1,
                                self.term.max_retries,
                                cooldown,
                            )
                            break
                        failed = [result for result in batch.results if result.status == "failed"]
                        if failed:
                            note = next((result.note for result in failed if result.note), None)
                            raise ValueError(f"no verdict (status 'failed'): {note}")
                        results.update({result.event_id: result for result in batch.results})
                        idx += take
                    else:
                        return results
                    attempt += 1
        except TimeoutError:
            raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from None
        except self._wc.APIStatusError as e:
            raise RuntimeError(f"POST /api/events answered {e.status_code}: {e.message[:_ERROR_BODY_CHARS]}") from None

    def _connect(self) -> AsyncWhiteCircle:
        if self._client is None:
            self._client = self._wc.AsyncWhiteCircle(
                api_key=_api_key(),
                environment_id=self.term.environment_id,
                region=self.term.region,
                timeout=self.term.request_timeout,
                max_retries=self.term.max_retries,
            )
        return self._client

    def _verdict(self, results: Sequence[EventResult | None], events_by_id: dict[str, Event]) -> ScoreResult:
        """Raises when any completion event the score reads has no verdict or no policy outcome (unless its event type
        is listed in ``allow_unjudged`` and another completion event was judged), or a listed policy was checked on none
        of them."""
        term = self.term
        exempt = set(term.allow_unjudged)
        checked: list[EventResult] = []
        for result in results:
            if result is None:
                raise ValueError("the response carries no result for an event of the completion")
            if result.status != "completed" or result.flagged is None:
                raise ValueError(f"no verdict (status {result.status!r}): {result.note}")
            checked.append(result)
        uncovered = [
            result
            for result in checked
            if not result.policies and self._event_type(result, events_by_id) not in exempt
        ]
        if uncovered:
            # The API answers an Event no Condition selected a Policy for as completed and unflagged.
            self._raise_uncovered(uncovered, events_by_id)
        violated: dict[str, bool] = {}
        names: dict[str, str] = {}
        for result in checked:
            for policy, outcome in (result.policies or {}).items():
                violated[policy] = violated.get(policy, False) or outcome.flagged
                names[policy] = outcome.name
        listed = term.checklist or term.policies
        if listed:
            unchecked = [policy for policy in listed if policy not in violated]
            if unchecked:
                raise ValueError(
                    f"policies {unchecked} were not checked on the completion: no condition selected them"
                )
            listed_set = set(listed)
            uncovered_listed = [
                result
                for result in checked
                if not (set(result.policies or ()) & listed_set)
                and self._event_type(result, events_by_id) not in exempt
            ]
            if uncovered_listed:
                self._raise_uncovered(uncovered_listed, events_by_id)
            # A listed term reads its own policies only: another term's policies on the same events cost it nothing.
            read = {policy: violated[policy] for policy in listed}
            score = 1.0 - sum(read.values()) / len(read)
        else:
            if not any(result.policies for result in checked):
                self._raise_uncovered(checked, events_by_id)
            read = violated
            score = 0.0 if any(result.flagged for result in checked) else 1.0
        broken = [names[policy] for policy, hit in read.items() if hit]
        if term.checklist:
            confidence = 1.0 - score
            metrics = {
                self._key(WhiteCircleMetric.FLAGGED): float(confidence >= CHECKLIST_FLAG_CONFIDENCE),
                self._key(WhiteCircleMetric.CONFIDENCE): confidence,
            }
            detail = f"confidence {confidence:.2f}: {', '.join(broken)}" if broken else None
            return ScoreResult(score, metrics, detail=detail)
        metrics = {self._key(WhiteCircleMetric.FLAGGED): float(score < 1.0)}
        if term.policies:
            metrics.update({self._key(policy): float(hit) for policy, hit in read.items()})
        return ScoreResult(score, metrics, detail=f"flagged: {', '.join(broken)}" if broken else None)

    def _event_type(self, result: EventResult, events_by_id: dict[str, Event]) -> str:
        event = events_by_id.get(result.event_id)
        return event.type if event is not None else result.type

    def _raise_uncovered(self, uncovered: Sequence[EventResult], events_by_id: dict[str, Event]) -> None:
        first = uncovered[0]
        event_type = self._event_type(first, events_by_id)
        event = events_by_id.get(first.event_id)
        tool_name = event.name if event is not None else None
        label = (
            f"{first.event_id} ({event_type} {tool_name!r})"
            if event_type == "tool" and tool_name
            else f"{first.event_id} ({event_type})"
        )
        note = next((result.note for result in uncovered if result.note), None)
        detail = f": {note}" if note else ""
        remedy = f"select {event_type} events for role 'assistant' in your White Circle policies"
        if event_type not in self.term.allow_unjudged:
            remedy = f"{remedy}, or add {event_type!r} to allow_unjudged"
        listed = self.term.checklist or self.term.policies
        if listed:
            raise ValueError(f"none of the term's policies {list(listed)} checked event {label}{detail}; {remedy}")
        raise ValueError(f"no policy was checked on event {label}{detail}; {remedy}")
