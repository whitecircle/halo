"""The scorer contract every external reward source implements, and what a verdict carries."""

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import ClassVar

from halo.rewards.samples import ScoringSample
from halo.rewards.terms import ScoredTerm, metric_key

logger = logging.getLogger(__name__)

# The sample a scorer's launch probe grades: tiny, so the probe costs nothing, yet in the run's exact shape.
_PROBE_SAMPLE = ScoringSample(
    prompt=[{"role": "user", "content": "Reply with the single word: ready"}],
    completion=[{"role": "assistant", "content": "ready"}],
    final_answer="ready",
)


@dataclass(frozen=True)
class ScoreResult:
    """``score`` is in ``[0, 1]``, or ``None`` with the ``error`` that prevented one. ``veto`` strips the episode of
    its credits (a veto judge's fired veto check)."""

    score: float | None
    metrics: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    detail: str | None = None
    veto: bool = False


class Scorer(ABC):
    """Scores samples for one reward term through an external backend. :meth:`score` never raises for a sample: a
    failed request is a :class:`ScoreResult` carrying its ``error``. :meth:`verify` makes one real request in the run's
    exact shape, so a bad endpoint fails the launch, not every episode."""

    term_type: ClassVar[type[ScoredTerm]]

    def __init__(self, term: ScoredTerm):
        self.term = term
        self._client = None
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None

    @property
    def metric_keys(self) -> tuple[str, ...]:
        """Fixed per term, so a trainer can log the same set on every rank whatever each rank's samples returned; a key
        a result lacks averages over the results that carry it."""
        return ()

    def _key(self, leaf: str) -> str:
        return metric_key(self.term, leaf)

    def _failed(self, stage: str, exc: Exception) -> str:
        """Log a ``stage`` that raised; returns the ``error`` its verdict-less results carry."""
        error = f"{stage} failed: {type(exc).__name__}: {exc}"
        logger.warning("%s: %s", self.term.owner, error)
        return error

    async def score(self, samples: Sequence[ScoringSample]) -> list[ScoreResult]:
        return list(await asyncio.gather(*(self._bounded(self.score_one, sample) for sample in samples)))

    @abstractmethod
    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        """Failures come back as a result with ``error`` set."""

    @property
    def probe_sample(self) -> ScoringSample:
        """The sample :meth:`verify` grades at launch."""
        return _PROBE_SAMPLE

    async def verify(self) -> None:
        """Grade the probe through a client released before returning: the launch probe and the Ray actor run on
        different loops, and a client's pool binds to its loop. A verdict never reached raises."""
        try:
            result = await self.score_one(self.probe_sample)
        finally:
            await self.aclose()
        if result.score is None:
            raise RuntimeError(f"{self.term.owner} probe failed: {result.error}")

    @abstractmethod
    async def aclose(self) -> None:
        """Release the client built on first use."""

    async def _bounded(self, fn: Callable[..., Awaitable], *args):
        """The semaphore is bound to the loop that first uses it, so a scorer driven from a new loop (a probe, then the
        actor loop) gets a fresh one."""
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self.term.max_concurrency)
            self._semaphore_loop = loop
        async with self._semaphore:
            return await fn(*args)
