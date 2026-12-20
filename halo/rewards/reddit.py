"""Reddit summary evaluation for a LoRA factor edit against the unedited seed.

``latent`` stays optional so a parked three-arm comparison can still score beside the factor edit.
"""

from __future__ import annotations

import asyncio
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import batched
from statistics import fmean
from typing import Any, Literal

from halo.rewards.samples import samples_from_completions
from halo.rewards.scorers.reward_model import ServedRewardModel
from halo.rewards.terms import RewardModelTerm

_WRITTEN_SPLITS = ("fresh", "contrarian-dev")
_SKYWORK_MODEL = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"


@dataclass(frozen=True)
class WrittenPost:
    prompt: str
    factor: str
    seed: str
    latent: str | None = None


@dataclass(frozen=True)
class PostScores:
    factor: float
    seed: float
    latent: float | None = None

    def __post_init__(self) -> None:
        scores = (self.factor, self.seed) if self.latent is None else (self.latent, self.factor, self.seed)
        if not all(math.isfinite(score) for score in scores):
            raise ValueError("Post comparisons require finite scores for every scored arm")

    @property
    def winner(self) -> Literal["latent", "factor", "seed", "tie"]:
        """Compare the trained edits, or the factor edit against the seed when latent is parked."""
        if self.latent is not None:
            if self.latent == self.factor:
                return "tie"
            return "latent" if self.latent > self.factor else "factor"
        if self.factor == self.seed:
            return "tie"
        return "factor" if self.factor > self.seed else "seed"


def _written_texts(post: WrittenPost) -> tuple[str, ...]:
    if post.latent is None:
        return (post.factor, post.seed)
    return (post.latent, post.factor, post.seed)


def _scores_from_values(values: tuple[float, ...]) -> PostScores:
    if len(values) == 2:
        factor, seed = values
        return PostScores(factor, seed)
    latent, factor, seed = values
    return PostScores(factor, seed, latent)


async def _score_skywork(url: str, posts: Mapping[str, WrittenPost]) -> dict[str, PostScores]:
    if not posts:
        return {}
    widths = {len(_written_texts(post)) for post in posts.values()}
    if len(widths) != 1:
        raise ValueError("Written posts must score the same arms")
    width = widths.pop()
    samples = [
        sample
        for post in posts.values()
        for sample in samples_from_completions([post.prompt] * width, list(_written_texts(post)))
    ]
    scorer = ServedRewardModel(RewardModelTerm(name="skywork", model=_SKYWORK_MODEL, url=url))
    try:
        results = await scorer.score(samples)
    finally:
        await scorer.aclose()

    scores = {}
    for post_id, group in zip(posts, batched(results, width), strict=True):
        values = tuple(result.score for result in group)
        if all(value is not None for value in values):
            scores[post_id] = _scores_from_values(values)
    return scores


def target_rows(split: str, rows: Iterable[Mapping[str, Any]]) -> Iterator[Mapping[str, Any]]:
    """Exclude supporting labels from the split's observations."""
    if split in _WRITTEN_SPLITS:
        prefixes = ("KZL", "OKFD")
    elif split in ("RMwr", "ZzGC"):
        prefixes = (split,)
    else:
        raise ValueError(f"Unknown TL;DR evaluation split: {split!r}")
    for row in rows:
        worker = row["worker"] if "worker" in row else row["user"]
        if isinstance(worker, str) and worker.startswith(prefixes):
            yield row


def own_pick_score(chosen_logp: float, rejected_logp: float) -> int:
    """Compare DPO's summed completion log probabilities, with no length normalization."""
    if not math.isfinite(chosen_logp) or not math.isfinite(rejected_logp):
        raise ValueError("Own-pick scoring requires finite completion log probabilities")
    return int(chosen_logp > rejected_logp)


def _mean_own_pick(comparisons: list[Mapping[str, Any]], arm: str) -> float:
    return fmean(own_pick_score(*row[arm]) for row in comparisons)


def score_posts(
    split: str,
    rows: Iterable[Mapping[str, Any]],
    *,
    summaries: Mapping[str, WrittenPost] | None = None,
    skywork_url: str | None = None,
) -> dict[str, PostScores]:
    """Return one observation per scored target post. The denominator is the size of the result.

    On fresh and contrarian-dev, supply summaries by post and the Skywork server root.
    A missing score for any arm excludes the post.
    On RMwr and ZzGC, each arm's row value is (chosen_logp, rejected_logp) for the worker's existing pair.
    The post score is the mean of its target-worker row scores. This measures preference-ranking transfer,
    not preference accuracy on generated summaries.
    """
    targets = target_rows(split, rows)
    if split in _WRITTEN_SPLITS:
        if summaries is None or skywork_url is None:
            raise ValueError(f"{split} requires written summaries and a Skywork server URL")
        posts = dict.fromkeys(row["post_id"] for row in targets)
        written = {post: summaries[post] for post in posts if post in summaries}
        return asyncio.run(_score_skywork(skywork_url, written))
    if summaries is not None or skywork_url is not None:
        raise ValueError(f"{split} requires own-pick log probabilities, not Skywork")

    by_post: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in targets:
        by_post[row["post_id"]].append(row)
    scores = {}
    for post, comparisons in by_post.items():
        has_latent = ["latent" in row for row in comparisons]
        if any(has_latent) and not all(has_latent):
            raise ValueError(f"{split}: own-pick rows must score the same arms")
        scores[post] = PostScores(
            factor=_mean_own_pick(comparisons, "factor"),
            seed=_mean_own_pick(comparisons, "seed"),
            latent=_mean_own_pick(comparisons, "latent") if all(has_latent) else None,
        )
    return scores
