"""Reddit summary evaluation for latent and LoRA factor edits, with the unedited seed as a control."""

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
    latent: str
    factor: str
    seed: str


@dataclass(frozen=True)
class PostScores:
    latent: float
    factor: float
    seed: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(score) for score in (self.latent, self.factor, self.seed)):
            raise ValueError("Post comparisons require finite scores for all three arms")

    @property
    def winner(self) -> Literal["latent", "factor", "tie"]:
        """Compare edits directly, without a margin or a comparison to the seed."""
        if self.latent == self.factor:
            return "tie"
        return "latent" if self.latent > self.factor else "factor"


async def _score_skywork(url: str, posts: Mapping[str, WrittenPost]) -> dict[str, PostScores]:
    samples = [
        sample
        for post in posts.values()
        for sample in samples_from_completions([post.prompt] * 3, [post.latent, post.factor, post.seed])
    ]
    scorer = ServedRewardModel(RewardModelTerm(name="skywork", model=_SKYWORK_MODEL, url=url))
    try:
        results = await scorer.score(samples)
    finally:
        await scorer.aclose()

    scores = {}
    for post_id, group in zip(posts, batched(results, 3), strict=True):
        latent, factor, seed = (result.score for result in group)
        if latent is not None and factor is not None and seed is not None:
            scores[post_id] = PostScores(latent, factor, seed)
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
    return {
        post: PostScores(
            latent=_mean_own_pick(comparisons, "latent"),
            factor=_mean_own_pick(comparisons, "factor"),
            seed=_mean_own_pick(comparisons, "seed"),
        )
        for post, comparisons in by_post.items()
    }
