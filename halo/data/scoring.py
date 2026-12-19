"""Score one written response per post."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class Observation:
    written_text: str
    score: float


def score_posts(rows: Iterable[Mapping[str, Any]]) -> dict[str, Observation]:
    """Index observations by post. A score source is a number or the name of a numeric field."""
    posts: dict[str, Observation] = {}
    for row in rows:
        post = row["post"]
        written = row["written_text"]
        if not isinstance(post, str) or not post.strip() or not isinstance(written, str):
            raise ValueError("Supply a nonempty post and a string written_text")
        source = row.get("score_source", "score")
        value = row[source] if isinstance(source, str) else source
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Supply a finite numeric score for the written text")
        observation = Observation(written, float(value))
        if posts.setdefault(post, observation) != observation:
            raise ValueError("Conflicting observations for one post; score each response set separately")
    return posts


@dataclass(frozen=True)
class PostScores:
    latent: float
    factor: float
    seed: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.latent) or not math.isfinite(self.factor):
            raise ValueError("Both edits need finite scores")
        if self.seed is not None and not math.isfinite(self.seed):
            raise ValueError("The control score must be finite")

    @property
    def winner(self) -> Literal["latent", "factor", "tie"]:
        if self.latent == self.factor:
            return "tie"
        return "latent" if self.latent > self.factor else "factor"
