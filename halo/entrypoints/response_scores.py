"""Record externally scored responses in an edit run."""

from __future__ import annotations

from pathlib import Path
from statistics import fmean

from halo.data.jsonl import read_jsonl
from halo.data.scoring import score_posts
from halo.entrypoints.run_store import RunStore


def record_scores(store: RunStore, run_id: str, cases: Path) -> dict[str, float | int]:
    """Store one observation per post and return the post-weighted mean."""
    posts = score_posts(read_jsonl(cases))
    if not posts:
        raise ValueError("Supply at least one scored post")
    for post, observation in posts.items():
        store.add_result(
            run_id,
            subject="response",
            kind="post_score",
            case_id=post,
            payload={"written_text": observation.written_text},
            metrics={"score": observation.score},
        )
    return {"posts": len(posts), "mean_score": fmean(obs.score for obs in posts.values())}
