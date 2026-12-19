"""Align two sets of scored responses by post for preference training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from halo.data.dpo import dpo_gap as dpo_gap
from halo.data.dpo import validate_dpo_beta as validate_dpo_beta
from halo.data.jsonl import read_jsonl
from halo.data.scoring import score_posts


def aligned_preference_rows(train_data: Path | str, train_meta: Path | str, user: str) -> list[dict[str, Any]]:
    """Pair distinct responses to the same post. Equal scores express no preference."""
    first = score_posts(read_jsonl(train_data))
    second = score_posts(read_jsonl(train_meta))
    if first.keys() != second.keys():
        raise ValueError(f"Both response files for {user} must cover the same posts")
    pairs = []
    for post, left in first.items():
        right = second[post]
        if left.score == right.score:
            continue
        if left.written_text == right.written_text:
            raise ValueError("Identical responses cannot form a preference pair")
        chosen, rejected = (left, right) if left.score > right.score else (right, left)
        prompt = {"role": "user", "content": post}
        pairs.append(
            {
                "id": post,
                "chosen_messages": [prompt, {"role": "assistant", "content": chosen.written_text}],
                "rejected_messages": [prompt, {"role": "assistant", "content": rejected.written_text}],
            }
        )
    return pairs
