"""Four-way summary: baseline / candidate / placebo / random preferred rates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

ARMS = ("baseline", "candidate", "placebo", "random")


def summarize_arm(arm: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, float | int | str]:
    n = len(rows) or 1
    return {
        "arm": arm,
        "n": len(rows),
        "preferred": sum(int(r["preferred"]) for r in rows) / n,
        "feasible": sum(int(r["feasible"]) for r in rows) / n,
        "mean_lora_score": sum(float(r["lora_score"]) for r in rows) / n,
        "invalid": sum(int(r.get("invalid", 0)) for r in rows) / n,
    }


def four_way_verdict(summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, bool]:
    c = float(summaries["candidate"]["preferred"])
    return {
        "beats_baseline": c > float(summaries["baseline"]["preferred"]),
        "beats_placebo": c > float(summaries["placebo"]["preferred"]),
        "beats_random": c > float(summaries["random"]["preferred"]),
        "ok": c > float(summaries["placebo"]["preferred"]) and c > float(summaries["random"]["preferred"]),
    }


def summarize_four_way(
    graded_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    missing = [a for a in ARMS if a not in graded_by_arm]
    if missing:
        raise KeyError(f"four_way missing arms: {missing}")
    summaries = {a: summarize_arm(a, graded_by_arm[a]) for a in ARMS}
    return {"summaries": summaries, "verdict": four_way_verdict(summaries)}
