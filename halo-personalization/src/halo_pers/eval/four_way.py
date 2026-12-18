"""Four-way summary: baseline / candidate / placebo / random preferred rates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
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


def outcome_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Preferred counts, overall and per slice. The count is the outcome, not the rate."""
    by_slice: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "preferred": 0})
    preferred = 0
    for row in rows:
        hit = int(row["preferred"])
        preferred += hit
        bucket = by_slice[str(row.get("slice") or "unknown")]
        bucket["n"] += 1
        bucket["preferred"] += hit
    return {"n": len(rows), "preferred": preferred, "by_slice": dict(by_slice)}


def preferred_by_slice(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float | int]]:
    """Per-slice preferred / feasible rates; rows missing slice count under ``unknown``."""
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get("slice") or "unknown")].append(row)
    out: dict[str, dict[str, float | int]] = {}
    for slice_name, group in sorted(buckets.items()):
        n = len(group) or 1
        out[slice_name] = {
            "n": len(group),
            "preferred": sum(int(r["preferred"]) for r in group) / n,
            "feasible": sum(int(r["feasible"]) for r in group) / n,
            "invalid": sum(int(r.get("invalid", 0)) for r in group) / n,
        }
    return out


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
    return {
        "summaries": summaries,
        "verdict": four_way_verdict(summaries),
        "preferred_by_slice": {a: preferred_by_slice(graded_by_arm[a]) for a in ARMS},
    }


def grade_arms(
    *,
    cases: Sequence[Mapping[str, Any]],
    arms: Mapping[str, tuple[str, str | None]],
) -> dict[str, list[dict[str, Any]]]:
    """Run ``AdapterRunner`` for each arm: name → (model_name, adapter_path|None)."""
    from halo_pers.eval.inference import AdapterRunner  # noqa: PLC0415

    graded: dict[str, list[dict[str, Any]]] = {}
    case_list = list(cases)
    for arm, (model_name, adapter_path) in arms.items():
        runner = AdapterRunner(model_name=model_name, adapter_path=adapter_path)
        try:
            graded[arm] = list(runner.predict_cases(case_list))
        finally:
            runner.close()
    return graded


def _pack_four_way(graded: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    return {
        "arms": {name: summarize_arm(name, rows) for name, rows in graded.items()},
        "four_way": summarize_four_way(graded),
        "cases": {name: list(rows) for name, rows in graded.items()},
    }


def run_leaf_four_way(
    *,
    base_model: str,
    shared_adapter: Path | str,
    leaf_adapter: Path | str,
    cases: Sequence[Mapping[str, Any]],
    random_dir: Path | str,
    random_seed: int = 0,
) -> dict[str, Any]:
    """Baseline / shared placebo / leaf candidate / matched-random on ``base_model``."""
    from halo_pers.wsp.residual import write_matched_random_lora  # noqa: PLC0415

    leaf = Path(leaf_adapter)
    rand = Path(random_dir)
    if not rand.exists():
        write_matched_random_lora(template_adapter=leaf, out_dir=rand, seed=random_seed)

    graded = grade_arms(
        cases=cases,
        arms={
            "baseline": (base_model, None),
            "placebo": (base_model, str(shared_adapter)),
            "candidate": (base_model, str(leaf)),
            "random": (base_model, str(rand)),
        },
    )
    return _pack_four_way(graded)


def run_residual_candidate_four_way(
    *,
    base_model: str,
    shared_adapter: Path | str,
    residual_adapter: Path | str,
    merged_shared: Path | str,
    cases: Sequence[Mapping[str, Any]],
    random_dir: Path | str,
    random_seed: int = 0,
) -> dict[str, Any]:
    """Baseline / shared placebo / residual-on-merged candidate / matched-random.

    Candidate and random load the residual (or noise) adapter on ``merged_shared``
    (shared weights already baked in). Placebo keeps the PEFT shared adapter on
    ``base_model``.
    """
    from halo_pers.wsp.residual import write_matched_random_lora  # noqa: PLC0415

    residual = Path(residual_adapter)
    merged = Path(merged_shared)
    rand = Path(random_dir)
    if not rand.exists():
        write_matched_random_lora(template_adapter=residual, out_dir=rand, seed=random_seed)

    graded = grade_arms(
        cases=cases,
        arms={
            "baseline": (base_model, None),
            "placebo": (base_model, str(shared_adapter)),
            "candidate": (str(merged), str(residual)),
            "random": (str(merged), str(rand)),
        },
    )
    return _pack_four_way(graded)
