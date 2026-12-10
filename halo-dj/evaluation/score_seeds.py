#!/usr/bin/env python
"""Score prediction files and aggregate metrics across seeds."""

import argparse
import json
import os
import statistics

from evaluation.eval import by_mood, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("preds", nargs="+")
    a = ap.parse_args()

    with open(a.data, encoding="utf-8") as stream:
        rows = [json.loads(l) for l in stream if l.strip()]
    runs = []
    for p in a.preds:
        with open(p, encoding="utf-8") as stream:
            outputs = [json.loads(l)["output"] for l in stream if l.strip()]
        s = summarize(rows, outputs)
        meta_p = p + ".meta.json"
        meta = {}
        if os.path.exists(meta_p):
            with open(meta_p, encoding='utf-8') as stream:
                meta = json.load(stream)
        runs.append({"file": p, "seed": meta.get("seed"), "scores": s, "by_mood": by_mood(rows, outputs),
                     "mean_output_tokens": meta.get("mean_output_tokens"), "seconds": meta.get("seconds")})

    agg = {}
    for group in ("constraints", "relevance"):
        agg[group] = {}
        for k in runs[0]["scores"][group]:
            vals = [r["scores"][group][k] for r in runs if r["scores"][group][k] is not None]
            if vals and k != "preferred_genre_rows":
                agg[group][k] = {"mean": round(statistics.mean(vals), 2),
                                 "std": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0}
    toks = [r["mean_output_tokens"] for r in runs if r["mean_output_tokens"] is not None]
    agg["mean_output_tokens"] = round(statistics.mean(toks), 1) if toks else None
    result = {"data": a.data, "seeds": [r["seed"] for r in runs], "aggregate": agg, "runs": runs}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\n{a.data}: {len(runs)} seed(s)")
    for group in ("constraints", "relevance"):
        for k, v in agg[group].items():
            print(f"  {group:<11} {k:<26} {v['mean']:>6.1f} ± {v['std']:.1f}")
    print(f"  mean output tokens: {agg['mean_output_tokens']}")


if __name__ == "__main__":
    main()
