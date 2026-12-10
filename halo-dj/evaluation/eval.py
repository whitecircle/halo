"""Score a DJ model on the held-out test set.

One command, scoring a model directly (needs a GPU + vllm):
    python eval.py --model Qwen/Qwen3-4B-Instruct-2507 --data data/eval_test.jsonl
Or score a file of outputs (one JSON line per test row: {"output": "<model text>"}):
    python eval.py --predictions preds.jsonl --data data/eval_test.jsonl
"""
import argparse, json, re, collections


def parse(text):
    """Pull the playlist ids out of the model's answer. Returns None if not valid JSON."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return [str(x.get("id", "")) for x in obj["playlist"]]
    except Exception:
        return None


CONSTRAINTS = ["valid_json", "exact_count", "no_hallucination", "no_duplicates", "genre_rule_ok", "artist_rule_ok"]
RELEVANCE = ["mood_precision", "preferred_genre_precision", "gold_overlap"]


def score_row(row, ids):
    """Two separate groups of scores:
    - constraints (did it follow the rules?) -> constraints_ok = all of them at once
    - relevance (did it pick fitting songs?) -> mood_precision, preferred_genre_precision, gold_overlap
    gold_overlap = agreement with the rule-based gold playlist, NOT human-verified musical quality.
    preferred_genre_precision is None when the request names no genre (left out of the average)."""
    from scripts.generation.build_dataset import fits, artist_identity
    pref = None
    if ids is None:
        r = {k: 0 for k in CONSTRAINTS + ["constraints_ok", "mood_precision", "gold_overlap"]}
        r["preferred_genre_precision"] = 0 if row["want_genre"] else None
        return r
    cands = row["candidates"]
    real = [i for i in ids if i in cands]
    r = {"valid_json": 1}
    r["exact_count"] = int(len(ids) == row["n"])
    r["no_hallucination"] = int(len(real) == len(ids))

    song_keys = [cands[i].get("dup_group") or i if i in cands else i for i in ids]
    r["no_duplicates"] = int(len(set(song_keys)) == len(song_keys))
    r["genre_rule_ok"] = int(not row["avoid_genre"] or all(row["avoid_genre"] not in cands[i]["genres"] for i in real))
    per_artist = collections.Counter(artist_identity(cands[i]) for i in real)
    r["artist_rule_ok"] = int(all(v <= 2 for v in per_artist.values()))
    r["constraints_ok"] = int(all(r[k] for k in CONSTRAINTS))

    r["mood_precision"] = (sum(fits(cands[i], row["group"], row.get("avoid_tags", [])) for i in real) / len(ids)) if ids else 0
    if row["want_genre"]:
        pref = (sum(row["want_genre"] in cands[i]["genres"] for i in real) / len(ids)) if ids else 0
    r["preferred_genre_precision"] = pref
    r["gold_overlap"] = len(set(ids) & set(row["gold_ids"])) / row["n"]
    return r


def summarize(rows, outputs):
    assert len(rows) == len(outputs), f"{len(outputs)} outputs for {len(rows)} test rows"
    scores = [score_row(row, parse(o)) for row, o in zip(rows, outputs)]
    out = {}
    for group, keys in [("constraints", CONSTRAINTS + ["constraints_ok"]), ("relevance", RELEVANCE)]:
        out[group] = {}
        for k in keys:
            vals = [s[k] for s in scores if s[k] is not None]
            out[group][k] = round(100 * sum(vals) / len(vals), 1) if vals else None
    out["relevance"]["preferred_genre_rows"] = sum(s["preferred_genre_precision"] is not None for s in scores)
    return out


def by_mood(rows, outputs):
    """Scores per mood. Moods with few training queries (see README) should be read as rough signals only."""
    out = {}
    for g in sorted({r["group"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["group"] == g]
        s = summarize([rows[i] for i in idx], [outputs[i] for i in idx])
        out[g] = {"n": len(idx), "constraints_ok": s["constraints"]["constraints_ok"],
                  "mood_precision": s["relevance"]["mood_precision"], "gold_overlap": s["relevance"]["gold_overlap"]}
    return out


def generate(model, rows, max_tokens=1200):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model)
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=0)
    outs = llm.chat([r["prompt"] for r in rows], sp, chat_template_kwargs={"enable_thinking": False})
    return [o.outputs[0].text for o in outs]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/eval_test.jsonl")
    ap.add_argument("--model")
    ap.add_argument("--predictions")
    ap.add_argument("--save_outputs")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    if a.model:
        outputs = generate(a.model, rows)
        if a.save_outputs:
            with open(a.save_outputs, "w") as f:
                for o in outputs:
                    f.write(json.dumps({"output": o}, ensure_ascii=False) + "\n")
    else:
        outputs = [json.loads(l)["output"] for l in open(a.predictions, encoding="utf-8")]
    print(json.dumps(summarize(rows, outputs), indent=2))
    print("\nPer mood:")
    for g, s in by_mood(rows, outputs).items():
        print(f"  {g:<11} n={s['n']:<3} constraints_ok={s['constraints_ok']:>5}  mood={s['mood_precision']:>5}  gold={s['gold_overlap']:>5}")
