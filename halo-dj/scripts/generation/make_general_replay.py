#!/usr/bin/env python
"""Sample short UltraChat conversations for general-chat replay."""

import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic/jamendo/sft_general.jsonl")
    ap.add_argument("--rows", type=int, default=600)
    ap.add_argument("--max_chars", type=int, default=6000, help="keep rows short, like the DJ rows (~5.5k chars max)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    order = list(range(len(ds)))
    random.Random(a.seed).shuffle(order)
    rows = []
    for i in order:
        msgs = [{"role": m["role"], "content": m["content"]} for m in ds[i]["messages"]]
        if sum(len(m["content"]) for m in msgs) <= a.max_chars and msgs[-1]["role"] == "assistant":
            rows.append({"prompt": msgs, "source": f"ultrachat_200k/train_sft/{i}"})
        if len(rows) == a.rows:
            break
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
