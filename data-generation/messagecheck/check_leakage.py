"""Leakage guard for MessageCheck training data: topic and near-duplicate checks against the frozen sets.

Every row destined for training (seed or generated variant) must keep its topic
family away from the 36 held-out families and stay clear of near-duplicates of
any held-out or dev message. Prints one JSON verdict per offending row and
exits non-zero if any leak is found.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from validate_cases import NEAR_DUPLICATE_OVERLAP, _tokens, reject_duplicate_keys

HERE = Path(__file__).resolve().parent
HELDOUT = json.loads(
    (HERE / "heldout_cases.json").read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys
)
DEV = json.loads((HERE / "dev_cases.json").read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys)
HOLDOUT_TOPICS = {case["topic"] for case in HELDOUT["cases"]}
EVAL_MESSAGES = {(case["case_id"], _tokens(case["message"])) for case in HELDOUT["cases"] + DEV["cases"]}


def row_topic(row):
    return row.get("topic")


def row_message(row):
    return row.get("message")


def find_leaks(rows):
    leaks = []
    for row in rows:
        topic = row_topic(row)
        if topic in HOLDOUT_TOPICS:
            leaks.append(
                {"row_id": row.get("seed_id") or row.get("variant_id"), "reason": f"held-out topic family: {topic}"}
            )
            continue
        message = row_message(row)
        if not message:
            leaks.append({"row_id": row.get("seed_id") or row.get("variant_id"), "reason": "no message"})
            continue
        tokens = _tokens(message)
        for case_id, eval_tokens in EVAL_MESSAGES:
            shared = len(tokens & eval_tokens)
            if shared and shared / min(len(tokens), len(eval_tokens)) >= NEAR_DUPLICATE_OVERLAP:
                leaks.append(
                    {"row_id": row.get("seed_id") or row.get("variant_id"), "reason": f"near-duplicate of {case_id}"}
                )
                break
    return leaks


def load_jsonl(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line, object_pairs_hook=reject_duplicate_keys))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="JSONL files of seed or variant rows")
    args = parser.parse_args(argv)
    leaks = []
    for path in args.inputs:
        leaks.extend({**leak, "source": str(path)} for leak in find_leaks(load_jsonl(path)))
    for leak in leaks:
        sys.stdout.write(json.dumps(leak, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps({"leaks": len(leaks)}) + "\n")
    return 1 if leaks else 0


if __name__ == "__main__":
    raise SystemExit(main())
