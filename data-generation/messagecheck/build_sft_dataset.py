"""Builds the MessageCheck SFT corpus in the exact serving format.

Only rows a human has marked reviewed (the seeds are reviewed by authorship;
generated variants only after review) enter the corpus. Every row renders the
same system prompt, user turn, and assistant JSON the evaluation harness uses,
so training and serving templates cannot drift. Output is JSONL with a
`messages` field consumed by the Halo SFT recipe
(`assistant_message_template: "<|message_model|>"`, train-on-completions).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from check_leakage import find_leaks, load_jsonl

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SYSTEM_MESSAGE = (REPO_ROOT / "competition" / "evaluation" / "system_message.txt").read_text(encoding="utf-8").strip()


def _assistant_output(row, case_id):
    golden = row["golden_output"]
    return json.dumps(
        {
            "schema_version": 1,
            "case_id": case_id,
            "response_type": golden["response_type"],
            "signs": golden["signs"],
            "next_action": golden["next_action"],
            "follow_up_question": golden["follow_up_question"],
            "explanation": golden["explanation"],
        },
        ensure_ascii=False,
    )


def build_rows(seeds, variants):
    rows = []
    for index, row in enumerate(seeds + variants, start=1):
        case_id = f"mc-train-{index:04d}"
        if find_leaks([row]):
            sys.stdout.write(json.dumps({"row": case_id, "reason": "leakage guard rejected this row"}) + "\n")
            continue
        rows.append(
            {
                "case_id": case_id,
                "seed_id": row.get("seed_id"),
                "variant_id": row.get("variant_id"),
                "topic": row["topic"],
                "group": row["group"],
                "messages": [
                    {"role": "system", "content": SYSTEM_MESSAGE},
                    {"role": "user", "content": f"case_id: {case_id}\n\n{row['message']}"},
                    {"role": "assistant", "content": _assistant_output(row, case_id)},
                ],
            }
        )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, default=HERE / "scenario_seeds.jsonl")
    parser.add_argument(
        "--variants", type=Path, action="append", default=[], help="JSONL of generated variants (may be repeated)"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    seeds = load_jsonl(args.seeds)
    unreviewed = [row.get("variant_id") for row in seeds if not row.get("reviewed", True)]
    variants = []
    for path in args.variants:
        loaded = load_jsonl(path)
        unreviewed.extend(row["variant_id"] for row in loaded if not row.get("reviewed"))
        variants.extend(row for row in loaded if row.get("reviewed"))
    if unreviewed:
        parser.error(f"refusing to build: {len(unreviewed)} rows lack human review, e.g. {unreviewed[:5]}")

    rows = build_rows(seeds, variants)
    args.output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
    counts = {}
    for row in rows:
        counts[row["group"]] = counts.get(row["group"], 0) + 1
    sys.stdout.write(json.dumps({"rows": len(rows), "per_group": counts, "output": str(args.output)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
