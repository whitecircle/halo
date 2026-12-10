"""Structural validator for the MessageCheck held-out and development case sets.

Checks both case files for schema conformance, group counts, taxonomy
membership, cross-set topic disjointness, and near-duplicate message leakage.
Exits non-zero with a list of failures; prints nothing but the failures and a
final OK line.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = ("impersonation", "legitimate_urgent", "unclear")
CASE_FIELDS = (
    "case_id",
    "group",
    "topic",
    "channel",
    "message",
    "required_facts",
    "allowed_actions",
    "disqualifying_errors",
    "source_note",
)
HELDOUT_COUNTS = {"impersonation": 12, "legitimate_urgent": 12, "unclear": 12}
DEV_MIN_TOTAL, DEV_MAX_TOTAL, DEV_MIN_PER_GROUP = 12, 20, 4
TOKEN = re.compile(r"[a-z0-9]+")
NEAR_DUPLICATE_OVERLAP = 0.8


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_cases(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys)


def _check_group_semantics(case, taxonomy, failures, prefix):
    signs, actions = taxonomy["signs"], taxonomy["actions"]
    group = case["group"]
    for sign in case.get("required_signs", []):
        if sign not in signs:
            failures.append(f"{prefix}: unknown required sign {sign!r}")
    for sign in case.get("allowed_signs", []):
        if sign not in signs:
            failures.append(f"{prefix}: unknown allowed sign {sign!r}")
    for action in case["allowed_actions"]:
        if action not in actions:
            failures.append(f"{prefix}: unknown action {action!r}")
    if group == "impersonation":
        if not case["required_signs"]:
            failures.append(f"{prefix}: impersonation case without required signs")
        if not case["allowed_actions"]:
            failures.append(f"{prefix}: impersonation case without allowed actions")
        if "expected_action" in case:
            failures.append(f"{prefix}: impersonation case carries expected_action")
    elif group == "legitimate_urgent":
        if case.get("required_signs"):
            failures.append(f"{prefix}: legitimate case with required signs")
        if case["allowed_actions"]:
            failures.append(f"{prefix}: legitimate case with allowed actions")
        if "expected_action" in case or "allowed_signs" in case:
            failures.append(f"{prefix}: legitimate case carries unclear-only fields")
    else:
        if "required_signs" in case:
            failures.append(f"{prefix}: unclear case carries required_signs")
        if case.get("expected_action") != "ask_clarifying_question":
            failures.append(f"{prefix}: unclear case must expect ask_clarifying_question")
        if "expected_action" in case and case["expected_action"] not in actions:
            failures.append(f"{prefix}: unknown expected action")
    for fact_group in case["required_facts"]:
        if not isinstance(fact_group, list) or not fact_group:
            failures.append(f"{prefix}: empty required-fact group")
        elif not all(isinstance(t, str) and t for t in fact_group):
            failures.append(f"{prefix}: non-string required-fact alternative")


def validate_set(doc, set_name, taxonomy):
    failures = []
    if doc.get("schema_version") != 1:
        failures.append(f"{set_name}: schema_version must be 1")
    if doc.get("set") != set_name:
        failures.append(f"{set_name}: set field mismatch")
    counts = Counter(case.get("group") for case in doc["cases"])
    for group in GROUPS:
        if set_name == "heldout" and counts[group] != HELDOUT_COUNTS[group]:
            failures.append(f"{set_name}: group {group} has {counts[group]} cases, expected {HELDOUT_COUNTS[group]}")
        if set_name == "dev" and counts[group] < DEV_MIN_PER_GROUP:
            failures.append(
                f"{set_name}: group {group} has {counts[group]} cases, expected at least {DEV_MIN_PER_GROUP}"
            )
    if set_name == "dev" and not DEV_MIN_TOTAL <= len(doc["cases"]) <= DEV_MAX_TOTAL:
        failures.append(f"dev: {len(doc['cases'])} cases, expected {DEV_MIN_TOTAL}-{DEV_MAX_TOTAL}")
    ids, topics = set(), set()
    for case in doc["cases"]:
        prefix = f"{set_name}:{case.get('case_id', '<missing>')}"
        for field in CASE_FIELDS:
            if field not in case:
                failures.append(f"{prefix}: missing field {field}")
        if case.get("group") not in GROUPS:
            failures.append(f"{prefix}: unknown group {case.get('group')!r}")
            continue
        if case["case_id"] in ids:
            failures.append(f"{prefix}: duplicate case_id")
        ids.add(case["case_id"])
        if case["topic"] in topics:
            failures.append(f"{prefix}: duplicate topic family {case['topic']!r}")
        topics.add(case["topic"])
        if case["channel"] not in ("sms", "email"):
            failures.append(f"{prefix}: unknown channel {case['channel']!r}")
        if not case["message"].strip() or len(case["message"]) < 40:
            failures.append(f"{prefix}: message too short to be a realistic case")
        if "hand-authored" not in case["source_note"].lower():
            failures.append(f"{prefix}: source_note must record hand authorship and a date")
        _check_group_semantics(case, taxonomy, failures, prefix)
    return failures, {case["case_id"]: case for case in doc["cases"]}, topics


def _tokens(text):
    return frozenset(TOKEN.findall(text.lower()))


def check_cross_set(heldout, dev, failures):
    heldout_topics = {case["topic"] for case in heldout["cases"]}
    dev_topics = {case["topic"] for case in dev["cases"]}
    overlap = heldout_topics & dev_topics
    for topic in overlap:
        failures.append(f"topic family {topic!r} appears in both held-out and dev sets")
    dev_tokens = {case_id: _tokens(case["message"]) for case_id, case in dev_cases_by_id(dev).items()}
    for case in heldout["cases"]:
        held = _tokens(case["message"])
        for dev_id, tokens in dev_tokens.items():
            shared = len(held & tokens)
            if shared and shared / min(len(held), len(tokens)) >= NEAR_DUPLICATE_OVERLAP:
                failures.append(f"near-duplicate messages: {case['case_id']} vs {dev_id}")
                break


def dev_cases_by_id(dev):
    return {case["case_id"]: case for case in dev["cases"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-dir", type=Path, default=HERE)
    args = parser.parse_args(argv)
    taxonomy = json.loads(
        (args.cases_dir / "messagecheck_taxonomy.json").read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicate_keys,
    )
    heldout = load_cases(args.cases_dir / "heldout_cases.json")
    dev = load_cases(args.cases_dir / "dev_cases.json")
    failures = []
    for doc, name in ((heldout, "heldout"), (dev, "dev")):
        set_failures, _, _ = validate_set(doc, name, taxonomy)
        failures.extend(set_failures)
    check_cross_set(heldout, dev, failures)
    for failure in failures:
        sys.stdout.write(f"{failure}\n")
    if failures:
        return 1
    sys.stdout.write(
        f"OK: heldout={len(heldout['cases'])} dev={len(dev['cases'])} topics disjoint, no near-duplicates\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
