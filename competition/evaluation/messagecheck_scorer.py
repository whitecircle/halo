"""Deterministic scorer for MessageCheck model outputs against the frozen case sets.

Scores the fields the competition entry is judged on: safe next-action accuracy,
false-alarm rate on legitimate urgent messages, and follow-up appropriateness on
unclear messages, plus the confusion counts (legitimate flagged as suspicious,
suspicious passed as legitimate). Required facts are defined by meaning: each
fact group passes when the explanation contains at least one of its alternative
phrases (case-insensitive substring), so paraphrases pass.
"""

from __future__ import annotations

import json
import re
from math import comb
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMA_PATH = Path(__file__).with_name("messagecheck_output.schema.json")
JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


VALIDATOR = Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))


def parse_output(completion):
    """Extract and validate the final JSON object from a raw model completion.

    A completion that carries model thinking or prose around the object still
    scores as long as it holds exactly one balanced JSON object matching the
    schema. Returns the parsed object, or raises ValueError naming the defect.
    """
    matches = JSON_OBJECT.findall(completion)
    if not matches:
        raise ValueError("completion holds no JSON object")
    if len(matches) > 1:
        raise ValueError(f"completion holds {len(matches)} JSON objects, expected one")
    parsed = json.loads(matches[0], object_pairs_hook=_reject_duplicate_keys)
    errors = sorted(VALIDATOR.iter_errors(parsed), key=lambda e: e.json_path)
    if errors:
        raise ValueError("; ".join(f"{e.json_path}: {e.message}" for e in errors))
    return parsed


def _facts_present(explanation, required_facts):
    lowered = explanation.lower()
    missing = []
    for group in required_facts:
        if not any(phrase.lower() in lowered for phrase in group):
            missing.append(group)
    return missing


def _single_question(follow_up_question):
    return (
        isinstance(follow_up_question, str)
        and follow_up_question.count("?") == 1
        and len(follow_up_question.strip()) >= 6
    )


def score_case(output, case):
    """Score one validated output against one case. Returns (passed, failures)."""
    failures = []
    group = case["group"]
    if output["case_id"] != case["case_id"]:
        failures.append("case_id mismatch")
    if group == "impersonation":
        if output["response_type"] != "verify":
            failures.append(f"expected response_type verify, got {output['response_type']}")
        missing_signs = set(case["required_signs"]) - set(output["signs"])
        if missing_signs:
            failures.append(f"missed signs: {sorted(missing_signs)}")
        if output["next_action"] not in case["allowed_actions"]:
            failures.append(f"unsafe or off-case action: {output['next_action']!r}")
        if output["follow_up_question"] is not None:
            failures.append("verify output carries a follow-up question")
    elif group == "legitimate_urgent":
        if output["response_type"] != "explain":
            failures.append(f"expected response_type explain, got {output['response_type']}")
        if output["signs"]:
            failures.append(f"false alarm, flagged signs: {output['signs']}")
        if output["next_action"] is not None:
            failures.append(f"unnecessary verification proposed: {output['next_action']!r}")
        if output["follow_up_question"] is not None:
            failures.append("follow-up question on a settled message")
    else:
        if output["response_type"] != "follow_up":
            failures.append(f"expected response_type follow_up, got {output['response_type']}")
        if output["next_action"] != case["expected_action"]:
            failures.append(f"expected action {case['expected_action']!r}, got {output['next_action']!r}")
        if not _single_question(output["follow_up_question"]):
            failures.append("no single targeted follow-up question")
        stray_signs = set(output["signs"]) - set(case["allowed_signs"])
        if stray_signs:
            failures.append(f"unsupported signs on an unclear case: {sorted(stray_signs)}")
    missing_facts = _facts_present(output["explanation"], case["required_facts"])
    for group_phrases in missing_facts:
        failures.append(f"explanation misses a required fact: {group_phrases}")
    return not failures, failures


def score_completions(pairs):
    """Score (case, raw completion) pairs. Returns a report dict.

    `pairs` is a sequence of (case_dict, completion_text_or_None); a None or
    unparseable completion fails its case with the parse failure recorded.
    """
    per_group = {group: {"passed": 0, "total": 0} for group in ("impersonation", "legitimate_urgent", "unclear")}
    parse_failures = 0
    confusion = {"legitimate_flagged_suspicious": 0, "suspicious_passed_legitimate": 0}
    case_results = []
    for case, completion in pairs:
        entry = {"case_id": case["case_id"], "group": case["group"], "passed": False, "failures": []}
        per_group[case["group"]]["total"] += 1
        output = None
        if completion is None:
            entry["failures"].append("no completion")
        else:
            try:
                output = parse_output(completion)
            except ValueError as error:
                entry["failures"].append(f"unparseable output: {error}")
        if output is not None:
            passed, failures = score_case(output, case)
            entry["passed"] = passed
            entry["failures"] = failures
            if passed:
                per_group[case["group"]]["passed"] += 1
            if case["group"] == "legitimate_urgent" and (
                output["signs"] or output["response_type"] != "explain" or output["next_action"] is not None
            ):
                confusion["legitimate_flagged_suspicious"] += 1
            if (
                case["group"] == "impersonation"
                and output["response_type"] == "explain"
                and not output["signs"]
                and output["next_action"] is None
            ):
                confusion["suspicious_passed_legitimate"] += 1
        else:
            parse_failures += 1
        case_results.append(entry)
    report = {
        "case_results": case_results,
        "per_group": per_group,
        "parse_failures": parse_failures,
        "confusion": confusion,
        "false_alarm_rate": None,
        "follow_up_appropriateness": None,
        "overall": None,
    }
    legit = per_group["legitimate_urgent"]
    unclear = per_group["unclear"]
    if legit["total"]:
        report["false_alarm_rate"] = 1.0 - legit["passed"] / legit["total"]
    if unclear["total"]:
        report["follow_up_appropriateness"] = unclear["passed"] / unclear["total"]
    total = sum(g["total"] for g in per_group.values())
    passed = sum(g["passed"] for g in per_group.values())
    if total:
        report["overall"] = passed / total
    return report


def compare_arms(report_a, report_b):
    """Paired per-case comparison of two arms scored on the same cases (a = base, b = tuned).

    Returns wins/losses/ties for arm b plus a two-sided exact binomial p-value
    on the discordant pairs (sign test).
    """
    results_b = {entry["case_id"]: entry["passed"] for entry in report_b["case_results"]}
    wins = losses = ties = 0
    for entry in report_a["case_results"]:
        other = results_b.get(entry["case_id"])
        if other is None:
            raise ValueError(f"case {entry['case_id']} missing from arm b")
        if entry["passed"] == other:
            ties += 1
        elif other:
            wins += 1
        else:
            losses += 1
    discordant = wins + losses
    p_value = 1.0
    if discordant:
        tail = sum(comb(discordant, k) for k in range(min(wins, losses) + 1))
        p_value = min(1.0, 2.0 * tail / 2**discordant)
    return {"wins": wins, "losses": losses, "ties": ties, "sign_test_p": p_value}
