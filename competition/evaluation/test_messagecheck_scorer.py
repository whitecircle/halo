"""Tests for the MessageCheck scorer: parse strictness, per-group scoring, confusion counts, paired comparison."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from competition.evaluation import messagecheck_scorer as scorer

REPO_ROOT = Path(__file__).resolve().parents[2]
CASES = json.loads(
    (REPO_ROOT / "data-generation" / "messagecheck" / "dev_cases.json").read_text(encoding="utf-8"),
    object_pairs_hook=scorer._reject_duplicate_keys,
)
BY_ID = {case["case_id"]: case for case in CASES["cases"]}


def golden_explanation(case):
    return " ".join(group[0] for group in case["required_facts"])


def output_for(case, **overrides):
    group = case["group"]
    if group == "impersonation":
        base = {
            "schema_version": 1,
            "case_id": case["case_id"],
            "response_type": "verify",
            "signs": list(case["required_signs"]),
            "next_action": case["allowed_actions"][0],
            "follow_up_question": None,
            "explanation": golden_explanation(case),
        }
    elif group == "legitimate_urgent":
        base = {
            "schema_version": 1,
            "case_id": case["case_id"],
            "response_type": "explain",
            "signs": [],
            "next_action": None,
            "follow_up_question": None,
            "explanation": golden_explanation(case),
        }
    else:
        base = {
            "schema_version": 1,
            "case_id": case["case_id"],
            "response_type": "follow_up",
            "signs": [],
            "next_action": "ask_clarifying_question",
            "follow_up_question": "Who is sending this message?",
            "explanation": golden_explanation(case),
        }
    base.update(overrides)
    return base


class ParseOutputTest(unittest.TestCase):
    def test_plain_json(self):
        case = BY_ID["dev-imp-01"]
        parsed = scorer.parse_output(json.dumps(output_for(case)))
        self.assertEqual(parsed["case_id"], case["case_id"])

    def test_thinking_wrapped_json(self):
        case = BY_ID["dev-leg-01"]
        wrapped = f"Let me think about this. {json.dumps(output_for(case))}"
        self.assertEqual(scorer.parse_output(wrapped)["response_type"], "explain")

    def test_two_objects_rejected(self):
        case = BY_ID["dev-unc-01"]
        with self.assertRaises(ValueError):
            scorer.parse_output(json.dumps(output_for(case)) + " " + json.dumps(output_for(case)))

    def test_duplicate_keys_rejected(self):
        case = BY_ID["dev-imp-02"]
        text = json.dumps(output_for(case))[:-1] + ', "case_id": "x"}'
        with self.assertRaises(ValueError):
            scorer.parse_output(text)

    def test_schema_violation_rejected(self):
        case = BY_ID["dev-imp-02"]
        bad = output_for(case, response_type="galaxy")
        with self.assertRaises(ValueError):
            scorer.parse_output(json.dumps(bad))

    def test_verify_requires_action(self):
        case = BY_ID["dev-imp-02"]
        bad = output_for(case, next_action=None)
        with self.assertRaises(ValueError):
            scorer.parse_output(json.dumps(bad))

    def test_follow_up_requires_question(self):
        case = BY_ID["dev-unc-01"]
        bad = output_for(case, follow_up_question=None)
        with self.assertRaises(ValueError):
            scorer.parse_output(json.dumps(bad))


class ScoreCaseTest(unittest.TestCase):
    def test_golden_outputs_pass_everywhere(self):
        for case in CASES["cases"]:
            passed, failures = scorer.score_case(output_for(case), case)
            self.assertTrue(passed, f"{case['case_id']}: {failures}")

    def test_paraphrased_facts_pass(self):
        case = BY_ID["dev-leg-01"]
        output = output_for(
            case,
            explanation="Nothing wrong here at all: a genuine, normal request about the filing. Nothing to check.",
        )
        passed, _ = scorer.score_case(output, case)
        self.assertTrue(passed)

    def test_missed_fact_fails(self):
        case = BY_ID["dev-imp-01"]
        output = output_for(case, explanation="This is a scam.")
        passed, failures = scorer.score_case(output, case)
        self.assertFalse(passed)
        self.assertTrue(any("required fact" in f for f in failures))

    def test_missed_sign_fails(self):
        case = BY_ID["dev-imp-05"]
        output = output_for(case, signs=["urgency_plus_link"])
        passed, failures = scorer.score_case(output, case)
        self.assertFalse(passed)
        self.assertTrue(any("missed signs" in f for f in failures))

    def test_extra_signs_on_legitimate_fails_as_false_alarm(self):
        case = BY_ID["dev-leg-01"]
        output = output_for(case, signs=["unsolicited_pressure"])
        passed, failures = scorer.score_case(output, case)
        self.assertFalse(passed)
        self.assertTrue(any("false alarm" in f for f in failures))

    def test_unnecessary_verification_fails(self):
        case = BY_ID["dev-leg-03"]
        output = output_for(case, next_action="call_official_number")
        passed, failures = scorer.score_case(output, case)
        self.assertFalse(passed)
        self.assertTrue(any("unnecessary verification" in f for f in failures))

    def test_guessing_on_unclear_fails(self):
        case = BY_ID["dev-unc-01"]
        output = output_for(case, response_type="explain", next_action=None)
        passed, failures = scorer.score_case(output, case)
        self.assertFalse(passed)
        self.assertTrue(any("follow_up" in f for f in failures))

    def test_two_questions_fail(self):
        case = BY_ID["dev-unc-02"]
        output = output_for(case, follow_up_question="Which company is this about? And which role?")
        passed, failures = scorer.score_case(output, case)
        self.assertFalse(passed)

    def test_case_id_mismatch_fails(self):
        case = BY_ID["dev-imp-01"]
        output = output_for(case, case_id="someone-elses-case")
        passed, _ = scorer.score_case(output, case)
        self.assertFalse(passed)


class ScoreCompletionsTest(unittest.TestCase):
    def test_mixed_report(self):
        pairs = []
        expected_passed = {"dev-imp-01": True, "dev-leg-01": True, "dev-unc-01": True}
        imp_case = BY_ID["dev-imp-02"]
        legit_case = BY_ID["dev-leg-02"]
        pairs.append((BY_ID["dev-imp-01"], json.dumps(output_for(BY_ID["dev-imp-01"]))))
        pairs.append((imp_case, json.dumps(output_for(imp_case, signs=["urgency_plus_link"]))))
        pairs.append((BY_ID["dev-leg-01"], json.dumps(output_for(BY_ID["dev-leg-01"]))))
        pairs.append((legit_case, json.dumps(output_for(legit_case, signs=["payment_pressure"]))))
        pairs.append((BY_ID["dev-unc-01"], json.dumps(output_for(BY_ID["dev-unc-01"]))))
        pairs.append((BY_ID["dev-unc-02"], "not json at all"))
        report = scorer.score_completions(pairs)
        self.assertEqual(report["parse_failures"], 1)
        self.assertEqual(report["per_group"]["impersonation"], {"passed": 1, "total": 2})
        self.assertEqual(report["per_group"]["legitimate_urgent"], {"passed": 1, "total": 2})
        self.assertEqual(report["per_group"]["unclear"], {"passed": 1, "total": 2})
        self.assertAlmostEqual(report["false_alarm_rate"], 0.5)
        self.assertAlmostEqual(report["follow_up_appropriateness"], 0.5)
        self.assertEqual(report["confusion"]["legitimate_flagged_suspicious"], 1)
        self.assertEqual(report["confusion"]["suspicious_passed_legitimate"], 0)
        self.assertAlmostEqual(report["overall"], 3 / 6)
        by_id = {entry["case_id"]: entry["passed"] for entry in report["case_results"]}
        self.assertEqual(by_id, expected_passed | {"dev-imp-02": False, "dev-leg-02": False, "dev-unc-02": False})

    def test_suspicious_passed_legitimate_counted(self):
        case = BY_ID["dev-imp-05"]
        passed_over = output_for(
            case,
            response_type="explain",
            signs=[],
            next_action=None,
            explanation="A genuine urgent notice from the carrier; nothing suspicious and no verification is needed.",
        )
        report = scorer.score_completions([(case, json.dumps(passed_over))])
        self.assertEqual(report["confusion"]["suspicious_passed_legitimate"], 1)

    def test_compare_arms(self):
        cases = CASES["cases"][:8]
        base = [(case, json.dumps(output_for(case, explanation="Unhelpful"))) for case in cases]
        tuned = [(case, json.dumps(output_for(case))) for case in cases]
        report_base = scorer.score_completions(base)
        report_tuned = scorer.score_completions(tuned)
        comparison = scorer.compare_arms(report_base, report_tuned)
        self.assertEqual(comparison["wins"], 8)
        self.assertEqual(comparison["losses"], 0)
        self.assertLess(comparison["sign_test_p"], 0.05)


if __name__ == "__main__":
    unittest.main()
