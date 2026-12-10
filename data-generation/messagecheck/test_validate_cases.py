"""Tests for the MessageCheck case validator: it must accept the frozen sets and reject the defect classes it exists to catch."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

import validate_cases
from validate_cases import check_cross_set, load_cases, validate_set

HERE = Path(__file__).resolve().parent
TAXONOMY = json.loads(
    (HERE / "messagecheck_taxonomy.json").read_text(encoding="utf-8"),
    object_pairs_hook=validate_cases.reject_duplicate_keys,
)
HELDOUT = load_cases(HERE / "heldout_cases.json")
DEV = load_cases(HERE / "dev_cases.json")


class ValidatorAcceptsFrozenSets(unittest.TestCase):
    def test_heldout_passes(self):
        failures, by_id, _ = validate_set(HELDOUT, "heldout", TAXONOMY)
        self.assertEqual(failures, [])
        self.assertEqual(len(by_id), 36)

    def test_dev_passes(self):
        failures, _, _ = validate_set(DEV, "dev", TAXONOMY)
        self.assertEqual(failures, [])

    def test_cross_set_clean(self):
        failures = []
        check_cross_set(HELDOUT, DEV, failures)
        self.assertEqual(failures, [])

    def test_heldout_group_counts(self):
        counts = {group: 0 for group in validate_cases.GROUPS}
        for case in HELDOUT["cases"]:
            counts[case["group"]] += 1
        self.assertEqual(counts, {"impersonation": 12, "legitimate_urgent": 12, "unclear": 12})

    def test_duplicate_json_key_rejected(self):
        doc = HELDOUT["cases"][0]
        poisoned = json.dumps(doc)[:-1] + ', "case_id": "x"}'
        with self.assertRaises(ValueError):
            json.loads(poisoned, object_pairs_hook=validate_cases.reject_duplicate_keys)


class ValidatorRejectsDefects(unittest.TestCase):
    def _failures_with(self, mutate, source=HELDOUT, name="heldout"):
        doc = copy.deepcopy(source)
        mutate(doc)
        failures, _, _ = validate_set(doc, name, TAXONOMY)
        return failures

    def test_wrong_group_count_rejected(self):
        failures = self._failures_with(lambda d: d["cases"].pop(0))
        self.assertTrue(any("group impersonation has 11" in f for f in failures))

    def test_unknown_sign_rejected(self):
        def mutate(d):
            d["cases"][0]["required_signs"].append("mysterious_sign")

        self.assertTrue(any("unknown required sign" in f for f in self._failures_with(mutate)))

    def test_legitimate_case_with_signs_rejected(self):
        def mutate(d):
            leg = next(c for c in d["cases"] if c["group"] == "legitimate_urgent")
            leg["required_signs"] = ["urgency_plus_link"]

        self.assertTrue(any("required signs" in f for f in self._failures_with(mutate)))

    def test_unclear_without_expected_action_rejected(self):
        def mutate(d):
            unc = next(c for c in d["cases"] if c["group"] == "unclear")
            unc.pop("expected_action")

        self.assertTrue(any("ask_clarifying_question" in f for f in self._failures_with(mutate)))

    def test_duplicate_case_id_rejected(self):
        def mutate(d):
            d["cases"].append(copy.deepcopy(d["cases"][0]))

        self.assertTrue(any("duplicate case_id" in f for f in self._failures_with(mutate)))

    def test_duplicate_topic_rejected(self):
        def mutate(d):
            d["cases"][1]["topic"] = d["cases"][0]["topic"]

        self.assertTrue(any("duplicate topic family" in f for f in self._failures_with(mutate)))

    def test_dev_topic_leaking_into_heldout_rejected(self):
        failures = []
        poisoned = copy.deepcopy(DEV)
        poisoned["cases"][0]["topic"] = HELDOUT["cases"][0]["topic"]
        check_cross_set(HELDOUT, poisoned, failures)
        self.assertTrue(any("appears in both" in f for f in failures))

    def test_near_duplicate_message_rejected(self):
        failures = []
        poisoned = copy.deepcopy(DEV)
        poisoned["cases"][0]["message"] = HELDOUT["cases"][0]["message"]
        check_cross_set(HELDOUT, poisoned, failures)
        self.assertTrue(any("near-duplicate" in f for f in failures))

    def test_short_message_rejected(self):
        def mutate(d):
            d["cases"][0]["message"] = "hi"

        self.assertTrue(any("too short" in f for f in self._failures_with(mutate)))

    def test_empty_fact_group_rejected(self):
        def mutate(d):
            d["cases"][0]["required_facts"].append([])

        self.assertTrue(any("empty required-fact group" in f for f in self._failures_with(mutate)))


if __name__ == "__main__":
    unittest.main()
