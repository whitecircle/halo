"""Tests for the submission manifest validator: it must accept the in-progress manifest and reject the discipline violations."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import yaml

from competition.validate_submission import StrictLoader, load_manifest, validate_manifest

MANIFEST_PATH = Path(__file__).resolve().with_name("submission.yaml")


class ManifestValidatorTest(unittest.TestCase):
    def setUp(self):
        self.manifest = load_manifest(MANIFEST_PATH)

    def test_current_manifest_validates(self):
        failures = []
        validate_manifest(self.manifest, failures)
        self.assertEqual(failures, [])

    def test_duplicate_keys_rejected(self):
        text = MANIFEST_PATH.read_text(encoding="utf-8")
        poisoned = text.replace('track: "ft-inkling"', 'track: "ft-inkling"\ntrack: "ft-inkling"')
        with self.assertRaises(ValueError):
            load_manifest_of(poisoned)

    def test_final_review_requires_writeup(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["final_review"] = True
        failures = []
        validate_manifest(manifest, failures)
        self.assertTrue(any("writeup" in f for f in failures))

    def test_unknown_top_level_key_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["surprise_key"] = "no"
        failures = []
        validate_manifest(manifest, failures)
        self.assertTrue(any("surprise_key" in f for f in failures))

    def test_bad_base_commit_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["base_commit"] = "not-a-hash"
        failures = []
        validate_manifest(manifest, failures)
        self.assertTrue(any("base_commit" in f for f in failures))

    def test_run_command_must_equal_eval_command(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["finetune"]["eval_command"] = "python3 something_else.py"
        failures = []
        validate_manifest(manifest, failures)
        self.assertTrue(any("run.command" in f for f in failures))

    def test_quoted_number_in_result_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["result"]["baseline"] = "0.0"
        failures = []
        validate_manifest(manifest, failures)
        self.assertTrue(any("result.baseline" in f for f in failures))


def load_manifest_of(text):
    return yaml.load(text, Loader=StrictLoader)


if __name__ == "__main__":
    unittest.main()
