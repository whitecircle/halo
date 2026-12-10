"""Validator for competition/submission.yaml: template keys only, types intact, final_review discipline.

Parses the manifest with a duplicate-key-rejecting loader, checks every key
against the template that ships at the branch's base commit, keeps unquoted
numbers numbers and lists lists, and refuses final_review: true without a
writeup. Exits non-zero with a list of failures.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

TEMPLATE = {
    "schema": int,
    "track": str,
    "partner_tracks": list,
    "title": str,
    "description": str,
    "base_commit": str,
    "run": dict,
    "result": dict,
    "optimization": dict,
    "finetune": dict,
    "partner": dict,
    "final_review": bool,
    "trajectories": list,
    "builds_on": list,
    "writeup": str,
    "artifacts": list,
    "agents": list,
    "notes": str,
    "limitations": str,
    "extra": dict,
}
SECTION_KEYS = {
    "run": {"command": str, "config": str, "gpus": int, "hardware": str, "minutes": (int, type(None))},
    "result": {
        "metric": str,
        "unit": str,
        "baseline": (int, float, type(None)),
        "value": (int, float, type(None)),
        "repeats": (int, type(None)),
        "seed": (int, type(None)),
        "conditions": str,
        "points": list,
    },
    "finetune": {
        "checkpoint": str,
        "recipe": str,
        "command": str,
        "dataset": str,
        "dataset_code": str,
        "generated_with": list,
        "eval_command": str,
        "eval_data": str,
        "post": str,
    },
    "partner": {"used": str, "url": str, "video": str},
}
HEX40 = set("0123456789abcdef")


def _reject_duplicate_keys(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


class StrictLoader(yaml.SafeLoader):
    pass


StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _reject_duplicate_keys)


def load_manifest(path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=StrictLoader)


def _check_types(manifest, failures):
    unknown_top = set(manifest) - set(TEMPLATE)
    if unknown_top:
        failures.append(f"top-level keys outside the template: {sorted(unknown_top)}")
    for key, expected in TEMPLATE.items():
        if key not in manifest:
            failures.append(f"missing top-level key: {key}")
            continue
        if expected is not bool and isinstance(manifest[key], bool):
            failures.append(f"{key}: a boolean where the template has no boolean")
            continue
        if expected is not int and isinstance(manifest[key], int) and expected is str:
            failures.append(f"{key}: a number where the template wants a string (quote it or leave it empty)")
            continue
        if not isinstance(manifest[key], expected):
            failures.append(f"{key}: expected {expected.__name__ if not isinstance(expected, tuple) else expected}")
    for section, keys in SECTION_KEYS.items():
        section_value = manifest.get(section, {})
        unknown = set(section_value) - set(keys)
        if unknown:
            failures.append(f"{section}: keys outside the template: {sorted(unknown)}")
        for key, expected in keys.items():
            if key not in section_value:
                continue
            value = section_value[key]
            if isinstance(expected, tuple):
                if not isinstance(value, expected):
                    failures.append(f"{section}.{key}: wrong type")
            elif isinstance(value, bool) or not isinstance(value, expected):
                failures.append(f"{section}.{key}: expected {expected.__name__}")


def validate_manifest(manifest, failures):
    _check_types(manifest, failures)
    base = manifest.get("base_commit", "")
    if not (len(base) == 40 and set(base) <= HEX40):
        failures.append(f"base_commit must be 40 lowercase hex characters, got {base!r}")
    if manifest.get("final_review") and not manifest.get("writeup"):
        failures.append("final_review: true requires a writeup address")
    if manifest.get("track", "").startswith("ft-") and manifest.get("run", {}).get("command") != manifest.get(
        "finetune", {}
    ).get("eval_command"):
        failures.append("run.command must equal finetune.eval_command on a post-training track")
    extra = manifest.get("extra", {})
    if any(not isinstance(value, str) for value in extra.values()):
        failures.append("extra: every value must be a quoted string")
    if (
        manifest.get("final_review")
        and manifest.get("track", "").startswith("ft-")
        and not manifest.get("result", {}).get("repeats")
    ):
        failures.append("result.repeats is required (at least 3 seeds) at final review")
    for platform in manifest.get("partner_tracks", []):
        if not isinstance(platform, str):
            failures.append("partner_tracks entries must be quoted strings")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().with_name("submission.yaml"))
    args = parser.parse_args(argv)
    failures = []
    try:
        manifest = load_manifest(args.manifest)
    except yaml.YAMLError as error:
        sys.stdout.write(f"YAML parse error: {error}\n")
        return 1
    validate_manifest(manifest, failures)
    for failure in failures:
        sys.stdout.write(f"{failure}\n")
    sys.stdout.write("OK\n" if not failures else f"{len(failures)} failures\n")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
