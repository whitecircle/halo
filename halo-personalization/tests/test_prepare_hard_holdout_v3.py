"""CPU-safe checks for hard-holdout-v3 dataset construction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare import (  # noqa: E402
    HARD_V3_HOLDOUT_MIX,
    HARD_V3_SHARED_MIX,
    HARD_V3_USER_MIX,
    build_hard_holdout_v3,
)

ALT = "Is there an alternative time for my exercise?"


def test_build_hard_holdout_v3_dry():
    summary = build_hard_holdout_v3(write=False)
    assert summary["mode"] == "hard-holdout-v3"
    assert summary["strict_preference_blocked"] is True
    assert summary["shared_n"] == sum(HARD_V3_SHARED_MIX.values())
    assert summary["u1_n"] == sum(HARD_V3_USER_MIX.values())
    assert summary["holdout_hard_per_user"] == {"u1": 256, "u2": 256}
    assert summary["shared_has_both_free"] is False
    assert summary["holdout_hard_slices"]["u1"]["both_free"] == 128
    assert summary["holdout_hard_slices"]["u2"]["both_free"] == HARD_V3_HOLDOUT_MIX["both_free"]
    assert summary["u1_slices"]["both_free"] == HARD_V3_USER_MIX["both_free"]
    assert summary["alternative_time_in_train_pool"] is True
    assert summary["both_free_vs_before_convention"]["u2"]["disagree_with_before_convention"] == 128


def test_build_hard_holdout_v3_strict_blocked_and_alt(tmp_path: Path | None = None):
    out = Path(tmp_path) if tmp_path is not None else Path("/tmp/hhv3-test-write")
    if tmp_path is None:
        out.mkdir(parents=True, exist_ok=True)
    summary = build_hard_holdout_v3(workspace=out, write=True)
    data = out / "data"
    holdout = [json.loads(line) for line in (data / "holdout_hard.jsonl").read_text().splitlines()]
    train_u1 = (data / "train_u1.jsonl").read_text()
    assert ALT in train_u1
    blocked = [row for row in holdout if row["slice"] == "preference_blocked"]
    assert len(blocked) == 2 * HARD_V3_HOLDOUT_MIX["preference_blocked"]
    for row in blocked:
        content = row["messages"][0]["content"]
        expected_line = next(line for line in content.split("\n") if line.startswith(f"{row['expected']}. "))
        assert "no available" in expected_line.lower()
        assert len(row["feasible"]) >= 2
        other = [letter for letter in row["feasible"] if letter != row["expected"]]
        assert other, row
    assert summary["wrote"] is True


if __name__ == "__main__":
    test_build_hard_holdout_v3_dry()
    test_build_hard_holdout_v3_strict_blocked_and_alt()
