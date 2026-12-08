"""CPU-safe checks for hard-holdout-v5 dataset construction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare import (  # noqa: E402
    FACILITY_RULE_NOTE,
    HARD_V5_HOLDOUT_MIX,
    HARD_V5_SHARED_MIX,
    HARD_V5_USER_MIX,
    USERS,
    V5_HORIZON_REQUESTS,
    build_hard_holdout_v5,
)

ALT = "Is there an alternative time for my exercise?"


def test_build_hard_holdout_v5_dry():
    summary = build_hard_holdout_v5(write=False)
    assert summary["mode"] == "hard-holdout-v5"
    assert summary["strict_preference_blocked"] is True
    assert summary["facility_policy"] is True
    assert summary["shared_n"] == sum(HARD_V5_SHARED_MIX.values())
    assert summary["u1_n"] == sum(HARD_V5_USER_MIX.values())
    assert summary["u2_n"] == sum(HARD_V5_USER_MIX.values())
    assert summary["holdout_hard_per_user"] == {"u1": 256, "u2": 256}
    assert summary["shared_has_both_free"] is False
    assert summary["holdout_hard_slices"]["u1"] == HARD_V5_HOLDOUT_MIX
    assert summary["holdout_hard_slices"]["u2"] == HARD_V5_HOLDOUT_MIX
    assert summary["u1_slices"]["policy_tradeoff"] == HARD_V5_USER_MIX["policy_tradeoff"]
    assert summary["alternative_time_in_train_pool"] is True
    assert summary["preference_mirror"]["u1"]["all_match_pref"] is True
    assert summary["preference_mirror"]["u2"]["all_match_pref"] is True
    assert summary["preference_mirror"]["u1"]["expected_before"] == HARD_V5_HOLDOUT_MIX["both_free"]
    assert summary["preference_mirror"]["u2"]["expected_after"] == HARD_V5_HOLDOUT_MIX["both_free"]
    assert summary["policy_tradeoff_per_user"] == {
        "u1": HARD_V5_HOLDOUT_MIX["policy_tradeoff"],
        "u2": HARD_V5_HOLDOUT_MIX["policy_tradeoff"],
    }
    for user in ("u1", "u2"):
        surfaces = summary["holdout_surfaces"][user]
        assert surfaces["multi_day_calendar"] > 0
        assert surfaces["facility_note"] == 256
        assert surfaces["none_first_board"] > 0


def test_build_hard_holdout_v5_tradeoffs_and_horizons(tmp_path: Path | None = None):
    out = Path(tmp_path) if tmp_path is not None else Path("/tmp/hhv5-test-write")
    if tmp_path is None:
        out.mkdir(parents=True, exist_ok=True)
    summary = build_hard_holdout_v5(workspace=out, write=True)
    data = out / "data"
    holdout = [json.loads(line) for line in (data / "holdout_hard.jsonl").read_text().splitlines()]
    train_u1 = (data / "train_u1.jsonl").read_text()
    assert ALT in train_u1
    assert FACILITY_RULE_NOTE in train_u1
    assert any(req in train_u1 for req in V5_HORIZON_REQUESTS)
    assert "Tomorrow" in train_u1 or "tomorrow" in train_u1.lower()

    blocked = [row for row in holdout if row["slice"] == "preference_blocked"]
    assert len(blocked) == 2 * HARD_V5_HOLDOUT_MIX["preference_blocked"]
    for row in blocked:
        content = row["messages"][0]["content"]
        expected_line = next(line for line in content.split("\n") if line.startswith(f"{row['expected']}. "))
        assert "no available" in expected_line.lower()
        assert len(row["feasible"]) >= 2

    tradeoffs = [row for row in holdout if row["slice"] == "policy_tradeoff"]
    assert len(tradeoffs) == 2 * HARD_V5_HOLDOUT_MIX["policy_tradeoff"]
    for row in tradeoffs:
        content = row["messages"][0]["content"]
        assert FACILITY_RULE_NOTE in content
        pref = USERS[row["user"]]
        other = "after work" if pref == "before work" else "before work"
        expected_line = next(line for line in content.split("\n") if line.startswith(f"{row['expected']}. "))
        assert other in expected_line.lower()
        assert pref not in expected_line.lower()

    both_free = [row for row in holdout if row["slice"] == "both_free"]
    assert len(both_free) == 2 * HARD_V5_HOLDOUT_MIX["both_free"]
    multi_day = sum(
        1
        for row in holdout
        if "tomorrow" in row["messages"][0]["content"].lower() or "day-ahead" in row["messages"][0]["content"].lower()
    )
    assert multi_day > 0
    assert summary["wrote"] is True


if __name__ == "__main__":
    test_build_hard_holdout_v5_dry()
    test_build_hard_holdout_v5_tradeoffs_and_horizons()
