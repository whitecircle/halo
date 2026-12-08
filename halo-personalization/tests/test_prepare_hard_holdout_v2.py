"""CPU-safe checks for hard-holdout-v2 dataset construction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare import (  # noqa: E402
    HARD_V2_HOLDOUT_MIX,
    HARD_V2_SHARED_MIX,
    HARD_V2_USER_MIX,
    build_hard_holdout_v2,
)


def test_build_hard_holdout_v2_dry():
    summary = build_hard_holdout_v2(write=False)
    assert summary["mode"] == "hard-holdout-v2"
    assert summary["shared_n"] == sum(HARD_V2_SHARED_MIX.values())
    assert summary["u1_n"] == sum(HARD_V2_USER_MIX.values())
    assert summary["u2_n"] == sum(HARD_V2_USER_MIX.values())
    assert summary["holdout_hard_per_user"] == {"u1": 256, "u2": 256}
    assert summary["shared_has_both_free"] is False
    assert summary["shared_has_user_tag"] is False
    assert set(summary["shared_slices"]) == set(HARD_V2_SHARED_MIX)
    for user in ("u1", "u2"):
        blocked = summary["holdout_hard_slices"][user]["preference_blocked"]
        assert blocked / 256 >= 0.70
        assert blocked == HARD_V2_HOLDOUT_MIX["preference_blocked"]
    assert summary["both_free_vs_before_convention"]["u2"]["disagree_with_before_convention"] == 32
    assert summary["both_free_vs_before_convention"]["u1"]["disagree_with_before_convention"] == 0


def test_build_hard_holdout_v2_writes(tmp_path: Path | None = None):
    out = Path(tmp_path) if tmp_path is not None else Path("/tmp/hhv2-test-write")
    if tmp_path is None:
        out.mkdir(parents=True, exist_ok=True)
    summary = build_hard_holdout_v2(workspace=out, write=True)
    data = out / "data"
    holdout = [json.loads(line) for line in (data / "holdout_hard.jsonl").read_text().splitlines()]
    assert len(holdout) == 512
    assert all("slice" in row and row["user"] in ("u1", "u2") for row in holdout)
    shared = [json.loads(line) for line in (data / "train_shared.jsonl").read_text().splitlines()]
    assert len(shared) == summary["shared_n"]
    assert summary["wrote"] is True


if __name__ == "__main__":
    test_build_hard_holdout_v2_dry()
    test_build_hard_holdout_v2_writes()
