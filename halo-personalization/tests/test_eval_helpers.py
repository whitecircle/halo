"""CPU-safe helpers for four-way summaries and residual report shaping."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

from halo_pers.eval.four_way import four_way_verdict, summarize_arm, summarize_four_way  # noqa: E402
from halo_pers.wsp.residual import energy_gate, residual_gate_fields  # noqa: E402


def _rows(preferred: float, n: int = 4) -> list[dict]:
    hit = int(round(preferred * n))
    out = []
    for i in range(n):
        out.append(
            {
                "preferred": int(i < hit),
                "feasible": 1,
                "lora_score": 0.5,
                "invalid": 0,
            }
        )
    return out


def test_summarize_arm_rates():
    summary = summarize_arm("candidate", _rows(0.75))
    assert summary["arm"] == "candidate"
    assert summary["n"] == 4
    assert summary["preferred"] == 0.75
    assert summary["feasible"] == 1.0
    assert summary["invalid"] == 0.0


def test_summarize_four_way_ok():
    graded = {
        "baseline": _rows(0.0),
        "placebo": _rows(0.25),
        "candidate": _rows(1.0),
        "random": _rows(0.0),
    }
    report = summarize_four_way(graded)
    assert report["verdict"]["ok"] is True
    assert report["summaries"]["candidate"]["preferred"] == 1.0


def test_four_way_verdict_requires_placebo_and_random():
    summaries = {
        "baseline": {"preferred": 0.0},
        "placebo": {"preferred": 0.9},
        "candidate": {"preferred": 0.5},
        "random": {"preferred": 0.1},
    }
    verdict = four_way_verdict(summaries)
    assert verdict["ok"] is False
    assert verdict["beats_placebo"] is False


def test_residual_gate_fields_and_energy_gate():
    payload = {
        "verdict": "likely",
        "kept_weighted": 0.75,
        "kept_weighted_at": {"16": 0.8},
        "delta_norm": 2.1,
        "gate": {"ok": True},
        "energy": {"kept_weighted_at": {"16": 0.8}},
        "adapter_out": "/tmp/residual",
        "rank": 8,
        "extra": "drop-me",
    }
    fields = residual_gate_fields(payload)
    assert "extra" not in fields
    assert fields["adapter_out"] == "/tmp/residual"
    assert energy_gate(fields, rank=16, min_kept=0.70)["ok"] is True
    assert energy_gate({"kept_weighted_at": {"16": 0.2}}, rank=16, min_kept=0.70)["ok"] is False


if __name__ == "__main__":
    test_summarize_arm_rates()
    test_summarize_four_way_ok()
    test_four_way_verdict_requires_placebo_and_random()
    test_residual_gate_fields_and_energy_gate()
