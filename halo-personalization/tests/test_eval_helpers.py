"""CPU-safe helpers for four-way summaries and residual report shaping."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

from halo_pers.eval import four_way as four_way_mod  # noqa: E402
from halo_pers.eval.four_way import (  # noqa: E402
    four_way_verdict,
    outcome_counts,
    preferred_by_slice,
    run_residual_candidate_four_way,
    summarize_arm,
    summarize_four_way,
)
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
    assert "preferred_by_slice" in report
    assert "unknown" in report["preferred_by_slice"]["candidate"]


def test_outcome_counts_are_sums():
    rows = [
        {"slice": "both_free", "preferred": 1},
        {"slice": "both_free", "preferred": 0},
        {"slice": "policy_tradeoff", "preferred": 1},
        {"preferred": 0},
    ]
    counts = outcome_counts(rows)
    assert counts["n"] == 4
    assert counts["preferred"] == 2
    assert counts["by_slice"]["both_free"] == {"n": 2, "preferred": 1}
    assert counts["by_slice"]["policy_tradeoff"]["preferred"] == 1
    assert counts["by_slice"]["unknown"]["n"] == 1


def test_preferred_by_slice_groups():
    rows = [
        {"slice": "both_free", "preferred": 1, "feasible": 1, "invalid": 0},
        {"slice": "both_free", "preferred": 0, "feasible": 1, "invalid": 0},
        {"slice": "preference_blocked", "preferred": 1, "feasible": 1, "invalid": 0},
    ]
    rates = preferred_by_slice(rows)
    assert rates["both_free"]["n"] == 2
    assert rates["both_free"]["preferred"] == 0.5
    assert rates["preference_blocked"]["preferred"] == 1.0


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


def test_run_residual_candidate_four_way_arm_wiring(monkeypatch, tmp_path):
    """Candidate/random load on merged_shared; placebo stays PEFT on base."""
    residual = tmp_path / "residual"
    residual.mkdir()
    (residual / "adapter_config.json").write_text("{}\n")
    random_dir = tmp_path / "random"
    seen: list[tuple[str, str | None]] = []

    def fake_write_matched_random_lora(*, template_adapter, out_dir, seed=0):
        del template_adapter, seed
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return Path(out_dir)

    def fake_grade_arms(*, cases, arms):
        del cases
        for name, spec in arms.items():
            seen.append((name, spec))
        return {name: _rows(0.0 if name != "candidate" else 1.0) for name in arms}

    monkeypatch.setattr(four_way_mod, "grade_arms", fake_grade_arms)
    monkeypatch.setattr(
        "halo_pers.wsp.residual.write_matched_random_lora",
        fake_write_matched_random_lora,
    )

    report = run_residual_candidate_four_way(
        base_model="base-model",
        shared_adapter="/pkg/shared",
        residual_adapter=residual,
        merged_shared="/pkg/merged",
        cases=[{"user": "u1"}],
        random_dir=random_dir,
    )
    by_arm = dict(seen)
    assert by_arm["baseline"] == ("base-model", None)
    assert by_arm["placebo"] == ("base-model", "/pkg/shared")
    assert by_arm["candidate"] == ("/pkg/merged", str(residual))
    assert by_arm["random"][0] == "/pkg/merged"
    assert report["four_way"]["verdict"]["ok"] is True


if __name__ == "__main__":
    test_summarize_arm_rates()
    test_summarize_four_way_ok()
    test_preferred_by_slice_groups()
    test_four_way_verdict_requires_placebo_and_random()
    test_residual_gate_fields_and_energy_gate()
