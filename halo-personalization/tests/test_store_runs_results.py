"""Offline: runs/results round-trip and holdout-from-store."""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

from halo_pers.eval.lora_scores import holdout_from_run, record_adapter_predictions
from halo_pers.store.db import RunStore
from halo_pers.wsp.residual import energy_gate


def test_runs_and_results(tmp_path: Path | None = None):
    path = (tmp_path or Path("/tmp/halo_pers_store_test")) / "t.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    store = RunStore(path)
    run = store.start_run("lora_score", meta={"note": "unit"})
    assert run.status == "running"

    cases = [
        {
            "id": "t0",
            "user": "u1",
            "slice": "both_free",
            "expected": "B",
            "feasible": ["A", "B"],
            "messages": [{"role": "user", "content": "hi"}],
        }
    ]
    preds = {
        "A": [{"id": "t0", "answer": "A", "lora_score": 0.5, "preferred": 0, "feasible": 1}],
        "B": [{"id": "t0", "answer": "B", "lora_score": 1.0, "preferred": 1, "feasible": 1}],
        "C": [{"id": "t0", "answer": "C", "lora_score": 0.0, "preferred": 0, "feasible": 0}],
    }
    for a, rows in preds.items():
        record_adapter_predictions(store, run.id, adapter=a, graded_rows=rows)

    holdout = holdout_from_run(store, run.id, cases)
    assert len(holdout) == 1
    assert holdout[0]["gold_adapter"] == "B"
    assert holdout[0]["lora_scores"]["B"] == 1.0

    store.finish_run(run.id, meta_update={"n": 1})
    finished = store.get_run(run.id)
    assert finished.status == "completed"
    assert len(store.results(run.id, kind="holdout_case")) == 1
    store.close()
    print("OK store runs/results")


def test_energy_gate():
    # Per-matrix spectrum alone is not a gate input (Modal saw reason=missing).
    assert energy_gate({"model.layers.0.mlp.up_proj.weight": {"kept": 0.1}}).get("reason") == "missing"

    gate = energy_gate(
        {"kept_weighted_at": {"8": 0.85, "16": 0.87}, "verdict": "likely"},
        rank=16,
        min_kept=0.7,
    )
    assert gate["ok"] is True
    assert gate["kept"] == 0.87
    fail = energy_gate({"kept_weighted_at": {"16": 0.2}}, rank=16, min_kept=0.7)
    assert fail["ok"] is False
    print("OK energy gate")


if __name__ == "__main__":
    test_runs_and_results()
    test_energy_gate()
