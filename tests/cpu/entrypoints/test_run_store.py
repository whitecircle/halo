"""Run storage and post-weighted scores."""

from __future__ import annotations

from pathlib import Path

import pytest

from halo.data.jsonl import write_jsonl
from halo.entrypoints.response_scores import record_scores
from halo.entrypoints.run_store import RunStore


def test_runs_and_results(tmp_path: Path):
    store = RunStore(tmp_path / "runs.sqlite")
    run = store.start_run("scores")
    assert run.status == "running"
    cases = tmp_path / "responses.jsonl"
    first = {"post": "one", "written_text": "first", "score": 2}
    write_jsonl(cases, [first, first, {"post": "two", "written_text": "second", "score": 8}])
    summary = record_scores(store, run.id, cases)
    assert summary == {"posts": 2, "mean_score": 5}
    store.finish_run(run.id, meta_update=summary)
    finished = store.get_run(run.id)
    assert finished.status == "completed"
    assert finished.meta == summary
    results = store.results(run.id, kind="post_score")
    assert [(r.case_id, r.payload["written_text"], r.metrics["score"]) for r in results] == [
        ("one", "first", 2),
        ("two", "second", 8),
    ]
    store.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
