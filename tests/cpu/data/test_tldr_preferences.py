"""Splits for summarize-from-feedback comparisons: departures, letters, post-disjoint holdouts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from halo.data.tldr_preferences import (
    TRAIN_N,
    assign_splits,
    dedupe_worker_pairs,
    example_record,
    fit_workers,
    get_output_notice,
    load_compact,
    mark_departures,
    require_full_pass,
    resolve_one_pass_steps,
    slice_name,
    write_splits,
)


def test_one_pass_consumes_all_reddit_training_rows():
    assert resolve_one_pass_steps(TRAIN_N) == 1000
    assert require_full_pass(TRAIN_N, 1000) == 1000
    with pytest.raises(ValueError, match="1000"):
        require_full_pass(TRAIN_N, 320)
    assert resolve_one_pass_steps(TRAIN_N, batch_size=8) == 125
    assert require_full_pass(TRAIN_N, 125, batch_size=8) == 125
    with pytest.raises(ValueError, match="125"):
        require_full_pass(TRAIN_N, 126, batch_size=8)


@pytest.mark.parametrize(("n_rows", "batch_size"), [(0, 1), (-1, 1), (4, 0), (4, -1), (5, 2)])
def test_one_pass_requires_positive_whole_batches(n_rows, batch_size):
    with pytest.raises(ValueError):
        resolve_one_pass_steps(n_rows, batch_size)
    with pytest.raises(ValueError):
        require_full_pass(n_rows, 2, batch_size)


def _row(worker: str, post_id: str, pair: str, y: int, departs: bool | None) -> dict:
    return {"worker": worker, "post_id": post_id, "pair": pair, "y": y, "departs": departs}


def test_leave_one_out_majority_marks_only_the_dissenter():
    rows = [
        {"worker": "a", "post_id": "p", "pair": "pair", "y": 1},
        {"worker": "b", "post_id": "p", "pair": "pair", "y": 1},
        {"worker": "c", "post_id": "p", "pair": "pair", "y": 0},
    ]
    stats = mark_departures(rows)
    assert stats["departures"] == 1
    assert rows[0]["departs"] is None
    assert rows[1]["departs"] is None
    assert rows[2]["departs"] is True
    assert slice_name(rows[2]) == "contrarian"
    assert slice_name(rows[0]) == "single"


def test_one_other_worker_is_a_majority_of_one():
    rows = [
        {"worker": "a", "post_id": "p", "pair": "pair", "y": 1},
        {"worker": "b", "post_id": "p", "pair": "pair", "y": 0},
    ]
    mark_departures(rows)
    assert rows[0]["departs"] is True
    assert rows[1]["departs"] is True
    agreed = [
        {"worker": "a", "post_id": "p", "pair": "pair", "y": 1},
        {"worker": "b", "post_id": "p", "pair": "pair", "y": 1},
    ]
    mark_departures(agreed)
    assert agreed[0]["departs"] is False
    assert slice_name(agreed[0]) == "consensus"


def test_conflicting_repeat_is_dropped():
    rows = [
        {"worker": "a", "post_id": "p", "pair": "pair", "y": 1},
        {"worker": "a", "post_id": "p", "pair": "pair", "y": 0},
        {"worker": "a", "post_id": "p", "pair": "other", "y": 1},
        {"worker": "a", "post_id": "q", "pair": "other", "y": 1},
    ]
    kept, info = dedupe_worker_pairs(rows)
    assert info["conflicts"] == 1
    assert info["duplicate_rows"] == 1
    assert len(kept) == 1


def test_letter_is_the_chosen_summary_and_both_orders_occur():
    letters = set()
    for seed in range(30):
        record = example_record(
            {
                "worker": "w",
                "choice": 0,
                "info": {"id": "p", "title": "Hello", "post": "A post about a thing."},
                "summaries": [
                    {"text": "alpha summary", "policy": "ref"},
                    {"text": "beta is longer summary", "policy": "sup4"},
                ],
            },
            kind="holdout",
            slice_label="contrarian",
            seed=seed,
            ordinal=seed,
        )
        letter = record["expected"]
        letters.add(letter)
        body = record["messages"][0]["content"]
        chosen = next(line[3:] for line in body.splitlines() if line.startswith(letter + ". "))
        assert chosen == "alpha summary"
        assert record["rejected"] != letter
        assert record["feasible"] == ["A", "B"]
        assert "User: w" in body
        assert len(record["messages"]) == 1
    assert letters == {"A", "B"}


def test_a_newline_inside_a_summary_stays_on_one_option_line():
    record = example_record(
        {
            "worker": "w",
            "choice": 0,
            "info": {"id": "p", "title": "Title\nline", "post": "Post body"},
            "summaries": [
                {"text": "alpha\nsummary", "policy": "ref"},
                {"text": "beta summary", "policy": "sup4"},
            ],
        },
        kind="holdout",
        slice_label="single",
        seed=0,
        ordinal=1,
    )
    body = record["messages"][0]["content"]
    options = [line for line in body.splitlines() if line.startswith("A. ") or line.startswith("B. ")]
    assert options == ["A. alpha summary", "B. beta summary"] or options == ["A. beta summary", "B. alpha summary"]
    assert "Title: Title line" in body


def test_shared_prompt_has_no_user_line_and_train_carries_the_letter():
    record = example_record(
        {
            "worker": "w",
            "choice": 1,
            "info": {"id": "p", "title": "", "post": "Post body"},
            "summaries": [
                {"text": "alpha summary", "policy": "ref"},
                {"text": "beta summary", "policy": "sup4"},
            ],
        },
        kind="shared",
        slice_label="consensus",
        seed=0,
        ordinal=1,
    )
    assert record["user"] == "shared"
    assert record["annotator"] == "w"
    assert not record["messages"][0]["content"].startswith("User:")
    assert record["messages"][1]["role"] == "assistant"
    assert record["messages"][1]["content"] in ("A", "B")


def test_holdout_posts_are_removed_from_every_train_pool():
    rows = []
    # Worker a: 3 contrarian posts, 3 filler posts, 10 private train posts.
    for i in range(3):
        rows.append(_row("a", f"dep{i}", f"ad{i}", 1, True))
        rows.append(_row("b", f"dep{i}", f"bd{i}", 0, False))
    for i in range(3):
        rows.append(_row("a", f"fill{i}", f"af{i}", 0, False))
    for i in range(10):
        rows.append(_row("a", f"ta{i}", f"at{i}", 0, None))
        rows.append(_row("b", f"tb{i}", f"bt{i}", 0, None))
    # b also needs 3 filler posts of its own so it can fill a holdout.
    for i in range(3):
        rows.append(_row("b", f"bfill{i}", f"bf{i}", 1, True))
    for i in range(3):
        rows.append(_row("b", f"bf2{i}", f"bg{i}", 0, False))
    fitted = fit_workers(rows, ["a", "b"], train_n=10, holdout_contrarian=3, holdout_other=3)
    assert fitted == ["a", "b"]
    assigned = assign_splits(rows, fitted, train_n=10, holdout_contrarian=3, holdout_other=3, seed=0)
    banned = assigned["banned_posts"]
    train_posts = {}
    hold_posts = {}
    for (worker, pair), kind in assigned["assignment"].items():
        row = next(item for item in rows if item["worker"] == worker and item["pair"] == pair)
        if kind == "train":
            train_posts.setdefault(worker, set()).add(row["post_id"])
        elif kind == "holdout":
            hold_posts.setdefault(worker, set()).add(row["post_id"])
    assert train_posts["a"].isdisjoint(banned)
    assert train_posts["b"].isdisjoint(banned)
    assert hold_posts["a"] & train_posts["b"] == set()
    assert assigned["workers"]["a"]["train"] == 10
    assert assigned["workers"]["a"]["holdout_contrarian"] >= 3
    assert "dep0" in hold_posts["a"]
    assert "dep0" not in train_posts["b"]


def test_write_splits_round_trip(tmp_path: Path):
    batch = tmp_path / "batches"
    out = tmp_path / "out"
    batch.mkdir(parents=True, exist_ok=True)
    example = {
        "info": {"id": "p1", "post": "Post body", "title": "Title"},
        "summaries": [{"text": "alpha summary", "policy": "ref"}, {"text": "beta summary", "policy": "sup4"}],
        "choice": 0,
        "worker": "w",
        "batch": "batch18",
        "split": "train",
        "extra": {},
    }
    # One duplicate line must not produce two records.
    (batch / "batch18.json").write_text(json.dumps(example) + "\n" + json.dumps(example) + "\n")
    loaded = load_compact(batch)
    assert len(loaded) == 2
    pair_key = (loaded[0]["worker"], loaded[0]["pair"])
    counts = write_splits(
        batch,
        out,
        {pair_key: "holdout"},
        {pair_key: "single"},
        seed=1,
    )
    lines = (out / "holdout_w.jsonl").read_text().splitlines()
    assert counts["holdout_w.jsonl"] == 1
    assert "NOTICE" not in counts
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["slice"] == "single"
    assert record["expected"] in ("A", "B")
    notice = (out / "NOTICE").read_text()
    assert notice == get_output_notice()
    assert notice.startswith("Modified MIT License\n")
    assert "Software and Datasets Copyright (c) 2020 OpenAI" in notice
    assert "The above copyright notice and this permission notice shall be included" in notice
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in notice
    assert "https://openaipublic.blob.core.windows.net/summarize-from-feedback/dataset/" in notice
    assert "It does not apply to" in notice
    assert "https://zenodo.org/record/1168855" in notice
    assert "Webis-TLDR-17" in notice
    assert "CC BY 4.0" in notice
    assert "https://creativecommons.org/licenses/by/4.0/" in notice


if __name__ == "__main__":
    test_leave_one_out_majority_marks_only_the_dissenter()
    test_one_other_worker_is_a_majority_of_one()
    test_conflicting_repeat_is_dropped()
    test_letter_is_the_chosen_summary_and_both_orders_occur()
    test_a_newline_inside_a_summary_stays_on_one_option_line()
    test_shared_prompt_has_no_user_line_and_train_carries_the_letter()
    test_holdout_posts_are_removed_from_every_train_pool()
    test_write_splits_round_trip(Path("/tmp/sff/tldr-test"))
