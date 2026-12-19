"""Post-level observation, edit comparison and preference training contracts."""

import math

import pytest

from halo.data.jsonl import write_jsonl
from halo.data.pipeline.preference_pairs import aligned_preference_rows
from halo.data.scoring import Observation, PostScores, score_posts


def test_score_source_is_data():
    response = {"post": "Why?", "written_text": "Because."}
    direct = {**response, "dataset": "reviews", "worker": "one", "score_source": -0.5}
    field = {**response, "dataset": "articles", "worker": "two", "score_source": "rating", "rating": -0.5, "score": 9}
    expected = {"Why?": Observation("Because.", -0.5)}
    assert score_posts([direct]) == expected
    assert score_posts([field]) == expected
    assert score_posts([{**field, "worker": "another"}]) == expected


def test_supporting_rows_count_once_per_post():
    row = {"post": "first", "written_text": "same text", "score": 0}
    rows = [row, {**row, "worker": "other"}, {**row, "post": "second", "score": 1}]
    assert score_posts(iter(rows)) == {"first": Observation("same text", 0), "second": Observation("same text", 1)}


@pytest.mark.parametrize("change", [{"written_text": "different"}, {"score": 1}])
def test_conflicting_observations_are_not_order_dependent(change):
    row = {"post": "prompt", "written_text": "response", "score": 0}
    with pytest.raises(ValueError, match="Conflicting"):
        score_posts([row, {**row, **change}])


@pytest.mark.parametrize("value", [math.inf, math.nan, None, True])
def test_invalid_score(value):
    with pytest.raises(ValueError, match="finite"):
        score_posts([{"post": "prompt", "written_text": "response", "score": value}])


def test_edit_comparison_ignores_control_and_has_no_margin():
    higher = math.nextafter(1.0, math.inf)
    assert PostScores(higher, 1, seed=100).winner == "latent"
    assert PostScores(1, higher).winner == "factor"
    assert PostScores(1, 1, seed=-2).winner == "tie"


def test_training_pairs_match_by_post_and_skip_ties(tmp_path):
    left, right = tmp_path / "left.jsonl", tmp_path / "right.jsonl"
    row = {"post": "prompt", "written_text": "less useful", "score": 1}
    tie = {**row, "post": "other"}
    write_jsonl(left, [row, row, tie])
    write_jsonl(right, [{**tie, "written_text": "also fine"}, {**row, "written_text": "more useful", "score": 2}])
    (pair,) = aligned_preference_rows(left, right, "any")
    assert pair["chosen_messages"] == [
        {"role": "user", "content": "prompt"},
        {"role": "assistant", "content": "more useful"},
    ]
    assert pair["rejected_messages"][-1]["content"] == "less useful"
    assert aligned_preference_rows(right, left, "other") == [pair]
    write_jsonl(right, [tie])
    with pytest.raises(ValueError, match="same posts"):
        aligned_preference_rows(left, right, "any")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
