"""TL;DR scoring fixtures with supporting labels and repeated target comparisons."""

import pytest

from halo.data.tldr_scoring import PostScores, own_pick_score, score_posts, target_rows

_RMWR_ID = "RMwrIV50cNusBthNvLs1wSNdqFpQAg"
_ZZGC_ID = "ZzGCcAhvqF0HnKxNsUjtJFadcZdyZj"


@pytest.mark.parametrize("split", ["fresh", "contrarian-dev"])
def test_written_targets_exclude_same_post_support(split):
    rows = [
        {"post_id": "p", "worker": "KZL1qeRzHNYSfDAuOctL1iyVV8WC5N"},
        {"post_id": "p", "worker": _RMWR_ID},
        {"post_id": "p", "worker": "OKFDIsAZl6Qa0m9x26f5Ao4S0uc7Ca"},
    ]
    assert list(target_rows(split, rows)) == [rows[0], rows[2]]
    rewards = {"p": PostScores(1.0, 0.5, 0.0)}
    assert score_posts(split, rows, skywork=rewards) == rewards


@pytest.mark.parametrize("split", ["fresh", "contrarian-dev"])
def test_written_denominator_counts_only_scored_target_posts(split):
    rows = [{"post_id": str(i % 128), "worker": "support"} for i in range(798)]
    rows.extend({"post_id": str(i), "worker": "KZL" if i % 2 else "OKFD"} for i in range(127))
    rows.append({"post_id": "0", "worker": "KZL"})
    assert len(rows) == 926
    rewards = {str(i): PostScores(latent=1.001, factor=1.0, seed=2.0) for i in range(128)}
    rewards["1"] = PostScores(latent=-1.0, factor=-0.999, seed=-2.0)
    rewards["2"] = PostScores(latent=0.3, factor=0.3, seed=0.0)
    scores = score_posts(split, rows, skywork=rewards)
    assert len(scores) == 127
    assert "127" not in scores
    assert scores["0"].winner == "latent"
    assert scores["0"].seed == 2.0
    assert scores["1"].winner == "factor"
    assert scores["2"].winner == "tie"
    del rewards["3"]
    assert len(score_posts(split, rows, skywork=rewards)) == 126


@pytest.mark.parametrize(("split", "worker", "other"), [("RMwr", _RMWR_ID, _ZZGC_ID), ("ZzGC", _ZZGC_ID, _RMWR_ID)])
def test_own_pick_means_precede_post_comparison(split, worker, other):
    rows = [
        {"worker": other, "post_id": "p"},
        {"worker": "KZL", "post_id": "support-only"},
        {"worker": worker, "post_id": "p", "latent": (-1, -2), "factor": (-4, -1), "seed": (-1, -3)},
        {"worker": split, "post_id": "p", "latent": (-2, -2), "factor": (-2, -3), "seed": (-1, -2)},
        {"worker": split, "post_id": "q", "latent": (-1, -3), "factor": (-2, -2), "seed": (-4, -3)},
    ]
    scores = score_posts(split, rows)
    assert scores == {"p": PostScores(0.5, 0.5, 1.0), "q": PostScores(1.0, 0.0, 0.0)}
    assert scores["p"].winner == "tie"
    assert scores["q"].winner == "latent"
    with pytest.raises(ValueError, match="own-pick"):
        score_posts(split, rows, skywork={})


def test_own_pick_uses_strict_completion_sums():
    assert own_pick_score(sum([-0.4, -0.4, -0.4]), -0.9) == 0
    assert own_pick_score(-0.9, sum([-0.4, -0.4, -0.4])) == 1
    assert own_pick_score(-0.9, -0.9) == 0


def test_nonfinite_scores_cannot_decide_a_post():
    with pytest.raises(ValueError, match="finite"):
        PostScores(float("nan"), 0.5, 1.0)
    with pytest.raises(ValueError, match="finite"):
        own_pick_score(-1.0, float("nan"))


def test_wrong_scorer_or_unknown_split_raises():
    with pytest.raises(ValueError, match="Skywork"):
        score_posts("fresh", [])
    with pytest.raises(ValueError, match="split"):
        score_posts("train", [])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
