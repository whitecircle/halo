"""TL;DR scoring fixtures with supporting labels and repeated target comparisons."""

from unittest.mock import patch

import pytest

from halo.rewards.reddit import PostScores, WrittenPost, own_pick_score, score_posts, target_rows
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import RewardModelTerm

_RMWR_ID = "RMwrIV50cNusBthNvLs1wSNdqFpQAg"
_ZZGC_ID = "ZzGCcAhvqF0HnKxNsUjtJFadcZdyZj"


@pytest.mark.parametrize("split", ["fresh", "contrarian-dev"])
def test_skywork_scores_each_target_once_and_drops_incomplete_posts(split):
    rows = [
        {"post_id": "p", "worker": "KZL1"},
        {"post_id": "p", "worker": "OKFD2"},
        {"post_id": "support", "worker": _RMWR_ID},
        {"post_id": "q", "user": "OKFD3"},
        {"post_id": "r", "worker": "KZL4"},
        {"post_id": "unwritten", "worker": "KZL5"},
    ]
    summaries = {key: WrittenPost(key, "LoRA", "seed") for key in ("support", "r", "q", "p")}
    with patch("halo.rewards.reddit.ServedRewardModel", autospec=True) as model:
        scorer = model.return_value
        scorer.score.return_value = [ScoreResult(x) for x in (0.5, 1.0, None, 0.1, 0.7, 0.9)]
        scores = score_posts(split, rows, summaries=summaries, skywork_url="http://rm")
        model.assert_called_once_with(
            RewardModelTerm(name="skywork", url="http://rm", model="Skywork/Skywork-Reward-V2-Qwen3-0.6B")
        )
        scorer.score.assert_awaited_once()
        scorer.aclose.assert_awaited_once()
        (samples,) = scorer.score.await_args.args
    assert [(s.prompt, s.completion, s.final_answer) for s in samples] == [
        ([{"role": "user", "content": post}], [{"role": "assistant", "content": text}], text)
        for post in ("p", "q", "r")
        for text in ("LoRA", "seed")
    ]
    assert scores == {"p": PostScores(0.5, 1.0), "r": PostScores(0.7, 0.9)}
    assert scores["p"].winner == "seed"
    assert scores["r"].winner == "seed"


@pytest.mark.parametrize("split", ["fresh", "contrarian-dev"])
@patch("halo.rewards.reddit.ServedRewardModel", autospec=True)
def test_written_targets_exclude_same_post_support(model, split):
    rows = [
        {"post_id": "p", "worker": "KZL1qeRzHNYSfDAuOctL1iyVV8WC5N"},
        {"post_id": "p", "worker": _RMWR_ID},
        {"post_id": "p", "worker": "OKFDIsAZl6Qa0m9x26f5Ao4S0uc7Ca"},
    ]
    assert list(target_rows(split, rows)) == [rows[0], rows[2]]
    summaries = {"p": WrittenPost("p", "LoRA", "seed")}
    model.return_value.score.return_value = [ScoreResult(x) for x in (0.5, 0.0)]
    scores = score_posts(split, rows, summaries=summaries, skywork_url="http://rm")
    assert scores == {"p": PostScores(0.5, 0.0)}
    assert scores["p"].winner == "factor"


@pytest.mark.parametrize("split", ["fresh", "contrarian-dev"])
@patch("halo.rewards.reddit.ServedRewardModel", autospec=True)
def test_written_denominator_counts_only_scored_target_posts(model, split):
    rows = [{"post_id": str(i % 128), "worker": "support"} for i in range(798)]
    rows.extend({"post_id": str(i), "worker": "KZL" if i % 2 else "OKFD"} for i in range(127))
    rows.append({"post_id": "0", "worker": "KZL"})
    assert len(rows) == 926
    summaries = {str(i): WrittenPost(str(i), "LoRA", "seed") for i in range(128)}
    pairs = [(0.501, 0.5), (0.5, 0.501), (0.3, 0.3)] + [(0.7, 0.2)] * 124
    results = [ScoreResult(x) for pair in pairs for x in pair]
    model.return_value.score.return_value = results
    scores = score_posts(split, rows, summaries=summaries, skywork_url="http://rm")
    assert len(scores) == 127
    assert "127" not in scores
    assert scores["0"].winner == "factor"
    assert scores["0"].seed == 0.5
    assert scores["1"].winner == "seed"
    assert scores["2"].winner == "tie"
    results[-1] = ScoreResult(None, error="missing seed")
    incomplete = score_posts(split, rows, summaries=summaries, skywork_url="http://rm")
    assert len(incomplete) == 126
    assert "126" not in incomplete


@pytest.mark.parametrize("split", ["fresh", "contrarian-dev"])
@patch("halo.rewards.reddit.ServedRewardModel", autospec=True)
def test_parked_latent_still_scores_beside_factor(model, split):
    rows = [{"post_id": "p", "worker": "KZL1"}]
    summaries = {"p": WrittenPost("p", "LoRA", "seed", latent="latent")}
    model.return_value.score.return_value = [ScoreResult(x) for x in (0.501, 0.5, 1.0)]
    scores = score_posts(split, rows, summaries=summaries, skywork_url="http://rm")
    (samples,) = model.return_value.score.await_args.args
    assert [s.final_answer for s in samples] == ["latent", "LoRA", "seed"]
    assert scores == {"p": PostScores(0.5, 1.0, 0.501)}
    assert scores["p"].winner == "latent"


@pytest.mark.parametrize(("split", "worker", "other"), [("RMwr", _RMWR_ID, _ZZGC_ID), ("ZzGC", _ZZGC_ID, _RMWR_ID)])
def test_own_pick_means_precede_post_comparison(split, worker, other):
    rows = [
        {"worker": other, "post_id": "p"},
        {"worker": "KZL", "post_id": "support-only"},
        {"worker": worker, "post_id": "p", "factor": (-4, -1), "seed": (-1, -3)},
        {"worker": split, "post_id": "p", "factor": (-2, -3), "seed": (-1, -2)},
        {"worker": split, "post_id": "q", "factor": (-2, -2), "seed": (-4, -3)},
    ]
    scores = score_posts(split, rows)
    assert scores == {"p": PostScores(0.5, 1.0), "q": PostScores(0.0, 0.0)}
    assert scores["p"].winner == "seed"
    assert scores["q"].winner == "tie"
    with pytest.raises(ValueError, match="own-pick"):
        score_posts(split, rows, skywork_url="http://rm")
    with pytest.raises(ValueError, match="own-pick"):
        score_posts(split, rows, summaries={})
    with pytest.raises(ValueError, match="own-pick"):
        score_posts(split, rows, summaries={}, skywork_url="http://rm")


@pytest.mark.parametrize(("split", "worker"), [("RMwr", _RMWR_ID), ("ZzGC", _ZZGC_ID)])
def test_parked_latent_own_pick_still_compares_edits(split, worker):
    rows = [
        {"worker": worker, "post_id": "p", "latent": (-1, -2), "factor": (-4, -1), "seed": (-1, -3)},
        {"worker": split, "post_id": "p", "latent": (-2, -2), "factor": (-2, -3), "seed": (-1, -2)},
        {"worker": split, "post_id": "q", "latent": (-1, -3), "factor": (-2, -2), "seed": (-4, -3)},
    ]
    scores = score_posts(split, rows)
    assert scores == {"p": PostScores(0.5, 1.0, 0.5), "q": PostScores(0.0, 0.0, 1.0)}
    assert scores["p"].winner == "tie"
    assert scores["q"].winner == "latent"


def test_own_pick_uses_strict_completion_sums():
    assert own_pick_score(sum([-0.4, -0.4, -0.4]), -0.9) == 0
    assert own_pick_score(-0.9, sum([-0.4, -0.4, -0.4])) == 1
    assert own_pick_score(-0.9, -0.9) == 0


def test_nonfinite_scores_cannot_decide_a_post():
    with pytest.raises(ValueError, match="finite"):
        PostScores(0.5, float("nan"))
    with pytest.raises(ValueError, match="finite"):
        PostScores(0.5, 1.0, float("nan"))
    with pytest.raises(ValueError, match="finite"):
        own_pick_score(-1.0, float("nan"))


@pytest.mark.parametrize("split", ["fresh", "contrarian-dev"])
def test_written_splits_require_summaries_and_server(split):
    with pytest.raises(ValueError, match="Skywork"):
        score_posts(split, [])
    with pytest.raises(ValueError, match="Skywork"):
        score_posts(split, [], summaries={})
    with pytest.raises(ValueError, match="Skywork"):
        score_posts(split, [], skywork_url="http://rm")


def test_unknown_split_raises():
    with pytest.raises(ValueError, match="split"):
        score_posts("train", [])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
