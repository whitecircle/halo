"""Labeled v5 pairs and the train-loss learning-rate pick. No GPU."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from halo.data.calendar_holdout import build_hard_holdout_v5
from halo.data.jsonl import read_jsonl
from halo.data.pipeline.preference_pairs import (
    LATENT_Z_SHIFT_HI,
    aligned_preference_rows,
    dpo_loss_value,
    parse_choice_options,
    resolve_factor_lr,
    resolve_latent_lr,
    resolve_rejected_letter,
    summarize_loss_log,
)

_NONE = "no available"


def _v5_rows(tmp_path: Path):
    build_hard_holdout_v5(workspace=tmp_path, write=True)
    return tmp_path / "data"


def _options(content: str) -> dict[str, str]:
    return parse_choice_options(content)


def test_dpo_loss_drops_the_reference_when_kl_beta_is_zero():
    plain = dpo_loss_value(0.2, -0.4, 5.0, -5.0, kl_beta=0.0)
    assert plain == dpo_loss_value(0.2, -0.4, 0.0, 0.0, kl_beta=0.0)
    assert plain < math.log(2)
    anchored = dpo_loss_value(-1.0, -1.0, -1.0, -1.0, kl_beta=1.0)
    assert anchored == math.log(2)


def test_equal_letters_at_kl_beta_zero_are_log_two():
    assert dpo_loss_value(-0.3, -0.3, 4.0, -2.0, kl_beta=0.0) == math.log(2)


@pytest.mark.parametrize("beta", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_dpo_rejects_invalid_preference_scale(beta):
    with pytest.raises(ValueError, match="beta"):
        dpo_loss_value(-1.0, -3.0, -1.0, -2.0, beta=beta)


def test_dpo_beta_doubles_the_entire_gap():
    pair = (-1.0, -3.0, -1.0, -2.0)
    assert dpo_loss_value(*pair) == pytest.approx(math.log1p(math.exp(-2.0)))
    for beta in (1.0, 2.0):
        loss = dpo_loss_value(*pair, beta=beta, kl_beta=0.5)
        assert -math.log(math.expm1(loss)) == pytest.approx(beta * 1.5)


def test_v5_pairs_use_one_other_labeled_letter(tmp_path: Path):
    data = _v5_rows(tmp_path)
    for user in ("u1", "u2"):
        train = read_jsonl(data / f"train_{user}.jsonl")
        meta = [row for row in read_jsonl(data / "train_meta.jsonl") if row["split"] == user]
        pairs = aligned_preference_rows(data / f"train_{user}.jsonl", data / "train_meta.jsonl", user)
        assert len(pairs) == 1000
        for row, info, pair in zip(train, meta, pairs, strict=True):
            content = row["messages"][0]["content"]
            options = _options(content)
            chosen = pair["chosen"]
            rejected = pair["rejected"]
            assert chosen == info["expected"]
            assert rejected in "ABC" and rejected != chosen
            wrong = [letter for letter in "ABC" if letter != chosen]
            times = [letter for letter in wrong if _NONE not in options[letter].lower()]
            if info["slice"] in {"both_free", "policy_tradeoff", "preferred_only"}:
                assert times == [rejected]
                assert _NONE not in options[rejected].lower()
            elif info["slice"] == "preference_blocked":
                other = [letter for letter in wrong if letter in set(info["feasible"])]
                assert other == [rejected]
                assert _NONE in options[chosen].lower()
            elif info["slice"] == "both_busy":
                assert rejected == times[0]
                assert _NONE in options[chosen].lower()
            else:
                raise AssertionError(info["slice"])
            assert pair["chosen_messages"][-1]["content"] == chosen
            assert pair["rejected_messages"][-1]["content"] == rejected
            assert resolve_rejected_letter(content, chosen, info["feasible"]) == rejected


def test_falling_compares_quarters_after_the_first_row():
    easy_then_down = [{"loss": value} for value in [0.02, *([1.0] * 40), *([0.4] * 40)]]
    summary = summarize_loss_log(easy_then_down)
    assert summary["finite"] is True
    assert summary["falling"] is True
    assert summary["loss_last"] > summary["loss_first"]
    rising = [{"loss": value} for value in [0.2, 0.3, 0.4, 0.8, 1.0, 1.2, 1.4, 1.6]]
    assert summarize_loss_log(rising)["falling"] is False


def test_factor_lr_is_the_largest_finite_falling_rate():
    runs = [
        {"lr": 5e-7, "finite": True, "falling": True},
        {"lr": 5e-6, "finite": True, "falling": True},
        {"lr": 5e-5, "finite": False, "falling": False},
    ]
    assert resolve_factor_lr(runs) == 5e-6
    assert resolve_factor_lr([{"lr": 5e-7, "finite": True, "falling": False}]) is None


def test_latent_lr_skips_a_blow_up_and_prefers_the_sft_band():
    runs = [
        {"lr": 3e-4, "finite": True, "falling": True, "z_shift_rel": 0.002},
        {"lr": 3e-3, "finite": True, "falling": True, "z_shift_rel": 0.04},
        {"lr": 0.03, "finite": True, "falling": True, "z_shift_rel": 0.11},
        {"lr": 0.3, "finite": True, "falling": True, "z_shift_rel": LATENT_Z_SHIFT_HI + 0.1},
    ]
    assert resolve_latent_lr(runs) == {"lr": 0.03, "band": "sft_order"}
    small = [
        {"lr": 3e-4, "finite": True, "falling": True, "z_shift_rel": 0.002},
        {"lr": 3e-3, "finite": True, "falling": True, "z_shift_rel": 0.004},
    ]
    assert resolve_latent_lr(small) == {"lr": 3e-3, "band": "below_sft_order"}
    assert resolve_latent_lr([{"lr": 0.3, "finite": True, "falling": True, "z_shift_rel": 2.0}])["lr"] is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
