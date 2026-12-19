"""Scalar preference loss and exact batch coverage."""

import math

import pytest

from halo.data.dpo import dpo_loss_value, require_full_pass, resolve_one_pass_steps


def test_dpo_loss_drops_the_reference_when_kl_beta_is_zero():
    plain = dpo_loss_value(0.2, -0.4, 5.0, -5.0, kl_beta=0.0)
    assert plain == dpo_loss_value(0.2, -0.4, 0.0, 0.0, kl_beta=0.0)
    assert plain < math.log(2)
    anchored = dpo_loss_value(-1.0, -1.0, -1.0, -1.0, kl_beta=1.0)
    assert anchored == math.log(2)


def test_equal_logps_at_kl_beta_zero_are_log_two():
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


def test_one_pass_consumes_all_training_rows():
    assert resolve_one_pass_steps(1000) == 1000
    assert require_full_pass(1000, 1000) == 1000
    with pytest.raises(ValueError, match="1000"):
        require_full_pass(1000, 320)
    assert resolve_one_pass_steps(1000, batch_size=8) == 125
    assert require_full_pass(1000, 125, batch_size=8) == 125
    with pytest.raises(ValueError, match="125"):
        require_full_pass(1000, 126, batch_size=8)


@pytest.mark.parametrize(("n_rows", "batch_size"), [(0, 1), (-1, 1), (4, 0), (4, -1), (5, 2)])
def test_one_pass_requires_positive_whole_batches(n_rows, batch_size):
    with pytest.raises(ValueError):
        resolve_one_pass_steps(n_rows, batch_size)
    with pytest.raises(ValueError):
        require_full_pass(n_rows, 2, batch_size)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
