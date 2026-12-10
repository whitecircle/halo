#!/usr/bin/env python
"""``tests.common.topk_decisions``: a run pinned on another run's top-k picks takes them wherever its own differ, at
the call sites both runs reach, with its own values and gradient; a site only the pinned run reaches runs free, and
calls that do not pair with the captures raise. Each paired site reports its selections, the share pinned and the
largest regret, and a share over the bound fails."""

import pytest
import torch

from tests.common.topk_decisions import TopkCapture, TopkPin, check_pinned_share

ROWS, EXPERTS, TOP_K = 6, 8, 2


def _route(scores: torch.Tensor):
    return torch.topk(scores, TOP_K, dim=-1)


def _route_by_method(scores: torch.Tensor):
    return scores.topk(TOP_K, -1)


def _own_routing(scores: torch.Tensor):
    return torch.topk(scores, TOP_K, dim=-1)


def _scores() -> torch.Tensor:
    return torch.randn(ROWS, EXPERTS, generator=torch.Generator().manual_seed(0))


def _flipped(scores: torch.Tensor, row: int) -> torch.Tensor:
    """``scores`` with ``row``'s second pick pushed under its third."""
    order = scores[row].argsort(descending=True)
    flipped = scores.clone()
    flipped[row, order[1]] = scores[row, order[2]] - 1e-3
    return flipped


def _site(pin: TopkPin) -> dict:
    (report,) = pin.site_report().values()
    return report


@pytest.mark.parametrize("route", [_route, _route_by_method], ids=["torch_topk", "tensor_topk"])
def test_pinned_on_its_own_picks_a_run_is_unchanged(route):
    scores = _scores()
    with TopkCapture() as capture:
        own = route(scores)
    with TopkPin(capture) as pin:
        again = route(scores)
    assert torch.equal(own.indices, again.indices) and torch.equal(own.values, again.values)
    assert pin.summary() == {"paired_calls": 1, "pinned_rows": 0, "unpaired_calls": 0}


def test_a_flipped_row_takes_the_captured_pick_with_its_own_values_and_gradient():
    scores = _scores()
    with TopkCapture() as capture:
        captured = _route(scores)
    flipped = _flipped(scores, row=3).requires_grad_(True)
    assert not torch.equal(_route(flipped).indices[3].sort().values, captured.indices[3].sort().values), "premise"
    with TopkPin(capture) as pin:
        pinned = _route(flipped)
    assert pin.summary()["pinned_rows"] == 1
    assert torch.equal(pinned.indices, captured.indices)
    assert torch.equal(pinned.values, flipped.gather(-1, captured.indices))
    pinned.values.sum().backward()
    picked = torch.zeros(ROWS, EXPERTS).scatter_(-1, captured.indices, 1.0)
    assert torch.equal(flipped.grad, picked)


def test_a_site_reports_its_selections_the_pinned_share_and_the_largest_regret():
    scores = _scores()
    with TopkCapture() as capture:
        captured = _route(scores)
        _route(scores)
    flipped = _flipped(scores, row=3)
    own = torch.topk(flipped, TOP_K, dim=-1)
    with TopkPin(capture) as pin:
        _route(flipped)
        _route(scores)
    (own_only,) = set(own.indices[3].tolist()) - set(captured.indices[3].tolist())
    (pinned_only,) = set(captured.indices[3].tolist()) - set(own.indices[3].tolist())
    regret = (flipped[3, own_only].double() - flipped[3, pinned_only].double()).item()
    assert regret > 0, "premise: the run's own pick outscores the pinned one"
    report = _site(pin)
    assert (report["calls"], report["rows"], report["pinned_rows"]) == (2, 2 * ROWS, 1)
    assert report["pinned_share"] == 1 / (2 * ROWS)
    assert report["max_regret"] == pytest.approx(regret, rel=1e-6)


def test_masked_candidates_tied_at_minus_inf_carry_no_regret():
    scores = torch.full((ROWS, EXPERTS), float("-inf"))
    scores[:, 0] = 1.0
    with TopkCapture() as capture:
        own = _route(scores)
    (site,) = capture.by_site
    masked = own.indices[:, 1]
    capture.by_site[site][0] = torch.stack([own.indices[:, 0], torch.where(masked == 1, 2, 1)], dim=-1)
    with TopkPin(capture) as pin:
        pinned = _route(scores)
    assert _site(pin)["pinned_rows"] == ROWS, "premise: every row's masked pick moved"
    assert torch.equal(pinned.values, own.values)
    assert _site(pin)["max_regret"] == 0.0


def test_a_pinned_pick_on_a_candidate_the_run_masked_raises():
    scores = _scores()
    with TopkCapture() as capture:
        _route(scores)
    masked = scores.clone()
    masked[0, capture.by_site[next(iter(capture.by_site))][0][0, 0]] = float("-inf")
    with pytest.raises(AssertionError, match="a candidate the run masked"), TopkPin(capture):
        _route(masked)


def test_a_pinned_share_over_the_bound_fails():
    scores = _scores()
    with TopkCapture() as capture:
        _route(scores)
    with TopkPin(capture) as pin:
        _route(_flipped(scores, row=3))
    check_pinned_share(pin.site_report(), 1 / ROWS)
    with pytest.raises(AssertionError, match="pinned on over"):
        check_pinned_share(pin.site_report(), 1 / ROWS / 2)


def test_a_site_only_the_pinned_run_reaches_runs_free():
    scores = _scores()
    with TopkCapture() as capture:
        _route(scores)
    flipped = _flipped(scores, row=0)
    with TopkPin(capture) as pin:
        free = _own_routing(flipped)
    assert torch.equal(free.indices, torch.topk(flipped, TOP_K, dim=-1).indices)
    assert pin.summary() == {"paired_calls": 0, "pinned_rows": 0, "unpaired_calls": 1}


def test_a_call_past_the_captures_raises():
    scores = _scores()
    with TopkCapture() as capture:
        _route(scores)
    with pytest.raises(AssertionError, match="past the 1 captured there"), TopkPin(capture):
        _route(scores)
        _route(scores)


def test_a_site_left_short_of_its_captures_raises_on_exit():
    scores = _scores()
    with TopkCapture() as capture:
        _route(scores)
        _route(scores)
    with pytest.raises(AssertionError, match="fewer times than the capture did"), TopkPin(capture):
        _route(scores)


def test_a_capture_of_another_shape_is_refused():
    with TopkCapture() as capture:
        _route(_scores())
    with pytest.raises(AssertionError, match="pick for"), TopkPin(capture):
        _route(_scores()[:2])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
