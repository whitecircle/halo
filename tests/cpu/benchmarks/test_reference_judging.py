"""The reference kit's verdict: speedups with the median noise margin and their geometric mean, per-repeat
batch-digest, order, loss and signal checks, a row's gain, the printed report and the result block, and an RL point
from rl_metrics.py results."""

import math
import statistics
from pathlib import Path

import pytest
import yaml

from scripts.benchmarks.reference import judging, launching
from scripts.benchmarks.reference.rows import CHECKS, RL_CHECKS, Point
from tests.cpu.benchmarks.reference_stand_ins import _rl_result, _row

BASE_RATES = [1000.0, 1010.0, 990.0]
LOSSES = [7.0, 2.0, 1.5]


def _recording(
    rate: float, losses: list[float] = LOSSES, digests: dict | None = None, rows: dict | None = None
) -> dict:
    result = {
        "tokens_per_second_per_gpu": rate,
        "peak_mem_allocated_gib": 40.0,
        "time_to_first_step_s": 90.0,
        "num_steps": len(losses),
        "losses": losses,
        "grad_norms": [1.0] * len(losses),
        "measured_from_step": 2,
        "batch_digests": {"0": ["aa", "bb"], "1": ["cc", "dd"]} if digests is None else digests,
        "stepped_parameters": {"0": [4] * len(losses), "1": [4] * len(losses)},
        "parameter_steps": {"0": [1] * len(losses), "1": [1] * len(losses)},
    }
    if rows is not None:
        result["order_verification"] = {"canonical_rows_by_rank": rows}
    return result


def test_speedup_is_the_median_ratio_outside_the_noise_margin():
    quiet = [1000.0, 1001.0, 999.0]
    assert judging.speedup(quiet, [1015.0, 1016.0, 1014.0]) == pytest.approx(1.015)
    assert judging.speedup(quiet, [800.0, 810.0, 790.0]) == pytest.approx(0.8)
    assert judging.speedup([1000.0, 1100.0, 900.0], [1300.0, 1300.0, 1300.0]) == pytest.approx(1.3)
    assert judging.speedup(quiet, [1100.0, 830.0, 1101.0]) == pytest.approx(1.1), "one slow head launch"
    assert judging.speedup(quiet, [1000.0, 1200.0, 1001.0]) == 1.0, "one fast head launch makes no gain"
    with pytest.raises(ValueError, match="3 repeats per side"):
        judging.speedup(BASE_RATES[:2], [1200.0, 1200.0, 1200.0])
    margin = judging.NOISE_MARGIN
    assert judging.noise_margin(quiet, quiet) == margin, "tight repeats: the floor"
    assert judging.speedup(quiet, [1000.0 * (1 + 0.9 * margin)] * 3) == 1.0
    assert judging.speedup(quiet, [1000.0 * (1 - 0.9 * margin)] * 3) == 1.0
    assert judging.speedup(quiet, [1000.0 * (1 + 1.1 * margin)] * 3) == pytest.approx(1 + 1.1 * margin)


def test_the_noise_margin_widens_with_the_repeats_own_scatter_and_ignores_one_slow_launch():
    base, head = [1000.0, 1010.0, 990.0], [1020.0, 1030.0, 1010.0]
    assert judging.repeat_deviation(base, head) == pytest.approx((0.01 + 10 / 1020) / 2)
    assert judging.noise_margin(base, head) == pytest.approx(
        judging.NOISE_DEVIATIONS * judging.repeat_deviation(base, head)
    )
    assert judging.speedup(base, head) == 1.0, "2% apart with repeats scattered 1% each way: not a change"
    assert judging.speedup([1000.0, 1001.0, 999.0], [1020.0, 1021.0, 1019.0]) == pytest.approx(1.02), (
        "the same 2%, tight"
    )
    slow = [1000.0, 1001.0, 830.0]
    assert judging.repeat_deviation(slow, [1000.0, 1001.0, 999.0]) == pytest.approx(0.001, rel=0.01)
    assert judging.repeat_deviation([1.0, 2.0, 3.0, 4.0], [5.0] * 4) == pytest.approx(0.1), (
        "even sides keep every repeat"
    )


def test_geometric_mean_and_its_refusals():
    assert judging.geometric_mean([2.0, 0.5]) == pytest.approx(1.0)
    assert judging.geometric_mean([1.21, 1.0]) == pytest.approx(math.sqrt(1.21))
    for bad in ([], [1.2, 0.0]):
        with pytest.raises(ValueError, match="positive"):
            judging.geometric_mean(bad)


def test_digests_name_the_first_differing_micro_batch_and_refuse_empty_ones():
    base = {"0": ["a", "b", "c"], "1": ["d"]}
    assert judging.compare_digests(base, {"0": ["a", "b", "c"], "1": ["d"]}) == []
    assert judging.compare_digests(base, {"0": ["a", "x", "c"], "1": ["d"]}) == [
        "rank 0: differs from micro-batch 1 on"
    ]
    assert judging.compare_digests(base, {"0": ["a", "b"], "1": ["d"]}) == [
        "rank 0: differs from 3 vs 2 micro-batches on"
    ]
    assert judging.compare_digests(base, {"0": ["a", "b", "c"]}) == ["rank 1: only in base"]
    assert judging.compare_digests({}, {}) == ["base recorded no micro-batch", "head recorded no micro-batch"]
    assert judging.compare_digests({"0": []}, {"0": []}) == ["rank 0: no micro-batch recorded"]


def test_order_check_refuses_a_miss_and_a_reorder():
    base = {"0": [0, 2], "1": [1, 3]}
    assert judging.check_order(base, {"0": [0, 2], "1": [1, 3]})["pass"]
    missed = judging.check_order(base, {"0": [0, -1], "1": [1, 3]})
    assert not missed["pass"] and missed["ranks_with_misses"] == ["0"]
    swapped = judging.check_order(base, {"0": [1, 3], "1": [0, 2]})
    assert not swapped["pass"] and swapped["ranks_differing"] == ["0", "1"]


def test_step1_loss_judges_every_head_repeat_against_a_floored_band():
    assert judging.check_step1_loss([6.9, 6.9, 6.9], [6.93, 6.9, 6.88])["pass"]
    verdict = judging.check_step1_loss([6.9, 6.9, 6.9], [6.9, 6.9, 7.1])
    assert not verdict["pass"] and verdict["outside"][0].startswith("head repeat 3:")
    assert not judging.check_step1_loss([6.9, 6.9, 6.9], [6.9, 6.9, math.nan])["pass"]


def test_the_loss_band_holds_step_2_to_5_percent_or_twice_the_range_whatever_the_rows_floor():
    base = [[7.0, 2.0, 1.50], [7.0, 2.2, 1.51], [7.0, 2.1, 1.52]]
    # Step 2: range 0.2 around a median of 2.1, so twice the range (0.4) beats 5% of the median (0.105).
    for row_floor in (None, 0.05, 0.9):
        assert judging.check_loss_band(base, [9.0, 2.6, 1.51], row_floor)["pass"], "step 1 is outside the band"
        verdict = judging.check_loss_band(base, [7.0, 2.61, 1.51], row_floor)
        assert verdict["outside"] == ["step 2: 2.6100 outside 1.6000 .. 2.6000"], row_floor
    tight = [[7.0, 2.00, 1.5], [7.0, 2.00, 1.5], [7.0, 2.00, 1.5]]
    assert judging.check_loss_band(tight, [7.0, 2.1, 1.5], None)["pass"]
    assert judging.check_loss_band(tight, [7.0, 2.101, 1.5], 0.9)["outside"][0].startswith("step 2: 2.1010 outside")


def test_the_loss_band_from_step_3_takes_the_rows_floor_or_else_35_base_ranges():
    base = [[7.0, 2.0, 1.50], [7.0, 2.0, 1.51], [7.0, 2.0, 1.52]]
    # Step 3: median 1.51, range 0.02. No row floor: 35 ranges (0.7) beat 5% (0.0755), so 0.80 .. 2.22.
    assert judging.check_loss_band(base, [7.0, 2.0, 2.219], None)["pass"]
    assert judging.check_loss_band(base, [7.0, 2.0, 0.801], None)["pass"]
    assert judging.check_loss_band(base, [7.0, 2.0, 2.221], None)["outside"] == [
        "step 3: 2.2210 outside 0.8000 .. 2.2200"
    ]
    # A row floor of 0.2 with twice the range: 0.302 wide, so 1.198 .. 1.822.
    assert judging.check_loss_band(base, [7.0, 2.0, 1.821], 0.2)["pass"]
    assert judging.check_loss_band(base, [7.0, 2.0, 2.219], 0.2)["outside"] == [
        "step 3: 2.2190 outside 1.1980 .. 1.8220"
    ]
    # A row floor of 5%, step 2's: 0.0755 wide.
    assert judging.check_loss_band(base, [7.0, 2.0, 1.595], 0.05)["pass"]
    assert not judging.check_loss_band(base, [7.0, 2.0, 1.596], 0.05)["pass"]
    flat = [[7.0, 2.0, 1.5]] * 3
    assert judging.check_loss_band(flat, [7.0, 2.0, 1.575], None)["pass"], "no base range: the 5% floor alone"
    assert not judging.check_loss_band(flat, [7.0, 2.0, 1.576], None)["pass"]


def test_the_loss_band_fails_a_series_of_another_length_and_a_step_with_no_finite_value():
    base = [[7.0, 2.0, 1.50], [7.0, 2.1, 1.52], [7.0, 2.0, 1.51]]
    assert not judging.check_loss_band(base, [7.0, 2.05], None)["pass"]
    assert judging.check_loss_band(base, [7.0, 2.05, None], None)["outside"] == ["step 3: a repeat logged no value"]
    nan = float("nan")
    for series_base, series_head in ((base, [7.0, 2.05, nan]), ([[7.0, 2.0, nan]] * 3, [7.0, 2.0, nan])):
        non_finite = judging.check_loss_band(series_base, series_head, 0.2)
        assert not non_finite["pass"] and non_finite["outside"][0].startswith("step 3: a non-finite value")


def _windows(means: list[float]) -> list[list[float]]:
    """Loss series whose mean from step 2 on is each of ``means``: step 1 lies outside the window."""
    return [[9.0, mean] for mean in means]


def test_loss_mean_allows_k_standard_errors_of_the_difference_of_the_two_sides_means():
    # n = 3: each side's sample variance 0.0004, so s = 0.02 and the allowance 4.55 * 0.02 * sqrt(2 / 3) = 0.07430.
    base = _windows([1.00, 1.02, 1.04])
    passing = judging.check_loss_mean(base, _windows([1.07, 1.09, 1.11]))
    assert passing["pass"] and passing["allowed"] == pytest.approx(4.55 * 0.02 * math.sqrt(2 / 3))
    assert (passing["base_mean"], passing["head_mean"]) == (pytest.approx(1.02), pytest.approx(1.09))
    assert not judging.check_loss_mean(base, _windows([1.08, 1.10, 1.12]))["pass"], "0.08 apart"
    assert not judging.check_loss_mean(base, _windows([0.92, 0.94, 0.96]))["pass"], "0.08 below"
    # n = 5: variance 0.00025 a side, so s * sqrt(2 / 5) = 0.01 and the allowance 3.2 * 0.01 = 0.032.
    base5 = _windows([1.00, 1.01, 1.02, 1.03, 1.04])
    five = judging.check_loss_mean(base5, _windows([1.03, 1.04, 1.05, 1.06, 1.07]))
    assert five["pass"] and five["allowed"] == pytest.approx(0.032)
    assert not judging.check_loss_mean(base5, _windows([1.034, 1.044, 1.054, 1.064, 1.074]))["pass"]
    # n = 4 takes the k of 3; n = 6 the k of 5.
    four = judging.check_loss_mean(_windows([1.00, 1.02, 1.02, 1.04]), _windows([1.00, 1.02, 1.02, 1.04]))
    assert four["allowed"] == pytest.approx(4.55 * statistics.stdev([1.00, 1.02, 1.02, 1.04]) * math.sqrt(2 / 4))
    six = judging.check_loss_mean(_windows([1.00, 1.04] * 3), _windows([1.00, 1.04] * 3))
    assert six["allowed"] == pytest.approx(3.2 * statistics.stdev([1.00, 1.04] * 3) * math.sqrt(2 / 6))
    assert judging.LOSS_MEAN_SE_K[0][0] == judging.MIN_REPEATS, "every run compare.py allows has a calibrated k"


def test_loss_mean_falls_back_to_half_a_percent_of_the_base_mean_when_the_launches_agree():
    # Launches that agree to the bit: no standard error, so 0.5% of the base's 2.0, 0.01.
    flat = _windows([2.0] * 3)
    assert judging.check_loss_mean(flat, flat) == {
        "pass": True,
        "base_mean": 2.0,
        "head_mean": 2.0,
        "allowed": pytest.approx(0.01),
        "outside": [],
    }
    assert judging.check_loss_mean(flat, _windows([2.009] * 3))["pass"]
    assert not judging.check_loss_mean(flat, _windows([2.011] * 3))["pass"]
    # Scattered a little: 4.55 * 0.001 * sqrt(2 / 3) = 0.0037 is under 0.5% of 2.001, so the floor holds.
    base = _windows([2.000, 2.001, 2.002])
    assert judging.check_loss_mean(base, _windows([2.010, 2.011, 2.012]))["allowed"] == pytest.approx(0.010005)
    assert judging.check_loss_mean(base, _windows([2.010, 2.011, 2.012]))["pass"]
    assert not judging.check_loss_mean(base, _windows([2.011, 2.012, 2.013]))["pass"]
    # One side that agrees to the bit pools its zero variance: s = sqrt(0.0004 / 2).
    one = judging.check_loss_mean(_windows([1.0] * 3), _windows([1.03, 1.05, 1.07]))
    assert one["pass"] and one["allowed"] == pytest.approx(4.55 * math.sqrt(0.0002) * math.sqrt(2 / 3))
    assert not judging.check_loss_mean(_windows([1.0] * 3), _windows([1.04, 1.06, 1.08]))["pass"]


def test_loss_mean_fails_a_launch_with_no_finite_value_and_refuses_sides_it_has_no_k_for():
    base = _windows([2.0, 2.01, 2.02])
    for broken in ([9.0, float("nan")], [9.0, None], [9.0]):
        verdict = judging.check_loss_mean(base, [*base[:2], broken])
        assert verdict == {"pass": False, "outside": ["a launch has a step with no finite value"]}
    with pytest.raises(ValueError, match="2 base launches with 2 head launches: .* at least 3 launches each"):
        judging.check_loss_mean(base[:2], base[:2])
    with pytest.raises(ValueError, match="3 base launches with 4 head launches"):
        judging.check_loss_mean(base, [*base, base[0]])


def test_a_signal_is_held_to_its_own_floor_and_multiple_not_the_loss_means():
    flat = [[-2100.0, -2100.0]] * 3
    # 1.25% of 2,100 is 26.25.
    assert judging.check_signal_mean(flat, [-2126.0, -2126.0])["pass"]
    assert judging.check_signal_mean(flat, [-2127.0, -2127.0])["outside"] == [
        "mean -2127.00000 outside -2126.25000 .. -2073.75000"
    ]
    # Means -2110 .. -2100: three times the range, 30, beats 1.25% of the median, 26.31.
    scattered = [[-2100.0, -2100.0], [-2105.0, -2105.0], [-2110.0, -2110.0]]
    assert judging.check_signal_mean(scattered, [-2139.0, -2139.0])["pass"]
    assert not judging.check_signal_mean(scattered, [-2141.0, -2141.0])["pass"]
    assert not judging.check_signal_mean(flat, [-2200.0, -2100.0])["pass"], "step 1 counts in a signal's mean"
    for broken in ([-2100.0, float("nan")], [-2100.0, None], []):
        assert not judging.check_signal_mean(flat, broken)["pass"]


def test_an_update_change_fails_from_step_two_and_a_small_drift_fails_the_window_mean():
    point, base = Point(4096, 1), [_recording(rate, [7.0, 2.0, 1.5, 1.4, 1.3]) for rate in BASE_RATES]
    early = [_recording(1300.0, [7.0, 2.3, 1.5, 1.4, 1.3]) for _ in range(3)]
    checks = judging.judge_point(point, base, early, CHECKS)["checks"]
    assert checks["step1_loss"]["pass"] and not checks["loss_band"]["pass"]
    assert checks["loss_band"]["outside"][0] == "head repeat 1: step 2: 2.3000 outside 1.9000 .. 2.1000"
    drift = [_recording(1300.0, [7.0, 2.04, 1.53, 1.428, 1.326]) for _ in range(3)]
    checks = judging.judge_point(point, base, drift, CHECKS)["checks"]
    assert checks["loss_band"]["pass"] and not checks["loss_mean"]["pass"], "2% on every step: inside each step's band"
    assert checks["loss_mean"]["outside"][0].startswith(
        "the head launches' mean loss 1.58100 is +0.03100 from the base's 1.55000, past the 0.00775 allowed: the "
        "larger of 0.5% of the base's and 4.55 standard errors of the difference at 3 launches a side; identical code "
        "fails this in under 1 of 100 runs, so if the change should train the same, rerun with --repeats 5"
    )
    five = judging.judge_point(point, [*base, *base[:2]], [*drift, *drift[:2]], CHECKS)["checks"]["loss_mean"]
    assert five["outside"][0].endswith(
        "3.2 standard errors of the difference at 5 launches a side; the head trains differently from the base after "
        "step 1"
    )
    spike = [
        _recording(1300.0, [7.0, 2.0, 1.5, 1.4, 1.3]) | {"grad_norms": [1.0, 3.0, 1.0, 1.0, 1.0]} for _ in range(3)
    ]
    verdict = judging.judge_point(point, base, spike, CHECKS)
    assert all(check["pass"] for check in verdict["checks"].values()), "a gradient-norm spike is reported, not judged"
    assert verdict["head_launches"][0]["grad_norm_median"] == 1.0 and verdict["head_launches"][0]["loss_mean"] == 1.55


def test_judge_point_holds_the_band_from_step_3_to_the_floor_the_row_gives_the_point():
    point, base, checks = Point(1024, 1), [_recording(rate) for rate in BASE_RATES], ["batch_digests", "loss_band"]
    late = [_recording(1300.0, [7.0, 2.0, 1.7]) for _ in range(3)]
    band = judging.judge_point(point, base, late, checks)["checks"]["loss_band"]
    assert band["outside"] == [f"head repeat {index}: step 3: 1.7000 outside 1.4250 .. 1.5750" for index in (1, 2, 3)]
    assert judging.judge_point(point, base, late, checks, loss_band_floor=0.2)["checks"]["loss_band"]["pass"]
    early = [_recording(1300.0, [7.0, 2.2, 1.5]) for _ in range(3)]
    assert not judging.judge_point(point, base, early, checks, loss_band_floor=0.2)["checks"]["loss_band"]["pass"]


def test_judge_point_judges_every_repeat():
    point = Point(4096, 1)
    base = [_recording(rate, rows={"0": [0], "1": [1]}) for rate in BASE_RATES]
    head = [_recording(1300.0, rows={"0": [0], "1": [1]}) for _ in range(3)]
    verdict = judging.judge_point(point, base, head, CHECKS)
    assert verdict["speedup"] == pytest.approx(1.3) and not verdict["within_noise"]
    assert all(check["pass"] for check in verdict["checks"].values())
    assert [launch["tokens_per_second_per_gpu"] for launch in verdict["head_launches"]] == [1300.0] * 3
    diverged = [*head[:2], _recording(1300.0, [9.0, 3.0, 2.5], rows={"0": [0], "1": [1]})]
    checks = judging.judge_point(point, base, diverged, CHECKS)["checks"]
    assert not checks["step1_loss"]["pass"] and checks["step1_loss"]["outside"][0].startswith("head repeat 3")
    assert not checks["loss_band"]["pass"] and checks["loss_band"]["outside"][0].startswith("head repeat 3")
    reordered = [*head[:2], _recording(1300.0, rows={"0": [1], "1": [0]})]
    order = judging.judge_point(point, base, reordered, CHECKS)["checks"]["order"]
    assert not order["pass"] and list(order["repeats"]) == ["head repeat 3"]
    empty = [_recording(1300.0, digests={"0": [], "1": []}) for _ in range(3)]
    assert not judging.judge_point(point, base, empty, ["batch_digests"])["checks"]["batch_digests"]["pass"]
    with pytest.raises(ValueError, match="measured no tokens_per_second_per_gpu"):
        judging.judge_point(point, base, [*head[:2], _recording(None)], ["batch_digests"])


def test_a_label_mismatch_with_the_canonical_rows_fails_on_either_side():
    point, exact, mismatch = Point(4096, 1), {"result": "exact match"}, {"result": "MISMATCH", "label_mismatches": 2}
    base = [_recording(rate) | {"data_verification": exact} for rate in BASE_RATES]
    head = [_recording(1300.0) | {"data_verification": exact} for _ in range(3)]
    assert judging.judge_point(point, base, head, CHECKS)["checks"]["data"]["pass"]
    data = judging.judge_point(point, base, [*head[:2], _recording(1300.0) | {"data_verification": mismatch}], CHECKS)
    assert not data["checks"]["data"]["pass"] and list(data["checks"]["data"]["repeats"]) == ["head repeat 3"]
    data = judging.judge_point(point, [base[0] | {"data_verification": mismatch}, *base[1:]], head, CHECKS)["checks"]
    data = data["data"]
    assert not data["pass"] and list(data["repeats"]) == ["base repeat 1"]
    assert (
        "data"
        in judging.judge_row([judging.judge_point(point, base, [*head[:2], _recording(1300.0)], CHECKS)])["failed"][0]
    )


def test_a_samples_row_is_judged_on_samples_per_second():
    base = [_recording(1.0) | {"samples_per_second_per_gpu": rate} for rate in (10.0, 10.1, 9.9)]
    head = [_recording(1.0) | {"samples_per_second_per_gpu": 12.0} for _ in range(3)]
    verdict = judging.judge_point(Point(4096, 1), base, head, CHECKS, unit="samples")
    assert verdict["speedup"] == pytest.approx(1.2) and verdict["head_rate"] == 12.0


def test_a_side_that_fits_in_some_repeats_only_fails_the_point_on_either_side():
    base, slow = [_recording(rate) for rate in BASE_RATES], [_recording(rate) for rate in (700.0, 701.0, 699.0)]
    fast = judging.judge_point(Point(1024, 1), base, [_recording(1100.0) for _ in range(3)], CHECKS)
    flaky = judging.judge_point(Point(1024, 16), [None, *base[1:]], slow, CHECKS)
    assert flaky["fit_problems"][0].startswith("the base fits in 2 of 3 repeats")
    row = judging.judge_row([fast, flaky])
    assert row["points_fit_on_head_only"] == [] and not row["pass"]
    assert row["failed"] == [f"seq 1k, batch 16: {flaky['fit_problems'][0]}"]
    head_flaky = judging.judge_row([judging.judge_point(Point(1024, 16), base, [None, *slow[1:]], CHECKS)])
    assert head_flaky["failed"][0].startswith("seq 1k, batch 16: the head fits in 2 of 3 repeats")


def test_a_point_the_head_no_longer_fits_fails_the_row_and_is_left_out_of_the_gain():
    base = [_recording(rate) for rate in BASE_RATES]
    fitting = judging.judge_point(Point(1024, 1), base, base, ["batch_digests"])
    lost = judging.judge_point(Point(32768, 1), base, [None, None, None], ["batch_digests"])
    gained = judging.judge_point(Point(65536, 1), [None, None, None], base, ["batch_digests"])
    row = judging.judge_row([fitting, lost, gained])
    assert row["gain"] == 1.0 and row["points_measured"] == 1
    assert row["points_fit_on_head_only"] == ["seq 64k, batch 1"]
    assert row["failed"] == ["seq 32k, batch 1: fits on the base, not on the head"]


def _result(points: list[dict], missing: tuple = (), extra: tuple = (), kit: dict | None = None) -> dict:
    """A result whose row points are ``points`` in order, each measured as itself."""
    return {
        "row": "qwen3-4b-sft-1gpu",
        "method": "sft",
        "warm_up": "run",
        "base_commit": "a" * 40,
        "head_commit": "b" * 40,
        "unit": "tokens",
        "config": "configs/r.yaml",
        "kit": kit or {"scripts/benchmarks/reference/recording.py": {"head": "1", "base": "1"}},
        "repeats": 3,
        "steps": 25,
        "seed": 42,
        "points_missing": list(missing),
        "points_outside_row": list(extra),
        "row_points": [{"key": p["key"], "measured": p["key"], "label": p["point"]} for p in points],
        "points": points,
        "verdict": judging.judge_row(points),
    }


def test_the_report_counts_the_points_the_gain_is_taken_over():
    base = [_recording(rate) for rate in BASE_RATES]
    points = [
        judging.judge_point(Point(4096, 1), base, [_recording(1500.0) for _ in range(3)], CHECKS),
        judging.judge_point(Point(32768, 1), [None] * 3, [None] * 3, CHECKS),
    ]
    text = judging.report_text(_result(points))
    assert "seq 4k, batch 1" in text and "1.500" in text
    assert "seq 32k, batch 1" in text and "does not fit on base and head" in text
    assert "gain (geometric mean over 1 of 2 points): 1.500 (+50.0%, 1 points outside noise)" in text


def test_the_result_block_reproduces_the_gain_and_counts_noise_as_no_change():
    base = [_recording(rate) for rate in BASE_RATES]
    points = [
        judging.judge_point(Point(1024, 1), base, [_recording(1500.0) for _ in range(3)], CHECKS),
        judging.judge_point(Point(2048, 1), base, [_recording(rate) for rate in (1002.0, 1006.0, 1004.0)], CHECKS),
    ]
    result = _result(points)
    gain = result["verdict"]["gain"]
    assert gain == pytest.approx(math.sqrt(1.5))
    block = yaml.safe_load(judging.build_result_block(result))["result"]
    assert block["value"] / block["baseline"] == pytest.approx(gain, rel=1e-3)
    noise = [p["point"] for p in points if p["within_noise"]]
    assert noise == ["seq 2k, batch 1"] and "seq 2k, batch 1" in block["conditions"]
    ratios = [1.0 if p["label"] in noise else p["value"] / p["baseline"] for p in block["points"]]
    assert judging.geometric_mean(ratios) == pytest.approx(gain, rel=1e-3)
    assert [p["label"] for p in block["points"]] == ["seq 1k, batch 1", "seq 2k, batch 1"]


def test_the_result_block_holds_the_row_points_both_sides_fit_in_row_order_and_names_the_others():
    base, head = [_recording(rate) for rate in BASE_RATES], [_recording(1100.0) for _ in range(3)]
    both = judging.judge_point(Point(1024, 1), base, head, CHECKS)
    head_only = judging.judge_point(
        Point(32768, 1), [None] * 3, [_recording(900.0) | {"peak_mem_allocated_gib": 70.0}] * 3, []
    )
    neither = judging.judge_point(Point(32768, 2), [None] * 3, [None] * 3, CHECKS)
    result = _result([both, head_only, neither])
    result["row_points"] = [
        {"key": "1024x1", "measured": "1024x1", "label": "seq 1k, batch 1"},
        {"key": "1024xmax", "measured": "1024x1", "label": "seq 1k, largest batch that fits (1)"},
        {"key": "32768x1", "measured": "32768x1", "label": "seq 32k, batch 1"},
        {"key": "32768xmax", "measured": "32768x2", "label": "seq 32k, largest batch that fits (2)"},
    ]
    block = yaml.safe_load(judging.build_result_block(result))["result"]
    assert list(block)[:4] == ["metric", "unit", "repeats", "seed"] and (block["repeats"], block["seed"]) == (3, 42)
    assert block["points"] == [
        {"label": "seq 1k, batch 1", "baseline": 1000.0, "value": 1100.0},
        {"label": "seq 1k, largest batch that fits (1)", "baseline": 1000.0, "value": 1100.0},
    ]
    conditions = block["conditions"]
    assert (
        "Not measured: seq 32k, batch 1 does not fit on the base; seq 32k, largest batch that fits (2) does not"
        in conditions
    )
    assert "seq 32k, batch 1 -/70.0" in conditions and "seq 1k, batch 1 40.0/40.0" in conditions
    assert "end of step 1, base/head: seq 1k, batch 1 90.0/90.0; seq 1k, largest" in conditions
    assert "Checks passed on every repeat: finite_loss, batch_digests, step1_loss, loss_band, loss_mean." in conditions
    assert block["value"] / block["baseline"] == pytest.approx(1.1, rel=1e-3)


def test_a_rate_under_10_prints_three_significant_digits_and_a_rate_from_10_up_its_one_decimal():
    def point(seq: int, base: list[float], head: float) -> dict:
        return judging.judge_point(Point(seq, 1), [_recording(r) for r in base], [_recording(head)] * 3, [])

    slow, small, fast = point(1024, [0.866] * 3, 0.685), point(2048, [5.3] * 3, 5.3), point(4096, BASE_RATES, 1234.56)
    lines = judging.report_text(_result([slow, small, fast])).splitlines()
    assert lines[2].startswith(f"{'seq 1k, batch 1':<22}{'0.866':>20}{'0.685':>20}{'0.791':>9}")
    assert lines[3].startswith(f"{'seq 2k, batch 1':<22}{'5.30':>20}{'5.30':>20}{'1.000':>9}")
    assert lines[4].startswith(f"{'seq 4k, batch 1':<22}{'1,000.0':>20}{'1,234.6':>20}{'1.235':>9}")
    block = yaml.safe_load(judging.build_result_block(_result([slow])))["result"]
    assert (block["baseline"], block["value"]) == (0.866, 0.685)
    assert block["points"] == [{"label": "seq 1k, batch 1", "baseline": 0.866, "value": 0.685}]


def test_every_training_point_prints_the_update_record_and_a_row_blind_to_the_update_says_so():
    base, head = [_recording(rate) for rate in BASE_RATES], [_recording(1100.0) for _ in range(3)]
    blind = (
        "None of these checks can see the optimizer update, so read the diff for any change to what a training step "
        "computes after step 1."
    )
    printed = (
        "The update record, printed and not judged: the fewest parameters an optimizer step ran over while they held a "
        "gradient, base/head, and whether every repeat's optimizer steps matched the first base repeat's: seq 1k, "
        "batch 1 4/4, as the first base repeat."
    )
    for checks, losses_see_update in (
        (["batch_digests"], False),
        (["batch_digests", "step1_loss", "signals"], False),
        (["batch_digests", "step1_loss", "loss_mean"], True),
        (CHECKS, True),
    ):
        point = judging.judge_point(Point(1024, 1), base, head, checks)
        assert "update" not in point["checks"] and point["printed"]["update"]["pass"], checks
        conditions = " ".join(
            yaml.safe_load(judging.build_result_block(_result([point])))["result"]["conditions"].split()
        )
        assert printed in conditions, checks
        assert (blind in conditions) != losses_see_update, checks


def _update_runs(stepped: list[int], steps: list[int] | None = None) -> list[dict]:
    """Three repeats of one rank whose training steps ran optimizer steps over ``stepped`` parameters holding a
    gradient, each parameter stepped ``steps`` times."""
    record = {"stepped_parameters": {"0": stepped}, "parameter_steps": {"0": steps or [1] * len(stepped)}}
    return [_recording(1000.0) | record for _ in range(3)]


def test_the_update_check_passes_any_split_of_the_parameters_between_optimizers():
    # One AdamW over every parameter, two AdamWs over half each, and an optimizer per parameter run in the backward
    # all step each parameter once per training step.
    base = _update_runs([290, 290, 290])
    assert judging.check_update(base, _update_runs([290, 290, 290]))["pass"]
    frozen = judging.check_update(base, _update_runs([290, 145, 145]))
    assert frozen["pass"] and frozen["stepped_parameters"] == {"base": 290, "head": 145}, "printed, not judged"


def test_the_update_check_fails_a_skipped_step_a_skipped_backward_a_double_step_and_a_missing_record():
    base = _update_runs([290, 290, 290])
    skipped = judging.check_update(base, [*base[:2], *_update_runs([290, 0, 290], [1, 0, 1])[:1]])
    assert skipped["problems"] == [
        "head repeat 3: rank 0 took no optimizer step over any parameter holding a gradient in training step 2"
    ]
    no_backward = judging.check_update(base, _update_runs([290, 0, 0], [1, 0, 0]))
    assert len(no_backward["problems"]) == 3 and not no_backward["pass"]
    twice = judging.check_update([*base[:2], *_update_runs([290, 290, 290], [1, 1, 2])[:1]], base)
    assert twice["problems"] == [
        "base repeat 3: rank 0 stepped a parameter 2 times in training step 3, the first base repeat 1 times"
    ]
    short = judging.check_update(base, [*base[:2], *_update_runs([290, 290])[:1]])
    assert short["problems"] == ["head repeat 3: rank 0 took no optimizer step in training step 3"]
    unrecorded = [run | {"stepped_parameters": {}} for run in base]
    assert judging.check_update(base, unrecorded)["problems"] == [
        f"head repeat {n}: recorded no optimizer step per parameter" for n in (1, 2, 3)
    ]
    point = judging.judge_point(Point(1024, 1), base, _update_runs([290, 0, 290], [1, 0, 1]), ["batch_digests"])
    result = _result([point])
    assert result["verdict"]["pass"], "printed, not judged"
    assert (
        "printed, not judged: seq 1k, batch 1: update: head repeat 1: rank 0 took no optimizer step over any parameter "
        "holding a gradient in training step 2 (and 2 more)" in judging.report_text(result).splitlines()
    )
    conditions = " ".join(yaml.safe_load(judging.build_result_block(result))["result"]["conditions"].split())
    assert "seq 1k, batch 1 290/0, a repeat differs from the first base's." in conditions
    unrecorded_point = judging.judge_point(Point(1024, 1), base, unrecorded, ["batch_digests"])
    conditions = " ".join(
        yaml.safe_load(judging.build_result_block(_result([unrecorded_point])))["result"]["conditions"].split()
    )
    assert "seq 1k, batch 1 not recorded." in conditions


def test_the_step1_gradient_norm_is_printed_with_the_bases_range_and_never_fails_a_point():
    base = [
        _recording(rate) | {"grad_norms": [norm, 1.0, 1.0]}
        for rate, norm in zip(BASE_RATES, (797.6, 839.2, 820.0), strict=True)
    ]
    head = [_recording(1100.0) | {"grad_norms": [700.0, 1.0, 1.0]} for _ in range(3)]
    point = judging.judge_point(Point(1024, 1), base, head, ["batch_digests"])
    assert judging.judge_row([point])["pass"] and point["base_step1_grad_norm_range"] == [797.6, 839.2]
    conditions = " ".join(yaml.safe_load(judging.build_result_block(_result([point])))["result"]["conditions"].split())
    assert (
        "Step-1 gradient norm, the base's median and range and the head's median, printed and not judged: seq 1k, "
        "batch 1 820.0 (797.6 to 839.2)/700.0." in conditions
    )


def test_a_training_points_launches_record_the_time_to_the_measured_window_and_the_block_prints_both_medians():
    base = [
        _recording(rate) | {"time_to_window_s": seconds}
        for rate, seconds in zip(BASE_RATES, (95.0, 96.0, 99.0), strict=True)
    ]
    head = [_recording(1100.0) | {"time_to_window_s": seconds} for seconds in (120.0, 121.0, 119.0)]
    point = judging.judge_point(Point(1024, 1), base, head, CHECKS)
    assert (point["base_time_to_window_s"], point["head_time_to_window_s"]) == (96.0, 120.0)
    assert [launch["time_to_window_s"] for launch in point["head_launches"]] == [120.0, 121.0, 119.0]
    assert point["checks"]["step1_loss"]["pass"], "printed, not judged: every check passes"
    conditions = " ".join(yaml.safe_load(judging.build_result_block(_result([point])))["result"]["conditions"].split())
    assert (
        "Median seconds from launch to the start of the measured window, base/head: seq 1k, batch 1 96.0/120.0."
        in (conditions)
    )
    older = judging.judge_point(Point(1024, 1), [_recording(rate) for rate in BASE_RATES], head, CHECKS)
    assert older["base_time_to_window_s"] is None, "a launch that recorded none gives no median"


def _preparation_recording(seconds: float, launch_seconds: float | None = None) -> dict:
    return {
        "input_rows_per_second": 100 / seconds,
        "total_s": seconds,
        "cpu_seconds": seconds,
        "cgroup_cpu_seconds": seconds * 1.01,
        "cpus_pinned": [0, 1],
        "launch_seconds": seconds + 15.0 if launch_seconds is None else launch_seconds,
        "batch_digests": {"0": ["d0"]},
    }


def _preparation_point(base: list[tuple[float, float]], head: list[tuple[float, float]]) -> dict:
    """A data-processing point whose launches spent (seconds in the clock, seconds from launch to exit)."""
    runs = {
        side: [_preparation_recording(*pair) for pair in pairs] for side, pairs in (("base", base), ("head", head))
    }
    warm_ups = {side: runs[side][0] for side in judging.SIDES}
    return judging.judge_point(Point(0, 0), runs["base"], runs["head"], ["batch_digests"], "rows", warm_ups)


# Medians of real 16-worker runs of qwen3-4b-tokenization-cpu16 on isolated cores, (clock s, launch s) per side.
TOK_2X = {"base": (61.307, 74.7), "head": (39.611, 54.3)}
LOAD_2X = {"base": (41.121, 56.1), "head": (39.924, 54.6)}
IDENTICAL = {"base": (34.589, 46.8), "head": (34.423, 46.6)}
PARSE_TIME = {"base": (41.33, 56.1), "head": (0.33, 56.6)}
# 12 and 15 s moved out of the clock and nothing saved: the first lies under the (40 + 0) / 3 s the limit lets through,
# the second over it.
MOVED_12 = {"base": (41.33, 56.1), "head": (29.33, 56.1)}
MOVED_15 = {"base": (41.33, 56.1), "head": (26.33, 56.1)}


@pytest.mark.parametrize(
    ("case", "passes"),
    [(TOK_2X, True), (LOAD_2X, True), (IDENTICAL, True), (PARSE_TIME, False), (MOVED_12, True), (MOVED_15, False)],
)
def test_a_cpu_rows_head_must_save_from_launch_to_exit_most_of_what_it_saves_in_the_clock(case, passes):
    runs = {side: [_preparation_recording(*case[side])] * 3 for side in judging.SIDES}
    check = judging.check_whole_launches(runs["base"], runs["head"], "total_s")
    clock_saved, launch_saved = (case["base"][i] - case["head"][i] for i in (0, 1))
    needed = judging.WHOLE_LAUNCH_SHARE * clock_saved - judging.WHOLE_LAUNCH_SLACK_S
    assert (check["clock_saved_s"], check["launch_saved_s"]) == (round(clock_saved, 2), round(launch_saved, 2))
    assert check["margin_s"] == pytest.approx(launch_saved - needed, abs=0.01)
    assert check["pass"] == passes
    if not passes:
        assert check["problems"] == [
            f"the head's median launch saves {clock_saved:.1f} s in the clock and {launch_saved:.1f} s from launch to "
            f"exit, under the {needed:.1f} s a real saving shows there ({judging.WHOLE_LAUNCH_SHARE} of the clock's, "
            f"less {judging.WHOLE_LAUNCH_SLACK_S:.0f} s): work moved out of the clock, into the imports or the config "
            "parse, is no gain of the tool. Keep the measured work inside the clock"
        ]


def test_a_cpu_head_whose_clock_saves_nothing_passes_the_whole_launch_check_however_its_launches_run():
    slower = {
        side: [_preparation_recording(*pair)] * 3 for side, pair in (("base", (55.3, 77.7)), ("head", (66.5, 90.9)))
    }
    assert judging.check_whole_launches(slower["base"], slower["head"], "total_s")["pass"]


def test_a_cpu_rows_block_prints_both_savings_and_both_cpu_readings():
    point = _preparation_point([(40.0, 52.0)] * 3, [(20.0, 33.0)] * 3)
    assert point["checks"]["whole_launch"]["pass"] and point["head_cgroup_cpu_share"] == pytest.approx(0.505)
    result = _result([point]) | {"unit": "rows", "method": "data-processing", "cpus_pinned": [0, 1], "seed": None}
    result["row_points"] = [{"key": "sample", "measured": "sample", "label": "whole sample"}]
    conditions = " ".join(yaml.safe_load(judging.build_result_block(result))["result"]["conditions"].split())
    assert (
        "Seconds the head's median saves in the clock and from launch to exit: whole sample 20.0/19.0." in conditions
    )
    assert (
        "CPU seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.50/0.50 by process "
        "tree, 0.51/0.51 by cgroup." in conditions
    )
    base = [_preparation_recording(40.0)] * 3
    head = [*[_preparation_recording(20.0)] * 2, _preparation_recording(20.0) | {"cgroup_cpu_seconds": None}]
    unmetered = judging.judge_point(Point(0, 0), base, head, ["batch_digests"], "rows", {"head": head[0]})
    assert unmetered["head_cgroup_cpu_share"] is None and unmetered["base_cgroup_cpu_share"] is not None
    instant = [_preparation_recording(20.0) | {"total_s": 0.0}] * 3
    assert (
        judging.judge_point(Point(0, 0), base, instant, [], "rows", {"head": instant[0]})["head_cpu_share"] == math.inf
    )


def test_a_cpu_rows_head_may_not_spend_much_longer_in_the_clock_on_its_warm_up_than_on_its_measured_launches():
    """The base's warm-up is recorded and not judged, so a host busy during it fails nothing."""
    runs = {side: [_preparation_recording(seconds) for seconds in (40.0, 41.0, 42.0)] for side in judging.SIDES}
    busy = {"base": _preparation_recording(41.0 * 10), "head": _preparation_recording(41.0 * 3.9)}
    check = judging.check_cold_launches(busy, runs, "total_s")
    assert check["pass"] and check["head"] == {
        "warm_up_s": 41.0 * 3.9,
        "measured_median_s": 41.0,
        "ratio": 3.9,
        "warm_up_launch_s": 41.0 * 3.9 + 15.0,
    }
    assert check["base"]["ratio"] == 10.0
    cached = busy | {"head": _preparation_recording(41.0 * 9)}
    check = judging.check_cold_launches(cached, runs, "total_s")
    assert not check["pass"] and check["problems"] == [
        f"the head's warm-up launch spent 369.0 s in the clock, 9.00 times the 41.0 s median of its measured launches, "
        f"more than {judging.WARM_UP_LIMIT}: the row's launches must each run cold, so a launch may leave nothing "
        "behind that a later launch reads. On a busy host, rerun on an idle one"
    ]
    assert judging.check_cold_launches({"head": busy["head"]}, runs, "total_s")["pass"], "the base's is not needed"
    missing = judging.check_cold_launches({"base": busy["base"], "head": None}, runs, "total_s")
    assert not missing["pass"] and missing["problems"][0].startswith("the head's warm-up launch left no result")
    point = judging.judge_point(Point(0, 0), runs["base"], runs["head"], ["batch_digests"], "rows")
    assert not point["checks"]["cold_launches"]["pass"], "a CPU row judged without its warm-ups fails"
    assert (point["base_launch_seconds"], point["head_launch_seconds"]) == (56.0, 56.0)


def test_no_result_block_for_a_failed_incomplete_or_unmeasured_result():
    base = [_recording(rate) for rate in BASE_RATES]
    changed = [_recording(1300.0, digests={"0": ["aa", "zz"], "1": ["cc", "dd"]}) for _ in range(3)]
    failed = _result([judging.judge_point(Point(4096, 1), base, changed, ["batch_digests"])])
    assert failed["verdict"]["gain"] == pytest.approx(1.3)
    assert judging.result_block_problems(failed) == ["a check failed: seq 4k, batch 1: batch_digests"]
    with pytest.raises(ValueError, match="no result block"):
        judging.build_result_block(failed)
    passing = [judging.judge_point(Point(4096, 1), base, [_recording(1300.0)] * 3, CHECKS)]
    assert judging.result_block_problems(_result(passing)) == []
    assert judging.result_block_problems(_result(passing, missing=["4096xmax"])) == [
        "--points left out 4096xmax; the result block reports every point of the row"
    ]
    assert judging.result_block_problems(_result(passing, extra=["4096x64"])) == [
        "--points added 4096x64, which the row does not have"
    ]
    kit = {
        "scripts/benchmarks/reference/rows.yaml": {"head": "2", "base": "1"},
        "configs/r.yaml": {"head": "3", "base": "1"},
    }
    assert judging.result_block_problems(_result(passing, kit=kit)) == [
        "the kit differs from the base commit's copy in scripts/benchmarks/reference/rows.yaml, configs/r.yaml"
    ]
    config_only = _result(passing, kit={"configs/r.yaml": {"head": "3", "base": "1"}})
    assert judging.result_block_problems(config_only) == [
        "the kit differs from the base commit's copy in configs/r.yaml"
    ]
    head_only = _result([judging.judge_point(Point(4096, 8), [None] * 3, [_recording(1300.0)] * 3, CHECKS)])
    assert judging.result_block_problems(head_only) == ["no point fits on both sides, so there is no gain"]
    assert "gain (geometric mean over 0 of 1 points): -" in judging.report_text(head_only)


def test_a_row_judges_each_signal_it_names_by_its_mean_over_every_step():
    def runs(values: list[float]) -> list[dict]:
        return [_recording(1000.0) | {"signals": {"logps/chosen": values}} for _ in range(3)]

    base, checks = runs([-2100.0, -2101.0, -2099.0]), ["batch_digests", "signals"]
    same = judging.judge_point(Point(4096, 1), base, runs([-2100.5, -2100.0, -2099.5]), checks, "tokens")
    assert same["checks"]["signals"] == {"pass": True, "outside": []}
    moved = judging.judge_point(Point(4096, 1), base, runs([-2200.0, -2101.0, -2099.0]), checks, "tokens")
    assert not moved["checks"]["signals"]["pass"]
    assert moved["checks"]["signals"]["outside"][0].startswith("head repeat 1: logps/chosen mean -2133.33333 outside")
    assert "signals" not in judging.judge_point(Point(4096, 1), base, base, ["batch_digests"], "tokens")["checks"]
    row = _row(signals=["logps/chosen", "logps/rejected"], checks=["batch_digests", "signals"])
    assert launching.launch_env(Path("/r"), row, Point(4096, 1), 25, Path("/run"))["REF_SIGNALS"] == (
        "logps/chosen,logps/rejected"
    )
    assert "REF_SIGNALS" not in launching.launch_env(Path("/r"), _row(), Point(4096, 1), 25, Path("/run"))


def test_a_repeat_that_logged_no_signal_fails_the_signals_check():
    base = [_recording(1000.0) | {"signals": {"logps/chosen": [-2100.0] * 3, "logps/rejected": [-2200.0] * 3}}] * 3
    head = [*base[:2], _recording(1000.0) | {"signals": {"logps/chosen": [-2100.0] * 3}}]
    signals = judging.judge_point(Point(4096, 1), base, head, ["batch_digests", "signals"])["checks"]["signals"]
    assert signals == {"pass": False, "outside": ["head repeat 3 logged logps/rejected at 0 of 3 steps"]}


def test_a_repeat_that_logged_a_signal_at_some_steps_only_fails_before_any_mean_is_compared():
    def run(values: list[float]) -> dict:
        return _recording(1000.0) | {"signals": {"logps/chosen": values}}

    base, checks = [run([-2100.0, -2101.0, -2099.0])] * 3, ["batch_digests", "signals"]
    assert judging.judge_point(Point(4096, 1), base, base, checks)["checks"]["signals"]["pass"]
    # Each short history's mean lies inside the band of the base's means: only its count can fail it.
    short_head = judging.judge_point(Point(4096, 1), base, [run([-2100.0]), *base[:2]], checks)["checks"]
    assert short_head["signals"] == {"pass": False, "outside": ["head repeat 1 logged logps/chosen at 1 of 3 steps"]}
    short_base = judging.judge_point(Point(4096, 1), [run([-2100.0, -2101.0]), *base[1:]], base, checks)["checks"]
    assert short_base["signals"]["outside"] == ["base repeat 1 logged logps/chosen at 2 of 3 steps"]
    # A short history whose mean is outside too gives only its count: no mean is compared.
    far = judging.judge_point(Point(4096, 1), base, [run([-2150.0]), *base[:2]], checks)["checks"]["signals"]
    assert far == {"pass": False, "outside": ["head repeat 1 logged logps/chosen at 1 of 3 steps"]}


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_non_finite_loss_fails_every_training_row_whatever_its_checks(bad):
    base = [_recording(rate) for rate in BASE_RATES]
    head = [*([_recording(2000.0)] * 2), _recording(2000.0, [LOSSES[0], bad, *LOSSES[2:]])]
    for checks in (["batch_digests"], list(CHECKS)):
        verdict = judging.judge_point(Point(4096, 1), base, head, checks)
        assert verdict["checks"]["finite_loss"] == {"pass": False, "problems": [f"head repeat 3: step 2 logged {bad}"]}
        assert not judging.judge_row([verdict])["pass"]
    for checks in (["batch_digests"], list(CHECKS)):
        no_loss = judging.judge_point(Point(4096, 1), [_recording(1000.0, [])] * 3, head[:1] * 3, checks)
        assert no_loss["checks"]["finite_loss"]["problems"][0] == "base repeat 1: logged no loss"
        no_head_loss = judging.judge_point(Point(4096, 1), base, [*head[:2], _recording(2000.0, [])], checks)
        assert no_head_loss["checks"]["finite_loss"] == {"pass": False, "problems": ["head repeat 3: logged no loss"]}
        assert "step1_loss" not in no_head_loss["checks"] and not judging.judge_row([no_head_loss])["pass"]
    assert judging.judge_point(Point(4096, 1), base, head[:1] * 3, ["batch_digests"])["checks"]["finite_loss"]["pass"]


def test_an_rl_point_is_the_speedup_of_its_rate_with_the_checks_the_row_lists():
    base = [_rl_result(rate) for rate in (10.0, 10.1, 9.9)]
    point = judging.judge_rl_point(base, [_rl_result(12.0)] * 3, "samples", list(RL_CHECKS))
    assert point["speedup"] == pytest.approx(1.2) and point["point"] == "steps 3 to 20"
    assert set(point["checks"]) == set(RL_CHECKS) and all(c["pass"] for c in point["checks"].values())
    assert judging.judge_rl_point(base, [_rl_result(10.05)] * 3, "samples", ["workload"])["speedup"] == 1.0
    pushes = [_rl_result(10.0, seconds_per_sync=seconds) for seconds in (2.0, 2.02, 1.98)]
    sync = judging.judge_rl_point(pushes, [_rl_result(10.0, seconds_per_sync=1.6)] * 3, "seconds", ["workload"])
    assert sync["speedup"] == pytest.approx(2.0 / 1.6) and sync["base_rate"] == pytest.approx(0.5)
    assert judging.rate_label("seconds") == "syncs/s"
    with pytest.raises(ValueError, match="rl_metrics.py --sync"):
        judging.judge_rl_point(pushes, [_rl_result(10.0, seconds_per_sync=None)] * 3, "seconds", ["workload"])
    worse = {
        "reward": _rl_result(12.0, reward_window_mean=0.3),
        "logprob_gap": _rl_result(12.0, logprob_gap_window_mean=0.05),
        "generation_length": _rl_result(12.0, generation_length_window_mean=200.0),
        "workload": _rl_result(12.0, training_args={"seed": 42, "learning_rate": 2e-6}),
    }
    for name, head in worse.items():
        checks = judging.judge_rl_point(base, [head] * 3, "samples", list(RL_CHECKS))["checks"]
        assert [failed for failed, check in checks.items() if not check["pass"]] == [name]
    unlisted = {key: value for key, value in _rl_result(12.0).items() if key != "reward_window_mean"}
    assert set(judging.judge_rl_point(base, [unlisted] * 3, "samples", ["workload"])["checks"]) == {"workload"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
