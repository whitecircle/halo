"""The verdict of a reference row: the noise margin and the speedup, every check of a point's repeats, a point, a row
and an RL row's runs judged, the printed report and the result block, and the record ``measure`` writes of one
launch."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Callable, Mapping, Sequence

import yaml

from scripts.benchmarks.reference import rl_metrics
from scripts.benchmarks.reference.launching import DOES_NOT_FIT
from scripts.benchmarks.reference.rows import CLOCK_KEYS, CPU_UNITS, RATE_KEYS, Point

# What a training launch records beside its rate, and a preparation launch does not.
GPU_RECORD_KEYS = ("peak_mem_allocated_gib", "peak_mem_reserved_gib", "time_to_first_step_s", "time_to_window_s")
# The most a CPU row's head may spend in the clock on its warm-up launch, as a multiple of its measured median: a cache
# that launch leaves for the measured ones makes it the slow one, and a busy host slows an honest one far less.
WARM_UP_LIMIT = 4.0
# A CPU row's head that saves seconds in the clock must save this share of them from launch to exit, less the slack:
# work moved out of the clock into the imports or the config parse leaves the whole launch as long. The slack covers
# how far the two sides' imports and parse scatter between launches.
WHOLE_LAUNCH_SHARE = 0.75
WHOLE_LAUNCH_SLACK_S = 10.0
# What an RL point keeps of each launch's rl_metrics.py result beside its rate.
RL_LAUNCH_KEYS = ("reward_window_mean", "logprob_gap_window_mean", "generation_length_window_mean", "seconds_per_sync")
SIDES = ("base", "head")
MIN_REPEATS = 3
# A point whose medians differ by less than its margin counts as no change. The margin is NOISE_MARGIN on a quiet
# node and widens to NOISE_DEVIATIONS times the typical deviation of the point's own repeats on a busy one.
NOISE_MARGIN = 0.01
NOISE_DEVIATIONS = 4
# bf16 kernels move the step-1 loss by about 1% (scripts/benchmarks/gemma4_sft/PROTOCOL.txt), and later losses more.
STEP1_LOSS_FLOOR = 0.01
LOSS_SERIES_FLOOR = 0.05
LOSS_SPREAD_FACTOR = 2
# The loss band starts at the first step an update shaped, not at the throughput window.
LOSS_BAND_FROM_STEP = 2
# The base ranges each step's band widens by after LOSS_BAND_FROM_STEP at a point whose row declares no
# loss_band_floor for it: on identical code a later step scattered up to 19% at 1,024 tokens, step 2 at most 1.5%.
LOSS_BAND_LATE_SPREADS = 35
# The two sides' mean losses from LOSS_BAND_FROM_STEP on may differ by LOSS_MEAN_FLOOR of the base's, or by k standard
# errors of the difference: (fewest launches a side, k), each k the 99th percentile of identical code on one B300 node.
LOSS_MEAN_FLOOR = 0.005
LOSS_MEAN_SE_K = ((3, 4.55), (5, 3.2))
# A logged signal's mean scatters more than the loss's: 1.21% over 8 identical launches of the embedding row.
SIGNAL_FLOOR = 0.0125
SIGNAL_SPREADS = 3


def repeat_deviation(base: Sequence[float], head: Sequence[float]) -> float:
    """The typical relative distance of a repeat from its side's median: the median over both sides' repeats, the
    middle repeat of an odd-sized side left out because its distance is zero by construction. One slow launch does
    not move it."""
    deviations = []
    for side in (base, head):
        center = statistics.median(side)
        distances = sorted(abs(value - center) / center for value in side)
        deviations += distances[len(side) % 2 :]
    return statistics.median(deviations)


def noise_margin(base: Sequence[float], head: Sequence[float]) -> float:
    """How far apart the two medians must be to count as a change (see :data:`NOISE_MARGIN`)."""
    return max(NOISE_MARGIN, NOISE_DEVIATIONS * repeat_deviation(base, head))


def is_within_noise(base: Sequence[float], head: Sequence[float]) -> bool:
    """Whether the two sides' medians differ by less than :func:`noise_margin`. Medians, so that one slow launch
    among a side's repeats neither hides a real change nor makes one."""
    return abs(statistics.median(head) / statistics.median(base) - 1) < noise_margin(base, head)


def speedup(base: Sequence[float], head: Sequence[float]) -> float:
    """Head median over base median from at least :data:`MIN_REPEATS` repeats per side; exactly 1.0 within noise."""
    if min(len(base), len(head)) < MIN_REPEATS:
        raise ValueError(f"a speedup needs {MIN_REPEATS} repeats per side, got {len(base)} and {len(head)}")
    return 1.0 if is_within_noise(base, head) else statistics.median(head) / statistics.median(base)


def geometric_mean(values: Sequence[float]) -> float:
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"a geometric mean needs positive values, got {list(values)}")
    return math.exp(statistics.fmean(math.log(value) for value in values))


def compare_digests(base: Mapping[str, list[str]], head: Mapping[str, list[str]]) -> list[str]:
    """Every rank whose micro-batch digests differ, with the first differing micro-batch, and every side or rank that
    recorded no micro-batch; ``[]`` when both sides recorded the same, non-empty digests."""
    if not base or not head:
        return [f"{side} recorded no micro-batch" for side, digests in (("base", base), ("head", head)) if not digests]
    problems = []
    for rank in sorted(base.keys() | head.keys(), key=int):
        if rank not in base or rank not in head:
            problems.append(f"rank {rank}: only in {'base' if rank in base else 'head'}")
            continue
        ours, theirs = base[rank], head[rank]
        if not ours or not theirs:
            problems.append(f"rank {rank}: no micro-batch recorded")
        elif ours != theirs:
            first = next((i for i, (a, b) in enumerate(zip(ours, theirs, strict=False)) if a != b), None)
            where = f"micro-batch {first}" if first is not None else f"{len(ours)} vs {len(theirs)} micro-batches"
            problems.append(f"rank {rank}: differs from {where} on")
    return problems


def _relative_band(values: Sequence[float], floor: float, spreads: float) -> tuple[float, float]:
    """The repeats' range widened by the larger of ``floor`` times their median and ``spreads`` times that range."""
    median = statistics.median(values)
    width = max(floor * abs(median), spreads * (max(values) - min(values)))
    return min(values) - width, max(values) + width


def _has_finite_window(windows: Sequence[Sequence[float | None]]) -> bool:
    return all(window and None not in window and all(math.isfinite(value) for value in window) for window in windows)


def check_step1_loss(base: Sequence[float], head: Sequence[float]) -> dict:
    """Every head repeat's step-1 loss inside the band of the base repeats'. A non-finite loss lies outside every
    band."""
    low, high = _relative_band(base, STEP1_LOSS_FLOOR, LOSS_SPREAD_FACTOR)
    outside = [
        f"head repeat {index + 1}: {loss:.4f} outside {low:.4f} .. {high:.4f}"
        for index, loss in enumerate(head)
        if not low <= loss <= high
    ]
    return {"head": list(head), "band": [low, high], "outside": outside, "pass": not outside}


def check_loss_band(
    base: Sequence[Sequence[float | None]], head: Sequence[float | None], row_floor: float | None
) -> dict:
    """Each step of one head repeat's loss from :data:`LOSS_BAND_FROM_STEP` on held to the base repeats' range at that
    step, widened by the larger of a floor times their median and a multiple of that range: the first such step by
    :data:`LOSS_SERIES_FLOOR` and :data:`LOSS_SPREAD_FACTOR`, every later one by ``row_floor`` (the row's
    ``loss_band_floor`` at this point) and :data:`LOSS_SPREAD_FACTOR`, or with no row floor by
    :data:`LOSS_SERIES_FLOOR` and :data:`LOSS_BAND_LATE_SPREADS`. A series of another length, or a step where a repeat
    logged no value or a non-finite one, fails."""
    if any(len(series) != len(head) for series in base):
        return {"pass": False, "outside": [f"the base logged {[len(s) for s in base]} values, the head {len(head)}"]}
    later = (LOSS_SERIES_FLOOR, LOSS_BAND_LATE_SPREADS) if row_floor is None else (row_floor, LOSS_SPREAD_FACTOR)
    outside = []
    for index in range(LOSS_BAND_FROM_STEP - 1, len(head)):
        values = [series[index] for series in base]
        if head[index] is None or None in values:
            outside.append(f"step {index + 1}: a repeat logged no value")
            continue
        if not all(math.isfinite(value) for value in (head[index], *values)):
            outside.append(f"step {index + 1}: a non-finite value (base {values}, head {head[index]})")
            continue
        first = index == LOSS_BAND_FROM_STEP - 1
        low, high = _relative_band(values, *((LOSS_SERIES_FLOOR, LOSS_SPREAD_FACTOR) if first else later))
        if not low <= head[index] <= high:
            outside.append(f"step {index + 1}: {head[index]:.4f} outside {low:.4f} .. {high:.4f}")
    return {"pass": not outside, "outside": outside}


def check_loss_mean(base: Sequence[Sequence[float | None]], head: Sequence[Sequence[float | None]]) -> dict:
    """The head launches' average of each launch's mean loss from :data:`LOSS_BAND_FROM_STEP` to the end against the
    base launches'. The two may differ by the larger of :data:`LOSS_MEAN_FLOOR` times the base's and k standard errors
    of the difference, s * sqrt(2 / n): n is the launches a side, s pools the two sides' sample variances of their
    launches' means and k is :data:`LOSS_MEAN_SE_K`'s for n. Launches that agree to the bit add no error, so the floor
    alone then holds. A launch with a step of no finite value fails. Raises ValueError for sides of unequal size or of
    fewer launches than the smallest count k is calibrated for."""
    n, fewest = len(base), LOSS_MEAN_SE_K[0][0]
    if len(head) != n or n < fewest:
        raise ValueError(
            f"loss_mean compares {len(base)} base launches with {len(head)} head launches: its k is calibrated for "
            f"sides of equal size, at least {fewest} launches each, which compare.py run gives"
        )
    windows = [list(series[LOSS_BAND_FROM_STEP - 1 :]) for series in (*base, *head)]
    if not _has_finite_window(windows):
        return {"pass": False, "outside": ["a launch has a step with no finite value"]}
    means = [statistics.fmean(window) for window in windows]
    base_mean, head_mean = statistics.fmean(means[:n]), statistics.fmean(means[n:])
    k = next(k for least, k in reversed(LOSS_MEAN_SE_K) if n >= least)
    deviation = math.sqrt((statistics.variance(means[:n]) + statistics.variance(means[n:])) / 2)
    allowed = max(LOSS_MEAN_FLOOR * abs(base_mean), k * deviation * math.sqrt(2 / n))
    verdict = {"base_mean": base_mean, "head_mean": head_mean, "allowed": allowed, "outside": []}
    if abs(head_mean - base_mean) > allowed:
        most = LOSS_MEAN_SE_K[-1][0]
        remedy = (
            f"identical code fails this in under 1 of 100 runs, so if the change should train the same, rerun with "
            f"--repeats {most}: more launches a side shrink the standard error"
            if n < most
            else "the head trains differently from the base after step 1"
        )
        verdict["outside"].append(
            f"the head launches' mean loss {head_mean:.5f} is {head_mean - base_mean:+.5f} from the base's "
            f"{base_mean:.5f}, past the {allowed:.5f} allowed: the larger of {LOSS_MEAN_FLOOR:.1%} of the base's and "
            f"{k} standard errors of the difference at {n} launches a side; {remedy}"
        )
    return {"pass": not verdict["outside"], **verdict}


def check_signal_mean(base: Sequence[Sequence[float | None]], head: Sequence[float | None]) -> dict:
    """One head repeat's mean of a signal over every step held to the range of the base repeats' means, widened by the
    larger of :data:`SIGNAL_FLOOR` times their median and :data:`SIGNAL_SPREADS` times that range. A step with no value
    or a non-finite one fails."""
    windows = [list(series) for series in (*base, head)]
    if not _has_finite_window(windows):
        return {"pass": False, "outside": ["a repeat has a step with no finite value"]}
    *base_means, head_mean = (statistics.fmean(window) for window in windows)
    low, high = _relative_band(base_means, SIGNAL_FLOOR, SIGNAL_SPREADS)
    outside = [] if low <= head_mean <= high else [f"mean {head_mean:.5f} outside {low:.5f} .. {high:.5f}"]
    return {"pass": not outside, "outside": outside}


def check_order(base: Mapping[str, list[int]], head: Mapping[str, list[int]]) -> dict:
    """Every micro-batch is a canonical row (no -1) and each rank trains the base's rows in the base's order."""
    misses = sorted(rank for rank, rows in head.items() if -1 in rows)
    differs = sorted(rank for rank in base.keys() | head.keys() if base.get(rank) != head.get(rank))
    return {"pass": not misses and not differs, "ranks_with_misses": misses, "ranks_differing": differs}


def _rates(point: Point, side: str, runs: Sequence[dict], key: str) -> list[float]:
    rates = [run[key] for run in runs]
    if any(rate is None or rate <= 0 for rate in rates):
        raise ValueError(
            f"{point.label}: a {side} launch measured no {key} ({rates}): it trained no step in its measured window, "
            f"or its batches hold no key recording.py counts"
        )
    return rates


def _window_statistic(values: Sequence[float | None], statistic: Callable[[Sequence[float]], float]) -> float | None:
    window = [value for value in values[LOSS_BAND_FROM_STEP - 1 :] if value is not None and math.isfinite(value)]
    return statistic(window) if window else None


def _step1_grad_norm(run: Mapping) -> float | None:
    return (run.get("grad_norms") or [None])[0]


def _repeat_record(run: Mapping, unit: str) -> dict:
    """One repeat's rate in ``unit`` and launch directory, with the memory and the times to the first step and to the
    measured window of a training launch and its loss statistics, or the clock's seconds, the CPU seconds by process
    tree and by cgroup and the whole launch's seconds of a preparation launch. The gradient norm after step 1 is
    reported, not judged: on identical code it spikes severalfold at single steps."""
    record = {RATE_KEYS[unit]: run[RATE_KEYS[unit]]} | {name: run[name] for name in GPU_RECORD_KEYS if name in run}
    if unit in CPU_UNITS:
        record |= {name: run[name] for name in (CLOCK_KEYS[unit], "cpu_seconds", "launch_seconds")}
        record["cgroup_cpu_seconds"] = run.get("cgroup_cpu_seconds")
    if run.get("losses"):
        record |= {
            "step1_loss": run["losses"][0],
            "loss_mean": _window_statistic(run["losses"], statistics.fmean),
            "step1_grad_norm": _step1_grad_norm(run),
            "grad_norm_median": _window_statistic(run.get("grad_norms", ()), statistics.median),
        }
    return record | {"dir": run.get("launch_dir")}


def _median_or_none(values: Sequence[float | None]) -> float | None:
    return None if None in values else statistics.median(values)


def _pinned_cpu_share(runs: Sequence[Mapping], key: str, cpu_key: str) -> float | None:
    """The median over ``runs`` of the CPU seconds under ``cpu_key`` per pinned CPU per second of the clock (``key``),
    infinite for a clock that read 0; None when a run has none."""
    shares = []
    for run in runs:
        if run.get(cpu_key) is None:
            return None
        shares.append(run[cpu_key] / len(run["cpus_pinned"]) / run[key] if run[key] > 0 else math.inf)
    return statistics.median(shares)


def _named_repeats(base_runs: Sequence[dict], head_runs: Sequence[dict]) -> list[tuple[str, dict]]:
    return [
        (f"{side} repeat {index + 1}", run)
        for side, runs in (("base", base_runs), ("head", head_runs))
        for index, run in enumerate(runs)
    ]


def preparation_inputs(run: Mapping) -> dict:
    """What every launch of a preparation row has to share: the tokenizer, the sample's bytes, the worker count, the
    pinned CPUs and the digested columns. A key the launch did not record is None."""
    return {
        "tokenizer_sha256": run.get("tokenizer_sha256"),
        "sample_sha256": (run.get("sample") or {}).get("file_sha256"),
        "workers": run.get("workers"),
        "cpus_pinned": run.get("cpus_pinned"),
        "digest_columns": run.get("digest_columns"),
    }


def _preparation_inputs_check(base_runs: Sequence[dict], head_runs: Sequence[dict]) -> dict:
    """Every repeat of either side measured with the first base repeat's :func:`preparation_inputs`; each that differs
    names the inputs it differs in."""
    reference, differing = preparation_inputs(base_runs[0]), {}
    for name, run in _named_repeats(base_runs, head_runs):
        inputs = preparation_inputs(run)
        if changed := {key: value for key, value in inputs.items() if value != reference[key]}:
            differing[name] = changed
    return {"pass": not differing, "base": reference, "repeats": differing}


def check_cold_launches(
    warm_ups: Mapping[str, Mapping | None], runs: Mapping[str, Sequence[Mapping]], key: str
) -> dict:
    """The head's warm-up launch spent at most :data:`WARM_UP_LIMIT` times the median of the head's measured launches
    in the clock (``key``): a launch that leaves a cache behind for the later ones is the slow one. A head whose warm-up
    left no result fails, since then no launch shows that its launches ran cold. The base's ratio is recorded and not
    judged: the base is the reference commit, and a cache of its own would only lower the head's gain. Each side's
    record holds its warm-up's seconds from launch to exit too."""
    results = {}
    for side in (side for side in SIDES if warm_ups.get(side) is not None):
        seconds, median = warm_ups[side][key], statistics.median(run[key] for run in runs[side])
        ratio = seconds / median if median > 0 else math.inf
        results[side] = {
            "warm_up_s": seconds,
            "measured_median_s": median,
            "ratio": round(ratio, 3),
            "warm_up_launch_s": warm_ups[side]["launch_seconds"],
        }
    problems = []
    if (head := results.get("head")) is None:
        problems.append(
            "the head's warm-up launch left no result under this run's settings, so nothing shows its launches ran "
            "cold: a warm-up stopped or failed before it finished keeps none, since what it left could speed up the "
            "launches after it. Run again with a new --out, in a fresh container"
        )
    elif head["ratio"] > WARM_UP_LIMIT:
        problems.append(
            f"the head's warm-up launch spent {head['warm_up_s']:.1f} s in the clock, {head['ratio']:.2f} times the "
            f"{head['measured_median_s']:.1f} s median of its measured launches, more than {WARM_UP_LIMIT}: the row's "
            "launches must each run cold, so a launch may leave nothing behind that a later launch reads. On a busy "
            "host, rerun on an idle one"
        )
    return {"limit": WARM_UP_LIMIT, **results, "problems": problems, "pass": not problems}


def _digest_and_order_checks(base_runs: Sequence[dict], head_runs: Sequence[dict]) -> dict:
    """Every repeat of either side held to the first base repeat's micro-batch digests and canonical rows."""
    reference = base_runs[0]
    labelled = _named_repeats(base_runs, head_runs)
    problems = [
        f"{name}: {problem}"
        for name, run in labelled
        for problem in compare_digests(reference["batch_digests"], run["batch_digests"])
    ]
    results = {"batch_digests": {"pass": not problems, "problems": problems}}
    if "order_verification" in reference:
        rows = reference["order_verification"]["canonical_rows_by_rank"]
        verdicts = {
            name: check_order(rows, run.get("order_verification", {}).get("canonical_rows_by_rank", {}))
            for name, run in labelled
        }
        failing = {name: verdict for name, verdict in verdicts.items() if not verdict["pass"]}
        results["order"] = {"pass": not failing, "repeats": failing}
    if "data_verification" in reference:
        # Each trained row's labels against its canonical row: a base that misses fails as well, since the row's
        # data then is not what data.py built.
        mismatched = {
            name: run.get("data_verification", {"result": "not recorded"})
            for name, run in labelled
            if run.get("data_verification", {}).get("result") != "exact match"
        }
        results["data"] = {"pass": not mismatched, "repeats": mismatched}
    return results


def check_finite_losses(base_runs: Sequence[dict], head_runs: Sequence[dict]) -> dict:
    """Every repeat of either side logged a finite loss at every step; each that did not is named with its first such
    step."""
    problems = []
    for name, run in _named_repeats(base_runs, head_runs):
        losses = run.get("losses") or []
        if not losses:
            problems.append(f"{name}: logged no loss")
        elif bad := next((step for step, loss in enumerate(losses, 1) if loss is None or not math.isfinite(loss)), 0):
            problems.append(f"{name}: step {bad} logged {losses[bad - 1]}")
    return {"pass": not problems, "problems": problems}


def _training_steps(run: Mapping, rank: str) -> list[tuple[bool, int]]:
    """Per training step of ``rank`` in ``run``: whether an optimizer step ran over a parameter holding a gradient,
    and the most optimizer steps one parameter took."""
    counts, steps = run["stepped_parameters"].get(rank, []), run["parameter_steps"].get(rank, [])
    return [(count > 0, most) for count, most in zip(counts, steps, strict=False)]


def _update_problems(reference: Mapping, recorded: Mapping) -> list[str]:
    """Each rank of ``recorded`` whose training steps differ from ``reference``'s (:func:`_training_steps`), at the
    first training step they differ in."""
    problems = []
    for rank in sorted(reference["stepped_parameters"].keys() | recorded["stepped_parameters"].keys(), key=int):
        ours, theirs = _training_steps(reference, rank), _training_steps(recorded, rank)
        if ours == theirs:
            continue
        step = next(
            (i for i, (a, b) in enumerate(zip(ours, theirs, strict=False)) if a != b), min(len(ours), len(theirs))
        )
        if step >= len(theirs):
            problems.append(f"rank {rank} took no optimizer step in training step {step + 1}")
        elif step >= len(ours) or theirs[step][0] != ours[step][0]:
            took = "an optimizer step over" if theirs[step][0] else "no optimizer step over any"
            problems.append(f"rank {rank} took {took} parameter holding a gradient in training step {step + 1}")
        else:
            problems.append(
                f"rank {rank} stepped a parameter {theirs[step][1]} times in training step {step + 1}, the first base "
                f"repeat {ours[step][1]} times"
            )
    return problems


def check_update(base_runs: Sequence[dict], head_runs: Sequence[dict]) -> dict:
    """Whether in every training step, rank by rank, every repeat of either side ran an optimizer step over a parameter
    holding a gradient where the first base repeat did, and stepped its most-stepped parameter as often. How the
    parameters are split between optimizers does not count. A repeat that recorded neither fails. ``stepped_parameters``
    is each side's fewest parameters an optimizer step ran over with a gradient, over its repeats, ranks and training
    steps."""
    named = _named_repeats(base_runs, head_runs)
    keys = ("stepped_parameters", "parameter_steps")
    if problems := [
        f"{name}: recorded no optimizer step per parameter" for name, run in named if not all(run.get(k) for k in keys)
    ]:
        return {"pass": False, "problems": problems}
    problems = [f"{name}: {problem}" for name, run in named for problem in _update_problems(base_runs[0], run)]
    fewest = {
        side: min(
            (count for run in runs for counts in run["stepped_parameters"].values() for count in counts), default=0
        )
        for side, runs in (("base", base_runs), ("head", head_runs))
    }
    return {"pass": not problems, "problems": problems, "stepped_parameters": fewest}


def check_whole_launches(base_runs: Sequence[dict], head_runs: Sequence[dict], key: str) -> dict:
    """The seconds the head's median launch saves from launch to exit cover :data:`WHOLE_LAUNCH_SHARE` of what its
    median saves in the clock (``key``), less :data:`WHOLE_LAUNCH_SLACK_S`. A head whose clock saves nothing passes.
    ``margin_s`` is how far the launch saving lies above what it needs."""
    medians = {
        side: (statistics.median(run[key] for run in runs), statistics.median(run["launch_seconds"] for run in runs))
        for side, runs in (("base", base_runs), ("head", head_runs))
    }
    clock_saved = medians["base"][0] - medians["head"][0]
    launch_saved = medians["base"][1] - medians["head"][1]
    needed = WHOLE_LAUNCH_SHARE * clock_saved - WHOLE_LAUNCH_SLACK_S
    problems = []
    if clock_saved > 0 and launch_saved < needed:
        problems.append(
            f"the head's median launch saves {clock_saved:.1f} s in the clock and {launch_saved:.1f} s from launch to "
            f"exit, under the {needed:.1f} s a real saving shows there ({WHOLE_LAUNCH_SHARE} of the clock's, less "
            f"{WHOLE_LAUNCH_SLACK_S:.0f} s): work moved out of the clock, into the imports or the config parse, is no "
            "gain of the tool. Keep the measured work inside the clock"
        )
    return {
        "clock_saved_s": round(clock_saved, 2),
        "launch_saved_s": round(launch_saved, 2),
        "needed_s": round(needed, 2),
        "margin_s": round(launch_saved - needed, 2),
        "problems": problems,
        "pass": not problems,
    }


def _signal_outside(base_runs: Sequence[dict], head_runs: Sequence[dict]) -> list[str]:
    """Each head repeat's ``signals`` check problems, by the names the first base repeat logged; a repeat of either
    side that did not log one of them once per step it trained is a problem too, and then no mean is compared."""
    names = sorted(base_runs[0].get("signals", {}))
    outside = [
        f"{label} logged {name} at {logged} of {run['num_steps']} steps"
        for label, run in _named_repeats(base_runs, head_runs)
        for name in names
        if (logged := len(run.get("signals", {}).get(name, []))) != run["num_steps"]
    ]
    if outside:
        return outside
    return [
        f"head repeat {index + 1}: {name} {problem}"
        for name in names
        for index, run in enumerate(head_runs)
        for problem in check_signal_mean([r["signals"][name] for r in base_runs], run["signals"][name])["outside"]
    ]


def judge_point(
    point: Point,
    base: Sequence[dict | None],
    head: Sequence[dict | None],
    checks: Sequence[str],
    unit: str = "tokens",
    warm_ups: Mapping[str, Mapping | None] | None = None,
    loss_band_floor: float | None = None,
) -> dict:
    """One point's verdict from its launches' ``recording.py`` or ``preparation.py`` results (None for a launch that
    did not fit), its rate in ``unit`` per second, per GPU for a training row. Every repeat is judged: one head repeat
    outside a check fails the point, and ``loss_mean`` holds the head's launches together to the base's
    (:func:`check_loss_mean`). ``loss_band_floor`` is the row's floor for this point from step 3 on, None where the row
    declares none (:func:`check_loss_band`). A side fits when every repeat fits and does not fit when none does; a side
    that fits in some repeats only is listed in ``fit_problems``, which fail the point. A training row's point holds
    every repeat to a finite loss at every step (check ``finite_loss``) whatever ``checks`` lists, and records under
    ``printed``, without judging it, whether its optimizer steps ran over the parameters holding a gradient as the
    base's did (``update``, :func:`check_update`). A preparation row's point records each side's median seconds per
    whole launch and share of its pinned CPUs instead of memory and start times, its launches must share their
    :func:`preparation_inputs` (check ``inputs``), the head's warm-up result in ``warm_ups`` must show its launches ran
    cold (check ``cold_launches``, :func:`check_cold_launches`), and its saving in the clock must show from launch to
    exit (check ``whole_launch``, :func:`check_whole_launches`)."""
    gpu = unit not in CPU_UNITS
    verdict = {"point": point.label, "key": point.key, "fit_problems": []}
    fitting = {side: [r for r in results if r is not None] for side, results in (("base", base), ("head", head))}
    for side, results in fitting.items():
        repeats = len(base if side == "base" else head)
        verdict[f"{side}_fits"] = len(results) == repeats
        if gpu:
            verdict[f"{side}_peak_allocated_gib"] = max((r["peak_mem_allocated_gib"] for r in results), default=None)
        if 0 < len(results) < repeats:
            verdict["fit_problems"].append(
                f"the {side} fits in {len(results)} of {repeats} repeats: the batch sits at the memory limit, so the "
                "point measures nothing stable; rerun on an idle node"
            )
    rates = {}
    for side in (side for side in SIDES if verdict[f"{side}_fits"]):
        rates[side] = _rates(point, side, fitting[side], RATE_KEYS[unit])
        verdict[f"{side}_rate"] = statistics.median(rates[side])
        verdict[f"{side}_repeats"] = rates[side]
        if gpu:
            for name in ("time_to_first_step_s", "time_to_window_s"):
                verdict[f"{side}_{name}"] = _median_or_none([r.get(name) for r in fitting[side]])
            norms = [_step1_grad_norm(r) for r in fitting[side]]
            verdict[f"{side}_step1_grad_norm"] = _median_or_none(norms)
            verdict[f"{side}_step1_grad_norm_range"] = None if None in norms else [min(norms), max(norms)]
        else:
            verdict[f"{side}_launch_seconds"] = statistics.median(r["launch_seconds"] for r in fitting[side])
            clock = CLOCK_KEYS[unit]
            verdict[f"{side}_cpu_share"] = _pinned_cpu_share(fitting[side], clock, "cpu_seconds")
            verdict[f"{side}_cgroup_cpu_share"] = _pinned_cpu_share(fitting[side], clock, "cgroup_cpu_seconds")
        verdict[f"{side}_launches"] = [_repeat_record(run, unit) for run in fitting[side]]
    if verdict["fit_problems"] or len(rates) < len(SIDES):
        return verdict
    verdict["noise_margin"] = noise_margin(rates["base"], rates["head"])
    verdict["within_noise"] = is_within_noise(rates["base"], rates["head"])
    verdict["speedup"] = speedup(rates["base"], rates["head"])
    base_runs, head_runs = fitting["base"], fitting["head"]
    results = (
        {"finite_loss": check_finite_losses(base_runs, head_runs)}
        if gpu
        else {"inputs": _preparation_inputs_check(base_runs, head_runs)}
    )
    if "batch_digests" in checks:
        results |= _digest_and_order_checks(base_runs, head_runs)
    if not gpu:
        runs = {"base": base_runs, "head": head_runs}
        results["cold_launches"] = check_cold_launches(warm_ups or {}, runs, CLOCK_KEYS[unit])
        results["whole_launch"] = check_whole_launches(base_runs, head_runs, CLOCK_KEYS[unit])
    # A repeat that logged no loss fails finite_loss, which names it.
    if "step1_loss" in checks and all(r["losses"] for r in (*base_runs, *head_runs)):
        results["step1_loss"] = check_step1_loss(
            [r["losses"][0] for r in base_runs], [r["losses"][0] for r in head_runs]
        )
    # Read only for a listed loss check: a preparation launch logs no loss.
    if "loss_band" in checks:
        outside = [
            f"head repeat {index + 1}: {problem}"
            for index, run in enumerate(head_runs)
            for problem in check_loss_band([r["losses"] for r in base_runs], run["losses"], loss_band_floor)["outside"]
        ]
        results["loss_band"] = {"pass": not outside, "outside": outside}
    if "loss_mean" in checks:
        results["loss_mean"] = check_loss_mean([r["losses"] for r in base_runs], [r["losses"] for r in head_runs])
    if "signals" in checks:
        outside = _signal_outside(base_runs, head_runs)
        results["signals"] = {"pass": not outside, "outside": outside}
    verdict["checks"] = results
    if gpu:
        # Printed, not judged, until identical code has passed it on GPU rows: judging it moves it into results.
        verdict["printed"] = {"update": check_update(base_runs, head_runs)}
    return verdict


def _measured(points: Sequence[Mapping]) -> list[Mapping]:
    return [point for point in points if point["base_fits"] and point["head_fits"]]


def judge_row(points: Sequence[dict]) -> dict:
    """The gain (geometric mean of the speedups of the points both sides fit), how many of them lie outside noise,
    the points only the head fits, and whether every check passed. A point the base fits and the head does not, or
    one a side fits in some repeats only, fails."""
    measured = _measured(points)
    never = {side: {p["point"] for p in points if not p[f"{side}_fits"] and not p["fit_problems"]} for side in SIDES}
    failed = [f"{p['point']}: {name}" for p in measured for name, c in p["checks"].items() if not c["pass"]]
    failed += [f"{p['point']}: {problem}" for p in points for problem in p["fit_problems"]]
    failed += [
        f"{p['point']}: fits on the base, not on the head"
        for p in points
        if p["point"] in never["head"] and p["base_fits"]
    ]
    return {
        "gain": geometric_mean([p["speedup"] for p in measured]) if measured else None,
        "points_measured": len(measured),
        "points_outside_noise": sum(not p["within_noise"] for p in measured),
        "points_fit_on_head_only": [p["point"] for p in points if p["point"] in never["base"] - never["head"]],
        "failed": failed,
        "pass": not failed and bool(measured),
    }


def _rl_rate(result: Mapping, unit: str) -> float:
    """An RL run's rate from its rl_metrics.py result: samples per second per GPU, or for a weight-sync row pushes per
    second, 1 / its median seconds per push, so that a faster push is a gain under the same noise rule."""
    if unit != "seconds":
        return result[RATE_KEYS[unit]]
    seconds = result["seconds_per_sync"]
    if seconds is None or seconds <= 0:
        raise ValueError(
            f"{result['result_file']} holds seconds_per_sync {seconds!r}: the run logged no weight push in its "
            "measured window; score each launch of a weight-sync row with rl_metrics.py --sync"
        )
    return 1 / seconds


def judge_rl_point(base: Sequence[Mapping], head: Sequence[Mapping], unit: str, checks: Sequence[str]) -> dict:
    """The verdict of an RL row's runs from their rl_metrics.py results: one point, the measured window of steps, its
    speedup under :func:`judge_point`'s noise rule, and the row's ``checks`` among :data:`RL_CHECKS`, each judged by
    rl_metrics.py over every repeat."""
    verdict = {
        "point": f"steps {base[0]['measured_from_step']} to {base[0]['num_steps']}",
        "key": "run",
        "fit_problems": [],
        "base_fits": True,
        "head_fits": True,
    }
    rates = {}
    for side, results in (("base", base), ("head", head)):
        rates[side] = [_rl_rate(result, unit) for result in results]
        verdict |= {f"{side}_rate": statistics.median(rates[side]), f"{side}_repeats": rates[side]}
        verdict[f"{side}_launches"] = [
            {key: result.get(key) for key in RL_LAUNCH_KEYS} | {"rate": rate, "file": result["result_file"]}
            for result, rate in zip(results, rates[side], strict=True)
        ]
    verdict["noise_margin"] = noise_margin(rates["base"], rates["head"])
    verdict["within_noise"] = is_within_noise(rates["base"], rates["head"])
    verdict["speedup"] = speedup(rates["base"], rates["head"])

    def means(key: str) -> tuple[list[float], list[float]]:
        return [result[key] for result in base], [result[key] for result in head]

    known = {
        "workload": lambda: rl_metrics.check_workload(base, head),
        "reward": lambda: rl_metrics.check_reward(*means("reward_window_mean")),
        "logprob_gap": lambda: rl_metrics.check_logprob_gap(*means("logprob_gap_window_mean")),
        "generation_length": lambda: rl_metrics.check_generation_length(*means("generation_length_window_mean")),
    }
    verdict["checks"] = {name: known[name]() for name in checks}
    return verdict


def _number(value, digits: int = 1) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def _rate_digits(rate: float | None, unit: str) -> int:
    """The decimals a rate in ``unit`` prints with: three significant digits below 10, else 3 for weight pushes per
    second and 1 for every other unit."""
    if rate is not None and 0 < abs(rate) < 10:
        return 2 - math.floor(math.log10(abs(rate)))
    return 3 if unit == "seconds" else 1


def rate_label(unit: str) -> str:
    """The rate of ``unit`` as the report and the block print it: per GPU for a training or RL row, per process (on
    its pinned CPUs) for a preparation row, and weight pushes per second for a weight-sync row."""
    if unit == "seconds":
        return "syncs/s"
    return f"{unit}/s" if unit in CPU_UNITS else f"{unit}/s/GPU"


def _cpu_ranges(cpus: Sequence[int]) -> str:
    """``[0, 1, 2, 5]`` as ``0-2,5``."""
    ranges: list[list[int]] = []
    for cpu in cpus:
        if ranges and cpu == ranges[-1][1] + 1:
            ranges[-1][1] = cpu
        else:
            ranges.append([cpu, cpu])
    return ",".join(str(low) if low == high else f"{low}-{high}" for low, high in ranges)


def _records_memory(result: Mapping) -> bool:
    """Whether ``result``'s points hold each side's peak memory: a training row's do, a preparation or RL row's not."""
    return any("base_peak_allocated_gib" in p for p in result["points"])


def report_text(result: Mapping) -> str:
    """The table ``run``, ``rl`` and ``report`` print: one line per point, then the gain, every failed check, the first
    problem of each record printed and not judged, and the kit files that differ from the base's copy. Only a training
    row's lines have memory columns; a preparation row's CPUs come first."""
    memory, rate, unit = _records_memory(result), rate_label(result["unit"]), result["unit"]
    header = f"{'point':<22}{'base ' + rate:>20}{'head ' + rate:>20}{'speedup':>9}"
    header += f"{'base GiB':>10}{'head GiB':>10}  checks" if memory else "  checks"
    lines = [f"{result['row']}: base {result['base_commit'][:12]}, head {result['head_commit'][:12]}"]
    if result["unit"] in CPU_UNITS:
        lines.append(
            f"CPU only: {len(result['cpus_pinned'])} map workers on CPUs {_cpu_ranges(result['cpus_pinned'])}"
        )
    lines.append(header)
    for p in result["points"]:
        if p["fit_problems"]:
            note = "fits in some repeats only"
        elif not (p["base_fits"] and p["head_fits"]):
            note = f"{DOES_NOT_FIT} on {' and '.join(side for side in SIDES if not p[f'{side}_fits'])}"
        else:
            note = ", ".join(f"{name} {'ok' if c['pass'] else 'FAIL'}" for name, c in p["checks"].items())
            note += " (within noise)" if p["within_noise"] else ""
        peaks = (
            f"{_number(p['base_peak_allocated_gib']):>10}{_number(p['head_peak_allocated_gib']):>10}" if memory else ""
        )
        rates = "".join(f"{_number(r, _rate_digits(r, unit)):>20}" for r in (p.get(f"{s}_rate") for s in SIDES))
        lines.append(f"{p['point']:<22}{rates}{_number(p.get('speedup'), 3):>9}{peaks}  {note}")
    verdict = result["verdict"]
    count = f"{verdict['points_measured']} of {len(result['points'])} points"
    gain = verdict["gain"]
    percent = "" if gain is None else f" ({gain - 1:+.1%}, {verdict['points_outside_noise']} points outside noise)"
    lines.append(f"gain (geometric mean over {count}): {_number(gain, 3)}{percent}")
    lines += [f"FAIL {failure}" for failure in verdict["failed"]]
    lines += [
        f"printed, not judged: {p['point']}: {name}: {record['problems'][0]}"
        + (f" (and {len(record['problems']) - 1} more)" if len(record["problems"]) > 1 else "")
        for p in result["points"]
        for name, record in p.get("printed", {}).items()
        if record["problems"]
    ]
    if changed := changed_kit_files(result):
        lines.append(f"note: these kit files differ from the base commit's copy: {', '.join(changed)}")
    return "\n".join(lines)


def changed_kit_files(result: Mapping) -> list[str]:
    """The kit files, the row's config among them, whose sha256 in the head differs from the base's."""
    return [path for path, sha in result["kit"].items() if sha["head"] != sha["base"]]


def result_block_problems(result: Mapping) -> list[str]:
    """Why ``result`` gives no result block; ``[]`` when it gives one. A kit file that differs from the base's copy
    gives none, the row's config among them: the base is launched with the head's copy, so a changed config changes
    the workload of both sides and the block would name a reference row that was not measured. Nor does a CPU result
    whose measured point holds no ``whole_launch`` check, which an earlier kit wrote."""
    verdict = result["verdict"]
    problems = [f"a check failed: {failure}" for failure in verdict["failed"]]
    if not verdict["points_measured"]:
        problems.append("no point fits on both sides, so there is no gain")
    unjudged = [p["point"] for p in _measured(result["points"]) if "whole_launch" not in p["checks"]]
    if result["unit"] in CPU_UNITS and unjudged:
        problems.append(
            f"{', '.join(unjudged)} holds no whole_launch check: an earlier kit wrote this result, so run the row again"
        )
    if missing := result["points_missing"]:
        problems.append(f"--points left out {', '.join(missing)}; the result block reports every point of the row")
    if extra := result["points_outside_row"]:
        problems.append(f"--points added {', '.join(extra)}, which the row does not have")
    if kit := changed_kit_files(result):
        problems.append(f"the kit differs from the base commit's copy in {', '.join(kit)}")
    return problems


def _rounded_rate(rate: float, unit: str) -> float:
    return round(rate, _rate_digits(rate, unit))


def _measurement_terms(result: Mapping) -> tuple[str, str]:
    """The result block's metric and the workload its conditions name, by the kind of row ``result`` measured."""
    unit = result["unit"]
    if unit in CPU_UNITS:
        cpus = result["cpus_pinned"]
        workload = (
            f"CPU only, {len(cpus)} map workers on CPUs {_cpu_ranges(cpus)}, a cold run of the whole sample per "
            "launch, one discarded warm-up launch per side"
        )
        return f"{unit} per second over the whole pinned text sample, on {len(cpus)} pinned CPUs", workload
    if result["method"] in rl_metrics.METHODS:
        window = f"steps {result['measured_from_step']} to {result['steps']}, by each run's event file"
        rate = f"{unit} per second per GPU, trainer and rollout servers"
        if unit == "seconds":
            rate = "weight pushes per second, 1 / the median seconds per push"
        workload = f"{result['steps']} steps on {result['gpus']} GPUs, each launch scored by rl_metrics.py"
        return f"{rate}, over {window}", workload
    warm_up = {
        "run": ", one discarded warm-up launch per side",
        "point": ", one discarded warm-up launch per side per point",
    }
    workload = f"{result['steps']} steps" + warm_up[result["warm_up"]]
    return f"{unit} per second per GPU, geometric mean over the reference row's points", workload


def build_result_block(result: Mapping) -> str:
    """The ``result:`` block of a passing, complete result; raises otherwise. ``points`` holds, in row order, every
    row point both sides fit, and the conditions name the others. ``value`` over ``baseline`` is the gain, and so is
    the geometric mean of value over baseline over the points, with the points the conditions name as within noise
    counted as 1.0. ``seed`` is the one the result records, and a row without one (a preparation row) has no ``seed``.
    A preparation row has one point, the whole sample, and its conditions name the CPUs, each side's median seconds per
    whole launch, the head's savings in the clock and from launch to exit (:func:`check_whole_launches`), its warm-up
    ratio (:func:`check_cold_launches`) and each side's median share of its pinned CPUs by process tree and by cgroup
    instead of the steps and memory; an RL row has one, its measured window of steps, and no memory. The conditions of
    a training row name each side's median seconds to the end of step 1 and to the measured window, the step-1
    gradient norm (the base's median and range, the head's median) and the ``update`` record, printed and not judged
    (each side's fewest parameters stepped with a gradient, and whether every repeat stepped as the first base repeat),
    and those of a row with no ``loss_band`` or ``loss_mean`` say that none of its checks can see the optimizer
    update."""
    if problems := result_block_problems(result):
        raise ValueError("no result block: " + "; ".join(problems))
    memory, unit = _records_memory(result), result["unit"]
    by_key = {p["key"]: p for p in result["points"]}
    measured, gain = _measured(result["points"]), result["verdict"]["gain"]
    baseline = geometric_mean([p["base_rate"] for p in measured])
    entries, noise, unmeasured, peaks, starts, windows, norms, stepped, launches, savings, warm_ups, shares = (
        [] for _ in range(12)
    )
    for row_point in result["row_points"]:
        p, label = by_key[row_point["measured"]], row_point["label"]
        if missing := [side for side in SIDES if not p[f"{side}_fits"]]:
            unmeasured.append(f"{label} does not fit on the {' and '.join(missing)}")
        else:
            entries.append(
                {
                    "label": label,
                    "baseline": _rounded_rate(p["base_rate"], unit),
                    "value": _rounded_rate(p["head_rate"], unit),
                }
            )
            if unit in CPU_UNITS:
                warm_up, whole = p["checks"]["cold_launches"]["head"], p["checks"]["whole_launch"]
                seconds = [_number(p[f"{side}_launch_seconds"]) for side in SIDES]
                launches.append(f"{label} {seconds[0]}/{seconds[1]}, {_number(warm_up['warm_up_launch_s'])}")
                savings.append(f"{label} {_number(whole['clock_saved_s'])}/{_number(whole['launch_saved_s'])}")
                warm_ups.append(f"{label} {warm_up['ratio']:.2f}")
                tree, cgroup = (
                    [_number(p[f"{side}_{key}"], 2) for side in SIDES] for key in ("cpu_share", "cgroup_cpu_share")
                )
                shares.append(f"{label} {tree[0]}/{tree[1]} by process tree, {cgroup[0]}/{cgroup[1]} by cgroup")
        if p.get("within_noise"):
            noise.append(label)
        if memory:
            sides = [_number(p[f"{side}_peak_allocated_gib"]) for side in SIDES]
            peaks.append(f"{label} {sides[0]}/{sides[1]}")
            first, window = (
                [_number(p.get(f"{side}_{key}")) for side in SIDES]
                for key in ("time_to_first_step_s", "time_to_window_s")
            )
            starts.append(f"{label} {first[0]}/{first[1]}")
            windows.append(f"{label} {window[0]}/{window[1]}")
            low, high = p.get("base_step1_grad_norm_range") or (None, None)
            norms.append(
                f"{label} {_number(p.get('base_step1_grad_norm'))} ({_number(low)} to {_number(high)})/"
                f"{_number(p.get('head_step1_grad_norm'))}"
            )
            if update := p.get("printed", {}).get("update"):
                if (fewest := update.get("stepped_parameters")) is None:
                    stepped.append(f"{label} not recorded")
                else:
                    agrees = "as the first base repeat" if update["pass"] else "a repeat differs from the first base's"
                    stepped.append(f"{label} {fewest['base']}/{fewest['head']}, {agrees}")
    metric, workload = _measurement_terms(result)
    checks = list(dict.fromkeys(name for p in measured for name in p["checks"]))
    # A training row whose checks hold no loss after step 1 shows nothing of how it updates the model.
    update_text = (
        " None of these checks can see the optimizer update, so read the diff for any change to what a training step "
        "computes after step 1."
        if memory and not {"loss_band", "loss_mean"} & set(checks)
        else ""
    )
    # Work moved in front of the measured window is in neither rate nor check; these seconds show it.
    memory_text = (
        f" Peak allocated GiB, base/head: {'; '.join(peaks)}. Median seconds from launch to the end of step 1, "
        f"base/head: {'; '.join(starts)}. Median seconds from launch to the start of the measured window, base/head: "
        f"{'; '.join(windows)}. Step-1 gradient norm, the base's median and range and the head's median, printed and not "
        f"judged: {'; '.join(norms)}. The update record, printed and not judged: the fewest parameters an optimizer step "
        f"ran over while they held a gradient, base/head, and whether every repeat's optimizer steps matched the first "
        f"base repeat's: {'; '.join(stepped)}."
        if memory
        else ""
    )
    # The clock of a CPU row starts after the tree's imports and config parse, which the whole launch includes.
    cpu_text = (
        f" Seconds from launch to exit, the median base/head and the head's warm-up launch: {'; '.join(launches)}. "
        f"Seconds the head's median saves in the clock and from launch to exit: {'; '.join(savings)}. The head's "
        f"warm-up launch in the clock over its measured median: {'; '.join(warm_ups)}. CPU seconds in the clock per "
        f"pinned CPU and second, the median base/head: {'; '.join(shares)}."
        if unit in CPU_UNITS
        else ""
    )
    seed = {} if result["seed"] is None else {"seed": result["seed"]}
    block = {
        "result": {
            "metric": metric,
            "unit": rate_label(unit),
            "repeats": result["repeats"],
            **seed,
            "baseline": _rounded_rate(baseline, unit),
            "value": _rounded_rate(baseline * gain, unit),
            "conditions": (
                f"reference row {result['row']} (scripts/benchmarks/reference/rows.yaml), {workload}, "
                f"{result['repeats']} interleaved repeats per side, base {result['base_commit']}, gain {gain:.4f} "
                f"({gain - 1:+.2%}): the geometric mean of the speedups of the {len(measured)} points both sides "
                f"fit, a point within noise counted as 1.0 ({'; '.join(noise) or 'none'}). Not measured: "
                f"{'; '.join(unmeasured) or 'none'}. Checks passed on every repeat: {', '.join(checks)}.{update_text}"
                f"{memory_text}{cpu_text}"
            ),
            "points": entries,
        }
    }
    return yaml.safe_dump(block, sort_keys=False, width=120)


def digest_sha256(batch_digests: Mapping[str, Sequence[str]]) -> str:
    """sha256 over a launch's micro-batch digests, rank by rank in rank order: two trees that trained the same
    batches in the same order give the same string."""
    ordered = [[rank, list(batch_digests[rank])] for rank in sorted(batch_digests, key=int)]
    return hashlib.sha256(json.dumps(ordered, separators=(",", ":")).encode()).hexdigest()


def build_measurement(
    row: Mapping, point: Point, recording: Mapping, seconds: float, data_sha256: Mapping, kit: Mapping
) -> dict:
    """What ``measure`` prints and writes for one launch's result ``recording``: the rate in the row's unit, the
    launch's seconds, the memory and time to first step where the launch records them, the digest sha256, the first and
    last loss of a training row, the inputs of a preparation row (:func:`preparation_inputs`), and the kit's sha256s. A
    launch without a rate or a batch digest on every rank raises ValueError."""
    digests = recording.get("batch_digests") or {}
    if not digests or not all(digests.values()):
        raise ValueError(f"the launch recorded no micro-batch digest on some rank ({digests}), so no tree compares")
    result = {
        "row": row["id"],
        "point": None if row["launcher"] == "preparation" else point.key,
        "unit": rate_label(row["unit"]),
        "rate": _rates(point, "measured", [recording], RATE_KEYS[row["unit"]])[0],
        "seconds": seconds,
    }
    result |= {name: recording[name] for name in GPU_RECORD_KEYS if name in recording}
    result["batch_digests_sha256"] = digest_sha256(digests)
    if losses := recording.get("losses"):
        result |= {"step1_loss": losses[0], "last_step": len(losses), "last_loss": losses[-1]}
    if row["launcher"] == "preparation":
        result |= preparation_inputs(recording)
    return result | {
        "world_size": recording.get("world_size"),
        "gpu_name": recording.get("gpu_name"),
        "data_sha256": dict(data_sha256),
        "kit": dict(kit),
    }
