"""One finished RL run's measurement, read from what the run logged itself: the TensorBoard events transformers writes
under ``report_to: [tensorboard]`` in the run's output_dir, and the launch log's load and parity lines. Writes the
result an RL row is judged by and holds the RL checks. Imports nothing of the measured tree. Usage: ``python
scripts/benchmarks/reference/rl_metrics.py <method> <output_dir> --config <config.yaml> --gpus <n>
--out <result.json> [--log <launch log>] [--from-step <k>] [--sync]``."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
from tensorboard.util.tensor_util import make_ndarray

REPO_ROOT = Path(__file__).resolve().parents[3]
EVENT_GLOB = "**/events.out.tfevents.*"
ARGS_TAG = "args/text_summary"
TRAIN_PREFIX = "train/"
EVAL_PREFIXES = ("eval/", "test/")
REWARD_KEY = "reward"
# Halo's own push span on the slowest rank, which every rank's step waits for.
SYNC_KEY = "phase_time/sync_max_s"
DP_KEY = "parallelism/dp_size"
ROLLOUTS_KEY = "async/total_rollouts"
LOSS_KEY = "loss"
GRAD_NORM_KEY = "grad_norm"
# The config key that makes a run log each metric a row needs, named in the error when it is missing.
ENABLING_KEYS = {
    SYNC_KEY: "log_phase_times: true",
    "sampling/sampling_logp_difference/mean": "vllm_importance_sampling_correction: true",
    "sampling/logratio_mean": "vllm_importance_sampling_correction: true and train_on_sampled_tokens: true",
}
LOAD_LINE = re.compile(r"model load timing: method=(\S+) global_load_duration_sec=([0-9.]+)")
PARITY_LINE = re.compile(r"Weight-sync parity probe: the engine's log-probs sit ([0-9.]+) nats")
# The checks' bands, one-sided: the head's median over its repeats may sit this far past the base's worst repeat.
# The floors hold the band open when three base repeats happen to agree closely; otherwise the base's spread sets it.
REWARD_FLOOR = 0.02
GAP_FLOOR = 0.10
LENGTH_FLOOR = 0.05
SPREAD_FACTOR = 1.0
# The files that score a run, whose sha256 the result records, since a head's own copy could score the head.
SCORING_FILES = (Path(__file__).resolve(),)
# Training arguments that name only where a launch wrote, so two launches of one config differ in them.
LOCATION_ARGS = frozenset({"output_dir", "run_name", "logging_dir"})


@dataclass(frozen=True)
class MethodMetrics:
    """Where a trainer logs its trainer-engine log-prob gap, ``signed`` when the key is a signed mean whose
    magnitude is the gap, and its mean generated tokens per sample (a completion, or an environment episode)."""

    gap_key: str
    signed: bool
    length_key: str


METHODS = {
    "grpo-online": MethodMetrics(
        "sampling/sampling_logp_difference/mean", signed=False, length_key="completions/mean_length"
    ),
    "grpo-environmental": MethodMetrics("sampling/logratio_mean", signed=True, length_key="episode/generation_tokens"),
}


@dataclass(frozen=True)
class RunLog:
    """A run's logged metrics: per optimizer step its scalars (``train/`` dropped) and the wall time of its first
    logged value, and the run's training arguments."""

    scalars: dict[int, dict[str, float]]
    log_times: dict[int, float]
    training_args: dict


def require_event_file(output_dir: Path) -> Path:
    """The one TensorBoard event file under ``output_dir``; raises when there is none or more than one."""
    found = sorted(output_dir.glob(EVENT_GLOB))
    if not found:
        raise FileNotFoundError(
            f"no TensorBoard events under {output_dir}: the run logs its metrics to a file only with "
            "report_to: [tensorboard] in its config (a list, so it cannot be set on the command line), and there "
            "only with TENSORBOARD_LOGGING_DIR unset, which moves the file elsewhere"
        )
    if len(found) > 1:
        raise ValueError(
            f"{len(found)} event files under {output_dir} ({[str(p.relative_to(output_dir)) for p in found]}): "
            "measure each launch into an empty output_dir"
        )
    return found[0]


def _record_scalar(scalars: dict[int, dict[str, float]], step: int, key: str, value: float) -> None:
    held = scalars.setdefault(step, {}).setdefault(key, value)
    if held != value:
        raise ValueError(f"step {step} logged {key} twice, {held} and {value}: two runs wrote one event file")


def read_run_log(path: Path) -> RunLog:
    """The metrics of event file ``path``. Raises on an eval or test value, since an eval round's time would land in
    a measured step, and on a file holding no training arguments."""
    scalars, log_times, training_args = {}, {}, None
    for event in EventFileLoader(str(path)).Load():
        if not event.HasField("summary"):
            continue
        for value in event.summary.value:
            plugin = value.metadata.plugin_data.plugin_name
            if value.tag == ARGS_TAG:
                training_args = json.loads(make_ndarray(value.tensor).item().decode())
                continue
            if value.tag.startswith(EVAL_PREFIXES):
                raise ValueError(
                    f"the run logged {value.tag}: measure with eval_strategy: no and eval_on_start: false"
                )
            if plugin != "scalars":
                continue
            key = value.tag.removeprefix(TRAIN_PREFIX)
            _record_scalar(scalars, event.step, key, float(make_ndarray(value.tensor).item()))
            log_times[event.step] = min(log_times.get(event.step, event.wall_time), event.wall_time)
    if training_args is None:
        raise ValueError(f"{path} holds no {ARGS_TAG}: it was not written by transformers' TensorBoardCallback")
    return RunLog(scalars=scalars, log_times=log_times, training_args=training_args)


def require_series(log: RunLog, key: str, steps: Sequence[int]) -> list[float]:
    """``key``'s value at each of ``steps``; raises at the first step that did not log it, naming the config key
    that turns it on."""
    missing = [step for step in steps if key not in log.scalars.get(step, {})]
    if missing:
        remedy = ENABLING_KEYS.get(key, "the trainer and config of the row's recipe")
        raise ValueError(f"the run logged no {key} at steps {missing}: it is logged with {remedy}")
    return [log.scalars[step][key] for step in steps]


def _optional_series(log: RunLog, key: str, steps: Sequence[int]) -> list[float | None]:
    return [log.scalars.get(step, {}).get(key) for step in steps]


def read_launch_log(text: str) -> dict:
    """The load time (seconds and loader method) and the first push's parity gap (nats) of a launch log; None for a
    line the log does not hold. Raises on a log with two load lines, which holds two runs."""
    loads = LOAD_LINE.findall(text)
    if len(loads) > 1:
        raise ValueError(f"the log holds {len(loads)} model load lines: give the log of one launch")
    parity = PARITY_LINE.search(text)
    return {
        "load_seconds": float(loads[0][1]) if loads else None,
        "load_method": loads[0][0] if loads else None,
        "parity_probe_nats": float(parity.group(1)) if parity else None,
    }


def _window_mean(values: Sequence[float], first: int) -> float:
    return statistics.fmean(values[first - 1 :])


def build_result(log: RunLog, method: str, gpus: int, measured_from_step: int, sync: bool) -> dict:
    """The measurement of one run of ``method`` on ``gpus`` GPUs (trainer and servers) over steps
    ``measured_from_step`` to its last. The rate counts the samples the config trains per step (per-device batch x
    gradient accumulation x data-parallel width) over the wall time between the logs that close step
    ``measured_from_step - 1`` and the last step, read from the event file's own clock. With ``sync`` the row is
    judged on its weight push and every step must log one. Raises when the run did not reach its ``max_steps``, logged
    a step's metrics apart from it, or lacks a metric the row reads. The training arguments it keeps are the run's
    own JSON of them but :data:`LOCATION_ARGS`."""
    if method not in METHODS:
        raise ValueError(f"method {method!r} is not one of {sorted(METHODS)}")
    args = log.training_args
    if args["logging_steps"] != 1:
        raise ValueError(f"logging_steps is {args['logging_steps']}: an RL row reads every step, set logging_steps: 1")
    num_steps = args["max_steps"]
    steps = list(range(1, num_steps + 1))
    if sorted(log.scalars) != steps:
        raise ValueError(
            f"the run logged steps {sorted(log.scalars)}, not 1 to max_steps {num_steps}: it stopped early or logged "
            "apart from a step"
        )
    if not 2 <= measured_from_step <= num_steps:
        raise ValueError(f"the measured window starts at step {measured_from_step}: it needs 2 to {num_steps}")
    dp_sizes = set(require_series(log, DP_KEY, steps))
    if len(dp_sizes) != 1:
        raise ValueError(f"the data-parallel width changed during the run: {sorted(dp_sizes)}")
    samples_per_step = args["per_device_train_batch_size"] * args["gradient_accumulation_steps"] * int(dp_sizes.pop())
    measured = num_steps - measured_from_step + 1
    wall = log.log_times[num_steps] - log.log_times[measured_from_step - 1]
    if wall <= 0:
        raise ValueError(f"steps {measured_from_step} to {num_steps} took {wall} s by the event clock")
    gap_metrics = METHODS[method]
    gaps = require_series(log, gap_metrics.gap_key, steps)
    gaps = [abs(gap) for gap in gaps] if gap_metrics.signed else gaps
    rewards = require_series(log, REWARD_KEY, steps)
    lengths = require_series(log, gap_metrics.length_key, steps)
    syncs = require_series(log, SYNC_KEY, steps) if sync else _optional_series(log, SYNC_KEY, steps)
    rollout_totals = _optional_series(log, ROLLOUTS_KEY, steps)
    window_syncs = [seconds for seconds in syncs[measured_from_step - 1 :] if seconds is not None]
    return {
        "method": method,
        "num_steps": num_steps,
        "measured_from_step": measured_from_step,
        "step_wall_s": [None, *(log.log_times[step] - log.log_times[step - 1] for step in steps[1:])],
        "samples_per_step": samples_per_step,
        "steady_wall_s": wall,
        "steady_samples": samples_per_step * measured,
        "cluster_samples_per_second": samples_per_step * measured / wall,
        "samples_per_second_per_gpu": samples_per_step * measured / wall / gpus,
        "gpus": gpus,
        "rewards": rewards,
        "reward_window_mean": _window_mean(rewards, measured_from_step),
        "gap_key": gap_metrics.gap_key,
        "logprob_gaps": gaps,
        "logprob_gap_window_mean": _window_mean(gaps, measured_from_step),
        "length_key": gap_metrics.length_key,
        "generation_lengths": lengths,
        "generation_length_window_mean": _window_mean(lengths, measured_from_step),
        "sync_s": syncs,
        "first_sync_s": syncs[0],
        "seconds_per_sync": statistics.median(window_syncs) if window_syncs else None,
        "rollouts_per_step": [
            None if None in (before, after) else after - before
            for before, after in zip([0.0, *rollout_totals[:-1]], rollout_totals, strict=True)
        ],
        "losses": _optional_series(log, LOSS_KEY, steps),
        "grad_norms": _optional_series(log, GRAD_NORM_KEY, steps),
        "training_args": {key: value for key, value in args.items() if key not in LOCATION_ARGS},
    }


def find_tree_commit(tree: Path) -> str | None:
    """``tree``'s checked-out commit, or None for an exported tree, which has no ``.git``; raises when git fails. git
    trusts ``tree`` for this call, since the scoring container's user need not own the checkout."""
    if not (tree / ".git").exists():
        return None
    command = ["git", "-c", f"safe.directory={tree.resolve()}", "rev-parse", "--verify", "HEAD^{commit}"]
    result = subprocess.run(command, cwd=tree, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"git rev-parse HEAD failed in {tree}: {result.stderr.strip()}")
    return result.stdout.strip()


def scoring_sha256() -> dict[str, str]:
    """The sha256 of each of :data:`SCORING_FILES`, by its path under the kit's checkout."""
    return {
        path.relative_to(REPO_ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in SCORING_FILES
    }


def _one_sided_band(base: Sequence[float], floor: float) -> float:
    return max(floor, SPREAD_FACTOR * (max(base) - min(base)))


def _check_not_lower(base: Sequence[float], head: Sequence[float], floor: float) -> dict:
    low = min(base) - _one_sided_band(base, floor)
    head_median = statistics.median(head)
    return {"head_median": head_median, "lowest_allowed": low, "pass": head_median >= low}


def check_reward(base: Sequence[float], head: Sequence[float]) -> dict:
    """The head repeats' median window-mean reward no lower than the base repeats' lowest by more than the band:
    the larger of :data:`REWARD_FLOOR` and the base's spread."""
    return _check_not_lower(base, head, REWARD_FLOOR)


def check_generation_length(base: Sequence[float], head: Sequence[float]) -> dict:
    """The head repeats' median window-mean generation length no lower than the base repeats' lowest by more than
    the band: the larger of :data:`LENGTH_FLOOR` times the base's median and the base's spread. Samples per second
    rises as completions shorten, which the reward band may not see."""
    return _check_not_lower(base, head, LENGTH_FLOOR * statistics.median(base))


def check_logprob_gap(base: Sequence[float], head: Sequence[float]) -> dict:
    """The head repeats' median window-mean gap no higher than the base repeats' highest by more than the band: the
    larger of :data:`GAP_FLOOR` times the base's median and the base's spread."""
    high = max(base) + _one_sided_band(base, GAP_FLOOR * statistics.median(base))
    head_median = statistics.median(head)
    return {"head_median": head_median, "highest_allowed": high, "pass": head_median <= high}


def workload(result: Mapping) -> dict:
    """What every repeat of an RL row must share: the config file, each training argument (as
    ``training_args.<name>``), the samples per step, the step count and the measured window."""
    return {
        "config_sha256": result["config_sha256"],
        **{f"training_args.{name}": value for name, value in result["training_args"].items()},
        "samples_per_step": result["samples_per_step"],
        "num_steps": result["num_steps"],
        "measured_from_step": result["measured_from_step"],
        "gpus": result["gpus"],
    }


def check_workload(base: Sequence[Mapping], head: Sequence[Mapping]) -> dict:
    """Every repeat of either side measured the first base repeat's :func:`workload`; each that differs names the
    entries it differs in, each with the first base repeat's value and its own (None where one lacks it)."""
    reference, differing = workload(base[0]), {}
    for side, results in (("base", base), ("head", head)):
        for index, result in enumerate(results):
            own = workload(result)
            changed = {
                name: [reference.get(name), own.get(name)]
                for name in sorted(reference.keys() | own.keys())
                if name not in reference or name not in own or reference[name] != own[name]
            }
            if changed:
                differing[f"{side} repeat {index + 1}"] = changed
    return {"pass": not differing, "repeats": differing}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=sorted(METHODS))
    parser.add_argument("output_dir", type=Path, help="the run's output_dir")
    parser.add_argument("--config", type=Path, required=True, help="the config the run was launched with")
    parser.add_argument("--gpus", type=int, required=True, help="GPUs the measurement holds, trainer and servers")
    parser.add_argument("--out", type=Path, required=True, help="the result JSON to write")
    parser.add_argument("--log", type=Path, help="the launch log, for the load time and the parity probe")
    parser.add_argument("--from-step", type=int, default=3, help="the first measured step")
    parser.add_argument("--sync", action="store_true", help="a weight-sync row: every step must log its push")
    parser.add_argument("--tree", type=Path, default=Path.cwd(), help="the measured tree, for its commit")
    options = parser.parse_args(argv)
    result = build_result(
        read_run_log(require_event_file(options.output_dir)),
        options.method,
        options.gpus,
        options.from_step,
        options.sync,
    )
    if options.log is not None:
        result |= read_launch_log(options.log.read_text(errors="replace"))
    result |= {
        "config_sha256": hashlib.sha256(options.config.read_bytes()).hexdigest(),
        "halo_commit": find_tree_commit(options.tree),
        "kit_sha256": scoring_sha256(),
    }
    options.out.write_text(json.dumps(result, indent=1))
    summary = {key: result[key] for key in ("samples_per_second_per_gpu", "seconds_per_sync", "reward_window_mean")}
    print(f"[rl_metrics] RESULT {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
