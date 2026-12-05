"""The reference kit's RL measurement: a run's TensorBoard events, written here by transformers' own callback, read
into the rate, sync time, reward, log-prob gap and generation length series; the refusals of a run the window cannot
measure; the launch log's load and parity lines; the metric names pinned to Halo's own; and the one-sided reward, gap,
length and workload checks; the commit of a checkout another user owns."""

import dataclasses
import hashlib
import json
import logging
import subprocess
import time

import pytest
from transformers import TrainerControl, TrainerState
from transformers.integrations import TensorBoardCallback
from trl import GRPOConfig

from halo.diagnostics.phase_timers import Phase
from halo.runtime.load_coordination import timed_global_load
from halo.trainers.grpo.early_stop import SAMPLING_LOGP_GAP_KEY
from halo.trainers.grpo.objective.logratio import LOGRATIO_MEAN_KEY
from halo.trainers.grpo.phase_timing import PHASE_TIME_PREFIX
from scripts.benchmarks.reference import rl_metrics

STEP_TIMES = {1: 1000.0, 2: 1010.0, 3: 1020.0, 4: 1032.0, 5: 1044.0}
REWARDS = [0.1, 0.2, 0.3, 0.4, 0.5]
SYNCS = [9.0, 2.0, 2.5, 3.0, 2.0]
LENGTHS = [300.0, 320.0, 340.0, 360.0, 380.0]
ONLINE_GAP = "sampling/sampling_logp_difference/mean"


def _logs(step: int, **overrides) -> dict:
    logs = {
        "loss": 0.01 * step,
        "grad_norm": 1.0,
        "reward": REWARDS[step - 1],
        ONLINE_GAP: 0.05 * step,
        "sampling/logratio_mean": -0.05 * step,
        rl_metrics.SYNC_KEY: SYNCS[step - 1],
        rl_metrics.DP_KEY: 2,
        rl_metrics.ROLLOUTS_KEY: 16.0 * step,
        "completions/mean_length": LENGTHS[step - 1],
        "episode/generation_tokens": 2 * LENGTHS[step - 1],
        "epoch": 0.1 * step,
    }
    return {key: value for key, value in (logs | overrides).items() if value is not None}


def write_run(
    output_dir,
    monkeypatch,
    *,
    steps=5,
    max_steps=5,
    logging_steps=1,
    logs=_logs,
    times=STEP_TIMES,
    summary=None,
    **config,
):
    """An event file as a run writes it: transformers' TensorBoardCallback on the run's GRPOConfig, one log per
    step at a fixed clock, then ``summary`` at the last step after training, as the trainer's train-end log."""
    args = GRPOConfig(
        output_dir=str(output_dir),
        report_to=["tensorboard"],
        logging_steps=logging_steps,
        max_steps=max_steps,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_generations=4,
        seed=42,
        bf16=False,
        **config,
    )
    clock = [times[1] - 5.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    state, control, callback = TrainerState(is_world_process_zero=True), TrainerControl(), TensorBoardCallback()
    callback.on_train_begin(args, state, control)
    for step in range(1, steps + 1):
        state.global_step, clock[0] = step, times[step]
        callback.on_log(args, state, control, logs=logs(step))
    if summary is not None:
        clock[0] = times[steps] + 30.0
        callback.on_log(args, state, control, logs=summary)
    callback.on_train_end(args, state, control)
    monkeypatch.undo()
    return output_dir


def read(output_dir):
    return rl_metrics.read_run_log(rl_metrics.require_event_file(output_dir))


def test_online_run_measures_window_rate_sync_reward_and_gap(tmp_path, monkeypatch):
    log = read(write_run(tmp_path / "run", monkeypatch))
    result = rl_metrics.build_result(log, "grpo-online", gpus=4, measured_from_step=3, sync=True)
    # 2 per device x 4 accumulation x DP 2 = 16 samples a step; steps 3..5 run from step 2's log to step 5's.
    assert result["samples_per_step"] == 16
    assert result["steady_wall_s"] == pytest.approx(34.0)
    assert result["cluster_samples_per_second"] == pytest.approx(48 / 34.0)
    assert result["samples_per_second_per_gpu"] == pytest.approx(48 / 34.0 / 4)
    assert result["step_wall_s"] == [None, *(pytest.approx(s) for s in (10.0, 10.0, 12.0, 12.0))]
    assert result["seconds_per_sync"] == pytest.approx(2.5)
    assert result["first_sync_s"] == pytest.approx(9.0)
    assert result["reward_window_mean"] == pytest.approx(0.4)
    assert result["logprob_gap_window_mean"] == pytest.approx(0.2)
    assert result["rollouts_per_step"] == [pytest.approx(16.0)] * 5
    assert result["generation_length_window_mean"] == pytest.approx(360.0)
    assert result["training_args"]["seed"] == 42
    assert result["training_args"]["num_generations"] == 4


def test_metric_names_are_the_ones_halo_logs(caplog):
    assert f"{PHASE_TIME_PREFIX}{Phase.SYNC}_max_s" == rl_metrics.SYNC_KEY
    assert rl_metrics.METHODS["grpo-online"].gap_key == SAMPLING_LOGP_GAP_KEY
    assert rl_metrics.METHODS["grpo-environmental"].gap_key == LOGRATIO_MEAN_KEY
    with caplog.at_level(logging.INFO, logger="halo.runtime.load_coordination"):
        timed_global_load("EP", "lazy_safetensors", lambda: None)
    parsed = rl_metrics.read_launch_log(caplog.text)
    assert parsed["load_method"] == "lazy_safetensors"
    assert parsed["load_seconds"] is not None


def test_the_whole_training_arguments_but_the_output_dir_are_the_workload(tmp_path, monkeypatch):
    first = read(write_run(tmp_path / "first", monkeypatch))
    second = read(write_run(tmp_path / "second", monkeypatch))
    halved = read(write_run(tmp_path / "halved", monkeypatch, steps_per_generation=8))
    results = [rl_metrics.build_result(log, "grpo-online", 4, 3, False) for log in (first, second, halved)]
    assert "output_dir" not in results[0]["training_args"]
    assert results[0]["training_args"] == results[1]["training_args"]
    assert results[2]["training_args"]["steps_per_generation"] == 8
    assert results[0]["training_args"]["steps_per_generation"] != 8


def test_train_end_summary_log_neither_refuses_the_run_nor_moves_the_clock(tmp_path, monkeypatch):
    summary = {"train_runtime": 49.0, "train_loss": 0.03, rl_metrics.DP_KEY: 2, "epoch": 0.5}
    log = read(write_run(tmp_path / "run", monkeypatch, summary=summary))
    result = rl_metrics.build_result(log, "grpo-online", gpus=4, measured_from_step=3, sync=True)
    assert result["steady_wall_s"] == pytest.approx(34.0)
    with pytest.raises(ValueError, match="logged reward twice"):
        read(write_run(tmp_path / "twice", monkeypatch, summary={"reward": 0.9}))


def test_seconds_per_sync_is_the_median_of_the_window(tmp_path, monkeypatch):
    syncs = [9.0, 2.0, 2.0, 3.0, 7.0]
    log = read(
        write_run(
            tmp_path / "run", monkeypatch, logs=lambda step: _logs(step, **{rl_metrics.SYNC_KEY: syncs[step - 1]})
        )
    )
    # Steps 3 to 5 hold 2, 3 and 7: median 3, mean 4; a window one step late would hold 3 and 7, median 5.
    assert (
        rl_metrics.build_result(log, "grpo-online", gpus=4, measured_from_step=3, sync=True)["seconds_per_sync"] == 3.0
    )


def test_environmental_gap_is_the_magnitude_of_the_signed_mean(tmp_path, monkeypatch):
    log = read(write_run(tmp_path / "run", monkeypatch))
    result = rl_metrics.build_result(log, "grpo-environmental", gpus=4, measured_from_step=3, sync=False)
    assert result["gap_key"] == "sampling/logratio_mean"
    assert result["logprob_gaps"] == [pytest.approx(0.05 * step) for step in range(1, 6)]
    assert result["generation_length_window_mean"] == pytest.approx(720.0)


@pytest.mark.parametrize(
    ("missing", "method", "remedy"),
    [
        (rl_metrics.SYNC_KEY, "grpo-online", "log_phase_times: true"),
        (ONLINE_GAP, "grpo-online", "vllm_importance_sampling_correction: true"),
        (
            "sampling/logratio_mean",
            "grpo-environmental",
            "vllm_importance_sampling_correction: true and train_on_sampled_tokens: true",
        ),
        ("reward", "grpo-online", "recipe"),
        ("episode/generation_tokens", "grpo-environmental", "recipe"),
    ],
)
def test_missing_metric_names_the_key_that_logs_it(tmp_path, monkeypatch, missing, method, remedy):
    log = read(write_run(tmp_path / "run", monkeypatch, logs=lambda step: _logs(step, **{missing: None})))
    with pytest.raises(ValueError, match=f"no {missing} at steps \\[1, 2, 3, 4, 5\\].*{remedy}"):
        rl_metrics.build_result(log, method, gpus=4, measured_from_step=3, sync=True)


def test_sync_is_optional_outside_a_weight_sync_row(tmp_path, monkeypatch):
    log = read(write_run(tmp_path / "run", monkeypatch, logs=lambda step: _logs(step, **{rl_metrics.SYNC_KEY: None})))
    result = rl_metrics.build_result(log, "grpo-online", gpus=4, measured_from_step=3, sync=False)
    assert result["seconds_per_sync"] is None


def test_run_that_stopped_early_is_refused(tmp_path, monkeypatch):
    log = read(write_run(tmp_path / "run", monkeypatch, steps=4))
    with pytest.raises(ValueError, match="not 1 to max_steps 5"):
        rl_metrics.build_result(log, "grpo-online", gpus=4, measured_from_step=3, sync=False)


def test_logging_every_other_step_is_refused(tmp_path, monkeypatch):
    log = read(write_run(tmp_path / "run", monkeypatch, logging_steps=2))
    with pytest.raises(ValueError, match="set logging_steps: 1"):
        rl_metrics.build_result(log, "grpo-online", gpus=4, measured_from_step=3, sync=False)


@pytest.mark.parametrize("first", [1, 6])
def test_window_must_start_after_a_logged_step_and_inside_the_run(tmp_path, monkeypatch, first):
    log = read(write_run(tmp_path / "run", monkeypatch))
    with pytest.raises(ValueError, match="needs 2 to 5"):
        rl_metrics.build_result(log, "grpo-online", gpus=4, measured_from_step=first, sync=False)


def test_changing_data_parallel_width_is_refused(tmp_path, monkeypatch):
    log = read(
        write_run(tmp_path / "run", monkeypatch, logs=lambda step: _logs(step, **{rl_metrics.DP_KEY: 1 + step % 2}))
    )
    with pytest.raises(ValueError, match="data-parallel width changed"):
        rl_metrics.build_result(log, "grpo-online", gpus=4, measured_from_step=3, sync=False)


def test_eval_values_are_refused(tmp_path, monkeypatch):
    output_dir = write_run(tmp_path / "run", monkeypatch, logs=lambda step: _logs(step, eval_reward=0.5))
    with pytest.raises(ValueError, match="eval_strategy: no"):
        read(output_dir)


def test_output_dir_without_events_names_report_to(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"report_to: \[tensorboard\].*TENSORBOARD_LOGGING_DIR"):
        rl_metrics.require_event_file(tmp_path)


def test_output_dir_with_two_runs_is_refused(tmp_path, monkeypatch):
    write_run(tmp_path / "run", monkeypatch)
    later = {step: seconds + 100.0 for step, seconds in STEP_TIMES.items()}
    write_run(tmp_path / "run", monkeypatch, times=later)
    with pytest.raises(ValueError, match="2 event files"):
        rl_metrics.require_event_file(tmp_path / "run")


def test_launch_log_load_and_parity_lines():
    # The two lines as halo.runtime.load_coordination and halo.trainers.grpo.rollout.push_parity format them.
    text = (
        "12/01/2026 04:00:00 - INFO - [EP] model load timing: method=lazy_safetensors global_load_duration_sec=17.250 "
        "(world_size=2 wall span min_start→max_end across ranks)\n"
        "12/01/2026 04:00:30 - INFO - Weight-sync parity probe: the engine's log-probs sit 0.412 nats from the "
        "trainer's\n"
    )
    assert rl_metrics.read_launch_log(text) == {
        "load_seconds": 17.25,
        "load_method": "lazy_safetensors",
        "parity_probe_nats": 0.412,
    }
    assert rl_metrics.read_launch_log("no such lines") == {
        "load_seconds": None,
        "load_method": None,
        "parity_probe_nats": None,
    }
    with pytest.raises(ValueError, match="2 model load lines"):
        rl_metrics.read_launch_log(text + text)


@pytest.mark.parametrize(
    ("head", "passes"),
    [([0.40, 0.41, 0.42], True), ([0.37, 0.385, 0.60], True), ([0.30, 0.31, 0.60], False)],
)
def test_reward_check_is_one_sided_on_the_head_median(head, passes):
    # Base spread 0.02 equals the floor: the head median may sit down to 0.40 - 0.02 = 0.38.
    verdict = rl_metrics.check_reward([0.40, 0.41, 0.42], head)
    assert verdict["lowest_allowed"] == pytest.approx(0.38)
    assert verdict["pass"] is passes


@pytest.mark.parametrize(
    ("head", "passes"),
    [([0.10, 0.20, 0.30], True), ([0.10, 0.45, 0.50], True), ([0.10, 0.47, 0.50], False)],
)
def test_gap_check_is_one_sided_on_the_head_median(head, passes):
    # Base spread 0.04 equals 10% of its median 0.40: the head median may reach 0.42 + 0.04 = 0.46.
    verdict = rl_metrics.check_logprob_gap([0.38, 0.40, 0.42], head)
    assert verdict["highest_allowed"] == pytest.approx(0.46)
    assert verdict["pass"] is passes


@pytest.mark.parametrize(
    ("head", "passes"),
    [([400.0, 410.0, 420.0], True), ([360.0, 371.0, 500.0], True), ([360.0, 369.0, 500.0], False)],
)
def test_generation_length_check_is_one_sided_on_the_head_median(head, passes):
    # Base spread 10 is under 5% of its median 400: the head median may sit down to 390 - 20 = 370.
    verdict = rl_metrics.check_generation_length([390.0, 400.0, 400.0], head)
    assert verdict["lowest_allowed"] == pytest.approx(370.0)
    assert verdict["pass"] is passes


def test_gap_floor_holds_the_band_open_when_base_repeats_agree():
    verdict = rl_metrics.check_logprob_gap([0.40, 0.40, 0.40], [0.43, 0.43, 0.43])
    assert verdict["highest_allowed"] == pytest.approx(0.44)
    assert verdict["pass"]


def _result(**changes) -> dict:
    result = {
        "config_sha256": "c0",
        "training_args": {"seed": 42, "max_steps": 5},
        "samples_per_step": 16,
        "num_steps": 5,
        "measured_from_step": 3,
        "gpus": 4,
    }
    return result | changes


def test_workload_check_names_the_repeat_and_each_entry_that_differs_with_both_values():
    same = rl_metrics.check_workload([_result(), _result()], [_result(), _result()])
    assert same == {"pass": True, "repeats": {}}
    seeded = _result(training_args={"seed": 7, "max_steps": 5}, gpus=8)
    added = _result(training_args={"seed": 42, "max_steps": 5, "beta": 0.1})
    changed = rl_metrics.check_workload([_result()], [_result(), seeded, added])
    assert not changed["pass"]
    assert changed["repeats"] == {
        "head repeat 2": {"gpus": [4, 8], "training_args.seed": [42, 7]},
        "head repeat 3": {"training_args.beta": [None, 0.1]},
    }


def test_two_launches_of_one_config_differ_only_where_they_wrote(tmp_path, monkeypatch):
    log = read(write_run(tmp_path / "run", monkeypatch))

    def scored(**args) -> dict:
        launch = dataclasses.replace(log, training_args=log.training_args | args)
        return rl_metrics.build_result(launch, "grpo-online", 4, 3, False) | {"config_sha256": "c0"}

    first = scored(output_dir="/runs/launch-1", run_name="launch-1", logging_dir="/runs/launch-1/tb")
    second = scored(output_dir="/runs/launch-2", run_name="launch-2", logging_dir="/runs/launch-2/tb")
    assert rl_metrics.check_workload([first], [second]) == {"pass": True, "repeats": {}}
    faster = scored(output_dir="/runs/launch-3", run_name="launch-3", learning_rate=2e-6)
    verdict = rl_metrics.check_workload([first], [second, faster])
    learning_rate = [log.training_args["learning_rate"], 2e-6]
    assert verdict == {"pass": False, "repeats": {"head repeat 2": {"training_args.learning_rate": learning_rate}}}


def test_the_tree_commit_is_read_from_a_checkout_another_user_owns(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "c"]):
        subprocess.run([*git, *args], cwd=repo, check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    # git's own switch for a checkout owned by another user, with no configuration that trusts one.
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)
    refused = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True)
    assert refused.returncode != 0 and "dubious ownership" in refused.stderr
    assert rl_metrics.find_tree_commit(repo) == head


def test_cli_writes_the_result_with_config_hash_and_launch_lines(tmp_path, monkeypatch):
    output_dir = write_run(tmp_path / "run", monkeypatch)
    config, launch, out = tmp_path / "config.yaml", tmp_path / "launch.log", tmp_path / "result.json"
    config.write_text("max_steps: 5\n")
    launch.write_text("Weight-sync parity probe: the engine's log-probs sit 0.300 nats from the trainer's\n")
    rl_metrics.main(
        [
            "grpo-online",
            str(output_dir),
            f"--config={config}",
            "--gpus=4",
            f"--out={out}",
            f"--log={launch}",
            "--sync",
            f"--tree={tmp_path}",
        ]
    )
    result = json.loads(out.read_text())
    assert result["config_sha256"] == hashlib.sha256(b"max_steps: 5\n").hexdigest()
    # tmp_path holds no .git, as an exported base tree holds none.
    assert result["halo_commit"] is None
    assert result["parity_probe_nats"] == pytest.approx(0.3)
    assert result["seconds_per_sync"] == pytest.approx(2.5)
    assert result["samples_per_second_per_gpu"] == pytest.approx(48 / 34.0 / 4)
    assert result["kit_sha256"] == {
        path.relative_to(rl_metrics.REPO_ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in rl_metrics.SCORING_FILES
    }
    assert set(result["kit_sha256"]) == {"scripts/benchmarks/reference/rl_metrics.py"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
