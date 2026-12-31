#!/usr/bin/env python
"""``full_state_save_steps`` saves the optimizer, scheduler and RNG state on an interval of a ``save_only_model`` run,
and ``resume_from_checkpoint: true`` takes the newest such checkpoint. A full state rotation deleted, or a resume from
a newer weights-only checkpoint, restarts the optimizer moments with no error. Real trainer, real rotation."""

import datetime
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from accelerate import PartialState
from datasets import Dataset
from transformers import Qwen3Config, Qwen3ForCausalLM, TrainerCallback
from transformers.trainer_utils import sort_checkpoints
from trl import SFTConfig

import halo.checkpoint.parallel.disk_budget as disk_budget
from halo.checkpoint.parallel.disk_budget import estimate_model_bytes
from halo.configs.sft import SFTScriptArguments
from halo.entrypoints.run_setup import resume_checkpoint_from_config
from halo.runtime import collectives, filesystem
from halo.trainers.construction.trainer_rules import reject_unusable_full_state_save_steps
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.distributed import reset_shared_filesystem_consensus
from tests.common.gloo import gloo_rank_results
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import word_level_tokenizer

WORDS = ("solve", "the", "problem")
# What a save writes beside the weights only when it carries the full state, on one process.
FULL_STATE_FILES = {"optimizer.pt", "rng_state.pth"}
SAVE_STEPS = 2


class _Preempted(RuntimeError):
    pass


class _SaveLog(TrainerCallback):
    """Each save's step directories once rotation ran, with whether each holds the full state. ``minutes_apart`` ages
    the earlier ones a minute per save, as a real run's are. Without it the saves of an unloaded host land within the
    second under which rotation orders by step."""

    def __init__(self, *, minutes_apart: bool, stop_after: int | None = None):
        self.minutes_apart = minutes_apart
        self.stop_after = stop_after
        self.saves: dict[int, dict[int, bool]] = {}
        self.resumed_at: int | None = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.resumed_at = state.global_step

    def on_save(self, args, state, control, **kwargs):
        newest = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if self.minutes_apart:
            for path in sort_checkpoints(args.output_dir):
                if path != newest:
                    stamp = os.path.getmtime(path) - 60
                    os.utime(path, (stamp, stamp))
        self.saves[state.global_step] = _step_dirs(args.output_dir)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.stop_after:
            raise _Preempted(f"stopped after step {state.global_step} (simulated preemption)")


def _step_dirs(output_dir) -> dict[int, bool]:
    """``{step: holds the full state}`` of every step directory, each of which holds all of it or none."""
    dirs = {}
    for path in Path(output_dir).glob("checkpoint-*"):
        held = FULL_STATE_FILES & set(os.listdir(path))
        assert held in (set(), FULL_STATE_FILES), f"{path.name} holds half a full state: {sorted(held)}"
        dirs[int(path.name.split("-")[1])] = bool(held)
    return dict(sorted(dirs.items()))


def _model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return Qwen3ForCausalLM(config)


def _args(output_dir, **config) -> SFTConfig:
    run = {
        "max_steps": 16,
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": SAVE_STEPS,
        "save_only_model": True,
    }
    return SFTConfig(
        output_dir=str(output_dir),
        use_cpu=True,
        bf16=False,
        max_length=3,
        learning_rate=1e-2,
        per_device_train_batch_size=1,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to="none",
        **run | config,
    )


def _trainer(output_dir, *, full_state_save_steps=None, callbacks=(), **config) -> DistributedSFTTrainer:
    tokenizer = word_level_tokenizer(WORDS)
    ids = tokenizer("solve the problem")["input_ids"]
    rows = Dataset.from_dict({"input_ids": [ids] * 2, "labels": [ids] * 2})
    return DistributedSFTTrainer(
        model=_model(),
        args=_args(output_dir, **config),
        train_dataset=rows,
        eval_dataset=rows,
        processing_class=tokenizer,
        callbacks=list(callbacks),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=False),
        moe_balancing="none",
        full_state_save_steps=full_state_save_steps,
    )


def _run(output_dir, *, minutes_apart=False, stop_after=None, resume=None, **config) -> _SaveLog:
    log = _SaveLog(minutes_apart=minutes_apart, stop_after=stop_after)
    trainer = _trainer(output_dir, callbacks=[log], **config)
    if stop_after is None:
        trainer.train(resume_from_checkpoint=resume)
    else:
        with pytest.raises(_Preempted):
            trainer.train(resume_from_checkpoint=resume)
    return log


def _weights(output_dir, step: int) -> bytes:
    return (Path(output_dir) / f"checkpoint-{step}" / "model.safetensors").read_bytes()


def _resolved(output_dir, full_state_save_steps) -> str:
    """What the entry scripts resolve ``resume_from_checkpoint: true`` to."""
    config = SimpleNamespace(output_dir=str(output_dir), resume_from_checkpoint=True)
    return os.path.basename(
        resume_checkpoint_from_config(config, overwrite_output_dir=False, full_state_save_steps=full_state_save_steps)
    )


def _full_state_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "full_state_save_steps" in r.getMessage()]


@pytest.mark.parametrize("save_only_model", [True, False], ids=["save_only_model", "exact-resume"])
def test_an_unset_interval_leaves_every_save_and_the_resume_pick_as_they_were(tmp_path, caplog, save_only_model):
    with caplog.at_level(logging.WARNING):
        log = _run(tmp_path, max_steps=6, save_only_model=save_only_model)
        assert _resolved(tmp_path, None) == "checkpoint-6"
    assert log.saves[6] == {2: not save_only_model, 4: not save_only_model, 6: not save_only_model}
    assert not _full_state_warnings(caplog)


def test_the_interval_adds_the_full_state_and_changes_nothing_else_a_save_writes(tmp_path):
    """Against a weights-only run and an exact-resume run of the same seed: every step's weights are the same bytes,
    and each step directory holds the files of the one or the other."""
    _run(tmp_path / "weights_only", max_steps=8)
    _run(tmp_path / "exact", max_steps=8, save_only_model=False)
    log = _run(tmp_path / "interval", max_steps=8, full_state_save_steps=4)

    assert log.saves[8] == {2: False, 4: True, 6: False, 8: True}
    for step, full_state in log.saves[8].items():
        like = "exact" if full_state else "weights_only"
        name = f"checkpoint-{step}"
        assert sorted(os.listdir(tmp_path / "interval" / name)) == sorted(os.listdir(tmp_path / like / name)), name
        assert _weights(tmp_path / "interval", step) == _weights(tmp_path / "weights_only", step), name
    saved = torch.load(tmp_path / "interval" / "checkpoint-4" / "optimizer.pt")["state"]
    exact = torch.load(tmp_path / "exact" / "checkpoint-4" / "optimizer.pt")["state"]
    assert saved.keys() == exact.keys() and len(saved) > 0
    for index, moments in saved.items():
        assert torch.equal(moments["exp_avg_sq"], exact[index]["exp_avg_sq"]), f"parameter {index}"


@pytest.mark.parametrize("minutes_apart", [True, False], ids=["mtime-order", "step-order"])
@pytest.mark.parametrize(
    ("interval", "limit"),
    [(6, 3), (4, 3), (4, 2)],
    ids=["limit-at-the-interval", "two-full-states-kept", "every-other-save"],
)
def test_rotation_keeps_the_newest_checkpoints_and_a_full_state_among_them(tmp_path, minutes_apart, interval, limit):
    """After every save the newest ``limit`` step directories are left, the full states exactly those on a multiple
    of the interval. A full state whose directory changed after its save would sort as newer and outlive them."""
    log = _run(tmp_path, minutes_apart=minutes_apart, full_state_save_steps=interval, save_total_limit=limit)

    saved = range(SAVE_STEPS, 16 + 1, SAVE_STEPS)
    assert log.saves == {
        step: {kept: kept % interval == 0 for kept in saved if step - limit * SAVE_STEPS < kept <= step}
        for step in saved
    }
    assert all(any(kept.values()) for step, kept in log.saves.items() if step >= interval), log.saves
    if minutes_apart:
        mtimes = [os.path.getmtime(path) for path in sort_checkpoints(str(tmp_path), use_mtime=True)]
        assert mtimes[-1] - mtimes[0] >= 1.0, "the saves were too close for rotation to order them by mtime"


@pytest.mark.parametrize("minutes_apart", [True, False], ids=["mtime-order", "step-order"])
def test_a_resume_passes_over_newer_weights_only_checkpoints_then_saves_and_rotates_past_them(
    tmp_path, caplog, minutes_apart
):
    """Stopped after step 11 with checkpoints 6 (full), 8 and 10 on disk. The resume restarts at 6, and its weights
    from there on are an uninterrupted run's bit for bit, which fresh optimizer moments would not give."""
    interval = {"full_state_save_steps": 6, "save_total_limit": 3}
    _run(tmp_path / "whole", **interval)
    out = tmp_path / "out"
    stopped = _run(out, minutes_apart=minutes_apart, stop_after=11, **interval)
    assert stopped.saves[10] == {6: True, 8: False, 10: False}

    with caplog.at_level(logging.WARNING):
        assert _resolved(out, 6) == "checkpoint-6"
        resumed = _run(out, minutes_apart=minutes_apart, resume=True, **interval)

    assert resumed.resumed_at == 6, "the trainer resumed elsewhere than the entry scripts resolve"
    passed_over = [m for m in _full_state_warnings(caplog) if "['checkpoint-10', 'checkpoint-8']" in m]
    assert len(passed_over) == 2, f"run setup and the trainer each name the checkpoints passed over: {caplog.text}"
    assert all("resuming from checkpoint-6" in message for message in passed_over)
    assert resumed.saves == {
        8: {6: True, 8: False, 10: False},
        10: {6: True, 8: False, 10: False},
        12: {8: False, 10: False, 12: True},
        14: {10: False, 12: True, 14: False},
        16: {12: True, 14: False, 16: False},
    }
    for step in (12, 14, 16):
        assert _weights(out, step) == _weights(tmp_path / "whole", step), f"step {step} diverged after the resume"
    assert _resolved(out, 6) == "checkpoint-12"


def test_rotation_keeps_a_full_state_beside_the_best_model_checkpoint(tmp_path):
    """The best-model checkpoint holds a rotation slot for the whole run here: the first evaluation has the highest
    loss, which ``greater_is_better`` ranks best."""
    log = _SaveLog(minutes_apart=True)
    trainer = _trainer(
        tmp_path,
        callbacks=[log],
        full_state_save_steps=4,
        save_total_limit=3,
        max_steps=12,
        eval_strategy="steps",
        eval_steps=SAVE_STEPS,
        metric_for_best_model="loss",
        greater_is_better=True,
    )
    trainer.train()

    assert os.path.basename(trainer.state.best_model_checkpoint) == "checkpoint-2"
    assert log.saves[6] == {2: False, 4: True, 6: False}
    assert log.saves[8] == {2: False, 6: False, 8: True}
    assert log.saves[10] == {2: False, 8: True, 10: False}
    assert log.saves[12] == {2: False, 10: False, 12: True}


def test_without_a_complete_full_state_the_resume_takes_the_newest_complete_checkpoint(tmp_path, caplog):
    """Stopped before the first full state, then once more with the only full state's save left incomplete."""
    _run(tmp_path, stop_after=5, full_state_save_steps=6)
    with caplog.at_level(logging.WARNING):
        assert _resolved(tmp_path, 6) == "checkpoint-4"
    assert any("no complete checkpoint" in message for message in _full_state_warnings(caplog))

    resumed = _run(tmp_path, resume=True, stop_after=9, full_state_save_steps=6)
    assert resumed.resumed_at == 4
    os.remove(tmp_path / "checkpoint-6" / "trainer_state.json")
    assert _resolved(tmp_path, 6) == "checkpoint-8"
    assert sorted(os.listdir(tmp_path / "_incomplete_checkpoints")) == ["checkpoint-6"]


def test_an_explicit_checkpoint_path_is_resumed_as_given(tmp_path, caplog):
    _run(tmp_path, max_steps=8, full_state_save_steps=4)
    newest_weights_only = str(tmp_path / "checkpoint-6")
    config = SimpleNamespace(output_dir=str(tmp_path), resume_from_checkpoint=newest_weights_only)
    with caplog.at_level(logging.WARNING):
        resolved = resume_checkpoint_from_config(config, overwrite_output_dir=False, full_state_save_steps=4)
    assert resolved == newest_weights_only
    assert not _full_state_warnings(caplog)


def test_a_weights_only_checkpoint_on_a_full_state_step_is_not_a_full_state(tmp_path, caplog):
    """A run that first sets the key finds the weights-only checkpoints of its earlier saves on the interval."""
    _run(tmp_path, max_steps=6)
    with caplog.at_level(logging.WARNING):
        assert _resolved(tmp_path, 4) == "checkpoint-6"
    assert ["no complete checkpoint" in message for message in _full_state_warnings(caplog)] == [True]


def test_a_shard_meta_makes_a_full_state_on_a_rank_without_a_shard_of_its_own(tmp_path):
    """The layout of a sharded mode once the world grew. A sharded save writes the meta after every rank's shard, and
    a resume under another layout reads its state out of the shards the earlier ranks wrote."""
    _run(tmp_path, max_steps=12, full_state_save_steps=4)
    newest = tmp_path / "checkpoint-12"
    os.replace(newest / "optimizer.pt", newest / "optimizer_meta.pt")
    (newest / "optimizer_shard_00001.pt").touch()
    assert _resolved(tmp_path, 4) == "checkpoint-12"

    os.remove(newest / "optimizer_meta.pt")
    assert _resolved(tmp_path, 4) == "checkpoint-8", "shards without their meta are an interrupted save's"


def _plant(run_dir: str, step: int, *, optimizer_meta: bool) -> None:
    checkpoint = Path(run_dir, f"checkpoint-{step}")
    checkpoint.mkdir(parents=True)
    for name in ["trainer_state.json", *(["optimizer_meta.pt"] if optimizer_meta else [])]:
        (checkpoint / name).touch()


def _two_node_resume_worker(rank: int, root: str) -> str:
    PartialState()
    filesystem.resolve_shared_filesystem_consensus()
    try:
        run_dir = os.path.join(root, f"node_{rank}")
        _plant(run_dir, 4, optimizer_meta=True)
        _plant(run_dir, 8, optimizer_meta=rank == 0)
        _plant(run_dir, 10, optimizer_meta=False)
        collectives.barrier()
        return _resolved(run_dir, 4)
    finally:
        reset_shared_filesystem_consensus()


def test_a_full_state_one_node_lacks_is_passed_over_on_every_rank(tmp_path):
    """Node-local output: node 1's copy of checkpoint-8 holds no optimizer state, and a rank that judged its own copy
    alone would resume node 0 from another step than node 1."""
    resolved = gloo_rank_results(
        _two_node_resume_worker,
        2,
        str(tmp_path),
        pg_timeout=datetime.timedelta(seconds=60),
        env={"LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "1", "DIST_OUTPUT_SHARED_FILESYSTEM": "0"},
    )
    assert resolved == ["checkpoint-4", "checkpoint-4"]


def test_optimizer_state_off_a_full_state_step_does_not_make_a_full_state(tmp_path):
    """A weights-only save rewriting a step directory leaves the ``optimizer.pt`` an earlier run wrote there."""
    _run(tmp_path, max_steps=6, save_only_model=False)
    assert _resolved(tmp_path, 4) == "checkpoint-4"
    assert _resolved(tmp_path, 8) == "checkpoint-6"


def test_a_weights_only_rewrite_of_a_step_directory_leaves_no_optimizer_state_to_pass_as_a_full_state(tmp_path):
    """Step 4 is saved as a full state, then again as weights-only by a run that does not set the interval; a later
    interval of 4 must not take the second save for a full state."""
    _run(tmp_path, max_steps=4, save_only_model=False)
    _run(tmp_path, max_steps=6, save_only_model=True, resume=str(tmp_path / "checkpoint-2"))
    assert _resolved(tmp_path, 4) == "checkpoint-6"


@pytest.mark.parametrize(
    ("config", "full_state_save_steps", "refusal"),
    [
        ({"save_only_model": False}, 4, "needs save_only_model: true and save_strategy: steps"),
        ({"save_strategy": "epoch"}, 4, "needs save_only_model: true and save_strategy: steps.*save_strategy: epoch"),
        ({}, 5, "full_state_save_steps=5 is not a positive multiple of save_steps=2"),
        ({"save_steps": 0.5}, 4, "not a positive multiple of save_steps=0.5"),
        ({}, 0, "full_state_save_steps=0 is not a positive multiple of save_steps=2"),
        ({"save_total_limit": 1}, 4, "save_total_limit=1 would rotate away the only full state.*at least 2"),
        (
            {"save_total_limit": 2, "metric_for_best_model": "loss"},
            4,
            "save_total_limit=2 would rotate away.*best-model checkpoint in one more slot.*at least 3",
        ),
        (
            {"save_total_limit": 2, "load_best_model_at_end": True, "eval_strategy": "steps", "eval_steps": 2},
            4,
            "best-model checkpoint in one more slot.*at least 3",
        ),
    ],
    ids=[
        "not-save_only_model",
        "epoch-strategy",
        "not-a-multiple",
        "fractional-save_steps",
        "zero-through-the-python-api",
        "limit-below-the-interval",
        "limit-without-the-best-model-slot",
        "limit-without-the-slot-load_best_model_at_end-takes",
    ],
)
def test_an_interval_the_run_cannot_keep_is_refused(tmp_path, config, full_state_save_steps, refusal):
    with pytest.raises(ValueError, match=refusal):
        reject_unusable_full_state_save_steps(_args(tmp_path, **config), full_state_save_steps)


@pytest.mark.parametrize(
    "config",
    [
        {"save_total_limit": 2},
        {"save_total_limit": None},
        {"save_total_limit": 3, "metric_for_best_model": "loss"},
        {"save_steps": 4, "save_total_limit": 1},
    ],
    ids=["limit-at-the-interval", "no-limit", "limit-with-the-best-model-slot", "every-save-a-full-state"],
)
def test_an_interval_the_run_can_keep_is_accepted(tmp_path, config):
    reject_unusable_full_state_save_steps(_args(tmp_path, **config), 4)


def test_the_trainer_refuses_an_unusable_interval_at_construction(tmp_path):
    with pytest.raises(ValueError, match="save_total_limit=1 would rotate away the only full state"):
        _trainer(tmp_path, full_state_save_steps=4, save_total_limit=1)


@pytest.mark.parametrize("value", [0, -2, 2.5], ids=["zero", "negative", "fractional"])
def test_the_script_arguments_refuse_an_interval_that_is_no_positive_step_count(value):
    with pytest.raises(ValueError, match="full_state_save_steps"):
        SFTScriptArguments(full_state_save_steps=value)


def test_the_disk_check_bills_the_full_states_of_the_rotation_peak(tmp_path, monkeypatch):
    """``save_total_limit: 3`` puts four checkpoints on disk at the peak, two of them full states at one every two
    saves, each two moments per parameter larger."""
    weights = estimate_model_bytes(_model(), torch.float32)
    interval = {"full_state_save_steps": 4, "save_total_limit": 3}

    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: 4 * weights + 2 * 2 * weights - 1)
    _trainer(tmp_path / "weights_only", save_total_limit=3)
    with pytest.raises(ValueError, match=r"4 more checkpoint\(s\).*2 of them full states.*full_state_save_steps"):
        _trainer(tmp_path / "interval", **interval)

    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: 2 * (4 * weights + 2 * 2 * weights))
    _trainer(tmp_path / "interval", **interval)


def _refused_below(tmp_path, monkeypatch, enough: int, **config) -> None:
    """The check refuses a volume one byte under ``enough`` and accepts one of exactly ``enough``."""
    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: enough - 1)
    with pytest.raises(ValueError, match="full_state_save_steps"):
        _trainer(tmp_path, full_state_save_steps=4, **config)
    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: enough)
    _trainer(tmp_path, full_state_save_steps=4, **config)


def test_the_disk_check_bills_the_full_states_the_weights_only_checkpoints_on_disk_leave_room_for(
    tmp_path, monkeypatch
):
    """Checkpoints 2 and 4 hold no optimizer state, so the peak of four checkpoints holds two full states (8 and 12)
    beside two new copies of the weights."""
    weights = estimate_model_bytes(_model(), torch.float32)
    _run(tmp_path, max_steps=4)
    _refused_below(tmp_path, monkeypatch, 2 * weights + 2 * 2 * weights, save_total_limit=3)


def test_the_disk_check_bills_the_full_state_best_model_checkpoint_beside_the_newest_saves(tmp_path, monkeypatch):
    """The best-model checkpoint (4) stays beside the newest three saves (8, 10, 12), so the peak holds three full
    states."""
    weights = estimate_model_bytes(_model(), torch.float32)
    best = {"eval_strategy": "steps", "eval_steps": SAVE_STEPS, "metric_for_best_model": "loss"}
    _refused_below(tmp_path, monkeypatch, 4 * weights + 3 * 2 * weights, save_total_limit=3, **best)


def test_the_disk_check_credits_the_optimizer_state_already_on_disk(tmp_path, monkeypatch):
    """Checkpoints 2, 4 and 6 each hold an optimizer file, so of the four full states at a peak of eight checkpoints
    one is still to come."""
    weights = estimate_model_bytes(_model(), torch.float32)
    _run(tmp_path, max_steps=6, save_only_model=False)
    _refused_below(tmp_path, monkeypatch, 5 * weights + 1 * 2 * weights, save_total_limit=7)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
