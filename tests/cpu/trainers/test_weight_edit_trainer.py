"""Version two of the weight-edit trainer: seeded nudges on every LoRA B matrix, kept only when the score rises.

Under the fixed score every nudge has to land and then be undone bit for bit, without the stock loop.
"""

import itertools
import math

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, Qwen3Config

from halo.trainers.loop.checkpointing import CheckpointingMixin
from halo.trainers.weight_edit import trainer as weight_edit
from halo.trainers.weight_edit.trainer import WeightEditTrainer

_STEPS = 4


@pytest.fixture
def trainer(monkeypatch):
    def stock_train(*args, **kwargs):
        raise AssertionError("the stock training loop ran")

    monkeypatch.setattr(CheckpointingMixin, "train", stock_train)
    torch.manual_seed(0)
    config = Qwen3Config(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=64,
        vocab_size=128,
    )
    model = get_peft_model(
        AutoModelForCausalLM.from_config(config),
        LoraConfig(target_modules=["q_proj", "v_proj"], r=8, lora_dropout=0.0),
    )
    trainer = WeightEditTrainer(model=model, conversations=["hi", "bye"], steps=_STEPS)
    # Nonzero B, so an undo that subtracts the nudge rounds away from the start.
    with torch.no_grad():
        for param in trainer.lora_b.values():
            param.normal_()
    return trainer


def _snapshot(trainer):
    return {name: param.detach().clone() for name, param in trainer.lora_b.items()}


def _unchanged(trainer, start):
    return all(torch.equal(param, start[name]) for name, param in trainer.lora_b.items())


def test_the_trainer_refuses_the_gradient_loop():
    assert WeightEditTrainer.SKIPS_GRADIENT_UPDATE is True


def test_a_fixed_score_undoes_every_nudge_bit_for_bit(trainer):
    start = _snapshot(trainer)

    result = trainer.train()

    assert len(trainer.lora_b) == 4
    assert _unchanged(trainer, start)
    assert result["kept"] == 0 and result["steps"] == _STEPS
    assert result["start_score"] == result["final_score"] == weight_edit.FIXED_REWARD
    assert [entry["step"] for entry in result["history"]] == list(range(1, _STEPS + 1))
    assert all(
        set(entry) == {"step", "seed", "before", "after", "kept", "seconds"} and entry["kept"] is False
        for entry in result["history"]
    )


def test_an_undo_by_subtraction_would_not_restore_the_start(trainer):
    perturbation = trainer.build_perturbation(1)

    assert any(
        not torch.equal((param + perturbation[name]) - perturbation[name], param)
        for name, param in trainer.lora_b.items()
    )


def test_every_step_scores_a_landed_nudge(trainer, monkeypatch):
    start = _snapshot(trainer)
    moved = []

    def record():
        moved.append(not _unchanged(trainer, start))
        return weight_edit.FIXED_REWARD

    monkeypatch.setattr(trainer, "resolve_reward", record)
    trainer.train()

    assert moved == [False] + [True] * _STEPS


def test_a_step_replays_its_noise(trainer):
    first, again, second = trainer.build_perturbation(1), trainer.build_perturbation(1), trainer.build_perturbation(2)

    assert first.keys() == trainer.lora_b.keys()
    assert all(torch.equal(first[name], again[name]) for name in first)
    assert all(not torch.equal(first[name], second[name]) for name in first)
    assert all(noise.abs().max() > 0 and noise.std() < 10 * trainer.sigma for noise in first.values())


def test_a_rising_score_keeps_every_nudge(trainer, monkeypatch):
    start = _snapshot(trainer)
    scores = itertools.count()
    monkeypatch.setattr(trainer, "resolve_reward", lambda: float(next(scores)))

    result = trainer.train()

    assert result["kept"] == _STEPS
    assert result["final_score"] == _STEPS and result["start_score"] == 0
    assert all(not torch.equal(param, start[name]) for name, param in trainer.lora_b.items())


def test_an_undo_restores_the_last_kept_nudge_not_the_start(trainer, monkeypatch):
    start = _snapshot(trainer)
    scored = []
    scores = iter([0.0, 1.0, 0.5])

    def record():
        scored.append(_snapshot(trainer))
        return next(scores)

    monkeypatch.setattr(trainer, "resolve_reward", record)
    trainer.steps = 2
    result = trainer.train()

    after_keep, during_undone = scored[1], scored[2]
    assert [entry["kept"] for entry in result["history"]] == [True, False]
    assert result["final_score"] == 1.0
    assert not _unchanged(trainer, start)
    assert not _unchanged(trainer, during_undone)
    assert _unchanged(trainer, after_keep)


@pytest.mark.parametrize(
    "call",
    [lambda t: t.train("checkpoint-10"), lambda t: t.train(None, "extra"), lambda t: t.train(trial=None)],
    ids=["resume", "positional", "keyword"],
)
def test_train_refuses_an_argument_it_would_ignore(trainer, call):
    with pytest.raises(NotImplementedError, match="takes no arguments"):
        call(trainer)


def test_a_non_finite_score_raises(trainer, monkeypatch):
    monkeypatch.setattr(trainer, "resolve_reward", lambda: math.nan)

    with pytest.raises(RuntimeError, match="non-finite"):
        trainer.train()


def test_a_multi_rank_run_raises(trainer, monkeypatch):
    monkeypatch.setattr(weight_edit, "is_multi_rank_run", lambda: True)

    with pytest.raises(RuntimeError, match="one process"):
        trainer.train()


def test_the_constructor_refuses_unknown_arguments(trainer):
    with pytest.raises(NotImplementedError, match="keywords"):
        WeightEditTrainer(trainer.model, conversations=[])
    with pytest.raises(NotImplementedError, match="keywords"):
        WeightEditTrainer(model=trainer.model, conversations=[], args=None)
