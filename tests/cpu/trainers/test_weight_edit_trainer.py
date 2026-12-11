"""Version one of the weight-edit trainer: train() adds a fixed rank-one LoRA delta to one tensor, checked exactly.

An apply that adds nothing, or adds the delta twice, has to raise from train() itself.
"""

import pytest
import torch

from halo.trainers.loop.checkpointing import CheckpointingMixin
from halo.trainers.weight_edit.trainer import WeightEditTrainer

_FIXTURE = torch.arange(16.0).reshape(4, 4)
_PLUS_ONE = torch.ones(4, 4)


@pytest.fixture
def trainer(monkeypatch):
    def stock_train(*args, **kwargs):
        raise AssertionError("the stock training loop ran")

    monkeypatch.setattr(CheckpointingMixin, "train", stock_train)
    return object.__new__(WeightEditTrainer)


def test_the_trainer_refuses_the_gradient_loop():
    assert WeightEditTrainer.SKIPS_GRADIENT_UPDATE is True


def test_the_mock_lora_adds_plus_one_everywhere(trainer):
    b, a = trainer.build_perturbation()

    assert b.shape == (4, 1) and a.shape == (1, 4)
    assert torch.equal(b @ a, _PLUS_ONE)
    b_again, a_again = trainer.build_perturbation()
    assert torch.equal(b_again, b) and torch.equal(a_again, a)


def test_train_adds_exactly_the_delta_without_the_stock_loop(trainer):
    trainer.train()

    assert trainer.weight.shape == (4, 4) and trainer.weight.dtype == torch.float32
    assert torch.equal(trainer.weight, _FIXTURE + _PLUS_ONE)


def test_an_apply_that_adds_nothing_fails(trainer, monkeypatch):
    monkeypatch.setattr(WeightEditTrainer, "apply_edit", lambda self, perturbation, reward=None: None)

    with pytest.raises(RuntimeError, match="delta"):
        trainer.train()


def test_an_apply_that_adds_twice_fails(trainer, monkeypatch):
    apply_once = WeightEditTrainer.apply_edit

    def apply_twice(self, perturbation, reward=None):
        apply_once(self, perturbation, reward)
        apply_once(self, perturbation, reward)

    monkeypatch.setattr(WeightEditTrainer, "apply_edit", apply_twice)

    with pytest.raises(RuntimeError, match="delta"):
        trainer.train()


def test_scoring_stays_empty(trainer):
    with pytest.raises(NotImplementedError, match="resolve_reward"):
        trainer.resolve_reward(object())
