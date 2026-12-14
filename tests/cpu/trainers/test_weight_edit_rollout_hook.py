"""Optional rollout_score_fn on WeightEditTrainer: live scores, keep, and undo."""

import pytest

from halo.trainers.weight_edit.trainer import WeightEditTrainer
from tests.cpu.trainers.test_weight_edit_trainer import (
    _LoraBStandIn,
    _snapshot,
    _unchanged,
)

pytest_plugins = ["tests.cpu.trainers.test_weight_edit_trainer"]


def test_rollout_hook_refuses_rewards():
    module = _LoraBStandIn()
    with pytest.raises(ValueError, match="rollout_score_fn"):
        WeightEditTrainer(model=module, rollout_score_fn=lambda: 1.0, rewards=[{"source": "accuracy"}])


def test_rollout_hook_keeps_when_live_score_rises(stand_in):
    seen = []
    holder: dict[str, WeightEditTrainer] = {}

    def score():
        seen.append(_snapshot(holder["trainer"]))
        return float(len(seen))

    trainer = WeightEditTrainer(model=stand_in.model, rollout_score_fn=score, steps=3, sigma=0.01, seed=0)
    holder["trainer"] = trainer
    result = trainer.train()
    assert result["start_score"] == 1.0 and result["final_score"] == 4.0 and result["kept"] == 3
    assert len(seen) == 4
    assert all(entry["kept"] for entry in result["history"])


def test_rollout_hook_undoes_when_score_flat(stand_in):
    trainer = WeightEditTrainer(model=stand_in.model, rollout_score_fn=lambda: 0.5, steps=2, sigma=0.01, seed=0)
    start = _snapshot(trainer)
    result = trainer.train()
    assert result["kept"] == 0 and _unchanged(trainer, start)


def test_rollout_hook_scores_after_each_edit(stand_in):
    weights = []
    holder: dict[str, WeightEditTrainer] = {}

    def score():
        trainer = holder["trainer"]
        weights.append(sum(param.sum().item() for param in trainer.lora_b.values()))
        return weights[-1]

    trainer = WeightEditTrainer(model=stand_in.model, rollout_score_fn=score, steps=1, sigma=0.05, seed=0)
    holder["trainer"] = trainer
    trainer.train()
    assert len(weights) == 2
    assert weights[1] != weights[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
