"""The weight-edit keep can use a HoverAviary episode return, and the eval command prints that mean."""

import numpy as np
import pytest

from halo.trainers.weight_edit.hover import HoverReturnTrainer, TiedHoverPolicy, hover_action
from scripts.environments.inference import eval_hover_aviary


def test_the_tied_row_commands_every_rotor_alike():
    action = hover_action(np.arange(12), np.linspace(-0.2, 0.2, 12))

    assert action.shape == (4,)
    assert np.allclose(action, action[0])


def test_a_rising_episode_return_keeps_the_tied_row(monkeypatch):
    seen = []
    returns = iter([0.0, 1.0, 2.0])

    def fake(row, seeds):
        seen.append((np.array(row, copy=True), seeds))
        return next(returns)

    monkeypatch.setattr("halo.trainers.weight_edit.hover.mean_episode_return", fake)
    trainer = HoverReturnTrainer(steps=2, sigma=0.05)
    result = trainer.train()
    final = trainer.lora_b["lora_B_tied"].detach().cpu().numpy()

    assert result["kept"] == 2
    assert seen[0][1] == (0,)
    assert np.allclose(seen[0][0], 0)
    assert not np.allclose(final, 0)
    assert np.allclose(final, seen[-1][0])


def test_a_falling_episode_return_undoes_the_tied_row(monkeypatch):
    seen = []
    returns = iter([5.0, 6.0, 4.0])

    def fake(row, seeds):
        seen.append(np.array(row, copy=True))
        return next(returns)

    monkeypatch.setattr("halo.trainers.weight_edit.hover.mean_episode_return", fake)
    trainer = HoverReturnTrainer(steps=2, sigma=0.05)
    result = trainer.train()
    final = trainer.lora_b["lora_B_tied"].detach().cpu().numpy()

    assert result["kept"] == 1
    assert np.allclose(final, seen[1])
    assert not np.allclose(final, seen[2])


def test_the_eval_command_prints_one_mean_return_line(capsys, monkeypatch):
    def fake(row, seeds):
        assert seeds == (0, 1, 2)
        assert np.allclose(row, 0)
        return 1011.02

    monkeypatch.setattr(eval_hover_aviary, "mean_episode_return", fake)
    eval_hover_aviary.main()

    assert capsys.readouterr().out == "mean_return 1011.02\n"


def test_an_empty_seed_list_raises():
    with pytest.raises(ValueError, match="seed"):
        HoverReturnTrainer(seeds=())


def test_the_unedited_policy_starts_at_zero():
    policy = TiedHoverPolicy()
    assert policy.lora_B_tied.shape == (1, 12)
    assert float(policy.lora_B_tied.abs().sum()) == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
