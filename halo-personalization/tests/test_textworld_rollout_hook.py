"""Live TextWorld env + rollout_score_fn on WeightEditTrainer (CPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, Qwen3Config

_ROOT = Path(__file__).resolve().parents[1]
_REPO = _ROOT.parent
_SRC = _ROOT / "src"
for path in (_REPO, _SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

pytest.importorskip("textworld")

from halo_pers.envs.textworld_two_room import (  # noqa: E402
    QUEST_COMMANDS,
    build_observation,
    open_quest_env,
    run_episode,
)
from halo_pers.scripts.run_textworld_rollout_pilot import resolve_pilot_device  # noqa: E402

from halo.trainers.weight_edit.trainer import WeightEditTrainer  # noqa: E402
from tests.cpu.trainers.test_weight_edit_trainer import _block_stock_train, _snapshot, _unchanged  # noqa: E402


def _tiny_lora():
    config = Qwen3Config(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=64,
        vocab_size=256,
    )
    return get_peft_model(
        AutoModelForCausalLM.from_config(config),
        LoraConfig(target_modules=["q_proj", "v_proj"], r=4, lora_dropout=0.0),
    )


def test_pilot_device_follows_cuda_availability():
    assert resolve_pilot_device("auto", cuda_available=False) == "cpu"
    assert resolve_pilot_device("auto", cuda_available=True) == "cuda"
    assert resolve_pilot_device("cpu", cuda_available=True) == "cpu"
    assert resolve_pilot_device("cuda", cuda_available=True) == "cuda"
    with pytest.raises(RuntimeError, match="torch.cuda.is_available"):
        resolve_pilot_device("cuda", cuda_available=False)


def test_kitchen_with_apple_names_the_eat():
    env = open_quest_env()
    try:
        state = env.reset()
        before = build_observation(state)
        state, _reward, done = env.step("go north")
        assert not done
        state, _reward, done = env.step("take apple")
        assert not done
        kitchen = build_observation(state)
        state, _reward, done = env.step("eat apple")
        assert done
        eaten = build_observation(state)
    finally:
        env.close()
    assert "Take the apple and eat it." in before
    assert "venture north" not in before
    assert "Eat the apple." in kitchen
    assert "venture north" not in kitchen
    assert "Reply with one command." in kitchen
    assert "Admissible commands:" in kitchen
    assert "Take the apple and eat it." not in eaten
    assert "Eat the apple." not in eaten


def test_walkthrough_scores_three():
    def walk(_observation: str, step: int) -> str:
        if step < len(QUEST_COMMANDS):
            return QUEST_COMMANDS[step]
        return "look"

    assert run_episode(walk, seed=10) == 3


def test_weight_edit_rollout_keep_and_undo(monkeypatch):
    _block_stock_train(monkeypatch)
    module = _tiny_lora()
    scores = iter([1.0, 2.5, 2.0])
    trainer = WeightEditTrainer(
        model=module,
        rollout_score_fn=lambda: next(scores),
        steps=2,
        sigma=0.01,
        seed=0,
    )
    saved = _snapshot(trainer)
    result = trainer.train()
    assert result["start_score"] == 1.0 and result["final_score"] == 2.5
    assert result["history"][0]["kept"] is True and result["history"][1]["kept"] is False
    assert not _unchanged(trainer, saved)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
