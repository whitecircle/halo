"""The weight-edit keep calls the GRPO reward list, including a judge."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, Qwen3Config

from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.weight_edit import WeightEditConfig, WeightEditScriptArguments
from halo.rewards import composer as composer_module
from halo.rewards.graders.verifiable import RLVR_REWARD_SOURCES
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import JudgeTerm, parse_reward_terms
from halo.trainers.weight_edit.trainer import WeightEditTrainer
from tests.cpu.trainers.test_weight_edit_trainer import _block_stock_train

_ROWS = [
    {"prompt": "What is 2 + 2?", "completion": r"\boxed{4}", "answer": "4"},
    {"prompt": "What is 2 + 3?", "completion": r"\boxed{9}", "answer": "5"},
]
_JUDGE = {
    "source": "judge",
    "name": "quest",
    "requirements": [{"name": "solved", "description": "The quest is finished."}],
}


def _model():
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
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_()
    return model


class _ScriptedJudge(Scorer):
    """Returns the next scripted score in ``[0, 1]`` and records the completion it was shown."""

    seen: list[str] = []
    pending: list[float] = []

    def __init__(self, term):
        super().__init__(term)

    async def score_one(self, sample):
        _ScriptedJudge.seen.append(sample.final_answer)
        return ScoreResult(_ScriptedJudge.pending.pop(0))

    async def aclose(self):
        return None


def test_the_config_parses_the_grpo_rewards_list(tmp_path):
    path = tmp_path / "edit.yaml"
    path.write_text(
        "model_name_or_path: Qwen/Qwen3-0.6B\n"
        "dataset: examples/weight_edit/qwen3/pairs.jsonl\n"
        "rewards:\n"
        "  - source: accuracy\n"
        "  - source: judge\n"
        "    name: quest\n"
        "    requirements:\n"
        "      - {name: solved, description: The quest is finished.}\n",
        encoding="utf-8",
    )
    parser = HaloArgumentParser((WeightEditScriptArguments, WeightEditConfig, ModelArguments))

    args, _config, _model_config = parser.parse_yaml_file(str(path))

    assert args.reward_terms == parse_reward_terms(args.rewards, RLVR_REWARD_SOURCES)
    assert [term.source for term in args.reward_terms] == ["accuracy", "judge"]


def test_a_veto_judge_is_refused(tmp_path):
    path = tmp_path / "edit.yaml"
    path.write_text(
        "model_name_or_path: Qwen/Qwen3-0.6B\n"
        "dataset: examples/weight_edit/qwen3/pairs.jsonl\n"
        "rewards:\n"
        "  - source: judge\n"
        "    name: gate\n"
        "    weight: 0\n"
        "    checks:\n"
        "      - {name: cheat, description: The command cheats.}\n",
        encoding="utf-8",
    )
    parser = HaloArgumentParser((WeightEditScriptArguments, WeightEditConfig, ModelArguments))

    with pytest.raises(ValueError, match="requirements"):
        parser.parse_yaml_file(str(path))


def test_the_keep_uses_the_weighted_reward(monkeypatch):
    _block_stock_train(monkeypatch)
    trainer = WeightEditTrainer(
        model=_model(),
        conversations=_ROWS,
        rewards=[
            {"source": "accuracy"},
            {"source": "format", "name": "boxed", "pattern": "boxed", "weight": 0.5},
        ],
        steps=1,
    )
    start = {name: param.detach().clone() for name, param in trainer.lora_b.items()}

    result = trainer.train()

    # accuracy is 1 and 0; format matches both rows. Mean of 1.5 and 0.5.
    assert trainer.resolve_reward() == 1.0
    assert result["start_score"] == result["final_score"] == 1.0
    assert result["kept"] == 0
    assert all(torch.equal(param, start[name]) for name, param in trainer.lora_b.items())


def test_a_rising_judge_score_is_kept_and_a_falling_one_is_undone(monkeypatch):
    _block_stock_train(monkeypatch)
    _ScriptedJudge.seen = []
    _ScriptedJudge.pending = [0.0, 1.0, 0.25]
    monkeypatch.setitem(composer_module.SCORERS, JudgeTerm, _ScriptedJudge)
    trainer = WeightEditTrainer(model=_model(), conversations=[_ROWS[0]], rewards=[_JUDGE], steps=2)
    start = {name: param.detach().clone() for name, param in trainer.lora_b.items()}

    result = trainer.train()

    assert [entry["kept"] for entry in result["history"]] == [True, False]
    assert result["final_score"] == 1.0
    assert _ScriptedJudge.seen[:3] == [r"\boxed{4}"] * 3
    assert any(not torch.equal(param, start[name]) for name, param in trainer.lora_b.items())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
