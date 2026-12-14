"""One text quest through the weight-edit entry point: GRPO rewards, the GRPO loader, and the run record.

Text in is the room. Text out is the command in the row. The keep compares the quest return.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, Qwen3Config

from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.weight_edit import WeightEditConfig, WeightEditScriptArguments
from halo.rewards.graders.matching import extract_last_boxed
from halo.trainers.weight_edit.trainer import STATE_FILENAME, WeightEditTrainer, hash_rows
from tests.common.repo import REPO_ROOT
from tests.cpu.trainers.test_weight_edit_launch import _launch_module
from tests.cpu.trainers.test_weight_edit_trainer import _block_stock_train

_QUEST = REPO_ROOT / "examples" / "weight_edit" / "textworld" / "tiny-quest.yaml"
_EXIT = "go north"


def quest_return(completion: str) -> float:
    """1 when the command leaves the closet by the north door, otherwise 0."""
    command = (extract_last_boxed(completion) or "").strip().lower()
    if command == _EXIT:
        return 1.0
    return 0.0


def _tiny_lora():
    config = Qwen3Config(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=64,
        vocab_size=128,
    )
    return get_peft_model(
        AutoModelForCausalLM.from_config(config),
        LoraConfig(target_modules=["q_proj", "v_proj"], r=8, lora_dropout=0.0),
    )


def test_the_quest_keep_uses_the_return_and_records_the_run(monkeypatch, tmp_path):
    _block_stock_train(monkeypatch)
    parser = HaloArgumentParser((WeightEditScriptArguments, WeightEditConfig, ModelArguments))
    args, config, model_config = parser.parse_yaml_file(str(_QUEST))
    args = replace(args, dataset=str(REPO_ROOT / args.dataset))
    training, held_out = _launch_module().load_weight_edit_rows(args)
    returns = [quest_return(row["completion"]) for row in training]
    trainer = WeightEditTrainer(
        model=_tiny_lora(),
        conversations=training,
        held_out=held_out,
        dataset=args.dataset,
        rewards=args.rewards,
        model_revision=model_config.model_revision,
        steps=config.steps,
        sigma=config.sigma,
        seed=config.seed,
        output_dir=str(tmp_path),
    )

    result = trainer.train()
    state = json.loads((tmp_path / STATE_FILENAME).read_text())

    assert returns == [1.0, 0.0]
    assert result["start_score"] == result["final_score"] == sum(returns) / len(returns)
    assert result["kept"] == 0 and result["steps"] == config.steps
    assert all(entry["before"] == entry["after"] and entry["kept"] is False for entry in result["history"])
    assert state["model_revision"] == model_config.model_revision
    assert state["rows_hash"] == hash_rows(training, held_out)
    assert state["gpu_name"] == (
        torch.cuda.get_device_name(next(trainer.model.parameters()).device)
        if next(trainer.model.parameters()).is_cuda
        else "cpu"
    )
    assert Path(args.dataset).name == "quest.jsonl"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
