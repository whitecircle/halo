"""The weight-edit launch parses no axis size and refuses a world size above one before any process group."""

import ast
import importlib.util

import pytest
import torch.distributed as dist
from datasets import Dataset, DatasetDict

from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.weight_edit import WeightEditConfig, WeightEditScriptArguments
from halo.trainers.weight_edit.trainer import reject_multi_rank_weight_edit
from tests.common.repo import REPO_ROOT

_SCRIPT = REPO_ROOT / "scripts" / "training" / "weight_edit.py"


def _launch_module():
    spec = importlib.util.spec_from_file_location("weight_edit_launch", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_held_out_line_is_not_a_training_row(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        '{"prompt": "train", "completion": "yes"}\n'
        '{"prompt": "hold", "completion": "no", "split": "held_out"}\n'
        '{"prompt": "also", "completion": "train", "split": "train"}\n',
        encoding="utf-8",
    )

    training, held_out = _launch_module().load_weight_edit_rows(WeightEditScriptArguments(dataset=str(path)))

    assert [row["prompt"] for row in training] == ["train", "also"]
    assert held_out == [{"prompt": "hold", "completion": "no"}]


def test_an_unknown_split_raises(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"prompt": "train", "completion": "yes", "split": "test"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="split"):
        _launch_module().load_weight_edit_rows(WeightEditScriptArguments(dataset=str(path)))


def test_a_file_without_a_held_out_marker_has_no_held_out_rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"prompt": "one", "completion": "a"}\n{"prompt": "two", "completion": "b"}\n', encoding="utf-8")

    training, held_out = _launch_module().load_weight_edit_rows(WeightEditScriptArguments(dataset=str(path)))

    assert [row["prompt"] for row in training] == ["one", "two"]
    assert held_out == []


def test_a_train_only_file_with_a_ratio_has_no_held_out_rows(tmp_path):
    """200 rows at ``dataset_ratio`` 0.5. A 100-row copy of the training head, subset on its own, is 50 rows."""
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(f'{{"prompt": "p{i}", "completion": "c{i}"}}\n' for i in range(200)), encoding="utf-8")
    args = WeightEditScriptArguments(dataset=str(path), dataset_ratio=0.5)

    training, held_out = _launch_module().load_weight_edit_rows(args)

    assert len(training) == 100
    assert held_out == []


def test_a_saved_test_split_is_held_out(tmp_path):
    directory = tmp_path / "rows"
    DatasetDict(
        {
            "train": Dataset.from_list([{"prompt": "train", "completion": "a"}]),
            "test": Dataset.from_list([{"prompt": "hold", "completion": "b"}]),
        }
    ).save_to_disk(str(directory))

    training, held_out = _launch_module().load_weight_edit_rows(WeightEditScriptArguments(dataset=str(directory)))

    assert training == [{"prompt": "train", "completion": "a"}]
    assert held_out == [{"prompt": "hold", "completion": "b"}]


def test_a_train_only_list_has_no_held_out_rows(tmp_path):
    first = tmp_path / "a.jsonl"
    second = tmp_path / "b.jsonl"
    first.write_text("".join(f'{{"prompt": "a{i}", "completion": "c{i}"}}\n' for i in range(3)), encoding="utf-8")
    second.write_text("".join(f'{{"prompt": "b{i}", "completion": "d{i}"}}\n' for i in range(3)), encoding="utf-8")
    args = WeightEditScriptArguments(dataset=[str(first), str(second)])

    training, held_out = _launch_module().load_weight_edit_rows(args)

    assert sorted(row["prompt"] for row in training) == ["a0", "a1", "a2", "b0", "b1", "b2"]
    assert held_out == []


def test_test_size_is_the_held_out_split(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        "".join(f'{{"prompt": "p{i}", "completion": "c{i}"}}\n' for i in range(4)),
        encoding="utf-8",
    )
    args = WeightEditScriptArguments(dataset=str(path), test_size=0.25)

    training, held_out = _launch_module().load_weight_edit_rows(args)

    assert len(training) == 3 and len(held_out) == 1
    assert {row["prompt"] for row in training}.isdisjoint({row["prompt"] for row in held_out})


def test_a_hub_id_reaches_the_grpo_loader(monkeypatch):
    seen = {}

    def fake_load_dataset(path, config_name, split=None, keep_in_memory=False):
        seen["path"] = path
        seen["config"] = config_name
        seen["split"] = split
        return Dataset.from_list([{"question": "q", "completion": r"\boxed{4}", "answer": "4"}])

    monkeypatch.setattr("halo.data.sources.loading.load_dataset", fake_load_dataset)
    args = WeightEditScriptArguments(
        dataset="openai/gsm8k:main@train",
        prompt_field="question",
        rewards=[{"source": "accuracy"}],
    )

    training, held_out = _launch_module().load_weight_edit_rows(args)

    assert seen == {"path": "openai/gsm8k", "config": "main", "split": "train"}
    assert training == [{"prompt": "q", "completion": r"\boxed{4}", "answer": "4"}]
    assert held_out == []


def test_grpo_reward_and_dataset_keys_parse(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "model_name_or_path: Qwen/Qwen3-0.6B\n"
        "dataset: openai/gsm8k:main@train\n"
        "prompt_field: question\n"
        "answer_field: answer\n"
        "dataset_ratio: 0.5\n"
        "test_size: 0.1\n"
        "tools_field: tools\n"
        "reasoning_effort_field: effort\n"
        "rewards:\n"
        "  - source: accuracy\n"
        "output_dir: checkpoints/weight-edit\n",
        encoding="utf-8",
    )
    parser = HaloArgumentParser((WeightEditScriptArguments, WeightEditConfig, ModelArguments))

    args, _config, _model = parser.parse_yaml_file(str(path))

    assert args.dataset == "openai/gsm8k:main@train"
    assert args.prompt_field == "question" and args.test_size == 0.1 and args.dataset_ratio == 0.5
    assert [term.source for term in args.reward_terms] == ["accuracy"]


def test_an_axis_size_is_not_a_config_field(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "model_name_or_path: Qwen/Qwen3-0.6B\n"
        "dataset: examples/weight_edit/qwen3/pairs.jsonl\n"
        "output_dir: checkpoints/weight-edit\n"
        "expert_parallel_size: 2\n",
        encoding="utf-8",
    )
    parser = HaloArgumentParser((WeightEditScriptArguments, WeightEditConfig, ModelArguments))

    with pytest.raises(ValueError, match="expert_parallel_size"):
        parser.parse_yaml_file(str(path))
    assert dist.is_initialized() is False


def test_world_size_two_raises_without_a_process_group(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert dist.is_initialized() is False

    with pytest.raises(RuntimeError, match="one process"):
        reject_multi_rank_weight_edit()

    assert dist.is_initialized() is False


def test_the_script_checks_the_world_size_before_it_loads():
    tree = ast.parse(_SCRIPT.read_text(encoding="utf-8"))
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    names = [
        node.func.id
        for statement in main.body
        for node in ast.walk(statement)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert names[0] == "reject_multi_rank_weight_edit"
    assert names.index("reject_multi_rank_weight_edit") < names.index("load_weight_edit_model")
    assert (
        names.index("load_weight_edit_model")
        < names.index("move_model_to_local_device")
        < names.index("WeightEditTrainer")
    )
    parse = next(
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "parse_script_args"
    )
    assert [argument.id for argument in parse.args] == [
        "WeightEditScriptArguments",
        "WeightEditConfig",
        "ModelArguments",
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
