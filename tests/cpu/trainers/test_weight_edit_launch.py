"""The weight-edit launch parses no axis size and refuses a world size above one before any process group."""

import ast
import importlib.util

import pytest
import torch.distributed as dist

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

    training, held_out = _launch_module().read_prompt_completion_rows(str(path))

    assert [row["prompt"] for row in training] == ["train", "also"]
    assert held_out == [{"prompt": "hold", "completion": "no"}]


def test_an_unknown_split_raises(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"prompt": "train", "completion": "yes", "split": "test"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="split"):
        _launch_module().read_prompt_completion_rows(str(path))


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
